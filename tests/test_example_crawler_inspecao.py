"""O crawler de inspecao no cano de 300 mm: esteira na parede e chassi livre em repouso,
1 m para a frente em malha aberta, e velocidade e corrente contra conta a mao."""

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
from scipy.optimize import fsolve

from bancada.io import load_mission, load_robot, load_scenario
from bancada.parts import load_library
from bancada.power.motor import derive_motor_constants
from bancada.robot.compile import compile_robot
from bancada.robot.tracks import ROLLER_PREFIX
from bancada.sim.run import run

ROOT = Path(__file__).parent.parent
EXAMPLE = ROOT / "examples" / "crawler_inspecao"
WHEELS = {"roda_de", "roda_dd", "roda_te", "roda_td"}


def is_track(name: str) -> bool:
    return name in WHEELS or name.startswith(ROLLER_PREFIX)


DUTY = 0.3
DURATION = 8.0


@pytest.fixture(scope="module")
def compiled():
    report = load_library(ROOT / "parts")
    assert report.ok, report.errors
    robot = load_robot(EXAMPLE / "robo.yaml")
    load_mission(EXAMPLE / "missao.yaml")
    scenario = load_scenario(EXAMPLE / "cano.yaml")
    return compile_robot(robot, report.parts, scenario, base_dir=EXAMPLE, scenario_dir=EXAMPLE)


def touching(model, data) -> dict[str, float]:
    """Corpo do robo -> soma das forcas normais dos contatos dele com a parede (N)."""
    found: dict[str, float] = {}
    wrench = np.zeros(6)
    for k in range(data.ncon):
        geoms = data.contact[k].geom
        names = [model.geom(int(g)).name for g in geoms]
        for name, g in zip(names, geoms, strict=True):
            if not name.startswith("pipe_"):
                body = model.body(int(model.geom_bodyid[g])).name
                mujoco.mj_contactForce(model, data, k, wrench)
                found[body] = found.get(body, 0.0) + float(wrench[0])
    return found


@pytest.fixture(scope="module")
def drive(compiled):
    touched: set[str] = set()
    normal_sum: list[float] = []

    def watch(state, data):
        contacts = touching(compiled.model, data)
        touched.update(contacts)
        if state.time > DURATION - 2.0:
            normal_sum.append(sum(contacts.values()))

    trace = run(compiled, lambda t, w: np.full(2, DUTY), DURATION, observer=watch)
    return trace, touched, float(np.mean(normal_sum))


def test_two_motors_and_only_library_parts(compiled):
    assert len(compiled.motors) == 2
    assert compiled.scenario.world.inner_diameter == pytest.approx(0.3)
    assert compiled.scenario.world.angle == pytest.approx(math.radians(2))
    assert compiled.world.approximate


def test_at_rest_the_track_touches_the_wall_and_nothing_else_does(compiled):
    # Motor desligado: o atrito seco da caixa segura o robo na subida.
    data = mujoco.MjData(compiled.model)
    for _ in range(2000):
        mujoco.mj_step(compiled.model, data)
    forces = touching(compiled.model, data)
    assert all(is_track(name) for name in forces)
    # Cada esteira apoia em todo o comprimento e carrega metade; atras, sob os motores,
    # carrega mais.
    model, side, back = compiled.model, {1: 0.0, -1: 0.0}, {1: 0.0, -1: 0.0}
    root = data.body("chassi")
    for name, force in forces.items():
        local = root.xmat.reshape(3, 3).T @ (data.body(name).xpos - root.xpos)
        side[1 if local[1] > 0 else -1] += force
        back[1 if local[0] < 0 else -1] += force
    assert len(forces) == model.nbody - 1 - 3  # tudo menos chassi, mastro e cabeca
    assert side[1] == pytest.approx(side[-1], rel=0.01)
    assert back[1] > back[-1]


def test_clearance_to_the_curved_wall(compiled):
    """Folga radial de cada volume ate a parede, pelas quinas (a parede e concava:
    o ponto mais perto dela e sempre uma quina). Vale tambem para motores e driver,
    que nao tem contato na simulacao."""
    radius = compiled.scenario.world.inner_diameter / 2
    bodies = {b.name: b for b in compiled.robot.bodies}
    wheel = bodies["roda_te"]
    edge = wheel.pose.xyz[1] + wheel.geometry.length / 2
    # z = 0 do robo no cano: altura da parede circular onde a borda da roda encosta.
    base = radius - math.sqrt(radius**2 - edge**2)

    def clearance(y, z):
        return radius - math.hypot(y, z + base - radius)

    gaps = {}
    for name in ("chassi", "cabeca_camera"):
        _, y, z = bodies[name].pose.xyz
        _, sy, sz = bodies[name].geometry.size
        gaps[name] = min(
            clearance(y + i * sy / 2, z + k * sz / 2) for i in (-1, 1) for k in (-1, 1)
        )
    parts = {m.name: m for m in compiled.robot.mounts}
    body = compiled.motors[0].part.envelope[0]
    for name in ("motor_te", "motor_td"):
        # Corpo do motor: cilindro deitado em y, da face (y = 71,5 mm) para dentro.
        _, y, z = parts[name].pose.xyz
        angles = np.linspace(0, 2 * math.pi, 361)
        gaps[name] = min(clearance(y, z + body.diameter.si / 2 * math.sin(a)) for a in angles)
    gaps["topo_da_roda"] = clearance(edge, 2 * wheel.geometry.radius)
    print({k: round(1000 * v, 1) for k, v in gaps.items()})
    assert min(gaps.values()) > 0.010  # 10 mm de folga minima de projeto
    # A cabeca fica no eixo do cano, onde o README diz.
    camera = bodies["cabeca_camera"].pose.xyz
    assert camera[1] == 0.0
    assert camera[2] + base == pytest.approx(radius, abs=0.0005)


def test_drives_more_than_one_meter_upright_with_only_the_track_touching(drive):
    trace, touched, _ = drive
    assert trace.position[-1][0] - trace.position[0][0] > 1.0
    assert trace.up_alignment.min() > 0.99
    assert np.abs(trace.position[:, 1]).max() < 0.005
    assert touched and all(is_track(name) for name in touched)
    assert not trace.flags["driver_undervoltage"]
    assert not trace.flags["driver_current_limited"]


def by_hand(compiled, pivot: float) -> dict[str, float]:
    """Regime do robo subindo, sem integrar no tempo.

    Estatica: a parede empurra a roda na direcao do raio, inclinada de theta com a
    vertical, sen(theta) = y_borda / R; a soma das normais e P cos(alfa) / cos(theta).
    Todo apoio da esteira gira a mesma velocidade e escorrega o mesmo, e a forca de cada
    um e proporcional a normal dele; entao a reparticao da carga nao entra na conta.

    Contato: a roda gira em y, mas a normal esta inclinada; entao a mancha rola com
    w cos(theta) e pivota sobre si mesma com w sen(theta). O atrito do MuJoCo e um
    elipsoide (documentacao do MuJoCo, "Computation", cone eliptico): na direcao de
    maior dissipacao, f_i = N mu_i^2 v_i / raiz(soma mu_j^2 v_j^2), com mu = atrito de
    deslizamento, `pivot` (braco torcional) e o braco de rolamento do cenario.

    Motor: V = R I + Ke w e torque = Kt (I - I0) (power/motor.py).
    """
    world = compiled.scenario.world
    motor = compiled.motors[0]
    k = derive_motor_constants(motor.part)
    wheel = next(b for b in compiled.robot.bodies if b.name == "roda_te")
    r = wheel.geometry.radius
    edge = wheel.pose.xyz[1] + wheel.geometry.length / 2
    theta = math.asin(edge / (world.inner_diameter / 2))
    mu, b = world.friction.si, world.rolling_resistance.si
    weight = float(compiled.model.body_mass.sum()) * compiled.scenario.gravity
    total = weight * math.cos(world.angle) / math.cos(theta)

    def contact(normal, slip, w):
        roll, spin = w * math.cos(theta), w * math.sin(theta)
        d = math.sqrt((mu * slip) ** 2 + (pivot * spin) ** 2 + (b * roll) ** 2)
        push = normal * mu**2 * slip / d
        losses = normal * (pivot**2 * spin * math.sin(theta) + b**2 * roll * math.cos(theta)) / d
        return push, r * push + losses

    resistance = k.resistance + motor.driver_part.on_resistance.si
    volts = DUTY * compiled.battery.full_charge_voltage.si

    def balance(x):
        v, w = x
        push, torque = contact(total, w * r - v, w)
        current = k.no_load_current + torque / 2 / k.kt
        return [push - weight * math.sin(world.angle), volts - resistance * current - k.ke * w]

    (v, w), _, ok, message = fsolve(balance, [0.2, 6.0], full_output=True)
    assert ok == 1, message
    torque = contact(total, w * r - v, w)[1] / 2
    current = k.no_load_current + torque / k.kt
    return {
        "v": v,
        "w": w,
        "motor": current,
        # O barramento so ve o ciclo de trabalho da corrente de cada motor.
        "battery": 2 * DUTY * current,
        "normal": total,
    }


def simulated(trace) -> dict[str, float]:
    s = trace.time > DURATION - 2.0
    return {
        "v": float(trace.uphill_velocity[s].mean()),
        "w": float(trace.motor_speed[s].mean()),
        "motor": float(trace.motor_current[s].mean()),
        "battery": float(trace.battery_current[s].mean()),
    }


def test_steady_speed_and_current_match_the_hand_calculation(compiled, drive):
    trace, _, normal = drive
    pivot = float(compiled.model.geom("pipe_0").friction[1])
    hand, sim = by_hand(compiled, pivot), simulated(trace)
    print("conta", hand, "simulado", sim, "normal", normal)
    assert sim["v"] == pytest.approx(hand["v"], rel=0.03)
    assert sim["w"] == pytest.approx(hand["w"], rel=0.01)
    assert sim["motor"] == pytest.approx(hand["motor"], rel=0.03)
    assert sim["battery"] == pytest.approx(hand["battery"], rel=0.03)
    assert normal == pytest.approx(hand["normal"], rel=0.05)


def test_without_pivoting_the_plain_calculation_holds(compiled):
    """So peso ao longo e rolamento: tira o atrito torcional da parede e compara com a
    conta simples, torque por motor = (P sen(alfa) + b N / r) r / 2."""
    plain = compile_robot(
        compiled.robot,
        load_library(ROOT / "parts").parts,
        compiled.scenario,
        base_dir=EXAMPLE,
        scenario_dir=EXAMPLE,
    )
    plain.model.pair_friction[:, 2] = 1e-6  # torcional, nos pares da esteira
    trace = run(plain, lambda t, w: np.full(2, DUTY), DURATION)
    k = derive_motor_constants(plain.motors[0].part)
    world, r = plain.scenario.world, 0.035
    weight = float(plain.model.body_mass.sum()) * plain.scenario.gravity
    normal = weight * math.cos(world.angle) / math.cos(math.asin(0.095 / 0.15))
    torque = (weight * math.sin(world.angle) * r + world.rolling_resistance.si * normal) / 2
    current = k.no_load_current + torque / k.kt
    resistance = k.resistance + plain.motors[0].driver_part.on_resistance.si
    speed = (DUTY * plain.battery.full_charge_voltage.si - resistance * current) / k.ke
    sim = simulated(trace)
    print("conta simples", speed * r, speed, 2 * DUTY * current, "simulado", sim)
    assert sim["v"] == pytest.approx(speed * r, rel=0.03)
    assert sim["w"] == pytest.approx(speed, rel=0.01)
    # A conta simples soma peso e rolamento; no contato os dois dividem o mesmo limite de
    # atrito, e o rolamento sai um pouco menor. A conta completa sem pivotamento ve isso.
    assert sim["battery"] == pytest.approx(2 * DUTY * current, rel=0.04)
    assert sim["battery"] == pytest.approx(by_hand(plain, 1e-6)["battery"], rel=0.01)
