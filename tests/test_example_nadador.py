"""O nadador de inspecao: flutuabilidade, estabilidade e velocidade em regime contra a
conta feita a mao (empuxo das helices = arrasto, com a reta do motor)."""

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from bancada.io import load_mission, load_robot, load_scenario
from bancada.parts import load_library
from bancada.power.battery import battery_model
from bancada.power.motor import derive_motor_constants
from bancada.robot.compile import compile_robot
from bancada.sim.run import run

ROOT = Path(__file__).parent.parent
EXAMPLE = ROOT / "examples" / "nadador_inspecao"

# Tolerancias publicadas no README do exemplo.
BUOYANCY_TOL = 1e-4  # |empuxo - peso| / peso
SPEED_TOL = 0.02
MAX_TILT = math.radians(3)


def upright(data, body):
    """Rolagem e arfagem do corpo, em rad."""
    r = data.xmat[body].reshape(3, 3)
    return math.atan2(r[2, 1], r[2, 2]), math.asin(max(-1.0, min(1.0, -r[2, 0])))


@pytest.fixture(scope="module")
def compiled():
    report = load_library(ROOT / "parts")
    assert report.ok, report.errors
    robot = load_robot(EXAMPLE / "robo.yaml")
    load_mission(EXAMPLE / "missao.yaml")
    scenario = load_scenario(EXAMPLE / "cano.yaml")
    return compile_robot(robot, report.parts, scenario, base_dir=EXAMPLE)


@pytest.fixture(scope="module")
def cruise(compiled):
    tilt = []
    trace = run(
        compiled,
        lambda t, omega: np.ones(2),
        8.0,
        observer=lambda state, data: tilt.append(upright(data, 1)),
    )
    return trace, np.array(tilt)


def displaced(robot):
    """Volume e centro de empuxo, das formas do arquivo (sem passar pelo simulador)."""
    total, moment = 0.0, np.zeros(3)
    for b in robot.bodies:
        g = b.geometry
        v = math.prod(g.size) if g.shape == "box" else math.pi * g.radius**2 * g.length
        total += v
        moment += v * np.array(b.pose.xyz)
    return total, moment / total


def test_neutral_buoyancy_with_the_weight_below(compiled):
    volume, center = displaced(compiled.robot)
    model = compiled.model
    mass = float(model.body_subtreemass[1])
    density = compiled.scenario.world.water.density.si
    assert abs(density * volume - mass) / mass < BUOYANCY_TOL
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # O robo nasce em (0, 0, origem + folga): leva o centro de empuxo para o mundo.
    shift = data.xpos[1] - np.array(compiled.robot.bodies[0].pose.xyz)
    arm = center + shift - data.subtree_com[1]
    assert arm[2] > 0.005  # centro de massa pelo menos 5 mm abaixo do de empuxo
    assert np.abs(arm[:2]).max() < 1e-4  # sem torque de arfagem nem de rolagem parado
    # Nasce no eixo do cano, com o cano inteiro debaixo d'agua.
    assert data.body("casco").xpos[2] == pytest.approx(0.150, abs=1e-6)
    assert compiled.scenario.world.water.level > compiled.scenario.world.inner_diameter


def hand_speed(compiled):
    """Velocidade, rotacao e corrente em regime. Ponto fixo entre tres contas:
    motor     w = (V_bat - V_queda - (R + R_driver) I) / Ke, com Kt I = Kt I0 + Q
    helice    T e Q pela reta K(J)
    arrasto   2 T = 1/2 rho V^2 soma(Cd A), com A a area frontal de cada corpo
    """
    motor = compiled.motors[0]
    k, driver = derive_motor_constants(motor.part), motor.driver_part
    r = k.resistance + (driver.on_resistance.si if driver.on_resistance else 0.0)
    drop = driver.voltage_drop.si if driver.voltage_drop else 0.0
    battery = battery_model(compiled.battery)
    rho = compiled.scenario.world.water.density.si
    p = next(b.propeller for b in compiled.robot.bodies if b.propeller)
    d, kt0, kq0 = p.diameter, p.thrust_coefficient.si, p.torque_coefficient.si
    jt, jq = p.thrust_zero_advance.si, p.torque_zero_advance.si
    # Casco com o Cd do arquivo; quilha (caixa, 1,05) e cubos (cilindro, 1,2) com as
    # constantes de forma de fluid.py. Areas de frente, com o robo nivelado.
    cda = 0.85 * math.pi * 0.060**2 + 1.05 * 0.040 * 0.012 + 2 * 1.2 * math.pi * 0.008**2
    v, current = 0.0, 0.1
    for _ in range(500):
        bus = battery.voc(0.0) - battery.internal_resistance * 2 * current
        n = (bus - drop - r * current) / k.ke / (2 * math.pi)
        advance = v / (n * d)
        thrust = kt0 * (1 - advance / jt) * rho * n**2 * d**4
        torque = kq0 * (1 - advance / jq) * rho * n**2 * d**5
        current = (torque + k.friction_torque) / k.kt
        v = 0.5 * v + 0.5 * math.sqrt(2 * 2 * thrust / (rho * cda))
    return v, 2 * math.pi * n, current


def test_cruise_speed_matches_the_hand_calculation(compiled, cruise):
    trace, _ = cruise
    v, omega, current = hand_speed(compiled)
    tail = slice(-500, None)
    assert trace.uphill_velocity[tail].mean() == pytest.approx(v, rel=SPEED_TOL)
    assert trace.motor_speed[tail].mean() == pytest.approx(omega, rel=0.01)
    assert trace.motor_current[tail].mean() == pytest.approx(current, rel=0.02)


def test_swims_one_metre_without_rolling_or_touching_the_wall(compiled, cruise):
    trace, tilt = cruise
    travelled = trace.position[-1] - trace.position[0]
    assert travelled[0] > 1.0
    assert np.abs(tilt).max() < MAX_TILT
    # Folga de projeto entre a quilha e a parede: mais de 70 mm.
    assert np.hypot(travelled[1], travelled[2]) < 0.03
    assert not any(trace.flags.values())
    assert any("hélice" in n for n in trace.notes)


def test_counter_rotating_propellers_cancel_the_reaction(compiled, cruise):
    _, both = cruise
    tilt = []
    run(
        compiled,
        lambda t, omega: np.array([1.0, 0.0]),
        1.0,
        observer=lambda state, data: tilt.append(upright(data, 1)),
    )
    alone = np.abs(np.array(tilt)[:, 0]).max()
    assert alone > math.radians(0.2)  # uma helice sozinha rola o casco
    assert np.abs(both[:, 0]).max() < 1e-3 * alone
