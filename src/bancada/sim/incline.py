"""Protocolo de simulacao para a inclinacao maxima, e extracao da geometria do
veiculo para o calculo analitico."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

from bancada.analytic.incline import VehicleCase
from bancada.parts.schema import PartBase
from bancada.power.battery import battery_model
from bancada.power.motor import derive_motor_constants
from bancada.robot.compile import SPAWN_CLEARANCE, Compiled, compile_robot
from bancada.robot.schema import Cylinder, Robot, Sphere
from bancada.scenario.schema import Ramp, Scenario
from bancada.sim.run import Trace, run

# Protocolo do teste de subida (convencao do projeto, nao numero fisico):
# O teste e quase estatico: a aceleracao da arrancada transfere peso para tras e
# tomba o robo antes do angulo estatico (com 0,5 s de subida do comando o erro no
# tombamento chegou a 14%). Subindo o comando em 4 s a aceleracao fica desprezivel.
RAMP_UP_TIME = 4.0  # s
RUN_TIME = 7.0  # s: duracao total
AVERAGE_WINDOW = 1.0  # s finais em que a velocidade media e medida
# Diferenca de altura entre rodas ate a qual todas contam como apoiadas (convencao).
WHEEL_HEIGHT_TOLERANCE = 1e-3  # m
MIN_WHEEL_SPEED = 1.0  # rad/s: velocidade de roda que conta como "subindo"


def with_angle(scenario: Scenario, angle: float) -> Scenario:
    if not isinstance(scenario.world, Ramp):
        raise ValueError("o cenario precisa ser uma rampa")
    return scenario.model_copy(update={"world": scenario.world.model_copy(update={"angle": angle})})


def full_throttle(n_motors: int):
    def controller(t: float, omega: np.ndarray) -> np.ndarray:
        return np.full(n_motors, min(t / RAMP_UP_TIME, 1.0))

    return controller


def climb(
    robot: Robot,
    library: dict[str, PartBase],
    scenario: Scenario,
    angle: float,
    base_dir: Path | None = None,
    scenario_dir: Path | None = None,
) -> tuple[bool, Trace, Compiled]:
    """Simula a subida a partir do repouso. Sobe se, no trecho final, a velocidade
    media morro acima e pelo menos MIN_WHEEL_SPEED * raio da roda e o robo continua
    de pe (o "para cima" dele a menos de 60 graus da normal da rampa)."""
    compiled = compile_robot(
        robot,
        library,
        with_angle(scenario, angle),
        base_dir=base_dir,
        scenario_dir=scenario_dir,
    )
    trace = run(compiled, full_throttle(len(compiled.motors)), RUN_TIME)
    window = trace.time >= RUN_TIME - AVERAGE_WINDOW
    radius = _wheel_radius(compiled)
    speed_ok = trace.uphill_velocity[window].mean() >= MIN_WHEEL_SPEED * radius
    upright = trace.up_alignment.min() > 0.5
    return bool(speed_ok and upright), trace, compiled


def max_incline_sim(
    robot: Robot,
    library: dict[str, PartBase],
    scenario: Scenario,
    *,
    lo: float = 0.0,
    hi: float = math.radians(85),
    tolerance: float = 1e-3,
    base_dir: Path | None = None,
    scenario_dir: Path | None = None,
) -> float:
    """Maior angulo (rad) em que o robo sobe, por bissecao entre `lo` e `hi`.

    RuntimeError se o limite nao esta na faixa: nao sobe em `lo`, ou ainda sobe em
    `hi`. Sem conferir `hi` a bissecao convergiria para ele e devolveria o teto da
    busca como se fosse o limite do robo."""

    def climbs(angle: float) -> bool:
        return climb(robot, library, scenario, angle, base_dir, scenario_dir)[0]

    if not climbs(lo):
        raise RuntimeError("o robô não sobe nem no ângulo inicial da busca")
    top = hi
    while hi - lo > tolerance:
        mid = (lo + hi) / 2
        if climbs(mid):
            lo = mid
        else:
            hi = mid
    if hi == top and climbs(top):
        raise RuntimeError("o robô ainda sobe no ângulo final da busca; o limite está acima dele")
    return lo


class WheelOffGround(ValueError):
    """Ha roda acionada fora do chao: a estatica de dois eixos apoiados nao vale."""


class NotTwoAxles(ValueError):
    """As rodas com motor nao formam dois eixos: a conta de veiculo nao se aplica."""


def _wheel_radius(compiled: Compiled) -> float:
    radii = set()
    bodies = {b.name: b for b in compiled.robot.bodies}
    for slot in compiled.motors:
        g = bodies[slot.wheel_body].geometry
        if not isinstance(g, Cylinder | Sphere):
            raise ValueError(f"roda '{slot.wheel_body}' precisa ser cilindro ou esfera")
        radii.add(round(g.radius, 9))
    if len(radii) != 1:
        raise ValueError("o calculo analitico supoe rodas de mesmo raio")
    return radii.pop()


def vehicle_case(compiled: Compiled) -> VehicleCase:
    """Monta o caso analitico a partir do modelo compilado.

    Massa e centro de massa saem do modelo MuJoCo (soma das massas e media
    ponderada das posicoes, sem dinamica). As constantes eletricas saem das pecas.
    Supoe dois eixos, motores iguais, drivers iguais e todas as rodas no chao.
    """
    if compiled.robot.tracks:
        raise NotTwoAxles("o robô anda sobre esteiras")
    model = compiled.model
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, compiled.root_body)
    # Volta para o referencial do robo (z = 0 no chao, x para a frente).
    to_robot = compiled.world_rotation.T
    com = to_robot @ data.subtree_com[root] - np.array([0.0, 0.0, SPAWN_CLEARANCE])
    mass = float(model.body_subtreemass[root])

    radius = _wheel_radius(compiled)
    xs, bottoms = [], []
    for slot in compiled.motors:
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, slot.wheel_body)
        center = to_robot @ data.xpos[body] - np.array([0.0, 0.0, SPAWN_CLEARANCE])
        xs.append(float(center[0]))
        bottoms.append(float(center[2]) - radius)
    if max(bottoms) - min(bottoms) > WHEEL_HEIGHT_TOLERANCE:
        raise WheelOffGround(
            "o cálculo analítico supõe todas as rodas no chão, e há roda "
            f"{(max(bottoms) - min(bottoms)) * 1000:.1f} mm acima das outras"
        )
    ground = min(bottoms)
    rear_x, front_x = min(xs), max(xs)
    if front_x - rear_x < 1e-6:
        raise NotTwoAxles("o robô tem motor em um eixo só")
    rear = sum(1 for x in xs if abs(x - rear_x) < 1e-6)
    front = sum(1 for x in xs if abs(x - front_x) < 1e-6)
    if rear + front != len(xs):
        raise NotTwoAxles("o robô tem motor em mais de dois eixos")

    parts = {slot.part.id for slot in compiled.motors} | {
        slot.driver_part.id for slot in compiled.motors
    }
    if len(parts) != 2:
        raise ValueError("o calculo analitico supoe motores iguais e drivers iguais")
    k = derive_motor_constants(compiled.motors[0].part)
    driver = compiled.motors[0].driver_part
    if driver.on_resistance is None:
        raise ValueError("o calculo analitico supoe driver com on_resistance")
    battery = battery_model(compiled.battery)
    return VehicleCase(
        mass=mass,
        gravity=compiled.scenario.gravity,
        wheel_radius=radius,
        wheelbase=front_x - rear_x,
        com_from_rear=float(com[0]) - rear_x,
        com_height=float(com[2]) - ground,
        friction=compiled.friction,
        motors_front=front,
        motors_rear=rear,
        total_resistance=k.resistance + driver.on_resistance.si,
        kt=k.kt,
        ke=k.ke,
        no_load_current=k.no_load_current,
        current_limit=driver.peak_current.si,
        open_circuit_voltage=battery.voc(0.0),
        battery_resistance=battery.internal_resistance,
        min_wheel_speed=MIN_WHEEL_SPEED,
    )


def lateral_support(compiled: Compiled) -> float:
    """Menor distancia (m) entre o centro de massa e a linha de apoio de um dos lados:
    a reta que liga a roda mais externa do eixo traseiro a do dianteiro. O robo tomba
    girando em torno dessa reta, entao vale a distancia perpendicular a ela (num
    triciclo ela e bem menor que a meia bitola). Considera o apoio no plano medio de
    cada roda (ignora a largura da banda). Supoe dois eixos, como `vehicle_case`."""
    model = compiled.model
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, compiled.root_body)
    to_robot = compiled.world_rotation.T
    com = (to_robot @ data.subtree_com[root])[:2]
    wheels = []
    for slot in compiled.motors:
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, slot.wheel_body)
        wheels.append((to_robot @ data.xpos[body])[:2])
    middle = (min(p[0] for p in wheels) + max(p[0] for p in wheels)) / 2
    rear = [p for p in wheels if p[0] <= middle]
    front = [p for p in wheels if p[0] > middle]
    distances = []
    for side in (1.0, -1.0):
        a = max(rear, key=lambda p: side * p[1])
        b = max(front, key=lambda p: side * p[1])
        along = (b - a) / np.linalg.norm(b - a)
        # Componente de (a - com) na normal a reta que aponta para fora desse lado.
        distances.append(side * float((a - com) @ np.array([-along[1], along[0]])))
    return min(distances)
