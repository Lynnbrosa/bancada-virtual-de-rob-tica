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
) -> tuple[bool, Trace, Compiled]:
    """Simula a subida a partir do repouso. Sobe se, no trecho final, a velocidade
    media morro acima e pelo menos MIN_WHEEL_SPEED * raio da roda e o robo continua
    de pe (o "para cima" dele a menos de 60 graus da normal da rampa)."""
    compiled = compile_robot(robot, library, with_angle(scenario, angle), base_dir=base_dir)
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
) -> float:
    """Maior angulo (rad) em que o robo sobe, por bissecao."""
    if not climb(robot, library, scenario, lo, base_dir)[0]:
        raise RuntimeError("o robo nao sobe nem no angulo inicial")
    while hi - lo > tolerance:
        mid = (lo + hi) / 2
        if climb(robot, library, scenario, mid, base_dir)[0]:
            lo = mid
        else:
            hi = mid
    return lo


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
    Supoe dois eixos, motores iguais e drivers iguais.
    """
    model = compiled.model
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, compiled.root_body)
    # Volta para o referencial do robo (z = 0 no chao, x para a frente).
    to_robot = compiled.world_rotation.T
    com = to_robot @ data.subtree_com[root] - np.array([0.0, 0.0, SPAWN_CLEARANCE])
    mass = float(model.body_subtreemass[root])

    xs = []
    for slot in compiled.motors:
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, slot.wheel_body)
        xs.append(float((to_robot @ data.xpos[body])[0]))
    rear_x, front_x = min(xs), max(xs)
    if front_x - rear_x < 1e-6:
        raise ValueError("o calculo analitico precisa de dois eixos")
    rear = sum(1 for x in xs if abs(x - rear_x) < 1e-6)
    front = sum(1 for x in xs if abs(x - front_x) < 1e-6)
    if rear + front != len(xs):
        raise ValueError("o calculo analitico supoe exatamente dois eixos")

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
        wheel_radius=_wheel_radius(compiled),
        wheelbase=front_x - rear_x,
        com_from_rear=float(com[0]) - rear_x,
        com_height=float(com[2]),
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
    """Menor distancia lateral (m) entre o centro de massa e a linha de apoio das
    rodas de um dos lados. Considera o apoio no plano medio de cada roda (ignora a
    largura da banda)."""
    model = compiled.model
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, compiled.root_body)
    to_robot = compiled.world_rotation.T
    com_y = float((to_robot @ data.subtree_com[root])[1])
    ys = []
    for slot in compiled.motors:
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, slot.wheel_body)
        ys.append(float((to_robot @ data.xpos[body])[1]))
    return min(max(ys) - com_y, com_y - min(ys))
