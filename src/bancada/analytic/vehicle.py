"""Regime permanente de um veiculo de rodas: velocidade em rampa, travamento e
autonomia. Mesmo modelo eletrico de power/bus.py e mesma estatica de
analytic/incline.py, resolvidos em forma fechada.

Subindo uma rampa de angulo th em velocidade constante, com n motores iguais e
ciclo de trabalho d:

  forca por roda:    F = m * g * sen(th) / n            (sem resistencia ao rolamento)
  torque por roda:   tau = F * r
  corrente:          I = I0 + tau / Kt                  (tau = Kt * (I - I0))
  barramento:        V_bus = Voc - R_int * n * d * I    (corrente da bateria = d * I por motor)
  velocidade:        w = (d * V_bus - Rt * I) / Ke      (malha do motor)

Nao ha iteracao: a corrente sai da carga, e a velocidade sai da corrente.

So existe esse regime se o robo de fato sobe. `cruise` confere, pela estatica de
analytic/incline.py, que os dois eixos estao apoiados e que o atrito disponivel
(com o torque que os motores conseguem dar) segura a componente do peso.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from bancada.analytic.incline import VehicleCase


def _no_grip(case: VehicleCase, slope: float, duty: float, voc: float) -> str:
    """Por que o robo nao se sustenta na rampa, ou "" se ele se sustenta.

    Tombamento: carga negativa em um dos eixos (o centro de massa saiu de entre os
    contatos). Tracao: a soma por eixo de min(forca dos motores, mu * N) nao chega a
    m * g * sen(th). A forca dos motores e a de velocidade quase nula, a maior que
    eles dao: I = d * Voc / (Rt + n * R_int * d^2), da malha do motor com w = 0 e
    V_bus = Voc - R_int * n * d * I, limitada pelo driver.
    """
    n = case.motors_front + case.motors_rear
    w = case.mass * case.gravity
    front = w * (case.com_from_rear * math.cos(slope) - case.com_height * math.sin(slope))
    front /= case.wheelbase
    rear = w * math.cos(slope) - front
    if front < 0 or rear < 0:
        return "tombamento"
    current = duty * voc / (case.total_resistance + n * case.battery_resistance * duty**2)
    force = case.kt * (min(current, case.current_limit) - case.no_load_current) / case.wheel_radius
    grip = min(case.motors_front * force, case.friction * front) + min(
        case.motors_rear * force, case.friction * rear
    )
    if case.friction <= 0 or grip < w * math.sin(slope):
        return "sem tracao"
    return ""


@dataclass(frozen=True)
class Cruise:
    # Falso se o motor nao vence a carga, o driver limita antes, as rodas patinam sem
    # subir ou o robo tomba.
    feasible: bool
    speed: float  # m/s
    wheel_speed: float  # rad/s
    wheel_torque: float  # N*m por roda
    motor_current: float  # A por motor
    bus_voltage: float  # V
    battery_current: float  # A
    reason: str = ""


def cruise(
    case: VehicleCase, slope: float, *, duty: float = 1.0, voc: float | None = None
) -> Cruise:
    if slope < 0:
        # Descendo, a carga empurra o motor e a perda da reducao muda de lado
        # (power/bus.py). Esta conta so tem o sentido em que o motor empurra.
        raise ValueError(
            "o cálculo analítico não modela a descida; use inclinação de 0° para cima, ou a "
            "simulação"
        )
    n = case.motors_front + case.motors_rear
    voc = case.open_circuit_voltage if voc is None else voc
    torque = case.mass * case.gravity * math.sin(slope) * case.wheel_radius / n
    current = case.no_load_current + torque / case.kt
    v_bus = voc - case.battery_resistance * n * duty * current
    omega = (duty * v_bus - case.total_resistance * current) / case.ke
    battery = n * duty * current
    if current > case.current_limit:
        return Cruise(
            False, 0.0, 0.0, torque, current, v_bus, battery, "limite de corrente do driver"
        )
    if omega <= 0:
        return Cruise(False, 0.0, 0.0, torque, current, v_bus, battery, "motor nao vence a carga")
    why = _no_grip(case, slope, duty, voc)
    if why:
        return Cruise(False, 0.0, 0.0, torque, current, v_bus, battery, why)
    return Cruise(True, omega * case.wheel_radius, omega, torque, current, v_bus, battery)


@dataclass(frozen=True)
class Stall:
    unlimited_current: float  # A por motor, se o driver nao limitasse
    motor_current: float  # A por motor, com o limite do driver
    battery_current: float  # A
    bus_voltage: float  # V


def stall(case: VehicleCase, *, voc: float | None = None) -> Stall:
    """Todos os motores travados com ciclo de trabalho 1: o pior caso de corrente.

    Com w = 0 a malha do motor da I = V_bus / Rt, e o barramento da
    V_bus = Voc - R_int * n * I. Juntando: I = Voc / (Rt + n * R_int).
    Se isso passa do limite do driver, a corrente fica no limite.
    """
    n = case.motors_front + case.motors_rear
    voc = case.open_circuit_voltage if voc is None else voc
    unlimited = voc / (case.total_resistance + n * case.battery_resistance)
    current = min(unlimited, case.current_limit)
    battery = n * current
    return Stall(unlimited, current, battery, voc - case.battery_resistance * battery)


def axle_slip_ratio(case: VehicleCase, slope: float) -> tuple[float, float, str]:
    """Quanto atrito sobra no eixo mais perto de patinar, subindo em regime.

    Em regime, sem patinar, todas as rodas giram na mesma velocidade, logo todos os
    motores (iguais) puxam a mesma corrente e entregam a mesma forca
    F = m * g * sen(th) / n. Um eixo patina quando a forca que os motores dele
    pedem passa do atrito disponivel nele, mu * N_eixo (cargas por eixo em
    analytic/incline.py). O eixo dianteiro, aliviado pela rampa, patina antes de o
    robo deixar de subir. Devolve (atrito disponivel, forca pedida, eixo), do eixo
    com a menor razao.
    """
    n = case.motors_front + case.motors_rear
    force = case.mass * case.gravity * math.sin(slope) / n
    w = case.mass * case.gravity
    front = max(
        w
        * (case.com_from_rear * math.cos(slope) - case.com_height * math.sin(slope))
        / case.wheelbase,
        0.0,
    )
    rear = w * math.cos(slope) - front
    axles = [
        (case.friction * front, case.motors_front * force, "dianteiro"),
        (case.friction * rear, case.motors_rear * force, "traseiro"),
    ]
    axles = [a for a in axles if a[1] > 0]
    if not axles:
        return math.inf, 0.0, ""
    return min(axles, key=lambda a: a[0] / a[1])


def winding_rise(resistance: float, thermal_resistance: float, current: float, alpha: float):
    """Elevacao de temperatura do enrolamento em regime, com corrente constante.

    Equilibrio do no termico: dT = Rth * P, com P = R0 * (1 + alpha * dT) * I^2
    (a resistencia do cobre sobe com a temperatura; referencia = ambiente).
    Resolvendo: dT = Rth * R0 * I^2 / (1 - Rth * R0 * I^2 * alpha).
    Se o denominador nao e positivo, nao ha equilibrio (disparada termica) e a
    funcao devolve infinito.
    """
    base = thermal_resistance * resistance * current**2
    denominator = 1 - base * alpha
    return base / denominator if denominator > 0 else math.inf


@dataclass(frozen=True)
class Autonomy:
    time: float  # s
    distance: float  # m
    ended_by: str  # "fim da carga" ou o motivo de ter parado antes


def autonomy(
    case: VehicleCase,
    slope: float,
    *,
    capacity: float,
    voc_of_fraction,
    min_bus_voltage: float,
    duty: float = 1.0,
    steps: int = 200,
) -> Autonomy:
    """Tempo e distancia ate a bateria acabar, andando na rampa.

    Integra em carga consumida: num intervalo dq a corrente da bateria e quase
    constante, entao dt = dq / I_bat e dx = v * dt. A tensao em aberto cai com a
    carga, e com ela a velocidade. Para antes do fim da carga se o barramento
    cair abaixo de min_bus_voltage ou se o robo deixar de vencer a carga.
    capacity em coulomb. Sem consumo nenhum (piso plano e motor sem corrente em
    vazio) o modelo nao tem autonomia: tempo e distancia saem nan.
    """
    dq = capacity / steps
    time = distance = 0.0
    for k in range(steps):
        state = cruise(case, slope, duty=duty, voc=voc_of_fraction((k + 0.5) / steps))
        if not state.feasible:
            return Autonomy(time, distance, state.reason)
        if state.bus_voltage < min_bus_voltage:
            return Autonomy(time, distance, "barramento abaixo do minimo")
        if state.battery_current <= 0:
            return Autonomy(math.nan, math.nan, "sem consumo")
        dt = dq / state.battery_current
        time += dt
        distance += state.speed * dt
    return Autonomy(time, distance, "fim da carga")
