"""Inclinacao maxima de um veiculo de rodas, por calculo analitico.

E a referencia independente contra a qual a simulacao e testada (criterio de
pronto da Fase 1). Nao usa o MuJoCo: so estatica do corpo rigido e o modelo
eletrico em regime.

Geometria, no plano lateral do veiculo sobre a rampa de angulo th:
  eixo traseiro em x = 0, eixo dianteiro em x = L (ao longo da rampa),
  centro de massa em x = b e altura h (perpendicular a rampa).

Equilibrio de momentos em torno do contato traseiro (Gillespie, "Fundamentals
of Vehicle Dynamics", cap. 1, cargas por eixo em rampa), em velocidade constante:

  N_diant = m * g * (b * cos(th) - h * sin(th)) / L
  N_tras  = m * g * cos(th) - N_diant

Tres limites:

1. Tombamento: N_diant = 0  ->  tan(th) = b / h.

2. Tracao: a forca de atrito disponivel em cada eixo e mu * N_eixo. Com tracao
   em todas as rodas e torque sobrando, a soma e mu * m * g * cos(th), e o
   limite e tan(th) = mu.

3. Torque: em regime, na velocidade minima w_c que define "subir", cada motor
   entrega tau = Kt * (I - I0), com I vindo do barramento com a bateria afundada.
   Para n motores iguais com ciclo de trabalho 1 (ver power/bus.py):
     V_bus = (Voc + R_int * n * Ke * w_c / Rt) / (1 + R_int * n / Rt)
     I     = (V_bus - Ke * w_c) / Rt,  limitado a I_lim
   Forca por roda = tau / r.

A capacidade de tracao do veiculo no angulo th e, por eixo, o menor entre o que
os motores do eixo entregam e o atrito disponivel no eixo:
   F(th) = soma_eixos min(n_eixo * tau / r, mu * N_eixo(th))
e o veiculo sobe se F(th) >= m * g * sin(th). O angulo maximo e a raiz dessa
igualdade, limitada pelo tombamento.

Aproximacao declarada: a corrente e calculada com todos os motores em w_c. Se
um eixo patina, as rodas dele giram mais rapido e puxam menos corrente, o que
sobe um pouco a tensao do barramento para o outro eixo; o calculo ignora esse
ganho (erro para o lado conservador). Nos tres regimes puros (so tracao, so
torque, so tombamento) o calculo e exato.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class VehicleCase:
    mass: float  # kg
    gravity: float  # m/s^2
    wheel_radius: float  # m
    wheelbase: float  # m (L)
    com_from_rear: float  # m (b)
    com_height: float  # m (h)
    friction: float  # coeficiente de atrito roda-chao
    motors_front: int
    motors_rear: int
    # Motor (no eixo de saida) e eletrica.
    total_resistance: float  # ohm: motor + driver
    kt: float
    ke: float
    no_load_current: float  # A
    current_limit: float  # A
    open_circuit_voltage: float  # V
    battery_resistance: float  # ohm
    # Velocidade minima da roda (rad/s) que conta como "subindo".
    min_wheel_speed: float


@dataclass(frozen=True)
class InclineLimits:
    angle: float  # rad: a inclinacao maxima
    binding: str  # "tracao", "torque" ou "tombamento"
    tipping_angle: float
    traction_angle: float  # atan(mu): limite de tracao com torque sobrando
    torque_angle: float  # limite de torque com atrito sobrando (pi/2 se sobra torque)
    motor_current: float  # A por motor em w_c
    bus_voltage: float  # V em w_c
    wheel_force: float  # N por roda em w_c


def _wheel_force(case: VehicleCase) -> tuple[float, float, float]:
    n = case.motors_front + case.motors_rear
    rt, r_int, back = case.total_resistance, case.battery_resistance, case.ke * case.min_wheel_speed
    v_bus = (case.open_circuit_voltage + r_int * n * back / rt) / (1 + r_int * n / rt)
    current = (v_bus - back) / rt
    if current > case.current_limit:
        current = case.current_limit
        v_bus = case.open_circuit_voltage - r_int * n * current
    torque = case.kt * (current - case.no_load_current)
    return torque / case.wheel_radius, current, v_bus


def _axle_loads(case: VehicleCase, th: float) -> tuple[float, float]:
    w = case.mass * case.gravity
    front = w * (case.com_from_rear * math.cos(th) - case.com_height * math.sin(th))
    front = max(front / case.wheelbase, 0.0)
    return front, w * math.cos(th) - front


def _surplus(case: VehicleCase, th: float, force: float) -> float:
    """Capacidade de tracao menos a componente do peso ao longo da rampa."""
    n_front, n_rear = _axle_loads(case, th)
    capacity = min(case.motors_front * force, case.friction * n_front) + min(
        case.motors_rear * force, case.friction * n_rear
    )
    return capacity - case.mass * case.gravity * math.sin(th)


def max_incline(case: VehicleCase) -> InclineLimits:
    force, current, v_bus = _wheel_force(case)
    n = case.motors_front + case.motors_rear
    tipping = math.atan2(case.com_from_rear, case.com_height)
    traction = math.atan(case.friction)
    ratio = n * force / (case.mass * case.gravity)
    # Forca negativa: o motor nao vence nem o proprio atrito, e o limite de torque e zero.
    torque = math.asin(max(ratio, 0.0)) if ratio < 1 else math.pi / 2

    lo, hi = 0.0, tipping
    if _surplus(case, hi, force) >= 0:
        angle, binding = tipping, "tombamento"
    else:
        for _ in range(60):  # bissecao: o excedente cai com o angulo
            mid = (lo + hi) / 2
            if _surplus(case, mid, force) >= 0:
                lo = mid
            else:
                hi = mid
        angle = lo
        binding = "torque" if torque <= traction else "tracao"
    return InclineLimits(angle, binding, tipping, traction, torque, current, v_bus, force)
