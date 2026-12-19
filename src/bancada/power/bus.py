"""Barramento: bateria, drivers e motores resolvidos juntos, num passo so.

Para cada motor i, com ciclo de trabalho d_i em [-1, 1] (PWM, sinal = sentido):

    tensao media no motor:   d_i * V_bus
    malha do motor:          d_i * V_bus = Rt_i * I_i + Ke_i * w_i + Vd_i * sgn(d_i)
                             Rt_i = R_motor_i + R_driver_i
    corrente tirada da bateria por esse motor:  d_i * I_i
    bateria:                 V_bus = Voc - R_int * (I_fixa + soma_i d_i * I_i)

A corrente da bateria e d_i * I_i, e nao I_i, porque a ponte H em PWM se comporta
como um conversor abaixador: a corrente do motor so passa pela bateria durante a
fracao d_i do periodo; no resto circula pela ponte (Mohan, Undeland e Robbins,
"Power Electronics", cap. 7, conversor em ponte completa com PWM).

Substituindo I_i na equacao da bateria, o sistema e linear em V_bus:

    V_bus = [Voc - R_int * (I_fixa - soma d_i * (Ke_i * w_i + Vd_i * sgn(d_i)) / Rt_i)]
            / [1 + R_int * soma d_i^2 / Rt_i]

Motor em limite de corrente do driver deixa de ser linear: a corrente dele vira
constante (+-I_lim) e sai das somas. Resolve-se por conjunto ativo: resolve,
marca quem estourou o limite, resolve de novo, ate nao mudar.

Hipotese: indutancia do motor desprezada (corrente em regime a cada passo).
Vale quando o passo de simulacao e bem maior que L / R do motor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BusParams:
    """Parametros por motor (vetores de mesmo tamanho) e do barramento."""

    motor_resistance: np.ndarray  # ohm, ja corrigida pela temperatura
    kt: np.ndarray  # N*m/A
    ke: np.ndarray  # V*s/rad
    driver_resistance: np.ndarray  # ohm (0 se o driver informa queda de tensao)
    driver_voltage_drop: np.ndarray  # V (0 se o driver informa resistencia)
    driver_current_limit: np.ndarray  # A
    battery_resistance: float  # ohm
    fixed_current: float = 0.0  # A, consumo dos eletronicos


@dataclass(frozen=True)
class BusInputs:
    voc: float  # V, tensao em aberto da bateria agora
    duty: np.ndarray  # [-1, 1] por motor
    omega: np.ndarray  # rad/s no eixo de saida, por motor
    enabled: np.ndarray  # bool por motor; False = ponte desligada, motor solto


@dataclass(frozen=True)
class BusSolution:
    bus_voltage: float  # V
    battery_current: float  # A
    motor_current: np.ndarray  # A
    current_limited: np.ndarray  # bool
    # Torque eletromagnetico Kt * I (N*m). O atrito (Kt * I0) nao esta descontado:
    # quem o aplica e a fisica, como atrito seco na junta.
    em_torque: np.ndarray
    # Linearizacao em torno da velocidade atual: em_torque = torque_at_rest - damping * w.
    # A fisica integra o termo de amortecimento de forma implicita.
    torque_at_rest: np.ndarray
    damping: np.ndarray


def solve_bus(params: BusParams, inputs: BusInputs) -> BusSolution:
    d = np.clip(np.asarray(inputs.duty, dtype=float), -1.0, 1.0)
    w = np.asarray(inputs.omega, dtype=float)
    on = np.asarray(inputs.enabled, dtype=bool)
    d = np.where(on, d, 0.0)

    rt = params.motor_resistance + params.driver_resistance
    back = params.ke * w + params.driver_voltage_drop * np.sign(d)
    r_int = params.battery_resistance
    i_lim = params.driver_current_limit

    clamped = np.zeros(d.shape, dtype=bool)
    i_clamp = np.zeros(d.shape)
    # Cada volta so pode acrescentar motores ao conjunto limitado, entao termina
    # em no maximo n + 1 voltas.
    for _ in range(d.size + 1):
        free = on & ~clamped
        num = inputs.voc - r_int * (
            params.fixed_current
            - np.sum(d[free] * back[free] / rt[free])
            + np.sum(d[clamped] * i_clamp[clamped])
        )
        den = 1.0 + r_int * np.sum(d[free] ** 2 / rt[free])
        v_bus = num / den
        current = np.where(free, (d * v_bus - back) / rt, 0.0)
        current = np.where(clamped, i_clamp, current)
        over = free & (np.abs(current) > i_lim)
        if not over.any():
            break
        clamped = clamped | over
        i_clamp = np.where(over, np.sign(current) * i_lim, i_clamp)

    free = on & ~clamped
    battery_current = params.fixed_current + float(np.sum(d * current))
    damping = np.where(free, params.kt * params.ke / rt, 0.0)
    em_torque = params.kt * current
    torque_at_rest = np.where(free, em_torque + damping * w, em_torque)
    return BusSolution(
        bus_voltage=float(v_bus),
        battery_current=battery_current,
        motor_current=current,
        current_limited=clamped,
        em_torque=em_torque,
        torque_at_rest=torque_at_rest,
        damping=damping,
    )
