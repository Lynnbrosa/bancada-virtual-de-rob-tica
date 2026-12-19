"""Resposta ao degrau de um motor girando livre: sistema de primeira ordem com atraso.

Com a roda sem carga externa, cada motor obedece a (modelo de power/motor.py e
power/bus.py, indutancia desprezada):

    J * dw/dt = Kt * (I - I0)
    I = (d * Voc - Vd - Ke * w) / R_ef
    R_ef = R_motor + R_driver + R_bateria * n * d^2

R_ef inclui a queda da bateria: n motores iguais com o mesmo ciclo de trabalho d
tiram n * d * I da bateria, e essa queda volta para cada motor multiplicada por d.
Substituindo, sai uma equacao linear de primeira ordem:

    tau * dw/dt + w = w_final
    tau     = J * R_ef / (Kt * Ke)
    w_final = (d * Voc - Vd - R_ef * I0) / Ke

(escrito para d > 0; para d < 0 o atrito e a queda do driver trocam de sinal e a
velocidade final e a mesma, com o sinal trocado).

cuja resposta a um degrau aplicado no instante `delay` e (Ogata, "Modern Control
Engineering", cap. 5, resposta de sistemas de primeira ordem):

    w(t) = w_final * (1 - exp(-(t - delay) / tau))      para t >= delay
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from bancada.power.battery import battery_model
from bancada.power.motor import derive_motor_constants
from bancada.robot.compile import Compiled


@dataclass(frozen=True)
class FirstOrder:
    time_constant: float  # s
    final_speed: float  # rad/s

    def response(self, time: np.ndarray, delay: float) -> np.ndarray:
        elapsed = np.clip(np.asarray(time, dtype=float) - delay, 0.0, None)
        return self.final_speed * (1.0 - np.exp(-elapsed / self.time_constant))


def joint_inertia(compiled: Compiled, motor: int = 0) -> float:
    """Inercia vista pela junta do motor (kg*m^2): rotor refletido mais a roda.

    E o termo da diagonal da matriz de inercia do MuJoCo para aquele grau de
    liberdade, que ja soma o `armature` (rotor) a inercia do corpo em torno do eixo.
    """
    model = compiled.model
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # M * e_dof devolve a coluna da matriz de inercia; o elemento `dof` e a diagonal.
    dof = compiled.motors[motor].dof
    unit = np.zeros(model.nv)
    unit[dof] = 1.0
    column = np.zeros(model.nv)
    mujoco.mj_mulM(model, data, column, unit)
    return float(column[dof])


def free_spin(compiled: Compiled, duty: float) -> FirstOrder:
    """Primeira ordem do motor 0 com todos os motores recebendo o mesmo `duty`,
    rodas sem carga externa e bateria com carga completa."""
    slot = compiled.motors[0]
    k = derive_motor_constants(slot.part)
    driver = slot.driver_part
    r_driver = driver.on_resistance.si if driver.on_resistance else 0.0
    v_drop = driver.voltage_drop.si if driver.voltage_drop else 0.0
    battery = battery_model(compiled.battery)
    n = len(compiled.motors)
    r_eff = k.resistance + r_driver + battery.internal_resistance * n * duty**2
    tau = joint_inertia(compiled) * r_eff / (k.kt * k.ke)
    size = abs(duty)
    final = (size * battery.voc(0.0) - v_drop - r_eff * k.no_load_current) / k.ke
    final = math.copysign(max(final, 0.0), duty)  # degrau fraco demais nao vence o atrito
    return FirstOrder(time_constant=tau, final_speed=final)
