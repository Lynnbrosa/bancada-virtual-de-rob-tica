"""Helice em aguas abertas: empuxo e torque num corpo girado por uma junta.

Modelo (definicao dos coeficientes de helice em aguas abertas; por exemplo
MIT OpenCourseWare 2.611, "Propeller testing"):

    T = K_T(J) * rho * n * |n| * D^4
    Q = K_Q(J) * rho * n * |n| * D^5
    J = V_a / (n * D)

com n em rotacoes por segundo, D o diametro e V_a a velocidade com que o centro
da helice avanca na agua, no sentido em que ela empurra. K_T e K_Q caem com J.
Aqui a queda e uma reta, do valor em J = 0 (tracao estatica) ate zero no avanco
informado (`thrust_zero_advance`, `torque_zero_advance`). Sem esse avanco o
coeficiente fica constante, o que so vale com a helice parada na agua (J perto de
0): num robo andando, o empuxo sairia maior que o real.

Fora da faixa 0 <= J <= avanco de empuxo nulo nao ha dado: J negativo (agua vindo
por tras) usa o valor de J = 0, e acima do avanco nulo o coeficiente fica em zero
(a helice arrastada pela agua, como turbina ou freio, nao e modelada).

Sinais. `a` e o eixo da junta, n > 0 pela regra da mao direita em torno de `a`.
Uma rosca direita girando com n > 0 avanca no sentido de +a: empuxo em +a. A mao
esquerda empurra em -a. O torque da agua sobre a helice e sempre contra o giro, nas
duas maos; a reacao chega ao casco pelo motor, pela junta, sem conta extra.

So ha forca com o disco inteiro abaixo da linha d'agua. Disco cortando a
superficie puxa ar e nao tem modelo aqui: a forca e zero.

O que NAO e modelado: parede do cano perto das pas (duto), esteira do casco na
entrada da helice, interacao entre as duas helices, sustentacao lateral das pas
com escoamento obliquo, cavitacao, queda do coeficiente com Reynolds baixo e massa
de agua arrastada no giro.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class PropellerSpec:
    """Os numeros da helice de um corpo, em SI."""

    body: str
    diameter: float
    kt0: float  # K_T em J = 0
    kq0: float  # K_Q em J = 0
    hand: int  # +1 mao direita, -1 mao esquerda
    jt: float | None = None  # avanco em que o empuxo zera
    jq: float | None = None  # avanco em que o torque zera


@dataclass(frozen=True)
class Propeller:
    """Uma helice ligada ao modelo compilado."""

    spec: PropellerSpec
    body_id: int
    joint_id: int
    dof: int
    # Inercia da helice livre em torno do eixo (corpo mais rotor refletido): usada
    # so na guarda numerica do torque.
    inertia: float


def propeller_specs(robot) -> list[PropellerSpec]:
    """As helices do robo (campo opcional `propeller` de cada corpo)."""
    found = []
    for body in robot.bodies:
        p = getattr(body, "propeller", None)
        if p is None:
            continue
        found.append(
            PropellerSpec(
                body=body.name,
                diameter=p.diameter,
                kt0=p.thrust_coefficient.si,
                kq0=p.torque_coefficient.si,
                hand=1 if p.hand == "right" else -1,
                jt=p.thrust_zero_advance.si if p.thrust_zero_advance is not None else None,
                jq=p.torque_zero_advance.si if p.torque_zero_advance is not None else None,
            )
        )
    return found


def bind(specs: list[PropellerSpec], model: mujoco.MjModel) -> list[Propeller]:
    """Acha no modelo o corpo e a junta de rotacao de cada helice."""
    out = []
    for spec in specs:
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, spec.body)
        joint = int(model.body_jntadr[body]) if body >= 0 else -1
        if joint < 0 or int(model.jnt_type[joint]) != int(mujoco.mjtJoint.mjJNT_HINGE):
            raise ValueError(
                f"hélice no corpo '{spec.body}': o corpo precisa ser filho de uma junta "
                "de rotação (hinge), que é o eixo da hélice"
            )
        dof = int(model.jnt_dofadr[joint])
        # Momento em torno do eixo da junta: u' I u, com u no referencial principal.
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, model.body_iquat[body])
        u = rot.reshape(3, 3).T @ model.jnt_axis[joint]
        inertia = float(u**2 @ model.body_inertia[body]) + float(model.dof_armature[dof])
        out.append(Propeller(spec, body, joint, dof, inertia))
    return out


def coefficient(k0: float, zero_advance: float | None, advance: float) -> float:
    """Reta K(J) = K0 * (1 - J / J_zero), limitada a faixa em que vale."""
    if zero_advance is None:
        return k0
    return k0 * min(1.0, max(0.0, 1.0 - advance / zero_advance))


def open_water(
    spec: PropellerSpec, density: float, omega: float, speed: float
) -> tuple[float, float]:
    """Empuxo e torque da agua sobre a helice, os dois ao longo de `a` (com sinal).

    `omega` em rad/s em torno de `a`; `speed` e a velocidade do centro da helice em
    relacao a agua, ao longo de `a`, em m/s.
    """
    n = omega / (2 * math.pi)
    if n == 0.0:
        return 0.0, 0.0
    push = spec.hand * math.copysign(1.0, n)  # sentido do empuxo ao longo de a
    advance = push * speed / (abs(n) * spec.diameter)
    kt = coefficient(spec.kt0, spec.jt, advance)
    kq = coefficient(spec.kq0, spec.jq, advance)
    thrust = push * kt * density * n * n * spec.diameter**4
    torque = -kq * density * n * abs(n) * spec.diameter**5
    return thrust, torque


def propeller_wrench(
    prop: Propeller, model: mujoco.MjModel, data: mujoco.MjData, water
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Forca, ponto de aplicacao e torque no mundo, e se o torque foi limitado.

    `water` tem level, density e velocity (physics/fluid.py, WaterParams). Usa xpos,
    xaxis e cvel ja atualizados para o estado atual.
    """
    axis = data.xaxis[prop.joint_id].copy()
    point = data.xanchor[prop.joint_id].copy()
    zero = np.zeros(3)
    # Ponto mais alto do disco: centro mais o raio vezes o seno do angulo do eixo
    # com a vertical.
    top = point[2] + prop.spec.diameter / 2 * math.sqrt(max(0.0, 1.0 - axis[2] ** 2))
    if top > water.level:
        return zero, point, zero, False
    vel = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, prop.body_id, vel, 0)
    speed = float((vel[3:] - water.velocity) @ axis)
    omega = float(data.qvel[prop.dof])
    thrust, torque = open_water(prop.spec, water.density, omega, speed)
    # Guarda numerica, a mesma ideia do arrasto em fluid.py: o torque e quadratico e
    # integrado de forma explicita, entao num passo ele nao pode mais do que parar a
    # helice (|Q| dt <= I |omega|).
    limit = prop.inertia * abs(omega) / float(model.opt.timestep)
    limited = abs(torque) > limit
    if limited:
        torque = math.copysign(limit, torque)
    return thrust * axis, point, torque * axis, limited
