"""Controle de posicao das juntas acionadas, usado pelos exemplos sem rodas
(braco_de_mesa e quadrupede). E codigo de exemplo, nao parte do nucleo.

Um PID por junta (bancada.control.pid.PID, vetorial) transforma o erro de angulo
em ciclo de trabalho do motor, entre -1 e 1. O laco de simulacao
(bancada.sim.run.run) entrega ao controlador so a velocidade das juntas; o angulo
vem do observador, que le data.qpos depois de cada passo. No robo real esse
angulo e a contagem do encoder do motor dividida pela reducao.

A referencia de cada junta vai do angulo inicial ao alvo em linha reta no tempo
`move_time` e depois fica parada. Com move_time = 0 a referencia ja nasce no alvo
(manter a pose).

Os ganhos sao pontos de partida ajustados na simulacao, nao no robo real. A
inercia do rotor do motor nao esta na peca (o compilador usa um valor padrao de
regularizacao), entao o transitorio simulado nao e validado: so a posicao final
em regime e conferida nos testes.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from bancada.control.pid import PID
from bancada.robot.compile import Compiled


@dataclass(frozen=True)
class Gains:
    kp: float  # ciclo de trabalho por rad
    ki: float  # ciclo de trabalho por rad*s
    kd: float  # ciclo de trabalho por rad/s
    # Constante de tempo do filtro da derivada (s).
    derivative_filter: float = 0.005
    # Constante de tempo do retrocalculo do anti-windup (s).
    tracking_time: float = 0.05


class JointPositionControl:
    """Controlador para bancada.sim.run.run: `control` e o Controller e
    `control.watch` e o Observer."""

    def __init__(
        self,
        compiled: Compiled,
        targets: dict[str, float],
        gains: Gains,
        *,
        move_time: float = 0.0,
    ) -> None:
        model = compiled.model
        joints = [slot.joint for slot in compiled.motors]
        missing = sorted(set(joints) - set(targets))
        if missing:
            raise ValueError(f"faltou o alvo das juntas {missing}")
        ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joints]
        self.joints = joints
        self._qadr = np.array([model.jnt_qposadr[i] for i in ids])
        self._dt = float(model.opt.timestep)
        self.start = model.qpos0[self._qadr].copy()
        self.target = np.array([targets[j] for j in joints], dtype=float)
        self.move_time = move_time
        # Ultimo angulo lido pelo observador (o "encoder").
        self.angle = self.start.copy()
        self.pid = PID(
            kp=gains.kp,
            ki=gains.ki,
            kd=gains.kd,
            out_min=-1.0,
            out_max=1.0,
            tracking_time=gains.tracking_time,
            derivative_filter=gains.derivative_filter,
        )

    def reference(self, t: float) -> np.ndarray:
        if self.move_time <= 0 or t >= self.move_time:
            return self.target
        return self.start + (self.target - self.start) * (t / self.move_time)

    def __call__(self, t: float, omega: np.ndarray) -> np.ndarray:
        return self.pid.step(self.reference(t), self.angle, self._dt)

    def watch(self, state, data: mujoco.MjData) -> None:
        self.angle = data.qpos[self._qadr].copy()


def model_with_site(compiled: Compiled, body: str, site: str) -> mujoco.MjModel:
    """O modelo compilado com um site na origem do corpo `body`. O compilador nao
    gera sites, e a cinematica inversa (bancada.control.ik.solve_ik) pede um."""
    spec = mujoco.MjSpec.from_string(compiled.xml)
    target = spec.body(body)
    if target is None:
        raise ValueError(f"corpo '{body}' não existe no modelo")
    target.add_site(name=site)
    return spec.compile()
