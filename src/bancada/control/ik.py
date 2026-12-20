"""Cinematica inversa de bracos seriais por minimos quadrados amortecidos,
sobre o jacobiano do MuJoCo.

A cada iteracao, com e = alvo - posicao do efetuador e J o jacobiano de
posicao (3 x n, de mujoco.mj_jacSite):

    dq = J^T (J J^T + lambda^2 I)^-1 e

que minimiza |J dq - e|^2 + lambda^2 |dq|^2 (Wampler, "Manipulator inverse
kinematic solutions based on vector formulations and damped least-squares
methods", IEEE Trans. SMC, 1986; Nakamura e Hanafusa, 1986; revisao em Buss,
"Introduction to Inverse Kinematics with Jacobian Transpose, Pseudoinverse and
Damped Least Squares methods", 2004). O amortecimento lambda mantem o passo
limitado perto de singularidades (braco esticado), onde a pseudoinversa
explode; o preco e convergir mais devagar ali.

So posicao (3 graus de liberdade da tarefa); orientacao nao entra. Limites de
junta sao respeitados por corte depois de cada passo, quando a junta os tem.
Para alvo fora do alcance o metodo para no ponto mais proximo e devolve
converged=False com o erro que sobrou.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class IKResult:
    qpos: np.ndarray  # configuracao encontrada (vetor qpos completo do modelo)
    error: float  # distancia que sobrou entre o efetuador e o alvo (m)
    iterations: int
    converged: bool


def solve_ik(
    model: mujoco.MjModel,
    site: str,
    target: np.ndarray,
    *,
    qpos0: np.ndarray | None = None,
    joints: list[str] | None = None,
    damping: float = 0.05,
    tolerance: float = 1e-6,
    max_iterations: int = 500,
    max_step: float = 0.2,
) -> IKResult:
    """Leva o `site` do modelo ate `target` (3,), no mundo.

    `joints`: as juntas que podem mexer (hinge ou slide); padrao, todas as do
    modelo. `damping` e o lambda da formula, na unidade do jacobiano (m/rad para
    juntas de rotacao). `max_step` limita a maior variacao de junta por iteracao
    (rad ou m), para a linearizacao valer.
    """
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site)
    if site_id < 0:
        raise ValueError(f"site '{site}' não existe no modelo")
    if joints is None:
        joint_ids = list(range(model.njnt))
    else:
        joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joints]
        if min(joint_ids) < 0:
            raise ValueError("junta inexistente em `joints`")
    for j in joint_ids:
        # int(): no Linux o enum do pybind nao compara igual ao inteiro do numpy.
        if int(model.jnt_type[j]) not in (
            int(mujoco.mjtJoint.mjJNT_HINGE),
            int(mujoco.mjtJoint.mjJNT_SLIDE),
        ):
            raise ValueError("a cinemática inversa só aceita juntas hinge e slide")
    dofs = np.array([model.jnt_dofadr[j] for j in joint_ids])
    qadr = np.array([model.jnt_qposadr[j] for j in joint_ids])
    limited = np.array([bool(model.jnt_limited[j]) for j in joint_ids])
    lower = np.array([model.jnt_range[j, 0] for j in joint_ids])
    upper = np.array([model.jnt_range[j, 1] for j in joint_ids])

    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0 if qpos0 is None else qpos0
    target = np.asarray(target, dtype=float)
    jac = np.zeros((3, model.nv))
    error = np.inf
    for iteration in range(max_iterations + 1):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        delta = target - data.site_xpos[site_id]
        error = float(np.linalg.norm(delta))
        if error < tolerance or iteration == max_iterations:
            break
        mujoco.mj_jacSite(model, data, jac, None, site_id)
        j = jac[:, dofs]
        step = j.T @ np.linalg.solve(j @ j.T + damping**2 * np.eye(3), delta)
        biggest = float(np.abs(step).max())
        if biggest > max_step:
            step *= max_step / biggest
        q = data.qpos[qadr] + step
        data.qpos[qadr] = np.where(limited, np.clip(q, lower, upper), q)
    return IKResult(
        qpos=data.qpos.copy(), error=error, iterations=iteration, converged=error < tolerance
    )
