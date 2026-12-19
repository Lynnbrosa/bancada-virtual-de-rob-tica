"""Regulador linear quadratico (LQR) em tempo discreto, e o modelo linear do
pendulo invertido sobre carrinho.

Problema: para x[k+1] = A x[k] + B u[k], achar u = -K x que minimiza
soma(x' Q x + u' R u). A solucao (Anderson e Moore, "Optimal Control: Linear
Quadratic Methods", 1990, secao 2.4) e

    K = (R + B' P B)^-1 B' P A

com P a solucao estabilizante da equacao algebrica de Riccati discreta

    P = Q + A' P A - A' P B (R + B' P B)^-1 B' P A

Aqui P sai da iteracao explicita dessa mesma equacao a partir de P = Q (a
recursao de Riccati do problema de horizonte finito, levada ate convergir), que
converge para a solucao estabilizante quando (A, B) e estabilizavel e (A, Q^1/2)
e detectavel (mesmo livro, secao 4.2). Nao usa scipy: o scipy nao e dependencia
do projeto. tests/test_control_lqr.py compara com scipy.linalg quando ele existe.

O modelo linear discreto de um sistema MuJoCo vem de `linearize`, que usa as
diferencas finitas do proprio MuJoCo (mjd_transitionFD): A e B ja incluem o
integrador e o passo do modelo, entao o ganho e projetado para o que de fato
sera simulado.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


class RiccatiError(RuntimeError):
    pass


def solve_discrete_riccati(
    a: np.ndarray,
    b: np.ndarray,
    q: np.ndarray,
    r: np.ndarray,
    *,
    tolerance: float = 1e-10,
    max_iterations: int = 200_000,
) -> np.ndarray:
    """P da equacao de Riccati discreta, pela iteracao do cabecalho."""
    p = q.copy()
    for _ in range(max_iterations):
        bp = b.T @ p
        gain = np.linalg.solve(r + bp @ b, bp @ a)
        new = q + a.T @ p @ a - a.T @ p @ b @ gain
        new = (new + new.T) / 2.0  # tira a assimetria de arredondamento
        if not np.all(np.isfinite(new)):
            break
        change = np.abs(new - p).max()
        p = new
        if change <= tolerance * max(1.0, np.abs(p).max()):
            return p
    raise RiccatiError("a iteração de Riccati não convergiu; confira se o sistema é estabilizável")


@dataclass(frozen=True)
class LQR:
    gain: np.ndarray  # K: u = -K x
    cost: np.ndarray  # P
    poles: np.ndarray  # autovalores de A - B K (estavel: modulo < 1)

    @property
    def stable(self) -> bool:
        return bool(np.abs(self.poles).max() < 1.0)


def dlqr(a: np.ndarray, b: np.ndarray, q: np.ndarray, r: np.ndarray) -> LQR:
    p = solve_discrete_riccati(a, b, q, r)
    bp = b.T @ p
    gain = np.linalg.solve(r + bp @ b, bp @ a)
    return LQR(gain=gain, cost=p, poles=np.linalg.eigvals(a - b @ gain))


def linearize(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
    """A (2 nv x 2 nv) e B (2 nv x nu) do passo do MuJoCo em torno do estado e do
    controle de `data`, por diferencas finitas centradas (mjd_transitionFD). O
    estado e [desvio de posicao (nv), velocidade (nv)]."""
    n = 2 * model.nv + model.na
    a = np.zeros((n, n))
    b = np.zeros((n, model.nu))
    mujoco.mjd_transitionFD(model, data, 1e-6, True, a, b, None, None)
    return a, b


def cartpole_matrices(
    cart_mass: float, pole_mass: float, com_distance: float, pole_inertia: float, gravity: float
) -> tuple[np.ndarray, np.ndarray]:
    """A e B em tempo CONTINUO do pendulo invertido sobre carrinho, linearizado na
    vertical para cima. Estado [x, theta, dx, dtheta], theta medido a partir da
    vertical, positivo quando o pendulo cai para +x; entrada = forca no carrinho.

    Equacoes de movimento (Lagrange; por exemplo Ogata, "Modern Control
    Engineering", 5a ed., exemplo 3-6, com a inercia da haste incluida), com M a
    massa do carrinho, m a do pendulo, l a distancia do eixo ao centro de massa
    e I a inercia do pendulo em torno do centro de massa:

        (M + m) x'' + m l th'' cos(th) - m l th'^2 sin(th) = F
        (I + m l^2) th'' + m l x'' cos(th) - m g l sin(th) = 0

    Linearizando (cos = 1, sin = th, th'^2 = 0) e resolvendo para x'' e th'':

        D    = (M + m)(I + m l^2) - (m l)^2
        x''  = [ (I + m l^2) F - (m l)^2 g th ] / D
        th'' = [ (M + m) m g l th - m l F ] / D
    """
    big, m, length, inertia = cart_mass, pole_mass, com_distance, pole_inertia
    j = inertia + m * length**2
    det = (big + m) * j - (m * length) ** 2
    a = np.zeros((4, 4))
    a[0, 2] = 1.0
    a[1, 3] = 1.0
    a[2, 1] = -((m * length) ** 2) * gravity / det
    a[3, 1] = (big + m) * m * gravity * length / det
    b = np.zeros((4, 1))
    b[2, 0] = j / det
    b[3, 0] = -m * length / det
    return a, b
