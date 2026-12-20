"""LQR: Riccati por iteracao explicita, e o pendulo invertido sobre carrinho
equilibrado na simulacao MuJoCo a partir de 5 graus.

Pendulo ficticio: carrinho de 1 kg num trilho, haste de 0,2 kg com centro de
massa a 0,3 m do eixo e inercia de haste fina (m L^2 / 12, L = 0,6 m). Os
numeros sao de projeto do teste, nao de uma peca.
"""

import math

import mujoco
import numpy as np
import pytest

from bancada.control.lqr import (
    RiccatiError,
    cartpole_matrices,
    dlqr,
    linearize,
    solve_discrete_riccati,
)

CART_MASS = 1.0
POLE_MASS = 0.2
POLE_COM = 0.3
POLE_INERTIA = POLE_MASS * 0.6**2 / 12
GRAVITY = 9.81
DT = 0.002
FORCE_LIMIT = 20.0

CARTPOLE = f"""
<mujoco model="pendulo_invertido_ficticio">
  <compiler angle="radian"/>
  <option timestep="{DT}" gravity="0 0 -{GRAVITY}" integrator="implicitfast"/>
  <worldbody>
    <body name="carrinho">
      <joint name="trilho" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="{CART_MASS}" diaginertia="0.01 0.01 0.01"/>
      <body name="haste">
        <joint name="eixo" type="hinge" axis="0 1 0"/>
        <inertial pos="0 0 {POLE_COM}" mass="{POLE_MASS}"
                  diaginertia="{POLE_INERTIA} {POLE_INERTIA} 1e-6"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="forca" joint="trilho" gear="1" ctrllimited="true"
           ctrlrange="-{FORCE_LIMIT} {FORCE_LIMIT}"/>
  </actuator>
</mujoco>
"""

Q = np.diag([10.0, 100.0, 1.0, 1.0])
R = np.array([[0.1]])


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_string(CARTPOLE)


@pytest.fixture(scope="module")
def controller(model):
    a, b = linearize(model, mujoco.MjData(model))
    return a, b, dlqr(a, b, Q, R)


def simulate(model, gain, angle, duration):
    data = mujoco.MjData(model)
    data.qpos[1] = angle
    steps = round(duration / DT)
    state = np.zeros((steps, 4))
    force = np.zeros(steps)
    for k in range(steps):
        x = np.concatenate([data.qpos, data.qvel])
        state[k] = x
        if gain is not None:
            data.ctrl[0] = float(-(gain @ x)[0])
        force[k] = data.ctrl[0]
        mujoco.mj_step(model, data)
    return state, force


def test_mujoco_linearization_matches_the_analytic_cartpole(model):
    """O passo do MuJoCo sem amortecimento e Euler semi-implicito: as linhas de
    velocidade de A e B valem I + dt * A_continuo e dt * B_continuo."""
    a, b = linearize(model, mujoco.MjData(model))
    a_c, b_c = cartpole_matrices(CART_MASS, POLE_MASS, POLE_COM, POLE_INERTIA, GRAVITY)
    np.testing.assert_allclose((a[2:, :2]) / DT, a_c[2:, :2], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(a[2:, 2:], np.eye(2), atol=1e-8)
    np.testing.assert_allclose(b[2:] / DT, b_c[2:], rtol=1e-5, atol=1e-8)
    # A planta em malha aberta e instavel: um polo fora do circulo unitario,
    # em exp(dt * sqrt(A[3, 1])) (o polo do pendulo caindo).
    open_loop = np.abs(np.linalg.eigvals(a)).max()
    assert open_loop == pytest.approx(math.exp(DT * math.sqrt(a_c[3, 1])), rel=1e-4)
    assert open_loop > 1.0


def test_riccati_solution_satisfies_the_equation(controller):
    a, b, lqr = controller
    p = lqr.cost
    residual = Q + a.T @ p @ a - a.T @ p @ b @ np.linalg.solve(R + b.T @ p @ b, b.T @ p @ a) - p
    assert np.abs(residual).max() < 1e-6 * np.abs(p).max()
    assert np.allclose(p, p.T)
    assert np.linalg.eigvalsh(p).min() > 0  # P definida positiva


def test_riccati_matches_scipy(controller):
    linalg = pytest.importorskip("scipy.linalg", exc_type=ImportError)
    a, b, lqr = controller
    expected = linalg.solve_discrete_are(a, b, Q, R)
    np.testing.assert_allclose(lqr.cost, expected, rtol=1e-6)


def test_closed_loop_poles_are_stable(controller):
    a, b, lqr = controller
    assert lqr.stable
    assert np.abs(lqr.poles).max() < 1.0 - 1e-4
    np.testing.assert_allclose(
        np.sort_complex(lqr.poles), np.sort_complex(np.linalg.eigvals(a - b @ lqr.gain))
    )


def test_cartpole_balances_from_5_degrees_in_mujoco(model, controller):
    _, _, lqr = controller
    state, force = simulate(model, lqr.gain, math.radians(5), 6.0)
    # Nao saturou: o resultado e do regulador linear, nao do limite de forca.
    assert np.abs(force).max() < FORCE_LIMIT
    # O pendulo nunca passou muito dos 5 graus iniciais e terminou em pe e parado.
    assert np.abs(state[:, 1]).max() < math.radians(5.5)
    final = np.abs(state[-500:]).max(axis=0)
    assert final[1] < math.radians(0.01)
    assert final[0] < 1e-3
    assert final[2] < 1e-3 and final[3] < 1e-3


def test_without_control_the_pendulum_falls(model):
    state, _ = simulate(model, None, math.radians(5), 2.0)
    assert np.abs(state[:, 1]).max() > math.radians(60)


def test_scalar_riccati_against_the_closed_form():
    """Caso escalar x[k+1] = a x + b u: P = q + a^2 P - (a b P)^2 / (r + b^2 P) vira
    b^2 P^2 + (r - a^2 r - b^2 q) P - q r = 0, com raiz positiva em forma fechada."""
    a, b, q, r = 1.2, 0.5, 2.0, 0.3
    c1 = r - a * a * r - b * b * q
    expected = (-c1 + math.sqrt(c1 * c1 + 4 * b * b * q * r)) / (2 * b * b)
    p = solve_discrete_riccati(np.array([[a]]), np.array([[b]]), np.array([[q]]), np.array([[r]]))
    assert p[0, 0] == pytest.approx(expected, rel=1e-9)
    assert dlqr(np.array([[a]]), np.array([[b]]), np.array([[q]]), np.array([[r]])).stable


def test_unstabilizable_system_is_reported():
    """Modo instavel que a entrada nao alcanca: a iteracao diverge e isso e dito."""
    a = np.diag([1.5, 0.5])
    b = np.array([[0.0], [1.0]])
    with pytest.raises(RiccatiError):
        with np.errstate(over="ignore", invalid="ignore"):
            solve_discrete_riccati(a, b, np.eye(2), np.eye(1), max_iterations=5000)
