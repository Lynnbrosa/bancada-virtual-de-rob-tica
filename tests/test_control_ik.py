"""Cinematica inversa amortecida contra a solucao fechada do braco planar de 2 elos.

Braco ficticio no plano xy, juntas em torno de z, elos L1 e L2. Para o alvo
(x, y) a solucao fechada (lei dos cossenos; Craig, "Introduction to Robotics",
3a ed., secao 4.4) e

    cos(q2) = (x^2 + y^2 - L1^2 - L2^2) / (2 L1 L2)
    q1 = atan2(y, x) - atan2(L2 sin(q2), L1 + L2 cos(q2))

com duas solucoes (cotovelo para um lado ou para o outro: q2 e -q2).
"""

import math

import mujoco
import numpy as np
import pytest

from bancada.control.ik import solve_ik

L1, L2 = 0.30, 0.25

ARM = f"""
<mujoco model="braco_planar_ficticio">
  <compiler angle="radian"/>
  <worldbody>
    <body name="elo1">
      <joint name="ombro" type="hinge" axis="0 0 1"/>
      <geom type="capsule" fromto="0 0 0 {L1} 0 0" size="0.01" mass="0.1"/>
      <body name="elo2" pos="{L1} 0 0">
        <joint name="cotovelo" type="hinge" axis="0 0 1"/>
        <geom type="capsule" fromto="0 0 0 {L2} 0 0" size="0.01" mass="0.1"/>
        <site name="ponta" pos="{L2} 0 0"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def analytic(x, y, elbow_sign):
    c2 = (x * x + y * y - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    q2 = elbow_sign * math.acos(c2)
    q1 = math.atan2(y, x) - math.atan2(L2 * math.sin(q2), L1 + L2 * math.cos(q2))
    return q1, q2


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_string(ARM)


@pytest.mark.parametrize("elbow_sign", [1, -1])
@pytest.mark.parametrize(
    "target", [(0.40, 0.10), (0.10, 0.35), (-0.20, 0.30), (0.25, -0.25), (0.05, 0.08)]
)
def test_matches_the_closed_form_solution(model, target, elbow_sign):
    """Partindo com o cotovelo dobrado para um lado, o metodo chega na solucao
    fechada daquele lado."""
    x, y = target
    start = np.array([0.3, elbow_sign * 1.0])
    result = solve_ik(model, "ponta", np.array([x, y, 0.0]), qpos0=start, tolerance=1e-9)
    assert result.converged
    q1, q2 = analytic(x, y, elbow_sign)
    assert wrap(result.qpos[0] - q1) == pytest.approx(0.0, abs=1e-6)
    assert wrap(result.qpos[1] - q2) == pytest.approx(0.0, abs=1e-6)
    # Conferencia direta pela cinematica: a ponta esta no alvo.
    tip_x = L1 * math.cos(result.qpos[0]) + L2 * math.cos(result.qpos[0] + result.qpos[1])
    tip_y = L1 * math.sin(result.qpos[0]) + L2 * math.sin(result.qpos[0] + result.qpos[1])
    assert (tip_x, tip_y) == pytest.approx((x, y), abs=1e-8)


def test_unreachable_target_stops_at_the_closest_point(model):
    """Alvo alem do alcance (L1 + L2 = 0,55 m): a melhor configuracao e o braco
    esticado apontando para o alvo, e o erro que sobra e a distancia que falta.
    Esticado e a singularidade: ali o amortecimento torna a convergencia lenta
    (o preco declarado do metodo), entao a tolerancia e de 1 mm em 3000 iteracoes."""
    target = np.array([0.6, 0.6, 0.0])
    result = solve_ik(model, "ponta", target, qpos0=np.array([0.2, 0.5]), max_iterations=3000)
    assert not result.converged
    assert result.error == pytest.approx(math.hypot(0.6, 0.6) - (L1 + L2), abs=1e-3)
    # A ponta fica na direcao do alvo (45 graus), com o braco quase esticado.
    q1, q2 = result.qpos
    tip = (L1 * math.cos(q1) + L2 * math.cos(q1 + q2), L1 * math.sin(q1) + L2 * math.sin(q1 + q2))
    assert math.atan2(tip[1], tip[0]) == pytest.approx(math.pi / 4, abs=2e-3)
    assert math.hypot(*tip) == pytest.approx(L1 + L2, abs=1e-3)
    assert abs(wrap(q2)) < 0.15


def test_damping_keeps_the_step_bounded_at_a_singularity(model):
    """Braco esticado (q2 = 0) e singular: J J^T perde posto. Com o
    amortecimento, um alvo na direcao radial nao produz passo gigante."""
    result = solve_ik(
        model, "ponta", np.array([0.30, 0.0, 0.0]), qpos0=np.array([0.0, 0.0]), max_iterations=1
    )
    assert np.all(np.isfinite(result.qpos))
    assert np.abs(result.qpos).max() <= 0.2 + 1e-12


def test_joint_limits_are_respected():
    limited = ARM.replace(
        '<joint name="cotovelo" type="hinge" axis="0 0 1"/>',
        '<joint name="cotovelo" type="hinge" axis="0 0 1" limited="true" range="0 1.0"/>',
    )
    model = mujoco.MjModel.from_xml_string(limited)
    # O alvo pede q2 = 2,09 rad (cotovelo bem dobrado); o limite e 1,0.
    result = solve_ik(model, "ponta", np.array([0.05, 0.27, 0.0]), qpos0=np.array([0.3, 0.5]))
    assert not result.converged
    assert 0.0 <= result.qpos[1] <= 1.0


def test_subset_of_joints_and_bad_names(model):
    result = solve_ik(
        model, "ponta", np.array([0.0, 0.55, 0.0]), qpos0=np.array([0.0, 0.0]), joints=["ombro"]
    )
    assert result.converged and result.qpos[1] == 0.0
    assert wrap(result.qpos[0] - math.pi / 2) == pytest.approx(0.0, abs=1e-5)
    with pytest.raises(ValueError):
        solve_ik(model, "nao_existe", np.zeros(3))
    with pytest.raises(ValueError):
        solve_ik(model, "ponta", np.zeros(3), joints=["nao_existe"])
