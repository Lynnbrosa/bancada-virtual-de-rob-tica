"""Casos de carga: resultante de forcas com ponto de aplicacao, reacao de motor
na flange e conferencia de que o vetor de carga montado reproduz forca e
momento pedidos."""

import numpy as np
import pytest

from bancada.structure import (
    ElasticMaterial,
    FaceForce,
    FaceWrench,
    LoadCase,
    PointForce,
    Support,
    box_mesh,
    box_region,
    motor_flange_reaction,
    plane,
    resultant,
    simple_case,
    solve,
    wrench_on_face,
)

L, B, H = 0.1, 0.01, 0.01
# Numeros de teste, nao de um material real.
MATERIAL = ElasticMaterial(youngs_modulus=2.0e9, poisson_ratio=0.3)


def test_resultant_of_point_forces():
    forces = [
        PointForce(force=(0.0, 0.0, -3.0), point=(1.0, 0.0, 0.0)),
        PointForce(force=(2.0, 0.0, 0.0), point=(0.0, 0.0, 0.5)),
    ]
    force, moment = resultant(forces, about=(0.0, 0.0, 0.0), torques=[(0.0, 0.0, 0.7)])
    assert force == pytest.approx([2.0, 0.0, -3.0])
    # (1,0,0) x (0,0,-3) = (0,3,0); (0,0,0.5) x (2,0,0) = (0,1,0).
    assert moment == pytest.approx([0.0, 4.0, 0.7])
    # Mudar o ponto de reducao muda o momento por (antigo - novo) x F.
    _, shifted = resultant(forces, about=(1.0, 0.0, 0.0), torques=[(0.0, 0.0, 0.7)])
    assert shifted == pytest.approx(moment + np.cross([-1.0, 0.0, 0.0], force))


def test_load_dataclasses_validate_input():
    with pytest.raises(ValueError, match="3 valores"):
        FaceForce(plane(0, 0.0), (1.0, 2.0))
    with pytest.raises(ValueError, match="axis"):
        plane(3, 0.0)
    with pytest.raises(ValueError, match="ao menos uma componente"):
        Support(plane(0, 0.0), (False, False, False))
    with pytest.raises(ValueError, match="vetor nulo"):
        motor_flange_reaction(plane(0, 0.0), (0, 0, 0), (0, 0, 0), 1.0)
    inside = box_region((0, 0, 0), (1, 1, 1))(np.array([[0.5, 2.0], [0.5, 0.5], [1.0, 0.5]]))
    assert inside.tolist() == [True, False]


def test_motor_flange_reaction_signs():
    # Motor com eixo em +x fazendo +0,03 N m na carga: a estrutura recebe
    # -0,03 N m em x. Carga radial de 5 N para baixo no eixo, 20 mm a frente.
    wrench = motor_flange_reaction(
        plane(0, L),
        shaft_axis=(2.0, 0.0, 0.0),
        shaft_point=(L + 0.02, B / 2, H / 2),
        torque_on_load=0.03,
        shaft_force=(0.0, 0.0, -5.0),
    )
    assert wrench.force == pytest.approx((0.0, 0.0, -5.0))
    assert wrench.moment == pytest.approx((-0.03, 0.0, 0.0))
    assert wrench.point == pytest.approx((L + 0.02, B / 2, H / 2))


def test_assembled_load_reproduces_force_and_moment():
    pytest.importorskip("skfem", exc_type=ImportError)
    point = np.array([L + 0.02, B / 2, H / 2])
    wrench = motor_flange_reaction(plane(0, L), (1.0, 0.0, 0.0), point, 0.03, (1.0, 2.0, -5.0))
    case = simple_case("motor na ponta", plane(0, 0.0), [wrench])
    result = solve(box_mesh((L, B, H), (10, 2, 2)), MATERIAL, case)

    force = np.array([1.0, 2.0, -5.0])
    # Momento em relacao a origem: M_p + p x F.
    moment = np.array([-0.03, 0.0, 0.0]) + np.cross(point, force)
    assert result.applied_force == pytest.approx(force, abs=1e-10)
    assert result.applied_moment == pytest.approx(moment, abs=1e-10)
    assert result.reaction_force == pytest.approx(-force, abs=1e-7)
    assert result.reaction_moment == pytest.approx(-moment, abs=1e-7)


def test_wrench_on_an_off_centre_patch():
    # Carga numa parte da face de cima (0,06 <= x <= 0,1), com momento nos tres
    # eixos: a distribuicao linear tem de reproduzir a resultante mesmo com a
    # face fora do centro da peca.
    pytest.importorskip("skfem", exc_type=ImportError)

    def patch(x):
        return (np.abs(x[2] - H) < 1e-9) & (x[0] > 0.06)

    about = (0.03, 0.02, 0.05)
    wrench = wrench_on_face(
        patch,
        forces=[PointForce((0.5, -1.0, 2.0), (0.08, 0.0, 0.03))],
        about=about,
        torques=[(0.01, 0.02, -0.015)],
    )
    case = LoadCase("remendo", (Support(plane(0, 0.0)),), (wrench,))
    result = solve(box_mesh((L, B, H), (10, 2, 2)), MATERIAL, case)
    force = np.array([0.5, -1.0, 2.0])
    moment = np.array([0.01, 0.02, -0.015]) + np.cross([0.08, 0.0, 0.03], force)
    assert result.applied_force == pytest.approx(force, abs=1e-10)
    assert result.applied_moment == pytest.approx(moment, abs=1e-10)


def test_centred_wrench_without_moment_equals_uniform_force():
    pytest.importorskip("skfem", exc_type=ImportError)
    mesh = box_mesh((L, B, H), (10, 1, 1))
    force = (0.0, 0.0, -10.0)
    uniform = solve(
        mesh, MATERIAL, simple_case("a", plane(0, 0.0), [FaceForce(plane(0, L), force)])
    )
    centred = FaceWrench(plane(0, L), force, (0.0, 0.0, 0.0), (L, B / 2, H / 2))
    by_wrench = solve(mesh, MATERIAL, simple_case("b", plane(0, 0.0), [centred]))
    scale = np.abs(uniform.displacements).max()
    assert by_wrench.displacements == pytest.approx(uniform.displacements, abs=1e-9 * scale)


def test_torque_twists_the_bar_in_the_right_direction():
    # Binario +x na ponta: regra da mao direita, o ponto em +y sobe (+z).
    pytest.importorskip("skfem", exc_type=ImportError)
    mesh = box_mesh((L, B, H), (10, 2, 2))
    centre = (L, B / 2, H / 2)
    wrench = FaceWrench(plane(0, L), (0.0, 0.0, 0.0), (0.01, 0.0, 0.0), centre)
    result = solve(mesh, MATERIAL, simple_case("torção", plane(0, 0.0), [wrench]))
    points = mesh.points
    at_plus_y = np.all(np.isclose(points, (L, B, H / 2)), axis=1)
    at_minus_y = np.all(np.isclose(points, (L, 0.0, H / 2)), axis=1)
    assert result.displacements[at_plus_y, 2][0] > 0.0
    assert result.displacements[at_minus_y, 2][0] < 0.0
    # Angulo de torcao contra a teoria de Saint-Venant para secao quadrada:
    # theta = T L / (G J), J = 0,1406 a^4 (Timoshenko e Goodier, Theory of
    # Elasticity, secao 109). Tolerancia 8% (medido -4,0%): o engaste impede o
    # empenamento da secao, a carga na ponta nao e a distribuicao de
    # cisalhamento exata e a malha e grossa (2 x 2 celulas na secao).
    g = MATERIAL.youngs_modulus / (2 * (1 + MATERIAL.poisson_ratio))
    theta = 0.01 * L / (g * 0.1406 * B**4)
    up = result.displacements[at_plus_y, 2][0]
    down = result.displacements[at_minus_y, 2][0]
    measured = (up - down) / B
    assert measured == pytest.approx(theta, rel=0.08)
