"""Elementos finitos contra casos analiticos: barra em tracao, viga em balanco,
flexao pura e peso proprio.

O material e ficticio (tests/fixtures/structure), com numeros redondos.

Tolerancias publicadas (com o que foi medido em 2026-12-19, tetraedro
quadratico, viga 100 x 10 x 10 mm, malha 20 x 2 x 2 celulas):

- Tracao pura: 1e-9 relativo. A solucao exata e deslocamento linear, que o
  elemento representa sem erro; medido 1e-14 (arredondamento).
- Viga em balanco, nu = 0: flecha contra Timoshenko dentro de 0,5% (medido
  -0,013%); tensao maxima no engaste contra F L c / I dentro de 2% (medido
  +0,97%).
- Viga em balanco, nu = 0,3: flecha contra Euler-Bernoulli dentro de 2% (medido
  -0,34%); tensao de flexao no meio do vao contra F (L - x) c / I dentro de 2%
  (medido +0,76%). A teoria de viga nao e a solucao 3D exata: ela ignora o
  cisalhamento (+0,78% na flecha para L/h = 10) e o engaste real impede a
  contracao lateral (enrijece um pouco). Os 2% cobrem essas diferencas de
  modelo mais o erro de malha.
- Com nu = 0,3 o maximo de tensao no engaste NAO e comparado com a teoria: a
  borda do engaste e singular e o valor cresce com o refino (ver
  test_structure_verdict.py).
"""

from pathlib import Path

import numpy as np
import pytest

from bancada.parts.library import load_part
from bancada.structure import (
    ElasticMaterial,
    FaceForce,
    FaceTraction,
    FaceWrench,
    LoadCase,
    Support,
    box_mesh,
    plane,
    solve,
    von_mises,
)

pytest.importorskip("skfem", exc_type=ImportError)

FIXTURES = Path(__file__).parent / "fixtures" / "structure"

# Viga: comprimento, largura (y) e altura (z), em metros.
L, B, H = 0.1, 0.01, 0.01
AREA = B * H
# Segundo momento de area do retangulo em torno do eixo y: I = b h^3 / 12.
INERTIA = B * H**3 / 12
C = H / 2
FORCE = 10.0


@pytest.fixture(scope="module")
def material() -> ElasticMaterial:
    return ElasticMaterial.from_part(load_part(FIXTURES / "material_estrutural_ficticio.yaml"))


def _cantilever_case(force_z: float = -FORCE) -> LoadCase:
    return LoadCase(
        name="viga em balanço",
        supports=(Support(plane(0, 0.0)),),
        loads=(FaceForce(plane(0, L), (0.0, 0.0, force_z)),),
    )


def _tension_case(force: float) -> LoadCase:
    # Apoios deslizantes: cada plano prende so a componente normal. A barra
    # fica livre para contrair de lado (efeito de Poisson) e o estado e
    # uniaxial exato.
    return LoadCase(
        name="tração pura",
        supports=(
            Support(plane(0, 0.0), (True, False, False)),
            Support(plane(1, 0.0), (False, True, False)),
            Support(plane(2, 0.0), (False, False, True)),
        ),
        loads=(FaceForce(plane(0, L), (force, 0.0, 0.0)),),
    )


def _tip_deflection(result) -> float:
    at_tip = np.abs(result.mesh.points[:, 0] - L) < 1e-9
    return float(result.displacements[at_tip, 2].mean())


def _top_fibre_stress(result, x: float) -> float:
    points = result.mesh.points
    at = (np.abs(points[:, 0] - x) < 1e-9) & (np.abs(points[:, 2] - H) < 1e-9)
    assert at.any()
    return float(result.nodal_stress()[at, 0].mean())


@pytest.fixture(scope="module")
def cantilever(material):
    return solve(box_mesh((L, B, H), (20, 2, 2)), material, _cantilever_case())


def test_material_comes_from_the_part_library(material):
    assert material.youngs_modulus == pytest.approx(2.0e9)
    assert material.poisson_ratio == pytest.approx(0.3)
    assert material.yield_strength == pytest.approx(4.0e7)
    assert material.part_id == "teste.material-estrutural-ficticio"
    lam, mu = material.lame()
    assert mu == pytest.approx(2.0e9 / 2.6)
    assert lam == pytest.approx(2.0e9 * 0.3 / (1.3 * 0.4))


def test_material_without_poisson_is_refused():
    part = load_part(FIXTURES / "material_estrutural_ficticio.yaml")
    bare = part.model_copy(update={"poisson_ratio": None})
    with pytest.raises(ValueError, match="Poisson"):
        ElasticMaterial.from_part(bare)
    # O chamador pode entregar um Quantity com fonte.
    assert ElasticMaterial.from_part(bare, part.poisson_ratio).poisson_ratio == 0.3
    with pytest.raises(TypeError, match="Quantity"):
        ElasticMaterial.from_part(bare, 0.3)


@pytest.mark.parametrize("order", [1, 2])
def test_bar_in_pure_tension_is_exact(material, order):
    force = 100.0
    result = solve(box_mesh((L, B, H), (4, 1, 1)), material, _tension_case(force), order=order)
    sigma = force / AREA  # sigma = F / A
    elongation = force * L / (material.youngs_modulus * AREA)  # delta = F L / (E A)

    at_tip = np.abs(result.mesh.points[:, 0] - L) < 1e-9
    assert result.displacements[at_tip, 0] == pytest.approx(elongation, rel=1e-9)
    assert result.vertex_stress[..., 0] == pytest.approx(sigma, rel=1e-9)
    assert np.abs(result.vertex_stress[..., 1:]).max() < 1e-6 * sigma
    # von Mises em tracao uniaxial e a propria tensao.
    assert result.vertex_von_mises == pytest.approx(sigma, rel=1e-9)
    assert result.von_mises == pytest.approx(sigma, rel=1e-9)
    # Contracao lateral: eps_y = -nu sigma / E.
    at_side = np.abs(result.mesh.points[:, 1] - B) < 1e-9
    lateral = -material.poisson_ratio * sigma / material.youngs_modulus * B
    assert result.displacements[at_side, 1] == pytest.approx(lateral, rel=1e-9)
    # Energia de deformacao: U = F^2 L / (2 E A).
    assert result.strain_energy == pytest.approx(0.5 * force * elongation, rel=1e-9)
    assert result.applied_force == pytest.approx([force, 0.0, 0.0], abs=1e-9)
    assert result.reaction_force == pytest.approx([-force, 0.0, 0.0], abs=1e-7)


def test_von_mises_formula():
    # Uniaxial: igual a tensao. Cisalhamento puro: raiz de 3 vezes tau.
    # Hidrostatico: zero.
    assert von_mises(np.array([5.0, 0, 0, 0, 0, 0])) == pytest.approx(5.0)
    assert von_mises(np.array([0, 0, 0, 2.0, 0, 0])) == pytest.approx(2.0 * np.sqrt(3.0))
    assert von_mises(np.array([7.0, 7.0, 7.0, 0, 0, 0])) == pytest.approx(0.0)
    # Estado plano: sqrt(sx^2 - sx sy + sy^2 + 3 txy^2).
    assert von_mises(np.array([3.0, -2.0, 0, 1.5, 0, 0])) == pytest.approx(
        np.sqrt(9.0 + 6.0 + 4.0 + 3.0 * 2.25)
    )


def test_cantilever_matches_beam_theory(material, cantilever):
    e = material.youngs_modulus
    # Euler-Bernoulli: delta = F L^3 / (3 E I).
    deflection = FORCE * L**3 / (3 * e * INERTIA)
    assert -_tip_deflection(cantilever) == pytest.approx(deflection, rel=0.02)

    # Tensao de flexao sigma = M c / I, com M = F (L - x), no meio do vao,
    # longe do engaste e da face de carga (Saint-Venant).
    x = L / 2
    assert _top_fibre_stress(cantilever, x) == pytest.approx(
        FORCE * (L - x) * C / INERTIA, rel=0.02
    )

    # Clapeyron: energia = metade do trabalho da carga.
    assert cantilever.strain_energy == pytest.approx(
        0.5 * FORCE * -_tip_deflection(cantilever), rel=1e-4
    )
    # Equilibrio: forca e momento (em relacao a origem) das reacoes anulam os
    # da carga.
    assert cantilever.applied_force == pytest.approx([0.0, 0.0, -FORCE], abs=1e-9)
    assert cantilever.reaction_force == pytest.approx([0.0, 0.0, FORCE], abs=1e-7)
    assert cantilever.applied_moment + cantilever.reaction_moment == pytest.approx(
        np.zeros(3), abs=1e-7
    )
    assert cantilever.applied_moment[1] == pytest.approx(FORCE * L, rel=1e-9)


def test_cantilever_without_poisson_matches_timoshenko_and_root_stress(material):
    # Com nu = 0 o engaste nao gera singularidade e a comparacao pode ser
    # feita ate no maximo de tensao, que fica na raiz.
    e = material.youngs_modulus
    no_poisson = ElasticMaterial(youngs_modulus=e, poisson_ratio=0.0)
    result = solve(box_mesh((L, B, H), (20, 2, 2)), no_poisson, _cantilever_case())

    # Timoshenko: delta = F L^3 / (3 E I) + F L / (k G A), k = 5/6 para secao
    # retangular (Cowper, 1966, com nu = 0), G = E / 2.
    shear = FORCE * L / ((5.0 / 6.0) * (e / 2.0) * AREA)
    deflection = FORCE * L**3 / (3 * e * INERTIA) + shear
    assert -_tip_deflection(result) == pytest.approx(deflection, rel=0.005)

    # sigma_max = F L c / I na fibra externa da raiz.
    peak, location = result.max_von_mises()
    assert peak == pytest.approx(FORCE * L * C / INERTIA, rel=0.02)
    assert location[0] == pytest.approx(0.0, abs=1e-12)


def test_mesh_convergence_and_linear_tet_locking(material):
    """O erro da flecha cai com o refino, e o tetraedro linear trava.

    Medido (erro da flecha contra Euler-Bernoulli, malhas 10n x n x n):
    quadratico: n=1 1,7%; n=2 0,34%. Linear: n=1 78%; n=2 49%.
    """
    reference = FORCE * L**3 / (3 * material.youngs_modulus * INERTIA)

    def error(order: int, n: int) -> float:
        result = solve(box_mesh((L, B, H), (10 * n, n, n)), material, _cantilever_case(), order)
        return abs(-_tip_deflection(result) - reference) / reference

    quadratic = [error(2, 1), error(2, 2)]
    linear = [error(1, 1), error(1, 2)]
    assert quadratic[1] < quadratic[0]
    assert quadratic[0] < 0.03
    assert quadratic[1] < 0.01
    assert linear[1] < linear[0]
    # Travamento: com a MESMA malha, o linear erra dezenas de vezes mais.
    assert linear[0] > 0.5
    assert linear[1] > 0.3
    assert linear[1] > 20 * quadratic[1]


def test_reversed_load_reverses_displacement(material, cantilever):
    mirrored = solve(cantilever.mesh, material, _cantilever_case(force_z=+FORCE))
    scale = np.abs(cantilever.displacements).max()
    assert mirrored.displacements == pytest.approx(-cantilever.displacements, abs=1e-9 * scale)
    assert mirrored.vertex_stress == pytest.approx(
        -cantilever.vertex_stress, abs=1e-9 * np.abs(cantilever.vertex_stress).max()
    )
    assert mirrored.vertex_von_mises == pytest.approx(cantilever.vertex_von_mises, rel=1e-9)
    assert mirrored.strain_energy == pytest.approx(cantilever.strain_energy, rel=1e-9)


def test_uniform_traction_equals_total_force(material):
    mesh = box_mesh((L, B, H), (4, 1, 1))
    by_force = solve(mesh, material, _tension_case(100.0))
    case = _tension_case(100.0)
    by_traction = solve(
        mesh,
        material,
        LoadCase(
            name="tração por tensão de superfície",
            supports=case.supports,
            loads=(FaceTraction(plane(0, L), (100.0 / AREA, 0.0, 0.0)),),
        ),
    )
    assert by_traction.displacements == pytest.approx(by_force.displacements, abs=1e-15)


def test_pure_bending_from_a_moment_on_the_end_face(material):
    # Momento M em torno de y na ponta: flexao pura, sigma = M c / I em todo o
    # vao e flecha M L^2 / (2 E I). Com M > 0 em y, a fibra de cima (z maior)
    # fica em tracao e a ponta desce.
    moment = 0.05
    mesh = box_mesh((L, B, H), (10, 1, 1))
    case = LoadCase(
        name="flexão pura",
        supports=(Support(plane(0, 0.0)),),
        loads=(FaceWrench(plane(0, L), (0.0, 0.0, 0.0), (0.0, moment, 0.0), (L, 0.0, 0.0)),),
    )
    result = solve(mesh, material, case)
    assert result.applied_force == pytest.approx(np.zeros(3), abs=1e-9)
    assert result.applied_moment == pytest.approx([0.0, moment, 0.0], abs=1e-12)
    # Tolerancia 0,5% na tensao (medido 0,001%) e 3% na flecha (medido -1,5%:
    # malha grossa e engaste impedindo a contracao lateral).
    assert _top_fibre_stress(result, L / 2) == pytest.approx(moment * C / INERTIA, rel=0.005)
    deflection = moment * L**2 / (2 * material.youngs_modulus * INERTIA)
    assert -_tip_deflection(result) == pytest.approx(deflection, rel=0.03)


def test_self_weight_matches_distributed_load_beam(material):
    # Peso proprio: carga distribuida q = rho g A; flecha q L^4 / (8 E I).
    # Tolerancia 2% (medido -0,43%). g e so um numero de teste aqui.
    g = 9.80665
    case = LoadCase(
        name="peso próprio", supports=(Support(plane(0, 0.0)),), acceleration=(0.0, 0.0, -g)
    )
    result = solve(box_mesh((L, B, H), (20, 2, 2)), material, case)
    q = material.density * g * AREA
    assert result.applied_force == pytest.approx([0.0, 0.0, -q * L], abs=1e-12)
    deflection = q * L**4 / (8 * material.youngs_modulus * INERTIA)
    assert -_tip_deflection(result) == pytest.approx(deflection, rel=0.02)


def test_body_force_requires_density():
    case = LoadCase(name="g", supports=(Support(plane(0, 0.0)),), acceleration=(0.0, 0.0, -1.0))
    with pytest.raises(ValueError, match="densidade"):
        solve(box_mesh((L, B, H), (2, 1, 1)), ElasticMaterial(1.0e9, 0.3), case)


def test_bad_cases_are_refused(material):
    mesh = box_mesh((L, B, H), (2, 1, 1))
    with pytest.raises(ValueError, match="pelo menos um apoio"):
        LoadCase(name="solto", supports=())
    with pytest.raises(ValueError, match="apoio não pegou"):
        solve(mesh, material, LoadCase(name="x", supports=(Support(plane(0, 5.0)),)))
    with pytest.raises(ValueError, match="carga não pegou"):
        solve(
            mesh,
            material,
            LoadCase(
                name="x",
                supports=(Support(plane(0, 0.0)),),
                loads=(FaceForce(plane(0, 5.0), (1.0, 0.0, 0.0)),),
            ),
        )
    # So u_x preso: a peca ainda pode deslizar em y e z. Sem resultado.
    sliding = LoadCase(
        name="mal apoiado",
        supports=(Support(plane(0, 0.0), (True, False, False)),),
        loads=(FaceForce(plane(0, L), (0.0, 0.0, -1.0)),),
    )
    with pytest.raises(ValueError, match="corpo rígido"):
        solve(mesh, material, sliding)
    with pytest.raises(ValueError, match="Poisson"):
        ElasticMaterial(1.0e9, 0.5)


def test_arbitrary_solid_from_surface_in_tension(material):
    """Malha nao estruturada (pytetwild) no mesmo caso de tracao.

    Tolerancia 1% (medido 0,004%): o fTetWild desloca os nos do contorno em ate
    1e-3 da diagonal, entao a area da face nao e exata.
    """
    pytest.importorskip("pytetwild", exc_type=ImportError)
    from bancada.structure import tetrahedralize_surface
    from tests.test_structure_mesh import _box_surface

    size = (0.04, 0.01, 0.01)
    mesh = tetrahedralize_surface(*_box_surface(size), edge_length_fac=0.15)
    tol = 2e-3 * float(np.linalg.norm(size))
    force = 100.0
    no_poisson = ElasticMaterial(material.youngs_modulus, 0.0)
    case = LoadCase(
        name="tração em malha livre",
        supports=(Support(plane(0, 0.0, tol)),),
        loads=(FaceForce(plane(0, size[0], tol), (force, 0.0, 0.0)),),
    )
    result = solve(mesh, no_poisson, case)
    area = size[1] * size[2]
    at_tip = np.abs(mesh.points[:, 0] - size[0]) < tol
    elongation = force * size[0] / (material.youngs_modulus * area)
    assert result.displacements[at_tip, 0].mean() == pytest.approx(elongation, rel=0.01)
    assert np.median(result.von_mises) == pytest.approx(force / area, rel=0.01)
