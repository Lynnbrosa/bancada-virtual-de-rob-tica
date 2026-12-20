"""Veredito de tensao: fator de seguranca, aviso de nao convergencia e regiao a
reforcar. Material ficticio de tests/fixtures/structure."""

from pathlib import Path

import numpy as np
import pytest

from bancada.parts.library import load_part
from bancada.structure import (
    ElasticMaterial,
    FaceForce,
    LoadCase,
    Support,
    box_mesh,
    box_region,
    plane,
    stress_verdict,
)
from bancada.structure.verdict import (
    ENV_GROWTH_LIMIT,
    ENV_REINFORCE_FRACTION,
    STATUS_NO_YIELD,
    STATUS_NOT_CONVERGED,
    STATUS_OK,
)

pytest.importorskip("skfem", exc_type=ImportError)

FIXTURES = Path(__file__).parent / "fixtures" / "structure"
L, B, H = 0.1, 0.01, 0.01
AREA = B * H
INERTIA = B * H**3 / 12


@pytest.fixture(scope="module")
def material() -> ElasticMaterial:
    return ElasticMaterial.from_part(load_part(FIXTURES / "material_estrutural_ficticio.yaml"))


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv(ENV_GROWTH_LIMIT, raising=False)
    monkeypatch.delenv(ENV_REINFORCE_FRACTION, raising=False)


def _tension_case(force: float) -> LoadCase:
    return LoadCase(
        name="tração pura",
        supports=(
            Support(plane(0, 0.0), (True, False, False)),
            Support(plane(1, 0.0), (False, True, False)),
            Support(plane(2, 0.0), (False, False, True)),
        ),
        loads=(FaceForce(plane(0, L), (force, 0.0, 0.0)),),
    )


def _cantilever_case(force: float) -> LoadCase:
    return LoadCase(
        name="viga em balanço",
        supports=(Support(plane(0, 0.0)),),
        loads=(FaceForce(plane(0, L), (0.0, 0.0, -force)),),
    )


def _l_bracket():
    """Cantoneira em L com canto reentrante vivo em x = z = 0,02 m: perna
    vertical engastada em cima, perna horizontal carregada na ponta."""
    mesh = box_mesh(
        (0.06, 0.01, 0.06),
        (3, 1, 3),
        keep=lambda c: ~((c[:, 0] > 0.02) & (c[:, 2] > 0.02)),
    )
    case = LoadCase(
        name="cantoneira com canto vivo",
        supports=(Support(plane(2, 0.06)),),
        loads=(FaceForce(plane(0, 0.06), (0.0, 0.0, -10.0)),),
    )
    return mesh, case


def test_safety_factor_in_uniaxial_tension(material):
    force = 100.0
    verdict = stress_verdict(box_mesh((L, B, H), (4, 1, 1)), material, _tension_case(force))
    sigma = force / AREA
    assert verdict.status == STATUS_OK
    assert verdict.converged
    # Campo uniforme: o maximo nao muda com o refino.
    assert abs(verdict.growth) < 1e-9
    assert verdict.max_von_mises == pytest.approx(sigma, rel=1e-9)
    # Fator de seguranca = limite de escoamento / von Mises maxima = 40.
    assert verdict.safety_factor == pytest.approx(material.yield_strength / sigma, rel=1e-9)
    assert verdict.safety_factor == pytest.approx(40.0, rel=1e-9)
    # 1 MPa esta abaixo de metade do limite: nada a reforcar.
    assert verdict.reinforce.n_elements == 0
    assert verdict.reinforce.fraction == 0.5
    assert not verdict.peak_near_support
    assert verdict.result.mesh.n_tets == 8 * verdict.coarse_result.mesh.n_tets


def test_reinforce_region_covers_what_is_above_the_fraction(material):
    # 2500 N em 1 cm^2 = 25 MPa, acima de 0,5 x 40 MPa na peca inteira.
    verdict = stress_verdict(box_mesh((L, B, H), (4, 1, 1)), material, _tension_case(2500.0))
    assert verdict.safety_factor == pytest.approx(1.6, rel=1e-9)
    region = verdict.reinforce
    assert region.threshold == pytest.approx(2.0e7)
    assert region.n_elements == verdict.result.mesh.n_tets
    assert region.volume == pytest.approx(L * B * H, rel=1e-9)
    assert region.lower == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)
    assert region.upper == pytest.approx([L, B, H], abs=1e-12)
    # Com fracao 0,7 (28 MPa) nada entra.
    relaxed = stress_verdict(
        box_mesh((L, B, H), (4, 1, 1)), material, _tension_case(2500.0), reinforce_fraction=0.7
    )
    assert relaxed.reinforce.n_elements == 0


def test_reinforce_region_in_bending_is_at_the_root(material):
    # 50 N na ponta: F (L - x) c / I passa de 20 MPa para x < 0,033 m.
    verdict = stress_verdict(
        box_mesh((L, B, H), (10, 1, 1)),
        material,
        _cantilever_case(50.0),
        ignore=box_region((-1, -1, -1), (2 * H, 1, 1)),
    )
    assert verdict.status == STATUS_OK
    region = verdict.reinforce
    assert region.n_elements > 0
    # A regiao ignorada (x < 0,02) fica fora; o resto vai ate perto de 0,033 m
    # (um elemento de 5 mm de folga).
    assert region.lower[0] == pytest.approx(2 * H, abs=1e-12)
    assert 0.03 <= region.upper[0] <= 0.04


def test_sharp_corner_is_flagged_instead_of_giving_a_number(material):
    """Canto vivo reentrante: a tensao teorica e infinita.

    Medido: maximo de von Mises 0,91 MPa na malha dada e 1,06 MPa na refinada,
    crescimento de 17% (limite 10%). O veredito nao da fator de seguranca.
    """
    mesh, case = _l_bracket()
    verdict = stress_verdict(mesh, material, case)
    assert verdict.status == STATUS_NOT_CONVERGED
    assert not verdict.converged
    assert verdict.growth > verdict.growth_limit == 0.10
    assert verdict.safety_factor is None
    assert verdict.reinforce is None
    # O pico fica na aresta do canto reentrante.
    assert verdict.location[[0, 2]] == pytest.approx([0.02, 0.02], abs=1e-12)
    assert any("canto vivo" in note for note in verdict.notes)

    # Refinar mais nao resolve: o pico continua subindo.
    finer = stress_verdict(verdict.result.mesh, material, case)
    assert finer.status == STATUS_NOT_CONVERGED
    assert finer.max_von_mises > verdict.max_von_mises


def test_clamp_edge_on_coarse_mesh_and_explicit_exclusion(material):
    """A borda do engaste tambem e singular (o engaste impede a contracao
    lateral), mas e uma singularidade fraca.

    Medido, viga 10 x 1 x 1 celulas: sem exclusao o pico cresce 13,9% e o
    veredito sai nao convergido. Excluindo x < 2h de forma declarada, cresce
    2,2% e o maximo bate com F (L - 2h) c / I em 1,2% (tolerancia 3%).
    """
    mesh = box_mesh((L, B, H), (10, 1, 1))
    force = 10.0
    whole = stress_verdict(mesh, material, _cantilever_case(force))
    assert whole.status == STATUS_NOT_CONVERGED
    assert whole.location[0] < H
    assert whole.safety_factor is None
    assert whole.peak_near_support

    away = stress_verdict(
        mesh, material, _cantilever_case(force), ignore=box_region((-1, -1, -1), (2 * H, 1, 1))
    )
    assert away.status == STATUS_OK
    assert abs(away.growth) < 0.05
    sigma = force * (L - 2 * H) * (H / 2) / INERTIA
    assert away.max_von_mises == pytest.approx(sigma, rel=0.03)
    assert away.safety_factor == pytest.approx(material.yield_strength / sigma, rel=0.03)
    assert any("excluída" in note for note in away.notes)
    assert not away.peak_near_support
    assert not any("junto de um apoio" in note for note in away.notes)


def test_weak_clamp_singularity_passes_the_threshold_but_is_marked(material):
    """Limite conhecido do criterio das duas malhas.

    Medido, viga 20 x 2 x 2 celulas contra 30 x 3 x 3: o pico na borda do
    engaste cresce so 3,7% (abaixo dos 10%), entao o veredito sai "ok", com um
    maximo 18% acima de F L c / I. O numero nao e convergido de verdade. O
    veredito nao tem como saber isso pela comparacao de malhas; ele marca que o
    pico esta junto de um apoio e avisa. (Com o refino padrao, 8 tetraedros por
    tetraedro, o mesmo caso cresce 3,7% e leva 10 s; por isso o teste passa a
    malha fina a mao.)
    """
    verdict = stress_verdict(
        box_mesh((L, B, H), (20, 2, 2)),
        material,
        _cantilever_case(10.0),
        fine_mesh=box_mesh((L, B, H), (30, 3, 3)),
    )
    assert verdict.status == STATUS_OK
    assert 0.0 < verdict.growth < verdict.growth_limit
    assert verdict.location[0] < H / 2
    assert verdict.peak_near_support
    assert any("junto de um apoio" in note for note in verdict.notes)
    beam = 10.0 * L * (H / 2) / INERTIA
    assert 1.05 * beam < verdict.max_von_mises < 1.35 * beam


def test_no_yield_strength_means_no_safety_factor(material):
    no_yield = ElasticMaterial(material.youngs_modulus, material.poisson_ratio)
    verdict = stress_verdict(box_mesh((L, B, H), (4, 1, 1)), no_yield, _tension_case(100.0))
    assert verdict.status == STATUS_NO_YIELD
    assert verdict.converged
    assert verdict.safety_factor is None
    assert verdict.reinforce is None


def test_limits_come_from_argument_or_environment(material, monkeypatch):
    mesh, case = _l_bracket()
    # Limiar frouxo por argumento: o mesmo caso passa (e por isso o padrao e 10%).
    assert stress_verdict(mesh, material, case, growth_limit=0.5).status == STATUS_OK
    monkeypatch.setenv(ENV_GROWTH_LIMIT, "0.5")
    monkeypatch.setenv(ENV_REINFORCE_FRACTION, "0.01")
    by_env = stress_verdict(mesh, material, case)
    assert by_env.status == STATUS_OK
    assert by_env.growth_limit == 0.5
    assert by_env.reinforce.fraction == 0.01
    assert by_env.reinforce.n_elements > 0
    monkeypatch.setenv(ENV_GROWTH_LIMIT, "muito")
    with pytest.raises(ValueError, match=ENV_GROWTH_LIMIT):
        stress_verdict(mesh, material, case)


def test_fine_mesh_must_be_finer(material):
    mesh = box_mesh((L, B, H), (4, 1, 1))
    with pytest.raises(ValueError, match="mais elementos"):
        stress_verdict(mesh, material, _tension_case(1.0), fine_mesh=mesh)
    explicit = stress_verdict(
        mesh, material, _tension_case(100.0), fine_mesh=box_mesh((L, B, H), (8, 2, 2))
    )
    assert explicit.status == STATUS_OK
    assert explicit.safety_factor == pytest.approx(40.0, rel=1e-9)


def test_ignoring_everything_is_refused(material):
    mesh = box_mesh((L, B, H), (2, 1, 1))
    with pytest.raises(ValueError, match="peça inteira"):
        stress_verdict(
            mesh, material, _tension_case(1.0), ignore=lambda x: np.ones(x.shape[1], dtype=bool)
        )
