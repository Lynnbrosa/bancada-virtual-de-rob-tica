"""Peca impressa: nenhum fator e aplicado sem dado com fonte, e o mecanismo
funciona quando o dado vem. Os fatores destes testes sao inventados."""

from pathlib import Path

import numpy as np
import pytest

from bancada.core.quantity import Confidence, Quantity, Source
from bancada.parts.library import load_part
from bancada.structure import (
    ElasticMaterial,
    FaceForce,
    LoadCase,
    PrintData,
    Support,
    apply_infill,
    box_mesh,
    plane,
    printed_verdict,
    stress_verdict,
)
from bancada.structure.printed import NOTE_NOT_CONSIDERED, STATUS_NOT_VALIDATED

pytest.importorskip("skfem", exc_type=ImportError)

FIXTURES = Path(__file__).parent / "fixtures" / "structure"
L, B, H = 0.1, 0.01, 0.01
FORCE = 100.0
SIGMA = FORCE / (B * H)


def _factor(value: float) -> Quantity:
    return Quantity(
        value=value,
        unit="dimensionless",
        source=Source(note="fator fictício, só para o teste"),
        confidence=Confidence.MEDIDO,
    )


@pytest.fixture(scope="module")
def material() -> ElasticMaterial:
    return ElasticMaterial.from_part(load_part(FIXTURES / "material_estrutural_ficticio.yaml"))


@pytest.fixture(scope="module")
def mesh():
    return box_mesh((L, B, H), (4, 1, 1))


@pytest.fixture(scope="module")
def case() -> LoadCase:
    return LoadCase(
        name="tração pura",
        supports=(
            Support(plane(0, 0.0), (True, False, False)),
            Support(plane(1, 0.0), (False, True, False)),
            Support(plane(2, 0.0), (False, False, True)),
        ),
        loads=(FaceForce(plane(0, L), (FORCE, 0.0, 0.0)),),
    )


@pytest.fixture(scope="module")
def solid(mesh, material, case):
    return stress_verdict(mesh, material, case)


@pytest.mark.parametrize("data", [None, PrintData(), PrintData(layer_normal=(0.0, 0.0, 1.0))])
def test_without_sourced_data_nothing_is_applied(mesh, material, case, solid, data):
    assert apply_infill(material, data) is material
    printed = printed_verdict(mesh, material, case, data)
    assert not printed.considered
    assert printed.applied_factors == {}
    assert printed.status == solid.status
    assert printed.safety_factor == solid.safety_factor
    assert printed.safety_factor_across_layers is None
    assert np.array_equal(printed.base.result.displacements, solid.result.displacements)
    assert np.array_equal(printed.base.result.vertex_stress, solid.result.vertex_stress)
    # O relatorio diz que orientacao e preenchimento ficaram de fora.
    assert NOTE_NOT_CONSIDERED in printed.notes
    assert "não foram considerados" in NOTE_NOT_CONSIDERED


def test_factors_must_be_sourced_quantities():
    with pytest.raises(TypeError, match="Quantity com fonte"):
        PrintData(infill_strength_factor=0.5)
    with pytest.raises(ValueError, match="entre 0"):
        PrintData(infill_strength_factor=_factor(1.2))
    with pytest.raises(ValueError, match="layer_normal"):
        PrintData(strength_factor_across_layers=_factor(0.5))
    with pytest.raises(ValueError):
        PrintData(
            infill_modulus_factor=Quantity(
                value=0.5,
                unit="MPa",
                source=Source(note="unidade errada de propósito"),
                confidence=Confidence.MEDIDO,
            )
        )


def test_infill_factors_scale_strength_and_modulus(mesh, material, case, solid):
    data = PrintData(infill_strength_factor=_factor(0.5), infill_modulus_factor=_factor(0.25))
    effective = apply_infill(material, data)
    assert effective.yield_strength == pytest.approx(0.5 * material.yield_strength)
    assert effective.youngs_modulus == pytest.approx(0.25 * material.youngs_modulus)
    assert effective.poisson_ratio == material.poisson_ratio

    printed = printed_verdict(mesh, material, case, data)
    assert printed.considered
    assert printed.status == STATUS_NOT_VALIDATED
    assert printed.applied_factors == {
        "infill_strength_factor": 0.5,
        "infill_modulus_factor": 0.25,
    }
    # Carga em forca: a tensao nao muda, o limite cai pela metade e o
    # deslocamento e 4 vezes maior.
    assert printed.safety_factor == pytest.approx(0.5 * solid.safety_factor, rel=1e-9)
    assert printed.base.result.displacements == pytest.approx(
        4.0 * solid.result.displacements, rel=1e-9, abs=1e-15
    )
    assert any("Orientação de impressão não foi considerada" in n for n in printed.notes)
    assert any("não validado" in n.lower() for n in printed.notes)


def test_direction_factors_use_tension_across_layers(mesh, material, case, solid):
    # Camadas empilhadas em x: a tracao em x atravessa as camadas.
    across = PrintData(
        layer_normal=(2.0, 0.0, 0.0),
        strength_factor_in_plane=_factor(0.8),
        strength_factor_across_layers=_factor(0.4),
    )
    printed = printed_verdict(mesh, material, case, across)
    assert printed.status == STATUS_NOT_VALIDATED
    assert printed.max_tension_across_layers == pytest.approx(SIGMA, rel=1e-9)
    assert printed.safety_factor_von_mises == pytest.approx(0.8 * solid.safety_factor, rel=1e-9)
    assert printed.safety_factor_across_layers == pytest.approx(
        0.4 * material.yield_strength / SIGMA, rel=1e-9
    )
    assert printed.safety_factor == pytest.approx(0.4 * solid.safety_factor, rel=1e-9)
    assert any("Preenchimento não foi considerado" in n for n in printed.notes)

    # Camadas empilhadas em z: a tracao em x corre dentro das camadas e nada
    # atravessa. Vale so o fator no plano.
    along = PrintData(
        layer_normal=(0.0, 0.0, 1.0),
        strength_factor_in_plane=_factor(0.8),
        strength_factor_across_layers=_factor(0.4),
    )
    printed = printed_verdict(mesh, material, case, along)
    assert printed.max_tension_across_layers == pytest.approx(0.0, abs=1e-6 * SIGMA)
    assert printed.safety_factor == pytest.approx(0.8 * solid.safety_factor, rel=1e-9)


def test_compression_across_layers_does_not_count(mesh, material):
    squeeze = LoadCase(
        name="compressão",
        supports=(
            Support(plane(0, 0.0), (True, False, False)),
            Support(plane(1, 0.0), (False, True, False)),
            Support(plane(2, 0.0), (False, False, True)),
        ),
        loads=(FaceForce(plane(0, L), (-FORCE, 0.0, 0.0)),),
    )
    data = PrintData(layer_normal=(1.0, 0.0, 0.0), strength_factor_across_layers=_factor(0.4))
    printed = printed_verdict(mesh, material, squeeze, data)
    assert printed.max_tension_across_layers == 0.0
    assert printed.safety_factor_across_layers == float("inf")
    assert printed.safety_factor == pytest.approx(material.yield_strength / SIGMA, rel=1e-9)


def test_not_converged_base_gives_no_printed_factor(material):
    corner = box_mesh(
        (0.06, 0.01, 0.06), (3, 1, 3), keep=lambda c: ~((c[:, 0] > 0.02) & (c[:, 2] > 0.02))
    )
    case = LoadCase(
        name="cantoneira",
        supports=(Support(plane(2, 0.06)),),
        loads=(FaceForce(plane(0, 0.06), (0.0, 0.0, -10.0)),),
    )
    data = PrintData(infill_strength_factor=_factor(0.5))
    printed = printed_verdict(corner, material, case, data)
    assert printed.status == "nao_convergido"
    assert printed.safety_factor is None
