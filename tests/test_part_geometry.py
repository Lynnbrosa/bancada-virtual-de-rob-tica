"""Fase 6B, item 1: corpo, pontos de fixacao e pinos das pecas."""

import copy
import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import TypeAdapter, ValidationError

from bancada.parts.geometry import MountPoint, Pin, Placement
from bancada.parts.library import load_library
from bancada.parts.registry import Part

REAL = Path(__file__).parent.parent / "parts"
MOTOR = REAL / "motores" / "pololu-37d-12v-50-1-encoder.yaml"

SRC = {"source": {"note": "teste"}, "confidence": "estimado"}


def _raw(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _validate(data: dict):
    return TypeAdapter(Part).validate_python(data)


def test_the_three_real_parts_have_body_and_pins():
    lib = load_library(REAL)
    assert not lib.errors
    # Materiais (parts/materiais) nao tem corpo nem pinos.
    parts = [p for p in lib.parts.values() if p.category != "material"]
    assert len(parts) == 3
    for part in parts:
        assert part.frame, part.id
        assert part.envelope, part.id
        assert part.pins, part.id
    motor = lib.parts["pololu.37d-12v-50-1-encoder"]
    assert {m.name for m in motor.mounts} == {"eixo", "flange"}
    assert motor.model_3d is not None and motor.model_3d.redistributable is False


def test_real_models_without_license_are_link_only():
    for part in load_library(REAL).parts.values():
        if part.model_3d is None:
            continue
        assert part.model_3d.license == "nao_declarada"
        assert part.model_3d.file is None
        assert part.model_3d.sha256


@pytest.mark.parametrize(
    "path",
    [
        ("mounts", 0, "diameter"),
        ("mounts", 0, "at"),
        ("mounts", 1, "circle_diameter"),
        ("pins", 0, "voltage_max"),
        ("envelope", 0, "length"),
    ],
)
@pytest.mark.parametrize("drop", ["source", "confidence"])
def test_mount_pin_and_envelope_numbers_need_a_source(path, drop):
    """A regra da fonte vale para os blocos novos: tirar a fonte ou a confianca de
    qualquer numero de ponto de fixacao, pino ou corpo invalida a peca."""
    data = _raw(MOTOR)
    _validate(copy.deepcopy(data))
    node = data
    for key in path:
        node = node[key]
    del node[drop]
    with pytest.raises(ValidationError):
        _validate(data)


def test_datasheet_placement_needs_url_and_measured_needs_note():
    with pytest.raises(ValidationError):
        Placement(source={}, confidence="datasheet")
    with pytest.raises(ValidationError):
        Placement(source={}, confidence="medido")
    Placement(source={"url": "https://exemplo.invalid/d.pdf"}, confidence="datasheet")


def test_model_without_redistribution_cannot_carry_a_file():
    data = _raw(MOTOR)
    data["model_3d"]["file"] = "modelo.step"
    with pytest.raises(ValidationError, match="fora do repo"):
        _validate(data)


def test_mount_type_requires_its_dimensions():
    at = {"xyz": [0, 0, 0], **SRC}
    with pytest.raises(ValidationError, match="exige diameter"):
        MountPoint(name="e", type="eixo_d", at=at)
    with pytest.raises(ValidationError, match="circulo_de_furos exige"):
        MountPoint(name="f", type="circulo_de_furos", at=at, count=4)
    MountPoint(name="face", type="face", at=at)


def test_pin_needs_voltage_range_unless_ground():
    Pin(name="GND", role="terra", direction="passivo")
    with pytest.raises(ValidationError, match="voltage_min e voltage_max"):
        Pin(name="VIN", role="alimentacao", direction="entrada")
    v = {"unit": "V", **SRC}
    with pytest.raises(ValidationError, match="maior que"):
        Pin(
            name="VIN",
            role="alimentacao",
            direction="entrada",
            voltage_min={"value": 9, **v},
            voltage_max={"value": 5, **v},
        )


def test_duplicate_mount_or_pin_names_are_rejected():
    data = _raw(MOTOR)
    data["pins"].append(copy.deepcopy(data["pins"][0]))
    with pytest.raises(ValidationError, match="pinos com nome repetido"):
        _validate(data)


def test_placement_rotation_is_orthonormal_and_follows_axis_and_ref():
    p = Placement(xyz=(1, 2, 3), unit="mm", axis=(0, 0, 2), ref=(1, 1, 0), **SRC)
    x, y, z = (np.array(v) for v in p.rotation())
    r = np.column_stack([x, y, z])
    assert np.allclose(r.T @ r, np.eye(3), atol=1e-12)
    assert np.linalg.det(r) == pytest.approx(1.0)
    assert np.allclose(z, [0, 0, 1])
    assert np.allclose(x, [math.sqrt(0.5), math.sqrt(0.5), 0])
    assert p.xyz_si == pytest.approx((0.001, 0.002, 0.003))
    # Sem ref, o X sai deterministico e perpendicular a Z.
    q = Placement(axis=(0, 1, 0), **SRC)
    xq, _, zq = q.rotation()
    assert abs(np.dot(xq, zq)) < 1e-12
    with pytest.raises(ValidationError, match="paralelo"):
        Placement(axis=(0, 0, 1), ref=(0, 0, 3), **SRC)


def test_motor_flange_circle_matches_the_hexagon_of_the_datasheet():
    """A Pololu informa furos vizinhos a 15,5 mm num hexagono regular. Num hexagono
    regular o lado e igual ao raio do circulo circunscrito, entao o circulo de
    furacao tem 2 x 15,5 = 31 mm."""
    motor = load_library(REAL).parts["pololu.37d-12v-50-1-encoder"]
    flange = next(m for m in motor.mounts if m.name == "flange")
    radius = flange.circle_diameter.si / 2
    chord = 2 * radius * math.sin(math.pi / flange.count)
    assert chord == pytest.approx(0.0155, rel=1e-9)
