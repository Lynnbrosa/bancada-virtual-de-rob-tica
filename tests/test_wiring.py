"""Fase 6B, item 4 (dados): fio por pino com id, migracao e checagens eletricas."""

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from bancada.io import load_robot, load_scenario
from bancada.parts import load_library
from bancada.robot.compile import compile_robot
from bancada.robot.schema import Robot, Wire
from bancada.robot.wiring import check_motor_supply, check_wiring, expand_terminal_wires

ROOT = Path(__file__).parent.parent
EXAMPLE = ROOT / "examples" / "robo_4_rodas"
V1 = Path(__file__).parent / "fixtures" / "robot" / "robo_4_rodas_v1.yaml"


@pytest.fixture(scope="module")
def library():
    return load_library(ROOT / "parts").parts


@pytest.fixture(scope="module")
def example():
    return load_robot(EXAMPLE / "robo.yaml")


def _with_wires(robot: Robot, wires: list[tuple[str, str]]) -> Robot:
    return robot.model_copy(
        update={"wires": [Wire(id=f"t{i}", a=a, b=b) for i, (a, b) in enumerate(wires)]}
    )


def _pairs(robot: Robot) -> list[tuple[str, str]]:
    return [(w.a, w.b) for w in robot.wires]


# ---------------------------------------------------------------- migracao


def test_v1_document_loads_as_v2_with_ids():
    robot = load_robot(V1)
    assert robot.schema_version == 2
    assert [w.id for w in robot.wires] == ["w1", "w2", "w3", "w4", "w5", "w6"]
    # A migracao da leitura nao troca as pontas: so da id.
    assert robot.wires[0].a == "driver_dianteiro.vin"


def test_migrating_v1_example_gives_exactly_the_v2_example(library, example):
    """D4: o documento da versao 1 do robo_4_rodas, migrado e com os fios de
    terminal trocados por fios de pino, e o documento da versao 2 do exemplo."""
    migrated = expand_terminal_wires(load_robot(V1), library)
    assert migrated.model_dump() == example.model_dump()


def test_compiled_model_is_identical_before_and_after_migration(library, example):
    scenario = load_scenario(EXAMPLE / "rampa.yaml")
    old = compile_robot(load_robot(V1), library, scenario)
    new = compile_robot(example, library, scenario)
    assert [(s.mount, s.driver_mount, s.driver_channel) for s in old.motors] == [
        (s.mount, s.driver_mount, s.driver_channel) for s in new.motors
    ]
    assert old.battery_mount == new.battery_mount
    assert old.model.nq == new.model.nq and old.model.nbody == new.model.nbody
    assert np.array_equal(old.model.body_mass, new.model.body_mass)
    assert np.array_equal(old.model.body_inertia, new.model.body_inertia)
    assert np.array_equal(old.model.geom_size, new.model.geom_size)


def test_new_wire_without_id_gets_a_free_one():
    data = {
        "name": "r",
        "bodies": [],
        "wires": [{"id": "w1", "a": "x.p", "b": "y.p"}, {"a": "x.q", "b": "y.q"}],
    }
    assert [w.id for w in Robot.model_validate(data).wires] == ["w1", "w2"]


def test_duplicate_wire_ids_are_rejected():
    data = {
        "name": "r",
        "bodies": [],
        "wires": [{"id": "w1", "a": "x.p", "b": "y.p"}, {"id": "w1", "a": "x.q", "b": "y.q"}],
    }
    with pytest.raises(ValidationError, match="id repetido"):
        Robot.model_validate(data)


def test_expansion_is_idempotent(library, example):
    assert expand_terminal_wires(example, library).model_dump() == example.model_dump()


# ---------------------------------------------------------------- checagens


def test_example_robot_has_no_wiring_errors(library, example):
    report = check_wiring(example, library)
    assert report.findings == ()
    assert report.unchecked == ()


def test_inverted_polarity_is_an_error(library, example):
    wires = _pairs(example)
    wires[0] = ("driver_dianteiro.VIN", "bateria.NEG")
    wires[1] = ("driver_dianteiro.GND", "bateria.POS")
    report = check_wiring(_with_wires(example, wires), library)
    assert [f.rule for f in report.errors].count("polaridade") == 2
    assert "polaridade invertida" in report.errors[0].message


def test_output_wired_to_output_is_an_error(library, example):
    wires = [*_pairs(example), ("driver_dianteiro.M1A", "driver_traseiro.M1A")]
    report = check_wiring(_with_wires(example, wires), library)
    found = [f for f in report.errors if f.rule == "saida_em_saida"]
    assert len(found) == 1
    assert set(found[0].pins) == {"driver_dianteiro.M1A", "driver_traseiro.M1A"}


def test_incompatible_voltage_is_an_error(library, example):
    """A bateria entrega ate 12,6 V; a entrada PWM do driver aceita ate 5 V."""
    wires = [*_pairs(example), ("bateria.POS", "driver_dianteiro.M1PWM")]
    report = check_wiring(_with_wires(example, wires), library)
    found = [f for f in report.errors if f.rule == "tensao"]
    assert len(found) == 1
    assert "12,6 V" in found[0].message and "5 V" in found[0].message


def test_supply_below_the_minimum_is_an_error(library, example):
    """O encoder do motor entrega de 0 V para cima; a alimentacao do driver precisa
    de pelo menos 5,5 V. (Ligacao sem sentido, usada so para exercitar a regra.)"""
    wires = [("motor_de.ENC_A", "driver_dianteiro.VIN")]
    report = check_wiring(_with_wires(example, wires), library)
    assert any(f.rule == "tensao" and "pelo menos" in f.message for f in report.errors)


def test_required_pin_without_wire_is_an_error(library, example):
    wires = [w for w in _pairs(example) if w[0] != "motor_td.M2"]
    report = check_wiring(_with_wires(example, wires), library)
    found = [f for f in report.errors if f.rule == "pino_obrigatorio"]
    assert [f.pins for f in found] == [("motor_td.M2",)]


def test_unknown_pin_or_mount_is_an_error(library, example):
    wires = [
        *_pairs(example),
        ("motor_de.NAO_EXISTE", "bateria.POS"),
        ("fantasma.X", "bateria.POS"),
    ]
    report = check_wiring(_with_wires(example, wires), library)
    assert [f.rule for f in report.errors].count("ligacao") == 2


def test_motor_above_nominal_voltage_is_a_warning_not_an_error(library, example):
    """LiPo 3S cheia (12,6 V) num motor de 12 V nominais: 12,6 / 12 - 1 = +5%."""
    findings = check_motor_supply(example, library)
    assert len(findings) == 4
    assert all(f.severity == "aviso" for f in findings)
    assert "12,6 V" in findings[0].message and "+5%" in findings[0].message


def test_parts_without_pins_are_reported_as_unchecked():
    from tests import vehicle

    robot = vehicle.robot()
    report = check_wiring(robot, vehicle.library())
    assert report.findings == ()
    assert set(report.unchecked) == {m.name for m in robot.mounts}
