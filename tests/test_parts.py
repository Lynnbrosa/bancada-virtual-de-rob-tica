import math
from datetime import date
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from bancada.cli import main
from bancada.parts import (
    PART_MODELS,
    Battery,
    DCGearMotor,
    MotorDriver,
    ReviewStatus,
    load_library,
)
from bancada.parts.review import coverage
from bancada.parts.spec import field_specs, template

FIXTURES = Path(__file__).parent / "fixtures" / "parts"


def test_fixture_library_loads():
    report = load_library(FIXTURES)
    assert report.ok, report.errors
    assert {"teste.motor-ficticio", "teste.bateria-ficticia", "teste.driver-ficticio"} <= set(
        report.parts
    )
    assert isinstance(report.parts["teste.motor-ficticio"], DCGearMotor)
    assert isinstance(report.parts["teste.bateria-ficticia"], Battery)
    assert isinstance(report.parts["teste.driver-ficticio"], MotorDriver)


def test_values_arrive_in_si():
    motor = load_library(FIXTURES).parts["teste.motor-ficticio"]
    assert motor.no_load_speed.si == pytest.approx(100 * 2 * math.pi / 60)
    assert motor.mass.si == pytest.approx(0.1)
    assert motor.review_status is ReviewStatus.NAO_REVISADO


def _write(tmp_path: Path, name: str, data: dict) -> None:
    (tmp_path / name).write_text(yaml.safe_dump(data), encoding="utf-8")


def _driver() -> dict:
    return yaml.safe_load((FIXTURES / "driver_ficticio.yaml").read_text(encoding="utf-8"))


def test_unknown_field_is_an_error(tmp_path):
    data = _driver()
    data["campo_inventado"] = 1
    _write(tmp_path, "d.yaml", data)
    report = load_library(tmp_path)
    assert not report.ok


def test_driver_needs_exactly_one_loss_model(tmp_path):
    data = _driver()
    del data["on_resistance"]
    _write(tmp_path, "d.yaml", data)
    report = load_library(tmp_path)
    assert "on_resistance ou voltage_drop" in report.errors[0][1]


def test_duplicate_id_is_reported(tmp_path):
    _write(tmp_path, "a.yaml", _driver())
    _write(tmp_path, "b.yaml", _driver())
    report = load_library(tmp_path)
    assert len(report.parts) == 1
    assert "id duplicado" in report.errors[0][1]


def test_one_bad_file_does_not_hide_the_good_ones(tmp_path):
    _write(tmp_path, "ok.yaml", _driver())
    (tmp_path / "ruim.yaml").write_text("id: [nao fecha", encoding="utf-8")
    report = load_library(tmp_path)
    assert len(report.parts) == 1
    assert len(report.errors) == 1


def test_cli_validate_exit_codes(tmp_path, capsys):
    assert main(["parts", "validate", str(FIXTURES)]) == 0
    (tmp_path / "ruim.yaml").write_text("id: x\ncategory: nao_existe\n", encoding="utf-8")
    assert main(["parts", "validate", str(tmp_path)]) == 1
    assert main(["parts", "validate", str(tmp_path / "nao_existe")]) == 2


# --- Fase 4: todas as categorias ---

CATEGORIES = sorted(PART_MODELS)


def _fixture(category: str) -> dict:
    parts = load_library(FIXTURES).parts
    part = next(p for p in parts.values() if p.category == category)
    return part.model_dump(mode="json", exclude_none=True)


def test_every_category_has_a_schema_and_a_fixture():
    in_fixtures = {p.category for p in load_library(FIXTURES).parts.values()}
    assert in_fixtures == set(PART_MODELS)
    assert len(PART_MODELS) == 27


@pytest.mark.parametrize("category", CATEGORIES)
def test_every_quantity_of_every_category_rejects_the_wrong_dimension(category):
    model = PART_MODELS[category]
    data = _fixture(category)
    model.model_validate(data)
    checked = 0
    for spec in field_specs(model):
        if spec.kind != "quantity" or spec.name not in data:
            continue
        # "candela" nao tem a dimensao de nenhum campo de nenhuma peca.
        broken = {**data, spec.name: {**data[spec.name], "unit": "candela"}}
        with pytest.raises(ValidationError):
            model.model_validate(broken)
        checked += 1
    assert checked >= 1


@pytest.mark.parametrize("category", CATEGORIES)
def test_every_number_needs_a_source(category):
    model = PART_MODELS[category]
    data = _fixture(category)
    name = next(s.name for s in field_specs(model) if s.kind == "quantity" and s.name in data)
    without = {**data, name: {**data[name], "source": {}}}
    with pytest.raises(ValidationError):
        model.model_validate(without)


@pytest.mark.parametrize("category", CATEGORIES)
def test_template_lists_every_field_and_is_not_a_valid_part(category, tmp_path):
    model = PART_MODELS[category]
    text = template(model, category)
    for spec in field_specs(model):
        assert f"\n{spec.name}:" in text
    path = tmp_path / "gabarito.yaml"
    path.write_text(text, encoding="utf-8")
    assert not load_library(tmp_path).ok


def test_spec_reads_dimension_curve_axes_and_choices():
    specs = {s.name: s for s in field_specs(PART_MODELS["stepper_motor"])}
    assert specs["holding_torque"].dimension == "N*m" and specs["holding_torque"].required
    assert specs["torque_speed_curve"].curve_dimensions == ("rad/s", "N*m")
    assert not specs["torque_speed_curve"].required
    assert specs["phases"].kind == "integer"
    assert field_specs(PART_MODELS["bearing"])[1].choices[0] == "ball"
    friction = {s.name: s for s in field_specs(PART_MODELS["material"])}["friction_coefficients"]
    assert friction.kind == "quantity_map" and friction.dimension == "dimensionless"
    battery = {s.name: s for s in field_specs(PART_MODELS["battery"])}
    assert battery["discharge_curve"].curve_dimensions == ("dimensionless", "V")


def test_category_rules():
    bearing = _fixture("bearing")
    bearing["bore"] = {**bearing["bore"], "value": 5}
    with pytest.raises(ValidationError, match="bore"):
        PART_MODELS["bearing"].model_validate(bearing)

    regulator = _fixture("voltage_regulator")
    regulator["efficiency"] = {**regulator["efficiency"], "value": 90}
    with pytest.raises(ValidationError, match="fracao"):
        PART_MODELS["voltage_regulator"].model_validate(regulator)
    # 90% escrito como porcentagem vale: o pint converte para 0,9.
    regulator["efficiency"] = {**regulator["efficiency"], "value": 90, "unit": "percent"}
    assert PART_MODELS["voltage_regulator"].model_validate(regulator).efficiency.si == 0.9

    actuator = _fixture("linear_actuator")
    actuator["duty_cycle"] = {**actuator["duty_cycle"], "value": 25}
    with pytest.raises(ValidationError, match="fracao"):
        PART_MODELS["linear_actuator"].model_validate(actuator)


def test_units_of_the_new_dimensions_reach_si():
    motor = PART_MODELS["brushless_motor"].model_validate(
        {**_fixture("brushless_motor"), "speed_constant": _q(920, "rpm/V")}
    )
    # 920 rpm/V = 920 * 2 pi / 60 rad/s por volt.
    assert motor.speed_constant.si == pytest.approx(920 * 2 * math.pi / 60)
    mcu = PART_MODELS["microcontroller"].model_validate(
        {**_fixture("microcontroller"), "flash": _q(4, "MiB")}
    )
    assert mcu.flash.si == 4 * 2**20 * 8  # em bits
    imu = PART_MODELS["imu"].model_validate(
        {**_fixture("imu"), "accel_range": _q(16, "standard_gravity")}
    )
    assert imu.accel_range.si == pytest.approx(16 * 9.80665)


def _q(value, unit):
    return {
        "value": value,
        "unit": unit,
        "source": {"url": "https://example.com/ficticio.pdf", "page": 1},
        "confidence": "datasheet",
    }


def test_approval_must_be_signed():
    data = _fixture("wheel")
    with pytest.raises(ValidationError, match="reviewed_by"):
        PART_MODELS["wheel"].model_validate({**data, "review_status": "aprovado"})
    signed = {
        **data,
        "review_status": "aprovado",
        "reviewed_by": "Ana",
        "reviewed_on": "2026-12-19",
    }
    assert PART_MODELS["wheel"].model_validate(signed).review_status is ReviewStatus.APROVADO


def test_coverage_counts_approved_parts_per_category():
    parts = dict(load_library(FIXTURES).parts)
    rows = {c.category: c for c in coverage(parts)}
    assert len(rows) == 27 and all(c.total == 1 and c.approved == 0 for c in rows.values())
    wheel = next(p for p in parts.values() if p.category == "wheel")
    parts[wheel.id] = wheel.model_copy(
        update={
            "review_status": ReviewStatus.APROVADO,
            "reviewed_by": "Ana",
            "reviewed_on": date(2026, 12, 19),
        }
    )
    assert {c.category: c.approved for c in coverage(parts)}["wheel"] == 1


def test_no_real_part_is_approved_without_a_reviewer():
    """A biblioteca real: toda peca aprovada tem assinatura (o schema garante), e
    este teste falha se alguem relaxar a regra."""
    for part in load_library(Path(__file__).parent.parent / "parts").parts.values():
        if part.review_status is ReviewStatus.APROVADO:
            assert part.reviewed_by and part.reviewed_on
