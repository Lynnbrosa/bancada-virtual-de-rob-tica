import math
from pathlib import Path

import pytest
import yaml

from bancada.cli import main
from bancada.parts import Battery, DCGearMotor, MotorDriver, ReviewStatus, load_library

FIXTURES = Path(__file__).parent / "fixtures" / "parts"


def test_fixture_library_loads():
    report = load_library(FIXTURES)
    assert report.ok, report.errors
    assert set(report.parts) == {
        "teste.motor-ficticio",
        "teste.bateria-ficticia",
        "teste.driver-ficticio",
    }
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
