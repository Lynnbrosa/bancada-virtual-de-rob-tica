import math

import pytest
import yaml

from bancada.cli import main
from bancada.io import load_scenario
from bancada.scenario.measure import friction_from_slip_angles
from tests.test_example_robot import EXAMPLE


def test_friction_is_the_mean_tangent_of_the_slip_angles():
    # Todas as repeticoes a 45 graus: tan = 1, desvio zero.
    assert friction_from_slip_angles([45, 45, 45]) == pytest.approx((1.0, 0.0))
    mean, tol = friction_from_slip_angles([30, 40])
    t30, t40 = math.tan(math.radians(30)), math.tan(math.radians(40))
    assert mean == pytest.approx((t30 + t40) / 2)
    # Desvio padrao amostral de dois pontos: |a - b| / raiz(2). Tolerancia = 2 desvios.
    assert tol == pytest.approx(2 * abs(t40 - t30) / math.sqrt(2) / mean)


def test_needs_repetitions_and_sane_angles():
    with pytest.raises(ValueError):
        friction_from_slip_angles([35])
    with pytest.raises(ValueError):
        friction_from_slip_angles([35, 95])


def test_cli_marks_the_scenario_friction_as_measured(tmp_path):
    path = tmp_path / "rampa.yaml"
    path.write_text((EXAMPLE / "rampa.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    assert (
        main(
            [
                "scenario",
                "set-friction",
                str(path),
                "34",
                "35",
                "36",
                "35",
                "34",
                "--note",
                "piso de madeira",
            ]
        )
        == 0
    )
    friction = load_scenario(path).world.friction
    assert friction.confidence.value == "medido"
    assert friction.value == pytest.approx(math.tan(math.radians(34.8)), rel=1e-2)
    assert "5 repeticoes" in friction.source.note and "piso de madeira" in friction.source.note
    assert yaml.safe_load(path.read_text(encoding="utf-8"))["world"]["type"] == "ramp"
    assert main(["scenario", "set-friction", str(path), "34"]) == 2
