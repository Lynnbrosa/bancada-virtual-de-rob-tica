import math

import pytest
from pydantic import ValidationError

from bancada.robot.schema import Robot
from bancada.scenario.schema import Scenario


def test_robot_dimensions_need_units():
    robot = Robot.model_validate(
        {
            "name": "caixa",
            "bodies": [
                {
                    "name": "chassi",
                    "geometry": {"shape": "box", "size": ["200 mm", "150 mm", "50 mm"]},
                    "mass": "800 g",
                }
            ],
        }
    )
    assert robot.bodies[0].geometry.size == pytest.approx((0.2, 0.15, 0.05))
    assert robot.bodies[0].mass == pytest.approx(0.8)

    with pytest.raises(ValidationError):
        Robot.model_validate(
            {
                "name": "caixa",
                "bodies": [{"name": "c", "geometry": {"shape": "box", "size": [200, 150, 50]}}],
            }
        )


def test_ramp_scenario():
    friction = {
        "value": 0.8,
        "unit": "dimensionless",
        "source": {"note": "valor de exemplo para o teste do schema"},
        "confidence": "estimado",
    }
    scenario = Scenario.model_validate(
        {
            "name": "rampa",
            "world": {
                "type": "ramp",
                "angle": "20 deg",
                "length": "2 m",
                "width": "1 m",
                "friction": friction,
            },
        }
    )
    assert scenario.world.angle == pytest.approx(math.radians(20))
    assert scenario.gravity == 9.80665
