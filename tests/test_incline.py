"""Criterio de pronto da Fase 1: a inclinacao maxima simulada bate com o calculo
analitico dentro de 5%, em cada um dos regimes que podem limitar a subida.

Cada caso roda duas simulacoes: 5% abaixo do angulo analitico o robo tem que
subir; 5% acima, nao pode.
"""

import math

import pytest

from bancada.analytic import max_incline
from bancada.robot.compile import compile_robot
from bancada.sim.incline import climb, max_incline_sim, vehicle_case
from tests import vehicle


def _library(**overrides):
    lib = dict(vehicle.library())
    for part_id, fields in overrides.items():
        part = lib[part_id]
        updates = {
            name: getattr(part, name).model_copy(update={"value": value})
            for name, value in fields.items()
        }
        lib[part_id] = part.model_copy(update=updates)
    return lib


# (robo, atrito, biblioteca, regime esperado)
CASES = {
    # Robo leve, atrito baixo: as rodas patinam antes de faltar torque.
    "tracao": (vehicle.robot("1 kg"), 0.6, _library(), "tracao"),
    # Carga pesada, atrito alto: falta torque. O driver ficticio limita em 3 A.
    "torque_limite_do_driver": (vehicle.robot("12 kg"), 1.5, _library(), "torque"),
    # Mesmo caso sem o limite do driver e com bateria fraca: quem manda e a queda
    # de tensao da bateria com os quatro motores puxando junto.
    "torque_queda_da_bateria": (
        vehicle.robot("12 kg"),
        1.5,
        _library(
            **{
                "teste.driver-ficticio": {"peak_current": 30},
                "teste.bateria-ficticia": {"internal_resistance": 800},  # mohm
            }
        ),
        "torque",
    ),
    # Chassi alto: o centro de massa passa do contato traseiro antes de patinar.
    "tombamento": (vehicle.robot("1 kg", "400 mm"), 2.0, _library(), "tombamento"),
}


@pytest.mark.parametrize("name", CASES)
def test_max_incline_matches_analytic_within_5_percent(name):
    robot, friction, library, regime = CASES[name]
    scenario = vehicle.ramp(friction)
    analytic = max_incline(vehicle_case(compile_robot(robot, library, scenario)))
    assert analytic.binding == regime

    climbs_below, trace, _ = climb(robot, library, scenario, 0.95 * analytic.angle)
    assert climbs_below, f"nao subiu a 95% do angulo analitico ({math.degrees(analytic.angle):.2f})"
    climbs_above, stalled, _ = climb(robot, library, scenario, 1.05 * analytic.angle)
    assert not climbs_above, "subiu a 105% do angulo analitico"

    if name == "torque_limite_do_driver":
        assert stalled.flags["driver_current_limited"]
    if name == "torque_queda_da_bateria":
        assert not trace.flags["driver_current_limited"]
        # A queda tem que ser grande o bastante para o caso testar o que promete.
        assert trace.bus_voltage.min() < 0.8 * 12.6


def test_bisection_finds_the_traction_limit():
    robot, friction, library, _ = CASES["tracao"]
    scenario = vehicle.ramp(friction)
    expected = math.atan(friction)  # tan(angulo) = mu
    found = max_incline_sim(
        robot, library, scenario, lo=0.9 * expected, hi=1.1 * expected, tolerance=math.radians(0.25)
    )
    assert found == pytest.approx(expected, rel=0.02)


def test_result_does_not_depend_on_the_rotor_inertia_value():
    # A inercia do rotor e um parametro estimado. O veredito de regime nao pode
    # depender dela: dez vezes mais inercia, mesma resposta.
    robot, friction, _, _ = CASES["tracao"]
    library = _library(**{"teste.motor-ficticio": {"rotor_inertia": 0.01}})
    scenario = vehicle.ramp(friction)
    angle = math.atan(friction)
    assert climb(robot, library, scenario, 0.95 * angle)[0]
    assert not climb(robot, library, scenario, 1.05 * angle)[0]
