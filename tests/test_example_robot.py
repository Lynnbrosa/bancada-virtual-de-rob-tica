"""O robo exemplo da Fase 1, com as pecas reais da biblioteca."""

import math
from pathlib import Path

import numpy as np
import pytest

from bancada.analytic import max_incline
from bancada.core import Quantity
from bancada.io import load_robot, load_scenario
from bancada.parts import load_library
from bancada.power import derive_motor_constants
from bancada.robot.compile import compile_robot
from bancada.sim.incline import climb, vehicle_case, with_angle
from bancada.sim.run import run

ROOT = Path(__file__).parent.parent
EXAMPLE = ROOT / "examples" / "robo_4_rodas"


@pytest.fixture(scope="module")
def setup():
    report = load_library(ROOT / "parts")
    assert report.ok, report.errors
    return load_robot(EXAMPLE / "robo.yaml"), report.parts, load_scenario(EXAMPLE / "rampa.yaml")


def test_real_motor_constants_reproduce_the_datasheet_curve(setup):
    _, library, _ = setup
    motor = library["pololu.37d-12v-50-1-encoder"]
    k = derive_motor_constants(motor)
    # Ponto de potencia maxima do datasheet (p. 13): 100 kg.mm, 98 rpm, 2,7 A a 12 V.
    # Nao foi usado para derivar as constantes, entao e uma conferencia independente.
    # A velocidade tem folga de 8% porque o proprio datasheet diverge em 5%: a reta
    # entre os extremos publicados (200 rpm em vazio, 210 kg.mm travado) da 105 rpm
    # neste ponto, e o datasheet informa 98 rpm.
    torque = 100 * 9.80665e-3  # kgf.mm -> N.m
    current = k.no_load_current + torque / k.kt
    speed = (12.0 - k.resistance * current) / k.ke
    assert current == pytest.approx(2.7, rel=0.03)
    assert speed * 60 / (2 * math.pi) == pytest.approx(98, rel=0.08)


def test_example_max_incline_matches_analytic_within_5_percent(setup):
    robot, library, scenario = setup
    analytic = max_incline(vehicle_case(compile_robot(robot, library, scenario)))
    assert analytic.binding == "tracao"
    assert climb(robot, library, scenario, 0.95 * analytic.angle, EXAMPLE)[0]
    assert not climb(robot, library, scenario, 1.05 * analytic.angle, EXAMPLE)[0]


def test_four_stalled_motors_stay_under_the_battery_rating(setup):
    # Quatro motores travados, direto pelo modelo eletrico: a corrente total tem
    # que ficar abaixo dos 66 A nominais do pack e o barramento acima da
    # subtensao do driver.
    robot, library, scenario = setup
    compiled = compile_robot(robot, library, with_angle(scenario, math.radians(80)))
    trace = run(compiled, lambda t, w: np.ones(4), 0.3)
    assert trace.battery_current.max() < 66
    assert trace.battery_current.max() > 15  # perto de 4 x 5,4 A menos a queda
    assert not trace.flags["driver_undervoltage"]
    assert not trace.flags["driver_current_limited"]


def test_winding_heating_follows_the_thermal_model(setup):
    # O motor real nao tem dados termicos publicados. Com valores hipoteticos, a
    # temperatura da serie tem que bater com a integracao independente de
    # C * dT/dt = R(T) * I^2 - (T - T_amb) / Rth feita aqui por Euler.
    robot, library, scenario = setup

    def hypothetical(value, unit):
        return Quantity(
            value=value,
            unit=unit,
            source={"note": "hipotetico, so para o teste"},
            confidence="estimado",
        )

    motor = library["pololu.37d-12v-50-1-encoder"].model_copy(
        update={
            "thermal_resistance_winding_ambient": hypothetical(8, "K/W"),
            "thermal_capacitance": hypothetical(20, "J/K"),
        }
    )
    library = {**library, motor.id: motor}
    # Chassi de 100 kg numa rampa de 20 graus: os motores nao vencem a carga e
    # ficam praticamente travados, puxando corrente alta.
    heavy = robot.model_copy(
        update={"bodies": [robot.bodies[0].model_copy(update={"mass": 100.0}), *robot.bodies[1:]]}
    )
    compiled = compile_robot(heavy, library, with_angle(scenario, math.radians(20)))
    trace = run(compiled, lambda t, w: np.ones(4), 2.0)
    assert np.abs(trace.motor_current[-1]).min() > 4

    from bancada.power import copper_resistance_factor

    k = derive_motor_constants(motor)
    ambient, dt, temp = scenario.ambient_temperature, 0.001, scenario.ambient_temperature
    for current in trace.motor_current[:, 0]:
        r = k.resistance * copper_resistance_factor(temp, ambient)
        temp += dt * (r * current**2 - (temp - ambient) / 8) / 20
    simulated = trace.winding_temperature[-1, 0]
    assert simulated - ambient > 3  # aqueceu de verdade
    assert simulated - ambient == pytest.approx(temp - ambient, rel=0.01)
    # O barramento tem que ter usado a resistencia quente: pela malha do motor,
    # R(T) = (V_bus - Ke * w) / I - R_driver. A temperatura registrada no passo k
    # ja inclui o aquecimento do proprio passo, entao a resistencia usada no
    # ultimo passo e a da temperatura do penultimo.
    r_drv = library["pololu.dual-vnh5019-shield"].on_resistance.si
    implied = (trace.bus_voltage[-1] - k.ke * trace.motor_speed[-1, 0]) / trace.motor_current[
        -1, 0
    ] - r_drv
    hot = k.resistance * copper_resistance_factor(trace.winding_temperature[-2, 0], ambient)
    assert implied == pytest.approx(hot, rel=1e-9)
    assert hot > 1.01 * k.resistance
