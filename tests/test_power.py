"""Modelo eletrico e termico contra casos analiticos.

Os numeros destes testes sao inventados para dar contas redondas; nao sao de
nenhuma peca real.
"""

import math

import numpy as np
import pytest

from bancada.parts import load_library
from bancada.power import (
    BusInputs,
    BusParams,
    ThermalNode,
    battery_model,
    copper_resistance_factor,
    derive_motor_constants,
    solve_bus,
)
from tests.test_parts import FIXTURES


def _params(n=1, r_int=0.0, limit=1e9, r_drv=0.0, v_drop=0.0, fixed=0.0):
    return BusParams(
        motor_resistance=np.full(n, 2.0),
        kt=np.full(n, 0.5),
        ke=np.full(n, 0.5),
        driver_resistance=np.full(n, r_drv),
        driver_voltage_drop=np.full(n, v_drop),
        driver_current_limit=np.full(n, limit),
        battery_resistance=r_int,
        fixed_current=fixed,
    )


def _inputs(n=1, voc=12.0, duty=1.0, omega=0.0, enabled=True):
    return BusInputs(
        voc=voc,
        duty=np.full(n, duty),
        omega=np.full(n, omega),
        enabled=np.full(n, enabled),
    )


def test_motor_constants_reproduce_both_datasheet_points():
    motor = load_library(FIXTURES).parts["teste.motor-ficticio"]
    k = derive_motor_constants(motor)
    v, i0 = motor.nominal_voltage.si, motor.no_load_current.si
    # Travado: I = V / R tem que dar a corrente e o torque de travamento.
    i_stall = v / k.resistance
    assert i_stall == pytest.approx(motor.stall_current.si)
    assert k.kt * (i_stall - i0) == pytest.approx(motor.stall_torque.si)
    # Em vazio: na velocidade do datasheet a corrente tem que ser I0 (torque util zero).
    i_free = (v - k.ke * motor.no_load_speed.si) / k.resistance
    assert i_free == pytest.approx(i0)


def test_stall_with_ideal_battery_is_ohms_law():
    s = solve_bus(_params(), _inputs())
    assert s.bus_voltage == pytest.approx(12.0)
    assert s.motor_current[0] == pytest.approx(6.0)  # 12 V / 2 ohm
    assert s.em_torque[0] == pytest.approx(3.0)  # 0,5 N*m/A * 6 A


def test_no_current_at_back_emf_speed():
    # 12 V / 0,5 V*s/rad = 24 rad/s: forca contraeletromotriz igual a tensao aplicada.
    s = solve_bus(_params(), _inputs(omega=24.0))
    assert s.motor_current[0] == pytest.approx(0.0, abs=1e-12)


def test_battery_sag_with_n_identical_stalled_motors():
    # n motores iguais travados em paralelo, duty 1:
    # I_cada = Voc / (R + n * R_int)   (divisor resistivo)
    n, r_int = 4, 0.5
    s = solve_bus(_params(n=n, r_int=r_int), _inputs(n=n))
    i_each = 12.0 / (2.0 + n * r_int)
    assert s.motor_current == pytest.approx(np.full(n, i_each))
    assert s.bus_voltage == pytest.approx(12.0 - r_int * n * i_each)
    assert s.battery_current == pytest.approx(n * i_each)


def test_pwm_battery_current_is_duty_times_motor_current():
    # Travado com duty d e bateria ideal: I_motor = d * V / R, I_bateria = d * I_motor.
    # Potencia confere: V * I_bateria = R * I_motor^2.
    d = 0.5
    s = solve_bus(_params(), _inputs(duty=d))
    assert s.motor_current[0] == pytest.approx(d * 12.0 / 2.0)
    assert s.battery_current == pytest.approx(d * s.motor_current[0])
    assert 12.0 * s.battery_current == pytest.approx(2.0 * s.motor_current[0] ** 2)


def test_power_balance_with_sag_speed_and_fixed_load():
    # Conservacao de energia: potencia que sai da fonte ideal Voc =
    # perdas ohmicas (bateria, motor, driver) + potencia convertida (Ke * w * I)
    # + potencia da carga fixa.
    p = _params(n=2, r_int=0.3, r_drv=0.1, fixed=0.4)
    inp = BusInputs(
        voc=11.0,
        duty=np.array([0.8, -0.6]),
        omega=np.array([5.0, -3.0]),
        enabled=np.array([True, True]),
    )
    s = solve_bus(p, inp)
    source = inp.voc * s.battery_current
    loss_battery = p.battery_resistance * s.battery_current**2
    loss_motor = np.sum((p.motor_resistance + p.driver_resistance) * s.motor_current**2)
    converted = np.sum(p.ke * inp.omega * s.motor_current)
    fixed = s.bus_voltage * p.fixed_current
    assert source == pytest.approx(loss_battery + loss_motor + converted + fixed)


def test_driver_current_limit_clamps_and_resolves_the_bus():
    # Limite de 2 A num motor que travado puxaria 6 A. Bateria com 1 ohm:
    # V_bus = Voc - R_int * d * I_lim = 12 - 2 = 10 V.
    s = solve_bus(_params(r_int=1.0, limit=2.0), _inputs())
    assert s.current_limited[0]
    assert s.motor_current[0] == pytest.approx(2.0)
    assert s.bus_voltage == pytest.approx(10.0)
    assert s.damping[0] == 0.0


def test_driver_voltage_drop_subtracts_from_motor_voltage():
    s = solve_bus(_params(v_drop=2.0), _inputs())
    assert s.motor_current[0] == pytest.approx((12.0 - 2.0) / 2.0)


def test_disabled_bridge_draws_nothing():
    s = solve_bus(_params(r_int=0.5, fixed=1.0), _inputs(enabled=False))
    assert s.motor_current[0] == 0.0
    assert s.bus_voltage == pytest.approx(12.0 - 0.5 * 1.0)


def test_linearization_matches_torque_at_other_speeds():
    # Com bateria ideal a linearizacao e exata: tau(w) = torque_at_rest - damping * w.
    p = _params()
    s = solve_bus(p, _inputs(omega=4.0))
    for w in (0.0, 4.0, 10.0):
        exact = solve_bus(p, _inputs(omega=w)).em_torque[0]
        assert s.torque_at_rest[0] - s.damping[0] * w == pytest.approx(exact)


def test_thermal_step_response_is_exponential():
    # Degrau de potencia P num no RC partindo do ambiente:
    # T(t) = T_amb + P * Rth * (1 - exp(-t / (Rth * C)))
    node = ThermalNode(resistance=5.0, capacitance=40.0)
    ambient, power, dt = 300.0, 10.0, 0.5
    t = ambient
    for _ in range(400):  # 200 s = uma constante de tempo
        t = node.step(t, power, ambient, dt)
    expected = ambient + power * 5.0 * (1 - math.exp(-200.0 / (5.0 * 40.0)))
    assert t == pytest.approx(expected, rel=1e-9)
    for _ in range(40000):
        t = node.step(t, power, ambient, dt)
    assert t == pytest.approx(ambient + power * 5.0)  # regime: T_amb + P * Rth


def test_copper_resistance_factor():
    # De 20 para 120 degC: 1 + 0,00393 * 100 = 1,393 (IEC 60028).
    assert copper_resistance_factor(393.15, 293.15) == pytest.approx(1.393)
    assert copper_resistance_factor(298.15, 298.15) == pytest.approx(1.0)


def test_battery_open_circuit_voltage_models():
    battery = load_library(FIXTURES).parts["teste.bateria-ficticia"]
    model = battery_model(battery)
    assert model.voc_model == "curva"
    assert model.voc(0.0) == pytest.approx(12.6)
    assert model.voc(0.25) == pytest.approx((12.6 + 11.1) / 2)
    assert model.capacity == pytest.approx(2.2 * 3600)

    no_curve = battery.model_copy(update={"discharge_curve": None})
    assert battery_model(no_curve).voc_model == "constante"
