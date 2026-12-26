"""Modelo eletrico e termico contra casos analiticos.

Os numeros destes testes sao inventados para dar contas redondas; nao sao de
nenhuma peca real.
"""

import dataclasses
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


def test_driver_dead_zone_gives_no_torque_instead_of_reversed_torque():
    # Queda de 2 V com 12 V: abaixo de d = 1/6 a tensao media nao vence a queda. Antes,
    # d = 0,05 dava (0,6 - 2) / 2 = -0,7 A, torque contra o comando.
    p = _params(v_drop=2.0)
    for d, expected in ((0.05, 0.0), (1 / 6, 0.0), (0.5, 2.0), (-0.05, 0.0), (-0.5, -2.0)):
        s = solve_bus(p, _inputs(duty=d))
        assert s.motor_current[0] == pytest.approx(expected, abs=1e-12)
    # Na zona morta a corrente nao muda com a velocidade: sem amortecimento.
    assert solve_bus(p, _inputs(duty=0.05)).damping[0] == 0.0
    # Freio em curto (d = 0) a 10 rad/s: 5 V de forca contraeletromotriz menos a queda.
    assert solve_bus(p, _inputs(duty=0.0, omega=10.0)).motor_current[0] == pytest.approx(-1.5)


def test_motor_leaves_the_current_limit_when_the_bus_no_longer_puts_it_there():
    # Dois motores com Rt = 1 ohm, d = 0,6, limite de 3 A, R_int = 0,5 ohm. O primeiro
    # empurra no limite (3 A); o segundo e arrastado a 20 rad/s (Ke * w = 10 V):
    # I2 = 0,6 V - 10 e V = 12 - 0,5 * 0,6 * (3 + I2)  ->  V = 14,1 / 1,18.
    # A 12,6 V (sem carga) ele nao estaria no limite, mas a versao antiga o deixava em
    # -3 A quando a primeira conta, sem limite nenhum, dava mais que isso.
    p = BusParams(*(np.full(2, x) for x in (1.0, 0.5, 0.5, 0.0, 0.0, 3.0)), 0.5)
    s = solve_bus(p, BusInputs(12.0, np.full(2, 0.6), np.array([5.0, 20.0]), np.ones(2, bool)))
    v = 14.1 / 1.18
    assert s.bus_voltage == pytest.approx(v)
    assert s.motor_current == pytest.approx([3.0, 0.6 * v - 10.0])
    assert s.current_limited.tolist() == [True, False]


def _random_case(rng, n=4):
    # Faixas em que a versao antiga errava em 2% dos casos (ate 11 A), mais queda de
    # tensao no driver e pontes desligadas. Kt vai alem de Ke de proposito.
    p = BusParams(
        motor_resistance=rng.uniform(0.5, 5, n),
        kt=rng.uniform(0.05, 1.2, n),
        ke=rng.uniform(0.1, 1, n),
        driver_resistance=rng.uniform(0, 0.5, n),
        driver_voltage_drop=np.where(rng.random(n) < 0.5, rng.uniform(0, 3, n), 0.0),
        driver_current_limit=rng.uniform(1, 8, n),
        battery_resistance=rng.uniform(0.01, 1),
        fixed_current=rng.uniform(0, 1),
    )
    duty = np.where(rng.random(n) < 0.1, 0.0, rng.uniform(-1, 1, n))
    return p, BusInputs(12.0, duty, rng.uniform(-30, 30, n), rng.random(n) < 0.95)


def test_random_cases_satisfy_the_circuit_and_conserve_energy():
    rng = np.random.default_rng(0)
    driven = 0
    for _ in range(5000):
        p, x = _random_case(rng)
        s = solve_bus(p, x)
        i, rt = s.motor_current, p.motor_resistance + p.driver_resistance
        # Cada motor obedece a propria malha na tensao final (forma fechada de I(e)).
        e = x.duty * s.bus_voltage - p.ke * x.omega
        law = np.sign(e) * np.clip(
            (np.abs(e) - p.driver_voltage_drop) / rt, 0, p.driver_current_limit
        )
        np.testing.assert_allclose(i, np.where(x.enabled, law, 0.0), atol=1e-9)
        # Bateria: V = Voc - R_int * I.
        total = p.fixed_current + np.sum(np.where(x.enabled, x.duty, 0) * i)
        assert s.battery_current == pytest.approx(total, abs=1e-9)
        assert s.bus_voltage == pytest.approx(12 - p.battery_resistance * total, abs=1e-9)
        # Energia fora do limite de corrente (nele a ponte regula por recorte, e a
        # tensao media nao e d * V): fonte = perdas + convertida. A queda so gasta.
        if not s.current_limited.any():
            heat = np.sum(rt * i**2 + p.driver_voltage_drop * np.abs(i))
            heat += p.battery_resistance * total**2 + s.bus_voltage * p.fixed_current
            assert 12 * total == pytest.approx(heat + np.sum(p.ke * x.omega * i), abs=1e-7)
        # Carga empurrando: a potencia mecanica que entra cobre a eletrica mais o calor.
        back = i * x.omega < 0
        driven += back.sum()
        delivered = s.em_torque - s.gear_friction * np.sign(x.omega)
        mechanical = -delivered * x.omega
        assert np.all(mechanical[back] >= (p.ke * np.abs(x.omega * i))[back] * (1 - 1e-12))
        # A lei do cabecalho de power/bus.py: Ke^2 / Kt * |I|, no minimo Kt * |I|.
        law = np.maximum(p.ke**2 / p.kt, p.kt) * i
        np.testing.assert_allclose(delivered[back], law[back], atol=1e-9)
        # O que a fisica recebe como comando e amortecimento soma o torque do motor.
        parts = s.torque_at_rest - s.damping * x.omega
        np.testing.assert_allclose(parts, s.em_torque, atol=1e-9)
    assert driven > 1000


def test_gear_loss_is_the_same_fraction_in_both_directions():
    # Rendimento 0,8 (Kt = 0,4; Ke = 0,5). Empurrando a 4 rad/s: I = (12 - 2) / 2 = 5 A,
    # sai 0,8 do que entra. Arrastado a 30 rad/s: I = (12 - 15) / 2 = -1,5 A, vira
    # eletricidade 0,8 do que a carga entrega: T = 0,5^2 / 0,4 * 1,5 = 0,9375 N*m.
    p = dataclasses.replace(_params(), kt=np.array([0.4]))
    push, pull = solve_bus(p, _inputs(omega=4.0)), solve_bus(p, _inputs(omega=30.0))
    assert push.em_torque[0] * 4 == pytest.approx(0.8 * 0.5 * 4 * 5)
    assert push.gear_friction[0] == 0 and push.damping[0] == pytest.approx(0.4 * 0.5 / 2)
    assert pull.motor_current[0] == pytest.approx(-1.5)
    assert pull.em_torque[0] == pytest.approx(-0.9375)
    assert 0.5 * 30 * 1.5 == pytest.approx(0.8 * 0.9375 * 30)
    # Roda parada com ruido de arredondamento: a partida nao pode ser freada.
    still = solve_bus(p, _inputs(omega=-1e-17))
    assert still.gear_friction[0] == 0 and still.em_torque[0] == pytest.approx(0.4 * 6)
    # Comando para um lado e giro para o outro: a perda entra como atrito seco.
    plug = solve_bus(p, _inputs(omega=-4.0))
    assert plug.em_torque[0] + plug.gear_friction[0] == pytest.approx(0.625 * 7.0)
    assert plug.gear_friction[0] == pytest.approx((0.625 - 0.4) * 6.0)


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
