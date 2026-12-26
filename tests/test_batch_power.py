"""A parte eletrica do lote confere com a de CPU (ARCHITECTURE.md, secao 6):
mesma entrada, mesma saida.

Tres implementacoes da mesma conta:
- power.solve_bus + o laco de sim/run.py (a referencia, um mundo por vez);
- physics.batch.electrical_step (numpy, N mundos);
- physics.batch.electrical_step_warp (kernel Warp, N mundos).
"""

import math

import numpy as np
import pytest

from bancada.physics import batch
from bancada.power.bus import BusInputs, BusParams, solve_bus
from bancada.power.thermal import ThermalNode, copper_resistance_factor

N_WORLDS = 300
N_MOTORS = 4
DT = 0.001
AMBIENT = 298.15


def random_worlds(seed: int) -> batch.WorldParams:
    """Mundos sorteados em faixas largas, de proposito fora de qualquer peca: o
    teste e da conta, nao de um robo. Metade dos motores tem dados termicos; o
    limite de corrente e o limiar de subtensao sao postos onde parte dos mundos
    cai em cada regime."""
    rng = np.random.default_rng(seed)
    shape = (N_WORLDS, N_MOTORS)
    has_thermal = rng.random(shape) < 0.5
    return batch.WorldParams(
        motor_resistance=rng.uniform(1.0, 4.0, shape),
        kt=rng.uniform(0.1, 0.3, shape),
        ke=rng.uniform(0.5, 1.5, shape),
        driver_resistance=rng.uniform(0.0, 0.5, shape),
        driver_voltage_drop=np.where(rng.random(shape) < 0.3, rng.uniform(0.5, 1.5, shape), 0.0),
        driver_current_limit=rng.uniform(0.5, 6.0, shape),
        driver_undervoltage=np.where(
            rng.random(shape) < 0.5, rng.uniform(8.0, 11.5, shape), -np.inf
        ),
        thermal_resistance=np.where(has_thermal, rng.uniform(5.0, 20.0, shape), np.nan),
        thermal_capacitance=np.where(has_thermal, rng.uniform(5.0, 50.0, shape), np.nan),
        battery_resistance=rng.uniform(0.02, 0.6, N_WORLDS),
        battery_capacity=rng.uniform(100.0, 8000.0, N_WORLDS),
        battery_max_discharge=rng.uniform(2.0, 20.0, N_WORLDS),
        fixed_current=rng.uniform(0.0, 0.5, N_WORLDS),
        curve_x=np.array([0.0, 0.5, 1.0]),
        curve_v=np.array([12.6, 11.1, 9.0]),
        ambient=AMBIENT,
    )


def random_inputs(seed: int):
    rng = np.random.default_rng(seed)
    shape = (N_WORLDS, N_MOTORS)
    # Duty passa de +-1 (tem que ser limitado) e ha zeros exatos (sinal zero).
    duty = rng.uniform(-1.2, 1.2, shape)
    duty[rng.random(shape) < 0.1] = 0.0
    # Velocidades representaveis em float32: a fisica do Warp entrega float32.
    omega = rng.uniform(-12.0, 12.0, shape).astype(np.float32).astype(float)
    state = batch.ElectricalState.initial(random_worlds(0))
    state.consumed = rng.uniform(0.0, 1.2, N_WORLDS) * 100.0
    state.energy = rng.uniform(0.0, 50.0, N_WORLDS)
    state.temperature = AMBIENT + rng.uniform(0.0, 60.0, shape)
    return duty, omega, state


def reference_step(p: batch.WorldParams, w: int, duty, omega, consumed, energy, temperature):
    """Um passo da parte eletrica do mundo `w`, escrito como o laco de sim/run.py:
    mesmas funcoes de power/, na mesma ordem."""
    has = ~np.isnan(p.thermal_resistance[w])
    r_motor = p.motor_resistance[w] * np.array(
        [
            copper_resistance_factor(temperature[i], AMBIENT) if has[i] else 1.0
            for i in range(N_MOTORS)
        ]
    )
    params = BusParams(
        r_motor,
        p.kt[w],
        p.ke[w],
        p.driver_resistance[w],
        p.driver_voltage_drop[w],
        p.driver_current_limit[w],
        float(p.battery_resistance[w]),
        float(p.fixed_current[w]),
    )
    voc = float(np.interp(min(consumed / p.battery_capacity[w], 1.0), p.curve_x, p.curve_v))
    enabled = np.ones(N_MOTORS, dtype=bool)
    sol = solve_bus(params, BusInputs(voc, duty, omega, enabled))
    tripped = sol.bus_voltage < p.driver_undervoltage[w]
    if tripped.any():
        sol = solve_bus(params, BusInputs(voc, duty, omega, ~tripped))
    new_temperature = temperature.copy()
    for i in range(N_MOTORS):
        if has[i]:
            node = ThermalNode(p.thermal_resistance[w, i], p.thermal_capacitance[w, i])
            loss = r_motor[i] * sol.motor_current[i] ** 2
            new_temperature[i] = node.step(temperature[i], loss, AMBIENT, DT)
    flags = (
        (batch.FLAG_UNDERVOLTAGE if tripped.any() else 0)
        | (batch.FLAG_CURRENT_LIMITED if sol.current_limited.any() else 0)
        | (batch.FLAG_OVER_DISCHARGE if sol.battery_current > p.battery_max_discharge[w] else 0)
    )
    return {
        "bus_voltage": sol.bus_voltage,
        "battery_current": sol.battery_current,
        "motor_current": sol.motor_current,
        "em_torque": sol.em_torque,
        "torque_at_rest": sol.torque_at_rest,
        "damping": sol.damping,
        "gear_friction": sol.gear_friction,
        "consumed": consumed + sol.battery_current * DT,
        "energy": energy + voc * sol.battery_current * DT,
        "temperature": new_temperature,
        "flags": flags,
    }


def reference_all(p, duty, omega, state):
    rows = [
        reference_step(
            p, w, duty[w], omega[w], state.consumed[w], state.energy[w], state.temperature[w]
        )
        for w in range(N_WORLDS)
    ]
    return {k: np.array([row[k] for row in rows]) for k in rows[0]}


def assert_matches(expected, state, torque, damping, gear, rtol, atol):
    got = {
        "bus_voltage": state.bus_voltage,
        "battery_current": state.battery_current,
        "motor_current": state.motor_current,
        "em_torque": state.em_torque,
        "consumed": state.consumed,
        "energy": state.energy,
        "temperature": state.temperature,
        "torque_at_rest": torque,
        "damping": damping,
        "gear_friction": gear,
    }
    for name, value in got.items():
        np.testing.assert_allclose(value, expected[name], rtol=rtol, atol=atol, err_msg=name)
    np.testing.assert_array_equal(state.flags, expected["flags"])


def test_the_random_cases_cover_every_regime():
    """O teste so vale se os sorteios caem nos regimes dificeis."""
    p = random_worlds(1)
    duty, omega, state = random_inputs(2)
    expected = reference_all(p, duty, omega, state)
    flags = expected["flags"]
    for bit in (batch.FLAG_UNDERVOLTAGE, batch.FLAG_CURRENT_LIMITED, batch.FLAG_OVER_DISCHARGE):
        share = np.mean((flags & bit) != 0)
        assert 0.05 < share < 0.95, f"regime {bit} em {share:.0%} dos mundos"
    assert np.mean(flags == 0) > 0.05  # e ha mundos em regime linear
    # Carga empurrando o motor, e driver na zona morta (ponte ligada sem corrente).
    assert 0.05 < np.mean(expected["gear_friction"] > 0) < 0.95
    assert np.mean((expected["motor_current"] == 0) & (p.driver_voltage_drop > 0)) > 0.01


def test_numpy_batch_matches_the_scalar_reference():
    """Float64 dos dois lados: a diferenca e so de ordem de soma (1e-12 relativo)."""
    p = random_worlds(1)
    duty, omega, state = random_inputs(2)
    expected = reference_all(p, duty, omega, state)
    torque, damping, gear = batch.electrical_step(p, state, duty, omega, DT)
    assert_matches(expected, state, torque, damping, gear, rtol=1e-12, atol=1e-12)


def test_solve_bus_batch_matches_solve_bus_with_bridges_off():
    p = random_worlds(3)
    duty, omega, _ = random_inputs(4)
    rng = np.random.default_rng(5)
    enabled = rng.random(duty.shape) < 0.7
    voc = rng.uniform(9.0, 12.6, N_WORLDS)
    v_bus, current, clamped, _ = batch.solve_bus_batch(
        p, p.motor_resistance, voc, duty, omega, enabled
    )
    for w in range(N_WORLDS):
        params = BusParams(
            p.motor_resistance[w],
            p.kt[w],
            p.ke[w],
            p.driver_resistance[w],
            p.driver_voltage_drop[w],
            p.driver_current_limit[w],
            float(p.battery_resistance[w]),
            float(p.fixed_current[w]),
        )
        sol = solve_bus(params, BusInputs(float(voc[w]), duty[w], omega[w], enabled[w]))
        assert v_bus[w] == pytest.approx(sol.bus_voltage, rel=1e-12)
        np.testing.assert_allclose(current[w], sol.motor_current, rtol=1e-12, atol=1e-14)
        np.testing.assert_array_equal(clamped[w], sol.current_limited)


def test_warp_kernel_matches_the_scalar_reference():
    """O kernel Warp faz a conta em float64, mas o torque e o amortecimento saem
    em float32 (o tipo da fisica do Warp): tolerancia de float32 neles (1e-6
    relativo; o epsilon de float32 e 1,2e-7) e de float64 no resto."""
    pytest.importorskip("mujoco_warp", exc_type=ImportError)
    p = random_worlds(1)
    duty, omega, state = random_inputs(2)
    expected = reference_all(p, duty, omega, state)
    torque, damping, gear = batch.electrical_step_warp(p, state, duty, omega, DT, device="cpu")
    f32 = {"torque_at_rest": torque, "damping": damping, "gear_friction": gear}
    for name, value in f32.items():
        np.testing.assert_allclose(value, expected[name], rtol=1e-6, atol=1e-7, err_msg=name)
    exact = [expected[name] for name in f32]
    assert_matches(expected, state, *exact, 1e-12, 1e-12)


def test_many_steps_stay_together():
    """Cem passos seguidos com a mesma entrada: carga, energia e temperatura
    acumulam igual nas duas implementacoes vetorizadas e na referencia."""
    p = random_worlds(6)
    duty, omega, state = random_inputs(7)
    consumed, energy = state.consumed.copy(), state.energy.copy()
    temperature = state.temperature.copy()
    for _ in range(100):
        batch.electrical_step(p, state, duty, omega, DT)
    for w in range(0, N_WORLDS, 37):
        c, e, t = consumed[w], energy[w], temperature[w]
        for _ in range(100):
            row = reference_step(p, w, duty[w], omega[w], c, e, t)
            c, e, t = row["consumed"], row["energy"], row["temperature"]
        assert state.consumed[w] == pytest.approx(c, rel=1e-12)
        assert state.energy[w] == pytest.approx(e, rel=1e-12)
        np.testing.assert_allclose(state.temperature[w], t, rtol=1e-12)
    # A temperatura andou de verdade nos motores com dados termicos.
    has = ~np.isnan(p.thermal_resistance)
    assert np.abs(state.temperature - temperature)[has].max() > 1e-3
    assert math.isclose(np.abs(state.temperature - temperature)[~has].max(), 0.0)
