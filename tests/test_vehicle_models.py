"""Modelos analiticos de regime (velocidade, patinagem, travamento, autonomia,
aquecimento) contra a simulacao acoplada e contra casos de forma fechada. Sao
esses modelos que o Monte Carlo dos vereditos usa."""

import math

import numpy as np
import pytest

from bancada.analytic.vehicle import autonomy, axle_slip_ratio, cruise, stall, winding_rise
from bancada.power.bus import BusInputs, BusParams, solve_bus
from bancada.power.thermal import ThermalNode
from bancada.robot.compile import compile_robot
from bancada.sim.incline import climb, vehicle_case
from bancada.sim.run import run
from tests import vehicle


def _steady(trace):
    return trace.time >= trace.time[-1] - 1.0


@pytest.mark.parametrize(
    ("mass", "friction", "degrees"),
    [("1 kg", 0.6, 10), ("1 kg", 0.6, 20), ("6 kg", 1.5, 15)],
)
def test_cruise_matches_the_simulation(mass, friction, degrees):
    slope = math.radians(degrees)
    ok, trace, compiled = climb(
        vehicle.robot(mass), vehicle.library(), vehicle.ramp(friction), slope
    )
    assert ok
    expected = cruise(vehicle_case(compiled), slope)
    assert expected.feasible
    last = _steady(trace)
    assert trace.uphill_velocity[last].mean() == pytest.approx(expected.speed, rel=0.01)
    assert trace.motor_current[last].mean() == pytest.approx(expected.motor_current, rel=0.01)
    assert trace.bus_voltage[last].mean() == pytest.approx(expected.bus_voltage, rel=0.002)
    assert trace.battery_current[last].mean() == pytest.approx(expected.battery_current, rel=0.01)
    # A carga consumida cresce na taxa da corrente da bateria.
    rate = (trace.consumed_charge[-1] - trace.consumed_charge[-1001]) / 1.0
    assert rate == pytest.approx(expected.battery_current, rel=0.01)


@pytest.mark.parametrize("duty", [1.0, 0.3, 0.0])
def test_descent_matches_the_closed_form_and_creates_no_energy(duty):
    """12 kg descendo 15 graus: o peso empurra os quatro motores. Por roda,
    m g sen(th) r / n = Kt I0 + (Ke^2 / Kt) |I|, e a malha da a velocidade:
    Ke w = d V + Rt |I|, com V = Voc + R_int n d |I|. Antes, o motor convertia em
    eletricidade 4,8 vezes o que o peso entregava."""
    compiled = compile_robot(
        vehicle.robot("12 kg"), vehicle.library(), vehicle.ramp(1.5, "-15 deg")
    )
    before = compiled.model.dof_frictionloss.copy()
    case = vehicle_case(compiled)
    n = 4
    weight = case.mass * case.gravity * math.sin(math.radians(15))
    load = weight * case.wheel_radius / n - case.kt * case.no_load_current
    current = load * case.kt / case.ke**2
    bus = case.open_circuit_voltage + case.battery_resistance * n * duty * current
    speed = (duty * bus + case.total_resistance * current) / case.ke
    trace = run(compiled, lambda t, w: np.full(n, duty * min(t / 0.5, 1.0)), 3.0)
    last = _steady(trace)
    velocity = trace.uphill_velocity[last].mean()
    assert trace.motor_current[last].mean() == pytest.approx(-current, rel=0.01)
    assert trace.motor_speed[last].mean() == pytest.approx(speed, rel=0.01)
    # 0,2 mm/s: o contato do pneu no MuJoCo escorrega um pouco sob carga.
    assert velocity == pytest.approx(speed * case.wheel_radius, rel=0.01, abs=2e-4)
    converted = -case.ke * (trace.motor_speed * trace.motor_current)[last].sum(axis=1).mean()
    assert 0 < converted < weight * velocity
    # A simulacao nao deixa o atrito do ultimo passo no modelo compilado.
    np.testing.assert_array_equal(compiled.model.dof_frictionloss, before)


def test_reversed_command_holds_without_shaking():
    # Comando fraco morro acima numa rampa que ele nao vence: a carga leva o motor
    # para tras contra o comando, e a perda da caixa segura. A roda nao pode tremer. Sem
    # a perda ela descia a 1,6 rad/s; sobra o escorregamento do atrito seco regularizado
    # do MuJoCo (0,05 rad/s, 2 mm/s).
    compiled = compile_robot(vehicle.robot("12 kg"), vehicle.library(), vehicle.ramp(1.5, "15 deg"))
    trace = run(compiled, lambda t, w: np.full(4, 0.2 * min(t / 0.5, 1.0)), 3.0)
    last = _steady(trace)
    assert np.abs(trace.motor_speed[last]).max() < 0.1
    assert np.ptp(trace.motor_speed[last]) < 0.01


def test_cruise_reports_when_the_motor_cannot_hold_the_load():
    compiled = compile_robot(vehicle.robot("12 kg"), vehicle.library(), vehicle.ramp(1.5))
    state = cruise(vehicle_case(compiled), math.radians(40))
    assert not state.feasible
    assert state.speed == 0


def _slope_for_slip_ratio(case, target):
    lo, hi = math.radians(1), math.radians(40)
    for _ in range(50):  # a razao cai com a inclinacao
        mid = (lo + hi) / 2
        available, needed, _ = axle_slip_ratio(case, mid)
        lo, hi = (mid, hi) if available / needed > target else (lo, mid)
    return lo


def test_front_axle_slips_where_the_statics_say_so():
    # Chassi alto: a rampa alivia o eixo dianteiro, que patina antes de o robo
    # deixar de subir.
    robot, library, ramp = vehicle.robot("1 kg", "300 mm"), vehicle.library(), vehicle.ramp(0.6)
    case = vehicle_case(compile_robot(robot, library, ramp))
    names = ["motor_fl", "motor_fr", "motor_rl", "motor_rr"]

    def front_over_rear(slope):
        ok, trace, _ = climb(robot, library, ramp, slope)
        assert ok and trace.motor_names == names
        speed = trace.motor_speed[_steady(trace)].mean(axis=0)
        return speed[:2].mean() / speed[2:].mean()

    grip = _slope_for_slip_ratio(case, 1.15)
    slip = _slope_for_slip_ratio(case, 0.85)
    assert axle_slip_ratio(case, grip)[2] == "dianteiro"
    # Com 15% de sobra de atrito, as quatro rodas giram juntas.
    assert front_over_rear(grip) == pytest.approx(1.0, abs=0.005)
    # Com 15% de falta, as dianteiras giram mais rapido que as traseiras.
    assert front_over_rear(slip) > 1.02


def test_stall_matches_the_bus_solver():
    case = vehicle_case(compile_robot(vehicle.robot(), vehicle.library(), vehicle.ramp(0.6)))
    n = case.motors_front + case.motors_rear

    def solved(limit):
        params = BusParams(
            np.full(n, case.total_resistance),
            np.full(n, case.kt),
            np.full(n, case.ke),
            np.zeros(n),
            np.zeros(n),
            np.full(n, limit),
            case.battery_resistance,
            0.0,
        )
        inputs = BusInputs(case.open_circuit_voltage, np.ones(n), np.zeros(n), np.ones(n, bool))
        return solve_bus(params, inputs)

    # O driver ficticio limita abaixo da corrente de travamento.
    limited, sol = stall(case), solved(case.current_limit)
    assert limited.unlimited_current > case.current_limit
    assert limited.motor_current == pytest.approx(sol.motor_current[0])
    assert limited.battery_current == pytest.approx(sol.battery_current)
    assert limited.bus_voltage == pytest.approx(sol.bus_voltage)
    # Sem limite: I = Voc / (Rt + n * R_int).
    free = solved(1e9)
    assert limited.unlimited_current == pytest.approx(free.motor_current[0])


def test_autonomy_with_constant_voltage_is_charge_over_current():
    case = vehicle_case(compile_robot(vehicle.robot(), vehicle.library(), vehicle.ramp(0.6)))
    slope, capacity = math.radians(10), 3600.0  # 1 A*h
    state = cruise(case, slope)
    result = autonomy(
        case,
        slope,
        capacity=capacity,
        voc_of_fraction=lambda fraction: case.open_circuit_voltage,
        min_bus_voltage=0.0,
    )
    assert result.ended_by == "fim da carga"
    assert result.time == pytest.approx(capacity / state.battery_current)
    assert result.distance == pytest.approx(state.speed * capacity / state.battery_current)


def test_autonomy_stops_at_the_minimum_bus_voltage():
    case = vehicle_case(compile_robot(vehicle.robot(), vehicle.library(), vehicle.ramp(0.6)))
    slope = math.radians(10)

    def voc(fraction):  # cai de 12 V a 6 V ao longo da descarga
        return 12.0 - 6.0 * fraction

    full = autonomy(case, slope, capacity=3600.0, voc_of_fraction=voc, min_bus_voltage=0.0)
    cut = autonomy(case, slope, capacity=3600.0, voc_of_fraction=voc, min_bus_voltage=9.0)
    assert cut.ended_by == "barramento abaixo do minimo"
    # A corrente nao depende da tensao (a carga fixa o torque), entao parar na
    # metade da queda de tensao e parar perto da metade do tempo.
    assert cut.time == pytest.approx(full.time / 2, rel=0.03)
    assert cut.distance > full.distance / 2  # a primeira metade e a mais rapida


def test_winding_rise_is_the_fixed_point_of_the_thermal_node():
    resistance, rth, current, alpha, ambient = 2.0, 8.0, 1.5, 0.0039, 298.15
    node = ThermalNode(rth, 20.0)
    temperature = ambient
    for _ in range(60000):  # 6000 s, mais de trinta constantes de tempo
        loss = resistance * (1 + alpha * (temperature - ambient)) * current**2
        temperature = node.step(temperature, loss, ambient, 0.1)
    assert winding_rise(resistance, rth, current, alpha) == pytest.approx(
        temperature - ambient, rel=1e-6
    )
    # Sem o efeito da temperatura na resistencia: dT = Rth * R * I^2.
    assert winding_rise(resistance, rth, current, 0.0) == pytest.approx(rth * resistance * 1.5**2)
    # Perdas que crescem mais rapido do que o no dissipa: sem equilibrio.
    assert winding_rise(resistance, 80.0, 1.5, alpha) == math.inf
