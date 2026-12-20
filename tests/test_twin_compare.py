"""Comparacao real x simulado e os sensores simulados, contra casos analiticos."""

import math

import numpy as np
import pytest

from bancada.power.battery import battery_model
from bancada.twin.compare import compare, estimate_delay, signal_error, signals
from bancada.twin.simulate import (
    SensorNoise,
    TwinError,
    _block_mean,
    add_noise,
    replay_duty,
    simulate_telemetry,
)
from bancada.twin.telemetry import Telemetry
from tests import vehicle

RATE = 100.0


def _step(level: float, start: float = 0.1):
    return lambda t: np.full(4, level if t >= start - 1e-9 else 0.0)


@pytest.fixture(scope="module")
def flat_run():
    times = np.arange(0, 1.5 + 1e-9, 1 / RATE)
    return simulate_telemetry(
        vehicle.robot(), vehicle.library(), vehicle.ramp(0.6), times, _step(0.5, 0.4)
    )


# --- atraso -------------------------------------------------------------------------


@pytest.mark.parametrize("imposed", [0.0, 0.037, 0.1234, -0.052])
def test_cross_correlation_recovers_an_imposed_delay(imposed):
    period = 0.01
    t = np.arange(0, 6, period)

    def signal(time):
        # Soma de senoides sem periodo comum curto: um unico pico de correlacao.
        return np.sin(2 * math.pi * 0.7 * time) + 0.5 * np.sin(2 * math.pi * 1.9 * time + 1.0)

    delay = estimate_delay(signal(t), signal(t - imposed), period, max_delay=0.5)
    assert delay.seconds == pytest.approx(imposed, abs=0.1 * period)
    assert delay.correlation > 0.95


def test_delay_of_a_constant_signal_is_not_invented():
    flat = np.full(100, 3.0)
    delay = estimate_delay(flat, flat, 0.01, 0.2)
    assert delay.seconds == 0.0 and delay.correlation == 0.0


def test_compare_aligns_a_delayed_recording_before_measuring_the_error(flat_run):
    simulated = flat_run.telemetry
    imposed = 0.07
    # O "real" e o mesmo ensaio gravado por um relogio 70 ms atrasado.
    real = Telemetry(
        time=simulated.time + imposed,
        bus_voltage=simulated.bus_voltage,
        current=simulated.current,
        encoder=simulated.encoder,
    )
    cpr = flat_run.counts_per_rad
    unaligned = compare(real, simulated, cpr)
    aligned = compare(real, simulated, cpr, max_delay=0.3, delay_signal="current")
    assert aligned.delay.seconds == pytest.approx(imposed, abs=0.002)
    assert aligned.errors["current"].rms < 0.05 * unaligned.errors["current"].rms
    assert aligned.errors["bus_voltage"].max_abs < 1e-3
    assert set(aligned.errors) == {"bus_voltage", "current"} | {
        f"wheel_speed_{i}" for i in range(4)
    }


def test_error_metrics_against_hand_values():
    real = np.array([1.0, 2.0, 2.0, 1.0])
    simulated = np.array([1.0, 2.0, 4.0, 0.0])
    error = signal_error(real, simulated)
    assert error.rms == pytest.approx(math.sqrt((4 + 1) / 4))
    assert error.max_abs == 2.0
    assert error.relative == pytest.approx(math.sqrt(5 / 4) / math.sqrt(10 / 4))
    assert signal_error(np.zeros(3), np.ones(3)).relative is None


# --- sensores simulados ---------------------------------------------------------------


def test_block_mean_averages_the_steps_between_two_samples():
    values = np.arange(10.0)
    out = _block_mean(values, np.array([0, 4, 4, 10]))
    assert out.tolist() == [0.0, 1.5, 1.5, 6.5]


def test_bus_voltage_and_current_obey_the_battery_model(flat_run):
    # V = Voc - R_int * I (power/battery.py). As medias por intervalo obedecem a
    # mesma reta porque ela e linear; a carga gasta em 1,5 s nao move Voc (< 1 mV).
    battery = battery_model(vehicle.library()["teste.bateria-ficticia"])
    telemetry = flat_run.telemetry
    expected = battery.voc(0.0) - battery.internal_resistance * telemetry.current
    assert telemetry.current.max() > 1.0
    assert np.max(np.abs(telemetry.bus_voltage - expected)) < 2e-3


def test_encoder_counts_are_the_integral_of_the_wheel_speed(flat_run):
    trace, telemetry = flat_run.trace, flat_run.telemetry
    dt = trace.time[1] - trace.time[0]
    # Integrador do MuJoCo: angulo += dt * velocidade nova. A velocidade no fim do
    # ultimo passo nao esta no Trace; vale a do penultimo com erro menor que 1 contagem.
    angle = dt * (trace.motor_speed[1:].sum(axis=0) + trace.motor_speed[-1])
    expected = angle * flat_run.counts_per_rad
    assert expected.min() > 1000
    assert np.all(np.abs(telemetry.encoder[-1] - expected) <= 2)
    assert telemetry.encoder.dtype == np.int64
    # Velocidade pela diferenca de contagens, em regime, contra a do Trace.
    speed = signals(telemetry, flat_run.counts_per_rad)["wheel_speed_0"]
    assert speed[-20:].mean() == pytest.approx(trace.motor_speed[-200:, 0].mean(), rel=0.01)


def test_imu_at_rest_reads_gravity_upwards(flat_run):
    # Parado no plano: forca especifica = (0, 0, g). As primeiras amostras ficam
    # de fora: o robo nasce 1 mm acima do chao (SPAWN_CLEARANCE) e assenta.
    accel = flat_run.telemetry.accel[25:40]
    assert np.allclose(accel.mean(axis=0), [0.0, 0.0, 9.80665], atol=0.05)
    assert np.allclose(flat_run.telemetry.gyro[25:40], 0.0, atol=0.01)


def test_imu_on_a_ramp_reads_acceleration_plus_gravity_along_the_slope():
    # Subindo uma rampa de angulo th: f_x = dv/dt + g * sen(th). Na media de um
    # trecho, dv/dt e a variacao da velocidade morro acima dividida pelo tempo.
    angle = math.radians(12)
    times = np.arange(0, 1.0 + 1e-9, 1 / RATE)
    run = simulate_telemetry(
        vehicle.robot(), vehicle.library(), vehicle.ramp(0.8, "12 deg"), times, _step(1.0, 0.0)
    )
    velocity = run.trace.uphill_velocity
    first, last = 20, 100  # amostras: de 0,2 s a 1,0 s
    mean_acceleration = (velocity[last * 10 - 1] - velocity[first * 10 - 1]) / (
        (last - first) / RATE
    )
    measured = run.telemetry.accel[first + 1 : last + 1, 0].mean()
    assert measured == pytest.approx(mean_acceleration + 9.80665 * math.sin(angle), abs=0.03)
    assert run.telemetry.accel[first:last, 2].mean() == pytest.approx(
        9.80665 * math.cos(angle), abs=0.1
    )


def test_replaying_the_recorded_duty_reproduces_the_run(flat_run):
    recorded = flat_run.telemetry
    again = simulate_telemetry(
        vehicle.robot(),
        vehicle.library(),
        vehicle.ramp(0.6),
        recorded.time,
        replay_duty(recorded, 4),
    )
    assert np.array_equal(again.telemetry.encoder, recorded.encoder)
    assert np.allclose(again.telemetry.current, recorded.current, atol=1e-12)
    with pytest.raises(TwinError, match="ciclo de trabalho"):
        replay_duty(Telemetry(time=recorded.time, current=recorded.current), 4)
    with pytest.raises(TwinError, match="motores"):
        replay_duty(recorded, 2)


def test_noise_is_seeded_and_leaves_the_encoder_alone(flat_run):
    noise = SensorNoise(bus_voltage=0.01, current=0.02, accel=0.05, gyro=0.005)
    a = add_noise(flat_run.telemetry, noise, 3)
    b = add_noise(flat_run.telemetry, noise, 3)
    c = add_noise(flat_run.telemetry, noise, 4)
    assert np.array_equal(a.current, b.current) and not np.array_equal(a.current, c.current)
    assert np.array_equal(a.encoder, flat_run.telemetry.encoder)
    assert np.std(a.bus_voltage - flat_run.telemetry.bus_voltage) == pytest.approx(0.01, rel=0.2)
