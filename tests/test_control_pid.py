"""PID contra solucoes analiticas de malha fechada com planta de primeira ordem.

Planta: tau * dy/dt + y = K * u. Entre dois passos do controlador a entrada e
constante, entao a planta e integrada de forma exata:
    y[k+1] = K u + (y[k] - K u) * exp(-dt / tau)
O unico erro numerico do teste e o da discretizacao do controlador, de ordem
dt dividido pela constante de tempo de malha fechada.
"""

import math

import numpy as np
import pytest

from bancada.control.pid import PID

PLANT_GAIN = 2.0
PLANT_TAU = 0.5
DT = 1e-4


def plant_step(y, u, dt=DT):
    return PLANT_GAIN * u + (y - PLANT_GAIN * u) * math.exp(-dt / PLANT_TAU)


def closed_loop(pid, setpoint, duration, saturate=None):
    steps = round(duration / DT)
    y = 0.0
    ys, us = np.zeros(steps), np.zeros(steps)
    for k in range(steps):
        ys[k] = y
        u = pid.step(setpoint, y, DT)
        us[k] = u
        y = plant_step(y, u)
    return np.arange(steps) * DT, ys, us


def test_proportional_step_matches_first_order_closed_loop():
    """So P: a malha fechada K Kp / (tau s + 1 + K Kp) e de primeira ordem, com
    ganho K Kp / (1 + K Kp) e constante de tempo tau / (1 + K Kp)."""
    kp = 4.0
    t, y, _ = closed_loop(PID(kp=kp, out_min=-1e9, out_max=1e9), 1.0, 1.0)
    loop = PLANT_GAIN * kp
    expected = loop / (1 + loop) * (1 - np.exp(-t * (1 + loop) / PLANT_TAU))
    # Erro esperado da ordem de dt / tau_mf = 1e-4 / 0,056 = 2e-3 do degrau.
    assert np.abs(y - expected).max() < 2e-3


def test_pi_with_pole_cancellation_matches_first_order_closed_loop():
    """PI com Ti = Kp / Ki = tau cancela o polo da planta: C G = Kp K / (tau s),
    e a malha fechada e 1 / (tau_c s + 1), com tau_c = tau / (Kp K). Erro de
    regime nulo, sem sobressinal."""
    kp = 2.5
    pid = PID(kp=kp, ki=kp / PLANT_TAU, out_min=-1e9, out_max=1e9)
    t, y, _ = closed_loop(pid, 1.0, 1.0)
    tau_c = PLANT_TAU / (kp * PLANT_GAIN)
    expected = 1 - np.exp(-t / tau_c)
    assert np.abs(y - expected).max() < 2e-3
    assert y[-1] == pytest.approx(1.0, abs=1e-3)
    assert y.max() < 1.0 + 1e-6  # primeira ordem nao passa do degrau


def test_back_calculation_holds_the_integrator_during_saturation():
    """Saida limitada a 0,3 e referencia inalcancavel (K * 0,3 = 0,6 < 1): a
    planta para em 0,6 com erro constante 0,4. Sem anti-windup o integrador
    cresce sem parar. Com retrocalculo, dI/dt = Ki e + (u - v) / Tt = 0 no
    regime, isto e, v - u = Ki * e * Tt (Astrom e Hagglund, secao 3.5)."""
    kp, ki, tt = 2.5, 5.0, 0.05
    limited = PID(kp=kp, ki=ki, out_min=-0.3, out_max=0.3, tracking_time=tt)
    _, y, u = closed_loop(limited, 1.0, 5.0)
    assert y[-1] == pytest.approx(0.6, abs=1e-4)
    assert u[-1] == pytest.approx(0.3)
    assert limited.unsaturated - 0.3 == pytest.approx(ki * 0.4 * tt, rel=1e-3)

    free = PID(kp=kp, ki=ki, out_min=-0.3, out_max=0.3)
    closed_loop(free, 1.0, 5.0)
    # Sem anti-windup: I = Ki * integral do erro, que tende a Ki * 0,4 * t.
    assert free.integral > 0.9 * ki * 0.4 * 5.0 - 2.0
    assert free.integral > 10 * limited.integral


def test_anti_windup_recovers_faster_after_saturation():
    """Depois de 5 s saturado, a referencia cai para um valor alcancavel. Com
    retrocalculo a saida deixa o limite em seguida; sem ele, so depois de
    descarregar o integrador, e a planta fica presa no teto nesse meio tempo."""

    def time_stuck(pid):
        y = 0.0
        for _ in range(round(5.0 / DT)):
            y = plant_step(y, pid.step(1.0, y, DT))
        stuck = 0
        for _ in range(round(5.0 / DT)):
            u = pid.step(0.3, y, DT)
            y = plant_step(y, u)
            stuck += u >= 0.3
        return stuck * DT, y

    with_aw, y_aw = time_stuck(PID(kp=2.5, ki=5.0, out_min=-0.3, out_max=0.3, tracking_time=0.05))
    without, _ = time_stuck(PID(kp=2.5, ki=5.0, out_min=-0.3, out_max=0.3))
    assert with_aw < 0.05
    assert without > 1.0
    assert y_aw == pytest.approx(0.3, abs=1e-3)


def test_derivative_filter_matches_first_order_lag():
    """Medida em rampa y = a t: a derivada ideal seria -Kd a de imediato. Com o
    filtro, D(t) = -Kd a (1 - exp(-t / Tf)): resposta de um atraso de primeira
    ordem ao degrau."""
    kd, tf, slope = 0.8, 0.02, 3.0
    pid = PID(kp=0.0, kd=kd, derivative_filter=tf, out_min=-1e9, out_max=1e9)
    steps = round(0.2 / DT)
    got = np.zeros(steps)
    for k in range(steps):
        pid.step(0.0, slope * k * DT, DT)
        got[k] = pid.derivative
    t = np.arange(steps) * DT
    expected = -kd * slope * (1 - np.exp(-t / tf))
    # Euler para tras num atraso de primeira ordem: erro da ordem de dt / Tf = 5e-3.
    assert np.abs(got - expected).max() < 5e-3 * kd * slope
    assert got[-1] == pytest.approx(-kd * slope, rel=1e-3)


def test_derivative_acts_on_measurement_and_filter_bounds_the_kick():
    """Degrau na referencia nao gera derivada (ela age na medida). Degrau na
    medida gera um pico limitado a Kd * degrau / (Tf + dt), e nao Kd * degrau / dt."""
    pid = PID(kp=0.0, kd=0.5, derivative_filter=0.01, out_min=-1e9, out_max=1e9)
    pid.step(0.0, 0.0, DT)
    assert pid.step(10.0, 0.0, DT) == 0.0
    spike = pid.step(10.0, 1.0, DT)
    assert spike == pytest.approx(-0.5 * 1.0 / (0.01 + DT))
    unfiltered = PID(kp=0.0, kd=0.5, out_min=-1e9, out_max=1e9)
    unfiltered.step(0.0, 0.0, DT)
    assert unfiltered.step(0.0, 1.0, DT) == pytest.approx(-0.5 / DT)


def test_vectorized_pid_equals_one_pid_per_element():
    gains = np.array([1.0, 2.5, 4.0])
    many = PID(kp=gains, ki=gains / PLANT_TAU, kd=0.01, derivative_filter=0.005, tracking_time=0.1)
    singles = [
        PID(kp=g, ki=g / PLANT_TAU, kd=0.01, derivative_filter=0.005, tracking_time=0.1)
        for g in gains
    ]
    y = np.zeros(3)
    ys = [0.0, 0.0, 0.0]
    for _ in range(2000):
        u = many.step(1.0, y, DT)
        y = PLANT_GAIN * u + (y - PLANT_GAIN * u) * math.exp(-DT / PLANT_TAU)
        for i, pid in enumerate(singles):
            ys[i] = plant_step(ys[i], pid.step(1.0, ys[i], DT))
    np.testing.assert_allclose(y, ys, rtol=1e-12)


def test_rejects_non_positive_dt():
    with pytest.raises(ValueError):
        PID(kp=1.0).step(1.0, 0.0, 0.0)
