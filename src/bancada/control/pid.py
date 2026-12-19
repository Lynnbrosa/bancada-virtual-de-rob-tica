"""PID discreto com anti-windup por retrocalculo e derivada filtrada.

Forma paralela, em tempo continuo (Astrom e Hagglund, "Advanced PID Control",
ISA, 2006, secoes 3.3 a 3.5):

    v(t) = Kp * e(t) + I(t) + D(t) + feedforward        e = referencia - medida
    u(t) = sat(v)                                       saida limitada
    dI/dt = Ki * e + (u - v) / Tt                       retrocalculo (anti-windup)
    Tf * dD/dt + D = -Kd * dy/dt                        derivada da MEDIDA, filtrada

- A derivada age sobre a medida, nao sobre o erro: um degrau na referencia nao
  vira um pico na saida ("derivative kick", secao 3.3 do livro).
- O filtro de primeira ordem com constante Tf limita o ganho da derivada em
  alta frequencia a Kd / Tf (secao 3.3).
- Retrocalculo: enquanto a saida esta saturada, a diferenca u - v descarrega o
  integrador com constante de tempo Tt (secao 3.5). Com Tt = infinito nao ha
  anti-windup.

Discretizacao, com passo dt (Euler para tras na derivada, Euler para a frente
no integrador; secao 13.4 do livro):

    D[k] = (Tf * D[k-1] - Kd * (y[k] - y[k-1])) / (Tf + dt)
    v[k] = Kp * e[k] + I[k-1] + D[k] + feedforward
    u[k] = sat(v[k])
    I[k] = I[k-1] + dt * (Ki * e[k] + (u[k] - v[k]) / Tt)

O integrador usa o erro do passo atual so no passo seguinte (atraso de um
passo), o que torna a lei explicita. O retrocalculo e estavel para dt < 2 * Tt.

Aceita escalares ou vetores numpy: um PID por elemento, com os mesmos ganhos ou
com ganhos por elemento (e assim que o lote roda um PID por mundo).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PID:
    kp: float | np.ndarray
    ki: float | np.ndarray = 0.0
    kd: float | np.ndarray = 0.0
    out_min: float | np.ndarray = -1.0
    out_max: float | np.ndarray = 1.0
    # Constante de tempo do retrocalculo (s). inf = sem anti-windup.
    tracking_time: float | np.ndarray = np.inf
    # Constante de tempo do filtro da derivada (s). 0 = derivada sem filtro.
    derivative_filter: float | np.ndarray = 0.0

    integral: float | np.ndarray = field(default=0.0, init=False)
    derivative: float | np.ndarray = field(default=0.0, init=False)
    last_measurement: float | np.ndarray | None = field(default=None, init=False)
    # Saida antes do limite no ultimo passo (para inspecao e teste).
    unsaturated: float | np.ndarray = field(default=0.0, init=False)

    def reset(self) -> None:
        self.integral = 0.0
        self.derivative = 0.0
        self.last_measurement = None
        self.unsaturated = 0.0

    def step(self, setpoint, measurement, dt: float, feedforward=0.0):
        """Um passo. Devolve a saida ja limitada."""
        if dt <= 0:
            raise ValueError("dt tem que ser positivo")
        error = setpoint - measurement
        if self.last_measurement is None:
            # Primeiro passo: sem medida anterior nao ha derivada.
            change = 0.0 * error
        else:
            change = measurement - self.last_measurement
        self.last_measurement = measurement
        self.derivative = (self.derivative_filter * self.derivative - self.kd * change) / (
            self.derivative_filter + dt
        )
        self.unsaturated = self.kp * error + self.integral + self.derivative + feedforward
        output = np.clip(self.unsaturated, self.out_min, self.out_max)
        self.integral = self.integral + dt * (
            self.ki * error + (output - self.unsaturated) / self.tracking_time
        )
        return output
