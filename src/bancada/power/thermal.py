"""Termico: um no RC por componente, e a resistencia do cobre com a temperatura."""

from __future__ import annotations

import math
from dataclasses import dataclass

# Coeficiente de temperatura da resistividade do cobre recozido a 20 degC:
# 0,00393 por kelvin (International Annealed Copper Standard, IEC 60028).
COPPER_ALPHA_20C = 0.00393
_T20_K = 293.15


def copper_resistance_factor(temperature_k: float, reference_k: float) -> float:
    """Fator R(T) / R(T_ref) para enrolamento de cobre.

    R(T) = R20 * (1 + alpha20 * (T - 20 degC))  (IEC 60028), aplicado como razao
    entre a temperatura atual e a de referencia do datasheet.
    """
    num = 1.0 + COPPER_ALPHA_20C * (temperature_k - _T20_K)
    den = 1.0 + COPPER_ALPHA_20C * (reference_k - _T20_K)
    return num / den


@dataclass(frozen=True)
class ThermalNode:
    """Um no termico: capacidade C ligada ao ambiente pela resistencia Rth.

        C * dT/dt = P - (T - T_amb) / Rth

    Origem: circuito termico equivalente de primeira ordem (Incropera,
    "Fundamentals of Heat and Mass Transfer", cap. 5, capacidade concentrada).
    """

    resistance: float  # K/W
    capacitance: float  # J/K

    def step(self, temperature: float, power: float, ambient: float, dt: float) -> float:
        """Avanca dt com potencia constante. Solucao exata da EDO linear:
        T(t + dt) = T_inf + (T(t) - T_inf) * exp(-dt / (Rth * C)),  T_inf = T_amb + P * Rth.
        Exata para P constante no passo, entao nao impoe limite de estabilidade em dt."""
        t_inf = ambient + power * self.resistance
        return t_inf + (temperature - t_inf) * math.exp(-dt / (self.resistance * self.capacitance))
