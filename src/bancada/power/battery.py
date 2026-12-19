"""Bateria: tensao em aberto em funcao da carga consumida, e resistencia interna.

Modelo de Thevenin de ordem zero: fonte Voc(q) em serie com R_int.
    V_terminal = Voc(q) - R_int * I
Origem: modelo Rint, o mais simples dos modelos de circuito equivalente de
bateria (Plett, "Battery Management Systems", vol. 1, cap. 2). Nao representa
a relaxacao lenta da tensao (ramos RC); isso entra quando houver medicao.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bancada.parts.schema import Battery


@dataclass(frozen=True)
class BatteryModel:
    capacity: float  # C (coulomb)
    internal_resistance: float  # ohm
    max_discharge_current: float  # A
    cutoff_voltage: float  # V
    # Curva: fracao de carga consumida (0 a 1) -> tensao em aberto (V).
    curve_x: tuple[float, ...]
    curve_v: tuple[float, ...]
    # "curva", "linear" ou "constante": de onde veio Voc. Vai para o relatorio.
    voc_model: str

    def voc(self, consumed_fraction: float) -> float:
        return float(np.interp(consumed_fraction, self.curve_x, self.curve_v))


def battery_model(part: Battery) -> BatteryModel:
    if part.discharge_curve is not None:
        xs = tuple(p[0] for p in part.discharge_curve.points)
        vs = tuple(p[1] for p in part.discharge_curve.points)
        model = "curva"
    elif part.full_charge_voltage is not None:
        xs = (0.0, 1.0)
        vs = (part.full_charge_voltage.si, part.cutoff_voltage.si)
        model = "linear"
    else:
        xs = (0.0, 1.0)
        vs = (part.nominal_voltage.si, part.nominal_voltage.si)
        model = "constante"
    return BatteryModel(
        capacity=part.capacity.si,
        internal_resistance=part.internal_resistance.si,
        max_discharge_current=part.max_discharge_current.si,
        cutoff_voltage=part.cutoff_voltage.si,
        curve_x=xs,
        curve_v=vs,
        voc_model=model,
    )
