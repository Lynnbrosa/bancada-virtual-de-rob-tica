"""Constantes do modelo eletrico do motor DC, derivadas dos pontos de datasheet.

Modelo (motor DC de ima permanente em regime, indutancia desprezada), com tudo
referido ao eixo de saida da reducao:

    V = R * I + Ke * w            (malha da armadura; Ke * w e a forca contraeletromotriz)
    tau = Kt * (I - I0)           (torque util; Kt * I0 e o torque de atrito)

Origem: modelo classico de motor DC, por exemplo Fitzgerald, Kingsley e Umans,
"Electric Machinery", cap. 7; e a reta torque x velocidade que os datasheets
de motorredutor publicam. Os dois extremos da reta fixam as constantes:

    travado (w = 0):      R  = V / I_stall
                          Kt = tau_stall / (I_stall - I0)
    em vazio (tau = 0):   Ke = (V - R * I0) / w0

Kt e Ke saem diferentes de proposito: no eixo de saida, a razao Kt / Ke e o
rendimento da caixa de reducao. Num motor ideal sem perdas seriam iguais.

Isso vale com o motor empurrando a carga, que e como o datasheet mede. Com a carga
empurrando o motor (descida, freio) a mesma formula criaria energia; o que se faz
nesse sentido, e a hipotese que falta dado para evitar, esta em power/bus.py.
"""

from __future__ import annotations

from dataclasses import dataclass

from bancada.parts.schema import DCGearMotor


@dataclass(frozen=True)
class MotorConstants:
    resistance: float  # ohm, na temperatura de referencia do datasheet
    kt: float  # N*m/A no eixo de saida
    ke: float  # V*s/rad no eixo de saida
    no_load_current: float  # A
    nominal_voltage: float  # V

    @property
    def friction_torque(self) -> float:
        """Torque de atrito no eixo de saida (N*m): o torque que a corrente em vazio vence."""
        return self.kt * self.no_load_current


def derive_motor_constants(part: DCGearMotor) -> MotorConstants:
    v = part.nominal_voltage.si
    i_stall = part.stall_current.si
    i0 = part.no_load_current.si
    w0 = part.no_load_speed.si
    tau_stall = part.stall_torque.si
    if not i_stall > i0 >= 0:
        raise ValueError(f"{part.id}: corrente de travamento tem que ser maior que a de vazio")
    # Se o datasheet informa a resistencia terminal, ela vale mais que V / I_stall
    # (que herda o erro da extrapolacao da corrente de travamento).
    if part.terminal_resistance is not None:
        r = part.terminal_resistance.si
    else:
        r = v / i_stall
    kt = tau_stall / (i_stall - i0)
    ke = (v - r * i0) / w0
    return MotorConstants(resistance=r, kt=kt, ke=ke, no_load_current=i0, nominal_voltage=v)
