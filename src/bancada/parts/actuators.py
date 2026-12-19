"""Atuadores alem do motor DC com reducao: brushless, ESC, servo, passo, linear.

Como nas tres categorias da Fase 1, o arquivo guarda os pontos que o datasheet
publica. Constantes de modelo derivadas (Kt de um brushless a partir do Kv, por
exemplo) nao sao digitadas: quem simula deriva, com a formula e o teste junto.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from bancada.parts.schema import (
    Angle,
    AngularSpeed,
    Current,
    Dimensionless,
    Force,
    Inductance,
    Inertia,
    Length,
    PartBase,
    Power,
    Resistance,
    Speed,
    SpeedConstant,
    Time,
    Torque,
    Voltage,
    curve_of,
)

# x: velocidade angular; y: torque disponivel nessa velocidade.
TorqueSpeedCurve = curve_of("rad/s", "N*m")


class BrushlessMotor(PartBase):
    """Motor brushless (BLDC ou PMSM) sem reducao. Precisa de um ESC para girar."""

    category: Literal["brushless_motor"]
    speed_constant: SpeedConstant = Field(
        description="Kv: velocidade em vazio por volt (rpm/V no datasheet)"
    )
    winding_resistance: Resistance = Field(description="resistência entre duas fases")
    no_load_current: Current
    no_load_voltage: Voltage | None = Field(
        default=None, description="tensão em que a corrente em vazio foi medida"
    )
    max_current: Current = Field(description="corrente máxima permitida pelo fabricante")
    max_voltage: Voltage
    max_power: Power | None = None
    pole_count: int = Field(ge=2, description="número de polos magnéticos do rotor (não de pares)")
    rotor_inertia: Inertia | None = None


class Esc(PartBase):
    """Controlador eletronico de velocidade (ESC) para motor brushless."""

    category: Literal["esc"]
    supply_voltage_min: Voltage
    supply_voltage_max: Voltage
    continuous_current: Current
    burst_current: Current | None = Field(
        default=None, description="corrente de pico por tempo curto"
    )
    on_resistance: Resistance | None = Field(
        default=None, description="resistência do caminho de potência em condução"
    )
    bec_voltage: Voltage | None = Field(
        default=None, description="saída do regulador embutido (BEC), se houver"
    )
    bec_current: Current | None = None
    protocols: list[str] = Field(
        default=[], description="protocolos de comando aceitos (PWM, DShot600, CAN)"
    )


class Servo(PartBase):
    """Servo de posicao (hobby ou serial). Torque e velocidade na tensao nominal."""

    category: Literal["servo"]
    nominal_voltage: Voltage
    supply_voltage_min: Voltage | None = None
    supply_voltage_max: Voltage | None = None
    stall_torque: Torque
    no_load_speed: AngularSpeed = Field(
        description="velocidade em vazio (datasheets dão em s/60°: converta com cuidado)"
    )
    stall_current: Current
    idle_current: Current | None = None
    travel: Angle = Field(description="curso total do eixo")
    control: Literal["pwm", "serial"]
    pulse_min: Time | None = Field(default=None, description="largura de pulso do fim de curso")
    pulse_max: Time | None = None


class StepperMotor(PartBase):
    """Motor de passo. Corrente, resistencia e indutancia por fase."""

    category: Literal["stepper_motor"]
    step_angle: Angle
    phases: int = Field(default=2, ge=2)
    rated_current: Current = Field(description="corrente nominal por fase")
    phase_resistance: Resistance
    phase_inductance: Inductance
    holding_torque: Torque
    detent_torque: Torque | None = None
    rotor_inertia: Inertia | None = None
    # O torque de um motor de passo cai com a velocidade e depende do driver e da
    # tensao. A curva vale so para a condicao em que o fabricante a mediu.
    torque_speed_curve: TorqueSpeedCurve | None = None


class LinearActuator(PartBase):
    """Atuador linear eletrico (fuso com motor DC)."""

    category: Literal["linear_actuator"]
    nominal_voltage: Voltage
    stroke: Length
    max_force: Force = Field(description="força máxima em movimento")
    static_force: Force | None = Field(
        default=None, description="carga máxima que segura parado, sem energia"
    )
    no_load_speed: Speed
    full_load_speed: Speed | None = None
    no_load_current: Current | None = None
    full_load_current: Current
    duty_cycle: Dimensionless | None = Field(
        default=None, description="fração de tempo ligado permitida (0 a 1)"
    )

    @model_validator(mode="after")
    def _duty_is_a_fraction(self) -> LinearActuator:
        if self.duty_cycle is not None and not 0 < self.duty_cycle.si <= 1:
            raise ValueError("duty_cycle e uma fracao entre 0 e 1 (25% = 0.25)")
        return self
