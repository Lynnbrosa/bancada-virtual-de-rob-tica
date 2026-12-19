"""Eletronica: reguladores, microcontroladores e computadores embarcados."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from bancada.parts.schema import (
    Current,
    Dimensionless,
    Frequency,
    Information,
    PartBase,
    Power,
    Temperature,
    ThermalResistance,
    Voltage,
    curve_of,
)

# x: corrente de saida; y: eficiencia (0 a 1).
EfficiencyCurve = curve_of("A", "dimensionless")


class VoltageRegulator(PartBase):
    """Regulador de tensao: linear ou chaveado, modulo ou componente."""

    category: Literal["voltage_regulator"]
    topology: Literal["linear", "buck", "boost", "buck_boost"]
    input_voltage_min: Voltage
    input_voltage_max: Voltage
    output_voltage: Voltage
    output_current_max: Current
    dropout_voltage: Voltage | None = Field(
        default=None, description="queda mínima entre entrada e saída para regular"
    )
    # Chaveados: eficiencia tipica. Num linear a eficiencia e Vout/Vin e nao se digita.
    efficiency: Dimensionless | None = Field(
        default=None, description="eficiência típica (0 a 1), na condição do datasheet"
    )
    efficiency_curve: EfficiencyCurve | None = None
    quiescent_current: Current | None = None
    thermal_resistance_junction_ambient: ThermalResistance | None = None
    max_junction_temperature: Temperature | None = None

    @model_validator(mode="after")
    def _efficiency_is_a_fraction(self) -> VoltageRegulator:
        if self.efficiency is not None and not 0 < self.efficiency.si <= 1:
            raise ValueError("efficiency e uma fracao entre 0 e 1 (90% = 0.9)")
        return self


class Microcontroller(PartBase):
    """Microcontrolador ou placa de microcontrolador (ESP32, RP2040).

    Diga na descricao se os valores sao do chip ou da placa: a placa tem regulador
    e LEDs, e a faixa de alimentacao e o consumo mudam.
    """

    category: Literal["microcontroller"]
    supply_voltage_min: Voltage
    supply_voltage_max: Voltage
    logic_voltage: Voltage = Field(description="nível lógico dos pinos")
    brownout_voltage: Voltage | None = Field(
        default=None, description="tensão em que o detector de subtensão reinicia o chip"
    )
    active_current: Current = Field(description="consumo em operação, na condição do datasheet")
    sleep_current: Current | None = None
    clock_frequency: Frequency
    flash: Information | None = None
    ram: Information | None = None
    gpio_count: int = Field(ge=0)
    pin_current_max: Current | None = Field(
        default=None, description="corrente máxima por pino de saída"
    )
    total_pin_current_max: Current | None = Field(
        default=None, description="soma máxima das correntes de todos os pinos"
    )
    adc_bits: int | None = Field(default=None, ge=1)
    pwm_bits: int | None = Field(default=None, ge=1)
    interfaces: list[str] = Field(
        default=[], description="barramentos e rádios (UART, I2C, SPI, CAN, USB, WiFi)"
    )


class SingleBoardComputer(PartBase):
    """Computador embarcado (Raspberry Pi, Jetson)."""

    category: Literal["single_board_computer"]
    supply_voltage: Voltage
    supply_voltage_min: Voltage | None = None
    supply_voltage_max: Voltage | None = None
    idle_power: Power
    max_power: Power
    processor: str
    accelerator: str | None = Field(default=None, description="GPU ou acelerador de IA, se houver")
    ram: Information
    logic_voltage: Voltage | None = None
    interfaces: list[str] = Field(default=[])
