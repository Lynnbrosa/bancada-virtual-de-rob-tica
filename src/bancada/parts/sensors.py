"""Sensores: camera, IMU, distancia (LiDAR e ToF), encoder, corrente e forca."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from bancada.parts.schema import (
    Acceleration,
    AccelNoiseDensity,
    Angle,
    AngularSpeed,
    Current,
    Dimensionless,
    Force,
    Frequency,
    GyroNoiseDensity,
    Length,
    PartBase,
    Resistance,
    Sensitivity,
    Voltage,
)


class Camera(PartBase):
    """Camera (modulo com lente)."""

    category: Literal["camera"]
    resolution_horizontal: int = Field(ge=1, description="pixels")
    resolution_vertical: int = Field(ge=1, description="pixels")
    frame_rate: Frequency = Field(description="taxa máxima na resolução informada")
    fov_horizontal: Angle
    fov_vertical: Angle | None = None
    focal_length: Length | None = None
    shutter: Literal["rolling", "global"] | None = None
    supply_voltage: Voltage
    supply_current: Current
    interface: str = Field(description="CSI, USB, DVP")


class Imu(PartBase):
    """Unidade inercial: acelerometro e giroscopio, com ou sem magnetometro.

    Aceleracao em m/s^2 ou em `standard_gravity` (no pint, `g` e grama).
    """

    category: Literal["imu"]
    axes: Literal[3, 6, 9]
    accel_range: Acceleration = Field(description="maior fundo de escala selecionável")
    accel_noise_density: AccelNoiseDensity | None = None
    gyro_range: AngularSpeed = Field(description="maior fundo de escala selecionável")
    gyro_noise_density: GyroNoiseDensity | None = None
    gyro_bias_stability: AngularSpeed | None = None
    output_rate_max: Frequency
    supply_voltage_min: Voltage
    supply_voltage_max: Voltage
    supply_current: Current
    interfaces: list[str] = Field(default=[])


class RangeSensor(PartBase):
    """Sensor de distancia: ToF, LiDAR de um ponto, 2D ou 3D, ultrassom, infravermelho."""

    category: Literal["range_sensor"]
    technology: Literal["tof", "lidar_1d", "lidar_2d", "lidar_3d", "ultrasonic", "infrared"]
    range_min: Length
    range_max: Length
    accuracy: Length | None = Field(
        default=None, description="erro absoluto, na condição do datasheet"
    )
    fov_horizontal: Angle | None = Field(
        default=None, description="abertura do feixe ou da varredura"
    )
    fov_vertical: Angle | None = None
    angular_resolution: Angle | None = None
    scan_rate: Frequency | None = Field(
        default=None, description="medidas ou varreduras por segundo"
    )
    supply_voltage: Voltage
    supply_current: Current
    interface: str | None = None


class Encoder(PartBase):
    """Encoder rotativo avulso. (O encoder ja montado num motor fica na peca do motor.)"""

    category: Literal["encoder"]
    technology: Literal["optical", "magnetic", "capacitive", "inductive"]
    output: Literal["quadrature", "absolute", "analog"]
    counts_per_rev: Dimensionless = Field(
        description="contagens por volta; em quadratura, contando as quatro bordas"
    )
    max_speed: AngularSpeed | None = None
    supply_voltage_min: Voltage
    supply_voltage_max: Voltage
    supply_current: Current | None = None
    interface: str | None = Field(default=None, description="A/B, SPI, I2C, PWM")


class CurrentSensor(PartBase):
    """Sensor de corrente: amplificador de shunt ou efeito Hall, CI ou modulo."""

    category: Literal["current_sensor"]
    technology: Literal["shunt", "hall"]
    current_max: Current = Field(description="fundo de escala, com o shunt informado")
    shunt_resistance: Resistance | None = Field(
        default=None, description="shunt do módulo (confira o resistor montado)"
    )
    sensitivity: Sensitivity | None = Field(default=None, description="saída analógica por ampere")
    resolution_bits: int | None = Field(default=None, ge=1)
    bus_voltage_max: Voltage
    gain_error: Dimensionless | None = Field(default=None, description="erro de ganho (fração)")
    offset_current: Current | None = Field(
        default=None, description="erro de zero referido à entrada"
    )
    bandwidth: Frequency | None = None
    interface: str | None = None


class ForceSensor(PartBase):
    """Celula de carga ou sensor de forca."""

    category: Literal["force_sensor"]
    technology: Literal["strain_gauge", "fsr", "piezo", "capacitive"]
    capacity: Force
    rated_output: Dimensionless | None = Field(
        default=None, description="saída no fundo de escala por volt de excitação (mV/V)"
    )
    combined_error: Dimensionless | None = Field(
        default=None, description="não linearidade e histerese, fração do fundo de escala"
    )
    safe_overload: Force | None = None
    excitation_voltage_max: Voltage | None = None
