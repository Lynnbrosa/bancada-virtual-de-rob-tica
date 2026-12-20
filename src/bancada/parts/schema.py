"""Schemas das pecas. Um arquivo YAML por peca, validado aqui.

Aqui ficam a base comum (PartBase, Curve, Offer) e as tres categorias que a
simulacao ja usa (motor DC com reducao, bateria, driver). As demais categorias
ficam em actuators.py, electronics.py, sensors.py e mechanics.py, e todas sao
registradas em registry.py. Exemplos do formato em tests/fixtures/parts/.
"""

from __future__ import annotations

import itertools
from datetime import date
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from bancada.core.quantity import Confidence, Source, quantity_of
from bancada.core.units import check_dimension
from bancada.parts.geometry import EnvelopeShape, MountPoint, PartModel, Pin, unique_names

Voltage = quantity_of("V")
Current = quantity_of("A")
Resistance = quantity_of("ohm")
Torque = quantity_of("N*m")
AngularSpeed = quantity_of("rad/s")
Mass = quantity_of("kg")
Charge = quantity_of("A*h")
Temperature = quantity_of("K")
ThermalResistance = quantity_of("K/W")
HeatCapacity = quantity_of("J/K")
Inertia = quantity_of("kg*m^2")
Dimensionless = quantity_of("dimensionless")
Length = quantity_of("m")
Area = quantity_of("m^2")
SecondMoment = quantity_of("m^4")
Angle = quantity_of("rad")
Time = quantity_of("s")
Frequency = quantity_of("Hz")
Speed = quantity_of("m/s")
Acceleration = quantity_of("m/s^2")
Force = quantity_of("N")
Pressure = quantity_of("Pa")
Power = quantity_of("W")
Density = quantity_of("kg/m^3")
LinearDensity = quantity_of("kg/m")
Inductance = quantity_of("H")
Information = quantity_of("bit")
# Constante de velocidade de motor brushless (Kv): velocidade em vazio por volt.
SpeedConstant = quantity_of("rad/s/V")
Sensitivity = quantity_of("V/A")
ThermalConductivity = quantity_of("W/m/K")
# Densidade espectral de ruido de acelerometro e de giroscopio.
AccelNoiseDensity = quantity_of("m/s^2/Hz^0.5")
GyroNoiseDensity = quantity_of("rad/s/Hz^0.5")


class ReviewStatus(StrEnum):
    """Peca gerada pela ingestao automatica nasce NAO_REVISADO. So um humano aprova.
    Vereditos que usam peca nao revisada saem marcados como tal."""

    NAO_REVISADO = "nao_revisado"
    APROVADO = "aprovado"


class Offer(BaseModel):
    """Preco de um fornecedor numa data. Preco envelhece: a data e obrigatoria."""

    model_config = ConfigDict(extra="forbid")

    supplier: str
    price: float = Field(ge=0)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    url: str | None = None
    checked_on: date


class Curve(BaseModel):
    """Curva tabelada (descarga de bateria, torque x velocidade).

    Pontos digitalizados de um grafico carregam o erro da digitalizacao:
    `confidence` da curva nunca e melhor que a do metodo que a extraiu.
    """

    model_config = ConfigDict(extra="forbid")

    x_unit: str
    y_unit: str
    points: list[tuple[float, float]] = Field(min_length=2)
    source: Source
    confidence: Confidence

    @model_validator(mode="after")
    def _monotonic_x(self) -> Curve:
        xs = [p[0] for p in self.points]
        if any(b <= a for a, b in itertools.pairwise(xs)):
            raise ValueError("pontos da curva precisam ter x estritamente crescente")
        return self


class CurveDimensions(tuple):
    """Marca, na anotacao do campo, as dimensoes exigidas dos eixos x e y."""


def curve_of(x_dimension: str, y_dimension: str) -> type[Curve]:
    """Tipo anotado: Curve cujos eixos tem as dimensoes dadas.

    Uso: discharge_curve: curve_of("dimensionless", "V") | None = None
    """

    def _check(curve: Curve) -> Curve:
        check_dimension(curve.x_unit, x_dimension)
        check_dimension(curve.y_unit, y_dimension)
        return curve

    return Annotated[  # type: ignore[return-value]
        Curve, AfterValidator(_check), CurveDimensions((x_dimension, y_dimension))
    ]


class PartBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]*$")
    manufacturer: str
    model: str
    description: str | None = None
    review_status: ReviewStatus = ReviewStatus.NAO_REVISADO
    # Quem conferiu a peca contra o datasheet e quando. Obrigatorios para aprovar:
    # a aprovacao e de uma pessoa, e fica registrado de quem.
    reviewed_by: str | None = None
    reviewed_on: date | None = None
    datasheet_url: str | None = None
    mass: Mass | None = None
    offers: list[Offer] = []
    # Fase 6B (parts/geometry.py). Modelo 3D do fabricante: link, licenca e, se a
    # licenca deixar, o arquivo. O campo se chama model_3d porque `model` ja e o
    # nome do modelo dado pelo fabricante.
    model_3d: PartModel | None = None
    # `frame` descreve em texto o referencial da peca: onde fica a origem e para
    # onde apontam os eixos.
    frame: str | None = None
    envelope: list[EnvelopeShape] = []
    mounts: list[MountPoint] = []
    pins: list[Pin] = []

    @model_validator(mode="after")
    def _approval_is_signed(self) -> PartBase:
        if self.review_status is ReviewStatus.APROVADO and not (
            self.reviewed_by and self.reviewed_on
        ):
            raise ValueError("review_status=aprovado exige reviewed_by e reviewed_on")
        return self

    @model_validator(mode="after")
    def _geometry_is_consistent(self) -> PartBase:
        unique_names(self.mounts, "pontos de fixacao")
        unique_names(self.pins, "pinos")
        if (self.mounts or self.envelope) and not self.frame:
            raise ValueError("pecas com envelope ou mounts precisam declarar frame")
        return self


class DCGearMotor(PartBase):
    """Motor DC escovado com caixa de reducao. Todos os valores no eixo de saida.

    As constantes do modelo eletrico (Kt, Ke, R) nao sao digitadas: a Fase 1 as
    deriva destes pontos de datasheet, com a formula e o teste junto.
    """

    category: Literal["dc_gearmotor"]
    nominal_voltage: Voltage
    no_load_speed: AngularSpeed
    no_load_current: Current
    stall_torque: Torque
    stall_current: Current
    gear_ratio: Dimensionless = Field(description="redução da caixa (50:1 é 50)")
    # Encoder em quadratura no eixo do motor (antes da reducao): contagens por volta
    # contando as quatro bordas. No eixo de saida sao encoder * reducao contagens.
    encoder_counts_per_rev: Dimensionless | None = Field(
        default=None,
        description="contagens por volta do eixo do motor, antes da redução, nas quatro bordas",
    )
    terminal_resistance: Resistance | None = None
    # Inercia do rotor e da reducao refletida no eixo de saida (J_rotor * reducao^2).
    # Costuma ser dezenas de vezes maior que a inercia da propria roda. Nao muda
    # resultados de regime. Ausente, a simulacao usa um valor padrao de
    # regularizacao (robot/compile.py) e marca os transitorios como nao validos.
    rotor_inertia: Inertia | None = Field(
        default=None, description="inércia do rotor e da redução, refletida no eixo de saída"
    )
    # Torque maximo em carga continua, quando o fabricante informa. E o limite
    # termico pratico do motor na falta de dados termicos.
    max_continuous_torque: Torque | None = Field(
        default=None, description="torque máximo em carga contínua recomendado pelo fabricante"
    )
    # Modelo termico de um no (enrolamento para o ambiente). Sem os dois valores,
    # o termico do motor nao e simulado e o relatorio diz isso.
    thermal_resistance_winding_ambient: ThermalResistance | None = None
    thermal_capacitance: HeatCapacity | None = None
    max_winding_temperature: Temperature | None = None


# x: fracao de carga consumida (0 a 1); y: tensao em circuito aberto.
DischargeCurve = curve_of("dimensionless", "V")


class Battery(PartBase):
    """Pack de bateria (o pack inteiro, nao a celula)."""

    category: Literal["battery"]
    chemistry: str
    nominal_voltage: Voltage
    capacity: Charge
    internal_resistance: Resistance = Field(description="resistência interna do pack inteiro")
    max_discharge_current: Current = Field(
        description="corrente contínua máxima de descarga (taxa C vezes a capacidade)"
    )
    cutoff_voltage: Voltage = Field(description="tensão mínima do pack em descarga")
    # Tensao em aberto com carga completa. Sem curva de descarga, a tensao em
    # aberto e interpolada linearmente entre este valor e cutoff_voltage.
    full_charge_voltage: Voltage | None = Field(
        default=None, description="tensão em aberto do pack com carga completa"
    )
    # x: fracao de carga consumida (0 a 1), y: tensao em circuito aberto.
    discharge_curve: DischargeCurve | None = None


class MotorDriver(PartBase):
    """Ponte H ou driver de motor. Valores por canal."""

    category: Literal["motor_driver"]
    channels: int = Field(ge=1, description="número de motores que a placa ou o CI aciona")
    supply_voltage_min: Voltage
    supply_voltage_max: Voltage
    continuous_current: Current = Field(description="corrente contínua por canal")
    peak_current: Current = Field(description="corrente de pico ou limite de corrente, por canal")
    # Drivers MOSFET informam resistencia; drivers bipolares (L298N) informam
    # queda de tensao. Um dos dois e obrigatorio.
    on_resistance: Resistance | None = Field(
        default=None,
        description="resistência total do caminho, lado alto mais lado baixo (drivers MOSFET)",
    )
    voltage_drop: Voltage | None = Field(
        default=None, description="queda de tensão total da ponte (drivers bipolares)"
    )
    # Protecao de subtensao: abaixo do limiar a ponte desliga e o motor fica solto;
    # religa quando a tensao passa do limiar mais a histerese.
    undervoltage_shutdown: Voltage | None = None
    undervoltage_hysteresis: Voltage | None = None
    thermal_resistance_junction_ambient: ThermalResistance | None = None
    thermal_capacitance: HeatCapacity | None = None
    max_junction_temperature: Temperature | None = None

    @model_validator(mode="after")
    def _one_loss_model(self) -> MotorDriver:
        if (self.on_resistance is None) == (self.voltage_drop is None):
            raise ValueError("informe exatamente um: on_resistance ou voltage_drop")
        return self
