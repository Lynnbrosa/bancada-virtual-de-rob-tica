"""Schemas das pecas. Um arquivo YAML por peca, validado aqui.

Fase 0 traz so as tres categorias que a Fase 1 usa (motor DC com reducao,
bateria, driver). As demais entram na Fase 4, cada uma com seu schema e
registradas em PART_MODELS. Exemplos do formato em tests/fixtures/parts/.
"""

from __future__ import annotations

import itertools
from datetime import date
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from bancada.core.quantity import Confidence, Source, quantity_of
from bancada.core.units import check_dimension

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


class PartBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]*$")
    manufacturer: str
    model: str
    description: str | None = None
    review_status: ReviewStatus = ReviewStatus.NAO_REVISADO
    datasheet_url: str | None = None
    mass: Mass | None = None
    offers: list[Offer] = []
    # Caminho relativo ao arquivo da peca (STEP, STL ou OBJ).
    model_3d: str | None = None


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
    gear_ratio: Dimensionless
    # Encoder em quadratura no eixo do motor (antes da reducao): contagens por volta
    # contando as quatro bordas. No eixo de saida sao encoder * reducao contagens.
    encoder_counts_per_rev: Dimensionless | None = None
    terminal_resistance: Resistance | None = None
    # Inercia do rotor e da reducao refletida no eixo de saida (J_rotor * reducao^2).
    # Costuma ser dezenas de vezes maior que a inercia da propria roda. Nao muda
    # resultados de regime. Ausente, a simulacao usa um valor padrao de
    # regularizacao (robot/compile.py) e marca os transitorios como nao validos.
    rotor_inertia: Inertia | None = None
    # Torque maximo em carga continua, quando o fabricante informa. E o limite
    # termico pratico do motor na falta de dados termicos.
    max_continuous_torque: Torque | None = None
    # Modelo termico de um no (enrolamento para o ambiente). Sem os dois valores,
    # o termico do motor nao e simulado e o relatorio diz isso.
    thermal_resistance_winding_ambient: ThermalResistance | None = None
    thermal_capacitance: HeatCapacity | None = None
    max_winding_temperature: Temperature | None = None


class Battery(PartBase):
    """Pack de bateria (o pack inteiro, nao a celula)."""

    category: Literal["battery"]
    chemistry: str
    nominal_voltage: Voltage
    capacity: Charge
    internal_resistance: Resistance
    max_discharge_current: Current
    cutoff_voltage: Voltage
    # Tensao em aberto com carga completa. Sem curva de descarga, a tensao em
    # aberto e interpolada linearmente entre este valor e cutoff_voltage.
    full_charge_voltage: Voltage | None = None
    # x: fracao de carga consumida (0 a 1), y: tensao em circuito aberto.
    discharge_curve: Curve | None = None

    @model_validator(mode="after")
    def _curve_units(self) -> Battery:
        if self.discharge_curve is not None:
            check_dimension(self.discharge_curve.x_unit, "dimensionless")
            check_dimension(self.discharge_curve.y_unit, "V")
        return self


class MotorDriver(PartBase):
    """Ponte H ou driver de motor. Valores por canal."""

    category: Literal["motor_driver"]
    channels: int = Field(ge=1)
    supply_voltage_min: Voltage
    supply_voltage_max: Voltage
    continuous_current: Current
    peak_current: Current
    # Drivers MOSFET informam resistencia; drivers bipolares (L298N) informam
    # queda de tensao. Um dos dois e obrigatorio.
    on_resistance: Resistance | None = None
    voltage_drop: Voltage | None = None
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


Part = Annotated[DCGearMotor | Battery | MotorDriver, Field(discriminator="category")]

PART_MODELS: dict[str, type[PartBase]] = {
    "dc_gearmotor": DCGearMotor,
    "battery": Battery,
    "motor_driver": MotorDriver,
}
