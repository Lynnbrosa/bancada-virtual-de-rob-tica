"""Formato de um veredito e dos requisitos de uma missao."""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator

from bancada.core.quantity import Confidence
from bancada.core.units import parse_dimensioned
from bancada.robot.schema import Angle, Length, MassValue


class Status(StrEnum):
    PASSA = "passa"
    MARGEM_BAIXA = "passa_com_margem_baixa"
    NAO_PASSA = "nao_passa"
    # O teste depende de um modelo que ainda nao foi validado contra caso
    # analitico ou medicao. O numero aparece, mas nao vale como veredito.
    NAO_VALIDADO = "nao_validado"
    # Nao ha como dar veredito: falta o requisito, falta o dado na peca, ou o
    # modulo que faz a conta ainda nao existe. A explicacao diz qual.
    NAO_AVALIADO = "nao_avaliado"


class Suggestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    replace_part_id: str
    with_part_id: str
    # Efeito previsto, recalculado com a peca trocada, nunca estimado de cabeca.
    effect: str
    margin_after: float
    cost_delta: float | None = None
    currency: str | None = None


class Driver(BaseModel):
    """Um parametro que move a margem de um teste."""

    model_config = ConfigDict(extra="forbid")

    owner: str  # id da peca, ou "cenario"
    parameter: str
    confidence: Confidence
    # Elasticidade: variacao percentual da razao capacidade / exigencia para 1%
    # a mais no parametro.
    elasticity: float
    # Parte da variancia da margem no Monte Carlo explicada por este parametro
    # (correlacao ao quadrado entre o parametro sorteado e a margem).
    variance_share: float


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    test_id: str
    title: str
    status: Status
    # O que o robo entrega e o que o teste exige, na unidade `unit`.
    capacity: float | None = None
    demand: float | None = None
    unit: str = ""
    # Margem = capacidade / exigencia - 1. 0.25 = sobra 25%.
    margin: float | None = None
    # Faixa de 90% do Monte Carlo sobre as tolerancias das pecas e do cenario.
    margin_p05: float | None = None
    margin_p95: float | None = None
    # Fracao das amostras do Monte Carlo em que o teste passa.
    pass_fraction: float | None = None
    samples: int = Field(default=0, ge=0)
    # Pior confianca entre os parametros que movem a margem.
    confidence: Confidence | None = None
    bottleneck_part_id: str | None = None
    drivers: list[Driver] = []
    uses_unreviewed_parts: bool = False
    suggestions: list[Suggestion] = []
    explanation: str
    notes: list[str] = []


def _dim(dimension: str):
    return BeforeValidator(lambda v: parse_dimensioned(v, dimension))


Speed = Annotated[float, _dim("m/s")]
Duration = Annotated[float, _dim("s")]


class Payload(BaseModel):
    """Carga util levada na missao: uma massa pontual presa ao corpo raiz."""

    model_config = ConfigDict(extra="forbid")

    mass: MassValue
    # Posicao no referencial do robo (x para a frente, z para cima, z = 0 no chao).
    position: tuple[Length, Length, Length]


class Budget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: float = Field(gt=0)
    currency: str = Field(pattern=r"^[A-Z]{3}$")


class Mission(BaseModel):
    """O que o robo tem que fazer. Sao exigencias de quem projeta, nao numeros
    fisicos: nao carregam fonte. Requisito ausente = teste sem veredito, so com
    a capacidade."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    name: str
    # Inclinacao de trabalho: a rampa em que velocidade, patinagem, estabilidade,
    # energia e termico sao avaliados. So subida: descendo, a carga empurra o motor e o
    # modelo eletrico nao vale (analytic/vehicle.py).
    slope: Angle = Field(default="0 deg", validate_default=True)
    payload: Payload | None = None
    # O robo tem que subir pelo menos isto.
    min_max_incline: Angle | None = None
    min_speed: Speed | None = None  # na inclinacao de trabalho, com a carga
    min_autonomy_time: Duration | None = None
    min_autonomy_distance: Length | None = None
    budget: Budget | None = None
    max_mass: MassValue | None = None  # do robo, sem a carga util

    @field_validator("slope", "min_max_incline")
    @classmethod
    def _uphill(cls, value: float | None) -> float | None:
        if value is not None and not 0 <= value < math.pi / 2:
            raise ValueError("a inclinação precisa ser de 0° (piso plano) a menos de 90°")
        return value
