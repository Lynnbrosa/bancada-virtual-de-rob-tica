"""Quantity: o tijolo da regra "todo numero tem fonte".

Cada parametro de uma peca guarda valor, unidade, fonte e confianca.
O valor em SI e derivado, nunca digitado.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from bancada.core.units import check_dimension, to_si


class Confidence(StrEnum):
    """De onde vem a confianca no numero. A ordem importa nos vereditos:
    um veredito herda a pior confianca entre os parametros que o gargalo usa."""

    DATASHEET = "datasheet"
    MEDIDO = "medido"
    ESTIMADO = "estimado"


class Source(BaseModel):
    """Onde o numero foi lido."""

    model_config = ConfigDict(extra="forbid")

    url: str | None = None
    page: int | None = Field(default=None, ge=1)
    # Para `medido`: como foi medido (instrumento, data, id da calibracao).
    # Para `estimado`: o metodo da estimativa.
    note: str | None = None


class Quantity(BaseModel):
    """Um numero fisico com unidade, fonte, confianca e tolerancia."""

    model_config = ConfigDict(extra="forbid")

    value: float
    unit: str
    source: Source
    confidence: Confidence
    # Tolerancia relativa (0.1 = +-10%): a faixa em que se espera o valor verdadeiro
    # com cerca de 95% de confianca. O Monte Carlo dos vereditos a le como dois
    # desvios padrao. Sem tolerancia declarada, usa o padrao por confianca
    # (verdict/sampling.py), e o relatorio diz que usou o padrao.
    tol_rel: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _source_matches_confidence(self) -> Quantity:
        if self.confidence is Confidence.DATASHEET and not self.source.url:
            raise ValueError("confidence=datasheet exige source.url (e de preferencia source.page)")
        if self.confidence in (Confidence.MEDIDO, Confidence.ESTIMADO) and not self.source.note:
            raise ValueError(
                f"confidence={self.confidence.value} exige source.note dizendo "
                "como foi medido ou estimado"
            )
        # Valida que a unidade existe no pint ja na leitura.
        to_si(self.value, self.unit)
        return self

    @property
    def si(self) -> float:
        """Valor em SI base."""
        return to_si(self.value, self.unit)[0]

    @property
    def si_unit(self) -> str:
        return to_si(self.value, self.unit)[1]


class Dimension(str):
    """Marca, na anotacao do campo, a dimensao que ele exige (uma unidade de
    referencia). Serve a quem inspeciona o schema: o gabarito de peca e a ingestao."""


def quantity_of(dimension: str) -> type[Quantity]:
    """Tipo anotado: Quantity cuja unidade tem a dimensao de `dimension`.

    Uso num schema de peca:
        stall_torque: quantity_of("N*m")
    Um arquivo que traga "12 V" nesse campo falha na validacao.
    """

    def _check(q: Quantity) -> Quantity:
        check_dimension(q.unit, dimension)
        return q

    return Annotated[Quantity, AfterValidator(_check), Dimension(dimension)]  # type: ignore[return-value]
