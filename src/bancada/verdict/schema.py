"""Formato de um veredito. A Fase 2 implementa os testes; o formato fecha na Fase 0
porque relatorio, copiloto e otimizador dependem dele."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from bancada.core.quantity import Confidence


class Status(StrEnum):
    PASSA = "passa"
    MARGEM_BAIXA = "passa_com_margem_baixa"
    NAO_PASSA = "nao_passa"
    # O teste depende de um modelo que ainda nao foi validado contra caso
    # analitico ou medicao. O numero aparece, mas nao vale como veredito.
    NAO_VALIDADO = "nao_validado"


class Suggestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    replace_part_id: str
    with_part_id: str
    # Efeito previsto, re-simulado, nunca estimado de cabeca.
    effect: str
    cost_delta: float | None = None
    currency: str | None = None


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    test_id: str
    status: Status
    # Margem = (capacidade - exigencia) / exigencia. 0.25 = sobra 25%.
    margin: float
    # Faixa de 90% do Monte Carlo sobre as tolerancias das pecas.
    margin_p05: float
    margin_p95: float
    samples: int = Field(ge=1)
    # Pior confianca entre os parametros que entram no gargalo.
    confidence: Confidence
    bottleneck_part_id: str | None = None
    uses_unreviewed_parts: bool = False
    suggestions: list[Suggestion] = []
    explanation: str
