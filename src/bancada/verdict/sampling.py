"""Sorteio dos parametros incertos para o Monte Carlo dos vereditos.

Um parametro e um campo Quantity de uma peca usada pelo robo, ou o atrito do
cenario. Cada um e multiplicado por um fator sorteado.

Distribuicao: lognormal com mediana 1. `tol_rel` e lido como a faixa de cerca
de 95% (dois desvios padrao): sigma = ln(1 + tol_rel) / 2, o que poe 95% dos
fatores entre 1 / (1 + tol) e 1 + tol. Lognormal em vez de normal porque varias
tolerancias sao grandes (a resistencia do driver vai do tipico ao dobro) e uma
normal sortearia valores negativos. Para tolerancias pequenas as duas coincidem.

Simplificacoes declaradas:
- Todas as unidades de uma mesma peca recebem o mesmo fator (os quatro motores
  variam juntos). A tolerancia e tratada como incerteza sobre o modelo da peca,
  nao como variacao de unidade para unidade. E o lado conservador: nao ha
  cancelamento entre motores.
- Os parametros sao sorteados de forma independente entre si.
- Parametro com tol_rel 0 e exato e fica fora do sorteio.
- Temperaturas nao sao sorteadas (tolerancia relativa nao faz sentido em escala
  com zero arbitrario), nem curvas tabeladas, nem as massas e cotas da estrutura
  do robo, que sao cotas de projeto sem tolerancia declarada.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from bancada.core.quantity import Confidence, Quantity
from bancada.core.units import ureg
from bancada.parts.schema import PartBase
from bancada.robot.schema import Robot
from bancada.scenario.schema import Scenario

# Tolerancia relativa usada quando o parametro nao declara a sua
# (ARCHITECTURE.md, secao 11). Convencao do projeto, nao numero medido.
DEFAULT_TOLERANCE = {
    Confidence.DATASHEET: 0.10,
    Confidence.MEDIDO: 0.05,
    Confidence.ESTIMADO: 0.30,
}

SCENARIO = "cenario"
_KELVIN = ureg.Unit("kelvin").dimensionality


@dataclass(frozen=True)
class Parameter:
    owner: str  # id da peca, ou "cenario"
    field: str
    confidence: Confidence
    tolerance: float
    default_tolerance: bool  # a tolerancia veio do padrao por confianca

    @property
    def key(self) -> tuple[str, str]:
        return (self.owner, self.field)

    @property
    def sigma(self) -> float:
        return math.log1p(self.tolerance) / 2


def _parameter(owner: str, field: str, q: Quantity) -> Parameter | None:
    if ureg.Unit(q.unit).dimensionality == _KELVIN:
        return None
    declared = q.tol_rel is not None
    tolerance = q.tol_rel if declared else DEFAULT_TOLERANCE[q.confidence]
    if tolerance == 0:
        return None  # valor exato (condicao de ensaio, limite de especificacao)
    return Parameter(owner, field, q.confidence, tolerance, not declared)


def parameters(robot: Robot, library: dict[str, PartBase], scenario: Scenario) -> list[Parameter]:
    """Todos os parametros incertos do projeto, em ordem estavel."""
    found = []
    for part_id in sorted({m.part for m in robot.mounts}):
        part = library[part_id]
        for field in type(part).model_fields:
            value = getattr(part, field)
            if isinstance(value, Quantity):
                p = _parameter(part_id, field, value)
                if p is not None:
                    found.append(p)
    p = _parameter(SCENARIO, "friction", scenario.world.friction)
    if p is not None:
        found.append(p)
    return found


def draw(params: list[Parameter], samples: int, seed: int) -> np.ndarray:
    """Matriz (amostras, parametros) de fatores multiplicativos."""
    rng = np.random.default_rng(seed)
    sigma = np.array([p.sigma for p in params])
    return np.exp(rng.standard_normal((samples, len(params))) * sigma)


def apply(
    library: dict[str, PartBase],
    scenario: Scenario,
    factors: dict[tuple[str, str], float],
) -> tuple[dict[str, PartBase], Scenario]:
    """Copia da biblioteca e do cenario com os parametros multiplicados."""
    by_owner: dict[str, dict[str, float]] = {}
    for (owner, field), factor in factors.items():
        by_owner.setdefault(owner, {})[field] = factor
    new_library = dict(library)
    for owner, fields in by_owner.items():
        if owner == SCENARIO:
            continue
        part = library[owner]
        updates = {
            f: getattr(part, f).model_copy(update={"value": getattr(part, f).value * k})
            for f, k in fields.items()
        }
        new_library[owner] = part.model_copy(update=updates)
    if SCENARIO in by_owner:
        world = scenario.world
        friction = world.friction.model_copy(
            update={"value": world.friction.value * by_owner[SCENARIO]["friction"]}
        )
        scenario = scenario.model_copy(
            update={"world": world.model_copy(update={"friction": friction})}
        )
    return new_library, scenario
