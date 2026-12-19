"""O problema de projeto: o que pode variar, o que tem que valer e o que se quer.

Um candidato e um conjunto de genes sobre o gerador de robo de rodas
(design/wheeled.py): escolhas (ids de pecas, numero de rodas) e cotas continuas
(em SI). Avaliar um candidato e gerar o robo e rodar as mesmas contas dos
vereditos (verdict/metrics.py), que sao conferidas contra a simulacao.

Restricoes: todo teste que a missao exige tem que passar (margem >= 0).
Objetivo: um so, escolhido pelo nome. Um candidato que nao passa nunca ganha de
um que passa.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from pydantic import ValidationError

from bancada.design import DesignError, WheeledSpec, wheeled_robot
from bancada.parts.schema import PartBase
from bancada.robot.bom import Bom
from bancada.robot.compile import CompileError
from bancada.robot.schema import Robot
from bancada.scenario.schema import Scenario
from bancada.verdict.metrics import Design, Metric, evaluate
from bancada.verdict.schema import Mission

Genes = dict[str, str | float]

# Campos do WheeledSpec que podem ser escolha e os que podem ser cota continua.
CHOICE_FIELDS = ("motor", "driver", "battery", "wheels")
MASS_FIELDS = ("chassis_mass", "wheel_mass")
LENGTH_FIELDS = (
    "chassis_length",
    "chassis_width",
    "chassis_height",
    "wheel_radius",
    "wheel_width",
    "wheelbase",
    "track",
)
RANGE_FIELDS = LENGTH_FIELDS + MASS_FIELDS


@dataclass(frozen=True)
class Objective:
    label: str
    unit: str
    maximize: bool


OBJECTIVES: dict[str, Objective] = {
    "menor_custo": Objective("menor custo", "moeda das ofertas", False),
    "menor_massa": Objective("menor massa", "kg", False),
    "maior_velocidade": Objective("maior velocidade na inclinação de trabalho", "m/s", True),
    "maior_autonomia": Objective("maior autonomia em tempo", "min", True),
    "maior_inclinacao": Objective("maior inclinação máxima", "°", True),
    # A menor das margens: o projeto mais folgado no seu teste mais apertado.
    "maior_folga": Objective("maior folga no teste mais apertado", "margem", True),
}


class ProblemError(ValueError):
    pass


@dataclass(frozen=True)
class Problem:
    # Campos do WheeledSpec no formato de arquivo (cotas em texto com unidade).
    base: dict
    library: dict[str, PartBase]
    scenario: Scenario
    mission: Mission
    objective: str
    choices: dict[str, tuple[str, ...]] = field(default_factory=dict)
    ranges: dict[str, tuple[float, float]] = field(default_factory=dict)  # SI

    def __post_init__(self) -> None:
        if self.objective not in OBJECTIVES:
            raise ProblemError(
                f"objetivo desconhecido: {self.objective}. Opções: {', '.join(OBJECTIVES)}"
            )
        for name, options in self.choices.items():
            if name not in CHOICE_FIELDS:
                raise ProblemError(f"'{name}' não é um campo de escolha: {CHOICE_FIELDS}")
            if not options:
                raise ProblemError(f"escolha '{name}' sem opções")
        for name, (low, high) in self.ranges.items():
            if name not in RANGE_FIELDS:
                raise ProblemError(f"'{name}' não é uma cota contínua: {RANGE_FIELDS}")
            if not 0 < low < high:
                raise ProblemError(f"faixa de '{name}' inválida: {low} a {high}")
        if not self.choices and not self.ranges:
            raise ProblemError("nada para variar: informe ao menos uma escolha ou uma faixa")

    @property
    def gene_names(self) -> list[str]:
        return [*self.choices, *self.ranges]


@dataclass(frozen=True)
class Evaluation:
    genes: Genes
    # False: o candidato nao pode nem ser construido ou avaliado (`reason` diz por que).
    valid: bool
    reason: str = ""
    # Valor do objetivo na unidade dele (nan quando nao ha).
    objective: float = math.nan
    # Soma do que falta nos testes que nao passam (0 = todos passam).
    violation: float = 0.0
    margins: dict[str, float] = field(default_factory=dict)
    failing: tuple[str, ...] = ()
    mass: float = math.nan
    cost: dict[str, float] = field(default_factory=dict)
    robot: dict | None = field(default=None, repr=False, compare=False)

    @property
    def feasible(self) -> bool:
        return self.valid and self.violation == 0.0 and math.isfinite(self.objective)

    def mass_with_payload(self, payload: float) -> float:
        return self.mass + payload


def spec_of(problem: Problem, genes: Genes) -> dict:
    """Os campos do WheeledSpec deste candidato, no formato de arquivo."""
    spec = dict(problem.base)
    for name, value in genes.items():
        if name == "wheels":
            spec[name] = int(value)
        elif name in CHOICE_FIELDS:
            spec[name] = value
        elif name in MASS_FIELDS:
            spec[name] = f"{value:.6g} kg"
        else:
            spec[name] = f"{value:.6g} m"
    return spec


def _objective_value(name: str, metrics: dict[str, Metric], bom: Bom, margins) -> float:
    def capacity(test_id: str) -> float:
        value = metrics[test_id].capacity
        return math.nan if value is None else float(value)

    if name == "menor_custo":
        # Custo so e comparavel com todas as pecas com preco e numa moeda so.
        if bom.unpriced or len(bom.cost_by_currency) != 1:
            return math.nan
        return next(iter(bom.cost_by_currency.values()))
    if name == "menor_massa":
        return bom.total_mass
    if name == "maior_velocidade":
        return capacity("locomocao.velocidade")
    if name == "maior_autonomia":
        return capacity("energia.autonomia_tempo")
    if name == "maior_inclinacao":
        return capacity("locomocao.inclinacao_maxima")
    return min(margins.values()) if margins else math.nan


def assess_candidate(problem: Problem, genes: Genes) -> Evaluation:
    try:
        spec = WheeledSpec.model_validate(spec_of(problem, genes))
        robot = wheeled_robot(spec, problem.library)
        design = Design(
            Robot.model_validate(robot), problem.library, problem.scenario, problem.mission
        )
        metrics, bom = evaluate(design)
    except ValidationError as exc:
        return Evaluation(genes, False, "; ".join(e["msg"] for e in exc.errors()))
    except (DesignError, CompileError, ValueError) as exc:
        return Evaluation(genes, False, str(exc))

    margins = {
        test_id: metric.ratio - 1.0
        for test_id, metric in metrics.items()
        if not math.isnan(metric.ratio)
    }
    failing = tuple(test_id for test_id, margin in margins.items() if margin < 0)
    value = _objective_value(problem.objective, metrics, bom, margins)
    reason = ""
    if not math.isfinite(value):
        reason = (
            "custo não comparável: há peça sem preço ou preços em moedas diferentes"
            if problem.objective == "menor_custo"
            else "o objetivo não pode ser calculado para este candidato"
        )
    return Evaluation(
        genes=genes,
        valid=True,
        reason=reason,
        objective=value,
        violation=-sum(margins[t] for t in failing),
        margins=margins,
        failing=failing,
        mass=bom.total_mass,
        cost=dict(bom.cost_by_currency),
        robot=robot,
    )


def rank_key(problem: Problem, evaluation: Evaluation) -> tuple:
    """Menor e melhor. Ordem: os que passam, pelo objetivo; depois os que nao
    passam, pelo quanto falta (e, no empate, pelo objetivo); por ultimo os que
    nem podem ser avaliados."""
    if not evaluation.valid:
        return (3, 0.0, 0.0)
    if not math.isfinite(evaluation.objective):
        return (2, evaluation.violation, 0.0)
    sign = -1.0 if OBJECTIVES[problem.objective].maximize else 1.0
    if evaluation.violation > 0:
        # Arredondado: diferenca de ponto flutuante na soma nao decide o empate.
        return (1, round(evaluation.violation, 9), sign * evaluation.objective)
    return (0, sign * evaluation.objective, 0.0)
