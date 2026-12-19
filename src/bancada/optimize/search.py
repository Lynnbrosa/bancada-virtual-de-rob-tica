"""Busca mista: escolhas de pecas e cotas continuas ao mesmo tempo.

Dois metodos, os dois explicitos e repetiveis (mesma semente, mesmo resultado):

- `grid`: varredura exaustiva. Todas as combinacoes das escolhas vezes uma grade
  regular das cotas. E a referencia: lenta, mas nao tem como errar o otimo da grade.
- `evolve`: algoritmo evolutivo (mu + lambda) com elitismo, seguido de um ajuste
  fino das cotas do melhor por busca em padrao (Hooke e Jeeves, 1961: testa um
  passo para cada lado em cada cota, fica com o que melhora e corta o passo pela
  metade quando nada melhora).

As avaliacoes rodam em serie na CPU, sobre os modelos analiticos de regime.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import numpy as np

from bancada.optimize.problem import Evaluation, Genes, Problem, assess_candidate, rank_key

# Desvio padrao da mutacao de uma cota, como fracao da faixa, no inicio e no fim.
MUTATION_START = 0.25
MUTATION_END = 0.02
# Probabilidade de trocar uma escolha (peca) num filho.
CHOICE_MUTATION = 0.2
# Ajuste fino: passo inicial e passo em que para, como fracao da faixa.
PATTERN_START = 0.05
PATTERN_STOP = 0.0005
# Cotas que diferem menos que isto (fracao da faixa) contam como o mesmo candidato.
SAME_CANDIDATE = 1e-6


@dataclass
class SearchResult:
    best: Evaluation
    # Os melhores candidatos distintos avaliados, do melhor para o pior.
    ranked: list[Evaluation]
    evaluations: int
    # O melhor valor do objetivo entre os que passam, ao fim de cada geracao.
    history: list[float] = field(default_factory=list)
    method: str = ""


class _Evaluator:
    """Avalia com memoria: o mesmo candidato nao e calculado duas vezes."""

    def __init__(self, problem: Problem, evaluate: Callable[[Problem, Genes], Evaluation]):
        self.problem = problem
        self.evaluate = evaluate
        self.cache: dict[tuple, Evaluation] = {}

    def key(self, genes: Genes) -> tuple:
        out = []
        for name in self.problem.gene_names:
            value = genes[name]
            if name in self.problem.ranges:
                low, high = self.problem.ranges[name]
                value = round((value - low) / (high - low) / SAME_CANDIDATE)
            out.append(value)
        return tuple(out)

    def __call__(self, genes: Genes) -> Evaluation:
        key = self.key(genes)
        if key not in self.cache:
            self.cache[key] = self.evaluate(self.problem, genes)
        return self.cache[key]

    def ranked(self, limit: int) -> list[Evaluation]:
        return sorted(self.cache.values(), key=lambda e: rank_key(self.problem, e))[:limit]


def _result(evaluator: _Evaluator, method: str, history: list[float], top: int) -> SearchResult:
    ranked = evaluator.ranked(top)
    return SearchResult(ranked[0], ranked, len(evaluator.cache), history, method)


def grid(
    problem: Problem,
    steps: int = 21,
    *,
    top: int = 10,
    evaluate: Callable[[Problem, Genes], Evaluation] = assess_candidate,
) -> SearchResult:
    """Varredura exaustiva: `steps` valores por cota, todas as combinacoes."""
    evaluator = _Evaluator(problem, evaluate)
    axes: list[Iterable] = [problem.choices[name] for name in problem.choices]
    axes += [np.linspace(low, high, steps) for low, high in problem.ranges.values()]
    for values in itertools.product(*axes):
        evaluator({n: _plain(v) for n, v in zip(problem.gene_names, values, strict=True)})
    return _result(evaluator, f"varredura exaustiva, {steps} valores por cota", [], top)


def _plain(value):
    return float(value) if isinstance(value, (float, np.floating)) else value


def _random_genes(problem: Problem, rng: np.random.Generator) -> Genes:
    genes: Genes = {name: str(rng.choice(options)) for name, options in problem.choices.items()}
    for name, (low, high) in problem.ranges.items():
        genes[name] = float(rng.uniform(low, high))
    return genes


def _child(problem: Problem, a: Genes, b: Genes, sigma: float, rng: np.random.Generator) -> Genes:
    """Cruzamento uniforme (cada gene vem de um dos pais) e mutacao."""
    child: Genes = {name: (a if rng.random() < 0.5 else b)[name] for name in problem.gene_names}
    for name, options in problem.choices.items():
        if rng.random() < CHOICE_MUTATION:
            child[name] = str(rng.choice(options))
    for name, (low, high) in problem.ranges.items():
        value = child[name] + rng.normal(0.0, sigma * (high - low))
        child[name] = float(np.clip(value, low, high))
    return child


def _pattern_search(problem: Problem, start: Evaluation, evaluator: _Evaluator) -> Evaluation:
    best = start
    step = PATTERN_START
    while step >= PATTERN_STOP and problem.ranges:
        improved = False
        for name, (low, high) in problem.ranges.items():
            for direction in (1.0, -1.0):
                value = float(
                    np.clip(best.genes[name] + direction * step * (high - low), low, high)
                )
                trial = evaluator({**best.genes, name: value})
                if rank_key(problem, trial) < rank_key(problem, best):
                    best, improved = trial, True
        if not improved:
            step /= 2
    return best


def evolve(
    problem: Problem,
    *,
    population: int = 24,
    generations: int = 30,
    seed: int = 0,
    initial: Iterable[Genes] = (),
    top: int = 10,
    evaluate: Callable[[Problem, Genes], Evaluation] = assess_candidate,
) -> SearchResult:
    """Algoritmo evolutivo (mu + lambda) e ajuste fino das cotas do melhor.

    `initial`: candidatos que entram na primeira geracao (por exemplo, os que o
    copiloto propos). Genes ausentes neles sao sorteados.
    """
    rng = np.random.default_rng(seed)
    evaluator = _Evaluator(problem, evaluate)

    def key(e: Evaluation) -> tuple:
        return rank_key(problem, e)

    people = []
    for genes in initial:
        people.append({**_random_genes(problem, rng), **{k: genes[k] for k in genes}})
    while len(people) < population:
        people.append(_random_genes(problem, rng))
    scored = sorted((evaluator(g) for g in people), key=key)

    history = []
    for generation in range(generations):
        # A mutacao encolhe geometricamente ao longo das geracoes: comeca
        # explorando a faixa toda e termina refinando.
        progress = generation / max(generations - 1, 1)
        sigma = MUTATION_START * (MUTATION_END / MUTATION_START) ** progress
        parents = scored[: max(2, population // 2)]
        children = []
        for _ in range(population):
            # Torneio de dois: de cada par sorteado, o melhor vira pai.
            a, b = (
                min((parents[i] for i in rng.integers(0, len(parents), 2)), key=key)
                for _ in range(2)
            )
            children.append(evaluator(_child(problem, a.genes, b.genes, sigma, rng)))
        # mu + lambda: pais e filhos disputam as vagas, entao o melhor nunca se perde.
        scored = sorted({id(e): e for e in [*scored, *children]}.values(), key=key)[:population]
        history.append(scored[0].objective if scored[0].feasible else float("nan"))

    _pattern_search(problem, scored[0], evaluator)
    return _result(
        evaluator,
        f"evolutivo, população {population}, {generations} gerações, semente {seed}, "
        "com ajuste fino das cotas",
        history,
        top,
    )
