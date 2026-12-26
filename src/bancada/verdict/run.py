"""Do projeto aos vereditos: ponto nominal, Monte Carlo, o que move cada margem
e sugestoes de troca.

Convencoes (do projeto, nao numeros fisicos):
- margem = capacidade / exigencia - 1;
- "nao passa" se a margem nominal e negativa;
- "passa com margem baixa" se a margem nominal e menor que LOW_MARGIN ou se o
  percentil 5 do Monte Carlo e negativo (ha chance real de nao passar);
- "passa" caso contrario.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from bancada.core.quantity import Confidence
from bancada.parts.schema import PartBase, ReviewStatus
from bancada.robot.bom import Bom
from bancada.robot.compile import CompileError
from bancada.robot.schema import Robot
from bancada.scenario.schema import Plane, Ramp, Scenario
from bancada.verdict import sampling
from bancada.verdict.metrics import TESTS, TITLES, Design, Metric, evaluate
from bancada.verdict.schema import Driver, Mission, Status, Suggestion, Verdict

LOW_MARGIN = 0.20
# Passo relativo da diferenca finita das elasticidades.
ELASTICITY_STEP = 0.01
# Elasticidade minima para um parametro contar como "move a margem".
RELEVANT_ELASTICITY = 0.05
# Elasticidade minima para a peca dona do parametro ser apontada como gargalo.
BOTTLENECK_ELASTICITY = 0.2
# Parte minima da incerteza para um parametro contar como relevante mesmo com
# elasticidade nula no ponto nominal. Correlacao ao quadrado entre n sorteios
# independentes tem media 1/n, entao o limiar sobe com poucas amostras (10/n).
RELEVANT_SHARE = 0.10
MAX_DRIVERS = 5
MAX_SUGGESTIONS = 3


@dataclass
class Assessment:
    verdicts: list[Verdict]
    parameters: list[sampling.Parameter]
    samples: int
    seed: int
    discarded: int  # amostras em que o projeto sorteado nao pode ser avaliado
    bom: Bom
    # Margens sorteadas por teste (nan onde nao ha veredito), para o relatorio.
    margin_samples: dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    def by_id(self, test_id: str) -> Verdict:
        return next(v for v in self.verdicts if v.test_id == test_id)


def _ratios(metrics: dict[str, Metric]) -> np.ndarray:
    return np.array([metrics[test_id].ratio for test_id, _ in TESTS])


def _status(margin: float, p05: float) -> Status:
    if margin < 0:
        return Status.NAO_PASSA
    if margin < LOW_MARGIN or p05 < 0:
        return Status.MARGEM_BAIXA
    return Status.PASSA


def _near_limit(failing: int, samples: int) -> bool:
    """A fracao real de amostras que nao passam pode estar dos dois lados de 5%?

    Intervalo de 95% de Wilson para uma proporcao (Wilson, 1927): p0 fica dentro dele
    quando |k/n - p0| <= z * raiz(p0 * (1 - p0) / n).
    """
    limit = 0.05
    return abs(failing / samples - limit) <= 1.96 * math.sqrt(limit * (1 - limit) / samples)


def _worst(confidences: list[Confidence]) -> Confidence | None:
    if not confidences:
        return None
    # A pior confianca e a de maior tolerancia padrao: estimado > datasheet > medido.
    return max(confidences, key=lambda c: sampling.DEFAULT_TOLERANCE[c])


def _variance_share(log_factors: np.ndarray, margins: np.ndarray) -> np.ndarray:
    """Correlacao ao quadrado entre cada parametro sorteado e a margem."""
    ok = np.isfinite(margins)
    shares = np.zeros(log_factors.shape[1])
    if ok.sum() < 3 or np.std(margins[ok]) == 0:
        return shares
    y = margins[ok] - margins[ok].mean()
    for j in range(log_factors.shape[1]):
        x = log_factors[ok, j] - log_factors[ok, j].mean()
        denominator = math.sqrt(float(x @ x) * float(y @ y))
        if denominator > 0:
            shares[j] = (float(x @ y) / denominator) ** 2
    return shares


def _offer_price(part: PartBase, currency: str | None) -> tuple[float, str] | None:
    offers = [o for o in part.offers if currency is None or o.currency == currency]
    if not offers:
        return None
    best = min(offers, key=lambda o: o.price)
    return best.price, best.currency


def _suggestions(
    design: Design, test_index: int, margin: float, nominal: np.ndarray, part_id: str
) -> list[Suggestion]:
    """Tenta cada peca da biblioteca da mesma categoria no lugar do gargalo e
    recalcula o projeto inteiro. So sugere o que melhora a margem do teste, e diz
    quais outros testes passam a nao passar. Nao confere encaixe mecanico."""
    current = design.library[part_id]
    quantity = sum(1 for m in design.robot.mounts if m.part == part_id)
    found = []
    for other in design.library.values():
        if other.id == part_id or other.category != current.category:
            continue
        mounts = [
            m.model_copy(update={"part": other.id}) if m.part == part_id else m
            for m in design.robot.mounts
        ]
        swapped = replace(design, robot=design.robot.model_copy(update={"mounts": mounts}))
        try:
            ratios = _ratios(evaluate(swapped)[0])
        except (CompileError, ValueError):
            continue
        after = ratios[test_index] - 1
        if not after > margin:
            continue
        broken = [
            TITLES[TESTS[i][0]]
            for i in range(len(TESTS))
            if i != test_index and nominal[i] >= 1 and ratios[i] < 1
        ]
        effect = f"margem de {margin:+.0%} para {after:+.0%}"
        if broken:
            effect += "; mas passa a não passar em: " + ", ".join(broken)
        new_price = _offer_price(other, None)
        old_price = _offer_price(current, new_price[1]) if new_price else None
        delta = (new_price[0] - old_price[0]) * quantity if new_price and old_price else None
        found.append(
            Suggestion(
                replace_part_id=part_id,
                with_part_id=other.id,
                effect=effect,
                margin_after=float(after),
                cost_delta=delta,
                currency=new_price[1] if delta is not None else None,
            )
        )
    found.sort(key=lambda s: s.margin_after, reverse=True)
    return found[:MAX_SUGGESTIONS]


# Testes que so dependem da lista de materiais, nao do piso. Os demais usam os
# modelos analiticos de piso plano ou rampa seca (verdict/metrics.py) e nao valem
# em cano, agua, lama, terreno ou degraus.
FLOOR_INDEPENDENT = {"custo", "peso"}


def assess(
    robot: Robot,
    library: dict[str, PartBase],
    scenario: Scenario,
    mission: Mission,
    *,
    samples: int = 500,
    seed: int = 0,
    base_dir: Path | None = None,
    scenario_dir: Path | None = None,
) -> Assessment:
    """`base_dir` e a pasta do robo; `scenario_dir`, a do arquivo do cenario."""
    design = Design(robot, library, scenario, mission, base_dir, scenario_dir)
    metrics, bom = evaluate(design)
    nominal = _ratios(metrics)
    params = sampling.parameters(robot, library, scenario)
    keys = [p.key for p in params]

    def ratios_with(factors: np.ndarray) -> np.ndarray:
        lib, scn = sampling.apply(library, scenario, dict(zip(keys, factors, strict=True)))
        return _ratios(evaluate(replace(design, library=lib, scenario=scn))[0])

    # Monte Carlo.
    factors = sampling.draw(params, samples, seed)
    sampled = np.full((samples, len(TESTS)), np.nan)
    discarded = 0
    for i in range(samples):
        try:
            sampled[i] = ratios_with(factors[i])
        except (CompileError, ValueError):
            # Ex.: corrente de vazio sorteada acima da de travamento.
            discarded += 1
    valid = ~np.isnan(sampled).all(axis=1) | np.isnan(nominal).all()

    # Elasticidades: um parametro por vez, 1% a mais.
    elasticity = np.zeros((len(params), len(TESTS)))
    for j in range(len(params)):
        step = np.ones(len(params))
        step[j] = 1 + ELASTICITY_STEP
        with np.errstate(invalid="ignore", divide="ignore"):
            elasticity[j] = (ratios_with(step) / nominal - 1) / ELASTICITY_STEP
    elasticity = np.nan_to_num(elasticity)

    unreviewed = any(
        library[m.part].review_status is not ReviewStatus.APROVADO for m in robot.mounts
    )
    log_factors = np.log(factors)
    verdicts, margin_samples = [], {}
    for t, (test_id, title) in enumerate(TESTS):
        metric = metrics[test_id]
        margins = sampled[valid, t] - 1
        margin_samples[test_id] = margins
        base = {
            "test_id": test_id,
            "title": title,
            "capacity": metric.capacity,
            "demand": metric.demand,
            "unit": metric.unit,
            "uses_unreviewed_parts": unreviewed,
            "notes": list(metric.notes),
        }
        if not isinstance(scenario.world, (Plane, Ramp)) and test_id not in FLOOR_INDEPENDENT:
            reason = (
                f"O cenário é '{scenario.world.type}': o modelo deste teste supõe piso plano "
                "ou rampa seca e não vê cano, água, lama, terreno nem degraus. Use a simulação "
                "completa desse mundo para avaliar."
            )
            # Os numeros vieram do modelo de piso plano ou rampa: nao valem nem como dado.
            base.update(capacity=None, demand=None, notes=[])
            verdicts.append(Verdict(status=Status.NAO_AVALIADO, explanation=reason, **base))
            continue
        if math.isnan(nominal[t]):
            reason = metric.reason or (
                f"{metric.explanation} Sem requisito na missão para este teste.".strip()
            )
            verdicts.append(Verdict(status=Status.NAO_AVALIADO, explanation=reason, **base))
            continue

        margin = float(nominal[t] - 1)
        finite = margins[np.isfinite(margins)]
        if len(finite) == 0:
            reason = (
                f"{metric.explanation} Nenhuma amostra do Monte Carlo pôde ser avaliada: sem "
                "faixa de confiança não há veredito."
            ).strip()
            verdicts.append(Verdict(status=Status.NAO_AVALIADO, explanation=reason, **base))
            continue
        p05, p95 = (float(x) for x in np.percentile(finite, [5, 95]))
        shares = _variance_share(log_factors[valid], margins)
        order = np.argsort(-np.abs(elasticity[:, t]))
        moves = np.abs(elasticity[:, t]) >= RELEVANT_ELASTICITY
        # A elasticidade so ve o ponto nominal. Um parametro pode mexe-lo pouco e ainda
        # assim mandar em boa parte das amostras: porque a tolerancia dele e larga, ou
        # porque o ponto nominal esta perto da quina entre dois limites (por exemplo
        # tracao e torque). Ele entra na lista e na confianca.
        hidden = ~moves & (shares >= max(RELEVANT_SHARE, 10 / len(finite)))
        listed = [j for j in order if moves[j]][: MAX_DRIVERS - min(hidden.sum(), MAX_DRIVERS - 1)]
        listed += sorted(np.flatnonzero(hidden), key=lambda j: -shares[j])
        if hidden.any():
            base["notes"].append(
                "Há parâmetro que quase não mexe o valor nominal mas explica boa parte da "
                "incerteza (está na lista, com efeito perto de zero). A peça apontada como "
                "gargalo vale para o ponto nominal, não para toda a faixa."
            )
        drivers = [
            Driver(
                owner=params[j].owner,
                parameter=params[j].field,
                confidence=params[j].confidence,
                elasticity=float(elasticity[j, t]),
                variance_share=float(shares[j]),
            )
            for j in listed[:MAX_DRIVERS]
        ]
        relevant = [params[j].confidence for j in range(len(params)) if moves[j] or hidden[j]]
        bottleneck = metric.bottleneck
        if (
            bottleneck is None
            and drivers
            and drivers[0].owner != sampling.SCENARIO
            and abs(drivers[0].elasticity) >= BOTTLENECK_ELASTICITY
        ):
            bottleneck = drivers[0].owner
        status = _status(margin, p05)
        failing = int((finite < 0).sum())
        if margin >= LOW_MARGIN and _near_limit(failing, len(finite)):
            base["notes"].append(
                f"São poucas amostras ({len(finite)}) para afirmar que menos de 5% não passam."
                if failing == 0
                else f"Na fronteira entre passa e margem baixa: {failing} de {len(finite)} "
                "amostras não passam, e o limite é 5%. Com outra semente o veredito pode mudar; "
                "aumente o número de amostras para decidir."
            )
        suggestions = []
        if status in (Status.NAO_PASSA, Status.MARGEM_BAIXA) and bottleneck is not None:
            suggestions = _suggestions(design, t, margin, nominal, bottleneck)
        verdicts.append(
            Verdict(
                status=status,
                margin=margin,
                margin_p05=p05,
                margin_p95=p95,
                pass_fraction=float((finite >= 0).mean()),
                samples=len(finite),
                confidence=_worst(relevant),
                bottleneck_part_id=bottleneck,
                drivers=drivers,
                suggestions=suggestions,
                explanation=metric.explanation,
                **base,
            )
        )
    return Assessment(verdicts, params, samples, seed, discarded, bom, margin_samples)
