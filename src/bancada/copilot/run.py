"""Do pedido aos candidatos comparados.

1. A proposta (do Claude ou gravada) e conferida: de 3 a 10 candidatos, nomes
   unicos, todo id de peca existe na biblioteca e e da categoria certa. Uma
   proposta que fure isso e recusada inteira.
2. Cada candidato vira um robo (design/wheeled.py). O que nao fecha
   geometricamente fica na comparacao, com o motivo, e nao e avaliado.
3. Opcional: as cotas de cada candidato sao refinadas pelo otimizador
   (optimize/search.py), partindo do que foi proposto.
4. Cada candidato recebe os vereditos com Monte Carlo (verdict/run.py) e,
   opcionalmente, a conferencia do ponto nominal na simulacao completa.
5. A explicacao e montada aqui, so com os numeros dos vereditos. O texto livre
   do modelo (a ideia de cada candidato) e mostrado como proposta, a parte.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import yaml
from pydantic import ValidationError

from bancada.copilot.propose import (
    DIMENSIONS,
    MAX_CANDIDATES,
    MIN_CANDIDATES,
    REQUIREMENTS,
    ROLES,
    WHEELS,
    CopilotError,
)
from bancada.core.units import parse_dimensioned
from bancada.design import DesignError, WheeledSpec, wheeled_robot
from bancada.optimize import OBJECTIVES, Evaluation, Problem, assess_candidate, evolve, rank_key
from bancada.parts.schema import PartBase
from bancada.robot.schema import Robot
from bancada.scenario.schema import Scenario
from bancada.verdict import assess
from bancada.verdict.crosscheck import simulate_nominal
from bancada.verdict.metrics import TITLES
from bancada.verdict.run import Assessment
from bancada.verdict.schema import Mission, Status

# Refinamento: quanto cada cota pode se afastar do que foi proposto.
REFINE_SPAN = {"wheel_radius": 0.4, "wheelbase": 0.25, "track": 0.25}
# So conta como mudanca o que mexe mais que isto na cota.
CHANGE_THRESHOLD = 0.01
LABELS = {
    "wheel_radius": "raio da roda",
    "wheelbase": "distância entre eixos",
    "track": "bitola",
}
NAME_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]{0,60}")
STATUS_TEXT = {
    Status.PASSA: "passa",
    Status.MARGEM_BAIXA: "margem baixa",
    Status.NAO_PASSA: "não passa",
    Status.NAO_VALIDADO: "não validado",
    Status.NAO_AVALIADO: "sem veredito",
}


class Proposer(Protocol):
    def propose(self, request: str, library: dict[str, PartBase]) -> dict: ...


@dataclass
class SimRow:
    label: str
    unit: str
    analytic: float
    simulated: float
    difference: float


@dataclass
class Candidate:
    name: str
    idea: str
    spec: dict  # campos do WheeledSpec, no formato de arquivo
    proposed: dict  # o mesmo, como veio da proposta (antes do refinamento)
    requirements: dict = field(default_factory=dict, repr=False)
    error: str = ""  # preenchido quando o candidato nao pode ser construido
    robot: dict | None = field(default=None, repr=False)
    mission: dict | None = None  # documento da missao deste candidato
    nominal: Evaluation | None = field(default=None, repr=False)
    assessment: Assessment | None = field(default=None, repr=False)
    changes: list[str] = field(default_factory=list)
    sim: list[SimRow] = field(default_factory=list)
    sim_notes: list[str] = field(default_factory=list)
    explanation: str = ""

    @property
    def built(self) -> bool:
        return self.robot is not None

    @property
    def passes(self) -> bool:
        return bool(self.nominal and self.nominal.feasible)


@dataclass
class CopilotResult:
    request: str
    understanding: str
    unsupported: list[str]
    objective: str
    requirements: dict
    candidates: list[Candidate]  # do melhor para o pior
    served_by: str
    summary: str = ""
    notes: list[str] = field(default_factory=list)


def _require(data: dict, key: str, kind: type | tuple, where: str):
    if key not in data or not isinstance(data[key], kind) or isinstance(data[key], bool):
        raise CopilotError(f"proposta inválida: falta '{key}' em {where}")
    return data[key]


def parse_proposal(data: object, library: dict[str, PartBase]) -> dict:
    """Confere a proposta. Devolve-a normalizada ou levanta CopilotError."""
    if not isinstance(data, dict):
        raise CopilotError("proposta inválida: não é um objeto JSON")
    candidates = _require(data, "candidates", list, "a proposta")
    if not MIN_CANDIDATES <= len(candidates) <= MAX_CANDIDATES:
        raise CopilotError(
            f"a proposta trouxe {len(candidates)} candidatos; o copiloto trabalha com "
            f"{MIN_CANDIDATES} a {MAX_CANDIDATES}"
        )
    objective = _require(data, "objective", str, "a proposta")
    if objective not in OBJECTIVES:
        raise CopilotError(f"proposta inválida: objetivo desconhecido '{objective}'")
    mission = _require(data, "mission", dict, "a proposta")
    for key in mission:
        if key != "name" and key not in REQUIREMENTS:
            raise CopilotError(f"proposta inválida: requisito desconhecido '{key}'")

    names: set[str] = set()
    for index, candidate in enumerate(candidates):
        where = f"o candidato {index + 1}"
        if not isinstance(candidate, dict):
            raise CopilotError(f"proposta inválida: {where} não é um objeto")
        name = _require(candidate, "name", str, where)
        # O nome vira nome de pasta: so letras minusculas, digitos, hifen e sublinhado.
        if not NAME_PATTERN.fullmatch(name):
            raise CopilotError(f"proposta inválida: nome de candidato não aceito ('{name}')")
        if name in names:
            raise CopilotError(f"proposta inválida: nome de candidato repetido ('{name}')")
        names.add(name)
        for role, kind in ROLES.items():
            part_id = _require(candidate, role, str, where)
            part = library.get(part_id)
            # A regra do copiloto: so pecas da biblioteca.
            if part is None:
                raise CopilotError(
                    f"proposta recusada: o candidato '{name}' usa a peça '{part_id}', que não "
                    "está na biblioteca"
                )
            if not isinstance(part, kind):
                raise CopilotError(
                    f"proposta recusada: no candidato '{name}', '{part_id}' não serve como {role}"
                )
        for dimension in DIMENSIONS:
            value = _require(candidate, dimension, (int, float), where)
            if not math.isfinite(value) or value <= 0:
                raise CopilotError(f"proposta inválida: {dimension} de '{name}' não é positivo")
        if candidate.get("wheels", WHEELS) != WHEELS:
            raise CopilotError(
                f"proposta inválida: '{name}' não tem {WHEELS} rodas; os vereditos só cobrem "
                "robôs de dois eixos"
            )
    return data


def _spec(candidate: dict) -> dict:
    spec = {"name": candidate["name"], "wheels": WHEELS}
    spec.update({role: candidate[role] for role in ROLES})
    spec.update({name: f"{candidate[name]:g} {unit}" for name, unit in DIMENSIONS.items()})
    return spec


def mission_document(requirements: dict, spec: dict) -> dict:
    """A missao deste candidato, no formato de arquivo (texto com unidade)."""

    def number(key: str) -> float | None:
        value = requirements.get(key)
        return float(value) if isinstance(value, (int, float)) and value > 0 else None

    doc: dict = {
        "name": requirements.get("name") or "pedido do copiloto",
        "slope": f"{float(requirements.get('slope_deg') or 0):g} deg",
    }
    if (payload := number("payload_kg")) is not None:
        # A carga vai apoiada no centro do tampo do chassi. O chassi fica centrado
        # na altura dos eixos (design/wheeled.py), entao o tampo esta em
        # raio da roda + meia altura do chassi.
        top = parse_dimensioned(spec["wheel_radius"], "m") + 0.5 * parse_dimensioned(
            spec["chassis_height"], "m"
        )
        doc["payload"] = {"mass": f"{payload:g} kg", "position": ["0 m", "0 m", f"{top:.6g} m"]}
    for key, target, unit in (
        ("min_max_incline_deg", "min_max_incline", "deg"),
        ("min_speed_m_s", "min_speed", "m/s"),
        ("min_autonomy_min", "min_autonomy_time", "min"),
        ("min_autonomy_distance_m", "min_autonomy_distance", "m"),
        ("max_mass_kg", "max_mass", "kg"),
    ):
        if (value := number(key)) is not None:
            doc[target] = f"{value:g} {unit}"
    budget, currency = number("budget_value"), requirements.get("budget_currency")
    if budget is not None and isinstance(currency, str):
        doc["budget"] = {"value": budget, "currency": currency.upper()}
    return doc


def _problem(candidate: Candidate, library, scenario, objective: str) -> Problem:
    ranges = {}
    for name, span in REFINE_SPAN.items():
        value = parse_dimensioned(candidate.spec[name], "m")
        ranges[name] = (value * (1 - span), value * (1 + span))
    mission = Mission.model_validate(mission_document(candidate.requirements, candidate.spec))
    return Problem(candidate.spec, library, scenario, mission, objective, ranges=ranges)


def _mm(value: float) -> str:
    return f"{value * 1000:.0f} mm"


def _refine(candidate: Candidate, library, scenario, objective: str, seed: int, effort) -> None:
    population, generations = effort
    problem = _problem(candidate, library, scenario, objective)
    start = {name: parse_dimensioned(candidate.spec[name], "m") for name in REFINE_SPAN}
    found = evolve(
        problem, population=population, generations=generations, seed=seed, initial=[start]
    ).best
    refined_spec = dict(candidate.spec)
    refined_spec.update({name: f"{found.genes[name]:.6g} m" for name in REFINE_SPAN})
    refined = Candidate(
        candidate.name, candidate.idea, refined_spec, candidate.proposed, candidate.requirements
    )
    # A carga acompanha a altura do chassi: o refinado so vale se continuar melhor
    # quando avaliado com a propria missao.
    own = _problem(refined, library, scenario, objective)
    before = assess_candidate(problem, {})
    after = assess_candidate(own, {})
    if not (after.valid and rank_key(own, after) < rank_key(problem, before)):
        return
    for name in REFINE_SPAN:
        old, new = start[name], found.genes[name]
        if abs(new - old) / old > CHANGE_THRESHOLD:
            candidate.changes.append(f"{LABELS[name]}: {_mm(old)} → {_mm(new)}")
    if candidate.changes:
        candidate.spec = refined_spec


def _number(value: float, unit: str) -> str:
    text = f"{value:.3g}" if abs(value) < 100 else f"{value:.0f}"
    return f"{text.replace('.', ',')} {unit}".strip()


def _objective_text(objective: str, evaluation: Evaluation) -> str:
    unit = OBJECTIVES[objective].unit
    if objective == "menor_custo":
        unit = next(iter(evaluation.cost), "")
    if objective == "maior_folga":
        return f"{evaluation.objective:+.0%}"
    return _number(evaluation.objective, unit)


def _explain(candidate: Candidate, objective: str) -> str:
    """Texto montado so com numeros dos vereditos deste candidato."""
    verdicts = candidate.assessment.verdicts
    judged = [v for v in verdicts if v.margin is not None]
    failing = [v for v in judged if v.status is Status.NAO_PASSA]
    low = [v for v in judged if v.status is Status.MARGEM_BAIXA]
    parts = []
    if failing:
        parts.append(
            f"Não passa em {len(failing)} de {len(judged)} testes com veredito: "
            + "; ".join(
                f"{v.title} ({v.margin:+.0%}: {_number(v.capacity, v.unit)} para "
                f"{_number(v.demand, v.unit)} exigidos)"
                for v in failing
            )
            + "."
        )
    else:
        parts.append(f"Passa nos {len(judged)} testes com veredito.")
    if judged:
        tight = min(judged, key=lambda v: v.margin)
        if tight not in failing:
            parts.append(
                f"O teste mais apertado é {tight.title}, com {tight.margin:+.0%} de margem "
                f"(faixa de 90%: {tight.margin_p05:+.0%} a {tight.margin_p95:+.0%})."
            )
    if low:
        parts.append("Margem baixa em: " + ", ".join(v.title for v in low) + ".")
    nominal = candidate.nominal
    if nominal and math.isfinite(nominal.objective):
        label = OBJECTIVES[objective].label
        parts.append(f"No objetivo ({label}): {_objective_text(objective, nominal)}.")
    elif nominal and nominal.reason:
        parts.append(f"Objetivo sem valor: {nominal.reason}.")
    if candidate.changes:
        parts.append("O otimizador mudou em relação ao proposto: " + "; ".join(candidate.changes))
    unreviewed = any(v.uses_unreviewed_parts for v in verdicts)
    if unreviewed:
        parts.append("Usa peças ainda não revisadas por uma pessoa.")
    return " ".join(parts)


def _summary(result: CopilotResult) -> str:
    built = [c for c in result.candidates if c.built]
    passing = [c for c in built if c.passes]
    label = OBJECTIVES[result.objective].label
    if not built:
        return "Nenhum candidato pôde ser construído."
    best = built[0]
    if not passing:
        worst = ", ".join(TITLES.get(t, t) for t in best.nominal.failing) or "o objetivo"
        return (
            f"Nenhum dos {len(built)} candidatos avaliados passa em todos os testes. O que chega "
            f"mais perto é '{best.name}', que falha em: {worst}."
        )
    text = (
        f"{len(passing)} de {len(built)} candidatos avaliados passam em todos os testes. "
        f"Pelo objetivo ({label}) o melhor é '{best.name}', com "
        f"{_objective_text(result.objective, best.nominal)}"
    )
    if len(passing) > 1:
        second = passing[1]
        text += (
            f"; o segundo é '{second.name}', com "
            f"{_objective_text(result.objective, second.nominal)}"
        )
    return text + "."


def run_copilot(
    request: str,
    library: dict[str, PartBase],
    scenario: Scenario,
    proposer: Proposer,
    *,
    refine: bool = True,
    simulate: bool = False,
    samples: int = 200,
    seed: int = 0,
    refine_effort: tuple[int, int] = (12, 8),
) -> CopilotResult:
    if not request.strip():
        raise CopilotError("pedido vazio")
    data = parse_proposal(proposer.propose(request, library), library)
    objective = data["objective"]
    requirements = data["mission"]
    result = CopilotResult(
        request=request,
        understanding=str(data.get("understanding", "")),
        unsupported=[str(item) for item in data.get("unsupported", [])],
        objective=objective,
        requirements=requirements,
        candidates=[],
        served_by=str(data.get("served_by", "")),
    )

    for index, raw in enumerate(data["candidates"]):
        spec = _spec(raw)
        candidate = Candidate(raw["name"], str(raw.get("idea", "")), spec, dict(spec), requirements)
        result.candidates.append(candidate)
        try:
            WheeledSpec.model_validate(spec)
            if refine:
                _refine(candidate, library, scenario, objective, seed + index, refine_effort)
            built = WheeledSpec.model_validate(candidate.spec)
            candidate.robot = wheeled_robot(built, library)
            candidate.mission = mission_document(requirements, candidate.spec)
            mission = Mission.model_validate(candidate.mission)
            robot = Robot.model_validate(candidate.robot)
            candidate.nominal = assess_candidate(
                _problem(candidate, library, scenario, objective), {}
            )
            if not candidate.nominal.valid:
                raise DesignError(candidate.nominal.reason)
            candidate.assessment = assess(
                robot, library, scenario, mission, samples=samples, seed=seed
            )
        except ValidationError as exc:
            candidate.robot = None
            candidate.error = "; ".join(e["msg"] for e in exc.errors())
            continue
        except (DesignError, ValueError) as exc:
            candidate.robot = None
            candidate.error = str(exc)
            continue
        candidate.explanation = _explain(candidate, objective)
        if simulate:
            try:
                check = simulate_nominal(robot, library, scenario, mission)
            except ValueError as exc:
                candidate.sim_notes.append(f"Sem conferência na simulação: {exc}")
            else:
                candidate.sim = [
                    SimRow(r.label, r.unit, r.analytic, r.simulated, r.difference)
                    for r in check.rows
                ]
                candidate.sim_notes.extend(check.notes)

    def order(candidate: Candidate) -> tuple:
        if not candidate.built:
            return (9, 0.0, 0.0)
        return rank_key(_problem(candidate, library, scenario, objective), candidate.nominal)

    result.candidates.sort(key=order)
    result.summary = _summary(result)
    if result.unsupported:
        result.notes.append(
            "Fora do que a bancada avalia hoje (os candidatos não respondem por isto): "
            + "; ".join(result.unsupported)
        )
    if "payload" in mission_document(requirements, result.candidates[0].proposed):
        result.notes.append("A carga foi posta no centro do tampo do chassi de cada candidato.")
    result.notes.append(
        "Os números vêm dos modelos analíticos de regime (os mesmos dos vereditos), com Monte "
        f"Carlo de {samples} amostras sobre as tolerâncias das peças."
        + (
            " O ponto nominal de cada candidato foi conferido na simulação completa."
            if simulate
            else ""
        )
    )
    return result


def comparison(result: CopilotResult) -> dict:
    """A comparacao em dados simples (JSON)."""
    candidates = []
    for c in result.candidates:
        item: dict = {
            "name": c.name,
            "idea": c.idea,
            "spec": c.spec,
            "proposed": c.proposed,
            "built": c.built,
            "error": c.error,
            "changes": c.changes,
            "explanation": c.explanation,
        }
        if c.built:
            n = c.nominal
            item.update(
                passes=c.passes,
                objective=n.objective if math.isfinite(n.objective) else None,
                mass=n.mass,
                cost=n.cost,
                failing=list(n.failing),
                verdicts=[
                    {
                        "test_id": v.test_id,
                        "title": v.title,
                        "status": v.status.value,
                        "margin": v.margin,
                        "margin_p05": v.margin_p05,
                        "margin_p95": v.margin_p95,
                        "pass_fraction": v.pass_fraction,
                        "capacity": v.capacity,
                        "demand": v.demand,
                        "unit": v.unit,
                    }
                    for v in c.assessment.verdicts
                ],
                sim=[row.__dict__ for row in c.sim],
                sim_notes=c.sim_notes,
            )
        candidates.append(item)
    return {
        "request": result.request,
        "understanding": result.understanding,
        "unsupported": result.unsupported,
        "objective": result.objective,
        "requirements": result.requirements,
        "served_by": result.served_by,
        "summary": result.summary,
        "notes": result.notes,
        "candidates": candidates,
    }


def write_result(result: CopilotResult, out_dir: Path) -> list[Path]:
    """Grava a comparacao e, para cada candidato construido, o robo e a missao
    nos formatos que os outros comandos leem."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = [out_dir / "comparacao.json"]
    written[0].write_text(
        json.dumps(comparison(result), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for candidate in result.candidates:
        if not candidate.built:
            continue
        folder = out_dir / candidate.name
        folder.mkdir(exist_ok=True)
        for name, document in (("robo.yaml", candidate.robot), ("missao.yaml", candidate.mission)):
            path = folder / name
            path.write_text(
                yaml.safe_dump(document, allow_unicode=True, sort_keys=False), encoding="utf-8"
            )
            written.append(path)
    return written
