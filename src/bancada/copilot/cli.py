"""Comandos do copiloto e do design generativo: `bancada copilot` e
`bancada design optimize`."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import yaml


def _library(arg: str | None):
    from bancada.parts import load_library

    report = load_library(Path(arg or os.environ.get("BANCADA_PARTS_DIR", "parts")))
    if not report.ok:
        print("biblioteca com erro; rode 'bancada parts validate'", file=sys.stderr)
        return None
    return report.parts


def _pairs(items: list[str], what: str) -> dict[str, str]:
    out = {}
    for item in items:
        name, sep, value = item.partition("=")
        if not sep or not name or not value:
            raise ValueError(f"{what} mal escrito: '{item}' (esperado nome=valor)")
        out[name] = value
    return out


def cmd_optimize(args: argparse.Namespace) -> int:
    from pydantic import ValidationError

    from bancada.core.units import parse_dimensioned
    from bancada.io import load_mission, load_scenario
    from bancada.optimize import OBJECTIVES, Problem, ProblemError, evolve, grid
    from bancada.optimize.problem import MASS_FIELDS, spec_of
    from bancada.verdict.metrics import TITLES

    library = _library(args.parts)
    if library is None:
        return 1
    try:
        base = yaml.safe_load(Path(args.spec).read_text(encoding="utf-8"))
        choices = {
            name: tuple(v.strip() for v in value.split(","))
            for name, value in _pairs(args.choice, "--choice").items()
        }
        ranges = {}
        for name, value in _pairs(args.range, "--range").items():
            low, sep, high = value.partition(":")
            if not sep:
                raise ValueError(f"--range mal escrito: '{name}={value}' (esperado mínimo:máximo)")
            unit = "kg" if name in MASS_FIELDS else "m"
            ranges[name] = (parse_dimensioned(low, unit), parse_dimensioned(high, unit))
        problem = Problem(
            base,
            library,
            load_scenario(Path(args.scenario)),
            load_mission(Path(args.mission)),
            args.objective,
            choices,
            ranges,
        )
    except (OSError, ValueError, ValidationError, ProblemError, yaml.YAMLError) as exc:
        print(f"erro: {exc}", file=sys.stderr)
        return 2

    if args.method == "grid":
        result = grid(problem, steps=args.steps)
    else:
        result = evolve(
            problem, population=args.population, generations=args.generations, seed=args.seed
        )
    objective = OBJECTIVES[args.objective]
    print(f"objetivo: {objective.label}")
    print(f"método: {result.method}; {result.evaluations} candidatos avaliados (CPU)")
    for rank, e in enumerate(result.ranked[: args.top], start=1):
        genes = ", ".join(
            f"{name}={value if isinstance(value, str) else f'{value:.4g}'}"
            for name, value in e.genes.items()
        )
        if not e.valid:
            state = f"não pode ser construído: {e.reason}"
        elif e.failing:
            state = "não passa em " + ", ".join(TITLES.get(t, t) for t in e.failing)
        elif not math.isfinite(e.objective):
            state = e.reason
        else:
            state = f"{e.objective:.4g} {objective.unit}"
        print(f"  {rank:2d}. {genes}  ->  {state}")

    best = result.best
    if not best.feasible:
        print("nenhum candidato passa em todos os testes exigidos pela missão", file=sys.stderr)
        return 1
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            yaml.safe_dump(best.robot, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )
        spec_path = out.with_name(out.stem + ".spec.yaml")
        spec_path.write_text(
            yaml.safe_dump(spec_of(problem, best.genes), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        print(f"melhor robô gravado em {out} (cotas em {spec_path})")
    return 0


def cmd_copilot(args: argparse.Namespace) -> int:
    from pydantic import ValidationError

    from bancada.copilot import (
        ClaudeProposer,
        CopilotError,
        RecordedProposer,
        run_copilot,
        write_result,
    )
    from bancada.io import load_scenario

    library = _library(args.parts)
    if library is None:
        return 1
    try:
        scenario = load_scenario(Path(args.scenario))
    except (OSError, ValidationError, yaml.YAMLError) as exc:
        print(f"erro no cenário: {exc}", file=sys.stderr)
        return 2

    proposer = RecordedProposer(Path(args.recorded)) if args.recorded else ClaudeProposer()
    if args.save_answer and not args.recorded:
        # Guarda a resposta do modelo para repetir o pedido sem chamar a API.
        inner = proposer

        class _Saving:
            def propose(self, request, library):
                data = inner.propose(request, library)
                path = Path(args.save_answer)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                return data

        proposer = _Saving()

    try:
        result = run_copilot(
            args.request,
            library,
            scenario,
            proposer,
            refine=not args.no_refine,
            simulate=not args.no_sim,
            samples=args.samples,
            seed=args.seed,
        )
    except CopilotError as exc:
        print(f"erro: {exc}", file=sys.stderr)
        return 1

    print(f"entendido: {result.understanding}")
    print(f"proposta de: {result.served_by}")
    print()
    for rank, c in enumerate(result.candidates, start=1):
        if not c.built:
            print(f"{rank}. {c.name}: não pôde ser construído ({c.error})")
            continue
        print(f"{rank}. {c.name}  [{'passa' if c.passes else 'NÃO PASSA'}]")
        if c.idea:
            print(f"   ideia proposta pelo modelo: {c.idea}")
        print(f"   {c.explanation}")
        for row in c.sim:
            print(
                f"   simulação, {row.label}: {row.simulated:.4g} {row.unit} "
                f"(analítico {row.analytic:.4g}, diferença {row.difference:+.1%})"
            )
        for note in c.sim_notes:
            print(f"   nota da simulação: {note}")
    print()
    print(result.summary)
    for note in result.notes:
        print(f"nota: {note}")
    if args.out:
        written = write_result(result, Path(args.out))
        print(f"{len(written)} arquivos gravados em {args.out}")
    return 0


def add_parsers(sub) -> None:
    from bancada.optimize.problem import OBJECTIVES

    design = sub.add_parser("design", help="design generativo")
    design_sub = design.add_subparsers(dest="design_command", required=True)
    opt = design_sub.add_parser(
        "optimize", help="busca as melhores peças e cotas de um robô de rodas"
    )
    opt.add_argument("--spec", required=True, help="YAML com as cotas de partida (WheeledSpec)")
    opt.add_argument("--scenario", required=True)
    opt.add_argument("--mission", required=True)
    opt.add_argument("--objective", required=True, choices=list(OBJECTIVES))
    opt.add_argument(
        "--choice",
        action="append",
        default=[],
        help="campo=id1,id2 (motor, driver, battery, wheels)",
    )
    opt.add_argument(
        "--range",
        action="append",
        default=[],
        help='cota=mínimo:máximo, ex.: "wheel_radius=30 mm:80 mm"',
    )
    opt.add_argument("--method", choices=["evolve", "grid"], default="evolve")
    opt.add_argument("--population", type=int, default=24)
    opt.add_argument("--generations", type=int, default=30)
    opt.add_argument("--steps", type=int, default=21, help="valores por cota na varredura")
    opt.add_argument("--seed", type=int, default=0)
    opt.add_argument("--top", type=int, default=5)
    opt.add_argument("--out", help="grava o melhor robô neste arquivo YAML")
    opt.add_argument("--parts")
    opt.set_defaults(func=cmd_optimize)

    cop = sub.add_parser(
        "copilot", help="do pedido em linguagem natural a projetos candidatos comparados"
    )
    cop.add_argument("request", help="o que o robô tem que fazer, em texto livre")
    cop.add_argument("--scenario", required=True, help="cenário onde os candidatos são avaliados")
    cop.add_argument("--recorded", help="usa uma proposta gravada em JSON, sem chamar a API")
    cop.add_argument("--save-answer", help="grava a resposta do modelo neste arquivo JSON")
    cop.add_argument("--out", help="pasta para a comparação e os robôs dos candidatos")
    cop.add_argument("--no-refine", action="store_true", help="não otimiza as cotas propostas")
    cop.add_argument("--no-sim", action="store_true", help="não confere na simulação completa")
    cop.add_argument("--samples", type=int, default=200)
    cop.add_argument("--seed", type=int, default=0)
    cop.add_argument("--parts")
    cop.set_defaults(func=cmd_copilot)
