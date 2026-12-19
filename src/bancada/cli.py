"""CLI: biblioteca de pecas, inclinacao maxima e vereditos de uma missao."""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

from bancada import __version__
from bancada.parts import ReviewStatus, load_library


def _parts_dir(arg: str | None) -> Path:
    return Path(arg or os.environ.get("BANCADA_PARTS_DIR", "parts"))


def cmd_parts_validate(args: argparse.Namespace) -> int:
    root = _parts_dir(args.dir)
    if not root.is_dir():
        print(f"pasta nao encontrada: {root}", file=sys.stderr)
        return 2
    report = load_library(root)
    for path, message in report.errors:
        print(f"ERRO {path}\n{message}\n", file=sys.stderr)
    print(f"{len(report.parts)} pecas validas, {len(report.errors)} com erro em {root}")
    return 0 if report.ok else 1


def cmd_parts_list(args: argparse.Namespace) -> int:
    root = _parts_dir(args.dir)
    report = load_library(root)
    for part in report.parts.values():
        print(f"{part.id}\t{part.category}\t{part.review_status.value}\t{part.model}")
    return 0 if report.ok else 1


def cmd_incline(args: argparse.Namespace) -> int:
    # Importa aqui para que os comandos de pecas nao carreguem o MuJoCo.
    from bancada.analytic import max_incline
    from bancada.io import load_robot, load_scenario
    from bancada.robot.compile import compile_robot
    from bancada.sim.incline import climb, max_incline_sim, vehicle_case

    report = load_library(_parts_dir(args.parts))
    if not report.ok:
        print("biblioteca com erro; rode 'bancada parts validate'", file=sys.stderr)
        return 1
    robot_path = Path(args.robot)
    robot = load_robot(robot_path)
    scenario = load_scenario(Path(args.scenario))
    base = robot_path.parent
    compiled = compile_robot(robot, report.parts, scenario, base_dir=base)
    case = vehicle_case(compiled)
    analytic = max_incline(case)
    deg = math.degrees

    print(f"robo: {robot.name}   massa {case.mass:.3f} kg   atrito {case.friction:.2f}")
    print(
        f"centro de massa: {case.com_from_rear * 1000:.0f} mm a frente do eixo traseiro, "
        f"{case.com_height * 1000:.0f} mm de altura; entre-eixos {case.wheelbase * 1000:.0f} mm"
    )
    print("calculo analitico:")
    print(f"  limite de tracao      {deg(analytic.traction_angle):6.2f} graus")
    torque = (
        "sobra torque"
        if analytic.torque_angle >= math.pi / 2 - 1e-9
        else (f"{deg(analytic.torque_angle):6.2f} graus")
    )
    print(f"  limite de torque      {torque}")
    print(f"  limite de tombamento  {deg(analytic.tipping_angle):6.2f} graus")
    print(
        f"  inclinacao maxima     {deg(analytic.angle):6.2f} graus, limitada por {analytic.binding}"
    )

    lo, hi = 0.8 * analytic.angle, min(1.2 * analytic.angle, math.radians(89))
    simulated = max_incline_sim(
        robot, report.parts, scenario, lo=lo, hi=hi, tolerance=math.radians(0.1), base_dir=base
    )
    error = (simulated - analytic.angle) / analytic.angle
    print(
        f"simulacao:              {deg(simulated):6.2f} graus  "
        f"({error:+.1%} em relacao ao analitico)"
    )

    _, trace, _ = climb(robot, report.parts, scenario, simulated, base)
    last = trace.time >= trace.time[-1] - 1.0
    print(
        f"no angulo maximo: barramento {trace.bus_voltage[last].mean():.2f} V, "
        f"bateria {trace.battery_current[last].mean():.2f} A, "
        f"motor {trace.motor_current[last].mean():.2f} A cada"
    )
    for name, on in trace.flags.items():
        if on:
            print(f"AVISO: {name}")
    for note in trace.notes:
        print(f"nota: {note}")
    used = {m.part for m in robot.mounts}
    pending = sorted(p for p in used if report.parts[p].review_status is not ReviewStatus.APROVADO)
    if pending:
        print(f"nota: pecas ainda nao revisadas: {', '.join(pending)}")
    world = scenario.world
    print(
        f"nota: o atrito do cenario e '{world.friction.confidence.value}'; se a tracao e o "
        "limite, o resultado vale o que esse numero valer"
    )
    return 0


def cmd_verdict(args: argparse.Namespace) -> int:
    from bancada.io import load_mission, load_robot, load_scenario
    from bancada.report import render
    from bancada.verdict import assess
    from bancada.verdict.crosscheck import simulate_nominal
    from bancada.verdict.schema import Status

    report = load_library(_parts_dir(args.parts))
    if not report.ok:
        print("biblioteca com erro; rode 'bancada parts validate'", file=sys.stderr)
        return 1
    robot_path = Path(args.robot)
    robot = load_robot(robot_path)
    scenario = load_scenario(Path(args.scenario))
    mission = load_mission(Path(args.mission))
    base = robot_path.parent
    result = assess(
        robot, report.parts, scenario, mission, samples=args.samples, seed=args.seed, base_dir=base
    )
    labels = {
        Status.PASSA: "passa",
        Status.MARGEM_BAIXA: "margem baixa",
        Status.NAO_PASSA: "NAO PASSA",
        Status.NAO_VALIDADO: "nao validado",
        Status.NAO_AVALIADO: "sem veredito",
    }
    print(f"robo: {robot.name}   missao: {mission.name}")
    print(f"Monte Carlo: {result.samples} amostras, semente {result.seed}")
    for v in result.verdicts:
        line = f"  {v.test_id:34s} {labels[v.status]:13s}"
        if v.margin is not None:
            line += (
                f" margem {v.margin:+8.0%}  faixa de 90% {v.margin_p05:+.0%} a {v.margin_p95:+.0%}"
                f"  passa em {v.pass_fraction:.0%}"
            )
        print(line)

    sim = None
    if not args.no_sim:
        print("conferindo o ponto nominal na simulacao...")
        sim = simulate_nominal(robot, report.parts, scenario, mission, base_dir=base)
        for row in sim.rows:
            print(
                f"  {row.label:22s} analitico {row.analytic:8.3f}  simulado {row.simulated:8.3f} "
                f"{row.unit}  ({row.difference:+.1%})"
            )
    out = Path(args.out)
    out.write_text(render(result, robot, report.parts, scenario, mission, sim), encoding="utf-8")
    print(f"relatorio: {out}")
    if args.json:
        import json

        data = [v.model_dump(mode="json") for v in result.verdicts]
        Path(args.json).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"vereditos em JSON: {args.json}")
    failed = any(v.status is Status.NAO_PASSA for v in result.verdicts)
    return 3 if failed and args.strict else 0


def cmd_scenario_set_friction(args: argparse.Namespace) -> int:
    from bancada.scenario.measure import record_friction

    try:
        mean, tol = record_friction(Path(args.scenario), args.angles, args.note)
    except ValueError as exc:
        print(f"erro: {exc}", file=sys.stderr)
        return 2
    print(f"atrito gravado em {args.scenario}: {mean:.3f} (+-{tol:.1%}), confianca medido")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bancada")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    parts = sub.add_parser("parts", help="biblioteca de pecas")
    parts_sub = parts.add_subparsers(dest="parts_command", required=True)

    validate = parts_sub.add_parser("validate", help="valida todos os arquivos de uma pasta")
    validate.add_argument("dir", nargs="?")
    validate.set_defaults(func=cmd_parts_validate)

    list_ = parts_sub.add_parser("list", help="lista as pecas validas")
    list_.add_argument("dir", nargs="?")
    list_.set_defaults(func=cmd_parts_list)

    scenario = sub.add_parser("scenario", help="cenarios")
    scenario_sub = scenario.add_subparsers(dest="scenario_command", required=True)
    friction = scenario_sub.add_parser(
        "set-friction",
        help="grava o atrito medido em plano inclinado (angulos de escorregamento, em graus)",
    )
    friction.add_argument("scenario", help="arquivo do cenario a atualizar")
    friction.add_argument("angles", nargs="+", type=float, help="um angulo por repeticao")
    friction.add_argument("--note", help="observacao sobre o ensaio (piso, roda, carga)")
    friction.set_defaults(func=cmd_scenario_set_friction)

    incline = sub.add_parser("incline", help="inclinacao maxima: analitico e simulado")
    incline.add_argument("robot", help="arquivo do robo (YAML ou JSON)")
    incline.add_argument("scenario", help="arquivo do cenario, com mundo do tipo rampa")
    incline.add_argument("--parts", help="pasta da biblioteca (default: ./parts)")
    incline.set_defaults(func=cmd_incline)

    verdict = sub.add_parser("verdict", help="vereditos de uma missao, com relatorio HTML")
    verdict.add_argument("robot", help="arquivo do robo (YAML ou JSON)")
    verdict.add_argument("scenario", help="arquivo do cenario")
    verdict.add_argument("mission", help="arquivo da missao (requisitos)")
    verdict.add_argument("--parts", help="pasta da biblioteca (default: ./parts)")
    verdict.add_argument("--samples", type=int, default=500, help="amostras do Monte Carlo")
    verdict.add_argument("--seed", type=int, default=0, help="semente do sorteio")
    verdict.add_argument("--out", default="relatorio.html", help="arquivo HTML de saida")
    verdict.add_argument("--json", help="tambem grava os vereditos neste arquivo JSON")
    verdict.add_argument(
        "--no-sim", action="store_true", help="nao confere o ponto nominal na simulacao"
    )
    verdict.add_argument(
        "--strict", action="store_true", help="sai com codigo 3 se algum teste nao passa"
    )
    verdict.set_defaults(func=cmd_verdict)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
