"""CLI: biblioteca de pecas, inclinacao maxima, vereditos de uma missao e firmware.

Os comandos de revisao de pecas e de ingestao de datasheets ficam em ingest/cli.py.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

from bancada import __version__
from bancada.circuit.cli import add_parsers as add_circuit_parsers
from bancada.copilot.cli import add_parsers as add_copilot_parsers
from bancada.export.cli import add_parsers as add_export_parsers
from bancada.ingest.cli import add_parsers as add_ingest_parsers
from bancada.parts import ReviewStatus, load_library
from bancada.twin.cli import add_parsers as add_twin_parsers
from bancada.vision.cli import add_vision_parsers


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


def cmd_parts_model(args: argparse.Namespace) -> int:
    """Modelo 3D de uma peca: baixar (so com --fetch), medir contra o datasheet e
    gerar o GLB. O arquivo baixado e o GLB ficam fora do repo, em models_dir()."""
    from bancada.cad import part_model

    report = load_library(_parts_dir(args.dir))
    if args.part not in report.parts:
        print(f"peça não encontrada: {args.part}", file=sys.stderr)
        return 2
    part = report.parts[args.part]
    try:
        if args.fetch:
            step = part_model.fetch(part)
            print(f"baixado e conferido: {step}")
        elif args.step:
            step = Path(args.step)
        else:
            step = part_model.local_path(part)
        if not step.is_file():
            print(
                f"não há modelo em {step}. Rode com --fetch para baixar de "
                f"{part.model_3d.source_url if part.model_3d else '(sem link)'} ou passe --step.",
                file=sys.stderr,
            )
            return 2
        measured = part_model.measure(step, part)
        print(part_model.format_report(part, measured))
        glb = Path(args.glb) if args.glb else part_model.local_path(part).with_suffix(".glb")
        print(f"GLB: {part_model.write_glb(step, part, glb)}")
    except part_model.PartModelError as exc:
        print(f"erro: {exc}", file=sys.stderr)
        return 2
    return 0 if measured.ok else 1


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
    from bancada.robot.compile import CompileError, compile_robot
    from bancada.sim.incline import climb, max_incline_sim, vehicle_case

    report = load_library(_parts_dir(args.parts))
    if not report.ok:
        print("biblioteca com erro; rode 'bancada parts validate'", file=sys.stderr)
        return 1
    robot_path = Path(args.robot)
    robot = load_robot(robot_path)
    scenario = load_scenario(Path(args.scenario))
    base = robot_path.parent
    scenario_dir = Path(args.scenario).parent
    compiled = compile_robot(
        robot, report.parts, scenario, base_dir=base, scenario_dir=scenario_dir
    )
    try:
        case = vehicle_case(compiled)
    except (ValueError, CompileError) as exc:
        # Robo sem rodas (braco, quadrupede): o calculo de inclinacao e de veiculo.
        print(f"inclinacao maxima nao se aplica a este robo: {exc}", file=sys.stderr)
        return 1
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

    if analytic.angle <= 0:
        # Sem angulo positivo nao ha faixa de busca nem erro relativo a calcular.
        print("simulação:              não rodou, porque o cálculo diz que o robô não sobe nada")
        return 0
    lo, hi = 0.8 * analytic.angle, min(1.2 * analytic.angle, math.radians(89))
    try:
        simulated = max_incline_sim(
            robot,
            report.parts,
            scenario,
            lo=lo,
            hi=hi,
            tolerance=math.radians(0.1),
            base_dir=base,
            scenario_dir=scenario_dir,
        )
    except RuntimeError as exc:
        # A simulacao discorda do calculo em mais de 20%: nao ha numero a publicar.
        print(
            f"simulação e cálculo não concordam na faixa de {deg(lo):.1f} a {deg(hi):.1f} "
            f"graus: {exc}",
            file=sys.stderr,
        )
        return 1
    error = (simulated - analytic.angle) / analytic.angle
    print(
        f"simulacao:              {deg(simulated):6.2f} graus  "
        f"({error:+.1%} em relacao ao analitico)"
    )

    _, trace, _ = climb(robot, report.parts, scenario, simulated, base, scenario_dir)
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
    from bancada.robot.compile import CompileError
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
    scenario_dir = Path(args.scenario).parent
    result = assess(
        robot,
        report.parts,
        scenario,
        mission,
        samples=args.samples,
        seed=args.seed,
        base_dir=base,
        scenario_dir=scenario_dir,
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
        try:
            sim = simulate_nominal(
                robot, report.parts, scenario, mission, base_dir=base, scenario_dir=scenario_dir
            )
        except (ValueError, CompileError) as exc:
            # Conferencia contra a simulacao so existe para veiculo em plano ou rampa.
            print(f"  sem conferencia na simulacao: {exc}")
            sim = None
        for row in sim.rows if sim is not None else []:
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


def cmd_firmware_build(args: argparse.Namespace) -> int:
    from bancada.firmware.build import BuildError, build_sil

    try:
        path = build_sil(force=args.force)
    except BuildError as exc:
        print(f"erro: {exc}", file=sys.stderr)
        return 2
    print(f"firmware compilado para o PC: {path}")
    return 0


def cmd_firmware_step(args: argparse.Namespace) -> int:
    import json

    from bancada.firmware.build import BuildError
    from bancada.firmware.experiment import duty_step
    from bancada.firmware.hil import HilError, SerialTransport, dry_run
    from bancada.firmware.loop import counts_per_rad
    from bancada.firmware.sil import VirtualBoard
    from bancada.io import load_control, load_robot

    report = load_library(_parts_dir(args.parts))
    robot = load_robot(Path(args.robot))
    config = load_control(Path(args.control))
    base_dir = Path(args.robot).parent
    try:
        sil = duty_step(robot, report.parts, config, args.duty, start=args.start, base_dir=base_dir)
    except (BuildError, ValueError) as exc:
        print(f"erro: {exc}", file=sys.stderr)
        return 2

    model = sil.model
    print(f"degrau de {args.duty:g} no ciclo de trabalho, rodas livres, pedido em {args.start:g} s")
    print(
        f"  analitico: constante de tempo {model.time_constant * 1e3:.2f} ms, "
        f"velocidade final {model.final_speed:.3f} rad/s, atraso {sil.delay * 1e3:.1f} ms"
    )
    print(
        f"  software in the loop: {len(sil.log.time)} passos de controle, "
        f"maior diferenca {sil.max_error:.2%} da velocidade final"
    )
    for note in sil.trace.notes:
        print(f"  nota: {note}")
    if not sil.linear:
        print(
            "  nota: o driver limitou corrente ou desligou por subtensao; o motor deixa de "
            "ser de primeira ordem e a comparacao nao vale. Use um degrau menor"
        )
    record = {
        "duty": args.duty,
        "start_s": args.start,
        "time_constant_s": model.time_constant,
        "final_speed_rad_s": model.final_speed,
        "delay_s": sil.delay,
        "sil_max_error": sil.max_error,
    }

    if args.port:
        virtual = dry_run()
        if virtual:
            from bancada.firmware.experiment import BENCH_TIMESTEP, bench_scenario
            from bancada.robot.compile import compile_robot

            compiled = compile_robot(
                robot, report.parts, bench_scenario(), base_dir=base_dir, timestep=BENCH_TIMESTEP
            )
            payload = config.payload(len(compiled.motors), counts_per_rad(compiled))

            def transport():
                return VirtualBoard(payload)

            print(
                "  BANCADA_DRY_RUN ligado (padrao): nada foi enviado para "
                f"{args.port}; o ensaio usou a placa virtual. Para a placa de verdade, "
                "rode com BANCADA_DRY_RUN=false"
            )
        else:

            def transport():
                return SerialTransport(args.port, args.baud)

        try:
            hil = duty_step(
                robot,
                report.parts,
                config,
                args.duty,
                start=args.start,
                transport=transport,
                base_dir=base_dir,
            )
        except HilError as exc:
            print(f"erro: {exc}", file=sys.stderr)
            return 2
        stats = hil.hil
        where = "placa virtual" if virtual else f"placa em {args.port}"
        print(
            f"  hardware in the loop ({where}): maior diferenca {hil.max_error:.2%} "
            "da velocidade final"
        )
        record["hil"] = {
            "virtual_board": virtual,
            "max_error": hil.max_error,
            "steps": stats.steps,
            "round_trip_median_s": stats.round_trip_median,
            "round_trip_p95_s": stats.round_trip_p95,
            "round_trip_max_s": stats.round_trip_max,
            "exec_median_us": stats.exec_median_us,
            "measured_rate_hz": stats.measured_rate,
            "configured_rate_hz": config.loop_rate,
            "real_time": stats.real_time,
        }
        if not virtual:
            verdict = "cabe" if stats.real_time else "NAO cabe"
            print(
                f"  taxa medida: {stats.measured_rate:.0f} passos/s (ida e volta mediana "
                f"{stats.round_trip_median * 1e3:.2f} ms, 95% em "
                f"{stats.round_trip_p95 * 1e3:.2f} ms); passo de controle na placa "
                f"{stats.exec_median_us:.0f} us. O laco de {config.loop_rate:g} Hz {verdict} "
                "em tempo real por esta ligacao"
            )
    if args.record:
        Path(args.record).write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"  medicao gravada em {args.record}")
    failed = sil.max_error > args.tolerance or (
        "hil" in record and record["hil"]["max_error"] > args.tolerance
    )
    return 3 if failed else 0


def cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn

        from bancada.server.app import create_app
    except ImportError:
        print("a interface web precisa do extra 'web': uv sync --extra web", file=sys.stderr)
        return 2
    app = create_app(_parts_dir(args.parts), Path(args.workspace))
    print(f"bancada em http://127.0.0.1:{args.port}  (Ctrl+C para parar)")
    # So a propria maquina: o servidor nao tem autenticacao.
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    return 0


def _repo_dir(name: str, arg: str | None = None) -> Path:
    """Pasta pedida, ou a da pasta atual, ou a do repositorio: o programa pode ser aberto
    por um atalho, com qualquer pasta atual."""
    if arg:
        return Path(arg)
    return Path(name) if Path(name).is_dir() else Path(__file__).resolve().parents[2] / name


def cmd_app(args: argparse.Namespace) -> int:
    from bancada.desktop.startup import guarded

    return guarded(lambda: _create_shortcut() if args.atalho else _open_app(args))


def _create_shortcut() -> int:
    from bancada.desktop.shortcut import ShortcutError, create_shortcut, default_folder
    from bancada.desktop.startup import StartupError

    try:
        print(f"atalho criado: {create_shortcut(default_folder())}")
    except ShortcutError as exc:
        raise StartupError(str(exc)) from exc
    return 0


def _open_app(args: argparse.Namespace) -> int:
    from bancada.desktop.projects import ProjectError
    from bancada.desktop.startup import WEB_DIST, StartupError, check_requirements
    from bancada.desktop.window import run_window

    check_requirements()
    parts = _repo_dir("parts", args.parts or os.environ.get("BANCADA_PARTS_DIR"))
    project = Path(args.project) if args.project else None
    if project is not None and project.is_file():
        project = project.parent  # duplo clique no robo.yaml
    try:
        run_window(parts, _repo_dir("examples", args.workspace), project, web_dir=WEB_DIST)
    except ProjectError as exc:
        raise StartupError(f"não abriu: {exc}") from exc
    return 0


def app_main() -> int:
    """Entrada do executavel `bancada-app`, sem janela de terminal no Windows."""
    return main(["app", *sys.argv[1:]])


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

    model = parts_sub.add_parser(
        "model", help="modelo 3D de uma peca: baixar, medir contra o datasheet e gerar GLB"
    )
    model.add_argument("part", help="id da peca")
    model.add_argument("--step", help="arquivo STEP local")
    model.add_argument(
        "--fetch", action="store_true", help="baixa o modelo do link registrado na peca"
    )
    model.add_argument("--glb", help="onde gravar o GLB (padrao: pasta local de modelos)")
    model.add_argument("--dir", help="pasta da biblioteca")
    model.set_defaults(func=cmd_parts_model)

    add_ingest_parsers(sub, parts_sub)
    add_copilot_parsers(sub)
    add_circuit_parsers(sub)
    add_twin_parsers(sub)
    add_export_parsers(sub)
    add_vision_parsers(sub)

    app = sub.add_parser("app", help="abre a bancada como programa, em janela propria")
    app.add_argument("project", nargs="?", help="pasta do projeto, ou o robo.yaml dela")
    app.add_argument("--parts")
    app.add_argument("--workspace", help="pasta com os projetos de exemplo")
    app.add_argument(
        "--atalho",
        action="store_true",
        help="cria o atalho que abre o programa sem terminal, em vez de abrir a janela",
    )
    app.set_defaults(func=cmd_app)

    serve = sub.add_parser("serve", help="interface web local (so em 127.0.0.1)")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--parts")
    serve.add_argument("--workspace", default="examples", help="pasta com os projetos")
    serve.set_defaults(func=cmd_serve)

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

    firmware = sub.add_parser("firmware", help="firmware: compilar e ensaiar")
    firmware_sub = firmware.add_subparsers(dest="firmware_command", required=True)
    build = firmware_sub.add_parser("build", help="compila o firmware para o PC")
    build.add_argument("--force", action="store_true", help="recompila mesmo sem mudanca")
    build.set_defaults(func=cmd_firmware_build)
    step = firmware_sub.add_parser(
        "step", help="degrau em bancada: firmware contra a primeira ordem com atraso"
    )
    step.add_argument("robot", help="arquivo do robo (YAML ou JSON)")
    step.add_argument("control", help="arquivo de controle")
    step.add_argument("--parts", help="pasta da biblioteca (default: ./parts)")
    step.add_argument("--duty", type=float, default=0.5, help="ciclo de trabalho do degrau")
    step.add_argument("--start", type=float, default=0.0, help="instante do pedido, em s")
    step.add_argument("--port", help="porta serial da placa, para hardware in the loop")
    step.add_argument("--baud", type=int, default=921600)
    step.add_argument("--record", help="grava a medicao neste arquivo JSON")
    step.add_argument(
        "--tolerance",
        type=float,
        default=0.02,
        help="diferenca maxima aceita, como fracao da velocidade final",
    )
    step.set_defaults(func=cmd_firmware_step)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
