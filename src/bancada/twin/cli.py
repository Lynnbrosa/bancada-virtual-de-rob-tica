"""Comandos do gemeo digital: `bancada twin compare` e `bancada twin calibrate`.

Ligacao na CLI principal (src/bancada/cli.py), igual ao copiloto:
    from bancada.twin.cli import add_parsers as add_twin_parsers
    add_twin_parsers(sub)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml


def _library(arg: str | None):
    from bancada.parts import load_library

    root = Path(arg or os.environ.get("BANCADA_PARTS_DIR", "parts"))
    report = load_library(root)
    if not report.ok:
        print("biblioteca com erro; rode 'bancada parts validate'", file=sys.stderr)
        return None, root
    return report.parts, root


def _open(args: argparse.Namespace):
    from bancada.io import load_control
    from bancada.twin.telemetry import open_telemetry

    adc = load_control(Path(args.control)).bus_adc if args.control else None
    opened = open_telemetry(
        args.live, recorded=Path(args.telemetry), samples=args.samples, bus_adc=adc
    )
    if opened.warning:
        print(f"aviso: {opened.warning}")
    return opened.telemetry


def cmd_compare(args: argparse.Namespace) -> int:
    from bancada.io import load_robot, load_scenario
    from bancada.twin.compare import compare, unit_of
    from bancada.twin.simulate import TwinError, replay_duty, simulate_telemetry
    from bancada.twin.telemetry import TelemetryError

    library, _ = _library(args.parts)
    if library is None:
        return 1
    try:
        robot = load_robot(Path(args.robot))
        scenario = load_scenario(Path(args.scenario))
        telemetry = _open(args)
        motors = sum(1 for m in robot.mounts if m.drives_joint)
        run = simulate_telemetry(
            robot,
            library,
            scenario,
            telemetry.time,
            replay_duty(telemetry, motors),
            base_dir=Path(args.robot).parent,
            scenario_dir=Path(args.scenario).parent,
        )
    except (TelemetryError, TwinError, ValueError, OSError) as error:
        print(f"erro: {error}", file=sys.stderr)
        return 2
    result = compare(telemetry, run.telemetry, run.counts_per_rad, max_delay=args.max_delay)
    print(f"Telemetria ({telemetry.origin}) contra a simulação, {len(result.time)} pontos")
    if args.max_delay:
        print(
            f"  atraso estimado: {result.delay.seconds * 1000:+.1f} ms pelo sinal "
            f"{result.delay_signal} (correlação {result.delay.correlation:.3f})"
        )
    print("  sinal: erro RMS, erro máximo, erro relativo")
    for name, error in result.errors.items():
        relative = f"{error.relative:.1%}" if error.relative is not None else "sem referência"
        unit = unit_of(name)
        print(f"  {name}: {error.rms:.4g} {unit}, {error.max_abs:.4g} {unit}, {relative}")
    return 0


def _part_files(root: Path) -> dict[str, Path]:
    files = {}
    for path in sorted(root.rglob("*.yaml")):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (yaml.YAMLError, OSError):
            continue
        if isinstance(data, dict) and isinstance(data.get("id"), str):
            files.setdefault(data["id"], path)
    return files


def cmd_calibrate(args: argparse.Namespace) -> int:
    from bancada.io import load_robot, load_scenario
    from bancada.twin.calibrate import CalibrationError, calibrate, format_report
    from bancada.twin.library_update import ProposalError, propose, write_proposals
    from bancada.twin.simulate import TwinError
    from bancada.twin.telemetry import TelemetryError

    library, root = _library(args.parts)
    if library is None:
        return 1
    try:
        robot = load_robot(Path(args.robot))
        scenario = load_scenario(Path(args.scenario))
        telemetry = _open(args)
        result = calibrate(
            robot,
            library,
            scenario,
            telemetry,
            base_dir=Path(args.robot).parent,
            scenario_dir=Path(args.scenario).parent,
        )
    except (TelemetryError, TwinError, CalibrationError, ValueError, OSError) as error:
        print(f"erro: {error}", file=sys.stderr)
        return 2
    print(format_report(result))
    if not args.propose:
        return 0
    files = {**_part_files(root), "cenario": Path(args.scenario)}
    try:
        proposals, skipped = propose(result, files)
        written = write_proposals(proposals, Path(args.propose), library_root=root)
    except ProposalError as error:
        print(f"erro: {error}", file=sys.stderr)
        return 2
    for item in skipped:
        print(f"sem proposta para {item.key}: {item.reason}")
    for path in written:
        print(f"proposta gravada: {path}")
    if written:
        print("Nada foi alterado na biblioteca. Confira o diff e aplique à mão o que aceitar.")
    return 0


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("robot", help="arquivo do robô")
    parser.add_argument(
        "scenario", help="cenário do ensaio (o ângulo da rampa em que o robô andou)"
    )
    parser.add_argument("telemetry", help="telemetria gravada (.csv ou .jsonl)")
    parser.add_argument(
        "--live",
        help="lê ao vivo: serial:PORTA, udp:PORTA ou tcp:HOST:PORTA "
        "(só com BANCADA_DRY_RUN=false; senão usa o arquivo gravado)",
    )
    parser.add_argument("--samples", type=int, default=1000, help="amostras a ler ao vivo")
    parser.add_argument("--control", help="arquivo de controle (para o ADC do barramento)")
    parser.add_argument("--parts")


def add_parsers(sub) -> None:
    twin = sub.add_parser("twin", help="gêmeo digital: telemetria real contra a simulação")
    twin_sub = twin.add_subparsers(dest="twin_command", required=True)
    compare = twin_sub.add_parser("compare", help="erro por sinal entre o real e o simulado")
    _common(compare)
    compare.add_argument(
        "--max-delay", type=float, default=0.0, help="estima o atraso até este valor, em s"
    )
    compare.set_defaults(func=cmd_compare)
    calibrate = twin_sub.add_parser(
        "calibrate", help="ajusta atrito, resistência interna e inércia à telemetria"
    )
    _common(calibrate)
    calibrate.add_argument(
        "--propose", help="pasta onde gravar as propostas de alteração da biblioteca"
    )
    calibrate.set_defaults(func=cmd_calibrate)
