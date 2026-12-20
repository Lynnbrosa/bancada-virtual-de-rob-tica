"""Comandos de eletronica: `bancada circuit ngspice`, `bancada circuit import`
e `bancada circuit generate`."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def cmd_ngspice(args: argparse.Namespace) -> int:
    from bancada.circuit import ngspice

    try:
        settings = ngspice.settings_from_env()
    except ngspice.NgspiceError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"ngspice: {settings.executable}")
    print(f"tempo limite: {settings.timeout_s:g} s")
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    from bancada.circuit import kicad
    from bancada.circuit.netlist import NetlistError, to_spice

    try:
        netlist = kicad.read_netlist(Path(args.netlist).read_text(encoding="utf-8"))
        conversion = kicad.to_circuit(netlist, title=Path(args.netlist).stem)
        text = to_spice(conversion.circuit)
    except (OSError, kicad.KicadError, NetlistError) as exc:
        print(f"erro: {exc}", file=sys.stderr)
        return 1
    print(f"{len(netlist.components)} componentes, {len(netlist.nets)} nets")
    print("netlist SPICE dos componentes com modelo:")
    print(text, end="")
    if conversion.not_simulated:
        print("fora da simulação:")
        for item in conversion.not_simulated:
            print(f"  {item.ref} ({item.value}): {item.reason}")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    from pydantic import ValidationError

    from bancada.circuit import generate
    from bancada.io import load_robot
    from bancada.parts import load_library

    try:
        robot = load_robot(Path(args.robot))
    except (OSError, ValidationError) as exc:
        print(f"erro ao ler o robô: {exc}", file=sys.stderr)
        return 1
    report = load_library(Path(args.parts or os.environ.get("BANCADA_PARTS_DIR", "parts")))
    if not report.ok:
        print("biblioteca com erro; rode 'bancada parts validate'", file=sys.stderr)
        return 1
    try:
        schematic = generate.from_robot(robot, report.parts)
    except generate.GenerateError as exc:
        print(f"erro: {exc}", file=sys.stderr)
        return 1
    from bancada.circuit import kicad_sch

    net_path, text_path = generate.write_files(schematic, Path(args.out))
    sch_path = kicad_sch.write_schematic(schematic, Path(args.out), report.parts)
    print(f"netlist do KiCad: {net_path}")
    print(f"esquema do KiCad: {sch_path}")
    print(f"esquema em texto: {text_path}")
    print(
        "aviso: símbolos genéricos ligados por rótulos de rede, sem footprints; pinos "
        "que nenhum fio usa ficam marcados como não conectados. Este comando não abre "
        "os arquivos no KiCad: a netlist não foi conferida contra o KiCad"
    )
    return 0


def add_parsers(sub) -> None:
    """Registra os comandos no parser principal (chamado por bancada.cli)."""
    circuit = sub.add_parser("circuit", help="eletrônica: ngspice, KiCad, esquema inicial")
    circuit_sub = circuit.add_subparsers(dest="circuit_command", required=True)

    status = circuit_sub.add_parser("ngspice", help="diz qual ngspice será usado")
    status.set_defaults(func=cmd_ngspice)

    imp = circuit_sub.add_parser("import", help="lê uma netlist .net do KiCad")
    imp.add_argument("netlist", help="arquivo .net exportado pelo KiCad")
    imp.set_defaults(func=cmd_import)

    gen = circuit_sub.add_parser("generate", help="gera o esquema inicial de um robô")
    gen.add_argument("robot", help="arquivo do robô (YAML ou JSON)")
    gen.add_argument("--out", required=True, help="pasta de saída")
    gen.add_argument("--parts", default=None, help="pasta da biblioteca de peças")
    gen.set_defaults(func=cmd_generate)
