"""Comando da entrega: `bancada deliver`.

Ligacao na CLI principal (src/bancada/cli.py), igual ao copiloto:
    from bancada.export.cli import add_parsers as add_export_parsers
    add_export_parsers(sub)

`--with-parts` inclui as pecas da oficina para impressao (STEP, STL, 3MF), por
bancada.export.parts.export_pieces. Outro exportador pode ser passado em
add_parsers(sub, export_parts=<funcao>): recebe (robo, biblioteca, pasta) e
devolve os arquivos gravados.
"""

from __future__ import annotations

import argparse
import os
import sys
from functools import partial
from pathlib import Path

from bancada.export.bundle import PartsExporter, deliver
from bancada.export.firmware import ENVIRONMENTS
from bancada.export.parts import export_pieces


def cmd_deliver(args: argparse.Namespace) -> int:
    from pydantic import ValidationError

    from bancada.export.manual import ManualError
    from bancada.io import load_robot
    from bancada.parts import load_library

    report = load_library(Path(args.parts or os.environ.get("BANCADA_PARTS_DIR", "parts")))
    if not report.ok:
        print("biblioteca com erro; rode 'bancada parts validate'", file=sys.stderr)
        return 1
    try:
        robot = load_robot(Path(args.robot))
        missing = sorted({m.part for m in robot.mounts} - set(report.parts))
        if missing:
            raise ValueError("peças fora da biblioteca: " + ", ".join(missing))
        exporter = args.export_parts or partial(export_pieces, base_dir=Path(args.robot).parent)
        delivery = deliver(
            robot,
            report.parts,
            Path(args.out),
            base_dir=Path(args.robot).parent,
            render=not args.no_render,
            firmware_environment=args.firmware_env,
            export_parts=exporter if args.with_parts else None,
        )
    except (ValidationError, ManualError, ValueError, OSError) as error:
        print(f"erro: {error}", file=sys.stderr)
        return 2
    print(f"Entrega gravada em {delivery.folder} ({len(delivery.files)} arquivos)")
    for warning in delivery.warnings:
        print(f"aviso: {warning}")
    return 0


def add_parsers(sub, export_parts: PartsExporter | None = None) -> None:
    parser = sub.add_parser(
        "deliver", help="pasta de entrega: lista de compras, manual de montagem e firmware"
    )
    parser.add_argument("robot", help="arquivo do robô")
    parser.add_argument("--out", required=True, help="pasta de destino")
    parser.add_argument("--no-render", action="store_true", help="manual sem imagens")
    parser.add_argument("--firmware-env", choices=list(ENVIRONMENTS), default="robo")
    parser.add_argument("--parts")
    parser.add_argument(
        "--with-parts",
        action="store_true",
        help="inclui as peças da oficina para impressão 3D (STEP, STL, 3MF; pede o extra cad)",
    )
    parser.set_defaults(func=cmd_deliver, export_parts=export_parts)
