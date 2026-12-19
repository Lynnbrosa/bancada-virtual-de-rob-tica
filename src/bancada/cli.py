"""CLI. Fase 0: validar e listar a biblioteca de pecas."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from bancada import __version__
from bancada.parts import load_library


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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
