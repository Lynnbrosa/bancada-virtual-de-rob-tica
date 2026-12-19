"""Carrega e valida uma pasta de pecas (um YAML por peca)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml
from pydantic import TypeAdapter, ValidationError

from bancada.parts.registry import Part
from bancada.parts.schema import PartBase

_ADAPTER: TypeAdapter[Part] = TypeAdapter(Part)


@dataclass
class LoadReport:
    parts: dict[str, PartBase] = field(default_factory=dict)
    # (arquivo, mensagem). Um arquivo invalido nao derruba os outros.
    errors: list[tuple[Path, str]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def load_part(path: Path) -> PartBase:
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return _ADAPTER.validate_python(data)


def load_library(root: Path) -> LoadReport:
    report = LoadReport()
    for path in sorted(root.rglob("*.yaml")):
        try:
            part = load_part(path)
        except ValidationError as exc:
            report.errors.append((path, str(exc)))
            continue
        except (yaml.YAMLError, ValueError, TypeError) as exc:
            report.errors.append((path, f"{type(exc).__name__}: {exc}"))
            continue
        if part.id in report.parts:
            report.errors.append((path, f"id duplicado: {part.id}"))
            continue
        report.parts[part.id] = part
    return report
