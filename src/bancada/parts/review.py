"""Revisao e aprovacao de pecas.

Toda peca nasce `nao_revisado`. Aprovar e um ato de uma pessoa: ela confere cada
valor contra a pagina citada do datasheet e assina (`reviewed_by`, `reviewed_on`).
Este modulo mostra o que ha para conferir, ajuda conferindo no PDF se cada numero
esta mesmo na pagina citada, e grava a aprovacao. Nao aprova nada sozinho.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from bancada.core.quantity import Confidence, Quantity
from bancada.core.units import convert
from bancada.parts.library import load_part
from bancada.parts.registry import PART_MODELS
from bancada.parts.schema import Curve, PartBase, ReviewStatus
from bancada.parts.spec import field_specs

_REVIEW_LINE = re.compile(r"^(review_status|reviewed_by|reviewed_on):.*\n", re.MULTILINE)
_CATEGORY_LINE = re.compile(r"^category:.*\n", re.MULTILINE)


@dataclass(frozen=True)
class ReviewRow:
    field: str
    shown: str  # valor como esta no arquivo
    si: str  # o mesmo valor na unidade de referencia do campo, para pegar erro de unidade
    confidence: str
    page: int | None
    note: str


def review_rows(part: PartBase) -> list[ReviewRow]:
    """Uma linha por numero da peca que precisa de conferencia."""
    rows = []
    dimensions = {s.name: s.dimension for s in field_specs(type(part)) if s.dimension}

    def quantity(name: str, q: Quantity) -> None:
        reference = dimensions[name.split(".")[0]]
        rows.append(
            ReviewRow(
                name,
                f"{q.value:g} {q.unit}",
                f"{convert(q.value, q.unit, reference):.6g} {reference}",
                q.confidence.value,
                q.source.page,
                q.source.note or "",
            )
        )

    for name in type(part).model_fields:
        value = getattr(part, name)
        if isinstance(value, Quantity):
            quantity(name, value)
        elif isinstance(value, Curve):
            xs = [p[0] for p in value.points]
            rows.append(
                ReviewRow(
                    name,
                    f"curva, {len(value.points)} pontos, "
                    f"x de {xs[0]:g} a {xs[-1]:g} {value.x_unit}",
                    f"y em {value.y_unit}",
                    value.confidence.value,
                    value.source.page,
                    value.source.note or "",
                )
            )
        elif isinstance(value, dict):
            for key, item in value.items():
                if isinstance(item, Quantity):
                    quantity(f"{name}.{key}", item)
    return rows


def check_against_pdf(part: PartBase, document) -> dict[str, tuple[bool, str]]:
    """Para cada grandeza de datasheet: o numero esta impresso na pagina citada?

    Um "nao" e erro de pagina ou de digitacao. Um "sim" nao prova que o numero e
    do campo certo: so que a pagina citada o contem. `document` e o que
    ingest.pdf.read_pdf devolve.
    """
    from bancada.ingest.verify import has_number  # ingest e opcional na instalacao

    out: dict[str, tuple[bool, str]] = {}
    for name in type(part).model_fields:
        q = getattr(part, name)
        if not isinstance(q, Quantity) or q.confidence is not Confidence.DATASHEET:
            continue
        if q.source.page is None:
            out[name] = (False, "sem página citada")
            continue
        page = document.page(q.source.page)
        if page is None:
            out[name] = (False, f"página {q.source.page} não existe no PDF")
        elif not page.text.strip():
            out[name] = (False, f"página {q.source.page} sem camada de texto")
        elif has_number(page.text, q.value):
            out[name] = (True, f"{q.value:g} está na página {q.source.page}")
        else:
            out[name] = (False, f"{q.value:g} não está na página {q.source.page}")
    return out


def approve(path: Path, reviewer: str, today: date | None = None, to: Path | None = None) -> Path:
    """Grava a aprovacao no arquivo da peca (e o move para `to`, se dado).

    Edita so as tres linhas de revisao e preserva o resto do arquivo, comentarios
    inclusive. Recusa arquivo que nao e uma peca valida.
    """
    reviewer = reviewer.strip()
    if not reviewer:
        raise ValueError("informe quem revisou")
    path = Path(path)
    load_part(path)  # levanta se o arquivo nao valida
    text = path.read_text(encoding="utf-8")
    text = _REVIEW_LINE.sub("", text)
    match = _CATEGORY_LINE.search(text)
    if match is None:
        raise ValueError(f"{path}: não achei a linha `category:`")
    stamp = (
        f"review_status: {ReviewStatus.APROVADO.value}\n"
        f"reviewed_by: {reviewer!r}\n"
        f"reviewed_on: {(today or date.today()).isoformat()}\n"
    )
    text = text[: match.end()] + stamp + text[match.end() :]
    # Comentarios do rascunho que deixam de valer depois de aprovado.
    text = re.sub(
        r"^# NÃO REVISADO\..*\n#   bancada parts review.*\n", "", text, flags=re.MULTILINE
    )
    path.write_text(text, encoding="utf-8", newline="\n")
    load_part(path)  # o arquivo editado continua valido
    if to is not None:
        to = Path(to)
        to.mkdir(parents=True, exist_ok=True)
        target = to / path.name
        if target.exists():
            raise FileExistsError(f"já existe {target}")
        shutil.move(str(path), str(target))
        sidecar = path.with_name(path.stem + ".ingest.json")
        if sidecar.exists():
            sidecar.unlink()  # o relatorio da ingestao e do rascunho, nao da biblioteca
        return target
    return path


@dataclass(frozen=True)
class Coverage:
    category: str
    total: int
    approved: int


def coverage(parts: dict[str, PartBase]) -> list[Coverage]:
    """Quantas pecas, e quantas aprovadas, por categoria do schema."""
    out = []
    for category in PART_MODELS:
        mine = [p for p in parts.values() if p.category == category]
        approved = sum(p.review_status is ReviewStatus.APROVADO for p in mine)
        out.append(Coverage(category, len(mine), approved))
    return out
