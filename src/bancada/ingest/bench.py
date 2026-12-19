"""Mede o acerto da ingestao contra pecas ja conferidas por uma pessoa.

O gabarito sao as pecas aprovadas da biblioteca: cada grandeza delas com
confianca `datasheet` tem um valor e uma pagina que alguem conferiu. A ingestao
roda de novo sobre o mesmo PDF e compara. Tres taxas, sobre o total de grandezas
do gabarito:

    achou   o campo entrou no rascunho (passou pela conferencia)
    valor   e o valor em SI bate com o do gabarito
    pagina  e a pagina e a mesma

Um campo so conta como acerto completo com valor e pagina certos. O que a
ingestao trouxe a mais do que o gabarito tem nao e julgado: nao ha com o que comparar.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from bancada.core.quantity import Confidence, Quantity
from bancada.core.units import DimensionError, to_si
from bancada.ingest.draft import Draft, build_draft
from bancada.ingest.extract import Extractor
from bancada.ingest.pdf import read_pdf
from bancada.parts.schema import PartBase, ReviewStatus

# Diferenca relativa aceita entre o valor extraido e o do gabarito, os dois em SI.
# Cobre o mesmo numero escrito em outra unidade (rpm e rad/s), nao outro numero.
VALUE_TOLERANCE = 0.005


@dataclass(frozen=True)
class FieldScore:
    field: str
    found: bool
    value_ok: bool
    page_ok: bool
    expected: str
    got: str

    @property
    def hit(self) -> bool:
        return self.found and self.value_ok and self.page_ok


@dataclass
class PartScore:
    part_id: str
    fields: list[FieldScore] = field(default_factory=list)


@dataclass
class BenchResult:
    parts: list[PartScore] = field(default_factory=list)
    # Pecas do gabarito que ficaram de fora, com o motivo.
    skipped: list[tuple[str, str]] = field(default_factory=list)

    @property
    def total(self) -> int:
        return sum(len(p.fields) for p in self.parts)

    def rate(self, what: str) -> float:
        """Fracao das grandezas do gabarito: found, value (achou e valor certo),
        page (achou e pagina certa) ou hit (as tres coisas)."""
        if self.total == 0:
            return float("nan")
        tests = {
            "found": lambda f: f.found,
            "value": lambda f: f.found and f.value_ok,
            "page": lambda f: f.found and f.page_ok,
            "hit": lambda f: f.hit,
        }
        return sum(tests[what](f) for p in self.parts for f in p.fields) / self.total


def gold_fields(part: PartBase) -> dict[str, Quantity]:
    """Grandezas da peca que servem de gabarito: lidas de datasheet, com pagina."""
    out = {}
    for name in type(part).model_fields:
        value = getattr(part, name)
        if (
            isinstance(value, Quantity)
            and value.confidence is Confidence.DATASHEET
            and value.source.page is not None
        ):
            out[name] = value
    return out


def score_part(gold: PartBase, draft: Draft) -> PartScore:
    score = PartScore(gold.id)
    for name, expected in gold_fields(gold).items():
        label = f"{expected.value:g} {expected.unit} (p. {expected.source.page})"
        got = draft.data.get(name)
        if not isinstance(got, dict):
            score.fields.append(FieldScore(name, False, False, False, label, "não extraído"))
            continue
        try:
            got_si = to_si(got["value"], got["unit"])[0]
        except DimensionError:
            got_si = float("nan")
        scale = max(abs(expected.si), 1e-300)
        value_ok = abs(got_si - expected.si) <= VALUE_TOLERANCE * scale
        page = got.get("source", {}).get("page")
        score.fields.append(
            FieldScore(
                name,
                True,
                value_ok,
                page == expected.source.page,
                label,
                f"{got['value']:g} {got['unit']} (p. {page})",
            )
        )
    return score


def run_bench(
    library: dict[str, PartBase],
    pdf_dir: Path,
    extractor: Extractor,
    include_unreviewed: bool = False,
) -> BenchResult:
    """Roda a ingestao sobre `<id da peca>.pdf` de cada peca do gabarito."""
    result = BenchResult()
    for part_id in sorted(library):
        part = library[part_id]
        if part.review_status is not ReviewStatus.APROVADO and not include_unreviewed:
            result.skipped.append((part_id, "peça não aprovada: não serve de gabarito"))
            continue
        if not gold_fields(part):
            result.skipped.append((part_id, "nenhuma grandeza de datasheet com página"))
            continue
        pdf = Path(pdf_dir) / f"{part_id}.pdf"
        if not pdf.exists():
            result.skipped.append((part_id, f"falta o datasheet {pdf.name}"))
            continue
        document = read_pdf(pdf)
        extraction = extractor.extract(document, part.category)
        draft = build_draft(document, extraction, part.category, part.datasheet_url or "", part_id)
        result.parts.append(score_part(part, draft))
    return result
