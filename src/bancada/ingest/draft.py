"""Do que o extrator devolveu para um arquivo de peca, sempre `nao_revisado`.

Cada valor passa pela conferencia (verify.py) e pela checagem de unidade. O que
passa entra no arquivo como `datasheet`, com URL e pagina. O que nao passa fica
de fora e vai para o relatorio com o motivo. Curva lida de grafico entra como
`estimado`. Nada aqui aprova peca: aprovar e de uma pessoa (`bancada parts approve`).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

import yaml
from pydantic import ValidationError

from bancada.core.units import DimensionError, check_dimension
from bancada.ingest.curves import CurveError, digitize
from bancada.ingest.extract import Extraction, extractable
from bancada.ingest.pdf import Document
from bancada.ingest.verify import Check, check_number, check_quote
from bancada.parts.registry import PART_MODELS

# Algarismos significativos guardados nos pontos de uma curva digitalizada. Mais
# que isso e ruido: a incerteza da calibracao e bem maior.
CURVE_DIGITS = 5


@dataclass(frozen=True)
class FieldReport:
    field: str
    # aceito | aceito_fraco | rejeitado | pendente (curva que precisa de escolha) |
    # ausente (campo obrigatorio que o extrator nao trouxe)
    status: str
    value: str = ""
    unit: str = ""
    page: int | None = None
    quote: str = ""
    reason: str = ""


@dataclass
class Draft:
    part_id: str
    category: str
    data: dict
    fields: list[FieldReport] = field(default_factory=list)
    # Erros de validacao do arquivo montado. Vazio: o arquivo e uma peca valida.
    errors: list[str] = field(default_factory=list)
    source_file: str = ""
    sha256: str = ""
    served_by: str = ""
    usage: dict = field(default_factory=dict)

    @property
    def valid(self) -> bool:
        return not self.errors

    def count(self, status: str) -> int:
        return sum(f.status == status for f in self.fields)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _attribute(spec, raw: str):
    """Converte o texto de um atributo para o tipo do campo. Levanta ValueError."""
    raw = raw.strip()
    if spec.kind == "integer":
        return int(raw)
    if spec.kind == "choice":
        match = next((c for c in spec.choices if c.lower() == raw.lower()), None)
        if match is None:
            raise ValueError(f"'{raw}' não é um de: {', '.join(spec.choices)}")
        return int(match) if match.isdigit() else match
    if spec.kind == "list":
        return [item.strip() for item in re.split(r"[;,]", raw) if item.strip()]
    return raw


def _curve(document: Document, hint, spec, url: str) -> tuple[dict | None, FieldReport]:
    def pending(reason: str) -> tuple[None, FieldReport]:
        return None, FieldReport(hint.field, "pendente", page=hint.page, reason=reason)

    page = document.page(hint.page)
    if page is None:
        return pending(f"página {hint.page} não existe no PDF")
    try:
        check_dimension(hint.x_unit, spec.curve_dimensions[0])
        check_dimension(hint.y_unit, spec.curve_dimensions[1])
    except DimensionError as exc:
        return pending(
            f"eixos do gráfico não têm a dimensão que o campo exige ({exc}); "
            "a curva precisa ser convertida à mão"
        )
    try:
        plot = digitize(page)
    except CurveError as exc:
        return pending(str(exc))
    if len(plot.curves) != 1:
        return pending(
            f"o gráfico da página {hint.page} tem {len(plot.curves)} curvas; escolha com "
            "`bancada ingest curve`"
        )
    curve = plot.curves[0]
    points = [
        [float(f"{x:.{CURVE_DIGITS}g}"), float(f"{y:.{CURVE_DIGITS}g}")] for x, y in curve.points
    ]
    note = (
        f"digitalizada do gráfico vetorial da página {hint.page}; incerteza de escala "
        f"x ±{plot.x_axis.uncertainty:.2g}, y ±{plot.y_axis.uncertainty:.2g} (unidades do eixo)"
    )
    data = {
        "x_unit": hint.x_unit,
        "y_unit": hint.y_unit,
        "points": points,
        "source": {"url": url, "page": hint.page, "note": note},
        "confidence": "estimado",
    }
    report = FieldReport(
        hint.field, "aceito", value=f"{len(points)} pontos", page=hint.page, reason=note
    )
    return data, report


def build_draft(
    document: Document,
    extraction: Extraction,
    category: str,
    url: str,
    part_id: str | None = None,
) -> Draft:
    specs = {s.name: s for s in extractable(category)}
    accepted: dict[str, object] = {}
    reports: list[FieldReport] = []

    def reject(item, reason: str, unit: str = "") -> None:
        reports.append(
            FieldReport(
                item.field, "rejeitado", str(item.value), unit, item.page, item.quote, reason
            )
        )

    for q in extraction.quantities:
        spec = specs.get(q.field)
        if spec is None or spec.kind != "quantity":
            reject(q, "campo não é uma grandeza desta categoria", q.unit)
            continue
        if q.field in accepted:
            reject(q, "valor repetido para o mesmo campo; ficou o primeiro aceito", q.unit)
            continue
        try:
            check_dimension(q.unit, spec.dimension)
        except DimensionError as exc:
            reject(q, str(exc), q.unit)
            continue
        result = check_number(document, q.value, q.page, q.quote)
        if not result.ok:
            reject(q, result.reason, q.unit)
            continue
        source = {"url": url, "page": q.page}
        if q.condition.strip():
            source["note"] = q.condition.strip()
        accepted[q.field] = {
            "value": q.value,
            "unit": q.unit,
            "source": source,
            "confidence": "datasheet",
        }
        status = "aceito" if result.check is Check.CONFERIDO else "aceito_fraco"
        reports.append(
            FieldReport(q.field, status, f"{q.value:g}", q.unit, q.page, q.quote, result.reason)
        )

    for a in extraction.attributes:
        spec = specs.get(a.field)
        if spec is None or spec.kind not in ("integer", "text", "list", "choice"):
            reject(a, "campo não é um atributo desta categoria")
            continue
        if a.field in accepted:
            reject(a, "valor repetido para o mesmo campo; ficou o primeiro aceito")
            continue
        try:
            value = _attribute(spec, a.value)
        except ValueError as exc:
            reject(a, str(exc))
            continue
        # Inteiro e numero: precisa estar na pagina, como as grandezas. Texto e
        # classificacao e leitura do extrator ("step-down" vira buck): a citacao e
        # conferida, mas a falta dela so rebaixa para "fraco", e a revisao decide.
        if spec.kind == "integer":
            result = check_number(document, value, a.page, a.quote)
            if not result.ok:
                reject(a, result.reason)
                continue
            weak = result.check is not Check.CONFERIDO
            reason = result.reason
        else:
            result = check_quote(document, a.page, a.quote)
            weak = result.check is not Check.CONFERIDO
            reason = result.reason if result.ok else f"não conferido: {result.reason}"
        accepted[a.field] = value
        reports.append(
            FieldReport(
                a.field, "aceito_fraco" if weak else "aceito", a.value, "", a.page, a.quote, reason
            )
        )

    for hint in extraction.curves:
        spec = specs.get(hint.field)
        if spec is None or spec.kind != "curve":
            reports.append(FieldReport(hint.field, "rejeitado", reason="campo não é uma curva"))
            continue
        data, report = _curve(document, hint, spec, url)
        reports.append(report)
        if data is not None:
            accepted[hint.field] = data

    for name, spec in specs.items():
        if spec.required and name not in accepted and not any(r.field == name for r in reports):
            reports.append(
                FieldReport(name, "ausente", reason="campo obrigatório que o extrator não trouxe")
            )

    manufacturer = extraction.manufacturer.strip()
    model = extraction.model.strip()
    data: dict = {
        "id": part_id or slug(f"{manufacturer}-{model}") or "peca-sem-nome",
        "category": category,
        "manufacturer": manufacturer,
        "model": model,
    }
    if extraction.description.strip():
        data["description"] = extraction.description.strip()
    data["review_status"] = "nao_revisado"
    data["datasheet_url"] = url
    data.update({name: accepted[name] for name in specs if name in accepted})

    draft = Draft(
        part_id=data["id"],
        category=category,
        data=data,
        fields=reports,
        source_file=document.path.name,
        sha256=document.sha256,
        served_by=extraction.served_by,
        usage=extraction.usage,
    )
    try:
        PART_MODELS[category].model_validate(data)
    except ValidationError as exc:
        draft.errors = [
            f"{'.'.join(str(p) for p in e['loc']) or 'peça'}: {e['msg']}" for e in exc.errors()
        ]
    return draft


def render_yaml(draft: Draft, today: date | None = None) -> str:
    today = today or date.today()
    head = [
        f"# Gerado pela ingestão em {today.isoformat()} a partir de {draft.source_file}",
        f"# (sha256 {draft.sha256[:16]}), extrator: {draft.served_by or 'não informado'}.",
        "# NÃO REVISADO. Confira cada valor contra a página citada antes de aprovar:",
        "#   bancada parts review <este arquivo> --pdf <datasheet>",
    ]
    if not draft.valid:
        head.append("# INCOMPLETO: este arquivo ainda não é uma peça válida. Falta:")
        head += [f"#   {error}" for error in draft.errors]
    rejected = [f for f in draft.fields if f.status in ("rejeitado", "pendente")]
    if rejected:
        head.append("# Ficaram de fora (detalhes no relatório .ingest.json ao lado):")
        head += [f"#   {f.field}: {f.reason}" for f in rejected]
    body = yaml.safe_dump(draft.data, sort_keys=False, allow_unicode=True, width=100)
    return "\n".join(head) + "\n" + body


def write_draft(draft: Draft, out_dir: Path) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    part_path = out_dir / f"{draft.part_id}.yaml"
    report_path = out_dir / f"{draft.part_id}.ingest.json"
    part_path.write_text(render_yaml(draft), encoding="utf-8", newline="\n")
    report = {
        "part_id": draft.part_id,
        "category": draft.category,
        "valid": draft.valid,
        "errors": draft.errors,
        "source_file": draft.source_file,
        "sha256": draft.sha256,
        "served_by": draft.served_by,
        "usage": draft.usage,
        "fields": [asdict(f) for f in draft.fields],
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return part_path, report_path
