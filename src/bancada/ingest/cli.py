"""Comandos da biblioteca em escala: gabarito, revisao, aprovacao e ingestao."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml
from pydantic import ValidationError

from bancada.ingest import IngestError
from bancada.parts import PART_MODELS, load_library, load_part
from bancada.parts.review import approve, check_against_pdf, coverage, review_rows
from bancada.parts.spec import template


def _category(name: str) -> str:
    if name not in PART_MODELS:
        raise argparse.ArgumentTypeError(
            f"categoria desconhecida: {name}. Categorias: {', '.join(PART_MODELS)}"
        )
    return name


def cmd_parts_template(args: argparse.Namespace) -> int:
    sys.stdout.write(template(PART_MODELS[args.category], args.category))
    return 0


def cmd_parts_coverage(args: argparse.Namespace) -> int:
    report = load_library(Path(args.dir))
    rows = coverage(report.parts)
    for row in rows:
        mark = "ok" if row.approved else "FALTA"
        print(f"{row.category:<24}{row.total:>4} pecas{row.approved:>4} aprovadas  {mark}")
    missing = [r.category for r in rows if not r.approved]
    print(f"{len(rows) - len(missing)} de {len(rows)} categorias com ao menos uma peca aprovada")
    for path, _ in report.errors:
        print(f"arquivo com erro, fora da conta: {path}", file=sys.stderr)
    return 1 if (args.strict and missing) else 0


def _load_or_report(path: Path):
    try:
        return load_part(path)
    except ValidationError as exc:
        print(f"{path} nao e uma peca valida:\n{exc}", file=sys.stderr)
    except (OSError, yaml.YAMLError, ValueError, TypeError) as exc:
        print(f"nao consegui ler {path}: {exc}", file=sys.stderr)
    return None


def cmd_parts_review(args: argparse.Namespace) -> int:
    path = Path(args.file)
    part = _load_or_report(path)
    if part is None:
        return 1
    checks = {}
    if args.pdf:
        from bancada.ingest.pdf import read_pdf

        try:
            checks = check_against_pdf(part, read_pdf(Path(args.pdf)))
        except IngestError as exc:
            print(str(exc), file=sys.stderr)
            return 2
    sidecar = path.with_name(path.stem + ".ingest.json")
    quotes = {}
    if sidecar.exists():
        report = json.loads(sidecar.read_text(encoding="utf-8"))
        quotes = {f["field"]: f for f in report["fields"]}

    print(f"{part.id}  ({part.category})  {part.manufacturer} {part.model}")
    print(f"estado: {part.review_status.value}   datasheet: {part.datasheet_url or 'sem URL'}")
    failed = 0
    for row in review_rows(part):
        page = f"p. {row.page}" if row.page else "sem pagina"
        print(f"\n{row.field}: {row.shown}   [= {row.si}]   {row.confidence}, {page}")
        if row.note:
            print(f"    nota: {row.note}")
        quote = quotes.get(row.field)
        if quote and quote.get("quote"):
            print(f'    citacao: "{quote["quote"]}"')
            if quote.get("reason"):
                print(f"    conferencia da ingestao: {quote['status']}, {quote['reason']}")
        if row.field in checks:
            ok, message = checks[row.field]
            failed += not ok
            print(f"    no PDF: {'ok' if ok else 'NAO CONFERE'}, {message}")
    left_out = [f for f in quotes.values() if f["status"] in ("rejeitado", "pendente", "ausente")]
    if left_out:
        print("\nficaram de fora na ingestao:")
        for f in left_out:
            print(f"    {f['field']} ({f['status']}): {f['reason']}")
    if args.pdf:
        print(
            f"\n{len(checks) - failed} de {len(checks)} numeros de datasheet estao na pagina "
            "citada. Isso nao prova que cada numero e do campo certo: confira a linha e a condicao."
        )
    return 1 if failed else 0


def cmd_parts_approve(args: argparse.Namespace) -> int:
    path = Path(args.file)
    part = _load_or_report(path)
    if part is None:
        return 1
    if args.pdf:
        from bancada.ingest.pdf import read_pdf

        try:
            checks = check_against_pdf(part, read_pdf(Path(args.pdf)))
        except IngestError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        bad = {name: message for name, (ok, message) in checks.items() if not ok}
        if bad:
            for name, message in bad.items():
                print(f"NAO CONFERE {name}: {message}", file=sys.stderr)
            print("nada foi aprovado; corrija o arquivo ou a pagina citada", file=sys.stderr)
            return 1
    try:
        final = approve(path, args.reviewer, to=Path(args.to) if args.to else None)
    except (ValueError, FileExistsError, ValidationError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"{part.id} aprovada por {args.reviewer}: {final}")
    return 0


def cmd_ingest_datasheet(args: argparse.Namespace) -> int:
    from bancada.ingest.draft import build_draft, write_draft
    from bancada.ingest.extract import ClaudeExtractor, RecordedExtractor
    from bancada.ingest.pdf import read_pdf

    try:
        document = read_pdf(Path(args.pdf))
        if not document.has_text:
            print(
                "este PDF nao tem camada de texto (e uma imagem escaneada). A ingestao confere "
                "cada numero no texto da pagina, e aqui nao ha texto: nada seria aceito. "
                "OCR nao esta implementado.",
                file=sys.stderr,
            )
            return 2
        extractor = RecordedExtractor(Path(args.recorded)) if args.recorded else ClaudeExtractor()
        if not args.recorded:
            print(
                f"enviando {document.path.name} ({len(document.pages)} paginas) para a API do "
                f"Claude, modelo {extractor.model}"
            )
        extraction = extractor.extract(document, args.category)
    except IngestError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    draft = build_draft(document, extraction, args.category, args.url, args.id)
    part_path, report_path = write_draft(draft, Path(args.out))
    print(
        f"{draft.part_id}: {draft.count('aceito')} valores conferidos, "
        f"{draft.count('aceito_fraco')} conferidos com citacao fraca, "
        f"{draft.count('rejeitado')} rejeitados, {draft.count('pendente')} pendentes, "
        f"{draft.count('ausente')} obrigatorios ausentes"
    )
    for f in draft.fields:
        if f.status not in ("aceito", "aceito_fraco"):
            print(f"  {f.status}: {f.field}: {f.reason}")
    if draft.usage:
        print(
            f"  respondido por {draft.served_by}; {draft.usage.get('input_tokens')} tokens de "
            f"entrada, {draft.usage.get('output_tokens')} de saida"
        )
    state = "peca valida" if draft.valid else "INCOMPLETO, ainda nao e uma peca valida"
    print(f"rascunho nao revisado ({state}): {part_path}")
    print(f"relatorio: {report_path}")
    print(f"proximo passo: bancada parts review {part_path} --pdf {args.pdf}")
    return 0 if draft.valid else 1


def cmd_ingest_curve(args: argparse.Namespace) -> int:
    from bancada.ingest.curves import digitize
    from bancada.ingest.pdf import read_pdf

    try:
        document = read_pdf(Path(args.pdf))
        page = document.page(args.page)
        if page is None:
            print(f"o PDF tem {len(document.pages)} paginas; nao existe a {args.page}")
            return 2
        plot = digitize(page, args.plot)
    except IngestError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    for name, axis in (("x", plot.x_axis), ("y", plot.y_axis)):
        kind = "logaritmico" if axis.log else "linear"
        print(
            f"# eixo {name}: {kind}, {axis.labels} numeros ({axis.snapped} com marca desenhada), "
            f"incerteza +-{axis.uncertainty:.3g}",
            file=sys.stderr,
        )
    for reason in plot.skipped:
        print(f"# tracado ignorado: {reason}", file=sys.stderr)
    if args.pick is None:
        for i, curve in enumerate(plot.curves):
            (x0, y0), (x1, y1) = curve.points[0], curve.points[-1]
            print(
                f"curva {i}: {len(curve.points)} pontos, cor {curve.color}, "
                f"de ({x0:.4g}, {y0:.4g}) a ({x1:.4g}, {y1:.4g})"
            )
        print("escolha uma com --pick N --x-unit U --y-unit U --url URL para gerar o YAML")
        return 0 if plot.curves else 1
    if not 0 <= args.pick < len(plot.curves):
        print(f"o grafico tem {len(plot.curves)} curvas; nao existe a {args.pick}", file=sys.stderr)
        return 2
    if not (args.x_unit and args.y_unit and args.url):
        print("--pick precisa de --x-unit, --y-unit e --url", file=sys.stderr)
        return 2
    curve = plot.curves[args.pick]
    data = {
        "x_unit": args.x_unit,
        "y_unit": args.y_unit,
        "points": [[float(f"{x:.5g}"), float(f"{y:.5g}")] for x, y in curve.points],
        "source": {
            "url": args.url,
            "page": args.page,
            "note": (
                f"digitalizada do gráfico vetorial da página {args.page}; incerteza de escala "
                f"x ±{plot.x_axis.uncertainty:.2g}, y ±{plot.y_axis.uncertainty:.2g} "
                "(unidades do eixo)"
            ),
        },
        "confidence": "estimado",
    }
    sys.stdout.write(yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100))
    return 0


def cmd_ingest_bench(args: argparse.Namespace) -> int:
    from bancada.ingest.bench import run_bench
    from bancada.ingest.extract import ClaudeExtractor

    library = load_library(Path(args.parts))
    try:
        result = run_bench(
            library.parts, Path(args.pdfs), ClaudeExtractor(), args.include_unreviewed
        )
    except IngestError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    for part_id, reason in result.skipped:
        print(f"fora do gabarito: {part_id}: {reason}")
    for part in result.parts:
        for f in part.fields:
            if not f.hit:
                print(f"ERRO {part.part_id}.{f.field}: esperado {f.expected}, veio {f.got}")
    if result.total == 0:
        print(
            "gabarito vazio: nao ha peca aprovada com datasheet na pasta. Nenhum acerto foi medido."
        )
        return 1
    kind = "pecas aprovadas" if not args.include_unreviewed else "pecas (inclui NAO REVISADAS)"
    print(
        f"{len(result.parts)} {kind}, {result.total} grandezas: achou {result.rate('found'):.1%}, "
        f"valor certo {result.rate('value'):.1%}, pagina certa {result.rate('page'):.1%}, "
        f"valor e pagina {result.rate('hit'):.1%}"
    )
    if args.report:
        payload = {
            "parts": len(result.parts),
            "quantities": result.total,
            "includes_unreviewed": bool(args.include_unreviewed),
            **{k: result.rate(k) for k in ("found", "value", "page", "hit")},
        }
        Path(args.report).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


def add_parsers(sub, parts_sub) -> None:
    tpl = parts_sub.add_parser("template", help="arquivo em branco de uma categoria")
    tpl.add_argument("category", type=_category)
    tpl.set_defaults(func=cmd_parts_template)

    cov = parts_sub.add_parser("coverage", help="pecas e aprovadas por categoria")
    cov.add_argument("dir", nargs="?", default="parts")
    cov.add_argument("--strict", action="store_true", help="falha se faltar categoria aprovada")
    cov.set_defaults(func=cmd_parts_coverage)

    review = parts_sub.add_parser("review", help="mostra o que conferir numa peca")
    review.add_argument("file")
    review.add_argument("--pdf", help="datasheet: confere se cada numero esta na pagina citada")
    review.set_defaults(func=cmd_parts_review)

    appr = parts_sub.add_parser("approve", help="registra a aprovacao de quem revisou")
    appr.add_argument("file")
    appr.add_argument("--reviewer", required=True, help="nome de quem conferiu")
    appr.add_argument("--pdf", help="datasheet: recusa se algum numero nao estiver na pagina")
    appr.add_argument("--to", help="pasta da biblioteca para onde mover a peca aprovada")
    appr.set_defaults(func=cmd_parts_approve)

    ingest = sub.add_parser("ingest", help="ingestao de datasheets")
    ingest_sub = ingest.add_subparsers(dest="ingest_command", required=True)

    ds = ingest_sub.add_parser("datasheet", help="PDF para rascunho de peca nao revisado")
    ds.add_argument("pdf")
    ds.add_argument("--category", required=True, type=_category)
    ds.add_argument("--url", required=True, help="URL publica do datasheet (vai em cada valor)")
    ds.add_argument("--out", default="rascunhos", help="pasta dos rascunhos (fora de parts/)")
    ds.add_argument("--id", help="id da peca; padrao: fabricante e modelo")
    ds.add_argument("--recorded", help="extracao gravada em JSON, em vez de chamar a API")
    ds.set_defaults(func=cmd_ingest_datasheet)

    curve = ingest_sub.add_parser("curve", help="digitaliza uma curva vetorial de um grafico")
    curve.add_argument("pdf")
    curve.add_argument("--page", required=True, type=int)
    curve.add_argument(
        "--plot", type=int, default=0, help="qual grafico da pagina (0 e o primeiro)"
    )
    curve.add_argument("--pick", type=int, help="qual curva do grafico vira YAML")
    curve.add_argument("--x-unit")
    curve.add_argument("--y-unit")
    curve.add_argument("--url")
    curve.set_defaults(func=cmd_ingest_curve)

    bench = ingest_sub.add_parser("bench", help="mede o acerto contra pecas aprovadas")
    bench.add_argument("--parts", default="parts")
    bench.add_argument("--pdfs", required=True, help="pasta com <id da peca>.pdf")
    bench.add_argument("--include-unreviewed", action="store_true")
    bench.add_argument("--report", help="grava as taxas em JSON")
    bench.set_defaults(func=cmd_ingest_bench)
