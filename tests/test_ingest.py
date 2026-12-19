"""Fase 4: ingestao de datasheets.

O datasheet dos testes e ficticio e gerado na hora (tests/datasheet.py), com
valores conhecidos: e o gabarito contra o qual a ingestao e cobrada. O extrator
dos testes e uma resposta gravada; a API do Claude nao e chamada aqui.
"""

from __future__ import annotations

import inspect
import json
import math
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from bancada.cli import main
from bancada.ingest import IngestError
from bancada.ingest.bench import run_bench, score_part
from bancada.ingest.curves import CurveError, digitize, find_frames
from bancada.ingest.draft import build_draft, render_yaml, write_draft
from bancada.ingest.extract import (
    DEFAULT_MODEL,
    ClaudeExtractor,
    RecordedExtractor,
    build_prompt,
    extractable,
    output_schema,
    parse_extraction,
)
from bancada.ingest.pdf import read_pdf
from bancada.ingest.verify import Check, check_number, check_quote, has_number, numbers_in
from bancada.parts import PART_MODELS, ReviewStatus, load_library, load_part
from bancada.parts.review import approve, check_against_pdf, review_rows
from bancada.parts.schema import Curve
from tests import datasheet

URL = datasheet.URL


def _row(field, value, unit, quote):
    return {
        "field": field,
        "value": value,
        "unit": unit,
        "page": 1,
        "quote": quote,
        "condition": "at 12 V, 25 degC",
    }


# O que um extrator perfeito devolveria para o datasheet ficticio: numero e
# unidade como impressos, pagina e a linha da tabela.
GOOD = {
    "manufacturer": "Acme Robotics",
    "model": "MT-37",
    "description": "Motor ficticio dos testes",
    "quantities": [
        _row("nominal_voltage", 12, "V", "Rated voltage 12 V"),
        _row("no_load_speed", 200, "rpm", "No-load speed 200 rpm"),
        _row("no_load_current", 0.15, "A", "No-load current 0.15 A"),
        _row("stall_torque", 21, "kgf*cm", "Stall torque 21 kgf·cm"),
        _row("stall_current", 5.5, "A", "Stall current 5.5 A"),
        _row("gear_ratio", 50, "dimensionless", "Gear ratio 50:1"),
        _row("encoder_counts_per_rev", 64, "dimensionless", "Encoder resolution 64 CPR"),
        _row("mass", 210, "g", "Weight 210 g"),
    ],
    "attributes": [],
    "curves": [],
}


def extraction(**changes):
    """GOOD com campos trocados: extraction(stall_current={"page": 2})."""
    data = json.loads(json.dumps(GOOD))
    extra = changes.pop("extra", [])
    drop = changes.pop("drop", [])
    data["quantities"] = [
        {**q, **changes.get(q["field"], {})} for q in data["quantities"] if q["field"] not in drop
    ]
    data["quantities"] += extra
    return parse_extraction(data, served_by="teste")


@pytest.fixture(scope="module")
def pdf(tmp_path_factory) -> Path:
    return datasheet.make_datasheet(tmp_path_factory.mktemp("ds") / "mt-ficticio.pdf")


@pytest.fixture(scope="module")
def document(pdf):
    return read_pdf(pdf)


def variant(tmp_path, **options):
    return read_pdf(datasheet.make_datasheet(tmp_path / "variante.pdf", **options))


# --- leitura do PDF ---


def test_pdf_text_words_and_paths_by_page(document):
    assert len(document.pages) == 2 and document.has_text
    first, second = document.pages
    assert first.number == 1 and "Stall current 5.5 A" in first.text
    assert "Stall current" not in second.text
    assert any(w.text == "5.5" for w in first.words)
    assert max(len(p.points) for p in second.paths) > 100  # a curva
    assert document.page(3) is None and document.page(0) is None
    assert len(document.sha256) == 64


def test_pdf_over_the_api_limits_is_refused_not_truncated(pdf, monkeypatch):
    monkeypatch.setattr("bancada.ingest.pdf.MAX_PAGES", 1)
    with pytest.raises(IngestError):
        read_pdf(pdf)
    monkeypatch.setattr("bancada.ingest.pdf.MAX_PAGES", 600)
    monkeypatch.setattr("bancada.ingest.pdf.MAX_BYTES", 100)
    with pytest.raises(IngestError):
        read_pdf(pdf)


# --- conferencia ---


def test_numbers_in_text():
    assert 5.5 in numbers_in("5.5 A")
    assert 0.15 in numbers_in("0,15 A")  # virgula decimal
    assert 1000.0 in numbers_in("1,000 rpm")  # virgula de milhar
    assert {50.0, 1.0} <= set(numbers_in("ratio 50:1"))
    assert has_number("−40 °C", -40) and has_number("3.30 V", 3.3)
    assert not has_number("5.5 A", 5.4) and not has_number("15 A", 5)


def test_check_number_accepts_only_what_is_on_the_cited_page(document):
    assert check_number(document, 5.5, 1, "Stall current 5.5 A").check is Check.CONFERIDO
    # Mesmo numero, pagina errada.
    wrong_page = check_number(document, 5.5, 2, "Stall current 5.5 A")
    assert wrong_page.check is Check.REJEITADO and "página 2" in wrong_page.reason
    # Numero que nao esta no datasheet.
    assert check_number(document, 5.4, 1, "Stall current 5.4 A").check is Check.REJEITADO
    # Pagina que nao existe.
    assert check_number(document, 5.5, 9, "Stall current 5.5 A").check is Check.REJEITADO
    # Citacao verdadeira, mas que nao contem o numero informado.
    assert check_number(document, 5.5, 1, "Rated voltage 12 V").check is Check.REJEITADO


def test_paraphrased_quote_is_weak_and_invented_quote_is_rejected(document):
    weak = check_number(document, 21, 1, "Stall torque: 21 kgf-cm")
    assert weak.check is Check.CONFERIDO_FRACO and weak.ok
    invented = check_number(document, 21, 1, "Maximum efficiency point is 21 percent")
    assert invented.check is Check.REJEITADO and not invented.ok


def test_check_quote(document):
    assert check_quote(document, 1, "Stall current 5.5 A").check is Check.CONFERIDO
    assert check_quote(document, 1, "brushless outrunner propeller").check is Check.REJEITADO


def test_scanned_pdf_has_no_text_and_nothing_is_accepted(tmp_path):
    scanned = variant(tmp_path, text=False)
    assert not scanned.has_text
    assert check_number(scanned, 5.5, 1, "Stall current 5.5 A").check is Check.REJEITADO


# --- curvas ---


def curve_error(points, fn) -> float:
    """Maior diferenca entre a curva digitalizada (interpolada) e a funcao."""
    xs, ys = zip(*points, strict=True)
    grid = np.linspace(xs[0], xs[-1], 400)
    return float(np.max(np.abs(np.interp(grid, xs, ys) - [fn(x) for x in grid])))


SPAN = datasheet.Y_RANGE[1] - datasheet.Y_RANGE[0]


def test_digitized_curve_matches_the_function_it_was_drawn_from(document):
    plot = digitize(document.page(2))
    assert len(plot.curves) == 1
    curve = plot.curves[0]
    assert len(curve.points) < curve.raw_points  # simplificada
    assert curve.points[0][0] == pytest.approx(0.0, abs=1e-6)
    assert curve.points[-1][0] == pytest.approx(1.0, abs=1e-6)
    # Nos pontos guardados o erro e so de arredondamento; entre eles, o da simplificacao.
    assert max(abs(y - datasheet.discharge_voltage(x)) for x, y in curve.points) < 1e-4 * SPAN
    assert curve_error(curve.points, datasheet.discharge_voltage) < 0.002 * SPAN
    # Eixos lineares, todos os numeros presos a uma linha de grade.
    for axis in (plot.x_axis, plot.y_axis):
        assert not axis.log and axis.labels >= 5 and axis.snapped == axis.labels


def test_two_curves_in_one_plot_are_both_found(tmp_path):
    plot = digitize(variant(tmp_path, curves=2).page(2))
    assert len(plot.curves) == 2
    assert plot.curves[0].color != plot.curves[1].color
    errors = sorted(
        min(
            curve_error(c.points, fn)
            for fn in (datasheet.discharge_voltage, datasheet.second_curve)
        )
        for c in plot.curves
    )
    assert errors[-1] < 0.002 * SPAN
    # Cada curva casa com uma funcao diferente.
    first = [curve_error(c.points, datasheet.discharge_voltage) for c in plot.curves]
    assert min(first) < 0.002 * SPAN < max(first)


def test_bezier_curve_is_sampled_not_reduced_to_its_end_points(tmp_path):
    plot = digitize(variant(tmp_path, bezier=True).page(2))
    assert len(plot.curves) == 1
    curve = plot.curves[0]
    assert len(curve.points) > 4
    assert max(abs(y - datasheet.cubic(x)) for x, y in curve.points) < 1e-3 * SPAN
    assert curve_error(curve.points, datasheet.cubic) < 0.005 * SPAN


def test_logarithmic_axis_is_detected(tmp_path):
    plot = digitize(variant(tmp_path, log_x=True).page(2))
    assert plot.x_axis.log and not plot.y_axis.log
    xs = [x for x, _ in plot.curves[0].points]
    assert xs[-1] / xs[0] > 100  # varias decadas


def test_without_tick_marks_the_uncertainty_grows_and_covers_the_error(tmp_path):
    marked = digitize(variant(tmp_path, grid=True).page(2))
    bare = digitize(variant(tmp_path, grid=False).page(2))
    assert bare.y_axis.snapped < bare.y_axis.labels
    assert bare.y_axis.uncertainty > marked.y_axis.uncertainty
    error = max(abs(y - datasheet.discharge_voltage(x)) for x, y in bare.curves[0].points)
    assert error <= bare.y_axis.uncertainty


def test_a_trace_that_is_not_a_function_of_x_is_not_taken_as_a_curve(tmp_path):
    plot = digitize(variant(tmp_path, loop=True).page(2))
    assert len(plot.curves) == 1 and len(plot.skipped) >= 1


def test_pages_without_a_vector_plot_fail_clearly(document):
    assert find_frames(document.page(1)) == []
    with pytest.raises(CurveError):
        digitize(document.page(1))
    with pytest.raises(CurveError, match="índice 3"):
        digitize(document.page(2), plot_index=3)


def test_axis_without_numbers_cannot_be_calibrated(document):
    page = document.page(2)
    numberless = type(page)(
        page.number, page.width, page.height, page.text, (), page.paths, page.images
    )
    with pytest.raises(CurveError, match="eixo"):
        digitize(numberless)


# --- extrator ---


@pytest.mark.parametrize("category", sorted(PART_MODELS))
def test_prompt_and_schema_come_from_the_part_schema(category):
    prompt = build_prompt(category)
    specs = extractable(category)
    assert all(f"- {s.name} (" in prompt for s in specs)
    assert all(s.kind != "quantity_map" for s in specs)
    schema = output_schema(category)
    quantity_names = schema["properties"]["quantities"]["items"]["properties"]["field"]["enum"]
    assert set(quantity_names) >= {s.name for s in specs if s.kind == "quantity"}
    json.dumps(schema)

    def closed(node):
        if node.get("type") == "object":
            assert node["additionalProperties"] is False
            assert set(node["required"]) == set(node["properties"])
            for child in node["properties"].values():
                closed(child)
        elif node.get("type") == "array":
            closed(node["items"])

    closed(schema)


def test_request_matches_the_installed_sdk(document, monkeypatch):
    anthropic = pytest.importorskip("anthropic")
    client = anthropic.Anthropic(api_key="chave-de-teste-nao-usada")
    monkeypatch.delenv("BANCADA_INGEST_MODEL", raising=False)
    monkeypatch.delenv("BANCADA_INGEST_FALLBACK", raising=False)

    request = ClaudeExtractor().request(document, "dc_gearmotor")
    assert request["model"] == DEFAULT_MODEL == "claude-opus-5-5"
    assert request["fallbacks"] == "default" and len(request["betas"]) == 1
    inspect.signature(client.beta.messages.stream).bind(**request)
    block = request["messages"][0]["content"][0]
    assert block["type"] == "document" and block["source"]["media_type"] == "application/pdf"
    assert "\n" not in block["source"]["data"]

    monkeypatch.setenv("BANCADA_INGEST_MODEL", "claude-sonnet-5-5")
    monkeypatch.setenv("BANCADA_INGEST_FALLBACK", "off")
    plain = ClaudeExtractor().request(document, "dc_gearmotor")
    assert plain["model"] == "claude-sonnet-5-5"
    assert "betas" not in plain and "fallbacks" not in plain
    inspect.signature(client.messages.stream).bind(**plain)


class FakeStream:
    def __init__(self, message):
        self.message = message

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self.message


def fake_client(monkeypatch, *, stop_reason="end_turn", text=None, error=None):
    """Troca o cliente do SDK por um que devolve uma resposta pronta, sem rede."""
    anthropic = pytest.importorskip("anthropic")
    content = []
    if text:
        content = [
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ]
    message = SimpleNamespace(
        stop_reason=stop_reason,
        content=content,
        usage=SimpleNamespace(input_tokens=1234, output_tokens=56),
        model="modelo-falso",
    )

    class Messages:
        def stream(self, **request):
            if error:
                raise error
            return FakeStream(message)

    client = SimpleNamespace(messages=Messages(), beta=SimpleNamespace(messages=Messages()))
    monkeypatch.setattr(anthropic, "Anthropic", lambda: client)


def test_claude_extractor_parses_the_answer_and_records_who_answered(document, monkeypatch):
    fake_client(monkeypatch, text=json.dumps(GOOD))
    got = ClaudeExtractor().extract(document, "dc_gearmotor")
    assert got.served_by == "modelo-falso" and got.usage["input_tokens"] == 1234
    assert got.model == "MT-37" and len(got.quantities) == 8
    assert got.quantities[1].value == 200 and got.quantities[1].unit == "rpm"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"stop_reason": "refusal"}, "recusou"),
        ({"stop_reason": "max_tokens", "text": '{"manufacturer": "A'}, "cortada"),
        ({"text": "isto nao e json"}, "JSON"),
        ({}, "sem texto"),
        ({"error": TypeError("Could not resolve authentication method")}, "credencial"),
    ],
)
def test_claude_extractor_failures_become_clear_errors(document, monkeypatch, kwargs, message):
    fake_client(monkeypatch, **kwargs)
    with pytest.raises(IngestError, match=message):
        ClaudeExtractor().extract(document, "dc_gearmotor")


def test_a_bug_is_not_reported_as_missing_credentials(document, monkeypatch):
    fake_client(monkeypatch, error=TypeError("unexpected keyword argument"))
    with pytest.raises(TypeError, match="unexpected keyword"):
        ClaudeExtractor().extract(document, "dc_gearmotor")


# --- rascunho ---


def test_draft_from_a_correct_extraction_is_a_valid_unreviewed_part(document, tmp_path):
    draft = build_draft(document, extraction(), "dc_gearmotor", URL)
    assert draft.valid and draft.part_id == "acme-robotics-mt-37"
    assert draft.count("aceito") == 8 and draft.count("rejeitado") == 0
    part_path, report_path = write_draft(draft, tmp_path)
    part = load_part(part_path)
    assert part.review_status is ReviewStatus.NAO_REVISADO
    assert part.reviewed_by is None
    # O numero fica como impresso; a conversao e do pint.
    assert part.no_load_speed.value == 200 and part.no_load_speed.unit == "rpm"
    assert part.no_load_speed.si == pytest.approx(200 * 2 * math.pi / 60)
    assert part.stall_torque.si == pytest.approx(21 * 9.80665 * 0.01)  # kgf*cm para N*m
    assert part.gear_ratio.si == 50 and part.mass.si == pytest.approx(0.210)
    for name in ("nominal_voltage", "stall_current", "mass"):
        q = getattr(part, name)
        assert q.confidence.value == "datasheet"
        assert q.source.url == URL and q.source.page == 1
        assert q.source.note == "at 12 V, 25 degC"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["valid"] and report["sha256"] == document.sha256
    assert {f["status"] for f in report["fields"]} == {"aceito"}
    text = part_path.read_text(encoding="utf-8")
    assert "NÃO REVISADO" in text and "INCOMPLETO" not in text


def test_draft_keeps_out_what_does_not_check(document):
    draft = build_draft(
        document,
        extraction(
            stall_current={"page": 2},  # pagina errada
            no_load_current={"value": 0.12, "quote": "No-load current 0.12 A"},  # inventado
            stall_torque={"unit": "A"},  # dimensao errada
            mass={"quote": "Weight: 210 g"},  # citacao parafraseada
            extra=[
                # Segundo valor para um campo ja aceito.
                {**_row("nominal_voltage", 12, "V", "Rated voltage 12 V"), "condition": ""}
            ],
        ),
        "dc_gearmotor",
        URL,
    )
    status = {}
    for f in draft.fields:
        status.setdefault(f.field, []).append(f.status)
    assert status["stall_current"] == ["rejeitado"]
    assert status["no_load_current"] == ["rejeitado"]
    assert status["stall_torque"] == ["rejeitado"]
    assert status["mass"] == ["aceito_fraco"]
    assert status["nominal_voltage"] == ["aceito", "rejeitado"]
    for name in ("stall_current", "no_load_current", "stall_torque"):
        assert name not in draft.data
    assert draft.data["mass"]["value"] == 210
    # Tres obrigatorios ficaram de fora: o arquivo nao e uma peca valida, e diz isso.
    assert not draft.valid and len(draft.errors) == 3
    text = render_yaml(draft, date(2026, 12, 19))
    assert "INCOMPLETO" in text and "#   stall_current:" in text
    assert yaml.safe_load(text)["review_status"] == "nao_revisado"


def test_missing_required_field_is_reported_and_invalidates_the_draft(document, tmp_path):
    draft = build_draft(document, extraction(drop=["gear_ratio"]), "dc_gearmotor", URL)
    assert [f.field for f in draft.fields if f.status == "ausente"] == ["gear_ratio"]
    assert not draft.valid and "gear_ratio" in draft.errors[0]
    write_draft(draft, tmp_path)
    assert not load_library(tmp_path).ok  # nao entra na biblioteca por engano


def test_attributes_are_typed_and_integers_must_be_on_the_page(document):
    base = {"manufacturer": "Acme", "model": "X", "quantities": [], "curves": []}

    def one(category, field, value, quote="x"):
        data = {**base, "attributes": [{"field": field, "value": value, "page": 1, "quote": quote}]}
        draft = build_draft(document, parse_extraction(data), category, URL)
        return draft.data.get(field), next(f for f in draft.fields if f.field == field)

    value, report = one("motor_driver", "channels", "64", "Encoder resolution 64 CPR")
    assert value == 64 and report.status == "aceito"
    value, report = one("motor_driver", "channels", "3", "3 channels")
    assert value is None and report.status == "rejeitado"  # 3 nao esta na pagina
    value, report = one("motor_driver", "channels", "dois", "dois")
    assert value is None and report.status == "rejeitado"

    value, report = one("voltage_regulator", "topology", "Buck")
    assert value == "buck" and report.status == "aceito_fraco" and "não conferido" in report.reason
    value, report = one("voltage_regulator", "topology", "flyback")
    assert value is None and report.status == "rejeitado"
    assert one("imu", "axes", "6")[0] == 6
    assert one("esc", "protocols", "PWM; DShot600, CAN")[0] == ["PWM", "DShot600", "CAN"]


def curve_extraction(**hint):
    data = {
        "manufacturer": "Acme",
        "model": "Pack",
        "quantities": [],
        "attributes": [],
        "curves": [
            {
                "field": "discharge_curve",
                "page": 2,
                "x_unit": "dimensionless",
                "y_unit": "V",
                **hint,
            }
        ],
    }
    return parse_extraction(data)


def test_a_single_curve_is_digitized_into_the_draft_as_estimated(document):
    draft = build_draft(document, curve_extraction(), "battery", URL)
    curve = Curve.model_validate(draft.data["discharge_curve"])
    assert curve.confidence.value == "estimado"  # nunca datasheet
    assert curve.source.page == 2 and "digitalizada" in curve.source.note
    assert curve.points[0] == pytest.approx((0.0, 12.6), abs=1e-3)
    assert curve.points[-1] == pytest.approx((1.0, 9.6), abs=1e-3)
    assert curve_error(curve.points, datasheet.discharge_voltage) < 0.01


def test_curves_that_need_a_human_choice_stay_pending(document, tmp_path):
    def pending(doc, **hint):
        draft = build_draft(doc, curve_extraction(**hint), "battery", URL)
        assert "discharge_curve" not in draft.data
        (report,) = [f for f in draft.fields if f.field == "discharge_curve"]
        assert report.status == "pendente"
        return report.reason

    assert "2 curvas" in pending(variant(tmp_path, curves=2))
    # Eixo em mAh nao e a fracao de carga que o campo pede: a conversao e de quem revisa.
    assert "convertida à mão" in pending(document, x_unit="mA*h")
    assert pending(document, page=1)  # pagina sem grafico
    assert "não existe" in pending(document, page=7)


# --- revisao e aprovacao ---


@pytest.fixture
def drafted(document, tmp_path) -> Path:
    path, _ = write_draft(build_draft(document, extraction(), "dc_gearmotor", URL), tmp_path)
    return path


def test_review_shows_every_number_in_the_reference_unit(drafted):
    rows = {r.field: r for r in review_rows(load_part(drafted))}
    assert rows["no_load_speed"].shown == "200 rpm"
    assert rows["no_load_speed"].si == "20.944 rad/s"
    assert rows["stall_torque"].si == "2.0594 N*m"
    assert rows["stall_current"].page == 1 and rows["stall_current"].confidence == "datasheet"
    assert len(rows) == 8


def test_check_against_pdf_catches_a_wrong_page_and_a_typo(drafted, document):
    part = load_part(drafted)
    assert all(ok for ok, _ in check_against_pdf(part, document).values())
    data = yaml.safe_load(drafted.read_text(encoding="utf-8"))
    data["stall_current"]["source"]["page"] = 2
    data["no_load_current"]["value"] = 0.51  # digitos trocados
    del data["mass"]["source"]["page"]
    tampered = PART_MODELS["dc_gearmotor"].model_validate(data)
    checks = check_against_pdf(tampered, document)
    assert not checks["stall_current"][0] and "página 2" in checks["stall_current"][1]
    assert not checks["no_load_current"][0]
    assert not checks["mass"][0] and "sem página" in checks["mass"][1]
    assert checks["nominal_voltage"][0]


def test_approve_signs_the_file_and_keeps_the_rest(drafted, tmp_path):
    before = drafted.read_text(encoding="utf-8")
    library = tmp_path / "biblioteca" / "motores"
    final = approve(drafted, "Ana Souza", today=date(2026, 12, 19), to=library)
    assert final == library / drafted.name and not drafted.exists()
    assert not drafted.with_name("acme-robotics-mt-37.ingest.json").exists()
    part = load_part(final)
    assert part.review_status is ReviewStatus.APROVADO
    assert part.reviewed_by == "Ana Souza" and part.reviewed_on == date(2026, 12, 19)
    after = final.read_text(encoding="utf-8")
    assert "NÃO REVISADO" not in after and "Gerado pela ingestão" in after
    # Fora as linhas de revisao, os dados sao os mesmos.
    strip = {"review_status", "reviewed_by", "reviewed_on"}
    old, new = yaml.safe_load(before), yaml.safe_load(after)
    assert {k: v for k, v in new.items() if k not in strip} == {
        k: v for k, v in old.items() if k not in strip
    }
    assert load_library(tmp_path / "biblioteca").ok


def test_approve_refuses_an_invalid_file_and_an_anonymous_reviewer(document, drafted, tmp_path):
    with pytest.raises(ValueError, match="quem revisou"):
        approve(drafted, "  ")
    incomplete, _ = write_draft(
        build_draft(document, extraction(drop=["gear_ratio"]), "dc_gearmotor", URL, "incompleta"),
        tmp_path,
    )
    with pytest.raises(ValueError):
        approve(incomplete, "Ana")
    assert "aprovado" not in incomplete.read_text(encoding="utf-8")


def test_nothing_in_the_ingestion_approves_a_part():
    """A unica escrita de `aprovado` no codigo e a de parts/review.py (approve)."""
    root = Path(__file__).parent.parent / "src" / "bancada"
    writers = [
        p.relative_to(root).as_posix()
        for p in root.rglob("*.py")
        if "ReviewStatus.APROVADO.value" in p.read_text(encoding="utf-8")
    ]
    assert writers == ["parts/review.py"]
    for path in (root / "ingest").glob("*.py"):
        assert '"aprovado"' not in path.read_text(encoding="utf-8")


# --- medidor de acerto ---


class Fixed:
    """Extrator que devolve sempre a mesma extracao."""

    def __init__(self, result):
        self.result = result

    def extract(self, document, category):
        return self.result


@pytest.fixture
def gold(drafted, pdf, tmp_path):
    """Biblioteca com uma peca aprovada (o gabarito) e o seu datasheet ao lado."""
    final = approve(drafted, "Ana", today=date(2026, 12, 19), to=tmp_path / "gold")
    pdfs = tmp_path / "pdfs"
    pdfs.mkdir()
    (pdfs / f"{final.stem}.pdf").write_bytes(pdf.read_bytes())
    return load_library(tmp_path / "gold").parts, pdfs


def test_bench_scores_value_and_page_against_approved_parts(gold):
    library, pdfs = gold
    perfect = run_bench(library, pdfs, Fixed(extraction()))
    assert perfect.total == 8 and not perfect.skipped
    assert all(perfect.rate(k) == 1.0 for k in ("found", "value", "page", "hit"))

    flawed = run_bench(
        library,
        pdfs,
        Fixed(
            extraction(
                drop=["mass"],  # nao achou
                # Valor errado que esta na pagina: passa na conferencia, erra no gabarito.
                stall_current={"value": 0.15, "quote": "No-load current 0.15 A"},
                # Valor certo citado da pagina errada: a conferencia barra.
                gear_ratio={"page": 2},
            )
        ),
    )
    assert flawed.total == 8
    assert flawed.rate("found") == 6 / 8
    assert flawed.rate("value") == 5 / 8
    assert flawed.rate("page") == 6 / 8
    assert flawed.rate("hit") == 5 / 8
    misses = {f.field for f in flawed.parts[0].fields if not f.hit}
    assert misses == {"mass", "stall_current", "gear_ratio"}


def test_bench_compares_in_si_so_the_unit_of_the_gold_does_not_matter(gold, document):
    library, _ = gold
    (part,) = library.values()
    data = part.model_dump(mode="json", exclude_none=True)
    data["no_load_speed"] = {
        **data["no_load_speed"],
        "value": 200 * 2 * math.pi / 60,
        "unit": "rad/s",
    }
    in_si = PART_MODELS["dc_gearmotor"].model_validate(data)
    score = score_part(in_si, build_draft(document, extraction(), "dc_gearmotor", URL))
    assert len(score.fields) == 8 and all(f.hit for f in score.fields)


def test_bench_only_uses_approved_parts_with_a_datasheet(gold, document, tmp_path):
    library, pdfs = gold
    unreviewed, _ = write_draft(
        build_draft(document, extraction(), "dc_gearmotor", URL, "sem-revisao"), tmp_path / "x"
    )
    library = {**library, "sem-revisao": load_part(unreviewed)}
    result = run_bench(library, pdfs, Fixed(extraction()))
    assert [p.part_id for p in result.parts] == ["acme-robotics-mt-37"]
    assert result.skipped == [("sem-revisao", "peça não aprovada: não serve de gabarito")]
    empty = run_bench(library, tmp_path / "vazio", Fixed(extraction()))
    assert empty.total == 0 and math.isnan(empty.rate("hit"))
    assert any("falta o datasheet" in reason for _, reason in empty.skipped)


# --- comandos ---


def ingest_args(pdf, out, recorded):
    return [
        "ingest",
        "datasheet",
        str(pdf),
        "--category",
        "dc_gearmotor",
        "--url",
        URL,
        "--out",
        str(out),
        "--recorded",
        str(recorded),
    ]


def test_cli_ingest_review_and_approve(pdf, tmp_path, capsys):
    recorded = tmp_path / "extracao.json"
    recorded.write_text(json.dumps(GOOD), encoding="utf-8")
    out = tmp_path / "rascunhos"
    assert main(ingest_args(pdf, out, recorded)) == 0
    printed = capsys.readouterr().out
    assert "8 valores conferidos" in printed and "rascunho nao revisado (peca valida)" in printed
    part = out / "acme-robotics-mt-37.yaml"
    assert load_part(part).review_status is ReviewStatus.NAO_REVISADO

    assert main(["parts", "review", str(part), "--pdf", str(pdf)]) == 0
    printed = capsys.readouterr().out
    assert 'citacao: "Stall current 5.5 A"' in printed
    assert "8 de 8 numeros de datasheet estao na pagina citada" in printed

    library = tmp_path / "parts"
    approve_args = ["parts", "approve", str(part), "--reviewer", "Ana", "--pdf", str(pdf)]
    assert main([*approve_args, "--to", str(library)]) == 0
    assert load_part(library / part.name).review_status is ReviewStatus.APROVADO
    capsys.readouterr()
    assert main(["parts", "coverage", str(library)]) == 0
    assert "1 de 27 categorias" in capsys.readouterr().out
    assert main(["parts", "coverage", str(library), "--strict"]) == 1


def test_cli_approve_refuses_when_a_number_is_not_on_its_page(pdf, tmp_path, capsys):
    recorded = tmp_path / "extracao.json"
    recorded.write_text(json.dumps(GOOD), encoding="utf-8")
    assert main(ingest_args(pdf, tmp_path, recorded)) == 0
    part = tmp_path / "acme-robotics-mt-37.yaml"
    text = part.read_text(encoding="utf-8").replace("value: 5.5", "value: 5.6")
    part.write_text(text, encoding="utf-8")
    capsys.readouterr()
    assert main(["parts", "approve", str(part), "--reviewer", "Ana", "--pdf", str(pdf)]) == 1
    assert "NAO CONFERE stall_current" in capsys.readouterr().err
    assert load_part(part).review_status is ReviewStatus.NAO_REVISADO
    assert main(["parts", "review", str(part), "--pdf", str(pdf)]) == 1


def test_cli_incomplete_draft_and_scanned_pdf(pdf, tmp_path, capsys):
    data = json.loads(json.dumps(GOOD))
    data["quantities"] = data["quantities"][:3]
    recorded = tmp_path / "extracao.json"
    recorded.write_text(json.dumps(data), encoding="utf-8")
    assert main(ingest_args(pdf, tmp_path, recorded)) == 1
    assert "INCOMPLETO" in capsys.readouterr().out
    scanned = datasheet.make_datasheet(tmp_path / "escaneado.pdf", text=False)
    assert main(ingest_args(scanned, tmp_path, recorded)) == 2
    assert "camada de texto" in capsys.readouterr().err


def test_cli_curve_lists_and_emits_a_valid_curve(tmp_path, capsys):
    pdf = datasheet.make_datasheet(tmp_path / "duas.pdf", curves=2)
    assert main(["ingest", "curve", str(pdf), "--page", "2"]) == 0
    listed = capsys.readouterr().out
    assert "curva 0:" in listed and "curva 1:" in listed
    units = ["--x-unit", "dimensionless", "--y-unit", "V", "--url", URL]
    assert main(["ingest", "curve", str(pdf), "--page", "2", "--pick", "1", *units]) == 0
    curve = Curve.model_validate(yaml.safe_load(capsys.readouterr().out))
    assert curve.confidence.value == "estimado" and len(curve.points) >= 8
    assert main(["ingest", "curve", str(pdf), "--page", "2", "--pick", "0"]) == 2
    assert main(["ingest", "curve", str(pdf), "--page", "1"]) == 2
    assert main(["ingest", "curve", str(pdf), "--page", "9"]) == 2


def test_cli_template_and_unknown_category(capsys):
    assert main(["parts", "template", "servo"]) == 0
    assert "category: servo" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["parts", "template", "teletransporte"])


def test_recorded_extractor_replays_a_saved_answer(document, tmp_path):
    path = tmp_path / "gravado.json"
    path.write_text(json.dumps(GOOD), encoding="utf-8")
    got = RecordedExtractor(path).extract(document, "dc_gearmotor")
    assert got.model == "MT-37" and "gravado" in got.served_by
