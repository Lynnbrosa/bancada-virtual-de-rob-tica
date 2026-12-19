"""Relatorio HTML e comando `bancada verdict`."""

import json
import math
from datetime import date
from html.parser import HTMLParser
from pathlib import Path

import pytest

from bancada.cli import main
from bancada.report import render
from bancada.report.html import margin_text, num
from bancada.verdict import Mission, Status, assess
from bancada.verdict.crosscheck import simulate_nominal
from bancada.verdict.metrics import TESTS
from tests import vehicle
from tests.test_parts import FIXTURES

ROOT = Path(__file__).parent.parent
EXAMPLE = ROOT / "examples" / "robo_4_rodas"
VOID = {"meta", "br", "line", "path", "circle", "text"}


class _Balance(HTMLParser):
    """Confere que toda tag aberta fecha, na ordem."""

    def __init__(self):
        super().__init__()
        self.stack, self.errors, self.links = [], [], []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.links.append(dict(attrs).get("href"))
        if tag not in VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        pass

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        if not self.stack or self.stack.pop() != tag:
            self.errors.append(tag)


def _mission(**fields) -> Mission:
    return Mission.model_validate({"name": "missao de teste", **fields})


@pytest.fixture(scope="module")
def case():
    robot, library, ramp = vehicle.robot("1 kg"), vehicle.library(), vehicle.ramp(0.6)
    mission = _mission(
        slope="10 deg",
        min_max_incline="35 deg",  # nao passa: o limite e 31 graus
        min_speed="0.45 m/s",  # margem baixa: entrega 0,47 m/s
        max_mass="5 kg",
        budget={"value": 250, "currency": "BRL"},
    )
    result = assess(robot, library, ramp, mission, samples=200, seed=4)
    sim = simulate_nominal(robot, library, ramp, mission)
    return robot, library, ramp, mission, result, sim


def test_number_formats():
    assert num(0.9584) == "0,958"
    assert num(12.566) == "12,6"
    assert num(5623.2) == "5623"
    assert num(math.inf) == "sem limite"
    assert margin_text(0.754) == "+75%"
    assert margin_text(-0.12) == "−12%"
    assert margin_text(4.75) == "5,8×"  # folga grande vira multiplo da exigencia


def test_report_shows_every_test_with_its_status(case):
    robot, library, ramp, mission, result, sim = case
    html = render(result, robot, library, ramp, mission, sim, generated=date(2026, 12, 18))
    parser = _Balance()
    parser.feed(html)
    assert parser.errors == [] and parser.stack == []
    for _, title in TESTS:
        assert title in html
    assert result.by_id("locomocao.inclinacao_maxima").status is Status.NAO_PASSA
    assert result.by_id("locomocao.velocidade").status is Status.MARGEM_BAIXA
    for label in ("Passa", "Margem baixa", "Não passa", "Sem veredito"):
        assert f"<span>{label}</span>" in html
    assert "18/12/2026" in html and "missao de teste" in html
    assert "200 amostras (semente 4)" in html
    # Regra do projeto: sem travessao e sem emoji.
    assert "\u2014" not in html and "\u2013" not in html
    assert not any(0x1F300 <= ord(ch) <= 0x1FAFF for ch in html)
    # Arquivo unico: nada carregado de fora.
    assert "<link" not in html and "src=" not in html


def test_report_carries_sources_and_confidence_of_every_parameter(case):
    robot, library, ramp, mission, result, sim = case
    html = render(result, robot, library, ramp, mission, sim)
    parser = _Balance()
    parser.feed(html)
    assert "https://example.com/motor.pdf" in parser.links
    assert "example.com</a>, p. 2" in html  # pagina do datasheet
    assert "pesado em balanca de cozinha" in html  # nota de um valor medido
    assert "valor escolhido para o teste" in html  # fonte do atrito do cenario
    assert "±10%</td>" in html and "±30% (padrão)" in html
    assert "ainda não revisada" in html
    assert "ainda não foram revisadas por uma pessoa" in html


def test_report_compares_analytic_and_simulated(case):
    robot, library, ramp, mission, result, sim = case
    assert sim.climbed
    by_label = {row.label: row for row in sim.rows}
    assert set(by_label) == {
        "Velocidade",
        "Corrente por motor",
        "Tensão do barramento",
        "Corrente da bateria",
        "Inclinação máxima",
    }
    for row in sim.rows:
        assert abs(row.difference) < 0.02, row.label
    html = render(result, robot, library, ramp, mission, sim)
    assert html.count('<figure class="line">') == 3
    assert "analítico 0,471 m/s" in html
    without = render(result, robot, library, ramp, mission, None)
    assert "Não rodada neste relatório" in without and "<figure" not in without


def test_cli_writes_report_and_json(tmp_path, capsys):
    out, data = tmp_path / "r.html", tmp_path / "v.json"
    args = [
        "verdict",
        str(EXAMPLE / "robo.yaml"),
        str(EXAMPLE / "rampa.yaml"),
        str(EXAMPLE / "missao.yaml"),
        "--parts",
        str(ROOT / "parts"),
        "--samples",
        "40",
        "--no-sim",
        "--out",
        str(out),
        "--json",
        str(data),
    ]
    assert main(args) == 0
    printed = capsys.readouterr().out
    assert "locomocao.inclinacao_maxima" in printed and "40 amostras" in printed
    html = out.read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>") and "robo_4_rodas" in html
    assert "pololu.com" in html
    verdicts = json.loads(data.read_text(encoding="utf-8"))
    assert [v["test_id"] for v in verdicts] == [t for t, _ in TESTS]
    assert verdicts[0]["status"] == "passa" and verdicts[0]["samples"] == 40


def test_cli_strict_fails_when_a_test_does_not_pass(tmp_path):
    mission = tmp_path / "missao.yaml"
    mission.write_text("name: impossivel\nmin_max_incline: 60 deg\n", encoding="utf-8")
    robot = tmp_path / "robo.json"
    robot.write_text(json.dumps(vehicle.robot_dict()), encoding="utf-8")
    ramp = EXAMPLE / "rampa.yaml"
    args = [
        "verdict",
        str(robot),
        str(ramp),
        str(mission),
        "--parts",
        str(FIXTURES),
        "--samples",
        "20",
        "--no-sim",
        "--out",
        str(tmp_path / "r.html"),
    ]
    assert main(args) == 0
    assert main([*args, "--strict"]) == 3
