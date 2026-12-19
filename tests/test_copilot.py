"""Fase 6: copiloto. A resposta do Claude vem gravada (sem rede): o que se testa
e tudo o que a bancada faz com ela."""

from __future__ import annotations

import copy
import inspect
import json
import math
from pathlib import Path

import pytest
import yaml

from bancada.copilot import (
    ClaudeProposer,
    CopilotError,
    RecordedProposer,
    comparison,
    parse_proposal,
    run_copilot,
    write_result,
)
from bancada.copilot.propose import build_prompt, output_schema
from bancada.copilot.run import mission_document
from bancada.io import load_mission, load_robot
from bancada.optimize import OBJECTIVES
from bancada.robot.compile import compile_robot
from bancada.verdict import assess
from bancada.verdict.schema import Mission, Status
from tests import catalog, vehicle

RECORDED = Path(__file__).parent / "fixtures" / "copilot" / "rampa_com_carga.json"
REQUEST = "um robô que sobe uma rampa de 25 graus com 20 kg, o mais rápido possível, e filma"


class Fixed:
    """Proponente que devolve um dicionario pronto."""

    def __init__(self, data):
        self.data = data

    def propose(self, request, library):
        return copy.deepcopy(self.data)


@pytest.fixture(scope="module")
def library():
    return catalog.library()


@pytest.fixture(scope="module")
def answer():
    return json.loads(RECORDED.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def result(library):
    return run_copilot(
        REQUEST, library, vehicle.ramp(1.0), RecordedProposer(RECORDED), simulate=False, seed=1
    )


def test_request_becomes_three_to_ten_valid_candidates_from_the_library(result, library):
    assert 3 <= len(result.candidates) <= 10
    scenario = vehicle.ramp(1.0)
    for candidate in result.candidates:
        assert candidate.built, candidate.error
        # So ids da biblioteca, e o robo gerado compila.
        robot = load_dict(candidate.robot)
        assert {m.part for m in robot.mounts} <= set(library)
        compile_robot(robot, library, scenario)
        Mission.model_validate(candidate.mission)
        assert len(candidate.assessment.verdicts) == 17
    assert result.served_by == "gravado em rampa_com_carga.json"
    assert result.objective == "maior_velocidade"


def load_dict(document: dict):
    from bancada.robot.schema import Robot

    return Robot.model_validate(document)


def test_ranking_and_explanations_come_from_the_verdict_numbers(result, library):
    names = [c.name for c in result.candidates]
    # Os de motor forte passam e vem primeiro; o de motor rapido nao sobe e fica por ultimo.
    assert names[-1] == "rapido-roda-grande" and not result.candidates[-1].passes
    passing = [c for c in result.candidates if c.passes]
    assert len(passing) >= 2 and passing[0].nominal.objective >= passing[1].nominal.objective
    best = result.candidates[0]
    assert best.spec["motor"] == "teste.motor-forte"
    assert f"'{best.name}'" in result.summary and "m/s" in result.summary

    for candidate in result.candidates:
        # A explicacao so cita numeros que estao nos vereditos do proprio candidato.
        verdicts = candidate.assessment.verdicts
        judged = [v for v in verdicts if v.margin is not None]
        failing = [v for v in judged if v.status is Status.NAO_PASSA]
        if failing:
            assert f"Não passa em {len(failing)} de {len(judged)}" in candidate.explanation
            for v in failing:
                assert v.title in candidate.explanation
                assert f"{v.margin:+.0%}" in candidate.explanation
        else:
            assert f"Passa nos {len(judged)} testes" in candidate.explanation
            tight = min(judged, key=lambda v: v.margin)
            assert tight.title in candidate.explanation
            assert f"{tight.margin:+.0%}" in candidate.explanation
        # A ideia do modelo fica a parte: nao entra na explicacao.
        assert candidate.idea and candidate.idea not in candidate.explanation

    # Os vereditos sao os mesmos que o comando de vereditos da para o mesmo robo.
    reference = assess(
        load_dict(best.robot),
        library,
        vehicle.ramp(1.0),
        Mission.model_validate(best.mission),
        samples=200,
        seed=1,
    )
    for got, expected in zip(best.assessment.verdicts, reference.verdicts, strict=True):
        assert got.status is expected.status and got.margin == expected.margin


def test_what_the_bench_cannot_evaluate_is_said(result):
    assert result.unsupported == ["filmar o trajeto com câmera"]
    assert any("filmar o trajeto" in note for note in result.notes)
    assert any("tampo do chassi" in note for note in result.notes)
    assert any("Monte Carlo de 200 amostras" in note for note in result.notes)


def test_refinement_improves_or_leaves_the_proposal_alone(library):
    proposer = RecordedProposer(RECORDED)
    plain = run_copilot(REQUEST, library, vehicle.ramp(1.0), proposer, refine=False, simulate=False)
    refined = run_copilot(
        REQUEST, library, vehicle.ramp(1.0), proposer, refine=True, simulate=False
    )
    before = {c.name: c for c in plain.candidates}
    changed = 0
    for candidate in refined.candidates:
        original = before[candidate.name]
        assert original.spec == original.proposed and not original.changes
        if candidate.changes:
            changed += 1
            assert candidate.spec != candidate.proposed
            assert "O otimizador mudou" in candidate.explanation
            if original.passes:
                assert candidate.passes
                assert candidate.nominal.objective > original.nominal.objective
        else:
            assert candidate.spec == candidate.proposed
        # Pecas nao mudam no refinamento: so cotas.
        for role in ("motor", "driver", "battery", "wheels"):
            assert candidate.spec[role] == original.spec[role]
    assert changed >= 1


def test_candidate_is_checked_in_the_full_simulation(library, answer):
    data = copy.deepcopy(answer)
    data["candidates"] = [c for c in data["candidates"] if c["name"] != "rapido-roda-grande"]
    result = run_copilot(
        REQUEST, library, vehicle.ramp(1.0), Fixed(data), refine=False, simulate=True, samples=50
    )
    for candidate in result.candidates:
        speed = next(row for row in candidate.sim if row.unit == "m/s")
        assert speed.analytic == pytest.approx(candidate.nominal.objective, rel=1e-6)
        assert abs(speed.difference) < 0.05
    assert "conferido na simulação completa" in result.notes[-1]


def test_proposal_with_a_part_outside_the_library_is_refused(library, answer):
    data = copy.deepcopy(answer)
    data["candidates"][1]["motor"] = "inventado.motor-milagroso"
    with pytest.raises(CopilotError, match="não está na biblioteca"):
        run_copilot(REQUEST, library, vehicle.ramp(1.0), Fixed(data))
    data = copy.deepcopy(answer)
    data["candidates"][0]["motor"] = "teste.bateria-ficticia"
    with pytest.raises(CopilotError, match="não serve como motor"):
        parse_proposal(data, library)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(candidates=d["candidates"][:2]), "2 candidatos"),
        (lambda d: d.update(candidates=d["candidates"] * 3), "12 candidatos"),
        (lambda d: d.update(objective="mais_bonito"), "objetivo desconhecido"),
        (lambda d: d["candidates"][0].update(name="../fora"), "nome de candidato não aceito"),
        (lambda d: d["candidates"][1].update(name="economico"), "repetido"),
        (lambda d: d["candidates"][0].update(wheel_radius=-3), "não é positivo"),
        (lambda d: d["candidates"][0].update(wheels=6), "não tem 4 rodas"),
        (lambda d: d["candidates"][0].pop("track"), "falta 'track'"),
        (lambda d: d["mission"].update(top_speed=3), "requisito desconhecido"),
        (lambda d: d.pop("mission"), "falta 'mission'"),
    ],
)
def test_malformed_proposals_are_refused(library, answer, change, message):
    data = copy.deepcopy(answer)
    change(data)
    with pytest.raises(CopilotError, match=message):
        parse_proposal(data, library)
    with pytest.raises(CopilotError, match="não é um objeto"):
        parse_proposal(["lista"], library)


def test_candidate_that_cannot_be_built_stays_in_the_comparison_with_the_reason(library, answer):
    data = copy.deepcopy(answer)
    data["candidates"][0]["wheel_radius"] = 15  # menor que meia altura do chassi
    result = run_copilot(
        REQUEST, library, vehicle.ramp(1.0), Fixed(data), refine=False, simulate=False, samples=50
    )
    broken = result.candidates[-1]
    assert broken.name == "economico" and not broken.built
    assert "encosta no chão" in broken.error
    assert sum(c.built for c in result.candidates) == 3
    item = comparison(result)["candidates"][-1]
    assert item["built"] is False and "verdicts" not in item


def test_mission_only_has_what_the_request_said():
    spec = {"wheel_radius": "50 mm", "chassis_height": "40 mm"}
    doc = mission_document({"name": "x", "slope_deg": 10, "payload_kg": 2}, spec)
    # Carga no tampo: raio da roda mais meia altura do chassi.
    assert doc == {
        "name": "x",
        "slope": "10 deg",
        "payload": {"mass": "2 kg", "position": ["0 m", "0 m", "0.07 m"]},
    }
    full = mission_document(
        {
            "slope_deg": None,
            "min_speed_m_s": 0.5,
            "min_autonomy_min": 30,
            "max_mass_kg": 3,
            "budget_value": 800,
            "budget_currency": "brl",
            "min_max_incline_deg": 20,
            "min_autonomy_distance_m": 1000,
        },
        spec,
    )
    mission = Mission.model_validate(full)
    assert mission.slope == 0 and mission.payload is None
    assert mission.min_speed == pytest.approx(0.5) and mission.budget.currency == "BRL"
    assert mission.min_autonomy_time == pytest.approx(1800)
    assert mission.min_max_incline == pytest.approx(math.radians(20))
    # Orcamento sem moeda nao vira requisito.
    assert "budget" not in mission_document({"budget_value": 800}, spec)


def test_files_written_can_be_read_by_the_other_commands(result, library, tmp_path):
    written = write_result(result, tmp_path / "saida")
    assert len(written) == 1 + 2 * len(result.candidates)
    data = json.loads((tmp_path / "saida" / "comparacao.json").read_text(encoding="utf-8"))
    assert data["summary"] == result.summary and len(data["candidates"]) == 4
    assert data["candidates"][0]["verdicts"][0]["test_id"] == "locomocao.inclinacao_maxima"
    best = result.candidates[0]
    robot = load_robot(tmp_path / "saida" / best.name / "robo.yaml")
    mission = load_mission(tmp_path / "saida" / best.name / "missao.yaml")
    again = assess(robot, library, vehicle.ramp(1.0), mission, samples=200, seed=1)
    assert again.verdicts[1].margin == best.assessment.verdicts[1].margin
    assert (
        yaml.safe_load((tmp_path / "saida" / best.name / "robo.yaml").read_text(encoding="utf-8"))
        == best.robot
    )


def test_prompt_and_schema_restrict_the_model_to_the_library(library):
    schema = output_schema(library)
    candidate = schema["properties"]["candidates"]["items"]
    assert candidate["properties"]["motor"]["enum"] == [
        "teste.motor-ficticio",
        "teste.motor-forte",
        "teste.motor-rapido",
    ]
    assert candidate["properties"]["battery"]["enum"] == ["teste.bateria-ficticia"]
    assert schema["properties"]["objective"]["enum"] == list(OBJECTIVES)

    def closed(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert node["additionalProperties"] is False
                assert node["required"] == list(node["properties"])
            for value in node.values():
                closed(value)
        elif isinstance(node, list):
            for value in node:
                closed(value)

    closed(schema)
    prompt = build_prompt("um carrinho", library)
    assert prompt.rstrip().endswith("um carrinho")
    # O catalogo leva os numeros dos arquivos de peca, e so eles.
    assert "teste.motor-forte" in prompt and "stall_torque=30 kgf*cm" in prompt
    assert "preço=90 BRL" in prompt
    assert "não escreva" in prompt and "unsupported" in prompt


def test_request_matches_the_sdk_signature(library, monkeypatch):
    anthropic = pytest.importorskip("anthropic")
    monkeypatch.delenv("BANCADA_COPILOT_MODEL", raising=False)
    monkeypatch.delenv("BANCADA_COPILOT_FALLBACK", raising=False)
    args = ClaudeProposer().request("um carrinho", library)
    assert args["model"] == "claude-opus-5-5" and args["thinking"] == {"type": "adaptive"}
    assert args["output_config"]["format"]["type"] == "json_schema"
    assert args["fallbacks"] == "default"
    client = anthropic.Anthropic(api_key="chave-de-teste-sem-uso")
    accepted = inspect.signature(client.beta.messages.stream).parameters
    assert set(args) <= set(accepted)
    plain = ClaudeProposer(model="claude-sonnet-5-5", fallback="off").request("x", library)
    assert plain["model"] == "claude-sonnet-5-5" and "betas" not in plain
    assert set(plain) <= set(inspect.signature(client.messages.stream).parameters)


def test_without_credentials_the_error_says_what_to_do(library, monkeypatch, tmp_path):
    pytest.importorskip("anthropic")
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    # Sem perfil de login em disco.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("APPDATA", str(tmp_path))
    with pytest.raises(CopilotError, match="ant auth login"):
        ClaudeProposer().propose("um carrinho", library)


def test_recorded_answer_errors_are_clear(library, tmp_path):
    with pytest.raises(CopilotError, match="não consegui ler"):
        RecordedProposer(tmp_path / "nao-existe.json").propose("x", library)
    with pytest.raises(CopilotError, match="pedido vazio"):
        run_copilot("  ", library, vehicle.ramp(1.0), RecordedProposer(RECORDED))


def test_commands_run_on_the_real_library_examples(tmp_path, capsys):
    """Os dois comandos novos, com as pecas reais e os arquivos de examples/."""
    from bancada.cli import main

    root = Path(__file__).parent.parent
    example = root / "examples" / "robo_4_rodas"
    out = tmp_path / "copiloto"
    code = main(
        [
            "copilot",
            "um robô que sobe 15 graus com 500 g, o mais leve possível",
            "--scenario",
            str(example / "rampa.yaml"),
            "--recorded",
            str(root / "examples" / "copiloto" / "rampa_15_graus.json"),
            "--parts",
            str(root / "parts"),
            "--no-sim",
            "--samples",
            "50",
            "--out",
            str(out),
        ]
    )
    text = capsys.readouterr().out
    assert code == 0
    assert "escrita à mão como exemplo" in text and "menor massa" in text
    assert (out / "compacto" / "robo.yaml").is_file() and (out / "comparacao.json").is_file()

    # A proposta de teste usa pecas que nao existem na biblioteca real: recusada.
    code = main(
        [
            "copilot",
            "x",
            "--scenario",
            str(example / "rampa.yaml"),
            "--recorded",
            str(RECORDED),
            "--parts",
            str(root / "parts"),
        ]
    )
    assert code == 1 and "não está na biblioteca" in capsys.readouterr().err

    best = tmp_path / "melhor.yaml"
    args = [
        "design",
        "optimize",
        "--spec",
        str(root / "examples" / "copiloto" / "cotas.yaml"),
        "--scenario",
        str(example / "rampa.yaml"),
        "--mission",
        str(example / "missao.yaml"),
        "--objective",
        "maior_velocidade",
        "--range",
        "wheel_radius=30 mm:70 mm",
        "--method",
        "grid",
        "--steps",
        "9",
        "--parts",
        str(root / "parts"),
        "--out",
        str(best),
    ]
    assert main(args) == 0
    text = capsys.readouterr().out
    assert "varredura exaustiva, 9 valores por cota; 9 candidatos avaliados (CPU)" in text
    robot = load_robot(best)
    assert robot.name == "otimizado"
    spec = yaml.safe_load(best.with_name("melhor.spec.yaml").read_text(encoding="utf-8"))
    assert 0.03 <= float(spec["wheel_radius"].split()[0]) <= 0.07
    assert main([*args[:-2], "--range", "motor=1 mm:2 mm"]) == 2
    assert "não é uma cota" in capsys.readouterr().err
