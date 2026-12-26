"""Servidor: nome do cenario, pasta do projeto, chanfro das pecas e compilacao lenta."""

from __future__ import annotations

import shutil
import threading
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from bancada.io import load_robot, load_scenario
from bancada.parts import load_library
from bancada.robot import solid
from bancada.server import app as app_mod
from bancada.server.app import create_app
from bancada.twin.simulate import simulate_telemetry
from bancada.twin.telemetry import write_csv

ROOT = Path(__file__).parent.parent
EXAMPLES = ROOT / "examples"
SCAN = ROOT / "tests" / "fixtures" / "worlds"
WAIT = 60


def make_client(workspace: Path) -> TestClient:
    return TestClient(create_app(ROOT / "parts", workspace, web_dir=ROOT / "nao-existe"))


@pytest.fixture(scope="module")
def client():
    return make_client(EXAMPLES)


@pytest.fixture
def workspace(tmp_path):
    """Area de trabalho com um projeto igual ao robo_4_rodas."""
    shutil.copytree(EXAMPLES / "robo_4_rodas", tmp_path / "carro")
    return tmp_path


def on_disk(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


# --- nome do cenario ---


@pytest.mark.parametrize(
    ("name", "scenario"),
    [
        ("robo_4_rodas", "rampa.yaml"),
        ("robo_4_rodas_oficina", "rampa.yaml"),
        ("crawler_tubulacao", "cano.yaml"),
        ("braco_de_mesa", "mesa.yaml"),
        ("quadrupede", "piso.yaml"),
    ],
)
def test_every_example_opens_with_its_own_scenario(client, name, scenario):
    assert name in client.get("/api/projects").json()
    reply = client.get(f"/api/projects/{name}")
    assert reply.status_code == 200
    body = reply.json()
    assert set(body) == {"robot", "scenario", "mission"}
    assert body["scenario"] == on_disk(EXAMPLES / name / scenario)
    assert client.get(f"/api/projects/{name}/files").json() == {
        "robot": "robo.yaml",
        "mission": "missao.yaml",
        "scenario": scenario,
        "scenarios": [scenario],
    }


def test_crawler_opened_from_the_list_compiles(client):
    body = client.get("/api/projects/crawler_tubulacao").json()
    reply = client.post("/api/check", json={"robot": body["robot"], "scenario": body["scenario"]})
    assert reply.status_code == 200, reply.json()


def test_ambiguous_scenario_is_refused_and_can_be_chosen(workspace):
    folder = workspace / "carro"
    (folder / "rampa.yaml").rename(folder / "seco.yaml")
    shutil.copy(EXAMPLES / "quadrupede" / "piso.yaml", folder / "piso.yaml")
    client = make_client(workspace)
    reply = client.get("/api/projects/carro")
    assert reply.status_code == 409
    (error,) = reply.json()["detail"]
    assert error["where"] == "scenario"
    assert "piso.yaml, seco.yaml" in error["message"] and "rampa.yaml" in error["message"]
    files = client.get("/api/projects/carro/files").json()
    assert files["scenario"] is None and files["scenarios"] == ["piso.yaml", "seco.yaml"]

    chosen = client.get("/api/projects/carro", params={"scenario": "seco.yaml"})
    assert chosen.json()["scenario"] == on_disk(folder / "seco.yaml")
    for bad in ("nao.yaml", "../carro/seco.yaml", "robo.yaml"):
        assert client.get("/api/projects/carro", params={"scenario": bad}).status_code == 404


def test_default_name_wins_over_the_other_scenarios(workspace):
    shutil.copy(EXAMPLES / "quadrupede" / "piso.yaml", workspace / "carro" / "piso.yaml")
    client = make_client(workspace)
    body = client.get("/api/projects/carro").json()
    assert body["scenario"] == on_disk(workspace / "carro" / "rampa.yaml")


def test_project_without_scenario_or_with_a_broken_one(workspace):
    folder = workspace / "carro"
    (folder / "rampa.yaml").unlink()
    client = make_client(workspace)
    assert client.get("/api/projects/carro").json()["scenario"] is None
    (folder / "pista.yaml").write_text("world: [", encoding="utf-8")
    reply = client.get("/api/projects/carro")
    assert reply.status_code == 422 and "pista.yaml" in reply.json()["detail"][0]["message"]


# --- pasta do projeto ---


@pytest.fixture
def scanned(workspace):
    """O projeto com uma varredura 3D ao lado do cenario."""
    shutil.copy(SCAN / "varredura_ficticia.obj", workspace / "carro")
    (workspace / "carro" / "rampa.yaml").unlink()
    shutil.copy(SCAN / "varredura.yaml", workspace / "carro")
    client = make_client(workspace)
    body = client.get("/api/projects/carro").json()
    return client, {"robot": body["robot"], "scenario": body["scenario"]}, body["mission"]


def simulate(client, message) -> dict:
    with client.websocket_connect("/api/simulate") as ws:
        ws.send_json(message)
        return ws.receive_json()


def test_scan_file_is_found_in_the_project_folder(scanned):
    client, docs, mission = scanned
    # Sem o projeto vale a area de trabalho, onde a malha nao esta.
    assert client.post("/api/check", json=docs).status_code == 422
    docs["project"] = "carro"
    reply = client.post("/api/check", json=docs)
    assert reply.status_code == 200, reply.json()
    assert simulate(client, {**docs, "duration": 0.05})["type"] == "start"
    reply = client.post("/api/verdict", json={**docs, "mission": mission, "samples": 10})
    assert reply.status_code == 200, reply.json()


def test_twin_uses_the_project_folder(scanned, workspace):
    client, docs, _ = scanned
    run = simulate_telemetry(
        load_robot(EXAMPLES / "robo_4_rodas" / "robo.yaml"),
        load_library(ROOT / "parts").parts,
        load_scenario(EXAMPLES / "robo_4_rodas" / "rampa.yaml"),
        np.arange(11) * 0.01,
        lambda t: np.zeros(4),
        base_dir=EXAMPLES / "robo_4_rodas",
    )
    write_csv(run.telemetry, workspace / "ensaio.csv")

    def first_reply(**extra):
        with client.websocket_connect("/api/twin") as ws:
            ws.send_json({**docs, "source": {"file": "ensaio.csv"}, **extra})
            return ws.receive_json()

    assert first_reply(project="carro")["type"] == "start"
    assert first_reply()["type"] == "error"  # sem o projeto a malha nao e achada
    for bad in ("../fora", "sumiu"):
        assert first_reply(project=bad)["errors"][0]["where"] == "project"


def test_unknown_project_and_outside_paths_are_refused(scanned):
    client, docs, _ = scanned
    reply = client.post("/api/check", json={**docs, "project": "sumiu"})
    assert reply.status_code == 422 and reply.json()["detail"][0]["where"] == "project"
    assert client.post("/api/check", json={**docs, "project": ".."}).status_code == 422
    for outside in ("../segredo.obj", "C:/segredo.obj", "/segredo.obj"):
        docs["scenario"]["world"]["file"] = outside
        reply = client.post("/api/check", json={**docs, "project": "carro"})
        assert reply.status_code == 422
        assert reply.json()["detail"][0]["where"] == "scenario.world.file", outside


# --- chanfro ---


def test_flat_length_is_exposed_on_envelope_and_mounts(client):
    parts = {p["id"]: p for p in client.get("/api/parts").json()}
    motor = parts["pololu.37d-12v-50-1-encoder"]["geometry"]
    shaft = next(s for s in motor["envelope"] if s["flat"] is not None)
    assert shaft["flat_length"] == pytest.approx(0.012)
    point = next(m for m in motor["mounts"] if m["type"] == "eixo_d")
    assert point["flat_length"] == pytest.approx(0.012)
    # Sem chanfro declarado o campo existe e vem vazio.
    assert next(s for s in motor["envelope"] if s["flat"] is None)["flat_length"] is None


# --- compilacao lenta ---


def test_server_answers_while_a_simulation_is_compiling(monkeypatch):
    """O pedido de simulacao compila fora do laco de eventos: com a compilacao presa,
    /api/health e /api/compiling respondem no mesmo laco."""
    started, release = threading.Event(), threading.Event()

    def slow(*args, **kwargs):
        started.set()
        release.wait(WAIT)
        raise app_mod.CompileError("fim do teste")

    monkeypatch.setattr(app_mod, "compile_robot", slow)
    monkeypatch.setattr(
        app_mod, "compiling", lambda: [{"piece": "x", "stage": "colisao", "seconds": 1.0}]
    )
    app = create_app(ROOT / "parts", EXAMPLES, web_dir=ROOT / "nao-existe")
    with TestClient(app) as client:
        body = client.get("/api/projects/robo_4_rodas").json()
        body.pop("mission")
        with client.websocket_connect("/api/simulate") as ws:
            ws.send_json(body)
            assert started.wait(WAIT)
            replies: list = []

            def ask():
                replies.append(client.get("/api/health").status_code)
                replies.append(client.get("/api/compiling").json())

            asking = threading.Thread(target=ask, daemon=True)
            asking.start()
            asking.join(10)
            answered = list(replies)
            release.set()
            asking.join(WAIT)
            assert ws.receive_json()["type"] == "error"
    assert answered == [200, {"active": [{"piece": "x", "stage": "colisao", "seconds": 1.0}]}]


def test_compiling_is_empty_when_idle(client):
    assert solid.compiling() == []
    assert client.get("/api/compiling").json() == {"active": []}
