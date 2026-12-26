"""/api/wiring e /api/check concordam sobre a cadeia motor, driver e bateria, e a cena
barata de /api/scene."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from bancada.robot.wiring import check_wiring, drive_topology
from bancada.server.app import create_app
from tests import vehicle

ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(ROOT / "parts", ROOT / "examples", web_dir=ROOT / "nao-existe"))


@pytest.fixture
def docs(client):
    body = client.get("/api/projects/robo_4_rodas").json()
    return {"robot": body["robot"], "scenario": body["scenario"]}


def move(robot: dict, pin: str, target: str) -> None:
    """Muda a outra ponta do fio que sai de `pin`."""
    for wire in robot["wires"]:
        if wire["a"] == pin:
            wire["b"] = target
            return
        if wire["b"] == pin:
            wire["a"] = target
            return
    raise AssertionError(pin)


def both_routes(client, docs) -> tuple[list[dict], str]:
    findings = client.post("/api/wiring", json={"document": docs["robot"]}).json()["findings"]
    reply = client.post("/api/check", json=docs)
    assert reply.status_code == 422
    return [f for f in findings if f["severity"] == "erro"], reply.json()["detail"][0]["message"]


def partner(robot: dict, pin: str) -> str:
    for wire in robot["wires"]:
        if pin in (wire["a"], wire["b"]):
            return wire["b"] if wire["a"] == pin else wire["a"]
    raise AssertionError(pin)


def test_motor_on_two_channels_is_reported_by_both_routes(client, docs):
    """Os dois pinos do motor em canais diferentes: nenhuma regra de pino acusa."""
    robot = docs["robot"]
    driver, pin = partner(robot, "motor_de.M2").split(".")
    move(robot, "motor_de.M2", f"{driver}.M{'2' if pin.startswith('M1') else '1'}{pin[2:]}")
    errors, refused = both_routes(client, docs)
    (error,) = [e for e in errors if "motor_de.power" in e["message"]]
    assert "exatamente uma ligação; achei 2" in error["message"]
    assert error["rule"] == "ligacao" and len(error["wires"]) == 2
    assert refused == "; ".join(e["message"] for e in errors)


def test_two_batteries_are_reported_by_both_routes(client, docs):
    robot = docs["robot"]
    battery = next(m for m in robot["mounts"] if m["name"] == "bateria")
    robot["mounts"].append({**battery, "name": "bateria_2"})
    move(robot, "driver_traseiro.VIN", "bateria_2.POS")
    move(robot, "driver_traseiro.GND", "bateria_2.NEG")
    errors, refused = both_routes(client, docs)
    assert [e["message"] for e in errors] == [refused]
    assert "bateria, bateria_2" in refused


def test_topology_of_the_example(client, docs):
    from bancada.parts import load_library
    from bancada.robot.schema import Robot

    robot = Robot.model_validate(docs["robot"])
    drive = drive_topology(robot, load_library(ROOT / "parts").parts)
    assert drive.findings == () and drive.batteries == ("bateria",)
    assert len({(link.driver, link.channel) for link in drive.links}) == 4


def test_parts_without_pins_are_covered_too():
    """O terminal existe mesmo sem o bloco `pins`: motor sem fio nenhum e acusado."""
    robot = vehicle.robot()
    wires = [w for w in robot.wires if "motor_fl." not in w.a + w.b]
    report = check_wiring(robot.model_copy(update={"wires": wires}), vehicle.library())
    (error,) = report.errors
    assert "motor_fl.power" in error.message and "achei 0" in error.message


def test_robot_without_motors_has_no_wiring_error():
    """Robo ainda em montagem: falta peca, mas nao ha fio errado para mostrar."""
    robot = vehicle.robot().model_copy(update={"mounts": [], "wires": []})
    assert check_wiring(robot, vehicle.library()).errors == ()


# --- cena barata ---


def test_scene_is_the_check_scene_when_nothing_is_concave(client, docs):
    scene = client.post("/api/scene", json=docs)
    assert scene.status_code == 200
    assert scene.json()["scene"] == client.post("/api/check", json=docs).json()["scene"]


def test_scene_refuses_what_check_refuses(client, docs):
    docs["robot"]["wires"] = []
    scene, check = (client.post(f"/api/{r}", json=docs) for r in ("scene", "check"))
    assert scene.status_code == check.status_code == 422
    assert scene.json() == check.json()


def test_scene_never_decomposes_and_does_not_spoil_the_check(client, docs, monkeypatch, tmp_path):
    pytest.importorskip("build123d", exc_type=ImportError)
    pytest.importorskip("coacd", exc_type=ImportError)
    from bancada.robot import solid
    from tests.test_solid_body import angle_bracket

    calls = []

    def fake(vertices, faces):
        calls.append(1)
        return [(vertices, faces), (vertices, faces)]

    monkeypatch.setattr(solid, "_decompose", fake)
    monkeypatch.setattr(solid, "_CACHE", {})
    monkeypatch.setenv(solid.ENV_HULL_CACHE_DIR, str(tmp_path))
    piece = yaml.safe_load(yaml.safe_dump(angle_bracket()))
    piece["material"] = "generico.pla"
    chassis = docs["robot"]["bodies"][0]
    chassis["geometry"] = {"shape": "solido", "piece": piece["name"]}
    docs["robot"]["pieces"] = {piece["name"]: piece}

    reply = client.post("/api/scene", json=docs)
    assert reply.status_code == 200, reply.json()
    meshes = [g for g in reply.json()["scene"]["geoms"] if g["shape"] == "mesh"]
    assert len(meshes) == 1 and calls == []
    # O rascunho nao fica no lugar do corpo completo: o /check decompoe.
    client.post("/api/check", json=docs)
    assert calls == [1]
