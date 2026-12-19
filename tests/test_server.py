"""Fase 5: o servidor da interface web e o gerador de robo de rodas.

Usa as pecas reais de parts/ e o exemplo de examples/ (o servidor so le).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from bancada.design import DesignError, WheeledSpec, wheeled_robot
from bancada.io import load_robot, load_scenario
from bancada.parts import load_library
from bancada.robot.compile import compile_robot
from bancada.robot.schema import Robot
from bancada.server.app import create_app
from bancada.sim.incline import full_throttle
from bancada.sim.run import run

ROOT = Path(__file__).parent.parent
EXAMPLE = ROOT / "examples" / "robo_4_rodas"
MOTOR = "pololu.37d-12v-50-1-encoder"
DRIVER = "pololu.dual-vnh5019-shield"
BATTERY = "generico.lipo-3s-2200mah-30c"

# As cotas do exemplo robo_4_rodas, com o chassi na altura dos eixos.
SPEC = {
    "name": "gerado",
    "chassis_length": "250 mm",
    "chassis_width": "160 mm",
    "chassis_height": "40 mm",
    "chassis_mass": "600 g",
    "wheel_radius": "45 mm",
    "wheel_width": "10 mm",
    "wheel_mass": "30 g",
    "wheelbase": "180 mm",
    "track": "220 mm",
    "motor": MOTOR,
    "driver": DRIVER,
    "battery": BATTERY,
}


@pytest.fixture(scope="module")
def library():
    return load_library(ROOT / "parts").parts


@pytest.fixture(scope="module")
def client():
    app = create_app(ROOT / "parts", ROOT / "examples", web_dir=ROOT / "nao-existe")
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def project(client):
    return client.get("/api/projects/robo_4_rodas").json()


# --- gerador de robo de rodas ---


def test_generated_robot_compiles_and_matches_the_hand_written_example(library):
    scenario = load_scenario(EXAMPLE / "rampa.yaml")
    generated = compile_robot(
        Robot.model_validate(wheeled_robot(WheeledSpec(**SPEC), library)), library, scenario
    )
    example = compile_robot(load_robot(EXAMPLE / "robo.yaml"), library, scenario)
    assert len(generated.motors) == 4
    # Um motor por canal, dois drivers de dois canais, uma bateria.
    channels = {(m.driver_mount, m.driver_channel) for m in generated.motors}
    assert len(channels) == 4 and len({d for d, _ in channels}) == 2
    # Mesmas pecas e mesmas massas do exemplo escrito a mao.
    assert generated.model.body_mass.sum() == pytest.approx(example.model.body_mass.sum())


def test_six_wheels_use_three_drivers(library):
    spec = WheeledSpec(**{**SPEC, "wheels": 6, "wheelbase": "400 mm", "chassis_length": "450 mm"})
    robot = Robot.model_validate(wheeled_robot(spec, library))
    assert sum(b.name.startswith("roda_") for b in robot.bodies) == 6
    assert sum(m.name.startswith("driver_") for m in robot.mounts) == 3
    compiled = compile_robot(robot, library, load_scenario(EXAMPLE / "rampa.yaml"))
    assert len(compiled.motors) == 6


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"wheel_radius": "15 mm"}, "encosta no chão"),
        ({"track": "150 mm"}, "entram no chassi"),
        ({"wheelbase": "80 mm"}, "se tocam"),
        ({"chassis_mass": "0 g"}, "maior que zero"),
        ({"wheel_radius": 0.045}, "unidade"),
    ],
)
def test_spec_that_cannot_be_built_is_refused(change, message):
    with pytest.raises(ValueError, match=message):
        WheeledSpec(**{**SPEC, **change})


def test_generator_only_accepts_parts_of_the_right_category(library):
    with pytest.raises(DesignError, match="não está na biblioteca"):
        wheeled_robot(WheeledSpec(**{**SPEC, "motor": "inventado.motor"}), library)
    with pytest.raises(DesignError, match="categoria"):
        wheeled_robot(WheeledSpec(**{**SPEC, "motor": BATTERY}), library)


# --- observador da simulacao ---


def test_observer_sees_every_step_and_does_not_change_the_result(library):
    compiled = compile_robot(
        load_robot(EXAMPLE / "robo.yaml"), library, load_scenario(EXAMPLE / "rampa.yaml")
    )
    seen = []
    watched = run(compiled, full_throttle(4), 0.2, observer=lambda state, data: seen.append(state))
    plain = run(compiled, full_throttle(4), 0.2)
    assert [s.step for s in seen] == list(range(len(plain.time)))
    assert np.array_equal(watched.bus_voltage, plain.bus_voltage)
    assert np.array_equal(watched.position, plain.position)
    assert seen[-1].bus_voltage == plain.bus_voltage[-1]
    assert np.array_equal(seen[-1].motor_current, plain.motor_current[-1])


# --- API ---


def test_health_parts_and_projects(client, project):
    assert client.get("/api/health").json()["name"] == "bancada"
    parts = {p["id"]: p for p in client.get("/api/parts").json()}
    assert {MOTOR, DRIVER, BATTERY} <= set(parts)
    motor = parts[MOTOR]
    assert motor["category"] == "dc_gearmotor" and motor["review_status"] == "nao_revisado"
    assert motor["mass"] == pytest.approx(0.205)
    assert {"name": "stall_current", "value": 5.4, "unit": "A", "confidence": "datasheet"} in motor[
        "specs"
    ]
    assert "robo_4_rodas" in client.get("/api/projects").json()
    assert project["robot"]["name"] == "robo_4_rodas" and project["mission"]["slope"] == "15 deg"
    assert client.get("/api/projects/nao-existe").status_code == 404
    assert client.get("/api/projects/..").status_code == 404
    assert "ainda não foi compilada" in client.get("/").text


def test_check_returns_the_scene_the_browser_draws(client, project):
    reply = client.post(
        "/api/check", json={"robot": project["robot"], "scenario": project["scenario"]}
    )
    assert reply.status_code == 200
    data = reply.json()
    scene = data["scene"]
    assert scene["bodies"] == ["chassi", "roda_de", "roda_dd", "roda_te", "roda_td"]
    assert len(scene["rest"]) == 5 and all(len(p) == 7 for p in scene["rest"])
    shapes = {g["body"]: g for g in scene["geoms"]}
    assert shapes["world"]["shape"] == "plane"
    assert shapes["chassi"]["shape"] == "box"
    assert shapes["chassi"]["size"] == pytest.approx([0.125, 0.08, 0.02])  # meias dimensoes
    assert shapes["roda_de"]["shape"] == "cylinder"
    assert shapes["roda_de"]["size"][:2] == pytest.approx([0.045, 0.005])
    mounts = {m["name"]: m for m in scene["mounts"]}
    assert len(mounts) == 7 and mounts["bateria"]["category"] == "battery"
    # Pose da montagem no referencial do corpo: o chassi esta em z = 50 mm.
    assert mounts["driver_dianteiro"]["pos"] == pytest.approx([0.06, 0.0, 0.025])
    assert data["motors"] == ["motor_de", "motor_dd", "motor_te", "motor_td"]
    # Massa total: estrutura (600 + 4 x 30 g) mais as pecas montadas.
    library = load_library(ROOT / "parts").parts
    parts_mass = sum(library[m["part"]].mass.si for m in project["robot"]["mounts"])
    assert data["bom"]["total_mass"] == pytest.approx(0.72 + parts_mass)
    assert sum(line["quantity"] for line in data["bom"]["lines"]) == 7


def test_errors_come_back_with_where_and_why(client, project):
    def errors(robot):
        reply = client.post("/api/check", json={"robot": robot, "scenario": project["scenario"]})
        assert reply.status_code == 422
        return reply.json()["detail"]

    robot = yaml.safe_load(yaml.safe_dump(project["robot"]))
    robot["bodies"][0]["mass"] = 0.6  # numero sem unidade
    (error,) = errors(robot)
    assert error["where"] == "robot.bodies.0.mass" and "unidade" in error["message"]
    assert not error["message"].startswith("Value error")

    robot = yaml.safe_load(yaml.safe_dump(project["robot"]))
    robot["mounts"][0]["part"] = "inventada.bateria"
    assert (
        "não está na biblioteca" in errors(robot)[0]["message"]
        or "nao esta" in errors(robot)[0]["message"]
    )

    robot = yaml.safe_load(yaml.safe_dump(project["robot"]))
    robot["wires"] = robot["wires"][:-1]  # um motor sem driver
    assert errors(robot)[0]["where"] == "robot"

    robot = yaml.safe_load(yaml.safe_dump(project["robot"]))
    robot["bodies"][0]["geometry"] = {
        "shape": "mesh",
        "file": "../../segredo.stl",
        "file_unit": "mm",
    }
    assert "relativo" in errors(robot)[0]["message"]


def test_template_import_and_export(client, project):
    reply = client.post("/api/template/wheeled", json=SPEC)
    assert reply.status_code == 200
    robot = reply.json()["robot"]
    assert len(robot["bodies"]) == 5 and len(robot["wires"]) == 6
    assert (
        client.post(
            "/api/check", json={"robot": robot, "scenario": project["scenario"]}
        ).status_code
        == 200
    )
    bad = client.post("/api/template/wheeled", json={**SPEC, "track": "150 mm"})
    assert bad.status_code == 422 and "entram no chassi" in bad.json()["detail"][0]["message"]

    text = client.post("/api/export", json={"document": robot}).text
    assert yaml.safe_load(text) == robot
    assert client.post("/api/import", json={"text": text}).json()["document"] == robot
    assert client.post("/api/import", json={"text": "a: [1, 2"}).status_code == 422
    assert client.post("/api/import", json={"text": "so texto"}).status_code == 422


def test_verdict_matches_the_command_line(client, project, library):
    from bancada.io import load_mission
    from bancada.verdict import assess

    body = {**project, "samples": 200, "seed": 3}
    reply = client.post("/api/verdict", json=body)
    assert reply.status_code == 200
    data = reply.json()
    reference = assess(
        load_robot(EXAMPLE / "robo.yaml"),
        library,
        load_scenario(EXAMPLE / "rampa.yaml"),
        load_mission(EXAMPLE / "missao.yaml"),
        samples=200,
        seed=3,
        base_dir=EXAMPLE,
    )
    assert data["samples"] == 200 and len(data["verdicts"]) == len(reference.verdicts)
    for got, expected in zip(data["verdicts"], reference.verdicts, strict=True):
        assert got["test_id"] == expected.test_id and got["status"] == expected.status.value
        if expected.margin is not None:
            assert got["margin"] == pytest.approx(expected.margin)
    assert client.post("/api/verdict", json={**body, "samples": 1}).status_code == 422


def test_report_is_the_same_html_as_the_command_line(client, project):
    reply = client.post("/api/report", json={**project, "samples": 100})
    assert reply.status_code == 200
    assert (
        reply.headers["content-disposition"] == 'attachment; filename="relatorio-robo_4_rodas.html"'
    )
    assert reply.text.startswith("<!doctype html>") or reply.text.startswith("<!DOCTYPE html>")
    assert "robo_4_rodas" in reply.text and "Monte Carlo" in reply.text


# --- simulacao ao vivo ---


def simulate(client, message):
    frames, others = [], []
    with client.websocket_connect("/api/simulate") as ws:
        ws.send_json(message)
        while True:
            item = ws.receive_json()
            (frames if item["type"] == "frame" else others).append(item)
            if item["type"] in ("end", "error"):
                break
    return frames, others


def test_simulation_stream_matches_a_direct_run(client, project, library):
    message = {"robot": project["robot"], "scenario": project["scenario"], "duration": 1.5}
    frames, (start, end) = simulate(client, message)
    assert start["type"] == "start" and end["type"] == "end"
    assert start["motors"] == ["motor_de", "motor_dd", "motor_te", "motor_td"]
    assert start["scene"]["bodies"][0] == "chassi"
    assert start["frame_period"] == pytest.approx(1 / 60, rel=0.1)
    assert len(frames) == math.ceil(1.5 / start["frame_period"] - 1e-9)
    times = [f["t"] for f in frames]
    assert times[0] == 0 and times == sorted(times)
    assert all(len(f["poses"]) == 5 and len(f["motor_current"]) == 4 for f in frames)

    # A mesma simulacao, direto: o servidor nao tem fisica propria.
    compiled = compile_robot(
        load_robot(EXAMPLE / "robo.yaml"), library, load_scenario(EXAMPLE / "rampa.yaml")
    )
    trace = run(compiled, lambda t, w: np.full(4, min(t / 1.0, 1.0)), 1.5)
    step = round(start["frame_period"] / 0.001)
    for k in (0, len(frames) // 2, len(frames) - 1):
        frame, i = frames[k], k * step
        assert frame["t"] == pytest.approx(trace.time[i])
        assert frame["bus_voltage"] == pytest.approx(trace.bus_voltage[i], abs=1e-4)
        assert frame["battery_current"] == pytest.approx(trace.battery_current[i], abs=1e-4)
        assert frame["motor_current"] == pytest.approx(trace.motor_current[i], abs=1e-4)
        assert frame["poses"][0][:3] == pytest.approx(trace.position[i], abs=1e-4)
    assert end["summary"]["final_speed"] == pytest.approx(trace.uphill_velocity[-1], abs=1e-4)
    assert end["summary"]["upright"] is True
    # O motor real nao tem dados termicos: a temperatura vem vazia, nao inventada.
    assert frames[-1]["winding_temperature"] == [None] * 4
    assert any("térmicos" in note for note in end["notes"])
    # O robo andou para a frente.
    assert frames[-1]["poses"][0][0] > frames[0]["poses"][0][0] + 0.1


def test_simulation_errors_and_limits(client, project):
    robot = {**project["robot"], "wires": []}
    frames, (error,) = simulate(client, {"robot": robot, "scenario": project["scenario"]})
    assert not frames and error["type"] == "error" and error["errors"][0]["where"] == "robot"
    _, (error,) = simulate(client, {**project, "duration": 1e6})
    assert error["type"] == "error" and "duração" in error["errors"][0]["message"]
    _, (error,) = simulate(client, {"scenario": project["scenario"]})
    assert error["type"] == "error"


def test_simulation_stops_when_the_browser_leaves(client, project):
    with client.websocket_connect("/api/simulate") as ws:
        ws.send_json({"robot": project["robot"], "scenario": project["scenario"], "duration": 100})
        assert ws.receive_json()["type"] == "start"
        assert ws.receive_json()["type"] == "frame"
    # Saiu do bloco: a ligacao fechou. Se a simulacao de 100 s nao parasse, o
    # proximo pedido so responderia depois dela.
    assert client.get("/api/health").status_code == 200


def test_page_from_another_origin_cannot_start_a_simulation(client):
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/api/simulate", headers={"origin": "https://outro.site"}):
            pass


# ---------------------------------------------------------------- Fase 6B


def test_parts_carry_envelope_mounts_and_pins(client):
    parts = {p["id"]: p for p in client.get("/api/parts").json()}
    motor = parts["pololu.37d-12v-50-1-encoder"]["geometry"]
    assert [s["shape"] for s in motor["envelope"]] == ["cylinder", "cylinder", "cylinder"]
    assert {m["name"]: m["type"] for m in motor["mounts"]} == {
        "eixo": "eixo_d",
        "flange": "circulo_de_furos",
    }
    assert motor["envelope"][0]["diameter"] == pytest.approx(0.037)
    assert {p["name"] for p in motor["pins"]} >= {"M1", "M2", "ENC_A", "ENC_B"}
    # Modelo do fabricante sem licenca declarada: so o link, nunca o arquivo.
    assert motor["model"]["redistributable"] is False


def test_wiring_endpoint_reports_each_finding(client, project):
    reply = client.post("/api/wiring", json={"document": project["robot"]})
    assert reply.status_code == 200
    body = reply.json()
    assert [f["severity"] for f in body["findings"]] == ["aviso"] * 4  # 12,6 V em motor de 12 V
    assert len(body["wires"]) == 12

    robot = yaml.safe_load(yaml.safe_dump(project["robot"]))
    robot["wires"][0]["b"] = "bateria.NEG"
    rules = [
        f["rule"] for f in client.post("/api/wiring", json={"document": robot}).json()["findings"]
    ]
    assert "polaridade" in rules


def test_wiring_expand_turns_terminal_wires_into_pin_wires(client):
    v1 = yaml.safe_load(
        (Path(__file__).parent / "fixtures" / "robot" / "robo_4_rodas_v1.yaml").read_text("utf-8")
    )
    wires = client.post("/api/wiring/expand", json={"document": v1}).json()["wires"]
    assert len(wires) == 12 and wires[0] == {
        "id": "w1",
        "a": "driver_dianteiro.VIN",
        "b": "bateria.POS",
    }


def test_fit_endpoint_solves_or_says_why(client):
    src = {"source": {"note": "cota de projeto"}, "confidence": "estimado"}
    bracket = {
        "name": "flange",
        "type": "circulo_de_furos",
        "at": {"xyz": [0, 0, 30], "axis": [1, 0, 0], **src},
        "count": 6,
        "circle_diameter": {"value": 31, "unit": "mm", **src},
        "hole": "passante",
        "thread": "M3",
    }
    request = {
        "moving": {"part": "pololu.37d-12v-50-1-encoder", "name": "flange"},
        "fixed": {"point": bracket},
        "fixed_pose": {"xyz": ["10 mm", "0 mm", "0 mm"]},
    }
    solved = client.post("/api/fit", json=request).json()
    assert solved["ok"] and solved["positions"] == 6
    # A face da caixa de reducao encosta no ponto: origem do motor em (10, 0, 30) mm.
    assert solved["pose"]["xyz"] == pytest.approx([0.010, 0.0, 0.030], abs=1e-9)

    request["fixed"]["point"] = {**bracket, "count": 4}
    refused = client.post("/api/fit", json=request).json()
    assert not refused["ok"] and "6 furos" in refused["reason"]
