"""Multidao (verdict/crowd.py e WS /api/crowd): o sorteio, a classificacao dos desfechos
e a conferencia contra a conta analitica, copia a copia. Roda em CPU com poucas copias;
com GPU a mesma corrida e repetida nela."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from bancada.parts.library import load_library
from bancada.physics.batch import gpu_available
from bancada.robot.compile import compile_robot
from bancada.robot.schema import Robot
from bancada.scenario.schema import Scenario
from bancada.sim.run import run
from bancada.verdict import crowd as c
from bancada.verdict import sampling

ROOT = Path(__file__).parent.parent
EXAMPLE = ROOT / "examples" / "robo_4_rodas"
ENGINES = [
    "mujoco",
    pytest.param("warp", marks=pytest.mark.skipif(not gpu_available(), reason="sem GPU CUDA")),
]


def read(name: str) -> dict:
    return yaml.safe_load((EXAMPLE / name).read_text(encoding="utf-8"))


STEEP = read("rampa.yaml")
STEEP["world"] = {**STEEP["world"], "angle": "85 deg"}


@pytest.fixture(scope="module")
def project():
    library = load_library(ROOT / "parts").parts
    return (
        Robot.model_validate(read("robo.yaml")),
        library,
        Scenario.model_validate(read("rampa.yaml")),
    )


def crowd_at(project, degrees: float, copies: int = 24, seed: int = 3) -> c.Crowd:
    robot, library, scenario = project
    return c.prepare(robot, library, c.on_slope(scenario, math.radians(degrees)), copies, seed)


def race(crowd, engine, **kwargs):
    kwargs = {"duration": 5.0, "goal": 0.5, **kwargs}
    r = c.Race(crowd, engine=engine, **kwargs)
    frames = list(r.frames())
    return r, frames, r.finish()


@pytest.mark.parametrize("engine", ENGINES)
def test_each_copy_agrees_with_the_paper_calculation(project, engine):
    # 33 graus fica perto do limite de tracao nominal (atan 0,7 = 35 graus): parte das
    # copias sobe e parte patina, e a conta analitica tem que dizer quais.
    crowd = crowd_at(project, 33.0)
    _, _, outcome = race(crowd, engine)
    assert 0.2 < outcome.share < 0.95
    assert outcome.agreement >= 23 / 24
    assert set(outcome.counts) <= {c.ARRIVED, c.SLIPPED, c.SLOW, c.TIPPED}
    assert outcome.causes[0][0].key == ("cenario", "friction")
    # A curva de chance por inclinacao sai dos limites: no angulo da corrida ela e a
    # propria fracao da conta analitica.
    assert (outcome.limits[1:] > math.radians(33.0)).mean() == outcome.analytic_share


def test_friction_threshold_is_the_tangent_of_the_slope(project):
    # Tracao nas quatro rodas: sobe quem tem atrito maior que tan(inclinacao).
    crowd = crowd_at(project, 33.0)
    _, _, outcome = race(crowd, "mujoco")
    column = [p.key for p in crowd.params].index(("cenario", "friction"))
    nominal = crowd.nominal.friction
    friction = nominal * crowd.factors[:, column]
    climbs = np.isin(outcome.outcomes, (c.ARRIVED, c.SLOW))
    clear = np.abs(friction / math.tan(math.radians(33.0)) - 1) > 0.02
    assert clear.sum() > 15
    assert (climbs == (friction > math.tan(math.radians(33.0))))[clear].all()


def test_nominal_world_is_the_reference_simulation(project):
    crowd = crowd_at(project, 15.0, copies=16)
    r, frames, _ = race(crowd, "mujoco", duration=2.0)
    robot, library, scenario = project
    compiled = compile_robot(robot, library, c.on_slope(scenario, math.radians(15.0)))
    motors = len(compiled.motors)

    def controller(t, omega):  # o lote segura o comando entre duas leituras
        return np.full(motors, min(math.floor(t / r.period + 1e-9) * r.period / c.RAMP_UP_TIME, 1))

    trace = run(compiled, controller, len(frames) * r.period)
    reference = float((trace.position[-1] - trace.position[0]) @ compiled.uphill)
    assert frames[-1].distance[0] == pytest.approx(reference, rel=5e-3)


def test_outcomes_without_drama(project):
    crowd = crowd_at(project, 0.0, copies=16)
    _, frames, outcome = race(crowd, "mujoco", duration=3.0)
    assert outcome.share == 1.0 and outcome.causes == [] and outcome.counts == {c.ARRIVED: 16}
    assert np.nanmax(outcome.arrival) <= 3.0
    assert frames[0].poses.shape == (17, 5, 7) and frames[0].poses.dtype == np.float32
    # A pose desenhada e a mesma posicao que da a distancia, um passo de fisica atras.
    moved = (frames[-1].poses[:, 0, :3] - frames[0].poses[:, 0, :3]) @ crowd.nominal.uphill
    assert moved == pytest.approx(frames[-1].distance - frames[0].distance, abs=5e-3)
    # Sem comando ninguem anda, e ninguem e dado como tombado ou patinando.
    _, _, idle = race(crowd, "mujoco", duration=1.5, throttle=0.0)
    assert idle.counts == {c.STALLED: 16} and idle.agreement is None


def test_wheel_mounted_backwards_is_refused(project):
    # O robo andaria para tras e sairia como "patinou", com a conta analitica dizendo que sobe.
    robot, library, scenario = project
    joints = [j.model_copy(update={"axis": tuple(-a for a in j.axis)}) for j in robot.joints[:2]]
    turned = robot.model_copy(update={"joints": [*joints, *robot.joints[2:]]})
    with pytest.raises(c.CrowdError, match="eixo da junta"):
        c.prepare(turned, library, scenario, 16, 1)


@pytest.mark.parametrize("what", ["hélice", "esteira", "água"])
def test_what_the_batch_does_not_compute_is_refused(what):
    from bancada.physics import batch
    from tests import vehicle

    scenario = vehicle.ramp(0.5)
    doc = vehicle.robot_dict()
    if what == "esteira":
        doc["tracks"] = [
            {"name": s, "wheels": [f"roda_f{s}", f"roda_r{s}"], "belt_mass": "60 g"} for s in "lr"
        ]
    robot = Robot.model_validate(doc)
    compiled = compile_robot(robot, vehicle.library(), scenario)
    if what == "hélice":
        body = robot.bodies[1].model_copy(update={"propeller": object()})
        bodies = [robot.bodies[0], body, *robot.bodies[2:]]
        compiled = dataclasses.replace(compiled, robot=robot.model_copy(update={"bodies": bodies}))
    if what == "água":
        world = scenario.world.model_copy(update={"water": object()})
        compiled = dataclasses.replace(
            compiled, scenario=scenario.model_copy(update={"world": world})
        )
    with pytest.raises(batch.BatchError, match=what):
        batch.BatchSim(compiled, batch.WorldParams.nominal(compiled, 2), engine="mujoco")
    if what == "esteira":
        with pytest.raises(c.CrowdError, match=what):
            c.prepare(robot, vehicle.library(), scenario, 4, 1)


def test_limits_of_the_model_are_told(project):
    from bancada.sim.run import model_notes

    crowd = crowd_at(project, 10.0, copies=16)
    _, _, outcome = race(crowd, "mujoco", duration=1.5)
    assert model_notes(crowd.nominal) and set(model_notes(crowd.nominal)) <= set(outcome.notes)
    with pytest.raises(c.CrowdError, match="pelo menos"):
        c.Race(crowd, duration=1.0, goal=0.5, engine="mujoco")


def test_curve_is_hidden_when_simulation_and_paper_disagree(project, monkeypatch):
    crowd = crowd_at(project, 10.0, copies=16)
    monkeypatch.setattr(c, "max_incline", lambda case: type("L", (), {"angle": 0.0}))
    _, _, outcome = race(crowd, "mujoco", duration=1.5)
    assert outcome.agreement < c.MIN_AGREEMENT and outcome.limits is None
    assert any("discorda" in n for n in outcome.notes)


def test_same_seed_same_crowd(project):
    a, b = crowd_at(project, 33.0, 16), crowd_at(project, 33.0, 16)
    assert np.array_equal(a.factors, b.factors) and (a.factors[0] == 1).all()
    params = sampling.parameters(*project)
    assert [p.key for p in a.params] == [p.key for p in params]
    masses = {round(float(x.model.body_mass.sum()), 9) for x in a.compiled}
    assert len(masses) == 17  # a massa das pecas tambem foi sorteada


def test_wilson_interval_against_published_values():
    # Newcombe (1998), tabela I, metodo de Wilson: 81/263 da 0,2553 a 0,3662 e 0/20 da 0 a 0,1611.
    assert c.wilson(81, 263) == pytest.approx((0.2553, 0.3662), abs=1e-4)
    assert c.wilson(0, 20) == pytest.approx((0.0, 0.1611), abs=1e-4)


class TestServer:
    @pytest.fixture(scope="class")
    def client(self):
        from fastapi.testclient import TestClient

        from bancada.server.app import create_app

        return TestClient(create_app(ROOT / "parts", ROOT / "examples"))

    def request(self, **changes) -> dict:
        base = {"robot": read("robo.yaml"), "scenario": read("rampa.yaml"), "worlds": 16}
        return {**base, "duration": 1.5, "goal": 0.05, "angle_deg": 10, "seed": 1, **changes}

    def test_stream(self, client):
        with client.websocket_connect("/api/crowd") as ws:
            ws.send_json(self.request())
            while (message := ws.receive_json())["type"] == "progress":
                assert 0 < message["done"] <= message["total"] == 17
            assert message["type"] == "start" and message["worlds"] == 17
            assert message["angle_deg"] == pytest.approx(10, abs=1e-3)
            assert np.dot(message["uphill"], message["lateral"]) == pytest.approx(0, abs=1e-9)
            assert np.shape(message["factors"]) == (17, len(message["parameters"]))
            # 250 mm de chassi e 220 mm de bitola: a caixa nao pode ser menor que isso.
            assert message["size"][0] >= 0.25 and message["size"][1] >= 0.22
            count = round(1.5 / message["frame_period"])
            frames = []
            for _ in range(count + 1):
                raw = ws.receive()
                if raw.get("bytes") is None:
                    break
                frames.append(np.frombuffer(raw["bytes"], dtype="<f4"))
            assert abs(len(frames) - count) <= 1
            assert all(len(f) == 1 + 17 * 5 * 7 + 3 * 17 for f in frames)
            assert np.all(np.diff([f[0] for f in frames]) > 0)
            import json

            end = json.loads(raw["text"]) if raw.get("text") else ws.receive_json()
        assert end["type"] == "end" and len(end["outcomes"]) == 17
        assert sum(end["counts"].values()) == 16
        assert len(end["analytic"]["limits_deg"]) == 17

    @pytest.mark.parametrize(
        ("changes", "text"),
        [
            ({"worlds": 5000}, "quantidade de cópias"),
            ({"angle_deg": 80}, "inclinação"),
            ({"goal": float("nan")}, "meta"),
            ({"seed": -1}, "semente"),
            ({"duration": None}, "duração"),
            ({"angle_deg": None, "scenario": STEEP}, "inclinação do cenário"),
            ({"robot": {"name": "vazio"}}, ""),
        ],
    )
    def test_refusals(self, client, changes, text):
        with client.websocket_connect("/api/crowd") as ws:
            ws.send_json(self.request(**changes))
            message = ws.receive_json()
        assert message["type"] == "error" and text in str(message["errors"])

    def test_other_origin_is_refused(self, client):
        from starlette.websockets import WebSocketDisconnect

        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect("/api/crowd", headers={"origin": "http://outro.exemplo"}),
        ):
            pass
