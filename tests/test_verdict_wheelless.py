"""Robo sem rodas nos vereditos, e base fixa no compilador e no laco."""

import numpy as np
import pytest

from bancada.io import load_mission, load_robot, load_scenario
from bancada.parts import load_library
from bancada.robot.compile import compile_robot
from bancada.robot.schema import Robot
from bancada.sim.run import run
from bancada.verdict import Mission, Status, assess
from bancada.verdict.crosscheck import simulate_nominal
from bancada.verdict.metrics import TESTS, Design, evaluate, wheelless_reason
from tests import vehicle
from tests.examples import EXAMPLES, ROOT

BAR = {"shape": "box", "size": ["200 mm", "20 mm", "20 mm"]}


def _pendulum(base: str = "fixed", geometry: dict = BAR, axis=(0, 1, 0)) -> Robot:
    """Um corpo raiz e uma barra acionada, com as pecas ficticias de tests/."""
    doc = vehicle.robot_dict()
    wheel_joint = doc["joints"][0]["name"]
    motor = next(m for m in doc["mounts"] if m.get("drives_joint") == wheel_joint)
    keep = {motor["name"]}
    mounts = [m for m in doc["mounts"] if "drives_joint" not in m or m["name"] in keep]
    names = {m["name"] for m in mounts}
    return Robot.model_validate(
        {
            "name": "pendulo",
            "base": base,
            "bodies": [
                {
                    "name": "suporte",
                    "geometry": {"shape": "box", "size": ["100 mm", "100 mm", "100 mm"]},
                    "pose": {"xyz": ["0 mm", "0 mm", "50 mm"]},
                    "mass": "1 kg",
                },
                {
                    "name": "barra",
                    "geometry": geometry,
                    "pose": {"xyz": ["0 mm", "100 mm", "300 mm"]},
                    "mass": "100 g",
                },
            ],
            "joints": [
                {
                    "name": wheel_joint,
                    "type": "hinge",
                    "parent": "suporte",
                    "child": "barra",
                    "axis": list(axis),
                }
            ],
            "mounts": [{**m, "body": "suporte"} for m in mounts],
            "wires": [
                w
                for w in doc["wires"]
                if w["a"].split(".")[0] in names and w["b"].split(".")[0] in names
            ],
        }
    )


def test_wheeled_robots_keep_the_vehicle_path():
    assert wheelless_reason(vehicle.robot(), vehicle.library()) is None
    real = load_library(ROOT / "parts").parts
    # Todo robo de examples/ fora os dois sem rodas, inclusive o robo_completo da
    # oficina, em que cada roda leva um cubo de eixo soldado.
    documents = sorted(EXAMPLES.glob("*/robo*.yaml"))
    assert len(documents) >= 6
    for path in documents:
        reason = wheelless_reason(load_robot(path), real)
        assert (reason is not None) == (path.parent.name in ("braco_de_mesa", "quadrupede")), path


def test_wheelless_reason_looks_at_the_structure_not_at_a_failure():
    library = vehicle.library()
    assert "presa ao mundo" in wheelless_reason(_pendulum("fixed"), library)
    # Raiz livre e a unica junta acionada gira uma caixa: nao e roda.
    assert "não anda sobre rodas" in wheelless_reason(_pendulum("free"), library)
    # Um cilindro girando em torno do proprio eixo e sem filhos pode ser roda.
    rod = {"shape": "cylinder", "radius": "20 mm", "length": "200 mm"}
    assert wheelless_reason(_pendulum("free", rod, (0, 0, 1)), library) is None
    # O mesmo cilindro girando de lado (como um elo de braco) nao e roda.
    assert wheelless_reason(_pendulum("free", rod, (0, 1, 0)), library) is not None


def test_fixed_base_has_no_free_joint_and_free_base_is_the_default():
    library, scenario = vehicle.library(), vehicle.ramp(0.8)
    fixed = compile_robot(_pendulum("fixed"), library, scenario)
    free = compile_robot(_pendulum("free"), library, scenario)
    assert fixed.fixed_base and not free.fixed_base
    assert (fixed.model.nq, free.model.nq) == (1, 8)
    assert Robot.model_fields["base"].default == "free"
    assert not compile_robot(vehicle.robot(), library, scenario).fixed_base


def test_run_works_on_a_fixed_base_and_reports_no_root_velocity():
    compiled = compile_robot(_pendulum("fixed"), vehicle.library(), vehicle.ramp(0.8))
    trace = run(compiled, lambda t, omega: np.array([0.5]), 0.2)
    # A barra gira; a raiz nao sai do lugar e nao tem velocidade.
    assert abs(trace.motor_speed[-1, 0]) > 0.1
    assert not trace.uphill_velocity.any()
    assert np.ptp(trace.position, axis=0).max() == 0.0


def test_wheelless_robot_gets_only_cost_and_mass_verdicts():
    library, scenario = vehicle.library(), vehicle.ramp(0.8)
    robot = _pendulum("fixed")
    mission = Mission.model_validate(
        {"name": "m", "min_speed": "0.1 m/s", "slope": "5 deg", "max_mass": "5 kg"}
    )
    metrics, _ = evaluate(Design(robot, library, scenario, mission))
    assert set(metrics) == {test_id for test_id, _ in TESTS}
    for test_id, metric in metrics.items():
        if test_id in ("custo", "peso"):
            continue
        # Nenhum numero de veiculo aparece: nem capacidade, nem exigencia.
        assert metric.capacity is None and metric.demand is None
        assert metric.reason
    compiled = compile_robot(robot, library, scenario)
    assert metrics["peso"].demand == pytest.approx(float(compiled.model.body_subtreemass[1]))
    assessment = assess(robot, library, scenario, mission, samples=5)
    by_id = {v.test_id: v for v in assessment.verdicts}
    assert by_id["locomocao.velocidade"].status is Status.NAO_AVALIADO
    assert "presa ao mundo" in by_id["locomocao.velocidade"].explanation
    assert by_id["peso"].status is Status.PASSA


def test_nominal_crosscheck_refuses_a_wheelless_robot():
    mission = Mission.model_validate({"name": "m"})
    with pytest.raises(ValueError, match="so existe para veiculo com rodas"):
        simulate_nominal(_pendulum("fixed"), vehicle.library(), vehicle.ramp(0.8), mission)


@pytest.mark.parametrize("example", ["crawler_inspecao", "nadador_inspecao"])
def test_inspection_robots_get_reasons_instead_of_an_error(example):
    """Motor num eixo so (crawler) ou em helice (nadador): sem veredito, com motivo."""
    folder = ROOT / "examples" / example
    library = load_library(ROOT / "parts").parts
    result = assess(
        load_robot(folder / "robo.yaml"),
        library,
        load_scenario(folder / "cano.yaml"),
        load_mission(folder / "missao.yaml"),
        samples=3,
        base_dir=folder,
        scenario_dir=folder,
    )
    by_id = {v.test_id: v for v in result.verdicts}
    speed = by_id["locomocao.velocidade"]
    assert speed.status is Status.NAO_AVALIADO and speed.capacity is None
    assert speed.explanation
    assert by_id["peso"].status is not Status.NAO_AVALIADO


@pytest.mark.parametrize(
    ("tracks", "reason"), [(False, "motor em um eixo só"), (True, "anda sobre esteiras")]
)
def test_single_driven_axle_or_tracks_on_a_ramp_says_why(tracks, reason):
    folder = ROOT / "examples" / "crawler_inspecao"
    ramp = ROOT / "examples" / "robo_4_rodas"
    robot = load_robot(folder / "robo.yaml")
    design = Design(
        robot if tracks else robot.model_copy(update={"tracks": []}),
        load_library(ROOT / "parts").parts,
        load_scenario(ramp / "rampa.yaml"),
        load_mission(folder / "missao.yaml"),
        folder,
        ramp,
    )
    metrics, _ = evaluate(design)
    assert reason in metrics["locomocao.velocidade"].reason
