"""O exemplo do crawler de tubulacao: compila com as pecas reais da biblioteca e
roda no cano alagado com lama, pela simulacao completa."""

from pathlib import Path

import numpy as np
import pytest

from bancada.io import load_mission, load_robot, load_scenario
from bancada.parts import load_library
from bancada.robot.compile import compile_robot
from bancada.scenario.schema import Pipe
from bancada.scenario.worlds import pipe_wall_height
from bancada.sim.run import run

ROOT = Path(__file__).parent.parent
EXAMPLE = ROOT / "examples" / "crawler_tubulacao"


@pytest.fixture(scope="module")
def compiled():
    report = load_library(ROOT / "parts")
    assert report.ok, report.errors
    robot = load_robot(EXAMPLE / "robo.yaml")
    scenario = load_scenario(EXAMPLE / "cano.yaml")
    load_mission(EXAMPLE / "missao.yaml")
    # So pecas reais da biblioteca (nenhuma ficticia de tests/fixtures).
    assert {m.part for m in robot.mounts} <= set(report.parts)
    return compile_robot(robot, report.parts, scenario, base_dir=EXAMPLE, scenario_dir=EXAMPLE)


def test_crawler_compiles_inside_the_flooded_muddy_pipe(compiled):
    world = compiled.scenario.world
    assert isinstance(world, Pipe) and world.water is not None
    assert world.rolling_resistance is not None
    assert len(compiled.motors) == 4
    # Parede com os ajustes de lama: prioridade do terreno e rolamento de 3 mm.
    wall = compiled.model.geom("pipe_0")
    assert wall.priority[0] == 1 and wall.condim[0] == 6
    assert wall.friction == pytest.approx([0.3, 0.005, 0.003])
    # Nasce apoiado na parede curva, nao dentro dela: 127 mm de meia largura
    # (conservadora: centro da roda a 92 mm mais o raio de 35 mm) num cano de 400 mm.
    assert compiled.world.origin[2] == pytest.approx(pipe_wall_height(0.4, 0.127))
    assert compiled.world.approximate


def test_crawler_drives_two_seconds_with_water_and_mud_applied(compiled):
    trace = run(compiled, lambda t, omega: np.full(4, 0.5), 2.0)
    assert np.isfinite(trace.position).all()
    # Andou para a frente dentro do cano, de pe.
    assert 0.3 < trace.position[-1][0] < 1.5
    assert trace.up_alignment.min() > 0.95
    radial = np.hypot(trace.position[:, 1], trace.position[:, 2] - 0.2)
    assert radial.max() < 0.2
    assert trace.uphill_velocity[-1] > 0.1
    # O resultado sai marcado como aproximado, com os avisos de fluido e de lama.
    assert trace.flags["world_approximate"] is True
    assert trace.flags["fluid_drag_limited"] is False
    for text in ("forças de fluido", "lama no cano", "placas planas"):
        assert any(text in note for note in trace.notes)


def test_water_and_mud_change_the_result(compiled):
    # Mesmo robo no mesmo cano, seco e sem lama: anda mais rapido e gasta menos.
    # Confere que agua e lama estao de fato no laco, nao so no arquivo.
    world = compiled.scenario.world.model_copy(update={"water": None, "rolling_resistance": None})
    dry_scenario = compiled.scenario.model_copy(update={"world": world})
    report = load_library(ROOT / "parts")
    dry = compile_robot(compiled.robot, report.parts, dry_scenario, base_dir=EXAMPLE)
    duty = lambda t, omega: np.full(4, 0.5)  # noqa: E731
    wet_trace = run(compiled, duty, 2.0)
    dry_trace = run(dry, duty, 2.0)
    assert dry_trace.flags["world_approximate"] is False
    assert dry_trace.uphill_velocity[-1] > wet_trace.uphill_velocity[-1]
    assert dry_trace.battery_current[-1] < wet_trace.battery_current[-1]


def test_floor_models_give_no_verdict_inside_the_pipe():
    """Os modelos analiticos dos vereditos supoem piso plano ou rampa seca: no cano
    so custo e peso, que vem da lista de materiais, recebem veredito."""
    from bancada.verdict.run import FLOOR_INDEPENDENT, assess
    from bancada.verdict.schema import Status

    report = load_library(ROOT / "parts")
    result = assess(
        load_robot(EXAMPLE / "robo.yaml"),
        report.parts,
        load_scenario(EXAMPLE / "cano.yaml"),
        load_mission(EXAMPLE / "missao.yaml"),
        samples=4,
        base_dir=EXAMPLE,
    )
    for v in result.verdicts:
        if v.test_id not in FLOOR_INDEPENDENT:
            assert v.status is Status.NAO_AVALIADO, v.test_id
            assert "pipe" in v.explanation
