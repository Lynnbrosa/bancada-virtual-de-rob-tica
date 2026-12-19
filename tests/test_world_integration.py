"""Fase 7: mundos e fluidos ligados ao compilador e ao laco de simulacao."""

from pathlib import Path

import numpy as np
import pytest

from bancada.io import load_scenario
from bancada.physics.fluid import FluidError
from bancada.report.html import _sim_section
from bancada.robot.compile import CompileError, build_mjcf, compile_robot
from bancada.robot.schema import Robot
from bancada.scenario.schema import Pipe, Scenario
from bancada.sim.run import run
from bancada.verdict.crosscheck import SimCheck
from tests import vehicle
from tests.test_compile import _write_box_stl

WORLDS = Path(__file__).parent / "fixtures" / "worlds"


def q(value, unit="dimensionless"):
    return {
        "value": value,
        "unit": unit,
        "source": {"note": "valor escolhido para o teste"},
        "confidence": "estimado",
    }


def half_duty(t, omega):
    return np.full(4, 0.5)


def water_scenario() -> Scenario:
    return Scenario.model_validate(
        {
            "name": "tanque",
            "world": {
                "type": "water",
                "friction": q(0.5),
                "level": "0.5 m",
                "density": q(1000, "kg/m^3"),
            },
        }
    )


def test_plane_and_ramp_mjcf_keep_the_ground_line_of_before_the_switch():
    # A linha do chao, congelada de antes de compile.py passar a usar world_mjcf.
    plane = Scenario.model_validate({"name": "p", "world": {"type": "plane", "friction": q(0.7)}})
    xml = build_mjcf(vehicle.robot("1 kg"), vehicle.library(), plane).splitlines()
    start = xml.index("  <worldbody>")
    assert xml[start + 1] == (
        '    <geom name="ground" type="plane" size="5 5 0.1" quat="1 0 0 0" '
        'condim="3" friction="0.7 0.005 0.0001"/>'
    )
    assert xml[start + 2].startswith('    <body name="chassi" pos="0 0 0.056" ')
    assert xml[xml.index("  <asset>") + 1] == "  </asset>"
    ramp = build_mjcf(
        vehicle.robot("1 kg"), vehicle.library(), vehicle.ramp(0.8, angle="20 deg")
    ).splitlines()
    assert ramp[ramp.index("  <worldbody>") + 1] == (
        '    <geom name="ground" type="plane" size="10 2 0.1" '
        'quat="0.984807753 0 -0.173648178 0" condim="3" friction="0.8 0.005 0.0001"/>'
    )
    # Nada entra depois do robo num mundo sem objetos.
    assert ramp[ramp.index("  </worldbody>") - 1] == "    </body>"
    compiled = compile_robot(vehicle.robot("1 kg"), vehicle.library(), plane)
    assert compiled.world is not None and not compiled.world.approximate


@pytest.mark.parametrize("path", sorted(WORLDS.glob("*.yaml")), ids=lambda p: p.stem)
def test_robot_runs_two_seconds_in_every_fixture_world(path):
    scenario = load_scenario(path)
    if isinstance(scenario.world, Pipe):
        # O robo de teste (330 mm de largura) nao cabe no cano de 300 mm do arquivo.
        with pytest.raises(CompileError, match="não cabe"):
            compile_robot(vehicle.robot("1 kg"), vehicle.library(), scenario)
        wide = scenario.world.model_copy(update={"inner_diameter": 1.0})
        scenario = scenario.model_copy(update={"world": wide})
    compiled = compile_robot(
        vehicle.robot("1 kg"), vehicle.library(), scenario, scenario_dir=path.parent
    )
    trace = run(compiled, half_duty, 2.0)
    assert np.isfinite(trace.position).all() and np.isfinite(trace.bus_voltage).all()
    # Continua de pe e nao atravessou o piso nem saiu voando.
    assert trace.up_alignment[-1] > 0.9
    assert np.abs(trace.position[-1]).max() < 5.0
    world = scenario.world
    soft = world.type in ("sand", "mud")
    assert trace.flags["world_approximate"] is soft
    assert trace.flags["fluid_drag_limited"] is False
    assert any("não validado" in n for n in trace.notes) is soft
    has_fluid = world.type in ("water", "wind") or bool(
        getattr(world, "water", None) or getattr(world, "wind", None)
    )
    assert any("forças de fluido" in n for n in trace.notes) is has_fluid
    if world.type == "water":
        # Fluido aplicado de fato: o robo de teste (1,82 kg, chassi de 2,7 L) flutua
        # perto da superficie em vez de ficar no fundo a z = 0,055.
        assert trace.position[-1][2] > world.level - 0.06
    if world.type == "wind":
        # Vento de 8 m/s em +y: forca lateral aplicada (o atrito segura o robo).
        assert any("coeficiente de arrasto de tabela" in n for n in trace.notes)


def test_scan_file_is_resolved_from_the_scenario_folder(tmp_path):
    scenario = load_scenario(WORLDS / "varredura.yaml")
    # Sem a pasta do cenario o arquivo e procurado na pasta do robo e nao existe.
    with pytest.raises((CompileError, FileNotFoundError)):
        compile_robot(vehicle.robot("1 kg"), vehicle.library(), scenario, base_dir=tmp_path)
    compiled = compile_robot(
        vehicle.robot("1 kg"), vehicle.library(), scenario, base_dir=tmp_path, scenario_dir=WORLDS
    )
    assert compiled.world.heights is not None


def test_loose_objects_come_after_the_robot_in_the_compiled_model():
    scenario = load_scenario(WORLDS / "arena.yaml")
    compiled = compile_robot(vehicle.robot("1 kg"), vehicle.library(), scenario)
    model = compiled.model
    assert model.body("chassi").id == 1
    assert model.jnt_qposadr[model.body("chassi").jntadr[0]] == 0
    assert model.body("objeto_caixa").id > model.body("roda_rr").id


def _mesh_robot(tmp_path, **chassis) -> Robot:
    _write_box_stl(tmp_path / "chassi.stl", 300, 180, 50)
    data = vehicle.robot_dict()
    data["bodies"][0]["geometry"] = {"shape": "mesh", "file": "chassi.stl", "file_unit": "mm"}
    data["bodies"][0].update(chassis)
    return Robot.model_validate(data)


def test_mesh_body_in_water_needs_a_drag_coefficient_with_source(tmp_path):
    scenario = water_scenario()
    compiled = compile_robot(_mesh_robot(tmp_path), vehicle.library(), scenario, base_dir=tmp_path)
    with pytest.raises(FluidError, match=r"corpo 'chassi'.*coeficiente de arrasto"):
        run(compiled, half_duty, 0.01)
    # No seco o mesmo robo roda: a exigencia so existe com fluido.
    dry = compile_robot(
        _mesh_robot(tmp_path), vehicle.library(), vehicle.ramp(0.8), base_dir=tmp_path
    )
    run(dry, half_duty, 0.01)
    # Com o Cd do corpo (Quantity, com fonte) roda e flutua.
    robot = _mesh_robot(tmp_path, drag_coefficient=q(1.1), reference_area=q(150, "cm^2"))
    compiled = compile_robot(robot, vehicle.library(), scenario, base_dir=tmp_path)
    trace = run(compiled, half_duty, 2.0)
    assert trace.position[-1][2] > 0.44
    with pytest.raises(ValueError):
        _mesh_robot(tmp_path, drag_coefficient=1.1)  # numero sem fonte e recusado


def test_workshop_solid_body_in_water_needs_a_drag_coefficient():
    pytest.importorskip("build123d", exc_type=ImportError)
    from tests.test_solid_body import plate, robot_with

    scenario = water_scenario()
    robot = robot_with(plate(False), bare=False)
    compiled = compile_robot(robot, vehicle.library(), scenario)
    with pytest.raises(FluidError, match=r"corpo 'chassi'.*coeficiente de arrasto"):
        run(compiled, half_duty, 0.01)
    robot = robot_with(plate(False), bare=False, drag_coefficient=q(1.1))
    compiled = compile_robot(robot, vehicle.library(), scenario)
    trace = run(compiled, half_duty, 0.5)
    assert np.isfinite(trace.position).all()


def test_new_flags_appear_in_the_html_report():
    def section(**flags):
        zero = np.zeros(2)
        return _sim_section(
            SimCheck(
                slope=0.0,
                climbed=True,
                rows=[],
                ramp_up_time=0.5,
                time=np.array([0.0, 1.0]),
                speed=zero,
                bus_voltage=zero,
                motor_current=zero,
                flags=flags,
            )
        )

    html = section(world_approximate=True, fluid_drag_limited=True)
    assert "modelo aproximado, não validado contra ensaio" in html
    assert "arrasto do fluido foi limitado" in html
    quiet = section(world_approximate=False, fluid_drag_limited=False)
    assert "modelo aproximado" not in quiet and "arrasto do fluido" not in quiet
    # Flag que o relatorio ainda nao conhece aparece pelo nome, em vez de quebrar.
    assert "flag_nova" in section(flag_nova=True)
