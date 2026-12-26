"""Exemplo robo_4_rodas_oficina: o robo_4_rodas com o chassi feito na oficina.

O desenho nao pode mudar os numeros: mesmas pecas, mesmos fios, mesmas massas, e a
inclinacao maxima e os vereditos a menos de 1% dos do robo_4_rodas. So tombamento e
patinagem podem ir ate 5%: dependem da altura do centro de massa, que a placa sobe.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

pytest.importorskip("build123d")

from bancada.analytic import max_incline
from bancada.io import load_mission, load_robot, load_scenario
from bancada.parts import load_library
from bancada.robot.compile import compile_robot, rotation_from_rpy
from bancada.robot.fit import Frame, mate_error, mount_frame
from bancada.robot.schema import Solid
from bancada.sim.incline import max_incline_sim, vehicle_case
from bancada.verdict import assess

ROOT = Path(__file__).parent.parent
BASE = ROOT / "examples" / "robo_4_rodas"
SHOP = ROOT / "examples" / "robo_4_rodas_oficina"
TOLERANCE = 0.01
HEIGHT_TOLERANCE = 0.05
HEIGHT_DEPENDENT = {"locomocao.patinagem", "estabilidade.tombamento"}
# Amostras do Monte Carlo neste teste. Cada amostra recompila o robo, e o exemplo
# novo reconstroi a placa a cada compilacao; 40 bastam para comparar os dois com a
# mesma semente.
SAMPLES = 40


@pytest.fixture(scope="module")
def library():
    report = load_library(ROOT / "parts")
    assert report.ok
    return report.parts


@pytest.fixture(scope="module")
def robots():
    return load_robot(BASE / "robo.yaml"), load_robot(SHOP / "robo.yaml")


@pytest.fixture(scope="module")
def compiled(robots, library):
    scenario = load_scenario(SHOP / "rampa.yaml")
    return (
        compile_robot(robots[0], library, scenario, base_dir=BASE),
        compile_robot(robots[1], library, scenario, base_dir=SHOP),
    )


def generator():
    spec = importlib.util.spec_from_file_location("gerar_oficina", SHOP / "gerar.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_files_on_disk_are_what_the_generator_writes():
    for name, text in generator().documents().items():
        assert (SHOP / name).read_text(encoding="utf-8") == text, name


def test_scenario_mission_and_control_are_the_same_files():
    for name in ("rampa.yaml", "missao.yaml", "controle.yaml"):
        assert (SHOP / name).read_bytes() == (BASE / name).read_bytes(), name


def test_same_parts_wires_wheels_and_masses(robots):
    base, shop = robots
    assert [(m.name, m.part, m.body, m.drives_joint) for m in shop.mounts] == [
        (m.name, m.part, m.body, m.drives_joint) for m in base.mounts
    ]
    assert shop.wires == base.wires
    assert shop.joints == base.joints
    assert [(b.name, b.mass) for b in shop.bodies] == [(b.name, b.mass) for b in base.bodies]
    wheels = lambda robot: [b for b in robot.bodies if b.name != "chassi"]  # noqa: E731
    assert wheels(shop) == wheels(base)
    chassis = next(b for b in shop.bodies if b.name == "chassi")
    assert isinstance(chassis.geometry, Solid)
    assert chassis.geometry.piece in shop.pieces


def test_mass_and_centre_of_mass(robots, compiled, library):
    base, shop = (vehicle_case(c) for c in compiled)
    assert shop.mass == pytest.approx(base.mass, rel=1e-9)
    assert shop.wheelbase == pytest.approx(base.wheelbase, rel=1e-9)
    assert shop.wheel_radius == base.wheel_radius
    assert shop.com_from_rear == pytest.approx(base.com_from_rear, abs=1e-6)
    # A altura do centro de massa e o unico numero que a geometria nova mexe: a
    # placa fica acima dos motores e a bateria embaixo dela. A mao: a placa de 4 mm
    # apoiada em 61,5 mm tem centro em 63,5 mm, contra 50 mm da caixa; as pecas
    # descem ou sobem o que a pose delas muda (motores no mesmo lugar).
    box, plate = (next(b for b in r.bodies if b.name == "chassi") for r in robots)
    moment = plate.mass * (0.0615 + 0.002) - box.mass * box.pose.xyz[2]
    for mine, theirs in zip(robots[1].mounts, robots[0].mounts, strict=True):
        assert mine.pose.rpy == theirs.pose.rpy
        moment += library[mine.part].mass.si * (mine.pose.xyz[2] - theirs.pose.xyz[2])
    assert shop.com_height - base.com_height == pytest.approx(moment / base.mass, abs=1e-5)
    assert shop.com_height - base.com_height == pytest.approx(3.84e-3, abs=1e-5)


def test_only_the_wheels_touch_the_ground(compiled):
    model = compiled[1].model
    data = mujoco.MjData(model)
    for _ in range(1500):
        mujoco.mj_step(model, data)
    name = lambda geom: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom)  # noqa: E731
    pairs = {(name(c.geom1), name(c.geom2)) for c in data.contact[: data.ncon]}
    assert pairs == {("ground", f"roda_{tag}") for tag in ("de", "dd", "te", "td")}


def test_max_incline_matches_the_box_robot(robots, compiled, library):
    scenario = load_scenario(SHOP / "rampa.yaml")
    analytic = [max_incline(vehicle_case(c)) for c in compiled]
    assert analytic[1].binding == analytic[0].binding
    assert analytic[1].angle == pytest.approx(analytic[0].angle, rel=TOLERANCE)
    assert analytic[1].tipping_angle == pytest.approx(
        analytic[0].tipping_angle, rel=HEIGHT_TOLERANCE
    )
    simulated = [
        max_incline_sim(
            robot,
            library,
            scenario,
            lo=0.8 * limits.angle,
            hi=min(1.2 * limits.angle, math.radians(89)),
            tolerance=math.radians(0.1),
            base_dir=base_dir,
        )
        for robot, limits, base_dir in zip(robots, analytic, (BASE, SHOP), strict=True)
    ]
    assert simulated[1] == pytest.approx(simulated[0], rel=TOLERANCE)


def test_verdicts_match_the_box_robot(robots, library):
    scenario = load_scenario(SHOP / "rampa.yaml")
    mission = load_mission(SHOP / "missao.yaml")
    base, shop = (
        assess(robot, library, scenario, mission, samples=SAMPLES, seed=0, base_dir=base_dir)
        for robot, base_dir in zip(robots, (BASE, SHOP), strict=True)
    )
    assert [v.test_id for v in shop.verdicts] == [v.test_id for v in base.verdicts]
    assert shop.discarded == base.discarded
    for mine, theirs in zip(shop.verdicts, base.verdicts, strict=True):
        assert mine.status == theirs.status, mine.test_id
        assert mine.bottleneck_part_id == theirs.bottleneck_part_id, mine.test_id
        rel = HEIGHT_TOLERANCE if mine.test_id in HEIGHT_DEPENDENT else TOLERANCE
        for field in ("capacity", "demand", "margin", "margin_p05", "margin_p95", "pass_fraction"):
            a, b = getattr(mine, field), getattr(theirs, field)
            if a is None or b is None:
                assert a == b, (mine.test_id, field)
            else:
                assert a == pytest.approx(b, rel=rel, abs=1e-12), (mine.test_id, field)


def test_full_document_is_valid_and_keeps_the_totals(library):
    """robo_completo.yaml so e lido aqui: compilar leva minutos (CoACD sem cache)."""
    full = load_robot(SHOP / "robo_completo.yaml")
    grams = lambda names: sum(b.mass for b in full.bodies if b.name.startswith(names))  # noqa: E731
    assert grams(("chassi", "suporte_")) == pytest.approx(0.600, abs=1e-6)
    for tag in ("de", "dd", "te", "td"):
        assert grams((f"roda_{tag}", f"cubo_{tag}")) == pytest.approx(0.030, abs=1e-6)
    welded = {j.child for j in full.joints if j.type == "fixed"}
    assert welded == {b.name for b in full.bodies if b.name.startswith(("suporte_", "cubo_"))}
    assert set(full.pieces) == {"placa_chassi", "suporte_motor", "cubo_d"}
    raw = yaml.safe_load((SHOP / "robo_completo.yaml").read_text(encoding="utf-8"))
    assert (
        raw["mounts"] == yaml.safe_load((SHOP / "robo.yaml").read_text(encoding="utf-8"))["mounts"]
    )


def _frame(pose) -> Frame:
    return Frame(rotation_from_rpy(pose.rpy), np.array(pose.xyz))


def _point(owner, name: str):
    return next(m for m in owner.mounts if m.name == name)


def test_full_document_poses_are_real_fits(library):
    """Suporte na flange do motor, cubo no eixo, base do suporte na face de baixo da
    placa e roda apoiada na flange do cubo: conferido nas poses gravadas, com
    `fit.mate_error`. As poses saem arredondadas a 1e-4 mm e 1e-4 grau."""
    full = load_robot(SHOP / "robo_completo.yaml")
    bodies = {b.name: b for b in full.bodies}
    mounts = {m.name: m for m in full.mounts}
    bracket, hub, plate = (full.pieces[n] for n in ("suporte_motor", "cubo_d", "placa_chassi"))
    plate_at = _frame(bodies["chassi"].pose)
    for tag in ("de", "dd", "te", "td"):
        motor = library[mounts[f"motor_{tag}"].part]
        motor_at = _frame(mounts[f"motor_{tag}"].pose)
        bracket_at = _frame(bodies[f"suporte_{tag}"].pose)
        hub_at = _frame(bodies[f"cubo_{tag}"].pose)
        wheel = bodies[f"roda_{tag}"]
        wheel_at = _frame(wheel.pose)

        for moving, fixed, at in (
            (_point(bracket, "flange"), _point(motor, "flange"), bracket_at),
            (_point(hub, "furo"), _point(motor, "eixo"), hub_at),
        ):
            distance, angle = mate_error(moving, fixed, at, motor_at)
            assert distance < 1e-6, (tag, moving.name)
            assert angle < 1e-5, (tag, moving.name)

        # A base do suporte encosta na face de baixo da placa, virada para cima.
        base = bracket_at @ mount_frame(_point(bracket, "base"))
        under = plate_at @ mount_frame(_point(plate, "fundo"))
        assert base.pos[2] == pytest.approx(under.pos[2], abs=1e-6)
        assert base.rot[2, 2] == pytest.approx(1.0, abs=1e-9)
        # O suporte nao passa da borda da placa nem chega ao chao.
        assert abs(base.pos[1]) < 0.098

        # O eixo do cubo e o da roda, e a face de dentro da roda apoia na flange.
        seat = hub_at @ mount_frame(_point(hub, "flange"))
        axis = wheel_at.rot[:, 2]
        outward = math.copysign(1.0, wheel_at.pos[1])
        assert seat.rot[:, 2] == pytest.approx(outward * np.array([0.0, 1.0, 0.0]), abs=1e-6)
        assert abs(float(axis @ seat.rot[:, 2])) == pytest.approx(1.0, abs=1e-9)
        assert seat.pos[[0, 2]] == pytest.approx(wheel_at.pos[[0, 2]], abs=1e-6)
        inner = wheel_at.pos[1] - outward * wheel.geometry.length / 2
        assert seat.pos[1] == pytest.approx(inner, abs=1e-6)
