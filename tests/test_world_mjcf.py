"""Fase 7, mundos: world_mjcf contra o que compile.py gera hoje (plano e rampa),
os arquivos de exemplo de cada mundo, degraus e objetos soltos."""

import math
from pathlib import Path
from typing import get_args

import mujoco
import numpy as np
import pytest
from pydantic import ValidationError

from bancada.io import load_scenario
from bancada.physics.fluid import FluidModel
from bancada.physics.terrain import ground_height
from bancada.robot import compile as robot_compile
from bancada.robot.compile import build_mjcf, compile_robot
from bancada.scenario import worlds
from bancada.scenario.schema import Scenario, World
from bancada.scenario.worlds import OBJECT_BODY_PREFIX, standalone_mjcf, world_mjcf
from bancada.verdict import sampling
from tests import vehicle

WORLDS = Path(__file__).parent / "fixtures" / "worlds"
G = 9.80665


def q(value, unit="dimensionless"):
    return {
        "value": value,
        "unit": unit,
        "source": {"note": "valor escolhido para o teste"},
        "confidence": "estimado",
    }


def scenario(world: dict) -> Scenario:
    return Scenario.model_validate({"name": "teste", "world": world})


def compiled(world: dict, bodies=()):
    wx = world_mjcf(scenario(world).world)
    model = mujoco.MjModel.from_xml_string(standalone_mjcf(wx, extra_bodies=list(bodies)))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return wx, model, data


# --- plano e rampa: identicos ao compilador de hoje ---


def _plane(friction: float) -> Scenario:
    return scenario({"type": "plane", "friction": q(friction)})


@pytest.mark.parametrize(
    "make",
    [
        lambda: _plane(0.7),
        lambda: _plane(0.123456789),
        lambda: vehicle.ramp(0.8, angle="0 deg"),
        lambda: vehicle.ramp(0.8, angle="20 deg"),
        lambda: vehicle.ramp(0.35, angle="-7.5 deg"),
    ],
)
def test_plane_and_ramp_match_the_live_compiler_output(make):
    scn = make()
    wx = world_mjcf(scn.world)
    # Texto: a linha do chao que build_mjcf escreve hoje e a de world_mjcf.
    xml = build_mjcf(vehicle.robot("1 kg"), vehicle.library(), scn)
    ground = [line for line in xml.splitlines() if 'name="ground"' in line]
    assert ground == ["    " + wx.geoms[0]]
    assert wx.assets == [] and wx.bodies == [] and len(wx.geoms) == 1
    # Numeros que o compilador guarda no Compiled.
    done = compile_robot(vehicle.robot("1 kg"), vehicle.library(), scn)
    assert np.array_equal(wx.rotation, done.world_rotation)
    assert np.array_equal(wx.uphill, done.uphill)
    assert wx.friction == done.friction
    assert np.array_equal(wx.origin, np.zeros(3))
    assert not wx.approximate and wx.notes == []


def test_helpers_repeated_from_the_compiler_are_identical():
    rpy = (0.3, -1.1, 2.5)
    assert np.array_equal(worlds.rotation_from_rpy(rpy), robot_compile.rotation_from_rpy(rpy))
    rot = worlds.rotation_from_rpy(rpy)
    assert np.array_equal(worlds._quat(rot), robot_compile._quat(rot))
    values = [1 / 3, 1e-7, 123456.789012345]
    assert worlds._fmt(values) == robot_compile._fmt(values)


def test_standalone_world_uses_the_compiler_options():
    xml = build_mjcf(vehicle.robot("1 kg"), vehicle.library(), _plane(0.7))
    alone = standalone_mjcf(world_mjcf(_plane(0.7).world))

    def options(text):
        lines = text.splitlines()
        start = next(i for i, line in enumerate(lines) if "<option" in line)
        return lines[start - 1 : start + 2]

    assert options(alone) == options(xml)


# --- schema e arquivos de exemplo ---


def test_every_world_has_a_fixture_that_loads_compiles_and_samples():
    seen = set()
    for path in sorted(WORLDS.glob("*.yaml")):
        scn = load_scenario(path)
        seen.add(scn.world.type)
        wx = world_mjcf(scn.world, base_dir=path.parent, gravity=scn.gravity)
        model = mujoco.MjModel.from_xml_string(standalone_mjcf(wx, gravity=scn.gravity))
        assert model.ngeom >= 1
        FluidModel.from_scenario(scn, model)
        # O Monte Carlo multiplica o atrito de qualquer mundo sem olhar o tipo.
        _, changed = sampling.apply({}, scn, {(sampling.SCENARIO, "friction"): 2.0})
        assert changed.world.friction.si == pytest.approx(2 * scn.world.friction.si)
        assert world_mjcf(changed.world, base_dir=path.parent).friction == pytest.approx(
            2 * wx.friction
        )
    new_types = set()
    for member in get_args(get_args(World)[0]):
        assert "friction" in member.model_fields
        new_types.update(get_args(member.model_fields["type"].annotation))
    assert seen == new_types - {"plane", "ramp"}


def test_schema_refuses_bare_numbers_and_wrong_dimensions():
    base = {"type": "steps", "friction": q(0.8), "depth": "250 mm", "count": 3, "width": "1 m"}
    with pytest.raises(ValidationError):
        scenario({**base, "height": 40})  # sem unidade
    with pytest.raises(ValidationError):
        scenario({**base, "height": "40 kg"})
    with pytest.raises(ValidationError):
        scenario(
            {"type": "water", "friction": q(0.5), "level": "1 m", "density": q(1000, "kg/m^2")}
        )
    with pytest.raises(ValidationError, match="par"):
        scenario(
            {
                "type": "pipe",
                "friction": q(0.5),
                "inner_diameter": "0.3 m",
                "length": "2 m",
                "segments": 31,
            }
        )
    obj = {
        "name": "a",
        "geometry": {"shape": "sphere", "radius": "30 mm"},
        "mass": q(60, "g"),
    }
    with pytest.raises(ValidationError, match="repetidos"):
        scenario({"type": "arena", "friction": q(0.5), "objects": [obj, obj]})


# --- degraus ---

STEPS = {
    "type": "steps",
    "friction": q(0.8),
    "height": "40 mm",
    "depth": "250 mm",
    "count": 4,
    "width": "1 m",
    "approach": "0.5 m",
    "landing": "1 m",
}


def test_step_geoms_have_the_requested_height_and_position():
    wx, model, data = compiled(STEPS)
    for i in range(1, 5):
        geom = model.geom(f"step_{i}")
        top = geom.pos[2] + geom.size[2]
        assert top == pytest.approx(i * 0.04, abs=1e-12)
        assert geom.pos[0] - geom.size[0] == pytest.approx(0.5 + (i - 1) * 0.25, abs=1e-12)
        run = 1.0 if i == 4 else 0.25
        assert 2 * geom.size[0] == pytest.approx(run, abs=1e-12)
        assert 2 * geom.size[1] == pytest.approx(1.0)
        # O que um raio vertical acha no meio do piso do degrau.
        x = 0.5 + (i - 1) * 0.25 + 0.125
        assert ground_height(model, data, x, 0.0) == pytest.approx(i * 0.04, abs=1e-9)
    assert ground_height(model, data, 0.2, 0.0) == pytest.approx(0.0, abs=1e-9)
    # O robo nasce no piso, antes do primeiro espelho.
    assert np.array_equal(wx.origin, np.zeros(3)) and np.array_equal(wx.rotation, np.eye(3))


def test_box_rests_on_each_step_at_the_step_height():
    # Equilibrio estatico: uma caixa largada sobre o degrau i para com o centro
    # em i * altura + meia altura da caixa.
    bodies = [
        f'<body name="c{i}" pos="{0.5 + (i - 1) * 0.25 + 0.125} 0 {i * 0.04 + 0.031}">'
        '<freejoint/><geom type="box" size="0.05 0.05 0.03" mass="0.5"/></body>'
        for i in range(1, 5)
    ]
    _, model, data = compiled(STEPS, bodies)
    for _ in range(1500):
        mujoco.mj_step(model, data)
    for i in range(1, 5):
        # Tolerancia publicada: 0,25 mm (o contato macio padrao do MuJoCo penetra ate 0,2 mm).
        assert data.body(f"c{i}").xpos[2] == pytest.approx(i * 0.04 + 0.03, abs=2.5e-4)


def test_ball_rolling_off_the_landing_falls_the_stair_height():
    # Um degrau so, com patamar. A bola sai do patamar com velocidade horizontal v
    # (deslizando sem atrito relevante: ja parte rolando, v = omega r) e cai a
    # altura h do degrau ate o piso: alcance = v * sqrt(2 h / g) (lancamento
    # horizontal; Halliday, Resnick e Walker, cap. 4).
    world = {**STEPS, "count": 1, "height": "300 mm", "approach": "0.5 m", "landing": "0.5 m"}
    r, v = 0.02, 1.0
    # A bola anda em -x, do patamar para a borda do degrau em x = 0,5.
    ball = (
        f'<body name="bola" pos="0.7 0 {0.3 + r}"><freejoint/>'
        f'<geom type="sphere" size="{r}" mass="0.1"/></body>'
    )
    _, model, data = compiled(world, [ball])
    data.qvel[0] = -v
    data.qvel[4] = -v / r  # rolando sem deslizar em -x
    landed = None
    for _ in range(2000):
        mujoco.mj_step(model, data)
        if data.qpos[2] <= r + 1e-4:
            landed = data.qpos[0]
            break
    assert landed is not None
    # O centro deixa o apoio em x = 0,5 e cai 0,3 m.
    reach = v * math.sqrt(2 * 0.3 / G)
    # Tolerancia publicada: 2% do alcance (a bola comeca a tombar na quina
    # antes de perder o apoio).
    assert 0.5 - landed == pytest.approx(reach, rel=0.02)


# --- objetos soltos ---


def test_loose_objects_become_free_bodies_with_their_mass_and_pose():
    path = WORLDS / "arena.yaml"
    scn = load_scenario(path)
    wx = world_mjcf(scn.world)
    assert len(wx.bodies) == 3 and len(wx.geoms) == 1
    # Um corpo de teste antes dos objetos: os objetos vem depois dele (o robo
    # tem que ficar com os primeiros graus de liberdade).
    robot = '<body name="robo" pos="0 0 1"><freejoint/><geom type="sphere" size="0.05"/></body>'
    model = mujoco.MjModel.from_xml_string(standalone_mjcf(wx, extra_bodies=[robot]))
    data = mujoco.MjData(model)
    assert model.body("robo").id == 1
    expected = {"caixa": 0.25, "lata": 0.35, "bola": 0.06}
    for name, mass in expected.items():
        body = model.body(OBJECT_BODY_PREFIX + name)
        assert body.id > 1
        assert body.mass[0] == pytest.approx(mass)
        assert int(model.jnt_type[body.jntadr[0]]) == int(mujoco.mjtJoint.mjJNT_FREE)
    assert model.body("objeto_lata").pos == pytest.approx([0.4, 0.2, 0.06])
    assert model.geom("objeto_caixa").size == pytest.approx([0.05, 0.04, 0.03])
    # Atrito proprio da lata; os outros herdam o do mundo.
    assert model.geom("objeto_lata").friction[0] == pytest.approx(0.4)
    assert model.geom("objeto_bola").friction[0] == pytest.approx(0.6)
    # Ficam em repouso sobre o piso. Tolerancia publicada: 0,5 mm (a esfera, com um
    # ponto de contato so, penetra 0,37 mm no contato macio padrao do MuJoCo).
    for _ in range(1000):
        mujoco.mj_step(model, data)
    assert data.body("objeto_caixa").xpos[2] == pytest.approx(0.03, abs=5e-4)
    assert data.body("objeto_lata").xpos[2] == pytest.approx(0.06, abs=5e-4)
    assert data.body("objeto_bola").xpos[2] == pytest.approx(0.03, abs=5e-4)


def test_pushed_box_slides_the_distance_coulomb_friction_predicts():
    # Caixa solta empurrada a v0 para em d = v0^2 / (2 mu g) (trabalho do atrito
    # igual a energia cinetica).
    world = {
        "type": "arena",
        "friction": q(0.6),
        "objects": [
            {
                "name": "caixa",
                "geometry": {"shape": "box", "size": ["200 mm", "200 mm", "60 mm"]},
                "mass": q(1.0, "kg"),
                "pose": {"xyz": ["0 m", "0 m", "30 mm"]},
            }
        ],
    }
    _, model, data = compiled(world)
    for _ in range(500):
        mujoco.mj_step(model, data)
    x0, v0 = data.qpos[0], 1.5
    data.qvel[0] = v0
    for _ in range(2000):
        mujoco.mj_step(model, data)
    assert abs(data.qvel[0]) < 1e-3
    # Tolerancia publicada: 1%.
    assert data.qpos[0] - x0 == pytest.approx(v0**2 / (2 * 0.6 * G), rel=0.01)


def test_objects_follow_the_inclined_frame_of_a_pipe():
    world = {
        "type": "pipe",
        "friction": q(0.5),
        "inner_diameter": "300 mm",
        "length": "2 m",
        "angle": "30 deg",
        "objects": [
            {
                "name": "bola",
                "geometry": {"shape": "sphere", "radius": "30 mm"},
                "mass": q(60, "g"),
                "pose": {"xyz": ["0.5 m", "0 m", "30 mm"]},
            }
        ],
    }
    wx, model, _ = compiled(world)
    a = math.radians(30)
    expected = [0.5 * math.cos(a) - 0.03 * math.sin(a), 0, 0.5 * math.sin(a) + 0.03 * math.cos(a)]
    assert model.body("objeto_bola").pos == pytest.approx(expected)
    assert wx.uphill == pytest.approx([math.cos(a), 0, math.sin(a)])


def test_plane_and_ramp_ground_lines_are_frozen():
    # Texto congelado do chao que compile.py escrevia antes de usar world_mjcf.
    # A comparacao com build_mjcf acima vira tautologia depois da troca; esta nao.
    assert world_mjcf(_plane(0.7).world).geoms == [
        '<geom name="ground" type="plane" size="5 5 0.1" quat="1 0 0 0" '
        'condim="3" friction="0.7 0.005 0.0001"/>'
    ]
    ramp = world_mjcf(vehicle.ramp(0.8, angle="20 deg").world)
    assert ramp.geoms == [
        '<geom name="ground" type="plane" size="10 2 0.1" quat="0.984807753 0 -0.173648178 0" '
        'condim="3" friction="0.8 0.005 0.0001"/>'
    ]
    a = math.radians(20)
    assert ramp.uphill == pytest.approx([math.cos(a), 0, math.sin(a)], abs=1e-15)
    assert ramp.rotation @ [0, 0, 1] == pytest.approx([-math.sin(a), 0, math.cos(a)], abs=1e-15)
