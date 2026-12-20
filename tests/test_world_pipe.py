"""Fase 7, cano: geometria fechada, raio interno e rolamento ao longo do eixo."""

import math

import mujoco
import numpy as np
import pytest

from bancada.physics.terrain import pipe_inner_radius
from bancada.scenario.schema import Scenario
from bancada.scenario.worlds import WorldError, pipe_wall_height, standalone_mjcf, world_mjcf

G = 9.80665
R = 0.15


def q(value, unit="dimensionless"):
    return {
        "value": value,
        "unit": unit,
        "source": {"note": "valor escolhido para o teste"},
        "confidence": "estimado",
    }


def pipe(**extra) -> dict:
    return {
        "type": "pipe",
        "friction": q(0.8),
        "inner_diameter": "300 mm",
        "length": "4 m",
        **extra,
    }


def build(world: dict, ball_local=None, r=0.03):
    wx = world_mjcf(Scenario.model_validate({"name": "teste", "world": world}).world)
    bodies = []
    if ball_local is not None:
        p = wx.origin + wx.rotation @ np.array(ball_local, dtype=float)
        pos = " ".join(repr(float(c)) for c in p)
        bodies.append(
            f'<body name="bola" pos="{pos}"><freejoint/>'
            f'<geom type="sphere" size="{r}" mass="0.2"/></body>'
        )
    model = mujoco.MjModel.from_xml_string(standalone_mjcf(wx, extra_bodies=bodies))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return wx, model, data


def local(wx, point):
    return wx.rotation.T @ (np.asarray(point) - wx.origin)


@pytest.mark.parametrize("segments", [16, 32, 64])
def test_inner_radius_matches_and_the_wall_has_no_gap(segments):
    wx, model, data = build(pipe(angle="10 deg", segments=segments))
    # Eixo: paralelo a "morro acima", passando a um raio acima da geratriz de baixo.
    for along in (-1.5, 0.0, 1.9):
        axis_point = wx.origin + wx.rotation @ np.array([along, 0.0, R])
        radii = pipe_inner_radius(model, data, axis_point, wx.uphill, rays=segments * 40)
        # Fechado: todo raio acha parede.
        assert not np.isnan(radii).any()
        # O menor valor (meio de cada placa) e o raio pedido; o maior (vertices)
        # e raio / cos(pi / N).
        assert radii.min() == pytest.approx(R, abs=1e-9)
        assert radii.max() == pytest.approx(R / math.cos(math.pi / segments), rel=1e-4)
        assert radii.max() <= R / math.cos(math.pi / segments) + 1e-9
    # A geratriz de baixo passa pela origem do cenario: o robo nasce apoiado nela.
    down = -(wx.rotation @ np.array([0.0, 0.0, 1.0]))
    geom_id = np.zeros(1, dtype=np.int32)
    start = wx.origin + wx.rotation @ np.array([0.0, 0.0, 0.1])
    assert mujoco.mj_ray(model, data, start, down, None, 1, -1, geom_id) == pytest.approx(0.1)
    assert model.geom(int(geom_id[0])).name == "pipe_0"


def test_pipe_extent_follows_length_and_start():
    wx, model, data = build(pipe(start="0.5 m"))
    axis = np.array([0.0, 0.0, R])
    for x, inside in ((-0.49, True), (-0.51, False), (3.49, True), (3.51, False)):
        radii = pipe_inner_radius(model, data, axis + np.array([x, 0, 0]), wx.uphill, rays=64)
        assert (not np.isnan(radii).any()) == inside
    # Padrao: o robo nasce no meio.
    wx, model, data = build(pipe())
    for x, inside in ((-1.99, True), (-2.01, False), (1.99, True), (2.01, False)):
        radii = pipe_inner_radius(model, data, axis + np.array([x, 0, 0]), wx.uphill, rays=64)
        assert (not np.isnan(radii).any()) == inside


def test_sphere_released_in_the_inclined_pipe_rolls_down_and_stays_inside():
    # Esfera macica solta sobre a geratriz de baixo (uma placa plana): rola sem
    # deslizar com a = 5/7 g sen(angulo) (Halliday, cap. 11), como num plano inclinado.
    angle = 10.0
    r = 0.03
    wx, model, data = build(pipe(angle=f"{angle} deg", start="3.5 m"), [0.0, 0.0, r + 5e-4], r)
    marks = {}
    worst = 0.0
    for k in range(1, 1501):
        mujoco.mj_step(model, data)
        p = local(wx, data.qpos[:3])
        worst = max(worst, math.hypot(p[1], p[2] - R))
        if k in (500, 1500):
            marks[k] = (data.time, float(data.qvel[:3] @ wx.uphill))
    accel = (marks[1500][1] - marks[500][1]) / (marks[1500][0] - marks[500][0])
    # Tolerancia publicada: 1%.
    assert accel == pytest.approx(-5 / 7 * G * math.sin(math.radians(angle)), rel=0.01)
    # Dentro do cano o tempo todo: o centro nao passa de raio - raio da bola (mais
    # a penetracao do contato macio, menor que 1 mm).
    assert worst < R - r + 1e-3
    assert -3.5 < local(wx, data.qpos[:3])[0] < 0.0


def test_sphere_thrown_sideways_climbs_the_wall_and_never_leaves():
    # Com velocidade lateral a bola sobe a parede curva e volta. Confere so que a
    # parede a contem (geometria fechada). O movimento lateral em si passa pelas
    # quinas das placas e NAO reproduz o de um cano redondo (ver relatorio).
    r = 0.03
    wx, model, data = build(pipe(angle="5 deg", start="3.5 m"), [0.0, 0.0, r + 5e-4], r)
    data.qvel[1] = 1.2
    worst = 0.0
    highest = 0.0
    for _ in range(3000):
        mujoco.mj_step(model, data)
        p = local(wx, data.qpos[:3])
        worst = max(worst, math.hypot(p[1], p[2] - R))
        highest = max(highest, p[2])
    assert highest > 2 * r  # subiu a parede
    # Num vertice do poligono o centro chega a (R - r) / cos(pi / N). Tolerancia
    # publicada alem disso: 3 mm (penetracao do contato macio no impacto a 1,2 m/s).
    assert worst < (R - r) / math.cos(math.pi / 32) + 3e-3


def test_end_caps_keep_the_sphere_in_the_pipe():
    r = 0.03
    wx, model, data = build(
        pipe(angle="15 deg", length="2 m", start="1 m", end_caps=True), [0.0, 0.0, r + 5e-4], r
    )
    for _ in range(6000):
        mujoco.mj_step(model, data)
    p = local(wx, data.qpos[:3])
    # Parou encostada na tampa de baixo (x = -1 m no referencial do cenario).
    assert p[0] == pytest.approx(-1.0 + r, abs=2e-3)
    assert math.hypot(p[1], p[2] - R) < R - r + 1e-3
    assert np.linalg.norm(data.qvel[:3]) < 1e-2
    # Sem tampas a mesma bola sai pela boca de baixo.
    wx, model, data = build(
        pipe(angle="15 deg", length="2 m", start="1 m"), [0.0, 0.0, r + 5e-4], r
    )
    for _ in range(3000):
        mujoco.mj_step(model, data)
    assert local(wx, data.qpos[:3])[0] < -1.0


def test_pipe_note_states_the_polygon_error():
    wx, _, _ = build(pipe(segments=32))
    assert any("32 placas" in note and "0,48%" in note for note in wx.notes)
    assert not wx.approximate


def test_pipe_notes_say_lateral_motion_is_not_validated():
    wx, _, _ = build(pipe())
    assert any("movimento lateral" in note and "não reproduz" in note for note in wx.notes)


def test_wide_robot_spawns_on_the_curved_wall_not_inside_it():
    # A parede sobe para os lados: a y do centro ela esta R - sqrt(R^2 - y^2) acima
    # da geratriz de baixo. O robo nasce nessa altura.
    half = 0.09
    scn = Scenario.model_validate({"name": "t", "world": pipe(angle="10 deg")})
    wx = world_mjcf(scn.world, robot_half_width=half)
    lift = R - math.sqrt(R * R - half * half)
    assert pipe_wall_height(2 * R, half) == pytest.approx(lift)
    assert local_z(wx) == pytest.approx(lift)
    # Confere com um raio no modelo: da altura de nascimento, a y = meia largura,
    # a parede esta logo abaixo (a menos do erro do poligono, 0,48% do raio).
    model = mujoco.MjModel.from_xml_string(standalone_mjcf(wx))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    down = -(wx.rotation @ np.array([0.0, 0.0, 1.0]))
    start = wx.origin + wx.rotation @ np.array([0.0, half, 0.05])
    dist = mujoco.mj_ray(model, data, start, down, None, 1, -1, np.zeros(1, dtype=np.int32))
    assert 0.05 <= dist < 0.05 + 0.0048 * R + 1e-9
    with pytest.raises(WorldError, match="não cabe"):
        world_mjcf(scn.world, robot_half_width=0.2)


def local_z(wx) -> float:
    return float((wx.rotation.T @ wx.origin)[2])
