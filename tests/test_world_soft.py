"""Fase 7, areia e lama: o que o modelo aproximado faz, medido.

Nada aqui valida o modelo contra solo de verdade. Os testes conferem que o
MuJoCo faz o que scenario/worlds.py diz que configurou: o atrito de
deslizamento e o do terreno, a resistencia ao rolamento segue o braco de
alavanca, e o afundamento medido e publicado.
"""

import math

import mujoco
import pytest

from bancada.scenario.schema import Scenario
from bancada.scenario.worlds import WorldError, soft_contact_timeconst, standalone_mjcf, world_mjcf

G = 9.80665


def q(value, unit="dimensionless"):
    return {
        "value": value,
        "unit": unit,
        "source": {"note": "valor escolhido para o teste"},
        "confidence": "estimado",
    }


def build(world: dict, bodies):
    wx = world_mjcf(Scenario.model_validate({"name": "teste", "world": world}).world)
    model = mujoco.MjModel.from_xml_string(standalone_mjcf(wx, extra_bodies=bodies))
    return wx, model, mujoco.MjData(model)


def block(mu: float) -> str:
    return (
        '<body name="bloco" pos="0 0 0.05"><freejoint/>'
        f'<geom type="box" size="0.1 0.1 0.05" mass="2" condim="3" friction="{mu} 0.005 0.0001"/>'
        "</body>"
    )


def slide_friction(world: dict, mu_block: float, v0: float = 2.0) -> float:
    """Atrito efetivo de um bloco lancado a v0 que desliza ate parar:
    mu = v0^2 / (2 g d) (trabalho do atrito igual a energia cinetica)."""
    _, model, data = build(world, [block(mu_block)])
    for _ in range(2000):
        mujoco.mj_step(model, data)
    x0 = data.qpos[0]
    data.qvel[0] = v0
    for _ in range(4000):
        mujoco.mj_step(model, data)
    assert abs(data.qvel[0]) < 1e-3
    return v0 * v0 / (2 * G * (data.qpos[0] - x0))


@pytest.mark.parametrize("kind", ["mud", "sand"])
@pytest.mark.parametrize("mu_block", [0.1, 1.5])
def test_sliding_block_measures_the_ground_friction_parameter(kind, mu_block):
    # O bloco tem atrito bem menor ou bem maior que o do terreno: o efetivo e o
    # do terreno nos dois casos (priority), nao o maior dos dois.
    world = {
        "type": kind,
        "friction": q(0.35),
        "rolling_resistance": q(3, "mm"),
        "sinkage": q(5, "mm"),
    }
    # Tolerancia publicada: 1%.
    assert slide_friction(world, mu_block) == pytest.approx(0.35, rel=0.01)


def test_on_a_hard_plane_the_larger_coefficient_wins_instead():
    # Contraste que da sentido ao teste acima: num plano comum o MuJoCo usa o
    # maior coeficiente do par.
    plane = {"type": "plane", "friction": q(0.35)}
    assert slide_friction(plane, 0.9) == pytest.approx(0.9, rel=0.01)
    assert slide_friction(plane, 0.1) == pytest.approx(0.35, rel=0.01)


def test_rolling_resistance_decelerates_a_sphere_by_the_lever_arm_formula():
    # Torque resistente b * N numa esfera macica rolando sem deslizar:
    # (m + I / R^2) a = -b N / R, com I = 2/5 m R^2 e N = m g:
    # a = -(5/7) (b / R) g.
    b, radius = 0.003, 0.05
    world = {"type": "sand", "friction": q(0.6), "rolling_resistance": q(b, "m")}
    ball = (
        f'<body name="bola" pos="0 0 {radius}"><freejoint/>'
        f'<geom type="sphere" size="{radius}" mass="1"/></body>'
    )
    _, model, data = build(world, [ball])
    for _ in range(500):
        mujoco.mj_step(model, data)
    data.qvel[0] = 1.0
    data.qvel[4] = 1.0 / radius
    marks = {}
    for k in range(1, 501):
        mujoco.mj_step(model, data)
        if k in (100, 500):
            marks[k] = (data.time, data.qvel[0])
    accel = (marks[500][1] - marks[100][1]) / (marks[500][0] - marks[100][0])
    # Tolerancia publicada: 2%.
    assert accel == pytest.approx(-5 / 7 * b / radius * G, rel=0.02)
    # Sem rolling_resistance a mesma esfera praticamente nao freia.
    _, model, data = build({"type": "sand", "friction": q(0.6)}, [ball])
    for _ in range(500):
        mujoco.mj_step(model, data)
    data.qvel[0] = 1.0
    data.qvel[4] = 1.0 / radius
    for _ in range(500):
        mujoco.mj_step(model, data)
    assert data.qvel[0] > 0.99


@pytest.mark.parametrize("sinkage_mm", [2.0, 5.0, 20.0])
def test_measured_sinkage_is_nominal_divided_by_the_contact_points(sinkage_mm):
    # Medida, nao validacao: o afundamento de repouso sai igual ao pedido para um
    # ponto de contato (esfera), a metade para dois (cilindro deitado, como uma
    # roda) e um quarto para quatro (caixa). Nao depende da massa. Um solo real
    # afunda com a pressao; este modelo nao.
    world = {"type": "mud", "friction": q(0.4), "sinkage": q(sinkage_mm, "mm")}
    bodies = [
        '<body name="esfera" pos="0 0 0.05"><freejoint/>'
        '<geom type="sphere" size="0.05" mass="1"/></body>',
        '<body name="pesada" pos="0 1 0.05"><freejoint/>'
        '<geom type="sphere" size="0.05" mass="20"/></body>',
        '<body name="roda" pos="1 0 0.05" quat="0.7071067811865476 0.7071067811865476 0 0">'
        '<freejoint/><geom type="cylinder" size="0.05 0.02" mass="0.3"/></body>',
        '<body name="caixa" pos="2 0 0.05"><freejoint/>'
        '<geom type="box" size="0.1 0.1 0.05" mass="5"/></body>',
    ]
    _, model, data = build(world, bodies)
    for _ in range(6000):
        mujoco.mj_step(model, data)
    asked = sinkage_mm / 1000
    sunk = {name: 0.05 - data.body(name).xpos[2] for name in ("esfera", "pesada", "roda", "caixa")}
    # Tolerancia publicada: 1% do valor pedido.
    assert sunk["esfera"] == pytest.approx(asked, rel=0.01)
    assert sunk["pesada"] == pytest.approx(asked, rel=0.01)
    assert sunk["roda"] == pytest.approx(asked / 2, rel=0.01)
    # A caixa fica perto de um quarto (0,25 a 0,33 do pedido, conforme o valor).
    assert 0.24 * asked < sunk["caixa"] < 0.34 * asked


def test_soft_contact_time_constant_formula():
    # r = (1 - d_max) g tc^2, com d_max = 0,95.
    tc = soft_contact_timeconst(0.005, G)
    assert (1 - 0.95) * G * tc * tc == pytest.approx(0.005)


def test_soft_ground_is_flagged_as_unvalidated_approximation():
    for kind, word in (("sand", "areia"), ("mud", "lama")):
        wx, model, _ = build({"type": kind, "friction": q(0.4), "sinkage": q(5, "mm")}, [])
        assert wx.approximate
        assert any(word in note and "não validado" in note for note in wx.notes)
        assert model.geom("ground").priority[0] == 1
    # Um plano comum nao leva a marca.
    wx, _, _ = build({"type": "plane", "friction": q(0.4)}, [])
    assert not wx.approximate and wx.notes == []


def test_sinkage_below_the_impedance_width_is_refused():
    with pytest.raises(WorldError, match="afundamento"):
        build({"type": "mud", "friction": q(0.4), "sinkage": q(0.5, "mm")}, [])


def test_time_constant_stays_above_two_timesteps():
    # O MuJoCo so respeita solref[0] >= 2 * timestep. Com afundamento a partir de
    # 1 mm a constante de tempo fica acima de 45 ms, longe do passo de 1 ms.
    assert soft_contact_timeconst(0.001, G) > 0.045
    assert math.isclose(soft_contact_timeconst(0.004, G), 2 * soft_contact_timeconst(0.001, G))


WHEEL = (
    '<body name="roda" pos="0 0 0.05" quat="0.7071067811865476 0.7071067811865476 0 0">'
    '<freejoint/><geom type="cylinder" size="0.05 0.02" mass="0.3"/></body>'
)


def _roll_wheel(world: dict) -> tuple[float, float, float]:
    """Roda cilindrica solta, posta a rolar a 1 m/s. Devolve (afundamento parada,
    afundamento rolando, aceleracao)."""
    radius = 0.05
    _, model, data = build(world, [WHEEL])
    for _ in range(3000):
        mujoco.mj_step(model, data)
    rest = radius - data.qpos[2]
    data.qvel[0] = 1.0
    # Velocidade angular da junta livre e no referencial do corpo: o y do mundo
    # e o -z da roda deitada.
    data.qvel[5] = -1.0 / radius
    marks, sunk = {}, []
    for k in range(1, 601):
        mujoco.mj_step(model, data)
        sunk.append(radius - data.qpos[2])
        if k in (100, 600):
            marks[k] = (data.time, data.qvel[0])
    accel = (marks[600][1] - marks[100][1]) / (marks[600][0] - marks[100][0])
    return rest, sum(sunk[300:]) / len(sunk[300:]), accel


def test_rolling_resistance_on_a_cylinder_wheel_follows_the_formula():
    # Cilindro macico rolando sem deslizar, I = 1/2 m R^2:
    # (m + I / R^2) a = -b m g / R, logo a = -(2/3) (b / R) g.
    b = 0.004
    world = {"type": "sand", "friction": q(0.6), "rolling_resistance": q(b, "m")}
    _, _, accel = _roll_wheel(world)
    # Tolerancia publicada: 1%.
    assert accel == pytest.approx(-2 / 3 * b / 0.05 * G, rel=0.01)


def test_documented_limit_sinkage_collapses_when_rolling_with_rolling_resistance():
    # Limite conhecido do modelo, fixado aqui para ninguem contar com o contrario
    # sem ver este teste mudar.
    only_sink = {"type": "sand", "friction": q(0.6), "sinkage": q(10, "mm")}
    rest, rolling, _ = _roll_wheel(only_sink)
    # Roda (dois pontos de contato): metade do pedido, parada ou rolando.
    assert rest == pytest.approx(0.005, rel=0.01)
    assert rolling == pytest.approx(0.005, rel=0.01)
    both = {**only_sink, "rolling_resistance": q(4, "mm")}
    rest, rolling, accel = _roll_wheel(both)
    assert rest == pytest.approx(0.005, rel=0.01)
    # Rolando com resistencia ao rolamento o afundamento quase some (medido:
    # 0,17 mm de 5 mm) e a desaceleracao fica 4% abaixo da formula.
    assert rolling < 0.1 * rest
    assert accel == pytest.approx(-2 / 3 * 0.004 / 0.05 * G, rel=0.06)
