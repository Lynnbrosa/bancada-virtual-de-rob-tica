"""Esteira: o modelo de roletes contra a conta de reta, rampa e giro no lugar."""

import math

import mujoco
import numpy as np
import pytest

from bancada.analytic.track import pivot_turn, traction_angle, turning_moment
from bancada.export.manual import build_manual, to_markdown
from bancada.export.shopping import shopping_list
from bancada.power.motor import derive_motor_constants
from bancada.robot.bom import bill_of_materials
from bancada.robot.compile import CompileError, compile_robot
from bancada.robot.schema import Robot
from bancada.robot.tracks import ROLLER_PREFIX, _offsets
from bancada.scenario.schema import Scenario
from bancada.server.scene import scene
from bancada.sim.incline import max_incline_sim
from bancada.sim.run import run
from tests import vehicle

MU = 0.5
WIDTH = 6  # mm, cinta estreita: a conta de referencia supoe largura pequena
LENGTH = 2 * vehicle.WHEEL_X / 1000
TREAD = 2 * vehicle.WHEEL_Y / 1000


def tracked(motors=("fl", "fr", "rl", "rr"), doc=None, **track) -> Robot:
    """O robo de teste de 4 rodas com uma esteira de cada lado."""
    doc = doc or vehicle.robot_dict()
    for body in doc["bodies"][1:]:
        body["geometry"]["length"] = f"{WIDTH} mm"
    gone = {f"motor_{w}" for w in ("fl", "fr", "rl", "rr") if w not in motors}
    doc["mounts"] = [m for m in doc["mounts"] if m["name"] not in gone]
    doc["wires"] = [w for w in doc["wires"] if w["a"].split(".")[0] not in gone]
    doc["tracks"] = [
        {"name": side, "wheels": [f"roda_f{side}", f"roda_r{side}"], "belt_mass": "60 g", **track}
        for side in ("l", "r")
    ]
    return Robot.model_validate(doc)


def compiled(robot, angle="0 deg", mu=MU):
    return compile_robot(robot, vehicle.library(), vehicle.ramp(mu, angle))


def test_offsets_give_the_uniform_pressure_moment():
    for rollers in (3, 4, 9, 20):
        x = np.concatenate([[0.0], _offsets(rollers), [1.0]]) - 0.5
        assert np.abs(x).mean() == pytest.approx(0.25)  # L/4
        assert x.sum() == pytest.approx(0, abs=1e-12)
        assert (np.diff(x) > 0).all()


def test_mass_and_equivalent_inertia_of_the_belt():
    with_track, without = compiled(tracked()), compiled(vehicle.robot())
    root = [m.model.body_subtreemass[1] for m in (with_track, without)]
    assert root[0] - root[1] == pytest.approx(2 * 0.060)
    model = with_track.model
    inertia = 0.0
    for b in range(model.nbody):
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(
            f"{ROLLER_PREFIX}l"
        ):
            dof = int(model.body_dofadr[b])
            inertia += float(model.dof_armature[dof] + model.body_inertia[b].max())
    # Cinta de massa m a velocidade v: m v^2 / 2, igual a uma inercia m r^2 na roda.
    r = vehicle.WHEEL_R / 1000
    assert inertia == pytest.approx(0.060 * r * r, rel=0.01)


def test_straight_line_speed_is_the_belt_speed():
    trace = run(compiled(tracked()), lambda t, w: np.full(len(w), 0.5), 3.0)
    last = trace.time > 2.0
    belt = trace.motor_speed[last].mean() * vehicle.WHEEL_R / 1000
    assert trace.uphill_velocity[last].mean() == pytest.approx(belt, rel=0.01)
    # As duas rodas de um lado andam juntas, com ou sem motor na da frente.
    assert np.ptp(trace.motor_speed[last].mean(axis=0)) < 1e-3 * trace.motor_speed[last].mean()


def test_one_motor_per_side_climbs_to_the_friction_limit():
    """Com a cinta o peso inteiro traciona; so com rodas, o eixo motor leva parte dele."""
    limit = traction_angle(MU)
    rear = tracked(motors=("rl", "rr"))
    top = max_incline_sim(
        rear, vehicle.library(), vehicle.ramp(MU), lo=limit - 0.1, hi=limit + 0.1, tolerance=5e-3
    )
    assert top == pytest.approx(limit, rel=0.03)
    wheels_only = rear.model_copy(update={"tracks": []})
    trace = run(
        compile_robot(wheels_only, vehicle.library(), vehicle.ramp(MU, f"{limit - 0.1} rad")),
        lambda t, w: np.full(len(w), min(1.0, t / 2)),
        4.0,
    )
    assert trace.uphill_velocity[-500:].mean() < 0


def pivot(model, mu, length, tread, duty):
    """Gira no lugar e devolve (giro, forca por esteira) em relacao a conta."""
    weight = float(model.model.body_subtreemass[1]) * 9.80665
    left = np.array([slot.mount.endswith("l") for slot in model.motors])
    yaw = []

    def watch(_state, data):
        yaw.append(float(data.qvel[5]))

    trace = run(model, lambda t, w: np.where(left, -duty, duty) * min(1, t), 2.5, observer=watch)
    radius = vehicle.WHEEL_R / 1000
    speed = np.abs(trace.motor_speed[-800:]).mean() * radius
    expected = pivot_turn(mu, weight, length, tread, speed)
    friction = derive_motor_constants(model.motors[0].part).friction_torque
    torque = np.abs(trace.motor_torque[-800:]).mean(axis=0) - friction
    return np.mean(yaw[-800:]) / expected.yaw_rate, torque[left].sum() / radius / expected.force


@pytest.mark.parametrize(
    ("duty", "yaw_limit", "force_limit"), [(0.2, 0.04, 0.04), (0.9, 0.08, 0.17)]
)
@pytest.mark.parametrize("rollers", [5, 9, 12])
def test_pivot_turn_matches_the_formula(rollers, duty, yaw_limit, force_limit):
    yaw, force = pivot(compiled(tracked(rollers=rollers)), MU, LENGTH, TREAD, duty)
    assert yaw == pytest.approx(1, abs=yaw_limit)
    assert force == pytest.approx(1, abs=force_limit)


@pytest.mark.parametrize(
    ("mass", "mu", "wheel_x", "wheel_y"),
    [
        ("3 kg", 0.5, 100, 110),
        ("1 kg", 0.8, 100, 110),
        ("1 kg", 0.3, 70, 90),
        ("2 kg", 0.6, 80, 130),
    ],
)
def test_pivot_turn_away_from_the_tuned_case(monkeypatch, mass, mu, wheel_x, wheel_y):
    """O contato foi escolhido no robo de 1 kg, atrito 0,5. Aqui muda tudo isso."""
    monkeypatch.setattr(vehicle, "WHEEL_X", wheel_x)
    monkeypatch.setattr(vehicle, "WHEEL_Y", wheel_y)
    robot = tracked(doc=vehicle.robot_dict(chassis_mass=mass))
    yaw, force = pivot(compiled(robot, mu=mu), mu, 2 * wheel_x / 1000, 2 * wheel_y / 1000, 0.3)
    assert yaw == pytest.approx(1, abs=0.04)
    assert force == pytest.approx(1, abs=0.06)


def test_parked_on_a_slope_does_not_creep():
    trace = run(compiled(tracked(), "20 deg"), lambda t, w: np.zeros(len(w)), 2.0)
    spin = np.abs(trace.motor_speed[-500:]).mean() * vehicle.WHEEL_R / 1000
    slide = np.abs(trace.uphill_velocity[-500:].mean())
    assert abs(slide - spin) < 1e-3  # m/s: desce so o que a roda gira, sem escorregar


def test_pivot_formula_limits():
    # Escorregamento quase so lateral quando a distancia entre esteiras e grande.
    far = pivot_turn(MU, 10.0, 0.2, 20.0, 0.1)
    assert far.force * 20.0 == pytest.approx(turning_moment(MU, 10.0, 0.2), rel=1e-3)
    assert math.degrees(traction_angle(1.0)) == pytest.approx(45)


def test_internal_friction_costs_current():
    torque = {
        "value": 0.05,
        "unit": "N*m",
        "source": {"note": "valor escolhido para o teste"},
        "confidence": "estimado",
    }
    free = run(compiled(tracked()), lambda t, w: np.full(len(w), 0.5), 2.0)
    stiff = run(compiled(tracked(friction_torque=torque)), lambda t, w: np.full(len(w), 0.5), 2.0)
    kt = compiled(tracked()).motors[0]
    extra = (stiff.motor_current[-300:].mean() - free.motor_current[-300:].mean()) * 4
    assert extra * derive_motor_constants(kt.part).kt == pytest.approx(2 * 0.05, rel=0.05)
    assert any("atrito interno" in n for n in free.notes)
    assert not any("atrito interno" in n for n in stiff.notes)


def test_rolling_resistance_of_the_ground_is_kept():
    """Torque a mais nas rodas motrizes = braco de alavanca * peso, como nas rodas."""
    lever = 0.002

    def world(rolling):
        doc = vehicle.ramp(MU).model_dump(mode="json")
        world = {"type": "mud", "friction": doc["world"]["friction"]}
        if rolling:
            world["rolling_resistance"] = {
                "value": lever,
                "unit": "m",
                "source": {"note": "valor escolhido para o teste"},
                "confidence": "estimado",
            }
        return Scenario.model_validate({"name": "lama", "world": world})

    torque = []
    for rolling in (False, True):
        model = compile_robot(tracked(), vehicle.library(), world(rolling))
        trace = run(model, lambda t, w: np.full(len(w), 0.5), 2.0)
        torque.append(np.abs(trace.motor_torque[-400:]).mean(axis=0).sum())
    weight = float(model.model.body_subtreemass[1]) * 9.80665
    assert torque[1] - torque[0] == pytest.approx(lever * weight, rel=0.03)


def test_scene_hides_the_virtual_rollers():
    model = compiled(tracked())
    drawn = scene(model, vehicle.library())
    assert not [g for g in drawn["geoms"] if g["body"].startswith(ROLLER_PREFIX)]
    left = drawn["tracks"][0]
    assert left["body"] == "chassi" and left["radius"] == vehicle.WHEEL_R / 1000
    a, b = (np.array(p) for p in left["ends"])
    assert np.linalg.norm(b - a) == pytest.approx(LENGTH)


def test_the_belt_counts_in_the_mass_the_shopping_list_and_the_manual():
    robot, library = tracked(), vehicle.library()
    model = compiled(robot)
    assert bill_of_materials(robot, library).total_mass == pytest.approx(
        float(model.model.body_subtreemass[1]), abs=1e-6
    )
    belts = dict(shopping_list(robot, library).structure)
    # Volta pela face de fora: 2 x 200 + 2 pi 45 = 683 mm.
    assert "683 mm" in belts["l"] and "60 g" in belts["l"]
    text = to_markdown(build_manual(robot, library))
    assert "Esteira `l`" in text and "683 mm" in text


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d["tracks"][0].update(wheels=["roda_fl", "nada"]), "não existe o corpo"),
        (lambda d: d["tracks"][0].update(wheels=["roda_fl", "roda_fr"]), "alinhadas"),
        (lambda d: d["tracks"][1].update(wheels=["roda_fl", "roda_rl"]), "já está na esteira"),
        (lambda d: d["bodies"][1]["geometry"].update(radius="40 mm"), "mesmo raio"),
        (lambda d: d["joints"][0].update(axis=[1, 0, 0]), "próprio eixo"),
    ],
)
def test_bad_tracks_are_refused_with_the_reason(change, message):
    doc = tracked().model_dump(mode="json")
    raw = vehicle.robot_dict()
    raw["tracks"] = doc["tracks"]
    for track in raw["tracks"]:
        track["belt_mass"] = "60 g"
    change(raw)
    with pytest.raises(CompileError, match=message):
        compiled(Robot.model_validate(raw))
