"""Fase 6B, item 3: encaixe por pontos de fixacao.

Criterio de pronto: o encaixe alinha os dois referenciais com erro abaixo de
0,01 mm e 0,01 grau.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from bancada.parts import load_library
from bancada.parts.geometry import MountPoint
from bancada.robot.compile import rotation_from_rpy
from bancada.robot.fit import (
    Frame,
    compatible,
    mate_error,
    mount_frame,
    rpy_from_rotation,
    solve,
)

ROOT = Path(__file__).parent.parent
SRC = {"source": {"note": "ponto de teste"}, "confidence": "estimado"}

# Limites do criterio de pronto.
MAX_DISTANCE = 0.01e-3  # m
MAX_ANGLE = math.radians(0.01)


def point(**kw) -> MountPoint:
    at = {"xyz": kw.pop("xyz", [0, 0, 0]), "axis": kw.pop("axis", [0, 0, 1]), **SRC}
    if "ref" in kw:
        at["ref"] = kw.pop("ref")
    for key in ("diameter", "flat", "circle_diameter", "hole_diameter"):
        if key in kw:  # "6.1 mm" vira grandeza com fonte, como no arquivo da peca
            value, unit = kw[key].split()
            kw[key] = {"value": float(value), "unit": unit, **SRC}
    return MountPoint.model_validate({"at": at, **kw})


def random_frame(rng) -> Frame:
    rpy = tuple(rng.uniform(-math.pi, math.pi, 3))
    return Frame(rotation_from_rpy(rpy), rng.uniform(-0.5, 0.5, 3))


@pytest.fixture(scope="module")
def motor():
    return load_library(ROOT / "parts").parts["pololu.37d-12v-50-1-encoder"]


def by_name(part, name):
    return next(m for m in part.mounts if m.name == name)


def bracket_flange(**over) -> MountPoint:
    base = dict(
        name="flange",
        type="circulo_de_furos",
        xyz=[12, -4, 30],
        axis=[1, 0, 0],
        ref=[0, 0, 1],
        count=6,
        circle_diameter="31 mm",
        hole="passante",
        thread="M3",
        hole_diameter="3.4 mm",
    )
    return point(**{**base, **over})


def test_snap_error_is_below_the_criterion_for_random_poses(motor):
    """Encaixa a flange do motor 37D num suporte em 200 poses aleatorias."""
    rng = np.random.default_rng(7)
    flange, bracket = by_name(motor, "flange"), bracket_flange()
    worst_d = worst_a = 0.0
    for i in range(200):
        fixed_part = random_frame(rng)
        moving_part = solve(flange, bracket, fixed_part, position=i % 6)
        distance, angle = mate_error(flange, bracket, moving_part, fixed_part)
        worst_d, worst_a = max(worst_d, distance), max(worst_a, angle)
        # X alinhado a menos do passo do furo: o X do ponto que se move cai sobre
        # um dos 6 furos do ponto fixo.
        a = (moving_part @ mount_frame(flange)).rot
        b = (fixed_part @ mount_frame(bracket)).rot
        step = math.atan2(float(a[:, 0] @ b[:, 1]), float(a[:, 0] @ b[:, 0]))
        k = step / (2 * math.pi / 6)
        assert abs(k - round(k)) < 1e-9
    assert worst_d < MAX_DISTANCE and worst_a < MAX_ANGLE
    # Na pratica o erro e de arredondamento, muitas ordens abaixo do criterio.
    assert worst_d < 1e-12 and worst_a < 1e-6


def test_snap_survives_the_round_trip_through_pose_rpy(motor):
    """O documento do robo guarda roll, pitch, yaw: o encaixe tem que continuar
    dentro do criterio depois de passar por essa representacao."""
    rng = np.random.default_rng(11)
    flange, bracket = by_name(motor, "flange"), bracket_flange()
    for _ in range(200):
        fixed_part = random_frame(rng)
        solved = solve(flange, bracket, fixed_part)
        stored = Frame(rotation_from_rpy(rpy_from_rotation(solved.rot)), solved.pos)
        distance, angle = mate_error(flange, bracket, stored, fixed_part)
        assert distance < MAX_DISTANCE and angle < MAX_ANGLE


@pytest.mark.parametrize("pitch", [math.pi / 2, -math.pi / 2])
def test_rpy_round_trip_at_gimbal_lock(pitch):
    rot = rotation_from_rpy((0.3, pitch, 0.0))
    assert np.allclose(rotation_from_rpy(rpy_from_rotation(rot)), rot, atol=1e-12)


def test_d_shaft_fits_a_matching_hub_and_points_the_flat_the_same_way(motor):
    shaft = by_name(motor, "eixo")
    hub = point(name="cubo", type="furo_d", diameter="6.1 mm", flat="5.5 mm", ref=[1, 0, 0])
    assert compatible(hub, shaft).ok
    wheel = solve(hub, shaft, Frame.identity())
    distance, angle = mate_error(hub, shaft, wheel, Frame.identity())
    assert distance < MAX_DISTANCE and angle < MAX_ANGLE
    # O chanfro (X) do cubo fica virado para o mesmo lado que o do eixo.
    assert np.allclose((wheel @ mount_frame(hub)).rot[:, 0], mount_frame(shaft).rot[:, 0])


@pytest.mark.parametrize(
    ("hub", "why"),
    [
        (dict(diameter="5.9 mm", flat="5.4 mm"), "não entra"),
        (dict(diameter="8 mm", flat="5.5 mm"), "folga de 2 mm"),
        (dict(diameter="6.1 mm"), "chanfro (perfil D)"),
        (dict(diameter="6.1 mm", flat="4 mm"), "chanfro não casa"),
    ],
)
def test_incompatible_hub_says_why(motor, hub, why):
    check = compatible(point(name="cubo", type="furo_d", **hub), by_name(motor, "eixo"))
    assert not check.ok and why in check.reason


@pytest.mark.parametrize(
    ("over", "why"),
    [
        (dict(count=4), "6 furos e o outro tem 4"),
        (dict(circle_diameter="40 mm"), "diâmetros diferentes"),
        (dict(thread="M4"), "roscas são diferentes"),
        (dict(hole="roscado"), "roscado e o outro furo passante"),
    ],
)
def test_incompatible_hole_circle_says_why(motor, over, why):
    check = compatible(by_name(motor, "flange"), bracket_flange(**over))
    assert not check.ok and why in check.reason


def test_different_kinds_do_not_fit_and_solve_refuses(motor):
    face = point(name="apoio", type="face")
    check = compatible(by_name(motor, "eixo"), face)
    assert not check.ok and "eixo_d" in check.reason and "face" in check.reason
    with pytest.raises(ValueError, match="não encaixa"):
        solve(by_name(motor, "eixo"), face, Frame.identity())


def test_face_to_face_accepts_a_free_angle():
    a = point(name="a", type="face", xyz=[10, 0, 0])
    b = point(name="b", type="face", xyz=[0, 0, 5], axis=[0, 1, 0])
    assert compatible(a, b).positions == 0
    part = solve(a, b, Frame.identity(), angle=math.radians(37))
    distance, angle = mate_error(a, b, part, Frame.identity())
    assert distance < MAX_DISTANCE and angle < MAX_ANGLE


def test_clearance_exactly_at_the_limit_is_accepted(motor):
    """Furo de 6,2 mm em eixo de 6 mm: folga de 0,2 mm, igual ao maximo."""
    shaft = by_name(motor, "eixo")
    hub = point(name="cubo", type="furo_d", diameter="6.2 mm", flat="5.6 mm", ref=[1, 0, 0])
    assert compatible(hub, shaft).ok
    too_loose = point(name="cubo", type="furo_d", diameter="6.21 mm", flat="5.6 mm", ref=[1, 0, 0])
    assert not compatible(too_loose, shaft).ok
