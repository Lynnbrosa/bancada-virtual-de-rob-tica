"""Perseguicao pura: converge para a reta e para o circulo, e a resposta a um
desvio pequeno bate com a solucao analitica do sistema linearizado.

Planta: uniciclo integrado exatamente a cada passo (arco de circulo).
"""

import math

import numpy as np
import pytest

from bancada.control.path import (
    Pose2D,
    closest_point,
    differential_wheel_speeds,
    lookahead_point,
    pure_pursuit,
    unicycle_step,
)

SPEED = 0.4  # m/s
LOOKAHEAD = 0.5  # m
DT = 0.005


def follow(path, pose, duration):
    poses = [pose]
    for _ in range(round(duration / DT)):
        command = pure_pursuit(path, pose, SPEED, LOOKAHEAD)
        pose = unicycle_step(pose, command.linear, command.angular, DT)
        poses.append(pose)
    return poses


def test_converges_to_a_straight_line_from_a_large_offset():
    line = np.array([[0.0, 0.0], [50.0, 0.0]])
    poses = follow(line, Pose2D(0.0, 0.8, math.radians(40)), 20.0)
    assert abs(poses[-1].y) < 1e-4
    assert abs(poses[-1].heading) < 1e-4
    assert poses[-1].x > 5.0


def test_small_offset_response_matches_the_linearized_solution():
    """e(t) = e0 exp(-v t / L) (cos(v t / L) + sin(v t / L)) (ver control/path.py).
    Com e0 = 1 cm e L = 0,5 m os termos nao lineares sao da ordem de (e0 / L)^2."""
    e0 = 0.01
    line = np.array([[-5.0, 0.0], [50.0, 0.0]])
    poses = follow(line, Pose2D(0.0, e0, 0.0), 6.0)
    t = np.arange(len(poses)) * DT
    k = SPEED / LOOKAHEAD
    expected = e0 * np.exp(-k * t) * (np.cos(k * t) + np.sin(k * t))
    got = np.array([p.y for p in poses])
    # 2% do desvio inicial: discretizacao (v dt / L = 4e-3) mais a nao linearidade.
    assert np.abs(got - expected).max() < 0.02 * e0
    # A resposta tem o sobressinal do amortecimento 0,707: passa do zero.
    assert got.min() < 0 and got.min() == pytest.approx(expected.min(), abs=0.02 * e0)


def test_converges_to_a_circle():
    radius = 2.0
    angles = np.linspace(0.0, 4 * math.pi, 2001)  # duas voltas, corda de 1,3 cm
    circle = radius * np.column_stack([np.cos(angles), np.sin(angles)])
    # Comeca 30 cm fora do circulo, apontando 20 graus para fora da tangente.
    poses = follow(circle, Pose2D(radius + 0.3, 0.0, math.pi / 2 - math.radians(20)), 25.0)
    tail = poses[len(poses) // 2 :]
    error = np.array([math.hypot(p.x, p.y) - radius for p in tail])
    # Sobre o circulo, o arco que passa pelo ponto perseguido e o proprio circulo:
    # erro de regime nulo. Sobra o erro da poligonal (flecha da corda: 1e-5 m).
    assert np.abs(error).max() < 1e-3
    # E a curvatura comandada e a do circulo.
    command = pure_pursuit(circle, tail[-1], SPEED, LOOKAHEAD)
    assert command.curvature == pytest.approx(1 / radius, rel=1e-2)
    assert command.angular == pytest.approx(SPEED / radius, rel=1e-2)


def test_lookahead_point_is_at_the_lookahead_distance_and_ahead():
    path = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    point, finished = lookahead_point(path, 0.5, 0.1, 0.6)
    assert not finished
    assert math.hypot(point[0] - 0.5, point[1] - 0.1) == pytest.approx(0.6)
    assert point[0] == pytest.approx(1.0) and point[1] > 0  # ja no segundo trecho
    end, finished = lookahead_point(path, 1.0, 0.9, 0.6)
    assert finished and tuple(end) == (1.0, 1.0)


def test_closest_point():
    path = np.array([[0.0, 0.0], [2.0, 0.0]])
    assert closest_point(path, 0.5, 0.3) == (0, pytest.approx(0.25), pytest.approx(0.3))
    assert closest_point(path, 3.0, 0.0) == (0, 1.0, pytest.approx(1.0))


def test_command_sign_turns_toward_the_path():
    line = np.array([[0.0, 0.0], [10.0, 0.0]])
    assert pure_pursuit(line, Pose2D(0.0, 0.2, 0.0), SPEED, LOOKAHEAD).angular < 0
    assert pure_pursuit(line, Pose2D(0.0, -0.2, 0.0), SPEED, LOOKAHEAD).angular > 0


def test_differential_wheel_speeds_invert_the_kinematics():
    """v = r (wd + we) / 2 e w = r (wd - we) / b."""
    radius, track = 0.045, 0.24
    left, right = differential_wheel_speeds(0.3, 0.5, radius, track)
    assert radius * (right + left) / 2 == pytest.approx(0.3)
    assert radius * (right - left) / track == pytest.approx(0.5)
    wide_left, wide_right = differential_wheel_speeds(0.3, 0.5, radius, track, track_factor=1.5)
    assert radius * (wide_right - wide_left) / (1.5 * track) == pytest.approx(0.5)


def test_bad_inputs_are_refused():
    with pytest.raises(ValueError):
        pure_pursuit(np.array([[0.0, 0.0]]), Pose2D(0, 0, 0), SPEED, LOOKAHEAD)
    with pytest.raises(ValueError):
        pure_pursuit(np.array([[0.0, 0.0], [1.0, 0.0]]), Pose2D(0, 0, 0), SPEED, 0.0)
