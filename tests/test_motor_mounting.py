"""Motores montados de verdade: o eixo de saida na linha da junta que ele aciona, e a
massa da peca no centro do corpo, nao na origem da peca."""

import itertools
import math
from pathlib import Path

import numpy as np
import pytest

from bancada.design import WheeledSpec, wheeled_robot
from bancada.io import load_robot, load_scenario
from bancada.parts import load_library
from bancada.parts.geometry import envelope_center
from bancada.robot.compile import compile_robot, rotation_from_rpy
from bancada.robot.fit import Frame, mount_frame
from bancada.robot.schema import Robot

ROOT = Path(__file__).parent.parent
EXAMPLES = {
    "robo_4_rodas": "rampa.yaml",
    "crawler_tubulacao": "cano.yaml",
    "nadador_inspecao": "cano.yaml",
    "crawler_inspecao": "cano.yaml",
    "braco_de_mesa": "mesa.yaml",
    "quadrupede": "piso.yaml",
}
MOTOR = "pololu.37d-12v-50-1-encoder"


@pytest.fixture(scope="module")
def library():
    report = load_library(ROOT / "parts")
    assert report.ok, report.errors
    return report.parts


def generated(library) -> Robot:
    spec = WheeledSpec(
        name="gerado",
        chassis_length="250 mm",
        chassis_width="160 mm",
        chassis_height="40 mm",
        chassis_mass="600 g",
        wheel_radius="45 mm",
        wheel_width="10 mm",
        wheel_mass="30 g",
        wheelbase="180 mm",
        track="220 mm",
        motor=MOTOR,
        driver="pololu.dual-vnh5019-shield",
        battery="generico.lipo-3s-2200mah-30c",
    )
    return Robot.model_validate(wheeled_robot(spec, library))


def robot_of(name: str, library) -> Robot:
    if name == "gerado":
        return generated(library)
    return load_robot(ROOT / "examples" / name / "robo.yaml")


def motor_frames(robot: Robot) -> dict[str, tuple[str, Frame]]:
    return {
        m.name: (m.drives_joint, Frame(rotation_from_rpy(m.pose.rpy), np.array(m.pose.xyz)))
        for m in robot.mounts
        if m.drives_joint
    }


@pytest.mark.parametrize("name", [*EXAMPLES, "gerado"])
def test_motor_shaft_is_on_the_line_of_its_joint(name, library):
    robot = robot_of(name, library)
    shaft = next(p for p in library[MOTOR].mounts if p.type == "eixo_d")
    joints = {j.name: j for j in robot.joints}
    bodies = {b.name: b for b in robot.bodies}
    motors = motor_frames(robot)
    assert motors
    for motor, (joint_name, frame) in motors.items():
        tip = frame @ mount_frame(shaft)
        child = bodies[joints[joint_name].child]
        axis = rotation_from_rpy(child.pose.rpy) @ np.array(joints[joint_name].axis, dtype=float)
        axis /= np.linalg.norm(axis)
        assert abs(axis @ tip.rot[:, 2]) == pytest.approx(1.0, abs=1e-9), motor
        # Distancia entre as duas retas paralelas; a cota do exemplo tem 1 micron.
        gap = np.array(child.pose.xyz) - tip.pos
        assert np.linalg.norm(gap - (gap @ axis) * axis) < 1e-5, motor
        # O eixo aponta para o corpo que ele gira.
        assert gap @ tip.rot[:, 2] > 0, motor


@pytest.mark.parametrize("name", [*EXAMPLES, "gerado"])
def test_motor_bodies_do_not_cross_each_other(name, library):
    """Suficiente, nao necessario: ha um plano que separa cada par de corpos, testado
    nas direcoes dos eixos e na da menor distancia entre as linhas de centro."""
    body = library[MOTOR].envelope[0]
    length, radius = body.length.si, body.diameter.si / 2
    ends = {
        k: (f.pos, f.pos - length * f.rot[:, 2])
        for k, (_, f) in motor_frames(robot_of(name, library)).items()
    }
    s = np.linspace(0.0, 1.0, 71)[:, None]
    for (a, (a0, a1)), (b, (b0, b1)) in itertools.combinations(ends.items(), 2):
        pa, pb = a0 + s * (a1 - a0), b0 + s * (b1 - b0)
        d = pa[:, None] - pb[None]
        k = np.unravel_index(np.linalg.norm(d, axis=2).argmin(), d.shape[:2])
        separated = False
        for n in (d[k], a1 - a0, b1 - b0):
            if np.linalg.norm(n) < 1e-9:
                continue
            n = n / np.linalg.norm(n)
            # Projecao de um cilindro em n: o segmento mais r * sen(angulo) de cada lado.
            spans = []
            for p, q in ((a0, a1), (b0, b1)):
                u = (q - p) / np.linalg.norm(q - p)
                r = radius * math.sqrt(max(0.0, 1.0 - float(u @ n) ** 2))
                spans.append((min(p @ n, q @ n) - r, max(p @ n, q @ n) + r))
            if spans[0][1] <= spans[1][0] or spans[1][1] <= spans[0][0]:
                separated = True
        assert separated, (a, b)


def test_center_of_the_envelope(library):
    # Bateria: caixa de 24 mm apoiada na origem. Motor, a mao: corpo, ressalto e eixo.
    assert envelope_center(library["generico.lipo-3s-2200mah-30c"].envelope) == pytest.approx(
        (0.0, 0.0, 0.012)
    )
    v = [37**2 * 70, 12**2 * 6.5, 6**2 * 15.5]
    y = (v[1] + v[2]) * -7 / sum(v)
    z = (v[0] * -35 + v[1] * 3.25 + v[2] * 14.25) / sum(v)
    assert envelope_center(library[MOTOR].envelope) == pytest.approx(
        (0.0, y / 1000, z / 1000), abs=2e-5
    )
    assert envelope_center([]) == (0.0, 0.0, 0.0)


def test_part_mass_sits_at_the_center_of_its_body(library):
    folder = ROOT / "examples" / "robo_4_rodas"
    robot = load_robot(folder / "robo.yaml")
    compiled = compile_robot(robot, library, load_scenario(folder / "rampa.yaml"), base_dir=folder)
    chassis = next(b for b in robot.bodies if b.name == "chassi")
    for mount in robot.mounts:
        part = library[mount.part]
        geom = compiled.model.geom(f"mount_{mount.name}")
        expected = (
            np.array(mount.pose.xyz)
            + rotation_from_rpy(mount.pose.rpy) @ np.array(envelope_center(part.envelope))
            - np.array(chassis.pose.xyz)
        )
        assert geom.pos == pytest.approx(expected, abs=1e-8), mount.name
        assert compiled.model.geom_bodyid[geom.id] == compiled.model.body("chassi").id
