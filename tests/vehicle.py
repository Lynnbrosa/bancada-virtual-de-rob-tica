"""Robo de 4 rodas de teste, montado com as pecas ficticias de tests/fixtures.

As cotas sao de projeto, escolhidas para que cada variante caia num regime
diferente do calculo analitico. Nao representam nenhum robo real.
"""

from bancada.parts import load_library
from bancada.robot.schema import Robot
from bancada.scenario.schema import Scenario
from tests.test_parts import FIXTURES

WHEEL_X = 100  # mm, meia distancia entre eixos
WHEEL_Y = 120  # mm
WHEEL_R = 45  # mm


def library():
    return load_library(FIXTURES).parts


def robot_dict(chassis_mass="1 kg", chassis_height="50 mm") -> dict:
    height_mm = float(chassis_height.split()[0])
    bodies = [
        {
            "name": "chassi",
            "geometry": {"shape": "box", "size": ["300 mm", "180 mm", chassis_height]},
            "pose": {"xyz": ["0 mm", "0 mm", f"{30 + height_mm / 2} mm"]},
            "mass": chassis_mass,
        }
    ]
    joints, mounts, wires = [], [], []
    mounts.append(
        {
            "name": "bat",
            "part": "teste.bateria-ficticia",
            "body": "chassi",
            "pose": {"xyz": ["0 mm", "0 mm", "40 mm"]},
        }
    )
    for d in ("drv_a", "drv_b"):
        mounts.append(
            {
                "name": d,
                "part": "teste.driver-ficticio",
                "body": "chassi",
                "pose": {"xyz": ["0 mm", "0 mm", "40 mm"]},
            }
        )
        wires.append({"a": f"{d}.vin", "b": "bat.out"})
    corners = {
        "fl": (1, 1, "drv_a.m1"),
        "fr": (1, -1, "drv_a.m2"),
        "rl": (-1, 1, "drv_b.m1"),
        "rr": (-1, -1, "drv_b.m2"),
    }
    for name, (sx, sy, channel) in corners.items():
        xyz = [f"{sx * WHEEL_X} mm", f"{sy * WHEEL_Y} mm", f"{WHEEL_R} mm"]
        bodies.append(
            {
                "name": f"roda_{name}",
                "geometry": {"shape": "cylinder", "radius": f"{WHEEL_R} mm", "length": "20 mm"},
                # Cilindro tem eixo em z; girar -90 graus em x leva o eixo para +y,
                # e velocidade positiva da junta passa a ser rodar para a frente.
                "pose": {"xyz": xyz, "rpy": ["-90 deg", "0 deg", "0 deg"]},
                "mass": "50 g",
            }
        )
        joints.append(
            {
                "name": f"eixo_{name}",
                "type": "hinge",
                "parent": "chassi",
                "child": f"roda_{name}",
                "axis": [0, 0, 1],
            }
        )
        mounts.append(
            {
                "name": f"motor_{name}",
                "part": "teste.motor-ficticio",
                "body": "chassi",
                "pose": {"xyz": [f"{sx * WHEEL_X} mm", f"{sy * 80} mm", f"{WHEEL_R} mm"]},
                "drives_joint": f"eixo_{name}",
            }
        )
        wires.append({"a": f"motor_{name}.power", "b": channel})
    return {
        "name": "teste_4rodas",
        "bodies": bodies,
        "joints": joints,
        "mounts": mounts,
        "wires": wires,
    }


def robot(chassis_mass="1 kg", chassis_height="50 mm") -> Robot:
    return Robot.model_validate(robot_dict(chassis_mass, chassis_height))


def ramp(friction: float, angle="0 deg") -> Scenario:
    return Scenario.model_validate(
        {
            "name": "rampa",
            "world": {
                "type": "ramp",
                "angle": angle,
                "length": "20 m",
                "width": "4 m",
                "friction": {
                    "value": friction,
                    "unit": "dimensionless",
                    "source": {"note": "valor escolhido para o teste"},
                    "confidence": "estimado",
                },
            },
        }
    )
