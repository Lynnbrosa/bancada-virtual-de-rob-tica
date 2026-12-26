"""Gera os documentos deste exemplo: o robo_4_rodas com a estrutura feita de pecas
da oficina (bancada.cad.templates) em vez de uma caixa.

Uso, a partir da raiz do repositorio:

    uv run --no-sync python examples/robo_4_rodas_oficina/gerar.py

Grava dois arquivos:

- robo.yaml: o chassi e a placa furada (chassis_plate). E o que a interface abre.
  Os corpos e as massas sao os do robo_4_rodas: chassi de 600 g e quatro rodas de
  30 g, cilindros de 45 mm de raio.
- robo_completo.yaml: a mesma placa com quatro suportes de motor (motor_bracket) e
  um cubo de eixo D em cada roda (d_hub). Os suportes sao corpos soldados ao chassi
  (junta `fixed`); cada cubo e soldado a sua roda. Os 600 g da estrutura sao
  repartidos entre placa e suportes na proporcao do volume; os 30 g de cada roda,
  entre o cilindro e o cubo. O centro de massa muda um pouco em relacao ao
  robo.yaml, e os numeros que dependem dele tambem.

Por que dois: suporte e cubo sao pecas concavas. A cada compilacao,
bancada.robot.solid decompoe cada peca concava em cascas convexas (CoACD), sem
cache, e isso leva minutos. A placa preenche mais de 90% do proprio fecho convexo
e nao passa por essa etapa.

Nos dois arquivos: mesmas pecas da biblioteca (motores, drivers, bateria), mesmos
fios e juntas das rodas. Os motores ficam deitados, com o eixo de saida na linha da
roda; as poses de motor, suporte e cubo saem de bancada.robot.fit.solve. A altura
da placa e a da face de baixo da base do suporte.

A bateria vai presa embaixo da placa, entre os motores, encostada nela. E uma
escolha de projeto com um motivo: com a placa acima dos motores, a bateria em
cima levaria o centro de massa ainda mais para cima e mudaria mais os
vereditos que dependem dele (tombamento, tracao por eixo). Embaixo, o centro de
massa fica 3,8 mm acima do original, porque a placa e mais alta que a caixa:
tombamento e patinagem mudam ate 4%, os outros vereditos menos de 1%
(tests/test_example_oficina.py). Por isso o berco de bateria (battery_holder, uma
bandeja aberta em cima) nao e usado aqui.

As pecas vao embutidas em `pieces`: o documento fica completo sozinho. Massas e
cotas da estrutura sao escolhas de projeto. Nada aqui foi fabricado nem montado:
a furacao da placa e a grade generica do modelo e nao coincide com os furos dos
suportes, e nem a cinta da bateria nem o espacador dos drivers sao desenhados.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

from bancada.cad import build_solid, templates
from bancada.parts.library import load_library
from bancada.robot.fit import Frame, mount_frame, rpy_from_rotation, solve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MATERIAL = "generico.pla"
MOTOR = "pololu.37d-12v-50-1-encoder"
DRIVER = "pololu.dual-vnh5019-shield"
BATTERY = "generico.lipo-3s-2200mah-30c"

# Escolhas de projeto herdadas do robo_4_rodas (metros, quilogramas).
WHEEL_X, WHEEL_Y, WHEEL_Z = 0.090, 0.110, 0.045
WHEEL_RADIUS, WHEEL_WIDTH = 0.045, 0.010
STRUCTURE_MASS = 0.600
WHEEL_MASS = 0.030
# Escolhas deste exemplo.
PLATE = ("250 mm", "196 mm", "4 mm")
PLATE_HOLES = (5, 3)
PLATE_PITCH = "40 mm"
DRIVER_X = 0.060
# Vao entre a placa e os drivers: o espacador nao e desenhado nem tem massa.
DRIVER_GAP = 0.005

HEADER = """\
# GERADO por gerar.py; nao edite a mao (rode o script de novo).
# Robo de 4 rodas com a estrutura feita de pecas da oficina. Mesmos motores,
# drivers, bateria, fios, juntas e rodas do robo_4_rodas. {what}
# Massas e cotas da estrutura sao escolhas de projeto; nada foi fabricado.
# Poses no referencial do robo: x para a frente, z para cima, z = 0 no chao.
"""
WHAT_PLATE = "Mesmas massas: chassi de\n# 600 g (aqui uma placa furada) e rodas de 30 g."
WHAT_FULL = (
    "Placa, suportes de motor e\n# cubos: os 600 g da estrutura e os 30 g de cada roda "
    "foram repartidos por volume\n# entre as pecas. Compilar este arquivo leva minutos "
    "(decomposicao convexa das\n# pecas concavas, sem cache)."
)


def mm(value: float) -> str:
    return f"{round(value * 1000.0, 4) + 0.0:g} mm"


def deg(value: float) -> str:
    return f"{round(math.degrees(value), 4) + 0.0:g} deg"


def grams(value: float) -> str:
    return f"{round(value * 1000.0, 3):g} g"


def pose(frame: Frame) -> dict:
    return {
        "xyz": [mm(v) for v in frame.pos],
        "rpy": [deg(v) for v in rpy_from_rotation(frame.rot)],
    }


def rot_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def point(doc, name: str):
    return next(m for m in doc.mounts if m.name == name)


def volume(doc) -> float:
    """Volume do solido da peca, em m^3."""
    return float(build_solid(doc).solid.volume) * 1e-9


def solid_body(name: str, piece: str, frame: Frame, mass: float) -> dict:
    return {
        "name": name,
        "geometry": {"shape": "solido", "piece": piece},
        "pose": pose(frame),
        "mass": grams(mass),
    }


def weld(name: str, parent: str, child: str) -> dict:
    return {"name": name, "type": "fixed", "parent": parent, "child": child}


def dump(what: str, document: dict) -> str:
    text = yaml.safe_dump(
        document, sort_keys=False, allow_unicode=True, width=100, default_flow_style=None
    )
    return HEADER.format(what=what) + text


def documents() -> dict[str, str]:
    """Nome do arquivo -> texto. O teste do exemplo confere que os arquivos gravados
    sao os que esta funcao devolve."""
    library = load_library(ROOT / "parts").parts
    motor, battery = library[MOTOR], library[BATTERY]
    (pack,) = battery.envelope
    plate = templates.chassis_plate(
        *PLATE, MATERIAL, holes=PLATE_HOLES, hole_pitch=PLATE_PITCH, name="placa_chassi"
    ).doc
    bracket = templates.motor_bracket(motor, MATERIAL, name="suporte_motor").doc
    hub = templates.d_hub(motor, MATERIAL, name="cubo_d").doc

    shaft = point(motor, "eixo")
    flange = point(motor, "flange")
    shaft_at = mount_frame(shaft)
    # A roda apoia na flange do cubo, que fica do lado do motor: a face de dentro da
    # roda coincide com o ponto `flange` do cubo.
    hub_seat = float(mount_frame(point(hub, "flange")).pos[2])
    plate_top = float(mount_frame(point(plate, "topo")).pos[2])

    wheels, wheel_joints, motors, brackets, hubs = [], [], [], [], []
    plate_z = None
    for end, sx in {"d": 1.0, "t": -1.0}.items():
        for side, sy in {"e": 1.0, "d": -1.0}.items():
            tag = f"{end}{side}"
            # Motor deitado: +Z do motor aponta para fora (para a roda) e o eixo de
            # saida, que fica em -Y do motor, fica do lado de cima.
            rot = rot_z(0.0 if sy > 0 else math.pi) @ rot_x(-math.pi / 2)
            axis = rot[:, 2]
            wheel_inner = sy * (WHEEL_Y - WHEEL_WIDTH / 2)
            # Ao longo do eixo: face do motor, raiz do eixo, assento da roda no cubo.
            along = float(shaft_at.pos[2]) + hub_seat
            origin = np.array([sx * WHEEL_X, wheel_inner, WHEEL_Z]) - axis * along
            origin -= rot @ np.array([shaft_at.pos[0], shaft_at.pos[1], 0.0])
            motor_frame = Frame(rot, origin)

            # Suporte: a posicao do circulo de furos que deixa a base para cima.
            best = None
            for k in range(flange.count):
                frame = solve(point(bracket, "flange"), flange, motor_frame, position=k)
                base = frame @ mount_frame(point(bracket, "base"))
                # O Z do ponto `base` sai da face; para cima quer dizer +z do robo.
                up = float(base.rot[2, 2])
                if best is None or up > best[0]:
                    best = (up, frame, float(base.pos[2]))
            _, bracket_frame, base_z = best
            plate_z = base_z if plate_z is None else plate_z
            assert abs(plate_z - base_z) < 1e-9
            brackets.append((tag, bracket_frame))
            hubs.append((tag, solve(point(hub, "furo"), shaft, motor_frame)))
            wheels.append(
                {
                    "name": f"roda_{tag}",
                    "geometry": {
                        "shape": "cylinder",
                        "radius": mm(WHEEL_RADIUS),
                        "length": mm(WHEEL_WIDTH),
                    },
                    # Cilindro tem eixo em z; girar -90 graus em x leva o eixo para +y.
                    "pose": {
                        "xyz": [mm(sx * WHEEL_X), mm(sy * WHEEL_Y), mm(WHEEL_Z)],
                        "rpy": ["-90 deg", "0 deg", "0 deg"],
                    },
                }
            )
            wheel_joints.append(
                {
                    "name": f"eixo_{tag}",
                    "type": "hinge",
                    "parent": "chassi",
                    "child": f"roda_{tag}",
                    "axis": [0, 0, 1],
                }
            )
            motors.append(
                {
                    "name": f"motor_{tag}",
                    "part": MOTOR,
                    "body": "chassi",
                    "pose": pose(motor_frame),
                    "drives_joint": f"eixo_{tag}",
                }
            )

    plate_frame = Frame(np.eye(3), np.array([0.0, 0.0, plate_z]))
    top = plate_z + plate_top
    driver_z = top + DRIVER_GAP
    wires = yaml.safe_load((ROOT / "examples/robo_4_rodas/robo.yaml").read_text("utf-8"))["wires"]

    # Bateria embaixo da placa, encostada nela, com o comprimento ao longo de x. A
    # origem da bateria e o centro da face de baixo do pack.
    battery_at = Frame(np.eye(3), np.array([0.0, 0.0, plate_z - pack.size_z.si]))
    drivers = [
        {
            "name": name,
            "part": DRIVER,
            "body": "chassi",
            "pose": {"xyz": [mm(x), mm(0.0), mm(driver_z)]},
        }
        for name, x in (("driver_dianteiro", DRIVER_X), ("driver_traseiro", -DRIVER_X))
    ]
    bat = {"name": "bateria", "part": BATTERY, "body": "chassi", "pose": pose(battery_at)}
    mounts = [bat, *drivers, *motors]

    def piece(doc) -> dict:
        return doc.model_dump(mode="json", exclude_none=True)

    # --- robo.yaml: so a placa, com as massas do robo_4_rodas ---
    simple = {
        "schema_version": 2,
        "name": "robo_4_rodas_oficina",
        "bodies": [
            solid_body("chassi", plate.name, plate_frame, STRUCTURE_MASS),
            *[{**w, "mass": grams(WHEEL_MASS)} for w in wheels],
        ],
        "joints": wheel_joints,
        "mounts": mounts,
        "wires": wires,
        "pieces": {plate.name: piece(plate)},
    }

    # --- robo_completo.yaml: massas repartidas por volume ---
    v_plate, v_bracket, v_hub = (volume(d) for d in (plate, bracket, hub))
    v_structure = v_plate + 4 * v_bracket
    v_wheel = math.pi * WHEEL_RADIUS**2 * WHEEL_WIDTH
    m_bracket = round(STRUCTURE_MASS * v_bracket / v_structure, 6)
    m_plate = round(STRUCTURE_MASS - 4 * m_bracket, 6)
    m_hub = round(WHEEL_MASS * v_hub / (v_wheel + v_hub), 6)
    m_wheel = round(WHEEL_MASS - m_hub, 6)
    full = {
        "schema_version": 2,
        "name": "robo_4_rodas_oficina_completo",
        "bodies": [
            solid_body("chassi", plate.name, plate_frame, m_plate),
            *[{**w, "mass": grams(m_wheel)} for w in wheels],
            *[solid_body(f"suporte_{t}", bracket.name, f, m_bracket) for t, f in brackets],
            *[solid_body(f"cubo_{t}", hub.name, f, m_hub) for t, f in hubs],
        ],
        "joints": [
            *wheel_joints,
            *[weld(f"solda_suporte_{t}", "chassi", f"suporte_{t}") for t, _ in brackets],
            *[weld(f"solda_cubo_{t}", f"roda_{t}", f"cubo_{t}") for t, _ in hubs],
        ],
        "mounts": mounts,
        "wires": wires,
        "pieces": {d.name: piece(d) for d in (plate, bracket, hub)},
    }
    return {
        "robo.yaml": dump(WHAT_PLATE, simple),
        "robo_completo.yaml": dump(WHAT_FULL, full),
    }


def main() -> None:
    for name, text in documents().items():
        (HERE / name).write_text(text, encoding="utf-8", newline="\n")
        print(f"gravado {name}")


if __name__ == "__main__":
    main()
