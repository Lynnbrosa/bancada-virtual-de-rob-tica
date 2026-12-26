"""Desenho detalhado do crawler (GLB de examples/crawler_inspecao/modelo): abre, respeita
a forma da fisica ou avisa na nota, e nao muda nada do modelo simulado.

So le os arquivos gravados; nao precisa do build123d."""

import json
import math
import re
import struct
from pathlib import Path

import numpy as np
import pytest

from bancada.io import load_robot, load_scenario
from bancada.parts import load_library
from bancada.robot.compile import compile_robot, rotation_from_rpy

ROOT = Path(__file__).parent.parent
EXAMPLE = ROOT / "examples" / "crawler_inspecao"
# Os nomes que a tela conhece (web/src/bodyModel.ts).
MATERIALS = {
    "aluminio", "aluminio_preto", "aco", "latao", "borracha", "plastico_preto",
    "plastico_cinza", "acrilico", "vidro", "led", "pcb", "azul", "amarelo",
}  # fmt: skip
WHEELS = {"roda_de": 1, "roda_dd": -1, "roda_te": 1, "roda_td": -1}  # +1 esquerda, -1 direita
MM = 1000.0
FREE = 3.0  # mm: o que passa disso alem da forma fisica tem que estar na nota
# Partes do chassi que saem da caixa fisica -> palavra da nota que avisa o usuario.
NOTED = {
    "esteira": "cinta elo dente_guia pino_do_elo",
    "roletes": "rolete rolete_de_retorno eixo_do_rolete aro_do_rolamento parafuso_do_rolete",
    "suportes": "longarina balancim_dos_roletes suporte_dos_roletes aleta_do_suporte "
    "mancal_do_retorno parafuso_do_motor parafuso_da_longarina parafuso_do_suporte "
    "eixo_da_roda_livre cubo_da_longarina porca_da_roda_livre vedacao_da_longarina",
    "cabine": "placa_lateral base_do_dissipador aleta tela_de_ventilacao parafuso_da_lateral "
    "antepara_da_frente antepara_de_tras grade_da_antepara parafuso_da_antepara tampa "
    "junta_da_tampa janela moldura_da_janela junta_da_janela parafuso_da_janela "
    "base_das_aletas aleta_da_tampa parafuso_da_tampa arruela porca pedestal_do_mastro "
    "parafuso_da_luva parafuso_do_pedestal parafuso_do_pe",
    "conector": "flange_do_conector parafuso_do_conector porca_do_conector luva_do_conector "
    "casca_do_conector miolo_do_conector contato",
    "para-choque": "barra_do_para_choque batente",
    "sensores": "suporte_do_sensor sensor aro_do_sensor janela_do_sensor parafuso_do_sensor",
}


def _matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=float).reshape(4, 4).T
    m = np.eye(4)
    x, y, z, w = node.get("rotation", (0, 0, 0, 1))
    m[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    m[:3, :3] *= np.array(node.get("scale", (1, 1, 1)))
    m[:3, 3] = node.get("translation", (0, 0, 0))
    return m


def read_glb(path: Path) -> dict[str, np.ndarray]:
    """Nome do solido -> vertices em mm, no referencial do corpo (z para cima)."""
    data = path.read_bytes()
    magic, version, length = struct.unpack("<4sII", data[:12])
    assert (magic, version, length) == (b"glTF", 2, len(data))
    size = struct.unpack("<I", data[12:16])[0]
    doc = json.loads(data[20 : 20 + size])
    blob = data[28 + size :]
    # A tela desfaz o y para cima do glTF com +90 graus em x.
    up = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float)
    found: dict[str, np.ndarray] = {}

    def walk(index: int, above: np.ndarray) -> None:
        node = doc["nodes"][index]
        here = above @ _matrix(node)
        if "mesh" in node:
            points = []
            for prim in doc["meshes"][node["mesh"]]["primitives"]:
                acc = doc["accessors"][prim["attributes"]["POSITION"]]
                view = doc["bufferViews"][acc["bufferView"]]
                start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
                points.append(np.frombuffer(blob, "<f4", 3 * acc["count"], start).reshape(-1, 3))
            p = np.concatenate(points).astype(float)
            assert node["name"] not in found, node["name"]
            found[node["name"]] = MM * (p @ here[:3, :3].T + here[:3, 3])
        for child in node.get("children", []):
            walk(child, here)

    for root in doc["scenes"][doc.get("scene", 0)]["nodes"]:
        walk(root, up)
    return found


def kind(name: str) -> str:
    """aluminio__rolete_3 -> rolete"""
    return re.sub(r"_\d+$", "", name.split("__", 1)[1])


def pick(solids: dict[str, np.ndarray], *kinds: str) -> np.ndarray:
    chosen = [v for k, v in solids.items() if kind(k) in kinds]
    assert chosen, kinds
    return np.concatenate(chosen)


def beyond_box(p: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Distancia (mm) de cada ponto a uma caixa centrada; zero dentro dela."""
    return np.linalg.norm(np.maximum(np.abs(p) - half, 0.0), axis=1)


@pytest.fixture(scope="module")
def robot():
    return load_robot(EXAMPLE / "robo.yaml")


@pytest.fixture(scope="module")
def bodies(robot):
    return {b.name: b for b in robot.bodies}


@pytest.fixture(scope="module")
def drawn(robot):
    return {b.name: read_glb(EXAMPLE / b.visual.file) for b in robot.bodies}


def in_robot(points: np.ndarray, body) -> np.ndarray:
    return points @ rotation_from_rpy(body.pose.rpy).T + MM * np.array(body.pose.xyz)


def test_every_body_has_a_small_file_with_known_materials(robot, drawn):
    for body in robot.bodies:
        assert body.visual.note, body.name
        assert (EXAMPLE / body.visual.file).stat().st_size < 3_000_000
        for name in drawn[body.name]:
            assert name.split("__", 1)[0] in MATERIALS, name


def test_track_outside_is_exactly_the_physical_wheels(bodies, drawn):
    """Nos trechos retos e nas voltas: o lugar dos pontos a um raio da linha dos eixos."""
    wheel = bodies["roda_te"]
    radius, half = MM * wheel.geometry.radius, MM * wheel.geometry.length / 2
    belt = in_robot(pick(drawn["chassi"], "cinta", "elo"), bodies["chassi"])
    axle = MM * abs(wheel.pose.xyz[0])
    x = np.maximum(np.abs(belt[:, 0]) - axle, 0.0)
    reach = np.hypot(x, belt[:, 2] - MM * wheel.pose.xyz[2])
    assert reach.max() == pytest.approx(radius, abs=0.01)
    assert reach[x > 0].max() == pytest.approx(radius, abs=0.01)
    assert belt[:, 2].min() == pytest.approx(0.0, abs=0.01)
    side = np.abs(belt[:, 1]) - MM * abs(wheel.pose.xyz[1])
    assert side.max() == pytest.approx(half, abs=0.01)
    assert side.min() == pytest.approx(-half, abs=0.01)
    # A quina que encosta no cano existe no desenho: borda de fora, no raio cheio.
    corner = (reach > radius - 0.01) & (side > half - 0.01)
    assert corner.any()


def test_nothing_drawn_crosses_the_wall_of_the_pipe(bodies, drawn):
    radius = MM * load_scenario(EXAMPLE / "cano.yaml").world.inner_diameter / 2
    wheel = bodies["roda_te"]
    edge = MM * (abs(wheel.pose.xyz[1]) + wheel.geometry.length / 2)
    base = radius - math.sqrt(radius**2 - edge**2)
    gaps = {}
    for name, solids in drawn.items():
        p = in_robot(np.concatenate(list(solids.values())), bodies[name])
        gaps[name] = radius - np.hypot(p[:, 1], p[:, 2] + base - radius).max()
    print({k: round(v, 2) for k, v in gaps.items()})
    # So a esteira encosta (folga zero), como a roda da fisica.
    assert gaps.pop("chassi") == pytest.approx(0.0, abs=0.02)
    assert min(gaps.values()) > 4.0


@pytest.mark.parametrize("name", WHEELS)
def test_wheels_turn_inside_the_track(name, robot, bodies, drawn):
    solids, body = drawn[name], bodies[name]
    p = np.concatenate(list(solids.values()))
    reach = np.hypot(p[:, 0], p[:, 1])
    inner = in_robot(pick(drawn["chassi"], "cinta"), bodies["chassi"])
    x = np.maximum(np.abs(inner[:, 0]) - MM * abs(body.pose.xyz[0]), 0.0)
    hole = np.hypot(x, inner[:, 2] - MM * body.pose.xyz[2]).min()
    assert reach.max() < hole  # gira sem encostar na borracha, que fica parada
    assert reach.max() < MM * body.geometry.radius
    assert np.abs(p[:, 2]).max() < MM * body.geometry.length / 2 + FREE
    # Dentes so no eixo dos motores.
    joint = next(j.name for j in robot.joints if j.child == name)
    driven = any(m.drives_joint == joint for m in robot.mounts)
    assert any(kind(s) == "roda_dentada" for s in solids) == driven
    # O lado de fora do desenho fica do lado de fora do robo.
    face = in_robot(pick(solids, "parafuso_da_roda" if driven else "parafuso_do_aro"), body)
    assert (face[:, 1].mean() - MM * body.pose.xyz[1]) * WHEELS[name] > 2.0


def test_mast_and_head_stay_close_to_the_physical_shape(bodies, drawn):
    mast = np.concatenate(list(drawn["mastro"].values()))
    shape = bodies["mastro"].geometry
    assert np.hypot(mast[:, 0], mast[:, 1]).max() <= MM * shape.radius + FREE + 0.01
    assert np.abs(mast[:, 2]).max() == pytest.approx(MM * shape.length / 2, abs=0.01)
    head = drawn["cabeca_camera"]
    half = MM * np.array(bodies["cabeca_camera"].geometry.size) / 2
    assert beyond_box(np.concatenate(list(head.values())), half).max() <= FREE + 0.01
    # A lente olha para +x e fica centrada no eixo do cano.
    lens = pick(head, "lente")
    assert lens[:, 0].min() > half[0] - FREE
    assert lens[:, 1:].mean(axis=0) == pytest.approx((0.0, 0.0), abs=0.2)


def test_what_leaves_the_chassis_box_is_in_the_note(bodies, drawn):
    note = bodies["chassi"].visual.note
    half = MM * np.array(bodies["chassi"].geometry.size) / 2
    covered = {k: word for word, kinds in NOTED.items() for k in kinds.split()}
    worst: dict[str, float] = {}
    for name, p in drawn["chassi"].items():
        out = float(beyond_box(p, half).max())
        if out > FREE:
            assert kind(name) in covered, f"{name}: {out:.1f} mm fora da caixa sem nota"
            word = covered[kind(name)]
            assert word in note
            worst[word] = max(worst.get(word, 0.0), out)
    print({k: round(v, 1) for k, v in worst.items()})
    assert pick(drawn["chassi"], "contato")[:, 0].max() < 0  # conector atras
    assert pick(drawn["chassi"], "sensor")[:, 0].min() > 0  # sensores na frente


def test_drawing_leaves_room_for_the_mounted_parts(robot, bodies, drawn):
    """Nenhum vertice dentro do corpo de reserva de motor, driver ou bateria."""
    library = load_library(ROOT / "parts").parts
    p = np.concatenate([in_robot(v, bodies[n]) for n, s in drawn.items() for v in s.values()])
    for mount in robot.mounts:
        local = (p - MM * np.array(mount.pose.xyz)) @ rotation_from_rpy(mount.pose.rpy)
        for shape in library[mount.part].envelope:
            q = local - np.array(shape.at.xyz, dtype=float)
            if shape.shape == "box":
                size = MM * np.array([shape.size_x.si, shape.size_y.si, shape.size_z.si])
                inside = (np.abs(q[:, :2]) < size[:2] / 2 - 0.05).all(axis=1)
                top = size[2]
            else:
                inside = np.hypot(q[:, 0], q[:, 1]) < MM * shape.diameter.si / 2 - 0.05
                top = MM * shape.length.si
            inside &= (q[:, 2] > 0.05) & (q[:, 2] < top - 0.05)
            assert not inside.any(), (mount.name, shape.name)


def test_drawing_does_not_change_the_simulated_model(robot):
    library = load_library(ROOT / "parts").parts
    scenario = load_scenario(EXAMPLE / "cano.yaml")
    plain = robot.model_copy(
        update={"bodies": [b.model_copy(update={"visual": None}) for b in robot.bodies]}
    )
    a, b = (
        compile_robot(r, library, scenario, base_dir=EXAMPLE, scenario_dir=EXAMPLE).model
        for r in (robot, plain)
    )
    assert a.ngeom == b.ngeom
    for field in ("body_mass", "body_inertia", "body_ipos", "geom_size", "geom_pos"):
        assert np.array_equal(getattr(a, field), getattr(b, field)), field
