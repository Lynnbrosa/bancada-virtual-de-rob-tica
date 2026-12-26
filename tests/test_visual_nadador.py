"""O desenho detalhado do nadador contra a forma fisica de cada corpo. So le os GLB do repo:
nao precisa do kernel de CAD. O desenho nao entra na conta de nada; o que se confere aqui e
que ele nao mente sobre tamanho, posicao, numero de helices e mao de cada uma."""

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

from bancada.io import load_robot

EXAMPLE = Path(__file__).parent.parent / "examples" / "nadador_inspecao"
MATERIALS = {
    *("aluminio", "aluminio_preto", "aco", "latao", "borracha", "plastico_preto"),
    *("plastico_cinza", "acrilico", "vidro", "led", "pcb", "azul", "amarelo"),
}
MAX_BYTES = 3_000_000
SLACK = 3.0  # mm que o desenho pode passar da forma fisica sem explicacao
MESH = 0.15  # mm: deflexao da malha mais arredondamento
BLADES = 5
# O que sai do casco alem de SLACK, por estar no `note` do corpo e no README: quanto pode
# passar do raio e da popa do cilindro fisico, em mm.
OUTSIDE = {
    "aro_de_protecao": (26.0, 20.0),
    "coluna_do_aro": (0.0, 11.0),
    "parafuso_do_aro": (0.0, 23.0),
    "porca_do_conector": (0.0, 5.0),
    "corpo_do_conector": (0.0, 16.0),
    "miolo_do_conector": (0.0, 10.0),
    "pino_do_conector": (0.0, 14.0),
    "caixa_do_retentor": (0.0, 6.0),
    "retentor": (0.0, 6.0),
    "parafuso_do_retentor": (0.0, 4.0),
}
SPINE = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])  # glTF (y para cima) -> z para cima


def read_glb(path: Path) -> list[tuple[str, np.ndarray]]:
    """(nome, vertices em mm no referencial do corpo) de cada no com malha."""
    data = path.read_bytes()
    magic, version, size = struct.unpack("<4sII", data[:12])
    assert (magic, version, size) == (b"glTF", 2, len(data))
    n = struct.unpack("<I", data[12:16])[0]
    doc, blob = json.loads(data[20 : 20 + n]), data[28 + n :]
    found = []

    def positions(mesh: dict) -> np.ndarray:
        parts = []
        for p in mesh["primitives"]:
            a = doc["accessors"][p["attributes"]["POSITION"]]
            v = doc["bufferViews"][a["bufferView"]]
            start = v.get("byteOffset", 0) + a.get("byteOffset", 0)
            raw = np.frombuffer(blob, "<f4", a["count"] * 3, start)
            parts.append(raw.reshape(-1, 3))
        return np.concatenate(parts).astype(float)

    def walk(index: int, rot: np.ndarray, pos: np.ndarray) -> None:
        node = doc["nodes"][index]
        assert "matrix" not in node and "scale" not in node
        x, y, z, w = node.get("rotation", (0, 0, 0, 1))
        local = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        pos = pos + rot @ np.array(node.get("translation", (0, 0, 0)))
        rot = rot @ local
        if "mesh" in node:
            points = positions(doc["meshes"][node["mesh"]]) @ rot.T + pos
            found.append((node["name"], points @ SPINE.T * 1e3))
        for child in node.get("children", ()):
            walk(child, rot, pos)

    for root in doc["scenes"][doc.get("scene", 0)]["nodes"]:
        walk(root, np.eye(3), np.zeros(3))
    return found


@pytest.fixture(scope="module")
def bodies():
    return {b.name: b for b in load_robot(EXAMPLE / "robo.yaml").bodies}


@pytest.fixture(scope="module")
def drawings(bodies):
    return {name: read_glb(EXAMPLE / b.visual.file) for name, b in bodies.items()}


def points_of(drawing, *names) -> np.ndarray:
    return np.concatenate([p for label, p in drawing if label.split("__")[1] in names])


def radius(points: np.ndarray) -> float:
    return float(np.hypot(points[:, 0], points[:, 1]).max())


def test_files_are_small_and_every_solid_has_a_known_material(bodies, drawings):
    for name, body in bodies.items():
        assert (EXAMPLE / body.visual.file).stat().st_size < MAX_BYTES
        assert body.visual.note
        assert drawings[name]
        for label, _ in drawings[name]:
            assert label.split("__")[0] in MATERIALS, label


def test_hull_drawing_stays_within_the_physical_cylinder(bodies, drawings):
    g, drawing = bodies["casco"].geometry, drawings["casco"]
    r, half = g.radius * 1e3, g.length * 1e3 / 2
    for label, p in drawing:
        aside, aft = OUTSIDE.get(label.split("__")[1], (SLACK, SLACK))
        assert radius(p) <= r + aside + MESH, label
        assert -p[:, 2].min() <= half + aft + MESH, label
        assert p[:, 2].max() <= half + MESH, label  # nada passa do nariz
    # O domo termina no nariz do cilindro (z do corpo = frente do robo) e a tampa na popa.
    assert points_of(drawing, "domo")[:, 2].max() == pytest.approx(half, abs=MESH)
    assert points_of(drawing, "tampa_traseira")[:, 2].min() == pytest.approx(-half, abs=MESH)
    # Conector no alto: o x do corpo aponta para baixo do robo.
    assert points_of(drawing, "corpo_do_conector")[:, 0].max() < 0


def test_guard_ring_clears_the_blades(bodies, drawings):
    """O aro, em volta de cada eixo de helice, fica fora do disco varrido pelas pas."""
    ring = points_of(drawings["casco"], "aro_de_protecao")
    for name in ("helice_e", "helice_d"):
        y = (bodies[name].pose.xyz[1] - bodies["casco"].pose.xyz[1]) * 1e3
        gap = np.hypot(ring[:, 0], ring[:, 1] - y).min() - bodies[name].propeller.diameter * 500
        assert gap > 1.0


def test_keel_drawing_fills_the_physical_box(bodies, drawings):
    points = np.concatenate([p for _, p in drawings["quilha"]])
    size = np.ptp(points, axis=0)
    assert size == pytest.approx(np.array(bodies["quilha"].geometry.size) * 1e3, abs=MESH)
    assert points.max(0) == pytest.approx(-points.min(0), abs=MESH)


@pytest.mark.parametrize("name", ["helice_e", "helice_d"])
def test_propeller_has_five_blades_of_the_right_size_and_hand(bodies, drawings, name):
    body, drawing = bodies[name], drawings[name]
    blades = [p for label, p in drawing if label == "azul__pa"]
    assert len(blades) == BLADES
    hub = points_of(drawing, "cubo", "ogiva")
    half = body.geometry.length * 500
    assert radius(hub) == pytest.approx(body.geometry.radius * 1e3, abs=MESH)
    assert hub[:, 2].max() == pytest.approx(half, abs=MESH)
    assert -half - SLACK - MESH <= hub[:, 2].min() <= -half  # a ogiva aponta para tras
    r_tip = body.propeller.diameter * 500
    pitch = body.propeller.diameter * 1e3  # P/D = 1,0, o do grafico citado no robo.yaml
    for blade in blades:
        assert radius(blade) == pytest.approx(r_tip, abs=0.5)
        # Rosca direita: z cresce com o angulo, z = P theta / (2 pi). O passo sai da reta
        # ajustada aos pontos perto de 0,7 R; o sinal e a mao.
        r = np.hypot(blade[:, 0], blade[:, 1])
        belt = blade[np.abs(r / r_tip - 0.7) < 0.06]
        assert len(belt) > 20
        middle = belt.mean(0)
        angle = np.arctan2(belt[:, 1], belt[:, 0]) - math.atan2(middle[1], middle[0])
        angle = (angle + math.pi) % (2 * math.pi) - math.pi
        slope = np.polyfit(angle, belt[:, 2], 1)[0] * 2 * math.pi
        assert (slope > 0) == (body.propeller.hand == "right")
        assert abs(slope) == pytest.approx(pitch, rel=0.1)
