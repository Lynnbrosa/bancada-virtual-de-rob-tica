"""Modelo 3D real da peca servido a interface: GET /api/parts/{id}/model.glb.

O servidor so entrega o que ja esta na pasta local de modelos (BANCADA_MODELS_DIR)
e nunca baixa nada. O STEP do fabricante nao esta no repo: o caminho e testado com
o STEP sintetico de tests/test_cad_part_model.py.

No fim do arquivo: POST /api/robot/meshes, a malha de desenho dos corpos feitos na
oficina (`shape: solido`), conferida com o exemplo robo_4_rodas_oficina.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from bancada.cad import part_model
from bancada.parts import load_library
from bancada.server.app import create_app

ROOT = Path(__file__).parent.parent
MOTOR = "pololu.37d-12v-50-1-encoder"
BATTERY = "generico.lipo-3s-2200mah-30c"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("BANCADA_MODELS_DIR", str(tmp_path / "models"))
    return TestClient(create_app(ROOT / "parts", ROOT / "examples"))


@pytest.fixture(scope="module")
def motor():
    return load_library(ROOT / "parts").parts[MOTOR]


def glb_bounds(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Caixa envolvente do GLB no referencial da peca (z para cima).

    Aplica a rotacao do no raiz e desfaz a convencao do glTF (y para cima):
    (x, y, z) da peca = (x, -z, y) do glTF. E a mesma conta que a interface faz.
    """
    assert data[:4] == b"glTF"
    length = struct.unpack("<I", data[12:16])[0]
    doc = json.loads(data[20 : 20 + length])
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for node in doc["nodes"]:
        if "mesh" not in node:
            continue
        x, y, z, w = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
        rot = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        for primitive in doc["meshes"][node["mesh"]]["primitives"]:
            accessor = doc["accessors"][primitive["attributes"]["POSITION"]]
            corners = np.array(
                [
                    [(accessor["min"], accessor["max"])[k][axis] for axis, k in enumerate(pick)]
                    for pick in np.ndindex(2, 2, 2)
                ]
            )
            world = corners @ rot.T
            part = np.column_stack([world[:, 0], -world[:, 2], world[:, 1]])
            lo, hi = np.minimum(lo, part.min(axis=0)), np.maximum(hi, part.max(axis=0))
    return lo, hi


def test_no_local_model_is_404_and_nothing_is_listed(client):
    assert client.get("/api/parts/models").json() == []
    # Peca com model_3d registrado, mas sem o arquivo nesta maquina.
    assert client.get(f"/api/parts/{MOTOR}/model.glb").status_code == 404
    # Peca sem model_3d.
    assert client.get(f"/api/parts/{BATTERY}/model.glb").status_code == 404
    # Peca que nao existe.
    assert client.get("/api/parts/nao.existe/model.glb").status_code == 404
    assert not (Path(part_model.models_dir())).exists()  # nada foi criado nem baixado


def test_unreadable_local_step_is_404_not_500(client, motor):
    source = part_model.local_path(motor)
    source.parent.mkdir(parents=True)
    source.write_text("isto nao e um STEP", encoding="utf-8")
    assert client.get("/api/parts/models").json() == [MOTOR]
    assert client.get(f"/api/parts/{MOTOR}/model.glb").status_code == 404
    assert [p.name for p in source.parent.iterdir()] == [source.name]  # sem resto de conversao


def test_local_step_is_converted_once_and_served_in_the_part_frame(client, motor):
    pytest.importorskip("build123d", exc_type=ImportError)
    from tests.test_cad_part_model import synthetic_motor_step

    source = part_model.local_path(motor)
    source.parent.mkdir(parents=True)
    synthetic_motor_step(source)

    assert client.get("/api/parts/models").json() == [MOTOR]
    response = client.get(f"/api/parts/{MOTOR}/model.glb")
    assert response.status_code == 200
    assert response.headers["content-type"] == "model/gltf-binary"

    # Mesmas cotas do corpo de reserva, no referencial da peca: corpo de 37 mm de
    # diametro para -Z (70 mm), ressalto e eixo para +Z (6,5 + 15,5 mm), eixo
    # deslocado 7 mm em -Y.
    lo, hi = glb_bounds(response.content)
    assert lo == pytest.approx([-0.0185, -0.0185, -0.070], abs=2e-5)
    assert hi == pytest.approx([0.0185, 0.0185, 0.022], abs=2e-5)

    # Guardado ao lado do STEP e reaproveitado: o segundo pedido nao converte de novo.
    cached = source.with_suffix(".glb")
    assert cached.read_bytes() == response.content
    stamp = cached.stat().st_mtime_ns
    assert client.get(f"/api/parts/{MOTOR}/model.glb").content == response.content
    assert cached.stat().st_mtime_ns == stamp
    assert sorted(p.name for p in source.parent.iterdir()) == sorted([source.name, cached.name])


# --- POST /api/robot/meshes: malha de desenho dos corpos feitos na oficina ---------


def _shop_robot() -> dict:
    import yaml

    path = ROOT / "examples" / "robo_4_rodas_oficina" / "robo.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _mesh_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def test_meshes_of_a_robot_without_shop_bodies_is_empty(client):
    import yaml

    robot = yaml.safe_load((ROOT / "examples/robo_4_rodas/robo.yaml").read_text(encoding="utf-8"))
    reply = client.post("/api/robot/meshes", json={"document": robot})
    assert reply.status_code == 200
    assert reply.json() == {"bodies": {}, "meshes": {}, "mounts": {}, "errors": {}}


def test_mesh_of_the_shop_chassis_is_the_plate_in_metres_in_the_body_frame(client):
    pytest.importorskip("build123d")
    from bancada import cad
    from bancada.cad.schema import PecaDoc

    robot = _shop_robot()
    reply = client.post("/api/robot/meshes", json={"document": robot})
    assert reply.status_code == 200
    data = reply.json()
    assert data["bodies"] == {"chassi": "placa_chassi"}
    assert data["errors"] == {}
    mesh = data["meshes"]["placa_chassi"]
    vertices = np.array(mesh["vertices"]).reshape(-1, 3)
    faces = np.array(mesh["faces"]).reshape(-1, 3)
    assert faces.min() == 0 and faces.max() == len(vertices) - 1
    # Referencial da peca: origem no centro da face de baixo, z para cima.
    np.testing.assert_allclose(vertices.min(axis=0), [-0.125, -0.098, 0.0], atol=2e-6)
    np.testing.assert_allclose(vertices.max(axis=0), [0.125, 0.098, 0.004], atol=2e-6)
    # Malha fechada com a normal para fora: o volume bate com o do solido exato. A
    # diferenca e a tesselacao dos furos e dos cantos (deflexao de 0,05 mm).
    exact = cad.build_solid(PecaDoc.model_validate(robot["pieces"]["placa_chassi"])).solid.volume
    assert _mesh_volume(vertices, faces) == pytest.approx(exact * 1e-9, rel=2e-3)


def test_meshes_are_built_once_per_shape(client, monkeypatch):
    pytest.importorskip("build123d")
    from bancada import cad

    calls = []
    real = cad.build_solid
    monkeypatch.setattr(cad, "build_solid", lambda doc: calls.append(doc.name) or real(doc))
    robot = _shop_robot()
    first = client.post("/api/robot/meshes", json={"document": robot}).json()
    # Mover o corpo ou trocar o material nao muda a forma: nada e reconstruido.
    robot["bodies"][0]["pose"]["xyz"] = ["0 mm", "0 mm", "80 mm"]
    second = client.post("/api/robot/meshes", json={"document": robot}).json()
    assert calls == ["placa_chassi"]
    assert second == first
    # Mudar um parametro muda a forma.
    robot["pieces"]["placa_chassi"]["params"]["espessura"] = "6 mm"
    third = client.post("/api/robot/meshes", json={"document": robot}).json()
    assert calls == ["placa_chassi", "placa_chassi"]
    top = np.array(third["meshes"]["placa_chassi"]["vertices"]).reshape(-1, 3)[:, 2].max()
    assert top == pytest.approx(0.006, abs=2e-6)


def test_mesh_of_a_missing_or_broken_piece_is_an_error_entry_not_a_failure(client):
    pytest.importorskip("build123d")
    robot = _shop_robot()
    robot["bodies"].append(
        {
            "name": "solto",
            "geometry": {"shape": "solido", "piece": "nao_existe"},
            "mass": "10 g",
        }
    )
    robot["pieces"]["placa_chassi"]["params"]["espessura"] = "0 mm"
    data = client.post("/api/robot/meshes", json={"document": robot}).json()
    assert data["bodies"] == {"chassi": "placa_chassi", "solto": "nao_existe"}
    assert data["meshes"] == {}
    assert set(data["errors"]) == {"placa_chassi", "nao_existe"}
    assert "nao_existe" in data["errors"]["nao_existe"]


def test_meshes_reject_a_document_that_is_not_a_robot(client):
    reply = client.post("/api/robot/meshes", json={"document": {"name": "x"}})
    assert reply.status_code == 422
