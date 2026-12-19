"""Modelo 3D real da peca servido a interface: GET /api/parts/{id}/model.glb.

O servidor so entrega o que ja esta na pasta local de modelos (BANCADA_MODELS_DIR)
e nunca baixa nada. O STEP do fabricante nao esta no repo: o caminho e testado com
o STEP sintetico de tests/test_cad_part_model.py.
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
