"""Rotas da oficina de CAD no servidor: /api/cad/build, /api/cad/export,
/api/cad/templates e peca por script.

As pecas daqui sao ficticias (uma placa com um furo). O material e o generico.pla
da biblioteca; a massa e conferida contra a densidade lida da propria biblioteca,
nao contra um numero escrito aqui.

Sem o extra `cad` os testes sao pulados.
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("build123d")
from fastapi.testclient import TestClient

from bancada.cad import PecaDoc, check_stl
from bancada.parts import load_library
from bancada.server.app import create_app

ROOT = Path(__file__).parent.parent
MATERIAL = "generico.pla"
MOTOR = "pololu.37d-12v-50-1-encoder"
BATTERY = "generico.lipo-3s-2200mah-30c"
# Placa A x B x C com um furo passante de diametro D, em mm.
A, B, C, D = 40.0, 30.0, 5.0, 8.0


def plate(**params) -> dict:
    return {
        "schema_version": 1,
        "name": "placa_teste",
        "material": MATERIAL,
        "params": {
            "a": f"{A} mm",
            "b": f"{B} mm",
            "espessura": f"{C} mm",
            "d": f"{D} mm",
            **params,
        },
        "features": [
            {
                "id": "base",
                "op": "esboco",
                "plane": "XY",
                "entities": [{"retangulo": {"w": "a", "h": "b"}}],
            },
            {"id": "corpo", "op": "extrudar", "sketch": "base", "distance": "espessura"},
            {
                "id": "furado",
                "op": "furo",
                "on": {"face_de": "corpo", "direcao": "+Z"},
                "at": ["0 mm", "0 mm"],
                "kind": "passante",
                "d": "d",
            },
        ],
        "mounts": [
            {
                "name": "topo",
                "type": "face",
                "at": {
                    "xyz": [0.0, 0.0, C],
                    "unit": "mm",
                    "source": {"note": "PECA FICTICIA do teste do servidor"},
                    "confidence": "estimado",
                },
            }
        ],
    }


def plate_volume(c: float = C) -> float:
    """Volume analitico da placa furada, em m^3."""
    return (A * B * c - math.pi * (D / 2) ** 2 * c) * 1e-9


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(ROOT / "parts", ROOT / "examples"))


@pytest.fixture(scope="module")
def density():
    return load_library(ROOT / "parts").parts[MATERIAL].density.si


def build(client, document=None, **extra) -> dict:
    body = dict(extra)
    if document is not None:
        body["document"] = document
    response = client.post("/api/cad/build", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def test_build_measures_the_exact_solid_in_si(client, density):
    out = build(client, plate())
    assert out["ok"] is True
    assert out["name"] == "placa_teste"
    assert out["volume"] == pytest.approx(plate_volume(), rel=1e-9)
    assert out["mass"] == pytest.approx(density * plate_volume(), rel=1e-9)
    assert out["center_of_mass"] == pytest.approx([0.0, 0.0, C / 2 * 1e-3], abs=1e-9)
    assert out["bounding_box"]["min"] == pytest.approx([-A / 2e3, -B / 2e3, 0.0], abs=1e-9)
    assert out["bounding_box"]["max"] == pytest.approx([A / 2e3, B / 2e3, C * 1e-3], abs=1e-9)
    # Placa com furo no centro: tensor diagonal, e Izz e o maior.
    ixx, iyy, izz = (out["inertia"][i][i] for i in range(3))
    assert izz > iyy > ixx > 0
    # De onde veio a densidade vai junto com a massa.
    material = out["material"]
    assert material["id"] == MATERIAL
    assert material["density"] == density
    assert material["confidence"] == "estimado"
    assert material["review_status"] == "nao_revisado"
    assert {p["name"]: p["text"] for p in out["params"]}["espessura"] == "5 mm"
    assert [f["id"] for f in out["features"]] == ["base", "corpo", "furado"]
    assert out["features"][0]["volume"] is None


def test_build_returns_the_drawing_mesh_in_metres(client):
    mesh = build(client, plate())["mesh"]
    vertices, faces = mesh["vertices"], mesh["faces"]
    assert len(vertices) % 3 == 0 and len(faces) % 3 == 0 and len(faces) > 0
    assert max(faces) == len(vertices) // 3 - 1
    xs, ys, zs = vertices[0::3], vertices[1::3], vertices[2::3]
    assert (min(xs), max(xs)) == pytest.approx((-A / 2e3, A / 2e3), abs=1e-6)
    assert (min(ys), max(ys)) == pytest.approx((-B / 2e3, B / 2e3), abs=1e-6)
    assert (min(zs), max(zs)) == pytest.approx((0.0, C * 1e-3), abs=1e-6)


def test_build_returns_mounts_in_both_forms(client):
    (mount,) = build(client, plate())["mounts"]
    assert mount["info"]["name"] == "topo"
    assert mount["info"]["type"] == "face"
    assert mount["info"]["at"]["pos"] == pytest.approx([0.0, 0.0, C * 1e-3])
    # O documento do ponto volta como foi escrito e serve de ponta fixa no encaixe.
    assert mount["point"]["at"]["xyz"] == [0.0, 0.0, C]
    fit = client.post(
        "/api/fit",
        json={"moving": {"part": MOTOR, "name": "flange"}, "fixed": {"point": mount["point"]}},
    )
    assert fit.status_code == 200


def test_changing_a_parameter_rebuilds_the_piece(client, density):
    thin = build(client, plate())
    thick = build(client, plate(espessura="8 mm"))
    assert thick["volume"] == pytest.approx(plate_volume(8.0), rel=1e-9)
    assert thick["mass"] == pytest.approx(density * plate_volume(8.0), rel=1e-9)
    assert thick["bounding_box"]["max"][2] == pytest.approx(8e-3, abs=1e-9)
    assert thick["mass"] > thin["mass"]


def test_feature_error_names_the_feature(client):
    doc = plate()
    doc["features"].append(
        {"id": "arredondado", "op": "filete", "target": "furado", "edges": "todas", "r": "20 mm"}
    )
    out = build(client, doc)
    assert out["ok"] is False
    assert out["feature"] == "arredondado"
    assert out["message"]
    assert out["kind"] == "feature"


def test_invalid_document_is_a_message_with_the_feature(client):
    doc = plate()
    doc["features"][1]["sketch"] = "nao_existe"
    out = build(client, doc)
    assert out["ok"] is False and out["message"]

    doc = plate()
    doc["features"][2]["kind"] = "torto"
    out = build(client, doc)
    assert out["ok"] is False
    assert out["feature"] == "furado"
    assert out["kind"] == "documento"


def test_broken_reference_names_the_feature_from_the_message(client):
    doc = plate()
    doc["features"][1]["sketch"] = "nao_existe"
    out = build(client, doc)
    assert out["ok"] is False
    assert out["feature"] == "corpo"


def test_build_returns_the_sketches_resolved(client):
    doc = plate()
    doc["features"].insert(
        1,
        {
            "id": "perfil",
            "op": "esboco",
            "plane": "XZ",
            "offset": "espessura",
            "entities": [
                {"linha": {"start": ["0 mm", "0 mm"], "end": ["a / 2", "0 mm"]}},
                {"arco": {"start": ["a / 2", "0 mm"], "through": ["a", "d"], "end": ["0 mm", "b"]}},
                {"linha": {"start": ["0 mm", "b"], "end": ["0 mm", "0 mm"]}},
            ],
        },
    )
    out = build(client, doc)
    assert out["ok"] is True
    base = out["sketches"]["base"]
    assert base["entities"] == [
        {
            "type": "retangulo",
            "w": pytest.approx(A * 1e-3),
            "h": pytest.approx(B * 1e-3),
            "center": [0.0, 0.0],
            "mode": "somar",
        }
    ]
    perfil = out["sketches"]["perfil"]
    assert perfil["offset"] == pytest.approx(C * 1e-3)
    assert [e["type"] for e in perfil["entities"]] == ["linha", "arco", "linha"]
    assert perfil["entities"][1]["through"] == pytest.approx([A * 1e-3, D * 1e-3])
    # Com erro de feature os esbocos continuam vindo: a pagina segue desenhando.
    doc["features"].append(
        {"id": "arredondado", "op": "filete", "target": "furado", "edges": "todas", "r": "20 mm"}
    )
    out = build(client, doc)
    assert out["ok"] is False and set(out["sketches"]) == {"base", "perfil"}


def test_bad_expression_and_unknown_material_are_messages(client):
    out = build(client, plate(espessura="5 bananas"))
    assert out["ok"] is False and "espessura" in out["message"]

    doc = plate()
    doc["material"] = "nao.existe"
    out = build(client, doc)
    assert out["ok"] is False
    assert out["kind"] == "material"
    # O servidor segue de pe.
    assert build(client, plate())["ok"] is True


def test_request_needs_a_document_or_a_script(client):
    assert client.post("/api/cad/build", json={}).status_code == 422
    both = {"document": plate(), "script": "peca.py"}
    assert client.post("/api/cad/build", json=both).status_code == 422


# --- exportar -------------------------------------------------------------------------


def export(client, fmt: str, document: dict):
    return client.post("/api/cad/export", json={"document": document, "format": fmt})


def test_export_step(client):
    response = export(client, "step", plate())
    assert response.status_code == 200
    assert response.content.startswith(b"ISO-10303-21")
    assert response.headers["x-bancada-filename"] == "placa_teste.step"
    assert "attachment" in response.headers["content-disposition"]


def test_export_stl_is_closed_and_oriented_for_printing(client):
    # Placa em pe: a maior face plana fica em X. Orientada para impressao, ela deita.
    doc = plate()
    doc["features"][0]["plane"] = "YZ"
    doc["features"][2]["on"]["direcao"] = "+X"
    response = export(client, "stl", doc)
    assert response.status_code == 200
    assert response.headers["x-bancada-watertight"] == "1"
    assert response.headers["x-bancada-within-tolerance"] == "1"
    check = check_stl(response.content)
    assert check.watertight
    assert check.volume_mm3 == pytest.approx(plate_volume() * 1e9, rel=2e-3)
    # STL binario: 80 bytes de cabecalho, contagem, e 50 bytes por triangulo (normal,
    # tres vertices em float32 e dois bytes de atributo).
    raw = np.frombuffer(response.content, dtype=np.uint8, offset=84).reshape(-1, 50)
    z = raw[:, 12:48].copy().view("<f4").reshape(-1, 3)[:, 2]
    assert float(z.min()) == pytest.approx(0.0, abs=1e-5)
    assert float(z.max()) == pytest.approx(C, abs=1e-5)


def test_export_3mf(client):
    response = export(client, "3mf", plate())
    assert response.status_code == 200
    assert response.content[:2] == b"PK"  # 3MF e um zip
    assert response.headers["x-bancada-filename"] == "placa_teste.3mf"


def test_export_error_is_422_with_the_feature(client):
    doc = plate()
    doc["features"].append(
        {"id": "arredondado", "op": "filete", "target": "furado", "edges": "todas", "r": "20 mm"}
    )
    response = export(client, "step", doc)
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["ok"] is False and detail["feature"] == "arredondado"
    assert client.post("/api/cad/export", json={"document": plate(), "format": "dxf"}).status_code


# --- modelos prontos ------------------------------------------------------------------

TEMPLATE_ARGS = {
    "motor_bracket": {"motor_part": MOTOR, "material_id": MATERIAL},
    "d_hub": {"motor_part": MOTOR, "material_id": MATERIAL},
    "wheel": {"diameter": "90 mm", "width": "10 mm", "material_id": MATERIAL},
    "chassis_plate": {
        "length": "120 mm",
        "width": "80 mm",
        "thickness": "3 mm",
        "material_id": MATERIAL,
    },
    "battery_holder": {"battery_part": BATTERY, "material_id": MATERIAL},
    "sealed_box": {
        "inner_x": "60 mm",
        "inner_y": "40 mm",
        "inner_z": "25 mm",
        "wall": "3 mm",
        "material_id": MATERIAL,
    },
}


def test_templates_are_listed_with_their_arguments(client):
    listed = client.get("/api/cad/templates").json()
    assert {t["id"] for t in listed} == set(TEMPLATE_ARGS)
    bracket = next(t for t in listed if t["id"] == "motor_bracket")
    assert bracket["title"] == "Suporte em L para motor"
    kinds = {a["name"]: a["kind"] for a in bracket["args"]}
    assert kinds["motor_part"] == "peca" and kinds["material_id"] == "material"
    assert kinds["thickness"] == "comprimento"


@pytest.mark.parametrize("template_id", sorted(TEMPLATE_ARGS))
def test_template_documents_come_back_valid(client, template_id):
    """O documento devolvido e o que a pagina vai editar e mandar de volta: tem que
    validar de novo como esta, inclusive a chave `on` dos furos."""
    out = client.post(
        f"/api/cad/templates/{template_id}", json={"args": TEMPLATE_ARGS[template_id]}
    ).json()
    assert out["ok"] is True, out
    assert len(out["pieces"]) == (2 if template_id == "sealed_box" else 1)
    for piece in out["pieces"]:
        doc = PecaDoc.model_validate(piece["document"])
        assert doc.name == piece["name"]
        assert doc.model_dump(mode="json", exclude_none=True) == piece["document"]
        assert piece["yaml"].strip()
        assert isinstance(piece["origins"], dict) and isinstance(piece["notes"], list)


def test_bracket_template_builds_and_declares_its_mounts(client):
    out = client.post(
        "/api/cad/templates/motor_bracket", json={"args": TEMPLATE_ARGS["motor_bracket"]}
    ).json()
    (piece,) = out["pieces"]
    built = build(client, piece["document"])
    assert built["ok"] is True
    assert [m["info"]["name"] for m in built["mounts"]] == ["flange", "base"]
    assert built["mass"] > 0


def test_template_errors_are_messages(client):
    out = client.post("/api/cad/templates/motor_bracket", json={"args": {}}).json()
    assert out["ok"] is False and "motor_part" in out["message"]
    out = client.post("/api/cad/templates/nao_existe", json={"args": {}}).json()
    assert out["ok"] is False and "nao_existe" in out["message"]
    # Peca que nao serve para o modelo: a bateria nao tem flange.
    args = {"motor_part": BATTERY, "material_id": MATERIAL}
    out = client.post("/api/cad/templates/motor_bracket", json={"args": args}).json()
    assert out["ok"] is False and out["message"]


# --- peca por script ------------------------------------------------------------------

GOOD_SCRIPT = """\
import build123d as bd


def build(params):
    return bd.Box(params["lado"], params["lado"], params["altura"])
"""
SLOW_SCRIPT = """\
import time


def build(params):
    time.sleep(600)
"""


@pytest.fixture
def project(tmp_path, monkeypatch):
    folder = tmp_path / "projeto"
    folder.mkdir()
    (folder / "caixa.py").write_text(GOOD_SCRIPT, encoding="utf-8")
    (folder / "lento.py").write_text(SLOW_SCRIPT, encoding="utf-8")
    (tmp_path / "fora.py").write_text(GOOD_SCRIPT, encoding="utf-8")
    monkeypatch.setenv("BANCADA_PROJECT_DIR", str(folder))
    return folder


def test_script_piece_runs_by_path_inside_the_project(client, project, density):
    out = build(
        client,
        script="caixa.py",
        material=MATERIAL,
        params={"lado": "20 mm", "altura": "10 mm"},
    )
    assert out["ok"] is True, out
    assert out["name"] == "caixa"
    assert out["volume"] == pytest.approx(20 * 20 * 10 * 1e-9, rel=1e-9)
    assert out["mass"] == pytest.approx(density * 20 * 20 * 10 * 1e-9, rel=1e-9)
    assert out["mounts"] == [] and out["features"] == []
    assert len(out["mesh"]["faces"]) > 0


def test_script_outside_the_project_is_refused(client, project):
    for path in ("../fora.py", str(project.parent / "fora.py"), "nao_existe.py"):
        out = build(client, script=path, material=MATERIAL)
        assert out["ok"] is False, path
        assert out["kind"].startswith("script:")
    out = build(client, script="caixa.py")
    assert out["ok"] is False and out["kind"] == "material"


def test_script_without_a_project_folder_is_a_message(client, monkeypatch):
    monkeypatch.delenv("BANCADA_PROJECT_DIR", raising=False)
    out = build(client, script="caixa.py", material=MATERIAL)
    assert out["ok"] is False and "BANCADA_PROJECT_DIR" in out["message"]
    # Com o nome do projeto aberto, a pasta e a do exemplo.
    out = build(client, script="nao_existe.py", material=MATERIAL, project="robo_4_rodas")
    assert out["ok"] is False and out["kind"] == "script:caminho"


def test_script_timeout_is_a_message_and_the_server_keeps_answering(client, project, monkeypatch):
    monkeypatch.setenv("BANCADA_CAD_SCRIPT_TIMEOUT", "4")
    result: dict = {}

    def slow() -> None:
        result["out"] = build(client, script="lento.py", material=MATERIAL)

    thread = threading.Thread(target=slow)
    started = time.monotonic()
    thread.start()
    # Enquanto o script espera o tempo limite, outra peca e construida.
    time.sleep(0.5)
    assert thread.is_alive()
    assert build(client, plate())["ok"] is True
    assert client.get("/api/health").status_code == 200
    thread.join(timeout=60)
    assert not thread.is_alive()
    assert time.monotonic() - started < 60
    out = result["out"]
    assert out["ok"] is False
    assert out["kind"] == "script:tempo"
    assert "4" in out["message"]
    assert build(client, plate())["ok"] is True
