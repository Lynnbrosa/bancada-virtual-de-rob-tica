"""O gemeo ao vivo (WS /api/twin) ligado no servidor de verdade.

tests/test_server_live.py testa o router sozinho. Aqui o que se confere e a
ligacao em create_app: com a interface compilada montada em "/", a rota do
WebSocket tem que ter sido incluida antes, senao o StaticFiles a engole.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from bancada.server.app import create_app

ROOT = Path(__file__).parent.parent


@pytest.fixture
def client(tmp_path):
    # Uma pasta de interface qualquer: basta existir para o mount de "/" acontecer.
    web = tmp_path / "dist"
    web.mkdir()
    (web / "index.html").write_text("<!doctype html><title>teste</title>", encoding="utf-8")
    return TestClient(create_app(ROOT / "parts", ROOT / "examples", web_dir=web))


def test_static_mount_is_there(client):
    assert client.get("/").status_code == 200
    assert client.get("/api/health").status_code == 200


def test_twin_websocket_opens_through_the_real_app(client):
    with client.websocket_connect("/api/twin") as ws:
        # Pedido vazio: a rota responde com o erro dela, nao com 404 do StaticFiles.
        ws.send_json({})
        reply = ws.receive_json()
    assert reply["type"] == "error"
    assert reply["errors"] and reply["errors"][0]["message"]


def test_twin_websocket_refuses_another_origin(client):
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/api/twin", headers={"origin": "https://outro.site"}):
            pass
