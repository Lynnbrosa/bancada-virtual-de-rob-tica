"""WebSocket /api/twin: real e simulado lado a lado, de arquivo gravado e de uma
ligacao ao vivo falsa. A telemetria e sintetica (simulacao do robo exemplo); nao ha
robo nem placa neste teste."""

from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("fastapi")
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from bancada.firmware import protocol
from bancada.io import load_robot, load_scenario
from bancada.parts import load_library
from bancada.server.live import live_router
from bancada.twin import telemetry as tm
from bancada.twin.simulate import simulate_telemetry
from bancada.twin.telemetry import write_csv

ROOT = Path(__file__).parent.parent
EXAMPLE = ROOT / "examples" / "robo_4_rodas"
SAMPLES = 81


def _duty(t):
    return np.full(4, 0.8 if 0.1 <= t < 0.6 else 0.0)


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    """Area de trabalho com um ensaio gravado (sintetico) do robo exemplo."""
    root = tmp_path_factory.mktemp("area")
    run = simulate_telemetry(
        load_robot(EXAMPLE / "robo.yaml"),
        load_library(ROOT / "parts").parts,
        load_scenario(EXAMPLE / "rampa.yaml"),
        np.arange(SAMPLES) * 0.01,
        _duty,
        base_dir=EXAMPLE,
    )
    (root / "ensaios").mkdir()
    write_csv(run.telemetry, root / "ensaios" / "ensaio.csv")
    (root.parent / "fora.csv").write_text("t_s\n0\n", encoding="utf-8")
    return root, run.telemetry


@pytest.fixture(scope="module")
def client(workspace):
    app = FastAPI()
    app.include_router(live_router(ROOT / "parts", workspace[0]))
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def documents():
    return {
        "robot": yaml.safe_load((EXAMPLE / "robo.yaml").read_text(encoding="utf-8")),
        "scenario": yaml.safe_load((EXAMPLE / "rampa.yaml").read_text(encoding="utf-8")),
    }


def twin(client, message):
    frames, others = [], []
    with client.websocket_connect("/api/twin") as ws:
        ws.send_json(message)
        while True:
            item = ws.receive_json()
            (frames if item["type"] == "frame" else others).append(item)
            if item["type"] in ("end", "error"):
                break
    return frames, others


@pytest.fixture
def no_ports(monkeypatch):
    """Qualquer tentativa de abrir uma ligacao de verdade derruba o teste."""

    def forbidden(address):
        raise AssertionError(f"tentou abrir {address}")

    monkeypatch.setattr(tm, "open_transport", forbidden)


def test_recorded_file_streams_one_frame_per_sample(client, documents, monkeypatch, no_ports):
    monkeypatch.delenv("BANCADA_DRY_RUN", raising=False)
    frames, (start, end) = twin(client, {**documents, "source": {"file": "ensaios/ensaio.csv"}})
    assert start["type"] == "start" and start["live"] is False and start["warning"] is None
    assert start["origin"] == "sintetica" and start["delay"] == 0.0
    assert start["motors"] == ["motor_de", "motor_dd", "motor_te", "motor_td"]
    assert len(frames) == SAMPLES == end["samples"]
    assert [f["t"] for f in frames] == pytest.approx([0.01 * k for k in range(SAMPLES)])
    frame = frames[40]
    assert set(frame) == {"type", "t", "real", "sim", "erro"}
    assert {"bus_voltage", "current", "wheel_speed", "accel", "gyro", "duty"} <= set(frame["real"])
    assert len(frame["real"]["wheel_speed"]) == 4 and frame["real"]["duty"] == [0.8] * 4
    # O "real" aqui e a propria simulacao: a diferenca e o arredondamento do arquivo.
    assert abs(frame["erro"]["bus_voltage"]) < 1e-6
    assert frame["sim"]["bus_voltage"] == pytest.approx(frame["real"]["bus_voltage"], abs=1e-6)
    assert frame["sim"]["wheel_speed"] == pytest.approx(frame["real"]["wheel_speed"], abs=1e-6)
    assert frame["real"]["wheel_speed"][0] > 1.0  # a roda esta girando no meio do degrau
    assert end["errors"]["current"]["rms"] < 1e-6
    assert set(end["errors"]["bus_voltage"]) == {"rms", "max", "relative"}


def test_live_address_in_dry_run_uses_the_recorded_file_and_says_so(
    client, documents, monkeypatch, no_ports
):
    monkeypatch.delenv("BANCADA_DRY_RUN", raising=False)
    message = {**documents, "source": {"address": "serial:COM99", "file": "ensaios/ensaio.csv"}}
    frames, (start, end) = twin(client, message)
    assert start["live"] is False and len(frames) == SAMPLES and end["type"] == "end"
    assert "BANCADA_DRY_RUN" in start["warning"] and "serial:COM99" in start["warning"]
    assert "ensaio.csv" in start["warning"]


def test_live_address_alone_in_dry_run_is_refused(client, documents, monkeypatch, no_ports):
    monkeypatch.delenv("BANCADA_DRY_RUN", raising=False)
    frames, (error,) = twin(client, {**documents, "source": {"address": "udp:9000"}})
    assert frames == [] and error["type"] == "error"
    assert "BANCADA_DRY_RUN" in error["errors"][0]["message"]


class FakeBoard:
    """Ligacao falsa em memoria: entrega quadros 0x83 aos poucos, como uma serial."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.written = b""
        self.closed = False

    def write(self, data: bytes) -> int:
        self.written += data
        return len(data)

    def read(self, size: int = 1) -> bytes:
        out, self.data = self.data[:300], self.data[300:]
        return out

    def close(self) -> None:
        self.closed = True


def test_live_link_streams_in_blocks_with_dry_run_off(client, documents, workspace, monkeypatch):
    monkeypatch.setenv("BANCADA_DRY_RUN", "false")
    recorded = workspace[1]
    stream = b"".join(tm.encode_twin_telemetry(s, 4) for s in recorded.samples())
    boards = []

    def fake_open(address):
        boards.append((address, FakeBoard(stream)))
        return boards[-1][1]

    monkeypatch.setattr(tm, "open_transport", fake_open)
    message = {**documents, "source": {"address": "serial:COM7"}, "samples": 70}
    frames, (start, end) = twin(client, message)
    (address, board) = boards[0]
    assert address == "serial:COM7" and board.closed
    # O servidor pediu ao firmware o quadro completo.
    (select,) = protocol.FrameParser().feed(board.written)
    assert select.type == tm.MSG_TELEMETRY_SELECT and select.payload == b"\x01\x01\x00"
    assert start["live"] is True and start["origin"] == "robo" and start["warning"] is None
    assert len(frames) == 70 == end["samples"]
    assert [f["t"] for f in frames] == pytest.approx([0.01 * k for k in range(70)])
    # float32 no quadro: o real difere do simulado so pelo arredondamento.
    assert frames[40]["sim"]["bus_voltage"] == pytest.approx(
        frames[40]["real"]["bus_voltage"], abs=1e-5
    )
    assert frames[65]["sim"]["wheel_speed"] == pytest.approx(
        frames[65]["real"]["wheel_speed"], abs=1e-3
    )
    assert end["errors"]["bus_voltage"]["rms"] < 1e-5


def test_silent_live_link_is_reported_and_closed(client, documents, monkeypatch):
    from bancada.server import live

    monkeypatch.setenv("BANCADA_DRY_RUN", "false")
    monkeypatch.setattr(live, "IDLE_TIMEOUT", 0.05)
    board = FakeBoard(b"")
    monkeypatch.setattr(tm, "open_transport", lambda address: board)
    frames, (error,) = twin(client, {**documents, "source": {"address": "tcp:10.0.0.2:9000"}})
    assert frames == [] and "amostras" in error["errors"][0]["message"]
    assert board.closed


@pytest.mark.parametrize(
    ("change", "where", "text"),
    [
        ({"source": {"file": "../fora.csv"}}, "source", "área de trabalho"),
        ({"source": {"file": "ensaios/nao_existe.csv"}}, "source", "não encontrado"),
        ({"source": {}}, "source", "source.file"),
        ({"source": {"file": "ensaios/ensaio.csv"}, "samples": 10**6}, "samples", "amostras"),
        ({"source": {"file": "ensaios/ensaio.csv"}, "robot": {"name": "x"}}, "robot", "bodies"),
        ({"source": {"file": "ensaios/ensaio.csv"}, "scenario": None}, "scenario", ""),
    ],
)
def test_bad_requests_get_an_error_message(client, documents, no_ports, change, where, text):
    frames, (error,) = twin(client, {**documents, **change})
    assert frames == [] and error["type"] == "error"
    assert error["errors"][0]["where"] == where and text in error["errors"][0]["message"]


def test_other_origin_is_refused(client):
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/api/twin", headers={"origin": "https://outro.site"}):
            pass
