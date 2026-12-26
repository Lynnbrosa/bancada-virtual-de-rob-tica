"""Telemetria: formato, arquivos, quadros, leitura ao vivo com fonte falsa e DRY_RUN."""

import socket
from pathlib import Path

import numpy as np
import pytest

from bancada.firmware import protocol
from bancada.firmware.config import BusAdc
from bancada.twin import telemetry as tm
from bancada.twin.live import side_by_side
from bancada.twin.telemetry import (
    FrameReader,
    Sample,
    Telemetry,
    TelemetryError,
    from_samples,
    open_telemetry,
    open_transport,
    read_telemetry,
)

FIXTURES = Path(__file__).parent / "fixtures" / "twin"


class FakeLink:
    """Fonte em memoria no lugar da serial ou do socket: entrega os bytes aos poucos."""

    def __init__(self, data: bytes, chunk: int = 37) -> None:
        self.data = data
        self.chunk = chunk
        self.closed = False

    def write(self, data: bytes) -> int:
        raise AssertionError("o leitor de telemetria nao pode escrever na ligacao")

    def read(self, size: int = 1) -> bytes:
        out, self.data = self.data[: self.chunk], self.data[self.chunk :]
        return out

    def close(self) -> None:
        self.closed = True


def _full_sample(t: float, k: int) -> Sample:
    return Sample(
        time=t,
        bus_voltage=12.0 - 0.01 * k,
        current=1.5 + 0.1 * k,
        encoder=(10 * k, -10 * k, 7, 2**31 - 1),
        accel=(0.1, -0.2, 9.8),
        gyro=(0.01, 0.02, -0.03),
        duty=(0.5, 0.5, -0.25, 1.0),
    )


# --- arquivos -------------------------------------------------------------------


def test_recorded_csv_and_jsonl_carry_the_same_run():
    a = read_telemetry(FIXTURES / "ensaio_sintetico.csv")
    b = read_telemetry(FIXTURES / "ensaio_sintetico.jsonl")
    assert a.origin == b.origin == tm.ORIGIN_SYNTHETIC
    assert len(a.time) == 51 and a.period == pytest.approx(0.02)
    for name in ("bus_voltage", "current", "encoder", "accel", "gyro", "duty"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
    assert a.encoder.dtype == np.int64 and a.encoder.shape == (51, 4)
    assert a.wheel_speed is None


@pytest.mark.parametrize("suffix", [".csv", ".jsonl"])
def test_file_round_trip_keeps_missing_fields_missing(tmp_path, suffix):
    # Robo sem IMU nem sensor de corrente: as colunas nao existem, nao viram zero.
    original = Telemetry(
        time=np.array([0.0, 0.01, 0.02]),
        bus_voltage=np.array([12.0, 11.9, 11.8]),
        encoder=np.array([[0, 0], [5, 6], [11, 12]]),
        duty=np.array([[0.0, 0.0], [0.5, 0.5], [0.5, 0.5]]),
        origin=tm.ORIGIN_ROBOT,
        notes=["ensaio de teste"],
    )
    path = tmp_path / f"t{suffix}"
    (tm.write_csv if suffix == ".csv" else tm.write_jsonl)(original, path)
    back = read_telemetry(path)
    assert back.origin == tm.ORIGIN_ROBOT and back.notes == ["ensaio de teste"]
    assert back.current is None and back.accel is None and back.gyro is None
    assert np.array_equal(back.encoder, original.encoder)
    assert np.allclose(back.bus_voltage, original.bus_voltage)


def test_bad_files_are_refused_with_the_reason(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("bus_v\n12\n13\n", encoding="utf-8")
    with pytest.raises(TelemetryError, match="t_s"):
        read_telemetry(path)
    path.write_text("t_s,volts\n0,12\n1,12\n", encoding="utf-8")
    with pytest.raises(TelemetryError, match="desconhecida"):
        read_telemetry(path)
    path.write_text("t_s,bus_v\n0,12\n0,12\n", encoding="utf-8")
    with pytest.raises(TelemetryError, match="crescente"):
        read_telemetry(path)
    with pytest.raises(TelemetryError, match="formato"):
        read_telemetry(tmp_path / "t.txt")


def test_column_with_holes_is_dropped_and_reported():
    rows = [Sample(0.0, bus_voltage=12.0, current=1.0), Sample(0.1, bus_voltage=12.0)]
    telemetry = from_samples(rows)
    assert telemetry.current is None and telemetry.bus_voltage is not None
    assert any("current" in note for note in telemetry.notes)


# --- quadros e leitura ao vivo com fonte falsa ------------------------------------


def test_full_frame_round_trip():
    sample = _full_sample(1.234567, 3)
    frame = tm.encode_twin_telemetry(sample, 4)
    # Mesmo enquadramento da Fase 3: o analisador de quadros de la aceita este.
    (parsed,) = protocol.FrameParser().feed(frame)
    assert parsed.type == tm.MSG_TWIN_TELEMETRY and len(parsed.payload) == 38 + 8 * 4
    time_us, back = tm.decode_twin_telemetry(parsed.payload)
    assert time_us == 1234567
    assert back.encoder == sample.encoder
    assert back.bus_voltage == pytest.approx(sample.bus_voltage, rel=1e-6)
    assert back.accel == pytest.approx(sample.accel, rel=1e-6)
    assert back.duty == pytest.approx(sample.duty)

    partial = tm.encode_twin_telemetry(Sample(0.0, encoder=(1, 2)), 2)
    _, back = tm.decode_twin_telemetry(protocol.FrameParser().feed(partial)[0].payload)
    assert back.encoder == (1, 2)
    assert back.bus_voltage is None and back.current is None and back.accel is None
    with pytest.raises(TelemetryError):
        tm.encode_twin_telemetry(sample, tm.MAX_TWIN_MOTORS + 1)


def test_live_reader_over_a_fake_link_with_noise_on_the_line():
    samples = [_full_sample(0.01 * k, k) for k in range(40)]
    stream = b"\x00\xa5\x13lixo"
    for k, sample in enumerate(samples):
        frame = tm.encode_twin_telemetry(sample, 4)
        if k == 17:  # um quadro corrompido no meio: descartado e contado
            frame = frame[:10] + bytes([frame[10] ^ 0xFF]) + frame[11:]
        stream += frame
    link = FakeLink(stream)
    reader = FrameReader(link)
    got = reader.read(39, idle_timeout=0.5)
    assert reader.crc_errors >= 1
    expected = [s for k, s in enumerate(samples) if k != 17]
    assert [s.encoder for s in got] == [s.encoder for s in expected]
    assert [s.time for s in got] == pytest.approx([s.time for s in expected])
    telemetry = from_samples(got, tm.ORIGIN_ROBOT)
    assert telemetry.current[0] == pytest.approx(1.5) and telemetry.accel.shape == (39, 3)


def test_live_reader_gives_up_on_a_silent_link():
    with pytest.raises(TelemetryError, match="0 de 5"):
        FrameReader(FakeLink(b"")).read(5, idle_timeout=0.05)


def test_clock_wrap_is_undone():
    near_wrap = (2**32 - 5000) * 1e-6
    stream = b"".join(
        tm.encode_twin_telemetry(Sample(near_wrap + 0.004 * k, bus_voltage=12.0), 1)
        for k in range(4)
    )
    got = FrameReader(FakeLink(stream)).read(4, idle_timeout=0.5)
    assert np.diff([s.time for s in got]) == pytest.approx([0.004] * 3, abs=2e-6)


def test_phase3_telemetry_frame_fills_only_what_it_carries():
    # O quadro 0x81 da Fase 3: tempo, modo, duty, velocidade, ADC do barramento.
    import struct

    payload = struct.pack("<IBB4fH", 2_000_000, 1, 2, 0.5, -0.5, 3.0, -3.0, 3000)
    frame = protocol.encode_frame(protocol.MSG_TELEMETRY, payload)
    adc = BusAdc(bits=12, full_scale="16.5 V")
    (sample,) = FrameReader(FakeLink(frame), adc).read(1, idle_timeout=0.5)
    assert sample.time == pytest.approx(2.0)
    assert sample.duty == (0.5, -0.5) and sample.wheel_speed == (3.0, -3.0)
    # contagem = V / fundo de escala * (2^bits - 1)  =>  V = 3000 * 16.5 / 4095
    assert sample.bus_voltage == pytest.approx(3000 * 16.5 / 4095)
    assert sample.current is None and sample.encoder is None and sample.accel is None
    # Sem a descricao do ADC a contagem nao vira volts: fica ausente.
    (sample,) = FrameReader(FakeLink(frame)).read(1, idle_timeout=0.5)
    assert sample.bus_voltage is None


# --- DRY_RUN ----------------------------------------------------------------------


@pytest.fixture
def no_external(monkeypatch):
    """Qualquer tentativa de abrir socket ou porta serial derruba o teste."""

    def forbidden(*args, **kwargs):
        raise AssertionError("abriu uma ligacao externa com DRY_RUN ligado")

    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    try:
        import serial

        monkeypatch.setattr(serial, "Serial", forbidden)
    except ImportError:
        pass


@pytest.mark.parametrize("address", ["serial:COM99", "udp:9000", "tcp:192.168.0.50:9000"])
@pytest.mark.parametrize("value", [None, "true", "1", "sim"])
def test_dry_run_keeps_ports_and_sockets_closed(monkeypatch, no_external, address, value):
    if value is None:
        monkeypatch.delenv("BANCADA_DRY_RUN", raising=False)
    else:
        monkeypatch.setenv("BANCADA_DRY_RUN", value)
    with pytest.raises(TelemetryError, match="BANCADA_DRY_RUN"):
        open_transport(address)
    with pytest.raises(TelemetryError, match="BANCADA_DRY_RUN"):
        open_telemetry(address)
    opened = open_telemetry(address, recorded=FIXTURES / "ensaio_sintetico.csv")
    assert not opened.live and "não foi aberto" in opened.warning
    assert len(opened.telemetry.time) == 51


def test_recorded_file_alone_gives_no_warning(monkeypatch, no_external):
    monkeypatch.delenv("BANCADA_DRY_RUN", raising=False)
    opened = open_telemetry(None, recorded=FIXTURES / "ensaio_sintetico.jsonl")
    assert not opened.live and opened.warning is None


def test_with_dry_run_off_the_socket_is_opened(monkeypatch):
    # Nao ha robo: confere so que, liberado, o codigo chega a abrir o socket (falso).
    monkeypatch.setenv("BANCADA_DRY_RUN", "false")
    stream = b"".join(tm.encode_twin_telemetry(_full_sample(0.01 * k, k), 4) for k in range(5))
    opened_with = []

    class FakeSocket:
        def __init__(self, *args):
            self.data = [stream]

        def settimeout(self, value):
            pass

        def bind(self, address):
            opened_with.append(address)

        def recvfrom(self, size):
            if self.data:
                return self.data.pop(), ("192.168.0.50", 1234)
            raise TimeoutError

        def close(self):
            opened_with.append("closed")

    monkeypatch.setattr(socket, "socket", FakeSocket)
    opened = open_telemetry("udp:9000", samples=5)
    assert opened.live and opened.telemetry.origin == tm.ORIGIN_ROBOT
    assert opened_with == [("0.0.0.0", 9000), "closed"]
    assert opened.telemetry.encoder[4, 0] == 40
    with pytest.raises(TelemetryError, match="mal escrito"):
        open_transport("bluetooth:1")


# --- quadros lado a lado ----------------------------------------------------------


def test_side_by_side_frames_are_plain_and_aligned():
    import json

    recorded = read_telemetry(FIXTURES / "ensaio_sintetico.csv")
    counts_per_rad = 48 * 50 / (2 * np.pi)
    frames = list(side_by_side(recorded.samples(), recorded, counts_per_rad))
    assert len(frames) == 51
    json.dumps(frames)  # so tipos simples
    assert frames[0]["t"] == 0.0 and "wheel_speed" not in frames[0]["real"]
    last = frames[-1]
    assert set(last["real"]) == {"bus_voltage", "current", "wheel_speed", "accel", "gyro", "duty"}
    # Real contra ele mesmo: erro zero em todos os sinais.
    assert last["erro"]["bus_voltage"] == pytest.approx(0.0, abs=1e-12)
    assert last["erro"]["wheel_speed"] == pytest.approx([0.0] * 4, abs=1e-9)
    assert last["sim"]["duty"] == last["real"]["duty"]
    # Com atraso de 0,1 s o simulado e lido 0,1 s antes; no comeco ainda nao ha simulado.
    delayed = list(side_by_side(recorded.samples(), recorded, counts_per_rad, delay=0.1))
    assert delayed[0]["sim"] is None and delayed[0]["erro"] == {}
    assert delayed[10]["sim"]["bus_voltage"] == pytest.approx(recorded.bus_voltage[5])


def test_reading_in_blocks_loses_no_sample():
    stream = b"".join(tm.encode_twin_telemetry(_full_sample(0.01 * k, k), 4) for k in range(25))
    reader = FrameReader(FakeLink(stream, chunk=400))
    first, second, third = reader.read(10), reader.read(10), reader.read(5)
    assert [s.encoder[0] for s in first + second + third] == [10 * k for k in range(25)]
    with pytest.raises(TelemetryError, match="0 de 1"):
        reader.read(1, idle_timeout=0.02)


# --- numero errado com cara de certo ----------------------------------------------


def test_csv_columns_go_by_label_not_by_position(tmp_path):
    path = tmp_path / "ensaio.csv"
    path.write_text(
        "t_s,acc_z,acc_x,acc_y,enc_1,enc_0\n0,9.8,1,2,11,10\n1,9.8,1,2,21,20\n", encoding="utf-8"
    )
    telemetry = tm.read_csv(path)
    assert telemetry.accel[0].tolist() == [1.0, 2.0, 9.8]
    assert telemetry.encoder.tolist() == [[10, 11], [20, 21]]
    for header in ("t_s,acc_x,acc_y,acc_y", "t_s,enc_1,enc_2,enc_3"):
        path.write_text(f"{header}\n0,1,2,3\n1,1,2,3\n", encoding="utf-8")
        with pytest.raises(TelemetryError):
            tm.read_csv(path)


def test_not_a_number_is_refused():
    with pytest.raises(TelemetryError, match="tempo"):
        Telemetry(time=np.array([0.0, np.nan, 1.0]))
    with pytest.raises(TelemetryError, match="bus_voltage"):
        Telemetry(time=np.array([0.0, 1.0]), bus_voltage=np.array([12.0, np.nan]))


class _Bytes:
    def __init__(self, data: bytes) -> None:
        self.data = data

    def read(self, size: int = 4096) -> bytes:
        data, self.data = self.data, b""
        return data


def test_late_frame_is_dropped_and_only_a_real_wrap_advances_the_clock():
    def reader(times):
        frames = [tm.encode_twin_telemetry(Sample(time=t, bus_voltage=12.0), 1) for t in times]
        return tm.FrameReader(_Bytes(b"".join(frames)))

    late = reader((1.0, 1.1, 1.05, 1.2))  # antes: 1,05 virava 4296 s
    assert [s.time for s in late.poll()] == pytest.approx([1.0, 1.1, 1.2])
    assert late.late == 1
    # Placa reiniciada: erro claro, e nao um leitor mudo nem um salto no relogio.
    with pytest.raises(TelemetryError, match="reiniciou"):
        reader((1.0, 100.0, 0.01, 0.02, 0.03, 0.04, 0.05)).poll()
    period = 2**32 * 1e-6
    wrap = reader((period - 0.1, period + 0.1))
    assert [s.time for s in wrap.poll()] == pytest.approx([period - 0.1, period + 0.1])
