"""O firmware (firmware/core, compilado para o PC) emite o quadro 0x83 que o leitor
do gemeo digital entende. Sem placa: e o mesmo codigo-fonte, rodando em SIL."""

import math

import pytest

from bancada.firmware import ControlConfig, Mode, protocol
from bancada.firmware.config import BusAdc
from bancada.firmware.sil import SilFirmware
from bancada.twin import telemetry as tm
from bancada.twin.telemetry import FrameReader

CPR = 48 * 50 / (2 * math.pi)
ADC = BusAdc.model_validate({"bits": 12, "full_scale": "16.5 V"})


def _firmware(motors: int, **fields) -> SilFirmware:
    cfg = ControlConfig.model_validate(
        {"name": "teste", "loop_rate": "200 Hz", "telemetry_every": 1, **fields}
    )
    return SilFirmware(cfg.payload(motors, CPR), cfg.pwm_steps)


class SilLink:
    """A fila de bytes do firmware em SIL com a cara de uma porta serial."""

    def __init__(self, fw: SilFirmware) -> None:
        self.fw = fw

    def write(self, data: bytes) -> int:
        return self.fw.write(data)

    def read(self, size: int = 1) -> bytes:
        return self.fw.read()

    def close(self) -> None:
        pass


def _step(fw: SilFirmware, time_us: int, counts: list[int], adc: int) -> None:
    fw.set_time(time_us)
    for channel, value in enumerate(counts):
        fw.set_encoder(channel, value)
    fw.set_adc(0, adc)
    fw.poll()


def test_default_is_still_the_phase3_frame():
    fw = _firmware(2)
    _step(fw, 0, [0, 0], 100)
    frames = protocol.FrameParser().feed(fw.read())
    assert [f.type for f in frames] == [protocol.MSG_TELEMETRY]


def test_firmware_emits_the_twin_frame_when_asked_and_the_reader_decodes_it():
    fw = _firmware(2)
    reader = FrameReader(SilLink(fw), ADC)
    assert reader.request_twin_telemetry()
    fw.write(protocol.encode_target(Mode.DUTY, [0.25, -0.5]))
    _step(fw, 0, [0, 0], 3000)
    _step(fw, 5000, [12, -7], 3010)
    _step(fw, 10000, [30, -19], 2990)
    samples = reader.poll()
    assert reader.ignored == 0 and reader.crc_errors == 0
    assert [s.time for s in samples] == pytest.approx([0.0, 0.005, 0.010])
    assert [s.encoder for s in samples] == [(0, 0), (12, -7), (30, -19)]
    assert samples[1].duty == pytest.approx((0.25, -0.5))
    # V = contagem * fundo de escala / (2^bits - 1), o inverso de firmware/loop.py.
    assert [s.bus_voltage for s in samples] == pytest.approx(
        [raw * 16.5 / 4095 for raw in (3000, 3010, 2990)]
    )
    # A HAL nao tem sensor de corrente nem IMU: ausentes, nao zero.
    assert all(s.current is None and s.accel is None and s.gyro is None for s in samples)
    assert all(s.wheel_speed is None for s in samples)


def test_twin_frame_layout_byte_by_byte():
    fw = _firmware(1)
    fw.write(tm.encode_telemetry_select(True))
    fw.write(protocol.encode_target(Mode.DUTY, [0.5]))
    _step(fw, 123456, [-3], 777)
    (frame,) = protocol.FrameParser().feed(fw.read())
    assert frame.type == tm.MSG_TWIN_TELEMETRY and len(frame.payload) == 38 + 8
    assert tm.twin_bus_adc_raw(frame.payload) == 777
    time_us, sample = tm.decode_twin_telemetry(frame.payload)
    assert time_us == 123456 and sample.encoder == (-3,) and sample.duty == (0.5,)
    assert frame.payload[5] == tm.FIELD_ENCODER | tm.FIELD_DUTY | tm.FIELD_BUS_ADC_RAW
    # Campos sem sensor vao zerados.
    assert frame.payload[6 + 8 + 4 :] == bytes(28)


def test_without_the_adc_description_the_voltage_stays_missing():
    fw = _firmware(1)
    reader = FrameReader(SilLink(fw))
    reader.request_twin_telemetry()
    _step(fw, 0, [0], 2000)
    (sample,) = reader.poll()
    assert sample.bus_voltage is None and sample.encoder == (0,)


def test_selection_can_be_undone_and_bad_requests_are_ignored():
    fw = _firmware(1)
    fw.write(tm.encode_telemetry_select(True))
    fw.write(protocol.encode_frame(tm.MSG_TELEMETRY_SELECT, bytes([7])))  # valor invalido
    fw.write(protocol.encode_frame(tm.MSG_TELEMETRY_SELECT, b""))  # tamanho errado
    _step(fw, 0, [0], 1)
    assert [f.type for f in protocol.FrameParser().feed(fw.read())] == [tm.MSG_TWIN_TELEMETRY]
    fw.write(tm.encode_telemetry_select(False))
    _step(fw, 5000, [0], 1)
    assert [f.type for f in protocol.FrameParser().feed(fw.read())] == [protocol.MSG_TELEMETRY]


def test_eight_motors_do_not_fit_and_fall_back_to_the_phase3_frame():
    # 38 + 8 * 8 = 102 bytes, mais que os 96 da carga: o firmware manda o quadro 0x81.
    fw = _firmware(8)
    fw.write(tm.encode_telemetry_select(True))
    _step(fw, 0, [0] * 8, 1)
    assert [f.type for f in protocol.FrameParser().feed(fw.read())] == [protocol.MSG_TELEMETRY]
    fw = _firmware(7)
    fw.write(tm.encode_telemetry_select(True))
    _step(fw, 0, [0] * 7, 1)
    (frame,) = protocol.FrameParser().feed(fw.read())
    assert frame.type == tm.MSG_TWIN_TELEMETRY and len(frame.payload) == 94


def test_read_only_link_cannot_ask_for_the_frame():
    class ReadOnly:
        def write(self, data):
            raise tm.TelemetryError("só de leitura")

        def read(self, size=1):
            return b""

    assert FrameReader(ReadOnly()).request_twin_telemetry() is False


def test_board_that_boots_silent_starts_emitting_when_the_reader_asks():
    # A placa sobe com telemetry_every = 0 (firmware/esp32/src/main.cpp): nenhum quadro.
    fw = _firmware(2, telemetry_every=0)
    _step(fw, 0, [0, 0], 1)
    assert fw.read() == b""
    reader = FrameReader(SilLink(fw), ADC)
    reader.request_twin_telemetry(every=2)
    for k in range(1, 7):
        _step(fw, 5000 * k, [k, -k], 1000)
    samples = reader.poll()
    # Um quadro a cada 2 passos de controle: passos 2, 4 e 6 (o primeiro foi o de cima).
    assert [s.time for s in samples] == pytest.approx([0.005, 0.015, 0.025])
    assert [s.encoder for s in samples] == [(1, -1), (3, -3), (5, -5)]
    # Sem o divisor, o pedido so troca o formato e a placa continua como estava.
    quiet = _firmware(1, telemetry_every=0)
    FrameReader(SilLink(quiet)).request_twin_telemetry(every=None)
    _step(quiet, 0, [0], 1)
    assert quiet.read() == b""
    with pytest.raises(tm.TelemetryError):
        tm.encode_telemetry_select(True, 70000)
