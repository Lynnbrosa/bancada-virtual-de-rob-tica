"""Protocolo de bytes entre o PC e o firmware. Espelho de firmware/core/protocol.h.

Quadro:  0xA5 | tipo | tamanho | carga | crc8(tipo, tamanho, carga)
Numeros em little-endian.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

SYNC = 0xA5
MAX_PAYLOAD = 96
MAX_ADC = 4

MSG_TARGET = 0x01
MSG_HIL_SENSORS = 0x02
MSG_CONFIG = 0x03
MSG_TELEMETRY = 0x81
MSG_HIL_ACTUATORS = 0x82


def crc8(data: bytes) -> int:
    """CRC-8 com polinomio 0x07 e valor inicial 0 (CRC-8/SMBUS).

    Valor de conferencia do catalogo de CRCs: crc8(b"123456789") == 0xF4.
    """
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def encode_frame(msg_type: int, payload: bytes) -> bytes:
    if len(payload) > MAX_PAYLOAD:
        raise ValueError(f"carga de {len(payload)} bytes nao cabe num quadro ({MAX_PAYLOAD})")
    body = bytes([msg_type, len(payload)]) + payload
    return bytes([SYNC]) + body + bytes([crc8(body)])


def encode_target(mode: int, targets) -> bytes:
    values = [float(v) for v in targets]
    return encode_frame(MSG_TARGET, struct.pack(f"<BB{len(values)}f", mode, len(values), *values))


def encode_hil_sensors(seq: int, time_us: int, counts, adc) -> bytes:
    counts = [int(c) for c in counts]
    adc = (list(adc) + [0] * MAX_ADC)[:MAX_ADC]
    payload = struct.pack(
        f"<HIB{len(counts)}i{MAX_ADC}H",
        seq & 0xFFFF,
        time_us & 0xFFFFFFFF,
        len(counts),
        *[_wrap_i32(c) for c in counts],
        *adc,
    )
    return encode_frame(MSG_HIL_SENSORS, payload)


def _wrap_i32(value: int) -> int:
    """Contagem de encoder como inteiro de 32 bits com sinal (da a volta, como no hardware)."""
    return (value + 2**31) % 2**32 - 2**31


@dataclass(frozen=True)
class Frame:
    type: int
    payload: bytes


@dataclass(frozen=True)
class Telemetry:
    time_us: int
    mode: int
    duty: tuple[float, ...]
    speed: tuple[float, ...]
    adc0: int


@dataclass(frozen=True)
class HilActuators:
    seq: int
    exec_us: int
    duty: tuple[float, ...]


def decode_telemetry(payload: bytes) -> Telemetry:
    time_us, mode, n = struct.unpack_from("<IBB", payload)
    values = struct.unpack_from(f"<{2 * n}fH", payload, 6)
    return Telemetry(time_us, mode, values[:n], values[n : 2 * n], values[2 * n])


def decode_hil_actuators(payload: bytes) -> HilActuators:
    seq, exec_us, n = struct.unpack_from("<HIB", payload)
    return HilActuators(seq, exec_us, struct.unpack_from(f"<{n}f", payload, 7))


class FrameParser:
    """Acha quadros num fluxo de bytes. Quadro com CRC errado e descartado e contado."""

    def __init__(self) -> None:
        self._buffer = bytearray()
        self.crc_errors = 0

    def feed(self, data: bytes) -> list[Frame]:
        self._buffer.extend(data)
        frames = []
        while True:
            start = self._buffer.find(SYNC)
            if start < 0:
                self._buffer.clear()
                break
            del self._buffer[:start]
            if len(self._buffer) < 3:
                break
            length = self._buffer[2]
            if length > MAX_PAYLOAD:
                self.crc_errors += 1
                del self._buffer[:1]
                continue
            if len(self._buffer) < length + 4:
                break
            body = bytes(self._buffer[1 : 3 + length])
            if crc8(body) == self._buffer[3 + length]:
                frames.append(Frame(body[0], body[2:]))
                del self._buffer[: length + 4]
            else:
                self.crc_errors += 1
                del self._buffer[:1]
        return frames
