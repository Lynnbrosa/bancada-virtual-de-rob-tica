"""Software in the loop: o firmware compilado para o PC, chamado por ctypes."""

from __future__ import annotations

import ctypes
from functools import cache
from pathlib import Path

from bancada.firmware.build import build_sil

ABI_VERSION = 1


@cache
def _load(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    u8p, vp = ctypes.c_char_p, ctypes.c_void_p
    signatures = {
        "bancada_abi_version": ([], ctypes.c_int),
        "bancada_max_motors": ([], ctypes.c_int),
        "bancada_config_bytes": ([], ctypes.c_int),
        "bancada_max_frame": ([], ctypes.c_int),
        "bancada_crc8": ([u8p, ctypes.c_int], ctypes.c_uint8),
        "bancada_sil_size": ([], ctypes.c_int),
        "bancada_sil_init": ([vp, u8p, ctypes.c_uint32], ctypes.c_int),
        "bancada_sil_set_time": ([vp, ctypes.c_uint32], None),
        "bancada_sil_set_encoder": ([vp, ctypes.c_int, ctypes.c_int32], None),
        "bancada_sil_set_adc": ([vp, ctypes.c_int, ctypes.c_uint16], None),
        "bancada_sil_poll": ([vp], None),
        "bancada_sil_duty": ([vp, ctypes.c_int], ctypes.c_float),
        "bancada_sil_speed": ([vp, ctypes.c_int], ctypes.c_float),
        "bancada_sil_ticks": ([vp], ctypes.c_uint32),
        "bancada_sil_timeouts": ([vp], ctypes.c_uint32),
        "bancada_sil_crc_errors": ([vp], ctypes.c_uint32),
        "bancada_sil_mode": ([vp], ctypes.c_int),
        "bancada_sil_write": ([vp, u8p, ctypes.c_int], ctypes.c_int),
        "bancada_sil_read": ([vp, vp, ctypes.c_int], ctypes.c_int),
        "bancada_hil_size": ([], ctypes.c_int),
        "bancada_hil_init": ([vp, u8p], ctypes.c_int),
        "bancada_hil_exchange": ([vp, u8p, ctypes.c_int, vp, ctypes.c_int], ctypes.c_int),
    }
    for name, (argtypes, restype) in signatures.items():
        function = getattr(lib, name)
        function.argtypes = argtypes
        function.restype = restype
    if lib.bancada_abi_version() != ABI_VERSION:
        raise RuntimeError("a biblioteca do firmware e de outra versao; recompile")
    return lib


def library() -> ctypes.CDLL:
    return _load(build_sil())


class SilFirmware:
    """Uma instancia do firmware rodando no PC.

    `config` e a carga de configuracao (ControlConfig.payload). O estado do firmware
    mora num bloco de memoria alocado aqui; o C++ nao usa heap.
    """

    def __init__(self, config: bytes, pwm_steps: int = 0) -> None:
        self._lib = library()
        if len(config) != self._lib.bancada_config_bytes():
            raise ValueError("carga de configuracao com tamanho errado")
        self._memory = ctypes.create_string_buffer(self._lib.bancada_sil_size())
        self._handle = ctypes.cast(self._memory, ctypes.c_void_p)
        if not self._lib.bancada_sil_init(self._handle, config, pwm_steps):
            raise ValueError("o firmware recusou a configuracao")
        self._out = ctypes.create_string_buffer(1024)

    def set_time(self, time_us: int) -> None:
        self._lib.bancada_sil_set_time(self._handle, time_us & 0xFFFFFFFF)

    def set_encoder(self, channel: int, counts: int) -> None:
        # Mesma volta de 32 bits do contador do hardware.
        self._lib.bancada_sil_set_encoder(self._handle, channel, (counts + 2**31) % 2**32 - 2**31)

    def set_adc(self, channel: int, raw: int) -> None:
        self._lib.bancada_sil_set_adc(self._handle, channel, raw)

    def poll(self) -> None:
        self._lib.bancada_sil_poll(self._handle)

    def duty(self, channel: int) -> float:
        return self._lib.bancada_sil_duty(self._handle, channel)

    def speed(self, channel: int) -> float:
        return self._lib.bancada_sil_speed(self._handle, channel)

    @property
    def ticks(self) -> int:
        return self._lib.bancada_sil_ticks(self._handle)

    @property
    def timeouts(self) -> int:
        return self._lib.bancada_sil_timeouts(self._handle)

    @property
    def crc_errors(self) -> int:
        return self._lib.bancada_sil_crc_errors(self._handle)

    @property
    def mode(self) -> int:
        return self._lib.bancada_sil_mode(self._handle)

    def write(self, data: bytes) -> int:
        """Bytes do PC para o firmware. Devolve quantos couberam na fila."""
        return self._lib.bancada_sil_write(self._handle, data, len(data))

    def read(self) -> bytes:
        """Bytes que o firmware mandou para o PC."""
        n = self._lib.bancada_sil_read(self._handle, self._out, len(self._out))
        return self._out.raw[:n]


class VirtualBoard:
    """Placa virtual de hardware in the loop: o mesmo codigo que roda no ESP32 em
    modo HIL (firmware/core/hil.h), atras de uma interface de porta serial.

    Serve para testar o lado do PC sem a placa. Nao mede tempo de execucao nem
    latencia de USB: isso so a placa de verdade responde.
    """

    def __init__(self, config: bytes) -> None:
        self._lib = library()
        self._memory = ctypes.create_string_buffer(self._lib.bancada_hil_size())
        self._handle = ctypes.cast(self._memory, ctypes.c_void_p)
        if not self._lib.bancada_hil_init(self._handle, config):
            raise ValueError("o firmware recusou a configuracao")
        self._out = ctypes.create_string_buffer(4096)
        self._pending = bytearray()

    def write(self, data: bytes) -> int:
        n = self._lib.bancada_hil_exchange(
            self._handle, bytes(data), len(data), self._out, len(self._out)
        )
        self._pending.extend(self._out.raw[:n])
        return len(data)

    def read(self, size: int = 1) -> bytes:
        chunk = bytes(self._pending[:size])
        del self._pending[:size]
        return chunk

    def close(self) -> None:
        pass
