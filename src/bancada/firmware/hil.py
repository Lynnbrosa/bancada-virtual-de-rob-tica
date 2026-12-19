"""Hardware in the loop: o firmware roda na placa, a fisica roda aqui.

Passo travado: a cada passo de controle o PC manda os sensores simulados e espera
o PWM de volta. O tempo que o firmware ve e o da simulacao, entao o resultado nao
depende da velocidade do PC nem da serial. O que a serial decide e quanto tempo
de parede cada passo leva, e isso e medido e devolvido em HilStats.
"""

from __future__ import annotations

import os
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from bancada.firmware import protocol
from bancada.firmware.config import ControlConfig
from bancada.firmware.loop import quantize_duty


class HilError(RuntimeError):
    pass


class Transport(Protocol):
    def write(self, data: bytes) -> int: ...

    def read(self, size: int = 1) -> bytes:
        """Devolve os bytes disponiveis (ate `size`); vazio se nao chegou nada."""

    def close(self) -> None: ...


def dry_run() -> bool:
    """Regra do projeto: nada e escrito num sistema externo sem DRY_RUN=false.

    A porta serial da placa conta como sistema externo. Padrao: true.
    """
    return os.environ.get("BANCADA_DRY_RUN", "true").strip().lower() not in ("false", "0", "no")


class SerialTransport:
    """Porta serial da placa (pyserial)."""

    def __init__(self, port: str, baud: int = 921600, settle: float = 2.0) -> None:
        if dry_run():
            raise HilError(
                "BANCADA_DRY_RUN esta ligado (padrao): nada e enviado para a porta serial. "
                "Para falar com a placa, rode com BANCADA_DRY_RUN=false"
            )
        try:
            import serial
        except ImportError as error:
            raise HilError("falta o pyserial: uv sync --extra hil") from error
        self._serial = serial.Serial(port, baud, timeout=0.002, write_timeout=1.0)
        # Abrir a porta costuma reiniciar o ESP32 (linha DTR). Espera o boot e joga
        # fora o que ele imprimiu.
        time.sleep(settle)
        self._serial.reset_input_buffer()

    def write(self, data: bytes) -> int:
        return self._serial.write(data)

    def read(self, size: int = 1) -> bytes:
        return self._serial.read(max(1, min(size, self._serial.in_waiting or 1)))

    def close(self) -> None:
        self._serial.close()


@dataclass(frozen=True)
class HilStats:
    steps: int
    round_trip_median: float  # s, do envio dos sensores a chegada do PWM
    round_trip_p95: float
    round_trip_max: float
    exec_median_us: float  # tempo do passo de controle medido na placa
    period: float  # s, periodo configurado do laco

    @property
    def measured_rate(self) -> float:
        """Passos por segundo que a ligacao sustenta (1 / ida e volta mediana)."""
        return 1.0 / self.round_trip_median if self.round_trip_median > 0 else float("inf")

    @property
    def real_time(self) -> bool:
        """True se 95% dos passos cabem no periodo do laco: da para rodar em tempo real."""
        return self.round_trip_p95 <= self.period


class HilBackend:
    def __init__(
        self,
        transport: Transport,
        config: ControlConfig,
        motors: int,
        counts_per_rad: float,
        timeout: float = 1.0,
    ) -> None:
        self.transport = transport
        self.config = config
        self.motors = motors
        self.timeout = timeout
        self.round_trip: list[float] = []
        self.exec_us: list[int] = []
        self._parser = protocol.FrameParser()
        self._seq = 0
        self._last_tick: int | None = None
        transport.write(
            protocol.encode_frame(protocol.MSG_CONFIG, config.payload(motors, counts_per_rad))
        )

    def send(self, frame: bytes) -> None:
        self.transport.write(frame)

    def advance(self, time_us: int, counts: Sequence[int], adc: Sequence[int]):
        # Mesma regra de firmware/core/control.cpp (Firmware::poll): roda no primeiro
        # instante e depois sempre que o periodo venceu.
        if self._last_tick is not None and time_us - self._last_tick < self.config.period_us:
            return None
        self._last_tick = time_us
        self._seq = (self._seq + 1) & 0xFFFF
        start = time.perf_counter()
        self.transport.write(protocol.encode_hil_sensors(self._seq, time_us, counts, adc))
        while True:
            for frame in self._parser.feed(self.transport.read(256)):
                if frame.type != protocol.MSG_HIL_ACTUATORS:
                    continue
                reply = protocol.decode_hil_actuators(frame.payload)
                if reply.seq != self._seq:
                    continue  # resposta atrasada de um passo anterior
                self.round_trip.append(time.perf_counter() - start)
                self.exec_us.append(reply.exec_us)
                steps = self.config.pwm_steps
                return tuple(quantize_duty(d, steps) for d in reply.duty)
            if time.perf_counter() - start > self.timeout:
                raise HilError(
                    f"a placa nao respondeu em {self.timeout} s (passo {self._seq}); confira a "
                    "porta, a velocidade e se o firmware gravado e o de hardware in the loop"
                )

    def stats(self) -> HilStats:
        if not self.round_trip:
            raise HilError("nenhum passo foi trocado com a placa")
        ordered = sorted(self.round_trip)
        return HilStats(
            steps=len(ordered),
            round_trip_median=statistics.median(ordered),
            round_trip_p95=ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))],
            round_trip_max=ordered[-1],
            exec_median_us=statistics.median(self.exec_us),
            period=self.config.period_us * 1e-6,
        )
