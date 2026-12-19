"""Liga o firmware a simulacao: o controlador que `sim.run` chama a cada passo.

Aqui entram os limites reais do hardware, todos lidos do arquivo de controle:

  - frequencia do laco: quem decide quando rodar um passo e o proprio firmware,
    pelo relogio que a simulacao lhe mostra;
  - encoder: o firmware ve contagens inteiras, nao a velocidade da simulacao;
  - PWM: o ciclo de trabalho e arredondado para a resolucao configurada;
  - latencia: o PWM calculado num passo so chega ao motor depois de `latency`;
  - ADC: a tensao do barramento vira contagens, com resolucao e ruido;
  - comunicacao: os comandos chegam por quadros, a uma taxa fixa, e uma fracao
    deles se perde.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from bancada.firmware import protocol
from bancada.firmware.config import ControlConfig, Mode
from bancada.firmware.sil import SilFirmware
from bancada.robot.compile import Compiled

# tempo (s) -> (modo, alvo por motor). E o que o PC pede ao firmware.
Command = Callable[[float], tuple[Mode, Sequence[float]]]


def constant_command(mode: Mode, value: float, motors: int, start: float = 0.0) -> Command:
    """Parado ate `start`; depois, o mesmo alvo em todos os motores (um degrau)."""

    def command(t: float) -> tuple[Mode, Sequence[float]]:
        if t < start:
            return Mode.IDLE, [0.0] * motors
        return mode, [value] * motors

    return command


def counts_per_rad(compiled: Compiled) -> float:
    """Contagens do encoder por radiano do eixo de saida, lidas das pecas.

    contagens por volta da saida = contagens por volta do eixo do motor * reducao.
    O firmware usa um valor so, entao os motores tem que ter o mesmo encoder.
    """
    values = set()
    for slot in compiled.motors:
        encoder = slot.part.encoder_counts_per_rev
        if encoder is None:
            raise ValueError(
                f"{slot.part.id}: a peca nao informa encoder (encoder_counts_per_rev); "
                "sem ele o firmware nao mede velocidade"
            )
        values.add(encoder.si * slot.part.gear_ratio.si / (2 * math.pi))
    if len(values) != 1:
        raise ValueError("os motores tem encoders diferentes; o firmware aceita um so valor")
    return values.pop()


def quantize_duty(duty: float, steps: int) -> float:
    """Mesmo arredondamento de quantize_duty em firmware/core/hal.h."""
    # Contas em precisao simples, como no microcontrolador, para dar o mesmo bit.
    value = np.float32(max(-1.0, min(1.0, duty)))
    if steps == 0:
        return float(value)
    scaled = value * np.float32(steps)
    level = int(scaled + np.float32(0.5) if scaled >= 0 else scaled - np.float32(0.5))
    return float(np.float32(level) / np.float32(steps))


class Backend(Protocol):
    """Onde o firmware roda: no PC (SilBackend) ou na placa (hil.HilBackend)."""

    def send(self, frame: bytes) -> None: ...

    def advance(
        self, time_us: int, counts: Sequence[int], adc: Sequence[int]
    ) -> tuple[float, ...] | None:
        """Mostra o instante e os sensores ao firmware. Devolve o ciclo de trabalho
        por motor se ele rodou um passo de controle, ou None se ainda nao era hora."""


class SilBackend:
    def __init__(self, config: ControlConfig, motors: int, counts_per_rad: float) -> None:
        self.motors = motors
        self.firmware = SilFirmware(config.payload(motors, counts_per_rad), config.pwm_steps)

    def send(self, frame: bytes) -> None:
        self.firmware.write(frame)

    def advance(self, time_us, counts, adc):
        fw = self.firmware
        fw.set_time(time_us)
        for i, value in enumerate(counts):
            fw.set_encoder(i, int(value))
        for i, value in enumerate(adc):
            fw.set_adc(i, int(value))
        before = fw.ticks
        fw.poll()
        if fw.ticks == before:
            return None
        return tuple(fw.duty(i) for i in range(self.motors))


@dataclass
class LoopLog:
    """O que o firmware fez, passo de controle a passo de controle."""

    time: list[float] = field(default_factory=list)  # s, instante de cada passo
    duty: list[tuple[float, ...]] = field(default_factory=list)
    counts: list[tuple[int, ...]] = field(default_factory=list)
    adc: list[int] = field(default_factory=list)
    commands_sent: int = 0
    commands_lost: int = 0


class FirmwareController:
    """Controlador para `sim.run` que roda o firmware a cada passo da simulacao."""

    def __init__(
        self,
        config: ControlConfig,
        compiled: Compiled,
        command: Command,
        backend: Backend | None = None,
    ) -> None:
        self.config = config
        self.command = command
        self.motors = len(compiled.motors)
        self.counts_per_rad = counts_per_rad(compiled)
        self.backend = backend or SilBackend(config, self.motors, self.counts_per_rad)
        self.log = LoopLog()
        self._rng = np.random.default_rng(config.seed)
        self._angle = np.zeros(self.motors)
        self._last_time: float | None = None
        self._next_command = 0.0
        self._applied = np.zeros(self.motors)
        self._pending: deque[tuple[float, np.ndarray]] = deque()
        self._bus_voltage = 0.0

    def observe(self, time: float, bus_voltage: float, battery_current: float) -> None:
        """Chamado por `sim.run` depois de resolver o barramento em cada passo."""
        self._bus_voltage = bus_voltage

    def _adc_raw(self) -> int:
        adc = self.config.bus_adc
        if adc is None:
            return 0
        top = 2**adc.bits - 1
        # Conversao ideal mais ruido: contagem = V / V_fundo_de_escala * (2^bits - 1).
        raw = self._bus_voltage / adc.full_scale * top
        if adc.noise_lsb:
            raw += self._rng.normal(0.0, adc.noise_lsb)
        return int(min(max(round(raw), 0), top))

    def __call__(self, time: float, omega: np.ndarray) -> np.ndarray:
        # Angulo de cada eixo: o MuJoCo integra a posicao com a velocidade do fim do
        # passo (Euler semi-implicito), q[k] = q[k-1] + dt * w[k], e w[k] e a
        # velocidade que este controlador recebe na chamada k.
        if self._last_time is not None:
            self._angle += omega * (time - self._last_time)
        self._last_time = time

        link = self.config.link
        while time >= self._next_command - 1e-9:
            mode, targets = self.command(time)
            if self._rng.random() < link.packet_loss:
                self.log.commands_lost += 1
            else:
                self.backend.send(protocol.encode_target(int(mode), targets))
                self.log.commands_sent += 1
            self._next_command += 1.0 / link.command_rate

        counts = tuple(int(c) for c in np.floor(self._angle * self.counts_per_rad))
        adc = self._adc_raw()
        duty = self.backend.advance(round(time * 1e6), counts, [adc])
        if duty is not None:
            self.log.time.append(time)
            self.log.duty.append(duty)
            self.log.counts.append(counts)
            self.log.adc.append(adc)
            self._pending.append((time + self.config.latency, np.asarray(duty, dtype=float)))
        while self._pending and self._pending[0][0] <= time + 1e-9:
            self._applied = self._pending.popleft()[1]
        return self._applied


def step_delay(config: ControlConfig, start: float) -> float:
    """Instante em que um degrau pedido em `start` chega de fato ao motor.

    Tres esperas em serie, todas do arquivo de controle:
      1. o proximo quadro de comando (o PC manda a cada 1 / command_rate);
      2. o proximo passo do laco de controle (a cada 1 / loop_rate);
      3. a latencia entre o passo e o PWM no motor.
    """
    slot = math.ceil(start * config.link.command_rate - 1e-9) / config.link.command_rate
    period = config.period_us * 1e-6
    tick = math.ceil(slot / period - 1e-9) * period
    return tick + config.latency
