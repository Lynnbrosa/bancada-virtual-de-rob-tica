"""Arquivo de controle do robo: ganhos, periodo do laco e os limites reais do
hardware que a simulacao tem que reproduzir.

Nenhum destes numeros e fisica de peca. Sao escolhas de projeto do firmware
(ganhos, frequencia do laco) e caracteristicas da montagem (latencia, resolucao),
que entram por este arquivo e ficam registradas no resultado.
"""

from __future__ import annotations

import struct
from enum import IntEnum
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from bancada.core.units import parse_dimensioned


def _dim(dimension: str):
    return BeforeValidator(lambda v: parse_dimensioned(v, dimension))


Frequency = Annotated[float, _dim("Hz")]
Duration = Annotated[float, _dim("s")]
VoltageValue = Annotated[float, _dim("V")]


class Mode(IntEnum):
    IDLE = 0
    DUTY = 1  # alvo = ciclo de trabalho, malha aberta
    SPEED = 2  # alvo = velocidade do eixo de saida em rad/s, malha fechada


class Gains(BaseModel):
    """Ganhos do PID de velocidade. Erro em rad/s, saida em ciclo de trabalho (-1 a 1)."""

    model_config = ConfigDict(extra="forbid")

    kp: float = 0.0  # ciclo de trabalho por rad/s
    ki: float = 0.0  # ciclo de trabalho por rad
    kd: float = 0.0  # ciclo de trabalho por rad/s^2
    kff: float = 0.0  # ciclo de trabalho por rad/s de alvo (antecipacao)


class BusAdc(BaseModel):
    """Leitura da tensao do barramento pelo conversor analogico-digital."""

    model_config = ConfigDict(extra="forbid")

    bits: int = Field(ge=1, le=16)
    # Tensao do barramento que da o fundo de escala (referencia do ADC vezes a
    # razao do divisor resistivo).
    full_scale: VoltageValue
    # Ruido da leitura, desvio padrao em contagens do ADC.
    noise_lsb: float = Field(default=0.0, ge=0)


class Link(BaseModel):
    """Comandos do PC (ou do radio) para o firmware."""

    model_config = ConfigDict(extra="forbid")

    command_rate: Frequency = 20.0
    # Fracao dos quadros de comando que se perde no caminho.
    packet_loss: float = Field(default=0.0, ge=0, lt=1)


class ControlConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    name: str
    loop_rate: Frequency
    gains: Gains = Gains()
    # Sem comando por este tempo o firmware para os motores. "0 s" desliga a protecao.
    command_timeout: Duration = 0.0
    telemetry_every: int = Field(default=0, ge=0, le=65535)
    # Resolucao do PWM. Ausente = PWM ideal, sem arredondamento.
    pwm_bits: int | None = Field(default=None, ge=1, le=16)
    # Tempo entre a leitura dos sensores e o PWM novo chegar ao motor (calculo,
    # barramento, atualizacao do timer).
    latency: Duration = 0.0
    bus_adc: BusAdc | None = None
    link: Link = Link()
    seed: int = 0

    @property
    def period_us(self) -> int:
        return round(1e6 / self.loop_rate)

    @property
    def pwm_steps(self) -> int:
        """Niveis de PWM por sentido; 0 = sem arredondamento."""
        return 2**self.pwm_bits - 1 if self.pwm_bits else 0

    def payload(self, motors: int, counts_per_rad: float) -> bytes:
        """Carga da mensagem de configuracao (Config em firmware/core/control.h)."""
        g = self.gains
        return struct.pack(
            "<BfIffffIH",
            motors,
            counts_per_rad,
            self.period_us,
            g.kp,
            g.ki,
            g.kd,
            g.kff,
            round(self.command_timeout * 1e6),
            self.telemetry_every,
        )
