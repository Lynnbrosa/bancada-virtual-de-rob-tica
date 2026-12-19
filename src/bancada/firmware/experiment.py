"""Ensaio de degrau em bancada: rodas girando livres, degrau de ciclo de trabalho
pedido ao firmware, resposta comparada com a primeira ordem com atraso.

E o criterio de pronto da Fase 3. O mesmo ensaio roda com o firmware no PC
(software in the loop) ou na placa (hardware in the loop).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bancada.analytic.motor_step import FirstOrder, free_spin
from bancada.firmware.config import ControlConfig, Mode
from bancada.firmware.hil import HilBackend, HilStats, Transport
from bancada.firmware.loop import (
    FirmwareController,
    LoopLog,
    constant_command,
    counts_per_rad,
    step_delay,
)
from bancada.parts.schema import PartBase
from bancada.robot.compile import compile_robot
from bancada.robot.schema import Robot
from bancada.scenario.schema import Scenario
from bancada.sim.run import Trace, run

# Passo da simulacao no ensaio. Dez vezes menor que o padrao porque a constante de
# tempo de um motor sem carga e de poucos milissegundos.
BENCH_TIMESTEP = 1e-4
# Atrito do "cavalete": pequeno o bastante para a roda girar livre. Nao e um dado
# de piso; e o que faz o ensaio ser o de um motor sem carga.
BENCH_FRICTION = 1e-6


def bench_scenario() -> Scenario:
    """Robo no cavalete: chao sem atrito, rodas girando livres."""
    return Scenario.model_validate(
        {
            "name": "cavalete",
            "world": {
                "type": "ramp",
                "angle": "0 deg",
                "length": "4 m",
                "width": "4 m",
                "friction": {
                    "value": BENCH_FRICTION,
                    "unit": "dimensionless",
                    "source": {"note": "ensaio em cavalete: rodas livres, sem contato util"},
                    "confidence": "estimado",
                    "tol_rel": 0,
                },
            },
        }
    )


@dataclass
class StepResult:
    trace: Trace
    log: LoopLog
    model: FirstOrder
    delay: float  # s, instante em que o degrau chega ao motor
    reference: np.ndarray  # resposta analitica nos instantes de trace.time
    hil: HilStats | None = None

    @property
    def speed(self) -> np.ndarray:
        return self.trace.motor_speed[:, 0]

    @property
    def linear(self) -> bool:
        """False se o driver limitou corrente ou desligou por subtensao: ai o motor
        nao e mais um sistema de primeira ordem e a comparacao nao vale."""
        flags = self.trace.flags
        return not (flags["driver_current_limited"] or flags["driver_undervoltage"])

    @property
    def max_error(self) -> float:
        """Maior diferenca entre simulado e analitico, como fracao da velocidade final."""
        return float(np.max(np.abs(self.speed - self.reference)) / abs(self.model.final_speed))


def duty_step(
    robot: Robot,
    library: dict[str, PartBase],
    config: ControlConfig,
    duty: float,
    *,
    start: float = 0.0,
    duration: float | None = None,
    transport: Callable[[], Transport] | None = None,
    base_dir: Path | None = None,
) -> StepResult:
    """Degrau de `duty` em todos os motores a partir de `start`.

    Sem `transport`, o firmware roda no PC. Com `transport` (uma funcao que abre a
    ligacao com a placa), roda na placa em passo travado.
    """
    compiled = compile_robot(
        robot, library, bench_scenario(), base_dir=base_dir, timestep=BENCH_TIMESTEP
    )
    model = free_spin(compiled, duty)
    delay = step_delay(config, start)
    if duration is None:
        duration = delay + 8 * model.time_constant
    motors = len(compiled.motors)
    command = constant_command(Mode.DUTY, duty, motors, start=start)

    backend = link = None
    if transport is not None:
        link = transport()
        backend = HilBackend(link, config, motors, counts_per_rad(compiled))
    try:
        controller = FirmwareController(config, compiled, command, backend)
        trace = run(compiled, controller, duration)
    finally:
        if link is not None:
            link.close()
    return StepResult(
        trace=trace,
        log=controller.log,
        model=model,
        delay=delay,
        reference=model.response(trace.time, delay),
        hil=backend.stats() if backend is not None else None,
    )
