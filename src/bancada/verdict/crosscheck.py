"""Conferencia do ponto nominal na simulacao acoplada.

O Monte Carlo dos vereditos usa os modelos analiticos de regime. Aqui o projeto
nominal roda na simulacao completa (MuJoCo mais o barramento) e os dois
resultados ficam lado a lado no relatorio.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from bancada.analytic.incline import max_incline
from bancada.analytic.vehicle import cruise
from bancada.parts.schema import PartBase
from bancada.robot.schema import Robot
from bancada.scenario.schema import Ramp, Scenario
from bancada.sim.incline import RAMP_UP_TIME, climb, max_incline_sim, vehicle_case
from bancada.verdict.metrics import wheelless_reason, with_payload
from bancada.verdict.schema import Mission

# Um ponto a cada 20 ms nos graficos do relatorio.
PLOT_STRIDE = 20


@dataclass
class CheckRow:
    label: str
    unit: str
    analytic: float
    simulated: float

    @property
    def difference(self) -> float:
        return self.simulated / self.analytic - 1


@dataclass
class SimCheck:
    slope: float
    climbed: bool
    rows: list[CheckRow]
    ramp_up_time: float
    time: np.ndarray = field(repr=False)
    speed: np.ndarray = field(repr=False)
    bus_voltage: np.ndarray = field(repr=False)
    motor_current: np.ndarray = field(repr=False)  # media dos motores
    flags: dict[str, bool] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def simulate_nominal(
    robot: Robot,
    library: dict[str, PartBase],
    scenario: Scenario,
    mission: Mission,
    *,
    base_dir: Path | None = None,
    scenario_dir: Path | None = None,
    incline: bool = True,
) -> SimCheck:
    if not isinstance(scenario.world, Ramp):
        raise ValueError("a conferencia na simulacao precisa de um cenario do tipo rampa")
    why = wheelless_reason(robot, library)
    if why is not None:
        # Subida de rampa e caso analitico de veiculo nao valem para robo sem rodas.
        raise ValueError(f"a conferencia na simulacao so existe para veiculo com rodas. {why}")
    loaded = with_payload(robot, mission)
    climbed, trace, compiled = climb(
        loaded, library, scenario, mission.slope, base_dir, scenario_dir
    )
    case = vehicle_case(compiled)
    expected = cruise(case, mission.slope)
    last = trace.time >= trace.time[-1] - 1.0
    rows, notes = [], list(trace.notes)
    if expected.feasible:
        rows = [
            CheckRow(
                "Velocidade", "m/s", expected.speed, float(trace.uphill_velocity[last].mean())
            ),
            CheckRow(
                "Corrente por motor",
                "A",
                expected.motor_current,
                float(trace.motor_current[last].mean()),
            ),
            CheckRow(
                "Tensão do barramento",
                "V",
                expected.bus_voltage,
                float(trace.bus_voltage[last].mean()),
            ),
            CheckRow(
                "Corrente da bateria",
                "A",
                expected.battery_current,
                float(trace.battery_current[last].mean()),
            ),
        ]
    limit = max_incline(case).angle
    if incline and limit <= 0:
        notes.append(
            "inclinação máxima sem conferência: pelo cálculo analítico o robô não sobe nada"
        )
    elif incline:
        try:
            simulated = max_incline_sim(
                loaded,
                library,
                scenario,
                lo=0.8 * limit,
                hi=min(1.2 * limit, math.radians(89)),
                tolerance=math.radians(0.1),
                base_dir=base_dir,
                scenario_dir=scenario_dir,
            )
        except RuntimeError as exc:
            # O limite simulado esta a mais de 20% do analitico: nao ha numero a mostrar.
            notes.append(
                "inclinação máxima sem conferência: a simulação discorda do valor analítico "
                f"({math.degrees(limit):.1f}°) em mais de 20% ({exc})".replace(".", ",", 1)
            )
        else:
            rows.append(
                CheckRow("Inclinação máxima", "°", math.degrees(limit), math.degrees(simulated))
            )
    step = slice(None, None, PLOT_STRIDE)
    return SimCheck(
        slope=mission.slope,
        climbed=climbed,
        rows=rows,
        ramp_up_time=RAMP_UP_TIME,
        time=trace.time[step],
        speed=trace.uphill_velocity[step],
        bus_voltage=trace.bus_voltage[step],
        motor_current=trace.motor_current[step].mean(axis=1),
        flags=dict(trace.flags),
        notes=notes,
    )
