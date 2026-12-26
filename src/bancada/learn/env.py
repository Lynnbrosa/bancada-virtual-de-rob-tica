"""Ambiente de aprendizado: a tarefa de subida de rampa, em lote.

A tarefa (uma definicao so, usada no treino e na avaliacao):

    O robo de rodas parte parado numa rampa e tem que avancar `distance` metros
    morro acima em ate `time_limit` segundos, gastando o minimo de energia da
    bateria.

O controlador roda a cada `control_period` e ve so o que o firmware veria: a
velocidade media das rodas (encoders), a tensao do barramento (ADC) e o tempo.
Ele devolve um ciclo de trabalho em [0, 1], o mesmo para todos os motores. Nao
ve atrito, massa, posicao nem o estado dos drivers.

Nota de cada episodio, fixada antes de qualquer resultado:

- chegou (deslocamento morro acima >= `distance` dentro do prazo, sem tombar):
  custo = energia tirada da quimica da bateria ate a chegada, em joules
  (integral de Voc * I, de physics/batch.py). O instante e a energia da chegada
  sao interpolados dentro do periodo de controle em que a marca foi cruzada;
- nao chegou: custo = `failure_cost`, um valor fixo da tarefa, maior que a
  energia de qualquer chegada (a missao tera que ser refeita).

Menor e melhor. `shaped_cost` e a versao usada so para treinar: no fracasso,
soma ao custo fixo a fracao do caminho que faltou, para a busca distinguir
"quase chegou" de "nao saiu do lugar". Nenhum numero de avaliacao usa isso.

Randomizacao de dominio (`sample_worlds`): os mesmos sorteios do Monte Carlo dos
vereditos (verdict/sampling.py), isto e, cada campo com tolerancia de cada peca
usada e o atrito do cenario, mais um fator comum na massa dos corpos da
estrutura. Cada mundo e um robo compilado, entao a referencia de CPU consegue
simular exatamente o mesmo mundo.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from bancada.parts.schema import PartBase
from bancada.physics.batch import BatchSim, WorldParams
from bancada.robot.compile import Compiled, compile_robot
from bancada.robot.schema import Robot
from bancada.scenario.schema import Scenario
from bancada.verdict import sampling

# Tolerancia relativa da massa dos corpos da estrutura (faixa de ~95%, mesma
# leitura de Quantity.tol_rel). SUPOSICAO do ambiente, nao dado de peca: a
# massa de um corpo do robo e cota de projeto, sem tolerancia declarada; 10%
# cobre variacao de impressao 3D e de carga. Mude aqui se houver medicao.
STRUCTURE_MASS_TOLERANCE = 0.10


@dataclass(frozen=True)
class ClimbTask:
    distance: float  # m morro acima
    time_limit: float  # s
    failure_cost: float  # J, custo de nao chegar
    control_period: float = 0.02  # s
    min_up_alignment: float = 0.5  # abaixo disso o robo tombou (60 graus da normal)


@dataclass(frozen=True)
class Observation:
    """O que o controlador ve a cada periodo de controle. (N,) por mundo."""

    time: float  # s desde o inicio do episodio
    wheel_speed: np.ndarray  # rad/s, media das rodas acionadas
    bus_voltage: np.ndarray  # V, do ultimo passo de simulacao


class Controller(Protocol):
    def reset(self, n_worlds: int) -> None: ...

    def act(self, obs: Observation) -> np.ndarray:
        """Ciclo de trabalho em [0, 1], (N,)."""
        ...


@dataclass(frozen=True)
class EpisodeResult:
    """Resultado por mundo, (N,)."""

    success: np.ndarray  # bool
    arrival_time: np.ndarray  # s; nan se nao chegou
    energy: np.ndarray  # J ate a chegada (ou ate o fim, se nao chegou)
    distance: np.ndarray  # m morro acima no fim do episodio (ou na chegada)
    cost: np.ndarray  # a nota da tarefa
    shaped_cost: np.ndarray  # so para treino
    undervoltage: np.ndarray  # bool: algum driver desligou por subtensao
    fell: np.ndarray  # bool: tombou


def sample_worlds(
    robot: Robot,
    library: dict[str, PartBase],
    scenario: Scenario,
    n_worlds: int,
    seed: int,
    *,
    timestep: float = 0.001,
    base_dir: Path | None = None,
    scenario_dir: Path | None = None,
) -> list[Compiled]:
    """`n_worlds` robos compilados, cada um com pecas, atrito e massa sorteados.

    Lognormal de mediana 1 em cada parametro, sigma = ln(1 + tol) / 2 (ver
    verdict/sampling.py). A massa de todos os corpos da estrutura leva um fator
    comum, com STRUCTURE_MASS_TOLERANCE. A mesma semente da os mesmos mundos.
    `base_dir` e a pasta do robo e `scenario_dir` a do cenario (arquivos relativos).
    """
    params = sampling.parameters(robot, library, scenario)
    factors = sampling.draw(params, n_worlds, seed)
    # Gerador separado para a massa: acrescentar este sorteio nao muda os outros.
    mass_rng = np.random.default_rng([seed, 1])
    mass_sigma = math.log1p(STRUCTURE_MASS_TOLERANCE) / 2
    mass_factors = np.exp(mass_rng.standard_normal(n_worlds) * mass_sigma)
    worlds = []
    for row, mass_factor in zip(factors, mass_factors, strict=True):
        lib_w, scen_w = sampling.apply(
            library, scenario, {p.key: float(f) for p, f in zip(params, row, strict=True)}
        )
        bodies = [
            b if b.mass is None else b.model_copy(update={"mass": b.mass * float(mass_factor)})
            for b in robot.bodies
        ]
        robot_w = robot.model_copy(update={"bodies": bodies})
        worlds.append(
            compile_robot(
                robot_w,
                lib_w,
                scen_w,
                base_dir=base_dir,
                timestep=timestep,
                scenario_dir=scenario_dir,
            )
        )
    return worlds


class ClimbEnv:
    """A tarefa de subida sobre um lote de mundos. `rollout` roda um episodio
    inteiro em todos os mundos com um controlador."""

    def __init__(
        self,
        compiled: Compiled,
        worlds: WorldParams,
        task: ClimbTask,
        *,
        engine: str = "warp",
        device: str | None = None,
        threads: int | None = None,
    ):
        dt = float(compiled.model.opt.timestep)
        substeps = round(task.control_period / dt)
        if substeps < 1 or abs(substeps * dt - task.control_period) > 1e-9:
            raise ValueError("o período de controle tem que ser múltiplo do passo de simulação")
        self.task = task
        self.sim = BatchSim(
            compiled, worlds, engine=engine, device=device, substeps=substeps, threads=threads
        )
        self.n_worlds = worlds.n_worlds
        self.ticks = round(task.time_limit / task.control_period)

    def rollout(self, controller: Controller) -> EpisodeResult:
        task, sim, n = self.task, self.sim, self.n_worlds
        sim.reset()
        controller.reset(n)
        arrived = np.zeros(n, dtype=bool)
        fell = np.zeros(n, dtype=bool)
        arrival_time = np.full(n, np.nan)
        arrival_energy = np.zeros(n)
        # Primeiro periodo com duty zero: da ao controlador uma leitura do
        # barramento (tensao em aberto) antes da primeira decisao.
        duty = np.zeros(n)
        previous = None
        state = None
        for tick in range(self.ticks):
            sim.step(np.repeat(duty[:, None], sim.n_motors, axis=1))
            state = sim.read()
            t = (tick + 1) * task.control_period
            fell |= state.up_alignment < task.min_up_alignment
            crossed = ~arrived & ~fell & (state.uphill_distance >= task.distance)
            if crossed.any():
                # Interpolacao linear dentro do periodo em que a marca foi cruzada.
                x0 = previous.uphill_distance if previous is not None else np.zeros(n)
                e0 = previous.battery_energy if previous is not None else np.zeros(n)
                span = np.where(crossed, state.uphill_distance - x0, 1.0)
                frac = np.clip((task.distance - x0) / span, 0.0, 1.0)
                arrival_time = np.where(
                    crossed, t - (1.0 - frac) * task.control_period, arrival_time
                )
                arrival_energy = np.where(
                    crossed, e0 + frac * (state.battery_energy - e0), arrival_energy
                )
                arrived |= crossed
            if (arrived | fell).all():
                break
            previous = state
            obs = Observation(
                time=t, wheel_speed=state.wheel_speed.mean(axis=1), bus_voltage=state.bus_voltage
            )
            duty = np.clip(np.asarray(controller.act(obs), dtype=float), 0.0, 1.0)
            # Quem ja chegou (ou tombou) fica com duty zero ate o fim.
            duty = np.where(arrived | fell, 0.0, duty)
        problem = sim.overflow()
        if problem is not None:
            raise RuntimeError(f"memória do lote insuficiente: {problem}")
        energy = np.where(arrived, arrival_energy, state.battery_energy)
        distance = np.where(arrived, task.distance, state.uphill_distance)
        missing = np.clip(1.0 - distance / task.distance, 0.0, 2.0)
        return EpisodeResult(
            success=arrived,
            arrival_time=arrival_time,
            energy=energy,
            distance=distance,
            cost=np.where(arrived, energy, task.failure_cost),
            shaped_cost=np.where(arrived, energy, task.failure_cost * (1.0 + missing)),
            undervoltage=state.undervoltage,
            fell=fell,
        )
