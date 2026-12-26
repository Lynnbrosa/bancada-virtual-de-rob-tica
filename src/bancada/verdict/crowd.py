"""Multidao: N copias do robo, cada uma com as tolerancias das pecas sorteadas, na
mesma rampa e ao mesmo tempo (physics/batch.py). E o Monte Carlo dos vereditos feito
com a simulacao completa, e nao com os modelos de regime.

Cada copia esta sozinha no seu mundo de fisica: nao ha contato entre elas. O mundo 0 e
o robo nominal (todos os fatores 1) e fica fora das contagens.

O sorteio e o de verdict/sampling.py, com as simplificacoes de la: os quatro motores de
uma copia recebem o mesmo fator, e parametro com tolerancia zero nao varia.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist

import mujoco
import numpy as np

from bancada.analytic import max_incline
from bancada.parts.schema import PartBase
from bancada.physics.batch import (
    BatchSim,
    BatchState,
    WorldParams,
    gpu_available,
    not_simulated,
)
from bancada.robot.compile import Compiled, compile_robot
from bancada.robot.schema import Robot
from bancada.scenario.schema import Plane, Ramp, Scenario
from bancada.sim.incline import MIN_WHEEL_SPEED, _wheel_radius, vehicle_case
from bancada.sim.run import model_notes
from bancada.verdict import sampling

# Situacao durante a corrida e desfecho de cada copia.
RUNNING, ARRIVED, SLIPPED, TIPPED, STALLED, SHUT_DOWN, SLOW = range(7)

FRAME_RATE = 30.0  # leituras do lote por segundo simulado
RAMP_UP_TIME = 1.0  # s; o comando sobe em rampa, como em /api/simulate
UPRIGHT = 0.5  # cosseno: tombou quem passa de 60 graus da normal, como em sim/incline.py
PLANE_SIZE = 4.0  # m; rampa desenhada quando o cenario e piso plano
WINDOW = 0.5  # s finais em que se le a velocidade media de quem nao chegou
MIN_DURATION = RAMP_UP_TIME + WINDOW  # s; menos que isso le a corrida com o comando subindo
CHANCE = 1e-3  # chance de uma causa falsa aparecer, contando todos os parametros
# Concordancia minima entre a simulacao e a conta analitica para mostrar numero que sai so
# da conta (a inclinacao maxima de cada copia). Convencao do projeto.
MIN_AGREEMENT = 0.9


class CrowdError(ValueError):
    pass


@dataclass(frozen=True)
class Crowd:
    compiled: list[Compiled]  # mundo 0 = nominal
    params: list[sampling.Parameter]
    factors: np.ndarray  # (mundos, parametros)
    radius: float

    @property
    def nominal(self) -> Compiled:
        return self.compiled[0]


@dataclass(frozen=True)
class Frame:
    time: float
    poses: np.ndarray  # (mundos, corpos moveis, 7), float32: x y z qw qx qy qz
    distance: np.ndarray
    battery_current: np.ndarray
    status: np.ndarray


@dataclass
class Outcome:
    outcomes: np.ndarray  # codigo por mundo
    arrival: np.ndarray  # s; nan = nao chegou
    distance: np.ndarray  # m, no fim
    share: float  # fracao das copias sorteadas que chegou
    interval: tuple[float, float]  # 95% de Wilson
    causes: list[tuple[sampling.Parameter, float]]
    analytic_share: float | None
    agreement: float | None
    limits: np.ndarray | None  # rad: inclinacao maxima de cada copia pela conta analitica
    notes: list[str] = field(default_factory=list)

    @property
    def counts(self) -> dict[int, int]:
        codes, n = np.unique(self.outcomes[1:], return_counts=True)
        return {int(c): int(k) for c, k in zip(codes, n, strict=True)}


def on_slope(scenario: Scenario, angle: float | None) -> Scenario:
    """O cenario com a inclinacao trocada (rad). So plano e rampa."""
    if angle is None:
        return scenario
    world = scenario.world
    if not isinstance(world, Plane | Ramp):
        raise CrowdError("a inclinação só pode ser trocada em piso plano ou rampa")
    if isinstance(world, Ramp):
        ramp = world.model_copy(update={"angle": angle})
    else:  # comprimento e largura so dimensionam o desenho: na fisica o plano e infinito
        size = {"length": PLANE_SIZE, "width": PLANE_SIZE}
        ramp = Ramp.model_construct(type="ramp", angle=angle, friction=world.friction, **size)
    return scenario.model_copy(update={"world": ramp})


def _check_drive(compiled: Compiled) -> float:
    """Recusa o robo que a corrida nao sabe julgar; devolve o raio das rodas.

    Uma roda com o eixo ao contrario empurra morro abaixo com comando positivo: o robo
    anda para tras e sairia como "patinou". O centro da roda anda a w x r, com r do chao
    ao centro (a normal), entao ela empurra para a frente se (eixo x normal) . subida > 0."""
    if compiled.fixed_base:
        raise CrowdError("a multidão precisa de um robô que anda; este tem a base fixa")
    if missing := not_simulated(compiled):
        raise CrowdError(f"a multidão ainda não calcula {' nem '.join(missing)}")
    data = mujoco.MjData(compiled.model)
    mujoco.mj_forward(compiled.model, data)
    normal = compiled.world_rotation @ np.array([0.0, 0.0, 1.0])
    for slot in compiled.motors:
        axis = data.xaxis[mujoco.mj_name2id(compiled.model, mujoco.mjtObj.mjOBJ_JOINT, slot.joint)]
        if np.cross(axis, normal) @ compiled.uphill <= 0:
            raise CrowdError(
                f"a roda da junta '{slot.joint}' não empurra o robô para a frente com comando "
                "positivo: confira o eixo da junta"
            )
    return _wheel_radius(compiled)


def prepare(
    robot: Robot,
    library: dict[str, PartBase],
    scenario: Scenario,
    copies: int,
    seed: int,
    *,
    base_dir: Path | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> Crowd:
    """Sorteia e compila as copias. Cada uma passa pelo mesmo compile_robot da
    referencia, entao massa, centro de massa e inercia tambem acompanham o sorteio."""
    params = sampling.parameters(robot, library, scenario)
    factors = np.vstack([np.ones(len(params)), sampling.draw(params, copies, seed)])
    compiled = []
    for w, row in enumerate(factors):
        changed = {p.key: float(k) for p, k in zip(params, row, strict=True)}
        lib, scn = sampling.apply(library, scenario, changed)
        compiled.append(compile_robot(robot, lib, scn, base_dir=base_dir, scenario_dir=base_dir))
        if w == 0:
            radius = _check_drive(compiled[0])
        if progress is not None:
            progress(w + 1, copies + 1)
    return Crowd(compiled, params, factors, radius)


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalo de Wilson para uma proporcao (E. B. Wilson, 1927)."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(center - half, 0.0), min(center + half, 1.0)


class Race:
    """A corrida: `frames()` avanca o lote e devolve um quadro por leitura; depois do
    ultimo, `finish()` classifica as copias."""

    def __init__(
        self,
        crowd: Crowd,
        *,
        duration: float,
        goal: float,
        throttle: float = 1.0,
        engine: str | None = None,
    ):
        if duration < MIN_DURATION:
            raise CrowdError(f"a corrida precisa de pelo menos {MIN_DURATION:g} s")
        self.crowd = crowd
        self.duration, self.goal, self.throttle = duration, goal, throttle
        engine = engine or ("warp" if gpu_available() else "mujoco")
        dt = float(crowd.nominal.model.opt.timestep)
        self.substeps = max(1, round(1 / (FRAME_RATE * dt)))
        self.period = self.substeps * dt
        self.sim = BatchSim(
            crowd.nominal,
            WorldParams.from_compiled(crowd.compiled),
            engine=engine,
            substeps=self.substeps,
        )
        self.device = "GPU" if self.sim.device.startswith("cuda") else "CPU"
        n = len(crowd.compiled)
        self.arrival = np.full(n, np.nan)
        self.tipped = np.zeros(n, dtype=bool)
        self.state: BatchState | None = None
        self._speeds: list[np.ndarray] = []
        self._wheels: list[np.ndarray] = []

    def frames(self) -> Iterator[Frame]:
        self.sim.reset()
        shape = (self.sim.n_worlds, self.sim.n_motors)
        keep = max(1, round(WINDOW / self.period))
        for k in range(max(1, math.ceil(self.duration / self.period - 1e-9))):
            duty = self.throttle * min(k * self.period / RAMP_UP_TIME, 1.0)
            self.sim.step(np.full(shape, duty))
            state = self.state = self.sim.read()
            t = (k + 1) * self.period
            # O que acontece primeiro vale: quem tombou nao chega mais, e quem ja
            # chegou nao deixa de ter chegado.
            going = np.isnan(self.arrival) & ~self.tipped
            self.tipped |= going & (state.up_alignment <= UPRIGHT)
            self.arrival[going & ~self.tipped & (state.uphill_distance >= self.goal)] = t
            self._speeds = [*self._speeds, state.uphill_velocity][-keep:]
            self._wheels = [*self._wheels, state.wheel_speed.mean(axis=1)][-keep:]
            status = np.where(self.tipped, TIPPED, np.where(np.isnan(self.arrival), 0, ARRIVED))
            yield Frame(
                t, self.sim.body_poses(), state.uphill_distance, state.battery_current, status
            )

    def finish(self) -> Outcome:
        state = self.state
        if state is None:
            raise CrowdError("a corrida ainda não rodou")
        slow = MIN_WHEEL_SPEED * self.crowd.radius
        climbing = np.mean(self._speeds, axis=0) >= slow
        spinning = np.mean(self._wheels, axis=0) >= MIN_WHEEL_SPEED
        outcomes = np.select(
            [~np.isnan(self.arrival), self.tipped, state.undervoltage, climbing, spinning],
            [ARRIVED, TIPPED, SHUT_DOWN, SLOW, SLIPPED],
            STALLED,
        )
        arrived = outcomes[1:] == ARRIVED
        n = len(arrived)
        notes = []
        lost = int((~np.isfinite(state.uphill_distance)).sum())
        if lost:
            notes.append(f"a simulação divergiu em {lost} cópias; o resultado não vale")
        problem = self.sim.overflow()
        if problem is not None:
            notes.append(f"memória do lote insuficiente: {problem}; o resultado não vale")
        climbs = np.isin(outcomes, (ARRIVED, SLOW))
        limits = self._limits(notes)
        analytic_share = agreement = None
        if limits is not None:
            slope = math.asin(float(np.clip(self.crowd.nominal.uphill[2], -1.0, 1.0)))
            says = limits > slope
            analytic_share = float(says[1:].mean())
            agreement = float((says == climbs)[1:].mean())
            if agreement < MIN_AGREEMENT:
                limits = None
                notes.append(
                    "a conta analítica discorda da simulação em mais de "
                    f"{1 - MIN_AGREEMENT:.0%} das cópias: a curva por inclinação não é mostrada"
                )
        if state.over_discharge[1:].any():
            over = int(state.over_discharge[1:].sum())
            notes.append(f"a bateria passou da descarga máxima da ficha em {over} cópias")
        notes.extend(model_notes(self.crowd.nominal))
        return Outcome(
            outcomes=outcomes,
            arrival=self.arrival,
            distance=state.uphill_distance,
            share=float(arrived.mean()) if n else 0.0,
            interval=wilson(int(arrived.sum()), n),
            causes=self._causes(arrived),
            analytic_share=analytic_share,
            agreement=agreement,
            limits=limits,
            notes=notes,
        )

    def _causes(self, arrived: np.ndarray) -> list[tuple[sampling.Parameter, float]]:
        """Parametros cujo fator separa quem chegou de quem nao chegou: correlacao ao
        quadrado entre o logaritmo do fator e o desfecho. So o que passa do acaso: sem
        relacao nenhuma, n r^2 segue um qui-quadrado de um grau de liberdade, e o limiar
        divide CHANCE pelo numero de parametros testados (Bonferroni)."""
        if len(arrived) < 3 or arrived.all() or not arrived.any():
            return []
        x = np.log(self.crowd.factors[1:])
        x = x - x.mean(axis=0)
        y = arrived - arrived.mean()
        r2 = (x * y[:, None]).sum(axis=0) ** 2 / ((x**2).sum(axis=0) * (y**2).sum())
        order = np.argsort(-r2)
        z = NormalDist().inv_cdf(1 - CHANCE / (2 * len(r2)))
        return [(self.crowd.params[i], float(r2[i])) for i in order if r2[i] > z * z / len(arrived)]

    def _limits(self, notes: list[str]) -> np.ndarray | None:
        """Inclinacao maxima (rad) de cada copia pela conta analitica (analytic/incline.py).
        Com ela se confere a corrida copia a copia, e uma corrida so da a chance de subir
        em qualquer inclinacao. Vale com comando maximo, em plano ou rampa."""
        if self.throttle != 1.0 or not isinstance(self.crowd.nominal.scenario.world, Plane | Ramp):
            return None
        try:
            return np.array([max_incline(vehicle_case(c)).angle for c in self.crowd.compiled])
        except ValueError as exc:
            notes.append(f"sem conferência pela conta analítica: {exc}")
            return None
