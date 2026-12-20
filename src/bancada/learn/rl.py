"""Aprendizado por reforco pequeno e explicito: politica, busca, linha de base
classica e comparacao estatistica. So numpy.

Politica: rede de uma camada escondida (tanh) que le o que o firmware leria
(velocidade media das rodas, tensao do barramento, o proprio ciclo de trabalho
anterior) e devolve uma VARIACAO do ciclo de trabalho, limitada por periodo de
controle. A saida incremental faz da politica um integrador, como o termo
integral de um PID: ela nao consegue dar saltos de comando.

Busca: metodo da entropia cruzada (CEM; Rubinstein, "The cross-entropy method
for combinatorial and continuous optimization", 1999; em controle, Mannor,
Rubinstein e Gat, "The cross entropy method for fast policy search", ICML
2003). A cada geracao sorteia-se uma populacao de vetores de pesos de uma
gaussiana diagonal, avaliam-se todos (em lote: um mundo por par candidato x
episodio), e a gaussiana e reajustada a media e ao desvio dos melhores. Sem
gradiente, sem dependencia nova; paraleliza direto no lote.

Linha de base: PID de velocidade constante (control/pid.py) sobre a velocidade
media das rodas, com a referencia e os ganhos escolhidos por varredura.

Comparacao: os dois controladores rodam nos MESMOS mundos sorteados, e o
intervalo de confianca e o da diferenca por episodio (comparacao pareada), mais
o intervalo de cada media em separado.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bancada.control.pid import PID
from bancada.learn.env import ClimbEnv, ClimbTask, EpisodeResult, Observation
from bancada.physics.batch import WorldParams
from bancada.robot.compile import Compiled

# --- linha de base classica -------------------------------------------------------


class PIDSpeedController:
    """PID de velocidade constante: mantem a velocidade media das rodas em
    `setpoint` (rad/s). Saida em [0, 1], anti-windup por retrocalculo. Os ganhos
    podem ser escalares ou um por mundo (para varrer ganhos num lote so)."""

    def __init__(self, setpoint, kp, ki, *, kd=0.0, tracking_time=0.1, derivative_filter=0.02):
        self.setpoint = setpoint
        self.pid = PID(
            kp=kp,
            ki=ki,
            kd=kd,
            out_min=0.0,
            out_max=1.0,
            tracking_time=tracking_time,
            derivative_filter=derivative_filter,
        )
        self._last_time = 0.0

    def reset(self, n_worlds: int) -> None:
        self.pid.reset()
        self._last_time = None

    def act(self, obs: Observation) -> np.ndarray:
        # O primeiro periodo do episodio tem o mesmo tamanho dos outros.
        dt = obs.time if self._last_time is None else obs.time - self._last_time
        self._last_time = obs.time
        out = self.pid.step(self.setpoint, obs.wheel_speed, dt)
        return np.broadcast_to(out, obs.wheel_speed.shape)


def pid_grid(setpoints, kps, kis) -> np.ndarray:
    """Todas as combinacoes (referencia, Kp, Ki) de uma varredura: (combinacoes, 3)."""
    return np.array(list(itertools.product(setpoints, kps, kis)), dtype=float)


class VoltageLimitController:
    """Segunda linha de base, classica e "informada": um integrador que sobe o
    ciclo de trabalho enquanto a tensao do barramento esta acima de `target` e
    desce quando esta abaixo:

        duty[k] = clip(duty[k-1] + gain * (V_bus - target), 0, 1)

    E um controle integral da tensao do barramento (limitador de subtensao). Usa
    a mesma medida extra que a politica aprendida (a tensao), e por isso serve
    para separar o que a politica ganha por aprender do que ela ganha so por
    enxergar o barramento. Nao e a linha de base do criterio da Fase 7 (que e o
    PID de velocidade constante); aparece nos resultados como referencia."""

    def __init__(self, target, gain):
        self.target = target
        self.gain = gain
        self.duty = np.zeros(0)

    def reset(self, n_worlds: int) -> None:
        self.duty = np.zeros(n_worlds)

    def act(self, obs: Observation) -> np.ndarray:
        self.duty = np.clip(self.duty + self.gain * (obs.bus_voltage - self.target), 0.0, 1.0)
        return self.duty


@dataclass(frozen=True)
class Sweep:
    """Resultado de uma varredura de parametros de um controlador."""

    grid: np.ndarray  # (combinacoes, parametros)
    cost: np.ndarray  # custo medio da tarefa por combinacao
    success: np.ndarray  # fracao de chegadas por combinacao
    best: np.ndarray  # a linha de `grid` de menor custo medio


def sweep(
    make_controller: Callable[[np.ndarray], object],
    grid: np.ndarray,
    compiled: Compiled,
    worlds: WorldParams,
    task: ClimbTask,
    *,
    engine: str = "warp",
    device: str | None = None,
    max_worlds: int = 8192,
) -> Sweep:
    """Avalia cada linha de `grid` em todos os mundos de `worlds`, em lotes de
    ate `max_worlds` mundos (combinacoes x mundos), e escolhe a de menor custo
    medio da tarefa.

    `make_controller` recebe os parametros repetidos por mundo, (combinacoes *
    mundos, parametros), e devolve o controlador vetorizado. O criterio de
    escolha e a mesma nota usada na avaliacao (energia, ou o custo fixo quando
    nao chega): uma combinacao que falha em parte dos mundos paga por isso.
    """
    n = worlds.n_worlds
    per_batch = max(1, max_worlds // n)
    costs, successes = [], []
    for start in range(0, len(grid), per_batch):
        rows = grid[start : start + per_batch]
        tiled = worlds.take(np.tile(np.arange(n), len(rows)))
        env = ClimbEnv(compiled, tiled, task, engine=engine, device=device)
        result = env.rollout(make_controller(np.repeat(rows, n, axis=0)))
        costs.append(result.cost.reshape(len(rows), n).mean(axis=1))
        successes.append(result.success.reshape(len(rows), n).mean(axis=1))
    cost = np.concatenate(costs)
    return Sweep(
        grid=grid, cost=cost, success=np.concatenate(successes), best=grid[int(np.argmin(cost))]
    )


def pid_from_row(rows: np.ndarray) -> PIDSpeedController:
    """Controlador PID a partir de linhas (referencia, Kp, Ki): uma linha (3,) ou
    uma por mundo (N, 3)."""
    rows = np.asarray(rows, dtype=float)
    return PIDSpeedController(rows[..., 0], rows[..., 1], rows[..., 2])


def voltage_limit_from_row(rows: np.ndarray) -> VoltageLimitController:
    rows = np.asarray(rows, dtype=float)
    return VoltageLimitController(rows[..., 0], rows[..., 1])


# --- politica ---------------------------------------------------------------------


@dataclass(frozen=True)
class PolicySpec:
    """Forma da rede e escalas das entradas. As escalas so deixam as entradas
    perto de 1; vem de numeros nominais das pecas e ficam gravadas com os pesos."""

    hidden: int
    speed_scale: float  # rad/s que vira 1
    voltage_reference: float  # V que vira 0
    voltage_scale: float  # V que vira 1
    max_delta: float  # maior variacao do ciclo de trabalho por periodo de controle

    @property
    def n_inputs(self) -> int:
        return 3

    @property
    def n_params(self) -> int:
        return self.hidden * self.n_inputs + self.hidden + self.hidden + 1


class MLPPolicy:
    """duty[k] = clip(duty[k-1] + max_delta * tanh(w2 . tanh(W1 x + b1) + b2), 0, 1).

    `params` e (D,) (os mesmos pesos em todos os mundos) ou (N, D) (um vetor de
    pesos por mundo, que e como a busca avalia a populacao inteira num lote)."""

    def __init__(self, spec: PolicySpec, params: np.ndarray):
        params = np.asarray(params, dtype=float)
        if params.shape[-1] != spec.n_params:
            raise ValueError(f"esperados {spec.n_params} pesos, recebidos {params.shape[-1]}")
        self.spec = spec
        self.params = params
        self.duty = np.zeros(0)

    def reset(self, n_worlds: int) -> None:
        if self.params.ndim == 2 and self.params.shape[0] != n_worlds:
            raise ValueError("um vetor de pesos por mundo: os tamanhos não batem")
        self.duty = np.zeros(n_worlds)

    def _unpack(self):
        s, p = self.spec, self.params
        h, i = s.hidden, s.n_inputs
        w1 = p[..., : h * i].reshape(*p.shape[:-1], h, i)
        b1 = p[..., h * i : h * i + h]
        w2 = p[..., h * i + h : h * i + 2 * h]
        b2 = p[..., -1]
        return w1, b1, w2, b2

    def act(self, obs: Observation) -> np.ndarray:
        s = self.spec
        x = np.stack(
            [
                obs.wheel_speed / s.speed_scale,
                (obs.bus_voltage - s.voltage_reference) / s.voltage_scale,
                self.duty,
            ],
            axis=-1,
        )
        w1, b1, w2, b2 = self._unpack()
        if w1.ndim == 2:  # os mesmos pesos em todos os mundos
            hidden = np.tanh(x @ w1.T + b1)
        else:  # um conjunto de pesos por mundo
            hidden = np.tanh(np.einsum("nhi,ni->nh", w1, x) + b1)
        out = np.tanh(np.sum(w2 * hidden, axis=-1) + b2)
        self.duty = np.clip(self.duty + s.max_delta * out, 0.0, 1.0)
        return self.duty


def save_policy(path: Path, spec: PolicySpec, params: np.ndarray, **metadata) -> None:
    """Grava pesos, forma e escalas num .npz (alguns KB). `metadata`: numeros e
    textos curtos sobre o treino (sementes, geracoes), para o arquivo se explicar."""
    np.savez(
        path,
        params=np.asarray(params, dtype=float),
        hidden=spec.hidden,
        speed_scale=spec.speed_scale,
        voltage_reference=spec.voltage_reference,
        voltage_scale=spec.voltage_scale,
        max_delta=spec.max_delta,
        **{f"meta_{k}": v for k, v in metadata.items()},
    )


def load_policy(path: Path) -> tuple[PolicySpec, np.ndarray, dict]:
    with np.load(path, allow_pickle=False) as f:
        spec = PolicySpec(
            hidden=int(f["hidden"]),
            speed_scale=float(f["speed_scale"]),
            voltage_reference=float(f["voltage_reference"]),
            voltage_scale=float(f["voltage_scale"]),
            max_delta=float(f["max_delta"]),
        )
        meta = {k[5:]: f[k].item() for k in f.files if k.startswith("meta_")}
        return spec, np.array(f["params"]), meta


# --- busca ------------------------------------------------------------------------


@dataclass
class CEMResult:
    mean: np.ndarray  # media final da gaussiana
    history: list[dict]  # por geracao: custo medio dos melhores, melhor custo, desvio medio
    means: list[np.ndarray]  # media da gaussiana depois de cada geracao


def cem(
    evaluate: Callable[[np.ndarray, int], np.ndarray],
    dim: int,
    *,
    population: int,
    elites: int,
    generations: int,
    sigma0: float,
    seed: int,
    sigma_floor: float = 0.02,
    mean0: np.ndarray | None = None,
    report: Callable[[int, dict], None] | None = None,
) -> CEMResult:
    """Minimiza `evaluate(pesos (P, dim), geracao) -> custos (P,)`.

    A cada geracao: sorteia P vetores de N(media, diag(sigma^2)), avalia, e faz
    media e sigma iguais a media e ao desvio padrao dos `elites` de menor custo.
    `sigma_floor` impede a gaussiana de colapsar cedo demais (ruido aditivo
    minimo, como em Szita e Lorincz, "Learning Tetris using the noisy
    cross-entropy method", 2006). O primeiro candidato de cada geracao e a
    propria media, sem ruido, para o progresso dela ser visivel no historico.
    """
    if not 1 <= elites < population:
        raise ValueError("elites tem que estar entre 1 e a população menos 1")
    rng = np.random.default_rng(seed)
    mean = np.zeros(dim) if mean0 is None else np.array(mean0, dtype=float)
    sigma = np.full(dim, float(sigma0))
    history, means = [], []
    for generation in range(generations):
        candidates = mean + sigma * rng.standard_normal((population, dim))
        candidates[0] = mean
        costs = np.asarray(evaluate(candidates, generation), dtype=float)
        order = np.argsort(costs)[:elites]
        best = candidates[order]
        entry = {
            "generation": generation,
            "mean_cost": float(costs[0]),
            "elite_cost": float(costs[order].mean()),
            "best_cost": float(costs[order[0]]),
            "sigma": float(sigma.mean()),
        }
        mean = best.mean(axis=0)
        sigma = np.maximum(best.std(axis=0), sigma_floor)
        history.append(entry)
        means.append(mean.copy())
        if report is not None:
            report(generation, entry)
    return CEMResult(mean=mean, history=history, means=means)


def train_policy(
    spec: PolicySpec,
    compiled: Compiled,
    worlds: WorldParams,
    task: ClimbTask,
    *,
    population: int,
    elites: int,
    generations: int,
    sigma0: float,
    seed: int,
    engine: str = "warp",
    device: str | None = None,
    report: Callable[[int, dict], None] | None = None,
) -> CEMResult:
    """Treina a politica por CEM na tarefa de subida.

    Cada candidato roda um episodio em cada mundo de `worlds` (os mesmos mundos
    para todos os candidatos e todas as geracoes: numeros aleatorios comuns, o
    que tira da comparacao entre candidatos a sorte do sorteio de mundos). O
    custo de um candidato e a media do custo moldado (`shaped_cost`) nesses
    mundos. O lote tem populacao x mundos mundos e e montado uma vez.
    """
    n = worlds.n_worlds
    tiled = worlds.take(np.tile(np.arange(n), population))
    env = ClimbEnv(compiled, tiled, task, engine=engine, device=device)

    def evaluate(candidates: np.ndarray, generation: int) -> np.ndarray:
        policy = MLPPolicy(spec, np.repeat(candidates, n, axis=0))
        return env.rollout(policy).shaped_cost.reshape(population, n).mean(axis=1)

    return cem(
        evaluate,
        spec.n_params,
        population=population,
        elites=elites,
        generations=generations,
        sigma0=sigma0,
        seed=seed,
        report=report,
    )


def select_checkpoint(
    spec: PolicySpec,
    candidates: list[np.ndarray],
    compiled: Compiled,
    worlds: WorldParams,
    task: ClimbTask,
    *,
    engine: str = "warp",
    device: str | None = None,
) -> tuple[int, np.ndarray]:
    """Entre varios vetores de pesos (as medias de cada geracao), escolhe o de
    menor custo medio da tarefa (o custo de avaliacao, nao o moldado) em mundos
    de validacao que o treino nao viu. Devolve (indice, custo de cada um)."""
    n = worlds.n_worlds
    tiled = worlds.take(np.tile(np.arange(n), len(candidates)))
    env = ClimbEnv(compiled, tiled, task, engine=engine, device=device)
    policy = MLPPolicy(spec, np.repeat(np.array(candidates), n, axis=0))
    cost = env.rollout(policy).cost.reshape(len(candidates), n).mean(axis=1)
    return int(np.argmin(cost)), cost


def evaluate_controllers(
    controllers: dict[str, object],
    compiled: Compiled,
    worlds: WorldParams,
    task: ClimbTask,
    *,
    engine: str = "warp",
    device: str | None = None,
    threads: int | None = None,
) -> dict[str, EpisodeResult]:
    """Roda cada controlador nos mesmos mundos (um episodio por mundo)."""
    env = ClimbEnv(compiled, worlds, task, engine=engine, device=device, threads=threads)
    return {name: env.rollout(controller) for name, controller in controllers.items()}


# --- comparacao -------------------------------------------------------------------

# Quantil de 97,5% da normal padrao: intervalo de 95% bilateral pela aproximacao
# normal da media amostral (teorema central do limite). Para M >= 30 a diferenca
# para a t de Student e menor que 5% na largura; por isso o minimo abaixo.
Z_95 = 1.959964
MIN_EPISODES = 30


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float

    @property
    def half_width(self) -> float:
        return (self.high - self.low) / 2


def mean_interval(values: np.ndarray) -> Interval:
    """Media e intervalo de confianca de 95%: media +- z * s / sqrt(M)."""
    values = np.asarray(values, dtype=float)
    if values.size < MIN_EPISODES:
        raise ValueError(f"são precisos pelo menos {MIN_EPISODES} episódios para o intervalo")
    mean = float(values.mean())
    half = Z_95 * float(values.std(ddof=1)) / math.sqrt(values.size)
    return Interval(mean, mean - half, mean + half)


@dataclass(frozen=True)
class Comparison:
    """Politica contra linha de base, nos mesmos episodios. Custo: menor e melhor."""

    episodes: int
    policy: Interval
    baseline: Interval
    difference: Interval  # politica - linha de base, por episodio (pareada)
    policy_success: float
    baseline_success: float

    @property
    def paired_superior(self) -> bool:
        """O intervalo da diferenca pareada fica inteiro abaixo de zero."""
        return self.difference.high < 0.0

    @property
    def intervals_separate(self) -> bool:
        """Criterio mais duro: os intervalos das duas medias nao se tocam."""
        return self.policy.high < self.baseline.low

    @property
    def superior(self) -> bool:
        """A politica supera a linha de base: os intervalos das medias se separam,
        a diferenca pareada e negativa com 95% de confianca, e a politica nao
        chega menos vezes que a linha de base."""
        return (
            self.intervals_separate
            and self.paired_superior
            and self.policy_success >= self.baseline_success
        )


def compare(
    policy_cost: np.ndarray,
    baseline_cost: np.ndarray,
    policy_success: np.ndarray,
    baseline_success: np.ndarray,
) -> Comparison:
    policy_cost = np.asarray(policy_cost, dtype=float)
    baseline_cost = np.asarray(baseline_cost, dtype=float)
    if policy_cost.shape != baseline_cost.shape:
        raise ValueError("a comparação pareada precisa dos mesmos episódios nos dois lados")
    return Comparison(
        episodes=int(policy_cost.size),
        policy=mean_interval(policy_cost),
        baseline=mean_interval(baseline_cost),
        difference=mean_interval(policy_cost - baseline_cost),
        policy_success=float(np.mean(policy_success)),
        baseline_success=float(np.mean(baseline_success)),
    )
