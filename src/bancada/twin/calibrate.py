"""Calibracao: ajusta os parametros mais incertos para a simulacao reproduzir a
telemetria de um ensaio.

O que e ajustado, por padrao: os parametros de confianca `estimado` que mais
pesam nos resultados (ARCHITECTURE.md, secoes 15 e 16): atrito do cenario,
resistencia interna da bateria e inercia do rotor do motor.

Metodo: minimos quadrados nao lineares com limites, Levenberg-Marquardt escrito
aqui com numpy. (O scipy nao e dependencia do projeto: so aparece por tabela no
extra `cad`, entao scipy.optimize.least_squares nao foi usado.)

  variavel:   x = ln(p), o logaritmo de cada parametro. Parametro fisico positivo
              fica positivo, e um passo em x e uma variacao relativa em p.
  residuo:    r = (simulado - medido) / sigma, sinal por sinal, amostra por amostra.
  custo:      S(x) = soma r^2.
  jacobiana:  J = dr/dx por diferenca central, J_j = (r(x + h e_j) - r(x - h e_j)) / 2h.
  passo:      (J^T J + lambda * diag(J^T J)) d = -J^T r     (Marquardt, 1963;
              Nocedal e Wright, "Numerical Optimization", cap. 10.3), cortado nos
              limites. Passo que baixa o custo e aceito e lambda cai; senao
              lambda sobe e o passo e refeito sem recalcular J.

Por que o passo da diferenca e grande (10% por padrao): a simulacao com contato
nao e suave nos parametros. Com roda patinando, mudar um parametro em 1% desloca
o instante de cada pequeno salto do contato, e a diferenca entre duas simulacoes
vizinhas tem um piso que nao depende do tamanho da perturbacao. Medido no robo de
teste: perturbacao de 1% e de 2% na inercia mudam a velocidade da roda no mesmo
tanto. O passo tem que ser grande o bastante para o efeito do parametro passar
desse piso. Duas outras medidas contra a mesma aspereza:
  - os sinais, medidos e simulados, passam por uma media movel de SMOOTHING
    segundos (50 ms) antes do residuo. Ela tira a vibracao do contato e a
    quantizacao do encoder, que nao carregam informacao sobre os parametros, e
    preserva os transitorios de centenas de milissegundos que carregam;
  - a nao repetibilidade e medida em cada calibracao, no ponto final, com quatro
    simulacoes a mais (todos os parametros perturbados juntos em +-1% e +-2%,
    FLOOR_PROBES). O que sobra do residuo depois de descontar a parte linear
    J * dx e a aspereza; projetada nos parametros por pinv(J), vira o desvio
    `std_from_simulation` de cada um, somado em quadratura ao do ruido.
A aceleracao longitudinal da IMU fica fora do ajuste por padrao: na simulacao ela
e dominada pela vibracao do contato (0,6 a 0,7 m/s^2 RMS no robo de teste).

Pesos: sigma de cada sinal comeca como o ruido de alta frequencia do proprio
sinal medido (`noise_scale`) e, na segunda etapa, passa a ser o RMS do residuo
daquele sinal depois do primeiro ajuste. Assim um sinal que a simulacao nao
reproduz bem (por ruido, por contato ou por erro de modelo) pesa menos, e nao e
preciso digitar o ruido de cada sensor.

Incerteza (aproximada): covariancia de x pela jacobiana no ponto final,

    C = (J^T J)^-1 J^T V J (J^T J)^-1

onde V e diagonal com a variancia do residuo de cada sinal (Seber e Wild,
"Nonlinear Regression", cap. 2: covariancia assintotica s^2 (J^T J)^-1; a forma
"sanduiche" acima e a mesma com variancia diferente por sinal, White, 1980).
A variancia de cada sinal e multiplicada por (1 + rho) / (1 - rho), com rho a
autocorrelacao de atraso 1 do residuo daquele sinal: residuo correlacionado no
tempo vale por menos amostras independentes (numero efetivo de amostras de um
processo AR(1), Bayley e Hammersley, 1946). O desvio padrao de x = ln(p) e o
desvio padrao relativo de p; o intervalo de 95% e p * exp(+-1,96 * desvio).

O intervalo so cobre ruido e a nao repetibilidade da simulacao. Erro de modelo
(resistencia ao rolamento que nao existe na simulacao, parametro fixo errado) nao
entra: o parametro ajustado absorve o erro e o intervalo nao avisa. Por isso o
resultado mostra o erro por sinal antes e depois: se o erro depois ainda e
grande frente ao ruido, o modelo nao explica o ensaio.

Identificabilidade: um parametro nao e identificavel com aquela telemetria quando
  - a coluna dele na jacobiana e quase nula: o efeito de mudar o parametro nao
    passa do piso de nao repetibilidade, ou o desvio padrao que so essa coluna
    permite passa de MAX_RELATIVE_STD (exemplo: atrito com o robo parado);
  - ou a correlacao dele com outro parametro passa de MAX_CORRELATION em modulo:
    os dois so sao identificaveis em conjunto.
Parametro com coluna quase nula no ponto inicial sai do ajuste e fica no valor
de partida, com o aviso.
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np

from bancada.core.quantity import Confidence, Quantity, Source
from bancada.core.units import to_si
from bancada.firmware.loop import counts_per_rad
from bancada.parts.schema import Battery, DCGearMotor, PartBase
from bancada.robot.compile import DEFAULT_ROTOR_INERTIA, compile_robot
from bancada.robot.schema import Robot
from bancada.scenario.schema import Scenario
from bancada.twin.compare import SignalError, signal_error, signals, unit_of
from bancada.twin.simulate import DutyProfile, replay_duty, simulate_compiled
from bancada.twin.telemetry import Telemetry
from bancada.verdict.sampling import DEFAULT_TOLERANCE, SCENARIO

# Passo relativo da diferenca central (em ln p). Ver o texto do modulo.
FD_STEP = 0.10
# Perturbacoes relativas (em todos os parametros juntos) usadas para medir a nao
# repetibilidade da simulacao. Pequenas frente ao passo da jacobiana, grandes o
# bastante para deslocar os saltos do contato e as bordas do encoder.
FLOOR_PROBES = (0.01, -0.01, 0.02, -0.02)
# Janela (s) da media movel aplicada aos sinais, medidos e simulados, antes do
# residuo. Ver o texto do modulo.
SMOOTHING = 0.05
# Fracao minima da coluna da jacobiana que tem que ser efeito do parametro.
MIN_SIGNAL_FRACTION = 0.5
# Um parametro cujo desvio padrao relativo passa disto nao foi identificado.
# Convencao do projeto: incerteza maior que metade do valor nao e medida.
MAX_RELATIVE_STD = 0.5
# Correlacao entre dois parametros acima da qual o aviso aparece. Convencao.
MAX_CORRELATION = 0.95
# Sinais usados no ajuste quando existem na telemetria. A velocidade angular
# (gyro) e as aceleracoes ficam de fora por padrao: num ensaio em linha reta so
# carregam vibracao do contato (ver o texto do modulo).
DEFAULT_SIGNALS = ("bus_voltage", "current", "wheel_speed")
# Unidade SI de cada campo ajustavel, para criar o campo quando a peca nao o tem.
SI_UNITS = {"friction": "dimensionless", "internal_resistance": "ohm", "rotor_inertia": "kg*m^2"}


class CalibrationError(RuntimeError):
    pass


@dataclass(frozen=True)
class Parameter:
    """Um parametro a ajustar: campo Quantity de uma peca, ou o atrito do cenario."""

    owner: str  # id da peca, ou "cenario"
    field: str
    initial: float  # SI
    lower: float  # SI
    upper: float  # SI
    # Confianca do valor de partida; None quando a peca nao informa o campo.
    confidence: Confidence | None = None

    @property
    def key(self) -> str:
        return f"{self.owner}.{self.field}"

    def __post_init__(self) -> None:
        if not 0 < self.lower <= self.initial <= self.upper:
            raise CalibrationError(
                f"{self.key}: a faixa precisa ser positiva e conter o valor de partida "
                f"({self.lower:g} <= {self.initial:g} <= {self.upper:g})"
            )


def _range_of(q: Quantity | None, fallback: float) -> tuple[float, float, float]:
    """(inicial, minimo, maximo) em SI. A faixa e o valor vezes e dividido por
    (1 + tol)^2: duas vezes, em logaritmo, a faixa de 95% que tol_rel declara
    (verdict/sampling.py), e nunca menos que o dobro e a metade. Campo ausente:
    de um decimo a dez vezes o valor padrao, porque nem a ordem de grandeza e
    conhecida. Sao faixas de busca, nao medidas."""
    if q is None:
        return fallback, fallback / 10, fallback * 10
    tolerance = q.tol_rel if q.tol_rel is not None else DEFAULT_TOLERANCE[q.confidence]
    factor = max((1 + tolerance) ** 2, 2.0)
    return q.si, q.si / factor, q.si * factor


def default_parameters(
    robot: Robot, library: dict[str, PartBase], scenario: Scenario
) -> list[Parameter]:
    """Atrito do cenario, resistencia interna da bateria e inercia do rotor, cada um
    so se o valor atual for `estimado` (ou ausente, no caso da inercia)."""
    found = []
    friction = scenario.world.friction
    if friction.confidence is Confidence.ESTIMADO:
        found.append(
            Parameter(SCENARIO, "friction", *_range_of(friction, 0.0), friction.confidence)
        )
    for part_id in sorted({m.part for m in robot.mounts}):
        part = library[part_id]
        if isinstance(part, Battery):
            q = part.internal_resistance
            if q.confidence is Confidence.ESTIMADO:
                found.append(
                    Parameter(part_id, "internal_resistance", *_range_of(q, 0.0), q.confidence)
                )
        elif isinstance(part, DCGearMotor):
            q = part.rotor_inertia
            if q is None or q.confidence is Confidence.ESTIMADO:
                found.append(
                    Parameter(
                        part_id,
                        "rotor_inertia",
                        *_range_of(q, DEFAULT_ROTOR_INERTIA),
                        q.confidence if q else None,
                    )
                )
    return found


def apply_parameters(
    library: dict[str, PartBase],
    scenario: Scenario,
    parameters: list[Parameter],
    values: np.ndarray,
) -> tuple[dict[str, PartBase], Scenario]:
    """Copia da biblioteca e do cenario com os parametros nos valores dados (SI).
    Fonte, confianca e tolerancia do campo ficam como estavam: e uma copia de
    trabalho para simular, nao uma peca nova."""
    library = dict(library)
    for parameter, value in zip(parameters, values, strict=True):
        if parameter.owner == SCENARIO:
            holder = scenario.world
        else:
            holder = library[parameter.owner]
        current = getattr(holder, parameter.field)
        if current is None:
            new = Quantity(
                value=float(value),
                unit=SI_UNITS[parameter.field],
                source=Source(note="valor de trabalho da calibracao"),
                confidence=Confidence.ESTIMADO,
            )
        else:
            # Valor na unidade original do campo: SI dividido pelo fator da unidade.
            new = current.model_copy(update={"value": float(value) / to_si(1.0, current.unit)[0]})
        holder = holder.model_copy(update={parameter.field: new})
        if parameter.owner == SCENARIO:
            scenario = scenario.model_copy(update={"world": holder})
        else:
            library[parameter.owner] = holder
    return library, scenario


def noise_scale(values: np.ndarray) -> float:
    """Desvio padrao do ruido de alta frequencia de um sinal amostrado.

    Para ruido branco de desvio s, a segunda diferenca d[n] = y[n+1] - 2 y[n] + y[n-1]
    tem variancia (1 + 4 + 1) s^2 = 6 s^2, e um sinal lento quase some nela. O
    desvio de d e estimado pela mediana do desvio absoluto (MAD * 1,4826, a
    constante que iguala o MAD ao desvio padrao numa normal), que ignora os poucos
    pontos em que o sinal de fato salta (um degrau de comando). Se o MAD e zero
    (sinal quantizado, quase sempre parado), usa o desvio padrao simples; se ate
    ele e zero, devolve 1: o sinal e constante e o peso nao importa.
    """
    d = np.diff(np.asarray(values, dtype=float), n=2)
    if len(d) == 0:
        return 1.0
    mad = float(np.median(np.abs(d - np.median(d)))) * 1.4826
    spread = float(np.std(d))
    # MAD desprezivel frente ao desvio: sinal parado quase sempre (so arredondamento).
    scale = mad if mad > 1e-6 * spread else spread
    return scale / math.sqrt(6) if scale > 0 else 1.0


@dataclass(frozen=True)
class ParameterResult:
    owner: str
    field: str
    unit: str  # unidade SI dos valores abaixo
    before: float
    after: float
    lower: float
    upper: float
    # Desvio padrao relativo (de ln p). None se o parametro nao e identificavel.
    relative_std: float | None
    # As duas partes de relative_std (somam em quadratura): ruido da telemetria e
    # nao repetibilidade da simulacao.
    std_from_noise: float | None
    std_from_simulation: float | None
    interval95: tuple[float, float] | None
    identifiable: bool
    at_bound: bool
    warnings: tuple[str, ...]
    confidence_before: Confidence | None

    @property
    def key(self) -> str:
        return f"{self.owner}.{self.field}"


@dataclass
class Calibration:
    id: str
    day: date
    parameters: list[ParameterResult]
    signals: list[str]  # sinais usados no ajuste
    errors_before: dict[str, SignalError]
    errors_after: dict[str, SignalError]
    cost_before: float
    cost_after: float
    correlation: np.ndarray  # entre os parametros ajustados (nan onde nao ha)
    iterations: int
    simulations: int
    seconds: float
    seconds_per_simulation: float
    fd_step: float
    # Fracao do custo final que e nao repetibilidade da simulacao (0 a 1).
    floor_fraction: float
    samples: int
    telemetry_origin: str
    warnings: list[str] = field(default_factory=list)

    def parameter(self, key: str) -> ParameterResult:
        for result in self.parameters:
            if result.key == key:
                return result
        raise KeyError(key)


class _Problem:
    """Guarda o que nao muda entre simulacoes e conta as simulacoes."""

    def __init__(
        self,
        robot,
        library,
        scenario,
        telemetry,
        parameters,
        duty,
        base_dir,
        timestep,
        scenario_dir=None,
    ):
        self.scenario_dir = scenario_dir
        self.robot, self.library, self.scenario = robot, library, scenario
        self.telemetry, self.parameters = telemetry, parameters
        self.base_dir, self.timestep = base_dir, timestep
        self.simulations = 0
        self.window = 1
        self.sim_seconds = 0.0
        compiled = compile_robot(
            robot,
            library,
            scenario,
            base_dir=base_dir,
            timestep=timestep,
            scenario_dir=scenario_dir,
        )
        self.duty: DutyProfile = duty or replay_duty(telemetry, len(compiled.motors))
        try:
            self.counts_per_rad = counts_per_rad(compiled)
        except ValueError:
            self.counts_per_rad = None  # motor sem encoder: sem velocidade de roda
        self.measured = signals(telemetry, self.counts_per_rad)

    def stack(self, values: dict[str, np.ndarray], names: list[str], sigma) -> np.ndarray:
        """Os sinais suavizados, cada um dividido pelo seu sigma, num vetor so."""
        return np.concatenate([_smooth(values[n], self.window) / sigma[n] for n in names])

    def simulate(self, x: np.ndarray) -> dict[str, np.ndarray]:
        start = time.perf_counter()
        library, scenario = apply_parameters(
            self.library, self.scenario, self.parameters, np.exp(x)
        )
        compiled = compile_robot(
            self.robot,
            library,
            scenario,
            base_dir=self.base_dir,
            timestep=self.timestep,
            scenario_dir=self.scenario_dir,
        )
        run = simulate_compiled(compiled, self.telemetry.time, self.duty)
        self.simulations += 1
        self.sim_seconds += time.perf_counter() - start
        return signals(run.telemetry, self.counts_per_rad)


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    """Media movel de `window` amostras, so onde a janela cabe inteira."""
    if window <= 1:
        return np.asarray(values, dtype=float)
    return np.convolve(values, np.full(window, 1.0 / window), mode="valid")


def _jacobian(problem: _Problem, x, active, names, sigma, h, base=None) -> np.ndarray:
    """dr/dx das colunas `active`. Com `base` (o residuo empilhado em x, sem o alvo),
    diferenca para a frente, uma simulacao por coluna: serve para andar. Sem `base`,
    diferenca central, duas simulacoes por coluna: serve para a incerteza."""
    columns = []
    for j in active:
        step = np.zeros_like(x)
        step[j] = h
        plus = problem.stack(problem.simulate(x + step), names, sigma)
        if base is None:
            minus = problem.stack(problem.simulate(x - step), names, sigma)
            columns.append((plus - minus) / (2 * h))
        else:
            columns.append((plus - base) / h)
    return np.array(columns).T


def _roughness(problem: _Problem, x, active, names, sigma, jac, base):
    """Mede a nao repetibilidade da simulacao em volta de x.

    Simula em x + e para quatro perturbacoes pequenas e conjuntas dos parametros
    ativos (FLOOR_PROBES) e tira o que a jacobiana preve: u = r(x + e) - r(x) - J e.
    Numa simulacao suave u seria quase zero (so curvatura). O que sobra e o que a
    simulacao muda "sozinha" quando um parametro muda um pouco.

    Devolve:
      floor:  media de |u|^2, a soma de quadrados nao repetivel da diferenca
              entre duas simulacoes vizinhas;
      shifts: para cada perturbacao, pinv(J) u: quanto esse desvio, se estivesse na
              telemetria, deslocaria cada parametro ajustado (a solucao de minimos
              quadrados lineares de J d = u). E uma amostra direta do erro que a
              nao repetibilidade poe no resultado.
    """
    pinv = np.linalg.pinv(jac)
    floors, shifts = [], []
    for scale in FLOOR_PROBES:
        step = np.zeros_like(x)
        step[active] = scale
        moved = problem.stack(problem.simulate(x + step), names, sigma)
        unexplained = moved - base - jac @ step[active]
        floors.append(float(unexplained @ unexplained))
        shifts.append(pinv @ unexplained)
    return float(np.mean(floors)), np.array(shifts)


def _signal_fraction(jac: np.ndarray, floor: float, h: float) -> np.ndarray:
    """Fracao da norma^2 de cada coluna de J que e efeito do parametro, e nao
    nao repetibilidade da simulacao.

    Cada coluna central e (r+ - r-) / 2h. Se a diferenca entre duas simulacoes
    vizinhas carrega uma parte imprevisivel de soma de quadrados F (`floor`), a
    coluna carrega F / (2h)^2. O que sobra da norma^2 depois de tirar isso e
    sinal. Fracao perto de 0: o parametro nao tem efeito que passe do piso.
    """
    raw = np.sum(jac**2, axis=0)
    safe = np.where(raw > 0, raw, 1.0)
    return np.where(raw > 0, np.clip(1 - floor / (4 * h**2) / safe, 0.0, 1.0), 0.0)


def _lag1(values: np.ndarray) -> float:
    """Autocorrelacao de atraso 1, limitada a [0, 0.95]."""
    centered = values - values.mean()
    denominator = float(centered @ centered)
    if denominator == 0:
        return 0.0
    return min(max(float(centered[1:] @ centered[:-1]) / denominator, 0.0), 0.95)


def calibrate(
    robot: Robot,
    library: dict[str, PartBase],
    scenario: Scenario,
    telemetry: Telemetry,
    parameters: list[Parameter] | None = None,
    *,
    duty: DutyProfile | None = None,
    signal_names: tuple[str, ...] = DEFAULT_SIGNALS,
    fd_step: float = FD_STEP,
    max_iterations: int = 6,
    step_tolerance: float = 5e-3,
    smooth: float = SMOOTHING,
    base_dir: Path | None = None,
    timestep: float = 0.001,
    today: date | None = None,
    scenario_dir: Path | None = None,
) -> Calibration:
    """Ajusta `parameters` (padrao: `default_parameters`) para a simulacao do
    ensaio reproduzir `telemetry`.

    O ensaio e repetido com o ciclo de trabalho gravado na telemetria, ou com
    `duty` (tempo desde a primeira amostra -> ciclo de trabalho por motor) se a
    telemetria nao o traz. `scenario` tem que ser o do ensaio (o angulo da rampa
    em que o robo andou). `signal_names` sao prefixos: "wheel_speed" pega todas
    as rodas. Cada etapa para em `max_iterations` ou quando o passo relativo de
    todos os parametros fica abaixo de `step_tolerance`.
    """
    started = time.perf_counter()
    if parameters is None:
        parameters = default_parameters(robot, library, scenario)
    if not parameters:
        raise CalibrationError("nenhum parâmetro a ajustar (nenhum é 'estimado')")
    if len({p.key for p in parameters}) != len(parameters):
        raise CalibrationError("parâmetro repetido na lista")
    problem = _Problem(
        robot, library, scenario, telemetry, parameters, duty, base_dir, timestep, scenario_dir
    )
    x0 = np.log([p.initial for p in parameters])
    low = np.log([p.lower for p in parameters])
    high = np.log([p.upper for p in parameters])
    here = problem.simulate(x0)
    start = here
    names = [
        n
        for n in problem.measured
        if n in here and any(n.startswith(prefix) for prefix in signal_names)
    ]
    if not names:
        raise CalibrationError(
            "a telemetria não traz nenhum dos sinais pedidos: " + ", ".join(signal_names)
        )
    samples = len(telemetry.time)
    problem.window = max(1, round(smooth / telemetry.period))
    if samples < 3 * problem.window:
        raise CalibrationError("telemetria curta demais para a janela de suavização")
    warnings: list[str] = []
    target = {n: problem.measured[n] for n in names}
    sigma = {n: noise_scale(_smooth(target[n], problem.window)) for n in names}
    # Piso de cada sigma: um milesimo do ruido estimado e, na velocidade de roda
    # tirada do encoder, o ruido de quantizacao. Uma contagem por intervalo vale
    # q = 1 / (contagens_por_radiano * periodo) em velocidade. A media movel de n
    # diferencas de contagem se cancela termo a termo e sobra
    # (contagem_final - contagem_inicial) / n: dois erros de arredondamento
    # independentes, cada um uniforme em +-1/2 contagem, de variancia 1/12 (modelo
    # de ruido de quantizacao de Widrow). O desvio da velocidade suavizada e entao
    # q * raiz(2/12) / n = q / (n * raiz(6)).
    minimum = {n: sigma[n] * 1e-3 for n in names}
    if telemetry.encoder is not None and problem.counts_per_rad:
        step = 1.0 / (problem.counts_per_rad * telemetry.period)
        for n in names:
            if n.startswith("wheel_speed"):
                minimum[n] = step / (problem.window * math.sqrt(6))
                sigma[n] = max(sigma[n], minimum[n])

    def misfit(values: dict[str, np.ndarray], n: str) -> np.ndarray:
        return _smooth(values[n] - target[n], problem.window)

    def stacked(values: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
        return problem.stack(values, names, weights)

    # --- quem tem efeito no ponto de partida ---
    everyone = list(range(len(parameters)))
    jac = _jacobian(problem, x0, everyone, names, sigma, fd_step)
    floor, _ = _roughness(problem, x0, everyone, names, sigma, jac, stacked(here, sigma))
    fraction = _signal_fraction(jac, floor, fd_step)
    norms = np.sum(jac**2, axis=0)
    # Sem efeito: menos da metade da coluna e sinal, ou o desvio que ela sozinha
    # permite, 1 / norma (residuo em unidades de sigma), passa do limite.
    insensitive = [
        j
        for j in everyone
        if fraction[j] < MIN_SIGNAL_FRACTION or norms[j] * fraction[j] < 1 / MAX_RELATIVE_STD**2
    ]
    active = [j for j in everyone if j not in insensitive]

    # --- ajuste em duas etapas (pesos iniciais, depois pesos pelo residuo) ---
    x = x0.copy()
    iterations = 0
    for stage in range(2):
        if not active:
            break
        if stage == 1:
            for n in names:
                rms = float(np.sqrt(np.mean(misfit(here, n) ** 2)))
                sigma[n] = max(rms, minimum[n])
        goal = stacked(target, sigma)
        r = stacked(here, sigma) - goal
        cost = float(r @ r)
        damping = 1e-2
        for _ in range(max_iterations):
            iterations += 1
            if stage == 0 and iterations == 1:
                jac_now = jac[:, active]
            else:
                jac_now = _jacobian(problem, x, active, names, sigma, fd_step, base=r + goal)
            gradient = jac_now.T @ r
            jtj = jac_now.T @ jac_now
            accepted = False
            while damping < 1e8:
                delta = np.linalg.lstsq(
                    jtj + damping * np.diag(np.diag(jtj)) + 1e-12 * np.eye(len(active)),
                    -gradient,
                    rcond=None,
                )[0]
                trial = x.copy()
                trial[active] = np.clip(x[active] + delta, low[active], high[active])
                if float(np.max(np.abs(trial - x))) < step_tolerance:
                    break
                candidate = problem.simulate(trial)
                r_trial = stacked(candidate, sigma) - goal
                if float(r_trial @ r_trial) < cost:
                    x, here, r, cost = trial, candidate, r_trial, float(r_trial @ r_trial)
                    damping = max(damping / 3, 1e-6)
                    accepted = True
                    break
                damping *= 4
            if not accepted:
                break

    # --- incerteza e identificabilidade no ponto final ---
    final_sigma = {}
    variance = {}
    for n in names:
        difference = misfit(here, n)
        rms = float(np.sqrt(np.mean(difference**2)))
        final_sigma[n] = max(rms, minimum[n])
        rho = _lag1(difference)
        # Residuo em unidades de final_sigma tem variancia 1; a correlacao no tempo
        # a multiplica por (1 + rho) / (1 - rho).
        variance[n] = (1 + rho) / (1 - rho)
    goal = stacked(target, final_sigma)
    r = stacked(here, final_sigma) - goal
    cost_after = float(r @ r)
    r0 = stacked(start, final_sigma) - goal

    count = len(parameters)
    std = np.full(count, np.nan)
    std_noise = np.full(count, np.nan)
    std_floor = np.full(count, np.nan)
    correlation = np.full((count, count), np.nan)
    floor_fraction = 0.0
    notes: dict[int, list[str]] = {j: [] for j in everyone}
    for j in insensitive:
        notes[j].append(
            "não identificável com esta telemetria: os sinais quase não mudam com este "
            "parâmetro (coluna da jacobiana quase nula); ficou no valor de partida"
        )
    if active:
        jac = _jacobian(problem, x, active, names, final_sigma, fd_step)
        floor, shifts = _roughness(problem, x, active, names, final_sigma, jac, r + goal)
        # Metade do piso: o residuo final carrega o desvio de UMA simulacao, e o piso
        # mede a diferenca entre duas.
        floor_fraction = min(floor / 2 / cost_after, 1.0) if cost_after > 0 else 0.0
        fraction = _signal_fraction(jac, floor, fd_step)
        inverse = np.linalg.pinv(jac.T @ jac)
        per_signal = len(r) // len(names)
        v = np.concatenate([np.full(per_signal, variance[n]) for n in names])
        # Sanduiche com graus de liberdade: m / (m - p) (Seber e Wild, cap. 2).
        m = len(r)
        covariance = inverse @ (jac.T * v) @ jac @ inverse * m / max(m - len(active), 1)
        # Parte da nao repetibilidade: media dos quadrados dos deslocamentos medidos
        # (`_roughness`). Soma em variancia com a parte do ruido: sao causas
        # independentes. Na correlacao entre parametros so entra a parte do ruido.
        rough = np.mean(shifts**2, axis=0)
        deviations = np.sqrt(np.maximum(np.diag(covariance), 0.0) + rough)
        noise_only = np.sqrt(np.maximum(np.diag(covariance), 0.0))
        for k, j in enumerate(active):
            std[j], std_noise[j], std_floor[j] = deviations[k], noise_only[k], math.sqrt(rough[k])
            if fraction[k] < MIN_SIGNAL_FRACTION:
                notes[j].append(
                    "não identificável com esta telemetria: o efeito do parâmetro não passa "
                    "da não repetibilidade da simulação"
                )
            elif deviations[k] > MAX_RELATIVE_STD:
                notes[j].append(
                    f"não identificável com esta telemetria: incerteza de "
                    f"{deviations[k]:.0%} do valor"
                )
            if abs(x[j] - low[j]) < 1e-9 or abs(x[j] - high[j]) < 1e-9:
                notes[j].append("parou no limite da faixa de busca; o valor pode estar fora dela")
        for a, ja in enumerate(active):
            for b, jb in enumerate(active):
                if noise_only[a] > 0 and noise_only[b] > 0:
                    correlation[ja, jb] = covariance[a, b] / (noise_only[a] * noise_only[b])
        for a, ja in enumerate(active):
            for b in range(a + 1, len(active)):
                jb = active[b]
                if abs(correlation[ja, jb]) > MAX_CORRELATION:
                    text = (
                        "identificáveis só em conjunto com esta telemetria: correlação de "
                        f"{correlation[ja, jb]:+.2f} entre {parameters[ja].key} e "
                        f"{parameters[jb].key}"
                    )
                    notes[ja].append(text)
                    notes[jb].append(text)

    results = []
    values = np.exp(x)
    for j, parameter in enumerate(parameters):
        bad = any("identific" in note for note in notes[j])
        ok = j in active and not bad and math.isfinite(std[j])
        interval = None
        if ok:
            interval = (
                float(values[j] * math.exp(-1.96 * std[j])),
                float(values[j] * math.exp(1.96 * std[j])),
            )
        results.append(
            ParameterResult(
                owner=parameter.owner,
                field=parameter.field,
                unit=SI_UNITS.get(parameter.field, "SI"),
                before=parameter.initial,
                after=float(values[j]) if j in active else parameter.initial,
                lower=parameter.lower,
                upper=parameter.upper,
                relative_std=float(std[j]) if ok else None,
                std_from_noise=float(std_noise[j]) if ok else None,
                std_from_simulation=float(std_floor[j]) if ok else None,
                interval95=interval,
                identifiable=ok,
                at_bound=any("limite" in note for note in notes[j]),
                warnings=tuple(notes[j]),
                confidence_before=parameter.confidence,
            )
        )
    if not active:
        warnings.append(
            "nenhum parâmetro tem efeito mensurável nesta telemetria; nada foi ajustado"
        )
    common = [n for n in problem.measured if n in here]
    errors_before = {n: signal_error(problem.measured[n], start[n]) for n in common}
    errors_after = {n: signal_error(problem.measured[n], here[n]) for n in common}
    seconds = time.perf_counter() - started
    day = today or date.today()
    digest = hashlib.sha256()
    digest.update(telemetry.time.tobytes())
    for n in names:
        digest.update(n.encode())
        digest.update(np.ascontiguousarray(problem.measured[n]).tobytes())
    for result in results:
        digest.update(f"{result.key}={result.after!r}".encode())
    return Calibration(
        id=f"cal-{day.isoformat()}-{digest.hexdigest()[:8]}",
        day=day,
        parameters=results,
        signals=names,
        errors_before=errors_before,
        errors_after=errors_after,
        cost_before=float(r0 @ r0),
        cost_after=cost_after,
        correlation=correlation,
        iterations=iterations,
        simulations=problem.simulations,
        seconds=seconds,
        seconds_per_simulation=problem.sim_seconds / max(problem.simulations, 1),
        fd_step=fd_step,
        floor_fraction=floor_fraction,
        samples=samples,
        telemetry_origin=telemetry.origin,
        warnings=warnings,
    )


def format_report(result: Calibration) -> str:
    """Texto do resultado, para a CLI e para o relatorio."""
    lines = [
        f"Calibração {result.id} ({result.samples} amostras, telemetria {result.telemetry_origin})",
        f"  {result.simulations} simulações em {result.seconds:.1f} s "
        f"({result.seconds_per_simulation * 1000:.0f} ms cada), {result.iterations} iterações",
        "",
        "Parâmetros (SI):",
    ]
    for p in result.parameters:
        line = f"  {p.key} [{p.unit}]: antes {p.before:.4g}, depois {p.after:.4g}"
        if p.identifiable:
            low, high = p.interval95
            line += f", desvio {p.relative_std:.1%}, faixa de 95% de {low:.4g} a {high:.4g}"
        lines.append(line)
        lines += [f"      aviso: {w}" for w in p.warnings]
    lines += ["", "Erro por sinal (RMS; antes -> depois):"]
    for name, before in result.errors_before.items():
        after = result.errors_after[name]
        used = "" if name in result.signals else "  (não usado no ajuste)"
        lines.append(f"  {name}: {before.rms:.4g} -> {after.rms:.4g} {unit_of(name)}{used}")
    lines += [f"aviso: {w}" for w in result.warnings]
    return "\n".join(lines)
