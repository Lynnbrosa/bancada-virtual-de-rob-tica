"""O gemeo: a simulacao acoplada produzindo telemetria no mesmo formato do robo.

Repete um ensaio na simulacao (sim.run) aplicando o ciclo de trabalho gravado na
telemetria, e amostra os mesmos sinais que o robo mede, nos mesmos instantes:

  - tensao do barramento e corrente da bateria: media dos passos da simulacao
    dentro de cada intervalo de amostragem (um sensor como o INA226 integra a
    medida entre duas leituras);
  - encoder: contagens inteiras do angulo da junta no instante da amostra,
    contagens = arredonda(angulo * contagens_por_radiano). firmware/loop.py usa o
    piso; aqui o robo comeca no meio de uma contagem, e nao em cima de uma borda,
    para que um tremor de assentamento menor que meia contagem nao vire um pulso
    falso. A fase real do encoder na partida e desconhecida: as duas convencoes
    diferem em no maximo uma contagem;
  - IMU ideal na origem do corpo raiz, alinhada com o referencial do robo:
    forca especifica f = R^T (a - g) e velocidade angular no referencial do corpo
    (o que um acelerometro e um giroscopio medem; Titterton e Weston, "Strapdown
    Inertial Navigation Technology", cap. 2). Media dentro do intervalo.
    Parado numa rampa de angulo th: f = (g sen th, 0, g cos th).

Hipoteses declaradas: o robo comeca o ensaio parado, no instante da primeira
amostra; o ciclo de trabalho entre duas amostras e o da amostra anterior
(segurador de ordem zero); os sensores simulados nao tem ruido nem desvio
(o ruido so entra em `add_noise`, para gerar telemetria sintetica de teste).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from bancada.firmware.loop import counts_per_rad
from bancada.parts.schema import PartBase
from bancada.robot.compile import Compiled, compile_robot
from bancada.robot.schema import Robot
from bancada.scenario.schema import Scenario
from bancada.sim.run import StepState, Trace, run
from bancada.twin.telemetry import ORIGIN_SYNTHETIC, Telemetry

# tempo desde o inicio do ensaio (s) -> ciclo de trabalho por motor.
DutyProfile = Callable[[float], np.ndarray]


class TwinError(RuntimeError):
    pass


def replay_duty(telemetry: Telemetry, motors: int) -> DutyProfile:
    """Ciclo de trabalho gravado, segurado ate a amostra seguinte."""
    if telemetry.duty is None:
        raise TwinError(
            "a telemetria não traz o ciclo de trabalho aplicado (duty); sem ele não dá "
            "para repetir o ensaio na simulação: informe o comando"
        )
    if telemetry.duty.shape[1] != motors:
        raise TwinError(f"a telemetria tem {telemetry.duty.shape[1]} motores e o robô tem {motors}")
    times = telemetry.time - telemetry.time[0]
    duty = telemetry.duty

    def profile(t: float) -> np.ndarray:
        # Ultima amostra com tempo <= t (1e-9 s de folga para o arredondamento).
        index = int(np.searchsorted(times, t + 1e-9, side="right")) - 1
        return duty[max(index, 0)]

    return profile


@dataclass
class TwinRun:
    telemetry: Telemetry  # o que o robo simulado mediria, nos instantes pedidos
    trace: Trace
    counts_per_rad: float | None  # None se o motor nao tem encoder


def _block_mean(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Media de `values` (um por passo) em cada bloco [edges[j-1], edges[j]); a
    amostra 0 recebe o primeiro passo. Bloco vazio repete o valor anterior."""
    total = np.concatenate([np.zeros((1, *values.shape[1:])), np.cumsum(values, axis=0)])
    out = np.empty((len(edges), *values.shape[1:]))
    out[0] = values[0]
    for j in range(1, len(edges)):
        a, b = edges[j - 1], edges[j]
        out[j] = (total[b] - total[a]) / (b - a) if b > a else out[j - 1]
    return out


def simulate_telemetry(
    robot: Robot,
    library: dict[str, PartBase],
    scenario: Scenario,
    sample_times: np.ndarray,
    duty: DutyProfile,
    *,
    base_dir: Path | None = None,
    timestep: float = 0.001,
    fixed_current: float = 0.0,
    scenario_dir: Path | None = None,
) -> TwinRun:
    """Simula o ensaio e amostra a telemetria em `sample_times` (s). O ensaio comeca
    em sample_times[0], com o robo parado. `scenario_dir` e a pasta do arquivo do
    cenario (arquivos que ele referencia sao relativos a ela)."""
    compiled = compile_robot(
        robot, library, scenario, base_dir=base_dir, timestep=timestep, scenario_dir=scenario_dir
    )
    return simulate_compiled(compiled, sample_times, duty, fixed_current=fixed_current)


def simulate_compiled(
    compiled: Compiled,
    sample_times: np.ndarray,
    duty: DutyProfile,
    *,
    fixed_current: float = 0.0,
) -> TwinRun:
    sample_times = np.asarray(sample_times, dtype=float)
    model = compiled.model
    dt = float(model.opt.timestep)
    relative = sample_times - sample_times[0]
    steps = max(round(relative[-1] / dt), 1)
    n = len(compiled.motors)
    dofs = np.array([m.dof for m in compiled.motors])
    qpos_adr = model.jnt_qposadr[model.dof_jntid[dofs]]
    root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, compiled.root_body)
    if model.body_jntnum[root] != 1 or model.jnt_type[model.body_jntadr[root]] != 0:
        raise TwinError("a IMU simulada supõe o corpo raiz com junta livre")
    gravity = np.array(model.opt.gravity)

    angle = np.zeros((steps, n))
    accel = np.zeros((steps, 3))
    gyro = np.zeros((steps, 3))
    previous_velocity = np.zeros(3)

    def controller(t: float, omega: np.ndarray) -> np.ndarray:
        return np.asarray(duty(t), dtype=float)

    def observer(state: StepState, data: mujoco.MjData) -> None:
        k = state.step
        rotation = data.xmat[root].reshape(3, 3)
        # Junta livre do MuJoCo: qvel[0:3] e a velocidade linear da origem do corpo no
        # mundo; qvel[3:6] e a velocidade angular ja no referencial do corpo. A
        # aceleracao e a diferenca de velocidade do passo (a que o integrador de
        # fato aplicou), nao data.qacc, que no integrador implicito e so a previsao.
        velocity = data.qvel[0:3].copy()
        accel[k] = rotation.T @ ((velocity - previous_velocity) / dt - gravity)
        previous_velocity[:] = velocity
        gyro[k] = data.qvel[3:6]
        angle[k] = data.qpos[qpos_adr]

    trace = run(compiled, controller, steps * dt, fixed_current=fixed_current, observer=observer)

    # Passo k cobre [k dt, (k+1) dt). Amostra j fecha no passo edges[j].
    edges = np.clip(np.round(relative / dt).astype(int), 0, steps)
    try:
        cpr = counts_per_rad(compiled)
    except ValueError:
        cpr = None
    encoder = None
    if cpr is not None:
        # Angulo no instante da amostra: o estado depois do passo edges[j] - 1.
        at_sample = np.vstack([np.zeros((1, n)), angle])[edges]
        encoder = np.rint(at_sample * cpr).astype(np.int64)
    telemetry = Telemetry(
        time=sample_times,
        bus_voltage=_block_mean(trace.bus_voltage, edges),
        current=_block_mean(trace.battery_current, edges),
        encoder=encoder,
        accel=_block_mean(accel, edges),
        gyro=_block_mean(gyro, edges),
        duty=np.array([duty(t) for t in relative], dtype=float),
        origin=ORIGIN_SYNTHETIC,
        notes=["telemetria gerada pela simulação"],
    )
    return TwinRun(telemetry, trace, cpr)


@dataclass(frozen=True)
class SensorNoise:
    """Desvio padrao do ruido branco somado a cada sinal sintetico. Sao parametros
    do TESTE, nao de pecas: quem gera telemetria sintetica escolhe e declara."""

    bus_voltage: float = 0.0  # V
    current: float = 0.0  # A
    accel: float = 0.0  # m/s^2
    gyro: float = 0.0  # rad/s


def add_noise(telemetry: Telemetry, noise: SensorNoise, seed: int) -> Telemetry:
    """Copia da telemetria com ruido gaussiano. O encoder nao recebe ruido: o erro
    dele e a quantizacao em contagens inteiras, que ja esta la."""
    rng = np.random.default_rng(seed)

    def noisy(column, sigma):
        if column is None or sigma == 0:
            return column
        return column + rng.normal(0.0, sigma, size=column.shape)

    return Telemetry(
        time=telemetry.time.copy(),
        bus_voltage=noisy(telemetry.bus_voltage, noise.bus_voltage),
        current=noisy(telemetry.current, noise.current),
        encoder=telemetry.encoder,
        accel=noisy(telemetry.accel, noise.accel),
        gyro=noisy(telemetry.gyro, noise.gyro),
        duty=telemetry.duty,
        wheel_speed=telemetry.wheel_speed,
        origin=ORIGIN_SYNTHETIC,
        notes=[*telemetry.notes, f"ruído gaussiano somado (semente {seed})"],
    )
