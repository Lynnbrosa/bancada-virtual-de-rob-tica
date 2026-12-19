"""A tarefa de aprendizado por reforco da Fase 7, e o ambiente que a roda.

A TAREFA (definida aqui, com pecas ficticias; usada no treino e na avaliacao):

    O robo ficticio de 4 rodas, com chassi de 8 kg, sobe 1 m de uma rampa de
    15 graus em ate 12 s, gastando o minimo de energia da bateria.

O que a torna dificil de verdade: a bateria ficticia e posta com resistencia
interna de 400 mohm (tolerancia de 50%, a da propria peca) e os drivers com
desligamento por subtensao em 9,5 V. Com a carga pesada, acelerar de uma vez
derruba o barramento, os drivers desligam e o robo nao sobe. Quanto mais
rapido o robo anda, menos energia gasta por metro (a perda no cobre, R I^2,
dura menos tempo), mas mais perto do desligamento ele fica, e o quanto da para
puxar depende da bateria e da massa de cada mundo sorteado.

Os dois valores trocados nas pecas ficticias sao de projeto do teste, nao de
peca real. `failure_cost` = 1000 J, cerca de 3 vezes a energia de uma chegada
tipica (300 J): convencao da tarefa, fixada antes de treinar qualquer politica.
"""

import itertools

import numpy as np
import pytest

from bancada.core.quantity import Quantity
from bancada.learn.env import (
    STRUCTURE_MASS_TOLERANCE,
    ClimbEnv,
    ClimbTask,
    Observation,
    sample_worlds,
)
from bancada.learn.rl import PIDSpeedController, PolicySpec
from bancada.physics.batch import WorldParams
from bancada.power.motor import derive_motor_constants
from bancada.robot.compile import compile_robot
from bancada.sim.run import run
from tests import vehicle

CHASSIS_MASS = "8 kg"
RAMP_ANGLE = "15 deg"
FRICTION = 1.0
BATTERY_RESISTANCE_MOHM = 400.0
UNDERVOLTAGE_V = 9.5
TASK = ClimbTask(distance=1.0, time_limit=12.0, failure_cost=1000.0)

# Sementes separadas: treino, validacao (escolha da geracao e ajuste do PID) e
# teste (avaliacao final; nunca usada para escolher nada). A semente 303 foi a
# de desenvolvimento: serviu para olhar resultados enquanto o treino era
# montado (numero de mundos de treino, de geracoes) e por isso nao e a de teste.
TRAIN_SEED = 101
VALIDATION_SEED = 202
DEVELOPMENT_SEED = 303
TEST_SEED = 404


def problem():
    """(robo, biblioteca, cenario) nominais da tarefa."""
    library = dict(vehicle.library())
    battery = library["teste.bateria-ficticia"]
    library["teste.bateria-ficticia"] = battery.model_copy(
        update={
            "internal_resistance": battery.internal_resistance.model_copy(
                update={"value": BATTERY_RESISTANCE_MOHM}
            )
        }
    )
    driver = library["teste.driver-ficticio"]
    library["teste.driver-ficticio"] = driver.model_copy(
        update={
            "undervoltage_shutdown": Quantity(
                value=UNDERVOLTAGE_V,
                unit="V",
                source={"note": "valor de projeto do teste (peça fictícia)"},
                confidence="estimado",
                tol_rel=0.0,
            )
        }
    )
    return vehicle.robot(CHASSIS_MASS), library, vehicle.ramp(FRICTION, RAMP_ANGLE)


def worlds(seed: int, n: int):
    """`n` mundos sorteados com a semente dada: (robos compilados, WorldParams)."""
    compiled = sample_worlds(*problem(), n, seed)
    return compiled, WorldParams.from_compiled(compiled)


def policy_spec() -> PolicySpec:
    """Escalas das entradas da politica, tiradas das pecas nominais."""
    _, library, _ = problem()
    return PolicySpec(
        hidden=6,
        speed_scale=library["teste.motor-ficticio"].no_load_speed.si,
        voltage_reference=UNDERVOLTAGE_V,
        voltage_scale=1.0,
        max_delta=0.05,
    )


class FullThrottle:
    def reset(self, n_worlds):
        self.n = n_worlds

    def act(self, obs):
        return np.ones(self.n)


class SlowRamp:
    """Sobe o ciclo de trabalho devagar ate um teto."""

    def __init__(self, rate, top):
        self.rate, self.top = rate, top

    def reset(self, n_worlds):
        self.n = n_worlds

    def act(self, obs):
        return np.full(self.n, min(self.rate * obs.time, self.top))


def test_sampled_worlds_are_reproducible_and_differ_by_seed():
    a, _ = worlds(7, 3)
    b, _ = worlds(7, 3)
    c, _ = worlds(8, 3)
    assert [w.xml for w in a] == [w.xml for w in b]
    assert a[0].battery.internal_resistance.si == b[0].battery.internal_resistance.si
    assert a[0].xml != c[0].xml
    assert a[0].xml != a[1].xml


def test_sampled_worlds_follow_the_declared_tolerances():
    """Lognormal de mediana 1 com sigma = ln(1 + tol) / 2: a mediana fica no
    nominal e ~95% dos sorteios entre nominal / (1 + tol) e nominal * (1 + tol)."""
    compiled, params = worlds(11, 400)
    r_int = params.battery_resistance
    nominal = BATTERY_RESISTANCE_MOHM / 1000
    assert np.median(r_int) == pytest.approx(nominal, rel=0.05)
    inside = np.mean((r_int > nominal / 1.5) & (r_int < nominal * 1.5))
    assert 0.92 < inside < 0.98
    # Massa: um fator comum em todos os corpos da estrutura.
    chassis = np.array([c.robot.bodies[0].mass for c in compiled])
    wheel = np.array([c.robot.bodies[1].mass for c in compiled])
    np.testing.assert_allclose(chassis / 8.0, wheel / 0.05, rtol=1e-12)
    factor = chassis / 8.0
    assert np.median(factor) == pytest.approx(1.0, abs=0.01)
    tol = STRUCTURE_MASS_TOLERANCE
    assert 0.92 < np.mean((factor > 1 / (1 + tol)) & (factor < 1 + tol)) < 0.98
    # Atrito do cenario e constantes do motor tambem variam.
    assert np.ptp(params.model_fields["geom_friction"][:, 0, 0]) > 0.2
    assert np.ptp(params.kt[:, 0]) > 0.02


def test_full_throttle_browns_out_and_a_gentle_ramp_arrives():
    """O fenomeno que define a tarefa, no mundo nominal: comando cheio desde o
    inicio derruba o barramento e o robo nao chega; subindo devagar, chega."""
    c = compile_robot(*problem())
    env = ClimbEnv(c, WorldParams.nominal(c, 1), TASK, engine="mujoco")
    brute = env.rollout(FullThrottle())
    assert not brute.success[0]
    assert brute.undervoltage[0]
    assert brute.cost[0] == TASK.failure_cost
    assert brute.shaped_cost[0] > TASK.failure_cost
    assert np.isnan(brute.arrival_time[0])

    gentle = env.rollout(SlowRamp(rate=0.5, top=0.8))
    assert gentle.success[0]
    assert not gentle.undervoltage[0]
    assert 0 < gentle.arrival_time[0] < TASK.time_limit
    assert gentle.cost[0] == gentle.energy[0] == gentle.shaped_cost[0]
    # Limite inferior fisico: a energia da bateria nao pode ser menor que o
    # trabalho contra a gravidade, m g sen(theta) d.
    mass = float(c.model.body_subtreemass[1])
    work = mass * 9.80665 * np.sin(np.radians(15)) * TASK.distance
    assert gentle.energy[0] > work
    assert gentle.energy[0] < TASK.failure_cost


class RunAdapter:
    """Poe um controlador do ambiente dentro de sim/run.py: decide a cada
    periodo de controle com a velocidade media das rodas e a ultima tensao do
    barramento, e segura o ciclo de trabalho entre decisoes."""

    def __init__(self, controller, task, dt, n_motors):
        self.controller, self.n = controller, n_motors
        self.dt, self.every = dt, round(task.control_period / dt)
        self.voltage = 0.0
        self.duty = 0.0
        controller.reset(1)

    def __call__(self, t, omega):
        k = round(t / self.dt)
        if k > 0 and k % self.every == 0:
            obs = Observation(
                time=k * self.dt,
                wheel_speed=np.array([omega.mean()]),
                bus_voltage=np.array([self.voltage]),
            )
            self.duty = float(np.clip(self.controller.act(obs)[0], 0.0, 1.0))
        return np.full(self.n, self.duty)

    def observe(self, t, voltage, current):
        self.voltage = float(voltage)


def reference_episode(compiled, controller, task):
    """A nota de um episodio calculada so com sim/run.py (a referencia de CPU).
    Devolve (chegou, energia ate a chegada)."""
    dt = float(compiled.model.opt.timestep)
    every = round(task.control_period / dt)
    adapter = RunAdapter(controller, task, dt, len(compiled.motors))
    trace = run(compiled, adapter, task.time_limit + dt)
    r_int = compiled.battery.internal_resistance.si
    # Voc = V_bus + R_int * I (modelo da bateria); energia = integral de Voc * I.
    voc = trace.bus_voltage + r_int * trace.battery_current
    energy = np.concatenate([[0.0], np.cumsum(voc * trace.battery_current * dt)])
    # trace.position[k] e a posicao no inicio do passo k (ver test_batch_reference).
    distance = (trace.position - trace.position[0]) @ compiled.uphill
    ticks = np.arange(every, len(trace.time), every)
    for a, b in itertools.pairwise(ticks):
        if distance[b] >= task.distance:
            frac = (task.distance - distance[a]) / (distance[b] - distance[a])
            return True, float(energy[a] + frac * (energy[b] - energy[a]))
    return False, float(energy[-1])


def test_episode_score_matches_the_cpu_reference():
    """A nota que o ambiente da (motor 'mujoco', float64) e a que sai de rodar o
    mesmo controlador em sim/run.py, sem passar pelo lote. Fecha a cadeia
    referencia -> lote em CPU; test_batch_reference fecha lote em CPU -> GPU."""
    compiled, params = worlds(TEST_SEED, 2)
    env = ClimbEnv(compiled[0], params, TASK, engine="mujoco")
    controllers = [PIDSpeedController(3.5, 0.1, 1.0), SlowRamp(rate=0.3, top=0.9)]
    for w, controller in enumerate(controllers):
        got = env.rollout(controller)
        fresh = sample_worlds(*problem(), 2, TEST_SEED)[w]
        success, energy = reference_episode(fresh, controller, TASK)
        assert success == got.success[w]
        assert got.energy[w] == pytest.approx(energy, rel=1e-6)
        assert success, "o caso de teste tem que chegar para a energia significar algo"


def test_control_period_has_to_be_a_multiple_of_the_step():
    compiled, params = worlds(1, 1)
    bad = ClimbTask(distance=1.0, time_limit=1.0, failure_cost=1.0, control_period=0.0105)
    with pytest.raises(ValueError):
        ClimbEnv(compiled[0], params, bad, engine="mujoco")


def test_nominal_numbers_behind_the_task_description():
    """As contas do cabecalho: corrente de regime por motor e corrente de
    partida, que e o que derruba o barramento."""
    _, library, _ = problem()
    k = derive_motor_constants(library["teste.motor-ficticio"])
    r_int = library["teste.bateria-ficticia"].internal_resistance.si
    limit = library["teste.driver-ficticio"].peak_current.si
    # Partida com comando cheio: os quatro motores no limite do driver (3 A).
    # A queda na bateria, R_int * 4 * I_lim, leva o barramento abaixo de 9,5 V.
    assert 12.6 - r_int * 4 * limit < UNDERVOLTAGE_V
    # Em regime a corrente e menor que o limite: a subida e possivel.
    mass = 8.0 + 4 * 0.05 + 0.18 + 2 * 0.02 + 4 * 0.1
    force = mass * 9.80665 * np.sin(np.radians(15))
    current = force * 0.045 / 4 / k.kt + k.no_load_current
    assert 1.0 < current < limit
