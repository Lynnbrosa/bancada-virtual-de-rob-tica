"""Criterio pendente da Fase 6: o resultado em lote confere com a referencia em
CPU (sim/run.py).

Tolerancias publicadas (diferenca maxima ao longo da serie, dividida pelo pico
da serie de referencia), com o que foi medido neste PC (RTX 5060, mujoco-warp
4.2.0) entre parenteses:

- motor "mujoco" (MuJoCo nativo, float64, mesmo solver): 1e-9. Medido: 0 nas
  grandezas eletricas, 2e-16 na velocidade. E a mesma conta, so vetorizada.
- motor "warp" em GPU, robo rodando sem patinar: 1e-4 nas series (medido ate
  2,3e-5 na corrente, 8e-6 na velocidade) e 2e-4 na distancia percorrida em 7 s
  (medido ate 5e-5). A diferenca vem da fisica em float32 (epsilon 1,2e-7,
  acumulado em 7000 passos) e do solver do Warp, que e o Newton do MuJoCo
  reescrito, com a mesma formulacao de contato. O criterio de parada do solver
  nao e o motivo: os dois usam ate 100 iteracoes.
- motor "warp" com as rodas patinando: as series instantaneas NAO conferem
  ponto a ponto (a corrente chega a diferir do tamanho do proprio pico), porque
  roda patinando com atrito seco e sensivel a arredondamento. O que confere e o
  integral: distancia dentro de 2e-3 (medido 2,7e-4) e carga consumida dentro
  de 2e-2 (medido 5,3e-3). Quem usa o lote nesse regime so pode confiar nos
  integrais, e o melhor candidato volta para a referencia (secao 7).

Alinhamento: a linha k do Trace guarda a posicao lida de `data.xpos` depois de
mj_step, que e a da cinematica do inicio do passo. O lote le a posicao do
estado ja integrado. Por isso a posicao do lote na linha k e comparada com a da
referencia na linha k + 1.
"""

import dataclasses
import os
import time

import mujoco
import numpy as np
import pytest

from bancada.physics import batch
from bancada.robot.compile import compile_robot
from bancada.sim.incline import RAMP_UP_TIME
from bancada.sim.run import run
from bancada.verdict import sampling
from tests import vehicle

DURATION = 7.0
SERIES = ("bus_voltage", "battery_current", "motor_current", "motor_speed", "uphill_velocity")
NATIVE_TOL = 1e-9
GPU_SERIES_TOL = 1e-4
IDENTICAL_GPU_TOL = 5e-5  # medido: 7e-6 na corrente dos motores
GPU_DISTANCE_TOL = 2e-4
GPU_SLIP_DISTANCE_TOL = 2e-3
GPU_SLIP_CHARGE_TOL = 2e-2


def needs_gpu():
    pytest.importorskip("mujoco_warp", exc_type=ImportError)
    if not batch.gpu_available():
        pytest.skip("sem GPU CUDA visível: o critério de GPU não é validado nesta máquina")


def throttle_ref(t, omega):
    return np.full(4, min(t / RAMP_UP_TIME, 1.0))


def throttle_batch(n):
    def controller(t, state):
        return np.full((n, 4), min(t / RAMP_UP_TIME, 1.0))

    return controller


def series_error(ref, trace, world):
    """Maior diferenca de cada serie, relativa ao pico da referencia."""
    errors = {}
    for name in SERIES:
        a, b = getattr(ref, name), getattr(trace, name)[:, world]
        errors[name] = float(np.abs(a - b).max() / np.abs(a).max())
    return errors


def distance_error(ref, trace, world, uphill):
    d_ref = (ref.position[-1] - ref.position[0]) @ uphill
    d = (trace.position[-2, world] - trace.position[0, world]) @ uphill
    return abs(d - d_ref) / abs(d_ref)


def climb_case():
    """Subida de rampa do robo ficticio: 10 graus, atrito 0,6 (o limite de tracao
    e atan(0,6) = 31 graus, entao o robo roda sem patinar)."""
    return compile_robot(vehicle.robot("1 kg"), vehicle.library(), vehicle.ramp(0.6, "10 deg"))


def sampled_worlds(n, seed):
    """Mundos sorteados pelas tolerancias das pecas e do cenario, como no Monte
    Carlo dos vereditos. Devolve os robos compilados (um por mundo)."""
    robot, library, scenario = vehicle.robot("3 kg"), vehicle.library(), vehicle.ramp(0.8, "12 deg")
    params = sampling.parameters(robot, library, scenario)
    factors = sampling.draw(params, n, seed=seed)
    compiled = []
    for row in factors:
        lib_w, scen_w = sampling.apply(
            library, scenario, {p.key: f for p, f in zip(params, row, strict=True)}
        )
        compiled.append(compile_robot(robot, lib_w, scen_w))
    return compiled


@pytest.mark.parametrize("engine", ["mujoco", "warp"])
def test_identical_worlds_give_identical_results(engine):
    """(a) N mundos identicos dao o mesmo resultado entre si.

    No motor "mujoco" a igualdade e bit a bit. Na GPU nao e: o MuJoCo Warp guarda
    os contatos de todos os mundos num vetor so, preenchido em ordem que depende
    da corrida entre threads da GPU, e a ordem das somas em float32 muda de mundo
    para mundo. A diferenca medida entre mundos identicos fica no arredondamento
    (medido ate 7e-6 do pico da serie, em 7 s de subida; tolerancia IDENTICAL_GPU_TOL)."""
    if engine == "warp":
        needs_gpu()
    c = climb_case()
    n = 16
    sim = batch.BatchSim(c, batch.WorldParams.nominal(c, n), engine=engine, substeps=10)
    trace = batch.run_batch(sim, throttle_batch(n), DURATION)
    assert not trace.notes
    spread = {}
    for name in (*SERIES, "position", "consumed_charge", "battery_energy"):
        series = getattr(trace, name)
        spread[name] = float(np.abs(series - series[:, :1]).max() / np.abs(series).max())
    if engine == "mujoco":
        assert max(spread.values()) == 0.0, spread
    else:
        print("espalhamento entre mundos identicos na GPU:", spread)
        assert max(spread.values()) < IDENTICAL_GPU_TOL, spread
    assert trace.uphill_velocity[-1, 0] > 0.3  # e o robo andou


def test_native_batch_is_the_reference_vectorized():
    """(b), primeira camada: com o MuJoCo nativo por baixo, o lote reproduz
    sim/run.py. Isola a parte eletrica vetorizada de qualquer diferenca de solver."""
    c = climb_case()
    ref = run(climb_case(), throttle_ref, DURATION)
    sim = batch.BatchSim(c, batch.WorldParams.nominal(c, 2), engine="mujoco")
    trace = batch.run_batch(sim, throttle_batch(2), DURATION)
    errors = series_error(ref, trace, 0)
    assert max(errors.values()) < NATIVE_TOL, errors
    assert np.abs(trace.position[:-1, 0] - ref.position[1:]).max() < NATIVE_TOL
    assert np.abs(trace.up_alignment[:-1, 0] - ref.up_alignment[1:]).max() < NATIVE_TOL
    assert np.abs(trace.consumed_charge[:, 0] - ref.consumed_charge).max() < NATIVE_TOL
    assert trace.flags["driver_current_limited"][0] == ref.flags["driver_current_limited"]


def test_gpu_batch_matches_the_cpu_reference_on_a_ramp_climb():
    """(b): subida de rampa em GPU contra sim/run.py, dentro da tolerancia publicada."""
    needs_gpu()
    c = climb_case()
    ref = run(climb_case(), throttle_ref, DURATION)
    sim = batch.BatchSim(c, batch.WorldParams.nominal(c, 4), engine="warp", device="cuda:0")
    trace = batch.run_batch(sim, throttle_batch(4), DURATION)
    assert not trace.notes
    errors = series_error(ref, trace, 0)
    errors["distance"] = distance_error(ref, trace, 0, c.uphill)
    print("lote em GPU x referencia, subida de rampa:", errors)
    assert max(errors[name] for name in SERIES) < GPU_SERIES_TOL, errors
    assert errors["distance"] < GPU_DISTANCE_TOL, errors
    charge = abs(trace.consumed_charge[-1, 0] - ref.consumed_charge[-1]) / ref.consumed_charge[-1]
    assert charge < GPU_SERIES_TOL
    # O robo subiu de verdade: o teste nao esta comparando dois robos parados.
    assert ref.uphill_velocity[-1] > 0.3


@pytest.mark.parametrize("engine", ["mujoco", "warp"])
def test_descent_with_the_load_driving_the_motors_matches_the_reference(engine):
    """A perda da caixa com a carga empurrando (power/bus.py) mexe no amortecimento e no
    atrito seco das juntas a cada passo: o lote tem que levar os dois para a fisica.
    Com o comando contra o giro no fim, passa pelas duas formas."""
    if engine == "warp":
        needs_gpu()
    scenario = vehicle.ramp(1.5, "-15 deg")

    def duty(t):
        return 0.5 if t < 1.5 else -0.05

    c = compile_robot(vehicle.robot("12 kg"), vehicle.library(), scenario)
    ref = run(c, lambda t, w: np.full(4, duty(t)), 3.0)
    sim = batch.BatchSim(c, batch.WorldParams.nominal(c, 2), engine=engine)
    trace = batch.run_batch(sim, lambda t, s: np.full((2, 4), duty(t)), 3.0)
    assert not trace.notes
    assert (ref.motor_current * ref.motor_speed < 0).mean() > 0.5
    errors = series_error(ref, trace, 0)
    errors["distance"] = distance_error(ref, trace, 0, c.uphill)
    print("descida, lote x referencia:", errors)
    if engine == "mujoco":
        assert max(errors[name] for name in SERIES) < NATIVE_TOL, errors
    else:
        assert max(errors[name] for name in SERIES) < 1e-3, errors
        assert errors["distance"] < GPU_DISTANCE_TOL, errors


@pytest.mark.parametrize("engine", ["mujoco", "warp"])
def test_per_world_parameters_match_one_reference_run_per_world(engine):
    """Parametros por mundo: cada mundo do lote confere com a referencia rodada
    com as mesmas pecas e o mesmo cenario sorteados."""
    if engine == "warp":
        needs_gpu()
    compiled = sampled_worlds(4, seed=11)
    worlds = batch.WorldParams.from_compiled(compiled)
    # Os mundos sao diferentes de verdade (atrito, massa, motor, bateria).
    assert np.ptp(worlds.kt[:, 0]) > 0.005
    assert np.ptp(worlds.battery_resistance) > 0.005
    assert np.ptp(worlds.model_fields["body_mass"][:, 1]) > 0.01
    sim = batch.BatchSim(compiled[0], worlds, engine=engine)
    trace = batch.run_batch(sim, throttle_batch(4), DURATION)
    assert np.ptp(trace.uphill_velocity[-1]) > 0.01
    tol = NATIVE_TOL if engine == "mujoco" else GPU_SERIES_TOL
    for w, c in enumerate(sampled_worlds(4, seed=11)):
        ref = run(c, throttle_ref, DURATION)
        errors = series_error(ref, trace, w)
        assert max(errors.values()) < tol, (w, errors)
        assert distance_error(ref, trace, w, c.uphill) < max(tol, GPU_DISTANCE_TOL)


@pytest.mark.parametrize("engine", ["mujoco", "warp"])
def test_mass_scale_and_friction_per_world(engine):
    """Massa da raiz e atrito trocados direto nos vetores do lote, contra a
    referencia rodada com o MjModel alterado do mesmo jeito. O mundo 1 tem atrito
    0,15 numa rampa de 12 graus (tan = 0,21): escorrega para tras com as rodas
    patinando, e so os integrais conferem na GPU."""
    if engine == "warp":
        needs_gpu()
    robot, library, scenario = vehicle.robot("3 kg"), vehicle.library(), vehicle.ramp(0.8, "12 deg")
    c = compile_robot(robot, library, scenario)
    worlds = (
        batch.WorldParams.nominal(c, 3)
        .with_root_mass_scale(c, np.array([1.0, 2.0, 0.5]))
        .with_friction(np.array([0.8, 0.15, 0.4]))
    )
    sim = batch.BatchSim(c, worlds, engine=engine)
    trace = batch.run_batch(sim, throttle_batch(3), DURATION)
    final = trace.position[-1] @ c.uphill
    assert final[1] < -5.0 < 1.0 < final[0] < final[2]  # pesado e liso desce; leve sobe mais
    for w in range(3):
        fresh = compile_robot(robot, library, scenario)
        ref = run(
            dataclasses.replace(fresh, model=worlds.reference_model(fresh, w)),
            throttle_ref,
            DURATION,
        )
        slipping = w == 1
        if engine == "mujoco":
            assert max(series_error(ref, trace, w).values()) < NATIVE_TOL
        elif not slipping:
            assert max(series_error(ref, trace, w).values()) < GPU_SERIES_TOL
            assert distance_error(ref, trace, w, c.uphill) < GPU_DISTANCE_TOL
        else:
            assert distance_error(ref, trace, w, c.uphill) < GPU_SLIP_DISTANCE_TOL
            charge = abs(trace.consumed_charge[-1, w] - ref.consumed_charge[-1])
            assert charge / ref.consumed_charge[-1] < GPU_SLIP_CHARGE_TOL


def test_worlds_with_another_structure_are_refused():
    a = climb_case()
    b = compile_robot(
        vehicle.robot("1 kg", "80 mm"), vehicle.library(), vehicle.ramp(0.6, "10 deg")
    )
    with pytest.raises(batch.BatchError, match="difere entre os mundos"):
        batch.WorldParams.from_compiled([a, b])


def test_reset_brings_the_batch_back_to_the_start():
    c = climb_case()
    sim = batch.BatchSim(c, batch.WorldParams.nominal(c, 2), engine="mujoco", substeps=50)
    first = batch.run_batch(sim, throttle_batch(2), 1.0)
    second = batch.run_batch(sim, throttle_batch(2), 1.0)
    assert np.array_equal(first.position, second.position)
    assert np.array_equal(first.consumed_charge, second.consumed_charge)


def throughput(sim, calls):
    """Passos de fisica por segundo, somados nos mundos, com o acoplamento
    eletrico ligado e sem contar a compilacao dos kernels (feita no construtor)."""
    duty = np.full((sim.n_worlds, sim.n_motors), 0.8)
    sim.reset()
    sim.step(duty)
    sim.read()
    start = time.perf_counter()
    for _ in range(calls):
        sim.step(duty)
    sim.read()  # obriga a GPU a terminar antes de parar o relogio
    return calls * sim.substeps * sim.n_worlds / (time.perf_counter() - start)


def test_throughput_is_measured_and_reported():
    """(c) Vazao em passos x mundos por segundo. Rode com `-s` para ver a tabela.
    O unico numero afirmado e que o lote em GPU com muitos mundos passa a
    referencia em serie; os valores medidos vao para o relatorio."""
    c = climb_case()
    start = time.perf_counter()
    run(climb_case(), throttle_ref, 1.0)
    serial = 1000 / (time.perf_counter() - start)
    rows = [("sim/run.py, 1 mundo, em serie", serial)]
    threads = os.cpu_count() or 1
    for n in (1, 64):
        sim = batch.BatchSim(c, batch.WorldParams.nominal(c, n), engine="mujoco", substeps=20)
        rows.append(
            (f"lote 'mujoco' em CPU, {n} mundos, {min(threads, n)} threads", throughput(sim, 10))
        )
    gpu = None
    if batch.wp is not None and batch.gpu_available():
        for n in (64, 1024, 4096):
            sim = batch.BatchSim(
                c, batch.WorldParams.nominal(c, n), engine="warp", device="cuda:0", substeps=20
            )
            gpu = throughput(sim, 25)
            rows.append((f"lote 'warp' em GPU, {n} mundos", gpu))
            assert sim.overflow() is None
    print("\nvazao (passos de fisica x mundos por segundo, acoplamento ligado):")
    for label, value in rows:
        print(f"  {label:48s} {value:12.0f}")
    assert all(value > 0 for _, value in rows)
    if gpu is None:
        pytest.skip("vazão em GPU não medida: sem MuJoCo Warp ou sem GPU CUDA")
    assert gpu > 10 * serial


def test_root_up_axis_against_known_rotations_and_mujoco():
    # Giro de 90 graus em x leva z para -y; em y leva z para +x; em z nao mexe em z.
    c = np.sqrt(0.5)
    quats = np.array([[1.0, 0, 0, 0], [c, c, 0, 0], [c, 0, c, 0], [c, 0, 0, c]])
    expected = np.array([[0.0, 0, 1], [0, -1, 0], [1, 0, 0], [0, 0, 1]])
    np.testing.assert_allclose(batch._root_up_axis(quats), expected, atol=1e-12)
    rng = np.random.default_rng(0)
    quats = rng.standard_normal((50, 4))
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    matrix = np.zeros(9)
    for quat, up in zip(quats, batch._root_up_axis(quats), strict=True):
        mujoco.mju_quat2Mat(matrix, quat)
        np.testing.assert_allclose(up, matrix.reshape(3, 3)[:, 2], atol=1e-12)
