"""Criterio da Fase 7: uma politica treinada supera o controlador classico de
base numa tarefa definida. A tarefa esta em tests/test_rl_env.py.

Quem e comparado, nos mesmos M mundos sorteados com a semente de teste:

- a politica treinada (pesos em tests/fixtures/rl/climb_policy.npz);
- o PID de velocidade constante, com referencia e ganhos escolhidos pela
  varredura de `tune_pid` (os valores escolhidos ficam gravados no mesmo
  arquivo, para o teste de avaliacao nao refazer a varredura);
- um limitador de tensao de barramento ajustado do mesmo jeito, que nao faz
  parte do criterio: e uma segunda referencia classica, que ve a mesma tensao
  que a politica ve.

O teste de avaliacao so afirma a superioridade se o intervalo de 95% da
politica ficar inteiro abaixo do intervalo do PID, a diferenca pareada for
negativa com 95% de confianca e a politica chegar pelo menos tantas vezes
quanto o PID (`Comparison.superior`).

O treino completo (`test_training_pipeline`) so roda com BANCADA_RL_TRAIN=1:
leva minutos e precisa da GPU. Com BANCADA_RL_WRITE=1 ele regrava o arquivo de
pesos.
"""

import os
import time
from pathlib import Path

import numpy as np
import pytest

from bancada.learn import rl
from bancada.physics import batch
from tests.test_rl_env import (
    TASK,
    TEST_SEED,
    TRAIN_SEED,
    VALIDATION_SEED,
    policy_spec,
    worlds,
)

WEIGHTS = Path(__file__).parent / "fixtures" / "rl" / "climb_policy.npz"

# Treino.
TRAIN_WORLDS = 160
VALIDATION_WORLDS = 96
POPULATION = 64
ELITES = 8
GENERATIONS = 30
SIGMA0 = 1.0
CEM_SEED = 1

# Avaliacao.
TEST_EPISODES_GPU = 256
TEST_EPISODES_CPU = 32
RECHECK_EPISODES = 6
# Diferenca relativa de energia aceita entre a GPU (float32) e o motor de CPU
# (float64) no mesmo episodio. Medido: 3,8e-5 no pior dos 6 episodios.
RECHECK_TOL = 5e-3

# Varredura do PID, em duas etapas. Grade grossa: cobre de uma referencia lenta
# demais (2 rad/s, 0,09 m/s) ate uma inalcancavel (8 rad/s; o motor em vazio da
# 10,5), e ganhos em duas decadas.
PID_SETPOINTS = [2.0, 3.0, 4.0, 5.0, 6.0, 8.0]
PID_KPS = [0.02, 0.05, 0.1, 0.2, 0.5]
PID_KIS = [0.1, 0.2, 0.5, 1.0, 2.0, 4.0]
# Grade fina em torno do melhor da grossa: passos de 0,25 rad/s na referencia e
# fatores de raiz de 2 nos ganhos.
FINE_SETPOINT_OFFSETS = [-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75]
FINE_KP_FACTORS = [0.5, 1.0, 2.0]
FINE_KI_FACTORS = [0.5, 0.71, 1.0, 1.41, 2.0]

# Varredura do limitador de tensao: alvo de 0,1 a 1,5 V acima do desligamento.
LIMITER_TARGETS = [9.6, 9.7, 9.8, 9.9, 10.0, 10.2, 10.5, 11.0]
LIMITER_GAINS = [0.01, 0.02, 0.05, 0.1, 0.2]


def tune_pid(compiled, params, engine="warp"):
    """Varredura documentada do PID de velocidade constante: grade grossa, depois
    grade fina em torno do melhor. O criterio e o custo medio da tarefa nos mundos
    de ajuste. Devolve (linha escolhida, varredura grossa, varredura fina)."""
    coarse = rl.sweep(
        rl.pid_from_row,
        rl.pid_grid(PID_SETPOINTS, PID_KPS, PID_KIS),
        compiled,
        params,
        TASK,
        engine=engine,
    )
    setpoint, kp, ki = coarse.best
    fine = rl.sweep(
        rl.pid_from_row,
        rl.pid_grid(
            [setpoint + d for d in FINE_SETPOINT_OFFSETS],
            [kp * f for f in FINE_KP_FACTORS],
            [ki * f for f in FINE_KI_FACTORS],
        ),
        compiled,
        params,
        TASK,
        engine=engine,
    )
    best = fine if fine.cost.min() <= coarse.cost.min() else coarse
    return best.best, coarse, fine


def tune_limiter(compiled, params, engine="warp"):
    grid = np.array([(t, g) for t in LIMITER_TARGETS for g in LIMITER_GAINS])
    return rl.sweep(rl.voltage_limit_from_row, grid, compiled, params, TASK, engine=engine)


def training_pipeline(report=print):
    """O treino inteiro: ajusta as linhas de base, treina a politica por CEM,
    escolhe a geracao na validacao. Devolve tudo que vai para o arquivo de pesos."""
    spec = policy_spec()
    train_compiled, train_params = worlds(TRAIN_SEED, TRAIN_WORLDS)
    _, validation_params = worlds(VALIDATION_SEED, VALIDATION_WORLDS)
    nominal = train_compiled[0]

    # As linhas de base sao ajustadas nos mundos de treino e de validacao juntos
    # (mais mundos do que a politica ve no treino: a favor do classico).
    tuning = batch.WorldParams.from_compiled(
        [*train_compiled, *worlds(VALIDATION_SEED, VALIDATION_WORLDS)[0]]
    )
    start = time.perf_counter()
    pid_row, coarse, fine = tune_pid(nominal, tuning)
    limiter = tune_limiter(nominal, tuning)
    report(
        f"PID: grossa {len(coarse.grid)} combinações, melhor {coarse.best} custo "
        f"{coarse.cost.min():.2f}; fina {len(fine.grid)}, melhor {fine.best} custo "
        f"{fine.cost.min():.2f}; escolhido {pid_row} ({time.perf_counter() - start:.0f} s)"
    )
    report(f"limitador: melhor {limiter.best} custo {limiter.cost.min():.2f}")

    start = time.perf_counter()
    result = rl.train_policy(
        spec,
        nominal,
        train_params,
        TASK,
        population=POPULATION,
        elites=ELITES,
        generations=GENERATIONS,
        sigma0=SIGMA0,
        seed=CEM_SEED,
        report=lambda g, e: report(
            f"geração {g:3d}: média {e['mean_cost']:8.2f}  elite {e['elite_cost']:8.2f}  "
            f"melhor {e['best_cost']:8.2f}  sigma {e['sigma']:.3f}"
        ),
    )
    train_seconds = time.perf_counter() - start
    chosen, validation_cost = rl.select_checkpoint(
        spec, result.means, nominal, validation_params, TASK
    )
    report(
        f"treino: {train_seconds:.0f} s; geração escolhida na validação: {chosen} "
        f"(custo {validation_cost[chosen]:.2f}; última: {validation_cost[-1]:.2f})"
    )
    return {
        "spec": spec,
        "params": result.means[chosen],
        "history": result.history,
        "pid": pid_row,
        "pid_tuning_cost": float(min(coarse.cost.min(), fine.cost.min())),
        "limiter": limiter.best,
        "limiter_tuning_cost": float(limiter.cost.min()),
        "generation": chosen,
        "validation_cost": float(validation_cost[chosen]),
        "train_seconds": train_seconds,
    }


def save(path, out):
    rl.save_policy(
        path,
        out["spec"],
        out["params"],
        pid_setpoint=float(out["pid"][0]),
        pid_kp=float(out["pid"][1]),
        pid_ki=float(out["pid"][2]),
        limiter_target=float(out["limiter"][0]),
        limiter_gain=float(out["limiter"][1]),
        generation=int(out["generation"]),
        generations=GENERATIONS,
        population=POPULATION,
        train_worlds=TRAIN_WORLDS,
        train_seed=TRAIN_SEED,
        validation_seed=VALIDATION_SEED,
        cem_seed=CEM_SEED,
    )


def controllers_from_file(path=WEIGHTS):
    spec, params, meta = rl.load_policy(path)
    return {
        "politica": rl.MLPPolicy(spec, params),
        "pid": rl.PIDSpeedController(meta["pid_setpoint"], meta["pid_kp"], meta["pid_ki"]),
        "limitador": rl.VoltageLimitController(meta["limiter_target"], meta["limiter_gain"]),
    }


def evaluate(episodes, engine, path=WEIGHTS, seed=TEST_SEED):
    """Os tres controladores nos mesmos `episodes` mundos da semente dada."""
    compiled, params = worlds(seed, episodes)
    results = rl.evaluate_controllers(
        controllers_from_file(path), compiled[0], params, TASK, engine=engine
    )
    comparison = rl.compare(
        results["politica"].cost,
        results["pid"].cost,
        results["politica"].success,
        results["pid"].success,
    )
    return results, comparison


def describe(results, comparison):
    lines = [f"episódios: {comparison.episodes}"]
    for name, r in results.items():
        interval = rl.mean_interval(r.cost)
        lines.append(
            f"  {name:10s} custo {interval.mean:7.2f} J  IC95 [{interval.low:7.2f}, "
            f"{interval.high:7.2f}]  chegou {r.success.mean():6.1%}  tempo médio "
            f"{np.nanmean(r.arrival_time):.2f} s  subtensão {r.undervoltage.mean():5.1%}"
        )
    d = comparison.difference
    lines.append(
        f"  política - PID (pareada): {d.mean:+.2f} J  IC95 [{d.low:+.2f}, {d.high:+.2f}]  "
        f"({d.mean / comparison.baseline.mean:+.1%} do custo do PID)"
    )
    limiter = rl.mean_interval(results["politica"].cost - results["limitador"].cost)
    lines.append(
        f"  política - limitador (pareada): {limiter.mean:+.2f} J  "
        f"IC95 [{limiter.low:+.2f}, {limiter.high:+.2f}]"
    )
    lines.append(
        f"  intervalos separados: {comparison.intervals_separate}; pareada abaixo de zero: "
        f"{comparison.paired_superior}; supera: {comparison.superior}"
    )
    return "\n".join(lines)


def gpu():
    return batch.wp is not None and batch.gpu_available()


@pytest.mark.skipif(
    os.environ.get("BANCADA_RL_TRAIN") != "1",
    reason="treino completo: lento, roda com BANCADA_RL_TRAIN=1 e GPU",
)
def test_training_pipeline(tmp_path):
    if not gpu():
        pytest.skip("o treino usa o lote em GPU")
    out = training_pipeline()
    history = out["history"]
    # A busca aprendeu: o custo da media caiu do inicio para o fim.
    assert history[-1]["elite_cost"] < history[0]["elite_cost"]
    path = WEIGHTS if os.environ.get("BANCADA_RL_WRITE") == "1" else tmp_path / "policy.npz"
    save(path, out)
    results, comparison = evaluate(TEST_EPISODES_GPU, "warp", path)
    print(describe(results, comparison))
    assert path.stat().st_size < 20_000


def test_weights_file_is_small_and_explains_itself():
    spec, params, meta = rl.load_policy(WEIGHTS)
    assert WEIGHTS.stat().st_size < 20_000  # alguns KB
    assert spec == policy_spec()
    assert params.shape == (spec.n_params,)
    assert meta["train_seed"] == TRAIN_SEED and meta["validation_seed"] == VALIDATION_SEED
    assert TEST_SEED not in (meta["train_seed"], meta["validation_seed"])
    # O PID gravado saiu da varredura: esta dentro da faixa varrida.
    assert PID_SETPOINTS[0] <= meta["pid_setpoint"] <= PID_SETPOINTS[-1]
    assert meta["pid_kp"] > 0 and meta["pid_ki"] > 0


def test_trained_policy_against_the_tuned_pid():
    """O criterio da Fase 7, em 256 episodios de sementes nao vistas, no lote em
    GPU. Sem GPU a avaliacao roda no motor de CPU com 32 episodios, que nao bastam
    para separar os intervalos (medido: pareada -33,9 J, IC95 [-68,4, +0,7]): nesse
    caso o teste mostra os numeros e fica como nao validado, em vez de afirmar."""
    if gpu():
        results, comparison = evaluate(TEST_EPISODES_GPU, "warp")
    else:
        results, comparison = evaluate(TEST_EPISODES_CPU, "mujoco")
    text = describe(results, comparison)
    print("\n" + text)
    if not gpu() and not comparison.superior:
        pytest.skip("sem GPU: 32 episódios não separam os intervalos; critério não validado")
    assert comparison.policy_success >= comparison.baseline_success
    assert comparison.paired_superior
    assert comparison.intervals_separate
    assert comparison.superior


def test_gpu_scores_agree_with_the_float64_engine():
    """Os numeros da avaliacao em GPU sao reconferidos no motor de CPU (float64,
    o mesmo MuJoCo da referencia; tests/test_rl_env.py mostra que ele reproduz
    sim/run.py): os primeiros episodios do conjunto de teste, um a um."""
    if not gpu():
        pytest.skip("sem GPU: a avaliação já roda no motor de CPU")
    compiled, params = worlds(TEST_SEED, RECHECK_EPISODES)
    scores = {}
    for engine in ("warp", "mujoco"):
        scores[engine] = rl.evaluate_controllers(
            controllers_from_file(), compiled[0], params, TASK, engine=engine
        )
    for name in ("politica", "pid"):
        fast, exact = scores["warp"][name], scores["mujoco"][name]
        assert np.array_equal(fast.success, exact.success), name
        both = fast.success
        error = np.abs(fast.energy[both] - exact.energy[both]) / exact.energy[both]
        print(f"{name}: maior diferença de energia GPU x CPU: {error.max():.2e}")
        assert error.max() < RECHECK_TOL, name
