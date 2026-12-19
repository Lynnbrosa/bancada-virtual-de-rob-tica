"""Pecas do aprendizado por reforco, uma a uma, contra casos de resposta conhecida."""

import math

import numpy as np
import pytest

from bancada.learn import rl
from bancada.learn.env import Observation

SPEC = rl.PolicySpec(
    hidden=5, speed_scale=10.0, voltage_reference=9.5, voltage_scale=1.0, max_delta=0.05
)


def obs(n, speed=3.0, voltage=11.0, time=0.02):
    return Observation(time=time, wheel_speed=np.full(n, speed), bus_voltage=np.full(n, voltage))


def test_cem_finds_the_minimum_of_a_quadratic():
    """f(x) = |x - alvo|^2 tem minimo conhecido. Com o piso de ruido padrao
    (0,02) a media chega ao alvo com erro da ordem do piso. Sem piso, o CEM
    puro pode colapsar a variancia antes de chegar (visto neste mesmo caso: uma
    coordenada parou em 2,67 em vez de 3,0), e e por isso que o piso existe."""
    target = np.array([1.5, -2.0, 0.5, 3.0])
    result = rl.cem(
        lambda x, g: np.sum((x - target) ** 2, axis=1),
        4,
        population=64,
        elites=8,
        generations=80,
        sigma0=2.0,
        seed=3,
    )
    np.testing.assert_allclose(result.mean, target, atol=0.03)
    costs = [h["elite_cost"] for h in result.history]
    assert costs[-1] < 1e-3 * costs[0]
    assert len(result.means) == 80


def test_cem_is_reproducible_and_checks_arguments():
    def run(seed):
        return rl.cem(
            lambda x, g: np.sum(x**2, axis=1),
            3,
            population=16,
            elites=4,
            generations=5,
            sigma0=1.0,
            seed=seed,
        ).mean

    assert np.array_equal(run(1), run(1))
    assert not np.array_equal(run(1), run(2))
    with pytest.raises(ValueError):
        rl.cem(lambda x, g: x[:, 0], 1, population=4, elites=4, generations=1, sigma0=1.0, seed=0)


def test_cem_keeps_the_mean_as_first_candidate():
    seen = []

    def evaluate(x, generation):
        seen.append(x[0].copy())
        return np.sum(x**2, axis=1)

    start = np.array([0.3, -0.7])
    result = rl.cem(
        evaluate, 2, population=8, elites=2, generations=3, sigma0=0.5, seed=0, mean0=start
    )
    assert np.array_equal(seen[0], start)
    assert np.array_equal(seen[1], result.means[0])


def test_policy_parameter_count_and_formula():
    assert SPEC.n_params == 5 * 3 + 5 + 5 + 1
    rng = np.random.default_rng(0)
    params = rng.standard_normal(SPEC.n_params)
    policy = rl.MLPPolicy(SPEC, params)
    policy.reset(2)
    duty = policy.act(obs(2))
    # A mesma conta, escrita a mao.
    w1 = params[:15].reshape(5, 3)
    b1, w2, b2 = params[15:20], params[20:25], params[25]
    x = np.array([3.0 / 10.0, (11.0 - 9.5) / 1.0, 0.0])
    expected = np.clip(0.05 * math.tanh(w2 @ np.tanh(w1 @ x + b1) + b2), 0.0, 1.0)
    np.testing.assert_allclose(duty, [expected, expected], rtol=1e-12)


def test_policy_output_is_rate_limited_and_bounded():
    """Pesos que saturam a saida em +1: o duty sobe max_delta por decisao e para em 1."""
    params = np.zeros(SPEC.n_params)
    params[-1] = 50.0
    policy = rl.MLPPolicy(SPEC, params)
    policy.reset(1)
    trace = [policy.act(obs(1))[0] for _ in range(30)]
    np.testing.assert_allclose(trace[:5], [0.05, 0.10, 0.15, 0.20, 0.25])
    assert trace[-1] == 1.0
    params[-1] = -50.0
    policy = rl.MLPPolicy(SPEC, params)
    policy.reset(1)
    assert policy.act(obs(1))[0] == 0.0


def test_per_world_parameters_equal_one_policy_per_world():
    rng = np.random.default_rng(1)
    many = rng.standard_normal((4, SPEC.n_params))
    batch = rl.MLPPolicy(SPEC, many)
    batch.reset(4)
    singles = [rl.MLPPolicy(SPEC, p) for p in many]
    for p in singles:
        p.reset(1)
    for step in range(10):
        o = obs(4, speed=1.0 + step, voltage=12.0 - 0.2 * step)
        got = batch.act(o).copy()
        want = [p.act(obs(1, speed=1.0 + step, voltage=12.0 - 0.2 * step))[0] for p in singles]
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-15)
    with pytest.raises(ValueError):
        rl.MLPPolicy(SPEC, many).reset(3)
    with pytest.raises(ValueError):
        rl.MLPPolicy(SPEC, np.zeros(7))


def test_policy_file_round_trip(tmp_path):
    params = np.random.default_rng(2).standard_normal(SPEC.n_params)
    path = tmp_path / "p.npz"
    rl.save_policy(path, SPEC, params, pid_kp=0.1, generation=12)
    spec, loaded, meta = rl.load_policy(path)
    assert spec == SPEC
    assert np.array_equal(loaded, params)
    assert meta == {"pid_kp": 0.1, "generation": 12}
    assert path.stat().st_size < 10_000


def test_mean_interval_matches_the_formula():
    values = np.arange(1.0, 101.0)  # media 50,5; desvio amostral 29,011
    interval = rl.mean_interval(values)
    half = 1.959964 * values.std(ddof=1) / 10.0
    assert interval.mean == pytest.approx(50.5)
    assert interval.low == pytest.approx(50.5 - half)
    assert interval.high == pytest.approx(50.5 + half)
    assert interval.half_width == pytest.approx(half)
    with pytest.raises(ValueError):
        rl.mean_interval(np.ones(10))


def test_interval_covers_the_true_mean_about_95_percent_of_the_time():
    rng = np.random.default_rng(5)
    hits = 0
    for _ in range(2000):
        interval = rl.mean_interval(rng.normal(10.0, 3.0, 100))
        hits += interval.low <= 10.0 <= interval.high
    assert 0.93 < hits / 2000 < 0.97


def test_comparison_verdicts():
    rng = np.random.default_rng(7)
    world = rng.normal(300.0, 30.0, 200)  # a dificuldade do mundo, comum aos dois
    ok = np.ones(200, dtype=bool)
    # Ganho grande: tudo separa.
    clear = rl.compare(world - 40 + rng.normal(0, 2, 200), world, ok, ok)
    assert clear.superior and clear.intervals_separate and clear.paired_superior
    # Ganho pequeno frente a variacao entre mundos: a pareada detecta, mas os
    # intervalos das medias se sobrepoem, e a superioridade NAO e afirmada.
    small = rl.compare(world - 3 + rng.normal(0, 2, 200), world, ok, ok)
    assert small.paired_superior and not small.intervals_separate and not small.superior
    # Sem ganho.
    none = rl.compare(world + rng.normal(0, 2, 200), world, ok, ok)
    assert not none.superior
    # Custo melhor, mas chegando menos vezes: nao conta como superar.
    fewer = ok.copy()
    fewer[:5] = False
    assert not rl.compare(world - 40, world, fewer, ok).superior
    with pytest.raises(ValueError):
        rl.compare(world[:50], world, ok[:50], ok)


def test_pid_speed_controller_is_a_pi_on_the_mean_wheel_speed():
    controller = rl.PIDSpeedController(4.0, 0.1, 1.0)
    controller.reset(2)
    first = controller.act(obs(2, speed=0.0, time=0.02))
    # Primeiro passo: so o proporcional (o integrador entra no passo seguinte).
    np.testing.assert_allclose(first, [0.4, 0.4])
    second = controller.act(obs(2, speed=0.0, time=0.04))
    np.testing.assert_allclose(second, [0.4 + 1.0 * 4.0 * 0.02] * 2)
    # Acima da referencia a saida cai e nao passa de zero.
    for k in range(200):
        out = controller.act(obs(2, speed=9.0, time=0.06 + 0.02 * k))
    assert np.all(out == 0.0)


def test_pid_rows_and_grid():
    grid = rl.pid_grid([3.0, 4.0], [0.1], [0.5, 1.0])
    assert grid.shape == (4, 3)
    controller = rl.pid_from_row(np.repeat(grid, 2, axis=0))
    controller.reset(8)
    out = controller.act(obs(8, speed=0.0))
    np.testing.assert_allclose(out, [0.3, 0.3, 0.3, 0.3, 0.4, 0.4, 0.4, 0.4])


def test_voltage_limiter_integrates_the_bus_margin():
    controller = rl.VoltageLimitController(10.0, 0.1)
    controller.reset(1)
    assert controller.act(obs(1, voltage=12.0))[0] == pytest.approx(0.2)
    assert controller.act(obs(1, voltage=12.0))[0] == pytest.approx(0.4)
    assert controller.act(obs(1, voltage=9.0))[0] == pytest.approx(0.3)
    for _ in range(20):
        out = controller.act(obs(1, voltage=12.0))
    assert out[0] == 1.0
