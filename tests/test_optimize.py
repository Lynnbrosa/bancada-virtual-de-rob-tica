"""Fase 6: design generativo. O otimizador contra um problema de otimo conhecido.

O problema: escolher o motor e o raio da roda para subir uma rampa com carga o
mais rapido possivel. Tem solucao analitica (abaixo) e e pequeno o bastante para
uma varredura exaustiva, que serve de referencia independente.
"""

from __future__ import annotations

import math

import pytest

from bancada.optimize import Problem, ProblemError, assess_candidate, evolve, grid, rank_key
from bancada.robot.schema import Robot
from bancada.verdict.crosscheck import simulate_nominal
from bancada.verdict.schema import Mission
from tests import catalog, vehicle

MOTORS = ("teste.motor-ficticio", "teste.motor-rapido", "teste.motor-forte")
SLOPE_DEG = 25.0
GRAVITY = 9.80665

BASE = {
    "name": "busca",
    "chassis_length": "400 mm",
    "chassis_width": "160 mm",
    "chassis_height": "40 mm",
    "chassis_mass": "1 kg",
    "wheel_radius": "45 mm",
    "wheel_width": "20 mm",
    "wheel_mass": "50 g",
    "wheelbase": "300 mm",
    "track": "240 mm",
    "motor": "teste.motor-ficticio",
    "driver": "teste.driver-forte",
    "battery": "teste.bateria-ficticia",
}


@pytest.fixture(scope="module")
def library():
    return catalog.library()


def mission(**fields) -> Mission:
    return Mission.model_validate(
        {
            "name": "rampa com carga",
            "slope": f"{SLOPE_DEG} deg",
            "payload": {"mass": "20 kg", "position": ["0 mm", "0 mm", "60 mm"]},
            **fields,
        }
    )


def speed_problem(library, **overrides) -> Problem:
    fields = {
        "base": BASE,
        "library": library,
        "scenario": vehicle.ramp(1.0),
        "mission": mission(),
        "objective": "maior_velocidade",
        "choices": {"motor": MOTORS},
        "ranges": {"wheel_radius": (0.025, 0.12)},
    }
    return Problem(**{**fields, **overrides})


@pytest.fixture(scope="module")
def reference(library):
    """Varredura exaustiva: 3 motores x 96 raios (passo de 1 mm)."""
    return grid(speed_problem(library), steps=96)


def test_optimizer_reaches_the_known_optimum(library, reference):
    found = evolve(speed_problem(library), seed=1)
    best, exact = found.best, reference.best
    assert best.feasible and exact.feasible
    # Mesmo motor e mesma velocidade da varredura exaustiva. O evolutivo nao esta
    # preso a grade de 1 mm, entao pode ser um pouco melhor, nunca pior.
    assert best.genes["motor"] == exact.genes["motor"] == "teste.motor-forte"
    assert best.genes["wheel_radius"] == pytest.approx(exact.genes["wheel_radius"], abs=1.5e-3)
    assert best.objective >= exact.objective
    assert best.objective == pytest.approx(exact.objective, rel=1e-3)
    assert found.evaluations < 3 * reference.evaluations

    # Caso analitico. Motor DC a tensao constante: w = w0 (1 - T / Ts), e cada um
    # dos n motores leva T = F r / n, com F = m g sen(theta). Entao
    #     v(r) = w0 r (1 - F r / (n Ts)),
    # que e maxima em r* = n Ts / (2 F), onde vale v* = w0 n Ts / (4 F): ganha o
    # motor de maior w0 Ts. O modelo completo tem ainda a queda de tensao da
    # bateria e do driver e o atrito do motor, que deslocam o otimo um pouco para
    # baixo; por isso a comparacao com a formula e folgada e a com a varredura, justa.
    motor = library["teste.motor-forte"]
    force = best.mass_with_payload(20.0) * GRAVITY * math.sin(math.radians(SLOPE_DEG))
    r_star = 4 * motor.stall_torque.si / (2 * force)
    assert 0.025 < r_star < 0.12  # o otimo esta dentro da faixa, nao na borda
    assert best.genes["wheel_radius"] == pytest.approx(r_star, rel=0.15)
    assert best.genes["wheel_radius"] < r_star
    products = {m: library[m].no_load_speed.si * library[m].stall_torque.si for m in MOTORS}
    assert max(products, key=products.get) == "teste.motor-forte"


def test_same_seed_same_result_and_another_seed_same_optimum(library, reference):
    problem = speed_problem(library)
    first = evolve(problem, seed=7, generations=15)
    again = evolve(problem, seed=7, generations=15)
    assert first.best.genes == again.best.genes and first.history == again.history
    assert first.evaluations == again.evaluations
    other = evolve(problem, seed=8, generations=15)
    assert other.best.genes["motor"] == reference.best.genes["motor"]
    assert other.best.objective == pytest.approx(reference.best.objective, rel=1e-3)
    # Com elitismo o melhor nunca piora de uma geracao para a outra.
    values = [v for v in first.history if not math.isnan(v)]
    assert values == sorted(values)


def test_a_requirement_changes_the_answer(library):
    """Menor custo. O motor mais barato (40) nao aguenta a rampa com a carga, entao
    nunca ganha; entre os que sobem, a velocidade minima pedida decide."""

    def cheapest(min_speed: str):
        problem = speed_problem(
            library, objective="menor_custo", mission=mission(min_speed=min_speed)
        )
        return evolve(problem, seed=2, generations=12).best

    slow = cheapest("0.05 m/s")
    fast = cheapest("0.15 m/s")
    assert slow.feasible and fast.feasible
    assert slow.genes["motor"] == "teste.motor-ficticio"  # 50 por motor, chega a 0,088 m/s
    assert fast.genes["motor"] == "teste.motor-forte"  # o unico que passa de 0,15 m/s
    assert fast.cost["BRL"] - slow.cost["BRL"] == pytest.approx(4 * (90.0 - 50.0))
    assert fast.margins["locomocao.velocidade"] >= 0
    rejected = assess_candidate(
        speed_problem(library, objective="menor_custo"),
        {"motor": "teste.motor-rapido", "wheel_radius": 0.025},
    )
    assert rejected.cost["BRL"] < slow.cost["BRL"] and not rejected.feasible


def test_when_nothing_passes_the_best_is_the_least_bad_and_says_so(library):
    problem = speed_problem(library, mission=mission(min_speed="5 m/s"))
    result = evolve(problem, seed=3, generations=8)
    assert not result.best.feasible and result.best.valid
    assert "locomocao.velocidade" in result.best.failing
    assert result.best.violation > 0
    assert all(math.isnan(v) for v in result.history)
    # O menos ruim e o que mais se aproxima da velocidade pedida.
    assert result.best.genes["motor"] == "teste.motor-forte"


def test_candidates_that_cannot_be_built_never_win(library):
    # Faixa que inclui raios menores que meia altura do chassi (20 mm).
    problem = speed_problem(library, ranges={"wheel_radius": (0.005, 0.12)})
    broken = assess_candidate(problem, {"motor": MOTORS[0], "wheel_radius": 0.01})
    assert not broken.valid and "encosta no chão" in broken.reason
    working = assess_candidate(problem, {"motor": MOTORS[0], "wheel_radius": 0.05})
    assert working.valid and rank_key(problem, working) < rank_key(problem, broken)
    assert evolve(problem, seed=4, generations=8).best.valid


def test_initial_candidates_enter_the_first_generation(library, reference):
    problem = speed_problem(library)
    seeded = evolve(problem, seed=5, population=6, generations=1, initial=[reference.best.genes])
    assert seeded.best.objective >= reference.best.objective


def test_cost_objective_needs_comparable_prices(library):
    lib = dict(library)
    lib["teste.motor-ficticio"] = lib["teste.motor-ficticio"].model_copy(update={"offers": []})
    problem = speed_problem(lib, objective="menor_custo")
    unpriced = assess_candidate(problem, {"motor": "teste.motor-ficticio", "wheel_radius": 0.05})
    assert unpriced.valid and not unpriced.feasible and "sem preço" in unpriced.reason
    priced = assess_candidate(problem, {"motor": "teste.motor-forte", "wheel_radius": 0.05})
    assert rank_key(problem, priced) < rank_key(problem, unpriced)


def test_problem_definition_is_checked(library):
    with pytest.raises(ProblemError, match="objetivo desconhecido"):
        speed_problem(library, objective="mais_bonito")
    with pytest.raises(ProblemError, match="não é um campo de escolha"):
        speed_problem(library, choices={"wheel_radius": ("a",)})
    with pytest.raises(ProblemError, match="não é uma cota"):
        speed_problem(library, ranges={"motor": (1.0, 2.0)})
    with pytest.raises(ProblemError, match="faixa"):
        speed_problem(library, ranges={"wheel_radius": (0.1, 0.05)})
    with pytest.raises(ProblemError, match="nada para variar"):
        speed_problem(library, choices={}, ranges={})


def test_the_optimum_holds_in_the_full_simulation(library, reference):
    """A busca usa os modelos analiticos de regime. O vencedor e conferido na
    simulacao completa (MuJoCo na CPU): a velocidade tem que bater."""
    best = reference.best
    check = simulate_nominal(
        Robot.model_validate(best.robot), library, vehicle.ramp(1.0), mission()
    )
    speed = next(row for row in check.rows if row.unit == "m/s")
    assert speed.analytic == pytest.approx(best.objective, rel=1e-6)
    assert abs(speed.difference) < 0.05
