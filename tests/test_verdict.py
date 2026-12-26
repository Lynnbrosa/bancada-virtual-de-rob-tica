"""Vereditos: Monte Carlo contra distribuicao conhecida, regras de status, o que
move a margem, sugestoes de troca e o exemplo com pecas reais."""

import math
from pathlib import Path

import numpy as np
import pytest

from bancada.core.quantity import Confidence
from bancada.io import load_mission, load_robot, load_scenario
from bancada.parts import load_library
from bancada.sim.incline import climb
from bancada.verdict import Mission, Status, assess, sampling
from bancada.verdict.metrics import TESTS, Design, evaluate, with_payload
from tests import vehicle

EXAMPLE = Path(__file__).parent.parent / "examples" / "robo_4_rodas"


def _mission(**fields) -> Mission:
    return Mission.model_validate({"name": "teste", **fields})


def test_lognormal_factors_put_95_percent_inside_the_tolerance():
    p = sampling.Parameter("x", "y", Confidence.ESTIMADO, 0.3, False)
    factors = sampling.draw([p], 200_000, seed=3)[:, 0]
    assert np.median(factors) == pytest.approx(1.0, abs=0.002)
    inside = ((factors > 1 / 1.3) & (factors < 1.3)).mean()
    assert inside == pytest.approx(0.9545, abs=0.003)  # dois desvios padrao
    assert (factors > 0).all()


def test_parameters_skip_exact_values_and_use_default_tolerances():
    params = {
        p.key: p for p in sampling.parameters(vehicle.robot(), vehicle.library(), vehicle.ramp(0.6))
    }
    speed = params[("teste.motor-ficticio", "no_load_speed")]
    assert speed.tolerance == 0.1 and not speed.default_tolerance
    mass = params[("teste.motor-ficticio", "mass")]
    assert mass.tolerance == 0.05 and mass.default_tolerance  # medido, sem tol_rel
    friction = params[(sampling.SCENARIO, "friction")]
    assert friction.tolerance == 0.3 and friction.default_tolerance  # estimado

    library = dict(vehicle.library())
    motor = library["teste.motor-ficticio"]
    exact = motor.nominal_voltage.model_copy(update={"tol_rel": 0.0})
    library["teste.motor-ficticio"] = motor.model_copy(update={"nominal_voltage": exact})
    keys = {p.key for p in sampling.parameters(vehicle.robot(), library, vehicle.ramp(0.6))}
    assert ("teste.motor-ficticio", "nominal_voltage") not in keys


def test_apply_scales_only_the_named_parameters():
    library, ramp = vehicle.library(), vehicle.ramp(0.6)
    new_library, new_ramp = sampling.apply(
        library,
        ramp,
        {("teste.motor-ficticio", "stall_torque"): 2.0, (sampling.SCENARIO, "friction"): 0.5},
    )
    old, new = library["teste.motor-ficticio"], new_library["teste.motor-ficticio"]
    assert new.stall_torque.si == pytest.approx(2 * old.stall_torque.si)
    assert new.stall_current.si == old.stall_current.si
    assert new_ramp.world.friction.si == pytest.approx(0.3)
    assert ramp.world.friction.si == pytest.approx(0.6)  # o original nao muda


def test_monte_carlo_matches_the_known_distribution_of_the_traction_limit():
    # Robo leve com atrito 0,6: a inclinacao maxima e atan(mu). Com mu lognormal de
    # sigma = ln(1,3) / 2, os percentis da margem saem em forma fechada.
    required = math.radians(20)
    result = assess(
        vehicle.robot("1 kg"),
        vehicle.library(),
        vehicle.ramp(0.6),
        _mission(min_max_incline="20 deg"),
        samples=4000,
        seed=7,
    )
    v = result.by_id("locomocao.inclinacao_maxima")
    sigma = math.log(1.3) / 2
    z = 1.6449  # percentil 95 da normal padrao
    p05 = math.atan(0.6 * math.exp(-z * sigma)) / required - 1
    p95 = math.atan(0.6 * math.exp(z * sigma)) / required - 1
    assert v.margin == pytest.approx(math.atan(0.6) / required - 1, rel=1e-6)
    assert v.margin_p05 == pytest.approx(p05, abs=0.02)
    assert v.margin_p95 == pytest.approx(p95, abs=0.02)
    assert v.samples == 4000 and result.discarded == 0
    # A mediana de uma lognormal e o valor nominal, e atan e monotona.
    median = float(np.median(result.margin_samples["locomocao.inclinacao_maxima"]))
    assert median == pytest.approx(v.margin, abs=0.01)
    # Tudo o que move a margem e o atrito do cenario: sem peca gargalo, e a
    # confianca do veredito e a do atrito.
    top = v.drivers[0]
    assert (top.owner, top.parameter) == (sampling.SCENARIO, "friction")
    # d(atan mu)/d(ln mu) / atan(mu) = mu / ((1 + mu^2) * atan(mu))
    assert top.elasticity == pytest.approx(0.6 / (1.36 * math.atan(0.6)), rel=0.01)
    assert top.variance_share > 0.98
    assert v.bottleneck_part_id is None
    assert v.confidence is Confidence.ESTIMADO
    assert v.status is Status.PASSA


def test_same_seed_gives_the_same_verdicts():
    args = (vehicle.robot(), vehicle.library(), vehicle.ramp(0.6), _mission(slope="10 deg"))
    a = assess(*args, samples=50, seed=11)
    b = assess(*args, samples=50, seed=11)
    c = assess(*args, samples=50, seed=12)
    speed = "locomocao.patinagem"
    assert a.by_id(speed).margin_p05 == b.by_id(speed).margin_p05
    assert a.by_id(speed).margin_p05 != c.by_id(speed).margin_p05


def test_status_rules():
    args = (vehicle.robot("1 kg"), vehicle.library(), vehicle.ramp(0.6))
    # Limite nominal 30,96 graus.
    cases = {"20 deg": Status.PASSA, "29 deg": Status.MARGEM_BAIXA, "35 deg": Status.NAO_PASSA}
    for required, expected in cases.items():
        result = assess(*args, _mission(min_max_incline=required), samples=300, seed=1)
        v = result.by_id("locomocao.inclinacao_maxima")
        assert v.status is expected, required
    # Margem nominal folgada, mas com chance real de nao passar: margem baixa.
    # Precisa de um atrito bem incerto (tolerancia de 60%).
    ramp = vehicle.ramp(0.6)
    friction = ramp.world.friction.model_copy(update={"tol_rel": 0.6})
    loose = ramp.model_copy(update={"world": ramp.world.model_copy(update={"friction": friction})})
    v = assess(
        vehicle.robot("1 kg"),
        vehicle.library(),
        loose,
        _mission(min_max_incline="24.5 deg"),
        samples=300,
        seed=1,
    ).by_id("locomocao.inclinacao_maxima")
    assert v.margin > 0.2 and v.margin_p05 < 0 and v.status is Status.MARGEM_BAIXA
    assert 0.5 < v.pass_fraction < 1


def test_tests_without_requirement_or_data_are_not_judged():
    result = assess(vehicle.robot(), vehicle.library(), vehicle.ramp(0.6), _mission(), samples=20)
    assert [v.test_id for v in result.verdicts] == [t for t, _ in TESTS]
    for test_id in ("locomocao.inclinacao_maxima", "locomocao.velocidade", "peso"):
        v = result.by_id(test_id)
        assert v.status is Status.NAO_AVALIADO and v.margin is None
        assert v.capacity is not None or v.demand is not None
        assert "Sem requisito" in v.explanation
    for test_id in ("manipulacao", "estrutural.tensao", "eletrico.brownout_mcu"):
        assert result.by_id(test_id).status is Status.NAO_AVALIADO
    # Motor ficticio sem dados termicos e sem torque continuo.
    assert "não informa" in result.by_id("termico.motor_carga_continua").explanation
    assert result.by_id("termico.enrolamento").status is Status.NAO_AVALIADO
    # Em piso plano nao ha forca de tracao.
    assert result.by_id("locomocao.patinagem").status is Status.NAO_AVALIADO
    # Estes nao dependem de requisito: a exigencia e fisica.
    assert result.by_id("eletrico.pico_bateria").margin is not None
    assert result.by_id("eletrico.pico_driver").status is Status.NAO_PASSA  # limita em 3 A


def test_payload_adds_mass_at_the_given_position():
    robot, library, ramp = vehicle.robot("1 kg"), vehicle.library(), vehicle.ramp(0.6)
    empty = _mission(max_mass="5 kg", min_max_incline="10 deg")
    loaded = _mission(
        max_mass="5 kg",
        min_max_incline="10 deg",
        payload={"mass": "2 kg", "position": ["0 mm", "0 mm", "400 mm"]},
    )
    a, _ = evaluate(Design(robot, library, ramp, empty))
    b, _ = evaluate(Design(robot, library, ramp, loaded))
    # O peso do robo nao inclui a carga util.
    assert a["peso"].demand == pytest.approx(b["peso"].demand)
    # Carga alta sobe o centro de massa e derruba o angulo de tombamento.
    assert b["estabilidade.tombamento"].capacity < 0.6 * a["estabilidade.tombamento"].capacity
    assert len(with_payload(robot, loaded).bodies) == len(robot.bodies) + 1
    assert with_payload(robot, empty) is robot


def _strong_motor_library():
    """Biblioteca ficticia com driver sem limite apertado e um segundo motor, com
    o dobro do torque e mais caro."""
    library = dict(vehicle.library())
    driver = library["teste.driver-ficticio"]
    library[driver.id] = driver.model_copy(
        update={"peak_current": driver.peak_current.model_copy(update={"value": 30})}
    )
    motor = library["teste.motor-ficticio"]
    strong = motor.model_copy(
        update={
            "id": "teste.motor-forte",
            "stall_torque": motor.stall_torque.model_copy(update={"value": 20}),
            "offers": [motor.offers[0].model_copy(update={"price": 80.0})],
        }
    )
    library[strong.id] = strong
    return library


def test_suggestion_swaps_the_bottleneck_part_and_recomputes():
    library = _strong_motor_library()
    mission = _mission(min_max_incline="35 deg")
    result = assess(
        vehicle.robot("12 kg"), library, vehicle.ramp(1.5), mission, samples=100, seed=2
    )
    v = result.by_id("locomocao.inclinacao_maxima")
    assert v.status is Status.NAO_PASSA
    assert v.bottleneck_part_id == "teste.motor-ficticio"
    assert len(v.suggestions) == 1
    s = v.suggestions[0]
    assert (s.replace_part_id, s.with_part_id) == ("teste.motor-ficticio", "teste.motor-forte")
    assert s.margin_after > v.margin
    assert (s.cost_delta, s.currency) == (pytest.approx(4 * 30.0), "BRL")  # quatro motores

    # O efeito anunciado e o do projeto recalculado com a peca trocada.
    mounts = [
        m.model_copy(update={"part": s.with_part_id}) if m.part == s.replace_part_id else m
        for m in vehicle.robot("12 kg").mounts
    ]
    swapped = vehicle.robot("12 kg").model_copy(update={"mounts": mounts})
    again = assess(swapped, library, vehicle.ramp(1.5), mission, samples=20, seed=2)
    assert again.by_id("locomocao.inclinacao_maxima").margin == pytest.approx(s.margin_after)

    # E a simulacao acoplada confirma o ganho anunciado: com a peca trocada o robo
    # sobe 5% abaixo da nova inclinacao maxima e nao sobe 5% acima.
    promised = (1 + s.margin_after) * math.radians(35)
    assert promised > math.radians(35)  # a troca faz o teste passar
    assert climb(swapped, library, vehicle.ramp(1.5), 0.95 * promised)[0]
    assert not climb(swapped, library, vehicle.ramp(1.5), 1.05 * promised)[0]


def test_no_suggestion_when_the_library_has_no_alternative():
    result = assess(
        vehicle.robot("12 kg"),
        vehicle.library(),
        vehicle.ramp(1.5),
        _mission(min_max_incline="35 deg"),
        samples=50,
    )
    v = result.by_id("locomocao.inclinacao_maxima")
    assert v.status is Status.NAO_PASSA and v.suggestions == []


def test_cost_needs_the_budget_in_the_same_currency():
    # Todas as pecas com preco (bateria e driver a zero): com peca sem preco o total e so
    # um piso e nao ha veredito (tests/test_verdict_honesty.py).
    library = dict(vehicle.library())
    offer = library["teste.motor-ficticio"].offers[0]
    for part_id in ("teste.bateria-ficticia", "teste.driver-ficticio"):
        free = [offer.model_copy(update={"price": 0.0})]
        library[part_id] = library[part_id].model_copy(update={"offers": free})
    args = (vehicle.robot(), library, vehicle.ramp(0.6))
    ok = assess(*args, _mission(budget={"value": 250, "currency": "BRL"}), samples=10)
    v = ok.by_id("custo")
    # Quatro motores ficticios a 50 BRL.
    assert v.demand == pytest.approx(200.0) and v.margin == pytest.approx(0.25)
    assert v.margin_p05 == v.margin_p95 == pytest.approx(0.25)  # preco nao e sorteado
    assert v.bottleneck_part_id == "teste.motor-ficticio"
    other = assess(*args, _mission(budget={"value": 250, "currency": "USD"}), samples=10)
    v = other.by_id("custo")
    assert v.status is Status.NAO_AVALIADO and "não converte moeda" in v.explanation


@pytest.fixture(scope="module")
def example():
    library = load_library(Path(__file__).parent.parent / "parts").parts
    robot = load_robot(EXAMPLE / "robo.yaml")
    return assess(
        robot,
        library,
        load_scenario(EXAMPLE / "rampa.yaml"),
        load_mission(EXAMPLE / "missao.yaml"),
        samples=300,
        seed=1,
        base_dir=EXAMPLE,
    )


def test_example_mission_gets_a_verdict_on_every_validated_test(example):
    judged = {v.test_id for v in example.verdicts if v.status is not Status.NAO_AVALIADO}
    assert judged == {t for t, _ in TESTS} - {
        "manipulacao",
        "termico.enrolamento",
        "eletrico.brownout_mcu",
        "estrutural.tensao",
        "custo",  # a bateria real nao tem preco na biblioteca: o total e so um piso
    }
    assert "sem preço" in example.by_id("custo").explanation
    assert example.discarded == 0
    assert all(v.uses_unreviewed_parts for v in example.verdicts)
    for v in example.verdicts:
        if v.margin is not None:
            assert v.margin_p05 <= v.margin_p95
            assert v.margin == pytest.approx(v.capacity / v.demand - 1)


def test_example_incline_is_limited_by_the_estimated_friction(example):
    v = example.by_id("locomocao.inclinacao_maxima")
    assert (v.drivers[0].owner, v.drivers[0].parameter) == (sampling.SCENARIO, "friction")
    assert v.confidence is Confidence.ESTIMADO
    assert v.bottleneck_part_id is None


def test_example_continuous_load_uses_the_datasheet_limit(example):
    v = example.by_id("termico.motor_carga_continua")
    assert v.capacity == pytest.approx(100 * 9.80665e-3)  # 100 kgf*mm em N*m
    assert v.status is Status.PASSA
