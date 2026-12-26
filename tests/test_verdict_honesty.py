"""Casos em que o programa mostrava numero errado com cara de certo. Cada teste
reproduz um defeito encontrado na leitura adversarial de sim/, verdict/ e analytic/."""

import dataclasses
import math

import pytest
from pydantic import ValidationError

from bancada.analytic.incline import max_incline
from bancada.analytic.vehicle import autonomy, cruise
from bancada.core.quantity import Confidence
from bancada.learn.env import sample_worlds
from bancada.robot.compile import CompileError, compile_robot
from bancada.robot.schema import Robot
from bancada.scenario.schema import Scenario
from bancada.sim import incline
from bancada.sim.incline import climb, lateral_support, max_incline_sim, vehicle_case
from bancada.sim.run import run
from bancada.verdict import Mission, Status, assess, crosscheck
from bancada.verdict import run as verdict_run
from bancada.verdict.run import _near_limit
from tests import vehicle

SPEED = "locomocao.velocidade"
TIME = "energia.autonomia_tempo"
DRIVER = "termico.driver_corrente_continua"


def _mission(**fields) -> Mission:
    return Mission.model_validate({"name": "teste", **fields})


def _with(library, part_id, **values):
    library = dict(library)
    part = library[part_id]
    updates = {
        name: getattr(part, name).model_copy(update=change) for name, change in values.items()
    }
    library[part_id] = part.model_copy(update=updates)
    return library


# --- rampa que o robo nao sobe ----------------------------------------------------


@pytest.mark.parametrize(
    ("height", "friction", "beyond", "reason"),
    [
        ("50 mm", 0.6, 4.0, "sem tracao"),  # atan(0,6) = 30,96 graus
        ("300 mm", 1.5, 3.0, "tombamento"),
    ],
)
def test_no_speed_nor_range_on_a_slope_the_robot_cannot_climb(height, friction, beyond, reason):
    robot, library, ramp = vehicle.robot("1 kg", height), vehicle.library(), vehicle.ramp(friction)
    case = vehicle_case(compile_robot(robot, library, ramp))
    slope = max_incline(case).angle + math.radians(beyond)
    assert not climb(robot, library, ramp, slope)[0]  # a simulacao confirma
    state = cruise(case, slope)
    assert (state.feasible, state.speed, state.reason) == (False, 0.0, reason)

    mission = _mission(
        slope=f"{slope} rad",
        min_speed="0.1 m/s",
        min_autonomy_time="1 min",
        min_max_incline="1 deg",
    )
    result = assess(robot, library, ramp, mission, samples=20)
    for test_id in (SPEED, TIME):
        v = result.by_id(test_id)
        assert v.status is Status.NAO_PASSA and v.capacity == 0
        assert "Não sobe" in v.explanation
    # Sem subida em regime, a corrente de regime nao prova que o driver aguenta.
    assert result.by_id(DRIVER).status is Status.NAO_AVALIADO


def test_climbable_slopes_agree_with_the_maximum_incline():
    # As duas contas usam a mesma estatica: `cruise` tem regime ate a inclinacao maxima
    # com velocidade quase nula, e nao tem acima dela.
    for mass, height, friction in (("1 kg", "50 mm", 0.6), ("12 kg", "50 mm", 1.5)):
        compiled = compile_robot(
            vehicle.robot(mass, height), vehicle.library(), vehicle.ramp(friction)
        )
        case = dataclasses.replace(vehicle_case(compiled), min_wheel_speed=0.0)
        limit = max_incline(case).angle
        assert cruise(case, 0.999 * limit).feasible
        assert not cruise(case, 1.001 * limit).feasible


def test_frictionless_floor_and_center_of_mass_ahead_of_the_wheels():
    library = vehicle.library()
    ice = assess(
        vehicle.robot(), library, vehicle.ramp(0.0), _mission(min_speed="0.1 m/s"), samples=10
    )
    assert ice.by_id(SPEED).status is Status.NAO_PASSA
    payload = {"mass": "20 kg", "position": ["400 mm", "0 mm", "100 mm"]}
    mission = _mission(min_speed="0.1 m/s", payload=payload)
    v = assess(vehicle.robot(), library, vehicle.ramp(0.6), mission, samples=10).by_id(SPEED)
    assert v.status is Status.NAO_PASSA and "tomba" in v.explanation


def test_descent_is_refused_instead_of_giving_negative_autonomy():
    for field in ("slope", "min_max_incline"):
        with pytest.raises(ValidationError, match="a inclinação precisa"):
            _mission(**{field: "-20 deg"})
        with pytest.raises(ValidationError):
            _mission(**{field: "90 deg"})
    case = vehicle_case(compile_robot(vehicle.robot(), vehicle.library(), vehicle.ramp(0.6)))
    with pytest.raises(ValueError, match="descida"):
        cruise(case, math.radians(-20))


def test_motor_that_cannot_beat_its_own_friction_has_zero_incline():
    case = vehicle_case(compile_robot(vehicle.robot(), vehicle.library(), vehicle.ramp(0.6)))
    weak = dataclasses.replace(case, kt=1e3, no_load_current=50.0)
    limits = max_incline(weak)  # antes: erro de dominio, e a amostra era descartada
    assert limits.angle == 0 and limits.torque_angle == 0 and limits.wheel_force < 0


def test_autonomy_without_any_consumption_is_not_a_number():
    library = _with(vehicle.library(), "teste.motor-ficticio", no_load_current={"value": 0.0})
    case = vehicle_case(compile_robot(vehicle.robot(), library, vehicle.ramp(0.6)))
    result = autonomy(case, 0.0, capacity=1.0, voc_of_fraction=lambda f: 12.0, min_bus_voltage=0)
    assert math.isnan(result.time) and result.ended_by == "sem consumo"
    v = assess(
        vehicle.robot(), library, vehicle.ramp(0.6), _mission(min_autonomy_time="1 min"), samples=5
    ).by_id(TIME)
    assert v.status is Status.NAO_AVALIADO and "consumo" in v.explanation


# --- apoio das rodas --------------------------------------------------------------


def test_wheel_off_the_ground_is_refused():
    data = vehicle.robot_dict()
    for body in data["bodies"]:
        if body["name"] in ("roda_fl", "roda_fr"):
            body["pose"]["xyz"][2] = f"{vehicle.WHEEL_R + 20} mm"
    compiled = compile_robot(Robot.model_validate(data), vehicle.library(), vehicle.ramp(0.6))
    with pytest.raises(ValueError, match="todas as rodas no chão"):
        vehicle_case(compiled)
    # No veredito isso vira "nao avaliado" com motivo; peso continua com conta.
    result = assess(
        Robot.model_validate(data),
        vehicle.library(),
        vehicle.ramp(0.6),
        _mission(min_speed="0.1 m/s", max_mass="50 kg"),
        samples=5,
    )
    v = result.by_id(SPEED)
    assert v.status is Status.NAO_AVALIADO and "rodas no chão" in v.explanation
    assert result.by_id("peso").status is Status.PASSA


def _tricycle() -> Robot:
    data = vehicle.robot_dict()
    gone = "fr"
    data["bodies"] = [b for b in data["bodies"] if b["name"] != f"roda_{gone}"]
    data["joints"] = [j for j in data["joints"] if j["name"] != f"eixo_{gone}"]
    data["mounts"] = [m for m in data["mounts"] if m["name"] != f"motor_{gone}"]
    data["wires"] = [w for w in data["wires"] if not w["a"].startswith(f"motor_{gone}")]
    for body in data["bodies"]:
        if body["name"] == "roda_fl":
            body["pose"]["xyz"][1] = "0 mm"
    return Robot.model_validate(data)


def test_tricycle_tips_over_the_line_between_wheels():
    compiled = compile_robot(_tricycle(), vehicle.library(), vehicle.ramp(0.6))
    case = vehicle_case(compiled)
    # Distancia do centro de massa (x = b a partir do eixo traseiro, y = c) as retas que
    # ligam as traseiras (0, +-W) a dianteira (L, 0): |W (L - b) -+ c L| / raiz(L^2 + W^2).
    width, base = vehicle.WHEEL_Y / 1000, 2 * vehicle.WHEEL_X / 1000
    # A massa do motor dianteiro que sobrou fica em y = 80 mm: c nao e zero.
    motor_mass = vehicle.library()["teste.motor-ficticio"].mass.si
    com_y = 0.080 * motor_mass / case.mass
    expected = (width * (base - case.com_from_rear) - com_y * base) / math.hypot(base, width)
    assert lateral_support(compiled) == pytest.approx(expected, rel=1e-6)
    # Quatro rodas em retangulo: continua a meia bitola.
    four = compile_robot(vehicle.robot(), vehicle.library(), vehicle.ramp(0.6))
    assert lateral_support(four) == pytest.approx(width, abs=1e-9)


# --- simulacao --------------------------------------------------------------------


def test_search_ceiling_is_not_reported_as_the_limit():
    args = (vehicle.robot("1 kg"), vehicle.library(), vehicle.ramp(0.6))  # limite 30,96 graus
    with pytest.raises(RuntimeError, match="acima"):
        max_incline_sim(*args, lo=math.radians(10), hi=math.radians(20), tolerance=0.02)


def test_disagreement_beyond_20_percent_becomes_a_note(monkeypatch):
    def outside(*args, **kwargs):
        raise RuntimeError("o robô não sobe nem no ângulo inicial da busca")

    monkeypatch.setattr(crosscheck, "max_incline_sim", outside)
    check = crosscheck.simulate_nominal(
        vehicle.robot(), vehicle.library(), vehicle.ramp(0.6), _mission(slope="5 deg")
    )
    assert all(row.label != "Inclinação máxima" for row in check.rows)
    assert any("sem conferência" in note for note in check.notes)


def test_robot_that_climbs_nothing_has_no_incline_to_compare():
    check = crosscheck.simulate_nominal(
        vehicle.robot(), vehicle.library(), vehicle.ramp(0.0), _mission()
    )
    assert all(row.label != "Inclinação máxima" for row in check.rows)
    assert any("não sobe nada" in note for note in check.notes)


def test_running_past_the_battery_capacity_is_flagged():
    robot, ramp = vehicle.robot("1 kg"), vehicle.ramp(0.6)

    def full(t, omega):
        return [1.0] * 4

    fine = run(compile_robot(robot, vehicle.library(), ramp), full, 0.5)
    assert not fine.flags["battery_depleted"]
    tiny = _with(vehicle.library(), "teste.bateria-ficticia", capacity={"value": 1e-5})
    empty = run(compile_robot(robot, tiny, ramp), full, 0.5)
    assert empty.consumed_charge[-1] > 1e-5 * 3600
    assert empty.flags["battery_depleted"]


# --- regras do veredito -----------------------------------------------------------


def test_budget_does_not_pass_when_a_part_has_no_price():
    args = (vehicle.robot(), vehicle.library(), vehicle.ramp(0.6))  # 200 BRL conhecidos
    fits = assess(*args, _mission(budget={"value": 250, "currency": "BRL"}), samples=5)
    v = fits.by_id("custo")
    assert v.status is Status.NAO_AVALIADO and v.demand == pytest.approx(200.0)
    assert "sem preço" in v.explanation
    # Um piso que ja estoura o orcamento decide.
    over = assess(*args, _mission(budget={"value": 150, "currency": "BRL"}), samples=5)
    assert over.by_id("custo").status is Status.NAO_PASSA


def test_no_verdict_without_valid_samples(monkeypatch):
    args = (vehicle.robot(), vehicle.library(), vehicle.ramp(0.6), _mission(min_speed="0.1 m/s"))
    assert assess(*args, samples=0).by_id(SPEED).status is Status.NAO_AVALIADO

    def broken(*_):
        raise CompileError("projeto sorteado invalido")

    calls = []

    def apply(library, scenario, factors):
        calls.append(1)
        if len(calls) <= 5:  # as 5 amostras; depois vem as elasticidades
            broken()
        return library, scenario

    monkeypatch.setattr(verdict_run.sampling, "apply", apply)
    result = assess(*args, samples=5)
    assert result.discarded == 5
    v = result.by_id(SPEED)
    assert v.status is Status.NAO_AVALIADO and "Nenhuma amostra" in v.explanation


def test_near_the_five_percent_limit_the_verdict_says_so():
    # z = 1,96 e n = 500: 5% +- 1,91%, isto e, de 16 a 34 amostras.
    assert [_near_limit(k, 500) for k in (15, 16, 25, 34, 35)] == [False, True, True, True, False]
    ramp = vehicle.ramp(0.6)
    friction = ramp.world.friction.model_copy(update={"tol_rel": 0.6})
    ramp = ramp.model_copy(update={"world": ramp.world.model_copy(update={"friction": friction})})
    # Percentil 5 do atrito: 0,6 * exp(-1,645 * ln(1,6) / 2) -> atan = 22,18 graus.
    edge = math.atan(0.6 * math.exp(-1.6449 * math.log(1.6) / 2))

    def verdict(required, samples):
        mission = _mission(min_max_incline=f"{required} rad")
        return assess(
            vehicle.robot("1 kg"), vehicle.library(), ramp, mission, samples=samples, seed=1
        ).by_id("locomocao.inclinacao_maxima")

    assert any("fronteira" in note for note in verdict(edge, 300).notes)
    assert not any("fronteira" in note for note in verdict(0.8 * edge, 300).notes)
    assert any("poucas amostras" in note for note in verdict(0.5 * edge, 10).notes)


def test_parameter_that_rules_the_samples_is_listed_even_if_the_nominal_ignores_it():
    # Robo de 5,2 kg com atrito 0,75 +- 2%: o ponto nominal para na tracao, colado no
    # limite de torque. O atrito explica 3% da incerteza; o driver, 25%.
    ramp = vehicle.ramp(0.75)
    known = {"tol_rel": 0.02, "confidence": Confidence.MEDIDO}
    friction = ramp.world.friction.model_copy(update=known)
    ramp = ramp.model_copy(update={"world": ramp.world.model_copy(update={"friction": friction})})
    v = assess(
        vehicle.robot("5.2 kg"),
        vehicle.library(),
        ramp,
        _mission(min_max_incline="25 deg"),
        samples=300,
        seed=3,
    ).by_id("locomocao.inclinacao_maxima")
    by_name = {d.parameter: d for d in v.drivers}
    assert v.drivers[0].parameter == "friction" and v.drivers[0].variance_share < 0.1
    assert abs(by_name["peak_current"].elasticity) < 0.05
    assert by_name["peak_current"].variance_share > 0.2
    assert any("quase não mexe o valor nominal" in note for note in v.notes)
    # A pior confianca conta o driver (datasheet), nao so o atrito medido.
    assert v.confidence is Confidence.DATASHEET


# --- pasta do cenario ---------------------------------------------------------------


def _scan(folder) -> Scenario:
    """Chao plano de 4 x 4 m numa malha STL, na pasta do cenario."""
    corners = [(-2, -2, 0), (2, -2, 0), (2, 2, 0), (-2, 2, 0)]
    lines = ["solid chao"]
    for a, b, c in ((0, 1, 2), (0, 2, 3)):
        lines += ["facet normal 0 0 1", "outer loop"]
        lines += [f"vertex {x} {y} {z}" for x, y, z in (corners[a], corners[b], corners[c])]
        lines += ["endloop", "endfacet"]
    (folder / "chao.stl").write_text("\n".join([*lines, "endsolid chao"]), encoding="ascii")
    friction = vehicle.ramp(0.8).world.friction.model_dump(mode="json")
    world = {"type": "scan", "file": "chao.stl", "file_unit": "m", "resolution": "100 mm"}
    return Scenario.model_validate({"name": "varredura", "world": {**world, "friction": friction}})


@pytest.fixture
def folders(tmp_path):
    robot, scenario = tmp_path / "robo", tmp_path / "cenario"
    robot.mkdir()
    scenario.mkdir()
    return robot, scenario


def test_verdicts_find_the_scan_in_the_scenario_folder(folders):
    robot_dir, scenario_dir = folders
    args = (vehicle.robot(), vehicle.library(), _scan(scenario_dir), _mission(max_mass="50 kg"))
    with pytest.raises((CompileError, FileNotFoundError)):
        assess(*args, samples=3, base_dir=robot_dir)
    result = assess(*args, samples=3, base_dir=robot_dir, scenario_dir=scenario_dir)
    assert result.discarded == 0
    assert result.by_id("peso").status is Status.PASSA
    # O modelo de piso plano nao vale neste mundo: nem o numero dele aparece.
    v = result.by_id(SPEED)
    assert v.status is Status.NAO_AVALIADO and v.capacity is None and v.demand is None


def test_learning_worlds_find_the_scan_in_the_scenario_folder(folders):
    robot_dir, scenario_dir = folders
    args = (vehicle.robot(), vehicle.library(), _scan(scenario_dir), 2, 0)
    with pytest.raises((CompileError, FileNotFoundError)):
        sample_worlds(*args, base_dir=robot_dir)
    assert len(sample_worlds(*args, base_dir=robot_dir, scenario_dir=scenario_dir)) == 2


def test_ramp_checks_pass_the_scenario_folder_on(folders, monkeypatch):
    # Estes so rodam em rampa, que nao le arquivo: confere o argumento na compilacao.
    robot_dir, scenario_dir = folders
    seen = []

    def spy(*args, **kwargs):
        seen.append((kwargs["base_dir"], kwargs["scenario_dir"]))
        return compile_robot(*args, **kwargs)

    monkeypatch.setattr(incline, "compile_robot", spy)
    crosscheck.simulate_nominal(
        vehicle.robot("1 kg"),
        vehicle.library(),
        vehicle.ramp(0.6),
        _mission(slope="5 deg"),
        base_dir=robot_dir,
        scenario_dir=scenario_dir,
    )
    assert len(seen) > 2 and set(seen) == {(robot_dir, scenario_dir)}
