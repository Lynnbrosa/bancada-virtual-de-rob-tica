"""Criterio de pronto da Fase 9 (calibracao) e a proposta para a biblioteca.

O ensaio: o robo ficticio de tests/vehicle.py com chassi de 4 kg, numa rampa de
20 graus, 3 s a 200 Hz. Arrancada com ciclo de trabalho 1 (as rodas patinam: e o
trecho que mostra o atrito) e depois degraus entre 0,4 e 0,8 (sem patinar: mostram
a inercia e, pela queda de tensao, a resistencia interna).

A telemetria "real" e a propria simulacao com tres parametros alterados de
proposito, mais ruido de sensor de semente fixa. A calibracao parte dos valores
da biblioteca e tem que achar os alterados.

TOLERANCIA PUBLICADA: 3% em cada parametro. Medido no desenvolvimento (5 sementes
de ruido): atrito ate 0,07%, resistencia interna ate 0,26%, inercia ate 0,58%.
"""

import dataclasses
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import yaml

from bancada.core.quantity import Confidence
from bancada.parts import load_library, load_part
from bancada.parts.schema import ReviewStatus
from bancada.scenario.schema import Scenario
from bancada.twin.calibrate import (
    CalibrationError,
    Parameter,
    apply_parameters,
    calibrate,
    default_parameters,
    format_report,
    noise_scale,
)
from bancada.twin.library_update import ProposalError, propose, write_proposals
from bancada.twin.simulate import SensorNoise, add_noise, simulate_telemetry
from bancada.twin.telemetry import ORIGIN_ROBOT
from tests import vehicle
from tests.test_parts import FIXTURES

TOLERANCE = 0.03
RATE = 200.0
# Valores "verdadeiros" do robo sintetico. Biblioteca: 0,6; 60 mohm; 1e-3 kg*m^2.
TRUE = {
    "cenario.friction": 0.45,
    "teste.bateria-ficticia.internal_resistance": 0.090,
    "teste.motor-ficticio.rotor_inertia": 1.6e-3,
}
# Ruido dos sensores sinteticos (desvio padrao). Escolha do teste, nao de pecas.
NOISE = SensorNoise(bus_voltage=0.01, current=0.02, accel=0.05, gyro=0.005)
SEED = 1
STEPS = [(0.1, 1.0), (1.0, 0.5), (1.3, 0.8), (1.6, 0.45), (1.9, 0.75), (2.2, 0.4), (2.5, 0.7)]
STEPS.append((2.8, 0.0))


def _duty(t: float) -> np.ndarray:
    level = 0.0
    for start, value in STEPS:
        if t >= start - 1e-9:
            level = value
    return np.full(4, level)


def _setup(angle: str = "20 deg"):
    return vehicle.robot("4 kg"), vehicle.library(), vehicle.ramp(0.6, angle)


@pytest.fixture(scope="module")
def calibrated():
    robot, library, scenario = _setup()
    parameters = default_parameters(robot, library, scenario)
    true_library, true_scenario = apply_parameters(
        library, scenario, parameters, np.array([TRUE[p.key] for p in parameters])
    )
    times = np.arange(0, 3.0 + 1e-9, 1 / RATE)
    truth = simulate_telemetry(robot, true_library, true_scenario, times, _duty)
    telemetry = add_noise(truth.telemetry, NOISE, SEED)
    result = calibrate(robot, library, scenario, telemetry, today=date(2026, 12, 19))
    return result, telemetry


def test_default_parameters_are_the_estimated_ones_that_matter():
    robot, library, scenario = _setup()
    parameters = default_parameters(robot, library, scenario)
    assert [p.key for p in parameters] == list(TRUE)
    friction = parameters[0]
    # Sem tol_rel no cenario de teste: padrao de `estimado` (30%), faixa de x/2 a 2x.
    assert (friction.initial, friction.lower, friction.upper) == (0.6, 0.3, 1.2)
    # A bateria declara tol_rel 0,5: faixa de (1,5)^2.
    battery = parameters[1]
    assert battery.upper == pytest.approx(0.06 * 2.25) and battery.confidence is Confidence.ESTIMADO
    # Atrito medido sai da lista.
    measured = scenario.world.friction.model_copy(update={"confidence": Confidence.MEDIDO})
    scenario = scenario.model_copy(
        update={"world": scenario.world.model_copy(update={"friction": measured})}
    )
    assert "cenario.friction" not in [p.key for p in default_parameters(robot, library, scenario)]


def test_motor_without_rotor_inertia_enters_with_the_default_and_a_wide_range():
    robot, library, scenario = _setup()
    motor = library["teste.motor-ficticio"]
    library = {**library, motor.id: motor.model_copy(update={"rotor_inertia": None})}
    inertia = default_parameters(robot, library, scenario)[2]
    assert inertia.confidence is None
    assert (inertia.lower, inertia.initial, inertia.upper) == (1e-4, 1e-3, 1e-2)
    new_library, _ = apply_parameters(library, scenario, [inertia], np.array([2e-3]))
    assert new_library[motor.id].rotor_inertia.si == pytest.approx(2e-3)
    assert library[motor.id].rotor_inertia is None  # a biblioteca de entrada nao muda


def test_calibration_recovers_the_altered_parameters(calibrated, capsys):
    """Criterio de pronto: recupera atrito, resistencia interna e inercia dentro da
    tolerancia publicada e mostra o erro antes e depois."""
    result, _ = calibrated
    with capsys.disabled():
        print("\n" + format_report(result))
    for parameter in result.parameters:
        true = TRUE[parameter.key]
        error = parameter.after / true - 1
        with capsys.disabled():
            print(f"  {parameter.key}: erro {error:+.2%} do valor verdadeiro")
        assert abs(parameter.before / true - 1) > 0.25, "o ponto de partida estava longe"
        assert abs(error) < TOLERANCE, parameter.key
        assert parameter.identifiable and not parameter.at_bound and not parameter.warnings
        # A incerteza declarada nao pode ser otimista: o erro real cabe em 4 desvios.
        assert abs(error) < 4 * parameter.relative_std
        assert parameter.relative_std < TOLERANCE
        low, high = parameter.interval95
        assert low < parameter.after < high
        assert parameter.relative_std == pytest.approx(
            np.hypot(parameter.std_from_noise, parameter.std_from_simulation)
        )
    assert result.warnings == []


def test_calibration_shows_the_error_before_and_after(calibrated):
    result, _ = calibrated
    assert result.signals == ["bus_voltage", "current", *[f"wheel_speed_{i}" for i in range(4)]]
    for name in result.signals:
        before, after = result.errors_before[name], result.errors_after[name]
        assert after.rms < before.rms, name
    # Tensao e corrente caem para perto do ruido do sensor (10 mV e 20 mA).
    assert result.errors_before["bus_voltage"].rms > 0.1
    assert result.errors_after["bus_voltage"].rms < 2 * NOISE.bus_voltage
    assert result.errors_after["current"].rms < 0.25 * result.errors_before["current"].rms
    assert result.cost_after < 0.05 * result.cost_before
    # Sinais que nao entram no ajuste tambem sao mostrados.
    assert "accel_x" in result.errors_after and "accel_x" not in result.signals
    report = format_report(result)
    assert "antes" in report and "depois" in report and "não usado no ajuste" in report
    assert result.id.startswith("cal-2026-12-19-")
    assert result.simulations > 10 and result.seconds_per_simulation > 0


def test_robot_standing_still_cannot_identify_anything():
    """Robo parado no plano: nenhum sinal depende do atrito (nem dos outros dois).
    A calibracao nao inventa: devolve o aviso e deixa os valores como estavam."""
    robot, library, scenario = _setup("0 deg")
    times = np.arange(0, 0.6 + 1e-9, 1 / RATE)
    still = simulate_telemetry(robot, library, scenario, times, lambda t: np.zeros(4))
    telemetry = add_noise(still.telemetry, NOISE, SEED)
    result = calibrate(robot, library, scenario, telemetry)
    friction = result.parameter("cenario.friction")
    assert not friction.identifiable
    assert friction.after == friction.before == 0.6
    assert friction.relative_std is None and friction.interval95 is None
    assert "não identificável" in friction.warnings[0]
    assert all(not p.identifiable for p in result.parameters)
    assert any("nada foi ajustado" in w for w in result.warnings)
    assert "não identificável" in format_report(result)
    # E nada disso vira proposta para a biblioteca.
    telemetry.origin = ORIGIN_ROBOT
    result = calibrate(robot, library, scenario, telemetry)
    proposals, skipped = propose(result, {"teste.bateria-ficticia": FIXTURES / "x.yaml"})
    assert proposals == [] and len(skipped) == 3


def test_gentle_driving_identifies_the_battery_but_not_the_friction():
    """Andando sem patinar a corrente mostra a resistencia interna, mas nada
    depende do atrito: o aviso sai so para ele."""
    robot, library, scenario = _setup("0 deg")
    parameters = [p for p in default_parameters(robot, library, scenario) if "inertia" not in p.key]
    true_library, _ = apply_parameters(library, scenario, parameters[1:], np.array([0.09]))
    times = np.arange(0, 1.5 + 1e-9, 1 / RATE)

    def duty(t):
        # So degraus para cima: ao reduzir o comando, a perda da caixa do motor ficticio
        # (rendimento de 19%) freia tanto que o pneu patina e mostra o atrito.
        return np.full(4, 0.3 + 0.05 * int(t / 0.3) if t >= 0.1 - 1e-9 else 0.0)

    truth = simulate_telemetry(robot, true_library, scenario, times, duty)
    assert not truth.trace.flags["driver_current_limited"]
    result = calibrate(
        robot, library, scenario, add_noise(truth.telemetry, NOISE, SEED), parameters
    )
    friction = result.parameter("cenario.friction")
    battery = result.parameter("teste.bateria-ficticia.internal_resistance")
    assert not friction.identifiable and friction.after == 0.6
    assert battery.identifiable and battery.after == pytest.approx(0.09, rel=0.10)


def test_noise_scale_reads_the_noise_and_ignores_a_step():
    rng = np.random.default_rng(0)
    slow = np.sin(np.linspace(0, 3, 2000))
    slow[1000:] += 5.0  # um degrau de comando
    assert noise_scale(slow + rng.normal(0, 0.02, 2000)) == pytest.approx(0.02, rel=0.1)
    assert noise_scale(np.zeros(50)) == 1.0


def test_bad_requests_are_refused(calibrated):
    _, telemetry = calibrated
    robot, library, scenario = _setup()
    with pytest.raises(CalibrationError, match="faixa"):
        Parameter("cenario", "friction", 0.6, 0.7, 1.2)
    with pytest.raises(CalibrationError, match="sinais"):
        calibrate(robot, library, scenario, telemetry, signal_names=("gps",))
    friction = Parameter("cenario", "friction", 0.6, 0.3, 1.2)
    with pytest.raises(CalibrationError, match="repetido"):
        calibrate(robot, library, scenario, telemetry, [friction, friction])


# --- proposta para a biblioteca ---------------------------------------------------------


def _files(tmp_path: Path) -> dict[str, Path]:
    scenario_file = tmp_path / "cenarios" / "rampa.yaml"
    scenario_file.parent.mkdir()
    scenario_file.write_text(
        "# rampa do ensaio\n"
        "name: rampa\n"
        "world:\n"
        "  type: ramp\n"
        "  angle: 20 deg   # medido com transferidor\n"
        "  length: 20 m\n"
        "  width: 4 m\n"
        "  friction:\n"
        "    value: 0.6\n"
        "    unit: dimensionless\n"
        "    source: {note: valor escolhido para o teste}\n"
        "    confidence: estimado\n"
        "ambient_temperature: 25 degC\n",
        encoding="utf-8",
    )
    return {
        "cenario": scenario_file,
        "teste.bateria-ficticia": FIXTURES / "bateria_ficticia.yaml",
        "teste.motor-ficticio": FIXTURES / "motor_ficticio.yaml",
    }


def test_synthetic_telemetry_never_becomes_a_measured_value(calibrated, tmp_path):
    result, _ = calibrated
    with pytest.raises(ProposalError, match="sintética"):
        propose(result, _files(tmp_path))


def test_telemetry_of_undeclared_origin_never_becomes_a_measured_value(calibrated, tmp_path):
    # Um CSV sem a linha "# origem:" tem origem desconhecida: pode ser saida de simulador.
    result = dataclasses.replace(calibrated[0], telemetry_origin="desconhecida")
    with pytest.raises(ProposalError, match="origem"):
        propose(result, _files(tmp_path), allow_synthetic=True)


def test_library_proposal_validates_and_leaves_the_original_alone(calibrated, tmp_path):
    result, _ = calibrated
    files = _files(tmp_path)
    before = {owner: path.read_bytes() for owner, path in files.items()}
    proposals, skipped = propose(result, files, allow_synthetic=True)
    assert skipped == [] and [p.key for p in proposals] == list(TRUE)
    written = write_proposals(proposals, tmp_path / "propostas", library_root=FIXTURES)
    assert {owner: path.read_bytes() for owner, path in files.items()} == before
    assert sorted(p.name for p in written) == [
        "bateria_ficticia.proposta.diff",
        "bateria_ficticia.proposta.yaml",
        "motor_ficticio.proposta.diff",
        "motor_ficticio.proposta.yaml",
        "rampa.proposta.diff",
        "rampa.proposta.yaml",
    ]

    # A peca proposta valida no schema, com o valor novo e o resto igual.
    old = load_part(files["teste.bateria-ficticia"])
    new = load_part(tmp_path / "propostas" / "bateria_ficticia.proposta.yaml")
    resistance = new.internal_resistance
    assert resistance.si == pytest.approx(
        TRUE["teste.bateria-ficticia.internal_resistance"], rel=TOLERANCE
    )
    assert resistance.unit == "mohm" and resistance.confidence is Confidence.MEDIDO
    parameter = result.parameter("teste.bateria-ficticia.internal_resistance")
    assert 2 * parameter.relative_std <= resistance.tol_rel < 2.2 * parameter.relative_std + 1e-4
    note = resistance.source.note
    assert result.id in note and "2026-12-19" in note and "Levenberg-Marquardt" in note
    assert "SINTETICA" in note and "60 mohm (estimado)" in note
    assert new.review_status is ReviewStatus.NAO_REVISADO and new.reviewed_by is None
    assert new.model_copy(update={"internal_resistance": old.internal_resistance}) == old

    motor = load_part(tmp_path / "propostas" / "motor_ficticio.proposta.yaml")
    assert motor.rotor_inertia.si == pytest.approx(1.6e-3, rel=TOLERANCE)
    assert motor.offers == load_part(files["teste.motor-ficticio"]).offers

    scenario_text = (tmp_path / "propostas" / "rampa.proposta.yaml").read_text(encoding="utf-8")
    scenario = Scenario.model_validate(yaml.safe_load(scenario_text))
    assert scenario.world.friction.si == pytest.approx(0.45, rel=TOLERANCE)
    assert scenario.world.friction.confidence is Confidence.MEDIDO
    # So o bloco do campo muda: comentarios e as outras linhas ficam.
    assert "# rampa do ensaio" in scenario_text and "# medido com transferidor" in scenario_text
    assert scenario_text.rstrip().endswith("ambient_temperature: 25 degC")
    diff = (tmp_path / "propostas" / "rampa.proposta.diff").read_text(encoding="utf-8")
    removed = [line for line in diff.splitlines() if line.startswith("-") and "---" not in line]
    assert len(removed) == 3 and "value: 0.6" in removed[0]

    # A biblioteca original continua carregando, sem a proposta dentro.
    assert load_library(FIXTURES).ok


def test_proposals_are_not_written_inside_the_library(calibrated, tmp_path):
    result, _ = calibrated
    proposals, _ = propose(result, _files(tmp_path), allow_synthetic=True)
    for folder in (FIXTURES, FIXTURES / "propostas", tmp_path / "cenarios"):
        with pytest.raises(ProposalError, match="dentro"):
            write_proposals(proposals, folder, library_root=FIXTURES)
    assert not (FIXTURES / "propostas").exists()


def test_missing_field_is_added_and_unknown_owner_is_skipped(calibrated, tmp_path):
    result, _ = calibrated
    text = (FIXTURES / "motor_ficticio.yaml").read_text(encoding="utf-8")
    without = tmp_path / "pecas" / "motor.yaml"
    without.parent.mkdir()
    without.write_text(text[: text.index("rotor_inertia:")], encoding="utf-8")
    assert load_part(without).rotor_inertia is None
    proposals, skipped = propose(result, {"teste.motor-ficticio": without}, allow_synthetic=True)
    assert [s.key for s in skipped] == list(TRUE)[:2] and "sem arquivo" in skipped[0].reason
    (proposal,) = proposals
    assert proposal.value_before is None and proposal.unit == "kg*m^2"
    assert "ausente" in proposal.note
    (target, _) = write_proposals(proposals, tmp_path / "out")
    assert load_part(target).rotor_inertia.confidence is Confidence.MEDIDO
    with pytest.raises(ProposalError, match="é da peça"):
        propose(result, {"teste.bateria-ficticia": without}, allow_synthetic=True)
