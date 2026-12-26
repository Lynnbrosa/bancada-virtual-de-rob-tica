"""Ponte para o ngspice.

Duas partes:

1. Sem o binario (rodam sempre): leitor do arquivo raw, localizacao do
   executavel, mensagens de erro, media no tempo, montagem da ponte H. Os
   arquivos raw destes testes foram escritos a mao a partir da descricao do
   formato no manual do ngspice; nao foram capturados de uma execucao real.
2. Com o binario (pulam quando nao ha ngspice): divisor, filtro RC e ponte H
   contra a formula. Sao estes que fecham o criterio da Fase 8.
"""

import dataclasses
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from bancada.circuit import bridge, kicad, ngspice
from bancada.circuit.netlist import (
    AcSweep,
    Capacitor,
    Circuit,
    OperatingPoint,
    Transient,
    to_spice,
)
from bancada.parts import load_library
from bancada.power import battery_model, derive_motor_constants
from tests.test_parts import FIXTURES as PART_FIXTURES

FIXTURES = Path(__file__).parent / "fixtures" / "circuit"

# No job de CI que instala o ngspice, BANCADA_NGSPICE_REQUIRED=1 troca o pulo
# por falha: um job verde com estes testes pulados nao provaria nada.
NGSPICE_REQUIRED = os.environ.get("BANCADA_NGSPICE_REQUIRED") == "1"

requires_ngspice = pytest.mark.skipif(
    not ngspice.is_available() and not NGSPICE_REQUIRED,
    reason="ngspice não instalado (defina BANCADA_NGSPICE ou ponha o ngspice no PATH)",
)

# --- parte 1: sem o binario --------------------------------------------------------------

ASCII_RAW = """Title: divisor
Date: Sat Dec 19 10:00:00  2026
Plotname: Operating Point
Flags: real
No. Variables: 3
No. Points: 1
Variables:
\t0\tv(vin)\tvoltage
\t1\tv(vout)\tvoltage
\t2\ti(v1)\tcurrent
Values:
 0\t5.000000000000000e+00
\t1.598639455782313e+00
\t-3.401360544217687e-04

Title: divisor
Date: Sat Dec 19 10:00:00  2026
Plotname: AC Analysis
Flags: complex
No. Variables: 2
No. Points: 2
Variables:
\t0\tfrequency\tfrequency grid=3
\t1\tout\tvoltage
Values:
 0\t1.000000000000000e+01,0.000000000000000e+00
\t9.999000000000000e-01,-1.000000000000000e-02

 1\t1.000000000000000e+02,0.000000000000000e+00
\t9.900000000000000e-01,-9.900000000000000e-02

"""


def test_parse_ascii_raw_with_two_analyses():
    op, ac = ngspice.parse_raw(ASCII_RAW.encode())
    assert op.name == "Operating Point"
    assert op.names == ("v(vin)", "v(vout)", "i(v1)")
    assert op.vector("v(vout)")[0] == pytest.approx(5 * 4700 / 14700)
    # Nomes sem distincao de maiusculas, e nas duas escritas de corrente.
    assert op.vector("V(VOUT)") is op.vector("vout")
    assert op.vector("v1#branch")[0] == pytest.approx(-5 / 14700)
    assert ac.is_complex
    # "out" sem v() vira "v(out)".
    assert ac.names == ("frequency", "v(out)")
    assert ac.scale.real.tolist() == [10.0, 100.0]
    assert ac.vector("v(out)")[1] == pytest.approx(0.99 - 0.099j)


def test_parse_binary_raw():
    time = np.array([0.0, 1e-3, 3e-3])
    v = np.array([0.0, 0.5, 0.9])
    header = (
        "Title: rc\nDate: hoje\nPlotname: Transient Analysis\nFlags: real\n"
        "No. Variables: 2\nNo. Points: 3\nVariables:\n"
        "\t0\ttime\ttime\n\t1\tv(saida)\tvoltage\nBinary:\n"
    )
    body = np.column_stack([time, v]).astype("<f8").tobytes()
    # Duas analises coladas, como o ngspice grava.
    (first, second) = ngspice.parse_raw(header.encode() + body + header.encode() + body)
    assert first.name == "Transient Analysis"
    assert not first.is_complex
    assert first.vector("time").tolist() == time.tolist()
    assert second.vector("v(saida)").tolist() == v.tolist()


def test_parse_raw_errors():
    with pytest.raises(ngspice.NgspiceError, match="formato desconhecido"):
        ngspice.parse_raw(b"isto nao e um arquivo raw\n")
    truncated = (
        b"Plotname: Transient Analysis\nFlags: real\nNo. Variables: 1\nNo. Points: 4\n"
        b"Variables:\n\t0\ttime\ttime\nBinary:\n" + b"\x00" * 8
    )
    with pytest.raises(ngspice.NgspiceError, match="truncado"):
        ngspice.parse_raw(truncated)
    (plot,) = ngspice.parse_raw(ASCII_RAW.split("\n\nTitle")[0].encode())
    with pytest.raises(ngspice.NgspiceError, match="não tem o vetor"):
        plot.vector("v(nao_existe)")


def test_mean_over_window_weights_by_time():
    # Onda quadrada: 1 durante 0,25 s, 0 durante 0,75 s, com pontos mal espacados.
    # A media no tempo e 0,25; a media aritmetica dos pontos seria 0,6.
    edge = 1e-9
    t = np.array([0.0, 0.1, 0.2, 0.25, 0.25 + edge, 1.0, 1.0 + edge, 1.25, 1.25 + edge, 2.0])
    v = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0])
    assert ngspice.mean_over_window(t, v, 0.0, 2.0) == pytest.approx(0.25, abs=1e-6)
    assert np.mean(v) == pytest.approx(0.6)
    # Janela com extremos entre dois pontos: reta de 0 a 2 em [0, 2], media em [0,5; 1,5] = 1.
    assert ngspice.mean_over_window(np.array([0.0, 2.0]), np.array([0.0, 2.0]), 0.5, 1.5) == 1.0
    with pytest.raises(ngspice.NgspiceError, match="fora do intervalo"):
        ngspice.mean_over_window(t, v, 0.0, 3.0)


def test_not_found_message_is_clear(tmp_path):
    with pytest.raises(ngspice.NgspiceNotFound, match="ngspice não encontrado") as info:
        ngspice.settings_from_env({"PATH": str(tmp_path)})
    assert "BANCADA_NGSPICE" in str(info.value)
    missing = str(tmp_path / "nao_existe" / "ngspice")
    with pytest.raises(ngspice.NgspiceNotFound, match="que não existe"):
        ngspice.settings_from_env({"PATH": str(tmp_path), "BANCADA_NGSPICE": missing})


def test_settings_from_env(tmp_path):
    fake = tmp_path / "ngspice-falso"
    fake.write_text("", encoding="utf-8")
    env = {"PATH": "", "BANCADA_NGSPICE": str(fake)}
    assert ngspice.settings_from_env(env) == ngspice.NgspiceSettings(fake, 60.0)
    env["BANCADA_NGSPICE_TIMEOUT_S"] = "2.5"
    assert ngspice.settings_from_env(env).timeout_s == 2.5
    for bad in ("zero", "0", "-1"):
        env["BANCADA_NGSPICE_TIMEOUT_S"] = bad
        with pytest.raises(ngspice.NgspiceError, match="maior que zero"):
            ngspice.settings_from_env(env)


def test_batch_command():
    assert ngspice.batch_command(Path("ngspice"), "c.cir", "s.raw", "s.log") == [
        "ngspice",
        "-b",
        "-r",
        "s.raw",
        "-o",
        "s.log",
        "c.cir",
    ]


def _fake_run(returncode: int, raw: bytes | None, log: str = ""):
    """Um `subprocess.run` de mentira: confere o que a ponte entrega ao ngspice
    e grava os arquivos que o ngspice gravaria."""
    seen = {}

    def run(command, cwd, timeout, **_kwargs):
        seen["command"] = command
        seen["netlist"] = (Path(cwd) / command[-1]).read_text(encoding="ascii")
        seen["timeout"] = timeout
        if raw is not None:
            (Path(cwd) / command[3]).write_bytes(raw)
        (Path(cwd) / command[5]).write_text(log, encoding="utf-8")
        return subprocess.CompletedProcess(command, returncode, b"", b"")

    return run, seen


def test_run_plumbing_with_a_fake_process(monkeypatch):
    fake, seen = _fake_run(0, ASCII_RAW.encode(), log="ok\n")
    monkeypatch.setattr(ngspice.subprocess, "run", fake)
    settings = ngspice.NgspiceSettings(Path("ngspice-falso"), 7.0)
    result = ngspice.run("titulo\nR1 a 0 1\n.end\n", settings)
    assert seen["netlist"] == "titulo\nR1 a 0 1\n.end\n"
    assert seen["command"][1:] == ["-b", "-r", "saida.raw", "-o", "saida.log", "circuito.cir"]
    assert seen["timeout"] == 7.0
    assert result.log == "ok\n"
    assert result.plot("operating").vector("v(vout)")[0] == pytest.approx(1.5986394557823)
    with pytest.raises(ngspice.NgspiceError, match="não devolveu a análise"):
        result.plot("transient")


def test_run_reports_failure_with_the_log(monkeypatch):
    settings = ngspice.NgspiceSettings(Path("ngspice-falso"), 7.0)
    fake, _ = _fake_run(1, None, log="Error: no such device\n")
    monkeypatch.setattr(ngspice.subprocess, "run", fake)
    with pytest.raises(ngspice.NgspiceError, match="no such device"):
        ngspice.run("t\n.end\n", settings)

    def slow(command, timeout, **_kwargs):
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(ngspice.subprocess, "run", slow)
    with pytest.raises(ngspice.NgspiceError, match="tempo limite de 7 s"):
        ngspice.run("t\n.end\n", settings)

    def missing(command, **_kwargs):
        raise FileNotFoundError(command[0])

    monkeypatch.setattr(ngspice.subprocess, "run", missing)
    with pytest.raises(ngspice.NgspiceNotFound, match="não foi possível executar"):
        ngspice.run("t\n.end\n", settings)


# Ponto de operacao da ponte H: numeros inventados para dar contas redondas.
# Rt = 2,0 + 0,4 = 2,4 ohm; L / Rt = 1 ms = 20 periodos de 50 us.
BRIDGE = bridge.HBridgeCase(
    voc=12.0,
    battery_resistance=0.1,
    motor_resistance=2.0,
    ke=0.5,
    omega=10.0,
    driver_on_resistance=0.4,
    duty=0.7,
    pwm_frequency=20e3,
    motor_inductance=2.4e-3,
    bus_capacitance=4.7e-3,
)


def test_regime_reference_is_the_power_module_formula():
    # A formula de src/bancada/power/bus.py, escrita de novo aqui:
    #   V_bus = [Voc + R_int * d * Ke * w / Rt] / [1 + R_int * d^2 / Rt]
    #   I     = (d * V_bus - Ke * w) / Rt          I_bat = d * I
    d, rt, back = 0.7, 2.4, 0.5 * 10.0
    v_bus = (12.0 + 0.1 * d * back / rt) / (1 + 0.1 * d**2 / rt)
    current = (d * v_bus - back) / rt
    ref = bridge.regime_reference(BRIDGE)
    assert ref.bus_voltage == pytest.approx(v_bus)
    assert ref.motor_current == pytest.approx(current)
    assert ref.battery_current == pytest.approx(d * current)


def test_regime_reference_conserves_energy():
    # Conferencia independente da formula fechada: a potencia que sai da bateria
    # ideal tem que ser a perda nas resistencias mais a potencia mecanica Ke w I.
    ref = bridge.regime_reference(BRIDGE)
    i, i_bat = ref.motor_current, ref.battery_current
    losses = 0.1 * i_bat**2 + (2.0 + 0.4) * i**2
    assert 12.0 * i_bat == pytest.approx(losses + 0.5 * 10.0 * i, rel=1e-12)
    # E a queda na bateria e a resistencia interna vezes a corrente dela.
    assert ref.bus_voltage == pytest.approx(12.0 - 0.1 * i_bat, rel=1e-12)


def test_h_bridge_netlist_text():
    lines = to_spice(bridge.h_bridge_circuit(BRIDGE)).splitlines()
    assert "Vbat batp 0 DC 12" in lines
    assert "Rint batx bus 0.1" in lines
    assert "Cbus bus 0 0.0047" in lines
    # Duty 0,7 em 50 us com bordas de 50 ns: largura = 35 us - 50 ns.
    assert "Vpwm pwm 0 PULSE(0 1 0 5e-08 5e-08 3.495e-05 5e-05)" in lines
    # Quatro chaves, cada uma com metade de on_resistance (0,4 ohm no total).
    assert [line for line in lines if line.startswith("S")] == [
        "SHa bus a pwm 0 chave",
        "SLa a 0 von pwm chave",
        "SHb bus b 0 von chave",
        "SLb b 0 von 0 chave",
    ]
    assert ".model chave SW(VT=0.5 VH=0 RON=0.2 ROFF=1000000)" in lines
    assert "Vemf m3 b DC 5" in lines
    assert ".save i(Vim) i(Vib) v(bus)" in lines
    # Espera 10 * (1 ms + 0,47 ms) = 294 periodos e mede 20: fim em 314 periodos.
    assert ".tran 2.5e-07 0.0157 0 2.5e-07" in lines


def test_h_bridge_negative_duty_swaps_the_legs():
    reverse = dataclasses.replace(BRIDGE, duty=-0.7)
    lines = to_spice(bridge.h_bridge_circuit(reverse)).splitlines()
    assert "SHb bus b pwm 0 chave" in lines
    assert "SLa a 0 von 0 chave" in lines


def test_h_bridge_duty_limits():
    full = to_spice(bridge.h_bridge_circuit(dataclasses.replace(BRIDGE, duty=1.0)))
    assert "Vpwm pwm 0 DC 1" in full.splitlines()
    with pytest.raises(ValueError, match="perto demais"):
        bridge.h_bridge_circuit(dataclasses.replace(BRIDGE, duty=0.9995))
    with pytest.raises(ValueError, match="fora de"):
        bridge.h_bridge_circuit(dataclasses.replace(BRIDGE, duty=1.2))


# --- parte 2: com o ngspice de verdade -----------------------------------------------------


def test_ngspice_is_there_when_required():
    if NGSPICE_REQUIRED:
        assert ngspice.is_available(), "BANCADA_NGSPICE_REQUIRED=1 e não há ngspice"


def _fixture_circuit(name: str) -> Circuit:
    text = (FIXTURES / name).read_text(encoding="utf-8")
    conversion = kicad.to_circuit(kicad.read_netlist(text), title=name)
    assert conversion.not_simulated == ()
    return conversion.circuit


@requires_ngspice
def test_divider_matches_formula():
    # Divisor resistivo: Vout = Vin * R2 / (R1 + R2) (lei de Ohm e de Kirchhoff).
    circuit = dataclasses.replace(_fixture_circuit("divisor.net"), analyses=(OperatingPoint(),))
    plot = ngspice.run(to_spice(circuit)).plot("operating")
    vin, r1, r2 = 5.0, 10e3, 4.7e3
    # Circuito linear em corrente continua: o ngspice resolve um sistema linear,
    # entao a folga e so de arredondamento.
    assert plot.vector("v(vout)")[0] == pytest.approx(vin * r2 / (r1 + r2), rel=1e-6)
    # Corrente da fonte: entra pelo positivo quando negativa (convencao do SPICE).
    assert plot.vector("i(V1)")[0] == pytest.approx(-vin / (r1 + r2), rel=1e-6)


@requires_ngspice
def test_rc_step_response_matches_exponential():
    # Resposta ao degrau do RC: v(t) = V * (1 - exp(-t / (R * C))), solucao da
    # EDO de primeira ordem R * C * dv/dt + v = V com v(0) = 0.
    r, c, v = 1e3, 100e-9, 1.0
    tau = r * c
    base = _fixture_circuit("filtro_rc.net")
    # Capacitor descarregado em t = 0 e a fonte ja ligada: UIC da o degrau.
    components = tuple(
        dataclasses.replace(x, initial_voltage=0.0) if isinstance(x, Capacitor) else x
        for x in base.components
    )
    tran = Transient(step=tau / 100, stop=5 * tau, max_step=tau / 100, use_initial_conditions=True)
    circuit = dataclasses.replace(base, components=components, analyses=(tran,))
    plot = ngspice.run(to_spice(circuit)).plot("transient")
    t = plot.vector("time").real
    got = plot.vector("v(saida)").real
    assert t[-1] == pytest.approx(5 * tau, rel=1e-6)
    expected = v * (1 - np.exp(-t / tau))
    # Folga de 0,2% de V: o ngspice integra por trapezio com tolerancia relativa
    # padrao de 0,1% (RELTOL) e passo de tau / 100.
    assert np.max(np.abs(got - expected)) < 2e-3 * v
    # Em t = tau a saida vale 1 - 1/e = 63,2% de V.
    assert np.interp(tau, t, got) == pytest.approx(v * (1 - math.exp(-1)), abs=2e-3)


@requires_ngspice
def test_rc_cutoff_frequency_matches_formula():
    # Passa-baixa RC: H(f) = 1 / (1 + j * f / fc), com fc = 1 / (2 * pi * R * C).
    r, c = 1e3, 100e-9
    fc = 1 / (2 * math.pi * r * c)
    sweep = AcSweep(points_per_decade=50, start_frequency=fc / 100, stop_frequency=fc * 100)
    circuit = dataclasses.replace(_fixture_circuit("filtro_rc.net"), analyses=(sweep,))
    plot = ngspice.run(to_spice(circuit)).plot("ac")
    f = plot.vector("frequency").real
    h = plot.vector("v(saida)")  # a fonte tem AC 1, entao v(saida) ja e H
    # Analise AC e um sistema linear por frequencia: folga so de arredondamento.
    np.testing.assert_allclose(h, 1 / (1 + 1j * f / fc), rtol=1e-6, atol=1e-9)
    # Frequencia de corte medida: onde |H| cruza 1 / raiz(2) (-3 dB), interpolando
    # em log(f) entre os pontos da varredura (50 por decada; folga de 0,2%).
    gain = np.abs(h)
    measured = math.exp(np.interp(-1 / math.sqrt(2), -gain, np.log(f)))
    assert measured == pytest.approx(fc, rel=2e-3)


# Folga da ponte H contra o modelo de regime: 2%. De onde vem: o circuito e
# linear por trechos e a media da malha e exata; sobram
#   - o instante em que a chave troca dentro da borda do PWM (borda de 0,1% do
#     periodo; um erro de 0,001 no duty muda a corrente em 0,001 * Voc / Rt =
#     5 mA, 0,4% da menor corrente destes casos);
#   - a tolerancia relativa padrao do ngspice (RELTOL, 0,1% por passo);
#   - a fuga das chaves abertas e a ondulacao da corrente (1e-5 cada, com
#     L / Rt de 20 periodos; conferido com um integrador a parte).
# A folga nao foi calibrada contra uma execucao real do ngspice.
# Com R_int de 0,1 ohm a corrente do motor nao separa o termo d^2 * R_int do
# solve_bus de um d * R_int (0,85% de diferenca, menor que a folga). Quem separa
# e a corrente da bateria (abaixo) e o teste com R_int de 1 ohm no fim do arquivo.
BRIDGE_TOLERANCE = 0.02


@requires_ngspice
@pytest.mark.parametrize(
    "changes",
    [
        {},  # duty 0,7 a 10 rad/s
        {"duty": 0.3, "omega": 0.0},  # motor travado
        {"duty": -0.6, "omega": -4.0},  # sentido contrario
        {"fixed_current": 0.5},  # com consumo fixo dos eletronicos
        {"battery_resistance": 0.0},  # bateria ideal
        {"duty": 1.0},  # sem chaveamento
    ],
)
def test_h_bridge_matches_power_regime_model(changes):
    # Formula conferida (src/bancada/power/bus.py, solve_bus):
    #   d * V_bus = (R_motor + R_driver) * I + Ke * w
    #   V_bus     = Voc - R_int * (I_fixa + d * I)
    case = dataclasses.replace(BRIDGE, **changes)
    expected = bridge.regime_reference(case)
    got = bridge.simulate_h_bridge(case)
    assert got.motor_current == pytest.approx(expected.motor_current, rel=BRIDGE_TOLERANCE)
    # A corrente da bateria e d * I, e nao I: e este numero que separa as duas
    # contas (com duty 0,7 a diferenca seria de 30%).
    assert got.battery_current == pytest.approx(expected.battery_current, rel=BRIDGE_TOLERANCE)
    # Tensao do barramento: compara-se a queda (Voc - V_bus), nao V_bus. A queda
    # e de 0,1 V em 12 V; uma folga relativa sobre V_bus deixaria passar qualquer erro.
    expected_sag = case.voc - expected.bus_voltage
    assert case.voc - got.bus_voltage == pytest.approx(expected_sag, rel=BRIDGE_TOLERANCE, abs=1e-4)


@requires_ngspice
def test_h_bridge_with_fixture_parts_matches_power_regime_model():
    # Os mesmos numeros que o laco de simulacao usa, tirados das pecas ficticias:
    # on_resistance do driver (0,3 ohm, lado alto + lado baixo), R e Ke do motor,
    # Voc e R_int da bateria.
    parts = load_library(PART_FIXTURES).parts
    motor = derive_motor_constants(parts["teste.motor-ficticio"])
    battery = battery_model(parts["teste.bateria-ficticia"])
    driver = parts["teste.driver-ficticio"]
    rt = motor.resistance + driver.on_resistance.si
    case = bridge.HBridgeCase(
        voc=battery.voc(0.0),
        battery_resistance=battery.internal_resistance,
        motor_resistance=motor.resistance,
        ke=motor.ke,
        omega=5.0,
        driver_on_resistance=driver.on_resistance.si,
        duty=0.8,
        pwm_frequency=20e3,
        # Indutancia e capacitor nao sao da peca: escolhidos para L / Rt = 20
        # periodos e R_int * C = 20 periodos (hipoteses do modelo de regime).
        motor_inductance=rt * 1e-3,
        bus_capacitance=1e-3 / battery.internal_resistance,
    )
    expected = bridge.regime_reference(case)
    got = bridge.simulate_h_bridge(case)
    assert got.motor_current == pytest.approx(expected.motor_current, rel=BRIDGE_TOLERANCE)
    assert got.battery_current == pytest.approx(expected.battery_current, rel=BRIDGE_TOLERANCE)


@requires_ngspice
def test_h_bridge_without_bus_capacitor_shows_the_model_limit():
    # Sem capacitor no barramento a hipotese de V_bus constante do solve_bus cai:
    # a media passa a ser (d * Voc - Ke * w) / (Rt + d * R_int). Com R_int de
    # 1 ohm a diferenca para o solve_bus e de 8,6%, bem acima da folga de 2%.
    case = dataclasses.replace(
        BRIDGE, duty=0.5, omega=2.0, battery_resistance=1.0, bus_capacitance=0.0
    )
    without_capacitor = bridge.mean_current_without_bus_capacitor(case)
    regime = bridge.regime_reference(case).motor_current
    assert without_capacitor == pytest.approx((0.5 * 12.0 - 1.0) / (2.4 + 0.5 * 1.0))
    assert abs(regime - without_capacitor) / regime > 0.08
    got = bridge.simulate_h_bridge(case)
    assert got.motor_current == pytest.approx(without_capacitor, rel=BRIDGE_TOLERANCE)
    # Com capacitor grande (R_int * C = 20 periodos) volta a bater com o solve_bus.
    stiff = dataclasses.replace(case, bus_capacitance=1e-3)
    assert bridge.simulate_h_bridge(stiff).motor_current == pytest.approx(
        regime, rel=BRIDGE_TOLERANCE
    )
