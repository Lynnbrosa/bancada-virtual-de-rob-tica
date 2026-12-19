"""Checagens do esquema: um teste por regra, mais o caso "sem dado" de cada uma.

Os numeros sao inventados para dar contas que se conferem a mao; a peca de
microcontrolador e a ficticia de tests/fixtures/parts.
"""

import pytest

from bancada.circuit import checks
from bancada.parts import load_library
from tests.test_parts import FIXTURES


def test_ipc2221_capacity_against_hand_calculation():
    # Trilha de 100 mil de largura por 1 mil de espessura: A = 100 mil^2.
    # Aquecimento de 10 K. Conta a mao:
    #   10^0.44   = 2,7542
    #   100^0.725 = 10^1.45 = 28,184
    #   externa: 0,048 * 2,7542 * 28,184 = 3,726 A
    #   interna: 0,024 * 2,7542 * 28,184 = 1,863 A
    width, thickness = 100 * checks.MIL_M, 1 * checks.MIL_M
    external = checks.ipc2221_current_capacity(width, thickness, 10.0, "externa")
    internal = checks.ipc2221_current_capacity(width, thickness, 10.0, "interna")
    assert external == pytest.approx(3.726, rel=1e-3)
    assert internal == pytest.approx(1.863, rel=1e-3)
    assert internal == pytest.approx(external / 2)


def test_rule_trace_current():
    width, thickness = 100 * checks.MIL_M, 1 * checks.MIL_M
    segments = [
        checks.TraceSegment("motor_a", width, thickness, "externa", current=3.0),
        checks.TraceSegment("motor_b", width, thickness, "interna", current=-3.0),
    ]
    ok, bad = checks.check_trace_current(segments, temperature_rise=10.0)
    assert (ok.rule, ok.component, ok.status) == ("corrente_de_trilha", "motor_a", checks.OK)
    assert ok.value == 3.0
    assert ok.limit == pytest.approx(3.726, rel=1e-3)
    assert ok.margin == pytest.approx((3.726 - 3.0) / 3.726, rel=1e-3)
    # A mesma corrente (o sinal nao importa) em camada interna passa do limite.
    assert bad.status == checks.VIOLATED
    assert bad.value == 3.0
    assert bad.limit == pytest.approx(1.863, rel=1e-3)
    assert bad.margin == pytest.approx((1.863 - 3.0) / 1.863, rel=1e-3)
    assert "acima do limite" in bad.message


def test_rule_trace_current_warns_outside_the_standard_range():
    segment = checks.TraceSegment("barra", 0.02, 70e-6, "externa", current=1.0)  # 787 mil
    (finding,) = checks.check_trace_current([segment], temperature_rise=10.0)
    assert "extrapolada" in finding.message


def test_rule_dissipation():
    items = [
        # Resistor de 10 ohm com 1 V: P = V^2 / R = 0,1 W, num componente de 0,25 W.
        checks.Dissipation("R1", power=1.0**2 / 10.0, rated_power=0.25),
        # O mesmo resistor com 2 V: 0,4 W.
        checks.Dissipation("R2", power=2.0**2 / 10.0, rated_power=0.25),
        checks.Dissipation("R3", power=0.1, rated_power=None),
    ]
    ok, bad, unknown = checks.check_dissipation(items)
    assert (ok.status, ok.value, ok.limit) == (checks.OK, pytest.approx(0.1), 0.25)
    assert ok.margin == pytest.approx(0.6)
    assert (bad.status, bad.component) == (checks.VIOLATED, "R2")
    assert bad.margin == pytest.approx(-0.6)
    # Sem potencia nominal a regra nao aprova.
    assert unknown.status == checks.NO_DATA
    assert not unknown.ok
    assert unknown.limit is None


def test_rule_mcu_pin_current():
    mcu = load_library(FIXTURES).parts["teste.microcontroller-ficticio"]
    # A peca ficticia da 1 A por pino e 1 A no total.
    assert mcu.pin_current_max.si == 1.0
    assert mcu.total_pin_current_max.si == 1.0
    findings = checks.check_mcu_pin_current("mcu", mcu, {"gpio1": 0.6, "gpio2": -0.6, "gpio3": 1.5})
    by_name = {f.component: f for f in findings}
    assert by_name["mcu.gpio1"].status == checks.OK
    assert by_name["mcu.gpio1"].margin == pytest.approx(0.4)
    assert by_name["mcu.gpio2"].status == checks.OK  # drenar conta como fornecer
    assert by_name["mcu.gpio3"].status == checks.VIOLATED
    # Soma: 0,6 + 0,6 + 1,5 = 2,7 A contra 1 A.
    total = by_name["mcu"]
    assert (total.status, total.value, total.limit) == (checks.VIOLATED, pytest.approx(2.7), 1.0)
    assert total.margin == pytest.approx(-1.7)

    # Dois pinos dentro do limite individual podem estourar a soma.
    findings = checks.check_mcu_pin_current("mcu", mcu, {"gpio1": 0.6, "gpio2": 0.6})
    assert [f.status for f in findings] == [checks.OK, checks.OK, checks.VIOLATED]


def test_rule_mcu_pin_current_without_limits_in_the_part():
    mcu = load_library(FIXTURES).parts["teste.microcontroller-ficticio"]
    bare = mcu.model_copy(update={"pin_current_max": None, "total_pin_current_max": None})
    findings = checks.check_mcu_pin_current("mcu", bare, {"gpio1": 0.001})
    assert [f.status for f in findings] == [checks.NO_DATA, checks.NO_DATA]
    assert "pin_current_max" in findings[0].message


def test_rule_logic_levels():
    # Saida de 3,3 V (VOH 2,4 V, VOL 0,4 V) numa entrada de 5 V que pede
    # VIH 3,5 V e VIL 1,5 V: o nivel alto nao chega.
    out_3v3 = checks.LogicOutput("mcu.gpio1", voh_min=2.4, vol_max=0.4, high_max=3.3)
    in_5v = checks.LogicInput("driver.in1", vih_min=3.5, vil_max=1.5, max_voltage=5.5)
    high, low, over = checks.check_logic_levels([(out_3v3, in_5v)])
    assert (high.rule, high.component) == ("nivel_logico", "mcu.gpio1 -> driver.in1")
    assert (high.status, high.value, high.limit) == (checks.VIOLATED, 2.4, 3.5)
    assert high.margin == pytest.approx((2.4 - 3.5) / 3.5)
    assert (low.status, low.value, low.limit) == (checks.OK, 0.4, 1.5)
    assert low.margin == pytest.approx((1.5 - 0.4) / 1.5)
    assert over.status == checks.OK

    # Saida de 5 V numa entrada de 3,3 V que aguenta 3,6 V: os niveis fecham,
    # mas a tensao passa do que o pino aguenta.
    out_5v = checks.LogicOutput("sensor.out", voh_min=4.4, vol_max=0.1, high_max=5.0)
    in_3v3 = checks.LogicInput("mcu.gpio2", vih_min=2.0, vil_max=0.8, max_voltage=3.6)
    high, low, over = checks.check_logic_levels([(out_5v, in_3v3)])
    assert (high.status, low.status, over.status) == (checks.OK, checks.OK, checks.VIOLATED)
    assert over.margin == pytest.approx((3.6 - 5.0) / 3.6)


def test_rule_logic_levels_without_thresholds():
    out = checks.LogicOutput("a.x", voh_min=None, vol_max=None)
    inp = checks.LogicInput("b.y", vih_min=2.0, vil_max=0.8)
    findings = checks.check_logic_levels([(out, inp)])
    assert [f.status for f in findings] == [checks.NO_DATA] * 3
