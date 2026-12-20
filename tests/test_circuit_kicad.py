"""Leitor da netlist do KiCad nas fixtures de tests/fixtures/circuit.

As tres fixtures foram escritas a mao no formato .net do KiCad; nao sairam de um
KiCad de verdade (nao ha KiCad nesta maquina nem no CI).
"""

from pathlib import Path

import pytest

from bancada.circuit import kicad
from bancada.circuit.netlist import Capacitor, Resistor, VoltageSource, to_spice

FIXTURES = Path(__file__).parent / "fixtures" / "circuit"


def _load(name: str) -> kicad.KicadNetlist:
    return kicad.read_netlist((FIXTURES / name).read_text(encoding="utf-8"))


def test_sexp_parser_atoms_strings_and_nesting():
    tree = kicad.parse_sexp('(a (b "texto com (parenteses) e \\"aspas\\"") (c) solto 12)')
    assert tree == ["a", ["b", 'texto com (parenteses) e "aspas"'], ["c"], "solto", "12"]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("(a (b)", "aberto sem fechar"),
        ("(a))", "fechado sem ter sido aberto"),
        ('(a "sem fim)', "aspas sem fechar"),
        ("", "vazio"),
        ("(a) (b)", "sobrando"),
    ],
)
def test_sexp_parser_errors(text, message):
    with pytest.raises(kicad.KicadError, match=message):
        kicad.parse_sexp(text)


def test_reads_components_fields_and_nets_of_the_divider():
    netlist = _load("divisor.net")
    assert [c.ref for c in netlist.components] == ["R1", "R2", "V1"]
    r1 = netlist.component("R1")
    assert r1.value == "10k"
    assert r1.footprint == "Resistor_SMD:R_0603_1608Metric"
    # Campos (fields) e propriedades (property) ficam juntos, pelo nome.
    assert r1.fields["Tolerancia"] == "1%"
    assert r1.fields["Sheetfile"] == "divisor.kicad_sch"
    # Campo sem valor, como o KiCad escreve: (field (name "Footprint")).
    assert netlist.component("V1").fields["Footprint"] == ""
    assert [(n.code, n.name) for n in netlist.nets] == [("1", "/vin"), ("2", "/vout"), ("3", "GND")]
    vin = netlist.nets[0]
    assert [(n.ref, n.pin, n.pin_function, n.pin_type) for n in vin.nodes] == [
        ("R1", "1", "", "passive"),
        ("V1", "1", "+", "passive"),
    ]
    assert netlist.net_of("R2", "2").name == "GND"


def test_divider_converts_to_spice():
    conversion = kicad.to_circuit(_load("divisor.net"), title="divisor")
    assert conversion.not_simulated == ()
    assert conversion.node_of_net == {"/vin": "vin", "/vout": "vout", "GND": "0"}
    assert conversion.circuit.components == (
        Resistor("R1", "vin", "vout", 10000.0),
        Resistor("R2", "vout", "0", 4700.0),
        VoltageSource("V1", "vin", "0", dc=5.0),
    )
    assert to_spice(conversion.circuit) == (
        "divisor\nR1 vin vout 10000\nR2 vout 0 4700\nV1 vin 0 DC 5\n.end\n"
    )


def test_rc_filter_reads_simulation_fields():
    conversion = kicad.to_circuit(_load("filtro_rc.net"))
    assert conversion.not_simulated == ()
    assert conversion.circuit.components == (
        Capacitor("C1", "saida", "0", pytest.approx(100e-9)),
        Resistor("R1", "entrada", "saida", 1000.0),
        # O valor e "VDC"; a tensao vem de Sim.Params "dc=1 ac=1".
        VoltageSource("V1", "entrada", "0", dc=1.0, ac_magnitude=1.0),
    )


def test_h_bridge_lists_what_has_no_spice_model():
    conversion = kicad.to_circuit(_load("ponte_h.net"))
    # Nada some: 9 componentes entram, 3 viram SPICE e 6 sao listados com o motivo.
    assert [c.name for c in conversion.circuit.components] == ["C1", "R1", "V1"]
    skipped = {item.ref: item.reason for item in conversion.not_simulated}
    assert set(skipped) == {"M1", "Q1", "Q2", "Q3", "Q4", "R2"}
    assert "sem modelo SPICE" in skipped["Q1"]
    assert "DNP" in skipped["R2"]  # resistor com valor que nao e numero
    # Nomes de net com caracteres que o SPICE nao aceita em nome de no.
    assert conversion.node_of_net["Net-(Q2-S)"] == "net__q2_s"
    assert conversion.node_of_net["+12V"] == "n12v"
    assert conversion.circuit.components[1] == Resistor("R1", "net__q2_s", "0", 0.1)
    assert conversion.circuit.components[0] == Capacitor("C1", "n12v", "0", pytest.approx(470e-6))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("10k", 10e3),
        ("4k7", 4.7e3),
        ("0R1", 0.1),
        ("4R7", 4.7),
        ("100", 100.0),
        ("100n", 100e-9),
        ("4.7uF", 4.7e-6),
        ("4,7 µF", 4.7e-6),
        ("1M", 1e6),  # no KiCad M e mega; em SPICE seria mili
        ("1meg", 1e6),
        ("10m", 10e-3),
        ("2.2mH", 2.2e-3),
        ("22p", 22e-12),
        ("5V", 5.0),
        ("1e3", 1000.0),
        ("10 kohm", 10e3),
    ],
)
def test_parse_value(text, expected):
    assert kicad.parse_value(text) == pytest.approx(expected)


def test_parse_value_refuses_text():
    with pytest.raises(kicad.KicadError, match="não sei ler"):
        kicad.parse_value("DNP")


def test_pulse_source_from_value_and_from_fields():
    by_value = kicad.KicadComponent("V1", "PULSE(0 5 0 1u 1u 0.5m 1m)", "", {})
    by_field = kicad.KicadComponent(
        "V2",
        "VPULSE",
        "",
        {"Sim.Type": "PULSE", "Sim.Params": "y1=0 y2=5 td=0 tr=1u tf=1u tw=0.5m per=1m"},
    )
    nets = (
        kicad.KicadNet("1", "/a", (kicad.KicadNode("V1", "1", "", ""),)),
        kicad.KicadNet("2", "/b", (kicad.KicadNode("V2", "1", "", ""),)),
        kicad.KicadNet(
            "3", "GND", (kicad.KicadNode("V1", "2", "", ""), kicad.KicadNode("V2", "2", "", ""))
        ),
    )
    circuit = kicad.to_circuit(kicad.KicadNetlist((by_value, by_field), nets)).circuit
    lines = to_spice(circuit).splitlines()
    assert lines[1] == "V1 a 0 PULSE(0 5 0 1e-06 1e-06 0.0005 0.001)"
    assert lines[2] == "V2 b 0 PULSE(0 5 0 1e-06 1e-06 0.0005 0.001)"


def test_netlist_without_ground_is_an_error():
    text = (FIXTURES / "divisor.net").read_text(encoding="utf-8").replace('"GND"', '"/retorno"')
    with pytest.raises(kicad.KicadError, match="terra"):
        kicad.to_circuit(kicad.read_netlist(text))
    # Informando o nome da net de terra, converte.
    conversion = kicad.to_circuit(kicad.read_netlist(text), ground_nets=("retorno",))
    assert conversion.node_of_net["/retorno"] == "0"


def test_component_with_unconnected_pin_is_listed():
    netlist = _load("divisor.net")
    nets = tuple(
        kicad.KicadNet(n.code, n.name, tuple(x for x in n.nodes if (x.ref, x.pin) != ("R2", "2")))
        for n in netlist.nets
    )
    conversion = kicad.to_circuit(kicad.KicadNetlist(netlist.components, nets))
    assert [(i.ref, i.reason) for i in conversion.not_simulated] == [
        ("R2", "pino 1 ou pino 2 sem ligação na netlist")
    ]


def test_file_that_is_not_a_kicad_netlist():
    with pytest.raises(kicad.KicadError, match="não é uma netlist do KiCad"):
        kicad.read_netlist('(kicad_sch (version 20231120) (generator "eeschema"))')
