"""Gerador de netlist SPICE: o texto esperado, linha a linha. Nao precisa do ngspice."""

import pytest

from bancada.circuit.netlist import (
    AcSweep,
    Capacitor,
    Circuit,
    CurrentSource,
    Diode,
    DiodeModel,
    Inductor,
    Mosfet,
    MosfetModel,
    NetlistError,
    OperatingPoint,
    Pulse,
    Resistor,
    Switch,
    SwitchModel,
    Transient,
    VoltageSource,
    number,
    to_spice,
)


def test_divider_text():
    circuit = Circuit(
        title="divisor",
        components=(
            VoltageSource("V1", "vin", "0", dc=5.0),
            Resistor("R1", "vin", "vout", 10e3),
            Resistor("R2", "vout", "0", 4.7e3),
        ),
        analyses=(OperatingPoint(),),
    )
    assert to_spice(circuit) == (
        "divisor\nV1 vin 0 DC 5\nR1 vin vout 10000\nR2 vout 0 4700\n.op\n.end\n"
    )


def test_every_component_kind_has_its_line():
    circuit = Circuit(
        title="todos os componentes",
        components=(
            VoltageSource("Vpwm", "g", "0", pulse=Pulse(0.0, 5.0, 0.0, 1e-6, 1e-6, 0.5e-3, 1e-3)),
            VoltageSource("Vac", "in", "0", dc=0.0, ac_magnitude=1.0),
            CurrentSource("I1", "in", "0", dc=0.25),
            Capacitor("C1", "in", "0", 100e-9, initial_voltage=0.0),
            Inductor("L1", "in", "a", 2.2e-3, initial_current=0.5),
            Diode("D1", "a", "k", "d1n"),
            Mosfet("M1", "k", "g", "0", "0", "nfet", width=1e-3, length=1e-6),
            Switch("S1", "k", "0", "g", "0", "chave"),
        ),
        models=(
            DiodeModel("d1n", saturation_current=1e-14, emission_coefficient=1.0),
            MosfetModel("nfet", "nmos", threshold_voltage=2.0, transconductance=0.5),
            SwitchModel("chave", on_resistance=0.1, off_resistance=1e6, threshold=2.5),
        ),
        analyses=(
            Transient(step=1e-6, stop=5e-3, max_step=1e-6, use_initial_conditions=True),
            AcSweep(points_per_decade=10, start_frequency=10.0, stop_frequency=1e5),
        ),
        saves=("v(in)", "i(Vac)"),
    )
    assert to_spice(circuit).splitlines() == [
        "todos os componentes",
        "Vpwm g 0 PULSE(0 5 0 1e-06 1e-06 0.0005 0.001)",
        "Vac in 0 DC 0 AC 1",
        "I1 in 0 DC 0.25",
        "C1 in 0 1e-07 IC=0",
        "L1 in a 0.0022 IC=0.5",
        "D1 a k d1n",
        "M1 k g 0 0 nfet W=0.001 L=1e-06",
        "S1 k 0 g 0 chave",
        ".model d1n D(IS=1e-14 N=1 RS=0)",
        ".model nfet NMOS(LEVEL=1 VTO=2 KP=0.5)",
        ".model chave SW(VT=2.5 VH=0 RON=0.1 ROFF=1000000)",
        ".save v(in) i(Vac)",
        ".tran 1e-06 0.005 0 1e-06 UIC",
        ".ac dec 10 10 100000",
        ".end",
    ]


def test_numbers_are_plain_si_without_spice_suffix():
    # Em SPICE "1M" e um mili; o gerador nunca escreve sufixo.
    assert number(1e6) == "1000000"
    assert number(4.7e-9) == "4.7e-09"
    assert number(0.1) == "0.1"


def _one(component, models=()):
    return Circuit(title="t", components=(component,), models=models)


def test_refuses_what_ngspice_would_refuse():
    with pytest.raises(NetlistError, match="terra"):
        to_spice(_one(Resistor("R1", "a", "b", 1.0)))
    with pytest.raises(NetlistError, match="começa com R"):
        to_spice(_one(Resistor("X1", "a", "0", 1.0)))
    with pytest.raises(NetlistError, match="maior que zero"):
        to_spice(_one(Resistor("R1", "a", "0", 0.0)))
    with pytest.raises(NetlistError, match="não foi declarado"):
        to_spice(_one(Diode("D1", "a", "0", "sem_modelo")))
    with pytest.raises(NetlistError, match="nó inválido"):
        to_spice(_one(Resistor("R1", "no com espaco", "0", 1.0)))
    repeated = Circuit(
        title="t", components=(Resistor("R1", "a", "0", 1.0), Resistor("r1", "a", "0", 1.0))
    )
    with pytest.raises(NetlistError, match="repetido"):
        to_spice(repeated)
