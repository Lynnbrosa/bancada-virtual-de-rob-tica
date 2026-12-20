"""Eletronica (Fase 8): netlist propria, ponte para o ngspice, leitor da netlist
do KiCad, checagens do esquema, esquema inicial a partir do robo e a ponte H de
conferencia do modelo de `bancada.power`.

Cada submodulo e importado pelo nome (`from bancada.circuit import netlist`);
aqui ficam so os nomes mais usados.
"""

from bancada.circuit.checks import (
    Finding,
    check_dissipation,
    check_logic_levels,
    check_mcu_pin_current,
    check_trace_current,
    ipc2221_current_capacity,
)
from bancada.circuit.kicad import KicadError, read_netlist, to_circuit
from bancada.circuit.netlist import Circuit, NetlistError, to_spice
from bancada.circuit.ngspice import NgspiceError, NgspiceNotFound, NgspiceResult, run

__all__ = [
    "Circuit",
    "Finding",
    "KicadError",
    "NetlistError",
    "NgspiceError",
    "NgspiceNotFound",
    "NgspiceResult",
    "check_dissipation",
    "check_logic_levels",
    "check_mcu_pin_current",
    "check_trace_current",
    "ipc2221_current_capacity",
    "read_netlist",
    "run",
    "to_circuit",
    "to_spice",
]
