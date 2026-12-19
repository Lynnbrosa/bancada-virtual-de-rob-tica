"""Modelo pequeno de netlist e gerador do texto SPICE (dialeto do ngspice).

Tudo explicito: cada componente e um dataclass com os nos na ordem em que a
linha SPICE os escreve, e `to_spice` monta o texto linha a linha. Os valores sao
sempre em SI e escritos como numero puro ("4700", "1e-07"), nunca com sufixo:
em SPICE "M" e mili e "MEG" e mega, e essa confusao nao pode acontecer aqui.

Sintaxe das linhas: manual do ngspice, capitulos "Circuit Description",
"Circuit Elements and Models" e "Voltage and Current Sources".

Convencao de sinal de corrente em fonte de tensao (SPICE): a corrente i(Vx) e
positiva quando entra pelo no positivo e atravessa a fonte ate o no negativo.
Uma fonte de 0 V em serie com um ramo serve de amperimetro.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

GROUND = "0"

_NAME = re.compile(r"^[A-Za-z0-9_.\-+#]+$")


class NetlistError(ValueError):
    """Netlist invalida: nome ruim, valor nao positivo, falta de terra."""


def number(value: float) -> str:
    """Numero em SI, sem sufixo SPICE, com 12 algarismos significativos."""
    return format(float(value), ".12g")


@dataclass(frozen=True)
class Resistor:
    name: str  # comeca com R
    a: str
    b: str
    resistance: float  # ohm


@dataclass(frozen=True)
class Capacitor:
    name: str  # comeca com C
    a: str
    b: str
    capacitance: float  # F
    initial_voltage: float | None = None  # V; so vale com Tran(use_initial_conditions=True)


@dataclass(frozen=True)
class Inductor:
    name: str  # comeca com L
    a: str
    b: str
    inductance: float  # H
    initial_current: float | None = None  # A; so vale com Tran(use_initial_conditions=True)


@dataclass(frozen=True)
class Pulse:
    """Onda PULSE do SPICE: sai de `low`, sobe em `rise`, fica `width` em `high`,
    desce em `fall`, repete a cada `period`. Tempos em segundos."""

    low: float
    high: float
    delay: float
    rise: float
    fall: float
    width: float
    period: float


@dataclass(frozen=True)
class VoltageSource:
    name: str  # comeca com V
    positive: str
    negative: str
    dc: float = 0.0  # V
    pulse: Pulse | None = None
    ac_magnitude: float | None = None  # V, para a analise AC


@dataclass(frozen=True)
class CurrentSource:
    """Corrente `dc` flui do no `positive` para o no `negative` por dentro da
    fonte (convencao do SPICE): ela tira corrente de `positive`."""

    name: str  # comeca com I
    positive: str
    negative: str
    dc: float = 0.0  # A
    pulse: Pulse | None = None


@dataclass(frozen=True)
class DiodeModel:
    """Diodo de Shockley: I = Is * (exp(V / (n * Vt)) - 1), com resistencia serie."""

    name: str
    saturation_current: float  # A (IS)
    emission_coefficient: float = 1.0  # N
    series_resistance: float = 0.0  # ohm (RS)


@dataclass(frozen=True)
class Diode:
    name: str  # comeca com D
    anode: str
    cathode: str
    model: str


@dataclass(frozen=True)
class MosfetModel:
    """MOSFET nivel 1 (Shichman-Hodges): so limiar e transcondutancia.
    Na saturacao: Id = (KP / 2) * (W / L) * (Vgs - VTO)^2."""

    name: str
    polarity: str  # "nmos" ou "pmos"
    threshold_voltage: float  # V (VTO)
    transconductance: float  # A/V^2 (KP)


@dataclass(frozen=True)
class Mosfet:
    name: str  # comeca com M
    drain: str
    gate: str
    source: str
    bulk: str
    model: str
    width: float | None = None  # m
    length: float | None = None  # m


@dataclass(frozen=True)
class SwitchModel:
    """Chave controlada por tensao: conduz (`on_resistance`) quando a tensao de
    controle passa de `threshold`; abaixo disso vale `off_resistance`."""

    name: str
    on_resistance: float  # ohm (RON)
    off_resistance: float  # ohm (ROFF)
    threshold: float  # V (VT)
    hysteresis: float = 0.0  # V (VH)


@dataclass(frozen=True)
class Switch:
    """Chave entre `a` e `b`, controlada por v(control_positive) - v(control_negative)."""

    name: str  # comeca com S
    a: str
    b: str
    control_positive: str
    control_negative: str
    model: str


@dataclass(frozen=True)
class OperatingPoint:
    """Ponto de operacao em corrente continua (.op)."""


@dataclass(frozen=True)
class Transient:
    """Analise no tempo (.tran). `max_step` limita o passo interno do ngspice."""

    step: float  # s
    stop: float  # s
    start: float = 0.0  # s; a saida comeca aqui
    max_step: float | None = None  # s
    use_initial_conditions: bool = False  # UIC: parte das condicoes iniciais dadas


@dataclass(frozen=True)
class AcSweep:
    """Varredura em frequencia por decada (.ac dec)."""

    points_per_decade: int
    start_frequency: float  # Hz
    stop_frequency: float  # Hz


Component = (
    Resistor | Capacitor | Inductor | VoltageSource | CurrentSource | Diode | Mosfet | Switch
)
Model = DiodeModel | MosfetModel | SwitchModel
Analysis = OperatingPoint | Transient | AcSweep

_PREFIX = {
    Resistor: "R",
    Capacitor: "C",
    Inductor: "L",
    VoltageSource: "V",
    CurrentSource: "I",
    Diode: "D",
    Mosfet: "M",
    Switch: "S",
}


@dataclass(frozen=True)
class Circuit:
    title: str
    components: tuple[Component, ...]
    models: tuple[Model, ...] = ()
    analyses: tuple[Analysis, ...] = ()
    # Vetores a gravar, na escrita do SPICE: "v(no)" ou "i(Vfonte)". Vazio grava tudo.
    saves: tuple[str, ...] = field(default=())


def nodes_of(component: Component) -> tuple[str, ...]:
    """Os nos do componente, na ordem da linha SPICE."""
    if isinstance(component, Resistor | Capacitor | Inductor):
        return (component.a, component.b)
    if isinstance(component, VoltageSource | CurrentSource):
        return (component.positive, component.negative)
    if isinstance(component, Diode):
        return (component.anode, component.cathode)
    if isinstance(component, Mosfet):
        return (component.drain, component.gate, component.source, component.bulk)
    return (component.a, component.b, component.control_positive, component.control_negative)


def _positive(component: Component, what: str, value: float) -> None:
    if not value > 0:
        raise NetlistError(f"{component.name}: {what} tem que ser maior que zero (veio {value})")


def _pulse(p: Pulse) -> str:
    values = (p.low, p.high, p.delay, p.rise, p.fall, p.width, p.period)
    return "PULSE(" + " ".join(number(v) for v in values) + ")"


def _source_line(component: VoltageSource | CurrentSource) -> str:
    parts = [component.name, component.positive, component.negative]
    if component.pulse is not None:
        parts.append(_pulse(component.pulse))
    else:
        parts.append(f"DC {number(component.dc)}")
    if isinstance(component, VoltageSource) and component.ac_magnitude is not None:
        parts.append(f"AC {number(component.ac_magnitude)}")
    return " ".join(parts)


def _component_line(c: Component) -> str:
    if isinstance(c, Resistor):
        _positive(c, "a resistência", c.resistance)
        return f"{c.name} {c.a} {c.b} {number(c.resistance)}"
    if isinstance(c, Capacitor):
        _positive(c, "a capacitância", c.capacitance)
        ic = "" if c.initial_voltage is None else f" IC={number(c.initial_voltage)}"
        return f"{c.name} {c.a} {c.b} {number(c.capacitance)}{ic}"
    if isinstance(c, Inductor):
        _positive(c, "a indutância", c.inductance)
        ic = "" if c.initial_current is None else f" IC={number(c.initial_current)}"
        return f"{c.name} {c.a} {c.b} {number(c.inductance)}{ic}"
    if isinstance(c, VoltageSource | CurrentSource):
        return _source_line(c)
    if isinstance(c, Diode):
        return f"{c.name} {c.anode} {c.cathode} {c.model}"
    if isinstance(c, Mosfet):
        line = f"{c.name} {c.drain} {c.gate} {c.source} {c.bulk} {c.model}"
        if c.width is not None:
            line += f" W={number(c.width)}"
        if c.length is not None:
            line += f" L={number(c.length)}"
        return line
    return f"{c.name} {c.a} {c.b} {c.control_positive} {c.control_negative} {c.model}"


def _model_line(m: Model) -> str:
    if isinstance(m, DiodeModel):
        return (
            f".model {m.name} D(IS={number(m.saturation_current)} "
            f"N={number(m.emission_coefficient)} RS={number(m.series_resistance)})"
        )
    if isinstance(m, MosfetModel):
        if m.polarity not in ("nmos", "pmos"):
            raise NetlistError(f"modelo {m.name}: polarity tem que ser 'nmos' ou 'pmos'")
        return (
            f".model {m.name} {m.polarity.upper()}(LEVEL=1 VTO={number(m.threshold_voltage)} "
            f"KP={number(m.transconductance)})"
        )
    if not m.off_resistance > m.on_resistance > 0:
        raise NetlistError(f"modelo {m.name}: exige off_resistance > on_resistance > 0")
    return (
        f".model {m.name} SW(VT={number(m.threshold)} VH={number(m.hysteresis)} "
        f"RON={number(m.on_resistance)} ROFF={number(m.off_resistance)})"
    )


def _analysis_line(a: Analysis) -> str:
    if isinstance(a, OperatingPoint):
        return ".op"
    if isinstance(a, Transient):
        if not (a.step > 0 and a.stop > a.start >= 0):
            raise NetlistError("análise no tempo: exige step > 0 e stop > start >= 0")
        line = f".tran {number(a.step)} {number(a.stop)}"
        if a.start != 0.0 or a.max_step is not None:
            line += f" {number(a.start)}"
        if a.max_step is not None:
            line += f" {number(a.max_step)}"
        if a.use_initial_conditions:
            line += " UIC"
        return line
    if not (a.points_per_decade >= 1 and a.stop_frequency > a.start_frequency > 0):
        raise NetlistError("varredura AC: exige pontos >= 1 e stop > start > 0")
    return f".ac dec {a.points_per_decade} {number(a.start_frequency)} {number(a.stop_frequency)}"


def validate(circuit: Circuit) -> None:
    """Recusa o que o ngspice recusaria de forma menos clara."""
    if "\n" in circuit.title or not circuit.title.strip():
        raise NetlistError("o título do circuito tem que ser uma linha de texto não vazia")
    seen: set[str] = set()
    has_ground = False
    for c in circuit.components:
        prefix = _PREFIX[type(c)]
        if not _NAME.match(c.name) or not c.name.upper().startswith(prefix):
            raise NetlistError(
                f"nome de componente inválido: '{c.name}' (um {type(c).__name__} "
                f"começa com {prefix} e não tem espaço)"
            )
        # O ngspice nao distingue maiusculas de minusculas.
        if c.name.lower() in seen:
            raise NetlistError(f"componente repetido: '{c.name}'")
        seen.add(c.name.lower())
        for node in nodes_of(c):
            if not _NAME.match(node):
                raise NetlistError(f"{c.name}: nome de nó inválido: '{node}'")
            has_ground = has_ground or node == GROUND
    if not has_ground:
        raise NetlistError("o circuito não tem o nó de terra '0'")
    model_names = {m.name.lower() for m in circuit.models}
    for c in circuit.components:
        if isinstance(c, Diode | Mosfet | Switch) and c.model.lower() not in model_names:
            raise NetlistError(f"{c.name}: modelo '{c.model}' não foi declarado")


def to_spice(circuit: Circuit) -> str:
    """Texto da netlist: titulo, componentes, modelos, .save, analises, .end."""
    validate(circuit)
    lines = [circuit.title]
    lines += [_component_line(c) for c in circuit.components]
    lines += [_model_line(m) for m in circuit.models]
    if circuit.saves:
        lines.append(".save " + " ".join(circuit.saves))
    lines += [_analysis_line(a) for a in circuit.analyses]
    lines.append(".end")
    return "\n".join(lines) + "\n"
