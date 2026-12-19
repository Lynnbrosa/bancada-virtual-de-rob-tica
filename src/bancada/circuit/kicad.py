"""Leitor da netlist do KiCad (.net, S-expression, KiCad 7, 8 e 9) e conversao
para o modelo de `netlist.py`.

O arquivo .net e o que sai de "Exportar netlist" no editor de esquema ou de
`kicad-cli sch export netlist`. Forma (so o que este leitor usa):

    (export (version "E")
      (components
        (comp (ref "R1") (value "10k") (footprint "...")
          (fields (field (name "Tolerancia") "1%"))
          (property (name "Sheetname") (value "Root"))))
      (nets
        (net (code "1") (name "/vin")
          (node (ref "R1") (pin "1") (pintype "passive")))))

Conversao para SPICE: so R, C, L e fontes V e I, pela letra da referencia
(uma letra seguida de numero: "R1", "V2"). Todo
o resto (CIs, conectores, motores, chaves) vai para a lista `not_simulated`,
com o motivo; nada e descartado em silencio.

Convencao de pinos: pino 1 e o primeiro no da linha SPICE e pino 2 o segundo.
Numa fonte, pino 1 e o positivo (como nos simbolos VDC e VPULSE da biblioteca
Simulation_SPICE do KiCad).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from bancada.circuit.netlist import (
    GROUND,
    Capacitor,
    Circuit,
    Component,
    CurrentSource,
    Inductor,
    Pulse,
    Resistor,
    VoltageSource,
)


class KicadError(ValueError):
    """Arquivo .net que nao da para ler ou converter."""


# --- S-expression -----------------------------------------------------------------

Sexp = str | list["Sexp"]


def parse_sexp(text: str) -> Sexp:
    """Le uma S-expression: listas entre parenteses, atomos soltos e textos entre
    aspas (com \\" e \\\\ escapados). Devolve listas de listas e textos."""
    pos = 0
    n = len(text)
    stack: list[list[Sexp]] = []
    root: Sexp | None = None
    while pos < n:
        ch = text[pos]
        if ch.isspace():
            pos += 1
            continue
        if root is not None and ch == ")":
            raise KicadError("parêntese fechado sem ter sido aberto")
        if root is not None:
            raise KicadError("texto sobrando depois do fim da S-expression")
        if ch == "(":
            stack.append([])
            pos += 1
            continue
        if ch == ")":
            if not stack:
                raise KicadError("parêntese fechado sem ter sido aberto")
            done = stack.pop()
            if stack:
                stack[-1].append(done)
            else:
                root = done
            pos += 1
            continue
        if ch == '"':
            atom, pos = _quoted(text, pos)
        else:
            end = pos
            while end < n and not text[end].isspace() and text[end] not in '()"':
                end += 1
            atom, pos = text[pos:end], end
        if not stack:
            raise KicadError("o arquivo não começa com '('")
        stack[-1].append(atom)
    if stack:
        raise KicadError("parêntese aberto sem fechar")
    if root is None:
        raise KicadError("arquivo vazio")
    return root


def _quoted(text: str, pos: int) -> tuple[str, int]:
    out = []
    pos += 1
    while pos < len(text):
        ch = text[pos]
        if ch == "\\" and pos + 1 < len(text):
            out.append({"n": "\n", "t": "\t"}.get(text[pos + 1], text[pos + 1]))
            pos += 2
        elif ch == '"':
            return "".join(out), pos + 1
        else:
            out.append(ch)
            pos += 1
    raise KicadError("texto entre aspas sem fechar")


def _children(node: Sexp, tag: str) -> list[list[Sexp]]:
    if isinstance(node, str):
        return []
    return [c for c in node[1:] if isinstance(c, list) and c and c[0] == tag]


def _text(node: Sexp, tag: str) -> str | None:
    """O primeiro argumento de texto do filho `tag`: (tag "valor") -> "valor"."""
    for child in _children(node, tag):
        for item in child[1:]:
            if isinstance(item, str):
                return item
        return ""
    return None


# --- netlist do KiCad ---------------------------------------------------------------


@dataclass(frozen=True)
class KicadComponent:
    ref: str
    value: str
    footprint: str
    fields: dict[str, str]  # campos e propriedades do simbolo, pelo nome


@dataclass(frozen=True)
class KicadNode:
    ref: str
    pin: str
    pin_function: str
    pin_type: str


@dataclass(frozen=True)
class KicadNet:
    code: str
    name: str
    nodes: tuple[KicadNode, ...]


@dataclass(frozen=True)
class KicadNetlist:
    components: tuple[KicadComponent, ...]
    nets: tuple[KicadNet, ...]

    def component(self, ref: str) -> KicadComponent:
        for c in self.components:
            if c.ref == ref:
                return c
        raise KicadError(f"a netlist não tem o componente '{ref}'")

    def net_of(self, ref: str, pin: str) -> KicadNet | None:
        for net in self.nets:
            for node in net.nodes:
                if node.ref == ref and node.pin == pin:
                    return net
        return None


def read_netlist(text: str) -> KicadNetlist:
    root = parse_sexp(text)
    if isinstance(root, str) or not root or root[0] != "export":
        raise KicadError(
            "não é uma netlist do KiCad: o arquivo tem que começar com '(export'. "
            "Exporte pelo editor de esquema (Arquivo, Exportar, Netlist, formato KiCad)."
        )
    components = []
    for section in _children(root, "components"):
        for comp in _children(section, "comp"):
            ref = _text(comp, "ref")
            if not ref:
                raise KicadError("componente sem referência (ref) na netlist")
            fields: dict[str, str] = {}
            for holder in _children(comp, "fields"):
                for f in _children(holder, "field"):
                    name = _text(f, "name")
                    texts = [item for item in f[1:] if isinstance(item, str)]
                    if name:
                        fields[name] = texts[0] if texts else ""
            for prop in _children(comp, "property"):
                name = _text(prop, "name")
                if name:
                    fields[name] = _text(prop, "value") or ""
            components.append(
                KicadComponent(
                    ref=ref,
                    value=_text(comp, "value") or "",
                    footprint=_text(comp, "footprint") or "",
                    fields=fields,
                )
            )
    nets = []
    for section in _children(root, "nets"):
        for net in _children(section, "net"):
            nodes = tuple(
                KicadNode(
                    ref=_text(node, "ref") or "",
                    pin=_text(node, "pin") or "",
                    pin_function=_text(node, "pinfunction") or "",
                    pin_type=_text(node, "pintype") or "",
                )
                for node in _children(net, "node")
            )
            nets.append(
                KicadNet(code=_text(net, "code") or "", name=_text(net, "name") or "", nodes=nodes)
            )
    return KicadNetlist(components=tuple(components), nets=tuple(nets))


# --- valores --------------------------------------------------------------------------

# Prefixos como o KiCad e os esquemas escrevem: M e mega (em SPICE seria mili,
# por isso a conversao devolve numero puro em SI). "R" sozinho marca a virgula
# de um resistor ("4R7" = 4,7 ohm).
_MULTIPLIER = {
    "f": 1e-15,
    "p": 1e-12,
    "n": 1e-9,
    "u": 1e-6,
    "µ": 1e-6,
    "μ": 1e-6,
    "m": 1e-3,
    "": 1.0,
    "r": 1.0,
    "k": 1e3,
    "K": 1e3,
    "M": 1e6,
    "meg": 1e6,
    "G": 1e9,
}
_UNITS = ("ohms", "ohm", "Ω", "F", "H", "V", "A", "s", "Hz")
_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_PLAIN = re.compile(rf"^({_NUMBER})\s*(meg|[fpnuµμmkKMGrR]?)$")
# "4k7", "2R2", "1u5": o prefixo no lugar da virgula.
_INFIX = re.compile(r"^(\d+)([fpnuµμmkKMGrR])(\d+)$")


def parse_value(text: str) -> float:
    """Valor de componente como se escreve no esquema, em SI: "10k" -> 10000.0,
    "100n" -> 1e-07, "4k7" -> 4700.0, "1M" -> 1000000.0, "4.7uF" -> 4.7e-06."""
    raw = text.strip().replace(",", ".")
    for unit in _UNITS:
        if raw.endswith(unit) and len(raw) > len(unit):
            raw = raw[: -len(unit)].strip()
            break
    infix = _INFIX.match(raw)
    if infix:
        whole, prefix, frac = infix.groups()
        return float(f"{whole}.{frac}") * _multiplier(prefix)
    plain = _PLAIN.match(raw)
    if plain:
        return float(plain.group(1)) * _multiplier(plain.group(2))
    raise KicadError(f"valor de componente que não sei ler: '{text}'")


def _multiplier(prefix: str) -> float:
    if prefix == "R":
        return 1.0
    return _MULTIPLIER[prefix]


def _params(text: str) -> dict[str, str]:
    """ "dc=5 ac=1" -> {"dc": "5", "ac": "1"} (campo Sim.Params do KiCad)."""
    out = {}
    for token in text.split():
        key, sep, value = token.partition("=")
        if sep:
            out[key.lower()] = value
    return out


# --- conversao ------------------------------------------------------------------------


@dataclass(frozen=True)
class NotSimulated:
    ref: str
    value: str
    reason: str


@dataclass(frozen=True)
class Conversion:
    circuit: Circuit  # sem analises: quem simula acrescenta
    node_of_net: dict[str, str]  # nome da net no KiCad -> no do SPICE
    not_simulated: tuple[NotSimulated, ...]


DEFAULT_GROUND_NETS = ("GND", "0", "GNDREF", "GNDA", "GNDD", "GNDPWR", "VSS")


def _node_names(netlist: KicadNetlist, ground_nets: tuple[str, ...]) -> dict[str, str]:
    """Nome de no SPICE para cada net: minusculas, sem a barra inicial, e tudo
    que nao for letra, numero ou sublinhado vira sublinhado (parenteses em
    nome de no quebram "v(no)"). Net de terra vira "0"."""
    grounds = {g.lower() for g in ground_nets}
    out: dict[str, str] = {}
    used: set[str] = {GROUND}
    for net in netlist.nets:
        bare = net.name.lstrip("/")
        if bare.lower() in grounds:
            out[net.name] = GROUND
            continue
        base = re.sub(r"[^a-z0-9_]", "_", bare.lower()).strip("_") or f"net{net.code}"
        if base[0].isdigit():
            base = f"n{base}"
        name = base
        suffix = 2
        while name in used:
            name = f"{base}_{suffix}"
            suffix += 1
        used.add(name)
        out[net.name] = name
    if GROUND not in out.values():
        raise KicadError(
            "a netlist não tem net de terra; o SPICE exige uma. Nomes aceitos: "
            + ", ".join(ground_nets)
            + " (ou informe outro em ground_nets)"
        )
    return out


def _source_waveform(comp: KicadComponent) -> tuple[float, Pulse | None, float | None]:
    """(dc, pulse, ac) de uma fonte, lidos do valor ou dos campos de simulacao.

    Aceita no valor: "5", "5V", "DC 5", "PULSE(0 5 0 1u 1u 0.5m 1m)". Nos campos
    do KiCad 7+: Sim.Type "DC" com Sim.Params "dc=5"; Sim.Type "PULSE" com
    Sim.Params "y1=0 y2=5 td=0 tr=1u tf=1u tw=0.5m per=1m"; "ac=1" em qualquer um.
    """
    params = _params(comp.fields.get("Sim.Params", ""))
    sim_type = comp.fields.get("Sim.Type", "").upper()
    ac = parse_value(params["ac"]) if "ac" in params else None
    value = comp.value.strip()
    pulse_text = re.match(r"^PULSE\s*\(([^)]*)\)$", value, flags=re.IGNORECASE)
    if pulse_text:
        v = [parse_value(t) for t in pulse_text.group(1).replace(",", " ").split()]
        if len(v) != 7:
            raise KicadError(f"{comp.ref}: PULSE exige 7 números (veio '{comp.value}')")
        return 0.0, Pulse(*v), ac
    if sim_type == "PULSE":
        keys = ("y1", "y2", "td", "tr", "tf", "tw", "per")
        missing = [k for k in keys if k not in params]
        if missing:
            raise KicadError(f"{comp.ref}: Sim.Params de PULSE sem {', '.join(missing)}")
        return 0.0, Pulse(*(parse_value(params[k]) for k in keys)), ac
    if "dc" in params:
        return parse_value(params["dc"]), None, ac
    dc_text = re.sub(r"^DC\s+", "", value, flags=re.IGNORECASE)
    return parse_value(dc_text), None, ac


def to_circuit(
    netlist: KicadNetlist,
    title: str = "netlist do KiCad",
    ground_nets: tuple[str, ...] = DEFAULT_GROUND_NETS,
) -> Conversion:
    node_of_net = _node_names(netlist, ground_nets)
    components: list[Component] = []
    skipped: list[NotSimulated] = []
    for comp in netlist.components:
        # So a letra seguida de numero: R1, C12, V3. "IC1", "RV1" (trimpot) e
        # "LS1" (alto-falante) nao sao resistor, fonte nem indutor.
        simple = re.match(r"^([RCLVI])\d", comp.ref.upper())
        letter = simple.group(1) if simple else ""
        if not simple:
            skipped.append(
                NotSimulated(
                    comp.ref,
                    comp.value,
                    "sem modelo SPICE: só R, C, L e fontes V e I são convertidos",
                )
            )
            continue
        nets = [netlist.net_of(comp.ref, pin) for pin in ("1", "2")]
        if nets[0] is None or nets[1] is None:
            skipped.append(
                NotSimulated(comp.ref, comp.value, "pino 1 ou pino 2 sem ligação na netlist")
            )
            continue
        n1, n2 = node_of_net[nets[0].name], node_of_net[nets[1].name]
        try:
            if letter == "R":
                components.append(Resistor(comp.ref, n1, n2, parse_value(comp.value)))
            elif letter == "C":
                components.append(Capacitor(comp.ref, n1, n2, parse_value(comp.value)))
            elif letter == "L":
                components.append(Inductor(comp.ref, n1, n2, parse_value(comp.value)))
            else:
                dc, pulse, ac = _source_waveform(comp)
                if letter == "V":
                    components.append(VoltageSource(comp.ref, n1, n2, dc, pulse, ac))
                else:
                    components.append(CurrentSource(comp.ref, n1, n2, dc, pulse))
        except KicadError as exc:
            skipped.append(NotSimulated(comp.ref, comp.value, str(exc)))
    return Conversion(
        circuit=Circuit(title=title, components=tuple(components)),
        node_of_net=node_of_net,
        not_simulated=tuple(skipped),
    )
