"""Esquema inicial a partir do robo descrito: quem liga em quem.

Entrada: as montagens (nome e id da peca) e os fios, cada fio um par de textos
"montagem.terminal". Saida: uma netlist no formato .net do KiCad (a que o editor
de placa importa) e um arquivo de texto legivel com as mesmas ligacoes.

Limites, ditos tambem no arquivo de texto gerado:

- As ligacoes sao as do documento do robo, nem mais nem menos. Se ele liga
  terminais de bloco ("motor.power", "driver.m1"), um terminal vale por mais de
  um fio fisico e o resultado e um diagrama de blocos; se liga pinos
  ("motor.M1", "driver.M1A"), sai pino a pino. Pino da peca que nenhum fio usa
  nao aparece.
- Os componentes saem sem footprint: a biblioteca nao tem esse dado.
- O desenho do esquema (.kicad_sch, com simbolos genericos e rotulos de rede)
  sai de `kicad_sch.py`, a partir do mesmo `GeneratedSchematic`.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

# Prefixo da referencia por categoria de peca (letras usuais de esquema:
# BT bateria, M motor, U circuito integrado ou modulo). O que nao esta aqui vira U.
REF_PREFIX = {
    "battery": "BT",
    "dc_gearmotor": "M",
    "brushless_motor": "M",
    "stepper_motor": "M",
    "servo": "M",
    "linear_actuator": "M",
}
DEFAULT_PREFIX = "U"

# Espaco de nomes fixo para os identificadores (uuid5): a mesma entrada gera
# sempre o mesmo arquivo.
_NAMESPACE = uuid.UUID("6f1f2a52-7c0e-4b8a-9d55-2f7b1c0e8a11")


class GenerateError(ValueError):
    """Fio que aponta para montagem que nao existe, ou texto mal formado."""


@dataclass(frozen=True)
class GeneratedComponent:
    ref: str  # "U1", "M2"
    mount: str  # nome da montagem no robo
    part: str  # id da peca
    pins: tuple[str, ...]  # terminais desta montagem que algum fio usa, em ordem alfabetica


@dataclass(frozen=True)
class GeneratedNode:
    ref: str
    pin: str  # numero do pino no KiCad, "1", "2", ...
    terminal: str  # nome do terminal no robo
    mount: str


@dataclass(frozen=True)
class GeneratedNet:
    code: int
    name: str
    nodes: tuple[GeneratedNode, ...]


@dataclass(frozen=True)
class GeneratedSchematic:
    name: str
    components: tuple[GeneratedComponent, ...]
    nets: tuple[GeneratedNet, ...]
    # Numeracao dos pinos, por peca: o pino n e part_pins[peca][n - 1]. E a uniao,
    # em ordem alfabetica, dos terminais usados por todas as montagens da peca,
    # para que o mesmo numero queira dizer o mesmo terminal em todas elas.
    part_pins: dict[str, tuple[str, ...]]

    @property
    def unconnected(self) -> tuple[GeneratedComponent, ...]:
        return tuple(c for c in self.components if not c.pins)


def _endpoint(text: str, mounts: set[str]) -> tuple[str, str]:
    mount, sep, terminal = text.partition(".")
    if not sep or not mount or not terminal:
        raise GenerateError(f"ponta de fio mal escrita: '{text}' (esperado montagem.terminal)")
    if mount not in mounts:
        raise GenerateError(f"fio aponta para a montagem '{mount}', que não existe no robô")
    return mount, terminal


def build(
    name: str,
    mounts: list[tuple[str, str]],
    wires: list[tuple[str, str]],
    prefixes: dict[str, str] | None = None,
) -> GeneratedSchematic:
    """`mounts`: pares (nome da montagem, id da peca). `wires`: pares (a, b) de
    "montagem.terminal". `prefixes`: prefixo da referencia por montagem (opcional)."""
    mount_names = [m for m, _ in mounts]
    if len(set(mount_names)) != len(mount_names):
        raise GenerateError("há montagens com o mesmo nome")
    known = set(mount_names)

    # Fios que se tocam formam uma net: componentes conexos do grafo de pontas.
    group: dict[tuple[str, str], int] = {}
    members: dict[int, list[tuple[str, str]]] = {}
    next_group = 0
    for a_text, b_text in wires:
        a, b = _endpoint(a_text, known), _endpoint(b_text, known)
        for end in (a, b):
            if end not in group:
                group[end] = next_group
                members[next_group] = [end]
                next_group += 1
        ga, gb = group[a], group[b]
        if ga != gb:
            for end in members[gb]:
                group[end] = ga
            members[ga] += members.pop(gb)

    terminals: dict[str, list[str]] = {m: [] for m in mount_names}
    for mount, terminal in group:
        terminals[mount].append(terminal)

    counters: dict[str, int] = {}
    components = []
    ref_of: dict[str, str] = {}
    for mount, part in mounts:
        prefix = (prefixes or {}).get(mount, DEFAULT_PREFIX)
        counters[prefix] = counters.get(prefix, 0) + 1
        ref = f"{prefix}{counters[prefix]}"
        ref_of[mount] = ref
        components.append(GeneratedComponent(ref, mount, part, tuple(sorted(terminals[mount]))))
    part_of = dict(mounts)
    part_pins = {
        part: tuple(sorted({t for c in components if c.part == part for t in c.pins}))
        for part in dict.fromkeys(p for _, p in mounts)
    }

    nets = []
    # Ordem estavel: pela menor ponta de cada net.
    for ends in sorted((sorted(m) for m in members.values()), key=lambda e: e[0]):
        nodes = tuple(
            GeneratedNode(
                ref=ref_of[mount],
                pin=str(part_pins[part_of[mount]].index(terminal) + 1),
                terminal=terminal,
                mount=mount,
            )
            for mount, terminal in ends
        )
        first_mount, first_terminal = ends[0]
        nets.append(GeneratedNet(len(nets) + 1, f"/{first_mount}.{first_terminal}", nodes))
    return GeneratedSchematic(
        name=name, components=tuple(components), nets=tuple(nets), part_pins=part_pins
    )


def from_robot(robot, library: dict | None = None) -> GeneratedSchematic:
    """Monta a partir de um `Robot` (src/bancada/robot/schema.py): usa
    `robot.name`, `robot.mounts` (name, part) e `robot.wires` (a, b). Com a
    biblioteca, a categoria da peca escolhe o prefixo da referencia."""
    mounts = [(m.name, m.part) for m in robot.mounts]
    wires = [(w.a, w.b) for w in robot.wires]
    prefixes = {}
    if library is not None:
        for mount, part_id in mounts:
            part = library.get(part_id)
            if part is not None:
                prefixes[mount] = REF_PREFIX.get(part.category, DEFAULT_PREFIX)
    return build(robot.name, mounts, wires, prefixes)


def _q(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def to_kicad_net(schematic: GeneratedSchematic) -> str:
    """Netlist no formato .net do KiCad (S-expression, versao "E")."""

    def stamp(what: str) -> str:
        return str(uuid.uuid5(_NAMESPACE, f"{schematic.name}/{what}"))

    out = [
        '(export (version "E")',
        "  (design",
        f"    (source {_q(schematic.name)})",
        '    (tool "bancada"))',
        "  (components",
    ]
    for c in schematic.components:
        out += [
            f"    (comp (ref {_q(c.ref)})",
            f"      (value {_q(c.part)})",
            '      (footprint "")',
            "      (fields",
            f'        (field (name "Montagem") {_q(c.mount)})',
            f'        (field (name "Peca") {_q(c.part)}))',
            f'      (libsource (lib "bancada") (part {_q(c.part)}) (description {_q(c.mount)}))',
            '      (sheetpath (names "/") (tstamps "/"))',
            f"      (tstamps {_q(stamp(c.mount))}))",
        ]
    out[-1] += ")"
    out.append("  (libparts")
    for part, pins in schematic.part_pins.items():
        out.append(f'    (libpart (lib "bancada") (part {_q(part)})')
        out.append("      (pins")
        for number, terminal in enumerate(pins, start=1):
            out.append(f'        (pin (num "{number}") (name {_q(terminal)}) (type "passive"))')
        out[-1] += "))"
    out[-1] += ")"
    out.append("  (nets")
    for net in schematic.nets:
        out.append(f'    (net (code "{net.code}") (name {_q(net.name)})')
        for node in net.nodes:
            out.append(
                f"      (node (ref {_q(node.ref)}) (pin {_q(node.pin)}) "
                f'(pinfunction {_q(node.terminal)}) (pintype "passive"))'
            )
        out[-1] += ")"
    out[-1] += "))"
    return "\n".join(out) + "\n"


def to_text(schematic: GeneratedSchematic) -> str:
    """O mesmo esquema em texto, para ler e conferir."""
    lines = [
        f"Esquema inicial de {schematic.name}",
        "",
        "Gerado pela bancada a partir das montagens e dos fios do robô.",
        "As ligações são as do documento do robô: só aparecem os terminais que algum",
        "fio usa. Sem footprints. O desenho do esquema (.kicad_sch), quando gerado",
        "pelo comando generate, usa símbolos genéricos e rótulos de rede.",
        "",
        "Componentes",
    ]
    for c in schematic.components:
        pins = ", ".join(c.pins) if c.pins else "nenhum terminal ligado"
        lines.append(f"  {c.ref}  {c.mount}  ({c.part})  terminais: {pins}")
    lines += ["", "Ligações"]
    for net in schematic.nets:
        ends = "  <->  ".join(f"{n.mount}.{n.terminal} [{n.ref} pino {n.pin}]" for n in net.nodes)
        lines.append(f"  {net.name}: {ends}")
    if not schematic.nets:
        lines.append("  nenhuma")
    if schematic.unconnected:
        lines += ["", "Sem ligação"]
        lines += [f"  {c.ref}  {c.mount}  ({c.part})" for c in schematic.unconnected]
    return "\n".join(lines) + "\n"


def write_files(schematic: GeneratedSchematic, out_dir: Path) -> tuple[Path, Path]:
    """Grava `<nome>.net` e `<nome>_esquema.txt` em `out_dir`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    net_path = out_dir / f"{schematic.name}.net"
    text_path = out_dir / f"{schematic.name}_esquema.txt"
    net_path.write_text(to_kicad_net(schematic), encoding="utf-8", newline="\n")
    text_path.write_text(to_text(schematic), encoding="utf-8", newline="\n")
    return net_path, text_path
