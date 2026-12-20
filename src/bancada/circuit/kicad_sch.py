"""Desenho do esquema inicial no formato .kicad_sch do KiCad.

Versao alvo do arquivo: `(version 20230121)`, o formato de esquema do KiCad 7.
KiCad 8 e 9 abrem arquivos de versao anterior (e os regravam no formato deles
ao salvar). A sintaxe segue a documentacao publica (dev-docs.kicad.org,
"Schematic File Format" e "S-Expression Format"), que descreve o formato sem os
campos exclusivos do KiCad 8 (generator_version, exclude_from_sim) e com `hide`
como palavra solta dentro de `effects`. A documentacao nao da o numero da versao
nem o sentido do eixo Y: o numero 20230121 e o eixo Y da biblioteca para cima
sao suposicoes (conhecimento dos arquivos do KiCad 7), conferidas so pelo teste
com kicad-cli, que nesta maquina nao rodou.

O que sai:

- `lib_symbols` com um simbolo generico por peca ("bancada:<id da peca>"): um
  retangulo com os pinos. Pinos 1..k sao os terminais que algum fio usa, na
  mesma numeracao da netlist .net (`GeneratedSchematic.part_pins`); depois vem os
  pinos declarados da peca que nenhum fio usa (k+1..n), cada um com marca de
  "nao conectado" no desenho.
- Um simbolo por montagem, em grade, sem sobreposicao.
- As ligacoes por rotulo local de rede: cada pino ligado ganha um fio curto e,
  na ponta, um rotulo com o nome da net sem a barra inicial. No KiCad, rotulo
  local na folha raiz vira a net "/<texto>", o mesmo nome da netlist .net.
- Identificadores uuid5 derivados do nome do robo e do item: a mesma entrada
  gera o mesmo arquivo, byte a byte.

Coordenadas em milimetros. Na biblioteca de simbolos o eixo Y aponta para cima;
na folha, para baixo. O ponto de ligacao de um pino e o `at` dele; na folha ele
fica em (x_simbolo + x_pino, y_simbolo - y_pino). Tudo e calculado em unidades
inteiras de 1,27 mm (a grade de 50 mil do KiCad) e so convertido ao escrever.
"""

from __future__ import annotations

import math
import re
import uuid
from dataclasses import dataclass
from pathlib import Path

from bancada.circuit.generate import _NAMESPACE, GeneratedSchematic, _q

FILE_VERSION = "20230121"  # formato de esquema do KiCad 7
LIB_NICK = "bancada"

GRID_MM = 1.27  # unidade de grade: 50 mil
FONT_MM = 1.27  # altura do texto
# Largura estimada de um caractere da fonte do KiCad, em unidades de grade (1,27 mm
# por caractere e folgado: a fonte de traco do KiCad e mais estreita que alta).
CHAR_UNITS = 1
PIN_LEN = 2  # comprimento do pino, em unidades (2,54 mm)
STUB_LEN = 2  # fio do pino ao rotulo, em unidades
MARGIN = 4  # folga em volta de cada celula da grade, em unidades

# Tamanhos de folha (paisagem), em mm, do menor ao maior.
PAPERS = (("A4", 297, 210), ("A3", 420, 297), ("A2", 594, 420), ("A1", 841, 594))
PAPER_A0 = ("A0", 1189, 841)


def _mm(units: int) -> str:
    """Unidades de grade em texto de mm, sem ruido de ponto flutuante."""
    text = f"{units * GRID_MM:.4f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _lib_name(part: str) -> str:
    """Nome do simbolo na biblioteca: o id da peca, so com caracteres seguros."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", part)


# --- tipo eletrico do pino ------------------------------------------------------------

# Papel e direcao do pino da peca (src/bancada/parts/geometry.py) para o tipo
# eletrico do pino no KiCad. Alimentacao vira power_in ou power_out pela direcao;
# terra fica passive (power_in em terra exigiria um power_out na mesma net, e a
# biblioteca nao tem esse dado); o resto segue a direcao.
_DIRECTION_TYPE = {
    "entrada": "input",
    "saida": "output",
    "bidirecional": "bidirectional",
    "passivo": "passive",
}


def kicad_pin_type(role: str, direction: str) -> str:
    if role == "terra":
        return "passive"
    if role == "alimentacao":
        if direction == "saida":
            return "power_out"
        if direction == "entrada":
            return "power_in"
    return _DIRECTION_TYPE.get(direction, "passive")


def _part_pin_type(pins, name: str) -> str:
    """Tipo de uma ponta: o pino com esse nome, ou os pinos do terminal com esse
    nome (passive se discordarem). Sem pinos declarados: passive."""
    for pin in pins:
        if pin.name == name:
            return kicad_pin_type(str(pin.role), str(pin.direction))
    types = {kicad_pin_type(str(p.role), str(p.direction)) for p in pins if p.terminal == name}
    return types.pop() if len(types) == 1 else "passive"


@dataclass(frozen=True)
class SymbolPin:
    number: str
    name: str
    electrical: str  # tipo eletrico do KiCad
    used: bool  # False: pino da peca que nenhum fio usa (marca de nao conectado)


def symbol_pins(schematic: GeneratedSchematic, library: dict | None = None):
    """Pinos do simbolo de cada peca: {id da peca: (SymbolPin, ...)}."""
    out: dict[str, tuple[SymbolPin, ...]] = {}
    for part_id, used in schematic.part_pins.items():
        part = (library or {}).get(part_id)
        declared = list(getattr(part, "pins", []) or [])
        pins = [
            SymbolPin(str(i), name, _part_pin_type(declared, name), True)
            for i, name in enumerate(used, start=1)
        ]
        used_set = set(used)
        for pin in declared:
            # Pino ja coberto: pelo nome, ou porque o fio liga o terminal dele.
            if pin.name in used_set or (pin.terminal and pin.terminal in used_set):
                continue
            pins.append(
                SymbolPin(
                    str(len(pins) + 1),
                    pin.name,
                    kicad_pin_type(str(pin.role), str(pin.direction)),
                    False,
                )
            )
        out[part_id] = tuple(pins)
    return out


# --- geometria ------------------------------------------------------------------------


@dataclass(frozen=True)
class _Shape:
    """Simbolo de uma peca, em unidades de grade, origem no centro."""

    half_w: int  # meia largura do corpo
    half_h: int  # meia altura do corpo
    pins: tuple[tuple[SymbolPin, int, int, int], ...]  # (pino, x, y, angulo), y para cima


def _shape(pins: tuple[SymbolPin, ...]) -> _Shape:
    n_left = math.ceil(len(pins) / 2)
    left, right = pins[:n_left], pins[n_left:]
    rows = max(len(left), len(right), 1)
    longest = max((len(p.name) for p in pins), default=0)
    # Nomes dos pinos dentro do corpo, dos dois lados, mais folga. Par, para o
    # centro cair na grade de 2,54 mm.
    half_w = max(4, longest * CHAR_UNITS + 2)
    half_w += half_w % 2
    half_h = rows + 1  # pinos a cada 2 unidades (2,54 mm), uma unidade de folga
    top = rows - 1  # y do primeiro pino
    placed = []
    for i, pin in enumerate(left):
        placed.append((pin, -(half_w + PIN_LEN), top - 2 * i, 0))
    for i, pin in enumerate(right):
        placed.append((pin, half_w + PIN_LEN, top - 2 * i, 180))
    return _Shape(half_w, half_h, tuple(placed))


@dataclass(frozen=True)
class Placement:
    """Onde cada montagem ficou na folha (mm), com a caixa ocupada (simbolo,
    fios e rotulos), para conferir que nada se sobrepoe."""

    ref: str
    x: float
    y: float
    box: tuple[float, float, float, float]  # x0, y0, x1, y1


def _label_units(text: str) -> int:
    return len(text) * CHAR_UNITS + 2


def _layout(schematic, shapes, labels):
    """Centro (em unidades) de cada componente e a caixa ocupada. Celula igual
    para todos, do tamanho do maior, para a grade ficar regular."""
    half_cells = []
    for c in schematic.components:
        shape = shapes[c.part]
        longest_label = max(
            (_label_units(labels.get((c.mount, p.name), "")) for p, *_ in shape.pins), default=0
        )
        half_x = shape.half_w + PIN_LEN + STUB_LEN + longest_label
        half_y = shape.half_h + 4  # referencia acima e valor abaixo do corpo
        half_cells.append((half_x, half_y))
    cell_hx = max((h for h, _ in half_cells), default=4) + MARGIN
    cell_hy = max((v for _, v in half_cells), default=4) + MARGIN
    cell_hx += cell_hx % 2
    cell_hy += cell_hy % 2
    cols = max(1, math.ceil(math.sqrt(len(schematic.components))))
    origin = 20  # 25,4 mm da borda da folha
    centers = []
    for i, (half_x, half_y) in enumerate(half_cells):
        row, col = divmod(i, cols)
        cx = origin + cell_hx + 2 * cell_hx * col
        cy = origin + cell_hy + 2 * cell_hy * row
        centers.append((cx, cy, half_x, half_y))
    rows = max(1, math.ceil(len(half_cells) / cols))
    width_mm = (2 * origin + 2 * cell_hx * cols) * GRID_MM
    height_mm = (2 * origin + 2 * cell_hy * rows) * GRID_MM
    return centers, width_mm, height_mm


def _paper(width_mm: float, height_mm: float) -> str:
    for name, w, h in (*PAPERS, PAPER_A0):
        if width_mm <= w and height_mm <= h:
            return f"(paper {_q(name)})"
    return f'(paper "User" {width_mm:.2f} {height_mm:.2f})'


# --- escrita --------------------------------------------------------------------------


def _effects(hide: bool = False, justify: str | None = None) -> str:
    parts = [f"(font (size {FONT_MM} {FONT_MM}))"]
    if justify:
        parts.append(f"(justify {justify})")
    if hide:
        parts.append("hide")
    return "(effects " + " ".join(parts) + ")"


def _property(key: str, value: str, x: str, y: str, hide: bool = False) -> str:
    return f"(property {_q(key)} {_q(value)} (at {x} {y} 0) {_effects(hide)})"


def to_kicad_sch(
    schematic: GeneratedSchematic,
    library: dict | None = None,
    project: str | None = None,
) -> tuple[str, tuple[Placement, ...]]:
    """Texto do .kicad_sch e a posicao de cada montagem.

    `library`: pecas por id (para o tipo eletrico e os pinos nao usados);
    sem ela todo pino sai passive e so os terminais ligados aparecem.
    `project`: nome do projeto KiCad nas instancias dos simbolos; o padrao e o
    nome do esquema (o KiCad casa com o nome do arquivo .kicad_pro, se houver).
    """
    project = project or schematic.name

    def stamp(what: str) -> str:
        return str(uuid.uuid5(_NAMESPACE, f"{schematic.name}/kicad_sch/{what}"))

    root = stamp("root")
    pins_by_part = symbol_pins(schematic, library)
    shapes = {part: _shape(pins) for part, pins in pins_by_part.items()}
    # Nome da net (sem a barra) de cada terminal ligado.
    labels = {
        (node.mount, node.terminal): net.name.lstrip("/")
        for net in schematic.nets
        for node in net.nodes
    }
    centers, width_mm, height_mm = _layout(schematic, shapes, labels)

    out = [
        "(kicad_sch",
        f"  (version {FILE_VERSION})",
        f"  (generator {LIB_NICK})",
        f"  (uuid {_q(root)})",
        f"  {_paper(width_mm, height_mm)}",
        "  (title_block",
        f"    (title {_q(schematic.name)})",
        '    (comment 1 "Esquema inicial gerado pela bancada a partir do robô")',
        '    (comment 2 "Ligações por rótulo de rede; símbolos genéricos, sem footprint"))',
        "  (lib_symbols",
    ]
    for part, _pins in pins_by_part.items():
        shape = shapes[part]
        name = _lib_name(part)
        out += [
            f"    (symbol {_q(f'{LIB_NICK}:{name}')}",
            "      (pin_names (offset 1.016))",
            "      (in_bom yes)",
            "      (on_board yes)",
            "      " + _property("Reference", "U", "0", _mm(shape.half_h + 2)),
            "      " + _property("Value", part, "0", _mm(-(shape.half_h + 2))),
            "      " + _property("Footprint", "", "0", "0", hide=True),
            "      " + _property("Datasheet", "", "0", "0", hide=True),
            f"      (symbol {_q(f'{name}_0_1')}",
            f"        (rectangle (start {_mm(-shape.half_w)} {_mm(shape.half_h)})"
            f" (end {_mm(shape.half_w)} {_mm(-shape.half_h)})",
            "          (stroke (width 0.254) (type default))",
            "          (fill (type background))))",
            f"      (symbol {_q(f'{name}_1_1')}",
        ]
        for pin, x, y, angle in shape.pins:
            out.append(
                f"        (pin {pin.electrical} line (at {_mm(x)} {_mm(y)} {angle})"
                f" (length {_mm(PIN_LEN)})"
                f" (name {_q(pin.name)} {_effects()})"
                f" (number {_q(pin.number)} {_effects()}))"
            )
        out[-1] += "))"
    out[-1] += ")" if pins_by_part else ""
    if not pins_by_part:
        out[-1] = "  (lib_symbols)"

    wires: list[str] = []
    placements = []
    for comp, (cx, cy, half_x, half_y) in zip(schematic.components, centers, strict=True):
        shape = shapes[comp.part]
        name = _lib_name(comp.part)
        placements.append(
            Placement(
                comp.ref,
                cx * GRID_MM,
                cy * GRID_MM,
                (
                    (cx - half_x) * GRID_MM,
                    (cy - half_y) * GRID_MM,
                    (cx + half_x) * GRID_MM,
                    (cy + half_y) * GRID_MM,
                ),
            )
        )
        out += [
            "  (symbol",
            f"    (lib_id {_q(f'{LIB_NICK}:{name}')})",
            f"    (at {_mm(cx)} {_mm(cy)} 0)",
            "    (unit 1)",
            "    (in_bom yes)",
            "    (on_board yes)",
            "    (dnp no)",
            f"    (uuid {_q(stamp('symbol/' + comp.mount))})",
            "    " + _property("Reference", comp.ref, _mm(cx), _mm(cy - shape.half_h - 2)),
            "    " + _property("Value", comp.part, _mm(cx), _mm(cy + shape.half_h + 2)),
            "    " + _property("Footprint", "", _mm(cx), _mm(cy), hide=True),
            "    " + _property("Datasheet", "", _mm(cx), _mm(cy), hide=True),
            "    " + _property("Montagem", comp.mount, _mm(cx), _mm(cy), hide=True),
        ]
        for pin, *_ in shape.pins:
            pin_id = stamp(f"pin/{comp.mount}/{pin.number}")
            out.append(f"    (pin {_q(pin.number)} (uuid {_q(pin_id)}))")
        out += [
            "    (instances",
            f"      (project {_q(project)}",
            f"        (path {_q('/' + root)} (reference {_q(comp.ref)}) (unit 1)))))",
        ]
        for pin, x, y, angle in shape.pins:
            px, py = cx + x, cy - y  # ponto de ligacao na folha (Y para baixo)
            key = f"{comp.mount}/{pin.number}"
            net = labels.get((comp.mount, pin.name)) if pin.name in comp.pins else None
            if net is None:
                wires.append(
                    f"  (no_connect (at {_mm(px)} {_mm(py)}) (uuid {_q(stamp('nc/' + key))}))"
                )
                continue
            # Fio curto para fora do corpo e o rotulo na ponta.
            step = -STUB_LEN if angle == 0 else STUB_LEN
            lx = px + step
            wires.append(
                f"  (wire (pts (xy {_mm(px)} {_mm(py)}) (xy {_mm(lx)} {_mm(py)}))"
                f" (stroke (width 0) (type default)) (uuid {_q(stamp('wire/' + key))}))"
            )
            label_angle, justify = (180, "right bottom") if angle == 0 else (0, "left bottom")
            wires.append(
                f"  (label {_q(net)} (at {_mm(lx)} {_mm(py)} {label_angle})"
                f" (fields_autoplaced) {_effects(justify=justify)}"
                f" (uuid {_q(stamp('label/' + key))}))"
            )
    out += wires
    out += [
        "  (sheet_instances",
        '    (path "/" (page "1"))))',
    ]
    return "\n".join(out) + "\n", tuple(placements)


def write_schematic(
    schematic: GeneratedSchematic, out_dir: Path, library: dict | None = None
) -> Path:
    """Grava `<nome>.kicad_sch` em `out_dir`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{schematic.name}.kicad_sch"
    text, _ = to_kicad_sch(schematic, library)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path
