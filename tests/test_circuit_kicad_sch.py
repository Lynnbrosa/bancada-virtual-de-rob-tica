"""Desenho do esquema inicial (.kicad_sch).

A leitura de volta aqui e geometrica: acha o ponto de ligacao de cada pino
(pino da biblioteca + posicao do simbolo, com o Y invertido), segue os fios e
ve qual rotulo cai em cada grupo de pontos. Nao le de volta os nomes que o
gerador escreveu ao lado dos pinos. Isso prova que o desenho liga o que a
netlist diz; que o KiCad abre o arquivo so o teste com kicad-cli prova (pulado
quando o programa nao existe, falha com BANCADA_KICAD_REQUIRED=1).
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from bancada.circuit import generate, kicad, kicad_sch
from bancada.io import load_robot
from bancada.parts import load_library
from bancada.robot.schema import Robot
from tests import vehicle

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "robo_4_rodas" / "robo.yaml"
PARTS = ROOT / "parts"

MOUNTS = [
    ("bat", "teste.bateria-ficticia"),
    ("drv_a", "teste.driver-ficticio"),
    ("drv_b", "teste.driver-ficticio"),
    ("motor_fl", "teste.motor-ficticio"),
    ("solto", "teste.imu-ficticio"),
]
WIRES = [
    ("drv_a.vin", "bat.out"),
    ("drv_b.vin", "bat.out"),
    ("motor_fl.power", "drv_a.m1"),
]


# --- leitura de volta ----------------------------------------------------------------


def _items(node, tag):
    return [c for c in node[1:] if isinstance(c, list) and c and c[0] == tag]


def _one(node, tag):
    (found,) = _items(node, tag)
    return found


def _point(x, y):
    return (round(float(x), 4), round(float(y), 4))


def schematic_nets(text: str) -> dict[str, set[tuple[str, str]]]:
    """{texto do rotulo: {(referencia, numero do pino)}} pela geometria do arquivo."""
    root = kicad.parse_sexp(text)
    assert root[0] == "kicad_sch"
    lib_pins: dict[str, list[tuple[str, float, float]]] = {}
    for sym in _items(_one(root, "lib_symbols"), "symbol"):
        pins = []
        for unit in _items(sym, "symbol"):
            for pin in _items(unit, "pin"):
                at = _one(pin, "at")
                pins.append((_one(pin, "number")[1], float(at[1]), float(at[2])))
        lib_pins[sym[1]] = pins

    parent: dict = {}

    def find(p):
        while parent.setdefault(p, p) != p:
            p = parent[p]
        return p

    def join(a, b):
        parent[find(a)] = find(b)

    pin_at: dict[tuple[str, str], tuple] = {}
    for sym in _items(root, "symbol"):
        at = _one(sym, "at")
        assert at[3] == "0", "o gerador nao gira simbolos"
        props = {p[1]: p[2] for p in _items(sym, "property")}
        (inst,) = _items(_one(_one(sym, "instances"), "project"), "path")
        ref = _one(inst, "reference")[1]
        assert ref == props["Reference"]
        for number, px, py in lib_pins[_one(sym, "lib_id")[1]]:
            # Biblioteca com Y para cima, folha com Y para baixo.
            p = _point(float(at[1]) + px, float(at[2]) - py)
            assert (ref, number) not in pin_at
            pin_at[(ref, number)] = p
            find(p)
    for wire in _items(root, "wire"):
        a, b = _items(_one(wire, "pts"), "xy")
        join(_point(a[1], a[2]), _point(b[1], b[2]))
    labels = []
    for label in _items(root, "label"):
        at = _one(label, "at")
        p = _point(at[1], at[2])
        find(p)
        labels.append((label[1], p))
    nets: dict[str, set[tuple[str, str]]] = {}
    for name, p in labels:
        group = find(p)
        nets.setdefault(name, set()).update(key for key, q in pin_at.items() if find(q) == group)
    # Um pino so pode estar numa net.
    seen: dict = {}
    for name, members in nets.items():
        for key in members:
            assert seen.setdefault(key, name) == name, f"{key} em duas nets"
    return nets


def netlist_nets(schematic) -> dict[str, set[tuple[str, str]]]:
    """As nets do arquivo .net gerado, lido de volta pelo leitor de `kicad.py`
    (arquivo contra arquivo, nao contra o objeto em memoria)."""
    netlist = kicad.read_netlist(generate.to_kicad_net(schematic))
    return {net.name.lstrip("/"): {(n.ref, n.pin) for n in net.nodes} for net in netlist.nets}


def _no_overlap(placements):
    boxes = [p.box for p in placements]
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1], (a, b)


# --- testes ---------------------------------------------------------------------------


def test_round_trip_plain_pairs():
    schematic = generate.build("robo", MOUNTS, WIRES)
    text, placements = kicad_sch.to_kicad_sch(schematic)
    assert schematic_nets(text) == netlist_nets(schematic)
    # Toda montagem aparece, com a referencia e a montagem nas propriedades.
    root = kicad.parse_sexp(text)
    lib_ids = [_one(s, "lib_id")[1] for s in _items(root, "symbol")]
    assert lib_ids == [f"bancada:{p}" for _, p in MOUNTS]
    mounts = [
        {p[1]: p[2] for p in _items(s, "property")}["Montagem"] for s in _items(root, "symbol")
    ]
    assert mounts == [m for m, _ in MOUNTS]
    _no_overlap(placements)
    # drv_b usa so vin; o pino m1 do simbolo do driver fica marcado nao conectado.
    assert len(_items(root, "no_connect")) == 1
    # Mesma entrada, mesmo arquivo.
    assert text == kicad_sch.to_kicad_sch(generate.build("robo", MOUNTS, WIRES))[0]


def test_pin_numbers_match_the_netlist():
    schematic = generate.build("robo", MOUNTS, WIRES)
    text, _ = kicad_sch.to_kicad_sch(schematic)
    root = kicad.parse_sexp(text)
    drv = next(
        s for s in _items(_one(root, "lib_symbols"), "symbol") if s[1].endswith("driver-ficticio")
    )
    pins = [p for u in _items(drv, "symbol") for p in _items(u, "pin")]
    assert [(_one(p, "number")[1], _one(p, "name")[1]) for p in pins] == [
        (str(i), t) for i, t in enumerate(schematic.part_pins["teste.driver-ficticio"], start=1)
    ]


def test_pin_type_mapping():
    assert kicad_sch.kicad_pin_type("alimentacao", "saida") == "power_out"
    assert kicad_sch.kicad_pin_type("alimentacao", "entrada") == "power_in"
    assert kicad_sch.kicad_pin_type("terra", "passivo") == "passive"
    assert kicad_sch.kicad_pin_type("pwm", "entrada") == "input"
    assert kicad_sch.kicad_pin_type("motor", "saida") == "output"
    assert kicad_sch.kicad_pin_type("i2c", "bidirecional") == "bidirectional"


def test_vehicle_with_library(tmp_path):
    robot = Robot.model_validate(vehicle.robot_dict())
    library = vehicle.library()
    schematic = generate.from_robot(robot, library)
    path = kicad_sch.write_schematic(schematic, tmp_path, library)
    assert path.name == f"{robot.name}.kicad_sch"
    text = path.read_text(encoding="utf-8")
    assert schematic_nets(text) == netlist_nets(schematic)
    _no_overlap(kicad_sch.to_kicad_sch(schematic, library)[1])


def _example():
    robot = load_robot(EXAMPLE)
    library = load_library(PARTS).parts
    return generate.from_robot(robot, library), library


def test_example_robot_4_wheels(tmp_path):
    schematic, library = _example()
    text, placements = kicad_sch.to_kicad_sch(schematic, library)
    nets = schematic_nets(text)
    assert nets == netlist_nets(schematic)
    assert len(nets) == 10  # POS, NEG e 8 fios de motor
    assert len(placements) == 7
    _no_overlap(placements)
    root = kicad.parse_sexp(text)
    assert _one(root, "version")[1] == kicad_sch.FILE_VERSION
    # Tipos eletricos vindos da biblioteca de pecas.
    types = {}
    for sym in _items(_one(root, "lib_symbols"), "symbol"):
        for unit in _items(sym, "symbol"):
            for pin in _items(unit, "pin"):
                types[(sym[1].split(":")[1], _one(pin, "name")[1])] = pin[1]
    assert types[("generico.lipo-3s-2200mah-30c", "POS")] == "power_out"
    assert types[("pololu.dual-vnh5019-shield", "VIN")] == "power_in"
    assert types[("pololu.dual-vnh5019-shield", "GND")] == "passive"
    assert types[("pololu.dual-vnh5019-shield", "M1A")] == "output"
    # Pinos declarados que nenhum fio usa entram no simbolo, marcados nao conectados.
    assert ("pololu.dual-vnh5019-shield", "M1PWM") in types
    unused = [
        p.name
        for pins in kicad_sch.symbol_pins(schematic, library).values()
        for p in pins
        if not p.used
    ]
    assert "M1PWM" in unused and "VIN" not in unused
    assert len(_items(root, "no_connect")) > 0
    # Arquivo gravado igual ao texto.
    path = kicad_sch.write_schematic(schematic, tmp_path, library)
    assert path.read_text(encoding="utf-8") == text


def test_cli_generate_writes_kicad_sch(tmp_path, capsys):
    from tests.test_circuit_generate import _cli

    out = tmp_path / "esquema"
    code = _cli(["circuit", "generate", str(EXAMPLE), "--out", str(out), "--parts", str(PARTS)])
    assert code == 0
    assert "esquema do KiCad" in capsys.readouterr().out
    (sch_file,) = out.glob("*.kicad_sch")
    (net_file,) = out.glob("*.net")
    netlist = kicad.read_netlist(net_file.read_text(encoding="utf-8"))
    want = {n.name.lstrip("/"): {(x.ref, x.pin) for x in n.nodes} for n in netlist.nets}
    assert schematic_nets(sch_file.read_text(encoding="utf-8")) == want


# --- kicad-cli ------------------------------------------------------------------------


def find_kicad_cli() -> str:
    """Caminho do kicad-cli (BANCADA_KICAD_CLI ou PATH). Sem ele: pula o teste,
    ou falha se BANCADA_KICAD_REQUIRED=1 (o CI liga isso)."""
    exe = os.environ.get("BANCADA_KICAD_CLI") or shutil.which("kicad-cli")
    if exe:
        return exe
    reason = (
        "kicad-cli não encontrado (nem no PATH nem em BANCADA_KICAD_CLI); "
        "o teste que abre o .kicad_sch no KiCad não rodou"
    )
    if os.environ.get("BANCADA_KICAD_REQUIRED") == "1":
        pytest.fail(reason + ", e BANCADA_KICAD_REQUIRED=1 exige o KiCad")
    pytest.skip(reason)


def test_find_kicad_cli_skips_or_fails(monkeypatch):
    monkeypatch.delenv("BANCADA_KICAD_CLI", raising=False)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.delenv("BANCADA_KICAD_REQUIRED", raising=False)
    with pytest.raises(pytest.skip.Exception, match="kicad-cli não encontrado"):
        find_kicad_cli()
    monkeypatch.setenv("BANCADA_KICAD_REQUIRED", "1")
    with pytest.raises(pytest.fail.Exception, match="BANCADA_KICAD_REQUIRED=1"):
        find_kicad_cli()
    monkeypatch.setenv("BANCADA_KICAD_CLI", "/opt/kicad/kicad-cli")
    assert find_kicad_cli() == "/opt/kicad/kicad-cli"


def test_kicad_cli_exports_the_same_nets(tmp_path):
    exe = find_kicad_cli()
    schematic, library = _example()
    sch = kicad_sch.write_schematic(schematic, tmp_path, library)
    out = tmp_path / "do_kicad.net"
    done = subprocess.run(
        [exe, "sch", "export", "netlist", "--output", str(out), str(sch)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    exported = kicad.read_netlist(out.read_text(encoding="utf-8"))
    assert sorted(c.ref for c in exported.components) == sorted(c.ref for c in schematic.components)
    # Pinos sem ligacao viram nets "unconnected-(...)" no KiCad; ficam de fora.
    got = {
        net.name: {(n.ref, n.pin) for n in net.nodes}
        for net in exported.nets
        if not net.name.startswith("unconnected-")
    }
    want = {net.name: {(n.ref, n.pin) for n in net.nodes} for net in schematic.nets}
    assert got == want
