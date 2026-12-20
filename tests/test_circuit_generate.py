"""Esquema inicial a partir do robo: quem liga em quem.

O teste de ida e volta (gerar o .net e ler com o leitor de `kicad.py`) prova que
os dois lados concordam entre si; nao prova que o KiCad abre o arquivo.
"""

import pytest
import yaml

from bancada.circuit import generate, kicad
from bancada.robot.schema import Robot
from tests import vehicle
from tests.test_parts import FIXTURES as PART_FIXTURES

MOUNTS = [
    ("bat", "teste.bateria-ficticia"),
    ("drv_a", "teste.driver-ficticio"),
    ("motor_fl", "teste.motor-ficticio"),
    ("motor_fr", "teste.motor-ficticio"),
    ("solto", "teste.imu-ficticio"),
]
WIRES = [
    ("drv_a.vin", "bat.out"),
    ("motor_fl.power", "drv_a.m1"),
    ("motor_fr.power", "drv_a.m2"),
]


def test_build_from_plain_pairs():
    schematic = generate.build("robo", MOUNTS, WIRES, {"bat": "BT", "motor_fl": "M"})
    assert [(c.ref, c.mount, c.pins) for c in schematic.components] == [
        ("BT1", "bat", ("out",)),
        ("U1", "drv_a", ("m1", "m2", "vin")),
        ("M1", "motor_fl", ("power",)),
        ("U2", "motor_fr", ("power",)),
        ("U3", "solto", ()),
    ]
    assert [(n.code, n.name) for n in schematic.nets] == [
        (1, "/bat.out"),
        (2, "/drv_a.m1"),
        (3, "/drv_a.m2"),
    ]
    assert [(n.ref, n.pin, n.terminal) for n in schematic.nets[0].nodes] == [
        ("BT1", "1", "out"),
        ("U1", "3", "vin"),
    ]
    assert [c.mount for c in schematic.unconnected] == ["solto"]


def test_wires_that_touch_become_one_net():
    mounts = [("bat", "p.bat"), ("a", "p.drv"), ("b", "p.drv"), ("c", "p.drv")]
    wires = [("a.vin", "bat.out"), ("c.vin", "b.vin"), ("b.vin", "bat.out")]
    schematic = generate.build("robo", mounts, wires)
    assert len(schematic.nets) == 1
    assert sorted(n.mount for n in schematic.nets[0].nodes) == ["a", "b", "bat", "c"]


def test_pin_numbers_mean_the_same_terminal_in_every_mount_of_a_part():
    # Dois drivers da mesma peca usando terminais diferentes: o pino 2 tem que
    # ser "m2" nos dois, e a lista de pinos da peca (libpart) tem que concordar.
    mounts = [("bat", "p.bat"), ("drv_a", "p.drv"), ("drv_b", "p.drv"), ("m", "p.motor")]
    wires = [("drv_a.vin", "bat.out"), ("drv_b.vin", "bat.out"), ("m.power", "drv_b.m2")]
    wires.append(("drv_a.m1", "m.aux"))
    schematic = generate.build("robo", mounts, wires)
    assert schematic.part_pins["p.drv"] == ("m1", "m2", "vin")
    by_end = {(n.mount, n.terminal): n.pin for net in schematic.nets for n in net.nodes}
    assert by_end[("drv_a", "vin")] == by_end[("drv_b", "vin")] == "3"
    assert by_end[("drv_a", "m1")] == "1"
    assert by_end[("drv_b", "m2")] == "2"
    text = generate.to_kicad_net(schematic)
    tree = kicad.parse_sexp(text)
    (libparts,) = [x for x in tree[1:] if x[0] == "libparts"]
    (drv,) = [x for x in libparts[1:] if ["part", "p.drv"] in x]
    (pins,) = [x for x in drv[1:] if x[0] == "pins"]
    assert [(p[1][1], p[2][1]) for p in pins[1:]] == [("1", "m1"), ("2", "m2"), ("3", "vin")]


def test_kicad_netlist_round_trip_through_our_reader():
    schematic = generate.build("robo", MOUNTS, WIRES)
    netlist = kicad.read_netlist(generate.to_kicad_net(schematic))
    assert [(c.ref, c.value) for c in netlist.components] == [
        (c.ref, c.part) for c in schematic.components
    ]
    assert netlist.component("U2").fields["Montagem"] == "drv_a"
    assert [(n.code, n.name) for n in netlist.nets] == [
        (str(n.code), n.name) for n in schematic.nets
    ]
    for got, want in zip(netlist.nets, schematic.nets, strict=True):
        assert [(x.ref, x.pin, x.pin_function) for x in got.nodes] == [
            (x.ref, x.pin, x.terminal) for x in want.nodes
        ]
    # Mesma entrada, mesmo arquivo (sem data nem identificador aleatorio).
    assert generate.to_kicad_net(schematic) == generate.to_kicad_net(
        generate.build("robo", MOUNTS, WIRES)
    )


def test_readable_text():
    text = generate.to_text(generate.build("robo", MOUNTS, WIRES, {"bat": "BT"}))
    assert "Esquema inicial de robo" in text
    assert "  BT1  bat  (teste.bateria-ficticia)  terminais: out" in text
    assert "  /bat.out: bat.out [BT1 pino 1]  <->  drv_a.vin [U1 pino 3]" in text
    assert "Sem ligação" in text
    assert "Sem footprints" in text


def test_wire_errors():
    with pytest.raises(generate.GenerateError, match="não existe no robô"):
        generate.build("robo", MOUNTS, [("fantasma.vin", "bat.out")])
    with pytest.raises(generate.GenerateError, match="mal escrita"):
        generate.build("robo", MOUNTS, [("bat", "drv_a.vin")])
    with pytest.raises(generate.GenerateError, match="mesmo nome"):
        generate.build("robo", [("bat", "x"), ("bat", "y")], [])


def test_from_robot_and_files(tmp_path):
    robot = Robot.model_validate(vehicle.robot_dict())
    schematic = generate.from_robot(robot, vehicle.library())
    refs = {c.mount: c.ref for c in schematic.components}
    # Prefixo pela categoria da peca: bateria BT, motores M, drivers U.
    assert refs["bat"] == "BT1"
    assert refs["drv_a"] == "U1"
    assert refs["drv_b"] == "U2"
    assert sorted(r for m, r in refs.items() if m.startswith("motor_")) == ["M1", "M2", "M3", "M4"]
    # Os dois drivers na mesma bateria: uma net de 3 pontas; cada motor num canal.
    sizes = sorted(len(n.nodes) for n in schematic.nets)
    assert sizes == [2, 2, 2, 2, 3]
    assert schematic.unconnected == ()

    net_path, text_path = generate.write_files(schematic, tmp_path / "saida")
    assert net_path.name == f"{robot.name}.net"
    netlist = kicad.read_netlist(net_path.read_text(encoding="utf-8"))
    assert len(netlist.components) == len(robot.mounts)
    assert len(netlist.nets) == 5
    assert "Ligações" in text_path.read_text(encoding="utf-8")


def _cli(argv: list[str]) -> int:
    """O mesmo que `bancada circuit ...` fara quando o gancho entrar em bancada.cli."""
    import argparse

    from bancada.circuit.cli import add_parsers

    parser = argparse.ArgumentParser(prog="bancada")
    add_parsers(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(argv)
    return args.func(args)


def test_cli_generate(tmp_path, capsys):
    # Robo e pecas ficticios dos testes, gravados num arquivo temporario: o teste
    # nao depende de examples/ nem de parts/.
    robot_file = tmp_path / "robo.yaml"
    robot_file.write_text(yaml.safe_dump(vehicle.robot_dict()), encoding="utf-8")
    out = tmp_path / "esquema"
    code = _cli(
        ["circuit", "generate", str(robot_file), "--out", str(out), "--parts", str(PART_FIXTURES)]
    )
    assert code == 0
    assert "não foi conferida contra o KiCad" in capsys.readouterr().out
    (net_file,) = out.glob("*.net")
    netlist = kicad.read_netlist(net_file.read_text(encoding="utf-8"))
    assert [c.ref for c in netlist.components] == ["BT1", "U1", "U2", "M1", "M2", "M3", "M4"]
    battery_net = netlist.net_of("BT1", "1")
    assert sorted(n.ref for n in battery_net.nodes) == ["BT1", "U1", "U2"]


def test_cli_import_lists_what_is_not_simulated(capsys):
    assert _cli(["circuit", "import", "tests/fixtures/circuit/ponte_h.net"]) == 0
    out = capsys.readouterr().out
    assert "9 componentes, 9 nets" in out
    assert "R1 net__q2_s 0 0.1" in out
    assert "Q1 (PMOS_ficticio): sem modelo SPICE" in out
    assert _cli(["circuit", "import", "tests/fixtures/circuit/nao_existe.net"]) == 1
