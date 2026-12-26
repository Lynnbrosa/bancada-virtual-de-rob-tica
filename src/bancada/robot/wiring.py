"""Fios do robo: pontas em pino ou em terminal, expansao e checagens (Fase 6B).

Uma ponta de fio e "montagem.nome". `nome` pode ser:
- um pino da peca montada (pecas com bloco `pins`);
- um terminal: o grupo de pinos com aquele `terminal`, ou, em peca sem `pins`, o
  nome que a compilacao ja conhecia (power, m1, vin, out).

As checagens so olham o que da para afirmar com os dados das pecas. Peca sem
`pins` nao e checada, e o resultado diz quais ficaram de fora.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from bancada.parts.geometry import Pin, PinDirection, PinRole
from bancada.parts.schema import Battery, DCGearMotor, MotorDriver, PartBase
from bancada.robot.schema import Robot, Wire


class WiringError(ValueError):
    pass


def split(endpoint: str) -> tuple[str, str]:
    mount, name = endpoint.split(".", 1)
    return mount, name


def _part_of(robot: Robot, library: dict[str, PartBase], mount_name: str) -> PartBase:
    for mount in robot.mounts:
        if mount.name == mount_name:
            if mount.part not in library:
                raise WiringError(
                    f"montagem '{mount_name}': peça '{mount.part}' não está na biblioteca"
                )
            return library[mount.part]
    raise WiringError(f"fio cita a montagem '{mount_name}', que não existe")


def pins_of(part: PartBase, name: str) -> list[Pin]:
    """Pinos que uma ponta `nome` representa: o pino com esse nome, ou os pinos do
    terminal com esse nome, na ordem declarada. Lista vazia: a peca nao tem pinos
    para esse nome (ponta de terminal em peca sem bloco `pins`)."""
    for pin in part.pins:
        if pin.name == name:
            return [pin]
    return [pin for pin in part.pins if pin.terminal == name]


def terminal_of(part: PartBase, name: str) -> str:
    """Terminal a que a ponta pertence. Pino sem terminal devolve o proprio nome."""
    for pin in part.pins:
        if pin.name == name:
            return pin.terminal or pin.name
    return name


def terminal_links(robot: Robot, library: dict[str, PartBase], mount: str, terminal: str):
    """Terminais ligados ao terminal `mount.terminal`, como {(montagem, terminal)}.

    Vale para fio de terminal e para fio de pino: cada ponta e reduzida ao terminal
    do seu pino. E o que a compilacao usa para achar o canal do driver e a bateria.
    """
    found: set[tuple[str, str]] = set()
    for wire in robot.wires:
        ends = []
        for endpoint in (wire.a, wire.b):
            m, name = split(endpoint)
            ends.append((m, terminal_of(_part_of(robot, library, m), name)))
        if ends[0] == (mount, terminal):
            found.add(ends[1])
        elif ends[1] == (mount, terminal):
            found.add(ends[0])
    return found


def _pair(a: list[Pin], b: list[Pin]) -> list[tuple[Pin, Pin]] | None:
    """Casa os pinos de dois terminais: alimentacao com alimentacao, terra com
    terra, o resto na ordem declarada. None quando nao da para casar um a um."""
    if len(a) != len(b) or not a:
        return None
    pairs: list[tuple[Pin, Pin]] = []
    rest_a, rest_b = list(a), list(b)
    for role in (PinRole.ALIMENTACAO, PinRole.TERRA):
        ra = [p for p in rest_a if p.role is role]
        rb = [p for p in rest_b if p.role is role]
        if len(ra) != len(rb):
            return None
        pairs += list(zip(ra, rb, strict=True))
        rest_a = [p for p in rest_a if p.role is not role]
        rest_b = [p for p in rest_b if p.role is not role]
    pairs += list(zip(rest_a, rest_b, strict=True))
    order = {id(p): i for i, p in enumerate(a)}
    return sorted(pairs, key=lambda pair: order[id(pair[0])])


def expand_terminal_wires(robot: Robot, library: dict[str, PartBase]) -> Robot:
    """Troca cada fio de terminal pelos fios de seus pinos e renumera os ids
    (w1, w2...). Fio cujas pecas nao tem pinos, ou cujos terminais nao casam um a
    um, fica como esta. Fio que ja e de pino fica como esta."""
    wires: list[tuple[str, str]] = []
    for wire in robot.wires:
        (ma, na), (mb, nb) = split(wire.a), split(wire.b)
        pa, pb = _part_of(robot, library, ma), _part_of(robot, library, mb)
        is_pin_a = any(p.name == na for p in pa.pins)
        is_pin_b = any(p.name == nb for p in pb.pins)
        pairs = None if (is_pin_a or is_pin_b) else _pair(pins_of(pa, na), pins_of(pb, nb))
        if pairs is None:
            wires.append((wire.a, wire.b))
        else:
            wires += [(f"{ma}.{x.name}", f"{mb}.{y.name}") for x, y in pairs]
    new = [Wire(id=f"w{i + 1}", a=a, b=b) for i, (a, b) in enumerate(wires)]
    return robot.model_copy(update={"wires": new})


# --------------------------------------------------------------------------
# Checagens
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Finding:
    severity: str  # "erro" ou "aviso"
    rule: str  # tensao | polaridade | saida_em_saida | pino_obrigatorio | ligacao
    message: str
    wires: tuple[str, ...] = ()
    pins: tuple[str, ...] = ()


@dataclass(frozen=True)
class WiringReport:
    findings: tuple[Finding, ...]
    # Montagens cuja peca nao tem bloco `pins`: nada foi checado nelas.
    unchecked: tuple[str, ...]

    @property
    def errors(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.severity == "erro")


def _fmt_v(value: float) -> str:
    return f"{value:.3g} V".replace(".", ",")


def check_wiring(robot: Robot, library: dict[str, PartBase]) -> WiringReport:
    """Checa as ligacoes eletricas do robo contra os pinos das pecas.

    Regras (uma por funcao abaixo, um teste por regra):
    - ligacao: ponta que nao existe na peca.
    - polaridade: pino de alimentacao ligado a pino de terra.
    - saida_em_saida: duas saidas na mesma rede.
    - tensao: faixa da fonte fora da faixa de quem recebe.
    - pino_obrigatorio: pino marcado `required` sem nenhum fio.
    - ligacao, tambem: cada motor em um canal de um driver, cada driver em uma
      bateria (`drive_topology`). Vale para peca sem `pins`.
    """
    findings: list[Finding] = []
    parts: dict[str, PartBase] = {}
    for mount in robot.mounts:
        if mount.part in library:
            parts[mount.name] = library[mount.part]
    unchecked = tuple(sorted(m for m, p in parts.items() if not p.pins))

    # Cada fio vira ligacoes pino a pino. Chave do pino: "montagem.pino".
    links: list[tuple[str, str, str]] = []  # (id do fio, pino a, pino b)
    pin_index: dict[str, Pin] = {
        f"{m}.{pin.name}": pin for m, part in parts.items() for pin in part.pins
    }
    for wire in robot.wires:
        (ma, na), (mb, nb) = split(wire.a), split(wire.b)
        if ma not in parts or mb not in parts:
            missing = ma if ma not in parts else mb
            findings.append(
                Finding(
                    "erro",
                    "ligacao",
                    f"fio {wire.id}: a montagem '{missing}' não existe",
                    (wire.id,),
                )
            )
            continue
        pa, pb = parts[ma], parts[mb]
        if not pa.pins or not pb.pins:
            continue
        la, lb = pins_of(pa, na), pins_of(pb, nb)
        for side, found, m in ((wire.a, la, ma), (wire.b, lb, mb)):
            if not found:
                findings.append(
                    Finding(
                        "erro",
                        "ligacao",
                        f"fio {wire.id}: '{side}' não é pino nem terminal da peça de '{m}'",
                        (wire.id,),
                    )
                )
        if not la or not lb:
            continue
        # Um pino de cada lado e ligacao explicita: vale como esta, e e ela que as
        # regras abaixo julgam. Terminal com terminal e casado por papel.
        pairs = [(la[0], lb[0])] if len(la) == 1 and len(lb) == 1 else _pair(la, lb)
        if pairs is None:
            findings.append(
                Finding(
                    "erro",
                    "ligacao",
                    f"fio {wire.id}: os terminais '{wire.a}' e '{wire.b}' não casam pino a pino; "
                    "ligue os pinos um a um",
                    (wire.id,),
                )
            )
            continue
        links += [(wire.id, f"{ma}.{x.name}", f"{mb}.{y.name}") for x, y in pairs]

    findings += _check_polarity(links, pin_index)
    nets = _nets(links)
    findings += _check_outputs(nets, pin_index)
    findings += _check_voltage(nets, pin_index)
    findings += _check_required(links, pin_index)
    # Com uma ponta que nao existe, a topologia so repetiria o mesmo erro.
    if not any(f.rule == "ligacao" for f in findings):
        findings += drive_topology(robot, library).findings
    return WiringReport(tuple(findings), unchecked)


@dataclass(frozen=True)
class DriveLink:
    motor: str  # montagem do motor
    driver: str  # montagem do driver
    channel: int


@dataclass(frozen=True)
class DriveTopology:
    links: tuple[DriveLink, ...]
    batteries: tuple[str, ...]
    findings: tuple[Finding, ...]


def drive_topology(robot: Robot, library: dict[str, PartBase]) -> DriveTopology:
    """Motor -> canal do driver -> bateria. E a unica leitura dessa cadeia: a
    compilacao monta os motores com ela e a vista eletrica mostra os mesmos erros."""
    parts = {m.name: library[m.part] for m in robot.mounts if m.part in library}
    findings: list[Finding] = []
    links: list[DriveLink] = []
    used: dict[tuple[str, int], str] = {}
    supply: dict[str, str | None] = {}  # driver -> bateria (None: com erro, ja acusado)

    def wires_at(mount: str, terminal: str) -> tuple[str, ...]:
        found = []
        for wire in robot.wires:
            for endpoint in (wire.a, wire.b):
                m, name = split(endpoint)
                if m == mount and terminal_of(parts[m], name) == terminal:
                    found.append(wire.id)
        return tuple(dict.fromkeys(found))

    def error(message: str, mount: str, terminal: str) -> None:
        findings.append(Finding("erro", "ligacao", message, wires_at(mount, terminal)))

    def only_link(mount: str, terminal: str) -> tuple[str, str] | None:
        found = sorted(terminal_links(robot, library, mount, terminal))
        if len(found) == 1:
            return found[0]
        # Terminal solto com pino obrigatorio: a regra pino_obrigatorio ja acusa.
        reported = any(p.required for p in pins_of(parts[mount], terminal))
        if found or not reported:
            message = f"terminal '{mount}.{terminal}' precisa de exatamente uma ligação"
            detail = f" ({', '.join('.'.join(f) for f in found)})" if found else ""
            error(f"{message}; achei {len(found)}{detail}", mount, terminal)
        return None

    def battery_of(driver: str) -> str | None:
        end = only_link(driver, "vin")
        if end is None:
            return None
        if not isinstance(parts[end[0]], Battery) or end[1] != "out":
            error(f"'{driver}.vin' tem que estar ligado a '<bateria>.out'", driver, "vin")
            return None
        return end[0]

    for motor, part in parts.items():
        if not isinstance(part, DCGearMotor):
            continue
        end = only_link(motor, "power")
        if end is None:
            continue
        driver, terminal = end
        if not isinstance(parts[driver], MotorDriver):
            error(f"motor '{motor}' tem que estar ligado a um driver", motor, "power")
            continue
        channels = parts[driver].channels
        match = re.fullmatch(r"m(\d+)", terminal)
        if not match or not 1 <= int(match.group(1)) <= channels:
            error(
                f"terminal '{driver}.{terminal}' inválido; o driver tem canais m1 a m{channels}",
                motor,
                "power",
            )
            continue
        channel = int(match.group(1))
        if (driver, channel) in used:
            error(f"canal '{driver}.{terminal}' ligado a dois motores", driver, terminal)
            continue
        used[driver, channel] = motor
        if driver not in supply:
            supply[driver] = battery_of(driver)
        links.append(DriveLink(motor, driver, channel))

    batteries = tuple(sorted({b for b in supply.values() if b is not None}))
    if len(batteries) > 1:
        message = "a bancada suporta exatamente uma bateria alimentando os drivers; achei "
        findings.append(Finding("erro", "ligacao", message + ", ".join(batteries)))
    return DriveTopology(tuple(links), batteries, tuple(findings))


def _nets(links: list[tuple[str, str, str]]) -> list[tuple[set[str], set[str]]]:
    """Redes eletricas: conjuntos de pinos ligados entre si, com os fios de cada uma.
    Uniao de conjuntos disjuntos (union-find) sobre os pinos."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, a, b in links:
        parent[find(a)] = find(b)
    groups: dict[str, tuple[set[str], set[str]]] = {}
    for wire_id, a, b in links:
        pins, wires = groups.setdefault(find(a), (set(), set()))
        pins.update((a, b))
        wires.add(wire_id)
    return list(groups.values())


def _check_polarity(links, pin_index) -> list[Finding]:
    out = []
    for wire_id, a, b in links:
        roles = {pin_index[a].role, pin_index[b].role}
        if roles == {PinRole.ALIMENTACAO, PinRole.TERRA}:
            out.append(
                Finding(
                    "erro",
                    "polaridade",
                    f"fio {wire_id}: polaridade invertida, '{a}' e '{b}' ligam "
                    "alimentação em terra",
                    (wire_id,),
                    (a, b),
                )
            )
    return out


def _check_outputs(nets, pin_index) -> list[Finding]:
    out = []
    for pins, wires in nets:
        sources = sorted(p for p in pins if pin_index[p].direction is PinDirection.SAIDA)
        if len(sources) > 1:
            out.append(
                Finding(
                    "erro",
                    "saida_em_saida",
                    f"saída ligada em saída: {', '.join(sources)} estão na mesma rede",
                    tuple(sorted(wires)),
                    tuple(sources),
                )
            )
    return out


def _check_voltage(nets, pin_index) -> list[Finding]:
    """Em cada rede com exatamente uma saida, a faixa da saida tem que caber na
    faixa de cada pino que recebe. Pino de alimentacao, pwm, encoder, i2c ou sinal
    fora da faixa e erro. Pino de papel `motor` e tratado a parte: a saida de uma
    ponte H vai ate a tensao que a alimenta, entao comparar a faixa nominal da ponte
    com a do motor acusaria todo robo; a comparacao com a tensao real da bateria e
    feita em `_check_motor_supply`."""
    out = []
    for pins, wires in nets:
        sources = [p for p in pins if pin_index[p].direction is PinDirection.SAIDA]
        if len(sources) != 1:
            continue
        src = pin_index[sources[0]]
        if src.role is PinRole.MOTOR or src.voltage_min is None or src.voltage_max is None:
            continue
        for name in sorted(pins):
            pin = pin_index[name]
            if name == sources[0] or pin.role is PinRole.TERRA:
                continue
            if pin.voltage_min is None or pin.voltage_max is None:
                continue
            if src.voltage_max.si > pin.voltage_max.si:
                out.append(
                    Finding(
                        "erro",
                        "tensao",
                        f"tensão incompatível: '{sources[0]}' entrega até "
                        f"{_fmt_v(src.voltage_max.si)} e '{name}' aceita até "
                        f"{_fmt_v(pin.voltage_max.si)}",
                        tuple(sorted(wires)),
                        (sources[0], name),
                    )
                )
            elif (
                pin.role is PinRole.ALIMENTACAO
                and pin.direction is PinDirection.ENTRADA
                and src.voltage_min.si < pin.voltage_min.si
            ):
                out.append(
                    Finding(
                        "erro",
                        "tensao",
                        f"tensão incompatível: '{sources[0]}' pode cair a "
                        f"{_fmt_v(src.voltage_min.si)} e '{name}' precisa de pelo menos "
                        f"{_fmt_v(pin.voltage_min.si)}",
                        tuple(sorted(wires)),
                        (sources[0], name),
                    )
                )
    return out


def _check_required(links, pin_index) -> list[Finding]:
    wired = {p for _, a, b in links for p in (a, b)}
    out = []
    for name in sorted(pin_index):
        if pin_index[name].required and name not in wired:
            out.append(
                Finding(
                    "erro",
                    "pino_obrigatorio",
                    f"pino obrigatório sem ligação: '{name}'",
                    (),
                    (name,),
                )
            )
    return out


def check_motor_supply(robot: Robot, library: dict[str, PartBase]) -> list[Finding]:
    """Aviso quando a fonte que alimenta a ponte pode passar da tensao do pino do
    motor. A saida de uma ponte H nao passa da tensao de alimentacao da ponte, entao
    o maximo que o motor ve e o maximo da fonte ligada ao terminal de alimentacao do
    mesmo driver. E aviso, nao erro: a tensao do pino do motor e a nominal, nao um
    limite absoluto."""
    out: list[Finding] = []
    parts = {m.name: library[m.part] for m in robot.mounts if m.part in library}
    for mount, part in parts.items():
        motor_pins = [
            p for p in part.pins if p.role is PinRole.MOTOR and p.direction is PinDirection.PASSIVO
        ]
        if not motor_pins:
            continue
        terminal = motor_pins[0].terminal or motor_pins[0].name
        for drv_name, _ in terminal_links(robot, library, mount, terminal):
            driver = parts.get(drv_name)
            if driver is None:
                continue
            supply = [
                p
                for p in driver.pins
                if p.role is PinRole.ALIMENTACAO and p.direction is PinDirection.ENTRADA
            ]
            for sup in supply:
                for src_name, src_term in terminal_links(
                    robot, library, drv_name, sup.terminal or sup.name
                ):
                    source = parts.get(src_name)
                    if source is None:
                        continue
                    outs = [
                        p
                        for p in pins_of(source, src_term)
                        if p.role is PinRole.ALIMENTACAO and p.direction is PinDirection.SAIDA
                    ]
                    limit = max(p.voltage_max.si for p in motor_pins if p.voltage_max is not None)
                    for o in outs:
                        if o.voltage_max is not None and o.voltage_max.si > limit:
                            over = o.voltage_max.si / limit - 1
                            out.append(
                                Finding(
                                    "aviso",
                                    "tensao",
                                    f"'{mount}' pode receber até {_fmt_v(o.voltage_max.si)} de "
                                    f"'{src_name}' pelo driver '{drv_name}'; a tensão nominal do "
                                    f"motor é {_fmt_v(limit)} ({over:+.0%})".replace(".", ","),
                                    (),
                                    (f"{src_name}.{o.name}",),
                                )
                            )
    return out
