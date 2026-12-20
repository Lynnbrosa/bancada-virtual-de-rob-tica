"""Compila Robot + Scenario + biblioteca para um modelo MuJoCo (MJCF).

Convencoes do arquivo do robo:
- Todas as poses (corpos e montagens) sao dadas no referencial do robo, na
  configuracao de montagem: x para a frente, z para cima, z = 0 no chao.
- A junta fica na origem do corpo filho; `axis` e dado no referencial do filho.
- O corpo que nao e filho de nenhuma junta e a raiz e recebe uma junta livre;
  com `base: fixed` no robo, a raiz fica presa ao mundo, sem junta.

O MJCF gerado e texto: da para salvar, abrir no visualizador do MuJoCo e auditar.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import quoteattr

import mujoco
import numpy as np

from bancada.parts.schema import Battery, DCGearMotor, MotorDriver, PartBase
from bancada.power.motor import derive_motor_constants
from bancada.robot.schema import Body, Box, Cylinder, Mesh, Pose, Robot, Solid, Sphere
from bancada.robot.solid import SolidBody, SolidError, build_solid_body, piece_doc
from bancada.robot.wiring import WiringError, check_wiring, terminal_links
from bancada.scenario.schema import Scenario
from bancada.scenario.worlds import WorldError, WorldXml, world_mjcf

# Folga inicial entre o robo e o chao, para nao nascer penetrando. O robo cai
# essa distancia no primeiro instante (1 mm: desprezivel frente a qualquer cota).
SPAWN_CLEARANCE = 0.001
# Raio da esfera que representa a massa de uma peca montada. A peca entra como
# massa quase pontual na posicao da montagem; a inercia propria dela e desprezada
# (para 0,2 kg e 5 mm, 2/5 * m * r^2 = 2e-6 kg*m^2).
MOUNT_MASS_RADIUS = 0.005
# Inercia somada a junta acionada quando a peca do motor nao informa a inercia do
# rotor (kg*m^2, no eixo de saida). E uma regularizacao numerica, nao um dado da
# peca: sem ela a roda fica leve demais e a simulacao de roda patinando oscila
# (a tracao no limite saiu 6,6% abaixo do analitico). Resultados de regime nao
# dependem do valor: tests/test_incline.py confere com 10 vezes mais inercia.
# Transitorios (aceleracao, tempo de resposta) dependem, e ficam nao validados
# ate a inercia ser medida.
DEFAULT_ROTOR_INERTIA = 1e-3
_FILE_UNIT_SCALE = {"mm": 0.001, "cm": 0.01, "m": 1.0, "in": 0.0254}


class CompileError(ValueError):
    pass


def rotation_from_rpy(rpy: tuple[float, float, float]) -> np.ndarray:
    """Matriz de rotacao de roll, pitch, yaw extrinsecos (convencao do URDF):
    R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = (
        math.cos(r),
        math.sin(r),
        math.cos(p),
        math.sin(p),
        math.cos(y),
        math.sin(y),
    )
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _quat(rot: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(rot).reshape(9))
    return q


def _fmt(values) -> str:
    return " ".join(f"{float(v):.9g}" for v in np.atleast_1d(values))


@dataclass(frozen=True)
class MotorSlot:
    """Um motor montado: quem ele e, que junta aciona, em que driver esta ligado."""

    mount: str
    part: DCGearMotor
    joint: str
    wheel_body: str
    driver_mount: str
    driver_part: MotorDriver
    driver_channel: int
    actuator_id: int
    dof: int


@dataclass
class Compiled:
    xml: str
    model: mujoco.MjModel
    robot: Robot
    scenario: Scenario
    motors: list[MotorSlot]
    battery_mount: str
    battery: Battery
    root_body: str
    # Rotacao do mundo (rampa) e direcao "morro acima" em coordenadas do mundo.
    world_rotation: np.ndarray = field(repr=False)
    uphill: np.ndarray = field(repr=False)
    friction: float = 0.0
    # O mundo como entrou no MJCF: avisos e a marca de modelo aproximado.
    world: WorldXml | None = None
    # A raiz esta presa ao mundo (Robot.base == "fixed"): nao ha velocidade de raiz.
    fixed_base: bool = False


def _other_end(
    robot: Robot, library: dict[str, PartBase], mount: str, terminal: str
) -> tuple[str, str]:
    """O terminal ligado a `mount.terminal`. Aceita fio de terminal e fio de pino
    (robot/wiring.py reduz cada ponta ao terminal do seu pino)."""
    try:
        found = sorted(terminal_links(robot, library, mount, terminal))
    except WiringError as exc:
        raise CompileError(str(exc)) from exc
    if len(found) != 1:
        raise CompileError(
            f"terminal '{mount}.{terminal}' precisa de exatamente uma ligacao; achei {len(found)}"
        )
    return found[0]


def _relative(parent: Pose | None, child: Pose) -> tuple[np.ndarray, np.ndarray]:
    rc = rotation_from_rpy(child.rpy)
    pc = np.array(child.xyz)
    if parent is None:
        return pc, rc
    rp = rotation_from_rpy(parent.rpy)
    return rp.T @ (pc - np.array(parent.xyz)), rp.T @ rc


def _mesh_asset(name: str, vertices: np.ndarray, faces: np.ndarray, *, exact: bool) -> str:
    """Malha embutida no MJCF. `exact`: a inercia e integrada sobre a malha fechada,
    e nao sobre o fecho convexo (atributo `inertia` da malha, MuJoCo 3)."""
    vertex = " ".join(f"{v:.9g}" for v in np.asarray(vertices, dtype=float).ravel())
    face = " ".join(str(int(i)) for i in np.asarray(faces).ravel())
    inertia = ' inertia="exact"' if exact else ""
    return f'<mesh name={quoteattr(name)} vertex="{vertex}" face="{face}"{inertia}/>'


def build_mjcf(
    robot: Robot,
    library: dict[str, PartBase],
    scenario: Scenario,
    *,
    base_dir: Path | None = None,
    timestep: float = 0.001,
    scenario_dir: Path | None = None,
) -> str:
    """So o MJCF (corpos, juntas, massas, mundo), sem resolver a parte eletrica."""
    return _build(robot, library, scenario, base_dir, timestep, scenario_dir)[0]


def _half_width(robot: Robot) -> float:
    """Maior |y| que o robo ocupa (conservador). Serve para nascer apoiado na
    parede curva de um cano (scenario/worlds.py, pipe_wall_height)."""
    widest = 0.0
    for body in robot.bodies:
        g = body.geometry
        if isinstance(g, Box):
            reach = max(g.size) / 2
        elif isinstance(g, Cylinder):
            reach = max(g.radius, g.length / 2)
        elif isinstance(g, Sphere):
            reach = g.radius
        else:
            reach = 0.0
        widest = max(widest, abs(body.pose.xyz[1]) + reach)
    return widest


def _build(robot, library, scenario, base_dir, timestep, scenario_dir=None):
    bodies = {b.name: b for b in robot.bodies}
    if len(bodies) != len(robot.bodies):
        raise CompileError("nomes de corpos repetidos")
    joint_of_child = {}
    for joint in robot.joints:
        for name in (joint.parent, joint.child):
            if name not in bodies:
                raise CompileError(f"junta '{joint.name}' cita corpo inexistente '{name}'")
        if joint.child in joint_of_child:
            raise CompileError(f"corpo '{joint.child}' e filho de mais de uma junta")
        if joint.pose != Pose():
            raise CompileError(
                f"junta '{joint.name}': deslocamento de junta ainda nao e suportado; "
                "a junta fica na origem do corpo filho"
            )
        joint_of_child[joint.child] = joint
    roots = [name for name in bodies if name not in joint_of_child]
    if len(roots) != 1:
        raise CompileError(f"o robo precisa de exatamente um corpo raiz; achei {roots}")
    root = roots[0]
    children: dict[str, list[str]] = {name: [] for name in bodies}
    for child, joint in joint_of_child.items():
        children[joint.parent].append(child)

    # --- pecas montadas ---
    def part_of(mount_name: str) -> PartBase:
        mount = mounts[mount_name]
        if mount.part not in library:
            raise CompileError(
                f"montagem '{mount_name}': peca '{mount.part}' nao esta na biblioteca"
            )
        return library[mount.part]

    mounts = {m.name: m for m in robot.mounts}
    if len(mounts) != len(robot.mounts):
        raise CompileError("nomes de montagens repetidos")
    for mount in robot.mounts:
        if mount.body not in bodies:
            raise CompileError(f"montagem '{mount.name}' cita corpo inexistente '{mount.body}'")
        part_of(mount.name)

    # --- mundo ---
    # Geoms do chao, rotacao, origem e atrito vem de scenario/worlds.py. O arquivo
    # de uma varredura 3D e relativo a pasta do cenario (scenario_dir); sem ela,
    # vale a pasta do robo.
    try:
        wx = world_mjcf(
            scenario.world,
            base_dir=scenario_dir or base_dir,
            gravity=scenario.gravity,
            robot_half_width=_half_width(robot),
        )
    except WorldError as exc:
        raise CompileError(str(exc)) from exc
    rw, uphill, mu = wx.rotation, wx.uphill, wx.friction

    assets: list[str] = list(wx.assets)
    geom_common = f'condim="3" friction="{_fmt(mu)} 0.005 0.0001"'

    solids: dict[str, SolidBody] = {}

    def solid_xml(body: Body) -> str:
        """Peca da oficina: malha com massa e inercia, e a colisao (robot/solid.py)."""
        piece = body.geometry.piece
        if piece not in solids:
            try:
                solids[piece] = build_solid_body(piece_doc(robot, piece, base_dir), library)
            except SolidError as exc:
                raise CompileError(f"corpo '{body.name}': {exc}") from exc
            solid = solids[piece]
            assets.append(_mesh_asset(f"peca_{piece}", solid.vertices, solid.faces, exact=True))
            for i, (vertices, faces) in enumerate(solid.hulls):
                assets.append(_mesh_asset(f"peca_{piece}_c{i}", vertices, faces, exact=False))
        solid = solids[piece]
        mass = body.mass if body.mass is not None else solid.mass
        name = quoteattr(body.name)
        if not solid.hulls:
            return (
                f'<geom name={name} type="mesh" mesh={quoteattr("peca_" + piece)} '
                f'mass="{_fmt(mass)}" {geom_common}/>'
            )
        lines = [
            f'<geom name={name} type="mesh" mesh={quoteattr("peca_" + piece)} '
            f'mass="{_fmt(mass)}" contype="0" conaffinity="0"/>'
        ]
        for i in range(len(solid.hulls)):
            lines.append(
                f'<geom name={quoteattr(f"{body.name}_c{i}")} type="mesh" '
                f'mesh={quoteattr(f"peca_{piece}_c{i}")} mass="0" group="3" {geom_common}/>'
            )
        return "\n".join(lines)

    def geom_xml(body: Body) -> str:
        g = body.geometry
        if isinstance(g, Solid):
            return solid_xml(body)
        if body.mass is None:
            raise CompileError(
                f"corpo '{body.name}': informe mass (massa por material entra com a categoria "
                "de materiais da biblioteca)"
            )
        mass = f'mass="{_fmt(body.mass)}"'
        if isinstance(g, Box):
            shape = f'type="box" size="{_fmt(np.array(g.size) / 2)}"'
        elif isinstance(g, Cylinder):
            shape = f'type="cylinder" size="{_fmt([g.radius, g.length / 2])}"'
        elif isinstance(g, Sphere):
            shape = f'type="sphere" size="{_fmt(g.radius)}"'
        elif isinstance(g, Mesh):
            path = Path(g.file)
            if not path.is_absolute():
                path = (base_dir or Path.cwd()) / path
            if path.suffix.lower() not in (".stl", ".obj"):
                raise CompileError(
                    f"corpo '{body.name}': malha {path.suffix} ainda nao e suportada "
                    "(use STL ou OBJ)"
                )
            scale = _FILE_UNIT_SCALE[g.file_unit]
            assets.append(
                f"<mesh name={quoteattr(body.name + '_mesh')} file={quoteattr(str(path))} "
                f'scale="{_fmt([scale] * 3)}"/>'
            )
            shape = f'type="mesh" mesh={quoteattr(body.name + "_mesh")}'
        else:  # pragma: no cover
            raise CompileError(f"geometria desconhecida em '{body.name}'")
        return f"<geom name={quoteattr(body.name)} {shape} {mass} {geom_common}/>"

    motor_mounts = [m for m in robot.mounts if isinstance(library[m.part], DCGearMotor)]
    motor_of_joint = {}
    for mount in motor_mounts:
        if mount.drives_joint is None:
            raise CompileError(f"motor '{mount.name}' sem drives_joint")
        if mount.drives_joint not in {j.name for j in robot.joints}:
            raise CompileError(f"motor '{mount.name}' aciona junta inexistente")
        if mount.drives_joint in motor_of_joint:
            raise CompileError(f"junta '{mount.drives_joint}' acionada por dois motores")
        motor_of_joint[mount.drives_joint] = mount

    def body_xml(name: str, parent: str | None, indent: str) -> list[str]:
        body = bodies[name]
        if parent is None:
            local = np.array(body.pose.xyz) + np.array([0.0, 0.0, SPAWN_CLEARANCE])
            pos = wx.origin + rw @ local
            rot = rw @ rotation_from_rpy(body.pose.rpy)
        else:
            pos, rot = _relative(bodies[parent].pose, body.pose)
        lines = [
            f'{indent}<body name={quoteattr(name)} pos="{_fmt(pos)}" quat="{_fmt(_quat(rot))}">'
        ]
        inner = indent + "  "
        if parent is None:
            # Base fixa: corpo sem junta, filho do mundo, fica soldado a ele.
            if robot.base == "free":
                lines.append(f"{inner}<freejoint name={quoteattr(name + '_free')}/>")
        else:
            joint = joint_of_child[name]
            if joint.type == "fixed":
                pass
            elif joint.type in ("hinge", "slide", "ball"):
                extra = ""
                if joint.name in motor_of_joint:
                    k = derive_motor_constants(library[motor_of_joint[joint.name].part])
                    # Atrito seco da junta = torque de atrito do motorredutor (Kt * I0).
                    extra = f' frictionloss="{_fmt(k.friction_torque)}"'
                    inertia = library[motor_of_joint[joint.name].part].rotor_inertia
                    # Inercia do rotor refletida na saida entra como "armature":
                    # inercia somada a junta, sem massa nem peso.
                    value = inertia.si if inertia is not None else DEFAULT_ROTOR_INERTIA
                    extra += f' armature="{_fmt(value)}"'
                axis = "" if joint.type == "ball" else f' axis="{_fmt(joint.axis)}"'
                lines.append(
                    f'{inner}<joint name={quoteattr(joint.name)} type="{joint.type}"{axis}{extra}/>'
                )
            else:
                raise CompileError(f"junta '{joint.name}': tipo '{joint.type}' so vale para a raiz")
        lines.append(inner + geom_xml(body))
        for mount in robot.mounts:
            if mount.body != name:
                continue
            part = library[mount.part]
            if part.mass is None:
                raise CompileError(f"peca '{part.id}' sem massa; nao da para montar")
            mpos, _ = _relative(body.pose, mount.pose)
            lines.append(
                f'{inner}<geom name={quoteattr("mount_" + mount.name)} type="sphere" '
                f'size="{_fmt(MOUNT_MASS_RADIUS)}" pos="{_fmt(mpos)}" mass="{_fmt(part.mass.si)}" '
                'contype="0" conaffinity="0"/>'
            )
        for child in children[name]:
            lines.extend(body_xml(child, name, inner))
        lines.append(f"{indent}</body>")
        return lines

    body_lines = body_xml(root, None, "    ")
    actuators = [
        f'    <motor name={quoteattr(m.name)} joint={quoteattr(m.drives_joint)} gear="1"/>'
        for m in motor_mounts
    ]
    gravity = f"0 0 {_fmt(-scenario.gravity)}"
    xml = "\n".join(
        [
            f"<mujoco model={quoteattr(robot.name)}>",
            '  <compiler angle="radian" autolimits="true"/>',
            # implicitfast: integra de forma implicita o amortecimento das juntas, que e
            # onde entra a forca contraeletromotriz dos motores (ver sim/run.py).
            # Cone eliptico e impratio alto: atrito de contato mais proximo de Coulomb
            # (menos escorregamento residual do contato macio do MuJoCo).
            f'  <option timestep="{_fmt(timestep)}" gravity="{gravity}" integrator="implicitfast" '
            'cone="elliptic" impratio="10"/>',
            "  <asset>",
            *[f"    {a}" for a in assets],
            "  </asset>",
            "  <worldbody>",
            *[f"    {g}" for g in wx.geoms],
            *body_lines,
            # Objetos soltos depois do robo: sim/run.py le qvel[0:3] como a raiz.
            *[f"    {b}" for b in wx.bodies],
            "  </worldbody>",
            "  <actuator>",
            *actuators,
            "  </actuator>",
            "</mujoco>",
        ]
    )
    return xml, root, rw, uphill, mu, motor_mounts, mounts, wx


def compile_robot(
    robot: Robot,
    library: dict[str, PartBase],
    scenario: Scenario,
    *,
    base_dir: Path | None = None,
    timestep: float = 0.001,
    scenario_dir: Path | None = None,
) -> Compiled:
    xml, root, rw, uphill, mu, motor_mounts, mounts, wx = _build(
        robot, library, scenario, base_dir, timestep, scenario_dir
    )
    model = mujoco.MjModel.from_xml_string(xml)

    # Erro de ligacao (polaridade, saida em saida, tensao, pino obrigatorio solto)
    # impede a compilacao: simular um robo ligado errado daria um veredito falso.
    # So vale para pecas com bloco `pins`; as outras nao sao checadas.
    wiring_errors = check_wiring(robot, library).errors
    if wiring_errors:
        raise CompileError("; ".join(f.message for f in wiring_errors))

    # --- topologia eletrica: motor -> canal do driver -> bateria ---
    slots: list[MotorSlot] = []
    used_channels: set[tuple[str, int]] = set()
    battery_mounts: set[str] = set()
    for mount in motor_mounts:
        drv_name, terminal = _other_end(robot, library, mount.name, "power")
        if drv_name not in mounts or not isinstance(library[mounts[drv_name].part], MotorDriver):
            raise CompileError(f"motor '{mount.name}' tem que estar ligado a um driver")
        driver = library[mounts[drv_name].part]
        match = re.fullmatch(r"m(\d+)", terminal)
        if not match or not 1 <= int(match.group(1)) <= driver.channels:
            raise CompileError(
                f"terminal '{drv_name}.{terminal}' invalido; "
                f"o driver tem canais m1 a m{driver.channels}"
            )
        channel = int(match.group(1))
        if (drv_name, channel) in used_channels:
            raise CompileError(f"canal '{drv_name}.{terminal}' ligado a dois motores")
        used_channels.add((drv_name, channel))
        bat_name, bat_terminal = _other_end(robot, library, drv_name, "vin")
        if (
            bat_name not in mounts
            or not isinstance(library[mounts[bat_name].part], Battery)
            or bat_terminal != "out"
        ):
            raise CompileError(f"'{drv_name}.vin' tem que estar ligado a '<bateria>.out'")
        battery_mounts.add(bat_name)
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, mount.drives_joint)
        child = next(j.child for j in robot.joints if j.name == mount.drives_joint)
        slots.append(
            MotorSlot(
                mount=mount.name,
                part=library[mount.part],
                joint=mount.drives_joint,
                wheel_body=child,
                driver_mount=drv_name,
                driver_part=driver,
                driver_channel=channel,
                actuator_id=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, mount.name),
                dof=int(model.jnt_dofadr[joint_id]),
            )
        )
    if len(battery_mounts) != 1:
        raise CompileError(
            "a Fase 1 suporta exatamente uma bateria alimentando os drivers; "
            f"achei {sorted(battery_mounts)}"
        )
    battery_mount = next(iter(battery_mounts))
    return Compiled(
        xml=xml,
        model=model,
        robot=robot,
        scenario=scenario,
        motors=slots,
        battery_mount=battery_mount,
        battery=library[mounts[battery_mount].part],
        root_body=root,
        world_rotation=rw,
        uphill=uphill,
        friction=mu,
        world=wx,
        fixed_base=robot.base == "fixed",
    )
