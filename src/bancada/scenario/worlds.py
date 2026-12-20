"""Cada mundo do cenario como fragmentos de MJCF.

`world_mjcf(world)` devolve um WorldXml: os assets, os geoms estaticos do mundo,
os corpos livres (objetos soltos), onde e com que rotacao o robo nasce, e o
atrito. robot/compile.py monta o arquivo final. Para Plane e Ramp o resultado e
identico ao que compile.py gerava antes (tests/test_world_mjcf.py compara com
a saida viva de build_mjcf).

Este modulo nao importa robot/compile.py (que importa este): as tres funcoes
pequenas de formatacao estao repetidas aqui, com teste de igualdade.

Agua e vento nao aparecem no MJCF: as forcas sao aplicadas por
physics/fluid.py a cada passo.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import quoteattr

import mujoco
import numpy as np

from bancada.robot.schema import Box, Cylinder, Sphere
from bancada.scenario.heightfield import (
    HeightfieldError,
    HeightGrid,
    mesh_heights,
    procedural_heights,
    read_triangles,
)
from bancada.scenario.schema import (
    Arena,
    LooseObject,
    Pipe,
    Plane,
    Ramp,
    Scan,
    SoftGround,
    Steps,
    Terrain,
    Water,
    Wind,
)

# Prefixo do nome do corpo (e do geom) de cada objeto solto no MJCF.
OBJECT_BODY_PREFIX = "objeto_"
# Meio lado do plano desenhado quando o mundo nao diz o tamanho (o plano do
# MuJoCo e infinito para colisao).
_PLANE_HALF = (5.0, 5.0)
# Espessura abaixo da menor altura de um hfield (so evita casca de espessura zero).
_HFIELD_BASE = 0.1
# Impedancia do contato macio de areia e lama: os valores padrao do MuJoCo
# (d0, d_max, largura, ponto medio, potencia), escritos para nao depender do padrao.
_SOFT_SOLIMP = (0.9, 0.95, 0.001, 0.5, 2.0)
# Razao de amortecimento do contato macio: 1 = criticamente amortecido.
_SOFT_DAMPRATIO = 1.0


class WorldError(ValueError):
    pass


@dataclass
class WorldXml:
    """Um mundo pronto para entrar no MJCF. Linhas XML sem indentacao."""

    # Filhos de <asset> (hfield).
    assets: list[str]
    # Geoms estaticos, filhos diretos de <worldbody>.
    geoms: list[str]
    # Corpos livres (objetos soltos). Tem que entrar DEPOIS do corpo do robo:
    # sim/run.py le data.qvel[0:3] como a velocidade da raiz do robo.
    bodies: list[str]
    # Rotacao do referencial do cenario (rampa, cano inclinado) e ponto do mundo
    # onde fica a origem desse referencial. Um ponto p do referencial do robo
    # nasce em origin + rotation @ p.
    rotation: np.ndarray = field(repr=False)
    origin: np.ndarray = field(repr=False)
    # Direcao "morro acima" (o +x do cenario) no mundo.
    uphill: np.ndarray = field(repr=False)
    # Coeficiente de atrito do piso, que o compilador repete nos geoms do robo.
    friction: float = 0.0
    # Mapa de alturas do piso, quando o mundo e um hfield (terreno, varredura).
    heights: HeightGrid | None = field(default=None, repr=False)
    # Verdadeiro quando o mundo usa um modelo nao validado contra ensaio (areia,
    # lama). O resultado de uma simulacao nele tem que sair marcado.
    approximate: bool = False
    # Avisos para o leitor do resultado (texto em portugues, vai para Trace.notes).
    notes: list[str] = field(default_factory=list)


def rotation_from_rpy(rpy: tuple[float, float, float]) -> np.ndarray:
    """R = Rz(yaw) @ Ry(pitch) @ Rx(roll), igual a robot/compile.py."""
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


def _geom_common(mu: float) -> str:
    # Igual ao geom_common de compile.py: atrito de deslizamento do cenario e os
    # valores padrao do MuJoCo para torcao e rolamento.
    return f'condim="3" friction="{_fmt(mu)} 0.005 0.0001"'


def _plane(half: tuple[float, float], rw: np.ndarray, attrs: str) -> str:
    return (
        f'<geom name="ground" type="plane" size="{_fmt([half[0], half[1], 0.1])}" '
        f'quat="{_fmt(_quat(rw))}" {attrs}/>'
    )


def soft_contact_timeconst(sinkage: float, gravity: float) -> float:
    """Constante de tempo do contato (solref[0]) para um corpo em repouso afundar
    `sinkage`.

    Derivacao (MuJoCo, "Computation", secao "Solver parameters"): com solref =
    (tc, zeta) a referencia do contato e a_ref = -b v - k r, com
    k = d / (d_max^2 tc^2 zeta^2), e para um contato so a aceleracao resolvida e
    a = (1 - d) a_livre + d a_ref. Em repouso (a = 0, v = 0, a_livre = -g) e com
    penetracao alem da largura da impedancia (d = d_max):
        r = (1 - d_max) g tc^2 zeta^2.
    Nao depende da massa nem da area de contato: e por isso que o afundamento
    aqui e so nominal (um solo real afunda com a pressao). Com varios pontos de
    contato o valor medido difere do da formula; tests/test_world_soft.py publica
    a diferenca.

    Limites medidos (tests/test_world_soft.py e relatorio da Fase 7): o
    afundamento so se mantem com o corpo parado ou rolando SEM resistencia ao
    rolamento. Com resistencia ao rolamento ativa e o corpo rolando, o MuJoCo
    acopla a forca normal ao atrito saturado (cone eliptico) e o afundamento cai
    para menos de 5% do valor de repouso. E o contato macio tambem amolece o
    atrito: as rodas patinam mais.
    """
    d_max = _SOFT_SOLIMP[1]
    return math.sqrt(sinkage / ((1 - d_max) * gravity)) / _SOFT_DAMPRATIO


def _hfield(grid: HeightGrid, mu: float) -> tuple[list[str], list[str]]:
    zmin, zmax = float(grid.z.min()), float(grid.z.max())
    span = max(zmax - zmin, 1e-6)
    rx = (grid.x[-1] - grid.x[0]) / 2
    ry = (grid.y[-1] - grid.y[0]) / 2
    cx = (grid.x[-1] + grid.x[0]) / 2
    cy = (grid.y[-1] + grid.y[0]) / 2
    nrow, ncol = grid.z.shape
    # O compilador do MuJoCo normaliza a elevacao para [0, 1] e le as linhas do
    # texto de +y para -y; por isso as linhas vao invertidas. O geom fica na
    # menor altura e o tamanho em z e a diferenca entre a maior e a menor.
    # (tests/test_world_terrain.py confere a altura no modelo compilado.)
    normalized = (grid.z[::-1] - zmin) / span
    elevation = " ".join(f"{v:.7g}" for v in normalized.reshape(-1))
    assets = [
        f'<hfield name="ground" nrow="{nrow}" ncol="{ncol}" '
        f'size="{_fmt([rx, ry, span, _HFIELD_BASE])}" elevation="{elevation}"/>'
    ]
    geoms = [
        f'<geom name="ground" type="hfield" hfield="ground" pos="{_fmt([cx, cy, zmin])}" '
        f"{_geom_common(mu)}/>"
    ]
    return assets, geoms


def _object_xml(obj: LooseObject, mu: float, rw: np.ndarray, origin: np.ndarray) -> str:
    g = obj.geometry
    if isinstance(g, Box):
        shape = f'type="box" size="{_fmt(np.array(g.size) / 2)}"'
    elif isinstance(g, Cylinder):
        shape = f'type="cylinder" size="{_fmt([g.radius, g.length / 2])}"'
    elif isinstance(g, Sphere):
        shape = f'type="sphere" size="{_fmt(g.radius)}"'
    else:  # pragma: no cover
        raise WorldError(f"objeto '{obj.name}': geometria desconhecida")
    name = OBJECT_BODY_PREFIX + obj.name
    pos = origin + rw @ np.array(obj.pose.xyz)
    rot = rw @ rotation_from_rpy(obj.pose.rpy)
    friction = obj.friction.si if obj.friction is not None else mu
    return (
        f'<body name={quoteattr(name)} pos="{_fmt(pos)}" quat="{_fmt(_quat(rot))}">'
        f"<freejoint name={quoteattr(name + '_free')}/>"
        f'<geom name={quoteattr(name)} {shape} mass="{_fmt(obj.mass.si)}" '
        f"{_geom_common(friction)}/>"
        "</body>"
    )


def world_mjcf(
    world,
    *,
    base_dir: Path | None = None,
    gravity: float = 9.80665,
    robot_half_width: float = 0.0,
) -> WorldXml:
    """Fragmentos MJCF do mundo. `base_dir` resolve o arquivo da varredura;
    `gravity` so e usada para calibrar o contato macio de areia e lama.

    `robot_half_width` (maior |y| que o robo ocupa junto ao piso, por exemplo a
    face de fora das rodas) so importa no cano: a parede curva sobe para os
    lados, e o robo nasce mais alto para nao comecar dentro dela (ver _pipe).
    """
    mu = world.friction.si
    identity = np.eye(3)
    out = WorldXml(
        assets=[],
        geoms=[],
        bodies=[],
        rotation=identity,
        origin=np.zeros(3),
        uphill=np.array([1.0, 0.0, 0.0]),
        friction=mu,
    )

    if isinstance(world, Ramp):
        # Rampa: plano girado em torno de y de modo que +x suba. Ry(-angle) leva
        # x para (cos, 0, sin).
        out.rotation = rotation_from_rpy((0.0, -world.angle, 0.0))
        out.uphill = out.rotation @ np.array([1.0, 0.0, 0.0])
        half = (world.length / 2, world.width / 2)
        out.geoms.append(_plane(half, out.rotation, _geom_common(mu)))
    elif isinstance(world, Plane | Arena | Water | Wind):
        out.geoms.append(_plane(_PLANE_HALF, identity, _geom_common(mu)))
    elif isinstance(world, Steps):
        out.geoms.append(_plane(_PLANE_HALF, identity, _geom_common(mu)))
        for i in range(1, world.count + 1):
            run = world.depth if i < world.count else world.landing
            x0 = world.approach + (i - 1) * world.depth
            top = i * world.height
            # Cada degrau e uma caixa macica do piso ate o topo dele.
            out.geoms.append(
                f'<geom name="step_{i}" type="box" '
                f'size="{_fmt([run / 2, world.width / 2, top / 2])}" '
                f'pos="{_fmt([x0 + run / 2, 0.0, top / 2])}" {_geom_common(mu)}/>'
            )
    elif isinstance(world, Terrain):
        try:
            grid = procedural_heights(
                seed=world.seed,
                amplitude=world.amplitude,
                correlation_length=world.correlation_length,
                length=world.length,
                width=world.width,
                resolution=world.resolution,
                flat_radius=world.flat_radius,
                modes=world.modes,
            )
        except HeightfieldError as exc:
            raise WorldError(str(exc)) from exc
        out.assets, out.geoms = _hfield(grid, mu)
        out.heights = grid
    elif isinstance(world, Scan):
        path = Path(world.file)
        if not path.is_absolute():
            path = (base_dir or Path.cwd()) / path
        try:
            tris = read_triangles(path, world.file_unit) + np.array(world.offset)
            grid = mesh_heights(tris, world.resolution)
        except HeightfieldError as exc:
            raise WorldError(str(exc)) from exc
        if not (grid.x[0] <= 0.0 <= grid.x[-1] and grid.y[0] <= 0.0 <= grid.y[-1]):
            raise WorldError(
                "a origem do cenário (onde o robô nasce) fica fora da varredura; ajuste offset"
            )
        out.assets, out.geoms = _hfield(grid, mu)
        out.heights = grid
        gx, gy = np.meshgrid(grid.x, grid.y)
        near = np.hypot(gx, gy) <= max(world.spawn_radius, world.resolution)
        out.origin = np.array([0.0, 0.0, float(grid.z[near].max())])
        out.notes.append(
            "varredura convertida em mapa de alturas: balanços, túneis e paredes verticais "
            f"da malha se perdem; detalhe menor que {world.resolution * 1000:g} mm some"
        )
        if grid.missing:
            out.notes.append(
                f"varredura não cobre {grid.missing} de {grid.z.size} pontos da grade; "
                "foram preenchidos com a menor altura"
            )
    elif isinstance(world, Pipe):
        _pipe(world, out, mu, robot_half_width)
    elif isinstance(world, SoftGround):
        _soft_ground(world, out, mu, gravity)
    else:  # pragma: no cover
        raise WorldError(f"mundo desconhecido: {type(world).__name__}")

    # Objetos: pose relativa a origem do cenario. No cano a referencia e a
    # geratriz de baixo, mesmo quando o robo nasce mais alto.
    object_origin = np.zeros(3) if isinstance(world, Pipe) else out.origin
    for obj in getattr(world, "objects", []):
        out.bodies.append(_object_xml(obj, mu, out.rotation, object_origin))
    return out


def pipe_wall_height(inner_diameter: float, y: float) -> float:
    """Altura da parede de um cano redondo acima da geratriz de baixo, a uma
    distancia lateral y do plano vertical que contem o eixo:
    h = R - sqrt(R^2 - y^2) (equacao do circulo)."""
    r = inner_diameter / 2
    if abs(y) >= r:
        raise WorldError(
            f"o robô (meia largura de {abs(y) * 1000:g} mm) não cabe no cano de raio "
            f"interno {r * 1000:g} mm"
        )
    return r - math.sqrt(r * r - y * y)


def _pipe(world: Pipe, out: WorldXml, mu: float, robot_half_width: float) -> None:
    """Cano: `segments` placas planas em volta do eixo, a face de dentro
    tangente ao raio interno. No referencial do cenario o eixo e paralelo a x e
    passa em z = raio, de modo que a geratriz de baixo e z = 0. Uma placa fica
    centrada embaixo.

    O robo nasce com o seu z = 0 na altura em que a parede passa a
    `robot_half_width` do centro (pipe_wall_height): um robo de rodas afastadas
    fica com as rodas encostadas na parede, e nao dentro dela."""
    r = world.inner_diameter / 2
    t = world.wall_thickness
    n = world.segments
    start = world.start if world.start is not None else world.length / 2
    rw = rotation_from_rpy((0.0, -world.angle, 0.0))
    out.rotation = rw
    out.uphill = rw @ np.array([1.0, 0.0, 0.0])
    lift = pipe_wall_height(world.inner_diameter, robot_half_width)
    out.origin = rw @ np.array([0.0, 0.0, lift])
    xc = world.length / 2 - start
    wall = _geom_common(mu)
    if world.rolling_resistance is not None and world.rolling_resistance.si > 0:
        # Lama no cano: mesmos ajustes de contato de _soft_ground (prioridade do
        # terreno e resistencia ao rolamento), sem o contato macio.
        wall = (
            f'condim="6" friction="{_fmt(mu)} 0.005 {_fmt(world.rolling_resistance.si)}" '
            'priority="1"'
        )
        out.approximate = True
        out.notes.append(
            "lama no cano: modelo aproximado, não validado contra ensaio (atrito imposto pela "
            "parede e resistência ao rolamento por braço de alavanca, na parede toda); trate "
            "tração e consumo como estimativa"
        )
    # Largura da placa: o lado do poligono circunscrito ao raio externo, para as
    # placas vizinhas se sobreporem nos cantos e a parede nao ter fresta.
    half_w = (r + t) * math.tan(math.pi / n)
    for i in range(n):
        theta = -math.pi / 2 + 2 * math.pi * i / n
        radial = np.array([0.0, math.cos(theta), math.sin(theta)])
        center = np.array([xc, 0.0, r]) + (r + t / 2) * radial
        # Rx(theta - pi/2) leva o z da placa para a direcao radial.
        rot = rw @ rotation_from_rpy((theta - math.pi / 2, 0.0, 0.0))
        out.geoms.append(
            f'<geom name="pipe_{i}" type="box" size="{_fmt([world.length / 2, half_w, t / 2])}" '
            f'pos="{_fmt(rw @ center)}" quat="{_fmt(_quat(rot))}" {wall}/>'
        )
    if world.end_caps:
        outer = r + t
        for name, x in (
            ("pipe_cap_low", -start - t / 2),
            ("pipe_cap_high", world.length - start + t / 2),
        ):
            out.geoms.append(
                f'<geom name="{name}" type="box" size="{_fmt([t / 2, outer, outer])}" '
                f'pos="{_fmt(rw @ np.array([x, 0.0, r]))}" quat="{_fmt(_quat(rw))}" '
                f"{_geom_common(mu)}/>"
            )
    excess = f"{(1 / math.cos(math.pi / n) - 1) * 100:.2f}".replace(".", ",")
    out.notes.append(
        f"cano aproximado por {n} placas planas: o raio interno confere no meio de cada "
        f"placa e é até {excess}% maior nos vértices"
    )
    out.notes.append(
        "cano: conferidos a geometria e o rolamento ao longo do eixo; o movimento lateral "
        "sobre a parede passa pelas quinas das placas e não reproduz o de um cano redondo"
    )


def _soft_ground(world: SoftGround, out: WorldXml, mu: float, gravity: float) -> None:
    """Areia e lama: piso plano com tres ajustes de contato.

    1. priority="1": o contato usa os parametros DESTE geom, e nao o maior
       atrito entre piso e roda. E o que faz o atrito reduzido valer.
    2. Resistencia ao rolamento: condim="6" e o terceiro coeficiente de atrito do
       MuJoCo, um comprimento b; o torque que se opoe ao rolamento vai ate
       b * forca normal. Para uma roda de raio R isso equivale a um coeficiente
       de resistencia ao rolamento Crr = b / R.
    3. Afundamento: contato macio por solref (ver soft_contact_timeconst).
    Nada disso foi comparado com ensaio em solo: o resultado sai marcado.
    """
    rolling = world.rolling_resistance.si if world.rolling_resistance is not None else None
    if rolling is not None and rolling > 0:
        attrs = f'condim="6" friction="{_fmt(mu)} 0.005 {_fmt(rolling)}"'
    else:
        attrs = _geom_common(mu)
    attrs += ' priority="1"'
    if world.sinkage is not None and 0 < world.sinkage.si < _SOFT_SOLIMP[2]:
        # Abaixo da largura da impedancia a formula de soft_contact_timeconst nao
        # vale (d ainda nao chegou a d_max).
        raise WorldError(
            f"afundamento menor que {_SOFT_SOLIMP[2] * 1000:g} mm não é representável pelo "
            "contato macio; omita sinkage ou informe um valor maior"
        )
    if world.sinkage is not None and world.sinkage.si > 0:
        tc = soft_contact_timeconst(world.sinkage.si, gravity)
        attrs += f' solref="{_fmt([tc, _SOFT_DAMPRATIO])}" solimp="{_fmt(_SOFT_SOLIMP)}"'
    out.geoms.append(_plane(_PLANE_HALF, np.eye(3), attrs))
    out.approximate = True
    kind = "areia" if world.type == "sand" else "lama"
    out.notes.append(
        f"{kind}: modelo aproximado, não validado contra ensaio (atrito imposto pelo terreno, "
        "resistência ao rolamento por braço de alavanca e afundamento nominal que não "
        "depende da pressão de contato); trate tração e consumo neste piso como estimativa"
    )
    if world.sinkage is not None and world.sinkage.si > 0:
        out.notes.append(
            f"{kind}: o afundamento só vale parado (medido: o valor pedido para um ponto de "
            "contato, cerca de 0,4 dele num robô de quatro rodas); andando com resistência ao "
            "rolamento ele quase some, e sem ela as rodas patinam alguns por cento a mais"
        )


def standalone_mjcf(
    wx: WorldXml,
    *,
    extra_bodies: tuple[str, ...] | list[str] = (),
    timestep: float = 0.001,
    gravity: float = 9.80665,
    name: str = "mundo",
) -> str:
    """MJCF so do mundo (sem robo), com as mesmas opcoes de robot/compile.py
    (implicitfast, cone eliptico, impratio 10). Serve para abrir o mundo no
    visualizador e para os testes fisicos de cada mundo. `extra_bodies` sao
    corpos de teste, postos antes dos objetos soltos."""
    return "\n".join(
        [
            f"<mujoco model={quoteattr(name)}>",
            '  <compiler angle="radian" autolimits="true"/>',
            f'  <option timestep="{_fmt(timestep)}" gravity="0 0 {_fmt(-gravity)}" '
            'integrator="implicitfast" cone="elliptic" impratio="10"/>',
            "  <asset>",
            *[f"    {a}" for a in wx.assets],
            "  </asset>",
            "  <worldbody>",
            *[f"    {g}" for g in wx.geoms],
            *[f"    {b}" for b in extra_bodies],
            *[f"    {b}" for b in wx.bodies],
            "  </worldbody>",
            "</mujoco>",
        ]
    )
