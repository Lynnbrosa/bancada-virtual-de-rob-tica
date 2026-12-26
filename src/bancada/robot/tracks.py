"""Esteira: uma cinta esticada entre duas rodas de mesmo raio, presas ao mesmo corpo.

O MuJoCo nao tem cinta. Aqui o trecho de baixo vira uma fila de roletes virtuais entre
as duas rodas, com o raio e a largura delas, e todas as juntas da esteira giram presas
umas as outras (restricao de igualdade). A superficie de contato anda na mesma
velocidade em toda a extensao, que e o que uma cinta sem escorregar na roda dentada faz.
O raio da roda no documento e o da face de fora da cinta.

O que sai certo: velocidade em reta, tracao com o peso inteiro sobre a cinta mesmo com
um motor por lado, e a resistencia ao giro no lugar (analytic/track.py).

Posicao dos roletes: com carga igual por apoio, uma fila igualmente espacada com apoio
nas pontas exagera a resistencia ao giro em 1/(N - 1). Os roletes de dentro sao trazidos
para o meio pelo fator de `_offsets`, que faz a media de |x| valer L/4, o valor da
pressao uniforme.

O que NAO e modelado:
- garras da borracha entrando no solo mole, e a pressao maior embaixo de cada rolete;
- giro no lugar em alta velocidade: com a cinta a 0,1 m/s o giro e a forca ficam a 4% da
  conta; a 0,4 m/s o giro sai ate 8% mais lento e a forca ate 17% maior;
- folga, tensao e flecha da cinta, e a cinta saindo da roda dentada;
- atrito interno, se `friction_torque` nao for informado (a simulacao avisa);
- o trecho entre dois roletes nao apoia: quina mais estreita que o vao pode entrar.
"""

from __future__ import annotations

from dataclasses import dataclass
from xml.etree import ElementTree
from xml.sax.saxutils import quoteattr

import numpy as np

from bancada.robot.schema import Body, Cylinder, Joint, Robot, Track

ROLLER_PREFIX = "esteira__"
_TOLERANCE = 1e-6  # m, e adimensional nos eixos


class TrackError(ValueError):
    pass


@dataclass(frozen=True)
class TrackPlan:
    """Uma esteira ja conferida, com o que o compilador precisa escrever."""

    track: Track
    parent: str
    leader: Joint  # junta de referencia; as outras seguem esta
    follower: Joint
    follower_sign: float
    first: Body
    offsets: np.ndarray  # fracao do caminho da primeira para a segunda roda

    def roller_names(self) -> list[str]:
        return [f"{ROLLER_PREFIX}{self.track.name}__{i}" for i in range(len(self.offsets))]


def _offsets(rollers: int) -> np.ndarray:
    """Posicao de cada rolete, de 0 (primeira roda) a 1 (segunda).

    Com N = rollers + 2 apoios de carga igual e as pontas em +-L/2, a soma de |x| tem que
    ser N * L/4 (pressao uniforme: media de |x| em [-L/2, L/2] e L/4). As pontas ja dao L;
    os de dentro, igualmente espacados, sao multiplicados pelo fator que da o resto."""
    n = rollers + 2
    inner = np.linspace(-0.5, 0.5, n)[1:-1]
    scale = (n / 4 - 1) / np.abs(inner).sum()
    return 0.5 + scale * inner


def plan_tracks(robot: Robot, rotation, driven: set[str]) -> list[TrackPlan]:
    """Confere cada esteira do documento. `rotation(rpy)` da a matriz de um corpo;
    `driven` sao os nomes das juntas com motor."""
    bodies = {b.name: b for b in robot.bodies}
    joint_of = {j.child: j for j in robot.joints}
    names = [t.name for t in robot.tracks]
    if len(set(names)) != len(names):
        raise TrackError("nomes de esteiras repetidos")
    used: dict[str, str] = {}
    plans = []
    for track in robot.tracks:
        where = f"esteira '{track.name}'"
        joints, wheels = [], []
        for name in track.wheels:
            body, joint = bodies.get(name), joint_of.get(name)
            if body is None:
                raise TrackError(f"{where}: não existe o corpo '{name}'")
            if name in used:
                raise TrackError(f"{where}: a roda '{name}' já está na esteira '{used[name]}'")
            used[name] = track.name
            if not isinstance(body.geometry, Cylinder):
                raise TrackError(f"{where}: a roda '{name}' tem que ser um cilindro")
            if joint is None or joint.type != "hinge":
                raise TrackError(f"{where}: a roda '{name}' tem que girar numa junta hinge")
            joints.append(joint)
            wheels.append(body)
        (a, b), (ja, jb) = wheels, joints
        if ja.parent != jb.parent:
            raise TrackError(f"{where}: as duas rodas têm que estar presas ao mesmo corpo")
        if (
            abs(a.geometry.radius - b.geometry.radius) > _TOLERANCE
            or abs(a.geometry.length - b.geometry.length) > _TOLERANCE
        ):
            raise TrackError(f"{where}: as duas rodas têm que ter o mesmo raio e a mesma largura")
        axes = []
        for body, joint in ((a, ja), (b, jb)):
            local = np.array(joint.axis, dtype=float)
            local /= np.linalg.norm(local)
            if np.hypot(local[0], local[1]) > _TOLERANCE:
                raise TrackError(f"{where}: a roda '{body.name}' tem que girar no próprio eixo")
            axes.append(rotation(body.pose.rpy) @ local)
        span = np.array(b.pose.xyz) - np.array(a.pose.xyz)
        sign = float(axes[0] @ axes[1])
        if abs(abs(sign) - 1) > _TOLERANCE:
            raise TrackError(f"{where}: os eixos das duas rodas têm que ser paralelos")
        if np.linalg.norm(span) < _TOLERANCE or abs(axes[0] @ span) > _TOLERANCE:
            raise TrackError(f"{where}: as duas rodas têm que estar alinhadas, uma atrás da outra")
        if not driven & {ja.name, jb.name}:
            raise TrackError(f"{where}: nenhuma das duas rodas tem motor")
        plans.append(
            TrackPlan(
                track=track,
                parent=ja.parent,
                leader=ja,
                follower=jb,
                follower_sign=float(np.sign(sign)),
                first=a,
                offsets=_offsets(track.rollers),
            )
        )
    return plans


def describe_belt(robot: Robot, track: Track) -> str:
    """Texto da cinta para a lista de compras e o manual. Comprimento pela face de fora:
    duas vezes a distancia entre eixos mais uma volta da roda."""
    bodies = {b.name: b for b in robot.bodies}
    a, b = (bodies[name] for name in track.wheels)
    span = float(np.linalg.norm(np.array(b.pose.xyz) - np.array(a.pose.xyz)))
    outside = 2 * span + 2 * np.pi * a.geometry.radius
    return (
        f"cinta de esteira de {a.geometry.length * 1000:g} mm de largura, "
        f"{outside * 1000:.0f} mm de volta pela face de fora, {track.belt_mass * 1000:g} g"
    )


def roller_xml(plan: TrackPlan, first_pos, second_pos, quat: str, mu: str, indent: str, fmt):
    """Corpos dos roletes, filhos do mesmo pai das rodas. `first_pos` e `second_pos` no
    referencial do pai.

    Cinta de massa m a velocidade v em relacao ao chassi tem energia m v^2 / 2, a de uma
    inercia m r^2 na roda. Cada rolete e um cilindro macico (m_i r^2 / 2); o que falta
    entra como `armature`, sem somar peso."""
    track, geometry = plan.track, plan.first.geometry
    mass = track.belt_mass / track.rollers
    armature = mass * geometry.radius**2 / 2
    friction = ""
    if track.friction_torque is not None:
        friction = f' frictionloss="{fmt(track.friction_torque.si / track.rollers)}"'
    lines = []
    for name, u in zip(plan.roller_names(), plan.offsets, strict=True):
        pos = np.asarray(first_pos) + u * (np.asarray(second_pos) - np.asarray(first_pos))
        lines += [
            f'{indent}<body name={quoteattr(name)} pos="{fmt(pos)}" quat="{quat}">',
            f'{indent}  <joint name={quoteattr(name)} type="hinge" axis="{fmt(plan.leader.axis)}" '
            f'armature="{fmt(armature)}"{friction}/>',
            f'{indent}  <geom name={quoteattr(name)} type="cylinder" '
            f'size="{fmt([geometry.radius, geometry.length / 2])}" mass="{fmt(mass)}" '
            f'{TRACK_CONTACT} group="3" condim="3" friction="{mu} 0.005 0.0001"/>',
            f"{indent}</body>",
        ]
    return lines


# Encosta no mundo e nos outros corpos, mas nao em outra peca de esteira: os roletes se
# sobrepoem entre si e com as rodas das pontas de proposito.
TRACK_CONTACT = 'contype="1" conaffinity="0"'


# Contato da esteira com o chao. No contato macio do MuJoCo (cone eliptico) a velocidade
# de escorregamento v entra tambem na forca normal: o apoio que escorrega mais rapido e
# empurrado para cima com ~ mu * b * v e tira carga dos vizinhos. Com muitos apoios em
# linha isso leva o peso para as pontas da cinta, e o giro no lugar saia 30% lento e
# trepidando com os valores de fabrica (b = 105, d = 0,95). O desvio cai com b pequeno
# (amortecimento do atrito) e d pequeno (apoio mais macio), mas b pequeno demais deixa o
# robo parado deslizar (b = 1 leva 1 s para frear um deslize) e d pequeno demais deixa a
# conta instavel (d = 0,02). `impratio` sobe na mesma proporcao, para o escorregamento
# residual na rampa continuar o dos outros robos. Conferido contra analytic/track.py em
# tests/test_tracks.py.
_FRICTION_DAMPING = 5.0  # b, 1/s
_IMPEDANCE = 0.1  # d
_DEFAULT_DAMPING, _DEFAULT_IMPEDANCE, _DEFAULT_IMPRATIO = 2 / (0.95 * 0.02), 0.95, 10


def _softness(d: float) -> float:
    return (1 - d) / d


TRACK_IMPRATIO = round(
    _DEFAULT_IMPRATIO
    * (_DEFAULT_DAMPING / _FRICTION_DAMPING)
    * (_softness(_IMPEDANCE) / _softness(_DEFAULT_IMPEDANCE))
)


def contact_xml(plans: list[TrackPlan], world_geoms: list[str]) -> list[str]:
    """Um par de contato explicito de cada apoio da esteira com cada peca do cenario:
    so no par da para escolher o amortecimento do atrito. O resto (atrito, resistencia ao
    rolamento, contato macio de areia e lama) vem da propria superficie."""
    lines = []
    for text in world_geoms:
        surface = ElementTree.fromstring(text)
        name = surface.get("name")
        if name is None:
            raise TrackError("o cenário tem uma superfície sem nome; a esteira não toca nela")
        slide, spin, roll = surface.get("friction").split()
        softness = f'solimp="{_IMPEDANCE} {_IMPEDANCE} 0.001"'
        if surface.get("solref") is not None:
            softness = f'solref="{surface.get("solref")}" solimp="{surface.get("solimp")}"'
        contact = (
            f'condim="{surface.get("condim")}" friction="{slide} {slide} {spin} {roll} {roll}" '
            f'{softness} solreffriction="-1 {-_FRICTION_DAMPING}"'
        )
        for plan in plans:
            for foot in [*plan.track.wheels, *plan.roller_names()]:
                lines.append(
                    f"    <pair geom1={quoteattr(name)} geom2={quoteattr(foot)} {contact}/>"
                )
    return lines


def equality_xml(plans: list[TrackPlan], timestep: float, fmt) -> list[str]:
    """Todas as juntas da esteira seguem a da primeira roda. A restricao e uma mola
    amortecida rigida (4 passos): em regime a velocidade e a mesma, sem erro."""
    solver = f'solref="{fmt(4 * timestep)} 1" solimp="0.95 0.99 0.001"'
    lines = []
    for plan in plans:
        followers = [(plan.follower.name, plan.follower_sign)]
        followers += [(name, 1.0) for name in plan.roller_names()]
        for name, sign in followers:
            lines.append(
                f"    <joint joint1={quoteattr(name)} joint2={quoteattr(plan.leader.name)} "
                f'polycoef="0 {fmt(sign)} 0 0 0" {solver}/>'
            )
    return lines
