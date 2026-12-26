"""Executa a arvore de features com build123d e mede o solido.

Unidades. O documento e as expressoes estao em SI (metros, radianos). O kernel
(OpenCascade, via build123d) trabalha em milimetros e graus. As conversoes ficam
todas neste arquivo:

- comprimento: mm = m * 1000 (MM_PER_M)
- angulo: graus = math.degrees(rad)
- volume: m^3 = mm^3 * 1e-9
- centro de massa: m = mm * 1e-3
- inercia: o kernel devolve a integral de volume em mm^5 (densidade 1);
  kg*m^2 = densidade [kg/m^3] * mm^5 * 1e-15

O solido devolvido em BuildResult.solid continua em mm, que e a unidade do kernel e
dos arquivos STEP, STL e 3MF.

Massa e inercia vem da integracao exata do solido pelo OpenCascade (BRepGProp), nao
de malha. O tensor e dado no centro de massa, nos eixos do referencial da peca, na
convencao usual: diagonal Ixx = integral de (y^2 + z^2) dm e fora da diagonal
Ixy = -integral de x*y dm. (Conferido em 2026-12-19 contra caixa com furo fora do
centro: tests/test_cad_build.py.)

Planos de esboco e referencial 2D de uma face (x2d, y2d, normal), no referencial
da peca:

    XY ou face +Z:  x2d = +X, y2d = +Y, normal = +Z
    face -Z:        x2d = +X, y2d = -Y, normal = -Z
    XZ ou face -Y:  x2d = +X, y2d = +Z, normal = -Y
    face +Y:        x2d = +X, y2d = -Z, normal = +Y
    YZ ou face +X:  x2d = +Y, y2d = +Z, normal = +X
    face -X:        x2d = +Y, y2d = -Z, normal = -X

Os planos XY, XZ e YZ passam pela origem. O plano de uma face tem origem no
centroide da face. Extrudar anda no sentido da normal (no plano XZ, isso e -Y).

build123d so e importado dentro das funcoes (load_kernel), para que o resto da
bancada funcione sem o extra `cad`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from bancada.cad.expr import ExprError, Value, evaluate, expect, format_value, resolve_params
from bancada.cad.schema import (
    Casca,
    Chanfro,
    EdgeRule,
    Esboco,
    Extrudar,
    FaceRef,
    Filete,
    Furo,
    PadraoCircular,
    PadraoLinear,
    PecaDoc,
    Revolucionar,
    Subtracao,
    Uniao,
    feature_refs,
)
from bancada.parts.geometry import MountPoint

MM_PER_M = 1000.0
M3_PER_MM3 = 1e-9
M5_PER_MM5 = 1e-15

# Tolerancias geometricas do kernel, em mm. 1e-6 mm (um nanometro) e bem acima do
# ruido numerico do OpenCascade (tolerancia padrao 1e-7 mm) e bem abaixo de qualquer
# cota de peca.
GEOM_TOL_MM = 1e-6
# Menor volume aceito para um solido e menor variacao de volume aceita como efeito
# de uma operacao, em mm^3.
MIN_VOLUME_MM3 = 1e-9
# Uma face "voltada para +Z" tem normal paralela a +Z dentro desta tolerancia
# (1 - cosseno do angulo; 1e-9 corresponde a cerca de 0,003 grau).
NORMAL_TOL = 1e-9
# Quanto a ferramenta do furo comeca antes da face, em mm, para o corte nao ter
# faces coincidentes com a face de entrada. Nao ha material ali: a face escolhida e
# sempre a mais distante na sua direcao.
HOLE_OVERSHOOT_MM = 1.0

# Broca para rosca metrica de passo normal, em mm: aproximadamente o diametro
# nominal menos o passo (ISO 2306:1972, secao 1). M3 a M12 conferidas em 2026-12-24
# na tabela 1 da IS 10952:1984, identica a ISO 2306:1972:
# law.resource.org/pub/in/bis/S01/is.10952.1984.pdf (pagina 5 do PDF). A tabela
# comeca em M3: M2 e M2.5 saem da mesma regra (passos de 0,4 e 0,45 mm) e so foram
# vistas em fonte secundaria (fractory.com, tabela de brocas para rosca metrica).
# A rosca nao e modelada, so o furo liso.
TAP_DRILL_MM: dict[str, float] = {
    "M2": 1.6,
    "M2.5": 2.05,
    "M3": 2.5,
    "M4": 3.3,
    "M5": 4.2,
    "M6": 5.0,
    "M8": 6.8,
    "M10": 8.5,
    "M12": 10.2,
}

_DIRS: dict[str, tuple[float, float, float]] = {
    "+X": (1.0, 0.0, 0.0),
    "-X": (-1.0, 0.0, 0.0),
    "+Y": (0.0, 1.0, 0.0),
    "-Y": (0.0, -1.0, 0.0),
    "+Z": (0.0, 0.0, 1.0),
    "-Z": (0.0, 0.0, -1.0),
}
_AXES: dict[str, tuple[float, float, float]] = {
    "X": (1.0, 0.0, 0.0),
    "Y": (0.0, 1.0, 0.0),
    "Z": (0.0, 0.0, 1.0),
}
# Eixo x2d do referencial 2D de uma face, pela direcao da normal (tabela do topo).
_FACE_X: dict[str, tuple[float, float, float]] = {
    "+X": (0.0, 1.0, 0.0),
    "-X": (0.0, 1.0, 0.0),
    "+Y": (1.0, 0.0, 0.0),
    "-Y": (1.0, 0.0, 0.0),
    "+Z": (1.0, 0.0, 0.0),
    "-Z": (1.0, 0.0, 0.0),
}
_NAMED_PLANES: dict[str, str] = {"XY": "+Z", "XZ": "-Y", "YZ": "+X"}


class CadError(ValueError):
    """Erro da oficina de CAD, com mensagem em portugues para a tela."""


class KernelUnavailableError(CadError):
    """build123d nao esta instalado ou a DLL do kernel nao carregou."""


class MaterialError(CadError):
    """O material da peca nao esta na biblioteca ou nao e um material."""


class FeatureError(CadError):
    """Uma feature falhou. `feature_id` diz qual, `reason` diz por que."""

    def __init__(self, feature_id: str, reason: str) -> None:
        super().__init__(f"feature '{feature_id}': {reason}")
        self.feature_id = feature_id
        self.reason = reason


def load_kernel() -> Any:
    """Importa build123d ou explica por que nao deu."""
    try:
        import build123d
    except (ImportError, OSError) as exc:
        text = str(exc)
        if "too long" in text.lower() or getattr(exc, "winerror", None) == 206:
            raise KernelUnavailableError(
                "O kernel de CAD está instalado, mas a DLL não carregou porque o caminho "
                "do ambiente virtual é longo demais para o Windows. Aponte a variável "
                "UV_PROJECT_ENVIRONMENT para um caminho curto (por exemplo C:\\venvs\\bancada) "
                f"e instale de novo com `uv sync --extra cad`. Erro original: {text}"
            ) from exc
        if isinstance(exc, ModuleNotFoundError) and exc.name == "build123d":
            raise KernelUnavailableError(
                "A oficina de CAD precisa do extra `cad` (build123d), que não está "
                "instalado. Instale com `uv sync --extra cad`."
            ) from exc
        raise KernelUnavailableError(
            f"Não consegui carregar o kernel de CAD (build123d): {text}"
        ) from exc
    return build123d


def kernel_version() -> str:
    return str(load_kernel().__version__)


# --- Resultado -------------------------------------------------------------------

Vec3 = tuple[float, float, float]
Mat3 = tuple[Vec3, Vec3, Vec3]


@dataclass(frozen=True)
class ResolvedParam:
    name: str
    expression: str
    # Valor em SI (m ou rad) ou numero puro.
    si: float
    # "comprimento", "angulo", "numero" ou "composta".
    kind: str
    # Texto para a tela: mm ou graus.
    text: str


@dataclass(frozen=True)
class FeatureReport:
    id: str
    op: str
    # Volume do solido da feature, em m^3. None para esboco.
    volume: float | None


@dataclass(frozen=True)
class MassProperties:
    """Propriedades de massa em SI, do solido exato vezes a densidade."""

    volume: float  # m^3
    mass: float  # kg
    center_of_mass: Vec3  # m, no referencial da peca
    inertia: Mat3  # kg*m^2, no centro de massa, eixos do referencial da peca
    density: float  # kg/m^3


@dataclass(frozen=True)
class BuildResult:
    name: str
    # Solido do build123d, em mm. Nao serializavel: use bancada.cad.export.
    solid: Any
    volume: float  # m^3
    mass: float  # kg
    center_of_mass: Vec3  # m
    inertia: Mat3  # kg*m^2 no centro de massa
    # Caixa envolvente em m: (min, max).
    bounding_box: tuple[Vec3, Vec3]
    material_id: str
    density: float  # kg/m^3
    # De onde veio a densidade: confianca do Quantity, fonte e situacao de revisao
    # da peca material. Quem mostra a massa tem que poder mostrar isto junto.
    density_confidence: str
    density_source: str
    material_review_status: str
    params: tuple[ResolvedParam, ...] = ()
    features: tuple[FeatureReport, ...] = ()
    mounts: tuple[MountPoint, ...] = ()
    warnings: tuple[str, ...] = ()
    kernel_version: str = ""

    @property
    def mass_properties(self) -> MassProperties:
        return MassProperties(
            self.volume, self.mass, self.center_of_mass, self.inertia, self.density
        )


@dataclass(frozen=True)
class SolidResult:
    """So a geometria: o que build_solid devolve, sem material."""

    name: str
    solid: Any
    params: tuple[ResolvedParam, ...]
    features: tuple[FeatureReport, ...]
    warnings: tuple[str, ...]


# --- Material e propriedades de massa ---------------------------------------------


def find_material(library: Any, material_id: str) -> Any:
    """Devolve a peca material da biblioteca. `library` e o dicionario id -> peca
    (LoadReport.parts) ou o proprio LoadReport."""
    parts = getattr(library, "parts", library)
    if not isinstance(parts, Mapping):
        raise MaterialError("biblioteca inválida: esperava um dicionário de peças")
    part = parts.get(material_id)
    if part is None:
        raise MaterialError(f"o material '{material_id}' não está na biblioteca de peças")
    if getattr(part, "category", None) != "material":
        raise MaterialError(
            f"a peça '{material_id}' é da categoria '{getattr(part, 'category', '?')}', "
            "não é um material"
        )
    return part


def mass_properties(solid: Any, density: float) -> MassProperties:
    """Propriedades de massa de um solido do kernel (mm) com densidade em kg/m^3.

    Massa = densidade * volume. Centro de massa e tensor de inercia de solido
    homogeneo: o kernel integra sobre o volume (BRepGProp), com densidade 1, em mm;
    aqui entram a densidade e as potencias de 1e-3 (ver o topo do arquivo).
    """
    bd = load_kernel()
    if not density > 0 or not math.isfinite(density):
        raise CadError(f"densidade inválida: {density!r} kg/m^3")
    v_mm3 = float(solid.volume)
    if not v_mm3 > MIN_VOLUME_MM3:
        raise CadError("o sólido não tem volume")
    com = solid.center(bd.CenterOf.MASS)
    i_mm5 = solid.matrix_of_inertia
    k = density * M5_PER_MM5
    inertia = tuple(tuple(float(i_mm5[r][c]) * k for c in range(3)) for r in range(3))
    return MassProperties(
        volume=v_mm3 * M3_PER_MM3,
        mass=density * v_mm3 * M3_PER_MM3,
        center_of_mass=(com.X / MM_PER_M, com.Y / MM_PER_M, com.Z / MM_PER_M),
        inertia=inertia,  # type: ignore[arg-type]
        density=density,
    )


def _bounding_box_m(solid: Any) -> tuple[Vec3, Vec3]:
    bb = solid.bounding_box()
    lo = (bb.min.X / MM_PER_M, bb.min.Y / MM_PER_M, bb.min.Z / MM_PER_M)
    hi = (bb.max.X / MM_PER_M, bb.max.Y / MM_PER_M, bb.max.Z / MM_PER_M)
    return lo, hi


def result_from_solid(
    name: str,
    solid: Any,
    material_id: str,
    library: Any,
    *,
    params: tuple[ResolvedParam, ...] = (),
    features: tuple[FeatureReport, ...] = (),
    mounts: tuple[MountPoint, ...] = (),
    warnings: tuple[str, ...] = (),
) -> BuildResult:
    """Monta o BuildResult de um solido ja construido (arvore, script ou cache)."""
    material = find_material(library, material_id)
    q = material.density
    props = mass_properties(solid, q.si)
    source = q.source.url or q.source.note or ""
    if q.source.url and q.source.page:
        source = f"{q.source.url} (página {q.source.page})"
    return BuildResult(
        name=name,
        solid=solid,
        volume=props.volume,
        mass=props.mass,
        center_of_mass=props.center_of_mass,
        inertia=props.inertia,
        bounding_box=_bounding_box_m(solid),
        material_id=material_id,
        density=props.density,
        density_confidence=str(q.confidence.value),
        density_source=source,
        material_review_status=str(getattr(material.review_status, "value", "")),
        params=params,
        features=features,
        mounts=mounts,
        warnings=warnings,
        kernel_version=kernel_version(),
    )


# --- Execucao da arvore -----------------------------------------------------------


@dataclass
class _Ctx:
    bd: Any
    values: dict[str, Value]
    solids: dict[str, Any] = field(default_factory=dict)
    # id do esboco -> (regiao posicionada, plano, regiao no referencial 2D)
    sketches: dict[str, tuple[Any, Any, Any]] = field(default_factory=dict)
    # id -> assinaturas das arestas criadas pela feature
    new_edges: dict[str, list[tuple[float, float, float, float]]] = field(default_factory=dict)
    used: set[str] = field(default_factory=set)


def _value(ctx: _Ctx, fid: str, text: str, kind: str, what: str) -> float:
    try:
        return expect(evaluate(text, ctx.values), kind, what)
    except ExprError as exc:
        raise FeatureError(fid, str(exc)) from exc


def _len_mm(ctx: _Ctx, fid: str, text: str, what: str, *, positive: bool = False) -> float:
    mm = _value(ctx, fid, text, "comprimento", what) * MM_PER_M
    if positive and not mm > GEOM_TOL_MM:
        raise FeatureError(fid, f"{what} tem que ser maior que zero (veio {mm:.6g} mm)")
    return mm


def _angle_deg(ctx: _Ctx, fid: str, text: str, what: str) -> float:
    return math.degrees(_value(ctx, fid, text, "angulo", what))


def _edge_sig(edge: Any) -> tuple[float, float, float, float]:
    mid = edge @ 0.5
    return (float(mid.X), float(mid.Y), float(mid.Z), float(edge.length))


def _sig_in(sig: tuple[float, float, float, float], sigs: list) -> bool:
    for other in sigs:
        if all(abs(a - b) <= GEOM_TOL_MM for a, b in zip(sig, other, strict=True)):
            return True
    return False


def _is_valid(shape: Any) -> bool:
    v = shape.is_valid
    return bool(v() if callable(v) else v)


def _dot(v: Any, d: tuple[float, float, float]) -> float:
    return float(v.X * d[0] + v.Y * d[1] + v.Z * d[2])


def _select_face(ctx: _Ctx, fid: str, solid_id: str, direction: str) -> Any:
    """Regra da face: plana, normal exatamente na direcao, a mais distante nela.

    Empate na distancia (faces coplanares): fica a de maior area. Empate tambem na
    area e ambiguidade, e a feature falha em vez de escolher pela ordem interna do
    kernel.
    """
    bd = ctx.bd
    d = _DIRS[direction]
    found: list[tuple[float, float, Any]] = []
    for face in ctx.solids[solid_id].faces():
        if face.geom_type != bd.GeomType.PLANE:
            continue
        center = face.center(bd.CenterOf.MASS)
        if _dot(face.normal_at(), d) >= 1.0 - NORMAL_TOL:
            found.append((_dot(center, d), float(face.area), face))
    if not found:
        raise FeatureError(fid, f"'{solid_id}' não tem face plana voltada para {direction}")
    far = max(h for h, _, _ in found)
    top = sorted((c for c in found if far - c[0] <= GEOM_TOL_MM), key=lambda c: -c[1])
    if len(top) > 1 and top[0][1] - top[1][1] <= GEOM_TOL_MM:
        raise FeatureError(
            fid,
            f"'{solid_id}' tem {len(top)} faces iguais voltadas para {direction} na mesma "
            "altura; a regra não sabe qual escolher",
        )
    return top[0][2]


def _face_plane(ctx: _Ctx, fid: str, ref: FaceRef) -> Any:
    bd = ctx.bd
    face = _select_face(ctx, fid, ref.face_de, ref.direcao)
    c = face.center(bd.CenterOf.MASS)
    return bd.Plane(origin=(c.X, c.Y, c.Z), x_dir=_FACE_X[ref.direcao], z_dir=_DIRS[ref.direcao])


def _pt2(ctx: _Ctx, fid: str, p: tuple[str, str], what: str) -> tuple[float, float]:
    return (_len_mm(ctx, fid, p[0], f"{what} (x)"), _len_mm(ctx, fid, p[1], f"{what} (y)"))


def _do_esboco(ctx: _Ctx, f: Esboco) -> None:
    bd = ctx.bd
    if isinstance(f.plane, FaceRef):
        plane = _face_plane(ctx, f.id, f.plane)
    else:
        d = _NAMED_PLANES[f.plane]
        plane = bd.Plane(origin=(0, 0, 0), x_dir=_FACE_X[d], z_dir=_DIRS[d])
    off = _len_mm(ctx, f.id, f.offset, "offset")
    if off != 0.0:
        plane = plane.offset(off)

    contour: list[Any] = []
    contour_ends: list[tuple[tuple[float, float], tuple[float, float], int]] = []
    shapes: list[tuple[str, Any]] = []
    for i, ent in enumerate(f.entities, start=1):
        if ent.retangulo is not None:
            r = ent.retangulo
            w = _len_mm(ctx, f.id, r.w, "retangulo.w", positive=True)
            h = _len_mm(ctx, f.id, r.h, "retangulo.h", positive=True)
            cx, cy = _pt2(ctx, f.id, r.center, "retangulo.center")
            shapes.append((r.mode, bd.Pos(cx, cy) * bd.Rectangle(w, h)))
        elif ent.circulo is not None:
            c = ent.circulo
            dia = _len_mm(ctx, f.id, c.d, "circulo.d", positive=True)
            cx, cy = _pt2(ctx, f.id, c.center, "circulo.center")
            shapes.append((c.mode, bd.Pos(cx, cy) * bd.Circle(dia / 2)))
        elif ent.linha is not None:
            a = _pt2(ctx, f.id, ent.linha.start, "linha.start")
            b = _pt2(ctx, f.id, ent.linha.end, "linha.end")
            contour.append(bd.Line(a, b))
            contour_ends.append((a, b, i))
        elif ent.arco is not None:
            a = _pt2(ctx, f.id, ent.arco.start, "arco.start")
            m = _pt2(ctx, f.id, ent.arco.through, "arco.through")
            b = _pt2(ctx, f.id, ent.arco.end, "arco.end")
            contour.append(bd.ThreePointArc(a, m, b))
            contour_ends.append((a, b, i))

    region = None
    if contour:
        for k, (_, end, idx) in enumerate(contour_ends):
            nxt_start, _, nxt_idx = contour_ends[(k + 1) % len(contour_ends)]
            if math.dist(end, nxt_start) > GEOM_TOL_MM:
                raise FeatureError(
                    f.id,
                    f"o contorno não fecha: o fim da entidade {idx} "
                    f"({end[0]:.6g}, {end[1]:.6g}) mm não é o começo da entidade {nxt_idx} "
                    f"({nxt_start[0]:.6g}, {nxt_start[1]:.6g}) mm",
                )
        region = bd.make_face(contour)
    for mode, shape in shapes:
        if region is None:
            if mode == "subtrair":
                raise FeatureError(f.id, "a primeira região do esboço não pode ser mode: subtrair")
            region = shape
        else:
            region = region + shape if mode == "somar" else region - shape
    if region is None or not float(region.area) > GEOM_TOL_MM**2:
        raise FeatureError(f.id, "o esboço não delimita área nenhuma")
    ctx.sketches[f.id] = (plane * region, plane, region)


def _do_extrudar(ctx: _Ctx, f: Extrudar) -> Any:
    sketch, plane, _ = ctx.sketches[f.sketch]
    dist = _len_mm(ctx, f.id, f.distance, "distance", positive=True)
    # `dir` explicito: sem ele o extrude anda na normal da face do esboco, que
    # depende do sentido (horario ou anti-horario) em que o contorno foi desenhado.
    n = plane.z_dir
    return ctx.bd.extrude(
        sketch, amount=-dist if f.reverse else dist, dir=(n.X, n.Y, n.Z), both=f.symmetric
    )


def _do_revolucionar(ctx: _Ctx, f: Revolucionar) -> Any:
    bd = ctx.bd
    sketch, plane, local = ctx.sketches[f.sketch]
    angle = _angle_deg(ctx, f.id, f.angle, "angle")
    # O perfil tem que ficar todo de um lado do eixo; atravessando, o solido se
    # sobrepoe a si mesmo e o volume sai errado sem o kernel reclamar.
    bb = local.bounding_box()
    lo, hi = (bb.min.Y, bb.max.Y) if f.axis == "X" else (bb.min.X, bb.max.X)
    if lo < -GEOM_TOL_MM and hi > GEOM_TOL_MM:
        raise FeatureError(
            f.id,
            f"o perfil cruza o eixo de revolução (eixo {f.axis} do esboço): vai de "
            f"{lo:.6g} a {hi:.6g} mm; ele tem que ficar todo de um lado do eixo",
        )
    if not (0.0 < angle <= 360.0 + 1e-9):
        raise FeatureError(f.id, f"angle tem que estar entre 0 e 360 graus (veio {angle:.6g})")
    direction = plane.x_dir if f.axis == "X" else plane.y_dir
    return bd.revolve(sketch, bd.Axis(plane.origin, direction), min(angle, 360.0))


def _hole_positions(ctx: _Ctx, f: Furo) -> list[tuple[float, float]]:
    ax, ay = _pt2(ctx, f.id, f.at, "at")
    if f.pattern is None:
        return [(ax, ay)]
    if f.pattern.circular is not None:
        p = f.pattern.circular
        radius = _len_mm(ctx, f.id, p.d, "pattern.circular.d", positive=True) / 2
        start = math.radians(_angle_deg(ctx, f.id, p.start, "pattern.circular.start"))
        return [
            (
                ax + radius * math.cos(start + 2 * math.pi * i / p.n),
                ay + radius * math.sin(start + 2 * math.pi * i / p.n),
            )
            for i in range(p.n)
        ]
    p = f.pattern.linear
    assert p is not None
    sx, sy = _pt2(ctx, f.id, p.step, "pattern.linear.step")
    if p.n > 1 and math.hypot(sx, sy) <= GEOM_TOL_MM:
        raise FeatureError(f.id, "pattern.linear.step não pode ser nulo")
    return [(ax + i * sx, ay + i * sy) for i in range(p.n)]


def _do_furo(ctx: _Ctx, f: Furo) -> Any:
    bd = ctx.bd
    target = ctx.solids[f.on.face_de]
    plane = _face_plane(ctx, f.id, f.on)
    if f.kind == "rosca":
        assert f.thread is not None
        if f.thread not in TAP_DRILL_MM:
            known = ", ".join(TAP_DRILL_MM)
            raise FeatureError(
                f.id, f"rosca '{f.thread}' fora da tabela de brocas (conhecidas: {known})"
            )
        dia = TAP_DRILL_MM[f.thread]
    else:
        assert f.d is not None
        dia = _len_mm(ctx, f.id, f.d, "d", positive=True)
    bb = target.bounding_box()
    through = float((bb.max - bb.min).length) + HOLE_OVERSHOOT_MM
    depth = through
    if f.depth is not None:
        depth = _len_mm(ctx, f.id, f.depth, "depth", positive=True)

    countersunk = f.kind == "escareado"
    head_r = cone_h = 0.0
    if countersunk:
        assert f.head_d is not None
        head_r = _len_mm(ctx, f.id, f.head_d, "head_d", positive=True) / 2
        angle = _angle_deg(ctx, f.id, f.head_angle, "head_angle")
        if not (0.0 < angle < 180.0):
            raise FeatureError(f.id, "head_angle tem que estar entre 0 e 180 graus")
        if head_r <= dia / 2:
            raise FeatureError(f.id, "head_d tem que ser maior que d")
        # Cone de angulo total `angle`: o raio cai de head_r para d/2 numa altura
        # h = (head_r - d/2) / tan(angle / 2).
        cone_h = (head_r - dia / 2) / math.tan(math.radians(angle) / 2)
        if f.depth is not None and cone_h >= depth:
            raise FeatureError(f.id, "o escareado é mais fundo que o furo (depth)")

    low = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    n = _DIRS[f.on.direcao]
    result = target
    for k, (x, y) in enumerate(_hole_positions(ctx, f), start=1):
        p = plane.origin + plane.x_dir * x + plane.y_dir * y
        start = (
            p.X + n[0] * HOLE_OVERSHOOT_MM,
            p.Y + n[1] * HOLE_OVERSHOOT_MM,
            p.Z + n[2] * HOLE_OVERSHOOT_MM,
        )
        # Referencial da ferramenta: origem HOLE_OVERSHOOT_MM antes da face, Z
        # entrando no material.
        tool_plane = bd.Plane(origin=start, x_dir=plane.x_dir, z_dir=(-n[0], -n[1], -n[2]))
        tool = bd.Cylinder(dia / 2, HOLE_OVERSHOOT_MM + depth, align=low)
        if countersunk:
            tool = tool + bd.Cylinder(head_r, HOLE_OVERSHOOT_MM, align=low)
            tool = tool + bd.Pos(0, 0, HOLE_OVERSHOOT_MM) * bd.Cone(
                head_r, dia / 2, cone_h, align=low
            )
        before = float(result.volume)
        result = result - (tool_plane * tool)
        if not before - float(result.volume) > MIN_VOLUME_MM3:
            raise FeatureError(
                f.id, f"o furo {k}, em ({x:.6g}, {y:.6g}) mm na face, não remove material"
            )
    return result


def _select_edges(ctx: _Ctx, fid: str, target_id: str, rule: Any) -> Any:
    bd = ctx.bd
    edges = list(ctx.solids[target_id].edges())
    if isinstance(rule, EdgeRule):
        if rule.de is not None:
            sigs = ctx.new_edges[rule.de]
            edges = [e for e in edges if _sig_in(_edge_sig(e), sigs)]
        if rule.paralelas_a is not None:
            axis = _AXES[rule.paralelas_a]
            kept = []
            for e in edges:
                if e.geom_type != bd.GeomType.LINE:
                    continue
                t = (e @ 1) - (e @ 0)
                if abs(_dot(t, axis)) >= (1.0 - NORMAL_TOL) * float(t.length):
                    kept.append(e)
            edges = kept
        if rule.da_face is not None:
            face = _select_face(ctx, fid, target_id, rule.da_face)
            sigs = [_edge_sig(e) for e in face.edges()]
            edges = [e for e in edges if _sig_in(_edge_sig(e), sigs)]
    if not edges:
        raise FeatureError(fid, f"a regra de arestas não seleciona nenhuma aresta de '{target_id}'")
    return bd.ShapeList(edges)


def _do_filete(ctx: _Ctx, f: Filete) -> Any:
    edges = _select_edges(ctx, f.id, f.target, f.edges)
    return ctx.bd.fillet(edges, _len_mm(ctx, f.id, f.r, "r", positive=True))


def _do_chanfro(ctx: _Ctx, f: Chanfro) -> Any:
    edges = _select_edges(ctx, f.id, f.target, f.edges)
    return ctx.bd.chamfer(edges, _len_mm(ctx, f.id, f.c, "c", positive=True))


def _do_casca(ctx: _Ctx, f: Casca) -> Any:
    t = _len_mm(ctx, f.id, f.thickness, "thickness", positive=True)
    openings = [_select_face(ctx, f.id, f.target, d) for d in f.open]
    target = ctx.solids[f.target]
    if openings:
        return ctx.bd.offset(target, amount=-t, openings=openings)
    # Sem aberturas, o offset do build123d 0.14 devolve o solido encolhido (o
    # miolo), nao a casca (medido em 2026-12-19). A casca fechada e o solido menos
    # o miolo.
    return target - ctx.bd.offset(target, amount=-t)


def _union(ctx: _Ctx, shapes: list[Any]) -> Any:
    out = shapes[0]
    for s in shapes[1:]:
        out = out + s
    return out


def _do_padrao_linear(ctx: _Ctx, f: PadraoLinear) -> Any:
    bd = ctx.bd
    step = tuple(_len_mm(ctx, f.id, s, f"step[{i}]") for i, s in enumerate(f.step))
    if f.n > 1 and math.hypot(*step) <= GEOM_TOL_MM:
        raise FeatureError(f.id, "step não pode ser nulo")
    base = ctx.solids[f.of]
    copies = [base.moved(bd.Location((i * step[0], i * step[1], i * step[2]))) for i in range(f.n)]
    return _union(ctx, copies)


def _do_padrao_circular(ctx: _Ctx, f: PadraoCircular) -> Any:
    bd = ctx.bd
    center = tuple(_len_mm(ctx, f.id, c, f"center[{i}]") for i, c in enumerate(f.center))
    angle = _angle_deg(ctx, f.id, f.angle, "angle")
    if not (0.0 < abs(angle) <= 360.0 + 1e-9):
        raise FeatureError(f.id, "angle tem que estar entre 0 e 360 graus (sem ser zero)")
    axis = bd.Axis(center, _AXES[f.axis])
    base = ctx.solids[f.of]
    copies = [base.rotate(axis, i * angle / f.n) for i in range(f.n)]
    return _union(ctx, copies)


def _do_uniao(ctx: _Ctx, f: Uniao) -> Any:
    return _union(ctx, [ctx.solids[i] for i in f.of])


def _do_subtracao(ctx: _Ctx, f: Subtracao) -> Any:
    out = ctx.solids[f.target]
    for tool_id in f.tools:
        before = float(out.volume)
        out = out - ctx.solids[tool_id]
        if not before - float(out.volume) > MIN_VOLUME_MM3:
            raise FeatureError(f.id, f"'{tool_id}' não toca '{f.target}': nada foi removido")
    return out


_SOLID_OPS = {
    Extrudar: _do_extrudar,
    Revolucionar: _do_revolucionar,
    Furo: _do_furo,
    Filete: _do_filete,
    Chanfro: _do_chanfro,
    Casca: _do_casca,
    PadraoLinear: _do_padrao_linear,
    PadraoCircular: _do_padrao_circular,
    Uniao: _do_uniao,
    Subtracao: _do_subtracao,
}

# O que cada operacao tem que fazer com o volume do solido que ela le. O
# OpenCascade as vezes devolve o solido intacto ou vazio sem levantar erro; esta
# conferencia transforma isso em falha da feature.
_MUST_SHRINK = (Casca, Chanfro)
_MUST_CHANGE = (Filete,)


def _check_solid(ctx: _Ctx, f: Any, shape: Any) -> Any:
    bd = ctx.bd
    if shape is None:
        raise FeatureError(f.id, "o kernel não devolveu sólido")
    if isinstance(shape, list | tuple):
        # Algumas operacoes booleanas devolvem uma lista de pecas soltas.
        if not shape:
            raise FeatureError(f.id, "a operação não deixou sólido nenhum")
        shape = bd.Compound(children=list(shape))
    volume = float(getattr(shape, "volume", 0.0))
    if not volume > MIN_VOLUME_MM3:
        raise FeatureError(f.id, "a operação não deixou sólido nenhum (volume zero)")
    if not _is_valid(shape):
        raise FeatureError(f.id, "o kernel devolveu um sólido inválido")
    if isinstance(f, _MUST_SHRINK + _MUST_CHANGE):
        before = float(ctx.solids[f.target].volume)
        if isinstance(f, _MUST_SHRINK) and not before - volume > MIN_VOLUME_MM3:
            raise FeatureError(f.id, "a operação não removeu material")
        if abs(before - volume) <= MIN_VOLUME_MM3:
            raise FeatureError(f.id, "a operação não alterou o sólido")
    return shape


def _resolved(doc_params: Mapping[str, str], values: Mapping[str, Value]) -> tuple:
    return tuple(
        ResolvedParam(n, str(doc_params[n]), v.si, v.kind, format_value(v))
        for n, v in values.items()
    )


def build_solid(doc: PecaDoc, params: Mapping[str, str | int | float] | None = None) -> SolidResult:
    """Executa a arvore e devolve o solido (mm), sem material.

    `params` troca o valor de parametros do documento sem editar o documento (so
    nomes que ja existem em doc.params).
    """
    bd = load_kernel()
    merged: dict[str, Any] = dict(doc.params)
    for name, text in (params or {}).items():
        if name not in merged:
            raise CadError(f"parâmetro desconhecido: '{name}' (a peça '{doc.name}' não o declara)")
        merged[name] = text
    try:
        values = resolve_params(merged)
    except ExprError as exc:
        raise CadError(str(exc)) from exc

    ctx = _Ctx(bd=bd, values=values)
    reports: list[FeatureReport] = []
    for f in doc.features:
        sketches, solids = feature_refs(f)
        try:
            if isinstance(f, Esboco):
                _do_esboco(ctx, f)
                reports.append(FeatureReport(f.id, f.op, None))
                ctx.used.update(solids)
                continue
            shape = _check_solid(ctx, f, _SOLID_OPS[type(f)](ctx, f))
        except FeatureError:
            raise
        except Exception as exc:
            # O kernel levanta de tudo (ValueError, RuntimeError, erros do OCP). O
            # que importa para a oficina e dizer em qual feature foi.
            detail = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
            raise FeatureError(
                f.id,
                f"o kernel de CAD recusou a operação '{f.op}' ({type(exc).__name__}"
                + (f": {detail})" if detail else ")"),
            ) from exc
        ctx.solids[f.id] = shape
        ctx.used.update(sketches)
        ctx.used.update(solids)
        old: list = []
        for ref in solids:
            old.extend(_edge_sig(e) for e in ctx.solids[ref].edges())
        ctx.new_edges[f.id] = [
            s for s in (_edge_sig(e) for e in shape.edges()) if not _sig_in(s, old)
        ]
        reports.append(FeatureReport(f.id, f.op, float(shape.volume) * M3_PER_MM3))

    final_id = doc.final_feature
    final = ctx.solids[final_id]
    warnings: list[str] = []
    for f in doc.features:
        if f.id != final_id and f.id not in ctx.used:
            warnings.append(
                f"a feature '{f.id}' não entra na peça final: nenhuma feature posterior a usa"
            )
    pieces = len(final.solids())
    if pieces > 1:
        warnings.append(
            f"a peça final tem {pieces} sólidos soltos; volume, massa e inércia são do conjunto"
        )
    return SolidResult(
        name=doc.name,
        solid=final,
        params=_resolved(merged, values),
        features=tuple(reports),
        warnings=tuple(warnings),
    )


def build(
    doc: PecaDoc, library: Any, params: Mapping[str, str | int | float] | None = None
) -> BuildResult:
    """Constroi a peca e mede volume, massa, centro de massa e inercia.

    `library`: dicionario id -> peca (load_library(...).parts) ou o LoadReport. A
    densidade e a do material `doc.material`. Falha de feature levanta FeatureError
    com o id; material ausente levanta MaterialError antes de chamar o kernel.
    """
    find_material(library, doc.material)
    geo = build_solid(doc, params)
    return result_from_solid(
        doc.name,
        geo.solid,
        doc.material,
        library,
        params=geo.params,
        features=geo.features,
        mounts=tuple(doc.mounts),
        warnings=geo.warnings,
    )
