"""Exportacao do solido: STEP, STL, 3MF e GLB.

Unidades e eixos dos arquivos (medido em 2026-12-19 com build123d 0.14.0):

- STEP, STL e 3MF: milimetros, nos eixos do referencial da peca.
- GLB: METROS, com um no raiz que gira -90 graus em torno de X (convencao Y para
  cima do glTF). Quem carregar o GLB numa cena Z para cima tem que desfazer esse
  giro ou deixar o carregador aplica-lo.

STL. A malha e gerada aqui, com deflexao ABSOLUTA em mm (o export_stl do build123d
usa deflexao relativa ao tamanho de cada aresta, o que nao permite publicar uma
tolerancia em mm). O arquivo e escrito em binario e depois conferido a partir dos
proprios bytes gravados:

- estanqueidade: toda aresta pertence a exatamente dois triangulos, percorrida em
  sentidos opostos (malha fechada e orientada);
- volume da malha pelo teorema da divergencia, comparado ao volume exato do solido.

Tolerancia de volume publicada no resultado (derivada, nao ajustada):

    |V_malha - V_solido| <= (d + sqrt(3) * 2^-24 * L) * A

onde d e a deflexao linear (maior distancia entre a malha e a superficie), A e a
area da superficie do solido e L a maior coordenada em modulo. Primeiro termo: a
malha fica dentro de uma casca de espessura d em torno da superficie, cujo volume,
em primeira ordem, e d * A. Segundo termo: o STL guarda float32, com erro relativo
de 2^-24 por coordenada, ou seja, um deslocamento de ate sqrt(3) * 2^-24 * L por
vertice. A deflexao e a declarada ao gerador de malha do OpenCascade; a diferenca
realmente medida vai junto no resultado.

Orientacao para impressao: HEURISTICA, nao otimizacao. Regra: a maior face plana
que pode encostar na mesa (nenhum ponto da peca fica alem do plano dela) vai para
baixo, em Z = 0. Nao considera resistencia, suportes nem area em balanco.
"""

from __future__ import annotations

import copy
import math
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bancada.cad.build import (
    MIN_VOLUME_MM3,
    BuildResult,
    CadError,
    SolidResult,
    load_kernel,
)

# Deflexao padrao da malha do STL: 0,01 mm de distancia maxima entre a malha e a
# superficie (bem abaixo da largura de extrusao de uma impressora, 0,4 mm) e 0,1 rad
# de angulo maximo entre segmentos vizinhos (o padrao do build123d).
STL_LINEAR_DEFLECTION_MM = 0.01
STL_ANGULAR_DEFLECTION_RAD = 0.1
# Erro relativo de arredondamento de um float32 (meio ulp): 2^-24.
FLOAT32_REL = 2.0**-24
# Folga para decidir se uma face plana pode encostar na mesa, em mm (acima da
# deflexao da malha grosseira usada nessa conferencia).
# Grade da solda de vertices da malha, em mm: ruido numerico do kernel (da ordem de
# 1e-13 mm) fica muito abaixo, e nenhuma malha util tem vertices distintos tao perto.
WELD_MM = 1e-6
_SUPPORT_TOL_MM = 1e-3
_SUPPORT_MESH_DEFLECTION_MM = 0.1

ORIENTATION_NOTE = (
    "Orientação heurística: a maior face plana que pode encostar na mesa foi posta "
    "para baixo. Não considera resistência, suportes nem balanço."
)

Vec3 = tuple[float, float, float]
Mat3 = tuple[Vec3, Vec3, Vec3]


def _shape(obj: Any) -> Any:
    """Aceita o solido do kernel ou um BuildResult/SolidResult (campo `solid`)."""
    if isinstance(obj, BuildResult | SolidResult):
        return obj.solid
    return obj


def _write(path: Path | str | None, data: bytes) -> None:
    if path is not None:
        Path(path).write_bytes(data)


def _via_file(suffix: str, writer: Any) -> bytes:
    """O kernel so exporta para arquivo: escreve num temporario e le os bytes."""
    with tempfile.TemporaryDirectory(prefix="bancada-cad-") as tmp:
        target = Path(tmp) / f"peca{suffix}"
        writer(str(target))
        if not target.is_file() or target.stat().st_size == 0:
            raise CadError(f"o kernel de CAD não gerou o arquivo {suffix}")
        return target.read_bytes()


def export_step(solid: Any, path: Path | str | None = None) -> bytes:
    """STEP (mm). Devolve os bytes e, se `path` for dado, grava o arquivo."""
    bd = load_kernel()
    data = _via_file(".step", lambda p: bd.export_step(_shape(solid), p))
    _write(path, data)
    return data


def export_3mf(
    solid: Any,
    path: Path | str | None = None,
    *,
    linear_deflection: float = 0.001,
    angular_deflection: float = 0.1,
) -> bytes:
    """3MF (mm), pela lib3mf que vem com o build123d. As deflexoes sao repassadas
    ao build123d como ele as define (a linear e relativa ao tamanho das arestas)."""
    bd = load_kernel()

    def writer(p: str) -> None:
        mesher = bd.Mesher()
        mesher.add_shape(
            _shape(solid),
            linear_deflection=linear_deflection,
            angular_deflection=angular_deflection,
        )
        mesher.write(p)

    data = _via_file(".3mf", writer)
    _write(path, data)
    return data


def export_glb(
    solid: Any,
    path: Path | str | None = None,
    *,
    linear_deflection: float = 0.001,
    angular_deflection: float = 0.1,
) -> bytes:
    """GLB (glTF binario): metros, Y para cima (ver o topo do arquivo)."""
    bd = load_kernel()
    data = _via_file(
        ".glb",
        lambda p: bd.export_gltf(
            _shape(solid),
            p,
            binary=True,
            linear_deflection=linear_deflection,
            angular_deflection=angular_deflection,
        ),
    )
    _write(path, data)
    return data


# --- Malha ------------------------------------------------------------------------


def tessellate(
    solid: Any,
    linear_deflection_mm: float = STL_LINEAR_DEFLECTION_MM,
    angular_deflection_rad: float = STL_ANGULAR_DEFLECTION_RAD,
) -> tuple[np.ndarray, np.ndarray]:
    """Malha de triangulos do solido, em mm, com deflexao linear absoluta.

    Devolve (vertices float32 N x 3, triangulos int M x 3), com os vertices
    soldados: o kernel gera uma malha por face e repete os vertices das arestas
    comuns; aqui os repetidos (mesma celula de uma grade de WELD_MM) viram um so. A
    orientacao dos triangulos e a do solido (normal para fora).
    """
    load_kernel()
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_Orientation
    from OCP.TopLoc import TopLoc_Location

    if not linear_deflection_mm > 0 or not angular_deflection_rad > 0:
        raise CadError("as deflexões da malha têm que ser maiores que zero")
    # Copia: a malha fica guardada dentro da forma do OpenCascade, e a do chamador
    # nao deve ser trocada por esta.
    shape = copy.deepcopy(_shape(solid))
    BRepTools.Clean_s(shape.wrapped)
    # Terceiro argumento False: deflexao absoluta, em mm.
    BRepMesh_IncrementalMesh(
        shape.wrapped, linear_deflection_mm, False, angular_deflection_rad, True
    )
    points: list[tuple[float, float, float]] = []
    triangles: list[tuple[int, int, int]] = []
    for face in shape.faces():
        loc = TopLoc_Location()
        poly = BRep_Tool.Triangulation_s(face.wrapped, loc)
        if poly is None:
            raise CadError("o gerador de malha não conseguiu triangular uma face do sólido")
        trsf = loc.Transformation()
        offset = len(points)
        for i in range(1, poly.NbNodes() + 1):
            p = poly.Node(i).Transformed(trsf)
            points.append((p.X(), p.Y(), p.Z()))
        # Face com orientacao invertida: troca dois vertices para a normal do
        # triangulo sair do material.
        flip = face.wrapped.Orientation() == TopAbs_Orientation.TopAbs_REVERSED
        for i in range(1, poly.NbTriangles() + 1):
            t = poly.Triangle(i)
            a, b, c = t.Value(1) - 1 + offset, t.Value(2) - 1 + offset, t.Value(3) - 1 + offset
            triangles.append((a, c, b) if flip else (a, b, c))
    if not triangles:
        raise CadError("o sólido não gerou malha")
    pts = np.asarray(points, dtype=np.float64)
    # Solda: vertices na mesma celula de uma grade de WELD_MM sao o mesmo vertice, e
    # todos recebem as coordenadas do primeiro, para sairem identicos no arquivo. Se
    # dois vertices que deveriam ser um cairem em celulas vizinhas, a solda nao
    # acontece e a conferencia acusa aresta aberta: o erro aparece, nao some.
    cells = np.round(pts / WELD_MM).astype(np.int64)
    _, first, inverse = np.unique(cells, axis=0, return_index=True, return_inverse=True)
    tris = inverse.reshape(-1)[np.asarray(triangles, dtype=np.int64)]
    return pts[first].astype("<f4"), tris


def stl_bytes(vertices: np.ndarray, triangles: np.ndarray) -> bytes:
    """STL binario: cabecalho de 80 bytes, numero de triangulos (uint32) e, por
    triangulo, normal e tres vertices em float32 mais dois bytes de atributo."""
    v = np.asarray(vertices, dtype="<f4")[np.asarray(triangles)]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]).astype(np.float64)
    length = np.linalg.norm(n, axis=1)
    n = np.divide(n, length[:, None], out=np.zeros_like(n), where=length[:, None] > 0)
    record = np.zeros(
        len(v), dtype=[("normal", "<f4", 3), ("verts", "<f4", (3, 3)), ("attr", "<u2")]
    )
    record["normal"] = n
    record["verts"] = v
    header = b"bancada: STL binario, unidade mm".ljust(80, b" ")
    return header + struct.pack("<I", len(v)) + record.tobytes()


@dataclass(frozen=True)
class MeshCheck:
    triangles: int
    # Triangulos com dois vertices iguais (area zero); ficam fora da contagem de
    # arestas e nao contribuem para o volume.
    degenerate: int
    # Arestas com um triangulo so (buraco na malha).
    open_edges: int
    # Arestas com mais de dois triangulos.
    non_manifold_edges: int
    # Arestas com dois triangulos percorrendo-a no mesmo sentido.
    misoriented_edges: int
    # Volume com sinal, em mm^3: positivo quando as normais saem do material.
    volume_mm3: float

    @property
    def watertight(self) -> bool:
        return (
            self.triangles > 0
            and self.open_edges == 0
            and self.non_manifold_edges == 0
            and self.misoriented_edges == 0
        )


def check_stl(data: bytes) -> MeshCheck:
    """Confere um STL binario a partir dos bytes.

    Vertices sao iguais quando os tres float32 tem o mesmo valor. Cada triangulo
    (a, b, c) percorre as arestas a->b, b->c e c->a. Malha estanque e orientada:
    cada aresta dirigida aparece exatamente uma vez, e a oposta tambem.

    Volume pelo teorema da divergencia: para o campo F = r / 3 (divergente 1), o
    fluxo por um triangulo de vertices p0, p1, p2 e p0 . (p1 x p2) / 6; a soma sobre
    a superficie fechada da o volume.
    """
    if len(data) < 84:
        raise CadError("STL inválido: arquivo curto demais")
    (count,) = struct.unpack("<I", data[80:84])
    if len(data) != 84 + 50 * count:
        raise CadError("STL inválido: o tamanho não bate com o número de triângulos (ASCII?)")
    record = np.frombuffer(
        data,
        dtype=[("normal", "<f4", 3), ("verts", "<f4", (3, 3)), ("attr", "<u2")],
        offset=84,
        count=count,
    )
    verts = record["verts"]
    _, inverse = np.unique(verts.reshape(-1, 3), axis=0, return_inverse=True)
    tris = inverse.reshape(-1, 3)

    directed: dict[tuple[int, int], int] = {}
    degenerate = 0
    for a, b, c in tris.tolist():
        if a == b or b == c or a == c:
            degenerate += 1
            continue
        for edge in ((a, b), (b, c), (c, a)):
            directed[edge] = directed.get(edge, 0) + 1
    open_edges = non_manifold = misoriented = 0
    seen: set[tuple[int, int]] = set()
    for a, b in directed:
        key = (a, b) if a < b else (b, a)
        if key in seen:
            continue
        seen.add(key)
        fwd = directed.get(key, 0)
        back = directed.get((key[1], key[0]), 0)
        if fwd + back == 1:
            open_edges += 1
        elif fwd + back > 2:
            non_manifold += 1
        elif fwd != 1:
            misoriented += 1

    p = verts.astype(np.float64)
    volume = float(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6.0)
    return MeshCheck(
        triangles=int(count),
        degenerate=degenerate,
        open_edges=open_edges,
        non_manifold_edges=non_manifold,
        misoriented_edges=misoriented,
        volume_mm3=volume,
    )


# --- Orientacao para impressao ----------------------------------------------------


@dataclass(frozen=True)
class PrintOrientation:
    """Transformacao aplicada: p_novo = rotation . p + translation (mm)."""

    rotation: Mat3
    translation_mm: Vec3
    # Area da face que foi para baixo, em mm^2. None se nenhuma face serviu.
    face_area_mm2: float | None
    heuristic: bool
    note: str


_IDENTITY: Mat3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def _rotation_to_down(n: Vec3) -> tuple[Mat3, Vec3, float]:
    """Rotacao que leva o vetor unitario n para -Z: (matriz, eixo, angulo em graus).

    Formula de Rodrigues: R = I + sin(t) K + (1 - cos(t)) K^2, com K a matriz do
    produto vetorial pelo eixo unitario k = n x (-Z) / |n x (-Z)| e cos(t) = n . (-Z).
    """
    cos_t = max(-1.0, min(1.0, -n[2]))
    axis = (-n[1], n[0], 0.0)  # n x (0, 0, -1)
    norm = math.hypot(axis[0], axis[1])
    if norm < 1e-12:
        if cos_t > 0:
            return _IDENTITY, (1.0, 0.0, 0.0), 0.0
        # n = +Z: meia volta em torno de X.
        return ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)), (1.0, 0.0, 0.0), 180.0
    k = (axis[0] / norm, axis[1] / norm, 0.0)
    t = math.acos(cos_t)
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    r = np.eye(3) + math.sin(t) * kx + (1.0 - math.cos(t)) * (kx @ kx)
    return tuple(tuple(float(x) for x in row) for row in r), k, math.degrees(t)  # type: ignore[return-value]


def orient_for_print(solid: Any) -> tuple[Any, PrintOrientation]:
    """Devolve (solido girado e apoiado em Z = 0, transformacao aplicada).

    Heuristica (ver o topo do arquivo). Empate de area: fica a face que exige o
    menor giro; persistindo, a de normal menor na ordem (x, y, z).
    """
    bd = load_kernel()
    shape = _shape(solid)
    cloud, _ = tessellate(shape, _SUPPORT_MESH_DEFLECTION_MM, 0.5)
    cloud = cloud.astype(np.float64)
    tol = _SUPPORT_TOL_MM + _SUPPORT_MESH_DEFLECTION_MM
    found: list[tuple[float, float, Vec3]] = []
    for face in shape.faces():
        if face.geom_type != bd.GeomType.PLANE:
            continue
        nv = face.normal_at()
        n = (float(nv.X), float(nv.Y), float(nv.Z))
        c = face.center(bd.CenterOf.MASS)
        beyond = (cloud - np.array([c.X, c.Y, c.Z])) @ np.array(n)
        if float(beyond.max()) > tol:
            continue  # ha material alem do plano: a face nao encosta na mesa
        found.append((float(face.area), -n[2], n))
    if not found:
        bb = shape.bounding_box()
        moved = shape.moved(bd.Location((0, 0, -bb.min.Z)))
        return moved, PrintOrientation(
            _IDENTITY,
            (0.0, 0.0, float(-bb.min.Z)),
            None,
            True,
            "Nenhuma face plana pode encostar na mesa; a peça ficou como estava. "
            + ORIENTATION_NOTE,
        )
    best_area = max(a for a, _, _ in found)
    ties = [f for f in found if best_area - f[0] <= 1e-9 * best_area]
    ties.sort(key=lambda f: (-f[1], f[2]))
    area, _, normal = ties[0]
    rotation, axis, degrees = _rotation_to_down(normal)
    turned = shape if degrees == 0.0 else shape.rotate(bd.Axis((0, 0, 0), axis), degrees)
    z_min = float(turned.bounding_box().min.Z)
    turned = turned.moved(bd.Location((0, 0, -z_min)))
    return turned, PrintOrientation(rotation, (0.0, 0.0, -z_min), area, True, ORIENTATION_NOTE)


# --- STL ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StlExport:
    data: bytes
    path: Path | None
    check: MeshCheck
    watertight: bool
    # Volumes em m^3 (o arquivo esta em mm).
    mesh_volume: float
    solid_volume: float
    # |V_malha - V_solido| / V_solido, medido.
    volume_error_rel: float
    # Limite derivado para esse erro (ver o topo do arquivo).
    volume_tolerance_rel: float
    within_tolerance: bool
    linear_deflection_mm: float
    angular_deflection_rad: float
    # None quando orient=False: a peca saiu nos eixos em que foi construida.
    orientation: PrintOrientation | None


def export_stl(
    solid: Any,
    path: Path | str | None = None,
    *,
    orient: bool = False,
    linear_deflection_mm: float = STL_LINEAR_DEFLECTION_MM,
    angular_deflection_rad: float = STL_ANGULAR_DEFLECTION_RAD,
) -> StlExport:
    """STL binario (mm) com a conferencia de estanqueidade e de volume no resultado.

    Nao levanta erro se a malha sair aberta ou fora da tolerancia: devolve
    watertight / within_tolerance falsos, e quem chama decide (a oficina deve
    avisar e nao entregar o arquivo como bom).
    """
    shape = _shape(solid)
    orientation = None
    if orient:
        shape, orientation = orient_for_print(shape)
    solid_mm3 = float(shape.volume)
    if not solid_mm3 > MIN_VOLUME_MM3:
        raise CadError("o sólido não tem volume; nada a exportar")
    vertices, triangles = tessellate(shape, linear_deflection_mm, angular_deflection_rad)
    data = stl_bytes(vertices, triangles)
    check = check_stl(data)
    area_mm2 = float(shape.area)
    reach_mm = float(np.abs(vertices).max())
    tol_mm3 = (linear_deflection_mm + math.sqrt(3.0) * FLOAT32_REL * reach_mm) * area_mm2
    err_rel = abs(check.volume_mm3 - solid_mm3) / solid_mm3
    tol_rel = tol_mm3 / solid_mm3
    _write(path, data)
    return StlExport(
        data=data,
        path=Path(path) if path is not None else None,
        check=check,
        watertight=check.watertight,
        mesh_volume=check.volume_mm3 * 1e-9,
        solid_volume=solid_mm3 * 1e-9,
        volume_error_rel=err_rel,
        volume_tolerance_rel=tol_rel,
        within_tolerance=err_rel <= tol_rel,
        linear_deflection_mm=linear_deflection_mm,
        angular_deflection_rad=angular_deflection_rad,
        orientation=orientation,
    )
