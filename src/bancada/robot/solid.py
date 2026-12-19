"""Corpo do robo feito de uma peca da oficina (Fase 6B, item 8).

A peca (`bancada.cad.PecaDoc`) e construida pelo kernel de CAD e vira, no MJCF:

- uma malha com a geometria do solido, que da a massa e a inercia. O MuJoCo integra
  a malha fechada (`inertia="exact"`), entao o tensor e o do solido a menos do erro
  de tesselacao, e nao o do fecho convexo;
- a colisao. O MuJoCo colide com o fecho convexo de cada malha. Quando o fecho
  convexo descreve bem a peca, a propria malha colide. Quando nao (peca em L, em U,
  com rebaixo), a peca e decomposta em cascas convexas pelo CoACD, que so colidem
  e nao tem massa.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bancada.cad.schema import PECA_SUFFIX, PecaDoc, load_peca
from bancada.parts.schema import PartBase
from bancada.robot.schema import Robot

# Fracao minima do fecho convexo que o solido tem que ocupar para o fecho servir de
# colisao. Constante de projeto da bancada: abaixo de 0,9 mais de 10% do volume de
# colisao seria espaco vazio (o vao de um L, o interior de um U), e outra peca que
# devesse entrar ali bateria numa parede que nao existe.
MIN_HULL_FILL = 0.9
# Limiar de concavidade do CoACD (padrao da biblioteca). Menor da mais cascas e
# menos sobra; a sobra medida fica em `SolidBody.collision_excess`.
COACD_THRESHOLD = 0.05
# Deflexao da malha em mm. Mesma do STL da oficina.
MESH_DEFLECTION_MM = 0.01


class SolidError(ValueError):
    pass


@dataclass(frozen=True)
class SolidBody:
    piece: str
    vertices: np.ndarray  # N x 3, metros, no referencial da peca
    faces: np.ndarray  # M x 3
    mass: float  # kg, do solido exato e da densidade do material
    center_of_mass: tuple[float, float, float]  # m
    inertia: tuple  # 3x3, kg m^2, no centro de massa
    volume: float  # m^3
    hull_fill: float  # volume do solido / volume do fecho convexo
    # Cascas convexas de colisao (vertices em metros, faces); vazio quando o fecho
    # convexo da propria malha serve.
    hulls: tuple[tuple[np.ndarray, np.ndarray], ...]
    # Volume das cascas / volume do solido - 1. Zero quando nao ha decomposicao.
    collision_excess: float
    material_id: str
    warnings: tuple[str, ...]


def piece_doc(robot: Robot, name: str, base_dir: Path | None) -> PecaDoc:
    """A peca `name`: embutida no documento do robo (`pieces`) ou no arquivo
    `<name>.peca.yaml` ao lado dele."""
    if name in robot.pieces:
        return robot.pieces[name]
    path = (base_dir or Path.cwd()) / f"{name}{PECA_SUFFIX}"
    if not path.is_file():
        raise SolidError(f"peça '{name}' não está no documento do robô (pieces) nem em {path.name}")
    return load_peca(path)


def _hull_volume(points: np.ndarray) -> float:
    from scipy.spatial import ConvexHull  # vem com o extra cad (dependencia do build123d)

    return float(ConvexHull(points).volume)


# Cache em memoria por (documento da peca, material). O solido, a malha e a
# decomposicao convexa so dependem disso; o Monte Carlo e o servidor recompilam o
# mesmo robo muitas vezes, e a decomposicao de uma peca concava leva minutos.
_CACHE: dict[tuple[str, str], SolidBody] = {}
_CACHE_MAX = 64


def _cache_key(doc: PecaDoc, library: dict[str, PartBase]) -> tuple[str, str]:
    material = library.get(doc.material)
    return doc.model_dump_json(), material.model_dump_json() if material is not None else ""


def build_solid_body(doc: PecaDoc, library: dict[str, PartBase]) -> SolidBody:
    """Corpo solido da peca, com cache. Quem chama nao deve alterar os arrays."""
    key = _cache_key(doc, library)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached
    body = _build_solid_body(doc, library)
    if len(_CACHE) >= _CACHE_MAX:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[key] = body
    return body


def _build_solid_body(doc: PecaDoc, library: dict[str, PartBase]) -> SolidBody:
    from bancada import cad

    try:
        result = cad.build(doc, library)
        vertices_mm, faces = cad.tessellate(result.solid, MESH_DEFLECTION_MM)
    except cad.FeatureError as exc:
        raise SolidError(f"peça '{doc.name}', feature '{exc.feature_id}': {exc.reason}") from exc
    except cad.CadError as exc:
        raise SolidError(f"peça '{doc.name}': {exc}") from exc
    vertices = np.asarray(vertices_mm, dtype=float) * 1e-3
    faces = np.asarray(faces, dtype=int)
    fill = result.volume / _hull_volume(vertices)
    hulls: list[tuple[np.ndarray, np.ndarray]] = []
    excess = 0.0
    if fill < MIN_HULL_FILL:
        import coacd

        coacd.set_log_level("error")
        parts = coacd.run_coacd(coacd.Mesh(vertices, faces), threshold=COACD_THRESHOLD)
        hulls = [(np.asarray(v, dtype=float), np.asarray(f, dtype=int)) for v, f in parts]
        excess = sum(_hull_volume(v) for v, _ in hulls) / result.volume - 1.0
    return SolidBody(
        piece=doc.name,
        vertices=vertices,
        faces=faces,
        mass=result.mass,
        center_of_mass=result.center_of_mass,
        inertia=result.inertia,
        volume=result.volume,
        hull_fill=fill,
        hulls=tuple(hulls),
        collision_excess=excess,
        material_id=result.material_id,
        warnings=tuple(result.warnings),
    )
