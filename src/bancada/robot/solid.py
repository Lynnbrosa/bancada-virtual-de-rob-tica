"""Corpo do robo feito de uma peca da oficina (Fase 6B, item 8).

A peca (`bancada.cad.PecaDoc`) e construida pelo kernel de CAD e vira, no MJCF:

- uma malha com a geometria do solido, que da a massa e a inercia. O MuJoCo integra
  a malha fechada (`inertia="exact"`), entao o tensor e o do solido a menos do erro
  de tesselacao, e nao o do fecho convexo;
- a colisao. O MuJoCo colide com o fecho convexo de cada malha. Quando o fecho
  convexo descreve bem a peca, a propria malha colide. Quando nao (peca em L, em U,
  com rebaixo), a peca e decomposta em cascas convexas pelo CoACD, que so colidem
  e nao tem massa.

A decomposicao e a parte lenta (dezenas de segundos a minutos). As cascas ficam em
disco, fora do repo, e valem entre processos. So elas: o solido, a malha, a massa e a
inercia saem do kernel de CAD em todo processo, entao um arquivo de cache velho ou
estragado nunca muda um numero da fisica alem da forma de colisao.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass
from importlib.metadata import version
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
# Iteracoes da busca de cada corte (padrao da biblioteca: 150). E o que mais pesa no
# tempo. Medido no suporte e no cubo de examples/robo_4_rodas_oficina: com 60 a sobra
# das cascas nao aumentou; com 30 o tempo de CPU caiu pouco e o cubo ganhou cascas.
COACD_ITERATIONS = 60
# Tudo o que vai para o CoACD alem da malha. Entra na chave do cache em disco.
COACD_PARAMS = {"threshold": COACD_THRESHOLD, "mcts_iterations": COACD_ITERATIONS}
# Malha entregue ao CoACD, mais grossa que a da fisica: o tempo cresce com o numero de
# triangulos. O erro de forma da colisao num furo ou cilindro fica limitado pela
# deflexao linear (0,05 mm). Massa e inercia usam a malha fina e o solido exato.
COLLISION_DEFLECTION_MM = 0.05
COLLISION_ANGULAR_RAD = 0.35
# Pasta das cascas guardadas em disco. Padrao: ~/.bancada/cascas. Pode ser apagada a
# qualquer momento; as cascas sao refeitas.
ENV_HULL_CACHE_DIR = "BANCADA_HULL_CACHE_DIR"
# Muda quando o formato do arquivo de cascas mudar.
HULL_CACHE_FORMAT = 1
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


# O kernel de CAD (OpenCascade) nao e seguro entre threads: um uso de cada vez no
# processo inteiro. O servidor usa esta mesma trava. Nunca segurar durante a
# decomposicao convexa, que nao usa o kernel e demora.
KERNEL_LOCK = threading.RLock()
# Uma decomposicao de cada vez: o CoACD ja ocupa todos os nucleos com uma so, e a
# biblioteca nao declara que aceita chamadas simultaneas.
_COACD_LOCK = threading.Lock()

# Cache em memoria por (documento da peca, material, com decomposicao). O solido, a malha e a
# decomposicao convexa so dependem disso; o Monte Carlo e o servidor recompilam o
# mesmo robo muitas vezes.
_CACHE: dict[tuple[str, str, bool], SolidBody] = {}
_CACHE_MAX = 64


class _Build:
    """Uma construcao em andamento. Quem pede a mesma peca espera por ela."""

    def __init__(self, piece: str) -> None:
        self.piece = piece
        self.stage = "solido"  # solido | espera | colisao
        self.started = time.monotonic()
        self.done = threading.Event()
        self.body: SolidBody | None = None
        self.error: Exception | None = None


_BUILDS: dict[tuple[str, str, bool], _Build] = {}
_STATE_LOCK = threading.Lock()  # protege _CACHE e _BUILDS; so segurada por instantes


def compiling() -> list[dict]:
    """Pecas em construcao agora. `stage`: solido (kernel de CAD), espera (outra peca
    esta sendo decomposta) ou colisao (decomposicao convexa, a parte lenta)."""
    now = time.monotonic()
    with _STATE_LOCK:
        return [
            {"piece": b.piece, "stage": b.stage, "seconds": round(now - b.started, 1)}
            for b in _BUILDS.values()
        ]


def _cache_key(doc: PecaDoc, library: dict[str, PartBase]) -> tuple[str, str]:
    material = library.get(doc.material)
    return doc.model_dump_json(), material.model_dump_json() if material is not None else ""


def build_solid_body(
    doc: PecaDoc, library: dict[str, PartBase], *, decompose: bool = True
) -> SolidBody:
    """Corpo solido da peca, com cache. Quem chama nao deve alterar os arrays.

    `decompose=False` pula a decomposicao convexa: `hulls` vem vazio mesmo em peca
    concava. Serve so para desenhar.

    Pedidos simultaneos da mesma peca fazem uma construcao so; se ela falha, todos
    recebem o erro e o proximo pedido tenta de novo."""
    piece = _cache_key(doc, library)
    key = (*piece, decompose)
    with _STATE_LOCK:
        # O corpo completo serve para desenhar; o contrario nao vale.
        cached = _CACHE.get((*piece, True)) or _CACHE.get(key)
        if cached is not None:
            return cached
        build = _BUILDS.get(key)
        mine = build is None
        if mine:
            build = _BUILDS[key] = _Build(doc.name)
    if not mine:
        build.done.wait()
        if build.body is None:
            raise SolidError(str(build.error)) from build.error
        return build.body
    try:
        build.body = _build_solid_body(doc, library, build, decompose)
        return build.body
    except Exception as exc:
        build.error = exc
        raise
    finally:
        with _STATE_LOCK:
            if build.body is not None:
                if len(_CACHE) >= _CACHE_MAX:
                    _CACHE.pop(next(iter(_CACHE)))
                _CACHE[key] = build.body
            del _BUILDS[key]
        build.done.set()


def hull_cache_dir() -> Path:
    raw = os.environ.get(ENV_HULL_CACHE_DIR, "").strip()
    return Path(raw) if raw else Path.home() / ".bancada" / "cascas"


def _hull_key(vertices: np.ndarray, faces: np.ndarray) -> str:
    """Soma de tudo o que decide o resultado do CoACD: a malha exata que ele recebe
    (e portanto a peca, a deflexao e a versao do kernel), os parametros e a versao."""
    head = {"format": HULL_CACHE_FORMAT, "coacd": version("coacd"), "params": COACD_PARAMS}
    digest = hashlib.sha256(json.dumps(head, sort_keys=True).encode("ascii"))
    digest.update(np.asarray(vertices.shape + faces.shape, dtype="<i8").tobytes())
    digest.update(vertices.astype("<f8").tobytes())
    digest.update(faces.astype("<i8").tobytes())
    return digest.hexdigest()


def _read_hulls(path: Path) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """Cascas gravadas, ou None quando o arquivo falta ou nao presta."""
    try:
        with np.load(path, allow_pickle=False) as data:
            hulls = [
                (np.asarray(data[f"v{i}"], dtype=float), np.asarray(data[f"f{i}"], dtype=int))
                for i in range(int(data["count"]))
            ]
    except Exception:  # truncado, de outro formato, sem permissao: refaz
        return None
    good = all(v.ndim == 2 and v.shape[1] == 3 and np.isfinite(v).all() for v, _ in hulls)
    return hulls if hulls and good else None


def _write_hulls(path: Path, hulls: list[tuple[np.ndarray, np.ndarray]]) -> None:
    arrays = {"count": np.array(len(hulls))}
    for i, (v, f) in enumerate(hulls):
        arrays[f"v{i}"], arrays[f"f{i}"] = v, f
    # Nome temporario e troca atomica: outro processo nunca le um arquivo pela metade.
    partial = path.with_name(f"{path.stem}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with partial.open("wb") as out:
            np.savez_compressed(out, **arrays)
        os.replace(partial, path)
    except OSError:  # sem permissao ou disco cheio: segue sem cache
        with contextlib.suppress(OSError):
            partial.unlink()


def _decompose(vertices: np.ndarray, faces: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    import coacd

    coacd.set_log_level("error")
    parts = coacd.run_coacd(coacd.Mesh(vertices, faces), **COACD_PARAMS)
    return [(np.asarray(v, dtype=float), np.asarray(f, dtype=int)) for v, f in parts]


def _collision_hulls(
    vertices: np.ndarray, faces: np.ndarray, build: _Build
) -> list[tuple[np.ndarray, np.ndarray]]:
    path = hull_cache_dir() / f"{_hull_key(vertices, faces)}.npz"
    hulls = _read_hulls(path)
    if hulls is not None:
        return hulls
    build.stage = "espera"
    with _COACD_LOCK:
        # Outra peca com a mesma forma pode ter sido decomposta durante a espera.
        hulls = _read_hulls(path)
        if hulls is None:
            build.stage = "colisao"
            hulls = _decompose(vertices, faces)
            _write_hulls(path, hulls)
    return hulls


def _build_solid_body(
    doc: PecaDoc, library: dict[str, PartBase], build: _Build, decompose: bool
) -> SolidBody:
    from bancada import cad

    try:
        with KERNEL_LOCK:
            result = cad.build(doc, library)
            vertices_mm, faces = cad.tessellate(result.solid, MESH_DEFLECTION_MM)
            vertices = np.asarray(vertices_mm, dtype=float) * 1e-3
            faces = np.asarray(faces, dtype=int)
            fill = result.volume / _hull_volume(vertices)
            if decompose and fill < MIN_HULL_FILL:
                coarse_mm, coarse_faces = cad.tessellate(
                    result.solid, COLLISION_DEFLECTION_MM, COLLISION_ANGULAR_RAD
                )
    except cad.FeatureError as exc:
        raise SolidError(f"peça '{doc.name}', feature '{exc.feature_id}': {exc.reason}") from exc
    except cad.CadError as exc:
        raise SolidError(f"peça '{doc.name}': {exc}") from exc
    hulls: list[tuple[np.ndarray, np.ndarray]] = []
    excess = 0.0
    if decompose and fill < MIN_HULL_FILL:
        coarse = np.asarray(coarse_mm, dtype=float) * 1e-3
        hulls = _collision_hulls(coarse, np.asarray(coarse_faces, dtype=int), build)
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
