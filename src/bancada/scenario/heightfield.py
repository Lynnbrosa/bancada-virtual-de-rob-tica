"""Mapas de altura: terreno procedural e varredura 3D (malha) rasterizada.

So numpy; nada de MuJoCo aqui. scenario/worlds.py transforma o HeightGrid em
<hfield> do MJCF.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Limite de pontos da grade. O hfield vai escrito no MJCF como texto; acima
# disso o arquivo passa de alguns MB e a compilacao fica lenta.
MAX_GRID_POINTS = 512 * 512
_FILE_UNIT_SCALE = {"mm": 0.001, "cm": 0.01, "m": 1.0, "in": 0.0254}


class HeightfieldError(ValueError):
    pass


@dataclass(frozen=True)
class HeightGrid:
    """Alturas z[i, j] no ponto (x[j], y[i]). x e y sao crescentes e uniformes."""

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    # Pontos da grade sem dado (varredura que nao cobre o retangulo todo). Foram
    # preenchidos com a menor altura.
    missing: int = 0

    def height_at(self, x: float, y: float) -> float:
        """Altura por interpolacao bilinear (a mesma superficie, a menos da
        diagonal de cada celula, que o MuJoCo usa para colidir)."""
        fx = (x - self.x[0]) / (self.x[1] - self.x[0])
        fy = (y - self.y[0]) / (self.y[1] - self.y[0])
        j = int(min(max(math.floor(fx), 0), len(self.x) - 2))
        i = int(min(max(math.floor(fy), 0), len(self.y) - 2))
        tx, ty = fx - j, fy - i
        z = self.z
        return float(
            z[i, j] * (1 - tx) * (1 - ty)
            + z[i, j + 1] * tx * (1 - ty)
            + z[i + 1, j] * (1 - tx) * ty
            + z[i + 1, j + 1] * tx * ty
        )


def _axis(extent: float, resolution: float, what: str) -> np.ndarray:
    n = round(extent / resolution) + 1
    if n < 3:
        raise HeightfieldError(f"{what}: a grade precisa de pelo menos 3 pontos por lado")
    return np.linspace(-extent / 2, extent / 2, n)


def procedural_heights(
    *,
    seed: int,
    amplitude: float,
    correlation_length: float,
    length: float,
    width: float,
    resolution: float | None = None,
    flat_radius: float = 0.3,
    modes: int = 64,
) -> HeightGrid:
    """Terreno irregular deterministico: soma de cossenos de fase aleatoria.

        h(p) = sqrt(2 / M) * soma_m cos(k_m . p + fase_m)

    com k_m sorteado de uma normal 2D de desvio 1 / L por componente e fase
    uniforme em [0, 2 pi). Cada termo tem variancia 1 / M, entao h tem variancia
    1; e como E[cos(k . r)] = exp(-|r|^2 / (2 L^2)) para k normal (funcao
    caracteristica da gaussiana), a autocorrelacao esperada e
    C(r) = exp(-r^2 / (2 L^2)): L e o comprimento de correlacao pedido. (Metodo
    de fases aleatorias; Shinozuka e Deodatis, "Simulation of stochastic
    processes by spectral representation", Appl. Mech. Rev. 44, 1991.)

    Depois da soma: a media e tirada e a altura e escalada para o valor RMS ser
    exatamente `amplitude` na regiao fora da area achatada. Em torno da origem,
    ate `flat_radius`, a altura e zero (o robo nasce ali); dai ate
    flat_radius + L ela cresce com uma janela suave (smoothstep).

    O sorteio usa numpy PCG64 com a semente dada: mesma semente, mesmo terreno.
    """
    if amplitude <= 0 or correlation_length <= 0:
        raise HeightfieldError("amplitude e correlation_length têm que ser positivos")
    step = resolution if resolution is not None else correlation_length / 8
    x = _axis(length, step, "terreno")
    y = _axis(width, step, "terreno")
    if len(x) * len(y) > MAX_GRID_POINTS:
        raise HeightfieldError(
            f"terreno com {len(x)} x {len(y)} pontos passa do limite de {MAX_GRID_POINTS}; "
            "aumente resolution ou reduza o tamanho"
        )
    rng = np.random.Generator(np.random.PCG64(seed))
    k = rng.standard_normal((modes, 2)) / correlation_length
    phase = rng.random(modes) * 2 * math.pi
    gx, gy = np.meshgrid(x, y)
    raw = np.zeros_like(gx)
    for (kx, ky), ph in zip(k, phase, strict=True):
        raw += np.cos(kx * gx + ky * gy + ph)
    raw *= math.sqrt(2 / modes)

    r = np.hypot(gx, gy)
    t = np.clip((r - flat_radius) / correlation_length, 0.0, 1.0)
    window = t * t * (3 - 2 * t)
    full = window >= 1.0
    if full.sum() < 16:
        raise HeightfieldError(
            "terreno pequeno demais: quase tudo cai na área achatada em torno da origem"
        )
    raw = raw - raw[full].mean()
    rms = math.sqrt(float((raw[full] ** 2).mean()))
    return HeightGrid(x=x, y=y, z=window * raw * (amplitude / rms))


# --- varredura 3D ---


def _read_stl(path: Path) -> np.ndarray:
    data = path.read_bytes()
    if len(data) >= 84:
        (count,) = struct.unpack_from("<I", data, 80)
        if len(data) == 84 + 50 * count:
            rec = np.frombuffer(
                data, dtype=np.dtype([("f0", "<f4", (12,)), ("f1", "<u2")]), offset=84
            )
            return rec["f0"][:, 3:].reshape(-1, 3, 3).astype(float)
    # STL de texto: so as linhas "vertex x y z" interessam.
    verts = [
        [float(v) for v in line.split()[1:4]]
        for line in data.decode("ascii", errors="replace").splitlines()
        if line.strip().startswith("vertex")
    ]
    if not verts or len(verts) % 3:
        raise HeightfieldError(f"não consegui ler o STL '{path.name}'")
    return np.array(verts, dtype=float).reshape(-1, 3, 3)


def _read_obj(path: Path) -> np.ndarray:
    verts: list[list[float]] = []
    tris: list[tuple[int, int, int]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            verts.append([float(v) for v in parts[1:4]])
        elif parts[0] == "f":
            # "f 1/2/3 4/5/6 ...": so o indice do vertice; negativo conta do fim.
            idx = [int(p.split("/")[0]) for p in parts[1:]]
            idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
            for a in range(1, len(idx) - 1):  # leque para faces com mais de 3 lados
                tris.append((idx[0], idx[a], idx[a + 1]))
    if not verts or not tris:
        raise HeightfieldError(f"não consegui ler o OBJ '{path.name}'")
    return np.array(verts, dtype=float)[np.array(tris)]


def read_triangles(path: Path, file_unit: str) -> np.ndarray:
    """Triangulos (T, 3, 3) em metros de um STL (binario ou texto) ou OBJ."""
    suffix = path.suffix.lower()
    if suffix == ".stl":
        tris = _read_stl(path)
    elif suffix == ".obj":
        tris = _read_obj(path)
    else:
        raise HeightfieldError(
            f"varredura '{path.name}': só STL e OBJ são lidos (nuvem de pontos não é suportada)"
        )
    return tris * _FILE_UNIT_SCALE[file_unit]


def mesh_heights(tris: np.ndarray, resolution: float) -> HeightGrid:
    """Mapa de alturas de uma malha: em cada ponto da grade, o maior z entre os
    triangulos cuja projecao em xy contem o ponto (interpolacao baricentrica).

    E uma representacao 2,5D: balanco, tunel e parede vertical se perdem (fica
    so a superficie de cima). O erro em relacao a malha e o da amostragem: entre
    dois pontos da grade a altura e interpolada, entao detalhe menor que
    `resolution` some.
    """
    lo = tris.reshape(-1, 3).min(axis=0)
    hi = tris.reshape(-1, 3).max(axis=0)
    nx = round((hi[0] - lo[0]) / resolution) + 1
    ny = round((hi[1] - lo[1]) / resolution) + 1
    if nx < 3 or ny < 3:
        raise HeightfieldError("varredura menor que três passos de resolution em x ou y")
    if nx * ny > MAX_GRID_POINTS:
        raise HeightfieldError(
            f"varredura com {nx} x {ny} pontos passa do limite de {MAX_GRID_POINTS}; "
            "aumente resolution"
        )
    x = np.linspace(lo[0], hi[0], nx)
    y = np.linspace(lo[1], hi[1], ny)
    dx, dy = x[1] - x[0], y[1] - y[0]
    z = np.full((ny, nx), -np.inf)
    eps = 1e-9
    for a, b, c in tris:
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-18:
            continue  # triangulo vertical ou degenerado: nao tem area em xy
        j0 = max(math.ceil((min(a[0], b[0], c[0]) - lo[0]) / dx - eps), 0)
        j1 = min(math.floor((max(a[0], b[0], c[0]) - lo[0]) / dx + eps), nx - 1)
        i0 = max(math.ceil((min(a[1], b[1], c[1]) - lo[1]) / dy - eps), 0)
        i1 = min(math.floor((max(a[1], b[1], c[1]) - lo[1]) / dy + eps), ny - 1)
        if j1 < j0 or i1 < i0:
            continue
        px, py = np.meshgrid(x[j0 : j1 + 1], y[i0 : i1 + 1])
        # Coordenadas baricentricas do ponto no triangulo projetado.
        w0 = ((b[1] - c[1]) * (px - c[0]) + (c[0] - b[0]) * (py - c[1])) / den
        w1 = ((c[1] - a[1]) * (px - c[0]) + (a[0] - c[0]) * (py - c[1])) / den
        w2 = 1 - w0 - w1
        inside = (w0 >= -1e-7) & (w1 >= -1e-7) & (w2 >= -1e-7)
        zt = np.where(inside, w0 * a[2] + w1 * b[2] + w2 * c[2], -np.inf)
        block = z[i0 : i1 + 1, j0 : j1 + 1]
        np.maximum(block, zt, out=block)
    hole = ~np.isfinite(z)
    if hole.all():
        raise HeightfieldError("a varredura não tem nenhuma face voltada para cima ou para baixo")
    z[hole] = z[~hole].min()
    return HeightGrid(x=x, y=y, z=z, missing=int(hole.sum()))
