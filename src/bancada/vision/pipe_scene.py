"""Interior de um cano visto por uma camera no eixo, com defeitos de verdade conhecida.

Cada pixel e um raio que sai da camera e fura o cilindro da parede. Com a camera no eixo
e olhando ao longo dele, a conta e exata e fechada (sem GPU e sem tela):
    raio:      d = ((u - cx)/fx, (v - cy)/fy, 1)
    cilindro:  x^2 + y^2 = R^2   =>   Z = R / sqrt(dx^2 + dy^2)
Z e a distancia axial da camera ao ponto da parede.

Coordenadas da parede (metros): s ao longo do eixo; arco = R * theta, com theta = 0 no
topo (12 h) e crescendo no sentido horario de quem olha para a frente (3 h = direita).

Luz: anel no proprio robo, junto da camera. Fonte pontual com parede lambertiana:
    E ~ cos(incidencia) / d^2 = R / (R^2 + Z^2)^(3/2)
Turbidez opcional (Beer-Lambert): o contraste da parede cai com exp(-c * d), d = distancia
camera-parede. O veu tem o brilho medio da parede; o halo do retroespalhamento e a
refracao da janela plana da caixa estanque NAO sao modelados.

TUDO AQUI E SINTETICO. Textura, manchas e contraste sao escolhas deste arquivo, nao
medidas de cano real. A camera ve a rachadura e a mancha, nao a vazao: vazamento em rede
pressurizada costuma exigir tambem sensor acustico ou de pressao.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np
from scipy import fft, ndimage

from bancada.core.quantity import Quantity
from bancada.core.units import check_dimension
from bancada.learn.camera import Intrinsics

# Expoente da curva de tons do quadro de 8 bits (potencia simples, proxima do sRGB).
GAMMA = 2.2
# Escolhas de aparencia da cena sintetica (nao sao dados de cano).
WALL_ALBEDO = 0.55
CRACK_REFLECTANCE = 0.08  # fundo da rachadura em relacao a parede
STAIN_REFLECTANCE = 0.55  # parede molhada em relacao a seca
NOISE_LINEAR = 0.004  # desvio padrao do ruido, fracao do fundo de escala linear
FULL_EXPOSURE_Z_OVER_R = 1.0  # distancia (em raios) em que a parede media chega a 0,6
FAR_LIMIT = 4.0  # m: alem disto a parede e tratada como escura (centro da imagem)
_TONE_CURVE = np.round(255 * np.linspace(0, 1, 65536) ** (1 / GAMMA)).astype(np.uint8)
TEXTURE_STEP = 1e-3  # m
TEXTURE_LENGTH = 1.6  # m, repete ao longo do cano


class PipeSceneError(ValueError):
    pass


@dataclass(frozen=True)
class Crack:
    kind: str  # longitudinal, circunferencial, ramificada
    width: float  # m
    branches: tuple[np.ndarray, ...]  # cada uma (K, 2): (s, arco) em metros, sem dar a volta

    @property
    def points(self) -> np.ndarray:
        return np.concatenate(self.branches)


@dataclass(frozen=True)
class Leak:
    """Mancha umida que escorre de um ponto da parede para o fundo do cano (6 h)."""

    s: float  # m
    arc: float  # m, ponto de origem
    width: float  # m, ao longo de s
    length: float  # m, ao longo do arco, descendo
    hole: float  # m, diametro do furo


@dataclass(frozen=True)
class PipeScene:
    radius: float
    seed: int
    cracks: tuple[Crack, ...] = ()
    leaks: tuple[Leak, ...] = ()
    joints: tuple[float, ...] = ()  # posicoes s das juntas (m)
    incrustations: int = 60
    attenuation: Quantity | None = None  # c da lei de Beer-Lambert, em 1/m

    def with_cracks(self, *cracks: Crack) -> PipeScene:
        return replace(self, cracks=tuple(cracks))


@dataclass
class Frame:
    image: np.ndarray  # (H, W, 3) uint8
    crack_mask: np.ndarray  # (H, W) bool: algum pedaco de rachadura cobre o pixel
    leak_mask: np.ndarray  # (H, W) bool
    camera_s: float
    meta: dict = field(default_factory=dict)


@lru_cache(maxsize=4)
def wall_coordinates(intr: Intrinsics, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """(Z, arco) da parede no centro de cada pixel."""
    dx = (np.arange(intr.width) + 0.5 - intr.cx) / intr.fx
    dy = (np.arange(intr.height) + 0.5 - intr.cy) / intr.fy
    gx, gy = np.meshgrid(dx, dy)
    z = radius / np.maximum(np.hypot(gx, gy), 1e-9)
    arc = radius * np.mod(np.arctan2(gx, -gy), 2 * math.pi)
    return z.astype(np.float32), arc.astype(np.float32)


def wall_points(z, arc, radius: float) -> np.ndarray:
    """Ponto da parede no referencial da camera (OpenCV: x direita, y baixo, z frente)."""
    theta = np.asarray(arc) / radius
    z = np.broadcast_to(np.asarray(z, dtype=float), theta.shape)
    return np.stack([radius * np.sin(theta), -radius * np.cos(theta), z], axis=-1)


def pixel_size(z, radius: float, intr: Intrinsics) -> tuple[np.ndarray, np.ndarray]:
    """Lado do pixel na parede: (axial, circunferencial), em metros.

    A parede em Z aparece a r = f * R / Z pixels do centro. Derivando:
        |dZ/dr| = Z^2 / (f * R)   (parede vista de raspao)
        circunferencial: R dtheta por pixel = R / r = Z / f
    f e a media geometrica de fx e fy; a conta exata por direcao esta em limits.py.
    """
    f = math.sqrt(intr.fx * intr.fy)
    z = np.asarray(z, dtype=float)
    return z**2 / (f * radius), z / f


def _wrap_gaussian(noise: np.ndarray, sigma: tuple[float, float]) -> np.ndarray:
    """O mesmo que ndimage.gaussian_filter(noise, sigma, mode="wrap"), por Fourier.

    Teorema da convolucao: com bordas que se fecham, filtrar e multiplicar os espectros.
    O nucleo e o do scipy (amostrado, cortado em 4 sigmas e normalizado), entao a
    diferenca e so arredondamento; com sigma de 45 pixels sai bem mais rapido.
    """
    spectrum = fft.rfft2(noise)
    for axis, s in enumerate(sigma):
        n = noise.shape[axis]
        reach = int(4 * s + 0.5)
        x = np.arange(-reach, reach + 1)
        kernel = np.exp(-0.5 * (x / s) ** 2)
        ring = np.bincount(x % n, kernel / kernel.sum(), n)
        gain = (fft.rfft if axis == 1 else fft.fft)(ring).real.astype(np.float32)
        spectrum *= gain if axis == 1 else gain[:, None]
    return fft.irfft2(spectrum, s=noise.shape)


@lru_cache(maxsize=4)
def _visible(intr: Intrinsics, radius: float, z_range) -> tuple[np.ndarray, ...]:
    """(pixels desenhados, Z, arco, pixel axial, pixel na volta): so depende da camera."""
    z, arc = wall_coordinates(intr, radius)
    low, high = (0.0, np.inf) if z_range is None else (z_range[0] - 0.01, z_range[1] + 0.02)
    drawn = np.flatnonzero((z >= low) & (z <= high))
    z, arc = np.minimum(z.ravel()[drawn], FAR_LIMIT), arc.ravel()[drawn]
    p_ax, p_circ = pixel_size(z, radius, intr)
    return drawn, z, arc, p_ax.astype(np.float32), p_circ.astype(np.float32)


@lru_cache(maxsize=2)
def _texture(radius: float, seed: int, incrustations: int) -> tuple[np.ndarray, np.ndarray]:
    """(refletancia relativa, ferrugem 0..1) numa grade (arco, s) que fecha nas bordas."""
    rng = np.random.default_rng([seed, 1])
    rows = round(2 * math.pi * radius / TEXTURE_STEP)
    cols = round(TEXTURE_LENGTH / TEXTURE_STEP)

    def smooth(sigma) -> np.ndarray:
        n = _wrap_gaussian(rng.standard_normal((rows, cols), dtype=np.float32), sigma)
        return n / n.std()

    tone = 1 + 0.035 * smooth((0.8, 0.8)) + 0.04 * smooth((5, 5)) + 0.05 * smooth((30, 45))
    rust = np.clip(0.45 * smooth((26, 14)) - 0.35, 0, 1)
    tone *= 1 - 0.18 * rust
    # Incrustacoes: calombos com um lado claro e um lado escuro.
    yy, xx = np.mgrid[-14:15, -14:15].astype(np.float32)
    for _ in range(incrustations):
        r, c = int(rng.integers(rows)), int(rng.integers(cols))
        size, stretch = rng.uniform(1.8, 5.0), rng.uniform(0.7, 1.4)
        bump = np.exp(-((yy / size) ** 2 + (xx / (size * stretch)) ** 2))
        shade = bump * (0.18 * xx / size - 0.25 * rng.uniform(0.3, 1.0))
        ri, ci = np.ix_((r + np.arange(-14, 15)) % rows, (c + np.arange(-14, 15)) % cols)
        tone[ri, ci] *= 1 + shade
        rust[ri, ci] = np.maximum(rust[ri, ci], 0.7 * bump)
    return tone.astype(np.float32), rust.astype(np.float32)


def _wrap(delta: np.ndarray, period: float) -> np.ndarray:
    return delta - period * np.round(delta / period)


def _crack_coverage(crack: Crack, s, arc, p_ax, p_circ, period: float) -> np.ndarray:
    """Fracao de cada pixel coberta pela rachadura (0..1).

    Sobreposicao entre a faixa de largura w e a pegada do pixel na direcao normal a
    linha, p = |n_s| * p_axial + |n_a| * p_circ: assim uma rachadura mais fina que o
    pixel escurece o pixel na proporcao da area, sem superamostrar.
    """
    out = np.zeros(s.shape, dtype=np.float32)
    w = crack.width
    for line in crack.branches:
        for a, b in itertools.pairwise(line):
            d = b - a
            length = float(np.hypot(*d))
            t_s, t_a = d / length
            rs, ra = s - a[0], _wrap(arc - a[1], period)
            along = rs * t_s + ra * t_a
            normal = np.abs(-rs * t_a + ra * t_s)
            p = abs(t_a) * p_ax + abs(t_s) * p_circ
            overlap = np.minimum(normal + p / 2, w / 2) - np.maximum(normal - p / 2, -w / 2)
            cover = np.clip(overlap, 0, None) / p
            end = abs(t_s) * p_ax + abs(t_a) * p_circ
            cover = np.where((along >= -end / 2) & (along <= length + end / 2), cover, 0)
            out = np.maximum(out, cover)
    return np.minimum(out, 1)


def _leak_field(leak: Leak, s, arc, radius: float, seed: int) -> np.ndarray:
    """Mancha 0..1: nasce na origem, alarga um pouco e desce ate `length`."""
    period = 2 * math.pi * radius
    down = 1.0 if _wrap(np.asarray(leak.arc - period / 2), period) < 0 else -1.0
    run = down * _wrap(arc - leak.arc, period)
    rng = np.random.default_rng([seed, 7])
    phase = rng.uniform(0, 2 * math.pi, 3)
    x = run / leak.length
    waves = np.sin(9 * x + phase[0]) + 0.6 * np.sin(21 * x + phase[1])
    center = leak.s + 0.10 * leak.width * waves
    half = leak.width / 2 * (0.45 + 0.55 * np.clip(x * 3, 0, 1)) * (1 + 0.1 * np.sin(14 * x))
    soft = 2.5e-3
    side = np.clip((half - np.abs(s - center)) / soft + 0.5, 0, 1)
    top = np.clip(run / soft + 1.5, 0, 1)
    tail = np.clip((leak.length - run) / (0.15 * leak.length), 0, 1)
    return (side * top * tail).astype(np.float32)


def render(
    scene: PipeScene, intr: Intrinsics, camera_s: float, noise_seed: int = 0, z_range=None
) -> Frame:
    """Quadro visto de `camera_s`. Com `z_range` so desenha a parede dessa faixa (com
    folga), o resto sai preto: serve para avaliar mais rapido."""
    radius, period = scene.radius, 2 * math.pi * scene.radius
    drawn, z, arc, p_ax, p_circ = _visible(intr, radius, z_range)
    s = z + np.float32(camera_s)
    tone, rust_map = _texture(radius, scene.seed, scene.incrustations)
    coords = np.stack(
        [arc / TEXTURE_STEP * (tone.shape[0] / (period / TEXTURE_STEP)), s / TEXTURE_STEP]
    )
    refl = ndimage.map_coordinates(tone, coords, order=1, mode="grid-wrap")
    rust = ndimage.map_coordinates(rust_map, coords, order=1, mode="grid-wrap")
    # Sedimento claro no fundo do cano (6 h).
    refl *= 1 + 0.10 * np.exp(-(((arc - period / 2) / 0.035) ** 2))
    for joint in scene.joints:
        gap = np.clip((3e-3 - np.abs(s - joint)) / p_ax + 0.5, 0, 1)
        rim = np.exp(-(((np.abs(s - joint) - 9e-3) / 4e-3) ** 2))
        refl *= (1 - 0.75 * gap) * (1 + 0.12 * rim)
    leak_mask = np.zeros(z.shape, dtype=bool)
    wet = np.zeros(z.shape, dtype=np.float32)
    for leak in scene.leaks:
        stain = _leak_field(leak, s, arc, radius, scene.seed)
        dist = np.hypot(s - leak.s, _wrap(arc - leak.arc, period))
        hole = np.clip((leak.hole / 2 - dist) / p_circ + 0.5, 0, 1)
        refl *= (1 - (1 - STAIN_REFLECTANCE) * stain) * (1 - 0.9 * hole)
        leak_mask |= stain > 0.5
        wet = np.maximum(wet, stain)
    crack_mask = np.zeros(z.shape, dtype=bool)
    for crack in scene.cracks:
        pts, pad = crack.points, crack.width + 6e-3
        center = (pts[:, 1].min() + pts[:, 1].max()) / 2
        half = np.ptp(pts[:, 1]) / 2 + pad
        near = (s > pts[:, 0].min() - pad) & (s < pts[:, 0].max() + pad)
        near &= np.abs(_wrap(arc - center, period)) < half
        cover = _crack_coverage(crack, s[near], arc[near], p_ax[near], p_circ[near], period)
        refl[near] *= 1 - (1 - CRACK_REFLECTANCE) * cover
        crack_mask[near] |= cover > 0
    # Iluminacao relativa, com ganho fixo escolhido pela distancia de referencia.
    ref = (1 + FULL_EXPOSURE_Z_OVER_R**2) ** 1.5
    light = 0.6 / WALL_ALBEDO * ref / (1 + (z / radius) ** 2) ** 1.5
    if scene.attenuation is not None:
        check_dimension(scene.attenuation.unit, "1/m")
        t = np.exp(-scene.attenuation.si * np.hypot(z, radius))
        refl = refl * t + (1 - t)
        rust, wet = rust * t, wet * t
    linear = WALL_ALBEDO * light * refl
    dry = np.array([1.0, 0.95, 0.86], dtype=np.float32)
    brown = np.array([1.10, 0.80, 0.52], dtype=np.float32)
    tint = dry + (rust * np.float32(0.8))[:, None] * (brown - dry)
    tint *= 1 - wet[:, None] * np.array([0.10, 0.03, 0.0], dtype=np.float32)
    rng = np.random.default_rng([scene.seed, 2, noise_seed])
    rgb = linear.astype(np.float32)[:, None] * tint
    rgb += np.float32(NOISE_LINEAR) * rng.standard_normal(rgb.shape, dtype=np.float32)
    # A curva de tons por tabela: 65536 degraus, bem mais finos que os 256 do quadro.
    image = np.zeros((intr.height * intr.width, 3), dtype=np.uint8)
    image[drawn] = _TONE_CURVE[(np.clip(rgb, 0, 1) * 65535 + 0.5).astype(np.uint16)]
    masks = np.zeros((2, intr.height * intr.width), dtype=bool)
    masks[0][drawn], masks[1][drawn] = crack_mask, leak_mask
    shape = (intr.height, intr.width)
    return Frame(
        image.reshape(*shape, 3),
        masks[0].reshape(shape),
        masks[1].reshape(shape),
        camera_s,
        {"seed": scene.seed},
    )


def random_crack(rng, kind: str, width: float, s_range, radius: float) -> Crack:
    """Rachadura em zigue-zague cujo comprimento cabe em `s_range`."""
    s0, s1 = s_range
    period = 2 * math.pi * radius
    length = rng.uniform(0.07, 0.13)
    along_s = kind != "circunferencial"
    if along_s and length > s1 - s0:
        raise PipeSceneError("faixa de inspeção curta demais para a rachadura")

    def walk(start, heading, size) -> np.ndarray:
        n = max(int(size / 6e-3), 3)
        turn = heading + np.clip(np.cumsum(rng.normal(0, 0.16, n)), -0.45, 0.45)
        step = size / n
        moves = step * np.stack([np.cos(turn), np.sin(turn)], axis=1)
        return np.vstack([start, start + np.cumsum(moves, axis=0)])

    if along_s:
        start = np.array([rng.uniform(s0, s1 - length), rng.uniform(0, period)])
        main = walk(start, 0.0, length)
    else:
        start = np.array([rng.uniform(s0 + 0.03, s1 - 0.03), rng.uniform(0, period)])
        main = walk(start, math.pi / 2, length)
    branches = [main]
    if kind == "ramificada":
        for sign, frac in ((1, 0.35), (-1, 0.6)):
            root = main[int(frac * (len(main) - 1))]
            branches.append(walk(root, sign * 0.8, 0.4 * length))
    elif kind not in ("longitudinal", "circunferencial"):
        raise PipeSceneError(f"tipo de rachadura desconhecido: '{kind}'")
    return Crack(kind, width, tuple(branches))


def random_leak(rng, s_range, radius: float) -> Leak:
    """Origem na metade de cima do cano, para a mancha ter por onde escorrer."""
    arc = radius * (rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 1.5))
    return Leak(
        s=rng.uniform(s_range[0] + 0.04, s_range[1] - 0.04),
        arc=float(np.mod(arc, 2 * math.pi * radius)),
        width=rng.uniform(0.022, 0.04),
        length=rng.uniform(0.12, 0.2),
        hole=rng.uniform(2e-3, 5e-3),
    )
