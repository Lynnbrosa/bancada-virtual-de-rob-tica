"""Detector classico de rachadura e mancha de vazamento na parede de um cano.

Passos, todos explicaveis e sem rede neural:
1. Desembrulha o quadro para a parede (linhas = arco, colunas = s), em passo fixo.
2. Divide pelo brilho local: sobra o escurecimento D = 1 - brilho / fundo.
3. Realce de linha escura por autovalores da Hessiana em varias escalas (A. Frangi et
   al., "Multiscale vessel enhancement filtering", MICCAI 1998): numa linha, um autovalor
   e grande e o outro perto de zero. Aqui a resposta e o autovalor grande vezes o termo
   exp(-Rb^2 / (2 * 0.5^2)) do artigo, dividida pelo ruido tipico da coluna.
4. Histerese (limiar alto semeia, limiar baixo estende) e componentes conexos.
5. Linha ou degrau: numa rachadura o centro e mais escuro que os dois lados; na borda de
   uma mancha ele e igual ao lado molhado, e o componente e descartado.
6. Mancha de vazamento: regiao mais escura que a mediana da volta, com degrau nitido no
   contorno e mais comprida na volta que ao longo do cano (a agua escorre para baixo).
   Ferrugem e sujeira que clareiam aos poucos nao tem esse degrau. Mancha seca, deposito
   ou pintura de borda nitida tem, e daria alarme falso. Vale para cano drenado: em cano
   cheio a agua nao escorre pela parede e a mancha nao existe.
7. Medidas em mm: comprimento ponta a ponta, largura, posicao s e hora no relogio.

Largura: e a "largura equivalente", a integral do escurecimento na direcao normal
dividida por CRACK_CONTRAST. Numa rachadura mais fina que o pixel, largura e contraste
nao se separam, entao o numero so vale se o fundo da rachadura for escuro como se supos.

Anel escuro em quase toda a volta e tratado como junta e sai em `rings`, fora das
deteccoes: uma rachadura circunferencial completa cai nesse mesmo caso.

O detector ve rachadura e mancha, nao vazao. Vazamento em rede pressurizada costuma
exigir tambem sensor acustico ou de pressao. So foi medido em imagem sintetica.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from bancada.learn.camera import Intrinsics
from bancada.vision.pipe_scene import CRACK_REFLECTANCE, GAMMA, wall_points

RACHADURA = "rachadura"
MANCHA = "mancha_de_vazamento"
# Escurecimento suposto do fundo da rachadura. Na cena sintetica e conhecido; em cano
# real tem que ser calibrado com uma rachadura de largura medida.
CRACK_CONTRAST = 1.0 - CRACK_REFLECTANCE


@dataclass(frozen=True)
class DetectorParams:
    """Limiares. Os marcados com (*) saem de evaluate.tune() na semente de ajuste e sao
    medidos em outra semente."""

    step: float = 0.5e-3  # m por pixel da parede desembrulhada
    scales: tuple[float, ...] = (1.2, 2.0, 3.5)  # pixels desembrulhados
    high: float = 7.0  # (*) resposta que semeia, em multiplos do ruido da coluna
    low: float = 5.0  # (*) resposta que estende
    min_length: float = 25e-3  # (*) m
    line_contrast: float = 0.3  # (*) 1 = linha escura entre dois lados iguais, 0 = degrau
    edge_margin: float = 0.0  # (*) m em volta do contorno da mancha sem rachadura
    stain_depth: float = 0.25  # (*) escurecimento minimo contra a mediana da volta
    stain_area: float = 1.5e-3  # (*) m^2
    stain_edge: float = 0.16  # (*) degrau minimo de brilho no contorno


# Candidatos menores que isto nem sao medidos (abaixo de qualquer limiar de tune()).
MIN_CANDIDATE_LENGTH = 12e-3  # m
MIN_CANDIDATE_AREA = 3e-4  # m^2
LINK_GAP = 2e-3  # m: falha na linha que ainda conta como a mesma rachadura


@dataclass(frozen=True)
class Detection:
    kind: str
    s: float  # m, centro
    clock: float  # hora no relogio do cano, 0 a 12
    length: float  # m, ponta a ponta
    width: float  # m
    points: np.ndarray  # (N, 2): (s, arco) da linha central, ou do contorno da mancha
    peak: float  # rachadura: maior resposta (multiplos do ruido); mancha: escurecimento
    edge: float = 0.0  # so mancha: degrau de brilho no contorno

    def as_dict(self) -> dict:
        return {
            "classe": self.kind,
            "s_mm": round(self.s * 1e3, 1),
            "hora": round(self.clock, 2),
            "comprimento_mm": round(self.length * 1e3, 1),
            "largura_mm": round(self.width * 1e3, 2),
        }


@dataclass
class Result:
    detections: list[Detection]
    rings: list[float]  # s (m) dos aneis tratados como junta
    wall: np.ndarray  # brilho linear desembrulhado (arco, s)


_LINEAR = (np.arange(256, dtype=np.float32) / 255) ** GAMMA


def luminance(image: np.ndarray) -> np.ndarray:
    """Quadro de 8 bits -> brilho linear (desfaz a curva de tons), media dos canais."""
    return (_LINEAR[image[..., 0]] + _LINEAR[image[..., 1]] + _LINEAR[image[..., 2]]) / 3


@lru_cache(maxsize=2)
def _sample_points(intr: Intrinsics, radius: float, z_range, step: float):
    """Onde ler a imagem para cada celula da parede (2 x 2 amostras por celula)."""
    rows = round(2 * math.pi * radius / step)
    cols = round((z_range[1] - z_range[0]) / step)
    arc = (np.arange(2 * rows) + 0.5) * (2 * math.pi * radius / (2 * rows))
    z = z_range[0] + (np.arange(2 * cols) + 0.5) * step / 2
    arc, z = np.meshgrid(arc, z, indexing="ij")
    uv = intr.project(wall_points(z, arc, radius).reshape(-1, 3)) - 0.5
    left, right = int(uv[:, 0].min()), int(uv[:, 0].max()) + 2
    top, bottom = max(int(uv[:, 1].min()), 0), int(uv[:, 1].max()) + 2
    points = np.stack([uv[:, 1] - top, uv[:, 0] - left]).astype(np.float32)
    return rows, cols, (slice(top, bottom), slice(left, right)), points


def unwrap(image, intr: Intrinsics, radius: float, z_range, step: float) -> np.ndarray:
    """Brilho linear da parede (arco, s) por interpolacao bilinear na regiao de interesse."""
    rows, cols, region, points = _sample_points(intr, radius, tuple(z_range), step)
    out = ndimage.map_coordinates(luminance(image[region]), points, order=1, mode="nearest")
    return out.reshape(rows, 2, cols, 2).mean(axis=(1, 3))


def nearest_full_ring(intr: Intrinsics, radius: float) -> float:
    """Menor Z em que a volta inteira cabe na imagem: a borda mais perto do centro manda."""
    return radius * max(2 * intr.fx / intr.width, 2 * intr.fy / intr.height)


def _smooth(a, sigma, order=0):
    return ndimage.gaussian_filter(a, sigma, order=order, mode=("wrap", "nearest"))


def _read(image: np.ndarray, rows, cols) -> np.ndarray:
    """Interpolacao bilinear; a volta fecha e, ao longo de s, a borda se repete."""
    n, m = image.shape
    cols = np.clip(cols, 0, m - 1)
    r0, c0 = np.floor(rows).astype(int), np.floor(cols).astype(int)
    fr, fc = rows - r0, cols - c0
    r0, r1, c1 = r0 % n, (r0 + 1) % n, np.minimum(c0 + 1, m - 1)
    upper = image[r0, c0] * (1 - fc) + image[r0, c1] * fc
    lower = image[r1, c0] * (1 - fc) + image[r1, c1] * fc
    return upper * (1 - fr) + lower * fr


def _ridges(dark: np.ndarray, scales) -> tuple[np.ndarray, np.ndarray]:
    """(resposta, angulo da normal). Linha escura = crista positiva em `dark`."""
    best = np.zeros(dark.shape, dtype=np.float32)
    angle = np.zeros(dark.shape, dtype=np.float32)
    for sigma in scales:
        # Derivadas na escala sigma, normalizadas por sigma^2 (Lindeberg, 1998).
        haa = sigma**2 * _smooth(dark, sigma, (2, 0))
        hss = sigma**2 * _smooth(dark, sigma, (0, 2))
        has = sigma**2 * _smooth(dark, sigma, (1, 1))
        mean, diff = (haa + hss) / 2, (haa - hss) / 2
        root = np.hypot(diff, has)
        strong = mean - root  # o mais negativo
        weak = mean + root
        ratio = weak / np.minimum(strong, -1e-9)
        resp = np.where(strong < 0, -strong * np.exp(-(ratio**2) / 0.5), 0)
        # Angulo do autovetor de `strong`, medido do eixo s para o eixo do arco.
        theta = 0.5 * np.arctan2(-2 * has, 2 * diff)
        better = resp > best
        best[better] = resp[better]
        angle[better] = theta[better]
    return best, angle


def _label(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Componentes 8-conexos, com a primeira e a ultima linha ligadas (o cano fecha)."""
    labels, n = ndimage.label(mask, np.ones((3, 3)))
    parent = np.arange(n + 1)
    for c in np.flatnonzero(mask[0]):
        for k in (c - 1, c, c + 1):
            if 0 <= k < mask.shape[1] and mask[-1, k]:
                a, b = parent[labels[0, c]], parent[labels[-1, k]]
                parent[parent == max(a, b)] = min(a, b)
    return parent[labels], n


def _unseam(rows: np.ndarray, total: int) -> np.ndarray:
    """Linhas continuas mesmo quando o componente passa pela emenda."""
    rows = rows.astype(float)
    if np.ptp(rows) > 0.9 * total:
        rows = np.where(rows > total / 2, rows - total, rows)
    return rows


def _extent(rows, cols) -> tuple[float, float]:
    pts = np.stack([rows, cols], axis=1)
    pts = pts - pts.mean(axis=0)
    _, axes = np.linalg.eigh(pts.T @ pts)
    across, along = np.ptp(pts @ axes, axis=0) + 1
    return along, across


@dataclass
class Prepared:
    """A parede e os filtros; nada aqui depende dos limiares ajustados."""

    wall: np.ndarray
    dark: np.ndarray
    response: np.ndarray
    angle: np.ndarray
    ring_cols: np.ndarray
    s0: float
    radius: float
    step: float


def prepare(
    image, intr: Intrinsics, radius: float, camera_s: float, z_range, params: DetectorParams
) -> Prepared:
    if z_range[0] < nearest_full_ring(intr, radius):
        raise ValueError("a faixa de inspeção começa antes de a volta inteira caber na imagem")
    step = params.step
    wall = unwrap(image, intr, radius, z_range, step)
    background = _smooth(wall, 12e-3 / step)
    dark = 1 - wall / np.maximum(background, 1e-6)
    response, angle = _ridges(dark, params.scales)
    # Ruido por coluna: mediana da resposta, suavizada para uma junta nao mexer nela.
    noise = np.median(response, axis=0)
    noise = ndimage.median_filter(noise, 81, mode="nearest")
    column = np.median(ndimage.gaussian_filter1d(wall, 1.0, axis=1), axis=0)
    trend = ndimage.median_filter(column, 81, mode="nearest")
    # Mediana da volta escura: mais de metade da volta esta escura naquele s.
    ring = ndimage.binary_dilation(column < 0.85 * trend, iterations=round(8e-3 / step))
    return Prepared(
        wall,
        dark,
        response / np.maximum(noise, 1e-9),
        angle,
        ring,
        camera_s + z_range[0],
        radius,
        step,
    )


def _clock(prep: Prepared, arc: float) -> float:
    return float(np.mod(arc / prep.radius / (2 * math.pi) * 12, 12))


def crack_candidates(prep: Prepared, low: float, line_contrast: float) -> list[Detection]:
    """Linhas escuras com resposta acima de `low`, medidas mas ainda nao aceitas.

    O teste de linha ou degrau e feito ponto a ponto antes de ligar os pontos: assim uma
    rachadura que cruza a borda de uma mancha nao se perde junto com a borda.
    """
    step = prep.step
    weak = prep.response > low
    weak[:, prep.ring_cols] = False
    rows, cols = np.nonzero(weak)
    # Linha central: resposta maior que a dos dois vizinhos na direcao normal.
    theta = prep.angle[rows, cols]
    na, ns, here = np.sin(theta), np.cos(theta), prep.response[rows, cols]
    keep = here >= _read(prep.response, rows + na, cols + ns)
    keep &= here >= _read(prep.response, rows - na, cols - ns)
    rows, cols, na, ns, here = (a[keep] for a in (rows, cols, na, ns, here))
    # Perfil do escurecimento na normal, ate 6 mm de cada lado; as pontas dao o zero.
    reach = 6e-3 / step
    t = np.arange(-reach, reach + 0.25, 0.5)
    prof = _read(prep.dark, rows[:, None] + t * na[:, None], cols[:, None] + t * ns[:, None])
    inner = np.abs(t) <= 0.6 * reach
    left = np.median(prof[:, ~inner & (t < 0)], axis=1)
    right = np.median(prof[:, ~inner & (t > 0)], axis=1)
    # Linha ou degrau? Numa rachadura o centro e mais escuro que OS DOIS lados (razao 1);
    # na borda de uma mancha ele e igual ao lado molhado (razao 0).
    top = prof[:, np.abs(t) <= 0.3 * reach].max(axis=1)
    above_dark_side = top - np.maximum(left, right)
    above_light_side = np.maximum(top - np.minimum(left, right), 1e-6)
    line = above_dark_side >= line_contrast * above_light_side
    rows, cols, here, prof, left, right = (a[line] for a in (rows, cols, here, prof, left, right))
    area = (prof - (left + right)[:, None] / 2)[:, inner].sum(axis=1) * 0.5 * step
    # Liga pontos separados por ate LINK_GAP.
    mask = np.zeros(weak.shape, dtype=bool)
    mask[rows, cols] = True
    mask = ndimage.binary_dilation(mask, np.ones((3, 3)), iterations=round(LINK_GAP / step / 2))
    labels, n = _label(mask)
    member = labels[rows, cols]
    order = np.argsort(member, kind="stable")
    ends = np.cumsum(np.bincount(member, minlength=n + 1))
    found = []
    for k in range(1, n + 1):
        group = order[ends[k - 1] : ends[k]]
        if len(group) * step < MIN_CANDIDATE_LENGTH / 2:
            continue
        flat = _unseam(rows[group], weak.shape[0])
        length = float(_extent(flat, cols[group])[0] * step)
        if length < MIN_CANDIDATE_LENGTH:
            continue
        points = np.stack([prep.s0 + (cols[group] + 0.5) * step, (flat + 0.5) * step], axis=1)
        found.append(
            Detection(
                RACHADURA,
                float(points[:, 0].mean()),
                _clock(prep, float(np.median(points[:, 1]))),
                length,
                max(float(np.median(area[group])) / CRACK_CONTRAST, 0.0),
                points,
                float(here[group].max()),
            )
        )
    return found


def stain_candidates(prep: Prepared, depth: float) -> list[Detection]:
    """Regioes mais escuras que a mediana da volta (a luz do robo e igual na volta toda)."""
    step = prep.step
    level = prep.wall / np.median(prep.wall, axis=0)
    mask = _smooth(level, 2.5e-3 / step) < 1 - depth
    mask[:, prep.ring_cols] = False
    mask = ndimage.binary_opening(mask, iterations=round(3e-3 / step))
    labels, n = _label(mask)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    pad = round(8e-3 / step)
    found = []
    for k in range(1, n + 1):
        if sizes[k] * step**2 < MIN_CANDIDATE_AREA:
            continue
        rows, cols = np.nonzero(labels == k)
        flat = _unseam(rows, mask.shape[0])
        run = float(np.ptp(flat) + 1)
        across = sizes[k] / run
        if run < 1.5 * across:  # a agua escorre pela volta, nao ao longo do cano
            continue
        # Recorte com folga, ja sem a emenda da volta.
        around = np.arange(int(flat.min()) - pad, int(flat.max()) + pad + 1)
        along = np.arange(max(cols.min() - pad, 0), min(cols.max() + pad + 1, mask.shape[1]))
        window = np.ix_(around % mask.shape[0], along)
        region, tone = labels[window] == k, level[window]
        # Degrau no contorno: faixa de 3 mm logo dentro contra a de 3 a 6 mm fora. Agua
        # parada na parede tem frente nitida; ferrugem e sujeira clareiam aos poucos.
        r = round(3e-3 / step)
        inside = region & ~ndimage.binary_erosion(region, iterations=r)
        grown = ndimage.binary_dilation(region, iterations=r)
        outside = ndimage.binary_dilation(grown, iterations=r) & ~grown
        edge = 1 - float(np.median(tone[inside]) / np.median(tone[outside]))
        er, ec = np.nonzero(region & ~ndimage.binary_erosion(region))
        points = np.stack([prep.s0 + (along[ec] + 0.5) * step, (around[er] + 0.5) * step], axis=1)
        found.append(
            Detection(
                MANCHA,
                float(prep.s0 + (cols.mean() + 0.5) * step),
                _clock(prep, float(flat.mean() + 0.5) * step),
                run * step,
                across * step,
                points,
                1 - float(np.median(tone[region])),
                edge,
            )
        )
    return found


def wall_distance(points: np.ndarray, target: np.ndarray, period: float) -> np.ndarray:
    """Distancia na parede (que fecha na volta) de cada ponto ao alvo mais proximo."""
    box = [0, period]  # 0: a direcao s nao fecha
    wrapped = [
        np.column_stack([a[:, 0], np.mod(a[:, 1], period) % period]) for a in (points, target)
    ]
    return cKDTree(wrapped[1], boxsize=box).query(wrapped[0])[0]


def _on_outline(crack: Detection, stains: list[Detection], margin: float, period: float) -> bool:
    """Mais da metade da linha corre a menos de `margin` do contorno de uma mancha?"""
    if margin <= 0 or not stains:
        return False
    outline = np.concatenate([s.points for s in stains])
    return bool((wall_distance(crack.points, outline, period) < margin).mean() > 0.5)


def select(
    cracks: list[Detection], stains: list[Detection], radius: float, params: DetectorParams
) -> list[Detection]:
    """Aplica os limiares ajustados aos candidatos ja medidos."""
    stains = [
        d for d in stains if d.length * d.width >= params.stain_area and d.edge >= params.stain_edge
    ]
    cracks = [
        d
        for d in cracks
        if d.peak >= params.high
        and d.length >= params.min_length
        and not _on_outline(d, stains, params.edge_margin, 2 * math.pi * radius)
    ]
    return cracks + stains


def detect(
    image,
    intr: Intrinsics,
    radius: float,
    camera_s: float,
    z_range,
    params: DetectorParams | None = None,
) -> Result:
    params = params or DetectorParams()
    prep = prepare(image, intr, radius, camera_s, z_range, params)
    cracks = crack_candidates(prep, params.low, params.line_contrast)
    stains = stain_candidates(prep, params.stain_depth)
    ring_labels, m = ndimage.label(prep.ring_cols)
    rings = [
        float(prep.s0 + (np.flatnonzero(ring_labels == i).mean() + 0.5) * prep.step)
        for i in range(1, m + 1)
    ]
    return Result(select(cracks, stains, radius, params), rings, prep.wall)
