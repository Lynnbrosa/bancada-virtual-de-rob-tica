"""Demonstracao: uma imagem PNG (quadro com deteccoes + parede desembrulhada) e um JSON.

Desenho em numpy e PNG pelo write_png do projeto: Pillow nao e dependencia declarada.
Cores: laranja = rachadura, azul = mancha de vazamento, em volta da deteccao.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from bancada.learn.camera import Intrinsics
from bancada.learn.synthetic import write_png
from bancada.vision.detect import MANCHA, RACHADURA, DetectorParams, detect
from bancada.vision.limits import RESOLVED_PIXELS, table
from bancada.vision.pipe_scene import (
    PipeScene,
    random_crack,
    random_leak,
    render,
    wall_points,
)

COLORS = {RACHADURA: (255, 106, 0), MANCHA: (0, 140, 255)}
DEMO_SEED = 11
NOTICE = (
    "Imagem sintética. A câmera vê a rachadura e a mancha, não a vazão: vazamento em rede "
    "pressurizada costuma exigir também sensor acústico ou de pressão."
)


def demo_scene(radius: float, z_range, seed: int = DEMO_SEED) -> PipeScene:
    """Uma rachadura de cada tipo, uma mancha e uma junta, sem sobreposicao: cada defeito
    fica num setor proprio da volta."""
    rng = np.random.default_rng([seed, 3])
    period = 2 * np.pi * radius
    cracks = []
    for kind, width, hour in (
        ("longitudinal", 1.5e-3, 10.8),
        ("circunferencial", 2.0e-3, 7.6),
        ("ramificada", 1.2e-3, 4.6),
    ):
        crack = random_crack(rng, kind, width, z_range, radius)
        shift = hour / 12 * period - crack.points[:, 1].mean()
        branches = tuple(line + np.array([0.0, shift]) for line in crack.branches)
        cracks.append(type(crack)(kind, width, branches))
    leak = random_leak(rng, z_range, radius)
    leak = type(leak)(leak.s, 1.4 / 12 * period, leak.width, 0.15, leak.hole)
    return PipeScene(radius, seed, tuple(cracks), (leak,), (z_range[1] + 0.16,))


def _paint(image: np.ndarray, mask: np.ndarray, color, thickness: int) -> None:
    """Contorno de `mask` engrossada: nao cobre o defeito, passa em volta dele."""
    outer = ndimage.binary_dilation(mask, iterations=6 + thickness)
    inner = ndimage.binary_dilation(mask, iterations=6)
    image[outer & ~inner] = color


def _marks(shape, rows, cols) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    r, c = np.round(rows).astype(int), np.round(cols).astype(int)
    ok = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
    mask[r[ok], c[ok]] = True
    return ndimage.binary_closing(mask, iterations=3)


def draw(image, result, intr: Intrinsics, radius: float, camera_s: float, z_range, step: float):
    """Quadro da camera a esquerda; a direita a parede (12 h no topo, s para a direita)."""
    frame = image.copy()
    # Tira a queda de luz ao longo de s so para a parede ficar legivel.
    wall = result.wall / np.median(result.wall, axis=0)
    wall = np.clip(0.62 * wall, 0, 1) ** (1 / 1.6)
    wall = np.repeat((255 * wall).astype(np.uint8)[..., None], 3, axis=2)
    for det in result.detections:
        s, arc = det.points[:, 0], det.points[:, 1]
        uv = intr.project(wall_points(s - camera_s, arc, radius)) - 0.5
        _paint(frame, _marks(frame.shape[:2], uv[:, 1], uv[:, 0]), COLORS[det.kind], 3)
        rows = np.mod(arc / step - 0.5, wall.shape[0])
        cols = (s - camera_s - z_range[0]) / step - 0.5
        _paint(wall, _marks(wall.shape[:2], rows, cols), COLORS[det.kind], 3)
    # Mesma altura nos dois lados, sem mudar a proporcao da parede (1 mm = 1 mm).
    scale = frame.shape[0] / wall.shape[0]
    rows = np.minimum((np.arange(frame.shape[0]) / scale).astype(int), wall.shape[0] - 1)
    cols = np.minimum(
        (np.arange(round(wall.shape[1] * scale)) / scale).astype(int), wall.shape[1] - 1
    )
    gap = np.full((frame.shape[0], 24, 3), 255, dtype=np.uint8)
    return np.concatenate([frame, gap, wall[rows][:, cols]], axis=1)


def limits_dict(radius: float, intr: Intrinsics, exposure: float | None) -> dict:
    return {
        "criterio_pixels_na_largura": RESOLVED_PIXELS,
        "exposicao_s": exposure,
        "linhas": [
            {
                "z_mm": round(row.z * 1e3, 1),
                "pixel_axial_mm": round(row.pixel_axial * 1e3, 3),
                "pixel_volta_mm": round(row.pixel_around * 1e3, 3),
                "rachadura_circunferencial_min_mm": round(row.min_circumferential_crack * 1e3, 2),
                "rachadura_longitudinal_min_mm": round(row.min_longitudinal_crack * 1e3, 2),
                "velocidade_max_mm_s": round(row.max_speed * 1e3, 1) if row.max_speed else None,
            }
            for row in table(radius, intr, exposure)
        ],
    }


def write_demo(
    folder: Path,
    intr: Intrinsics,
    camera_id: str,
    radius: float,
    z_range,
    exposure: float | None = None,
    evaluation: dict | None = None,
) -> tuple[Path, Path]:
    """Grava visao.png e visao.json dentro de `folder`, e nada fora dela."""
    folder.mkdir(parents=True, exist_ok=True)
    params = DetectorParams()
    scene = demo_scene(radius, z_range)
    frame = render(scene, intr, 0.0)
    result = detect(frame.image, intr, radius, 0.0, z_range, params)
    png, data = folder / "visao.png", folder / "visao.json"
    write_png(png, draw(frame.image, result, intr, radius, 0.0, z_range, params.step))
    period = 2 * np.pi * radius
    truth = [
        {
            "classe": RACHADURA,
            "tipo": c.kind,
            "largura_mm": c.width * 1e3,
            "s_mm": round(float(c.points[:, 0].mean()) * 1e3, 1),
            "hora": round(float(np.mod(c.points[:, 1].mean() / period * 12, 12)), 2),
        }
        for c in scene.cracks
    ] + [
        {
            "classe": MANCHA,
            "largura_mm": round(leak.width * 1e3, 1),
            "s_mm": round(leak.s * 1e3, 1),
            "hora_da_origem": round(leak.arc / period * 12, 2),
        }
        for leak in scene.leaks
    ]
    payload = {
        "aviso": NOTICE,
        "camera": camera_id,
        "intrinsecos": intr.as_dict(),
        "diametro_mm": 2 * radius * 1e3,
        "faixa_inspecionada_mm": [z * 1e3 for z in z_range],
        "deteccoes": [d.as_dict() for d in result.detections],
        "verdade": truth,
        "limites": limits_dict(radius, intr, exposure),
        "avaliacao": evaluation,
    }
    data.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return png, data
