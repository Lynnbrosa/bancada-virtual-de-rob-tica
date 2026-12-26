"""O que a camera consegue ver, antes de comprar: pixel na parede e borrao de movimento.

So geometria (camera de furo no eixo do cano). Foco, distorcao da lente, compressao de
video, vibracao e obturador rolante NAO entram; em agua, a janela plana da caixa estanque
estreita o campo de visao e muda estes numeros.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bancada.learn.camera import Intrinsics
from bancada.vision.detect import nearest_full_ring
from bancada.vision.pipe_scene import wall_points

# Pixels na largura da rachadura para chama-la de "vista" pela geometria. 1 pixel e o
# limite do proprio sensor; 2 e a regra de amostragem (Nyquist) para separar duas bordas.
RESOLVED_PIXELS = 2.0


@dataclass(frozen=True)
class Limit:
    z: float  # m, distancia axial camera-parede
    pixel_axial: float  # m, pior direcao da volta
    pixel_around: float  # m, pior direcao da volta
    max_speed: float | None  # m/s, borrao de 1 pixel na melhor resolucao da volta

    @property
    def min_circumferential_crack(self) -> float:
        """Rachadura circunferencial: a largura fica ao longo do eixo."""
        return RESOLVED_PIXELS * self.pixel_axial

    @property
    def min_longitudinal_crack(self) -> float:
        return RESOLVED_PIXELS * self.pixel_around


def pixel_footprint(z: float, radius: float, intr: Intrinsics) -> tuple[np.ndarray, np.ndarray]:
    """Metros de parede por pixel (axial, na volta) em 360 direcoes, com fx e fy da peca.

    Derivada da projecao u = fx X/Z + cx, v = fy Y/Z + cy na parede X = R sen(t),
    Y = -R cos(t):
        |d(u,v)/dZ|    = R * hipot(fx sen t, fy cos t) / Z^2
        |d(u,v)/darco| = hipot(fx cos t, fy sen t) / Z
    """
    t = np.radians(np.arange(360))
    axial = z**2 / (radius * np.hypot(intr.fx * np.sin(t), intr.fy * np.cos(t)))
    around = z / np.hypot(intr.fx * np.cos(t), intr.fy * np.sin(t))
    return axial, around


def limit_at(z: float, radius: float, intr: Intrinsics, exposure: float | None = None) -> Limit:
    """Limites em Z. Borrao de 1 pixel: v = (metros de parede por pixel axial) / exposicao."""
    axial, around = pixel_footprint(z, radius, intr)
    speed = float(axial.min()) / exposure if exposure else None
    return Limit(z, float(axial.max()), float(around.max()), speed)


def table(radius: float, intr: Intrinsics, exposure: float | None = None) -> list[Limit]:
    """De onde a volta inteira aparece ate 5 raios. A velocidade que vale para o quadro
    inteiro e a da linha mais proxima, a primeira."""
    start = nearest_full_ring(intr, radius)
    return [limit_at(z, radius, intr, exposure) for z in np.linspace(start, 5 * radius, 6)]


def projected_shift(z: float, dz: float, radius: float, intr: Intrinsics) -> np.ndarray:
    """Pixels que um ponto da parede anda na imagem quando o robo avanca dz (exato)."""
    arc = np.radians(np.arange(360)) * radius
    a = intr.project(wall_points(z, arc, radius))
    b = intr.project(wall_points(z - dz, arc, radius))
    return np.linalg.norm(b - a, axis=1)
