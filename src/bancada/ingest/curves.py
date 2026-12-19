"""Digitalizacao de curvas desenhadas em vetor num PDF.

Um grafico vetorial guarda a curva como uma sequencia de pontos em coordenadas
da pagina. Para virar dado falta a escala, e ela esta impressa: os numeros das
marcas dos eixos. O metodo:

1. acha a moldura do grafico: um segmento horizontal e um vertical longos que se
   encontram num canto (os eixos);
2. le os numeros logo abaixo do eixo x e logo a esquerda do eixo y, e ajusta por
   minimos quadrados a reta posicao -> valor de cada eixo (linear ou logaritmico);
3. converte os pontos de cada tracado que esta dentro da moldura.

A posicao de cada numero e a da marca ou linha de grade mais proxima dele; sem
marca desenhada, e o centro do numero impresso, que pode ficar ate meia altura de
letra fora do lugar. Essa incerteza vem junto com o resultado, e por isso uma
curva digitalizada entra na peca como `estimado`, nunca como `datasheet`.

Nao cobre: grafico em imagem (escaneado ou exportado como figura), numeros de
eixo desenhados como contorno em vez de texto, e eixos a direita ou em cima.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from bancada.ingest import IngestError
from bancada.ingest.pdf import Page, VectorPath
from bancada.ingest.verify import numbers_in

# Convencoes do digitalizador, em pontos de pagina (1 pt = 1/72 pol).
MIN_AXIS_LENGTH = 60.0  # eixo mais curto que isso nao e de um grafico legivel
CORNER_TOLERANCE = 2.0  # folga para dois segmentos "se encontrarem"
STRAIGHT_TOLERANCE = 0.5  # desvio maximo para um segmento contar como horizontal/vertical
LABEL_BAND_X = 30.0  # faixa abaixo do eixo x onde ficam os numeros das marcas
LABEL_BAND_Y = 60.0  # faixa a esquerda do eixo y
MIN_CURVE_POINTS = 8  # menos que isso e marca, seta ou legenda, nao curva
SIMPLIFY_TOLERANCE = 0.15  # desvio maximo, em pontos, ao reduzir os pontos da curva
# Ajuste de eixo aceito quando o residuo maximo fica abaixo desta fracao da faixa.
MAX_FIT_RESIDUAL = 0.02


class CurveError(IngestError):
    pass


@dataclass(frozen=True)
class Frame:
    left: float
    top: float
    right: float
    bottom: float

    def contains(self, path: VectorPath, margin: float = CORNER_TOLERANCE) -> bool:
        x0, y0, x1, y1 = path.bbox
        return (
            x0 >= self.left - margin
            and x1 <= self.right + margin
            and y0 >= self.top - margin
            and y1 <= self.bottom + margin
        )


@dataclass(frozen=True)
class Axis:
    """valor = slope * posicao + intercept (linear) ou 10 ** disso (log)."""

    log: bool
    slope: float
    intercept: float
    labels: int
    # Maior residuo do ajuste, em unidades do eixo (em decadas, se log).
    residual: float
    # Quantos numeros foram presos a uma marca ou linha de grade desenhada.
    snapped: int
    # Incerteza de posicao convertida para unidades do eixo (decadas, se log):
    # meia espessura de linha se todos os numeros tem marca; senao meia altura
    # de letra, que e o quanto o centro do numero pode estar fora da marca.
    uncertainty: float

    def value(self, position: float) -> float:
        v = self.slope * position + self.intercept
        return 10.0**v if self.log else v


@dataclass(frozen=True)
class DigitizedCurve:
    points: tuple[tuple[float, float], ...]  # x estritamente crescente
    color: tuple[float, ...] | None
    raw_points: int


@dataclass(frozen=True)
class Plot:
    page: int
    frame: Frame
    x_axis: Axis
    y_axis: Axis
    curves: tuple[DigitizedCurve, ...]
    # Tracados dentro da moldura que nao viraram curva, com o motivo.
    skipped: tuple[str, ...]


def _segments(page: Page):
    horizontal, vertical = [], []
    for path in page.paths:
        if len(path.points) != 2:
            continue
        (x0, y0), (x1, y1) = path.points
        if abs(y0 - y1) <= STRAIGHT_TOLERANCE and abs(x1 - x0) >= MIN_AXIS_LENGTH:
            horizontal.append((min(x0, x1), max(x0, x1), (y0 + y1) / 2))
        elif abs(x0 - x1) <= STRAIGHT_TOLERANCE and abs(y1 - y0) >= MIN_AXIS_LENGTH:
            vertical.append((min(y0, y1), max(y0, y1), (x0 + x1) / 2))
    return horizontal, vertical


def find_frames(page: Page) -> list[Frame]:
    """Molduras de grafico da pagina, de cima para baixo e da esquerda para a direita.

    Uma moldura e um eixo x (segmento horizontal) com um eixo y (vertical) saindo
    da sua ponta esquerda para cima. Linhas de grade formam molduras menores,
    contidas na dos eixos, e sao descartadas.
    """
    horizontal, vertical = _segments(page)
    frames = set()
    for hx0, hx1, hy in horizontal:
        for vy0, vy1, vx in vertical:
            if abs(vx - hx0) <= CORNER_TOLERANCE and abs(vy1 - hy) <= CORNER_TOLERANCE:
                frames.add((round(hx0, 1), round(vy0, 1), round(hx1, 1), round(hy, 1)))
    boxes = [Frame(*f) for f in frames]

    def inside(a: Frame, b: Frame) -> bool:
        t = CORNER_TOLERANCE
        return (
            a != b
            and a.left >= b.left - t
            and a.right <= b.right + t
            and a.top >= b.top - t
            and a.bottom <= b.bottom + t
        )

    outer = [a for a in boxes if not any(inside(a, b) for b in boxes)]
    return sorted(outer, key=lambda f: (f.top, f.left))


def _label_value(text: str) -> float | None:
    """Numero de uma marca de eixo, ou None se a palavra nao for so um numero."""
    cleaned = text.strip().replace("−", "-").replace("–", "-")
    negative = cleaned.startswith("-")
    body = cleaned.lstrip("+-")
    if not body or not all(ch.isdigit() or ch in ".," for ch in body):
        return None
    values = numbers_in(body)
    if len(values) != 1:  # "1,000" e ambiguo: nao serve para calibrar
        return None
    value = values.pop()
    return -value if negative else value


def _fit(
    positions: list[float], values: list[float], what: str, snapped: int, slack: float
) -> Axis:
    if len(positions) < 2:
        raise CurveError(
            f"achei {len(positions)} número(s) no eixo {what}; "
            "preciso de pelo menos 2 para a escala"
        )
    pos = np.array(positions)
    val = np.array(values)

    def line(y):
        slope, intercept = np.polyfit(pos, y, 1)
        residual = float(np.max(np.abs(slope * pos + intercept - y)))
        return float(slope), float(intercept), residual

    span = float(val.max() - val.min())
    if span == 0:
        raise CurveError(f"os números do eixo {what} são todos iguais")
    slope, intercept, residual = line(val)
    if residual <= MAX_FIT_RESIDUAL * span:
        return Axis(False, slope, intercept, len(positions), residual, snapped, abs(slope) * slack)
    if np.all(val > 0):
        logs = np.log10(val)
        slope, intercept, residual = line(logs)
        if residual <= MAX_FIT_RESIDUAL * float(logs.max() - logs.min()):
            return Axis(
                True, slope, intercept, len(positions), residual, snapped, abs(slope) * slack
            )
    raise CurveError(
        f"os números do eixo {what} não seguem escala linear nem logarítmica "
        f"(resíduo {residual:g}); o eixo pode ter quebra ou os números não são marcas"
    )


def _marks(page: Page, frame: Frame) -> tuple[list[float], list[float]]:
    """Posicoes das marcas e linhas de grade: segmentos verticais que tocam o eixo
    x (posicoes em x) e horizontais que tocam o eixo y (posicoes em y)."""
    t = CORNER_TOLERANCE
    on_x, on_y = [], []
    for path in page.paths:
        if len(path.points) != 2:
            continue
        (x0, y0), (x1, y1) = path.points
        if (
            abs(x0 - x1) <= STRAIGHT_TOLERANCE
            and min(y0, y1) <= frame.bottom + t <= max(y0, y1) + 2 * t
        ):
            on_x.append((x0 + x1) / 2)
        if (
            abs(y0 - y1) <= STRAIGHT_TOLERANCE
            and min(x0, x1) - 2 * t <= frame.left <= max(x0, x1) + t
        ):
            on_y.append((y0 + y1) / 2)
    return on_x, on_y


def calibrate(page: Page, frame: Frame) -> tuple[Axis, Axis]:
    marks_x, marks_y = _marks(page, frame)
    t = CORNER_TOLERANCE * 3

    def collect(horizontal: bool):
        positions, values, snapped, sizes = [], [], 0, []
        marks = marks_x if horizontal else marks_y
        for word in page.words:
            value = _label_value(word.text)
            if value is None:
                continue
            cx, cy = word.center
            if horizontal:
                ok = frame.bottom < cy <= frame.bottom + LABEL_BAND_X
                ok = ok and frame.left - t <= cx <= frame.right + t
                center, half = cx, (word.x1 - word.x0) / 2
            else:
                ok = frame.left - LABEL_BAND_Y <= cx < frame.left
                ok = ok and frame.top - t <= cy <= frame.bottom + t
                center, half = cy, (word.bottom - word.top) / 2
            if not ok:
                continue
            # A marca do numero e a mais proxima do seu centro, dentro do proprio numero.
            near = min(marks, key=lambda m: abs(m - center), default=None)
            if near is not None and abs(near - center) <= half + 1.0:
                center, snapped = near, snapped + 1
            positions.append(center)
            values.append(value)
            sizes.append(half)
        all_snapped = bool(positions) and snapped == len(positions)
        slack = 0.5 if all_snapped else (float(np.median(sizes)) if sizes else 0.0)
        return positions, values, snapped, slack

    px, vx, sx, kx = collect(True)
    py, vy, sy, ky = collect(False)
    return _fit(px, vx, "x", sx, kx), _fit(py, vy, "y", sy, ky)


def _simplify(points: list[tuple[float, float]], tolerance: float) -> list[tuple[float, float]]:
    """Ramer-Douglas-Peucker: tira os pontos que ficam a menos de `tolerance` da
    reta entre os vizinhos mantidos (Ramer 1972; Douglas e Peucker 1973)."""
    keep = [False] * len(points)
    keep[0] = keep[-1] = True
    stack = [(0, len(points) - 1)]
    while stack:
        a, b = stack.pop()
        (ax, ay), (bx, by) = points[a], points[b]
        length = math.hypot(bx - ax, by - ay)
        worst, index = 0.0, -1
        for i in range(a + 1, b):
            px, py = points[i]
            if length == 0:
                distance = math.hypot(px - ax, py - ay)
            else:
                distance = abs((bx - ax) * (ay - py) - (ax - px) * (by - ay)) / length
            if distance > worst:
                worst, index = distance, i
        if worst > tolerance:
            keep[index] = True
            stack += [(a, index), (index, b)]
    return [p for p, k in zip(points, keep, strict=True) if k]


def _to_curve(path: VectorPath, x_axis: Axis, y_axis: Axis) -> DigitizedCurve | str:
    points = list(path.points)
    if points[0][0] > points[-1][0]:
        points.reverse()
    steps = [b[0] - a[0] for a, b in itertools.pairwise(points)]
    if any(s < -STRAIGHT_TOLERANCE for s in steps):
        return "o traçado volta em x (não é uma função de x)"
    points = _simplify(points, SIMPLIFY_TOLERANCE)
    data: list[tuple[float, float]] = []
    for px, py in points:
        x, y = x_axis.value(px), y_axis.value(py)
        if data and x <= data[-1][0]:
            continue  # trecho vertical: fica o primeiro ponto
        data.append((x, y))
    if len(data) < 2:
        return "o traçado é vertical"
    return DigitizedCurve(tuple(data), path.color, len(path.points))


def digitize(page: Page, plot_index: int = 0) -> Plot:
    """Digitaliza o grafico numero `plot_index` da pagina (0 e o primeiro)."""
    frames = find_frames(page)
    if not frames:
        hint = (
            " A página tem imagem: o gráfico pode ser uma figura, que este método não lê."
            if page.images
            else ""
        )
        raise CurveError(f"não achei eixos de gráfico vetorial na página {page.number}.{hint}")
    if not 0 <= plot_index < len(frames):
        raise CurveError(
            f"a página {page.number} tem {len(frames)} gráfico(s); "
            f"não existe o de índice {plot_index}"
        )
    frame = frames[plot_index]
    x_axis, y_axis = calibrate(page, frame)
    curves, skipped = [], []
    for path in page.paths:
        if len(path.points) < MIN_CURVE_POINTS or not frame.contains(path):
            continue
        result = _to_curve(path, x_axis, y_axis)
        if isinstance(result, str):
            skipped.append(result)
        else:
            curves.append(result)
    # Da esquerda para a direita, e de cima para baixo no primeiro ponto: ordem
    # estavel para quem escolhe a curva pelo indice.
    curves.sort(key=lambda c: (c.points[0][0], -c.points[0][1]))
    return Plot(page.number, frame, x_axis, y_axis, tuple(curves), tuple(skipped))
