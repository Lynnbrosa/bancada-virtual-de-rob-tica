"""Leitura do PDF. Fica so com o que a ingestao usa: texto e palavras por pagina
e os tracados vetoriais (e deles que saem as curvas dos graficos).

Usa o pdfplumber (licenca MIT). Coordenadas em pontos, origem no canto superior
esquerdo da pagina, y crescendo para baixo, como o pdfplumber entrega.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from bancada.ingest import IngestError

# Limites da API do Claude para um PDF num pedido (documentacao da API, secao de
# suporte a PDF): 32 MB e 600 paginas. Acima disso a ingestao recusa em vez de
# cortar o arquivo em silencio.
MAX_BYTES = 32 * 1024 * 1024
MAX_PAGES = 600

# Amostras por trecho ao achatar uma curva de Bezier em segmentos de reta.
BEZIER_SAMPLES = 16


@dataclass(frozen=True)
class Word:
    text: str
    x0: float
    x1: float
    top: float
    bottom: float

    @property
    def center(self) -> tuple[float, float]:
        return (self.x0 + self.x1) / 2, (self.top + self.bottom) / 2


@dataclass(frozen=True)
class VectorPath:
    """Um tracado da pagina, ja achatado em pontos ligados por retas."""

    points: tuple[tuple[float, float], ...]
    color: tuple[float, ...] | None
    line_width: float

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        return min(xs), min(ys), max(xs), max(ys)


@dataclass(frozen=True)
class Page:
    number: int  # 1 e a primeira, como no leitor de PDF e no campo source.page
    width: float
    height: float
    text: str
    words: tuple[Word, ...]
    paths: tuple[VectorPath, ...]
    images: int


@dataclass(frozen=True)
class Document:
    path: Path
    sha256: str
    pages: tuple[Page, ...] = field(default_factory=tuple)

    def page(self, number: int) -> Page | None:
        return self.pages[number - 1] if 1 <= number <= len(self.pages) else None

    @property
    def has_text(self) -> bool:
        return any(p.text.strip() for p in self.pages)


def _color(value) -> tuple[float, ...] | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return (float(value),)
    try:
        return tuple(float(v) for v in value)
    except TypeError:
        return None


def _bezier(p0, p1, p2, p3) -> list[tuple[float, float]]:
    """Pontos de uma Bezier cubica, sem o inicial.
    B(t) = (1-t)^3 p0 + 3(1-t)^2 t p1 + 3(1-t) t^2 p2 + t^3 p3 (definicao da curva)."""
    out = []
    for i in range(1, BEZIER_SAMPLES + 1):
        t = i / BEZIER_SAMPLES
        u = 1 - t
        out.append(
            tuple(
                u**3 * p0[k] + 3 * u**2 * t * p1[k] + 3 * u * t**2 * p2[k] + t**3 * p3[k]
                for k in (0, 1)
            )
        )
    return out


def _flatten(obj: dict, page_height: float) -> list[tuple[float, float]]:
    """Pontos de um objeto do pdfplumber. Curvas de Bezier sao amostradas a partir
    do caminho original; `pts` so traria as pontas.

    `pts` vem sempre com y de cima para baixo. O caminho original vem assim no
    pdfplumber 0.11.11 (conferido), mas ja veio de baixo para cima em versoes
    antigas: em vez de supor, compara o primeiro ponto dos dois."""
    path = obj.get("path")
    pts = [(float(x), float(y)) for x, y in obj.get("pts", [])]
    if not path or not any(step[0] in ("c", "v", "y") for step in path):
        return pts
    first = path[0][1]
    bottom_up = bool(pts) and abs(float(first[1]) - pts[0][1]) > 0.01

    def flip(p):
        return float(p[0]), (page_height - float(p[1])) if bottom_up else float(p[1])

    points: list[tuple[float, float]] = []
    for step in path:
        op, args = step[0], [flip(p) for p in step[1:]]
        if op in ("m", "l"):
            points.append(args[0])
        elif op == "c":
            points += _bezier(points[-1], args[0], args[1], args[2])
        elif op == "v":  # primeiro ponto de controle igual ao ponto atual
            points += _bezier(points[-1], points[-1], args[0], args[1])
        elif op == "y":  # segundo ponto de controle igual ao final
            points += _bezier(points[-1], args[0], args[1], args[1])
        elif op == "h" and points:
            points.append(points[0])
    return points


def read_pdf(path: Path) -> Document:
    try:
        import pdfplumber
    except ImportError as exc:  # pragma: no cover - depende da instalacao
        raise IngestError(
            "a ingestão precisa do pdfplumber: instale com `uv sync --extra ingest`"
        ) from exc

    data = Path(path).read_bytes()
    if len(data) > MAX_BYTES:
        raise IngestError(
            f"{path} tem {len(data) / 1e6:.1f} MB; o limite é {MAX_BYTES // 2**20} MB. "
            "Separe as páginas que interessam em outro PDF."
        )
    pages = []
    with pdfplumber.open(path) as pdf:
        if len(pdf.pages) > MAX_PAGES:
            raise IngestError(
                f"{path} tem {len(pdf.pages)} páginas; o limite é {MAX_PAGES}. "
                "Separe as páginas que interessam em outro PDF."
            )
        for page in pdf.pages:
            height = float(page.height)
            paths = []
            for obj in [*page.lines, *page.curves]:
                points = _flatten(obj, height)
                if len(points) >= 2:
                    paths.append(
                        VectorPath(
                            tuple(points),
                            _color(obj.get("stroking_color")),
                            float(obj.get("linewidth") or 0.0),
                        )
                    )
            for obj in page.rects:  # as quatro arestas, cada uma um segmento
                x0, x1, top, bottom = (float(obj[k]) for k in ("x0", "x1", "top", "bottom"))
                color, width = _color(obj.get("stroking_color")), float(obj.get("linewidth") or 0)
                for a, b in (
                    ((x0, top), (x1, top)),
                    ((x0, bottom), (x1, bottom)),
                    ((x0, top), (x0, bottom)),
                    ((x1, top), (x1, bottom)),
                ):
                    paths.append(VectorPath((a, b), color, width))
            pages.append(
                Page(
                    number=page.page_number,
                    width=float(page.width),
                    height=height,
                    text=page.extract_text() or "",
                    words=tuple(
                        Word(
                            w["text"],
                            float(w["x0"]),
                            float(w["x1"]),
                            float(w["top"]),
                            float(w["bottom"]),
                        )
                        for w in page.extract_words()
                    ),
                    paths=tuple(paths),
                    images=len(page.images),
                )
            )
    return Document(Path(path), hashlib.sha256(data).hexdigest(), tuple(pages))
