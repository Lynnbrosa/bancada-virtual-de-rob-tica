"""Datasheet FICTICIO em PDF, gerado para os testes da ingestao.

Tudo aqui e inventado e conhecido de antemao: a tabela de especificacoes da
pagina 1 e a curva da pagina 2 tem valores exatos, entao da para cobrar da
ingestao o valor e a pagina certos. Nao representa nenhum produto real.
"""

from __future__ import annotations

import math
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

URL = "https://example.com/mt-ficticio.pdf"

# (rotulo, valor impresso, unidade impressa). O motor e ficticio.
SPECS = [
    ("Rated voltage", "12", "V"),
    ("No-load speed", "200", "rpm"),
    ("No-load current", "0.15", "A"),
    ("Stall torque", "21", "kgf·cm"),
    ("Stall current", "5.5", "A"),
    ("Gear ratio", "50:1", ""),
    ("Encoder resolution", "64", "CPR"),
    ("Weight", "210", "g"),
]

# Curva da pagina 2: tensao em aberto de uma bateria ficticia contra a fracao
# de carga consumida. Forma inventada, mas com joelho no fim como uma real.
X_RANGE = (0.0, 1.0)
Y_RANGE = (9.0, 13.0)


def discharge_voltage(x: float) -> float:
    return 12.6 - 1.2 * x - 1.8 * x**8


# Segunda curva no mesmo grafico, para testar a escolha entre varias.
def second_curve(x: float) -> float:
    return 10.0 + 0.5 * math.sin(3 * x)


PLOT = {"x0": 100.0, "y0": 420.0, "width": 380.0, "height": 240.0}  # pontos, origem embaixo


def cubic(x: float) -> float:
    return 10.0 + 2.5 * x**3


def make_datasheet(
    path: Path,
    *,
    curves: int = 1,
    log_x: bool = False,
    grid: bool = True,
    bezier: bool = False,
    text: bool = True,
    loop: bool = False,
) -> Path:
    """Opcoes: `curves` curvas no grafico; eixo x logaritmico; sem grade nem marcas;
    curva desenhada como uma unica Bezier (a funcao `cubic`); sem texto nenhum
    (como um PDF escaneado); um tracado que volta em x."""
    c = canvas.Canvas(str(path), pagesize=A4)
    _, page_h = A4

    if not text:  # so desenho: nenhuma palavra em nenhuma pagina
        c.rect(72, 300, 300, 200)
        c.showPage()
        c.save()
        return path

    # Pagina 1: identificacao e tabela de especificacoes.
    c.setFont("Helvetica-Bold", 16)
    c.drawString(72, page_h - 80, "Acme Robotics MT-37 gearmotor (FICTITIOUS)")
    c.setFont("Helvetica", 10)
    c.drawString(72, page_h - 100, "Brushed DC gearmotor with encoder. All values at 12 V, 25 °C.")
    y = page_h - 140
    c.setFont("Helvetica-Bold", 10)
    for x, head in ((72, "Parameter"), (260, "Value"), (340, "Unit")):
        c.drawString(x, y, head)
    c.line(72, y - 4, 420, y - 4)
    c.setFont("Helvetica", 10)
    for label, value, unit in SPECS:
        y -= 18
        c.drawString(72, y, label)
        c.drawString(260, y, value)
        c.drawString(340, y, unit)
    c.showPage()

    # Pagina 2: grafico vetorial com eixos, marcas numeradas e a curva.
    x0, y0, w, h = PLOT["x0"], PLOT["y0"], PLOT["width"], PLOT["height"]
    c.setFont("Helvetica-Bold", 12)
    c.drawString(72, page_h - 80, "Figure 1. Open-circuit voltage vs. depth of discharge")
    c.setLineWidth(1)
    c.line(x0, y0, x0 + w, y0)
    c.line(x0, y0, x0, y0 + h)
    c.setFont("Helvetica", 8)
    c.setLineWidth(0.3)
    for i in range(6):
        frac = i / 5
        px = x0 + frac * w
        value = X_RANGE[0] + frac * (X_RANGE[1] - X_RANGE[0])
        if log_x:
            value = 10 ** (i - 3)  # 0.001 a 100, uma decada por marca
        if grid:
            c.line(px, y0, px, y0 + h)  # grade vertical
        c.drawCentredString(px, y0 - 12, f"{value:g}")
    for i in range(5):
        frac = i / 4
        py = y0 + frac * h
        if grid:
            c.line(x0, py, x0 + w, py)  # grade horizontal
        c.drawRightString(x0 - 6, py - 3, f"{Y_RANGE[0] + frac * (Y_RANGE[1] - Y_RANGE[0]):g}")
    c.drawCentredString(x0 + w / 2, y0 - 30, "Depth of discharge")
    c.drawString(x0 - 40, y0 + h + 10, "Voltage (V)")

    def plot(fn, color):
        c.setStrokeColorRGB(*color)
        c.setLineWidth(1.2)
        p = c.beginPath()
        n = 120
        for i in range(n + 1):
            x = i / n
            px = x0 + x * w
            py = y0 + (fn(x) - Y_RANGE[0]) / (Y_RANGE[1] - Y_RANGE[0]) * h
            (p.moveTo if i == 0 else p.lineTo)(px, py)
        c.drawPath(p)
        c.setStrokeColorRGB(0, 0, 0)

    def to_page(x: float, y: float) -> tuple[float, float]:
        return x0 + x * w, y0 + (y - Y_RANGE[0]) / (Y_RANGE[1] - Y_RANGE[0]) * h

    if bezier:
        # Uma cubica y = a + b x^3 e exatamente uma Bezier com x linear no parametro:
        # pontos de controle em x = 0, 1/3, 2/3, 1 e y = a, a, a, a + b.
        c.setLineWidth(1.2)
        p = c.beginPath()
        p.moveTo(*to_page(0, cubic(0)))
        p.curveTo(*to_page(1 / 3, cubic(0)), *to_page(2 / 3, cubic(0)), *to_page(1, cubic(1)))
        c.drawPath(p)
    else:
        plot(discharge_voltage, (0.8, 0.1, 0.1))
    if loop:
        p = c.beginPath()
        for i in range(40):
            angle = 2 * math.pi * i / 39
            px, py = to_page(0.5 + 0.2 * math.cos(angle), 11 + 0.8 * math.sin(angle))
            (p.moveTo if i == 0 else p.lineTo)(px, py)
        c.drawPath(p)
    if curves > 1:
        plot(second_curve, (0.1, 0.1, 0.8))
    c.showPage()
    c.save()
    return path
