"""Desenho detalhado do nadador: um GLB por corpo do robo.yaml, feito com build123d.

    uv run --no-sync python examples/nadador_inspecao/modelo/gerar.py

E so aparencia. A fisica continua com as formas simples do robo.yaml (cilindro cheio de
120 x 240 mm, caixa da quilha, cubos de 16 x 16 mm); nada daqui entra em massa, empuxo,
arrasto, colisao ou junta. As cotas deste arquivo sao escolhas de desenho, nao medidas.

Referenciais (mm):
- casco e quilha sao desenhados nos eixos do robo, com origem no centro do corpo: x para a
  frente, y para a esquerda, z para cima. Na saida o casco gira para o referencial do corpo
  (o z do cilindro e o x do robo).
- helices ja nascem no referencial do corpo: eixo z, +z para o casco (a frente do robo).

O script para com erro se o robo.yaml mudar de cota, ou se um solido do casco invadir o
corpo de uma peca montada (bateria, driver, motores), que o app desenha por conta propria.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import build123d as bd
import numpy as np
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from scipy.interpolate import PchipInterpolator

from bancada.io import load_robot
from bancada.parts.geometry import EnvelopeBox
from bancada.parts.library import load_library
from bancada.robot.compile import rotation_from_rpy

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]

# Cor de cada material fora do app (o app troca pela aparencia dele, pelo prefixo do nome).
CORES = {
    "aluminio": (0.75, 0.77, 0.79),
    "aluminio_preto": (0.18, 0.19, 0.21),
    "aco": (0.86, 0.87, 0.89),
    "latao": (0.73, 0.54, 0.29),
    "borracha": (0.11, 0.11, 0.12),
    "plastico_preto": (0.14, 0.15, 0.16),
    "acrilico": (0.81, 0.90, 0.95, 0.2),
    "vidro": (0.05, 0.09, 0.13, 0.82),
    "azul": (0.17, 0.47, 0.76),
}

# Malha: distancia maxima entre a malha e a superficie (mm, absoluta) e angulo maximo.
DEFLEXAO = 0.06
ANGULO = 0.4
ANGULO_FINO = 0.12  # calotas: com o angulo largo o domo vira um cone
FINOS = ("domo", "olho_da_camera", "lente", "ogiva")

# Casco. O raio fisico e 60 mm: os aneis passam 2 mm e o acrilico fica 2,5 mm para dentro.
R_ANEL = 62.0
R_TUBO = 57.5
R_DENTRO = 54.5
Z_QUILHA = -60.0  # topo da quilha, tangente ao cilindro fisico: base plana dos aneis
Y_HELICE = 42.0
Y_MOTOR = 35.0

Solidos = list[bd.Solid]


# --------------------------------------------------------------------------
# Ferramentas de desenho
# --------------------------------------------------------------------------


def peca(material: str, nome: str, *formas) -> Solidos:
    """Solidos prontos para o GLB: nome `<material>__<nome>` e cor do material."""
    saida = []
    for forma in formas:
        for s in forma.solids():
            if s.volume <= 0:
                raise SystemExit(f"{nome}: sólido sem volume")
            s.label = f"{material}__{nome}"
            s.color = bd.Color(*CORES[material])
            saida.append(s)
    if not saida:
        raise SystemExit(f"{nome}: nenhum sólido")
    return saida


def face_de(*linhas) -> bd.Face:
    """Face limitada pelas linhas e arcos dados, em qualquer ordem."""
    return bd.make_face(bd.Curve() + list(linhas))


def giro(pontos: list[tuple[float, float]]) -> bd.Part:
    """Solido de revolucao em torno de x; pontos (x, raio) do contorno."""
    contorno = bd.make_face(bd.Polyline(*[(x, r, 0) for x, r in pontos], close=True))
    return bd.revolve(contorno, bd.Axis.X)


def anel(x0: float, x1: float, ri: float, re: float, fora=(0.0, 0.0), dentro=(0.0, 0.0)):
    """Anel de x0 a x1 com chanfros de 45 graus (em x0, em x1) por fora e por dentro."""
    (f0, f1), (d0, d1) = fora, dentro
    pts = [(x0, ri + d0), (x0, re - f0), (x0 + f0, re), (x1 - f1, re), (x1, re - f1)]
    pts += [(x1, ri + d1), (x1 - d1, ri), (x0 + d0, ri)]
    limpos = [p for i, p in enumerate(pts) if p != pts[i - 1]]
    return giro(limpos)


def cilindro(x0: float, x1: float, r: float, y: float = 0.0, z: float = 0.0):
    return bd.Pos((x0 + x1) / 2, y, z) * bd.Cylinder(r, x1 - x0, rotation=(0, 90, 0))


def bloco(x, y, z):
    """Caixa pelos limites (x0, x1), (y0, y1), (z0, z1)."""
    meio = [(a + b) / 2 for a, b in (x, y, z)]
    return bd.Pos(*meio) * bd.Box(x[1] - x[0], y[1] - y[0], z[1] - z[0])


def chapa(x0: float, x1: float, desenho) -> bd.Part:
    """Extrusao em x de um desenho feito no plano (y, z)."""
    return bd.extrude(bd.Plane.YZ.offset(x0) * desenho, x1 - x0)


def em(origem, direcao) -> bd.Location:
    """Referencial com z saindo de `origem` em `direcao` (para parafusos)."""
    return bd.Plane(origin=origem, z_dir=direcao).location


def sextavado(entre_faces: float, altura: float):
    return bd.extrude(bd.RegularPolygon(entre_faces / 2, 6, major_radius=False), altura)


def cabeca(d: float, h: float, chave: float):
    """Cabeca cilindrica com sextavado interno, apoiada em z = 0."""
    corpo = bd.Pos(0, 0, h / 2) * bd.Cylinder(d / 2, h)
    corpo = bd.chamfer(corpo.edges().sort_by(bd.Axis.Z)[-1], d * 0.07)
    return corpo - bd.Pos(0, 0, h * 0.45) * sextavado(chave, h)


M2 = (3.8, 2.0, 1.5)
M3 = (5.5, 3.0, 2.5)
M3_BAIXO = (5.7, 1.65, 2.0)
M5 = (8.5, 5.0, 4.0)


def coroa(n: int, raio: float, inicio: float = 0.0, y: float = 0.0, z: float = 0.0):
    """n pontos (y, z) igualmente espacados num circulo; angulos em graus a partir de +y."""
    for i in range(n):
        a = math.radians(inicio + 360 * i / n)
        yield y + raio * math.cos(a), z + raio * math.sin(a)


# --------------------------------------------------------------------------
# Casco
# --------------------------------------------------------------------------

# Os quatro tirantes de aco por fora do tubo, a 30 graus da horizontal: (y, z).
TIRANTES = [
    (59.7 * math.cos(math.radians(a)), 59.7 * math.sin(math.radians(a)))
    for a in (30, 150, 210, 330)
]


def base_plana(forma):
    """Rebaixo plano embaixo, onde o anel assenta na quilha."""
    return forma - bloco((0, 200), (-40, 40), (-80, Z_QUILHA))


def tubo_e_aneis() -> Solidos:
    s: Solidos = []
    s += peca("acrilico", "tubo", anel(-107, 66, R_DENTRO, R_TUBO))

    # Tampa traseira: placa (2 mm onde o motor aparafusa) e anel com soquete do tubo.
    placa = anel(-120, -116, 0, R_ANEL, fora=(2, 0)) - cilindro(-118, -115, R_DENTRO)
    for y in (Y_HELICE, -Y_HELICE):
        placa -= cilindro(-121, -117, 6.2, y)  # ressalto do motor
    placa -= anel(-121, -119.4, 52.6, 53.4)
    s += peca("aluminio", "tampa_traseira", placa)
    s += peca("borracha", "oring_tampa", anel(-116, -115, 57.5, 61.4))
    corpo = giro(
        [
            *((-115, R_DENTRO), (-115, R_ANEL), (-103, R_ANEL)),
            *((-103, R_TUBO), (-107, R_TUBO), (-107, R_DENTRO)),
        ]
    )
    corpo -= anel(-107.4, -106.4, 61.3, 63)
    corpo -= anel(-105.6, -104.6, 61.3, 63)
    corpo -= bloco((-113.5, -108.5), (-6, 6), (60.9, 63))
    s += peca("aluminio", "anel_traseiro", corpo)
    for y in (-3.2, 3.2):
        bujao = em((-111, y, 60.9), (0, 0, 1)) * cabeca(4.6, 1.6, 2.0)
        s += peca("latao", "bujao_de_vacuo", bujao)

    # Cada ponta do tubo: anel de aperto com parafusos, esmagando um o-ring no tubo.
    s += peca("borracha", "oring_tubo_traseiro", anel(-103, -101, R_TUBO, 61.0, (0.5, 0.5)))
    s += peca("aluminio", "aperto_traseiro", anel(-101, -95, R_TUBO, R_ANEL, (0.4, 0.8)))
    s += peca("borracha", "oring_tubo_dianteiro", anel(60, 62, R_TUBO, 59.8, (0.5, 0.5)))
    frente = base_plana(anel(54, 60, R_TUBO, R_ANEL, (0.8, 0.4)))
    s += peca("aluminio", "aperto_dianteiro", frente)
    for y, z in coroa(12, 59.7, 15):
        s += peca("aco", "parafuso_aperto", em((-95, y, z), (1, 0, 0)) * cabeca(*M2))
        s += peca("aco", "parafuso_aperto", em((54, y, z), (-1, 0, 0)) * cabeca(*M2))

    # Flange dianteira: soquete do tubo e assento do domo.
    flange = giro(
        [(62, R_TUBO), (62, R_ANEL), (76, R_ANEL), (76, 50), (66, 50), (66, R_TUBO)]
    ) - anel(68, 69, 61.3, 63)
    for y, z in coroa(8, 1.0, 22.5):  # parafusos radiais que prendem a antepara dianteira
        furo = em((74, 60.4 * y, 60.4 * z), (0, y, z))
        flange -= furo * (bd.Pos(0, 0, 2) * bd.Cylinder(1.95, 4))
        s += peca("aco", "parafuso_radial", furo * cabeca(3.4, 1.4, 1.5))
    s += peca("aluminio", "flange_dianteira", base_plana(flange))

    # Tirantes por fora do acrilico, entre os aneis de aperto.
    for y, z in TIRANTES:
        s += peca("aco", "tirante", cilindro(-95, 54, 1.2, y, z))

    # Cintas bipartidas, com um parafuso de fecho em cada lado.
    for x in (-38.0, 28.0):
        cinta = anel(x - 5, x + 5, R_TUBO, R_ANEL, (0.8, 0.8))
        if x > 0:
            cinta = base_plana(cinta)
        for lado in (1, -1):
            y = sorted((lado * 50, lado * 70))
            cinta -= bloco((x - 6, x + 6), y, (-0.7, 0.7))
            for z in ((6, 12), (-12, -6)):
                cinta -= bloco((x - 3, x + 3), sorted((lado * 58.4, lado * 70)), z)
            s += peca("aco", "fecho_da_cinta", em((x, lado * 60.4, 6), (0, 0, 1)) * cabeca(*M2))
            porca = em((x, lado * 60.4, -6), (0, 0, -1)) * sextavado(3.6, 1.6)
            s += peca("aco", "porca_da_cinta", porca)
        for y, z in TIRANTES:
            cinta -= cilindro(x - 6, x + 6, 1.3, y, z)
        s += peca("aluminio", "cinta", cinta)
    return s


def domo() -> Solidos:
    """Domo eliptico: a ponta da bateria (x = 103) cabe dentro dele."""
    s: Solidos = []
    s += peca("borracha", "oring_domo", anel(76, 77, 52, 56.5))
    base, fora, dentro = 79.5, (40.5, 54.0), (38.0, 51.5)
    perfil = face_de(
        bd.EllipticalCenterArc((base, 0), *fora, 0, arc_size=90),
        bd.Polyline((base, 54), (base, 57), (77, 57), (77, 51.5), (base, 51.5)),
        bd.EllipticalCenterArc((base, 0), *dentro, 0, arc_size=90),
        bd.Line((base + dentro[0], 0), (base + fora[0], 0)),
    )
    s += peca("acrilico", "domo", bd.revolve(perfil, bd.Axis.X))
    aro = giro(
        [
            *((76, 57.2), (76, R_ANEL), (83, R_ANEL), (84, R_ANEL - 1)),
            *((84, 55.3), (83, 54.3), (79.7, 54.3), (79.7, 57.2)),
        ]
    )
    s += peca("aluminio", "aro_do_domo", base_plana(aro))
    for y, z in coroa(12, 58.1, 15):
        s += peca("aco", "parafuso_do_domo", em((84, y, z), (1, 0, 0)) * cabeca(5.0, 2.6, 2.5))
    return s


def camera() -> Solidos:
    """Camera e anel interno, na frente da bateria (x > 103), dentro do domo."""
    s: Solidos = []
    placa = anel(103.6, 105.1, 17.0, 36.8, fora=(0, 0.6), dentro=(0, 0.6))
    for y, z in coroa(24, 27.0, 7.5):
        placa -= cilindro(103, 106, 1.5, y, z)
    s += peca("aluminio", "anel_interno", placa)
    s += peca("aluminio_preto", "aro_do_anel_interno", anel(105.1, 106.3, 17.0, 21.0, (0, 0.6)))
    for y in (27.5, -27.5):
        for z in (16.5, -16.5):
            s += peca("aluminio_preto", "coluna", cilindro(76, 103.6, 2.4, y, z))
            s += peca("aco", "parafuso_do_anel", em((105.1, y, z), (1, 0, 0)) * cabeca(*M3_BAIXO))
    # Olho da camera: calota esferica (raio 18, centro em x = 97,5) cortada na frente.
    centro, raio = 97.5, 18.0
    a, b, c = ((x, math.sqrt(raio**2 - (x - centro) ** 2)) for x in (103.8, 109.0, 113.1))
    perfil = face_de(bd.ThreePointArc(a, b, c), bd.Polyline(c, (c[0], 0), (a[0], 0), a))
    olho = bd.revolve(perfil, bd.Axis.X)
    olho = olho - cilindro(109, 120, 7.0) - anel(108.2, 108.8, 14.0, 20)
    s += peca("plastico_preto", "olho_da_camera", olho)
    s += peca("aluminio_preto", "aro_da_lente", anel(109, 114.2, 5.6, 7.0, (0, 0.4), (0, 0.8)))
    s += peca("plastico_preto", "diafragma", anel(109, 110.4, 2.2, 5.6, dentro=(0, 1.2)))
    lente = giro(
        [(110.4, 0), (110.4, 5.6), (112.2, 5.6)]
        + [(112.2 + 1.5 * (1 - (r / 5.6) ** 2), r) for r in (4.4, 3.2, 1.8, 0.8)]
        + [(113.7, 0)]
    )
    s += peca("vidro", "lente", lente)
    for a in (45, 135, 225, 315):
        ((y, z),) = coroa(1, 11.4, a)
        s += peca("aco", "parafuso_da_lente", cilindro(110.2, 111.6, 0.9, y, z))
    return s


def perfil_t():
    """Secao de 10 x 10 mm com quatro canais em T."""
    p = bd.Rectangle(10, 10) - bd.Circle(1.4)
    for a in (0, 90, 180, 270):
        canal = bd.Pos(4.4, 0) * bd.Rectangle(1.3, 3.0) + bd.Pos(3.1, 0) * bd.Rectangle(1.5, 5.4)
        p -= bd.Rot(0, 0, a) * canal
    return p


def berco() -> Solidos:
    """Dois perfis, tres anteparas, bandeja do driver e cintas da bateria."""
    s: Solidos = []
    secao = perfil_t()
    for y in (29, -29):
        s += peca("aluminio", "perfil_do_berco", chapa(-118, 73, bd.Pos(y, -25) * secao))
    furos = [bd.Pos(y, -25) * bd.Rectangle(10.2, 10.2) for y in (29, -29)]

    # Antepara dos motores: abracadeira aberta, porque o motor chega a 1 mm do tubo.
    d = bd.Circle(54.2)
    for lado in (1, -1):
        d -= bd.Pos(lado * Y_MOTOR, 0) * bd.Circle(18.8)
        d -= bd.Pos(lado * 54, 0) * bd.Rectangle(10, 14)
        d -= bd.Pos(lado * 15, 34) * bd.Circle(6)
    d -= bd.Pos(0, 13) * bd.SlotOverall(20, 9, rotation=90)
    d -= bd.Pos(0, -13) * bd.SlotOverall(18, 9, rotation=90)
    for f in furos:
        d -= f
    s += peca("aluminio_preto", "antepara_dos_motores", chapa(-80, -76, d))

    # Antepara do meio, com passagem dos fios.
    d = bd.Circle(54.2)
    for a in (18, 66, 114, 162):  # setores entre raios
        d -= bd.Rot(0, 0, a) * bd.Pos(33, 0) * bd.RectangleRounded(23, 21, 5)
    d -= bd.Pos(0, -34) * bd.SlotOverall(34, 15)
    d -= bd.Circle(8)
    for f in furos:
        d -= f
    s += peca("aluminio_preto", "antepara_do_meio", chapa(-39.5, -36.5, d))
    s += peca("borracha", "passa_fio", anel(-41, -35, 5.2, 8.0, (0.8, 0.8)))

    # Antepara dianteira, presa na flange: janela da bateria e colunas do anel interno.
    d = bd.Circle(49.7)
    d -= bd.Pos(0, -23) * bd.RectangleRounded(38, 28, 3)
    d -= bd.Pos(0, 14) * bd.RectangleRounded(42, 34, 8)
    for lado in (1, -1):
        d -= bd.Pos(lado * 38, 0) * bd.SlotOverall(20, 8, rotation=90)
    s += peca("aluminio_preto", "antepara_dianteira", chapa(73, 76, d))

    # Bandeja do driver, em pilares sobre os perfis, com colunas de latao.
    topo = bd.Pos(19, 0) * bd.RectangleRounded(104, 72, 6)
    for x in (-19, 6, 31, 56):
        topo -= bd.Pos(x, 0) * bd.SlotOverall(38, 9, rotation=90)
    bandeja = bd.Pos(0, 0, -8) * bd.extrude(topo, 2)
    for x in (-27, 19, 65):
        for y in (29, -29):
            s += peca("aluminio_preto", "pilar", bloco((x - 5, x + 5), (y - 5, y + 5), (-20, -8)))
            s += peca("aco", "parafuso_do_pilar", em((x, y, -6), (0, 0, 1)) * cabeca(*M3_BAIXO))
    s += peca("aluminio", "bandeja", bandeja)
    for x in (12, 68):
        for y in (22, -22):
            s += peca("latao", "coluna_do_driver", bd.Pos(x, y, -6) * sextavado(5, 6))

    # A bateria pende da bandeja: calcos de borracha e duas cintas com fivela.
    for x in (18.5, 43.5, 68):
        s += peca("borracha", "calco", bloco((x - 5, x + 5), (-15, 15), (-11, -8)))
    for x in (6, 58):
        fora = bloco((x - 6, x + 6), (-18.6, 18.6), (-36.4, -8))
        volta = fora - bloco((x - 7, x + 7), (-17.3, 17.3), (-35.3, -7))
        volta = bd.fillet(volta.edges().filter_by(bd.Axis.X).group_by(bd.Axis.Z)[0], 1.0)
        s += peca("borracha", "cinta_da_bateria", volta)
        for lado in (1, -1):
            y = sorted((lado * 18.6, lado * 20.2))
            s += peca("aluminio", "fivela", bloco((x - 7.5, x + 7.5), y, (-26, -20)))

    # Lastro interno: pilhas de placas de aco no fundo, atras.
    for x0 in (-112, -70):
        for i in range(4):
            z = -50.0 + 4.0 * i
            pl = bloco((x0, x0 + 26), (-16, 16), (z, z + 3.7))
            pl = bd.chamfer(pl.edges().filter_by(bd.Axis.X), 1.2)
            s += peca("aco", "lastro_interno", pl)
        for x in (x0 + 5, x0 + 21):
            s += peca("latao", "parafuso_do_lastro", em((x, 0, -34.3), (0, 0, 1)) * cabeca(*M3))
    return s


def traseira(furos_do_motor) -> Solidos:
    """Retentores, parafusos dos motores, conector do cabo e aro de protecao."""
    s: Solidos = []
    for y0 in (Y_HELICE, -Y_HELICE):
        caixa = giro(
            [
                *((-120, 6.2), (-120, 13.5), (-121.8, 13.5), (-122.4, 12.9), (-122.4, 9.6)),
                *((-124.8, 9.6), (-125.4, 9.0), (-125.4, 7.4), (-124.7, 7.4), (-124.7, 6.2)),
            ]
        )
        s += peca("aluminio", "caixa_do_retentor", bd.Pos(0, y0, 0) * caixa)
        labio = giro([(-124.7, 3.2), (-124.7, 7.4), (-125.6, 7.4), (-125.0, 5.4), (-125.8, 3.2)])
        s += peca("borracha", "retentor", bd.Pos(0, y0, 0) * labio)
        for y, z in coroa(4, 11.5, 45, y0):
            s += peca(
                "aco",
                "parafuso_do_retentor",
                em((-122.4, y, z), (-1, 0, 0)) * cabeca(3.4, 1.3, 1.5),
            )
    for y, z in furos_do_motor:
        if min(math.hypot(y - c, z) for c in (Y_HELICE, -Y_HELICE)) < 13.5 + 2.9:
            continue  # escondido debaixo da caixa do retentor
        s += peca("aco", "parafuso_do_motor", em((-120, y, z), (-1, 0, 0)) * cabeca(*M3_BAIXO))
    for y, z in coroa(12, 57.6, 15):
        s += peca("aco", "parafuso_da_tampa", em((-120, y, z), (-1, 0, 0)) * cabeca(5.0, 2.6, 2.5))

    # Conector de painel do cabo umbilical, no alto, fora da varredura das pas. Sem cabo.
    alto = bd.Pos(0, 0, 45)
    s += peca("borracha", "oring_do_conector", alto * anel(-121, -120, 5, 8.6))
    porca = em((-121, 0, 45), (-1, 0, 0)) * sextavado(16, 3.5)
    s += peca(
        "aluminio", "porca_do_conector", bd.chamfer(porca.edges().group_by(bd.Axis.X)[0], 0.5)
    )
    corpo = anel(-136, -124.5, 5.6, 7.2, (0.7, 0)) - bloco((-137, -131), (-1, 1), (5, 8))
    for x in (-134.2, -132.4, -130.6, -128.8, -127):
        corpo -= anel(x - 0.45, x + 0.45, 6.7, 8)
    s += peca("aluminio", "corpo_do_conector", alto * corpo)
    s += peca("plastico_preto", "miolo_do_conector", alto * cilindro(-130, -124.5, 5.6))
    pinos = [*coroa(6, 3.4), (0.0, 0.0)]
    for y, z in pinos:
        s += peca("latao", "pino_do_conector", alto * cilindro(-134, -130, 0.6, y, z))
    # Bujao de alivio de pressao, embaixo.
    s += peca("borracha", "oring_do_bujao", bd.Pos(0, 0, -45) * anel(-120.8, -120, 3, 6.4))
    bujao = em((-120.8, 0, -45), (-1, 0, 0)) * cabeca(11, 2.2, 5)
    s += peca("latao", "bujao_de_pressao", bujao)

    # Aro de protecao: uma peca so, em oito, com 1,2 mm de folga da ponta da pa.
    colunas = [(0.0, 15.5), (0.0, -15.5)]
    for lado in (1, -1):
        for a in (115, -115):
            t = math.radians(a)
            colunas.append((lado * (Y_HELICE + 45.4 * math.cos(t)), 45.4 * math.sin(t)))
    d = bd.Pos(Y_HELICE, 0) * bd.Circle(43.6) + bd.Pos(-Y_HELICE, 0) * bd.Circle(43.6)
    for y, z in colunas:
        d += bd.Pos(y, z) * bd.Circle(4.2)
    for lado in (1, -1):
        d -= bd.Pos(lado * Y_HELICE, 0) * bd.Circle(41.2)
    aro = chapa(-140, -131, d)
    aro = bd.chamfer(aro.faces().filter_by(bd.Axis.X).edges(), 0.5)
    s += peca("aluminio_preto", "aro_de_protecao", aro)
    for y, z in colunas:
        s += peca(
            "aluminio", "coluna_do_aro", anel(-131, -120, 0, 2.8, (0.4, 0.4)).moved(bd.Pos(0, y, z))
        )
        s += peca("aco", "parafuso_do_aro", em((-140, y, z), (-1, 0, 0)) * cabeca(5.0, 2.6, 2.5))
    return s


# --------------------------------------------------------------------------
# Quilha
# --------------------------------------------------------------------------


def quilha() -> Solidos:
    """Barra de aco dentro da caixa fisica de 110 x 40 x 12 mm (origem no centro)."""
    s: Solidos = []
    barra = bd.Box(110, 40, 12)
    barra = bd.fillet(barra.edges().filter_by(bd.Axis.Z), 7)
    barra = bd.chamfer(barra.faces().sort_by(bd.Axis.Z)[0].edges(), 2.2)
    barra = bd.chamfer(barra.faces().sort_by(bd.Axis.Z)[-1].edges(), 0.7)
    for lado in (1, -1):  # canal lateral
        barra -= bloco((-46, 46), sorted((lado * 18.8, lado * 21)), (-1.5, 1.5))
    # Bolsos dos calcos de lastro: um embaixo de cada vao e um em cima, na frente.
    calcos = [((-36, -16), -1), ((4, 44), -1), ((13, 43), 1)]
    fixos = []
    for (x0, x1), face in calcos:
        z = sorted((face * 6, face * 3.4))
        barra -= bloco((x0, x1), (-13, 13), z)
        placa = bloco((x0 + 0.4, x1 - 0.4), (-12.6, 12.6), sorted((face * 5.8, face * 3.4)))
        placa = bd.chamfer(placa.edges().filter_by(bd.Axis.Z), 1.0)
        meio = (x0 + x1) / 2
        xs = (meio,) if x1 - x0 < 25 else (x0 + 7, x1 - 7)
        for x in xs:
            origem = em((x, 0, face * 3.4), (0, 0, face))
            placa -= origem * (bd.Pos(0, 0, 1.6) * bd.Cylinder(3.2, 3.2))
            fixos += peca("aco", "parafuso_do_lastro", origem * cabeca(5.5, 2.2, 2.5))
        s += peca("latao", "calco_de_lastro", placa)
    # Parafusos M5 que prendem os aneis do casco: cinta em x = 28 e flange em x = 69
    # (eixos do robo), com a cabeca embutida por baixo.
    for x in (28 - 74.93, 69 - 74.93):
        for y in (13.5, -13.5):
            barra -= bd.Pos(x, y, -3) * bd.Cylinder(4.7, 6)
            s += peca("aco", "parafuso_da_quilha", em((x, y, -0.2), (0, 0, -1)) * cabeca(*M5))
    for x in (49.0,):  # furo de icamento na proa
        barra -= bd.Pos(x, 0, 0) * bd.Cylinder(2.6, 20)
    s += peca("aco", "quilha", barra)
    return s + fixos


# --------------------------------------------------------------------------
# Helice
# --------------------------------------------------------------------------

DIAMETRO = 80.0
PAS = 5
AREA = 0.75  # area expandida sobre a area do disco, a do grafico citado no robo.yaml
PASSO = 80.0  # P/D = 1,0; constante no raio, o angulo e que varia: atan(P / (2 pi r))
R_CUBO = 8.0
# Contorno da serie B de Wageningen para 4 a 7 pas, por r/R: K = c Z / (D AE/A0); a/c (do
# eixo gerador ao bordo de ataque); b/c (do bordo de ataque a espessura maxima); espessura
# t/D = A - B Z. Escrito de memoria, NAO conferido na publicacao original. O que se confere
# aqui e a soma: a corda integrada da a area expandida de 0,75 (ver area_expandida).
SERIE_B = [
    # r/R   K      a/c    b/c    A       B
    (0.2, 1.662, 0.617, 0.350, 0.0526, 0.0040),
    (0.3, 1.882, 0.613, 0.350, 0.0464, 0.0035),
    (0.4, 2.050, 0.601, 0.350, 0.0402, 0.0030),
    (0.5, 2.152, 0.586, 0.350, 0.0340, 0.0025),
    (0.6, 2.187, 0.561, 0.389, 0.0278, 0.0020),
    (0.7, 2.144, 0.524, 0.443, 0.0216, 0.0015),
    (0.8, 1.970, 0.463, 0.479, 0.0154, 0.0010),
    (0.9, 1.582, 0.351, 0.500, 0.0092, 0.0005),
]
ESPESSURA_MIN = 0.7  # mm; a serie daria 0,24 mm na ponta desta helice pequena
RECUO = 2.2  # mm; o eixo gerador fica atras do meio do cubo, para a raiz caber nele
PONTA = -0.55  # onde os dois bordos se encontram em r = R, na unidade de K (escolha nossa)
_RR = [linha[0] for linha in SERIE_B]
_COLUNA = [PchipInterpolator(_RR, [linha[i] for linha in SERIE_B]) for i in range(1, 6)]


def bordos(rr: float) -> tuple[float, float]:
    """Posicao dos bordos de ataque e de fuga em mm, ao longo da helice geometrica, a partir
    do eixo gerador. Acima de 0,9 R (fim da tabela) os dois fecham em arco na ponta."""
    k, ac = (float(_COLUNA[i](min(max(rr, 0.2), 0.9))) for i in (0, 1))
    ataque, fuga = k * ac, -k * (1 - ac)
    if rr > 0.9:
        x = min((rr - 0.9) / 0.1, 1.0)
        ataque = PONTA + (ataque - PONTA) * math.sqrt(1 - x)
        fuga = PONTA + (fuga - PONTA) * math.sqrt(1 - x * x)
    escala = DIAMETRO * AREA / PAS
    return ataque * escala, fuga * escala


def area_expandida() -> float:
    """Z int(c dr) / (pi R^2), do raio do cubo da serie (r/R = 0,167) ate a ponta."""
    rr = np.linspace(0.167, 1.0, 2001)
    c = np.array([a - b for a, b in map(bordos, rr)])
    integral = float(np.sum((c[1:] + c[:-1]) / 2 * np.diff(rr))) * DIAMETRO / 2
    return PAS * integral / (math.pi * (DIAMETRO / 2) ** 2)


def secao(r: float, mao: int, plana: bool) -> bd.Wire:
    """Secao da pa no raio r (mm), enrolada no cilindro desse raio.

    Rosca direita: z = +P theta / (2 pi). O bordo de ataque vai na frente do giro, entao
    fica no lado +z (a frente do robo) nas duas maos; a face plana empurra a agua para -z.
    """
    rr = r / (DIAMETRO / 2)
    bc, ta, tb = (float(_COLUNA[i](min(max(rr, 0.2), 0.9))) for i in (2, 3, 4))
    ataque, fuga = bordos(rr)
    # Engrossa perto do cubo: faz o papel do filete da raiz.
    t = max(ESPESSURA_MIN, DIAMETRO * (ta - tb * PAS)) + 2.2 * math.exp(-max(0, r - 7.5) / 1.1)
    phi = math.atan2(PASSO, 2 * math.pi * r)
    meio = mao * (ataque + fuga) / 2 * math.cos(phi) / r

    def ponto(q: float, h: float) -> bd.Vector:
        """q ao longo da helice geometrica (positivo no ataque); h na normal, para +z."""
        a = mao * (q * math.cos(phi) - h * math.sin(phi)) / r
        z = q * math.sin(phi) + h * math.cos(phi) - RECUO
        if plana:  # as secoes das pontas do solido precisam ser planas: tangente no meio
            lado = (a - meio) * r
            x, y = r * math.cos(meio), r * math.sin(meio)
            return bd.Vector(x - lado * math.sin(meio), y + lado * math.cos(meio), z)
        return bd.Vector(r * math.cos(a), r * math.sin(a), z)

    dorso, face = [], []
    for u in (1 - np.cos(np.linspace(0, math.pi, 13))) / 2:
        lado = bc if u < bc else 1 - bc
        cheio = 1 - ((u - bc) / lado) ** 2
        q = ataque - u * (ataque - fuga)
        borda = min(0.35 * t, 0.3)  # espessura do bordo
        dorso.append(ponto(q, borda + (t - borda) * cheio))
        face.append(ponto(q, 0.0))
    return bd.Wire(
        [
            bd.Edge.make_spline(dorso),
            bd.Edge.make_line(dorso[-1], face[-1]),
            bd.Edge.make_spline(face[::-1]),
            bd.Edge.make_line(face[0], dorso[0]),
        ]
    )


def helice(mao: int) -> Solidos:
    raios = [5.4, 7.4, 8.8, 10.5, 13, 16, 20, 24, 28, 32, 35, 37, 38.4, 39.3, 39.7, 39.9]
    fatias = [secao(r, mao, r in (raios[0], raios[-1])) for r in raios]
    pa = bd.Solid.loft(fatias)
    if not pa.is_valid:
        raise SystemExit("a pá da hélice saiu inválida")
    s: Solidos = []
    for i in range(PAS):
        s += peca("azul", "pa", bd.Rot(0, 0, 360 * i / PAS) * pa)
    # Cubo de 16 mm de diametro; a ogiva passa 3 mm do cilindro fisico, para tras.
    frente = bd.Pos(0, 0, 1.75) * bd.Cylinder(R_CUBO, 12.5)
    frente = bd.chamfer(frente.edges().sort_by(bd.Axis.Z)[-1], 0.8)
    perfil = face_de(
        bd.EllipticalCenterArc((0, -4.5), R_CUBO, 6.5, 270, arc_size=90),
        bd.Polyline((R_CUBO, -4.5), (0, -4.5), (0, -11)),
    )
    tras = bd.revolve(bd.Plane.XZ * perfil, bd.Axis.Z)
    s += peca("aluminio_preto", "cubo", frente)
    s += peca("aluminio", "ogiva", tras)
    return s


# --------------------------------------------------------------------------
# Conferencias e saida
# --------------------------------------------------------------------------


def _mm(v) -> np.ndarray:
    return np.array(v, dtype=float) * 1e3


def confere_robo(robo) -> dict:
    """As cotas da fisica que este desenho supoe. Mudou no robo.yaml, muda aqui."""
    corpo = {b.name: b for b in robo.bodies}
    eixo_x = rotation_from_rpy((0.0, math.pi / 2, 0.0))
    casco, barra = corpo["casco"], corpo["quilha"]
    certo = [
        np.allclose(_mm([casco.geometry.radius, casco.geometry.length]), [60, 240]),
        np.allclose(rotation_from_rpy(casco.pose.rpy), eixo_x),
        np.allclose(_mm(barra.geometry.size), [110, 40, 12]),
        np.allclose(barra.pose.rpy, 0),
        np.allclose(_mm(barra.pose.xyz) - _mm(casco.pose.xyz), [74.93, 0, -66]),
    ]
    for nome, lado in (("helice_e", 1), ("helice_d", -1)):
        h = corpo[nome]
        certo += [
            np.allclose(_mm([h.geometry.radius, h.geometry.length]), [R_CUBO, 16]),
            np.allclose(rotation_from_rpy(h.pose.rpy), eixo_x),
            np.allclose(_mm(h.pose.xyz) - _mm(casco.pose.xyz), [-135, lado * Y_HELICE, 0]),
            np.isclose(h.propeller.diameter * 1e3, DIAMETRO),
        ]
    if not all(certo):
        raise SystemExit("o robo.yaml mudou de cota: acerte o desenho em gerar.py")
    if abs(area_expandida() / AREA - 1) > 0.03:
        raise SystemExit(f"área expandida da hélice fora de 0,75: {area_expandida():.3f}")
    return corpo


def pecas_montadas(robo, biblioteca, casco):
    """(nome, solido) de cada peca montada no casco e os furos (y, z) dos motores, nos eixos
    do robo com origem no centro do casco."""
    corpos, furos = [], []
    for m in robo.mounts:
        rot, pos = rotation_from_rpy(m.pose.rpy), _mm(m.pose.xyz) - _mm(casco.pose.xyz)
        for forma in biblioteca[m.part].envelope:
            x, _, z = (rot @ np.array(c) for c in forma.at.rotation())
            onde = bd.Plane(
                origin=tuple(pos + rot @ _mm(forma.at.xyz_si)), x_dir=tuple(x), z_dir=tuple(z)
            )
            base = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
            if isinstance(forma, EnvelopeBox):
                lados = _mm([forma.size_x.si, forma.size_y.si, forma.size_z.si])
                solido = bd.Box(*lados, align=base)
            else:
                solido = bd.Cylinder(forma.diameter.si * 500, forma.length.si * 1e3, align=base)
            corpos.append((f"{m.name}.{forma.name}", onde.location * solido))
        for ponto in biblioteca[m.part].mounts:
            if ponto.type == "circulo_de_furos":
                x, y, _ = (rot @ np.array(c) for c in ponto.at.rotation())
                for a, b in coroa(ponto.count, ponto.circle_diameter.si * 500):
                    furos.append(tuple((pos + rot @ _mm(ponto.at.xyz_si) + a * x + b * y)[1:]))
    return corpos, furos


def sobrepostos(caixa_a, caixa_b) -> bool:
    return all(
        getattr(caixa_a.min, e) < getattr(caixa_b.max, e)
        and getattr(caixa_b.min, e) < getattr(caixa_a.max, e)
        for e in "XYZ"
    )


def invasoes(solidos: Solidos, corpos) -> list[str]:
    """Solidos do desenho que entram no corpo de uma peca montada (mais de 0,1 mm3)."""
    achados = []
    for nome, corpo in corpos:
        caixa = corpo.bounding_box()
        for s in solidos:
            if not sobrepostos(s.bounding_box(), caixa):
                continue
            comum = s & corpo
            volume = sum(x.volume for x in comum.solids()) if comum else 0.0
            if volume > 0.1:
                achados.append(f"{s.label} invade {nome} em {volume:.1f} mm3")
    return achados


def enxuga(arquivo: Path) -> None:
    """Junta as faces de cada solido numa primitiva e tira as coordenadas de textura.

    O exportador grava uma primitiva por face, com quatro accessors cada: num parafuso o
    JSON pesa mais que a malha. Posicoes, normais, nos e nomes ficam como estavam.
    """
    dados = arquivo.read_bytes()
    n = struct.unpack("<I", dados[12:16])[0]
    doc, bruto = json.loads(dados[20 : 20 + n]), dados[28 + n :]
    tipos = {5126: ("<f4", 4), 5125: ("<u4", 4), 5123: ("<u2", 2)}

    def le(i: int) -> np.ndarray:
        a = doc["accessors"][i]
        v = doc["bufferViews"][a["bufferView"]]
        tipo, bytes_ = tipos[a["componentType"]]
        colunas = {"SCALAR": 1, "VEC3": 3}[a["type"]]
        if v.get("byteStride", bytes_ * colunas) != bytes_ * colunas:
            raise SystemExit("GLB com dados intercalados: revise enxuga()")
        inicio = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        lido = np.frombuffer(bruto, tipo, a["count"] * colunas, inicio)
        return lido.reshape(-1, colunas) if colunas > 1 else lido

    bloco_bin, vistas, acessos = bytearray(), [], []

    def grava(valores: np.ndarray, tipo: str, codigo: int, alvo: int, limites: bool) -> int:
        while len(bloco_bin) % 4:
            bloco_bin.append(0)
        cru = valores.astype(tipo).tobytes()
        vistas.append(
            {"buffer": 0, "byteOffset": len(bloco_bin), "byteLength": len(cru), "target": alvo}
        )
        bloco_bin.extend(cru)
        a = {
            "bufferView": len(vistas) - 1,
            "componentType": codigo,
            "count": len(valores),
            "type": "VEC3" if valores.ndim == 2 else "SCALAR",
        }
        if limites:
            f4 = valores.astype("<f4")
            a |= {"min": f4.min(0).tolist(), "max": f4.max(0).tolist()}
        acessos.append(a)
        return len(acessos) - 1

    for malha in doc["meshes"]:
        pos, nor, idx, base = [], [], [], 0
        for p in malha["primitives"]:
            pos.append(le(p["attributes"]["POSITION"]))
            nor.append(le(p["attributes"]["NORMAL"]))
            idx.append(le(p["indices"]).astype("<u4") + base)
            base += len(pos[-1])
        curto = base < 65536
        malha["primitives"] = [
            {
                "attributes": {
                    "POSITION": grava(np.concatenate(pos), "<f4", 5126, 34962, True),
                    "NORMAL": grava(np.concatenate(nor), "<f4", 5126, 34962, False),
                },
                "indices": grava(
                    np.concatenate(idx),
                    "<u2" if curto else "<u4",
                    5123 if curto else 5125,
                    34963,
                    False,
                ),
                "material": malha["primitives"][0]["material"],
                "mode": 4,
            }
        ]
    while len(bloco_bin) % 4:
        bloco_bin.append(0)
    doc["accessors"], doc["bufferViews"] = acessos, vistas
    doc["buffers"] = [{"byteLength": len(bloco_bin)}]
    texto = json.dumps(doc, separators=(",", ":")).encode()
    texto += b" " * (-len(texto) % 4)
    total = 12 + 8 + len(texto) + 8 + len(bloco_bin)
    arquivo.write_bytes(
        struct.pack("<4sII", b"glTF", 2, total)
        + struct.pack("<I4s", len(texto), b"JSON")
        + texto
        + struct.pack("<I4s", len(bloco_bin), b"BIN\0")
        + bytes(bloco_bin)
    )


def exporta(nome: str, solidos: Solidos) -> None:
    for s in solidos:
        fino = s.label.split("__")[1] in FINOS
        BRepMesh_IncrementalMesh(s.wrapped, DEFLEXAO, False, ANGULO_FINO if fino else ANGULO, True)
    arquivo = AQUI / f"{nome}.glb"
    # A malha ja esta feita, com deflexao absoluta; o numero grande so evita refaze-la.
    conjunto = bd.Compound(label=nome, children=solidos)
    if not bd.export_gltf(
        conjunto, str(arquivo), unit=bd.Unit.MM, binary=True, linear_deflection=1e3
    ):
        raise SystemExit(f"{nome}: o exportador de GLB falhou")
    enxuga(arquivo)
    caixa = conjunto.bounding_box()
    print(
        f"{arquivo.name}: {len(solidos)} sólidos, {arquivo.stat().st_size / 1e6:.2f} MB, "
        f"x {caixa.min.X:.1f}..{caixa.max.X:.1f}  y {caixa.min.Y:.1f}..{caixa.max.Y:.1f}  "
        f"z {caixa.min.Z:.1f}..{caixa.max.Z:.1f} mm, {sum(s.volume for s in solidos) / 1e3:.1f} cm3"
    )


def solidos_do_casco(robo, biblioteca, corpo) -> Solidos:
    montadas, furos = pecas_montadas(robo, biblioteca, corpo["casco"])
    casco = tubo_e_aneis() + domo() + camera() + berco() + traseira(furos)
    erros = invasoes(casco, montadas)
    if erros:
        raise SystemExit("desenho por cima de peça montada:\n  " + "\n  ".join(erros))
    return casco


def main() -> None:
    robo = load_robot(AQUI.parent / "robo.yaml")
    corpo = confere_robo(robo)
    biblioteca = load_library(RAIZ / "parts").parts
    # Eixos do robo -> referencial do corpo do casco: a inversa de rpy = (0, 90, 0).
    para_o_corpo = bd.Rot(0, -90, 0)
    casco = []
    for s in solidos_do_casco(robo, biblioteca, corpo):
        nome, cor = s.label, s.color
        s = para_o_corpo * s
        s.label, s.color = nome, cor
        casco.append(s)
    exporta("casco", casco)
    exporta("quilha", quilha())
    for nome in ("helice_e", "helice_d"):
        exporta(nome, helice(1 if corpo[nome].propeller.hand == "right" else -1))


if __name__ == "__main__":
    main()
