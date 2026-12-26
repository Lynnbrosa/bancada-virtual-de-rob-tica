"""Desenho detalhado do crawler de inspecao: um GLB por corpo do robo.yaml.

So aparencia. Massa, colisao, juntas e atrito saem do robo.yaml, nunca daqui. O que o
desenho mostra e a fisica nao tem esta na secao "O que e so desenho" do README.

Uso, da raiz do repo:  python examples/crawler_inspecao/modelo/gerar.py

Cotas em mm, no referencial do ROBO (x para a frente, y para a esquerda, z para cima,
z = 0 no fundo das rodas), exceto rodas, mastro e cabeca, feitos no referencial do proprio
corpo. As cotas da fisica (raio e largura das rodas, posicoes, caixa do chassi) sao lidas
do robo.yaml; se uma delas mudar, `check_layout` recusa em vez de gravar desenho errado.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import build123d as bd
import numpy as np

from bancada.io import load_robot
from bancada.parts import load_library
from bancada.robot.compile import rotation_from_rpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MAX_BYTES = 3_000_000
# Volume comum tolerado entre desenho e peca montada: ruido do kernel, nao encaixe.
MAX_OVERLAP_MM3 = 0.5

# Cor gravada no arquivo, para quem abrir o GLB fora do app. O app usa o nome do material.
COLORS = {
    "aluminio": (0.75, 0.77, 0.79),
    "aluminio_preto": (0.18, 0.19, 0.21),
    "aco": (0.86, 0.87, 0.89),
    "latao": (0.73, 0.54, 0.29),
    "borracha": (0.11, 0.11, 0.12),
    "plastico_preto": (0.14, 0.15, 0.16),
    "acrilico": (0.81, 0.90, 0.95, 0.2),
    "vidro": (0.05, 0.09, 0.13, 0.82),
    "led": (1.0, 0.98, 0.94),
}

# --- Cotas da fisica repetidas aqui (conferidas contra o robo.yaml) ---------------
WHEEL_R, WHEEL_W = 35.0, 14.0
AXLE_X, WHEEL_Y, AXLE_Z = 80.0, 88.0, 35.0
BOX = (200.0, 140.0, 44.0)
BOX_Z = 44.0
MAST_R, MAST_L = 5.0, 35.0
HEAD = (24.0, 30.0, 30.0)
MOTOR_Z = 28.0  # centro do corpo do motor; o eixo de saida fica 7 mm acima, em AXLE_Z

# --- Esteira ----------------------------------------------------------------------
# Passo de 10 mm: 16 elos em cada trecho reto de 160 mm e 10 em cada meia volta.
PITCH = 10.0
ARC_LINKS = 10
BAND_IN, BAND_OUT = 29.7, 32.0
GUIDE_IN = 26.9  # ponta do dente guia, que corre no canal central das rodas

# --- Rodas desenhadas, menores que a fisica porque a borracha esta por fora --------
RIM_R = 29.3
DRUM_R = 25.2


class Model:
    """Junta os solidos de um corpo; cada um leva `material__nome` e a cor."""

    def __init__(self, name: str, origin: tuple[float, float, float] = (0.0, 0.0, 0.0)):
        self.name = name
        self.origin = origin
        self.items: list[bd.Solid] = []
        self.count: dict[str, int] = {}

    def add(self, material: str, name: str, shape) -> None:
        solids = shape.solids()
        if not solids:
            raise ValueError(f"{self.name}: {name} saiu vazio")
        for solid in solids:
            self.count[name] = self.count.get(name, 0) + 1
            # Copia barata: divide a mesma malha com as outras posicoes da peca.
            item = solid.moved(bd.Location(tuple(-v for v in self.origin)))
            item.label = f"{material}__{name}_{self.count[name]}"
            item.color = bd.Color(*COLORS[material])
            self.items.append(item)

    def write(self, angular: float) -> Path:
        out = HERE / f"{self.name}.glb"
        comp = bd.Compound(children=self.items, label=self.name)
        ok = bd.export_gltf(
            comp,
            str(out),
            unit=bd.Unit.MM,
            binary=True,
            linear_deflection=0.02,
            angular_deflection=angular,
        )
        if not ok:
            raise ValueError(f"{out.name}: o kernel não gravou o arquivo")
        compact(out)
        size = out.stat().st_size
        if size > MAX_BYTES:
            raise ValueError(f"{out.name}: {size} bytes, limite {MAX_BYTES}")
        print(f"{out.name}: {len(self.items)} sólidos, {size / 1e6:.2f} MB")
        return out


def compact(path: Path) -> None:
    """Regrava o GLB com uma malha por solido e uma copia so de cada malha repetida.

    O kernel grava uma primitiva por FACE e repete a lista em cada parafuso: com milhares
    de faces o indice pesa mais que os triangulos. Vertices, normais, triangulos, nomes e
    posicoes ficam iguais; saem as coordenadas de textura, que ninguem usa.
    """
    data = path.read_bytes()
    size = struct.unpack("<I", data[12:16])[0]
    doc = json.loads(data[20 : 20 + size])
    blob = data[28 + size :]

    def read(index: int) -> np.ndarray:
        acc = doc["accessors"][index]
        view = doc["bufferViews"][acc["bufferView"]]
        kind = {5121: "<u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[acc["componentType"]]
        width = {"SCALAR": 1, "VEC3": 3}[acc["type"]]
        if view.get("byteStride", 0) not in (0, width * np.dtype(kind).itemsize):
            raise ValueError("GLB com vértices intercalados: leitor não preparado")
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        return np.frombuffer(blob, kind, acc["count"] * width, start).reshape(-1, width)

    chunks: list[bytes] = []
    views: list[dict] = []
    accessors: list[dict] = []

    def store(array: np.ndarray, target: int, kind: str) -> int:
        raw = array.tobytes()
        raw += bytes(-len(raw) % 4)
        offset = sum(v["byteLength"] for v in views)
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(raw), "target": target})
        chunks.append(raw)
        code = {"<u2": 5123, "<u4": 5125, "<f4": 5126}[array.dtype.str]
        acc = {"bufferView": len(views) - 1, "componentType": code, "type": kind}
        acc["count"] = len(array)
        if kind == "VEC3":
            acc["min"], acc["max"] = array.min(0).tolist(), array.max(0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    meshes: list[dict] = []
    known: dict[tuple, int] = {}
    swap: list[int] = []
    for mesh in doc["meshes"]:
        pos, nor, tri, base = [], [], [], 0
        for prim in mesh["primitives"]:
            pos.append(read(prim["attributes"]["POSITION"]))
            nor.append(read(prim["attributes"]["NORMAL"]))
            tri.append(read(prim["indices"]).astype("<u4") + base)
            base += len(pos[-1])
        p, n, t = np.concatenate(pos), np.concatenate(nor), np.concatenate(tri)
        t = t.astype("<u2") if base < 65535 else t
        material = mesh["primitives"][0].get("material")
        key = (material, p.tobytes(), n.tobytes(), t.tobytes())
        if key not in known:
            prim = {
                "attributes": {
                    "POSITION": store(p, 34962, "VEC3"),
                    "NORMAL": store(n, 34962, "VEC3"),
                },
                "indices": store(t, 34963, "SCALAR"),
            }
            if material is not None:
                prim["material"] = material
            known[key] = len(meshes)
            meshes.append({"primitives": [prim]})
        swap.append(known[key])
    for node in doc["nodes"]:
        if "mesh" in node:
            node["mesh"] = swap[node["mesh"]]
    body = b"".join(chunks)
    doc.update(
        meshes=meshes, accessors=accessors, bufferViews=views, buffers=[{"byteLength": len(body)}]
    )
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    head = struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(body))
    head += struct.pack("<I4s", len(text), b"JSON")
    path.write_bytes(head + text + struct.pack("<I4s", len(body), b"BIN\0") + body)


# --- Formas basicas ---------------------------------------------------------------


def block(x0, x1, y0, y1, z0, z1, chamfer: float = 0.0, axis: str = "all"):
    """Caixa pelos limites. Chanfra todas as arestas ou so as paralelas a um eixo."""
    b = bd.Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * bd.Box(x1 - x0, y1 - y0, z1 - z0)
    if chamfer:
        edges = b.edges()
        if axis != "all":
            edges = edges.filter_by(getattr(bd.Axis, axis))
        b = bd.chamfer(edges, chamfer)
    return b


def rod(axis: str, r: float, a0: float, a1: float, u: float = 0.0, v: float = 0.0):
    """Cilindro ao longo de x, y ou z, de a0 a a1. (u, v) = as outras duas coordenadas."""
    if axis == "x":
        plane = bd.Plane((a0, u, v), x_dir=(0, 1, 0), z_dir=(1, 0, 0))
    elif axis == "y":
        plane = bd.Plane((u, a0, v), x_dir=(1, 0, 0), z_dir=(0, 1, 0))
    else:
        plane = bd.Plane((u, v, a0))
    return bd.extrude(plane * bd.Circle(r), a1 - a0)


def poly(points, radius: float = 0.0):
    """Poligono plano com os cantos arredondados."""
    sketch = bd.make_face(bd.Polyline(*points, close=True))
    return bd.fillet(sketch.vertices(), radius) if radius else sketch


def slab_y(sketch, y0: float, y1: float):
    """Extruda um desenho feito em (x, z) entre y0 e y1."""
    return bd.extrude(bd.Plane((0, y1, 0), x_dir=(1, 0, 0), z_dir=(0, -1, 0)) * sketch, y1 - y0)


def slab_x(sketch, x0: float, x1: float):
    """Extruda um desenho feito em (y, z) entre x0 e x1."""
    return bd.extrude(bd.Plane((x0, 0, 0), x_dir=(0, 1, 0), z_dir=(1, 0, 0)) * sketch, x1 - x0)


def slab_z(sketch, z0: float, z1: float):
    return bd.extrude(bd.Plane((0, 0, z0)) * sketch, z1 - z0)


def turned(profile):
    """Peca de torno: perfil (raio, z) girado em torno de z."""
    return bd.revolve(
        bd.Plane((0, 0, 0), x_dir=(1, 0, 0), z_dir=(0, -1, 0)) * poly(profile), bd.Axis.Z
    )


def on_y(shape, x: float, y: float, z: float):
    """Leva uma peca de torno (eixo z) para o eixo y, no ponto dado."""
    return bd.Location((x, y, z), (-90, 0, 0)) * shape


def at(point, direction) -> bd.Location:
    return bd.Plane(origin=point, z_dir=direction).location


def mirrored(shape):
    return bd.mirror(shape, about=bd.Plane.XZ)


def _cap_screw(d: float):
    """Parafuso de cabeca baixa com sextavado interno, base em z = 0."""
    r, h = 0.92 * d, 0.55 * d
    head = bd.extrude(bd.Circle(r), h)
    head = bd.chamfer(head.edges().group_by(bd.Axis.Z)[-1], 0.12 * d)
    return (head - bd.Pos(0, 0, 0.18 * d) * bd.extrude(bd.RegularPolygon(0.48 * d, 6), h)).solid()


def _hex_nut(d: float):
    nut = bd.extrude(bd.RegularPolygon(0.98 * d, 6), 0.7 * d)
    return bd.chamfer(nut.edges().group_by(bd.Axis.Z)[-1], 0.08 * d).solid()


M2, M25, M3, M4 = (_cap_screw(d) for d in (2.0, 2.5, 3.0, 4.0))


def screws(m: Model, name: str, kind, points, direction) -> None:
    for p in points:
        m.add("aco", name, kind.moved(at(p, direction)))


def both_sides(m: Model, material: str, name: str, shape) -> None:
    m.add(material, name, shape)
    m.add(material, name, mirrored(shape))


# --- Esteira ----------------------------------------------------------------------


def belt_ring(r_out: float, r_in: float, width: float):
    def loop(r):
        return bd.SlotCenterToCenter(2 * AXLE_X, 2 * r)

    ring = slab_y(loop(r_out) - loop(r_in), -width / 2, width / 2)
    return bd.Pos(0, 0, AXLE_Z) * ring


def link_shapes(curved: bool):
    """Um elo, com x ao longo da esteira, y na largura e z = distancia ao centro da roda.

    A garra e cortada pelo cilindro de WHEEL_R nas voltas: o topo fica no raio da roda
    fisica, e as bordas de fora ficam em +-WHEEL_W / 2 sem chanfro, porque no cano e
    essa quina que encosta na parede.
    """
    half = WHEEL_W / 2
    pad = block(-4.3, 4.3, -half + 0.3, half - 0.3, 31.4, 33.2)
    pad = bd.chamfer(pad.faces().sort_by(bd.Axis.Z)[-1].edges(), 0.5)
    top = WHEEL_R + (0.4 if curved else 0.0)
    left = [(-0.6, 0.45), (3.9, 0.45), (2.3, half), (-3.1, half)]
    right = [(x - 0.9, -y) for x, y in left]
    lugs = []
    for pts in (left, right):
        lug = slab_z(poly(pts), 32.4, top)
        if curved:
            lug &= rod("y", WHEEL_R, -half - 1, half + 1)
        crest = lug.faces().sort_by(bd.Axis.Z)[-1].edges()
        lugs.append(
            bd.chamfer(crest.filter_by(lambda e: 0.6 < abs(e.center().Y) < half - 0.1), 0.55)
        )
    guide = block(-2.2, 2.2, -1.5, 1.5, GUIDE_IN, BAND_IN + 0.3)
    guide = bd.chamfer(guide.faces().sort_by(bd.Axis.Z)[0].edges(), 0.7)
    pin = rod("y", 0.75, -half + 0.05, half - 0.05, 0.0, 30.8)
    return [("borracha", "elo", s.solid()) for s in (pad, *lugs)] + [
        ("borracha", "dente_guia", guide.solid()),
        ("aco", "pino_do_elo", pin.solid()),
    ]


def link_locations():
    """(curvo, posicao) de cada elo; o elo aponta para fora do laco."""
    n = round(2 * AXLE_X / PITCH)
    for k in range(n):
        x = -AXLE_X + PITCH * (k + 0.5)
        yield False, bd.Location((x, 0, AXLE_Z))
        yield False, bd.Location((x, 0, AXLE_Z), (0, 180, 0))
    for k in range(ARC_LINKS):
        a = 180.0 / ARC_LINKS * (k + 0.5)
        yield True, bd.Location((AXLE_X, 0, AXLE_Z), (0, a, 0))
        yield True, bd.Location((-AXLE_X, 0, AXLE_Z), (0, 180 + a, 0))


def track(m: Model) -> None:
    band = belt_ring(BAND_OUT, BAND_IN, WHEEL_W - 0.8)
    shapes = {c: link_shapes(c) for c in (False, True)}
    for side in (1, -1):
        shift = bd.Location((0, side * WHEEL_Y, 0))
        m.add("borracha", "cinta", band.solid().moved(shift))
        for curved, loc in link_locations():
            for material, name, shape in shapes[curved]:
                m.add(material, name, shape.moved(shift * loc))


# --- Roletes e longarina lateral ---------------------------------------------------


def roller(r: float, core: float, width: float):
    """Rolete com canal central para o dente guia. Eixo z, centrado."""
    h = width / 2
    half = [(1.6, 0), (core, 0), (core, 2.1), (r - 0.5, 2.1), (r, 2.6), (r, h - 0.7)]
    half += [(r - 0.7, h), (r - 2.2, h), (r - 2.6, h - 1.0), (3.6, h - 1.0), (3.6, h), (1.6, h)]
    top = turned(half)
    return (top + bd.mirror(top, about=bd.Plane.XY)).solid()


def side_frame(m: Model) -> None:
    y0, y1 = 71.5, 75.5  # face da caixa do motor em y = 71,5
    motor = (-AXLE_X, MOTOR_Z)
    outline = (
        poly([(-84, 9), (-60, 9), (-34, 21), (58, 21), (92, 24), (92, 47), (60, 54), (-58, 54)], 5)
        + bd.Pos(*motor) * bd.Circle(21.5)
        + bd.Pos(AXLE_X, AXLE_Z) * bd.Circle(14)
    )
    holes = (
        bd.Pos(-AXLE_X, AXLE_Z) * bd.Circle(6.6)
        + bd.Pos(AXLE_X, AXLE_Z) * bd.Circle(3.1)
        + poly([(-52, 27), (-36, 27), (-36, 48), (-52, 48)], 3)
        + poly([(50, 27), (62, 28), (62, 47), (50, 49)], 2.5)
    )
    plate = slab_y(outline - holes, y0, y1)
    plate = bd.chamfer(plate.faces().sort_by(bd.Axis.Y)[-1].outer_wire().edges(), 0.8)
    both_sides(m, "aluminio_preto", "longarina", plate)

    seal = outline - bd.Pos(*motor) * bd.Circle(18.7) - bd.Pos(AXLE_X, AXLE_Z) * bd.Circle(6)
    both_sides(m, "borracha", "vedacao_da_longarina", slab_y(bd.offset(seal, -0.8), 70, 71.5))

    # Seis M3 na flange da caixa do motor: circulo de 31 mm (datasheet da peca).
    for side in (1, -1):
        pts = [
            (
                motor[0] + 15.5 * math.cos(math.radians(60 * k)),
                side * y1,
                motor[1] + 15.5 * math.sin(math.radians(60 * k)),
            )
            for k in range(6)
        ]
        screws(m, "parafuso_do_motor", M3, pts, (0, side, 0))
        edge = [(-44, 51), (-20, 51.0), (20, 51.0), (56, 24.4), (72, 45), (-32, 24.4)]
        screws(m, "parafuso_da_longarina", M25, [(x, side * y1, z) for x, z in edge], (0, side, 0))

    # Eixo fixo da roda livre, arruela e porca. A roda gira em volta dele.
    axle = rod("y", 3.0, y0, WHEEL_Y + 7.4, AXLE_X, AXLE_Z)
    both_sides(m, "aco", "eixo_da_roda_livre", axle)
    boss = turned([(3.1, 0), (9.5, 0), (7, 4.4), (3.1, 4.4)])
    both_sides(m, "aluminio_preto", "cubo_da_longarina", on_y(boss, AXLE_X, y1, AXLE_Z))
    nut = on_y(_hex_nut(5.6), AXLE_X, WHEEL_Y + 2.6, AXLE_Z) - axle
    both_sides(m, "aco", "porca_da_roda_livre", nut)


def roller_bank(m: Model) -> None:
    """Suporte usinado e roletes entre as duas rodas, por dentro da esteira."""
    r, z = 9.0, AXLE_Z - BAND_IN + 9.0
    xs = (-45.0, -15.0, 15.0, 45.0)
    arm = poly([(-52, 24), (52, 24), (50, 46), (44, 52), (-44, 52), (-50, 46)], 3)
    for x in xs:
        arm += bd.Pos(x, z) * bd.Circle(5.5) + poly(
            [(x - 5.5, z), (x + 5.5, z), (x + 9, 26), (x - 9, 26)]
        )
    both_sides(m, "aluminio", "balancim_dos_roletes", slab_y(arm, 75.5, 80.6))

    # Corpo do suporte: bloco com chanfro grande, rasgos passantes e nervuras.
    shell = poly(
        [(-45, 27), (45, 27), (47, 31), (47, 42), (39, 51.5), (-39, 51.5), (-47, 42), (-47, 31)], 3
    )
    body = slab_y(shell, 80.6, 92.5)
    body = bd.chamfer(body.faces().sort_by(bd.Axis.Y)[-1].outer_wire().edges(), 1.6)
    for x0, x1 in ((-25.5, -9.5), (-7.5, 7.5), (9.5, 25.5)):
        pocket = slab_y(poly([(x0, 31), (x1, 31), (x1, 47), (x0, 47)], 2.2), 87.5, 95)
        body -= pocket
    both_sides(m, "aluminio", "suporte_dos_roletes", body)
    for x0 in (-25.5, -7.5, 9.5):
        w = 16.0 if x0 != -7.5 else 15.0
        for k in range(4):
            fin_z = 33.2 + 3.7 * k
            fin = block(x0 + 1.2, x0 + w - 1.2, 87.4, 91.4, fin_z, fin_z + 1.5)
            both_sides(m, "aluminio_preto", "aleta_do_suporte", fin)
    for side in (1, -1):
        pts = [(x, side * 92.5, zz) for x in (-41, -30, 30, 41) for zz in (31.8, 41)]
        screws(m, "parafuso_do_suporte", M2, pts, (0, side, 0))

    big = roller(r, 5.0, 12.4)
    small = roller(5.0, 1.9, 12.0)
    ring = turned([(3.7, 0), (5.0, 0), (5.0, 0.7), (3.7, 0.7)])
    for x in xs:
        both_sides(m, "aluminio", "rolete", on_y(big, x, WHEEL_Y, z))
        both_sides(m, "aluminio_preto", "aro_do_rolamento", on_y(ring, x, WHEEL_Y + 5.2, z))
        both_sides(m, "aco", "eixo_do_rolete", rod("y", 1.6, 80.6, 94.2, x, z))
        for side in (1, -1):
            screws(m, "parafuso_do_rolete", M3, [(x, side * 94.2, z)], (0, side, 0))
    for x in (-27.0, 27.0):
        zt = AXLE_Z + BAND_IN - 5.0
        both_sides(m, "aluminio", "rolete_de_retorno", on_y(small, x, WHEEL_Y, zt))
        both_sides(m, "aco", "eixo_do_rolete", rod("y", 1.6, 76, 94.0, x, zt))
        post = poly([(x - 7, 49), (x + 7, 49), (x + 3.4, zt + 2), (x - 3.4, zt + 2)], 1.2)
        both_sides(m, "aluminio", "mancal_do_retorno", slab_y(post, 76.5, 80.6))
        for side in (1, -1):
            screws(m, "parafuso_do_rolete", M2, [(x, side * 94.0, zt)], (0, side, 0))


# --- Casco --------------------------------------------------------------------------


def hull(m: Model) -> None:
    x, y = BOX[0] / 2, BOX[1] / 2
    z0, z1 = BOX_Z - BOX[2] / 2, BOX_Z + BOX[2] / 2
    motors = rod("y", 18.9, -y - 1, y + 1, -AXLE_X, MOTOR_Z)
    tub = block(-x, x, -y, y, z0, z1)
    tub = bd.chamfer(tub.edges().filter_by(bd.Axis.Z), 5)
    low = [
        e for e in tub.edges().filter_by(bd.Axis.Y) if e.center().Z < z0 + 1 and e.center().X > 0
    ]
    tub = bd.chamfer(low, 9)
    tub -= block(-x + 4, x - 4, -y + 4, y - 4, z0 + 3, z1 - 3.5)
    tub -= motors
    # Janela no conves, sob o driver: a peca montada aparece pela tampa.
    tub = bd.chamfer(tub.faces().sort_by(bd.Axis.Z)[-1].outer_wire().edges(), 1.0)
    m.add("aluminio", "casco", tub)

    # Fundo: nervuras e parafusos (as cabecas ficam a 2 mm da forma fisica).
    for yy in (-48, -24, 0, 24, 48):
        m.add("aluminio", "nervura_do_fundo", block(-54, 82, yy - 1.5, yy + 1.5, z0 - 2, z0 + 0.5))
    pts = [(xx, yy, z0) for xx in (-50, 12, 74) for yy in (-60, -36, -12, 12, 36, 60)]
    screws(m, "parafuso_do_fundo", M25, pts, (0, 0, -1))

    # Frente: placa aparafusada com rasgos e aletas.
    front = [(-58, 33), (58, 33), (62, 37), (62, 60), (58, 64), (-58, 64), (-62, 60), (-62, 37)]
    plate = slab_x(poly(front), x, x + 1.6)
    plate = bd.chamfer(plate.faces().sort_by(bd.Axis.X)[-1].outer_wire().edges(), 0.6)
    grille = poly([(-31, 44), (31, 44), (27, 59.5), (-27, 59.5)], 2)
    plate -= slab_x(grille, x - 1, x + 5)
    m.add("aluminio", "placa_da_frente", plate)
    m.add("aluminio_preto", "fundo_da_grade", slab_x(bd.offset(grille, 0.6), x, x + 0.4))
    for k in range(5):
        zz = 45.6 + 2.8 * k
        half = 31.4 - (zz - 44) * 4 / 15.5
        m.add("aluminio_preto", "aleta_da_grade", block(x, x + 1.3, -half, half, zz, zz + 1.2))
    pts = [(x + 1.6, s * yy, zz) for s in (1, -1) for yy, zz in ((57, 60), (36, 60), (36, 45))]
    screws(m, "parafuso_da_frente", M25, pts, (1, 0, 0))

    # Traseira: placa com dois alivios.
    back = [(-58, 47), (58, 47), (62, 50), (62, 61), (58, 64), (-58, 64), (-62, 61), (-62, 50)]
    plate = slab_x(poly(back), -x - 1.6, -x)
    plate = bd.chamfer(plate.faces().sort_by(bd.Axis.X)[0].outer_wire().edges(), 0.6)
    for s in (1, -1):
        relief = poly([(s * 8, 51), (s * 44, 51), (s * 44, 60), (s * 8, 60)], 2)
        plate -= slab_x(relief, -x - 5, -x + 1)
        m.add("aluminio_preto", "fundo_de_tras", slab_x(bd.offset(relief, 0.6), -x - 0.4, -x))
        for k in range(12):
            yy = s * (10.2 + 2.9 * k)
            fin = block(-x - 1.3, -x, yy - 0.6, yy + 0.6, 50.5, 60.5)
            m.add("aluminio_preto", "aleta_de_tras", fin)
    m.add("aluminio", "placa_de_tras", plate)
    pts = [
        (-x - 1.6, s * yy, zz) for s in (1, -1) for yy, zz in ((57, 60), (50, 51.5), (2.8, 55.5))
    ]
    screws(m, "parafuso_de_tras", M25, pts, (-1, 0, 0))


def bumper(m: Model) -> None:
    """Para-choque de borracha em barra de aluminio e dois sensores pequenos."""
    x = BOX[0] / 2
    bar = block(x - 2, x + 5, -60, 60, 32, 40, 1.4)
    m.add("aluminio", "barra_do_para_choque", bar)
    pad = block(x + 4, x + 9.5, -37, 37, 33, 39)
    pad = bd.fillet(pad.faces().sort_by(bd.Axis.X)[-1].edges(), 2.0)
    for k in range(9):
        yy = -32 + 8 * k
        pad -= block(x + 8.4, x + 11, yy - 0.7, yy + 0.7, 30, 42)
    m.add("borracha", "batente", pad)
    for s in (1, -1):
        yy = s * 53
        case = block(x + 2, x + 11, yy - 10, yy + 10, 29, 47, 1.6)
        case -= block(x + 9.2, x + 13, yy - 6.8, yy + 6.8, 31.6, 44.4, 1.0, "X")
        m.add("aluminio", "suporte_do_sensor", case)
        m.add(
            "plastico_preto",
            "sensor",
            block(x + 8, x + 10.4, yy - 6.6, yy + 6.6, 31.8, 44.2, 0.8, "X"),
        )
        for zz, r in ((39.2, 3.4), (33.9, 1.1)):
            eye = turned([(r - 0.2, 0), (r + 0.7, 0), (r + 0.7, 0.7), (r - 0.2, 0.7)])
            m.add("aco", "aro_do_sensor", eye.moved(at((x + 10.4, yy, zz), (1, 0, 0))))
            m.add("vidro", "janela_do_sensor", rod("x", r - 0.2, x + 10.3, x + 10.9, yy, zz))
        pts = [(x + 11, yy + a, zz) for a in (-8.3, 8.3) for zz in (31, 45)]
        screws(m, "parafuso_do_sensor", M2.scale(0.75), pts, (1, 0, 0))


# --- Cabine sobre o conves ----------------------------------------------------------

CAB_Z0, CAB_Z1 = 66.0, 91.0  # placas laterais; a tampa vai por cima, de 92 a 95
CAB_Y0, CAB_Y1 = 60.0, 64.5
LID_TOP = 95.0


def cabin(m: Model) -> None:
    z0, z1 = CAB_Z0, CAB_Z1
    plate = poly([(-95, z0), (-95, z0 + 4), (-74, z1), (50, z1), (92, z0 + 4), (92, z0)], 1.2)
    windows = [
        poly([(-86.5, z0 + 5), (-68, z0 + 5), (-68, z1 - 5), (-71.5, z1 - 5)], 1.8),
        poly([(-62, z0 + 5), (-2, z0 + 5), (-2, z1 - 5), (-62, z1 - 5)], 2.5),
        poly([(4, z0 + 5), (36, z0 + 5), (28, z1 - 5), (4, z1 - 5)], 2.5),
        poly([(42.5, z0 + 5), (81, z0 + 5), (48, z1 - 5), (35, z1 - 5)], 1.8),
    ]
    side = slab_y(plate, CAB_Y0, CAB_Y1)
    side = bd.chamfer(side.faces().sort_by(bd.Axis.Y)[-1].outer_wire().edges(), 0.9)
    for w in windows:
        side -= slab_y(w, CAB_Y0 - 1, CAB_Y1 + 1)
        # Rebaixo raso em volta da janela, como passe de fresa.
        side -= slab_y(bd.offset(w, 1.3), CAB_Y1 - 0.8, CAB_Y1 + 1)
    both_sides(m, "aluminio", "placa_lateral", side)

    # Dissipador atras da janela maior: placa e aletas verticais.
    both_sides(m, "aluminio_preto", "base_do_dissipador", block(-64, 0, 51, 53, z0 + 2, z1 - 1))
    for k in range(15):
        x = -60.5 + 4.0 * k
        both_sides(m, "aluminio_preto", "aleta", block(x, x + 1.5, 52.9, 61.8, z0 + 3, z1 - 3))
    mesh = slab_y(bd.offset(windows[2], 1.0), 58.6, 59.6)
    for k in range(9):
        for j in range(4):
            mesh -= rod("y", 1.25, 57, 61, 6.5 + 3.4 * k + 1.7 * (j % 2), z0 + 7.2 + 3.4 * j)
    both_sides(m, "aluminio_preto", "tela_de_ventilacao", mesh)

    for side_sign in (1, -1):
        pts = [
            (x, side_sign * CAB_Y1, z)
            for x, z in ((-89, 68.3), (-65, 68.3), (1, 68.3), (39, 68.3), (86, 68.3))
        ]
        pts += [(x, side_sign * CAB_Y1, 88.6) for x in (-65, 1, 32)]
        screws(m, "parafuso_da_lateral", M25, pts, (0, side_sign, 0))

    # Pe da placa, parafusado no conves.
    for x0, x1 in ((-93, -77), (66, 90)):
        foot = block(x0, x1, CAB_Y0 - 9, CAB_Y0, z0, z0 + 2.5, 0.6, "Z")
        both_sides(m, "aluminio", "pe_da_lateral", foot)
        for s in (1, -1):
            pts = [(x, s * (CAB_Y0 - 5), z0 + 2.5) for x in (x0 + 4, x1 - 4)]
            screws(m, "parafuso_do_pe", M25, pts, (0, 0, 1))

    # Anteparas da frente (inclinada, com grade) e de tras (com o conector).
    slope = poly([(60, z0), (63.5, z0), (51.5, z1), (48, z1)])
    wall = slab_y(slope, -CAB_Y0, CAB_Y0)
    tilt = math.degrees(math.atan2(z1 - z0, -12.0))
    face = bd.Plane(
        origin=(57.5, 0, (z0 + z1) / 2),
        x_dir=(0, 1, 0),
        z_dir=(math.sin(math.radians(tilt)), 0, -math.cos(math.radians(tilt))),
    )
    for s in (1, -1):
        slot = bd.Pos(s * 34, 0) * bd.RectangleRounded(38, 15, 2.5)
        wall -= bd.extrude(face * slot, 6, both=True)
        for k in range(10):
            bar = bd.Pos(s * 34 - 16.2 + 3.6 * k, 0) * bd.Rectangle(1.3, 15.6)
            fin = bd.extrude(face.offset(-0.6) * bar, -2.0)
            m.add("aluminio_preto", "grade_da_antepara", fin)
    m.add("aluminio", "antepara_da_frente", wall)
    pts = [face.from_local_coords((s * a, b)) for s in (1, -1) for a in (11, 56) for b in (-9, 9)]
    screws(m, "parafuso_da_antepara", M25, [tuple(p) for p in pts], face.z_dir)
    m.add("aluminio", "antepara_de_tras", block(-77, -74, -CAB_Y0, CAB_Y0, z0, z1))

    lid(m)
    connector(m)


def lid(m: Model) -> None:
    z = LID_TOP
    outline = poly(
        [(-75, -66), (51, -66), (53, -62), (53, 62), (51, 66), (-75, 66), (-77, 62), (-77, -62)]
    )
    window = bd.RectangleRounded(62, 46, 5)
    slots = [bd.Pos(43, 10.5 * k) * bd.RectangleRounded(3, 7.5, 1.4) for k in (-4, -3, 3, 4)]
    m.add(
        "borracha",
        "junta_da_tampa",
        slab_z(bd.offset(outline, -1.0) - bd.Rectangle(110, 116), 91, 92),
    )
    top = slab_z(outline, 92, z)
    top = bd.chamfer(top.faces().sort_by(bd.Axis.Z)[-1].outer_wire().edges(), 1.0)
    top -= slab_z(window, 90, 100)
    for s in slots:
        top -= slab_z(s, 90, 100)
    # Rebaixo para o nome do equipamento, sem texto.
    top -= slab_z(bd.Pos(43, 0) * bd.RectangleRounded(9, 40, 1.5), z - 0.5, 100)
    m.add("aluminio", "tampa", top)

    # Janela de acrilico sobre o driver, com moldura e junta: mostra a peca montada.
    m.add("acrilico", "janela", slab_z(bd.RectangleRounded(61.6, 45.6, 4.8), 92.6, z - 0.4))
    frame = bd.RectangleRounded(76, 60, 8) - bd.RectangleRounded(56, 40, 3.5)
    ring = slab_z(frame, z, z + 2.2)
    ring = bd.chamfer(ring.faces().sort_by(bd.Axis.Z)[-1].edges(), 0.6)
    m.add("aluminio_preto", "moldura_da_janela", ring)
    seal = bd.RectangleRounded(56, 40, 3.5) - bd.RectangleRounded(53.6, 37.6, 2.6)
    m.add("borracha", "junta_da_janela", slab_z(seal, z - 0.4, z + 1.2))
    pts = [(x, s * 25, z + 2.2) for x in (-32, -11, 11, 32) for s in (1, -1)]
    pts += [(s * 33, 0, z + 2.2) for s in (1, -1)]
    screws(m, "parafuso_da_janela", M25, pts, (0, 0, 1))

    # Aletas sobre a tampa, atras da janela.
    m.add("aluminio_preto", "base_das_aletas", block(-72, -42, -41, 41, z, z + 1.4, 0.5, "Z"))
    for k in range(17):
        y = -40 + 5.0 * k
        fin = block(-71, -43, y - 0.8, y + 0.8, z + 1.3, z + 6)
        fin = bd.chamfer([e for e in fin.edges().filter_by(bd.Axis.Y) if e.center().Z > z + 5], 2)
        m.add("aluminio_preto", "aleta_da_tampa", fin)

    pts = [(x, s * 62.2, z) for x in (-72, -48, -24, 0, 24, 48) for s in (1, -1)]
    pts += [(x, y, z) for x in (-73.2, 49) for y in (-48, 48)]
    screws(m, "parafuso_da_tampa", M3, pts, (0, 0, 1))
    # Porcas de fixacao rapida nos cantos da frente, com arruela.
    washer = turned([(1.5, 0), (4.4, 0), (4.4, 0.6), (1.5, 0.6)])
    for y in (-57, 57):
        m.add("aco", "arruela", washer.moved(bd.Location((41, y, z))))
        m.add("aco", "porca", _hex_nut(4).moved(bd.Location((41, y, z + 0.6))))


def connector(m: Model) -> None:
    """Conector do cabo umbilical, sem o cabo: o cabo nao existe na fisica."""
    x, z = -77.0, 79.0
    out = (-1, 0, 0)
    flange = slab_x(bd.Pos(0, z) * bd.RectangleRounded(24, 21, 3), x - 2.5, x)
    m.add("aluminio_preto", "flange_do_conector", flange)
    pts = [(x - 2.5, a, z + b) for a in (-9.2, 9.2) for b in (-7.7, 7.7)]
    screws(m, "parafuso_do_conector", M2, pts, out)
    nut = bd.extrude(bd.RegularPolygon(9.2, 6), 4)
    nut = bd.chamfer(nut.edges().group_by(bd.Axis.Z)[-1], 0.7)
    m.add("aco", "porca_do_conector", nut.moved(at((x - 2.5, 0, z), out)))
    grip = bd.extrude(bd.Circle(8.2), 9)
    grip = bd.chamfer(grip.edges().filter_by(bd.GeomType.CIRCLE), 0.8)
    for k in range(20):
        a = math.radians(18 * k)
        grip -= bd.Pos(8.6 * math.cos(a), 8.6 * math.sin(a), 0) * bd.extrude(bd.Circle(0.8), 9)
    grip -= bd.Pos(0, 0, 3) * bd.extrude(bd.Circle(6.2), 9)
    m.add("aco", "luva_do_conector", grip.moved(at((x - 6.5, 0, z), out)))
    shell = turned([(4.9, 2), (6.0, 2), (6.0, 14), (5.4, 14.6), (4.9, 14.6)])
    m.add("aluminio", "casca_do_conector", shell.moved(at((x - 6.5, 0, z), out)))
    core = bd.extrude(bd.Circle(4.9), 8)
    m.add("plastico_preto", "miolo_do_conector", core.moved(at((x - 9.0, 0, z), out)))
    for k in range(8):
        a = math.radians(51.4 * k)
        p = (0.0, 0.0) if k == 7 else (3.1 * math.cos(a), 3.1 * math.sin(a))
        pin = bd.fillet(bd.extrude(bd.Circle(0.55), 3.5).edges().group_by(bd.Axis.Z)[-1], 0.4)
        m.add("latao", "contato", pin.solid().moved(at((x - 17.0, p[0], z + p[1]), out)))


def mast_socket(m: Model) -> None:
    """Pedestal do mastro no conves: flange, luva fendida e nervuras."""
    x, z = 88.0, 66.0
    flange = slab_z(bd.Pos(x, 0) * bd.RectangleRounded(20, 40, 4), z, z + 3)
    flange = bd.chamfer(flange.faces().sort_by(bd.Axis.Z)[-1].outer_wire().edges(), 0.7)
    sleeve = bd.Pos(x, 0, 0) * turned(
        [(5.1, z), (8.6, z), (8.6, z + 13), (7.8, z + 13.8), (5.1, z + 13.8)]
    )
    body = flange + sleeve
    for s in (1, -1):
        rib = poly([(s * 8, z + 2.5), (s * 17.5, z + 2.5), (s * 8, z + 12)])
        body += slab_x(rib, x - 1.6, x + 1.6)
    ear = block(x - 14.5, x - 7, -4, 4, z + 6, z + 13, 0.8, "Y")
    body = (
        body
        + ear
        - rod("z", 5.1, z - 1, z + 20, x, 0)
        - block(x - 20, x - 5, -0.6, 0.6, z + 3.2, z + 20)
    )
    m.add("aluminio", "pedestal_do_mastro", body)
    screws(m, "parafuso_da_luva", M2, [(x - 11.5, 4, z + 9.5)], (0, 1, 0))
    pts = [(x + a, s * 15.5, z + 3) for a in (-6.2, 6.2) for s in (1, -1)]
    screws(m, "parafuso_do_pedestal", M25, pts, (0, 0, 1))


def chassis() -> Model:
    m = Model("chassi", (0.0, 0.0, BOX_Z))
    hull(m)
    side_frame(m)
    roller_bank(m)
    bumper(m)
    cabin(m)
    mast_socket(m)
    track(m)
    return m


# --- Rodas (referencial da roda: eixo z, +z local = +y do robo) ----------------------


def outward(m: Model, material: str, name: str, shape, side: int) -> None:
    """A face de fora e +z local na esquerda (side = 1) e -z local na direita."""
    m.add(material, name, shape if side > 0 else bd.mirror(shape, about=bd.Plane.XY))


def drive_wheel(name: str, side: int) -> Model:
    """Roda motriz: dois aneis de 20 dentes (um por elo) com canal para o dente guia."""
    m = Model(name)
    teeth, root = 2 * ARC_LINKS, 26.0
    points = []
    for k in range(teeth):
        for r, a in (
            (root, -5.6),
            (root, -4.9),
            (RIM_R, -2.0),
            (RIM_R, 2.0),
            (root, 4.9),
            (root, 5.6),
        ):
            t = math.radians(k * 360 / teeth + a)
            points.append((r * math.cos(t), r * math.sin(t)))
    gear = poly(points)
    body = slab_z(gear, 2.4, 6.3) + slab_z(gear, -6.3, -2.4) + rod("z", DRUM_R, -3, 3)
    dish = turned([(7.65, 3.2), (21.4, 3.2), (22.8, 8), (7.65, 8)])
    body -= dish + bd.mirror(dish, about=bd.Plane.XY)
    for k in range(6):
        a = 60 * k + 30
        body -= bd.Rot(0, 0, a) * bd.Pos(15.6, 0, -8) * bd.extrude(bd.Circle(4.3), 16)
    for k in range(20):
        body -= bd.Rot(0, 0, 18 * k) * bd.Pos(24.2, 0, -8) * bd.extrude(bd.Circle(0.8), 16)
    body -= rod("z", 6.2, -8, 8)
    outward(m, "aluminio", "roda_dentada", body, side)
    # Cubo de aco com furo redondo folgado: o eixo do motor (6 mm) e desenhado pelo app.
    hub = turned(
        [(3.15, -6.6), (6.2, -6.6), (6.2, 6.3), (7.6, 6.3), (7.6, 6.7), (7.2, 7.0), (3.15, 7.0)]
    )
    outward(m, "aco", "cubo", hub, side)
    disc = turned([(7.65, 3.1), (9.4, 3.1), (9.4, 5.8), (7.65, 5.8)])
    outward(m, "aluminio_preto", "anel_do_cubo", disc, side)
    for k in range(6):
        loc = bd.Rot(0, 0, 60 * k) * bd.Pos(15.6, 0, 3.2)
        outward(m, "aco", "parafuso_da_roda", loc * M3, side)
    return m


def idler_wheel(name: str, side: int) -> Model:
    """Roda livre da frente: sem dentes, com raios e rolamento. Gira no eixo fixo."""
    m = Model(name)
    rim = turned(
        [
            (20.6, 0),
            (DRUM_R, 0),
            (DRUM_R, 2.4),
            (28.7, 2.4),
            (RIM_R, 3.0),
            (RIM_R, 5.6),
            (28.6, 6.3),
            (22.4, 6.3),
            (20.6, 4.0),
        ]
    )
    rim += bd.mirror(rim, about=bd.Plane.XY)
    web = rod("z", 21.0, -2.0, 2.0)
    for k in range(6):
        gap = [(10.8, -30), (18.9, -24), (20.0, 0), (18.9, 24), (10.8, 30), (10.8, 0)]
        pts = [
            (r * math.cos(math.radians(a * 0.8)), r * math.sin(math.radians(a * 0.8)))
            for r, a in gap
        ]
        web -= bd.Rot(0, 0, 60 * k) * slab_z(poly(pts, 1.4), -4, 4)
    hub = turned([(7.0, -5.6), (9.6, -5.6), (10.4, -4.8), (10.4, 1.2), (9.6, 2.0), (7.0, 2.0)])
    body = rim + web + hub
    outward(m, "aluminio", "roda_livre", body, side)
    outward(
        m,
        "aco",
        "capa_do_rolamento",
        turned([(5.5, -5.2), (7.0, -5.2), (7.0, 1.6), (5.5, 1.6)]),
        side,
    )
    outward(
        m,
        "plastico_preto",
        "blindagem",
        turned([(4.2, -4.8), (5.5, -4.8), (5.5, 1.1), (4.2, 1.1)]),
        side,
    )
    outward(
        m,
        "aco",
        "miolo_do_rolamento",
        turned([(3.15, -5.2), (4.2, -5.2), (4.2, 1.6), (3.15, 1.6)]),
        side,
    )
    for k in range(6):
        loc = bd.Rot(0, 0, 60 * k + 30) * bd.Pos(24.6, 0, 6.3)
        outward(m, "aco", "parafuso_do_aro", loc * M2, side)
    return m


# --- Mastro e cabeca ------------------------------------------------------------------


def mast() -> Model:
    m = Model("mastro")
    h = MAST_L / 2
    m.add("aluminio_preto", "tubo", rod("z", MAST_R, -h, h))
    # Fole de borracha entre a luva do pedestal e a cabeca: 3 mm alem do tubo.
    n, z0, z1 = 5, -2.6, 13.2
    step = (z1 - z0) / n
    profile = [(MAST_R, z0)]
    for k in range(n):
        a = z0 + k * step
        profile += [
            (6.0, a),
            (8.0, a + 0.35 * step),
            (8.0, a + 0.65 * step),
            (6.0, a + step - 0.01),
        ]
    profile += [(MAST_R, z1)]
    m.add("borracha", "fole", turned(profile))
    band = turned([(MAST_R, 0), (6.6, 0), (6.6, 1.5), (MAST_R, 1.5)])
    m.add("aco", "abracadeira", bd.Pos(0, 0, z1) * band)
    return m


def camera_head() -> Model:
    """Cabeca cilindrica no eixo x. A face da frente da caixa fisica fica em x = 12."""
    m = Model("cabeca_camera")
    x0, x1 = -HEAD[0] / 2, HEAD[0] / 2
    r = HEAD[1] / 2 + 3.0
    m.add("aluminio_preto", "corpo", rod("x", 14.6, x0, 1))
    for k in range(5):
        a = x0 + 0.8 + 2.35 * k
        disc = bd.chamfer(rod("x", 16.8, a, a + 1.2).edges().filter_by(bd.GeomType.CIRCLE), 0.3)
        m.add("aluminio_preto", "aleta_da_cabeca", disc)
    cap = bd.chamfer(rod("x", 12.2, x0 - 1.6, x0).edges().group_by(bd.Axis.X)[0], 1.0)
    m.add("aluminio", "tampa_de_tras", cap)
    pts = [
        (x0 - 1.6, 9.4 * math.cos(a), 9.4 * math.sin(a))
        for a in (math.radians(60 * k + 30) for k in range(6))
    ]
    screws(m, "parafuso_da_tampa_de_tras", M2.scale(0.8), pts, (-1, 0, 0))

    octagon = bd.RegularPolygon(r, 8, major_radius=False, rotation=22.5)
    flange = slab_x(octagon, 0.5, 5.2)
    flange = bd.chamfer(
        flange.edges().filter_by(bd.GeomType.LINE).filter_by(bd.Axis.X, reverse=True), 0.6
    )
    m.add("aluminio", "flange_octogonal", flange)
    m.add("borracha", "vedacao_da_cabeca", rod("x", 17.0, 5.2, 6.0))
    ring = turned(
        [
            (9.6, 6.0),
            (r - 0.2, 6.0),
            (r - 0.2, x1 - 1.0),
            (r - 1.2, x1),
            (16.3, x1),
            (16.3, x1 - 1.2),
            (10.6, x1 - 1.2),
            (10.6, x1),
            (9.6, x1),
        ]
    )
    along_x = bd.Plane((0, 0, 0), x_dir=(0, 1, 0), z_dir=(1, 0, 0)).location
    m.add("aluminio", "anel_da_frente", along_x * ring)
    m.add(
        "plastico_preto",
        "placa_dos_leds",
        along_x * turned([(10.6, 10.8), (16.3, 10.8), (16.3, 11.0), (10.6, 11.0)]),
    )
    count = 16
    for k in range(count):
        a = math.radians(360 / count * k)
        led = bd.extrude(bd.Circle(1.9), 1.2)
        led = bd.fillet(led.edges().group_by(bd.Axis.Z)[-1], 0.6).solid()
        spot = (10.9, 13.45 * math.cos(a), 13.45 * math.sin(a))
        m.add("led", "led", led.moved(at(spot, (1, 0, 0))))
    barrel = turned(
        [(7.4, 6), (9.6, 6), (9.6, x1 + 1.2), (9.1, x1 + 1.7), (8.3, x1 + 1.7), (7.4, x1 + 0.4)]
    )
    m.add("aluminio_preto", "tubo_da_lente", along_x * barrel)
    m.add(
        "plastico_preto",
        "iris",
        along_x * turned([(3.2, 9.0), (7.4, 11.2), (7.4, 9.4), (3.2, 8.2)]),
    )
    m.add(
        "aco", "aro_da_iris", along_x * turned([(4.9, 10.5), (5.5, 10.7), (5.5, 11.0), (4.9, 10.8)])
    )
    m.add("vidro", "lente_interna", along_x * rod("z", 3.4, 7.4, 8.4))
    # Calota: raio 11, apoiada no tubo, topo a 2,2 mm da face fisica.
    dome = bd.Pos(0, 0, x1 + 2.2 - 11.0) * bd.Sphere(11.0)
    dome &= rod("z", 7.4, x1 - 0.6, x1 + 4)
    m.add("vidro", "lente", along_x * dome)

    # Sela que prende a cabeca no topo do mastro (topo do tubo em z = -15).
    saddle = block(-6.8, 0.5, -7, 7, -HEAD[2] / 2 - 2.6, -11, 0.8, "Y")
    m.add("aluminio", "sela", saddle - rod("z", MAST_R + 0.05, -20, -HEAD[2] / 2))
    for s in (1, -1):
        screws(m, "parafuso_da_sela", M2, [(-3.2, s * 7, -14.2)], (0, s, 0))
    return m


# --- Conferencia -------------------------------------------------------------------


def check_layout(robot) -> None:
    """As cotas repetidas neste arquivo tem que ser as do robo.yaml."""
    bodies = {b.name: b for b in robot.bodies}
    mm = 1000.0
    pairs = [
        ("chassi.size", [mm * v for v in bodies["chassi"].geometry.size], BOX),
        ("chassi.xyz", [mm * v for v in bodies["chassi"].pose.xyz], (0, 0, BOX_Z)),
        ("mastro.raio", [mm * bodies["mastro"].geometry.radius], (MAST_R,)),
        ("mastro.comprimento", [mm * bodies["mastro"].geometry.length], (MAST_L,)),
        ("mastro.xyz", [mm * v for v in bodies["mastro"].pose.xyz], (88, 0, 83.5)),
        ("cabeca_camera.size", [mm * v for v in bodies["cabeca_camera"].geometry.size], HEAD),
        ("cabeca_camera.xyz", [mm * v for v in bodies["cabeca_camera"].pose.xyz], (88, 0, 116)),
    ]
    for name, sx, sy in (("de", 1, 1), ("dd", 1, -1), ("te", -1, 1), ("td", -1, -1)):
        w = bodies[f"roda_{name}"]
        pairs.append((f"roda_{name}.raio", [mm * w.geometry.radius], (WHEEL_R,)))
        pairs.append((f"roda_{name}.largura", [mm * w.geometry.length], (WHEEL_W,)))
        where = (sx * AXLE_X, sy * WHEEL_Y, AXLE_Z)
        pairs.append((f"roda_{name}.xyz", [mm * v for v in w.pose.xyz], where))
    for what, found, expected in pairs:
        if any(abs(a - b) > 1e-6 for a, b in zip(found, expected, strict=True)):
            raise ValueError(f"{what} mudou no robo.yaml ({found}); ajuste o desenho ({expected})")


def body_location(pose) -> bd.Location:
    rot = rotation_from_rpy(pose.rpy)
    plane = bd.Plane(
        origin=tuple(1000 * v for v in pose.xyz), x_dir=tuple(rot[:, 0]), z_dir=tuple(rot[:, 2])
    )
    return plane.location


def mounted_parts(robot) -> dict[str, list]:
    """Corpos de reserva (envelope) das pecas montadas, no referencial do robo, em mm."""
    library = load_library(ROOT / "parts").parts
    found: dict[str, list] = {}
    for mount in robot.mounts:
        shapes = []
        for s in library[mount.part].envelope:
            if s.at.unit != "mm":
                raise ValueError(f"{mount.part}: envelope fora de mm")
            if s.shape == "box":
                size = [1000 * q.si for q in (s.size_x, s.size_y, s.size_z)]
            else:
                size = [1000 * s.diameter.si / 2, 1000 * s.length.si]
            low = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
            solid = bd.Box(*size, align=low) if s.shape == "box" else bd.Cylinder(*size, align=low)
            shapes.append(body_location(mount.pose) * bd.Pos(*s.at.xyz) * solid)
        found[mount.name] = shapes
    return found


def check_mounts(robot, models: list[Model]) -> None:
    """Nenhum solido do desenho ocupa o lugar de uma peca montada."""
    poses = {b.name: body_location(b.pose) for b in robot.bodies}
    problems = []
    parts = [(n, s, s.bounding_box()) for n, shapes in mounted_parts(robot).items() for s in shapes]
    for model in models:
        for item in model.items:
            placed = item.moved(poses[model.name])
            box = placed.bounding_box()
            for name, part, pbox in parts:
                if any(
                    getattr(box.min, c) >= getattr(pbox.max, c)
                    or getattr(box.max, c) <= getattr(pbox.min, c)
                    for c in "XYZ"
                ):
                    continue
                common = placed & part
                volume = sum(s.volume for s in common.solids()) if common else 0.0
                if volume > MAX_OVERLAP_MM3:
                    problems.append(f"{model.name}/{item.label} x {name}: {volume:.1f} mm3")
    if problems:
        raise ValueError("desenho por cima de peça montada:\n" + "\n".join(problems))
    print("sem interferência com motores, driver e bateria")


def main() -> None:
    robot = load_robot(HERE.parent / "robo.yaml")
    check_layout(robot)
    models = [
        chassis(),
        idler_wheel("roda_de", 1),
        idler_wheel("roda_dd", -1),
        drive_wheel("roda_te", 1),
        drive_wheel("roda_td", -1),
        mast(),
        camera_head(),
    ]
    check_mounts(robot, models)
    for model in models:
        model.write(angular=0.2 if model.name.startswith("roda") else 0.3)


if __name__ == "__main__":
    main()
