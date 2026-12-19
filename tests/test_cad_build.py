"""Kernel da oficina: a arvore de features contra formulas analiticas.

Todas as pecas daqui sao ficticias. O material e o ficticio de tests/fixtures/parts
com a densidade trocada para um valor nao trivial (RHO), tambem ficticio: com a
densidade 1 kg/m^3 do arquivo, um teste de massa passaria mesmo se a densidade
fosse ignorada.

Sem o extra `cad` os testes sao pulados; com BANCADA_CAD_REQUIRED=1 a falta do
extra vira falha (mesmo padrao de tests/test_cad_install.py).
"""

import math
import os
from pathlib import Path

import numpy as np
import pytest

from bancada.cad import FeatureError, MaterialError, PecaDoc, build, build_solid, load_peca
from bancada.cad.build import TAP_DRILL_MM, CadError
from bancada.parts import load_library
from tests.test_parts import FIXTURES as PART_FIXTURES

if os.environ.get("BANCADA_CAD_REQUIRED") == "1":
    import build123d as bd
else:
    # exc_type=ImportError: no Windows, com o ambiente num caminho longo, o kernel
    # esta instalado mas a DLL nao carrega.
    bd = pytest.importorskip("build123d", exc_type=ImportError)

CAD_FIXTURES = Path(__file__).parent / "fixtures" / "cad"
MATERIAL = "teste.material-ficticio"
RHO = 1240.0  # kg/m^3, ficticio
MM = 1e-3
MM3 = 1e-9

# Cotas dos casos de teste, em mm.
A, B, C = 40.0, 30.0, 10.0
R = 3.0


def library(density: float = RHO) -> dict:
    lib = dict(load_library(PART_FIXTURES).parts)
    mat = lib[MATERIAL]
    lib[MATERIAL] = mat.model_copy(
        update={"density": mat.density.model_copy(update={"value": density})}
    )
    return lib


def make_doc(features: list[dict], params: dict | None = None) -> PecaDoc:
    return PecaDoc.model_validate(
        {"name": "teste", "material": MATERIAL, "params": params or {}, "features": features}
    )


def rect(w, h, center=None, plane="XY", sid="base", **extra) -> dict:
    ent = {"w": w, "h": h}
    if center:
        ent["center"] = center
    return {"id": sid, "op": "esboco", "plane": plane, "entities": [{"retangulo": ent}], **extra}


def circle(d, center=None, plane="XY", sid="base", **extra) -> dict:
    ent = {"d": d}
    if center:
        ent["center"] = center
    return {"id": sid, "op": "esboco", "plane": plane, "entities": [{"circulo": ent}], **extra}


def extrude(sketch="base", distance="c", fid="corpo", **extra) -> dict:
    return {"id": fid, "op": "extrudar", "sketch": sketch, "distance": distance, **extra}


BOX_PARAMS = {"a": f"{A} mm", "b": f"{B} mm", "c": f"{C} mm"}
# Caixa A x B x C centrada em X e Y, de Z = 0 a Z = C.
BOX = [rect("a", "b"), extrude()]


def volume_mm3(features: list[dict], params: dict | None = None) -> float:
    return build_solid(make_doc(features, params or BOX_PARAMS)).solid.volume


def box_inertia(m: float, a: float, b: float, c: float) -> np.ndarray:
    """Paralelepipedo homogeneo, no centro de massa: Ixx = m (b^2 + c^2) / 12 e
    analogos (integral direta de y^2 + z^2 sobre a caixa)."""
    return np.diag([m * (b**2 + c**2) / 12, m * (a**2 + c**2) / 12, m * (a**2 + b**2) / 12])


def cylinder_inertia(m: float, r: float, h: float) -> np.ndarray:
    """Cilindro macico de eixo Z, no centro de massa: Izz = m r^2 / 2;
    Ixx = Iyy = m (3 r^2 + h^2) / 12."""
    t = m * (3 * r**2 + h**2) / 12
    return np.diag([t, t, m * r**2 / 2])


def shift(m: float, d) -> np.ndarray:
    """Teorema dos eixos paralelos (Steiner) em forma de tensor: levar o tensor do
    centro de massa para um ponto a distancia d soma m (|d|^2 I - d d^T)."""
    d = np.asarray(d, dtype=float)
    return m * (d @ d * np.eye(3) - np.outer(d, d))


# --- Caixa, cilindro e caixa com furo: volume, massa e inercia --------------------


def test_box_volume_mass_and_inertia():
    r = build(make_doc(BOX, BOX_PARAMS), library())
    v = A * B * C * MM3  # V = a b c
    assert r.volume == pytest.approx(v, rel=1e-9)
    assert r.mass == pytest.approx(RHO * v, rel=1e-9)
    assert r.center_of_mass == pytest.approx((0.0, 0.0, C / 2 * MM), abs=1e-12)
    expected = box_inertia(RHO * v, A * MM, B * MM, C * MM)
    assert np.allclose(r.inertia, expected, rtol=1e-9, atol=1e-9 * expected.max())
    assert r.bounding_box[0] == pytest.approx((-A / 2 * MM, -B / 2 * MM, 0.0), abs=1e-12)
    assert r.bounding_box[1] == pytest.approx((A / 2 * MM, B / 2 * MM, C * MM), abs=1e-12)
    assert r.density == RHO
    assert r.material_id == MATERIAL
    assert r.density_confidence == "datasheet"
    assert r.material_review_status == "nao_revisado"


def test_density_is_actually_used():
    doc = make_doc(BOX, BOX_PARAMS)
    light, heavy = build(doc, library(500.0)), build(doc, library(2000.0))
    assert heavy.mass == pytest.approx(4 * light.mass, rel=1e-12)
    assert np.allclose(heavy.inertia, 4 * np.array(light.inertia), rtol=1e-12)
    assert heavy.volume == light.volume


def test_cylinder_volume_mass_and_inertia():
    h = 25.0
    doc = make_doc([circle("2 * r"), extrude(distance="h")], {"r": f"{R} mm", "h": f"{h} mm"})
    r = build(doc, library())
    v = math.pi * R**2 * h * MM3  # V = pi r^2 h
    assert r.volume == pytest.approx(v, rel=1e-9)
    assert r.mass == pytest.approx(RHO * v, rel=1e-9)
    assert r.center_of_mass == pytest.approx((0.0, 0.0, h / 2 * MM), abs=1e-12)
    expected = cylinder_inertia(RHO * v, R * MM, h * MM)
    assert np.allclose(r.inertia, expected, rtol=1e-7, atol=1e-9 * expected.max())


def _box_with_hole(x0: float, y0: float):
    hole = {
        "id": "furo",
        "op": "furo",
        "on": {"face_de": "corpo", "direcao": "+Z"},
        "at": [f"{x0} mm", f"{y0} mm"],
        "kind": "passante",
        "d": f"{2 * R} mm",
    }
    return build(make_doc([*BOX, hole], BOX_PARAMS), library())


def _box_with_hole_expected(x0: float, y0: float):
    """Caixa menos cilindro, por composicao de corpos (massa negativa para o furo).

    O = centro da caixa. O furo e um cilindro de eixo Z com centro em O + d,
    d = (x0, y0, 0).
    1. Inercia do furo em O: I_cil + m_f (|d|^2 I - d d^T)  (eixos paralelos).
    2. Inercia do solido em O: I_caixa - (1).
    3. Centro de massa do solido: rc = -m_f d / (m_c - m_f), medido a partir de O.
    4. Inercia no centro de massa: (2) - M (|rc|^2 I - rc rc^T)  (eixos paralelos
       ao contrario, de O para o centro de massa).
    """
    a, b, c, r = A * MM, B * MM, C * MM, R * MM
    d = np.array([x0 * MM, y0 * MM, 0.0])
    m_box = RHO * a * b * c
    m_hole = RHO * math.pi * r**2 * c
    m = m_box - m_hole
    rc = -m_hole * d / m
    at_o = box_inertia(m_box, a, b, c) - (cylinder_inertia(m_hole, r, c) + shift(m_hole, d))
    inertia = at_o - shift(m, rc)
    com = rc + np.array([0.0, 0.0, c / 2])
    return m, com, inertia


def test_box_with_centered_through_hole():
    r = _box_with_hole(0.0, 0.0)
    m, com, inertia = _box_with_hole_expected(0.0, 0.0)
    assert r.volume == pytest.approx((A * B * C - math.pi * R**2 * C) * MM3, rel=1e-9)
    assert r.mass == pytest.approx(m, rel=1e-9)
    assert np.allclose(r.center_of_mass, com, atol=1e-12)
    assert np.allclose(r.inertia, inertia, rtol=1e-6, atol=1e-9 * inertia.max())


def test_box_with_off_center_hole_uses_parallel_axes():
    x0, y0 = 10.0, 5.0
    r = _box_with_hole(x0, y0)
    m, com, inertia = _box_with_hole_expected(x0, y0)
    assert r.mass == pytest.approx(m, rel=1e-9)
    assert np.allclose(r.center_of_mass, com, atol=1e-12)
    # O centro de massa foge do furo: x e y negativos.
    assert r.center_of_mass[0] < 0 and r.center_of_mass[1] < 0
    got = np.array(r.inertia)
    assert np.allclose(got, inertia, rtol=1e-6, atol=1e-9 * inertia.max())
    # O termo fora da diagonal existe, e positivo (Ixy = -integral de x y dm, e a
    # massa retirada esta no quadrante x > 0, y > 0), e nao e ruido.
    assert got[0, 1] > 1e-3 * got[0, 0]
    assert got[0, 1] == pytest.approx(inertia[0, 1], rel=1e-6)
    # Sem o termo de eixos paralelos a conta nao fecha: o teste distingue.
    centered = _box_with_hole_expected(0.0, 0.0)[2]
    assert not np.allclose(got, centered, rtol=1e-3, atol=1e-9 * inertia.max())


# --- Parametros ---------------------------------------------------------------------


def test_changing_a_named_param_rebuilds():
    doc = make_doc(BOX, BOX_PARAMS)
    v1 = build(doc, library()).volume
    r2 = build(doc, library(), params={"c": "25 mm"})
    # V = a b c: so c mudou, de 10 para 25 mm.
    assert r2.volume == pytest.approx(v1 * 25.0 / C, rel=1e-9)
    assert r2.volume == pytest.approx(A * B * 25.0 * MM3, rel=1e-9)
    by_name = {p.name: p for p in r2.params}
    assert by_name["c"].si == pytest.approx(0.025)
    assert by_name["c"].text == "25 mm"
    assert by_name["c"].kind == "comprimento"
    assert by_name["a"].expression == f"{A} mm"


def test_param_depending_on_param():
    params = {"a": "2 * b", "b": "15 mm", "c": "b / 3"}
    assert volume_mm3(BOX, params) == pytest.approx(30.0 * 15.0 * 5.0, rel=1e-9)


def test_unknown_param_override_is_refused():
    with pytest.raises(CadError, match="parâmetro desconhecido: 'z'"):
        build(make_doc(BOX, BOX_PARAMS), library(), params={"z": "1 mm"})


def test_architecture_example_builds():
    """O exemplo da secao 21: placa 45 x 50 x 4 mm com 6 furos de 3,2 mm.
    V = l w e - 6 pi (d/2)^2 e."""
    r = build(load_peca(CAD_FIXTURES / "suporte_ficticio.peca.yaml"), library())
    expected = 45.0 * 50.0 * 4.0 - 6 * math.pi * 1.6**2 * 4.0
    assert r.volume == pytest.approx(expected * MM3, rel=1e-9)
    assert [f.id for f in r.features] == ["base", "corpo", "furos"]
    assert r.features[0].volume is None
    assert r.features[1].volume == pytest.approx(45.0 * 50.0 * 4.0 * MM3, rel=1e-9)
    assert r.mounts[0].name == "flange"
    assert r.warnings == ()
    assert r.kernel_version == bd.__version__


# --- Esboco ---------------------------------------------------------------------------


def test_sketch_from_lines_and_arc():
    """Retangulo 10 x 5 com meio disco de raio 5 em cima: A = 50 + pi 25 / 2."""
    ents = [
        {"linha": {"start": ["0 mm", "0 mm"], "end": ["10 mm", "0 mm"]}},
        {"linha": {"start": ["10 mm", "0 mm"], "end": ["10 mm", "5 mm"]}},
        {
            "arco": {
                "start": ["10 mm", "5 mm"],
                "through": ["5 mm", "10 mm"],
                "end": ["0 mm", "5 mm"],
            }
        },
        {"linha": {"start": ["0 mm", "5 mm"], "end": ["0 mm", "0 mm"]}},
    ]
    sketch = {"id": "base", "op": "esboco", "plane": "XY", "entities": ents}
    v = volume_mm3([sketch, extrude(distance="4 mm")])
    assert v == pytest.approx((50.0 + math.pi * 25.0 / 2) * 4.0, rel=1e-9)


def test_contour_drawn_clockwise_extrudes_the_same_way():
    """O mesmo triangulo desenhado nos dois sentidos: a extrusao anda sempre na
    normal do plano (+Z), nao na normal que o sentido do desenho daria.
    Triangulo de catetos 10 e 8: A = 40; centroide em (10/3, 8/3)."""
    p0, p1, p2 = ["0 mm", "0 mm"], ["10 mm", "0 mm"], ["0 mm", "8 mm"]
    for a, b, c in ((p0, p1, p2), (p0, p2, p1)):
        ents = [
            {"linha": {"start": a, "end": b}},
            {"linha": {"start": b, "end": c}},
            {"linha": {"start": c, "end": a}},
        ]
        sketch = {"id": "base", "op": "esboco", "plane": "XY", "entities": ents}
        solid = build_solid(make_doc([sketch, extrude(distance="6 mm")])).solid
        assert solid.volume == pytest.approx(40.0 * 6.0, rel=1e-9)
        com = solid.center(bd.CenterOf.MASS)
        assert tuple(com) == pytest.approx((10 / 3, 8 / 3, 3.0), abs=1e-9)


def test_open_contour_names_the_feature():
    ents = [
        {"linha": {"start": ["0 mm", "0 mm"], "end": ["10 mm", "0 mm"]}},
        {"linha": {"start": ["10 mm", "0 mm"], "end": ["10 mm", "5 mm"]}},
    ]
    sketch = {"id": "aberto", "op": "esboco", "plane": "XY", "entities": ents}
    with pytest.raises(FeatureError, match="o contorno não fecha") as exc:
        build_solid(make_doc([sketch, extrude(sketch="aberto", distance="4 mm")]))
    assert exc.value.feature_id == "aberto"


def test_sketch_subtract_mode_makes_a_ring():
    """Anel: A = pi (R^2 - r^2)."""
    ents = [{"circulo": {"d": "20 mm"}}, {"circulo": {"d": "12 mm", "mode": "subtrair"}}]
    sketch = {"id": "base", "op": "esboco", "plane": "XY", "entities": ents}
    v = volume_mm3([sketch, extrude(distance="5 mm")])
    assert v == pytest.approx(math.pi * (10.0**2 - 6.0**2) * 5.0, rel=1e-9)


@pytest.mark.parametrize(
    ("plane", "axis", "sign"),
    [("XY", 2, 1.0), ("XZ", 1, -1.0), ("YZ", 0, 1.0)],
)
def test_named_planes_extrude_along_their_normal(plane, axis, sign):
    """Tabela de planos em build.py: XY anda em +Z, XZ em -Y, YZ em +X."""
    r = build(make_doc([rect("8 mm", "6 mm", plane=plane), extrude(distance="10 mm")]), library())
    expected = [0.0, 0.0, 0.0]
    expected[axis] = sign * 5.0 * MM
    assert r.center_of_mass == pytest.approx(expected, abs=1e-12)
    assert r.volume == pytest.approx(8.0 * 6.0 * 10.0 * MM3, rel=1e-9)


def test_sketch_2d_axes_on_named_planes():
    """Retangulo deslocado de (3, 2) mm no plano: no XZ, x2d = +X e y2d = +Z; no YZ,
    x2d = +Y e y2d = +Z."""
    for plane, expected in (("XZ", (3.0, -5.0, 2.0)), ("YZ", (5.0, 3.0, 2.0))):
        sketch = rect("4 mm", "2 mm", center=["3 mm", "2 mm"], plane=plane)
        r = build(make_doc([sketch, extrude(distance="10 mm")]), library())
        assert r.center_of_mass == pytest.approx([c * MM for c in expected], abs=1e-12)


def test_sketch_offset_moves_the_plane():
    r = build(make_doc([rect("4 mm", "4 mm", offset="7 mm"), extrude(distance="2 mm")]), library())
    assert r.center_of_mass == pytest.approx((0.0, 0.0, 8.0 * MM), abs=1e-12)


# --- Extrudar e revolucionar ---------------------------------------------------------


def test_extrude_reverse_and_symmetric():
    doc = make_doc([rect("a", "b"), extrude(reverse=True)], BOX_PARAMS)
    r = build(doc, library())
    assert r.volume == pytest.approx(A * B * C * MM3, rel=1e-9)
    assert r.center_of_mass[2] == pytest.approx(-C / 2 * MM, abs=1e-12)
    doc = make_doc([rect("a", "b"), extrude(symmetric=True)], BOX_PARAMS)
    r = build(doc, library())
    # symmetric: distance para cada lado, espessura total 2 c.
    assert r.volume == pytest.approx(A * B * 2 * C * MM3, rel=1e-9)
    assert r.center_of_mass[2] == pytest.approx(0.0, abs=1e-12)


def test_sketch_on_face_and_union():
    """Pino de diametro 6 e altura 8 sobre a face +Z da caixa, em (5, -4) mm da face.
    V = a b c + pi r^2 h; o centro de massa confere a posicao do pino."""
    pin_sketch = circle(
        "6 mm", center=["5 mm", "-4 mm"], plane={"face_de": "corpo", "direcao": "+Z"}, sid="s2"
    )
    features = [
        *BOX,
        pin_sketch,
        extrude(sketch="s2", distance="8 mm", fid="pino"),
        {"id": "tudo", "op": "uniao", "of": ["corpo", "pino"]},
    ]
    r = build(make_doc(features, BOX_PARAMS), library())
    v_box, v_pin = A * B * C, math.pi * 9.0 * 8.0
    assert r.volume == pytest.approx((v_box + v_pin) * MM3, rel=1e-9)
    com = (np.array([0.0, 0.0, C / 2]) * v_box + np.array([5.0, -4.0, C + 4.0]) * v_pin) / (
        v_box + v_pin
    )
    assert np.allclose(r.center_of_mass, com * MM, atol=1e-11)


def test_sketch_on_side_face_uses_the_documented_axes():
    """Face +X: x2d = +Y, y2d = +Z, origem no centroide da face (A/2, 0, C/2)."""
    side = circle(
        "4 mm", center=["6 mm", "2 mm"], plane={"face_de": "corpo", "direcao": "+X"}, sid="s2"
    )
    features = [*BOX, side, extrude(sketch="s2", distance="10 mm", fid="pino")]
    r = build_solid(make_doc(features, BOX_PARAMS))
    com = r.solid.center(bd.CenterOf.MASS)
    assert tuple(com) == pytest.approx((A / 2 + 5.0, 6.0, C / 2 + 2.0), abs=1e-9)


def test_revolve_full_and_partial():
    """Teorema de Pappus: V = angulo * R_c * A, com R_c a distancia do centroide do
    perfil ao eixo. Perfil 4 x 10 mm com centro a 8 mm do eixo."""
    profile = rect("4 mm", "10 mm", center=["8 mm", "0 mm"], plane="XZ")
    full = {"id": "anel", "op": "revolucionar", "sketch": "base", "axis": "Y"}
    assert volume_mm3([profile, full]) == pytest.approx(2 * math.pi * 8.0 * 40.0, rel=1e-9)
    quarter = {**full, "angle": "90 deg"}
    assert volume_mm3([profile, quarter]) == pytest.approx(math.pi / 2 * 8.0 * 40.0, rel=1e-9)


def test_partial_revolve_follows_the_right_hand_rule():
    """Perfil no plano XZ em x > 0, girado 90 graus em torno de y2d (= +Z): pela
    regra da mao direita vai de +X para +Y, entao o centro de massa fica no
    quadrante x > 0, y > 0. Centroide de um setor de anel de 90 graus fica na
    bissetriz: x = y."""
    profile = rect("4 mm", "10 mm", center=["8 mm", "0 mm"], plane="XZ")
    quarter = {"id": "q", "op": "revolucionar", "sketch": "base", "axis": "Y", "angle": "90 deg"}
    com = build_solid(make_doc([profile, quarter])).solid.center(bd.CenterOf.MASS)
    assert com.X > 1.0 and com.Y > 1.0
    assert com.X == pytest.approx(com.Y, rel=1e-9)


def test_revolve_profile_crossing_the_axis_fails_with_the_feature_id():
    profile = rect("10 mm", "10 mm", center=["2 mm", "0 mm"], plane="XZ")
    rev = {"id": "torto", "op": "revolucionar", "sketch": "base", "axis": "Y"}
    with pytest.raises(FeatureError, match="cruza o eixo de revolução") as exc:
        build_solid(make_doc([profile, rev]))
    assert exc.value.feature_id == "torto"
    # O mesmo perfil nao cruza o eixo X do esboco quando esta todo acima dele.
    above = rect("10 mm", "4 mm", center=["2 mm", "5 mm"], plane="XZ")
    rev_x = {"id": "ok", "op": "revolucionar", "sketch": "base", "axis": "X"}
    # Pappus: V = 2 pi * 5 * (10 * 4).
    v = build_solid(make_doc([above, rev_x])).solid.volume
    assert v == pytest.approx(2 * math.pi * 5.0 * 40.0, rel=1e-9)


def test_revolve_makes_a_cylinder_with_the_right_inertia():
    """Retangulo r x h encostado no eixo, no plano XZ, girado em torno de y2d (= Z)."""
    h = 20.0
    profile = rect(f"{R} mm", f"{h} mm", center=[f"{R / 2} mm", "0 mm"], plane="XZ")
    rev = {"id": "cil", "op": "revolucionar", "sketch": "base", "axis": "Y"}
    r = build(make_doc([profile, rev]), library())
    v = math.pi * R**2 * h * MM3
    assert r.volume == pytest.approx(v, rel=1e-9)
    expected = cylinder_inertia(RHO * v, R * MM, h * MM)
    assert np.allclose(r.inertia, expected, rtol=1e-7, atol=1e-9 * expected.max())


# --- Furos ----------------------------------------------------------------------------


def _hole(**fields) -> dict:
    return {"id": "furo", "op": "furo", "on": {"face_de": "corpo", "direcao": "+Z"}, **fields}


def test_blind_hole():
    """Furo cego de fundo plano: remove pi r^2 p."""
    v = volume_mm3([*BOX, _hole(kind="cego", d="6 mm", depth="4 mm")])
    assert A * B * C - v == pytest.approx(math.pi * 9.0 * 4.0, rel=1e-9)


def test_hole_from_the_bottom_face():
    hole = {
        **_hole(kind="cego", d="6 mm", depth="4 mm"),
        "on": {"face_de": "corpo", "direcao": "-Z"},
    }
    r = build(make_doc([*BOX, hole], BOX_PARAMS), library())
    assert A * B * C * MM3 - r.volume == pytest.approx(math.pi * 9.0 * 4.0 * MM3, rel=1e-9)
    # Material retirado embaixo: o centro de massa sobe.
    assert r.center_of_mass[2] > C / 2 * MM


def test_countersunk_hole():
    """Passante de raio r com escareado de 90 graus e raio maior R_h.

    Altura do cone: h = (R_h - r) / tan(45 graus) = R_h - r.
    Tronco de cone: V_t = pi h (R_h^2 + R_h r + r^2) / 3.
    Removido: pi r^2 c + V_t - pi r^2 h (o cilindro ja ocupava o miolo do cone).
    """
    r, rh = 1.6, 3.0
    h = rh - r
    v = volume_mm3([*BOX, _hole(kind="escareado", d="3.2 mm", head_d="6 mm")])
    frustum = math.pi * h * (rh**2 + rh * r + r**2) / 3
    removed = math.pi * r**2 * C + frustum - math.pi * r**2 * h
    assert A * B * C - v == pytest.approx(removed, rel=1e-9)


def test_tapped_hole_uses_the_drill_table():
    """Rosca M3: furo liso no diametro da broca da tabela (a rosca nao e modelada)."""
    v = volume_mm3([*BOX, _hole(kind="rosca", thread="M3")])
    drill = TAP_DRILL_MM["M3"]
    assert drill == 2.5
    assert A * B * C - v == pytest.approx(math.pi * (drill / 2) ** 2 * C, rel=1e-9)


def test_thread_outside_the_table_is_refused():
    with pytest.raises(FeatureError, match="fora da tabela") as exc:
        volume_mm3([*BOX, _hole(kind="rosca", thread="M7")])
    assert exc.value.feature_id == "furo"


@pytest.mark.parametrize("n", [1, 3, 6])
def test_circular_hole_pattern_removes_n_times_one(n):
    one = A * B * C - volume_mm3([*BOX, _hole(kind="passante", d="3 mm", at=["8 mm", "0 mm"])])
    pattern = {"circular": {"n": n, "d": "16 mm"}}
    many = A * B * C - volume_mm3([*BOX, _hole(kind="passante", d="3 mm", pattern=pattern)])
    assert one == pytest.approx(math.pi * 1.5**2 * C, rel=1e-9)
    assert many == pytest.approx(n * one, rel=1e-9)


def test_circular_pattern_first_hole_is_on_plus_x():
    """Um furo so, no circulo de diametro 16: fica em x = +8 da face, e o centro de
    massa vai para x negativo. Com start = 90 graus, vai para y negativo."""
    pattern = {"circular": {"n": 1, "d": "16 mm"}}
    r = build(
        make_doc([*BOX, _hole(kind="passante", d="3 mm", pattern=pattern)], BOX_PARAMS), library()
    )
    assert r.center_of_mass[0] < -1e-6 and abs(r.center_of_mass[1]) < 1e-12
    pattern = {"circular": {"n": 1, "d": "16 mm", "start": "90 deg"}}
    r = build(
        make_doc([*BOX, _hole(kind="passante", d="3 mm", pattern=pattern)], BOX_PARAMS), library()
    )
    assert r.center_of_mass[1] < -1e-6 and abs(r.center_of_mass[0]) < 1e-9


def test_linear_hole_pattern_removes_n_times_one():
    pattern = {"linear": {"n": 4, "step": ["8 mm", "0 mm"]}}
    hole = _hole(kind="passante", d="3 mm", at=["-12 mm", "5 mm"], pattern=pattern)
    removed = A * B * C - volume_mm3([*BOX, hole])
    assert removed == pytest.approx(4 * math.pi * 1.5**2 * C, rel=1e-9)


def test_hole_outside_the_body_fails_with_the_feature_id():
    with pytest.raises(FeatureError, match="não remove material") as exc:
        volume_mm3([*BOX, _hole(kind="passante", d="3 mm", at=["100 mm", "0 mm"])])
    assert exc.value.feature_id == "furo"


# --- Filete, chanfro e as regras de selecao ---------------------------------------------


def test_fillet_on_edges_parallel_to_an_axis():
    """Aresta reta de 90 graus, raio r, comprimento L: o filete tira o quadrado
    r x r menos o quarto de circulo, (1 - pi/4) r^2 L. As 4 arestas paralelas a Z
    nao se encontram, entao soma simples."""
    r = 2.0
    fillet = {
        "id": "arred",
        "op": "filete",
        "target": "corpo",
        "edges": {"paralelas_a": "Z"},
        "r": "2 mm",
    }
    removed = A * B * C - volume_mm3([*BOX, fillet])
    assert removed == pytest.approx(4 * (1 - math.pi / 4) * r**2 * C, rel=1e-9)


def test_chamfer_on_edges_parallel_to_an_axis():
    """Chanfro de cateto c numa aresta reta de 90 graus: prisma triangular,
    c^2 / 2 * L. As 4 arestas paralelas a X tem comprimento A."""
    c = 1.5
    chamfer = {
        "id": "ch",
        "op": "chanfro",
        "target": "corpo",
        "edges": {"paralelas_a": "X"},
        "c": "1.5 mm",
    }
    removed = A * B * C - volume_mm3([*BOX, chamfer])
    assert removed == pytest.approx(4 * c**2 / 2 * A, rel=1e-9)


def test_chamfer_all_edges_is_bounded():
    """Todas as 12 arestas: os prismas se sobrepoem nos cantos, entao o removido e
    menor que a soma dos 12 prismas inteiros (c^2 / 2 * L cada) e maior que a soma
    dos prismas encurtados de c em cada ponta (a parte de cada um que nenhum outro
    alcanca)."""
    c = 1.0
    chamfer = {"id": "ch", "op": "chanfro", "target": "corpo", "edges": "todas", "c": "1 mm"}
    removed = A * B * C - volume_mm3([*BOX, chamfer])
    total_length = 4 * (A + B + C)
    assert removed < c**2 / 2 * total_length
    assert removed > c**2 / 2 * (total_length - 12 * 2 * c)


def test_chamfer_edges_of_a_face():
    """da_face +Z: as 4 arestas do contorno da face de cima. Mesmos limites do teste
    anterior, com perimetro 2 (A + B) e 4 cantos."""
    c = 1.0
    chamfer = {
        "id": "ch",
        "op": "chanfro",
        "target": "corpo",
        "edges": {"da_face": "+Z"},
        "c": "1 mm",
    }
    r = build(make_doc([*BOX, chamfer], BOX_PARAMS), library())
    removed = A * B * C - r.volume / MM3
    assert removed < c**2 / 2 * 2 * (A + B)
    assert removed > c**2 / 2 * (2 * (A + B) - 4 * 2 * c)
    # Material retirado em cima: o centro de massa desce.
    assert r.center_of_mass[2] < C / 2 * MM


def test_rules_combine_with_and():
    """da_face +Z e paralelas_a X: so as 2 arestas de cima paralelas a X."""
    c = 1.0
    rule = {"da_face": "+Z", "paralelas_a": "X"}
    chamfer = {"id": "ch", "op": "chanfro", "target": "corpo", "edges": rule, "c": "1 mm"}
    removed = A * B * C - volume_mm3([*BOX, chamfer])
    assert removed == pytest.approx(2 * c**2 / 2 * A, rel=1e-9)


def test_chamfer_edges_created_by_a_feature():
    """`de: furo`: as arestas que o furo criou sao os dois circulos de raio r, em
    cima e embaixo. Chanfro de cateto c num canto de 90 graus em volta de um furo:
    triangulo de catetos c girado em torno do eixo do furo. Por Pappus,
    V = 2 pi (r + c/3) c^2 / 2 por circulo (o centroide do triangulo fica a c/3 da
    parede do furo)."""
    r, c = 3.0, 1.0
    hole = _hole(kind="passante", d="6 mm")
    chamfer = {"id": "ch", "op": "chanfro", "target": "furo", "edges": {"de": "furo"}, "c": "1 mm"}
    with_hole = volume_mm3([*BOX, hole])
    removed = with_hole - volume_mm3([*BOX, hole, chamfer])
    assert removed == pytest.approx(2 * 2 * math.pi * (r + c / 3) * c**2 / 2, rel=1e-6)


def test_rule_that_selects_nothing_fails_with_the_feature_id():
    cyl = [circle("10 mm"), extrude(distance="5 mm")]
    fillet = {
        "id": "arred",
        "op": "filete",
        "target": "corpo",
        "edges": {"paralelas_a": "X"},
        "r": "1 mm",
    }
    with pytest.raises(FeatureError, match="não seleciona nenhuma aresta") as exc:
        volume_mm3([*cyl, fillet])
    assert exc.value.feature_id == "arred"


def test_invalid_feature_returns_its_id():
    """Raio de filete maior que a peca: o kernel recusa, e o erro diz qual feature."""
    ok = {
        "id": "ch",
        "op": "chanfro",
        "target": "corpo",
        "edges": {"paralelas_a": "Z"},
        "c": "1 mm",
    }
    bad = {"id": "arred_grande", "op": "filete", "target": "ch", "edges": "todas", "r": "50 mm"}
    with pytest.raises(FeatureError) as exc:
        volume_mm3([*BOX, ok, bad])
    assert exc.value.feature_id == "arred_grande"
    assert "arred_grande" in str(exc.value)
    assert "filete" in exc.value.reason


def test_expression_error_in_a_feature_returns_its_id():
    with pytest.raises(FeatureError, match="distance: esperava comprimento") as exc:
        volume_mm3([rect("a", "b"), extrude(distance="5")])
    assert exc.value.feature_id == "corpo"
    with pytest.raises(FeatureError, match="nome desconhecido 'altura'") as exc:
        volume_mm3([rect("a", "altura"), extrude()])
    assert exc.value.feature_id == "base"
    with pytest.raises(FeatureError, match="maior que zero") as exc:
        volume_mm3([rect("a", "b"), extrude(distance="0 mm")])
    assert exc.value.feature_id == "corpo"


# --- Casca, padroes, uniao e subtracao --------------------------------------------------


def test_shell_open_on_top():
    """Parede t para dentro, aberta em +Z: sobra a caixa menos o vazio
    (a - 2t)(b - 2t)(c - t)."""
    t = 2.0
    shell = {"id": "oco", "op": "casca", "target": "corpo", "thickness": "2 mm", "open": ["+Z"]}
    v = volume_mm3([*BOX, shell])
    assert v == pytest.approx(A * B * C - (A - 2 * t) * (B - 2 * t) * (C - t), rel=1e-9)


def test_shell_closed():
    """Sem abertura: vazio (a - 2t)(b - 2t)(c - 2t)."""
    t = 2.0
    shell = {"id": "oco", "op": "casca", "target": "corpo", "thickness": "2 mm"}
    v = volume_mm3([*BOX, shell])
    assert v == pytest.approx(A * B * C - (A - 2 * t) * (B - 2 * t) * (C - 2 * t), rel=1e-9)


PIN = [
    circle("4 mm", center=["-12 mm", "0 mm"], sid="s_pino"),
    extrude(sketch="s_pino", distance="20 mm", fid="pino", symmetric=True),
]
V_PIN_IN_BOX = math.pi * 2.0**2 * C  # o trecho do pino que fica dentro da caixa


def test_linear_pattern_of_a_solid():
    """4 pinos separados de 8 mm (diametro 4): nao se tocam, V = 4 V_pino."""
    pattern = {
        "id": "pinos",
        "op": "padrao_linear",
        "of": "pino",
        "n": 4,
        "step": ["8 mm", "0 mm", "0 mm"],
    }
    r = build_solid(make_doc([*PIN, pattern]))
    assert r.solid.volume == pytest.approx(4 * math.pi * 4.0 * 40.0, rel=1e-9)
    assert len(r.solid.solids()) == 4
    assert any("4 sólidos soltos" in w for w in r.warnings)


def test_linear_pattern_subtracted_removes_n_times_one():
    """Padrao linear de ferramentas subtraido da caixa: N furos tiram N vezes um."""
    one = {"id": "final", "op": "subtracao", "target": "corpo", "tools": ["pino"]}
    removed_one = A * B * C - volume_mm3([*BOX, *PIN, one])
    pattern = {
        "id": "pinos",
        "op": "padrao_linear",
        "of": "pino",
        "n": 4,
        "step": ["8 mm", "0 mm", "0 mm"],
    }
    many = {"id": "final", "op": "subtracao", "target": "corpo", "tools": ["pinos"]}
    removed_many = A * B * C - volume_mm3([*BOX, *PIN, pattern, many])
    assert removed_one == pytest.approx(V_PIN_IN_BOX, rel=1e-9)
    assert removed_many == pytest.approx(4 * removed_one, rel=1e-9)


def test_circular_pattern_subtracted_removes_n_times_one():
    """6 ferramentas a 12 mm do eixo Z, uma a cada 60 graus."""
    pattern = {"id": "pinos", "op": "padrao_circular", "of": "pino", "n": 6, "axis": "Z"}
    cut = {"id": "final", "op": "subtracao", "target": "corpo", "tools": ["pinos"]}
    r = build(make_doc([*BOX, *PIN, pattern, cut], BOX_PARAMS), library())
    removed = A * B * C * MM3 - r.volume
    assert removed == pytest.approx(6 * V_PIN_IN_BOX * MM3, rel=1e-9)
    # Padrao simetrico em torno de Z: o centro de massa continua no eixo.
    assert r.center_of_mass[:2] == pytest.approx((0.0, 0.0), abs=1e-11)


def test_circular_pattern_partial_angle_and_center():
    """2 copias em 180 graus (0 e 90 graus) em torno de um eixo Z que passa por
    (-12, 10): o pino em (-12, 0) vai para (-2, 10)."""
    pattern = {
        "id": "pinos",
        "op": "padrao_circular",
        "of": "pino",
        "n": 2,
        "axis": "Z",
        "center": ["-12 mm", "10 mm", "0 mm"],
        "angle": "180 deg",
    }
    solid = build_solid(make_doc([*PIN, pattern])).solid
    com = solid.center(bd.CenterOf.MASS)
    # Media dos dois centros: ((-12, 0) + (-2, 10)) / 2.
    assert (com.X, com.Y) == pytest.approx((-7.0, 5.0), abs=1e-9)


def test_union_of_overlapping_boxes():
    """Duas caixas 10 x 10 x 10 deslocadas de 4 mm em X: V = 2 * 1000 - 6 * 10 * 10."""
    features = [
        rect("10 mm", "10 mm", sid="s1"),
        extrude(sketch="s1", distance="10 mm", fid="um"),
        rect("10 mm", "10 mm", center=["4 mm", "0 mm"], sid="s2"),
        extrude(sketch="s2", distance="10 mm", fid="dois"),
        {"id": "tudo", "op": "uniao", "of": ["um", "dois"]},
    ]
    assert volume_mm3(features) == pytest.approx(2000.0 - 600.0, rel=1e-9)


def test_subtraction_volume():
    """Caixa menos a intersecao com outra deslocada de 4 mm: 1000 - 600."""
    features = [
        rect("10 mm", "10 mm", sid="s1"),
        extrude(sketch="s1", distance="10 mm", fid="um"),
        rect("10 mm", "10 mm", center=["4 mm", "0 mm"], sid="s2"),
        extrude(sketch="s2", distance="10 mm", fid="dois"),
        {"id": "resto", "op": "subtracao", "target": "um", "tools": ["dois"]},
    ]
    assert volume_mm3(features) == pytest.approx(400.0, rel=1e-9)


def test_subtraction_that_touches_nothing_fails_with_the_feature_id():
    features = [
        rect("10 mm", "10 mm", sid="s1"),
        extrude(sketch="s1", distance="10 mm", fid="um"),
        rect("10 mm", "10 mm", center=["40 mm", "0 mm"], sid="s2"),
        extrude(sketch="s2", distance="10 mm", fid="longe"),
        {"id": "corte", "op": "subtracao", "target": "um", "tools": ["longe"]},
    ]
    with pytest.raises(FeatureError, match="'longe' não toca 'um'") as exc:
        volume_mm3(features)
    assert exc.value.feature_id == "corte"


def test_subtracting_everything_fails_with_the_feature_id():
    features = [*BOX, {"id": "nada", "op": "subtracao", "target": "corpo", "tools": ["corpo"]}]
    with pytest.raises(FeatureError, match="não deixou sólido") as exc:
        volume_mm3(features)
    assert exc.value.feature_id == "nada"


# --- Material e avisos ------------------------------------------------------------------


def test_material_missing_or_wrong_category():
    doc = make_doc(BOX, BOX_PARAMS)
    with pytest.raises(MaterialError, match="não está na biblioteca"):
        build(doc.model_copy(update={"material": "teste.nao-existe"}), library())
    with pytest.raises(MaterialError, match="não é um material"):
        build(doc.model_copy(update={"material": "teste.motor-ficticio"}), library())


def test_library_can_be_the_load_report():
    r = build(make_doc(BOX, BOX_PARAMS), load_library(PART_FIXTURES))
    # Densidade do arquivo ficticio: 1 kg/m^3.
    assert r.mass == pytest.approx(A * B * C * MM3, rel=1e-9)


def test_unused_feature_is_reported():
    features = [*BOX, *PIN]
    r = build_solid(make_doc(features, BOX_PARAMS))
    assert r.warnings == (
        "a feature 'corpo' não entra na peça final: nenhuma feature posterior a usa",
    )
