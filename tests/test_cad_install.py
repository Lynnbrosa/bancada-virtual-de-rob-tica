"""Prova de instalacao do kernel de CAD (Fase 6B, passo 1).

Nao testa codigo da bancada: testa se build123d e CoACD instalam e fazem, em cada
sistema e versao de Python do CI, as operacoes de que a Fase 6B depende. Sem o extra
`cad` os testes sao pulados; no job `cad` do CI, BANCADA_CAD_REQUIRED=1 transforma a
falta do extra em falha, para o job nunca passar por ter pulado tudo.
"""

import math
import os

import numpy as np
import pytest

if os.environ.get("BANCADA_CAD_REQUIRED") == "1":
    import build123d as bd
    import coacd
else:
    # exc_type=ImportError: no Windows, com o ambiente num caminho longo, o kernel esta
    # instalado mas a DLL nao carrega ("filename or extension is too long").
    bd = pytest.importorskip("build123d", exc_type=ImportError)
    coacd = pytest.importorskip("coacd", exc_type=ImportError)

# Cotas do caso de teste, em mm (o kernel trabalha em mm).
A, B, C = 10.0, 20.0, 30.0
R = 3.0


def _plate_with_hole():
    """Caixa A x B x C com furo passante de raio R ao longo de Z, no centro."""
    return bd.Box(A, B, C) - bd.Cylinder(R, C)


def test_box_volume():
    assert bd.Box(A, B, C).volume == pytest.approx(A * B * C, rel=1e-9)


def test_cylinder_volume():
    # V = pi r^2 h
    assert bd.Cylinder(R, C).volume == pytest.approx(math.pi * R**2 * C, rel=1e-9)


def test_boolean_cut_volume_and_center():
    solid = _plate_with_hole()
    assert solid.volume == pytest.approx(A * B * C - math.pi * R**2 * C, rel=1e-9)
    assert np.allclose(tuple(solid.center(bd.CenterOf.MASS)), 0.0, atol=1e-9)


def test_inertia_of_box_with_hole():
    """Tensor de inercia de volume (densidade 1) no centro de massa.

    Caixa: Ixx = V (b^2 + c^2) / 12, e analogos (paralelepipedo homogeneo).
    Cilindro de eixo Z: Izz = V r^2 / 2; Ixx = Iyy = V (3 r^2 + h^2) / 12.
    O furo e concentrico, entao a inercia do solido e a da caixa menos a do cilindro,
    sem termo de eixos paralelos.
    """
    vb = A * B * C
    vc = math.pi * R**2 * C
    ixx = vb * (B**2 + C**2) / 12 - vc * (3 * R**2 + C**2) / 12
    iyy = vb * (A**2 + C**2) / 12 - vc * (3 * R**2 + C**2) / 12
    izz = vb * (A**2 + B**2) / 12 - vc * R**2 / 2
    got = np.array(_plate_with_hole().matrix_of_inertia)
    assert np.allclose(np.diag(got), [ixx, iyy, izz], rtol=1e-6)
    assert np.allclose(got - np.diag(np.diag(got)), 0.0, atol=1e-6 * ixx)


def test_exports_all_formats(tmp_path):
    solid = _plate_with_hole()
    assert bd.export_step(solid, str(tmp_path / "p.step"))
    assert bd.export_stl(solid, str(tmp_path / "p.stl"))
    assert bd.export_gltf(solid, str(tmp_path / "p.glb"), binary=True)
    mesher = bd.Mesher()
    mesher.add_shape(solid)
    mesher.write(str(tmp_path / "p.3mf"))
    for name in ("p.step", "p.stl", "p.glb", "p.3mf"):
        assert (tmp_path / name).stat().st_size > 0, name
    # glTF binario comeca com a assinatura "glTF".
    assert (tmp_path / "p.glb").read_bytes()[:4] == b"glTF"


def test_step_round_trip_keeps_volume(tmp_path):
    solid = _plate_with_hole()
    bd.export_step(solid, str(tmp_path / "p.step"))
    back = bd.import_step(str(tmp_path / "p.step"))
    assert back.volume == pytest.approx(solid.volume, rel=1e-9)


def test_convex_decomposition_of_l_shape():
    """Um L nao e convexo: a decomposicao tem que devolver mais de uma parte, e o
    volume somado das cascas tem que ficar mais perto do volume do solido do que do
    volume da casca convexa unica (que e o que o MuJoCo usaria sem decomposicao).

    As cascas sao uma aproximacao: com threshold 0.05 sobra volume a mais (medido em
    2026-12-19: cerca de 10% neste L). Isso so afeta a colisao; massa e inercia vem
    do solido exato, nunca das cascas."""
    leg = 40.0
    thick = 10.0
    solid = bd.Box(leg, thick, thick, align=bd.Align.MIN) + bd.Box(
        thick, leg, thick, align=bd.Align.MIN
    )
    vertices, triangles = solid.tessellate(0.1)
    mesh = coacd.Mesh(
        np.array([tuple(v) for v in vertices], dtype=float), np.array(triangles, dtype=int)
    )
    coacd.set_log_level("error")
    parts = coacd.run_coacd(mesh, threshold=0.05)
    assert len(parts) >= 2

    def hull_volume(points, faces):
        # Volume de malha fechada pela soma dos tetraedros com vertice na origem
        # (teorema da divergencia).
        p = np.asarray(points)
        f = np.asarray(faces)
        return abs(np.einsum("ij,ij->i", p[f[:, 0]], np.cross(p[f[:, 1]], p[f[:, 2]])).sum()) / 6

    total = sum(hull_volume(p, f) for p, f in parts)
    # Casca convexa unica do L: o quadrado leg x leg menos o triangulo do canto vazio.
    single_hull = (leg**2 - (leg - thick) ** 2 / 2) * thick
    assert total >= 0.99 * solid.volume
    assert total < (solid.volume + single_hull) / 2
