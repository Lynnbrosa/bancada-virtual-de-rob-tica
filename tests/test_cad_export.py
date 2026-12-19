"""Exportacao da oficina: STEP, STL (estanqueidade e volume), 3MF, GLB e a
orientacao heuristica para impressao. Pecas ficticias."""

import json
import math
import os
import struct

import numpy as np
import pytest

from bancada.cad import build_solid, check_stl, export_3mf, export_glb, export_step, export_stl
from bancada.cad.build import CadError
from bancada.cad.export import (
    FLOAT32_REL,
    STL_LINEAR_DEFLECTION_MM,
    orient_for_print,
    stl_bytes,
    tessellate,
)
from tests.test_cad_build import BOX, BOX_PARAMS, A, B, C, make_doc

if os.environ.get("BANCADA_CAD_REQUIRED") == "1":
    import build123d as bd
else:
    bd = pytest.importorskip("build123d", exc_type=ImportError)


def plate_with_hole():
    """Caixa A x B x C com furo passante de 6 mm: tem superficie curva, entao a
    malha erra o volume de verdade."""
    hole = {
        "id": "furo",
        "op": "furo",
        "on": {"face_de": "corpo", "direcao": "+Z"},
        "at": ["7 mm", "3 mm"],
        "kind": "passante",
        "d": "6 mm",
    }
    return build_solid(make_doc([*BOX, hole], BOX_PARAMS)).solid


def box():
    return build_solid(make_doc(BOX, BOX_PARAMS)).solid


# --- STL ------------------------------------------------------------------------------


def test_stl_of_curved_part_is_watertight_and_within_tolerance():
    solid = plate_with_hole()
    out = export_stl(solid)
    assert out.watertight
    assert out.check.open_edges == 0
    assert out.check.non_manifold_edges == 0
    assert out.check.misoriented_edges == 0
    assert out.check.triangles > 12
    assert out.solid_volume == pytest.approx(solid.volume * 1e-9, rel=1e-12)
    # Normais para fora: volume com sinal positivo.
    assert out.mesh_volume > 0
    assert out.within_tolerance
    assert out.volume_error_rel <= out.volume_tolerance_rel
    # O furo facetado e menor que o furo redondo: a malha tem volume a mais, e o
    # erro e de verdade (nao zero), mas pequeno.
    assert out.mesh_volume > out.solid_volume
    assert 1e-7 < out.volume_error_rel < 1e-3
    assert out.linear_deflection_mm == STL_LINEAR_DEFLECTION_MM
    assert out.orientation is None


def test_stl_tolerance_is_the_documented_formula():
    """tolerancia = (d + sqrt(3) 2^-24 L) A / V, com L a maior coordenada."""
    solid = plate_with_hole()
    out = export_stl(solid, linear_deflection_mm=0.05)
    reach = A / 2
    expected = (0.05 + math.sqrt(3) * FLOAT32_REL * reach) * solid.area / solid.volume
    assert out.volume_tolerance_rel == pytest.approx(expected, rel=1e-6)


def test_coarser_mesh_has_larger_error_and_still_passes():
    solid = plate_with_hole()
    fine = export_stl(solid, linear_deflection_mm=0.002, angular_deflection_rad=0.5)
    coarse = export_stl(solid, linear_deflection_mm=0.2, angular_deflection_rad=0.5)
    assert coarse.check.triangles < fine.check.triangles
    assert coarse.volume_error_rel > fine.volume_error_rel
    assert fine.watertight and coarse.watertight
    assert fine.within_tolerance and coarse.within_tolerance


def test_stl_of_flat_part_matches_volume_almost_exactly():
    out = export_stl(box())
    assert out.watertight
    assert out.check.triangles == 12
    # So faces planas: sobra apenas o arredondamento float32.
    assert out.volume_error_rel < 1e-6


def test_stl_of_cylinder_and_of_hollow_part():
    cyl = build_solid(
        make_doc(
            [
                {
                    "id": "s",
                    "op": "esboco",
                    "plane": "XY",
                    "entities": [{"circulo": {"d": "20 mm"}}],
                },
                {"id": "c", "op": "extrudar", "sketch": "s", "distance": "15 mm"},
            ]
        )
    ).solid
    out = export_stl(cyl)
    assert out.watertight and out.within_tolerance
    # Cilindro facetado e menor que o cilindro.
    assert out.mesh_volume < out.solid_volume

    shell = {"id": "oco", "op": "casca", "target": "corpo", "thickness": "2 mm"}
    hollow = build_solid(make_doc([*BOX, shell], BOX_PARAMS)).solid
    out = export_stl(hollow)
    # Peca oca fechada: duas cascas de triangulos, a de dentro com a normal para o
    # vazio. Continua estanque e o volume e o do material.
    assert out.watertight and out.within_tolerance
    assert out.check.triangles == 24


def test_stl_file_is_written_and_checked_from_bytes(tmp_path):
    path = tmp_path / "peca.stl"
    out = export_stl(plate_with_hole(), path)
    assert out.path == path
    data = path.read_bytes()
    assert data == out.data
    (count,) = struct.unpack("<I", data[80:84])
    assert count == out.check.triangles
    assert len(data) == 84 + 50 * count
    assert check_stl(data) == out.check


def _raw_triangles(data: bytes) -> list[bytes]:
    return [data[84 + 50 * i : 84 + 50 * (i + 1)] for i in range((len(data) - 84) // 50)]


def _rebuild(header: bytes, tris: list[bytes]) -> bytes:
    return header + struct.pack("<I", len(tris)) + b"".join(tris)


def test_checker_sees_a_hole_in_the_mesh():
    data = export_stl(box()).data
    tris = _raw_triangles(data)
    broken = check_stl(_rebuild(data[:80], tris[:-1]))
    assert not broken.watertight
    # Tirar um triangulo deixa as 3 arestas dele com um triangulo so.
    assert broken.open_edges == 3


def test_checker_sees_a_flipped_triangle():
    data = export_stl(box()).data
    tris = _raw_triangles(data)
    t = tris[0]
    # Troca o segundo e o terceiro vertices: o triangulo passa a girar ao contrario.
    flipped = t[:12] + t[12:24] + t[36:48] + t[24:36] + t[48:]
    broken = check_stl(_rebuild(data[:80], [flipped, *tris[1:]]))
    assert not broken.watertight
    assert broken.open_edges == 0
    assert broken.misoriented_edges == 3


def test_checker_sees_a_duplicated_triangle():
    data = export_stl(box()).data
    tris = _raw_triangles(data)
    broken = check_stl(_rebuild(data[:80], [*tris, tris[0]]))
    assert not broken.watertight
    assert broken.non_manifold_edges == 3


def test_checker_refuses_non_binary_stl():
    with pytest.raises(CadError, match="STL inválido"):
        check_stl(b"solid x\nendsolid x\n" + b" " * 100)


def test_mesh_volume_by_divergence_theorem_on_a_known_tetrahedron():
    """Tetraedro de vertices na origem e nos eixos, arestas 1, 2 e 3:
    V = (1 * 2 * 3) / 6 = 1."""
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]], dtype="<f4")
    # Faces com a normal para fora.
    t = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    check = check_stl(stl_bytes(v, t))
    assert check.watertight
    assert check.volume_mm3 == pytest.approx(1.0, rel=1e-6)
    inverted = check_stl(stl_bytes(v, t[:, ::-1]))
    assert inverted.watertight
    assert inverted.volume_mm3 == pytest.approx(-1.0, rel=1e-6)


def test_tessellate_welds_vertices():
    vertices, triangles = tessellate(box())
    assert vertices.shape == (8, 3)
    assert triangles.shape == (12, 3)


# --- Orientacao para impressao ---------------------------------------------------------


def test_print_orientation_puts_the_largest_flat_face_down():
    """Caixa 40 x 30 x 10: a maior face e a de 40 x 30 (normal em Z). Ja esta para
    baixo em Z = 0, entao a heuristica nao gira nada."""
    turned, how = orient_for_print(box())
    assert how.heuristic
    assert "heurística" in how.note
    assert how.face_area_mm2 == pytest.approx(A * B, rel=1e-9)
    assert np.allclose(how.rotation, np.eye(3))
    assert turned.volume == pytest.approx(A * B * C, rel=1e-9)


def test_print_orientation_rotates_a_standing_plate():
    """Placa em pe: 40 x 4 no plano XY, 30 de altura. A maior face (40 x 30) tem
    normal em Y; depois de orientada, a peca fica com 4 mm de altura, apoiada em
    Z = 0, e a rotacao devolvida leva a normal da face para -Z."""
    plate = build_solid(
        make_doc(
            [
                {
                    "id": "s",
                    "op": "esboco",
                    "plane": "XY",
                    "entities": [{"retangulo": {"w": "40 mm", "h": "4 mm"}}],
                },
                {"id": "c", "op": "extrudar", "sketch": "s", "distance": "30 mm"},
            ]
        )
    ).solid
    out = export_stl(plate, orient=True)
    how = out.orientation
    assert how is not None and how.heuristic
    assert how.face_area_mm2 == pytest.approx(40.0 * 30.0, rel=1e-9)
    r = np.array(how.rotation)
    # Rotacao propria: R R^T = I e det = 1.
    assert np.allclose(r @ r.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(r) == pytest.approx(1.0)
    # A normal que foi para baixo era +Y ou -Y (as duas faces tem a mesma area).
    down = r.T @ np.array([0.0, 0.0, -1.0])
    assert abs(down[1]) == pytest.approx(1.0)
    # O arquivo exportado esta orientado: altura 4 mm a partir de Z = 0.
    verts = np.frombuffer(
        out.data, dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")], offset=84
    )["v"].reshape(-1, 3)
    assert verts[:, 2].min() == pytest.approx(0.0, abs=1e-5)
    assert verts[:, 2].max() == pytest.approx(4.0, abs=1e-5)
    assert out.watertight and out.within_tolerance
    # p_novo = R p + t: o canto mais baixo vai para Z = 0.
    assert how.translation_mm[2] == pytest.approx(2.0, abs=1e-9)


def test_print_orientation_transform_matches_the_solid():
    """p_novo = R p + t tem que levar o centro de massa da peca original ao da peca
    orientada. Com R transposta o sinal de Y sairia trocado: o teste distingue."""
    plate = bd.Box(40, 4, 30, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    plate = plate.moved(bd.Location((3, 7, 11)))
    turned, how = orient_for_print(plate)
    before = np.array(tuple(plate.center(bd.CenterOf.MASS)))
    after = np.array(tuple(turned.center(bd.CenterOf.MASS)))
    assert np.allclose(np.array(how.rotation) @ before + np.array(how.translation_mm), after)
    assert turned.bounding_box().min.Z == pytest.approx(0.0, abs=1e-9)
    assert turned.bounding_box().max.Z == pytest.approx(4.0, abs=1e-9)


def test_print_orientation_skips_faces_that_cannot_touch_the_bed():
    """Caixa com um pino em cima: a face de cima e grande e plana, mas o pino passa
    do plano dela; a de baixo e a escolhida, e nada gira."""
    features = [
        *BOX,
        {
            "id": "s2",
            "op": "esboco",
            "plane": {"face_de": "corpo", "direcao": "+Z"},
            "entities": [{"circulo": {"d": "6 mm"}}],
        },
        {"id": "pino", "op": "extrudar", "sketch": "s2", "distance": "8 mm"},
        {"id": "tudo", "op": "uniao", "of": ["corpo", "pino"]},
    ]
    solid = build_solid(make_doc(features, BOX_PARAMS)).solid
    turned, how = orient_for_print(solid)
    assert how.face_area_mm2 == pytest.approx(A * B, rel=1e-9)
    assert np.allclose(how.rotation, np.eye(3))
    assert turned.bounding_box().max.Z == pytest.approx(C + 8.0, abs=1e-9)


# --- STEP, 3MF e GLB -------------------------------------------------------------------


def test_step_round_trip_keeps_volume(tmp_path):
    solid = plate_with_hole()
    path = tmp_path / "peca.step"
    data = export_step(solid, path)
    assert data.startswith(b"ISO-10303-21")
    assert path.read_bytes() == data
    back = bd.import_step(str(path))
    assert back.volume == pytest.approx(solid.volume, rel=1e-9)
    assert solid.volume == pytest.approx(A * B * C - math.pi * 9.0 * C, rel=1e-9)


def test_3mf_is_a_non_empty_zip(tmp_path):
    path = tmp_path / "peca.3mf"
    data = export_3mf(plate_with_hole(), path)
    assert len(data) > 500
    # 3MF e um ZIP.
    assert data[:2] == b"PK"
    assert path.stat().st_size == len(data)


def test_glb_is_binary_gltf_in_meters(tmp_path):
    path = tmp_path / "peca.glb"
    data = export_glb(box(), path)
    assert data[:4] == b"glTF"
    assert path.read_bytes() == data
    (json_len,) = struct.unpack("<I", data[12:16])
    doc = json.loads(data[20 : 20 + json_len])
    spans = [
        np.array(a["max"]) - np.array(a["min"])
        for a in doc["accessors"]
        if "min" in a and "max" in a
    ]
    # Caixa de 40 x 30 x 10 mm: no GLB a maior dimensao e 0,040 (metros).
    assert max(float(s.max()) for s in spans) == pytest.approx(0.040, rel=1e-6)


def test_exports_accept_a_build_result():
    result = build_solid(make_doc(BOX, BOX_PARAMS))
    assert export_stl(result).watertight
    assert export_step(result).startswith(b"ISO-10303-21")
