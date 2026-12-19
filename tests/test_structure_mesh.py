"""Malha de tetraedros: gerador estruturado, refino e tetraedralizacao de
superficie."""

import numpy as np
import pytest

from bancada.structure.mesh import (
    TetMesh,
    box_mesh,
    is_watertight,
    refine,
    tetrahedralize_surface,
)


def _face_counts(mesh: TetMesh) -> np.ndarray:
    """Quantos tetraedros usam cada face triangular."""
    t = mesh.tets
    faces = np.vstack([t[:, [0, 1, 2]], t[:, [0, 1, 3]], t[:, [0, 2, 3]], t[:, [1, 2, 3]]])
    faces.sort(axis=1)
    _, counts = np.unique(faces, axis=0, return_counts=True)
    return counts


def _boundary_area(mesh: TetMesh) -> float:
    t = mesh.tets
    faces = np.vstack([t[:, [0, 1, 2]], t[:, [0, 1, 3]], t[:, [0, 2, 3]], t[:, [1, 2, 3]]])
    faces.sort(axis=1)
    unique, counts = np.unique(faces, axis=0, return_counts=True)
    p = mesh.points[unique[counts == 1]]
    return float(0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum())


def _box_surface(size):
    a, b, c = size
    vertices = np.array(
        [[0, 0, 0], [a, 0, 0], [a, b, 0], [0, b, 0], [0, 0, c], [a, 0, c], [a, b, c], [0, b, c]],
        dtype=float,
    )
    triangles = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ]
    )
    return vertices, triangles


def test_box_mesh_counts_and_volume():
    mesh = box_mesh((0.3, 0.2, 0.1), (3, 2, 1), origin=(1.0, 2.0, 3.0))
    assert mesh.n_tets == 6 * 3 * 2 * 1
    assert mesh.n_nodes == 4 * 3 * 2
    assert np.all(mesh.volumes() > 0.0)
    assert mesh.volume == pytest.approx(0.3 * 0.2 * 0.1, rel=1e-12)
    assert np.allclose(mesh.points.min(axis=0), (1.0, 2.0, 3.0))
    assert np.allclose(mesh.points.max(axis=0), (1.3, 2.2, 3.1))


def test_box_mesh_is_conforming():
    # Malha conforme: toda face e de 1 tetraedro (contorno) ou de 2 (interior),
    # e a area das faces de contorno e a area da caixa.
    size = (0.3, 0.2, 0.1)
    mesh = box_mesh(size, (3, 2, 2))
    assert set(_face_counts(mesh).tolist()) == {1, 2}
    a, b, c = size
    assert _boundary_area(mesh) == pytest.approx(2 * (a * b + b * c + c * a), rel=1e-12)


def test_keep_makes_l_prism():
    # L: caixa 3 x 1 x 3 sem o bloco 2 x 1 x 2 do canto.
    mesh = box_mesh(
        (0.03, 0.01, 0.03),
        (3, 1, 3),
        keep=lambda c: ~((c[:, 0] > 0.01) & (c[:, 2] > 0.01)),
    )
    assert mesh.volume == pytest.approx(0.03 * 0.01 * 0.03 - 0.02 * 0.01 * 0.02, rel=1e-12)
    assert set(_face_counts(mesh).tolist()) == {1, 2}
    # No do canto removido nao sobra na malha.
    assert not np.any(np.all(np.isclose(mesh.points, (0.03, 0.0, 0.03)), axis=1))
    assert np.unique(mesh.tets).size == mesh.n_nodes


def test_refine_keeps_volume_and_splits_in_eight():
    pytest.importorskip("skfem", exc_type=ImportError)
    mesh = box_mesh((0.2, 0.1, 0.1), (2, 1, 1))
    fine = refine(mesh)
    assert fine.n_tets == 8 * mesh.n_tets
    assert fine.volume == pytest.approx(mesh.volume, rel=1e-12)
    assert set(_face_counts(fine).tolist()) == {1, 2}


def test_invalid_input_is_refused():
    with pytest.raises(ValueError, match="divisions"):
        box_mesh((1, 1, 1), (0, 1, 1))
    with pytest.raises(ValueError, match="size"):
        box_mesh((1, -1, 1), (1, 1, 1))
    with pytest.raises(ValueError, match="todas as células"):
        box_mesh((1, 1, 1), (1, 1, 1), keep=lambda c: np.zeros(len(c), dtype=bool))
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    with pytest.raises(ValueError, match="volume nulo ou negativo"):
        TetMesh(points=points, tets=np.array([[0, 2, 1, 3]]))
    with pytest.raises(ValueError, match="não existe"):
        TetMesh(points=points, tets=np.array([[0, 1, 2, 4]]))


def test_watertight_check():
    _, triangles = _box_surface((1, 1, 1))
    assert is_watertight(triangles)
    assert not is_watertight(triangles[:-1])


def test_tetrahedralize_refuses_open_surface():
    vertices, triangles = _box_surface((0.04, 0.01, 0.01))
    with pytest.raises(ValueError, match="estanque"):
        tetrahedralize_surface(vertices, triangles[:-1])


def test_tetrahedralize_surface_fills_the_box():
    pytest.importorskip("pytetwild", exc_type=ImportError)
    size = (0.04, 0.01, 0.01)
    vertices, triangles = _box_surface(size)
    mesh = tetrahedralize_surface(vertices, triangles, edge_length_fac=0.15)
    assert np.all(mesh.volumes() > 0.0)
    assert set(_face_counts(mesh).tolist()) == {1, 2}
    # O fTetWild aproxima a superficie dentro de epsilon (1e-3 da diagonal).
    # Tolerancia publicada para o volume: 1%. Medido: 0,003%.
    assert mesh.volume == pytest.approx(size[0] * size[1] * size[2], rel=1e-2)
