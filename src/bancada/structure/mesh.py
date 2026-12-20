"""Malha de tetraedros para a analise estrutural.

Duas origens:

1. `box_mesh`: gerador estruturado proprio, sem dependencia. Uma caixa e
   cortada em celulas (hexaedros retos) e cada celula em 6 tetraedros pela
   divisao de Kuhn (Freudenthal). Um filtro de celulas (`keep`) permite prismas
   de secao em degraus (L, U, T) tirando celulas da caixa.
2. `tetrahedralize_surface`: solido arbitrario a partir de uma malha de
   superficie estanque, pelo pytetwild (fTetWild, MPL-2.0), pacote opcional.

A malha guarda so os 4 vertices de cada tetraedro. Os nos de meio de aresta do
tetraedro quadratico (10 nos) sao criados pelo solver (fem.py); a geometria e
sempre de faces planas.

Por que 6 tetraedros e nao 5: a divisao de Kuhn usa a mesma diagonal em todas
as celulas, entao faces vizinhas casam sem nenhum controle de paridade. A
divisao em 5 exige alternar a orientacao celula a celula para a malha ficar
conforme.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class TetMesh:
    """Malha de tetraedros lineares em SI.

    points: (n, 3) em metros. tets: (m, 4) indices em `points`, todos com volume
    positivo (regra da mao direita: o vertice 3 fica do lado de
    (p1 - p0) x (p2 - p0)).
    """

    points: np.ndarray
    tets: np.ndarray

    def __post_init__(self) -> None:
        points = np.asarray(self.points, dtype=float)
        tets = np.asarray(self.tets, dtype=np.int64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("points precisa ter formato (n, 3)")
        if tets.ndim != 2 or tets.shape[1] != 4 or tets.shape[0] == 0:
            raise ValueError("tets precisa ter formato (m, 4), com m >= 1")
        if tets.min() < 0 or tets.max() >= points.shape[0]:
            raise ValueError("tets aponta para um nó que não existe")
        if not np.all(np.isfinite(points)):
            raise ValueError("points tem valor não finito")
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "tets", tets)
        if np.any(self.volumes() <= 0.0):
            raise ValueError("a malha tem tetraedro de volume nulo ou negativo")

    @property
    def n_nodes(self) -> int:
        return int(self.points.shape[0])

    @property
    def n_tets(self) -> int:
        return int(self.tets.shape[0])

    def volumes(self) -> np.ndarray:
        """Volume com sinal de cada tetraedro, (m,).

        V = det[p1 - p0, p2 - p0, p3 - p0] / 6 (produto misto; geometria
        analitica elementar).
        """
        return _signed_volumes(self.points, self.tets)

    @property
    def volume(self) -> float:
        return float(self.volumes().sum())

    def centroids(self) -> np.ndarray:
        """Centroide de cada tetraedro, (m, 3): media dos 4 vertices."""
        return self.points[self.tets].mean(axis=1)


def _signed_volumes(points: np.ndarray, tets: np.ndarray) -> np.ndarray:
    p = points[tets]
    a = p[:, 1] - p[:, 0]
    b = p[:, 2] - p[:, 0]
    c = p[:, 3] - p[:, 0]
    return np.einsum("ij,ij->i", np.cross(a, b), c) / 6.0


def _oriented(points: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Troca dois vertices dos tetraedros de volume negativo."""
    tets = tets.copy()
    flip = _signed_volumes(points, tets) < 0.0
    tets[flip, 2], tets[flip, 3] = tets[flip, 3].copy(), tets[flip, 2].copy()
    return tets


def _drop_unused_nodes(points: np.ndarray, tets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    used = np.unique(tets)
    new_index = np.full(points.shape[0], -1, dtype=np.int64)
    new_index[used] = np.arange(used.size)
    return points[used], new_index[tets]


def box_mesh(
    size: Sequence[float],
    divisions: Sequence[int],
    origin: Sequence[float] = (0.0, 0.0, 0.0),
    keep: Callable[[np.ndarray], np.ndarray] | None = None,
) -> TetMesh:
    """Caixa de lados `size` (m) com `divisions` celulas por eixo, 6 tetraedros
    por celula.

    keep: funcao opcional que recebe os centros das celulas, (n_celulas, 3), e
    devolve um vetor booleano; so as celulas marcadas ficam. Serve para prismas
    em L, U ou T. Os planos de corte precisam coincidir com a grade.
    """
    size = np.asarray(size, dtype=float)
    origin = np.asarray(origin, dtype=float)
    div = np.asarray(divisions, dtype=np.int64)
    if size.shape != (3,) or origin.shape != (3,) or div.shape != (3,):
        raise ValueError("size, divisions e origin precisam ter 3 valores")
    if np.any(size <= 0.0):
        raise ValueError("size precisa ser positivo nos três eixos")
    if np.any(div < 1):
        raise ValueError("divisions precisa ser pelo menos 1 em cada eixo")

    nx, ny, nz = (int(v) for v in div)
    axes = [origin[a] + np.linspace(0.0, size[a], int(div[a]) + 1) for a in range(3)]
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    points = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    def node(i: np.ndarray, j: np.ndarray, k: np.ndarray) -> np.ndarray:
        return (i * (ny + 1) + j) * (nz + 1) + k

    ci, cj, ck = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    ci, cj, ck = ci.ravel(), cj.ravel(), ck.ravel()
    if keep is not None:
        step = size / div
        centers = origin + (np.column_stack([ci, cj, ck]) + 0.5) * step
        mask = np.asarray(keep(centers), dtype=bool)
        if mask.shape != ci.shape:
            raise ValueError("keep precisa devolver um booleano por célula")
        if not mask.any():
            raise ValueError("keep removeu todas as células")
        ci, cj, ck = ci[mask], cj[mask], ck[mask]

    # Divisao de Kuhn: um tetraedro para cada ordem de percorrer os tres eixos
    # do canto (0,0,0) ao canto (1,1,1) da celula. Os 6 dividem a diagonal
    # principal e preenchem a celula sem sobra (Kuhn, 1960; Freudenthal, 1942).
    base = (ci, cj, ck)
    tets = []
    for order in permutations(range(3)):
        offset = [np.zeros_like(ci), np.zeros_like(ci), np.zeros_like(ci)]
        corners = [node(*base)]
        for axis in order:
            offset[axis] = offset[axis] + 1
            corners.append(node(base[0] + offset[0], base[1] + offset[1], base[2] + offset[2]))
        tets.append(np.column_stack(corners))
    tets = np.vstack(tets)

    tets = _oriented(points, tets)
    points, tets = _drop_unused_nodes(points, tets)
    return TetMesh(points=points, tets=tets)


def is_watertight(triangles: np.ndarray) -> bool:
    """Superficie fechada: cada aresta pertence a exatamente dois triangulos."""
    tri = np.asarray(triangles, dtype=np.int64)
    edges = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    edges.sort(axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return bool(np.all(counts == 2))


def tetrahedralize_surface(
    vertices: np.ndarray,
    triangles: np.ndarray,
    edge_length_fac: float = 0.1,
    epsilon: float = 1e-3,
) -> TetMesh:
    """Tetraedraliza o interior de uma superficie estanque com o pytetwild.

    edge_length_fac: tamanho alvo da aresta como fracao da diagonal da caixa
    envolvente. epsilon: desvio permitido da superficie, na mesma fracao.

    Atencao: o fTetWild NAO reproduz a superficie de entrada exatamente. Os nos
    do contorno ficam a ate epsilon * diagonal da superficie original, e cantos
    vivos podem sair levemente arredondados. Regras geometricas de face
    (loads.plane) precisam de tolerancia dessa ordem.
    """
    vertices = np.ascontiguousarray(vertices, dtype=np.float64)
    triangles = np.ascontiguousarray(triangles, dtype=np.int32)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices precisa ter formato (n, 3)")
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("triangles precisa ter formato (m, 3)")
    if not is_watertight(triangles):
        raise ValueError(
            "a superfície não é estanque: há aresta que não pertence a exatamente dois triângulos"
        )

    try:
        import pytetwild
    except ImportError as exc:
        raise ImportError(
            "tetraedralizar uma superfície exige o pacote opcional pytetwild "
            "(versão menor que 0.3; as mais novas exigem pyvista e vtk). "
            f"Falha ao importar: {exc}"
        ) from exc

    # O fTetWild grava um arquivo de depuracao, __tracked_surface.stl, na pasta
    # corrente. Se ele nao existia antes da chamada, e apagado depois.
    debris = Path.cwd() / "__tracked_surface.stl"
    existed = debris.exists()
    try:
        points, tets = pytetwild.tetrahedralize(
            vertices, triangles, edge_length_fac=edge_length_fac, epsilon=epsilon
        )
    finally:
        if not existed and debris.is_file():
            debris.unlink()
    points = np.asarray(points, dtype=float)
    tets = np.asarray(tets, dtype=np.int64)
    if tets.size == 0:
        raise ValueError("o pytetwild não devolveu nenhum tetraedro para essa superfície")
    tets = _oriented(points, tets)
    points, tets = _drop_unused_nodes(points, tets)
    return TetMesh(points=points, tets=tets)


def refine(mesh: TetMesh) -> TetMesh:
    """Refino uniforme: cada tetraedro vira 8 (um no novo no meio de cada
    aresta). O tamanho do elemento cai pela metade. Usa o refino do scikit-fem.
    """
    from skfem import MeshTet

    fine = MeshTet(mesh.points.T.copy(), mesh.tets.T.copy()).refined(1)
    points = np.ascontiguousarray(fine.p.T, dtype=float)
    tets = _oriented(points, np.ascontiguousarray(fine.t.T, dtype=np.int64))
    return TetMesh(points=points, tets=tets)
