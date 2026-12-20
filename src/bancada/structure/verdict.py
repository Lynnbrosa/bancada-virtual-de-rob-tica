"""Veredito de tensao: fator de seguranca, aviso de nao convergencia e regiao a
reforcar.

Regra do projeto: numero enganoso e pior que nenhum. Em canto vivo reentrante e
na borda de um engaste a elasticidade linear da tensao infinita; o maximo
calculado so cresce com o refino e nao significa nada. Por isso o veredito
resolve o caso em DUAS malhas (a dada e uma mais fina) e so publica fator de
seguranca se o maximo de von Mises mudou menos que um limiar.

Limite conhecido do criterio: ele pega singularidade forte. Uma fraca (borda de
engaste) pode passar no limiar em malha ja refinada; nesse caso o veredito
marca `peak_near_support` e avisa nas notas.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from bancada.structure.fem import ElasticMaterial, FemResult, solve
from bancada.structure.loads import LoadCase, Selector
from bancada.structure.mesh import TetMesh, refine

# Limiar de mudanca relativa do maximo de von Mises entre a malha dada e a fina.
# Convencao do projeto, nao numero com fonte. Justificativa: com o elemento
# quadratico e a malha fina tendo metade do tamanho, um campo de tensao suave
# muda poucos por cento (medido nos testes: 0% em tracao, cerca de 2% em flexao
# fora do engaste). Numa singularidade a tensao perto do canto vai com
# r^(lambda - 1), e dividir o elemento por 2 multiplica o pico por
# 2^(1 - lambda): 37% no canto reentrante de 90 graus (lambda = 0,545;
# Williams, 1952, J. Appl. Mech. 19, 526). Medido nos testes: 17% a 39% no canto
# do L. 10% separa os dois comportamentos.
DEFAULT_GROWTH_LIMIT = 0.10
ENV_GROWTH_LIMIT = "BANCADA_STRUCTURE_GROWTH_LIMIT"

# Fracao do limite de escoamento acima da qual um elemento entra na regiao a
# reforcar. Convencao do projeto: 0,5 marca onde o fator de seguranca local e
# menor que 2.
DEFAULT_REINFORCE_FRACTION = 0.5
ENV_REINFORCE_FRACTION = "BANCADA_STRUCTURE_REINFORCE_FRACTION"

# Crescimento abaixo disto e arredondamento (campo de tensao uniforme), nao
# sinal de pico subindo.
_GROWTH_NOISE = 1e-6

STATUS_OK = "ok"
STATUS_NOT_CONVERGED = "nao_convergido"
STATUS_NO_YIELD = "sem_limite_de_escoamento"


def _setting(explicit: float | None, env: str, default: float) -> float:
    if explicit is not None:
        value = float(explicit)
    else:
        raw = os.environ.get(env)
        try:
            value = default if raw is None or raw.strip() == "" else float(raw)
        except ValueError as exc:
            raise ValueError(f"{env} precisa ser um número, veio '{raw}'") from exc
    if not value > 0.0:
        raise ValueError(f"{env} precisa ser positivo")
    return value


def _largest_edge(mesh: TetMesh) -> float:
    """Maior aresta da malha, em metros."""
    p = mesh.points[mesh.tets]
    longest = 0.0
    for i in range(4):
        for j in range(i + 1, 4):
            longest = max(longest, float(np.linalg.norm(p[:, i] - p[:, j], axis=1).max()))
    return longest


@dataclass(frozen=True)
class ReinforceRegion:
    """Onde reforcar: elementos com von Mises acima de `fraction` do limite."""

    fraction: float
    threshold: float  # Pa
    n_elements: int
    volume: float  # m^3
    lower: np.ndarray | None  # canto minimo da caixa envolvente, m
    upper: np.ndarray | None  # canto maximo da caixa envolvente, m
    centroids: np.ndarray  # (n_elements, 3), m


@dataclass(frozen=True)
class StressVerdict:
    """Veredito de um caso de carga.

    safety_factor so tem valor com status "ok". max_von_mises e o da malha fina;
    em "nao_convergido" ele fica registrado como diagnostico, nao como resultado.
    """

    case: str
    status: str
    converged: bool
    max_von_mises: float  # Pa, malha fina
    coarse_max_von_mises: float  # Pa, malha dada
    growth: float  # (fina - dada) / dada
    growth_limit: float
    location: np.ndarray  # ponto do maximo na malha fina, m
    peak_near_support: bool  # maximo que cresceu, a menos de um elemento de um apoio
    yield_strength: float | None
    safety_factor: float | None
    reinforce: ReinforceRegion | None
    notes: tuple[str, ...]
    result: FemResult  # solucao na malha fina
    coarse_result: FemResult


def reinforce_region(
    result: FemResult,
    yield_strength: float,
    fraction: float | None = None,
    ignore: Selector | None = None,
) -> ReinforceRegion:
    """Elementos cujo maior von Mises (entre os 4 vertices) passa de
    fraction * limite de escoamento."""
    fraction = _setting(fraction, ENV_REINFORCE_FRACTION, DEFAULT_REINFORCE_FRACTION)
    threshold = fraction * yield_strength
    hot = result.vertex_von_mises.max(axis=1) > threshold
    centroids = result.mesh.centroids()
    if ignore is not None:
        hot &= ~np.asarray(ignore(centroids.T), dtype=bool)
    if not hot.any():
        return ReinforceRegion(fraction, threshold, 0, 0.0, None, None, np.empty((0, 3)))
    corners = result.mesh.points[result.mesh.tets[hot]].reshape(-1, 3)
    return ReinforceRegion(
        fraction=fraction,
        threshold=threshold,
        n_elements=int(hot.sum()),
        volume=float(result.mesh.volumes()[hot].sum()),
        lower=corners.min(axis=0),
        upper=corners.max(axis=0),
        centroids=centroids[hot],
    )


def stress_verdict(
    mesh: TetMesh,
    material: ElasticMaterial,
    case: LoadCase,
    *,
    fine_mesh: TetMesh | None = None,
    ignore: Selector | None = None,
    order: int = 2,
    growth_limit: float | None = None,
    reinforce_fraction: float | None = None,
) -> StressVerdict:
    """Resolve o caso em duas malhas e monta o veredito.

    Fator de seguranca ao escoamento = limite de escoamento / von Mises maxima
    (criterio da energia de distorcao para material ductil; Shigley, Mechanical
    Engineering Design, cap. 5).

    fine_mesh: malha mais fina da MESMA peca; sem ela, usa o refino uniforme de
    `mesh` (cada tetraedro vira 8). ignore: regiao tirada da busca do maximo e
    da regiao a reforcar (por exemplo a vizinhanca do engaste, onde a tensao
    calculada nao vale pelo principio de Saint-Venant); o veredito anota que
    houve exclusao.
    """
    limit = _setting(growth_limit, ENV_GROWTH_LIMIT, DEFAULT_GROWTH_LIMIT)
    if fine_mesh is None:
        fine_mesh = refine(mesh)
    elif fine_mesh.n_tets <= mesh.n_tets:
        raise ValueError("fine_mesh precisa ter mais elementos que mesh")

    coarse = solve(mesh, material, case, order=order)
    fine = solve(fine_mesh, material, case, order=order)
    coarse_max, _ = coarse.max_von_mises(ignore)
    fine_max, location = fine.max_von_mises(ignore)

    notes: list[str] = []
    if ignore is not None:
        notes.append(
            "Uma região foi excluída da busca do máximo a pedido de quem chamou; "
            "a tensão dentro dela não foi avaliada."
        )

    if coarse_max > 0.0:
        growth = (fine_max - coarse_max) / coarse_max
    else:
        growth = 0.0 if fine_max == 0.0 else float("inf")
    converged = abs(growth) <= limit

    # O criterio das duas malhas pega singularidade forte (canto reentrante),
    # mas uma fraca pode crescer menos que o limiar a cada refino. O caso
    # conhecido e a borda de um apoio: com Poisson diferente de zero o engaste
    # impede a contracao lateral e a tensao ali sobe devagar, sem parar (medido:
    # +13,9% numa viga de 10 x 1 x 1 celulas, +3,7% em 20 x 2 x 2). Por isso um
    # pico que cresceu e esta a menos de um elemento da malha dada de um apoio
    # e sempre marcado, mesmo quando passa no limiar.
    peak_near_support = False
    if growth > _GROWTH_NOISE:
        reach = _largest_edge(mesh)
        for support in case.supports:
            on_face = np.asarray(support.face(fine_mesh.points.T), dtype=bool)
            if not on_face.any():
                continue
            distance = np.linalg.norm(fine_mesh.points[on_face] - location, axis=1).min()
            if distance <= reach * (1.0 + 1e-9):
                peak_near_support = True
                break

    safety_factor = None
    region = None
    if not converged:
        status = STATUS_NOT_CONVERGED
        notes.append(
            f"A tensão máxima mudou {growth * 100:.1f}% ao refinar a malha (limite "
            f"{limit * 100:.0f}%), no ponto ({location[0]:.4g}, {location[1]:.4g}, "
            f"{location[2]:.4g}) m. Isso é típico de canto vivo ou de borda de engaste, onde "
            "a tensão teórica é infinita. Sem fator de segurança: arredonde o canto no "
            "modelo, refine a malha ou exclua a região de forma declarada."
        )
    elif material.yield_strength is None:
        status = STATUS_NO_YIELD
        notes.append(
            "O material não tem limite de escoamento com fonte; sem ele não há fator de segurança."
        )
    else:
        status = STATUS_OK
        if fine_max > 0.0:
            safety_factor = material.yield_strength / fine_max
        else:
            safety_factor = float("inf")
        region = reinforce_region(fine, material.yield_strength, reinforce_fraction, ignore)
    if converged and peak_near_support:
        notes.append(
            "A tensão máxima está junto de um apoio. Na borda de um engaste a tensão "
            "calculada depende da malha e tende a subir com o refino, mesmo passando no "
            "limite de convergência; o valor ali é uma estimativa, não um resultado "
            "convergido. Para avaliar a peça fora do apoio, exclua a vizinhança dele de forma "
            "declarada."
        )

    return StressVerdict(
        case=case.name,
        status=status,
        converged=converged,
        max_von_mises=fine_max,
        coarse_max_von_mises=coarse_max,
        growth=growth,
        growth_limit=limit,
        location=location,
        peak_near_support=peak_near_support,
        yield_strength=material.yield_strength,
        safety_factor=safety_factor,
        reinforce=region,
        notes=tuple(notes),
        result=fine,
        coarse_result=coarse,
    )
