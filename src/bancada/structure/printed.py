"""Peca impressa em 3D: orientacao das camadas e preenchimento.

A resistencia de uma peca impressa depende da direcao em relacao as camadas e
do preenchimento, e isso varia por impressora, material e parametros
(ARCHITECTURE.md, secao 11). Este modulo NAO tem nenhum fator embutido. Ele so
aplica um fator quando quem chama entrega um Quantity com fonte (ensaio de corpo
de prova, artigo, datasheet). Sem dado, o resultado sai para material macico e
isotropico e as notas dizem que orientacao e preenchimento nao foram
considerados.

Mecanismo, quando ha dado:

1. Preenchimento: `infill_strength_factor` multiplica o limite de escoamento e
   `infill_modulus_factor` multiplica o modulo de elasticidade. A peca continua
   sendo calculada como solido homogeneo.
2. Direcao: `strength_factor_in_plane` multiplica o limite usado contra a
   tensao de von Mises; `strength_factor_across_layers` multiplica o limite
   usado contra a tensao normal de TRACAO que atravessa as camadas,
   sigma_n = n . sigma . n, com n a normal das camadas (direcao de construcao).
   O fator de seguranca e o menor dos dois.

Limites do mecanismo (ficam nas notas do resultado): o modulo continua
isotropico; cisalhamento entre camadas nao tem criterio proprio; a combinacao
e um criterio de tensao maxima, nao validado contra ensaio. Todo resultado com
fator aplicado sai com status "nao_validado".
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from bancada.core.quantity import Quantity
from bancada.core.units import check_dimension
from bancada.structure.fem import ElasticMaterial, FemResult
from bancada.structure.loads import LoadCase, Selector
from bancada.structure.mesh import TetMesh
from bancada.structure.verdict import STATUS_OK, StressVerdict, stress_verdict

STATUS_NOT_VALIDATED = "nao_validado"

NOTE_NOT_CONSIDERED = (
    "Orientação de impressão e preenchimento não foram considerados: o resultado vale para "
    "material maciço e isotrópico. Para considerar, informe fatores com fonte (ensaio de "
    "corpos de prova impressos)."
)


@dataclass(frozen=True)
class PrintData:
    """Dados de impressao, todos opcionais e todos com fonte.

    layer_normal: normal das camadas (direcao de construcao) no sistema da peca.
    Os fatores sao Quantity adimensionais em (0, 1].
    """

    layer_normal: tuple[float, float, float] | None = None
    strength_factor_in_plane: Quantity | None = None
    strength_factor_across_layers: Quantity | None = None
    infill_strength_factor: Quantity | None = None
    infill_modulus_factor: Quantity | None = None

    def __post_init__(self) -> None:
        for name in (
            "strength_factor_in_plane",
            "strength_factor_across_layers",
            "infill_strength_factor",
            "infill_modulus_factor",
        ):
            factor = getattr(self, name)
            if factor is None:
                continue
            if not isinstance(factor, Quantity):
                raise TypeError(f"{name} precisa ser um Quantity com fonte, não um número solto")
            check_dimension(factor.unit, "dimensionless")
            if not 0.0 < factor.si <= 1.0:
                raise ValueError(f"{name} precisa estar entre 0 (exclusive) e 1")
        directional = (
            self.strength_factor_in_plane is not None
            or self.strength_factor_across_layers is not None
        )
        if directional:
            if self.layer_normal is None:
                raise ValueError("fator por direção exige layer_normal (a normal das camadas)")
            normal = np.asarray(self.layer_normal, dtype=float)
            if normal.shape != (3,) or float(np.linalg.norm(normal)) == 0.0:
                raise ValueError("layer_normal precisa ser um vetor de 3 valores, não nulo")

    @property
    def has_infill(self) -> bool:
        return self.infill_strength_factor is not None or self.infill_modulus_factor is not None

    @property
    def has_direction(self) -> bool:
        return (
            self.strength_factor_in_plane is not None
            or self.strength_factor_across_layers is not None
        )


@dataclass(frozen=True)
class PrintedVerdict:
    """Veredito de peca impressa.

    considered: True se algum fator com fonte foi aplicado. Sem fator, `base` e
    identico ao veredito de material macico e safety_factor repete o dele.
    """

    status: str
    considered: bool
    safety_factor: float | None
    safety_factor_von_mises: float | None
    safety_factor_across_layers: float | None
    max_tension_across_layers: float | None  # Pa
    tension_location: np.ndarray | None  # m
    applied_factors: dict[str, float]
    notes: tuple[str, ...]
    base: StressVerdict


def apply_infill(material: ElasticMaterial, data: PrintData | None) -> ElasticMaterial:
    """Material equivalente com o preenchimento aplicado.

    Sem dado de preenchimento devolve o MESMO objeto, sem tocar em nada.
    """
    if data is None or not data.has_infill:
        return material
    modulus = material.youngs_modulus
    strength = material.yield_strength
    if data.infill_modulus_factor is not None:
        modulus = modulus * data.infill_modulus_factor.si
    if data.infill_strength_factor is not None and strength is not None:
        strength = strength * data.infill_strength_factor.si
    return replace(material, youngs_modulus=modulus, yield_strength=strength)


def tension_across_layers(
    result: FemResult, layer_normal, ignore: Selector | None = None
) -> tuple[float, np.ndarray]:
    """Maior tensao normal de tracao atravessando as camadas, e onde ocorre.

    sigma_n = n . sigma . n (componente normal do vetor tensao no plano de normal
    n; formula de Cauchy). Compressao (sigma_n < 0) fecha as camadas e nao conta.
    """
    n = np.asarray(layer_normal, dtype=float)
    n = n / np.linalg.norm(n)
    s = result.vertex_stress
    normal = (
        s[..., 0] * n[0] ** 2
        + s[..., 1] * n[1] ** 2
        + s[..., 2] * n[2] ** 2
        + 2.0 * (s[..., 3] * n[0] * n[1] + s[..., 4] * n[1] * n[2] + s[..., 5] * n[2] * n[0])
    )
    if ignore is not None:
        skip = np.asarray(ignore(result.mesh.centroids().T), dtype=bool)
        normal = np.where(skip[:, None], -np.inf, normal)
    element, local = np.unravel_index(int(np.argmax(normal)), normal.shape)
    location = result.mesh.points[result.mesh.tets[element, local]].copy()
    return max(float(normal[element, local]), 0.0), location


def printed_verdict(
    mesh: TetMesh,
    material: ElasticMaterial,
    case: LoadCase,
    data: PrintData | None = None,
    **verdict_options,
) -> PrintedVerdict:
    """Veredito de tensao de uma peca impressa.

    verdict_options segue para stress_verdict (fine_mesh, ignore, order,
    growth_limit, reinforce_fraction).
    """
    effective = apply_infill(material, data)
    base = stress_verdict(mesh, effective, case, **verdict_options)

    if data is None or not (data.has_infill or data.has_direction):
        return PrintedVerdict(
            status=base.status,
            considered=False,
            safety_factor=base.safety_factor,
            safety_factor_von_mises=base.safety_factor,
            safety_factor_across_layers=None,
            max_tension_across_layers=None,
            tension_location=None,
            applied_factors={},
            notes=(*base.notes, NOTE_NOT_CONSIDERED),
            base=base,
        )

    applied: dict[str, float] = {}
    notes = list(base.notes)
    for name in ("infill_strength_factor", "infill_modulus_factor"):
        factor = getattr(data, name)
        if factor is not None:
            applied[name] = factor.si
    if not data.has_infill:
        notes.append("Preenchimento não foi considerado: nenhum fator com fonte foi informado.")
    if not data.has_direction:
        notes.append(
            "Orientação de impressão não foi considerada: nenhum fator com fonte foi informado."
        )
    notes.append(
        "Fatores de impressão aplicados sobre um modelo de sólido homogêneo com módulo "
        "isotrópico; cisalhamento entre camadas não tem critério próprio. Resultado não "
        "validado contra ensaio de corpo de prova."
    )

    sf_vm = None
    sf_across = None
    tension = None
    tension_location = None
    safety_factor = None
    if base.status == STATUS_OK:
        strength = effective.yield_strength
        sf_vm = base.safety_factor
        if data.strength_factor_in_plane is not None:
            applied["strength_factor_in_plane"] = data.strength_factor_in_plane.si
            sf_vm = sf_vm * data.strength_factor_in_plane.si
        if data.strength_factor_across_layers is not None:
            applied["strength_factor_across_layers"] = data.strength_factor_across_layers.si
            tension, tension_location = tension_across_layers(
                base.result, data.layer_normal, verdict_options.get("ignore")
            )
            allowed = strength * data.strength_factor_across_layers.si
            sf_across = allowed / tension if tension > 0.0 else float("inf")
        safety_factor = sf_vm if sf_across is None else min(sf_vm, sf_across)

    return PrintedVerdict(
        status=STATUS_NOT_VALIDATED if base.status == STATUS_OK else base.status,
        considered=True,
        safety_factor=safety_factor,
        safety_factor_von_mises=sf_vm,
        safety_factor_across_layers=sf_across,
        max_tension_across_layers=tension,
        tension_location=tension_location,
        applied_factors=applied,
        notes=tuple(notes),
        base=base,
    )
