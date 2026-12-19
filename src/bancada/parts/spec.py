"""Le o schema de uma categoria e diz, campo a campo, o que ele espera.

Tres usos, a mesma fonte: o gabarito em branco (`bancada parts template`), o
pedido que a ingestao faz ao extrator e a conferencia do que ele devolve. Assim
um campo novo no schema aparece nos tres sem ninguem lembrar de repetir.
"""

from __future__ import annotations

import types
from dataclasses import dataclass
from typing import Annotated, Literal, Union, get_args, get_origin

from bancada.core.quantity import Dimension, Quantity
from bancada.parts.schema import Curve, CurveDimensions, PartBase

# Campos da base que nao sao lidos do datasheet campo a campo: identidade,
# revisao, ofertas e modelo 3D tem fluxo proprio.
_NOT_EXTRACTED = frozenset(
    {
        "schema_version",
        "id",
        "category",
        "manufacturer",
        "model",
        "description",
        "review_status",
        "reviewed_by",
        "reviewed_on",
        "datasheet_url",
        "offers",
        "model_3d",
        "frame",
        "envelope",
        "mounts",
        "pins",
    }
)


@dataclass(frozen=True)
class FieldSpec:
    name: str
    # quantity: numero com unidade | curve: curva tabelada | integer | text |
    # choice: um de `choices` | list: lista de textos | quantity_map: nome -> numero
    kind: str
    required: bool
    description: str = ""
    # quantity e quantity_map: unidade de referencia da dimensao exigida.
    dimension: str | None = None
    # curve: unidades de referencia dos eixos x e y.
    curve_dimensions: tuple[str, str] | None = None
    choices: tuple[str, ...] = ()


def _marker(metadata, kind):
    return next((m for m in metadata if isinstance(m, kind)), None)


def _classify(annotation, metadata) -> dict:
    """Devolve os campos de FieldSpec que dependem do tipo."""
    origin = get_origin(annotation)
    if origin is Annotated:
        inner, *extra = get_args(annotation)
        return _classify(inner, [*extra, *metadata])
    if origin in (Union, types.UnionType):
        arms = [a for a in get_args(annotation) if a is not type(None)]
        if len(arms) == 1:
            return _classify(arms[0], metadata)
        raise TypeError(f"uniao de tipos nao suportada no schema de peca: {annotation}")
    if annotation is Quantity:
        dimension = _marker(metadata, Dimension)
        if dimension is None:
            raise TypeError("campo Quantity sem dimensao: use quantity_of(...)")
        return {"kind": "quantity", "dimension": str(dimension)}
    if annotation is Curve:
        dims = _marker(metadata, CurveDimensions)
        if dims is None:
            raise TypeError("campo Curve sem dimensoes dos eixos: use curve_of(...)")
        return {"kind": "curve", "curve_dimensions": (dims[0], dims[1])}
    if origin is Literal:
        return {"kind": "choice", "choices": tuple(str(c) for c in get_args(annotation))}
    if origin is list:
        return {"kind": "list"}
    if origin is dict:
        return {"kind": "quantity_map", **_classify(get_args(annotation)[1], [])} | {
            "kind": "quantity_map"
        }
    if annotation is int:
        return {"kind": "integer"}
    if annotation is str:
        return {"kind": "text"}
    raise TypeError(f"tipo nao suportado no schema de peca: {annotation}")


def field_specs(model: type[PartBase]) -> list[FieldSpec]:
    """Os campos de uma categoria que se leem de um datasheet, na ordem do schema."""
    specs = []
    for name, info in model.model_fields.items():
        if name in _NOT_EXTRACTED:
            continue
        specs.append(
            FieldSpec(
                name=name,
                required=info.is_required(),
                description=info.description or "",
                **_classify(info.annotation, info.metadata),
            )
        )
    return specs


def template(model: type[PartBase], category: str) -> str:
    """Arquivo de peca em branco para preencher a mao. Nao valida enquanto tiver
    PREENCHER: e de proposito, um gabarito esquecido nao entra na biblioteca."""
    doc = " ".join((model.__doc__ or "").split())
    lines = [
        f"# {doc}",
        "# Cada valor aponta para a pagina do datasheet em que foi lido.",
        "# Campos marcados (opcional) podem ser apagados.",
        "id: PREENCHER  # minusculas, digitos, ponto, hifen",
        f"category: {category}",
        "manufacturer: PREENCHER",
        "model: PREENCHER",
        "datasheet_url: PREENCHER",
    ]
    for spec in field_specs(model):
        note = " ".join(
            x for x in ("(opcional)" if not spec.required else "", spec.description) if x
        )
        comment = f"  # {note}" if note else ""
        if spec.kind == "quantity":
            lines += [
                f"{spec.name}:{comment}",
                "  value: PREENCHER",
                f"  unit: PREENCHER  # dimensao de {spec.dimension}",
                "  source: {url: PREENCHER, page: PREENCHER}",
                "  confidence: datasheet",
            ]
        elif spec.kind == "curve":
            x, y = spec.curve_dimensions
            lines += [
                f"{spec.name}:{comment}",
                f"  x_unit: PREENCHER  # dimensao de {x}",
                f"  y_unit: PREENCHER  # dimensao de {y}",
                "  points: [[PREENCHER, PREENCHER], [PREENCHER, PREENCHER]]",
                "  source: {url: PREENCHER, page: PREENCHER, note: PREENCHER}",
                "  confidence: estimado  # curva lida de grafico nunca e melhor que estimado",
            ]
        elif spec.kind == "quantity_map":
            lines += [
                f"{spec.name}:{comment}",
                "  PREENCHER:",
                "    value: PREENCHER",
                f"    unit: PREENCHER  # dimensao de {spec.dimension}",
                "    source: {url: PREENCHER, page: PREENCHER}",
                "    confidence: datasheet",
            ]
        elif spec.kind == "choice":
            lines.append(
                f"{spec.name}: PREENCHER  # um de: {', '.join(spec.choices)}. {note}".rstrip(" .")
            )
        elif spec.kind == "list":
            lines.append(f"{spec.name}: [PREENCHER]{comment}")
        else:
            lines.append(f"{spec.name}: PREENCHER{comment}")
    return "\n".join(lines) + "\n"
