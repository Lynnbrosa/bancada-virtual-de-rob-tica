"""Extracao: de um datasheet para uma lista de valores com pagina e citacao.

O extrator e uma interface. A implementacao real usa o Claude pela API, chamada
direto com o SDK oficial; os testes usam um extrator falso com resposta conhecida.
O extrator nunca converte unidade nem decide o que entra na peca: devolve o numero
como impresso, a unidade como impressa, a pagina e a frase de onde tirou. Converter
e do pint; decidir e de verify.py.
"""

from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from bancada.ingest import IngestError
from bancada.ingest.pdf import Document
from bancada.parts.registry import PART_MODELS
from bancada.parts.spec import FieldSpec, field_specs

# Configuracao por ambiente, com padrao.
MODEL_ENV = "BANCADA_INGEST_MODEL"
DEFAULT_MODEL = "claude-opus-5-5"
# "default": se o modelo recusar o pedido, a API refaz em outro modelo e a resposta
# diz qual respondeu. "off": sem troca; a recusa vira erro.
FALLBACK_ENV = "BANCADA_INGEST_FALLBACK"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
MAX_TOKENS = 32000


@dataclass(frozen=True)
class ExtractedQuantity:
    field: str
    value: float  # como impresso, sem conversao
    unit: str  # como impresso, escrito de um jeito que o pint le
    page: int
    quote: str
    condition: str = ""  # "typ, 25 °C", "at 12 V"


@dataclass(frozen=True)
class ExtractedAttribute:
    field: str
    value: str
    page: int
    quote: str


@dataclass(frozen=True)
class CurveHint:
    field: str
    page: int
    x_unit: str
    y_unit: str
    description: str = ""


@dataclass(frozen=True)
class Extraction:
    manufacturer: str
    model: str
    description: str = ""
    quantities: tuple[ExtractedQuantity, ...] = ()
    attributes: tuple[ExtractedAttribute, ...] = ()
    curves: tuple[CurveHint, ...] = ()
    # Quem respondeu e quanto custou, para o relatorio.
    served_by: str = ""
    usage: dict = field(default_factory=dict)


class Extractor(Protocol):
    def extract(self, document: Document, category: str) -> Extraction: ...


def extractable(category: str) -> list[FieldSpec]:
    """Campos que a ingestao automatica tenta ler. Mapas (atrito por superficie)
    ficam de fora: a chave e uma escolha de quem cadastra, nao um dado do PDF."""
    return [s for s in field_specs(PART_MODELS[category]) if s.kind != "quantity_map"]


def _field_lines(specs: list[FieldSpec]) -> str:
    lines = []
    for s in specs:
        need = "obrigatório" if s.required else "opcional"
        what = {
            "quantity": f"número com unidade, dimensão de {s.dimension}",
            "integer": "número inteiro",
            "text": "texto",
            "list": "lista de textos, separados por ponto e vírgula",
            "choice": "um de: " + ", ".join(s.choices),
        }.get(s.kind)
        if s.kind == "curve":
            x, y = s.curve_dimensions
            what = f"curva de gráfico; eixo x com dimensão de {x}, eixo y com dimensão de {y}"
        detail = f" {s.description}." if s.description else ""
        lines.append(f"- {s.name} ({need}; {what}).{detail}")
    return "\n".join(lines)


def build_prompt(category: str) -> str:
    model = PART_MODELS[category]
    doc = " ".join((model.__doc__ or "").split())
    return f"""Leia o datasheet em anexo e extraia os dados de uma peça da categoria `{category}`.

O que é a categoria: {doc}

Campos:
{_field_lines(extractable(category))}

Regras:
- Só informe o que está escrito no datasheet. Campo que não aparece fica de fora; não estime, \
não calcule e não use o que você sabe do produto por outras fontes.
- `value` é o número exatamente como impresso e `unit` é a unidade impressa, escrita em ASCII \
de um jeito que uma biblioteca de unidades entenda (kgf*cm, rpm, mohm, degC, mA*h, ozf*in). \
Não converta: 200 rpm fica value 200 e unit "rpm". Uma razão como 50:1 fica value 50 e unit \
"dimensionless"; uma porcentagem como 90% fica value 90 e unit "percent".
- `page` é o número da página do PDF, contando da primeira como 1, não o número impresso no rodapé.
- `quote` é o trecho do datasheet, copiado sem alterar, que contém o número. Curto: a linha da \
tabela ou a frase.
- `condition` diz em que condição o valor vale, se o datasheet disser (typ, min, max, tensão, \
temperatura). Se houver mínimo, típico e máximo, use o típico e diga isso.
- Se o datasheet cobre várias versões do produto, extraia uma só e diga qual em `model`.
- Para campos de curva, informe só a página do gráfico e as unidades dos eixos como impressas; \
os pontos são lidos do desenho por outro programa.
- Campos que não são número com unidade vão em `attributes`, com o valor como texto."""


def output_schema(category: str) -> dict:
    """JSON Schema da resposta. O nome do campo e restrito aos campos da categoria."""
    specs = extractable(category)

    def names(*kinds):
        return [s.name for s in specs if s.kind in kinds] or ["nenhum"]

    def obj(properties: dict) -> dict:
        return {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        }

    text, integer, number = {"type": "string"}, {"type": "integer"}, {"type": "number"}
    return obj(
        {
            "manufacturer": text,
            "model": text,
            "description": text,
            "quantities": {
                "type": "array",
                "items": obj(
                    {
                        "field": {"type": "string", "enum": names("quantity")},
                        "value": number,
                        "unit": text,
                        "page": integer,
                        "quote": text,
                        "condition": text,
                    }
                ),
            },
            "attributes": {
                "type": "array",
                "items": obj(
                    {
                        "field": {
                            "type": "string",
                            "enum": names("integer", "text", "list", "choice"),
                        },
                        "value": text,
                        "page": integer,
                        "quote": text,
                    }
                ),
            },
            "curves": {
                "type": "array",
                "items": obj(
                    {
                        "field": {"type": "string", "enum": names("curve")},
                        "page": integer,
                        "x_unit": text,
                        "y_unit": text,
                        "description": text,
                    }
                ),
            },
        }
    )


def parse_extraction(data: dict, served_by: str = "", usage: dict | None = None) -> Extraction:
    return Extraction(
        manufacturer=data["manufacturer"],
        model=data["model"],
        description=data.get("description", ""),
        quantities=tuple(ExtractedQuantity(**q) for q in data.get("quantities", [])),
        attributes=tuple(ExtractedAttribute(**a) for a in data.get("attributes", [])),
        curves=tuple(CurveHint(**c) for c in data.get("curves", [])),
        served_by=served_by,
        usage=usage or {},
    )


class ClaudeExtractor:
    """Extrator que usa o Claude pela API (SDK oficial, sem framework de agente).

    Credencial: a do SDK (variavel ANTHROPIC_API_KEY ou o login `ant auth login`).
    O PDF inteiro vai para a API da Anthropic: nao use com documento confidencial.
    """

    def __init__(self, model: str | None = None, fallback: str | None = None):
        self.model = model or os.environ.get(MODEL_ENV, DEFAULT_MODEL)
        self.fallback = (fallback or os.environ.get(FALLBACK_ENV, "default")).lower()

    def request(self, document: Document, category: str) -> dict:
        """Os argumentos da chamada. Separado de `extract` para poder ser testado
        contra a assinatura do SDK sem credencial e sem rede."""
        pdf = base64.standard_b64encode(document.path.read_bytes()).decode("ascii")
        request = {
            "model": self.model,
            "max_tokens": MAX_TOKENS,
            "thinking": {"type": "adaptive"},
            "output_config": {
                "effort": "high",
                "format": {"type": "json_schema", "schema": output_schema(category)},
            },
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "source": {
                                "type": "base64",
                                "media_type": "application/pdf",
                                "data": pdf,
                            },
                        },
                        {"type": "text", "text": build_prompt(category)},
                    ],
                }
            ],
        }
        if self.fallback != "off":
            request["betas"] = [FALLBACK_BETA]
            request["fallbacks"] = self.fallback
        return request

    def extract(self, document: Document, category: str) -> Extraction:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - depende da instalacao
            raise IngestError(
                "a extração precisa do SDK da Anthropic: instale com `uv sync --extra ingest`"
            ) from exc

        client = anthropic.Anthropic()
        request = self.request(document, category)
        messages = client.beta.messages if "betas" in request else client.messages
        try:
            # Em streaming: um datasheet longo passa do tempo limite de um pedido comum.
            with messages.stream(**request) as stream:
                message = stream.get_final_message()
        except TypeError as exc:
            # Sem credencial nenhuma o SDK levanta TypeError antes de usar a rede.
            if "authentication" not in str(exc):
                raise
            raise IngestError(
                "sem credencial da API do Claude. Rode `ant auth login` ou defina "
                "ANTHROPIC_API_KEY."
            ) from exc
        except anthropic.AuthenticationError as exc:
            raise IngestError(
                "sem credencial válida da API do Claude. Rode `ant auth login` ou defina "
                "ANTHROPIC_API_KEY."
            ) from exc
        except anthropic.BadRequestError as exc:
            raise IngestError(f"a API recusou o pedido: {exc.message}") from exc
        except anthropic.RateLimitError as exc:
            raise IngestError("limite de uso da API atingido; tente de novo mais tarde") from exc
        except anthropic.APIStatusError as exc:
            raise IngestError(f"erro da API ({exc.status_code}): {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise IngestError(f"sem conexão com a API do Claude: {exc}") from exc
        except anthropic.AnthropicError as exc:  # inclui credencial ausente
            raise IngestError(f"falha ao chamar a API do Claude: {exc}") from exc

        if message.stop_reason == "refusal":
            raise IngestError("o modelo recusou o pedido para este datasheet")
        if message.stop_reason == "max_tokens":
            raise IngestError(
                f"a resposta passou de {MAX_TOKENS} tokens e veio cortada; nada foi aproveitado"
            )
        text = next((b.text for b in message.content if b.type == "text"), None)
        if text is None:
            raise IngestError("a resposta do modelo veio sem texto")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise IngestError(f"a resposta do modelo não é JSON válido: {exc}") from exc
        usage = {
            "input_tokens": message.usage.input_tokens,
            "output_tokens": message.usage.output_tokens,
        }
        return parse_extraction(data, served_by=message.model, usage=usage)


class RecordedExtractor:
    """Devolve uma extracao gravada em JSON (o formato de `output_schema`).

    Serve para repetir uma ingestao sem chamar a API de novo e para os testes."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def extract(self, document: Document, category: str) -> Extraction:
        data = json.loads(self.path.read_text(encoding="utf-8"))
        return parse_extraction(data, served_by=data.get("served_by", f"gravado em {self.path}"))
