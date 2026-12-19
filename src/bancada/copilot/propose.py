"""O pedido em linguagem natural vira uma proposta estruturada.

O Claude faz so duas coisas: le o pedido e o transforma em missao (os requisitos
de quem projeta) e propoe candidatos, cada um uma escolha de pecas da biblioteca
e de cotas. Nenhum numero de desempenho vem dele: quem calcula e a bancada
(copilot/run.py). A resposta tem formato fixo (saida estruturada) e os ids de
peca sao restritos, no proprio schema, aos que existem na biblioteca.

Chamada direta pelo SDK oficial, sem framework de agente. Credencial: a do SDK
(ANTHROPIC_API_KEY ou o login `ant auth login`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from bancada.core.quantity import Quantity
from bancada.optimize.problem import OBJECTIVES
from bancada.parts.schema import Battery, DCGearMotor, MotorDriver, PartBase

DEFAULT_MODEL = "claude-opus-5-5"
MODEL_ENV = "BANCADA_COPILOT_MODEL"
FALLBACK_ENV = "BANCADA_COPILOT_FALLBACK"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
MAX_TOKENS = 16000

# Os modelos analiticos dos vereditos supoem dois eixos (analytic/vehicle.py):
# um robo de 6 rodas compila e simula, mas nao recebe veredito.
WHEELS = 4

MIN_CANDIDATES = 3
MAX_CANDIDATES = 10

# Papel no robo -> tipo de peca aceito.
ROLES: dict[str, type] = {"motor": DCGearMotor, "driver": MotorDriver, "battery": Battery}

# Cotas que o modelo propoe, com a unidade em que as escreve.
DIMENSIONS: dict[str, str] = {
    "chassis_length": "mm",
    "chassis_width": "mm",
    "chassis_height": "mm",
    "chassis_mass": "g",
    "wheel_radius": "mm",
    "wheel_width": "mm",
    "wheel_mass": "g",
    "wheelbase": "mm",
    "track": "mm",
}

# Requisitos da missao que o modelo pode preencher (null = o pedido nao fala disso).
REQUIREMENTS: dict[str, str] = {
    "slope_deg": "inclinação de trabalho, em graus (0 se o pedido não fala em rampa)",
    "payload_kg": "carga útil a levar, em kg",
    "min_max_incline_deg": "inclinação que o robô tem que conseguir subir, em graus",
    "min_speed_m_s": "velocidade mínima na inclinação de trabalho, em m/s",
    "min_autonomy_min": "autonomia mínima, em minutos",
    "min_autonomy_distance_m": "distância mínima com uma carga de bateria, em metros",
    "max_mass_kg": "massa máxima do robô sem a carga, em kg",
    "budget_value": "orçamento máximo das peças",
    "budget_currency": "moeda do orçamento, código de três letras (BRL, USD)",
}


class CopilotError(ValueError):
    pass


def role_ids(library: dict[str, PartBase]) -> dict[str, list[str]]:
    return {
        role: sorted(pid for pid, part in library.items() if isinstance(part, kind))
        for role, kind in ROLES.items()
    }


def catalog(library: dict[str, PartBase]) -> str:
    """As pecas que o modelo pode usar, com os numeros dos arquivos de peca."""
    lines = []
    for role, ids in role_ids(library).items():
        lines.append(f"## {role}")
        for part_id in ids:
            part = library[part_id]
            specs = [
                f"{name}={value.value:g} {value.unit}"
                for name, value in part
                if isinstance(value, Quantity)
            ]
            price = min(part.offers, key=lambda o: o.price) if part.offers else None
            specs.append(f"preço={price.price:g} {price.currency}" if price else "sem preço")
            lines.append(f"- {part_id} ({part.manufacturer} {part.model}): {', '.join(specs)}")
    return "\n".join(lines)


def output_schema(library: dict[str, PartBase]) -> dict:
    ids = role_ids(library)
    candidate = {
        "name": {"type": "string", "description": "nome curto e único, em minúsculas com hífens"},
        "idea": {
            "type": "string",
            "description": "a ideia do candidato em uma frase, sem números de desempenho",
        },
        "wheels": {"type": "integer", "enum": [WHEELS]},
        **{role: {"type": "string", "enum": ids[role]} for role in ROLES},
        **{
            name: {"type": "number", "description": f"em {unit}"}
            for name, unit in DIMENSIONS.items()
        },
    }
    mission = {
        "name": {"type": "string"},
        **{
            name: {
                "type": ["string", "null"] if name == "budget_currency" else ["number", "null"],
                "description": text,
            }
            for name, text in REQUIREMENTS.items()
        },
    }

    def obj(properties: dict) -> dict:
        return {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        }

    return obj(
        {
            "understanding": {
                "type": "string",
                "description": "o que foi entendido do pedido, em uma ou duas frases",
            },
            "unsupported": {
                "type": "array",
                "items": {"type": "string"},
                "description": "partes do pedido que a bancada ainda não sabe avaliar",
            },
            "mission": obj(mission),
            "objective": {"type": "string", "enum": list(OBJECTIVES)},
            "candidates": {"type": "array", "items": obj(candidate)},
        }
    )


def build_prompt(request: str, library: dict[str, PartBase]) -> str:
    objectives = "\n".join(f"- {name}: {o.label}" for name, o in OBJECTIVES.items())
    return f"""Você é o copiloto de projeto de uma bancada virtual de robótica. Uma pessoa \
descreveu o robô que quer. Seu trabalho tem duas partes: transformar o pedido em requisitos \
e propor projetos candidatos. Você não calcula desempenho: a bancada simula cada candidato \
e dá o veredito. Por isso não escreva, em campo nenhum, velocidade, autonomia, torque, \
corrente ou custo estimados.

# O que a bancada sabe avaliar hoje
Robôs de 4 rodas (dois eixos, um motor por roda, uma bateria, drivers de motor) num plano ou \
numa rampa reta, levando uma carga. Tudo o que o pedido tiver além disso (mais de 4 rodas, \
braço, garra, esteira, pernas, câmera, cano, lama, água, degrau) vai na lista `unsupported`, \
em frases curtas, e os candidatos atendem a parte que dá para avaliar.

# Requisitos (`mission`)
Preencha só o que o pedido diz, com os números do pedido. O que o pedido não diz fica null: \
não invente requisito. `slope_deg` é 0 quando o pedido não fala em rampa.

# Objetivo (`objective`)
Escolha o que o pedido mais valoriza:
{objectives}

# Candidatos (`candidates`)
De {MIN_CANDIDATES} a {MAX_CANDIDATES} candidatos, diferentes de verdade entre si (outras \
peças, outra proporção, outro tamanho de roda), não variações de um milímetro. Use apenas os \
ids de peça do catálogo abaixo. Cada candidato é um chassi em caixa com as rodas dos lados:
- `chassis_length`, `chassis_width`, `chassis_height` em mm e `chassis_mass` em g (a estrutura, \
sem as peças);
- `wheel_radius`, `wheel_width` em mm e `wheel_mass` em g;
- `wheels` é sempre 4;
- `wheelbase` (distância entre os dois eixos) e `track` (distância entre os \
centros das rodas esquerda e direita) em mm.
A geometria tem que fechar: o raio da roda maior que metade da altura do chassi, `track` \
menos `wheel_width` maior que `chassis_width`, e o espaço entre eixos vizinhos maior que o \
diâmetro da roda. O chassi precisa ter lugar para a bateria e os drivers.

# Catálogo de peças
{catalog(library)}

# Pedido
{request}"""


class ClaudeProposer:
    """Pede a proposta ao Claude pela API.

    O pedido e o catalogo de pecas vao para a API da Anthropic."""

    def __init__(self, model: str | None = None, fallback: str | None = None):
        self.model = model or os.environ.get(MODEL_ENV, DEFAULT_MODEL)
        self.fallback = (fallback or os.environ.get(FALLBACK_ENV, "default")).lower()

    def request(self, request: str, library: dict[str, PartBase]) -> dict:
        """Os argumentos da chamada. Separado de `propose` para poder ser testado
        contra a assinatura do SDK sem credencial e sem rede."""
        args = {
            "model": self.model,
            "max_tokens": MAX_TOKENS,
            "thinking": {"type": "adaptive"},
            "output_config": {
                "effort": "high",
                "format": {"type": "json_schema", "schema": output_schema(library)},
            },
            "messages": [{"role": "user", "content": build_prompt(request, library)}],
        }
        if self.fallback != "off":
            args["betas"] = [FALLBACK_BETA]
            args["fallbacks"] = self.fallback
        return args

    def propose(self, request: str, library: dict[str, PartBase]) -> dict:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - depende da instalacao
            raise CopilotError(
                "o copiloto precisa do SDK da Anthropic: instale com `uv sync --extra ingest`"
            ) from exc

        client = anthropic.Anthropic()
        args = self.request(request, library)
        messages = client.beta.messages if "betas" in args else client.messages
        no_credential = (
            "sem credencial da API do Claude. Rode `ant auth login` ou defina ANTHROPIC_API_KEY."
        )
        try:
            with messages.stream(**args) as stream:
                message = stream.get_final_message()
        except TypeError as exc:
            # Sem credencial nenhuma o SDK levanta TypeError antes de usar a rede.
            if "authentication" not in str(exc):
                raise
            raise CopilotError(no_credential) from exc
        except anthropic.AuthenticationError as exc:
            raise CopilotError(no_credential) from exc
        except anthropic.RateLimitError as exc:
            raise CopilotError("limite de uso da API atingido; tente de novo mais tarde") from exc
        except anthropic.APIStatusError as exc:
            raise CopilotError(f"erro da API ({exc.status_code}): {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise CopilotError(f"sem conexão com a API do Claude: {exc}") from exc
        except anthropic.AnthropicError as exc:
            raise CopilotError(f"falha ao chamar a API do Claude: {exc}") from exc

        if message.stop_reason == "refusal":
            raise CopilotError("o modelo recusou o pedido")
        if message.stop_reason == "max_tokens":
            raise CopilotError(
                f"a resposta passou de {MAX_TOKENS} tokens e veio cortada; nada foi aproveitado"
            )
        text = next((b.text for b in message.content if b.type == "text"), None)
        if text is None:
            raise CopilotError("a resposta do modelo veio sem texto")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise CopilotError(f"a resposta do modelo não é JSON válido: {exc}") from exc
        # O modelo que respondeu de fato (muda quando a API troca de modelo numa recusa).
        data["served_by"] = message.model
        return data


class RecordedProposer:
    """Devolve uma proposta gravada em JSON (o formato de `output_schema`).

    Serve para repetir um pedido sem chamar a API de novo e para os testes."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def propose(self, request: str, library: dict[str, PartBase]) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CopilotError(
                f"não consegui ler a proposta gravada em {self.path}: {exc}"
            ) from exc
        if isinstance(data, dict):
            data.setdefault("served_by", f"gravado em {self.path.name}")
        return data
