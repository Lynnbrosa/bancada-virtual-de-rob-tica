"""Expressoes com unidade para os parametros da oficina ("espessura * 2 + 3 mm").

Avaliador proprio e restrito. Nao usa eval: o texto e quebrado em simbolos, cada
numero seguido de unidade vira um nome interno, e o resto e lido com `ast` e
percorrido com uma lista branca de nos (numero, nome, + - * /, sinal, parenteses).
Qualquer outra construcao (chamada de funcao, atributo, indice, potencia, texto) e
recusada com mensagem em portugues.

Regras:

- Unidade so vale logo depois de um numero: "3 mm", "90 deg". Nao existe
  "largura mm".
- Resultado em SI: metros para comprimento, radianos para angulo.
- A dimensao e conferida aqui, com dois expoentes (comprimento e angulo). O pint
  trata radiano como numero puro e deixaria "90 deg + 1" passar; aqui nao passa.
  O pint (bancada.core.units) so fornece o fator de conversao de cada unidade.
- Somar ou subtrair exige a mesma dimensao. Multiplicar e dividir combinam os
  expoentes, entao "10 mm / 2 mm" e numero puro e "2 * 3 mm" e comprimento.
- Um parametro nao pode ter nome de unidade (por isso nao existe parametro "m").
"""

from __future__ import annotations

import ast
import keyword
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass

from bancada.core.units import to_si

# Nome na expressao -> nome da unidade no pint.
LENGTH_UNITS: dict[str, str] = {
    "um": "micrometer",
    "mm": "millimeter",
    "cm": "centimeter",
    "m": "meter",
    "in": "inch",
    "ft": "foot",
}
ANGLE_UNITS: dict[str, str] = {
    "deg": "degree",
    "grau": "degree",
    "graus": "degree",
    "rad": "radian",
}

# Limite de tamanho do texto: expressao de cota e curta; um texto enorme so serviria
# para estourar a pilha do analisador.
MAX_EXPR_CHARS = 200

_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_TOKEN_RE = re.compile(
    r"\s*(?:(?P<num>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)"
    r"|(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<op>\*\*|[-+*/().\[\]]))"
)


class ExprError(ValueError):
    """Expressao invalida: sintaxe, nome desconhecido, dimensao ou construcao proibida."""


@dataclass(frozen=True)
class Value:
    """Um valor em SI com a sua dimensao: expoente de comprimento e de angulo."""

    si: float
    length: int = 0
    angle: int = 0

    @property
    def kind(self) -> str:
        """Tipo do valor: numero, comprimento, angulo ou composta (area, por exemplo)."""
        if self.length == 0 and self.angle == 0:
            return "numero"
        if self.length == 1 and self.angle == 0:
            return "comprimento"
        if self.length == 0 and self.angle == 1:
            return "angulo"
        return "composta"


_KIND_TEXT = {
    "numero": "número puro",
    "comprimento": "comprimento",
    "angulo": "ângulo",
    "composta": "dimensão composta",
}


def _dim_text(v: Value) -> str:
    if v.kind != "composta":
        return _KIND_TEXT[v.kind]
    parts = []
    if v.length:
        parts.append(f"comprimento^{v.length}")
    if v.angle:
        parts.append(f"ângulo^{v.angle}")
    return " * ".join(parts)


def _unit_value(name: str) -> Value | None:
    """Fator SI de uma unidade aceita, ou None se o nome nao e unidade."""
    if name in LENGTH_UNITS:
        return Value(to_si(1.0, LENGTH_UNITS[name])[0], length=1)
    if name in ANGLE_UNITS:
        return Value(to_si(1.0, ANGLE_UNITS[name])[0], angle=1)
    return None


def is_unit(name: str) -> bool:
    return name in LENGTH_UNITS or name in ANGLE_UNITS


def check_param_name(name: str) -> None:
    """Nome de parametro: letras, digitos e sublinhado, comecando por letra; nao pode
    ser nome de unidade nem palavra reservada do Python (o analisador e o `ast`)."""
    if not _NAME_RE.match(name):
        raise ExprError(
            f"nome de parâmetro inválido: '{name}' (use letras sem acento, dígitos e "
            "sublinhado, começando por letra)"
        )
    if is_unit(name):
        raise ExprError(f"o parâmetro '{name}' tem nome de unidade; escolha outro nome")
    if keyword.iskeyword(name) or name in ("True", "False", "None"):
        raise ExprError(f"o parâmetro '{name}' tem nome reservado; escolha outro nome")


def _tokenize(text: str) -> tuple[str, dict[str, Value], list[str]]:
    """Devolve (texto para o ast, valores dos numeros com unidade, nomes citados).

    Cada par "numero unidade" vira um nome interno `_qN`. Nomes do usuario nunca
    comecam por sublinhado, entao nao ha colisao.
    """
    if not isinstance(text, str):
        raise ExprError(f"expressão tem que ser texto, recebi {type(text).__name__}")
    if not text.strip():
        raise ExprError("expressão vazia")
    if len(text) > MAX_EXPR_CHARS:
        raise ExprError(f"expressão longa demais (mais de {MAX_EXPR_CHARS} caracteres)")
    if "," in text:
        raise ExprError(f"vírgula não é aceita em '{text}': use ponto decimal (3.5 mm)")

    raw: list[tuple[str, str]] = []
    pos = 0
    while pos < len(text):
        if text[pos:].strip() == "":
            break
        m = _TOKEN_RE.match(text, pos)
        if m is None:
            bad = text[pos:].lstrip()[0]
            raise ExprError(f"caractere não permitido em '{text}': '{bad}'")
        kind = m.lastgroup or ""
        raw.append((kind, m.group(kind)))
        pos = m.end()

    out: list[str] = []
    quantities: dict[str, Value] = {}
    names: list[str] = []
    i = 0
    while i < len(raw):
        kind, tok = raw[i]
        if kind == "num":
            nxt = raw[i + 1] if i + 1 < len(raw) else None
            if nxt is not None and nxt[0] == "name" and is_unit(nxt[1]):
                unit = _unit_value(nxt[1])
                assert unit is not None
                key = f"_q{len(quantities)}"
                quantities[key] = Value(float(tok) * unit.si, unit.length, unit.angle)
                out.append(key)
                i += 2
                continue
            out.append(tok)
        elif kind == "name":
            if is_unit(tok):
                raise ExprError(
                    f"em '{text}': a unidade '{tok}' só pode vir logo depois de um número "
                    "(por exemplo '3 mm')"
                )
            if tok.startswith("_"):
                raise ExprError(f"em '{text}': nome não permitido: '{tok}'")
            names.append(tok)
            out.append(tok)
        else:
            out.append(tok)
        i += 1
    return " ".join(out), quantities, names


def names_in(text: str) -> list[str]:
    """Nomes de parametro citados na expressao (para ordenar a resolucao)."""
    return _tokenize(text)[2]


_FORBIDDEN = {
    ast.Call: "chamada de função não é permitida",
    ast.Attribute: "acesso a atributo não é permitido",
    ast.Subscript: "índice não é permitido",
    ast.Lambda: "lambda não é permitido",
    ast.Compare: "comparação não é permitida",
    ast.BoolOp: "operador lógico não é permitido",
    ast.IfExp: "condicional não é permitido",
}


def _eval_node(node: ast.AST, text: str, env: Mapping[str, Value]) -> Value:
    if isinstance(node, ast.Constant):
        v = node.value
        if isinstance(v, bool) or not isinstance(v, int | float):
            raise ExprError(f"em '{text}': só números são aceitos, não {v!r}")
        return Value(float(v))
    if isinstance(node, ast.Name):
        if node.id not in env:
            known = sorted(k for k in env if not k.startswith("_"))
            hint = f" (parâmetros conhecidos: {', '.join(known)})" if known else ""
            raise ExprError(f"em '{text}': nome desconhecido '{node.id}'{hint}")
        return env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd | ast.USub):
        v = _eval_node(node.operand, text, env)
        return v if isinstance(node.op, ast.UAdd) else Value(-v.si, v.length, v.angle)
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Pow):
            raise ExprError(f"em '{text}': potência (**) não é permitida")
        if not isinstance(node.op, ast.Add | ast.Sub | ast.Mult | ast.Div):
            raise ExprError(f"em '{text}': operador não permitido (só + - * /)")
        a = _eval_node(node.left, text, env)
        b = _eval_node(node.right, text, env)
        if isinstance(node.op, ast.Add | ast.Sub):
            if (a.length, a.angle) != (b.length, b.angle):
                verb = "somar" if isinstance(node.op, ast.Add) else "subtrair"
                raise ExprError(
                    f"em '{text}': não dá para {verb} {_dim_text(a)} com {_dim_text(b)}; "
                    "confira se falta unidade em algum número (por exemplo '3 mm')"
                )
            si = a.si + b.si if isinstance(node.op, ast.Add) else a.si - b.si
            return Value(si, a.length, a.angle)
        if isinstance(node.op, ast.Mult):
            return Value(a.si * b.si, a.length + b.length, a.angle + b.angle)
        if b.si == 0:
            raise ExprError(f"em '{text}': divisão por zero")
        return Value(a.si / b.si, a.length - b.length, a.angle - b.angle)
    for cls, msg in _FORBIDDEN.items():
        if isinstance(node, cls):
            raise ExprError(f"em '{text}': {msg}")
    raise ExprError(f"em '{text}': construção não permitida ({type(node).__name__})")


def evaluate(text: str, params: Mapping[str, Value] | None = None) -> Value:
    """Avalia a expressao. `params` sao os parametros ja resolvidos."""
    src, quantities, _ = _tokenize(text)
    try:
        tree = ast.parse(src, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise ExprError(f"não consegui ler a expressão '{text}' (erro de sintaxe)") from exc
    env: dict[str, Value] = dict(params or {})
    env.update(quantities)
    try:
        result = _eval_node(tree.body, text, env)
    except RecursionError as exc:
        raise ExprError(f"expressão aninhada demais: '{text}'") from exc
    if not math.isfinite(result.si):
        raise ExprError(f"em '{text}': o resultado não é um número finito")
    return result


def expect(value: Value, kind: str, what: str) -> float:
    """Confere a dimensao e devolve o valor SI. `kind`: "comprimento", "angulo" ou
    "numero". `what` descreve o campo para a mensagem."""
    if value.kind != kind:
        tip = {
            "comprimento": " (escreva a unidade, por exemplo '3 mm')",
            "angulo": " (escreva a unidade, por exemplo '90 deg')",
            "numero": " (aqui vai um número sem unidade)",
        }[kind]
        raise ExprError(f"{what}: esperava {_KIND_TEXT[kind]} e veio {_dim_text(value)}{tip}")
    return value.si


def format_value(value: Value) -> str:
    """Texto para pessoas: comprimento em mm, angulo em graus."""
    if value.kind == "comprimento":
        return f"{value.si * 1000.0:.6g} mm"
    if value.kind == "angulo":
        return f"{math.degrees(value.si):.6g} graus"
    if value.kind == "numero":
        return f"{value.si:.6g}"
    return f"{value.si:.6g} (SI, {_dim_text(value)})"


def resolve_params(params: Mapping[str, str | int | float]) -> dict[str, Value]:
    """Resolve todos os parametros, em qualquer ordem de declaracao.

    Um parametro pode citar outros. Ciclo ("a: b", "b: a") e erro. Numero solto e
    aceito como numero puro (uma contagem); se for usado onde se espera comprimento,
    o erro aparece la, dizendo que falta unidade.
    """
    texts: dict[str, str] = {}
    for name, raw in params.items():
        check_param_name(name)
        if isinstance(raw, bool) or not isinstance(raw, str | int | float):
            raise ExprError(f"parâmetro '{name}': valor inválido {raw!r}")
        texts[name] = raw if isinstance(raw, str) else repr(raw)

    done: dict[str, Value] = {}
    visiting: list[str] = []

    def resolve(name: str) -> Value:
        if name in done:
            return done[name]
        if name in visiting:
            cycle = " -> ".join([*visiting[visiting.index(name) :], name])
            raise ExprError(f"parâmetros em ciclo: {cycle}")
        visiting.append(name)
        try:
            for dep in names_in(texts[name]):
                if dep in texts:
                    resolve(dep)
            done[name] = evaluate(texts[name], done)
        except ExprError as exc:
            if str(exc).startswith(("parâmetro '", "parâmetros em ciclo")):
                raise
            raise ExprError(f"parâmetro '{name}': {exc}") from exc
        finally:
            visiting.pop()
        return done[name]

    for name in texts:
        resolve(name)
    return done
