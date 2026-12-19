"""Conferencia do que o extrator devolveu, sem modelo nenhum no meio.

O extrator diz: "o campo X vale 5.5 A, pagina 3, e o datasheet diz '...'". Aqui se
abre a pagina 3 e se confere tres coisas: o numero esta impresso nela, a citacao
esta nela e a citacao contem o numero. So entra no arquivo da peca o que passa.

O que esta conferencia NAO prova: que o numero e do campo certo (5.5 A pode ser a
corrente de outra linha da tabela) nem que a condicao e a certa. Isso e da revisao
humana; por isso toda peca gerada nasce `nao_revisado`.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum

from bancada.ingest.pdf import Document

# Fracao das palavras da citacao que precisa estar na pagina para a citacao valer
# como "fraca". Texto de tabela sai do PDF em ordem diferente da leitura, entao
# citacao exata de linha de tabela muitas vezes nao casa. Convencao do projeto.
WEAK_QUOTE_FRACTION = 0.8

# Tolerancia relativa ao comparar o valor com um numero impresso: so cobre
# arredondamento de ponto flutuante, nao diferenca de valor.
NUMBER_TOLERANCE = 1e-9

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_WORD = re.compile(r"[^\W_]+")
# Hifens e travessoes que datasheets usam no lugar do "-" (escritos por codigo).
_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2212"), "-")


class Check(StrEnum):
    CONFERIDO = "conferido"  # numero na pagina, citacao exata na pagina, numero na citacao
    CONFERIDO_FRACO = "conferido_fraco"  # numero na pagina; citacao so por palavras
    REJEITADO = "rejeitado"


@dataclass(frozen=True)
class CheckResult:
    check: Check
    reason: str = ""

    @property
    def ok(self) -> bool:
        return self.check is not Check.REJEITADO


def normalize(text: str) -> str:
    """Texto comparavel: forma NFKC, minusculas, um espaco entre palavras, um so
    tipo de hifen e sem hifen de quebra de linha."""
    text = unicodedata.normalize("NFKC", text).translate(_DASHES).replace("\u00ad", "")
    return " ".join(text.lower().split())


def numbers_in(text: str) -> set[float]:
    """Todos os numeros que um trecho de texto pode estar dizendo.

    "5.5" e 5.5; "0,15" e 0.15 (virgula decimal); "1,000" pode ser mil ou um, e
    entram os dois, porque o texto sozinho nao decide. O sinal fica de fora: o
    menos de datasheet e um caractere diferente a cada PDF, e compara-se o modulo.
    """
    found: set[float] = set()
    for token in _NUMBER.findall(unicodedata.normalize("NFKC", text)):
        candidates = {token.replace(",", "")}  # virgula como separador de milhar
        if token.count(",") == 1 and "." not in token:
            candidates.add(token.replace(",", "."))  # virgula decimal
        if token.count(".") > 1 and "," not in token:
            candidates.add(token.replace(".", ""))  # ponto como separador de milhar
        for candidate in candidates:
            try:
                found.add(float(candidate))
            except ValueError:
                continue
    return found


def has_number(text: str, value: float) -> bool:
    target = abs(value)
    return any(abs(n - target) <= NUMBER_TOLERANCE * max(1.0, target) for n in numbers_in(text))


def check_number(document: Document, value: float, page: int | None, quote: str) -> CheckResult:
    """Confere um numero citado. `value` e o numero como impresso, sem conversao."""
    if page is None or document.page(page) is None:
        return CheckResult(Check.REJEITADO, f"página {page} não existe no PDF")
    text = document.page(page).text
    if not text.strip():
        return CheckResult(
            Check.REJEITADO, f"página {page} não tem camada de texto (PDF escaneado)"
        )
    if not has_number(text, value):
        return CheckResult(Check.REJEITADO, f"o número {value:g} não está na página {page}")
    if not quote.strip():
        return CheckResult(Check.CONFERIDO_FRACO, "sem citação; só o número foi conferido")
    if not has_number(quote, value):
        return CheckResult(Check.REJEITADO, f"a citação não contém o número {value:g}")
    return _check_quote(text, quote)


def check_quote(document: Document, page: int | None, quote: str) -> CheckResult:
    """Confere uma citacao que nao carrega numero (tipo, protocolo, material)."""
    if page is None or document.page(page) is None:
        return CheckResult(Check.REJEITADO, f"página {page} não existe no PDF")
    if not quote.strip():
        return CheckResult(Check.REJEITADO, "sem citação")
    return _check_quote(document.page(page).text, quote)


def _check_quote(page_text: str, quote: str) -> CheckResult:
    page_norm, quote_norm = normalize(page_text), normalize(quote)
    if quote_norm in page_norm:
        return CheckResult(Check.CONFERIDO)
    # Por palavras, a pontuacao nao conta: "torque:" e "kgf-cm" casam com
    # "torque" e "kgf·cm".
    words = _WORD.findall(quote_norm)
    if not words:
        return CheckResult(Check.REJEITADO, "a citação não tem palavras")
    on_page = set(_WORD.findall(page_norm))
    fraction = sum(w in on_page for w in words) / len(words)
    if fraction >= WEAK_QUOTE_FRACTION:
        return CheckResult(
            Check.CONFERIDO_FRACO,
            f"a citação não aparece em sequência; {fraction:.0%} das palavras estão na página",
        )
    return CheckResult(
        Check.REJEITADO, f"a citação não está na página ({fraction:.0%} das palavras)"
    )
