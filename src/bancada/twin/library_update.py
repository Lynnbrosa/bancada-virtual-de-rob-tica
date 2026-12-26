"""Cada robo calibrado melhora a biblioteca: a PROPOSTA de alteracao dos arquivos.

A partir de uma calibracao (twin/calibrate.py), gera para cada parametro
identificado o texto novo do arquivo dono do campo (a peca, ou o cenario no caso
do atrito) e o diff contra o original:

  value:        o valor calibrado, na unidade que o arquivo ja usa;
  confidence:   medido;
  source.note:  data, metodo e id da calibracao, e o valor que estava antes;
  tol_rel:      2 vezes o desvio padrao relativo da calibracao (a convencao do
                projeto: tol_rel e a faixa de cerca de 95%, core/quantity.py).

O que este modulo NAO faz, de proposito:
  - nao sobrescreve o arquivo original: as propostas sao gravadas em outra pasta,
    e gravar dentro da biblioteca e recusado (um segundo YAML com o mesmo id
    quebraria a carga da biblioteca);
  - nao mexe em review_status, reviewed_by nem reviewed_on: quem aplica a proposta
    e uma pessoa, e uma peca que muda de valor precisa ser revista por ela;
  - nao propoe nada para parametro nao identificavel, nem a partir de telemetria
    de origem nao declarada ou sintetica (gerada pela propria simulacao): isso
    gravaria como `medido` um numero que ninguem mediu. Para os testes existe
    `allow_synthetic`, e a nota da fonte diz que a telemetria era sintetica.

So o bloco do campo e trocado no texto; comentarios e o resto do arquivo ficam
como estao, para o diff mostrar so o que mudou.
"""

from __future__ import annotations

import difflib
import math
from dataclasses import dataclass
from pathlib import Path

import yaml

from bancada.core.units import to_si
from bancada.scenario.schema import Scenario
from bancada.twin.calibrate import SI_UNITS, Calibration, ParameterResult
from bancada.twin.telemetry import ORIGIN_ROBOT, ORIGIN_SYNTHETIC
from bancada.verdict.sampling import SCENARIO


class ProposalError(RuntimeError):
    pass


@dataclass(frozen=True)
class Proposal:
    key: str  # "<id da peca>.<campo>" ou "cenario.friction"
    original: Path
    field: str
    unit: str  # unidade em que o valor esta escrito no arquivo
    value_before: float | None  # None se o arquivo nao tinha o campo
    value_after: float
    tol_rel: float
    note: str
    keys: tuple[str, ...]  # caminho da chave no arquivo
    quantity: dict  # o bloco novo do campo
    new_text: str  # o arquivo inteiro, com o campo trocado
    diff: str  # diff unificado contra o original


@dataclass(frozen=True)
class Skipped:
    key: str
    reason: str


def _round_sig(value: float, digits: int) -> float:
    if value == 0:
        return 0.0
    return round(value, digits - 1 - math.floor(math.log10(abs(value))))


def _find_block(lines: list[str], path: tuple[str, ...]) -> tuple[int, int, int] | None:
    """Acha o bloco YAML da chave `path` (aninhada). Devolve (primeira linha, linha
    depois da ultima, indentacao da chave), ou None se a chave nao existe.

    Um bloco e a linha "chave:" mais as linhas seguintes com indentacao maior
    (linhas em branco e comentarios no meio contam como parte do bloco se depois
    deles o bloco continua).
    """
    start, end, indent = 0, len(lines), -1
    for key in path:
        found = None
        child_indent = None
        for i in range(start, end):
            stripped = lines[i].lstrip(" ")
            if not stripped.strip() or stripped.startswith("#"):
                continue
            current = len(lines[i]) - len(stripped)
            if current <= indent:
                break
            if child_indent is None:
                child_indent = current
            if current == child_indent and (
                stripped.startswith(f"{key}:") or stripped.startswith(f'"{key}":')
            ):
                found = i
                break
        if found is None:
            return None
        indent = child_indent
        last = found + 1
        for i in range(found + 1, end):
            stripped = lines[i].lstrip(" ")
            if not stripped.strip() or stripped.startswith("#"):
                continue
            if len(lines[i]) - len(stripped) <= indent:
                break
            last = i + 1
        start, end = found + 1, last
        block = (found, last, indent)
    return block


def _quantity_block(key: str, indent: int, data: dict) -> list[str]:
    body = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100)
    pad = " " * indent
    return [f"{pad}{key}:"] + [f"{pad}  {line}" for line in body.splitlines()]


def _replace_field(path: Path, text: str, keys: tuple[str, ...], quantity: dict) -> str:
    """`text` com o bloco da chave `keys` trocado por `quantity` (ou acrescentado, se
    a chave nao existe). O resto do texto fica igual."""
    lines = text.splitlines()
    block = _find_block(lines, keys)
    if block is not None:
        first, last, indent = block
        new_lines = [*lines[:first], *_quantity_block(keys[-1], indent, quantity), *lines[last:]]
    elif len(keys) == 1:
        new_lines = [*lines, *_quantity_block(keys[-1], 0, quantity)]
    else:
        parent = _find_block(lines, keys[:-1])
        if parent is None:
            raise ProposalError(f"{path}: não achei '{'.'.join(keys[:-1])}' no arquivo")
        _, last, indent = parent
        new_lines = [*lines[:last], *_quantity_block(keys[-1], indent + 2, quantity), *lines[last:]]
    return "\n".join(new_lines) + "\n"


def _note(calibration: Calibration, result: ParameterResult, before_text: str) -> str:
    origin = (
        "telemetria SINTETICA, gerada pela propria simulacao (nao e medida de robo)"
        if calibration.telemetry_origin == ORIGIN_SYNTHETIC
        else f"telemetria de origem '{calibration.telemetry_origin}'"
    )
    return (
        f"calibrado em {calibration.day.isoformat()}, calibracao {calibration.id}: minimos "
        f"quadrados nao lineares (Levenberg-Marquardt) entre a simulacao e a telemetria do "
        f"ensaio, {calibration.samples} amostras, sinais {', '.join(calibration.signals)}; "
        f"{origin}; desvio padrao relativo {result.relative_std:.2%}; valor anterior: "
        f"{before_text}"
    )


def propose(
    calibration: Calibration,
    files: dict[str, Path],
    *,
    allow_synthetic: bool = False,
) -> tuple[list[Proposal], list[Skipped]]:
    """Propostas para os parametros identificados de `calibration`.

    `files` diz onde esta o arquivo de cada dono: {id da peca: caminho do YAML} e
    {"cenario": caminho do cenario}. Parametro sem arquivo, nao identificavel ou
    parado no limite da faixa e pulado, com o motivo.
    """
    if calibration.telemetry_origin == ORIGIN_SYNTHETIC and not allow_synthetic:
        raise ProposalError(
            "a calibração usou telemetria sintética (gerada pela simulação): o resultado "
            "não é uma medida e não vira proposta para a biblioteca"
        )
    if calibration.telemetry_origin not in (ORIGIN_ROBOT, ORIGIN_SYNTHETIC):
        raise ProposalError(
            f"a telemetria tem origem '{calibration.telemetry_origin}': só a de um robô de "
            "verdade vira valor medido. Se foi medida no robô, declare no arquivo: "
            '\'# origem: robo\' no CSV, ou {"meta": {"origem": "robo"}} no JSON lines'
        )
    proposals, skipped = [], []
    for result in calibration.parameters:
        if not result.identifiable:
            skipped.append(Skipped(result.key, "; ".join(result.warnings) or "não identificável"))
            continue
        if result.at_bound:
            skipped.append(Skipped(result.key, "parou no limite da faixa de busca"))
            continue
        path = files.get(result.owner)
        if path is None:
            skipped.append(Skipped(result.key, f"sem arquivo informado para '{result.owner}'"))
            continue
        proposals.append(_propose_one(calibration, result, Path(path)))
    return proposals, skipped


def _propose_one(calibration: Calibration, result: ParameterResult, path: Path) -> Proposal:
    text = path.read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    keys = ("world", result.field) if result.owner == SCENARIO else (result.field,)
    current = data
    for key in keys:
        current = current.get(key) if isinstance(current, dict) else None
    if result.owner != SCENARIO and data.get("id") != result.owner:
        raise ProposalError(f"{path}: o arquivo é da peça '{data.get('id')}', não '{result.owner}'")

    if current is None:
        unit = SI_UNITS[result.field]
        before, before_text = None, "ausente (a simulação usava o valor padrão)"
    else:
        unit = current["unit"]
        before = float(current["value"])
        before_text = f"{before:g} {unit} ({current.get('confidence', '?')})"
    # SI -> unidade do arquivo. 5 algarismos: bem alem da incerteza de qualquer
    # calibracao, sem fingir 15 casas.
    value = _round_sig(result.after / to_si(1.0, unit)[0], 5)
    # tol_rel = 2 desvios padrao (faixa de ~95%), arredondado para cima em 2 algarismos.
    tolerance = 2 * result.relative_std
    scale = 10 ** (1 - math.floor(math.log10(tolerance)))
    tolerance = math.ceil(tolerance * scale) / scale
    note = _note(calibration, result, before_text)
    quantity = {
        "value": value,
        "unit": unit,
        "source": {"note": note},
        "confidence": "medido",
        "tol_rel": tolerance,
    }

    new_text = _replace_field(path, text, keys, quantity)

    _check(path, text, new_text, result, keys)
    diff = "".join(
        difflib.unified_diff(
            text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=str(path),
            tofile=f"{path} (proposta {calibration.id})",
        )
    )
    return Proposal(
        key=result.key,
        original=path,
        field=result.field,
        unit=unit,
        value_before=before,
        value_after=value,
        tol_rel=tolerance,
        note=note,
        keys=keys,
        quantity=quantity,
        new_text=new_text,
        diff=diff,
    )


def _check(path: Path, old_text: str, new_text: str, result: ParameterResult, keys) -> None:
    """A proposta tem que validar no schema e so pode ter mudado o campo pedido."""
    old, new = yaml.safe_load(old_text), yaml.safe_load(new_text)
    expected = yaml.safe_load(old_text)
    holder_old, holder_new = expected, new
    for key in keys[:-1]:
        holder_old, holder_new = holder_old[key], holder_new[key]
    holder_old[keys[-1]] = holder_new.get(keys[-1])
    if expected != new:
        raise ProposalError(f"{path}: a troca do campo '{result.field}' alterou outras partes")
    if result.owner == SCENARIO:
        Scenario.model_validate(new)
    else:
        from pydantic import TypeAdapter

        from bancada.parts.registry import Part

        part = TypeAdapter(Part).validate_python(new)
        if part.review_status.value != old.get("review_status", "nao_revisado"):
            raise ProposalError(f"{path}: a proposta mudou review_status")


def write_proposals(
    proposals: list[Proposal], out_dir: Path, library_root: Path | None = None
) -> list[Path]:
    """Grava, para cada proposta, `<arquivo>.proposta.yaml` e `<arquivo>.proposta.diff`
    em `out_dir`. Recusa gravar dentro de `library_root` ou na pasta de um original:
    a carga da biblioteca le todo .yaml que encontra, e dois arquivos com o mesmo
    id a quebram. Varias propostas para o mesmo arquivo viram uma so (os campos
    sao aplicados em sequencia)."""
    out_dir = Path(out_dir).resolve()
    forbidden = [p.original.resolve().parent for p in proposals]
    if library_root is not None:
        forbidden.append(Path(library_root).resolve())
    for folder in forbidden:
        if out_dir == folder or folder in out_dir.parents:
            raise ProposalError(
                f"{out_dir} fica dentro de {folder}: propostas não são gravadas junto dos "
                "originais; escolha outra pasta"
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    by_file: dict[Path, list[Proposal]] = {}
    for proposal in proposals:
        by_file.setdefault(proposal.original, []).append(proposal)
    for original, group in by_file.items():
        text = original.read_text(encoding="utf-8")
        merged = text
        for proposal in group:
            merged = _replace_field(original, merged, proposal.keys, proposal.quantity)
        diff = "".join(
            difflib.unified_diff(
                text.splitlines(keepends=True),
                merged.splitlines(keepends=True),
                fromfile=str(original),
                tofile=f"{original} (proposta)",
            )
        )
        target = out_dir / f"{original.stem}.proposta.yaml"
        target.write_text(merged, encoding="utf-8")
        patch = out_dir / f"{original.stem}.proposta.diff"
        patch.write_text(diff, encoding="utf-8")
        written += [target, patch]
    return written
