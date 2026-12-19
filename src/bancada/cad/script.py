"""Peca por script: um arquivo .py do projeto que define `build(params)` e devolve
um solido do build123d.

Contrato do script:

    import build123d as bd

    def build(params):
        return bd.Box(params["largura"], params["largura"], params["altura"])

`params` e um dicionario nome -> float, ja nas unidades do build123d: comprimento em
MILIMETROS, angulo em GRAUS, numero puro como esta. Quem chama passa expressoes com
unidade ("45 mm"), as mesmas da oficina (bancada.cad.expr). O retorno e um Shape
(Part, Solid, Compound) ou um BuildPart.

Como roda: em um subprocesso separado (sys.executable), com tempo limite. O solido
volta por um arquivo BREP temporario. Erro do script e estouro de tempo viram
ScriptError, com mensagem em portugues; quem chamou continua de pe.

Limites, para ninguem se enganar:

- Subprocesso isola FALHA e TEMPO. NAO e caixa de areia: o script roda com o mesmo
  acesso a disco e rede do usuario que abriu a bancada.
- Por isso so roda arquivo que ja esta na pasta do projeto: caminho com "..",
  caminho absoluto fora da pasta e atalho que aponta para fora sao recusados. O
  servidor nunca deve aceitar o TEXTO de um script vindo da pagina.
- No estouro de tempo o processo do script e encerrado; processos que o proprio
  script tenha aberto nao sao.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from bancada.cad.build import (
    MIN_VOLUME_MM3,
    MM_PER_M,
    BuildResult,
    CadError,
    ResolvedParam,
    load_kernel,
    result_from_solid,
)
from bancada.cad.expr import ExprError, format_value, resolve_params

ENV_TIMEOUT = "BANCADA_CAD_SCRIPT_TIMEOUT"
# Tempo limite padrao, em segundos, quando BANCADA_CAD_SCRIPT_TIMEOUT nao esta
# definida. So importar o kernel no subprocesso leva alguns segundos (medido neste
# PC em 2026-12-19: cerca de 3 s), e uma peca com muitos filetes leva outros tantos;
# 60 s da folga sem deixar um laco infinito preso por muito tempo.
DEFAULT_SCRIPT_TIMEOUT_S = 60.0

_RUNNER = Path(__file__).with_name("_script_runner.py")


class ScriptError(CadError):
    """Falha ao rodar um script de peca. `kind`: caminho, sintaxe, excecao,
    contrato, tempo, processo, kernel ou config."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


def script_timeout() -> float:
    """Tempo limite em segundos, lido do ambiente a cada chamada."""
    raw = os.environ.get(ENV_TIMEOUT)
    if raw is None or raw.strip() == "":
        return DEFAULT_SCRIPT_TIMEOUT_S
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value > 0):
        raise ScriptError(
            "config",
            f"{ENV_TIMEOUT}='{raw}' não é um tempo válido: use um número de segundos "
            "maior que zero",
        )
    return value


def resolve_script(project_dir: Path | str, script: Path | str) -> Path:
    """Caminho real do script, garantido dentro da pasta do projeto."""
    try:
        project = Path(project_dir).resolve(strict=True)
    except OSError as exc:
        raise ScriptError("caminho", f"a pasta do projeto não existe: {project_dir}") from exc
    if not project.is_dir():
        raise ScriptError("caminho", f"a pasta do projeto não é uma pasta: {project_dir}")
    given = Path(script)
    # Separa por / e por \: o caminho pode vir de um navegador em outro sistema, e
    # no Linux a barra invertida nao e separador para o pathlib.
    if ".." in str(script).replace("\\", "/").split("/"):
        raise ScriptError("caminho", f"caminho de script recusado (contém '..'): {script}")
    try:
        real = (given if given.is_absolute() else project / given).resolve()
    except OSError as exc:
        raise ScriptError("caminho", f"caminho de script inválido: {script}") from exc
    if not real.is_relative_to(project):
        raise ScriptError(
            "caminho",
            f"caminho de script recusado: '{script}' fica fora da pasta do projeto",
        )
    if real.suffix != ".py":
        raise ScriptError("caminho", f"o script tem que ser um arquivo .py: {script}")
    if not real.is_file():
        raise ScriptError("caminho", f"script não encontrado na pasta do projeto: {script}")
    return real


def script_params(
    params: Mapping[str, str | int | float] | None,
) -> tuple[dict[str, float], tuple[ResolvedParam, ...]]:
    """Resolve as expressoes e converte para as unidades do script (mm e graus)."""
    try:
        values = resolve_params(params or {})
    except ExprError as exc:
        raise ScriptError("config", str(exc)) from exc
    out: dict[str, float] = {}
    resolved: list[ResolvedParam] = []
    for name, v in values.items():
        if v.kind == "comprimento":
            out[name] = v.si * MM_PER_M
        elif v.kind == "angulo":
            out[name] = math.degrees(v.si)
        elif v.kind == "numero":
            out[name] = v.si
        else:
            raise ScriptError(
                "config",
                f"parâmetro '{name}': só comprimento, ângulo ou número puro vão para o script",
            )
        resolved.append(
            ResolvedParam(name, str((params or {})[name]), v.si, v.kind, format_value(v))
        )
    return out, tuple(resolved)


def _log_tail(log: Path, lines: int = 5) -> str:
    try:
        text = log.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def _error_from_child(label: str, err_file: Path, log: Path, returncode: int) -> ScriptError:
    try:
        info = json.loads(err_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        tail = _log_tail(log)
        return ScriptError(
            "processo",
            f"O script '{label}' terminou de forma inesperada (código {returncode})."
            + (f" Últimas linhas da saída:\n{tail}" if tail else ""),
        )
    kind, message, line = info.get("kind"), str(info.get("message", "")), info.get("line")
    where = f" na linha {line}" if line else ""
    if kind == "sintaxe":
        return ScriptError(kind, f"O script '{label}' tem erro de sintaxe{where}: {message}")
    if kind == "excecao":
        return ScriptError(kind, f"O script '{label}' falhou{where}: {message}")
    if kind == "contrato":
        if message == "sem_build":
            return ScriptError(kind, f"O script '{label}' não define a função build(params).")
        got = message.removeprefix("tipo:")
        return ScriptError(
            kind,
            f"build(params) do script '{label}' devolveu {got}; tem que devolver um sólido "
            "do build123d (Part, Solid, Compound ou BuildPart).",
        )
    if kind == "kernel":
        return ScriptError(kind, f"O subprocesso não conseguiu carregar o build123d: {message}")
    return ScriptError("processo", f"O script '{label}' falhou: {message}")


def run_script(
    project_dir: Path | str,
    script: Path | str,
    params: Mapping[str, str | int | float] | None = None,
    *,
    timeout_s: float | None = None,
) -> Any:
    """Roda o script num subprocesso e devolve o solido (build123d, mm).

    `timeout_s` None: usa BANCADA_CAD_SCRIPT_TIMEOUT ou o padrao. Levanta
    ScriptError em qualquer falha; nunca deixa a excecao do script subir crua.
    """
    real = resolve_script(project_dir, script)
    project = Path(project_dir).resolve()
    label = real.relative_to(project).as_posix()
    values, _ = script_params(params)
    limit = script_timeout() if timeout_s is None else float(timeout_s)
    bd = load_kernel()

    with tempfile.TemporaryDirectory(prefix="bancada-cad-", ignore_cleanup_errors=True) as tmp:
        tmp_dir = Path(tmp)
        params_file = tmp_dir / "params.json"
        out_file = tmp_dir / "solido.brep"
        err_file = tmp_dir / "erro.json"
        log_file = tmp_dir / "saida.log"
        params_file.write_text(json.dumps(values), encoding="utf-8")
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        # Saida em arquivo, nao em pipe: um script que imprime muito nao trava
        # esperando alguem ler.
        with log_file.open("wb") as log:
            try:
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(_RUNNER),
                        str(real),
                        str(params_file),
                        str(out_file),
                        str(err_file),
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    cwd=str(project),
                    env=env,
                    timeout=limit,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise ScriptError(
                    "tempo",
                    f"O script '{label}' passou do tempo limite de {limit:g} s e foi "
                    f"interrompido. O limite vem de {ENV_TIMEOUT} "
                    f"(padrão {DEFAULT_SCRIPT_TIMEOUT_S:g} s).",
                ) from exc
            except OSError as exc:
                raise ScriptError(
                    "processo", f"Não consegui iniciar o subprocesso do script: {exc}"
                ) from exc
        if proc.returncode != 0 or not out_file.is_file():
            raise _error_from_child(label, err_file, log_file, proc.returncode)
        try:
            solid = bd.import_brep(str(out_file))
        except Exception as exc:
            raise ScriptError(
                "processo", f"Não consegui ler o sólido devolvido pelo script '{label}': {exc}"
            ) from exc
    if not float(getattr(solid, "volume", 0.0)) > MIN_VOLUME_MM3:
        raise ScriptError(
            "contrato", f"O script '{label}' devolveu uma forma sem volume (não é um sólido)."
        )
    return solid


def build_script(
    project_dir: Path | str,
    script: Path | str,
    material_id: str,
    library: Any,
    params: Mapping[str, str | int | float] | None = None,
    *,
    timeout_s: float | None = None,
) -> BuildResult:
    """Roda o script e mede o solido com o material da biblioteca: o mesmo
    BuildResult da arvore de features (sem features nem pontos de fixacao)."""
    real = resolve_script(project_dir, script)
    _, resolved = script_params(params)
    solid = run_script(project_dir, script, params, timeout_s=timeout_s)
    return result_from_solid(real.stem, solid, material_id, library, params=resolved)
