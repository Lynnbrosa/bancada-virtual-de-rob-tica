"""Programa do subprocesso que roda um script de peca. Chamado por script.py.

Uso: python _script_runner.py <script.py> <params.json> <saida.brep> <erro.json>

Carrega o script, chama build(params) e grava o solido em BREP. Qualquer falha vira
um JSON em <erro.json> com o tipo e o resumo, e o processo sai com codigo 1. Nao
importa nada da bancada: so a biblioteca padrao e, para gravar, o build123d.
"""

import json
import runpy
import sys
import traceback
from pathlib import Path


def _fail(err_path: str, kind: str, message: str, line: int | None = None) -> int:
    Path(err_path).write_text(
        json.dumps({"kind": kind, "message": message, "line": line}), encoding="utf-8"
    )
    return 1


def _line_in(script: str, exc: BaseException) -> int | None:
    """Ultima linha do proprio script no traceback (None se o erro nasceu fora)."""
    target = Path(script).resolve()
    line = None
    for frame in traceback.extract_tb(exc.__traceback__):
        try:
            if Path(frame.filename).resolve() == target:
                line = frame.lineno
        except OSError:
            continue
    return line


def _summary(exc: BaseException) -> str:
    return "".join(traceback.format_exception_only(type(exc), exc)).strip().splitlines()[-1]


def main(argv: list[str]) -> int:
    script, params_path, out_path, err_path = argv[1:5]
    # sys.path[0] e a pasta deste arquivo; o script deve enxergar a pasta dele.
    sys.path[0] = str(Path(script).resolve().parent)
    params = json.loads(Path(params_path).read_text(encoding="utf-8"))
    try:
        namespace = runpy.run_path(script, run_name="__bancada_peca__")
    except SyntaxError as exc:
        return _fail(err_path, "sintaxe", str(exc.msg), exc.lineno)
    except (Exception, SystemExit) as exc:
        return _fail(err_path, "excecao", _summary(exc), _line_in(script, exc))
    build = namespace.get("build")
    if not callable(build):
        return _fail(err_path, "contrato", "sem_build")
    try:
        solid = build(params)
    except (Exception, SystemExit) as exc:
        return _fail(err_path, "excecao", _summary(exc), _line_in(script, exc))
    try:
        import build123d as bd
    except (ImportError, OSError) as exc:
        return _fail(err_path, "kernel", str(exc))
    if isinstance(solid, bd.BuildPart):
        solid = solid.part
    if not isinstance(solid, bd.Shape):
        return _fail(err_path, "contrato", f"tipo:{type(solid).__name__}")
    try:
        bd.export_brep(solid, out_path)
    except Exception as exc:
        return _fail(err_path, "excecao", _summary(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
