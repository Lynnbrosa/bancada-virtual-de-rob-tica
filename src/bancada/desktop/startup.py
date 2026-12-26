"""O que pode impedir o programa de abrir, dito onde a pessoa consegue ler.

Aberto pelo atalho nao existe terminal: a mensagem vai para uma caixa do Windows, e o
detalhe de um erro inesperado para erro.log na pasta de estado.
"""

from __future__ import annotations

import sys
import traceback
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from bancada.desktop.projects import state_dir

# A mesma pasta que o servidor usa quando ninguem diz outra (server/app.create_app).
WEB_DIST = Path(__file__).resolve().parents[3] / "web" / "dist"
WEBVIEW2_URL = "https://developer.microsoft.com/microsoft-edge/webview2/"


class StartupError(Exception):
    """Mensagem pronta para a tela; `code` e o codigo de saida do comando."""

    def __init__(self, message: str, code: int = 1) -> None:
        super().__init__(message)
        self.code = code


def show_error(text: str) -> None:
    has_terminal = sys.stderr is not None and Path(sys.executable).stem.lower() != "pythonw"
    if has_terminal or sys.platform != "win32":
        print(text, file=sys.stderr)
        return
    import ctypes

    error_icon, to_front = 0x10, 0x10000  # MB_ICONERROR, MB_SETFOREGROUND
    ctypes.windll.user32.MessageBoxW(None, text, "Bancada", error_icon | to_front)


def _has_webview2() -> bool:
    """Sem o WebView2 o pywebview cai calado no motor do Internet Explorer, que nao abre
    a pagina. Quem decide e ele, entao a pergunta e feita a ele."""
    from webview.platforms import winforms

    return winforms.renderer == "edgechromium"


def check_requirements(web_dir: Path = WEB_DIST) -> None:
    try:
        import fastapi  # noqa: F401
        import uvicorn  # noqa: F401
        import webview  # noqa: F401
    except ImportError as exc:
        raise StartupError(
            "o programa precisa do extra 'desktop': uv sync --extra desktop", 2
        ) from exc
    if not (web_dir / "index.html").is_file():
        raise StartupError(
            f"falta a página compilada em '{web_dir}'. Na pasta web do projeto: "
            "npm ci && npm run build",
            2,
        )
    if sys.platform == "win32" and not _has_webview2():
        raise StartupError(
            f"falta o WebView2, o componente do Windows que desenha a janela: {WEBVIEW2_URL}", 2
        )


def record_error() -> Path | None:
    """Grava a excecao atual em erro.log, no lugar da anterior. None se nao deu."""
    path = state_dir() / "erro.log"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f"{datetime.now().isoformat(timespec='seconds')}\n{traceback.format_exc()}",
            encoding="utf-8",
        )
    except OSError:
        return None
    return path


def guarded(run: Callable[[], int], show: Callable[[str], None] = show_error) -> int:
    """Roda o comando; o que der errado vira mensagem e codigo de saida."""
    try:
        return run()
    except StartupError as exc:
        show(str(exc))
        return exc.code
    except Exception as exc:
        path = record_error()
        where = f"\nDetalhe em {path}" if path else ""
        show(f"a bancada parou por um erro inesperado: {type(exc).__name__}: {exc}{where}")
        return 1
