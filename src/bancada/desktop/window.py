"""A janela nativa (pywebview, BSD-3) e a ponte entre a pagina e o disco.

No Windows a janela usa o WebView2, o motor do Edge que ja vem no sistema. O servidor e
o mesmo do `bancada serve`, numa porta livre de 127.0.0.1, na mesma execucao.
"""

from __future__ import annotations

import functools
import socket
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from bancada.desktop.projects import ProjectConflict, ProjectError, ProjectStore
from bancada.desktop.shortcut import ICON

TITLE = "bancada"
APP_ID = "Bancada.Programa"
# A pagina guarda a disposicao dos blocos por endereco, entao a porta tem que ser a mesma
# entre uma vez e outra. Ocupada (outra janela aberta), vale qualquer porta livre.
PREFERRED_PORT = 47610


def _reply(method: Callable) -> Callable:
    """Resposta sempre como dicionario: erro esperado vira mensagem na tela, e um pedido
    por vez, porque o pywebview atende cada chamada da pagina numa thread."""

    @functools.wraps(method)
    def call(self, *args):
        with self._lock:
            try:
                return {"ok": True, **(method(self, *args) or {})}
            except ProjectConflict as exc:
                return {"ok": False, "conflict": True, "message": str(exc)}
            except ProjectError as exc:
                return {"ok": False, "message": str(exc)}
            except OSError as exc:
                where = f" ({exc.filename})" if exc.filename else ""
                return {
                    "ok": False,
                    "message": f"o sistema recusou o arquivo: {exc.strerror}{where}",
                }

    return call


class Bridge:
    """O que a pagina pode pedir (`window.pywebview.api`). Os atributos comecam com
    sublinhado porque o pywebview publica para a pagina todo o resto."""

    def __init__(
        self,
        store: ProjectStore,
        choose_open: Callable[[], str | None],
        choose_save: Callable[[str], str | None],
        set_title: Callable[[str], None] = lambda title: None,
        start: str | None = None,
    ) -> None:
        self._store = store
        self._choose_open = choose_open
        self._choose_save = choose_save
        self._set_title = set_title
        self._start = start
        self._lock = threading.Lock()
        self._dirty = False

    def _project(self, name: str) -> dict:
        return {"project": name, "path": str(self._store.folders[name])}

    @_reply
    def hello(self) -> dict:
        """Estado inicial. `start` e o projeto pedido na linha de comando."""
        start, self._start = self._start, None
        return {"recents": self._store.recents(), "draft": self._store.draft(), "start": start}

    @_reply
    def open(self) -> dict:
        folder = self._choose_open()
        return self._project(self._store.open(folder)) if folder else {"cancelled": True}

    @_reply
    def open_recent(self, path: str) -> dict:
        return self._project(self._store.open_recent(path))

    @_reply
    def save(self, name: str | None, doc: dict, force: bool = False) -> dict:
        if self._store.folder_of(name) is None:
            return self._save_as(name, doc)
        written = self._store.save(name, doc, force=force)
        return {**self._project(name), "written": written}

    @_reply
    def save_as(self, name: str | None, doc: dict) -> dict:
        return self._save_as(name, doc)

    def _save_as(self, name: str | None, doc: dict) -> dict:
        folder = self._choose_save(doc["robot"].get("name") or "robo")
        if not folder:
            return {"cancelled": True}
        return self._project(self._store.save_as(folder, doc, name))

    @_reply
    def recents(self) -> dict:
        return {"recents": self._store.recents()}

    @_reply
    def keep_draft(self, name: str | None, doc: dict) -> None:
        self._store.keep_draft(name, doc)

    @_reply
    def recover_draft(self) -> dict:
        return self._store.recover_draft()

    @_reply
    def discard_draft(self) -> None:
        self._store.clear_draft()

    @_reply
    def status(self, robot: str, dirty: bool) -> None:
        self._dirty = bool(dirty)
        name = f"{robot}{' (não salvo)' if dirty else ''} - {TITLE}" if robot else TITLE
        self._set_title(name)


class LocalServer:
    """O servidor web numa thread, so para esta maquina."""

    def __init__(self, app: Any) -> None:
        import uvicorn

        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            self._socket.bind(("127.0.0.1", PREFERRED_PORT))
        except OSError:
            self._socket.bind(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self._socket.getsockname()[1]}/"
        # Sem cor: para decidir sozinho o uvicorn consulta sys.stdout, que no pythonw e None.
        self._server = uvicorn.Server(uvicorn.Config(app, log_level="warning", use_colors=False))
        self._thread = threading.Thread(
            target=self._server.run, kwargs={"sockets": [self._socket]}, daemon=True
        )

    def start(self, timeout: float = 20.0) -> None:
        self._thread.start()
        waited = threading.Event()
        for _ in range(int(timeout / 0.05)):
            if self._server.started:
                return
            waited.wait(0.05)
        raise RuntimeError("o servidor local não respondeu ao iniciar")

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=5)


def _own_taskbar_button() -> None:
    """Sem isto a barra de tarefas do Windows junta a janela com as do Python e mostra o
    icone dele. Tem que vir antes da primeira janela."""
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)


def run_window(
    parts_dir: Path,
    workspace: Path,
    project: Path | None = None,
    *,
    store: ProjectStore | None = None,
    web_dir: Path | None = None,
    on_ready: Callable[[Any, Bridge], None] | None = None,
) -> None:
    """Abre a janela e so volta quando ela fecha. `on_ready` e para os testes."""
    import webview

    from bancada.server.app import create_app

    store = store or ProjectStore(workspace)
    start = store.open(project) if project is not None else None
    server = LocalServer(create_app(parts_dir, workspace, web_dir, store.folders))
    server.start()
    window: Any = None

    def choose_open() -> str | None:
        picked = window.create_file_dialog(webview.FileDialog.FOLDER)
        return picked[0] if picked else None

    def choose_save(name: str) -> str | None:
        picked = window.create_file_dialog(webview.FileDialog.SAVE, save_filename=name)
        if not picked:
            return None
        return picked if isinstance(picked, str) else picked[0]

    _own_taskbar_button()
    bridge = Bridge(store, choose_open, choose_save, lambda t: window.set_title(t), start)
    webview.settings["ALLOW_DOWNLOADS"] = True  # STL, STEP, relatorio
    window = webview.create_window(
        TITLE, server.url, js_api=bridge, width=1440, height=900, min_size=(1024, 700)
    )

    def closing() -> bool | None:
        if not bridge._dirty:
            return None
        leave = window.create_confirmation_dialog(
            TITLE,
            "Há mudanças não salvas. Fechar mesmo assim? "
            "O rascunho fica guardado para a próxima vez.",
        )
        return None if leave else False

    window.events.closing += closing
    try:
        webview.start(
            (lambda: on_ready(window, bridge)) if on_ready else None,
            private_mode=False,  # guarda tema e disposicao entre uma vez e outra
            storage_path=str(store.state / "janela"),
            # A documentacao do pywebview diz so GTK e Qt, mas a janela do Windows tambem o
            # usa (platforms/winforms.py). No GTK um formato nao suportado impediria de abrir.
            icon=str(ICON) if sys.platform == "win32" else None,
        )
    finally:
        server.stop()
