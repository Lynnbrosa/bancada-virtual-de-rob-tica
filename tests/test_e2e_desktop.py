"""Modo programa no navegador de verdade: a pagina fala com a ponte de verdade
(desktop/window.Bridge), que grava em pastas temporarias. So a escolha de pasta e
simulada: no programa quem responde e a janela do sistema.

A janela nativa em si tem um teste a parte, no fim, que so roda com BANCADA_DESKTOP=1:
precisa de uma sessao grafica.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest
import yaml

from bancada.desktop.projects import ProjectStore
from bancada.desktop.window import Bridge, LocalServer, run_window
from tests import test_e2e as base

browser = base.browser
SHOTS = base.SHOTS
needs_browser = [*base.pytestmark]
METHODS = [n for n in dir(Bridge) if not n.startswith("_")]


class Program:
    """Uma execucao do programa: loja, ponte e servidor, com a pagina aberta."""

    def __init__(self, browser, tmp_path: Path, start: Path | None = None, scheme="light"):
        from bancada.server.app import create_app

        self.choice: str | None = None
        self.titles: list[str] = []
        self.store = ProjectStore(base.ROOT / "examples", tmp_path / "estado")
        name = self.store.open(start) if start else None
        self.bridge = Bridge(
            self.store,
            lambda: self.choice,
            lambda suggested: self.choice,
            self.titles.append,
            name,
        )
        self.server = LocalServer(
            create_app(
                base.ROOT / "parts",
                base.ROOT / "examples",
                web_dir=base.DIST,
                folders=self.store.folders,
            )
        )
        self.server.start()
        context = browser.new_context(
            viewport={"width": 1440, "height": 900}, color_scheme=scheme, locale="pt-BR"
        )
        self.page = context.new_page()
        self.problems: list[str] = []
        self.page.on("pageerror", lambda exc: self.problems.append(str(exc)))
        self.page.expose_function("__bridge", lambda name, args: getattr(self.bridge, name)(*args))
        self.page.add_init_script(
            "window.pywebview = { api: Object.fromEntries("
            f"{METHODS}.map((n) => [n, (...args) => window.__bridge(n, args)])) }};"
        )
        self.page.goto(self.server.url)
        self.page.get_by_test_id("palette").wait_for()

    def close(self):
        self.page.context.close()
        self.server.stop()
        assert self.problems == []

    def loaded(self, name="robo_4_rodas"):
        self.page.wait_for_function(
            "n => document.querySelector('[data-testid=robot-name]')?.textContent === n", arg=name
        )
        base.wait_checked(self.page)

    def set_mass(self, text: str):
        self.page.get_by_test_id("tree-body-chassi").click()
        self.page.get_by_test_id("field-mass").fill(text)

    def saved(self):
        self.page.wait_for_function(
            "document.querySelector('[data-testid=desktop-save]').textContent.trim() === 'Salvo'"
        )


@pytest.fixture
def folder(tmp_path):
    target = tmp_path / "meu_robo"
    shutil.copytree(base.ROOT / "examples" / "robo_4_rodas", target)
    return target


@pytest.fixture
def program(browser, tmp_path):
    running: list[Program] = []

    def start(**kwargs) -> Program:
        running.append(Program(browser, tmp_path, **kwargs))
        return running[-1]

    yield start
    for one in running:
        one.close()


def chassis_mass(folder: Path) -> str:
    robot = yaml.safe_load((folder / "robo.yaml").read_text(encoding="utf-8"))
    return robot["bodies"][0]["mass"]


class TestPage:
    pytestmark = needs_browser

    def test_open_edit_save_and_reopen(self, program, folder):
        app = program()
        page = app.page
        assert page.get_by_test_id("export-yaml").count() == 0
        app.choice = str(folder)
        page.get_by_test_id("desktop-open").click()
        app.loaded()
        app.saved()
        # Ctrl+S com o cursor ainda no campo: o valor digitado tambem vai.
        app.set_mass("750 g")
        page.keyboard.press("Control+s")
        app.saved()
        assert chassis_mass(folder) == "750 g"
        assert (folder / "robo.yaml.bak").is_file()
        assert app.titles[-1] == "robo_4_rodas - bancada"
        # Desfazer depois de salvar volta a ter o que salvar.
        page.get_by_test_id("undo").click()
        page.wait_for_function("!document.querySelector('[data-testid=desktop-save]').disabled")

        again = program()
        again.page.get_by_test_id("recents").get_by_role("button").first.click()
        again.loaded()
        assert again.page.get_by_test_id("stats").is_visible()

    def test_example_is_saved_as_a_copy(self, program, tmp_path):
        app = program()
        source = base.ROOT / "examples" / "robo_4_rodas" / "robo.yaml"
        before = source.read_bytes()
        app.page.get_by_test_id("start-open-robo_4_rodas").click()
        app.loaded()
        app.set_mass("700 g")
        app.choice = str(tmp_path / "copia")
        app.page.keyboard.press("Control+s")
        app.saved()
        assert chassis_mass(tmp_path / "copia") == "700 g"
        assert source.read_bytes() == before
        # Daqui em diante o projeto e a copia, e o servidor a reconhece.
        base.wait_checked(app.page)
        app.set_mass("710 g")
        app.page.keyboard.press("Control+s")
        app.saved()
        assert chassis_mass(tmp_path / "copia") == "710 g"

    def test_file_changed_outside_asks_first(self, program, folder):
        app = program(start=folder)
        app.loaded()
        app.set_mass("750 g")
        text = (folder / "robo.yaml").read_text(encoding="utf-8").replace("600 g", "620 g")
        (folder / "robo.yaml").write_text(text, encoding="utf-8")
        app.page.keyboard.press("Control+s")
        app.page.get_by_test_id("save-conflict").wait_for()
        assert chassis_mass(folder) == "620 g"
        app.page.get_by_test_id("conflict-force").click()
        app.saved()
        assert app.page.get_by_test_id("save-conflict").count() == 0
        assert chassis_mass(folder) == "750 g"

    def test_unsaved_work_comes_back_after_a_crash(self, program, folder):
        app = program(start=folder)
        app.loaded()
        app.set_mass("750 g")
        app.page.keyboard.press("Tab")
        for _ in range(60):
            if (app.store.state / "rascunho.json").is_file():
                break
            app.page.wait_for_timeout(100)
        assert chassis_mass(folder) == "600 g"

        again = program()
        again.page.get_by_test_id("draft").wait_for()
        again.page.get_by_test_id("draft-recover").click()
        again.loaded()
        again.page.keyboard.press("Control+s")
        again.saved()
        assert chassis_mass(folder) == "750 g"
        # Um rascunho a caminho quando o Ctrl+S sai pode ser gravado logo depois dele: a
        # pagina o descarta em seguida. O que nao pode e ele ficar.
        for _ in range(30):
            if again.store.draft() is None:
                break
            again.page.wait_for_timeout(100)
        assert again.store.draft() is None

    def test_cancel_and_wrong_folder(self, program, tmp_path):
        app = program()
        app.page.get_by_test_id("desktop-open").click()
        app.choice = str(tmp_path)
        app.page.get_by_test_id("desktop-open").click()
        app.page.get_by_text("não é um projeto da bancada").first.wait_for()

    @pytest.mark.parametrize("scheme", ["light", "dark"])
    def test_screenshots(self, program, folder, scheme):
        first = program(start=folder)
        first.loaded()
        first.set_mass("750 g")
        first.page.keyboard.press("Tab")
        first.page.wait_for_timeout(2500)
        app = program(scheme=scheme)
        app.page.get_by_test_id("draft").wait_for()
        app.page.wait_for_function(
            "document.querySelectorAll('[data-drawn=true]').length >= 4", timeout=60_000
        )
        app.page.screenshot(path=SHOTS / f"programa-inicio-{scheme}-1440.png")


@pytest.mark.skipif(
    os.environ.get("BANCADA_DESKTOP") != "1", reason="abre uma janela: defina BANCADA_DESKTOP=1"
)
def test_native_window_loads_the_page_and_talks_to_the_disk(tmp_path, folder):
    seen: dict = {}

    def drive(window, bridge):
        try:
            window.events.loaded.wait(30)
            for _ in range(300):
                seen["name"] = window.evaluate_js(
                    "document.querySelector('[data-testid=robot-name]')?.textContent"
                )
                seen["save"] = window.evaluate_js(
                    "document.querySelector('[data-testid=desktop-save]')?.textContent.trim()"
                )
                if seen["name"] and seen["save"] == "Salvo":
                    break
                import time

                time.sleep(0.1)
            seen["gl"] = window.evaluate_js(
                "(() => { const g = document.createElement('canvas').getContext('webgl2');"
                " const i = g && g.getExtension('WEBGL_debug_renderer_info');"
                " return g ? g.getParameter(i ? i.UNMASKED_RENDERER_WEBGL : g.RENDERER) : null })()"
            )
            seen["title"] = window.title
        finally:
            window.destroy()

    store = ProjectStore(base.ROOT / "examples", tmp_path / "estado")
    run_window(
        base.ROOT / "parts",
        base.ROOT / "examples",
        folder,
        store=store,
        web_dir=base.DIST,
        on_ready=drive,
    )
    print(seen)
    assert seen["name"] == "robo_4_rodas" and seen["save"] == "Salvo"
    assert seen["gl"], "a janela nao tem WebGL2: a vista 3D nao desenha"
