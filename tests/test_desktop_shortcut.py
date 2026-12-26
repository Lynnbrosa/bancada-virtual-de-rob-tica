"""Atalho, icone e erros do modo programa. Tudo em tmp_path: nenhum teste consulta nem
toca a area de trabalho de verdade, e nenhum abre caixa de mensagem."""

import os
import struct
import sys

import pytest

from bancada import cli
from bancada.desktop import shortcut, startup
from bancada.desktop.shortcut import ShortcutError, create_desktop_entry, desktop_entry

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="atalho .lnk e do Windows")


def entry_values(text: str) -> dict[str, str]:
    lines = text.splitlines()
    assert lines[0] == "[Desktop Entry]"
    return dict(line.split("=", 1) for line in lines[1:])


def test_icon_has_every_size():
    data = shortcut.ICON.read_bytes()
    reserved, kind, count = struct.unpack_from("<HHH", data)
    assert (reserved, kind) == (0, 1)
    assert [data[6 + 16 * i] or 256 for i in range(count)] == [16, 32, 48, 256]
    assert shortcut.ICON_SVG.is_file()


def test_launcher_prefers_the_installed_program(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python.exe"))
    assert shortcut.launcher()[1:] == ["-m", "bancada.cli", "app"]
    program = tmp_path / ("bancada-app.exe" if sys.platform == "win32" else "bancada-app")
    program.touch()
    assert shortcut.launcher() == [str(program)]


@windows_only
def test_lnk_is_read_back_by_windows(tmp_path):
    folder = tmp_path / "Área de Trabalho"
    path = shortcut.create_shortcut(folder)
    assert path == folder / "Bancada.lnk"
    program, *arguments = shortcut.launcher()
    link = shortcut.read_lnk(path)
    assert os.path.samefile(link["target"], program)
    assert link["arguments"] == " ".join(arguments)
    assert os.path.samefile(link["folder"], shortcut.ROOT)
    assert link["icon"] == f"{shortcut.ICON},0"
    assert "python.exe" not in link["target"].lower()  # abriria um terminal
    # Repetir atualiza o proprio atalho.
    assert shortcut.create_shortcut(folder) == path


@windows_only
def test_foreign_lnk_is_not_overwritten(tmp_path):
    path = tmp_path / "Bancada.lnk"
    shortcut._powershell(
        shortcut._WRITE,
        BANCADA_LNK=str(path),
        BANCADA_LNK_TARGET=os.path.join(os.environ["SystemRoot"], "notepad.exe"),
        BANCADA_LNK_ARGS="lista.txt",
        BANCADA_LNK_DIR=str(tmp_path),
        BANCADA_LNK_ICON="notepad.exe,0",
        BANCADA_LNK_TEXT="outra bancada",
    )
    before = path.read_bytes()
    with pytest.raises(ShortcutError, match="não abre a bancada"):
        shortcut.create_shortcut(tmp_path)
    assert path.read_bytes() == before


def test_desktop_entry_content():
    text = desktop_entry(["/opt/meu robô/bin/bancada-app", 'a"b', "50%"], "/opt/meu robô", "/i.svg")
    values = entry_values(text)
    assert values["Exec"] == '"/opt/meu robô/bin/bancada-app" "a\\\\"b" "50%%"'
    assert values["Path"] == "/opt/meu robô"
    assert values["Icon"] == "/i.svg"
    assert values["Terminal"] == "false"
    assert (values["Type"], values["Name"]) == ("Application", "Bancada")


def test_desktop_entry_is_updated_but_a_foreign_one_is_kept(tmp_path):
    path = tmp_path / "bancada.desktop"
    create_desktop_entry(path)
    first = path.read_text(encoding="utf-8")
    assert shortcut.OURS.search(entry_values(first)["Exec"])
    path.write_text(first.replace("Name=Bancada", "Name=velho"), encoding="utf-8")
    create_desktop_entry(path)
    assert path.read_text(encoding="utf-8") == first

    foreign = "[Desktop Entry]\nType=Application\nName=Bancada\nExec=/usr/bin/marcenaria\n"
    path.write_text(foreign, encoding="utf-8")
    with pytest.raises(ShortcutError, match="não abre a bancada"):
        create_desktop_entry(path)
    assert path.read_text(encoding="utf-8") == foreign


@pytest.mark.skipif(sys.platform != "linux", reason="menu de aplicativos do Linux")
def test_linux_shortcut_goes_to_the_applications_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    path = shortcut.create_shortcut(shortcut.default_folder())
    assert path == tmp_path / "applications" / "bancada.desktop"


def test_unexpected_error_is_shown_and_recorded(tmp_path, monkeypatch):
    monkeypatch.setenv("BANCADA_STATE_DIR", str(tmp_path / "estado"))
    shown: list[str] = []

    def broken() -> int:
        raise ValueError("porta em chamas")

    assert startup.guarded(broken, shown.append) == 1
    log = tmp_path / "estado" / "erro.log"
    assert "porta em chamas" in shown[0] and str(log) in shown[0]
    detail = log.read_text(encoding="utf-8")
    assert "ValueError: porta em chamas" in detail and "in broken" in detail


def test_error_is_shown_even_when_the_log_cannot_be_written(tmp_path, monkeypatch):
    (tmp_path / "arquivo").touch()
    monkeypatch.setenv("BANCADA_STATE_DIR", str(tmp_path / "arquivo"))
    shown: list[str] = []
    assert startup.guarded(lambda: 1 // 0, shown.append) == 1
    assert "ZeroDivisionError" in shown[0] and "erro.log" not in shown[0]


def test_expected_error_is_a_message_without_a_log(tmp_path, monkeypatch):
    monkeypatch.setenv("BANCADA_STATE_DIR", str(tmp_path))
    shown: list[str] = []

    def missing() -> int:
        raise startup.StartupError("falta algo", 2)

    assert startup.guarded(missing, shown.append) == 2
    assert shown == ["falta algo"] and not (tmp_path / "erro.log").exists()


def test_missing_extra_and_missing_page_are_explained(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "webview", None)  # import passa a falhar
    with pytest.raises(startup.StartupError, match="uv sync --extra desktop"):
        startup.check_requirements(tmp_path)
    monkeypatch.setitem(sys.modules, "webview", type(sys)("webview"))
    with pytest.raises(startup.StartupError, match="npm run build"):
        startup.check_requirements(tmp_path)


def test_missing_webview2_is_explained(tmp_path, monkeypatch):
    (tmp_path / "index.html").touch()
    monkeypatch.setitem(sys.modules, "webview", type(sys)("webview"))
    monkeypatch.setattr(startup, "_has_webview2", lambda: False)
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(startup.StartupError, match="WebView2"):
        startup.check_requirements(tmp_path)


def test_without_a_terminal_the_message_goes_to_a_box(monkeypatch):
    if sys.platform != "win32":
        pytest.skip("caixa de mensagem do Windows")
    import ctypes

    boxes: list[tuple] = []
    monkeypatch.setattr(sys, "stderr", None)
    monkeypatch.setattr(
        ctypes.windll.user32, "MessageBoxW", lambda *args: boxes.append(args), raising=False
    )
    startup.show_error("não abriu")
    assert boxes[0][1:3] == ("não abriu", "Bancada")


def test_with_a_terminal_the_message_goes_to_stderr(capsys):
    startup.show_error("não abriu")
    assert capsys.readouterr().err == "não abriu\n"


@pytest.mark.skipif(sys.platform not in ("win32", "linux"), reason="sem atalho neste sistema")
def test_command_says_where_the_shortcut_went(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(shortcut, "default_folder", lambda: tmp_path)
    assert cli.main(["app", "--atalho"]) == 0
    (created,) = tmp_path.iterdir()
    assert str(created) in capsys.readouterr().out


def test_command_reports_a_refused_shortcut(tmp_path, monkeypatch, capsys):
    def refuse(folder):
        raise ShortcutError("já existe outro")

    monkeypatch.setattr(shortcut, "default_folder", lambda: tmp_path)
    monkeypatch.setattr(shortcut, "create_shortcut", refuse)
    assert cli.main(["app", "--atalho"]) == 1
    assert "já existe outro" in capsys.readouterr().err
