"""O atalho "Bancada", que abre o programa sem janela de terminal (`bancada app --atalho`).

No Windows, um .lnk na area de trabalho; no Linux, um .desktop no menu de aplicativos.
Um atalho de mesmo nome que abre outra coisa nunca e sobrescrito.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

NAME = "Bancada"
ICON = Path(__file__).with_name("bancada.ico")
ICON_SVG = Path(__file__).with_name("bancada.svg")
ROOT = Path(__file__).resolve().parents[3]
OURS = re.compile(r"\bbancada-app\b|\bbancada\.cli\b")

# Os caminhos entram por variavel de ambiente: nada do usuario vira codigo do PowerShell.
_READ = """
$link = (New-Object -ComObject WScript.Shell).CreateShortcut($env:BANCADA_LNK)
$link.TargetPath; $link.Arguments; $link.WorkingDirectory; $link.IconLocation
"""
_WRITE = """
$link = (New-Object -ComObject WScript.Shell).CreateShortcut($env:BANCADA_LNK)
$link.TargetPath = $env:BANCADA_LNK_TARGET
$link.Arguments = $env:BANCADA_LNK_ARGS
$link.WorkingDirectory = $env:BANCADA_LNK_DIR
$link.IconLocation = $env:BANCADA_LNK_ICON
$link.Description = $env:BANCADA_LNK_TEXT
$link.Save()
"""


class ShortcutError(Exception):
    """Mensagem pronta para a tela."""


def launcher() -> list[str]:
    """O comando que abre o programa sem terminal, no ambiente em uso."""
    scripts, windows = Path(sys.executable).parent, sys.platform == "win32"
    program = scripts / ("bancada-app.exe" if windows else "bancada-app")
    if program.is_file():
        return [str(program)]
    # Ambiente instalado antes de existir o bancada-app.
    python = scripts / "pythonw.exe" if windows else Path(sys.executable)
    return [str(python), "-m", "bancada.cli", "app"]


def default_folder() -> Path:
    """Onde o atalho vai. No Windows quem responde e o sistema: a area de trabalho pode
    estar no OneDrive ou em outro disco."""
    if sys.platform != "win32":
        data = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
        return Path(data) / "applications"
    import ctypes

    found = ctypes.create_unicode_buffer(260)
    desktop_directory = 0x10  # CSIDL_DESKTOPDIRECTORY
    if ctypes.windll.shell32.SHGetFolderPathW(None, desktop_directory, None, 0, found) != 0:
        raise ShortcutError("o Windows não informou onde fica a área de trabalho")
    return Path(found.value)


def create_shortcut(folder: Path) -> Path:
    """Cria (ou atualiza) o atalho na pasta e devolve o arquivo."""
    folder = Path(folder)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            return _create_lnk(folder / f"{NAME}.lnk")
        if sys.platform == "linux":
            return create_desktop_entry(folder / "bancada.desktop")
    except OSError as exc:
        raise ShortcutError(f"o sistema recusou o atalho em '{folder}': {exc.strerror}") from exc
    raise ShortcutError("o atalho só é criado no Windows e no Linux")


def _refuse_foreign(path: Path, command: str) -> None:
    if not OURS.search(command):
        raise ShortcutError(
            f"já existe '{path}' e ele não abre a bancada; renomeie ou apague esse atalho antes"
        )


# ------------------------------------------------------------------ Windows


def _powershell(script: str, **env: str) -> list[str]:
    prologue = (
        "$ErrorActionPreference = 'Stop'; "
        "[Console]::OutputEncoding = New-Object Text.UTF8Encoding $false\n"
    )
    try:
        done = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", prologue + script],
            env={**os.environ, **env},
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as exc:
        raise ShortcutError("o PowerShell não respondeu ao criar o atalho") from exc
    if done.returncode != 0:
        raise ShortcutError(f"o Windows não aceitou o atalho: {done.stderr.strip()}")
    return done.stdout.splitlines()


def read_lnk(path: Path) -> dict[str, str]:
    lines = _powershell(_READ, BANCADA_LNK=str(path))
    return dict(zip(("target", "arguments", "folder", "icon"), lines, strict=False))


def _create_lnk(path: Path) -> Path:
    if path.exists():
        old = read_lnk(path)
        _refuse_foreign(path, f"{old.get('target', '')} {old.get('arguments', '')}")
    program, *arguments = launcher()
    _powershell(
        _WRITE,
        BANCADA_LNK=str(path),
        BANCADA_LNK_TARGET=program,
        BANCADA_LNK_ARGS=subprocess.list2cmdline(arguments),
        BANCADA_LNK_DIR=str(ROOT),
        BANCADA_LNK_ICON=f"{ICON},0",
        BANCADA_LNK_TEXT="Bancada virtual de robótica",
    )
    return path


# -------------------------------------------------------------------- Linux


def _escape(text: str) -> str:
    """Valor de texto do .desktop: a barra invertida e dobrada."""
    return text.replace("\\", "\\\\")


def _argument(text: str) -> str:
    """Um argumento da linha Exec, entre aspas, pela regra da especificacao."""
    quoted = re.sub(r'(["`$\\])', r"\\\1", text).replace("%", "%%")
    return _escape(f'"{quoted}"')


def desktop_entry(command: list[str], root: str, icon: str) -> str:
    return "\n".join(
        (
            "[Desktop Entry]",
            "Type=Application",
            f"Name={NAME}",
            "Comment=Bancada virtual de robótica",
            f"Exec={' '.join(_argument(part) for part in command)}",
            f"Path={_escape(root)}",
            f"Icon={_escape(icon)}",
            "Terminal=false",
            "Categories=Science;Robotics;",
            "",
        )
    )


def create_desktop_entry(path: Path) -> Path:
    if path.exists():
        old = path.read_text(encoding="utf-8", errors="replace")
        commands = [line for line in old.splitlines() if line.startswith("Exec=")]
        _refuse_foreign(path, " ".join(commands))
    path.write_text(
        desktop_entry(launcher(), str(ROOT), str(ICON_SVG)), encoding="utf-8", newline="\n"
    )
    return path
