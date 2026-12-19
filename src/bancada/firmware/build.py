"""Compila o firmware para o PC, como biblioteca que o Python carrega.

O compilador padrao e o Zig (pacote `ziglang` do PyPI), que traz um clang completo
para Windows e Linux sem instalar nada no sistema. Outro compilador entra pela
variavel de ambiente BANCADA_CXX (por exemplo "g++" ou "clang++").
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shlex
import subprocess
import sys
from pathlib import Path

CORE_SOURCES = ("core/pid.cpp", "core/protocol.cpp", "core/control.cpp")
SIL_SOURCES = ("sil/sil.cpp",)
# Sem heap, sem excecoes, sem RTTI: as mesmas restricoes do alvo embarcado.
FLAGS = (
    "-std=c++17",
    "-O2",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-fno-exceptions",
    "-fno-rtti",
    "-fvisibility=hidden",
)


class BuildError(RuntimeError):
    pass


def firmware_dir() -> Path:
    """Pasta firmware/ do repositorio (ou a apontada por BANCADA_FIRMWARE_DIR)."""
    override = os.environ.get("BANCADA_FIRMWARE_DIR")
    path = Path(override) if override else Path(__file__).resolve().parents[3] / "firmware"
    if not (path / "core" / "control.cpp").is_file():
        raise BuildError(
            f"nao achei o codigo do firmware em {path}; aponte BANCADA_FIRMWARE_DIR "
            "para a pasta firmware/ do repositorio"
        )
    return path


def compiler() -> list[str]:
    override = os.environ.get("BANCADA_CXX")
    if override:
        return shlex.split(override, posix=os.name != "nt")
    if importlib.util.find_spec("ziglang") is None:
        raise BuildError(
            "sem compilador C++: instale o extra de firmware (uv sync --extra dev, ou "
            "pip install ziglang) ou aponte BANCADA_CXX para um compilador"
        )
    return [sys.executable, "-m", "ziglang", "c++"]


def _library_name() -> str:
    return "bancada_sil.dll" if os.name == "nt" else "libbancada_sil.so"


def build_sil(force: bool = False) -> Path:
    """Compila (se preciso) e devolve o caminho da biblioteca de simulacao.

    O resultado fica em firmware/.build/<hash>/, onde o hash cobre os fontes, os
    cabecalhos, as opcoes e o compilador: mudou qualquer um, recompila.
    """
    root = firmware_dir()
    command = compiler()
    sources = [root / s for s in (*CORE_SOURCES, *SIL_SOURCES)]
    digest = hashlib.sha256()
    for path in sorted([*root.glob("core/*"), *root.glob("sil/*")]):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    digest.update(" ".join([*command, *FLAGS, sys.platform]).encode())
    out_dir = root / ".build" / digest.hexdigest()[:16]
    library = out_dir / _library_name()
    if library.is_file() and not force:
        return library

    out_dir.mkdir(parents=True, exist_ok=True)
    flags = list(FLAGS) + ([] if os.name == "nt" else ["-fPIC"])
    result = subprocess.run(
        [*command, *flags, "-shared", "-o", str(library), *[str(s) for s in sources]],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 or not library.is_file():
        raise BuildError(f"a compilacao do firmware falhou:\n{result.stderr or result.stdout}")
    return library
