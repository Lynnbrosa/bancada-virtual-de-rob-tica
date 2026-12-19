"""Empacota o firmware ja compilado do ESP32-S3 para a pasta de entrega.

Acha os binarios que o PlatformIO gerou na Fase 3
(firmware/esp32/.pio/build/<ambiente>/firmware.bin, mais bootloader.bin e
partitions.bin quando existem), copia para a pasta de entrega e grava ao lado as
somas sha256 e um LEIA-ME.

O que este modulo NAO faz:
  - nao compila: compilar para o ESP32 baixa a cadeia da Espressif, e isso e do
    job `esp32` do CI ou de um `pio run` seu. Sem binario, o pacote sai com o
    status "ausente" e o motivo;
  - nao grava na placa. A bancada nunca grava firmware (ARCHITECTURE.md, secao 17);
    gravar e sempre um comando seu.

O LEIA-ME nao traz enderecos de gravacao: eles pertencem a configuracao do
PlatformIO, nao foram conferidos em placa nesta maquina, e um endereco errado num
manual e pior que nenhum.
"""

from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from bancada.firmware.build import BuildError, firmware_dir

ENVIRONMENTS = ("robo", "hil")
# firmware.bin e obrigatorio; os outros entram se existirem.
BINARIES = ("firmware.bin", "bootloader.bin", "partitions.bin")
SUMS_FILE = "SHA256SUMS.txt"
README_FILE = "LEIA-ME.md"


@dataclass
class FirmwarePackage:
    environment: str
    packaged: bool
    folder: Path | None = None
    files: list[Path] = field(default_factory=list)
    sha256: dict[str, str] = field(default_factory=dict)  # nome do arquivo -> soma
    reason: str | None = None  # por que nao foi empacotado
    warnings: list[str] = field(default_factory=list)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()


def default_build_root() -> Path:
    """Pasta de saida do PlatformIO: firmware/esp32/.pio/build."""
    return firmware_dir() / "esp32" / ".pio" / "build"


def _stale_sources(binary: Path, build_root: Path) -> list[str]:
    """Fontes modificados depois do binario (build_root = .../esp32/.pio/build)."""
    esp32 = build_root.parent.parent
    sources = [
        *esp32.glob("src/*"),
        *esp32.glob("include/*"),
        esp32 / "platformio.ini",
        *(esp32.parent / "core").glob("*"),
    ]
    built = binary.stat().st_mtime
    return sorted(p.name for p in sources if p.is_file() and p.stat().st_mtime > built)


def package_firmware(
    out_dir: Path, environment: str = "robo", *, build_root: Path | None = None
) -> FirmwarePackage:
    """Copia o firmware compilado do ambiente `environment` para `out_dir`."""
    if environment not in ENVIRONMENTS:
        raise ValueError(f"ambiente desconhecido: '{environment}' (use {', '.join(ENVIRONMENTS)})")
    command = f"pio run -e {environment}"
    if build_root is None:
        try:
            build_root = default_build_root()
        except BuildError as error:
            return FirmwarePackage(environment, False, reason=str(error))
    build = Path(build_root) / environment
    binary = build / "firmware.bin"
    if not binary.is_file():
        return FirmwarePackage(
            environment,
            False,
            reason=(
                f"não há firmware compilado em {build}. Compile com `{command}` dentro de "
                "firmware/esp32 (baixa a cadeia de compilação da Espressif) e gere a entrega "
                "de novo"
            ),
        )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    package = FirmwarePackage(environment, True, folder=out_dir)
    for name in BINARIES:
        source = build / name
        if not source.is_file():
            continue
        target = out_dir / name
        shutil.copyfile(source, target)
        package.files.append(target)
        package.sha256[name] = sha256_of(target)
    stale = _stale_sources(binary, Path(build_root))
    if stale:
        package.warnings.append(
            "o binário é mais antigo que estes fontes: " + ", ".join(stale) + f". Rode `{command}` "
            "e gere a entrega de novo para o pacote corresponder ao código atual"
        )
    sums = out_dir / SUMS_FILE
    # Formato do sha256sum: soma, dois espacos, nome. `sha256sum -c` confere.
    sums.write_text(
        "".join(f"{digest}  {name}\n" for name, digest in package.sha256.items()),
        encoding="utf-8",
    )
    readme = out_dir / README_FILE
    readme.write_text(_readme(package), encoding="utf-8")
    package.files += [sums, readme]
    return package


def _readme(package: FirmwarePackage) -> str:
    env = package.environment
    what = (
        "hardware de verdade: periféricos do ESP32-S3"
        if env == "robo"
        else "hardware in the loop: os sensores vêm do PC pela serial"
    )
    lines = [
        f"# Firmware do ESP32-S3, ambiente `{env}`",
        "",
        f"Binários compilados pelo PlatformIO a partir de `firmware/esp32` ({what}).",
        "",
        "| Arquivo | sha256 |",
        "|---|---|",
    ]
    lines += [f"| `{name}` | `{digest}` |" for name, digest in package.sha256.items()]
    lines += [
        "",
        f"Para conferir a cópia: `sha256sum -c {SUMS_FILE}` (Linux e Git Bash) ou "
        "`Get-FileHash <arquivo> -Algorithm SHA256` (PowerShell).",
        "",
        "## Como gravar",
        "",
        "A bancada não grava firmware na placa: gravar é sempre um comando seu.",
        "",
        "O caminho conferido no projeto é gravar a partir dos fontes, com o PlatformIO, "
        "dentro de `firmware/esp32`:",
        "",
        "```",
        f"pio run -e {env} -t upload",
        "```",
        "",
        "É a forma documentada no projeto (`pio ... -t upload`, ARCHITECTURE.md, seção 17). "
        "Depois dela, o "
        f"`firmware.bin` em `firmware/esp32/.pio/build/{env}/` tem que ter a mesma soma "
        "sha256 da tabela acima; se não tiver, os fontes mudaram desde esta entrega.",
        "",
        "Este pacote não traz endereços de gravação para uso direto com o `esptool`: eles "
        "não foram conferidos em placa. `pio run -e " + env + " -t upload -v` mostra a linha "
        "exata do `esptool` que o PlatformIO usa.",
        "",
        "## O que não foi validado",
        "",
        "- Nenhum destes binários foi gravado nem executado numa placa pela bancada.",
    ]
    if env == "robo":
        lines.append(
            "- Os pinos em `firmware/esp32/include/board_config.h` são marcadores, não uma "
            "pinagem conferida. Confira antes de ligar motores."
        )
    lines += [f"- Atenção: {warning}." for warning in package.warnings]
    return "\n".join(lines) + "\n"
