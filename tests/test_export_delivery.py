"""Firmware empacotado (com binario falso) e a pasta de entrega completa.

A compilacao de verdade para o ESP32-S3 baixa a cadeia da Espressif e e coberta
pelo job `esp32` do CI (tests/test_firmware.py::test_esp32_s3_build). Aqui o
binario e falso: o que se testa e achar, copiar, somar e instruir.
"""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path

import pytest

from bancada.export import bundle
from bancada.export.bundle import deliver
from bancada.export.cli import add_parsers
from bancada.export.firmware import default_build_root, package_firmware, sha256_of
from bancada.firmware.build import BuildError
from bancada.io import load_robot
from bancada.parts import load_library
from tests import vehicle

ROOT = Path(__file__).parent.parent
FAKE = {
    "firmware.bin": b"\xe9FIRMWARE-FALSO" + bytes(range(256)) * 40,
    "bootloader.bin": b"\xe9BOOT-FALSO",
    "partitions.bin": b"\xaa\x50PART-FALSO",
}


@pytest.fixture
def fake_tree(tmp_path):
    """Imita firmware/ do repositorio com uma compilacao do PlatformIO ja feita."""
    root = tmp_path / "firmware"
    (root / "core").mkdir(parents=True)
    (root / "core" / "control.cpp").write_text("// falso\n", encoding="utf-8")
    (root / "esp32" / "src").mkdir(parents=True)
    (root / "esp32" / "src" / "main.cpp").write_text("// falso\n", encoding="utf-8")
    build = root / "esp32" / ".pio" / "build"
    for name, data in FAKE.items():
        (build / "robo").mkdir(parents=True, exist_ok=True)
        (build / "robo" / name).write_bytes(data)
    (build / "hil").mkdir()
    (build / "hil" / "firmware.bin").write_bytes(b"so o firmware")
    return build


@pytest.fixture
def no_tools(monkeypatch):
    """Empacotar nao pode chamar pio, esptool nem nenhum outro programa."""

    def forbidden(*args, **kwargs):
        raise AssertionError(f"chamou um programa externo: {args}")

    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)


def test_fake_binary_is_copied_with_the_right_sha256(fake_tree, tmp_path, no_tools):
    out = tmp_path / "entrega" / "firmware"
    package = package_firmware(out, "robo", build_root=fake_tree)
    assert package.packaged and package.reason is None and package.warnings == []
    assert sorted(p.name for p in package.files) == [
        "LEIA-ME.md",
        "SHA256SUMS.txt",
        "bootloader.bin",
        "firmware.bin",
        "partitions.bin",
    ]
    for name, data in FAKE.items():
        assert (out / name).read_bytes() == data
        assert package.sha256[name] == hashlib.sha256(data).hexdigest() == sha256_of(out / name)
    sums = (out / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    assert sums[0] == f"{hashlib.sha256(FAKE['firmware.bin']).hexdigest()}  firmware.bin"
    assert len(sums) == 3
    readme = (out / "LEIA-ME.md").read_text(encoding="utf-8")
    assert hashlib.sha256(FAKE["firmware.bin"]).hexdigest() in readme
    assert "pio run -e robo -t upload" in readme
    assert "A bancada não grava firmware na placa" in readme
    assert "board_config.h" in readme
    # Nenhum endereco de gravacao escrito de memoria.
    assert "0x" not in readme and "write_flash" not in readme
    # Os originais continuam onde estavam.
    assert (fake_tree / "robo" / "firmware.bin").read_bytes() == FAKE["firmware.bin"]


def test_environment_with_only_the_firmware_image(fake_tree, tmp_path, no_tools):
    package = package_firmware(tmp_path / "out", "hil", build_root=fake_tree)
    assert list(package.sha256) == ["firmware.bin"]
    readme = (tmp_path / "out" / "LEIA-ME.md").read_text(encoding="utf-8")
    assert "hardware in the loop" in readme and "board_config.h" not in readme


def test_missing_binary_is_reported_and_nothing_is_compiled(tmp_path, no_tools):
    out = tmp_path / "out"
    package = package_firmware(out, "robo", build_root=tmp_path / "vazio")
    assert not package.packaged and package.files == [] and package.folder is None
    assert "pio run -e robo" in package.reason and "Espressif" in package.reason
    assert not out.exists()
    with pytest.raises(ValueError, match="ambiente"):
        package_firmware(out, "esp8266", build_root=tmp_path)


def test_binary_older_than_the_sources_is_flagged(fake_tree, tmp_path, no_tools):
    binary = fake_tree / "robo" / "firmware.bin"
    source = fake_tree.parent.parent.parent / "core" / "control.cpp"
    old = binary.stat().st_mtime - 3600
    os.utime(binary, (old, old))
    package = package_firmware(tmp_path / "out", "robo", build_root=fake_tree)
    assert package.packaged and "control.cpp" in package.warnings[0]
    assert "mais antigo" in (tmp_path / "out" / "LEIA-ME.md").read_text(encoding="utf-8")
    newer = source.stat().st_mtime + 3600
    os.utime(binary, (newer, newer))
    assert package_firmware(tmp_path / "out2", "robo", build_root=fake_tree).warnings == []


def test_real_local_build_is_packaged_when_it_exists(tmp_path, no_tools):
    """Se esta maquina tem a compilacao do PlatformIO da Fase 3, empacota a de verdade.
    Onde nao tem (CI sem o job esp32), nao ha o que conferir aqui."""
    try:
        binary = default_build_root() / "robo" / "firmware.bin"
    except BuildError:
        pytest.skip("pasta firmware/ não encontrada")
    if not binary.is_file():
        pytest.skip("sem firmware do ESP32 compilado nesta máquina (coberto pelo job esp32)")
    package = package_firmware(tmp_path / "out", "robo")
    assert package.packaged
    assert package.sha256["firmware.bin"] == hashlib.sha256(binary.read_bytes()).hexdigest()
    # Imagem de aplicacao do ESP32: o primeiro byte e o numero magico 0xE9.
    assert (tmp_path / "out" / "firmware.bin").read_bytes()[0] == 0xE9


# --- a pasta de entrega ---------------------------------------------------------------


def _fake_exporter(robot, library, folder):
    path = folder / "chassi.stl"
    path.write_text("solid chassi\nendsolid chassi\n", encoding="utf-8")
    return [path]


def test_deliver_builds_the_whole_folder(fake_tree, tmp_path, no_tools):
    out = tmp_path / "entrega"
    delivery = deliver(
        vehicle.robot(),
        vehicle.library(),
        out,
        render=False,
        firmware_build_root=fake_tree,
        export_parts=_fake_exporter,
    )
    names = sorted(str(p.relative_to(out)).replace("\\", "/") for p in delivery.files)
    assert names == [
        "LEIA-ME.md",
        "compras/lista_de_compras.csv",
        "compras/lista_de_compras.md",
        "firmware/LEIA-ME.md",
        "firmware/SHA256SUMS.txt",
        "firmware/bootloader.bin",
        "firmware/firmware.bin",
        "firmware/partitions.bin",
        "manual/manual.html",
        "manual/manual.md",
        "pecas_3d/chassi.stl",
    ]
    assert all(p.is_file() for p in delivery.files)
    assert delivery.firmware.packaged and delivery.parts == [out / "pecas_3d" / "chassi.stl"]
    index = (out / "LEIA-ME.md").read_text(encoding="utf-8")
    assert "# Entrega: teste_4rodas" in index and "1 arquivo(s) para impressão" in index
    assert "Custo das peças com preço: 200.00 BRL" in index
    # Driver e bateria ficticios nao tem preco: avisado, nao escondido.
    assert "2 peça(s) sem preço" in index and "Manual sem imagens" in index
    assert "teste.motor-ficticio" in (out / "compras" / "lista_de_compras.csv").read_text("utf-8")
    assert "Etapa 1." in (out / "manual" / "manual.md").read_text("utf-8")


def test_deliver_without_exporter_or_firmware_says_what_is_missing(tmp_path, no_tools):
    out = tmp_path / "entrega"
    delivery = deliver(
        vehicle.robot(), vehicle.library(), out, render=False, firmware_build_root=tmp_path / "x"
    )
    assert delivery.parts is None and not (out / "pecas_3d").exists()
    assert not delivery.firmware.packaged and not (out / "firmware").exists()
    index = (out / "LEIA-ME.md").read_text(encoding="utf-8")
    assert "a exportação de peças não foi pedida" in index
    assert "Firmware fora da entrega" in index and "não havia firmware compilado" in index


def test_failing_parts_exporter_becomes_a_warning(fake_tree, tmp_path, no_tools):
    def broken(robot, library, folder):
        raise RuntimeError("kernel de CAD indisponível")

    delivery = deliver(
        vehicle.robot(),
        vehicle.library(),
        tmp_path / "e",
        render=False,
        firmware_build_root=fake_tree,
        export_parts=broken,
    )
    assert delivery.parts == []
    assert any("kernel de CAD indisponível" in w for w in delivery.warnings)
    assert (tmp_path / "e" / "manual" / "manual.html").is_file()


def test_cli_delivers_the_example_robot(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(ROOT)
    calls = []

    def exporter(robot, library, folder):
        calls.append(robot.name)
        return []

    monkeypatch.setattr(
        bundle,
        "package_firmware",
        lambda out, env, build_root=None: package_firmware(
            out, env, build_root=tmp_path / "sem-firmware"
        ),
    )
    parser = argparse.ArgumentParser()
    add_parsers(parser.add_subparsers(dest="command"), export_parts=exporter)
    out = tmp_path / "entrega"
    args = parser.parse_args(
        ["deliver", "examples/robo_4_rodas/robo.yaml", "--out", str(out), "--no-render"]
    )
    assert args.func(args) == 0 and calls == []
    printed = capsys.readouterr().out
    assert "Entrega gravada em" in printed and "aviso: Firmware fora da entrega" in printed
    shopping = (out / "compras" / "lista_de_compras.md").read_text(encoding="utf-8")
    # Os valores vem da biblioteca real e mudam com ela: o total esperado e refeito
    # aqui a partir das ofertas, nao escrito a mao.
    robot = load_robot(ROOT / "examples" / "robo_4_rodas" / "robo.yaml")
    library = load_library(ROOT / "parts").parts
    expected: dict[str, float] = {}
    unpriced = []
    for part_id in sorted({m.part for m in robot.mounts}):
        count = sum(1 for m in robot.mounts if m.part == part_id)
        offers = library[part_id].offers
        if not offers:
            unpriced.append(part_id)
            continue
        cheapest = min(offers, key=lambda o: o.price)
        expected[cheapest.currency] = expected.get(cheapest.currency, 0.0) + count * cheapest.price
    for currency, total in expected.items():
        assert f"- {total:.2f} {currency}" in shopping
    for part_id in unpriced:
        assert part_id in shopping[shopping.index("## Peças sem preço") :]
    args = parser.parse_args(
        [
            "deliver",
            "examples/robo_4_rodas/robo.yaml",
            "--out",
            str(out),
            "--no-render",
            "--with-parts",
        ]
    )
    assert args.func(args) == 0 and calls == ["robo_4_rodas"]
    args = parser.parse_args(["deliver", "nao_existe.yaml", "--out", str(out)])
    assert args.func(args) == 2
