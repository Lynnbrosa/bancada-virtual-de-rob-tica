"""Pecas da oficina na entrega: STEP, STL e 3MF orientados para impressao, com o
STL conferido estanque e com o volume do solido (criterio da Fase 9)."""

import shutil
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bancada import cad
from bancada.cli import main
from bancada.export.bundle import deliver
from bancada.export.parts import export_pieces, piece_names
from bancada.io import load_robot
from bancada.parts import load_library
from bancada.robot.schema import Robot
from tests import vehicle

ROOT = Path(__file__).parent.parent
OFICINA = ROOT / "examples" / "robo_4_rodas_oficina"
CAD_FIXTURES = Path(__file__).parent / "fixtures" / "cad"
MATERIAL = "teste.material-ficticio"


def needs_kernel():
    pytest.importorskip("build123d", exc_type=ImportError)


def _stl_vertices(data: bytes) -> np.ndarray:
    """Vertices (N x 3 x 3, mm) de um STL binario: cabecalho de 80 bytes, uint32 com
    o numero de triangulos, e 50 bytes por triangulo (normal, 3 vertices, uint16)."""
    count = int(np.frombuffer(data, dtype="<u4", count=1, offset=80)[0])
    record = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    return np.frombuffer(data, dtype=record, count=count, offset=84)["v"]


def bracket_robot() -> Robot:
    """Robo ficticio cujo chassi e uma cantoneira em L embutida em `pieces`:
    abas de 60 x 5 mm, 40 mm de largura."""
    data = vehicle.robot_dict()
    data["bodies"][0]["geometry"] = {"shape": "solido", "piece": "cantoneira"}
    data["pieces"] = {
        "cantoneira": {
            "name": "cantoneira",
            "material": MATERIAL,
            "features": [
                {
                    "id": "perfil",
                    "op": "esboco",
                    "plane": "XZ",
                    "entities": [
                        {"retangulo": {"w": "60 mm", "h": "5 mm", "center": ["30 mm", "2.5 mm"]}},
                        {"retangulo": {"w": "5 mm", "h": "60 mm", "center": ["2.5 mm", "30 mm"]}},
                    ],
                },
                {"id": "corpo", "op": "extrudar", "sketch": "perfil", "distance": "40 mm"},
            ],
        }
    }
    return Robot.model_validate(data)


def test_bracket_is_exported_watertight_with_the_analytic_volume(tmp_path):
    needs_kernel()
    library = vehicle.library()
    result = export_pieces(bracket_robot(), library, tmp_path)
    assert result.warnings == []
    (piece,) = result.pieces
    assert sorted(p.name for p in result.files) == [
        "LEIA-ME.md",
        "cantoneira.3mf",
        "cantoneira.step",
        "cantoneira.stl",
    ]
    # L de abas 60 x 5 mm: area 2 . 60 . 5 - 5 . 5 = 575 mm^2; largura 40 mm.
    volume_mm3 = 575.0 * 40.0
    assert piece.volume == pytest.approx(volume_mm3 * 1e-9, rel=1e-9)
    assert piece.mass == pytest.approx(library[MATERIAL].density.si * volume_mm3 * 1e-9, rel=1e-9)

    # O arquivo gravado, conferido de novo a partir dos bytes.
    data = (tmp_path / "cantoneira.stl").read_bytes()
    check = cad.check_stl(data)
    assert check.watertight and check.open_edges == 0 and check.non_manifold_edges == 0
    # Peca so de faces planas: a malha e exata, sobra o arredondamento de float32.
    assert check.volume_mm3 == pytest.approx(volume_mm3, rel=1e-6)
    assert piece.accepted and piece.volume_error_rel <= piece.volume_tolerance_rel

    # Orientada para a mesa: apoiada em Z = 0, com uma aba inteira (60 x 40 mm) embaixo.
    vertices = _stl_vertices(data).reshape(-1, 3)
    assert vertices[:, 2].min() == pytest.approx(0.0, abs=1e-6)
    assert piece.face_area_mm2 == pytest.approx(60.0 * 40.0, rel=1e-9)
    assert sorted(piece.size_mm) == pytest.approx([40.0, 60.0, 60.0], abs=1e-6)
    on_bed = vertices[np.abs(vertices[:, 2]) < 1e-6]
    assert np.ptp(on_bed[:, 0]) * np.ptp(on_bed[:, 1]) == pytest.approx(2400.0, rel=1e-6)

    assert (tmp_path / "cantoneira.step").read_bytes().startswith(b"ISO-10303-21")
    with zipfile.ZipFile(tmp_path / "cantoneira.3mf") as archive:
        assert any(name.endswith(".model") for name in archive.namelist())
    readme = (tmp_path / "LEIA-ME.md").read_text(encoding="utf-8")
    assert "| `cantoneira` |" in readme and "Orientação heurística" in readme
    assert "Nada foi fatiado nem impresso" in readme


def test_example_workshop_robot_plate_with_holes(tmp_path):
    needs_kernel()
    robot = load_robot(OFICINA / "robo.yaml")
    library = load_library(ROOT / "parts").parts
    result = export_pieces(robot, library, tmp_path, base_dir=OFICINA)
    assert result.warnings == [] and [p.name for p in result.pieces] == ["placa_chassi"]
    (piece,) = result.pieces
    stl = cad.check_stl((tmp_path / "placa_chassi.stl").read_bytes())
    assert stl.watertight
    # Furos redondos: a malha aproxima o solido; o erro medido cabe no limite derivado.
    error = abs(stl.volume_mm3 * 1e-9 - piece.volume) / piece.volume
    assert error == pytest.approx(piece.volume_error_rel, rel=1e-6)
    assert 0 < error <= piece.volume_tolerance_rel < 0.01
    # A placa (250 x 196 x 4 mm) fica deitada na mesa.
    assert piece.size_mm == pytest.approx((250.0, 196.0, 4.0), abs=1e-6)
    assert (tmp_path / "placa_chassi.step").stat().st_size > 1000
    assert (tmp_path / "placa_chassi.3mf").stat().st_size > 1000


def test_piece_referenced_from_a_file_beside_the_robot(tmp_path):
    needs_kernel()
    shutil.copyfile(
        CAD_FIXTURES / "suporte_ficticio.peca.yaml", tmp_path / "suporte_ficticio.peca.yaml"
    )
    data = vehicle.robot_dict()
    data["bodies"][0]["geometry"] = {"shape": "solido", "piece": "suporte_ficticio"}
    robot = Robot.model_validate(data)
    assert piece_names(robot) == ["suporte_ficticio"]
    result = export_pieces(robot, vehicle.library(), tmp_path / "saida", base_dir=tmp_path)
    assert result.warnings == []
    assert cad.check_stl((tmp_path / "saida" / "suporte_ficticio.stl").read_bytes()).watertight
    # Sem a pasta do robo o arquivo nao e achado: aviso com o nome, sem derrubar.
    missing = export_pieces(robot, vehicle.library(), tmp_path / "outra", base_dir=tmp_path / "x")
    assert missing.pieces == [] and missing.files == []
    assert "suporte_ficticio" in missing.warnings[0] and "fora da entrega" in missing.warnings[0]


def test_robot_without_workshop_pieces_gives_a_warning_and_no_files(tmp_path):
    result = export_pieces(vehicle.robot(), vehicle.library(), tmp_path / "pecas")
    assert result.files == [] and result.pieces == []
    assert "não tem peças da oficina" in result.warnings[0]
    assert not (tmp_path / "pecas").exists()


def test_without_the_cad_extra_the_delivery_warns_instead_of_breaking(tmp_path, monkeypatch):
    def no_kernel():
        raise cad.KernelUnavailableError(
            "A oficina de CAD precisa do extra `cad` (build123d), que não está instalado."
        )

    monkeypatch.setattr(cad, "load_kernel", no_kernel)
    delivery = deliver(
        bracket_robot(),
        vehicle.library(),
        tmp_path,
        render=False,
        firmware_build_root=tmp_path / "sem-firmware",
        export_parts=export_pieces,
    )
    assert delivery.parts == []
    (warning,) = [w for w in delivery.warnings if "Peças para impressão" in w]
    assert "extra `cad`" in warning and "fora da entrega" in warning
    assert (tmp_path / "manual" / "manual.md").is_file()
    assert "Vazia (veja os avisos)" in (tmp_path / "LEIA-ME.md").read_text(encoding="utf-8")


def test_rejected_stl_is_not_delivered(tmp_path, monkeypatch):
    needs_kernel()
    real = cad.export_stl

    def leaky(solid, path=None, **kwargs):
        good = real(solid, **kwargs)
        return SimpleNamespace(
            data=good.data,
            check=good.check,
            watertight=False,
            within_tolerance=True,
            volume_error_rel=good.volume_error_rel,
            volume_tolerance_rel=good.volume_tolerance_rel,
        )

    monkeypatch.setattr(cad, "export_stl", leaky)
    result = export_pieces(bracket_robot(), vehicle.library(), tmp_path)
    assert sorted(p.name for p in result.files) == ["LEIA-ME.md", "cantoneira.step"]
    assert not (tmp_path / "cantoneira.stl").exists()
    assert not (tmp_path / "cantoneira.3mf").exists()
    assert "não saiu estanque" in result.warnings[0]
    assert not result.pieces[0].accepted
    assert "| NÃO |" in (tmp_path / "LEIA-ME.md").read_text(encoding="utf-8")


def test_cli_deliver_with_parts_on_the_workshop_example(tmp_path, capsys, monkeypatch):
    needs_kernel()
    monkeypatch.chdir(ROOT)
    out = tmp_path / "entrega"
    code = main(
        [
            "deliver",
            "examples/robo_4_rodas_oficina/robo.yaml",
            "--out",
            str(out),
            "--with-parts",
            "--no-render",
        ]
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert "Entrega gravada em" in printed
    for name in ("placa_chassi.step", "placa_chassi.stl", "placa_chassi.3mf", "LEIA-ME.md"):
        assert (out / "pecas_3d" / name).is_file()
    assert cad.check_stl((out / "pecas_3d" / "placa_chassi.stl").read_bytes()).watertight
    index = (out / "LEIA-ME.md").read_text(encoding="utf-8")
    assert "4 arquivo(s) para impressão" in index
    assert (out / "compras" / "lista_de_compras.csv").is_file()
    assert (out / "manual" / "manual.html").is_file()
    manual = (out / "manual" / "manual.md").read_text(encoding="utf-8")
    assert "Geometria: peça da oficina `placa_chassi`" in manual and "shape=" not in manual
    listing = (out / "compras" / "lista_de_compras.md").read_text(encoding="utf-8")
    assert "peça da oficina `placa_chassi`" in listing and "shape=" not in listing


def test_cli_deliver_without_the_flag_leaves_the_parts_out(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(ROOT)
    out = tmp_path / "entrega"
    assert (
        main(["deliver", "examples/robo_4_rodas/robo.yaml", "--out", str(out), "--no-render"]) == 0
    )
    assert not (out / "pecas_3d").exists()
    assert "a exportação de peças não foi pedida" in (out / "LEIA-ME.md").read_text("utf-8")
    assert main(["deliver", "nao_existe.yaml", "--out", str(out)]) == 2
    assert "erro:" in capsys.readouterr().err


def test_cli_without_the_cad_extra_warns_and_still_delivers(tmp_path, capsys, monkeypatch):
    """Robo com peca da oficina, kernel de CAD ausente e renderizacao ligada (o padrao
    da CLI): a entrega sai com lista de compras e manual, sem pecas e sem imagens, e
    cada falta vira aviso."""
    import importlib
    import sys

    import yaml

    from bancada.robot import solid

    def no_kernel():
        raise cad.KernelUnavailableError(
            "A oficina de CAD precisa do extra `cad` (build123d), que não está instalado."
        )

    # Cada modulo da oficina guarda a sua referencia a load_kernel: troca em todos.
    importlib.import_module("bancada.cad.build")
    for name, module in list(sys.modules.items()):
        if name.startswith("bancada.cad") and hasattr(module, "load_kernel"):
            monkeypatch.setattr(module, "load_kernel", no_kernel)
    monkeypatch.setattr(solid, "_CACHE", {})
    data = yaml.safe_load((OFICINA / "robo.yaml").read_text(encoding="utf-8"))
    # Peca com outro nome e outra cota: nada em cache pode esconder a falta do kernel.
    piece = data["pieces"].pop("placa_chassi")
    piece["name"] = "placa_sem_kernel"
    piece["params"]["espessura"] = "4.5 mm"
    data["pieces"]["placa_sem_kernel"] = piece
    data["bodies"][0]["geometry"]["piece"] = "placa_sem_kernel"
    robot_file = tmp_path / "robo.yaml"
    robot_file.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    out = tmp_path / "entrega"
    code = main(
        [
            "deliver",
            str(robot_file),
            "--out",
            str(out),
            "--with-parts",
            "--parts",
            str(ROOT / "parts"),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert "Traceback" not in captured.err
    assert "aviso: Peças para impressão fora da entrega" in captured.out
    assert "extra `cad`" in captured.out
    assert "aviso: Manual sem imagens" in captured.out
    assert list((out / "pecas_3d").iterdir()) == []
    assert "placa_sem_kernel" in (out / "manual" / "manual.md").read_text(encoding="utf-8")
    assert (out / "compras" / "lista_de_compras.md").is_file()
