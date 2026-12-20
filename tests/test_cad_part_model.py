"""Fase 6B, item 2: importacao de modelo 3D de peca.

O STEP do fabricante nao esta no repo (licenca nao declarada, decisao 6B-D2). O
caminho inteiro e testado com um STEP sintetico, gerado aqui com as cotas do corpo
de reserva de uma peca de teste. O teste com o STEP real do motor 37D so roda onde
o arquivo foi baixado (`bancada parts model pololu.37d-12v-50-1-encoder --fetch`).
"""

import hashlib
import io
import zipfile
from pathlib import Path

import pytest

bd = pytest.importorskip("build123d", exc_type=ImportError)

from bancada.cad import part_model  # noqa: E402
from bancada.cli import main  # noqa: E402
from bancada.parts import load_library  # noqa: E402

ROOT = Path(__file__).parent.parent
MOTOR = "pololu.37d-12v-50-1-encoder"


@pytest.fixture(scope="module")
def motor():
    return load_library(ROOT / "parts").parts[MOTOR]


def synthetic_motor_step(path: Path, *, body_diameter=37.0, shaft_length=15.5) -> Path:
    """Um motor com as cotas do corpo de reserva do 37D, nas coordenadas do arquivo
    do fabricante (origem deslocada de `model_3d.placement`), em milimetros."""
    ox, oy, oz = 19.93, 0.0, 19.92
    body = bd.Pos(ox, oy, oz - 35.0) * bd.Cylinder(body_diameter / 2, 70.0)
    boss = bd.Pos(ox, oy - 7.0, oz + 3.25) * bd.Cylinder(6.0, 6.5)
    shaft = bd.Pos(ox, oy - 7.0, oz + 6.5 + shaft_length / 2) * bd.Cylinder(3.0, shaft_length)
    bd.export_step(body + boss + shaft, str(path))
    return path


def test_synthetic_model_matches_the_envelope_within_the_published_tolerance(motor, tmp_path):
    report = part_model.measure(synthetic_motor_step(tmp_path / "m.step"), motor)
    assert part_model.TOLERANCE == 0.01
    assert report.ok
    assert [c.what for c in report.comparisons] == [
        "corpo: diâmetro",
        "ressalto: diâmetro",
        "eixo: diâmetro",
        "corpo: comprimento ao longo do eixo",
        "ressalto + eixo: comprimento ao longo do eixo",
    ]
    assert all(abs(c.relative) < 1e-6 for c in report.comparisons)
    # Volume dos tres cilindros: pi (18,5^2 . 70 + 6^2 . 6,5 + 3^2 . 15,5) mm^3.
    import math

    expected = math.pi * (18.5**2 * 70 + 6**2 * 6.5 + 3**2 * 15.5) * 1e-9
    assert report.volume == pytest.approx(expected, rel=1e-6)
    # Caixa envolvente ja no referencial da peca: 70 mm de corpo mais 22 mm de eixo.
    assert report.size[2] == pytest.approx(0.092, abs=1e-6)


def test_model_out_of_tolerance_is_reported_dimension_by_dimension(motor, tmp_path):
    step = synthetic_motor_step(tmp_path / "m.step", body_diameter=38.0, shaft_length=18.0)
    report = part_model.measure(step, motor)
    bad = {c.what: c.relative for c in report.comparisons if not c.ok}
    assert not report.ok
    assert bad["corpo: diâmetro"] == pytest.approx(38 / 37 - 1, abs=1e-6)
    assert bad["ressalto + eixo: comprimento ao longo do eixo"] == pytest.approx(
        24.5 / 22 - 1, abs=1e-6
    )
    text = part_model.format_report(motor, report)
    assert "FORA" in text and "tolerância do critério: 1%" in text


def test_glb_is_written_in_the_part_frame(motor, tmp_path):
    out = part_model.write_glb(synthetic_motor_step(tmp_path / "m.step"), motor, tmp_path / "m.glb")
    data = out.read_bytes()
    assert data[:4] == b"glTF" and len(data) > 1000


def test_fetch_checks_the_hash_and_extracts_the_member(motor, tmp_path, monkeypatch):
    monkeypatch.setenv("BANCADA_MODELS_DIR", str(tmp_path / "models"))
    member = motor.model_3d.source_member
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(member, b"ISO-10303-21;")
    payload = buffer.getvalue()

    class Reply(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    # Soma diferente da registrada na peca: recusa e nao grava nada.
    with pytest.raises(part_model.PartModelError, match="soma"):
        part_model.fetch(motor, opener=lambda url: Reply(payload))
    assert not (tmp_path / "models").exists()

    good = motor.model_copy(
        update={
            "model_3d": motor.model_3d.model_copy(
                update={"sha256": hashlib.sha256(payload).hexdigest()}
            )
        }
    )
    path = part_model.fetch(good, opener=lambda url: Reply(payload))
    assert path == tmp_path / "models" / MOTOR / member
    assert path.read_bytes() == b"ISO-10303-21;"


def test_fetch_refuses_anything_but_https(motor):
    plain = motor.model_copy(
        update={
            "model_3d": motor.model_3d.model_copy(
                update={"source_url": "http://exemplo.test/m.zip"}
            )
        }
    )
    with pytest.raises(part_model.PartModelError, match="https"):
        part_model.fetch(plain, opener=lambda url: pytest.fail("não devia baixar"))


def test_cli_measures_a_local_step_and_never_downloads(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BANCADA_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(part_model.urllib.request, "urlopen", lambda *a, **k: pytest.fail("rede"))
    step = synthetic_motor_step(tmp_path / "m.step")
    code = main(["parts", "model", MOTOR, "--step", str(step), "--dir", str(ROOT / "parts")])
    out = capsys.readouterr().out
    assert code == 0 and "corpo: diâmetro" in out and "GLB:" in out
    assert (tmp_path / "models" / MOTOR).is_dir()

    # Sem --step e sem arquivo local: diz como baixar, e nao baixa sozinho.
    monkeypatch.setenv("BANCADA_MODELS_DIR", str(tmp_path / "vazio"))
    assert main(["parts", "model", MOTOR, "--dir", str(ROOT / "parts")]) == 2
    assert "--fetch" in capsys.readouterr().err


def test_real_manufacturer_step_matches_the_datasheet(motor):
    """Criterio de pronto do item 2, com o arquivo da Pololu. Pulado onde o arquivo
    nao foi baixado (CI inclusive): o repo nao pode leva-lo."""
    step = part_model.local_path(motor)
    if not step.is_file():
        pytest.skip(f"modelo do fabricante não baixado ({step}); rode `parts model --fetch`")
    report = part_model.measure(step, motor)
    assert report.ok, part_model.format_report(motor, report)
