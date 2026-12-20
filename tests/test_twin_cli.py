"""Comandos `bancada twin compare` e `bancada twin calibrate` sobre o robo exemplo.

A telemetria e sintetica: gerada pela propria simulacao do exemplo e gravada em
arquivo. Nao ha robo fisico neste teste.
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
import pytest

from bancada.io import load_robot, load_scenario
from bancada.parts import load_library
from bancada.twin.cli import add_parsers
from bancada.twin.simulate import simulate_telemetry
from bancada.twin.telemetry import ORIGIN_ROBOT, write_csv

ROOT = Path(__file__).parent.parent
EXAMPLE = ROOT / "examples" / "robo_4_rodas"


def _duty(t):
    return np.full(4, 0.8 if 0.1 <= t < 0.6 else 0.0)


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    run = simulate_telemetry(
        load_robot(EXAMPLE / "robo.yaml"),
        load_library(ROOT / "parts").parts,
        load_scenario(EXAMPLE / "rampa.yaml"),
        np.arange(0.0, 0.8 + 1e-9, 0.01),
        _duty,
        base_dir=EXAMPLE,
    )
    path = tmp_path_factory.mktemp("twin") / "ensaio.csv"
    write_csv(run.telemetry, path)
    return path, run.telemetry


@pytest.fixture
def parser():
    parser = argparse.ArgumentParser()
    add_parsers(parser.add_subparsers(dest="command"))
    return parser


def _args(parser, *extra):
    return parser.parse_args(
        ["twin", *extra, "--parts", str(ROOT / "parts")] if extra else ["twin"]
    )


def test_compare_of_a_run_against_itself_reports_no_error(parser, recorded, capsys, monkeypatch):
    monkeypatch.delenv("BANCADA_DRY_RUN", raising=False)
    path, _ = recorded
    args = _args(
        parser,
        "compare",
        str(EXAMPLE / "robo.yaml"),
        str(EXAMPLE / "rampa.yaml"),
        str(path),
        "--max-delay",
        "0.1",
    )
    assert args.func(args) == 0
    out = capsys.readouterr().out
    assert "Telemetria (sintetica) contra a simulação, 81 pontos" in out
    assert "atraso estimado: +0.0 ms" in out
    # O arquivo guarda 9 algarismos: a diferenca para a simulacao refeita e arredondamento.
    line = next(row for row in out.splitlines() if row.strip().startswith("current:"))
    assert float(line.split(":")[1].split()[0]) < 1e-6


def test_live_address_falls_back_to_the_recorded_file_in_dry_run(
    parser, recorded, capsys, monkeypatch
):
    monkeypatch.delenv("BANCADA_DRY_RUN", raising=False)
    path, _ = recorded
    args = _args(
        parser,
        "compare",
        str(EXAMPLE / "robo.yaml"),
        str(EXAMPLE / "rampa.yaml"),
        str(path),
        "--live",
        "serial:COM99",
    )
    assert args.func(args) == 0
    out = capsys.readouterr().out
    assert "aviso:" in out and "BANCADA_DRY_RUN" in out and "arquivo gravado" in out


def test_calibrate_refuses_to_propose_from_synthetic_telemetry(parser, recorded, capsys, tmp_path):
    path, _ = recorded
    out_dir = tmp_path / "propostas"
    args = _args(
        parser,
        "calibrate",
        str(EXAMPLE / "robo.yaml"),
        str(EXAMPLE / "rampa.yaml"),
        str(path),
        "--propose",
        str(out_dir),
    )
    assert args.func(args) == 2
    captured = capsys.readouterr()
    assert "Calibração cal-" in captured.out and "Erro por sinal" in captured.out
    assert "sintética" in captured.err or "sintetica" in captured.err
    assert not out_dir.exists()


def test_calibrate_writes_proposals_beside_a_copy_and_leaves_the_library_alone(
    parser, recorded, capsys, tmp_path
):
    """Com telemetria marcada como de robo (aqui, a sintetica com a origem trocada so
    para exercitar o caminho), as propostas saem numa pasta a parte e a biblioteca
    fica byte a byte igual."""
    _, telemetry = recorded
    telemetry.origin = ORIGIN_ROBOT
    path = tmp_path / "ensaio_robo.csv"
    write_csv(telemetry, path)
    library = tmp_path / "parts"
    shutil.copytree(ROOT / "parts", library)
    before = {p: p.read_bytes() for p in library.rglob("*") if p.is_file()}
    scenario = tmp_path / "cenarios" / "rampa.yaml"
    scenario.parent.mkdir()
    shutil.copyfile(EXAMPLE / "rampa.yaml", scenario)
    scenario_before = scenario.read_bytes()
    out_dir = tmp_path / "propostas"
    args = parser.parse_args(
        [
            "twin",
            "calibrate",
            str(EXAMPLE / "robo.yaml"),
            str(scenario),
            str(path),
            "--propose",
            str(out_dir),
            "--parts",
            str(library),
        ]
    )
    assert args.func(args) == 0
    out = capsys.readouterr().out
    assert "Nada foi alterado na biblioteca" in out
    assert {p: p.read_bytes() for p in library.rglob("*") if p.is_file()} == before
    assert scenario.read_bytes() == scenario_before
    written = sorted(p.name for p in out_dir.iterdir())
    assert written and all(n.endswith((".proposta.yaml", ".proposta.diff")) for n in written)
    assert "rampa.proposta.yaml" in written
    proposal = (out_dir / "rampa.proposta.yaml").read_text(encoding="utf-8")
    assert "confidence: medido" in proposal and "cal-" in proposal


def test_main_cli_has_the_twin_and_deliver_commands(recorded, capsys, monkeypatch):
    """Pela entrada de verdade (`bancada ...`), nao pelo parser montado no teste."""
    from bancada.cli import build_parser, main

    monkeypatch.delenv("BANCADA_DRY_RUN", raising=False)
    monkeypatch.chdir(ROOT)
    path, _ = recorded
    code = main(
        [
            "twin",
            "compare",
            "examples/robo_4_rodas/robo.yaml",
            "examples/robo_4_rodas/rampa.yaml",
            str(path),
        ]
    )
    assert code == 0
    assert "contra a simulação, 81 pontos" in capsys.readouterr().out
    code = main(
        [
            "twin",
            "calibrate",
            "examples/robo_4_rodas/robo.yaml",
            "examples/robo_4_rodas/rampa.yaml",
            "nao_existe.csv",
        ]
    )
    assert code == 2 and "erro:" in capsys.readouterr().err
    help_text = build_parser().format_help()
    assert "twin" in help_text and "deliver" in help_text
