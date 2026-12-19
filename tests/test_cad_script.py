"""Peca por script: subprocesso, tempo limite e recusa de caminho fora do projeto.
Os scripts sao ficticios (tests/fixtures/cad/projeto)."""

import os
import shutil
import time
from pathlib import Path

import pytest

from bancada.cad import ScriptError, build_script, resolve_script, run_script, script_timeout
from bancada.cad.script import DEFAULT_SCRIPT_TIMEOUT_S, ENV_TIMEOUT
from tests.test_cad_build import MATERIAL, RHO, library

if os.environ.get("BANCADA_CAD_REQUIRED") == "1":
    import build123d as bd
else:
    bd = pytest.importorskip("build123d", exc_type=ImportError)

SOURCE = Path(__file__).parent / "fixtures" / "cad" / "projeto"
BOX_PARAMS = {"largura": "20 mm", "profundidade": "largura / 2", "altura": "0.5 cm"}


@pytest.fixture
def project(tmp_path):
    """Copia do projeto ficticio, mais um script com erro de sintaxe (escrito aqui
    para nao deixar um .py invalido no repositorio) e um script valido FORA da
    pasta do projeto."""
    root = tmp_path / "projeto"
    shutil.copytree(SOURCE, root)
    (root / "pecas" / "sintaxe_errada.py").write_text(
        "def build(params):\n    return (1 +\n", encoding="utf-8"
    )
    (tmp_path / "fora.py").write_text(
        "import build123d as bd\n\n\ndef build(params):\n    return bd.Box(1, 1, 1)\n",
        encoding="utf-8",
    )
    return root


def test_script_success(project, monkeypatch):
    monkeypatch.delenv(ENV_TIMEOUT, raising=False)
    solid = run_script(project, "pecas/caixa.py", BOX_PARAMS)
    # Os parametros chegam ao script em mm: 20 x 10 x 5.
    assert solid.volume == pytest.approx(20.0 * 10.0 * 5.0, rel=1e-9)
    assert isinstance(solid, bd.Shape)


def test_script_result_has_mass_properties(project, monkeypatch):
    monkeypatch.delenv(ENV_TIMEOUT, raising=False)
    r = build_script(project, "pecas/caixa.py", MATERIAL, library(), BOX_PARAMS)
    v = 20.0 * 10.0 * 5.0 * 1e-9
    assert r.name == "caixa"
    assert r.volume == pytest.approx(v, rel=1e-9)
    assert r.mass == pytest.approx(RHO * v, rel=1e-9)
    # Caixa centrada na origem: Ixx = m (b^2 + c^2) / 12.
    assert r.inertia[0][0] == pytest.approx(RHO * v * (0.010**2 + 0.005**2) / 12, rel=1e-9)
    assert {p.name: p.text for p in r.params}["profundidade"] == "10 mm"


def test_script_syntax_error(project):
    with pytest.raises(ScriptError, match="erro de sintaxe na linha 2") as exc:
        run_script(project, "pecas/sintaxe_errada.py")
    assert exc.value.kind == "sintaxe"
    assert "pecas/sintaxe_errada.py" in str(exc.value)


def test_script_exception(project):
    with pytest.raises(ScriptError, match="falhou na linha 5: ZeroDivisionError") as exc:
        run_script(project, "pecas/levanta_excecao.py")
    assert exc.value.kind == "excecao"
    # Resumo, nao o traceback inteiro.
    assert "Traceback" not in str(exc.value)
    assert len(str(exc.value).splitlines()) == 1


def test_script_missing_param_is_reported_as_script_error(project):
    with pytest.raises(ScriptError, match="KeyError: 'largura'") as exc:
        run_script(project, "pecas/caixa.py", {"altura": "5 mm"})
    assert exc.value.kind == "excecao"


def test_script_without_build_or_wrong_return(project):
    with pytest.raises(ScriptError, match="não define a função build") as exc:
        run_script(project, "pecas/sem_build.py")
    assert exc.value.kind == "contrato"
    with pytest.raises(ScriptError, match="devolveu int") as exc:
        run_script(project, "pecas/devolve_numero.py")
    assert exc.value.kind == "contrato"


def test_infinite_loop_hits_the_timeout_from_env(project, monkeypatch):
    monkeypatch.setenv(ENV_TIMEOUT, "1.5")
    assert script_timeout() == 1.5
    started = time.monotonic()
    with pytest.raises(ScriptError, match=r"tempo limite de 1\.5 s") as exc:
        run_script(project, "pecas/laco_infinito.py")
    elapsed = time.monotonic() - started
    assert exc.value.kind == "tempo"
    assert ENV_TIMEOUT in str(exc.value)
    assert 1.4 < elapsed < 10.0
    # Quem chamou continua de pe e consegue rodar outro script em seguida.
    monkeypatch.delenv(ENV_TIMEOUT)
    assert run_script(project, "pecas/caixa.py", BOX_PARAMS).volume > 0


def test_timeout_env_is_read_at_call_time_and_validated(monkeypatch):
    monkeypatch.delenv(ENV_TIMEOUT, raising=False)
    assert script_timeout() == DEFAULT_SCRIPT_TIMEOUT_S
    monkeypatch.setenv(ENV_TIMEOUT, "12")
    assert script_timeout() == 12.0
    for bad in ("abc", "0", "-3", "inf", "nan"):
        monkeypatch.setenv(ENV_TIMEOUT, bad)
        with pytest.raises(ScriptError, match="não é um tempo válido") as exc:
            script_timeout()
        assert exc.value.kind == "config"


@pytest.mark.parametrize(
    "script",
    ["../fora.py", "pecas/../../fora.py", "pecas/../pecas/caixa.py", "..\\fora.py"],
)
def test_path_with_dotdot_is_refused(project, script):
    with pytest.raises(ScriptError, match="recusado") as exc:
        run_script(project, script)
    assert exc.value.kind == "caminho"


def test_absolute_path_outside_the_project_is_refused(project):
    outside = project.parent / "fora.py"
    assert outside.is_file()
    with pytest.raises(ScriptError, match="fora da pasta do projeto") as exc:
        run_script(project, outside)
    assert exc.value.kind == "caminho"
    with pytest.raises(ScriptError, match="fora da pasta do projeto"):
        run_script(project, str(outside))


def test_absolute_path_inside_the_project_is_accepted(project):
    inside = project / "pecas" / "caixa.py"
    assert resolve_script(project, inside) == inside.resolve()


def test_link_that_points_outside_is_refused(project):
    link = project / "pecas" / "atalho.py"
    try:
        link.symlink_to(project.parent / "fora.py")
    except OSError:
        pytest.skip("este sistema não deixa criar atalho simbólico sem privilégio")
    with pytest.raises(ScriptError, match="fora da pasta do projeto"):
        resolve_script(project, "pecas/atalho.py")


def test_missing_file_and_wrong_extension_are_refused(project):
    with pytest.raises(ScriptError, match="não encontrado"):
        resolve_script(project, "pecas/nao_existe.py")
    (project / "pecas" / "notas.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ScriptError, match=r"arquivo \.py"):
        resolve_script(project, "pecas/notas.txt")
    with pytest.raises(ScriptError, match="pasta do projeto não existe"):
        resolve_script(project / "nao_existe", "caixa.py")


def test_bad_param_expression_is_a_script_error(project):
    with pytest.raises(ScriptError, match="nome desconhecido") as exc:
        run_script(project, "pecas/caixa.py", {"largura": "x * 2"})
    assert exc.value.kind == "config"
