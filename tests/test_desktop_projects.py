"""Projetos em disco do modo programa: abrir, salvar, recentes e rascunho. Sem janela."""

import shutil
from pathlib import Path

import pytest
import yaml

from bancada.desktop.projects import (
    ProjectConflict,
    ProjectError,
    ProjectStore,
    linked_files,
    write_atomic,
)
from bancada.desktop.window import Bridge

EXAMPLES = Path(__file__).parent.parent / "examples"


def read(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def doc_of(folder: Path, scenario: str = "rampa.yaml") -> dict:
    return {
        "robot": read(folder / "robo.yaml"),
        "scenario": read(folder / scenario),
        "mission": read(folder / "missao.yaml"),
    }


@pytest.fixture
def store(tmp_path):
    return ProjectStore(EXAMPLES, tmp_path / "estado")


@pytest.fixture
def folder(tmp_path):
    target = tmp_path / "meu robô"
    shutil.copytree(EXAMPLES / "robo_4_rodas", target)
    return target


def test_saving_without_changes_touches_nothing(store, folder):
    before = {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()}
    name = store.open(folder)
    assert name == "meu-robô"
    assert store.save(name, doc_of(folder)) == []
    assert {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()} == before


def test_only_the_changed_file_is_written_and_the_old_one_is_kept(store, folder):
    name, doc = store.open(folder), doc_of(folder)
    old = (folder / "robo.yaml").read_bytes()
    doc["robot"]["bodies"][0]["mass"] = "750 g"
    assert store.save(name, doc) == ["robo.yaml"]
    assert read(folder / "robo.yaml")["bodies"][0]["mass"] == "750 g"
    assert (folder / "robo.yaml.bak").read_bytes() == old
    assert not (folder / "rampa.yaml.bak").exists()
    # A gravacao propria nao conta como mudanca de fora.
    doc["robot"]["bodies"][0]["mass"] = "760 g"
    assert store.save(name, doc) == ["robo.yaml"]


def test_a_file_changed_outside_is_not_overwritten_without_asking(store, folder):
    name, doc = store.open(folder), doc_of(folder)
    doc["robot"]["bodies"][0]["mass"] = "750 g"
    outside = (folder / "robo.yaml").read_text(encoding="utf-8") + "\n# de fora\n"
    (folder / "robo.yaml").write_text(outside, encoding="utf-8")
    with pytest.raises(ProjectConflict, match=r"robo\.yaml mudou no disco"):
        store.save(name, doc)
    assert (folder / "robo.yaml").read_text(encoding="utf-8") == outside
    assert store.save(name, doc, force=True) == ["robo.yaml"]


def test_failed_write_keeps_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "robo.yaml"
    path.write_text("antigo", encoding="utf-8")

    def refuse(*_):
        raise PermissionError(13, "acesso negado", str(path))

    monkeypatch.setattr("bancada.desktop.projects.os.replace", refuse)
    with pytest.raises(PermissionError):
        write_atomic(path, "novo")
    assert path.read_text(encoding="utf-8") == "antigo"
    assert [p.name for p in tmp_path.iterdir()] == ["robo.yaml"]


def test_the_scenario_keeps_its_own_file_name(store, tmp_path):
    folder = tmp_path / "cano"
    shutil.copytree(EXAMPLES / "crawler_tubulacao", folder)
    name, doc = store.open(folder), doc_of(folder, "cano.yaml")
    doc["scenario"]["world"]["length"] = "7 m"
    assert store.save(name, doc) == ["cano.yaml"]
    assert not (folder / "rampa.yaml").exists()


def test_save_as_from_an_example_never_touches_the_example(store, tmp_path):
    source = EXAMPLES / "crawler_tubulacao"
    before = {p: p.read_bytes() for p in source.iterdir() if p.is_file()}
    name = store.save_as(
        tmp_path / "copia", doc_of(source, "cano.yaml"), source="crawler_tubulacao"
    )
    assert store.folders[name] == (tmp_path / "copia").resolve()
    assert {p.name for p in (tmp_path / "copia").iterdir()} == {
        "robo.yaml",
        "cano.yaml",
        "missao.yaml",
    }
    assert doc_of(tmp_path / "copia", "cano.yaml") == doc_of(source, "cano.yaml")
    assert {p: p.read_bytes() for p in source.iterdir() if p.is_file()} == before


def test_save_as_refuses_a_folder_with_things_in_it(store, folder, tmp_path):
    with pytest.raises(ProjectError, match="não está vazio"):
        store.save_as(folder, doc_of(folder))


def test_save_as_takes_the_linked_files_along(store, folder, tmp_path):
    (folder / "malhas").mkdir()
    (folder / "malhas" / "chassi.stl").write_bytes(b"stl")
    doc = doc_of(folder)
    doc["robot"]["bodies"][0]["geometry"] = {
        "shape": "mesh",
        "file": "malhas/chassi.stl",
        "file_unit": "mm",
    }
    assert linked_files(doc) == ["malhas/chassi.stl"]
    store.save_as(tmp_path / "b", doc, source=store.open(folder))
    assert (tmp_path / "b" / "malhas" / "chassi.stl").read_bytes() == b"stl"
    # Arquivo citado que nao existe, ou fora da pasta: recusa antes de criar qualquer coisa.
    for bad in ("sumiu.stl", "../fora.stl", str(tmp_path / "x.stl")):
        doc["robot"]["bodies"][0]["geometry"]["file"] = bad
        with pytest.raises(ProjectError):
            store.save_as(tmp_path / "c", doc, source=store.open(folder))
        assert not (tmp_path / "c").exists()


def test_save_as_takes_the_detailed_drawing_along(store, folder, tmp_path):
    (folder / "modelo").mkdir()
    (folder / "modelo" / "chassi.glb").write_bytes(b"glb")
    doc = doc_of(folder)
    doc["robot"]["bodies"][0]["visual"] = {"file": "modelo/chassi.glb"}
    store.save_as(tmp_path / "b", doc, source=store.open(folder))
    assert (tmp_path / "b" / "modelo" / "chassi.glb").read_bytes() == b"glb"


def test_recents_are_ordered_unique_and_existing(store, folder, tmp_path):
    other = tmp_path / "outro"
    shutil.copytree(folder, other)
    for path in (folder, other, folder):
        store.open(path)
    assert [r["name"] for r in store.recents()] == ["meu robô", "outro"]
    # Outra sessao le a mesma lista; pasta apagada some.
    shutil.rmtree(other)
    again = ProjectStore(EXAMPLES, store.state)
    assert [r["name"] for r in again.recents()] == ["meu robô"]
    with pytest.raises(ProjectError, match="recentes"):
        again.open_recent(str(tmp_path))


def test_draft_comes_back_in_another_session_and_saving_clears_it(store, folder):
    name, doc = store.open(folder), doc_of(folder)
    doc["robot"]["bodies"][0]["mass"] = "750 g"
    store.keep_draft(name, doc)
    again = ProjectStore(EXAMPLES, store.state)
    assert again.draft()["robot"] == "robo_4_rodas"
    saved = again.recover_draft()
    assert saved["doc"] == doc
    assert again.folders[saved["project"]] == folder.resolve()
    again.save(saved["project"], saved["doc"])
    assert again.draft() is None


def test_an_ignored_draft_is_set_aside_not_lost(store, folder):
    doc = doc_of(folder)
    store.keep_draft(None, {**doc, "robot": {**doc["robot"], "name": "antigo"}})
    again = ProjectStore(EXAMPLES, store.state)
    again.keep_draft(None, doc)
    again.keep_draft(None, doc)
    assert again.draft()["robot"] == "robo_4_rodas"
    assert '"antigo"' in (store.state / "rascunho-anterior.json").read_text(encoding="utf-8")


def test_damaged_state_files_do_not_stop_the_program(store):
    store.state.mkdir()
    for name in ("recentes.json", "rascunho.json"):
        (store.state / name).write_text("{quebrado", encoding="utf-8")
    assert store.recents() == [] and store.draft() is None


def test_folder_that_is_not_a_project(store, tmp_path):
    with pytest.raises(ProjectError, match=r"falta o robo\.yaml"):
        store.open(tmp_path)


def test_two_folders_with_the_same_name_do_not_mix(store, folder, tmp_path):
    other = tmp_path / "b" / "robo_4_rodas"
    shutil.copytree(folder, other)
    # Nome de um exemplo: a pasta do usuario recebe outro, para nao virar o exemplo.
    assert store.open(other) == "robo_4_rodas-2"
    assert store.open(other) == "robo_4_rodas-2"


# ------------------------------------------------------------------- a ponte


def test_bridge_answers_errors_as_messages_and_cancel_as_cancel(store, folder, tmp_path):
    choice: list[str | None] = [None]
    titles: list[str] = []
    bridge = Bridge(store, lambda: choice[0], lambda name: choice[0], titles.append)
    assert bridge.open() == {"ok": True, "cancelled": True}
    choice[0] = str(tmp_path)
    assert bridge.open()["ok"] is False
    choice[0] = str(folder)
    opened = bridge.open()
    assert opened == {"ok": True, "project": "meu-robô", "path": str(folder.resolve())}
    # Exemplo aberto nao tem pasta: Salvar pergunta onde.
    choice[0] = str(tmp_path / "novo")
    saved = bridge.save("robo_4_rodas", doc_of(EXAMPLES / "robo_4_rodas"))
    assert saved["ok"] and (tmp_path / "novo" / "robo.yaml").is_file()
    bridge.status("robo_4_rodas", True)
    bridge.status("robo_4_rodas", False)
    assert titles == ["robo_4_rodas (não salvo) - bancada", "robo_4_rodas - bancada"]


def test_page_sees_only_the_bridge_methods(store):
    bridge = Bridge(store, lambda: None, lambda name: None)
    assert {n for n in dir(bridge) if not n.startswith("_")} == {
        "hello",
        "open",
        "open_recent",
        "save",
        "save_as",
        "recents",
        "keep_draft",
        "recover_draft",
        "discard_draft",
        "status",
    }
