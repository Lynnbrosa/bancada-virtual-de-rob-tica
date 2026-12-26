"""Desenho detalhado do corpo (campo `visual`): so aparencia, so de dentro do projeto."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from bancada.io import load_robot, load_scenario
from bancada.parts.library import load_library
from bancada.robot.compile import compile_robot
from bancada.robot.schema import Visual
from bancada.server.app import create_app

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "robo_4_rodas"


@pytest.mark.parametrize(
    "file",
    ["../fora.glb", "/etc/x.glb", "C:/x.glb", "a\\b.glb", "modelo/chassi.stl", "chassi"],
)
def test_drawing_outside_the_project_is_refused(file):
    with pytest.raises(ValidationError, match="dentro do projeto"):
        Visual(file=file)


def test_drawing_changes_no_physics():
    robot = load_robot(EXAMPLE / "robo.yaml")
    library = load_library(ROOT / "parts").parts
    scenario = load_scenario(EXAMPLE / "rampa.yaml")
    drawn = robot.model_copy(deep=True)
    for body in drawn.bodies:
        body.visual = Visual(file="modelo/x.glb", note="só desenho")
    models = [
        compile_robot(r, library, scenario, base_dir=EXAMPLE, scenario_dir=EXAMPLE).model
        for r in (robot, drawn)
    ]
    assert models[0].ngeom == models[1].ngeom
    for field in ("body_mass", "body_inertia", "geom_size", "geom_pos", "geom_friction"):
        assert (getattr(models[0], field) == getattr(models[1], field)).all()


def test_route_serves_only_glb_inside_the_project(tmp_path):
    project = tmp_path / "ws" / "robo"
    (project / "modelo").mkdir(parents=True)
    (project / "robo.yaml").write_text("name: x\n", encoding="utf-8")
    (project / "modelo" / "a.glb").write_bytes(b"glTF-teste")
    (tmp_path / "ws" / "segredo.glb").write_bytes(b"fora")
    client = TestClient(create_app(ROOT / "parts", tmp_path / "ws"), base_url="http://127.0.0.1")
    ok = client.get("/api/projects/robo/visual", params={"file": "modelo/a.glb"})
    assert ok.status_code == 200 and ok.content == b"glTF-teste"
    for file in ("../segredo.glb", "robo.yaml", "modelo/nao_existe.glb"):
        assert client.get("/api/projects/robo/visual", params={"file": file}).status_code == 404
