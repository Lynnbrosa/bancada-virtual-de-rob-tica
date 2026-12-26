"""Manual de montagem do robo exemplo: tudo o que o arquivo descreve, e so isso."""

import re
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

from bancada.export import manual as manual_module
from bancada.export.manual import ManualError, build_manual, to_html, to_markdown, write_manual
from bancada.export.render import VIEWS, png_bytes, render_views
from bancada.io import load_robot
from bancada.parts import load_library
from bancada.robot.schema import Robot
from tests import vehicle

ROOT = Path(__file__).parent.parent
EXAMPLE = ROOT / "examples" / "robo_4_rodas" / "robo.yaml"


@pytest.fixture(scope="module")
def example():
    return load_robot(EXAMPLE), load_library(ROOT / "parts").parts


@pytest.fixture(scope="module")
def plain(example):
    robot, library = example
    return build_manual(robot, library, render=False)


def test_manual_lists_every_body_mount_joint_and_wire_of_the_example(example, plain):
    robot, _ = example
    text = to_markdown(plain)
    assert [s.title for s in plain.sections] == [
        "Corpos da estrutura",
        "Montagem mecânica",
        "Ligações elétricas",
    ]
    for body in robot.bodies:
        assert f"Corpo `{body.name}`" in text
    for mount in robot.mounts:
        assert f"`{mount.name}`: " in text, mount.name
    for joint in robot.joints:
        assert f"Junta `{joint.name}`: montar `{joint.child}` em `{joint.parent}`" in text
    wiring = plain.sections[2]
    assert len(wiring.steps) == len(robot.wires) == 12
    for wire, step in zip(robot.wires, wiring.steps, strict=True):
        assert f"`{wire.a}` a `{wire.b}`" in step.title
    assert "terminal `M1A` de `driver_dianteiro` (Pololu" in text
    # Numeros do arquivo, nas unidades do manual.
    assert "caixa de 250 mm x 160 mm x 40 mm" in text and "Massa de projeto: 600 g" in text
    assert "`motor_de`: Pololu" in text and "posição x = 90 mm, y = 94.5 mm, z = 38 mm" in text
    assert "giro (roll, pitch, yaw) = (-90°, 0°, 0°)" in text
    assert "Junta acionada por `motor_td`" in text


def test_steps_follow_the_joints_from_the_chassis(plain):
    titles = [step.title for step in plain.sections[1].steps]
    assert titles[0] == "Posicionar o corpo raiz `chassi`"
    assert titles[1] == "Prender as peças em `chassi`"
    assert [t.split("`")[1] for t in titles[2:]] == ["eixo_de", "eixo_dd", "eixo_te", "eixo_td"]
    numbers = re.findall(r"### Etapa (\d+)\.", to_markdown(plain))
    assert numbers == [str(n) for n in range(1, len(plain.steps) + 1)]
    assert len(plain.steps) == 5 + 6 + 12


def test_chain_of_joints_is_walked_in_order_and_orphans_are_refused():
    data = vehicle.robot_dict()
    data["bodies"].append(
        {
            "name": "antena",
            "geometry": {"shape": "sphere", "radius": "5 mm"},
            "pose": {"xyz": ["100 mm", "120 mm", "100 mm"]},
            "mass": "1 g",
        }
    )
    data["joints"].append(
        {"name": "haste", "type": "fixed", "parent": "roda_fl", "child": "antena"}
    )
    manual = build_manual(Robot.model_validate(data), vehicle.library(), render=False)
    titles = [step.title for step in manual.sections[1].steps]
    # A antena e neta do chassi: so entra depois das quatro rodas (filhas).
    assert titles.index("Junta `haste`: montar `antena` em `roda_fl`") > titles.index(
        "Junta `eixo_rr`: montar `roda_rr` em `chassi`"
    )
    assert "Junta fixa (sem movimento)." in to_markdown(manual)
    data["joints"].pop()
    with pytest.raises(ManualError, match="raiz"):
        build_manual(Robot.model_validate(data), vehicle.library(), render=False)


def test_manual_does_not_invent_steps(plain):
    text = to_markdown(plain).lower()
    for invented in ("parafuso m", "solda", "chave allen", "awg", "n·m de aperto"):
        assert invented not in text
    assert "## limites deste manual" in text
    assert "não constam do arquivo" in text
    assert any("sem imagens" in w for w in plain.warnings)


def test_html_is_standalone(plain):
    page = to_html(plain)
    assert page.startswith("<!DOCTYPE html>") and '<html lang="pt-BR">' in page
    assert "<script" not in page and "<link" not in page
    assert 'src="http' not in page and "url(" not in page
    assert page.count("<h3>Etapa ") == len(plain.steps)
    assert "<code>motor_de</code>" in page and "`" not in page
    assert 'class="aviso"' in page


def test_text_from_the_robot_file_is_escaped_in_html():
    data = vehicle.robot_dict()
    data["name"] = "robo <b>&</b>"
    page = to_html(build_manual(Robot.model_validate(data), vehicle.library(), render=False))
    assert "robo &lt;b&gt;&amp;&lt;/b&gt;" in page and "<b>&</b>" not in page


def test_png_writer_round_trips_the_pixels():
    image = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    data = png_bytes(image)
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR"
    width, height, depth, color = struct.unpack(">IIBB", data[16:26])
    assert (width, height, depth, color) == (5, 4, 8, 2)
    start = data.index(b"IDAT") + 4
    length = struct.unpack(">I", data[start - 8 : start - 4])[0]
    rows = zlib.decompress(data[start : start + length])
    back = np.frombuffer(rows, dtype=np.uint8).reshape(4, 1 + 5 * 3)
    assert np.all(back[:, 0] == 0) and np.array_equal(back[:, 1:].reshape(4, 5, 3), image)
    crc = struct.unpack(">I", data[start + length : start + length + 4])[0]
    assert crc == zlib.crc32(b"IDAT" + data[start : start + length])
    with pytest.raises(ValueError):
        png_bytes(np.zeros((2, 2, 4), dtype=np.uint8))


def test_rendered_manual_has_images_or_says_why_not(example, tmp_path):
    """O renderizador offscreen depende de OpenGL na maquina. Com ele, o manual traz
    as tres vistas; sem ele, sai sem imagens e com o aviso. Os dois casos sao validos;
    o teste diz qual aconteceu."""
    robot, library = example
    manual = build_manual(robot, library, base_dir=EXAMPLE.parent)
    written = write_manual(manual, tmp_path)
    markdown = (tmp_path / "manual.md").read_text(encoding="utf-8")
    page = (tmp_path / "manual.html").read_text(encoding="utf-8")
    if not manual.images:
        assert any("sem imagens" in w and "MuJoCo" in w for w in manual.warnings)
        assert "<img" not in page and "![" not in markdown
        assert written == [tmp_path / "manual.md", tmp_path / "manual.html"]
        pytest.skip(f"renderizador indisponível nesta máquina: {manual.warnings}")
    assert manual.warnings == []
    assert set(manual.images) == {name for name, *_ in VIEWS}
    for name, data in manual.images.items():
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        assert struct.unpack(">II", data[16:24]) == (960, 720)
        assert (tmp_path / "imagens" / name).read_bytes() == data
        assert f"](imagens/{name})" in markdown
        # Imagem com o robo dentro, nao um quadro de uma cor so.
        start = data.index(b"IDAT") + 4
        length = struct.unpack(">I", data[start - 8 : start - 4])[0]
        pixels = np.frombuffer(zlib.decompress(data[start : start + length]), dtype=np.uint8)
        assert pixels.std() > 20
    assert "esfera vermelha" in markdown
    assert page.count('src="data:image/png;base64,') == 3 and 'src="http' not in page


def test_manual_survives_a_renderer_that_fails(example, monkeypatch):
    robot, library = example
    monkeypatch.setattr(
        manual_module, "render_views", lambda xml: ({}, "o renderizador falhou: sem OpenGL")
    )
    manual = build_manual(robot, library)
    assert manual.images == {}
    assert manual.warnings == ["Manual sem imagens: o renderizador falhou: sem OpenGL."]
    assert "> Manual sem imagens" in to_markdown(manual) and "<img" not in to_html(manual)


def test_renderer_reports_a_broken_model_instead_of_raising():
    images, reason = render_views("<mujoco><isto_nao_existe/></mujoco>")
    assert images == {} and "falhou" in reason
