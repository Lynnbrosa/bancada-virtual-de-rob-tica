"""Fase 6B, itens 3 e 4: catalogo visual, encaixe e vista eletrica no navegador.

Mesmo esquema de tests/test_e2e.py: so roda com BANCADA_E2E=1 e com web/dist
compilado. O servidor sobe aqui com as pecas reais de parts/ mais as pecas
FICTICIAS de tests/fixtures/parts (nenhuma tem corpo nem pinos: servem para os
estados "sem modelo" e "sem pinos") e um cubo ficticio com furo D, escrito aqui
mesmo, para haver um encaixe compativel entre duas pecas da biblioteca.
"""

from __future__ import annotations

import math
import os
import shutil
import socket
import threading
import time
from pathlib import Path

import pytest
import yaml

from tests.test_e2e import (
    BATTERY,
    DIST,
    DRIVER,
    MOTOR,
    ROOT,
    SHOTS,
    on_screen,
    open_page,
    wait_checked,
)

EXAMPLE = ROOT / "examples" / "robo_4_rodas" / "robo.yaml"
FAKE_BATTERY = "teste.bateria-ficticia"
HUB = "teste.cubo-ficticio"

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(
        os.environ.get("BANCADA_E2E") != "1" or not (DIST / "index.html").is_file(),
        reason="interface web: defina BANCADA_E2E=1 e compile web/dist (npm run build)",
    ),
]

_FAKE = {"note": "PECA FICTICIA do teste de encaixe; o numero nao significa nada"}
_FAKE_AT = {"unit": "mm", "source": _FAKE, "confidence": "estimado"}


def _mm(value: float) -> dict:
    return {"value": value, "unit": "mm", "source": _FAKE, "confidence": "estimado"}


def hub_part() -> dict:
    """Cubo ficticio com furo D de 6,1 mm: o eixo D de 6 mm do motor entra nele."""
    part = yaml.safe_load((ROOT / "tests/fixtures/parts/wheel_ficticio.yaml").read_text("utf-8"))
    part.update(
        id=HUB,
        model="CUBO-FICTICIO-1",
        # Sem massa o servidor recusa a montagem: valor ficticio, como o resto.
        mass={"value": 12, "unit": "g", "source": _FAKE, "confidence": "estimado"},
        frame="PECA FICTICIA. Origem no centro da face do cubo; +Z sai da face.",
        envelope=[
            {
                "shape": "cylinder",
                "name": "cubo",
                "diameter": _mm(20),
                "length": _mm(10),
                "at": {"xyz": [0, 0, -10], **_FAKE_AT},
            }
        ],
        mounts=[
            {
                "name": "furo",
                "type": "furo_d",
                "at": {"xyz": [0, 0, 0], "axis": [0, 0, 1], "ref": [1, 0, 0], **_FAKE_AT},
                "diameter": _mm(6.1),
                "flat": _mm(5.5),
            }
        ],
    )
    return part


@pytest.fixture(scope="module")
def parts_dir(tmp_path_factory):
    target = tmp_path_factory.mktemp("parts")
    shutil.copytree(ROOT / "parts", target / "reais")
    shutil.copytree(ROOT / "tests" / "fixtures" / "parts", target / "ficticias")
    text = yaml.safe_dump(hub_part(), sort_keys=False, allow_unicode=True)
    (target / "ficticias" / "cubo_ficticio.yaml").write_text(text, encoding="utf-8")
    return target


@pytest.fixture(scope="module")
def server(parts_dir, tmp_path_factory):
    # Sem modelos 3D locais: a vista desenha o corpo de reserva em qualquer maquina,
    # mesmo naquela em que o STEP do fabricante foi baixado.
    previous = os.environ.get("BANCADA_MODELS_DIR")
    os.environ["BANCADA_MODELS_DIR"] = str(tmp_path_factory.mktemp("sem-modelos"))
    import uvicorn

    from bancada.server.app import create_app

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    app = create_app(parts_dir, ROOT / "examples", web_dir=DIST)
    instance = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=instance.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not instance.started:
        assert time.monotonic() < deadline, "o servidor nao subiu"
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    instance.should_exit = True
    thread.join(timeout=10)
    if previous is None:
        os.environ.pop("BANCADA_MODELS_DIR", None)
    else:
        os.environ["BANCADA_MODELS_DIR"] = previous


@pytest.fixture(scope="module")
def browser():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        chromium = p.chromium.launch(
            args=[
                "--use-angle=swiftshader",
                "--enable-unsafe-swiftshader",
                "--ignore-gpu-blocklist",
            ]
        )
        yield chromium
        chromium.close()


def wait_wired(page):
    """Espera a conferencia das ligacoes (POST /api/wiring) alcancar a ultima edicao."""
    page.wait_for_function(
        """() => {
            const app = document.querySelector('[data-testid=app]');
            return app && app.dataset.revision === app.dataset.wiring;
        }"""
    )


def open_example(page):
    page.get_by_test_id("open-project").select_option("robo_4_rodas")
    page.get_by_test_id("tree-body-chassi").wait_for()
    wait_checked(page)
    wait_wired(page)
    page.wait_for_timeout(500)  # a vista 3D termina de desenhar


def electrical(page):
    page.get_by_test_id("view-tab-eletrica").click()
    page.get_by_test_id("electrical").wait_for()


def connect(page, a, b):
    page.get_by_test_id(f"pin-{a}").click()
    page.get_by_test_id(f"pin-{b}").click()


def wires_on_screen(page):
    """Os fios desenhados: {id: {a, b}}, lidos da vista eletrica."""
    return page.evaluate(
        """() => Object.fromEntries(
            [...document.querySelectorAll('[data-testid^="wire-w"]')].map(
                (g) => [g.dataset.testid.slice(5), [g.dataset.a, g.dataset.b]]))"""
    )


def findings(page, rule=None, severity=None):
    selector = "[data-testid=finding]"
    if rule:
        selector += f"[data-rule={rule}]"
    if severity:
        selector += f"[data-severity={severity}]"
    return page.locator(selector)


def export_yaml(page):
    with page.expect_download() as download:
        page.get_by_test_id("export-yaml").click()
    return yaml.safe_load(Path(download.value.path()).read_text(encoding="utf-8"))


def pairs(wires):
    return {frozenset((w["a"], w["b"])) for w in wires}


def drag_part(page, part_id, x, y):
    page.get_by_test_id(f"part-{part_id}").hover()
    page.mouse.down()
    page.mouse.move(x - 40, y - 40, steps=5)
    page.mouse.move(x, y, steps=5)
    page.wait_for_timeout(150)
    page.mouse.up()


def fit_point_on_screen(page, owner, name):
    """Onde um ponto de fixacao desenhado esta na tela (pixels da pagina)."""
    return page.evaluate(
        """([owner, name]) => {
            const view = window.__bancadaView;
            let found = null;
            view.scene.traverse((o) => {
                const t = o.userData.fitPoint;
                if (t && t.owner === owner && t.point === name) found = o;
            });
            found.updateWorldMatrix(true, false);
            const p = found.getWorldPosition(found.position.clone()).project(view.camera);
            const box = view.canvas.getBoundingClientRect();
            return [box.left + ((p.x + 1) / 2) * box.width, box.top + ((1 - p.y) / 2) * box.height];
        }""",
        [owner, name],
    )


def mount_names(page):
    return page.locator("[data-testid^=tree-mount-]").evaluate_all(
        "items => items.map((i) => i.dataset.testid.slice('tree-mount-'.length))"
    )


def field_values(page, test_id, unit):
    values = [page.get_by_test_id(f"{test_id}-{i}").input_value() for i in range(3)]
    assert all(v.endswith(f" {unit}") for v in values), values
    return [float(v.removesuffix(f" {unit}")) for v in values]


def rotation(rpy_deg):
    """R = Rz(yaw) Ry(pitch) Rx(roll), a convencao de Pose.rpy; linhas da matriz."""
    r, p, y = (math.radians(v) for v in rpy_deg)
    cr, sr, cp, sp, cy, sy = (
        math.cos(r),
        math.sin(r),
        math.cos(p),
        math.sin(p),
        math.cos(y),
        math.sin(y),
    )
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def apply(rot, v):
    return [sum(rot[i][k] * v[k] for k in range(3)) for i in range(3)]


def test_wiring_by_the_electrical_view_reproduces_the_example(server, browser, tmp_path):
    """Criterio de pronto do item 4: do robo_4_rodas sem fios, ligar tudo pela vista
    eletrica gera o mesmo documento do exemplo."""
    example = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    assert len(example["wires"]) == 12
    page, outside, problems = open_page(browser, server)

    # O exemplo como a propria pagina o exporta: e com ele que o resultado e comparado.
    open_example(page)
    reference = export_yaml(page)
    assert pairs(reference["wires"]) == pairs(example["wires"])

    bare = {**example, "wires": []}
    source = tmp_path / "sem_fios.yaml"
    source.write_text(yaml.safe_dump(bare, sort_keys=False), encoding="utf-8")
    page.get_by_test_id("import-input").set_input_files(str(source))
    page.get_by_test_id("tree-wire-w1").wait_for(state="detached")
    wait_wired(page)

    electrical(page)
    assert wires_on_screen(page) == {}
    # Sem fio nenhum, todo pino obrigatorio esta em erro: 2 da bateria, 4 dos
    # drivers e 8 dos motores.
    assert findings(page, "pino_obrigatorio", "erro").count() == 14
    assert page.get_by_test_id("pin-bateria.POS").get_attribute("data-severity") == "erro"

    for i, wire in enumerate(example["wires"]):
        if i == 0:
            # O primeiro fio so pelo teclado: foco no pino, Enter, foco no outro, Enter.
            for end in (wire["a"], wire["b"]):
                page.get_by_test_id(f"pin-{end}").focus()
                page.keyboard.press("Enter")
        else:
            connect(page, wire["a"], wire["b"])
        page.get_by_test_id(f"wire-{wire['id']}").wait_for(state="attached")
    wait_wired(page)

    drawn = wires_on_screen(page)
    assert sorted(drawn) == sorted(w["id"] for w in example["wires"])
    assert findings(page, severity="erro").count() == 0
    wait_checked(page)
    assert page.get_by_test_id("error-panel").count() == 0

    result = export_yaml(page)
    assert len(result["wires"]) == 12
    assert pairs(result["wires"]) == pairs(example["wires"])
    assert {w["id"] for w in result["wires"]} == {w["id"] for w in example["wires"]}
    rest = lambda doc: {k: v for k, v in doc.items() if k != "wires"}  # noqa: E731
    assert rest(result) == rest(reference)
    assert rest(result) == rest(example)
    assert outside == [], f"pedidos para fora do servidor local: {outside}"
    assert problems == [], problems
    page.context.close()


def test_each_wiring_error_shows_on_screen(server, browser):
    page, outside, problems = open_page(browser, server)
    open_example(page)
    electrical(page)
    # O exemplo nao tem erro; tem um aviso por motor (bateria cheia acima dos 12 V
    # nominais), e aviso nao se confunde com erro.
    summary = page.get_by_test_id("findings-summary")
    assert summary.get_attribute("data-errors") == "0"
    assert summary.get_attribute("data-warnings") == "4"
    assert findings(page, severity="aviso").count() == 4
    assert "Aviso" in findings(page, severity="aviso").first.inner_text()
    assert page.get_by_test_id("pin-bateria.POS").get_attribute("data-severity") == "aviso"
    assert page.get_by_test_id("view-tab-errors").count() == 0

    def undo(wire_id):
        page.get_by_test_id("undo").click()
        page.get_by_test_id(f"wire-{wire_id}").wait_for(state="detached")
        wait_wired(page)
        assert findings(page, severity="erro").count() == 0

    # Polaridade invertida: positivo da bateria no terra do driver.
    connect(page, "bateria.POS", "driver_dianteiro.GND")
    wait_wired(page)
    found = findings(page, "polaridade", "erro")
    assert found.count() == 1
    assert "polaridade invertida" in found.inner_text() and "Erro" in found.inner_text()
    assert page.get_by_test_id("wire-w13").get_attribute("data-severity") == "erro"
    assert page.get_by_test_id("pin-driver_dianteiro.GND").get_attribute("data-severity") == "erro"
    assert page.get_by_test_id("pin-bateria.POS").get_attribute("data-severity") == "erro"
    assert "erro" in page.get_by_test_id("view-tab-errors").inner_text()
    undo("w13")

    # Saida em saida: as saidas de dois drivers na mesma rede.
    connect(page, "driver_dianteiro.M1A", "driver_traseiro.M1A")
    wait_wired(page)
    found = findings(page, "saida_em_saida", "erro")
    assert found.count() == 1
    assert "saída ligada em saída" in found.inner_text()
    assert page.get_by_test_id("wire-w13").get_attribute("data-severity") == "erro"
    assert page.get_by_test_id("pin-driver_traseiro.M1A").get_attribute("data-severity") == "erro"
    undo("w13")

    # Tensao incompativel: a bateria (ate 12,6 V) numa entrada de 5 V.
    connect(page, "bateria.POS", "driver_dianteiro.M1PWM")
    wait_wired(page)
    found = findings(page, "tensao", "erro")
    assert found.count() == 1
    assert "tensão incompatível" in found.inner_text() and "5 V" in found.inner_text()
    assert (
        page.get_by_test_id("pin-driver_dianteiro.M1PWM").get_attribute("data-severity") == "erro"
    )
    undo("w13")

    # Pino obrigatorio sem ligacao: tira o fio de alimentacao de um driver (pelo
    # teclado: foco no fio, Enter seleciona, Delete remove).
    page.get_by_test_id("wire-w1").focus()
    page.keyboard.press("Enter")
    assert "w1" in page.get_by_test_id("electrical-hint").inner_text()
    page.keyboard.press("Delete")
    page.get_by_test_id("wire-w1").wait_for(state="detached")
    wait_wired(page)
    found = findings(page, "pino_obrigatorio", "erro")
    assert found.count() == 1
    assert "pino obrigatório sem ligação: 'driver_dianteiro.VIN'" in found.inner_text()
    assert page.get_by_test_id("pin-driver_dianteiro.VIN").get_attribute("data-severity") == "erro"
    # Clicar no achado leva o foco ao pino.
    found.click()
    assert page.evaluate("document.activeElement.dataset.testid") == "pin-driver_dianteiro.VIN"
    page.get_by_test_id("undo").click()
    page.get_by_test_id("wire-w1").wait_for(state="attached")
    wait_wired(page)
    assert findings(page, severity="erro").count() == 0

    # Clicar no fio com o ponteiro (no meio do tracado) seleciona; o botao remove.
    middle = (
        page.get_by_test_id("wire-w12")
        .locator("path.wire")
        .evaluate(
            """(path) => {
            path.scrollIntoView({ block: 'center', inline: 'center' });
            const p = path.getPointAtLength(path.getTotalLength() / 2);
            const m = path.getScreenCTM();
            return [m.a * p.x + m.c * p.y + m.e, m.b * p.x + m.d * p.y + m.f];
        }"""
        )
    )
    page.mouse.click(*middle)
    assert page.get_by_test_id("wire-w12").get_attribute("aria-pressed") == "true"
    assert page.get_by_test_id("inspector").locator("h2").inner_text() == "Fio w12"
    page.get_by_test_id("wire-remove").click()
    page.get_by_test_id("wire-w12").wait_for(state="detached")
    assert outside == [] and problems == [], (outside, problems)
    page.context.close()


def test_undo_after_creating_a_wire_removes_exactly_that_wire(server, browser):
    page, outside, problems = open_page(browser, server)
    open_example(page)
    electrical(page)
    before = wires_on_screen(page)
    assert len(before) == 12

    connect(page, "motor_de.ENC_A", "driver_dianteiro.M1PWM")
    page.get_by_test_id("wire-w13").wait_for(state="attached")
    after = wires_on_screen(page)
    assert after == {**before, "w13": ["motor_de.ENC_A", "driver_dianteiro.M1PWM"]}
    # A arvore mostra o mesmo fio: e o mesmo estado.
    assert page.get_by_test_id("tree-wire-w13").count() == 1

    page.get_by_test_id("undo").click()
    page.get_by_test_id("wire-w13").wait_for(state="detached")
    assert wires_on_screen(page) == before
    page.get_by_test_id("redo").click()
    page.get_by_test_id("wire-w13").wait_for(state="attached")
    assert wires_on_screen(page) == after

    # Tirar um fio do meio e desfazer devolve o mesmo fio, com o mesmo id, no lugar.
    order = (
        "[...document.querySelectorAll('[data-testid^=tree-wire-]')].map((e) => e.dataset.testid)"
    )
    listed = page.evaluate(order)
    page.get_by_test_id("wire-w5").dispatch_event("click")
    page.get_by_test_id("wire-remove").click()
    page.get_by_test_id("wire-w5").wait_for(state="detached")
    assert sorted(wires_on_screen(page)) == sorted(set(after) - {"w5"})
    page.get_by_test_id("undo").click()
    page.get_by_test_id("wire-w5").wait_for(state="attached")
    assert wires_on_screen(page) == after
    assert page.evaluate(order) == listed

    # Um fio novo depois de desfazer usa o proximo id livre.
    page.get_by_test_id("undo").click()
    page.get_by_test_id("wire-w13").wait_for(state="detached")
    connect(page, "motor_dd.ENC_B", "driver_dianteiro.M2PWM")
    page.get_by_test_id("wire-w13").wait_for(state="attached")
    assert wires_on_screen(page)["w13"] == ["motor_dd.ENC_B", "driver_dianteiro.M2PWM"]

    # Renomear a montagem leva as pontas junto e o fio continua o mesmo (mesmo id).
    page.get_by_test_id("block-head-motor_de").focus()
    page.keyboard.press("Enter")
    name = page.get_by_test_id("field-name")
    assert name.input_value() == "motor_de"
    name.fill("motor_a")
    name.press("Enter")
    page.get_by_test_id("block-motor_a").wait_for()
    renamed = wires_on_screen(page)
    assert renamed["w5"] == ["motor_a.M1", "driver_dianteiro.M1A"]
    assert renamed["w6"] == ["motor_a.M2", "driver_dianteiro.M1B"]
    assert sorted(renamed) == sorted(after)
    page.get_by_test_id("undo").click()
    page.get_by_test_id("block-motor_de").wait_for()
    assert wires_on_screen(page)["w5"] == ["motor_de.M1", "driver_dianteiro.M1A"]
    assert outside == [] and problems == [], (outside, problems)
    page.context.close()


def test_blocks_keep_their_place_outside_the_document(server, browser):
    page, outside, problems = open_page(browser, server)
    open_example(page)

    # Peca sem pinos: bloco com os terminais da categoria e o rotulo de nao checada.
    page.get_by_test_id("palette-search").fill("ficticia")
    page.get_by_test_id(f"part-{FAKE_BATTERY}").click()
    page.get_by_test_id("tree-body-chassi").click()
    page.get_by_test_id("add-part").click()
    page.get_by_test_id("tree-mount-bateria_2").wait_for()
    electrical(page)
    wait_wired(page)
    block = page.get_by_test_id("block-bateria_2")
    assert block.get_attribute("data-checked") == "false"
    assert "sem pinos: não checada" in block.inner_text()
    assert page.get_by_test_id("pin-bateria_2.out").count() == 1
    assert "bateria_2" in page.get_by_test_id("unchecked").inner_text()
    assert page.get_by_test_id("block-bateria").get_attribute("data-checked") == "true"
    # Bloco com pinos: papel e faixa de tensao legiveis.
    vin = page.get_by_test_id("pin-driver_dianteiro.VIN").inner_text()
    assert "alimentação" in vin and "entrada" in vin and "5,5 a 24 V" in vin
    # Um fio pode ligar no terminal de uma peca sem pinos.
    connect(page, "bateria_2.out", "motor_de.ENC_VCC")
    page.get_by_test_id("wire-w13").wait_for(state="attached")
    page.get_by_test_id("undo").click()
    page.get_by_test_id("wire-w13").wait_for(state="detached")

    # Arrastar um bloco muda so a tela: o documento (revisao) nao muda.
    revision = page.get_by_test_id("app").get_attribute("data-revision")
    head = page.get_by_test_id("block-head-bateria")
    start = [float(block_xy) for block_xy in _xy(page, "bateria")]
    box = head.bounding_box()
    page.mouse.move(box["x"] + 60, box["y"] + 20)
    page.mouse.down()
    page.mouse.move(box["x"] + 100, box["y"] + 80, steps=4)
    page.mouse.move(box["x"] + 120, box["y"] + 140, steps=4)
    page.mouse.up()
    moved = _xy(page, "bateria")
    assert moved == pytest.approx([start[0] + 60, start[1] + 120], abs=4)
    # Pelo teclado tambem: seta para a direita anda 16 px.
    head.focus()
    page.keyboard.press("ArrowRight")
    assert _xy(page, "bateria") == pytest.approx([moved[0] + 16, moved[1]], abs=0.5)
    assert page.get_by_test_id("app").get_attribute("data-revision") == revision
    stored = page.evaluate("JSON.parse(localStorage.getItem('bancada.eletrica.robo_4_rodas'))")
    assert stored["bateria"] == pytest.approx([moved[0] + 16, moved[1]], abs=0.5)
    exported = export_yaml(page)
    assert "bancada" not in yaml.safe_dump(exported) and set(exported) <= {
        "schema_version",
        "name",
        "bodies",
        "joints",
        "mounts",
        "wires",
        "controller",
    }

    # A posicao vale para o projeto: recarregar a pagina e abrir de novo a traz de volta.
    page.reload()
    page.get_by_test_id("palette").wait_for()
    open_example(page)
    electrical(page)
    assert _xy(page, "bateria") == pytest.approx([moved[0] + 16, moved[1]], abs=0.5)
    page.get_by_test_id("layout-reset").click()
    assert _xy(page, "bateria") == pytest.approx(start, abs=0.5)
    assert outside == [] and problems == [], (outside, problems)
    page.context.close()


def _xy(page, name):
    block = page.get_by_test_id(f"block-{name}")
    return [float(block.get_attribute("data-x")), float(block.get_attribute("data-y"))]


def test_catalog_filters_by_text_and_category_and_draws_thumbnails(server, browser):
    page, outside, problems = open_page(browser, server)
    listed = page.get_by_test_id("palette-list")
    page.get_by_test_id(f"part-{MOTOR}").wait_for()
    total = int(listed.get_attribute("data-count"))
    assert total == 5 + 27 + 1  # reais (com o material PLA e a camera), ficticias e o cubo do teste
    assert page.locator("[data-testid^='part-']").count() == total

    # Texto: modelo ou fabricante.
    search = page.get_by_test_id("palette-search")
    search.fill("vnh5019")
    assert listed.get_attribute("data-count") == "1"
    assert page.get_by_test_id(f"part-{DRIVER}").is_visible()
    assert page.get_by_test_id(f"part-{MOTOR}").count() == 0
    search.fill("pololu")
    assert listed.get_attribute("data-count") == "2"
    search.fill("nada com esse nome")
    assert listed.get_attribute("data-count") == "0"
    assert "Nenhuma peça encontrada" in listed.inner_text()
    search.fill("")

    # Categoria, sozinha e junto com o texto.
    category = page.get_by_test_id("palette-category")
    category.select_option("battery")
    assert listed.get_attribute("data-count") == "2"
    assert page.get_by_test_id(f"part-{BATTERY}").is_visible()
    assert page.get_by_test_id(f"part-{FAKE_BATTERY}").is_visible()
    assert page.get_by_test_id(f"part-{DRIVER}").count() == 0
    search.fill("lipo")
    assert listed.get_attribute("data-count") == "1"
    search.fill("")
    category.select_option("")
    assert listed.get_attribute("data-count") == str(total)

    # Miniatura: imagem gerada na propria pagina, com o corpo desenhado (pixels
    # opacos numa parte razoavel do quadro, e nao no quadro todo).
    for part_id in (MOTOR, DRIVER, BATTERY, HUB):
        thumb = page.get_by_test_id(f"thumb-{part_id}")
        thumb.scroll_into_view_if_needed()
        assert thumb.get_attribute("data-model") == "corpo"
        image = thumb.locator("img")
        image.wait_for()
        assert image.get_attribute("src").startswith("data:image/png;base64,")
        covered = image.evaluate(
            """(img) => {
                const c = document.createElement('canvas');
                c.width = img.naturalWidth; c.height = img.naturalHeight;
                const ctx = c.getContext('2d');
                ctx.drawImage(img, 0, 0);
                const data = ctx.getImageData(0, 0, c.width, c.height).data;
                let solid = 0;
                for (let i = 3; i < data.length; i += 4) if (data[i] > 200) solid += 1;
                return solid / (c.width * c.height);
            }"""
        )
        assert 0.05 < covered < 0.9, (part_id, covered)
    # Peca sem corpo: marcador simples e o rotulo "sem modelo".
    fake = page.get_by_test_id(f"part-{FAKE_BATTERY}")
    fake.scroll_into_view_if_needed()
    assert fake.get_by_test_id(f"thumb-{FAKE_BATTERY}").get_attribute("data-model") == "nenhum"
    assert fake.locator("img").count() == 0
    assert "sem modelo" in fake.inner_text()
    assert "sem modelo" not in page.get_by_test_id(f"part-{MOTOR}").inner_text()
    assert outside == [] and problems == [], (outside, problems)
    page.context.close()


def test_dropping_the_motor_on_an_incompatible_point_shows_the_reason(server, browser):
    page, outside, problems = open_page(browser, server, query="/?e2e")
    open_example(page)
    before = mount_names(page)
    # A peca montada e desenhada com o corpo, nao com o marcador.
    models = page.evaluate(
        """() => {
            const out = {};
            window.__bancadaView.scene.traverse((o) => {
                if (o.userData.mountGroup) out[o.userData.mountGroup] = o.userData.model;
            });
            return out;
        }"""
    )
    assert models == dict.fromkeys(before, "corpo")

    # Solta o motor em cima do flange de motor_de (90, 60, 45 mm no robo; o chassi
    # assenta 1 mm mais alto). Flange com flange: os dois lados tem furo roscado.
    page.get_by_test_id("palette-search").fill("gearmotor")
    drag_part(page, MOTOR, *on_screen(page, [0.09, 0.06, 0.046]))
    message = page.get_by_test_id("fit-message")
    message.wait_for()
    assert message.get_attribute("data-ok") == "false"
    text = message.inner_text()
    assert "não encaixa em motor_de.flange" in text
    # O motivo e o que o servidor devolveu, para cada ponto do motor solto.
    assert "um ponto do tipo eixo_d não encaixa em um do tipo circulo_de_furos" in text
    assert "um lado precisa ter furo roscado e o outro furo passante" in text
    assert mount_names(page) == before  # nada foi montado
    assert page.get_by_test_id("undo").is_disabled()

    # O mesmo encaixe sem arrastar (teclado): peca escolhida, ponto de destino na
    # lista e o botao. A resposta e a mesma.
    page.get_by_test_id("fit-message").get_by_role("button").click()
    page.get_by_test_id("fit-message").wait_for(state="detached")
    page.get_by_test_id(f"part-{MOTOR}").focus()
    page.keyboard.press("Enter")
    page.get_by_test_id("fit-target").select_option(label="motor_dd.flange (círculo de furos)")
    page.get_by_test_id("fit-part").focus()
    page.keyboard.press("Enter")
    message.wait_for()
    assert "não encaixa em motor_dd.flange" in message.inner_text()
    assert "furo roscado" in message.inner_text()
    assert mount_names(page) == before

    # Selecionar a montagem mostra os pontos de fixacao dela.
    page.get_by_test_id("tree-mount-motor_de").click()
    page.get_by_test_id("fit-point-motor_de.flange").wait_for()
    page.get_by_test_id("fit-point-motor_de.eixo").wait_for()
    assert "círculo de furos" in page.get_by_test_id("fit-point-motor_de.flange").inner_text()
    assert outside == [] and problems == [], (outside, problems)
    page.context.close()


def test_dropping_the_motor_on_a_compatible_point_fits_it(server, browser):
    """Encaixe compativel entre duas pecas da biblioteca: o eixo D do motor real no
    furo D do cubo FICTICIO deste teste."""
    page, outside, problems = open_page(browser, server, query="/?e2e")
    open_example(page)
    page.get_by_test_id("palette-search").fill("cubo")
    page.get_by_test_id(f"part-{HUB}").click()
    page.get_by_test_id("tree-body-chassi").click()
    page.get_by_test_id("add-part").click()
    page.get_by_test_id("tree-mount-peca").wait_for()
    # Gira o cubo para o furo apontar para a frente do robo (+x) e o leva para a
    # frente do chassi: a pose de quem fica parado nao e a identidade.
    for i, value in enumerate(["140 mm", "20 mm", "60 mm"]):
        field = page.get_by_test_id(f"field-pose-xyz-{i}")
        field.fill(value)
        field.press("Enter")
    pitch = page.get_by_test_id("field-pose-rpy-1")
    pitch.fill("90 deg")
    pitch.press("Enter")
    wait_checked(page)
    assert page.get_by_test_id("error-panel").count() == 0
    page.wait_for_timeout(600)

    page.get_by_test_id("palette-search").fill("gearmotor")
    page.get_by_test_id("fit-point-peca.furo").wait_for()
    drag_part(page, MOTOR, *fit_point_on_screen(page, "peca", "furo"))
    message = page.get_by_test_id("fit-message")
    message.wait_for()
    assert message.get_attribute("data-ok") == "true", message.inner_text()
    assert "motor.eixo encaixado em peca.furo" in message.inner_text()
    page.get_by_test_id("tree-mount-motor").wait_for()
    assert page.get_by_test_id("inspector").locator("h2").inner_text() == "Montagem motor"
    # Um furo D so tem uma orientacao: nao ha controle de posicoes.
    assert page.get_by_test_id("fit-positions").count() == 0

    # A pose gravada poe o ponto `eixo` do motor (0; -7; 6,5 mm na peca) em cima do
    # furo do cubo, com o eixo do motor apontando contra o do furo (+x do robo).
    xyz = field_values(page, "field-pose-xyz", "mm")
    rot = rotation(field_values(page, "field-pose-rpy", "deg"))
    tip = [a + b for a, b in zip(xyz, apply(rot, [0, -7, 6.5]), strict=True)]
    assert tip == pytest.approx([140, 20, 60], abs=0.01)
    assert [row[2] for row in rot] == pytest.approx([-1, 0, 0], abs=1e-4)
    # O chanfro do eixo (+y da peca) fica do lado do chanfro do furo (+x do cubo,
    # que depois do giro de 90 graus aponta para -z do robo).
    assert [row[1] for row in rot] == pytest.approx([0, 0, -1], abs=1e-4)

    # Um passo de desfazer tira a montagem.
    page.get_by_test_id("undo").click()
    page.get_by_test_id("tree-mount-motor").wait_for(state="detached")
    assert outside == [] and problems == [], (outside, problems)
    page.context.close()


def test_fit_on_a_body_point_and_turn_between_the_hole_positions(server, browser):
    """Ponto de fixacao de CORPO. Nenhuma tela produz esses pontos ainda (sao da
    oficina de CAD); o teste entrega um ponto SINTETICO pelo gancho ?e2e, que usa a
    mesma acao do estado que a oficina vai usar."""
    page, outside, problems = open_page(browser, server, query="/?e2e")
    open_example(page)
    source = {"note": "ponto sintetico do teste de encaixe"}
    page.evaluate(
        "points => window.__bancadaSetBodyPoints(points)",
        {
            "chassi": [
                {
                    # Face da frente do chassi (x = +125 mm no corpo), normal +x.
                    "info": {
                        "name": "furos_motor",
                        "type": "circulo_de_furos",
                        "at": {
                            "pos": [0.125, 0, 0],
                            "x": [0, 0, 1],
                            "y": [0, -1, 0],
                            "z": [1, 0, 0],
                        },
                        "diameter": None,
                        "flat": None,
                        "length": None,
                        "count": 6,
                        "circle_diameter": 0.031,
                        "hole": "passante",
                        "thread": "M3",
                        "hole_diameter": 0.0034,
                    },
                    "point": {
                        "name": "furos_motor",
                        "type": "circulo_de_furos",
                        "at": {
                            "xyz": [125, 0, 0],
                            "unit": "mm",
                            "axis": [1, 0, 0],
                            "ref": [0, 0, 1],
                            "source": source,
                            "confidence": "estimado",
                        },
                        "count": 6,
                        "circle_diameter": {
                            "value": 31,
                            "unit": "mm",
                            "source": source,
                            "confidence": "estimado",
                        },
                        "hole": "passante",
                        "thread": "M3",
                    },
                }
            ]
        },
    )
    # O ponto aparece com o corpo selecionado.
    page.get_by_test_id("tree-body-chassi").click()
    page.get_by_test_id("fit-point-chassi.furos_motor").wait_for()

    page.get_by_test_id("palette-search").fill("gearmotor")
    drag_part(page, MOTOR, *on_screen(page, [0.125, 0.0, 0.051]))
    message = page.get_by_test_id("fit-message")
    message.wait_for()
    assert message.get_attribute("data-ok") == "true", message.inner_text()
    # O eixo D nao serve num circulo de furos; o flange serve. A interface so
    # propoe: quem decide e o servidor.
    assert "motor.flange encaixado em chassi.furos_motor" in message.inner_text()
    page.get_by_test_id("tree-mount-motor").wait_for()

    # O ponto esta no referencial do corpo e a pose da montagem, no do robo: o
    # chassi esta em z = 50 mm, entao o flange vai para (125, 0, 50).
    assert field_values(page, "field-pose-xyz", "mm") == pytest.approx([125, 0, 50], abs=0.01)
    first = field_values(page, "field-pose-rpy", "deg")
    rot = rotation(first)
    assert [row[2] for row in rot] == pytest.approx([-1, 0, 0], abs=1e-4)  # Z contra a normal
    assert [row[0] for row in rot] == pytest.approx([0, 0, 1], abs=1e-4)  # primeiro furo alinhado

    # Circulo de seis furos: seis posicoes, de 60 em 60 graus em torno do eixo.
    control = page.get_by_test_id("fit-positions")
    assert control.get_attribute("data-positions") == "6"
    assert "posição 1 de 6" in control.inner_text()
    seen = [rot]
    for step in range(1, 6):
        page.get_by_test_id("fit-next").click()
        page.locator(f"[data-testid=fit-positions][data-position='{step}']").wait_for()
        turned = rotation(field_values(page, "field-pose-rpy", "deg"))
        assert [row[2] for row in turned] == pytest.approx([-1, 0, 0], abs=1e-4)
        cos = sum(turned[i][0] * seen[-1][i][0] for i in range(3))
        assert cos == pytest.approx(0.5, abs=1e-4)  # 60 graus do anterior
        assert field_values(page, "field-pose-xyz", "mm") == pytest.approx([125, 0, 50], abs=0.01)
        seen.append(turned)
    page.get_by_test_id("fit-next").click()
    page.locator("[data-testid=fit-positions][data-position='0']").wait_for()
    assert field_values(page, "field-pose-rpy", "deg") == pytest.approx(first, abs=1e-3)
    page.get_by_test_id("fit-prev").click()
    page.locator("[data-testid=fit-positions][data-position='5']").wait_for()
    assert outside == [] and problems == [], (outside, problems)
    page.context.close()


def test_the_view_tabs_switch_and_simulating_returns_to_the_3d_view(server, browser):
    page, _, problems = open_page(browser, server)
    open_example(page)
    tabs = page.get_by_role("tablist", name="Vistas do projeto").get_by_role("tab")
    assert tabs.count() == 4  # 3D, Eletrica, Oficina e Multidao
    assert tabs.nth(0).inner_text() == "Vista 3D" and tabs.nth(1).inner_text() == "Elétrica"
    workshop = page.get_by_test_id("view-tab-oficina")
    # A oficina tem a sua propria bateria de testes (tests/test_e2e_oficina.py).
    assert workshop.inner_text() == "Oficina"
    assert workshop.is_enabled()
    assert page.get_by_test_id("view-tab-3d").get_attribute("aria-selected") == "true"
    electrical(page)
    assert page.get_by_test_id("view-tab-eletrica").get_attribute("aria-selected") == "true"
    assert not page.get_by_test_id("viewport").is_visible()
    page.get_by_test_id("view-tab-3d").click()
    assert page.get_by_test_id("viewport").is_visible()
    # Simular a partir da aba eletrica leva para a vista 3D, onde a simulacao aparece.
    electrical(page)
    page.get_by_test_id("sim-duration").fill("1")
    page.get_by_test_id("sim-run").click()
    page.locator("[data-testid=sim-status][data-status=ended]").wait_for(timeout=120_000)
    assert page.get_by_test_id("view-tab-3d").get_attribute("aria-selected") == "true"
    assert page.get_by_test_id("viewport").is_visible()
    assert page.get_by_test_id("chart-bus_voltage").is_visible()
    assert problems == []
    page.context.close()


def set_ramp(page, angle):
    field = page.get_by_test_id("scenario-angle")
    field.fill(angle)
    field.press("Enter")
    wait_checked(page)


def simulate(page, seconds):
    page.get_by_test_id("sim-duration").fill(str(seconds))
    page.get_by_test_id("sim-run").click()
    page.locator("[data-testid=sim-status][data-status=ended]").wait_for(timeout=120_000)
    page.get_by_test_id("tab-charts").click()


def test_scene_shows_the_ramp_angle_the_trail_and_the_distance(server, browser):
    """As cotas da cena: o angulo e o do plano desenhado, e a distancia no fim da
    reproducao e a do resumo do servidor (deslocamento na direcao morro acima)."""
    page, outside, problems = open_page(browser, server, query="/?e2e")
    open_example(page)
    # Piso plano: nao ha angulo para cotar.
    assert page.get_by_test_id("cota-angle").count() == 0
    set_ramp(page, "12 deg")
    angle = page.get_by_test_id("cota-angle")
    angle.wait_for()
    assert float(angle.get_attribute("data-degrees")) == pytest.approx(12.0, abs=1e-3)
    assert angle.inner_text() == "12,0°"
    # Sem reproducao nao ha distancia.
    assert page.get_by_test_id("cota-distance").count() == 0

    simulate(page, 2)
    scrubber = page.get_by_test_id("timeline-scrubber")
    scrubber.fill(scrubber.get_attribute("max"))
    distance = page.get_by_test_id("cota-distance")
    distance.wait_for()
    page.wait_for_function(
        "() => Number(document.querySelector('[data-testid=cota-distance]').dataset.meters) > 0.05"
    )
    meters = float(distance.get_attribute("data-meters"))
    # O resumo escreve a distancia com tres algarismos: "1,23 m".
    summary = page.get_by_test_id("sim-summary").locator("dd").first.inner_text()
    assert summary.endswith(" m")
    # A cota le o ultimo quadro desenhado (60 por segundo) e o resumo le o ultimo
    # passo da fisica: a cerca de 1 m/s, ate 1/60 s de diferenca sao 17 mm.
    assert meters == pytest.approx(float(summary[:-2].replace(",", ".")), abs=0.025)
    assert distance.inner_text() == f"{round(meters * 1000)} mm"

    # O angulo cotado acompanha o robo: continua dentro da vista 1 m adiante.
    view = page.get_by_test_id("viewport").bounding_box()
    tag = page.get_by_test_id("cota-angle").bounding_box()
    assert view["x"] <= tag["x"] and tag["x"] + tag["width"] <= view["x"] + view["width"]
    assert view["y"] <= tag["y"] and tag["y"] + tag["height"] <= view["y"] + view["height"]

    # Cursor no meio: o ponto de cada grafico leva o valor do mesmo quadro da leitura.
    scrubber.fill("1")
    page.wait_for_timeout(200)
    chart = page.get_by_test_id("chart-bus_voltage")
    assert chart.get_by_test_id("chart-cursor-dot").count() == 1
    assert chart.get_by_test_id("chart-cursor-value").text_content().strip() == (
        page.get_by_test_id("chart-value-bus_voltage").inner_text()
    )
    assert (
        page.get_by_test_id("chart-motor_current").get_by_test_id("chart-cursor-dot").count() == 4
    )
    halfway = float(page.get_by_test_id("cota-distance").get_attribute("data-meters"))
    assert 0 < halfway < meters
    assert outside == [] and problems == [], (outside, problems)
    page.context.close()


def test_verdict_card_above_the_charts_shows_the_deciding_test(server, browser):
    page, outside, problems = open_page(browser, server, query="/?e2e")
    open_example(page)
    page.get_by_test_id("tab-charts").click()
    assert page.get_by_test_id("verdict-card").count() == 0
    page.get_by_test_id("verdict-run").click()
    page.get_by_test_id("verdict-table").wait_for(timeout=180_000)
    rows = page.get_by_test_id("verdict-row")
    statuses = rows.evaluate_all(
        "rows => rows.map((r) => r.querySelector('.status').dataset.status)"
    )
    order = ["nao_passa", "passa_com_margem_baixa", "passa"]
    worst = min((s for s in statuses if s in order), key=order.index)

    page.get_by_test_id("tab-charts").click()
    card = page.get_by_test_id("verdict-card")
    card.wait_for()
    # O cartao leva o pior status entre os testes com veredito, e a margem e a da
    # linha desse teste na tabela.
    assert card.get_attribute("data-status") == worst
    decided = sum(s in order for s in statuses)
    passing = sum(s in ("passa", "passa_com_margem_baixa") for s in statuses)
    assert (
        page.get_by_test_id("verdict-card-count").inner_text() == f"{passing} de {decided} passam"
    )
    # Testes sem veredito aparecem ao lado do status, nao escondidos.
    unassessed = statuses.count("nao_avaliado")
    if unassessed:
        shown = page.get_by_test_id("verdict-card-open").inner_text()
        assert f"{unassessed} sem veredito" in shown
    margin = page.get_by_test_id("verdict-card-margin").inner_text()
    test_id = card.get_attribute("data-test")
    page.get_by_test_id("verdict-card-all").click()
    row = page.locator(f'[data-testid=verdict-row][data-test="{test_id}"]')
    assert row.locator(".status").get_attribute("data-status") == worst
    assert row.locator("td").nth(2).inner_text() == margin

    # Mudar o projeto depois do calculo: o cartao avisa.
    page.get_by_test_id("tab-charts").click()
    set_ramp(page, "3 deg")
    assert "refaça os vereditos" in page.get_by_test_id("verdict-card").inner_text()
    assert outside == [] and problems == [], (outside, problems)
    page.context.close()


def test_local_part_model_replaces_the_envelope(server, browser, tmp_path):
    """Com o STEP da peca na pasta local de modelos, a vista desenha o modelo (GLB
    que o servidor converte) no lugar do corpo de reserva. STEP sintetico: o do
    fabricante nao esta no repo."""
    pytest.importorskip("build123d", exc_type=ImportError)
    from bancada.cad import part_model
    from bancada.parts import load_library
    from tests.test_cad_part_model import synthetic_motor_step

    models = """() => {
        const out = {};
        window.__bancadaView.scene.traverse((o) => {
            if (o.userData.mountGroup) out[o.userData.mountGroup] = o.userData.model;
        });
        return out;
    }"""
    pinned = os.environ["BANCADA_MODELS_DIR"]
    os.environ["BANCADA_MODELS_DIR"] = str(tmp_path)
    try:
        motor = load_library(ROOT / "parts").parts[MOTOR]
        source = part_model.local_path(motor)
        source.parent.mkdir(parents=True)
        synthetic_motor_step(source)
        page, outside, problems = open_page(browser, server, query="/?e2e")
        open_example(page)
        page.wait_for_function(f"() => ({models})().motor_de === 'glb'", timeout=60_000)
        drawn = page.evaluate(models)
        assert {drawn[m] for m in ("motor_de", "motor_dd", "motor_te", "motor_td")} == {"glb"}
        # O modelo esta no referencial da peca, z para cima: corpo para -Z (70 mm),
        # ressalto e eixo para +Z (22 mm). Um eixo trocado nao passa aqui.
        low, high = page.evaluate(
            """() => {
                let group = null;
                window.__bancadaView.scene.traverse((o) => {
                    if (o.userData.mountGroup === 'motor_de') group = o;
                });
                group.updateWorldMatrix(true, true);
                const inverse = group.matrixWorld.clone().invert();
                const p = group.position.clone();
                const low = [Infinity, Infinity, Infinity];
                const high = [-Infinity, -Infinity, -Infinity];
                group.traverse((o) => {
                    if (!o.isMesh || o.userData.mount !== 'motor_de') return;
                    const at = o.geometry.attributes.position;
                    for (let i = 0; i < at.count; i++) {
                        p.fromBufferAttribute(at, i).applyMatrix4(o.matrixWorld);
                        p.applyMatrix4(inverse);
                        [p.x, p.y, p.z].forEach((v, k) => {
                            low[k] = Math.min(low[k], v);
                            high[k] = Math.max(high[k], v);
                        });
                    }
                });
                return [low, high];
            }"""
        )
        assert low == pytest.approx([-0.0185, -0.0185, -0.070], abs=1e-4)
        assert high == pytest.approx([0.0185, 0.0185, 0.022], abs=1e-4)
        page.screenshot(path=str(tmp_path / "modelo.png"))
        # Peca sem modelo local continua com o corpo de reserva.
        assert drawn["bateria"] == "corpo" and drawn["driver_dianteiro"] == "corpo"
        # A peca desenhada pelo modelo continua selecionavel pela arvore e com seus pontos.
        page.get_by_test_id("tree-mount-motor_de").click()
        page.get_by_test_id("fit-point-motor_de.eixo").wait_for()
        assert outside == [] and problems == [], (outside, problems)
        page.context.close()
    finally:
        os.environ["BANCADA_MODELS_DIR"] = pinned

    # Sem a pasta, a mesma pagina volta ao corpo de reserva.
    page, _, _ = open_page(browser, server, query="/?e2e")
    open_example(page)
    assert page.evaluate(models)["motor_de"] == "corpo"
    page.context.close()


SHOP = "robo_4_rodas_oficina"
# Malhas de corpos feitos na oficina que a vista esta desenhando: corpo, numero de
# vertices e tamanho no referencial do corpo.
SOLIDS = """() => {
    const out = [];
    // A vista ainda nao montou: nada desenhado.
    if (!window.__bancadaView) return out;
    window.__bancadaView.scene.traverse((o) => {
        if (!o.isMesh || !o.userData.solid) return;
        o.geometry.computeBoundingBox();
        const b = o.geometry.boundingBox;
        out.push({
            body: o.userData.body,
            count: o.geometry.attributes.position.count,
            low: [b.min.x, b.min.y, b.min.z],
            high: [b.max.x, b.max.y, b.max.z],
        });
    });
    return out;
}"""


def open_shop_example(page):
    page.get_by_test_id("open-project").select_option(SHOP)
    page.get_by_test_id("tree-body-chassi").wait_for()
    wait_checked(page)
    wait_wired(page)
    page.wait_for_function(f"() => ({SOLIDS})().length > 0", timeout=60_000)
    page.wait_for_timeout(500)  # a vista 3D termina de desenhar


def test_shop_example_draws_the_chassis_from_the_piece_mesh(server, browser):
    """O exemplo com chassi da oficina abre pela lista, a placa e desenhada com a
    malha da peca (e nao duas vezes), e o documento sai inteiro no YAML."""
    pytest.importorskip("build123d", exc_type=ImportError)
    page, outside, problems = open_page(browser, server, query="/?e2e")
    open_shop_example(page)
    listed = page.get_by_test_id("open-project").locator("option").all_inner_texts()
    assert SHOP in listed and "robo_4_rodas" in listed

    (plate,) = page.evaluate(SOLIDS)
    assert plate["body"] == "chassi"
    # Referencial da peca: origem no centro da face de baixo. 250 x 196 x 4 mm.
    assert plate["low"] == pytest.approx([-0.125, -0.098, 0.0], abs=1e-5)
    assert plate["high"] == pytest.approx([0.125, 0.098, 0.004], abs=1e-5)
    # Uma caixa tem 36 vertices; os furos e os cantos arredondados dao milhares.
    assert plate["count"] > 3000
    # A malha da fisica do mesmo corpo nao e desenhada por cima.
    assert (
        page.evaluate(
            """() => {
                let n = 0;
                window.__bancadaView.scene.traverse((o) => {
                    if (o.isMesh && o.userData.body === 'chassi') n += 1;
                });
                return n;
            }"""
        )
        == 1
    )
    assert page.get_by_test_id("error-panel").count() == 0

    # O inspetor reconhece a forma e nao a troca sozinho.
    page.get_by_test_id("tree-body-chassi").click()
    assert page.get_by_test_id("field-shape").input_value() == "solido"
    assert "placa_chassi" in page.get_by_test_id("solid-piece").inner_text()

    # Editar e desfazer nao perdem as pecas embutidas: o YAML sai igual ao arquivo.
    mass = page.get_by_test_id("field-mass")
    mass.fill("610 g")
    mass.press("Enter")
    wait_checked(page)
    page.get_by_test_id("undo").click()
    wait_checked(page)
    with page.expect_download() as download:
        page.get_by_test_id("export-yaml").click()
    exported = yaml.safe_load(Path(download.value.path()).read_text(encoding="utf-8"))
    source = yaml.safe_load((ROOT / "examples" / SHOP / "robo.yaml").read_text(encoding="utf-8"))
    assert exported == source

    # E simula: a placa anda com o corpo.
    set_ramp(page, "12 deg")
    simulate(page, 2)
    page.get_by_test_id("cota-distance").wait_for(state="attached")
    assert len(page.evaluate(SOLIDS)) == 1
    assert problems == [] and outside == [], (problems, outside)
    page.context.close()


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_screenshots_shop_example(server, browser, scheme):
    """Captura do exemplo com chassi da oficina (web/screenshots/cena-oficina-*)."""
    pytest.importorskip("build123d", exc_type=ImportError)
    SHOTS.mkdir(exist_ok=True)
    context = browser.new_context(viewport={"width": 1440, "height": 900}, color_scheme=scheme)
    page = context.new_page()
    problems = []
    page.on("pageerror", lambda exc: problems.append(str(exc)))
    page.goto(server + "/?e2e")
    page.get_by_test_id("palette").wait_for()
    open_shop_example(page)
    set_ramp(page, "12 deg")
    simulate(page, 3)
    page.get_by_test_id("timeline-scrubber").fill("1.8")
    page.mouse.move(5, 5)
    page.wait_for_timeout(800)
    target = SHOTS / f"cena-oficina-{scheme}-1440.png"
    page.screenshot(path=str(target))
    assert target.stat().st_size > 20_000
    assert problems == []
    context.close()


@pytest.mark.parametrize(
    ("scheme", "width"), [("light", 1440), ("dark", 1440), ("light", 1024), ("dark", 1024)]
)
def test_screenshots_6b(server, browser, scheme, width):
    """Capturas para conferir o desenho das telas novas (web/screenshots)."""
    SHOTS.mkdir(exist_ok=True)
    tag = f"{scheme}-{width}"
    context = browser.new_context(viewport={"width": width, "height": 900}, color_scheme=scheme)
    page = context.new_page()
    problems = []
    outside = []
    page.on("pageerror", lambda exc: problems.append(str(exc)))
    # Nada vem de fora: fontes, texturas, ambiente e modelos saem do proprio servidor.
    page.on(
        "request",
        lambda r: None if r.url.startswith((server, "data:", "blob:")) else outside.append(r.url),
    )
    page.goto(server)
    page.get_by_test_id("palette").wait_for()
    open_example(page)

    # A cena como ela abre, e depois numa rampa, com vereditos e a simulacao no meio.
    page.wait_for_timeout(800)
    page.screenshot(path=str(SHOTS / f"cena-3d-repouso-{tag}.png"))
    set_ramp(page, "12 deg")
    page.get_by_test_id("verdict-run").click()
    page.get_by_test_id("verdict-table").wait_for(timeout=180_000)
    simulate(page, 3)
    page.get_by_test_id("timeline-scrubber").fill("1.8")
    page.mouse.move(5, 5)
    page.wait_for_timeout(800)
    page.screenshot(path=str(SHOTS / f"cena-3d-{tag}.png"))
    page.get_by_test_id("view-toggle").click()
    set_ramp(page, "0 deg")

    page.get_by_test_id("tree-mount-driver_dianteiro").click()
    page.wait_for_timeout(800)
    page.screenshot(path=str(SHOTS / f"catalogo-3d-{tag}.png"))

    electrical(page)
    connect(page, "bateria.POS", "driver_dianteiro.GND")
    wait_wired(page)
    page.get_by_test_id("wire-w13").wait_for(state="attached")
    page.mouse.move(5, 5)
    page.wait_for_timeout(300)
    page.screenshot(path=str(SHOTS / f"eletrica-{tag}.png"))
    for name in ("cena-3d-repouso", "cena-3d", "catalogo-3d", "eletrica"):
        assert (SHOTS / f"{name}-{tag}.png").stat().st_size > 20_000
    assert problems == [] and outside == [], (problems, outside)
    context.close()
