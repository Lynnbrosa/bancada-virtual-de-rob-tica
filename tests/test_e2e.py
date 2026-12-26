"""Fase 5: a interface web num navegador de verdade (Playwright).

So roda com BANCADA_E2E=1 e com web/dist compilado (cd web && npm run build);
sem isso os testes aparecem como pulados e o `uv run pytest` normal nao precisa
de navegador. O servidor sobe aqui mesmo, numa porta livre, com as pecas reais
de parts/ e o exemplo de examples/.
"""

from __future__ import annotations

import os
import socket
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import pytest

ROOT = Path(__file__).parent.parent
DIST = Path(os.environ.get("BANCADA_WEB_DIST", ROOT / "web" / "dist"))
SHOTS = ROOT / "web" / "screenshots"
MOTOR = "pololu.37d-12v-50-1-encoder"
DRIVER = "pololu.dual-vnh5019-shield"
BATTERY = "generico.lipo-3s-2200mah-30c"
# Tempo do cursor mostrado pela vista 3D, lido no navegador.
CURSOR_TIME = "Number(document.querySelector('[data-testid=pose-readout]').dataset.cursorTime)"

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(
        os.environ.get("BANCADA_E2E") != "1" or not (DIST / "index.html").is_file(),
        reason="interface web: defina BANCADA_E2E=1 e compile web/dist (npm run build)",
    ),
]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    # Sem modelos 3D locais: a vista desenha o corpo de reserva em qualquer maquina,
    # mesmo naquela em que o STEP do fabricante foi baixado.
    previous = os.environ.get("BANCADA_MODELS_DIR")
    os.environ["BANCADA_MODELS_DIR"] = str(tmp_path_factory.mktemp("sem-modelos"))
    import uvicorn

    from bancada.server.app import create_app

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    app = create_app(ROOT / "parts", ROOT / "examples", web_dir=DIST)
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
        # Sem placa de video: o WebGL da vista 3D sai por software.
        chromium = p.chromium.launch(
            args=[
                "--use-angle=swiftshader",
                "--enable-unsafe-swiftshader",
                "--ignore-gpu-blocklist",
            ]
        )
        yield chromium
        chromium.close()


def open_page(browser, server, color_scheme="light", query=""):
    context = browser.new_context(
        viewport={"width": 1440, "height": 900}, color_scheme=color_scheme, accept_downloads=True
    )
    page = context.new_page()
    # A interface nao pode falar com ninguem alem do servidor local.
    outside = []
    page.on(
        "request",
        lambda r: (
            outside.append(r.url)
            if urlparse(r.url).scheme in ("http", "https", "ws", "wss")
            and urlparse(r.url).netloc != urlparse(server).netloc
            else None
        ),
    )
    problems = []
    page.on("pageerror", lambda exc: problems.append(str(exc)))
    page.goto(server + query)
    page.get_by_test_id("palette").wait_for()
    return page, outside, problems


def wait_checked(page):
    """Espera a validacao do servidor alcancar a ultima edicao."""
    page.wait_for_function(
        """() => {
            const app = document.querySelector('[data-testid=app]');
            return app && app.dataset.revision === app.dataset.checked;
        }"""
    )


def wire(page, a, b):
    """Liga dois pinos pela vista eletrica e volta para a vista 3D."""
    page.get_by_test_id("view-tab-eletrica").click()
    page.get_by_test_id(f"pin-{a}").click()
    page.get_by_test_id(f"pin-{b}").click()
    page.get_by_test_id("view-tab-3d").click()


def number(page, test_id, attribute="data-value"):
    return float(page.get_by_test_id(test_id).get_attribute(attribute))


def create_wheeled(page, name):
    page.get_by_test_id("new-wheeled").click()
    page.get_by_test_id("spec-name").fill(name)
    for field, value in {
        "chassis_length": "250 mm",
        "chassis_width": "160 mm",
        "chassis_height": "40 mm",
        "chassis_mass": "600 g",
        "wheel_radius": "45 mm",
        "wheel_width": "10 mm",
        "wheel_mass": "30 g",
        "wheelbase": "180 mm",
        "track": "220 mm",
    }.items():
        page.get_by_test_id(f"spec-{field}").fill(value)
    page.get_by_test_id("spec-motor").select_option(MOTOR)
    page.get_by_test_id("spec-driver").select_option(DRIVER)
    page.get_by_test_id("spec-battery").select_option(BATTERY)
    page.get_by_test_id("spec-create").click()
    page.get_by_test_id("wheeled-dialog").wait_for(state="detached")
    wait_checked(page)


def simulate(page, seconds):
    page.get_by_test_id("sim-duration").fill(str(seconds))
    page.get_by_test_id("sim-run").click()
    page.wait_for_function(
        "() => document.querySelector('[data-testid=sim-status]').dataset.status === 'ended'",
        timeout=120_000,
    )


def scrub(page, t):
    """Leva o cursor para o tempo t; devolve (x do cursor no grafico, tempo, x do chassi)."""
    page.get_by_test_id("timeline-scrubber").fill(str(t))
    page.wait_for_function(
        f"t => Math.abs({CURSOR_TIME} - t) < 0.02",
        arg=t,
    )
    cursor_x = float(page.get_by_test_id("chart-cursor").first.get_attribute("data-x"))
    return (
        cursor_x,
        number(page, "pose-readout", "data-cursor-time"),
        number(page, "pose-readout", "data-chassis-x"),
    )


def test_create_edit_simulate_and_report(server, browser):
    page, outside, problems = open_page(browser, server)
    create_wheeled(page, "robo_teste")
    assert page.get_by_test_id("robot-name").inner_text() == "robo_teste"
    assert page.get_by_test_id("error-panel").count() == 0
    assert page.get_by_test_id("viewport").locator("canvas").count() == 1
    mass, cost = number(page, "total-mass"), number(page, "total-cost")
    # Estrutura (600 g + 4 x 30 g) mais bateria, dois drivers e quatro motores.
    assert mass == pytest.approx(0.72 + 0.166 + 2 * 0.018 + 4 * 0.205, abs=1e-4)
    assert cost == pytest.approx(2 * 39.95 + 4 * 60.95, abs=0.01)
    assert number(page, "unpriced") == 1  # a bateria nao tem oferta

    # Mais uma peca pelo caminho sem arrastar: escolhe na biblioteca, seleciona o corpo.
    page.get_by_test_id(f"part-{DRIVER}").click()
    page.get_by_test_id("tree-body-chassi").click()
    page.get_by_test_id("add-part").click()
    page.get_by_test_id("tree-mount-driver_3").wait_for()
    # Driver sem alimentacao nao compila: o painel diz qual pino falta (Fase 6B).
    panel = page.get_by_test_id("error-panel")
    panel.wait_for()
    assert "pino obrigatório sem ligação: 'driver_3.VIN'" in panel.inner_text()
    wire(page, "driver_3.VIN", "bateria.POS")
    wire(page, "driver_3.GND", "bateria.NEG")
    panel.wait_for(state="detached")
    wait_checked(page)
    assert number(page, "total-mass") == pytest.approx(mass + 0.018, abs=1e-4)
    assert number(page, "total-cost") == pytest.approx(cost + 39.95, abs=0.01)

    # Remove a peca: massa e custo voltam. Desfazer e refazer passam pelo mesmo registro.
    page.get_by_test_id("tree-mount-driver_3").hover()
    page.get_by_test_id("remove-mount-driver_3").click()
    page.get_by_test_id("tree-mount-driver_3").wait_for(state="detached")
    wait_checked(page)
    assert number(page, "total-mass") == pytest.approx(mass, abs=1e-4)
    assert number(page, "total-cost") == pytest.approx(cost, abs=0.01)
    page.get_by_test_id("undo").click()
    page.get_by_test_id("tree-mount-driver_3").wait_for()
    page.get_by_test_id("redo").click()
    page.get_by_test_id("tree-mount-driver_3").wait_for(state="detached")
    wait_checked(page)
    assert number(page, "total-mass") == pytest.approx(mass, abs=1e-4)

    # Simulacao de 2 s, ao vivo, ate o fim.
    simulate(page, 2)
    frames = int(page.get_by_test_id("sim-status").get_attribute("data-frames"))
    assert 100 <= frames <= 130  # cerca de 60 quadros por segundo simulado
    assert page.get_by_test_id("sim-summary").is_visible()
    assert "térmicos" in page.get_by_test_id("sim-notes").inner_text()
    for chart in (
        "bus_voltage",
        "battery_current",
        "motor_current",
        "motor_speed",
        "uphill_velocity",
    ):
        figure = page.get_by_test_id(f"chart-{chart}")
        assert figure.get_attribute("data-has-data") == "true"
        path = figure.get_by_test_id("chart-series").first.get_attribute("d")
        assert path.count("L") >= 50, chart
    assert page.get_by_test_id("chart-motor_current").get_by_test_id("chart-series").count() == 4
    # Motor sem dados termicos: o grafico diz isso em vez de ficar vazio.
    thermal = page.get_by_test_id("chart-winding_temperature")
    assert thermal.get_attribute("data-has-data") == "false"
    assert "sem dados térmicos do motor" in thermal.inner_text()

    # O cursor da linha do tempo move a linha nos graficos e a pose mostrada.
    x_early, t_early, chassis_early = scrub(page, 0.2)
    x_late, t_late, chassis_late = scrub(page, 1.8)
    assert t_early == pytest.approx(0.2, abs=0.02) and t_late == pytest.approx(1.8, abs=0.02)
    assert x_late > x_early + 50  # pixels
    assert chassis_late > chassis_early + 0.1  # metros: o robo andou para a frente
    assert page.get_by_test_id("pose-readout").get_attribute("data-view") == "sim"
    # Clicar num grafico tambem move o cursor.
    box = page.get_by_test_id("chart-bus_voltage").locator("svg").bounding_box()
    page.mouse.click(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5)
    page.wait_for_function(f"() => {CURSOR_TIME} > 0.6 && {CURSOR_TIME} < 1.4")

    # Reproduzir e pausar: o cursor anda sozinho e para.
    scrub(page, 0.2)
    page.get_by_test_id("timeline-play").click()
    page.wait_for_function(f"() => {CURSOR_TIME} > 0.6")
    page.get_by_test_id("timeline-play").click()
    paused = number(page, "pose-readout", "data-cursor-time")
    page.wait_for_timeout(300)
    assert number(page, "pose-readout", "data-cursor-time") == paused < 2.0

    # Parar no meio: a simulacao longa e interrompida e os quadros ficam.
    page.get_by_test_id("sim-duration").fill("60")
    page.get_by_test_id("sim-run").click()
    page.wait_for_function(
        "() => Number(document.querySelector('[data-testid=sim-status]').dataset.frames) > 30",
        timeout=60_000,
    )
    page.get_by_test_id("sim-stop").click()
    page.locator("[data-testid=sim-status][data-status=stopped]").wait_for()
    assert 30 < int(page.get_by_test_id("sim-status").get_attribute("data-frames")) < 3600

    # Piso plano em vez de rampa: o projeto continua valido e a cena e desenhada.
    page.get_by_role("combobox", name="Piso").select_option("plane")
    wait_checked(page)
    assert page.get_by_test_id("error-panel").count() == 0
    assert page.get_by_test_id("scenario-angle").count() == 0
    # A simulacao guardada e de antes dessa mudanca, e a tela diz isso.
    assert page.get_by_test_id("sim-stale").is_visible()
    page.get_by_test_id("undo").click()
    wait_checked(page)

    # Vereditos.
    page.get_by_test_id("mission-min_max_incline").fill("20 deg")
    page.get_by_test_id("mission-min_max_incline").press("Enter")
    page.get_by_test_id("verdict-samples").fill("100")
    page.get_by_test_id("verdict-run").click()
    page.get_by_test_id("verdict-table").wait_for(timeout=120_000)
    rows = page.get_by_test_id("verdict-row")
    assert rows.count() >= 10
    incline = page.locator('[data-testid=verdict-row][data-test="locomocao.inclinacao_maxima"]')
    assert incline.locator("[data-status]").get_attribute("data-status") == "passa"
    assert "Passa" in incline.inner_text()  # o status vem com texto, nao so com cor

    # Relatorio HTML baixado.
    with page.expect_download(timeout=120_000) as download:
        page.get_by_test_id("report-export").click()
    target = Path(download.value.path())
    assert download.value.suggested_filename == "relatorio-robo_teste.html"
    html = target.read_text(encoding="utf-8")
    assert html.lstrip().lower().startswith("<!doctype html>")
    assert "robo_teste" in html

    assert outside == [], f"pedidos para fora do servidor local: {outside}"
    assert problems == [], problems
    page.context.close()


def test_invalid_edit_shows_the_error_panel(server, browser):
    page, outside, problems = open_page(browser, server)
    page.get_by_test_id("open-project").select_option("robo_4_rodas")
    page.get_by_test_id("tree-body-chassi").wait_for()
    wait_checked(page)
    assert page.get_by_test_id("error-panel").count() == 0
    assert number(page, "total-mass") == pytest.approx(1.742, abs=1e-3)

    page.get_by_test_id("tree-body-chassi").click()
    mass = page.get_by_test_id("field-mass")
    assert mass.input_value() == "600 g"
    mass.fill("0.6")  # numero sem unidade
    mass.press("Enter")
    panel = page.get_by_test_id("error-panel")
    panel.wait_for()
    assert "robot.bodies.0.mass" in panel.inner_text()
    assert "unidade" in panel.inner_text()
    # A ultima cena valida continua desenhada, esmaecida.
    assert page.get_by_test_id("stale-badge").is_visible()
    assert page.get_by_test_id("viewport").locator("canvas").count() == 1

    # Desfazer conserta.
    page.get_by_test_id("undo").click()
    panel.wait_for(state="detached")
    wait_checked(page)
    assert page.get_by_test_id("field-mass").input_value() == "600 g"

    # A arvore adiciona e remove itens: um corpo novo entra preso por uma junta fixa.
    mass_before = number(page, "total-mass")
    page.get_by_test_id("add-body").click()
    page.get_by_test_id("tree-body-corpo").wait_for()
    page.get_by_test_id("tree-joint-junta_corpo").wait_for()
    wait_checked(page)
    assert page.get_by_test_id("error-panel").count() == 0
    assert number(page, "total-mass") == pytest.approx(mass_before + 0.1, abs=1e-4)
    page.get_by_test_id("remove-body-corpo").click()
    page.get_by_test_id("tree-joint-junta_corpo").wait_for(state="detached")
    wait_checked(page)
    assert number(page, "total-mass") == pytest.approx(mass_before, abs=1e-4)

    # Fio: enderecado pelo id, com duas listas montagem.pino. Religar um pino do
    # motor ao canal de outro motor deixa o terminal do motor em dois canais: erro.
    page.get_by_test_id("tree-wire-w5").click()
    assert page.get_by_test_id("inspector").locator("h2").inner_text() == "Fio w5"
    assert page.get_by_test_id("field-wire-a").input_value() == "motor_de.M1"
    page.get_by_test_id("field-wire-b").select_option("driver_dianteiro.M2A")
    panel.wait_for()
    assert "motor_de.power" in panel.inner_text()
    page.get_by_test_id("field-wire-b").select_option("driver_dianteiro.M1A")
    panel.wait_for(state="detached")
    assert outside == [] and problems == []
    page.context.close()


def open_example(page):
    page.get_by_test_id("open-project").select_option("robo_4_rodas")
    page.get_by_test_id("tree-body-chassi").wait_for()
    wait_checked(page)
    page.wait_for_timeout(500)  # a vista 3D termina de desenhar


def on_screen(page, point):
    """Onde um ponto do mundo (metros) aparece na tela, pelo gancho ?e2e da vista 3D."""
    return page.evaluate(
        """([x, y, z]) => {
            const view = window.__bancadaView;
            const v = view.camera.position.clone().set(x, y, z).project(view.camera);
            const box = view.canvas.getBoundingClientRect();
            return [box.left + (v.x + 1) / 2 * box.width, box.top + (1 - v.y) / 2 * box.height];
        }""",
        point,
    )


def pose_mm(page):
    values = [page.get_by_test_id(f"field-pose-xyz-{i}").input_value() for i in range(3)]
    assert all(v.endswith(" mm") for v in values), values
    return [float(v.removesuffix(" mm")) for v in values]


def test_drag_a_part_onto_a_body_and_move_it_with_the_gizmo(server, browser):
    page, outside, problems = open_page(browser, server, query="/?e2e")
    open_example(page)
    mass = number(page, "total-mass")

    # Arrasta o driver da biblioteca para cima do chassi. O ponto de soltura esta
    # no referencial do robo: tampa do chassi em z = 70 mm (o chassi assenta 1 mm
    # mais alto na cena em repouso).
    x, y = on_screen(page, [-0.02, 0.03, 0.071])
    page.get_by_test_id(f"part-{DRIVER}").hover()
    page.mouse.down()
    page.mouse.move(x - 40, y - 40, steps=5)
    page.mouse.move(x, y, steps=5)
    page.mouse.up()
    page.get_by_test_id("tree-mount-driver").wait_for()
    assert pose_mm(page) == pytest.approx([-20, 30, 70], abs=3)
    # O driver recem solto ainda nao tem fios, e o projeto nao compila sem eles. A
    # vista 3D continua valendo (corpos e juntas nao mudaram): da para mover a peca.
    panel = page.get_by_test_id("error-panel")
    panel.wait_for()
    assert "pino obrigatório sem ligação: 'driver.VIN'" in panel.inner_text()
    assert page.get_by_test_id("stale-badge").count() == 0

    # Gizmo: puxa a montagem selecionada pela seta do eixo x.
    page.wait_for_timeout(500)
    before = pose_mm(page)
    start = on_screen(page, [before[0] / 1000 + 0.035, before[1] / 1000, 0.071])
    end = on_screen(page, [before[0] / 1000 + 0.085, before[1] / 1000, 0.071])
    page.mouse.move(*start)
    page.mouse.down()
    page.mouse.move((start[0] + end[0]) / 2, (start[1] + end[1]) / 2, steps=5)
    page.mouse.move(*end, steps=5)
    page.mouse.up()
    page.wait_for_function(
        "x => document.querySelector('[data-testid=field-pose-xyz-0]').value !== x",
        arg=f"{before[0]:g} mm",
    )
    after = pose_mm(page)
    assert after[0] == pytest.approx(before[0] + 50, abs=8)
    assert after[1:] == pytest.approx(before[1:], abs=0.5)  # so o eixo x mudou
    # Com a alimentacao ligada (vista eletrica) o projeto volta a compilar.
    wire(page, "driver.VIN", "bateria.POS")
    wire(page, "driver.GND", "bateria.NEG")
    panel.wait_for(state="detached")
    wait_checked(page)
    assert number(page, "total-mass") == pytest.approx(mass + 0.018, abs=1e-4)
    page.get_by_test_id("tree-mount-driver").click()
    page.wait_for_timeout(500)

    # Um clique parado na seta do gizmo nao troca nem limpa a selecao.
    grab = on_screen(page, [after[0] / 1000 + 0.035, after[1] / 1000, 0.071])
    page.mouse.click(*grab)
    page.wait_for_timeout(400)
    title = page.get_by_test_id("inspector").locator("h2")
    assert title.inner_text() == "Montagem driver"

    # O mesmo com um corpo girado (a roda tem -90 graus em x): puxada pelo eixo y
    # do mundo, so o y da pose muda. Um erro na conversao de rotacao apareceria em z.
    # (O gizmo vira a seta para o lado da camera: a do eixo y aponta para -y.)
    page.get_by_test_id("tree-body-roda_dd").click()
    page.wait_for_timeout(500)
    wheel = pose_mm(page)
    assert wheel == [90, -110, 45]
    start = on_screen(page, [0.09, -0.11 - 0.03, 0.046])
    end = on_screen(page, [0.09, -0.11 - 0.06, 0.046])
    page.mouse.move(*start)
    page.mouse.down()
    page.mouse.move((start[0] + end[0]) / 2, (start[1] + end[1]) / 2, steps=5)
    page.mouse.move(*end, steps=5)
    page.mouse.up()
    y_field = "document.querySelector('[data-testid=field-pose-xyz-1]').value"
    page.wait_for_function(f"() => {y_field} !== '-110 mm'")
    moved = pose_mm(page)
    assert moved[1] == pytest.approx(-140, abs=6)
    assert [moved[0], moved[2]] == pytest.approx([90, 45], abs=0.5)
    wait_checked(page)
    assert page.get_by_test_id("error-panel").count() == 0
    page.get_by_test_id("undo").click()
    page.wait_for_function(f"() => {y_field} === '-110 mm'")
    wait_checked(page)
    page.wait_for_timeout(500)

    # Selecao por clique na vista 3D: um marcador de peca, depois o corpo.
    heading = "document.querySelector('[data-testid=inspector] h2').textContent"
    page.mouse.click(*on_screen(page, [-0.06, 0.0, 0.076]))  # driver_traseiro, sobre o chassi
    page.wait_for_function(f"() => {heading} === 'Montagem driver_traseiro'")
    page.mouse.click(*on_screen(page, [0.11, -0.06, 0.071]))  # tampa do chassi, longe das pecas
    page.wait_for_function(f"() => {heading} === 'Corpo chassi'")
    # Passar o ponteiro num marcador mostra o nome, o modelo e a categoria da peca.
    page.mouse.move(*on_screen(page, [0.06, 0.0, 0.076]))  # driver_dianteiro
    label = page.locator(".marker-label")
    label.wait_for()
    assert "driver_dianteiro" in label.inner_text() and "Drivers de motor" in label.inner_text()
    page.get_by_test_id("tree-mount-driver").click()

    # Um passo de desfazer por gesto: saem os dois fios, volta a posicao, depois
    # some a montagem.
    page.get_by_test_id("undo").click()
    page.get_by_test_id("tree-wire-w14").wait_for(state="detached")
    page.get_by_test_id("undo").click()
    page.get_by_test_id("tree-wire-w13").wait_for(state="detached")
    page.get_by_test_id("undo").click()
    page.wait_for_function(
        "x => document.querySelector('[data-testid=field-pose-xyz-0]').value === x",
        arg=f"{before[0]:g} mm",
    )
    assert pose_mm(page) == pytest.approx(before, abs=0.01)
    page.get_by_test_id("undo").click()
    page.get_by_test_id("tree-mount-driver").wait_for(state="detached")
    assert outside == [] and problems == []
    page.context.close()


def test_compare_snapshots_import_and_export(server, browser, tmp_path):
    import yaml

    page, outside, problems = open_page(browser, server)
    open_example(page)

    # Baixa o robo em YAML e confere que e o documento do exemplo.
    with page.expect_download() as download:
        page.get_by_test_id("export-yaml").click()
    exported = yaml.safe_load(Path(download.value.path()).read_text(encoding="utf-8"))
    assert download.value.suggested_filename == "robo_4_rodas.yaml"
    assert exported["name"] == "robo_4_rodas" and len(exported["mounts"]) == 7

    # Duas versoes guardadas: a original e uma com o chassi mais pesado.
    page.get_by_test_id("verdict-samples").fill("60")
    page.get_by_test_id("verdict-run").click()
    page.get_by_test_id("verdict-table").wait_for(timeout=120_000)
    page.get_by_test_id("snapshot-name").fill("leve")
    page.get_by_test_id("snapshot-save").click()
    page.get_by_test_id("tree-body-chassi").click()
    page.get_by_test_id("field-mass").fill("900 g")
    page.get_by_test_id("field-mass").press("Enter")
    wait_checked(page)
    page.get_by_test_id("verdict-run").click()
    page.locator("[data-testid=verdict-run][data-fresh=true]").wait_for(timeout=120_000)
    page.get_by_test_id("snapshot-name").fill("pesado")
    page.get_by_test_id("snapshot-save").click()
    table = page.get_by_test_id("compare-table")
    table.wait_for()
    assert table.locator("thead th").all_inner_texts()[1:] == ["leve", "pesado"]
    mass_row = table.locator("tbody tr").first
    assert "1,74 kg" in mass_row.locator("td").nth(1).inner_text()
    assert "2,04 kg" in mass_row.locator("td").nth(2).inner_text()
    # O melhor da linha vem marcado com texto: a versao leve tem a menor massa.
    assert mass_row.locator("td").nth(1).get_attribute("data-best") == "true"
    assert "melhor" in mass_row.locator("td").nth(1).inner_text()
    assert mass_row.locator("td").nth(2).get_attribute("data-best") == "false"
    assert table.locator("tbody tr").count() >= 10  # massa, custo e um teste por linha
    # Margem e status de cada teste nas duas versoes; o robo mais pesado sobe menos.
    incline = table.locator("tbody tr", has_text="Inclinação máxima")
    assert "Passa" in incline.locator("td").nth(1).inner_text()
    assert "Passa" in incline.locator("td").nth(2).inner_text()
    peso = table.locator("tbody tr", has_text="Peso")
    assert peso.locator("td").nth(1).get_attribute("data-best") == "true"

    # Importa um arquivo do disco: o robo exportado, com outro nome.
    exported["name"] = "importado"
    source = tmp_path / "importado.yaml"
    source.write_text(yaml.safe_dump(exported, sort_keys=False), encoding="utf-8")
    page.get_by_test_id("import-input").set_input_files(str(source))
    page.wait_for_function(
        "() => document.querySelector('[data-testid=robot-name]').textContent === 'importado'"
    )
    wait_checked(page)
    assert page.get_by_test_id("error-panel").count() == 0
    assert number(page, "total-mass") == pytest.approx(1.742, abs=1e-3)
    assert outside == [] and problems == []
    page.context.close()


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_screenshots(server, browser, scheme):
    """Capturas para conferir o desenho da tela (web/screenshots)."""
    SHOTS.mkdir(exist_ok=True)
    page, _, problems = open_page(browser, server, scheme)
    page.get_by_test_id("open-project").select_option("robo_4_rodas")
    page.get_by_test_id("tree-body-chassi").wait_for()
    wait_checked(page)
    page.get_by_test_id("tree-mount-bateria").click()
    page.get_by_test_id("palette").scroll_into_view_if_needed()
    page.wait_for_timeout(800)  # a vista 3D termina de desenhar
    page.screenshot(path=str(SHOTS / f"editor-{scheme}.png"))

    simulate(page, 3)
    scrub(page, 2.0)
    page.wait_for_timeout(500)
    page.screenshot(path=str(SHOTS / f"simulacao-{scheme}.png"))
    for name in ("editor", "simulacao"):
        assert (SHOTS / f"{name}-{scheme}.png").stat().st_size > 20_000
    assert problems == []
    page.context.close()
