"""Fase 6B, itens 5 e 8: a oficina de pecas no navegador, de ponta a ponta.

Mesmo esquema de tests/test_e2e.py e tests/test_e2e_6b.py: so roda com
BANCADA_E2E=1 e com web/dist compilado. O servidor e o navegador sao os de
tests/test_e2e_6b.py.

O teste do item 8 parte do exemplo robo_4_rodas_oficina SEM o motor dianteiro
esquerdo e sem os fios dele e do driver dianteiro. Cria o suporte do motor na
oficina a partir do modelo pronto, coloca no robo, encaixa o motor do catalogo
no suporte pelo arraste, liga motor, driver e bateria na vista eletrica, simula
na rampa e pede os vereditos. O documento que sai tem que ser o do exemplo, com
o suporte a mais.

Tempo: o suporte e uma peca em L, e a primeira compilacao do robo com ele passa
pela decomposicao convexa (CoACD), que leva minutos (medido nesta maquina em
2026-12-19: 159 s). Dai as esperas longas.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import pytest
import yaml

from tests import test_e2e_6b as base
from tests.test_e2e import MOTOR, ROOT, SHOTS, open_page, wait_checked
from tests.test_e2e_6b import (
    SHOP,
    SOLIDS,
    connect,
    drag_part,
    electrical,
    export_yaml,
    field_values,
    fit_point_on_screen,
    open_shop_example,
    pairs,
    set_ramp,
    simulate,
    wait_wired,
)

# O servidor, as pecas e o navegador sao os de tests/test_e2e_6b.py.
browser = base.browser
parts_dir = base.parts_dir
server = base.server

pytestmark = pytest.mark.skipif(
    os.environ.get("BANCADA_E2E") != "1", reason="teste de navegador: ligue com BANCADA_E2E=1"
)

MATERIAL = "generico.pla"
EXAMPLE = ROOT / "examples" / SHOP / "robo.yaml"
FULL = ROOT / "examples" / SHOP / "robo_completo.yaml"
# Primeira compilacao com peca concava: decomposicao convexa.
SLOW = 900_000
EXPECT_OK = (
    "esboco",
    "extrudar",
    "furo",
    "filete",
    "chanfro",
    "casca",
    "padrao_linear",
    "padrao_circular",
)

# A peca que a vista da oficina esta desenhando: numero de vertices e caixa (metros).
SHOP_PIECE = """() => {
    const out = [];
    if (!window.__bancadaShop) return out;
    window.__bancadaShop.scene.traverse((o) => {
        if (!o.isMesh || !o.userData.shopPiece) return;
        o.geometry.computeBoundingBox();
        const b = o.geometry.boundingBox;
        out.push({
            count: o.geometry.attributes.position.count,
            low: [b.min.x, b.min.y, b.min.z],
            high: [b.max.x, b.max.y, b.max.z],
        });
    });
    return out;
}"""


def wait_checked_slow(page):
    page.wait_for_function(
        """() => {
            const app = document.querySelector('[data-testid=app]');
            return app && app.dataset.revision === app.dataset.checked;
        }""",
        timeout=SLOW,
    )


def wait_built(page, state="ok", timeout=120_000):
    """Espera a resposta do servidor para a ultima edicao da peca."""
    page.wait_for_function(
        """(state) => {
            const shop = document.querySelector('[data-testid=shop]');
            return shop && shop.dataset.shopRevision === shop.dataset.shopBuilt
                && shop.dataset.state === state;
        }""",
        arg=state,
        timeout=timeout,
    )


def drawn_piece(page):
    """A malha que a vista da oficina desenha, depois de ela aparecer."""
    page.wait_for_function(f"() => ({SHOP_PIECE})().length === 1", timeout=60_000)
    (piece,) = page.evaluate(SHOP_PIECE)
    return piece


def workshop(page):
    page.get_by_test_id("view-tab-oficina").click()
    page.get_by_test_id("shop").wait_for()


def commit(page, test_id, text):
    field = page.get_by_test_id(test_id)
    field.fill(text)
    field.press("Enter")


def mass_kg(page):
    return float(page.get_by_test_id("shop-mass-value").get_attribute("data-kg"))


def open_template(page, template, **args):
    page.get_by_test_id("shop-open-template").click()
    page.get_by_test_id("template-id").select_option(template)
    for name, value in args.items():
        field = page.get_by_test_id(f"template-arg-{name}")
        if field.evaluate("el => el.tagName") == "SELECT":
            field.select_option(value)
        else:
            commit(page, f"template-arg-{name}", value)
    page.get_by_test_id("template-generate").click()


def library_build(parts_dir, doc):
    from bancada import cad
    from bancada.parts import load_library

    return cad.build(cad.PecaDoc.model_validate(doc), load_library(parts_dir).parts)


def test_item_8_bracket_from_the_workshop_to_the_verdict(server, browser, parts_dir, tmp_path):
    pytest.importorskip("build123d", exc_type=ImportError)
    example = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    full = yaml.safe_load(FULL.read_text(encoding="utf-8"))
    motor = next(m for m in example["mounts"] if m["name"] == "motor_de")
    bracket_pose = next(b for b in full["bodies"] if b["name"] == "suporte_de")["pose"]
    # Sem o motor dianteiro esquerdo, sem os fios dele e sem a alimentacao do driver.
    gone = [
        w
        for w in example["wires"]
        if "motor_de." in w["a"] + w["b"]
        or (w["a"].startswith("driver_dianteiro.") and "bateria." in w["b"])
    ]
    assert len(gone) == 4
    start = {
        **example,
        "mounts": [m for m in example["mounts"] if m["name"] != "motor_de"],
        "wires": [w for w in example["wires"] if w not in gone],
    }
    source = tmp_path / "sem_motor.yaml"
    source.write_text(yaml.safe_dump(start, sort_keys=False, allow_unicode=True), encoding="utf-8")

    page, outside, problems = open_page(browser, server, query="/?e2e")
    page.get_by_test_id("import-input").set_input_files(str(source))
    page.get_by_test_id("tree-body-chassi").wait_for()
    page.get_by_test_id("tree-mount-motor_de").wait_for(state="detached")

    # 0. O driver sem alimentacao e erro de ligacao, e robo com erro de ligacao nao
    # compila: a cena so aceita pecas depois de a bateria alimentar o driver.
    electrical(page)
    wait_wired(page)
    assert page.get_by_test_id("pin-driver_dianteiro.VIN").get_attribute("data-severity") == "erro"
    power = [w for w in gone if "bateria." in w["b"]]
    signal = [w for w in gone if w not in power]
    assert len(power) == 2 and len(signal) == 2
    for wire in power:
        connect(page, wire["a"], wire["b"])
    wait_wired(page)
    assert page.locator("[data-testid=finding][data-severity=erro]").count() == 0
    page.get_by_test_id("view-tab-3d").click()
    wait_checked_slow(page)

    # 1. O suporte nasce na oficina, do modelo pronto, lendo a furacao do motor.
    workshop(page)
    open_template(page, "motor_bracket", motor_part=MOTOR, material_id=MATERIAL)
    wait_built(page)
    assert page.get_by_test_id("shop-name").input_value() == "suporte_motor"
    assert page.get_by_test_id("shop-mount-row-flange").is_visible()
    assert page.get_by_test_id("shop-mount-row-base").is_visible()
    page.get_by_test_id("shop-mount-flange").wait_for()
    # A massa mostrada e a do solido exato com a densidade da biblioteca.
    reference = library_build(parts_dir, full["pieces"]["suporte_motor"])
    assert mass_kg(page) == pytest.approx(reference.mass, rel=1e-9)
    assert "estimado" in page.get_by_test_id("shop-density-source").inner_text()
    drawn = drawn_piece(page)
    lo, hi = reference.bounding_box
    assert drawn["low"] == pytest.approx(list(lo), abs=2e-6)
    assert drawn["high"] == pytest.approx(list(hi), abs=2e-6)

    # 2. Vai para o robo: peca embutida, corpo solido soldado ao chassi.
    commit(page, "shop-use-name", "suporte")
    for i, text in enumerate(bracket_pose["xyz"]):
        commit(page, f"shop-use-xyz-{i}", text)
    for i, text in enumerate(bracket_pose["rpy"]):
        commit(page, f"shop-use-rpy-{i}", text)
    page.get_by_test_id("shop-use-place").click()
    page.get_by_test_id("viewport").wait_for()
    page.get_by_test_id("tree-body-suporte").wait_for()
    wait_checked_slow(page)
    page.wait_for_function(f"() => ({SOLIDS})().some((s) => s.body === 'suporte')", timeout=60_000)

    # 3. O motor do catalogo encaixa no ponto `flange` do suporte, pelo arraste.
    page.get_by_test_id("fit-point-suporte.flange").wait_for()
    page.get_by_test_id("palette-search").fill("gearmotor")
    drag_part(page, MOTOR, *fit_point_on_screen(page, "suporte", "flange"))
    message = page.get_by_test_id("fit-message")
    message.wait_for()
    assert message.get_attribute("data-ok") == "true", message.inner_text()
    assert "motor.flange encaixado em suporte.flange" in message.inner_text()
    page.get_by_test_id("tree-mount-motor").wait_for()
    # A pose que o servidor resolveu e a do motor do exemplo.
    want_xyz = [float(v.removesuffix(" mm")) for v in motor["pose"]["xyz"]]
    assert field_values(page, "field-pose-xyz", "mm") == pytest.approx(want_xyz, abs=0.01)
    assert page.get_by_test_id("fit-positions").get_attribute("data-positions") == "6"
    assert field_values(page, "field-pose-rpy", "deg") == pytest.approx([-90, 0, 0], abs=1e-3)
    commit(page, "field-name", "motor_de")
    page.get_by_test_id("tree-mount-motor_de").wait_for()
    page.get_by_test_id("field-drives-joint").select_option("eixo_de")

    # 4. O motor novo no driver, na vista eletrica.
    electrical(page)
    wait_wired(page)
    assert page.get_by_test_id("pin-motor_de.M1").get_attribute("data-severity") == "erro"
    for wire in signal:
        connect(page, wire["a"], wire["b"])
    wait_wired(page)
    assert page.locator("[data-testid=finding][data-severity=erro]").count() == 0
    page.get_by_test_id("view-tab-3d").click()
    wait_checked_slow(page)

    # O documento e o do exemplo com o suporte a mais.
    result = export_yaml(page)
    assert pairs(result["wires"]) == pairs(example["wires"])
    by_name = {m["name"]: m for m in result["mounts"]}
    assert set(by_name) == {m["name"] for m in example["mounts"]}
    placed = by_name["motor_de"]
    assert placed["part"] == MOTOR and placed["body"] == "suporte"
    assert placed["drives_joint"] == "eixo_de"
    for m in example["mounts"]:
        if m["name"] != "motor_de":
            assert by_name[m["name"]] == m
    assert result["pieces"]["suporte_motor"] == full["pieces"]["suporte_motor"]
    assert result["pieces"]["placa_chassi"] == example["pieces"]["placa_chassi"]
    body = next(b for b in result["bodies"] if b["name"] == "suporte")
    assert body["geometry"] == {"shape": "solido", "piece": "suporte_motor"}
    assert body["pose"] == bracket_pose
    assert "mass" not in body  # a massa sai do solido exato e do material
    weld = next(j for j in result["joints"] if j["child"] == "suporte")
    assert weld["type"] == "fixed" and weld["parent"] == "chassi"

    # 5. Rampa, simulacao e o cartao de veredito.
    set_ramp(page, "10 deg")
    simulate(page, 3)
    assert int(page.get_by_test_id("sim-status").get_attribute("data-frames")) > 60
    page.get_by_test_id("cota-distance").wait_for()
    page.wait_for_function(  # subiu a rampa
        "() => Number(document.querySelector('[data-testid=cota-distance]').dataset.meters) > 0.05"
    )
    page.get_by_test_id("verdict-samples").fill("50")
    page.get_by_test_id("verdict-run").click()
    page.get_by_test_id("verdict-table").wait_for(timeout=SLOW)
    page.get_by_test_id("tab-charts").click()
    card = page.get_by_test_id("verdict-card")
    card.wait_for()
    assert card.get_attribute("data-status") in ("passa", "passa_com_margem_baixa", "nao_passa")
    assert "passam" in page.get_by_test_id("verdict-card-count").inner_text()

    assert outside == [] and problems == [], (outside, problems)
    page.context.close()


def test_changing_a_parameter_rebuilds_the_piece_in_both_scenes(server, browser, parts_dir):
    pytest.importorskip("build123d", exc_type=ImportError)
    page, outside, problems = open_page(browser, server, query="/?e2e")
    open_shop_example(page)
    (before,) = [s for s in page.evaluate(SOLIDS) if s["body"] == "chassi"]
    assert before["high"][2] - before["low"][2] == pytest.approx(4e-3, abs=1e-6)

    workshop(page)
    page.get_by_test_id("shop-open-piece-placa_chassi").click()
    wait_built(page)
    thin = mass_kg(page)
    piece = drawn_piece(page)
    assert piece["high"][2] - piece["low"][2] == pytest.approx(4e-3, abs=1e-6)
    assert "O robô tem esta versão" in page.get_by_test_id("shop-use-state").inner_text()

    # Espessura de 4 para 8 mm: a peca e refeita, a vista e a massa acompanham.
    commit(page, "param-espessura", "8 mm")
    wait_built(page)
    page.wait_for_function(
        f"() => {{ const p = ({SHOP_PIECE})(); "
        "return p.length === 1 && Math.abs(p[0].high[2] - p[0].low[2] - 0.008) < 1e-6; }"
    )
    assert mass_kg(page) == pytest.approx(2 * thin, rel=1e-6)
    assert "250,0 × 196,0 × 8,0 mm" in page.get_by_test_id("shop-status").inner_text()
    assert "versão diferente" in page.get_by_test_id("shop-use-state").inner_text()

    # Desfazer e refazer na peca.
    page.get_by_test_id("shop-undo").click()
    wait_built(page)
    assert mass_kg(page) == pytest.approx(thin, rel=1e-9)
    page.get_by_test_id("shop-redo").click()
    wait_built(page)
    assert mass_kg(page) == pytest.approx(2 * thin, rel=1e-6)

    # A peca atualizada vai para o robo: o chassi da cena passa a ter 8 mm.
    page.get_by_test_id("shop-use-update").click()
    page.get_by_test_id("view-tab-3d").click()
    wait_checked(page)
    page.wait_for_function(
        f"() => ({SOLIDS})().some((s) => s.body === 'chassi' "
        "&& Math.abs(s.high[2] - s.low[2] - 0.008) < 1e-6)",
        timeout=60_000,
    )
    result = export_yaml(page)
    assert result["pieces"]["placa_chassi"]["params"]["espessura"] == "8 mm"
    # Desfazer no robo volta a peca de 4 mm para a cena.
    page.get_by_test_id("undo").click()
    page.wait_for_function(
        f"() => ({SOLIDS})().some((s) => s.body === 'chassi' "
        "&& Math.abs(s.high[2] - s.low[2] - 0.004) < 1e-6)",
        timeout=60_000,
    )
    assert outside == [] and problems == [], (outside, problems)
    page.context.close()


def test_feature_error_shows_as_a_message_and_the_tree_stays_editable(server, browser):
    pytest.importorskip("build123d", exc_type=ImportError)
    page, outside, problems = open_page(browser, server, query="/?e2e")
    open_shop_example(page)
    workshop(page)
    page.get_by_test_id("shop-new").click()
    wait_built(page)
    start = mass_kg(page)
    assert [
        t.removeprefix("feature-")
        for t in page.locator(".history > li").evaluate_all(
            "items => items.map((i) => i.dataset.testid)"
        )
    ] == ["base", "corpo"]

    # Operacao que nao tem em que se apoiar nao entra: o motivo aparece.
    page.get_by_test_id("feature-add").select_option("uniao")
    assert "dois sólidos" in page.get_by_test_id("feature-add-reason").inner_text()

    # Um filete maior que a peca: a operacao falha, com o nome dela na mensagem.
    page.get_by_test_id("feature-add").select_option("filete")
    page.get_by_test_id("shop-feature").wait_for()
    wait_built(page)
    assert mass_kg(page) < start  # filete de 1 mm em todas as arestas tira material
    commit(page, "field-r", "50 mm")
    wait_built(page, "erro")
    error = page.get_by_test_id("shop-error")
    assert error.get_attribute("data-feature") == "filete"
    assert "Operação filete" in error.inner_text()
    assert page.get_by_test_id("feature-filete").get_attribute("data-failed") == "true"
    assert page.get_by_test_id("feature-error").inner_text().strip() != ""
    # A ultima versao boa continua desenhada.
    drawn_piece(page)

    # Reordenar: o filete antes do corpo que ele cita e erro do documento.
    page.get_by_test_id("feature-up-filete").click()
    wait_built(page, "erro")
    assert page.get_by_test_id("shop-error").get_attribute("data-feature") == "filete"
    page.get_by_test_id("feature-down-filete").click()
    wait_built(page, "erro")

    # Apagar a operacao ruim conserta a peca; o servidor seguiu de pe o tempo todo.
    page.get_by_test_id("feature-remove-filete").click()
    wait_built(page)
    assert page.get_by_test_id("shop-error").count() == 0
    assert mass_kg(page) == pytest.approx(start, rel=1e-9)

    # Furo pelo formulario: tira o volume de um cilindro de 3 mm na espessura de 4 mm.
    page.get_by_test_id("feature-add").select_option("furo")
    wait_built(page)
    drilled = mass_kg(page)
    assert drilled < start
    commit(page, "field-d", "6 mm")
    wait_built(page)
    # Area do furo quatro vezes maior: a massa tirada tambem.
    assert start - mass_kg(page) == pytest.approx(4 * (start - drilled), rel=1e-6)
    assert outside == [] and problems == [], (outside, problems)
    page.context.close()


def test_every_operation_form_adds_a_feature_or_says_why_not(server, browser):
    """Cada operacao do menu, numa placa nova: acrescenta uma feature que o servidor
    constroi, ou diz por que nao entra, ou mostra o erro da operacao. Nunca um erro
    de pagina nem uma construcao que nao volta."""
    pytest.importorskip("build123d", exc_type=ImportError)
    page, outside, problems = open_page(browser, server, query="/?e2e")
    open_shop_example(page)
    workshop(page)
    outcome = {}
    for op in (
        "esboco",
        "extrudar",
        "revolucionar",
        "furo",
        "filete",
        "chanfro",
        "casca",
        "padrao_linear",
        "padrao_circular",
        "uniao",
        "subtracao",
    ):
        page.get_by_test_id("shop-new").click()
        wait_built(page)
        page.get_by_test_id("feature-add").select_option(op)
        if page.locator(".history > li").count() == 2:
            reason = page.get_by_test_id("feature-add-reason").inner_text().strip()
            assert reason != "", op
            outcome[op] = ("recusada", reason)
        else:
            page.get_by_test_id("shop-feature").wait_for()
            page.wait_for_function(
                """() => {
                    const shop = document.querySelector('[data-testid=shop]');
                    return shop.dataset.shopRevision === shop.dataset.shopBuilt
                        && ['ok', 'erro'].includes(shop.dataset.state);
                }""",
                timeout=120_000,
            )
            state = page.get_by_test_id("shop").get_attribute("data-state")
            text = page.get_by_test_id("shop-error").inner_text().strip() if state == "erro" else ""
            assert state == "ok" or text != "", op
            outcome[op] = (state, text)
        page.get_by_test_id("shop-close").click()
        page.get_by_test_id("shop-new").wait_for()
    print("operacoes:", outcome)
    # Numa placa simples, estas entram e constroem com os valores iniciais do formulario.
    for op in EXPECT_OK:
        assert outcome[op][0] == "ok", (op, outcome[op])
    # O retangulo da placa cruza o eixo: a revolucao entra e o erro diz o que ajustar.
    assert outcome["revolucionar"][0] == "erro"
    assert "eixo de revolução" in outcome["revolucionar"][1]
    # Uniao e subtracao pedem dois corpos, e a placa nova so tem um.
    for op in ("uniao", "subtracao"):
        assert outcome[op][0] == "recusada", (op, outcome[op])
    assert outside == [] and problems == [], (outside, problems)
    page.context.close()


def test_sketch_draws_entities_and_dimensions_edit_the_piece(server, browser):
    pytest.importorskip("build123d", exc_type=ImportError)
    page, outside, problems = open_page(browser, server, query="/?e2e")
    open_shop_example(page)
    workshop(page)
    page.get_by_test_id("shop-new").click()
    wait_built(page)
    start = mass_kg(page)  # placa de 40 x 30 x 4 mm

    page.get_by_test_id("feature-base").locator(".tree-label").click()
    sheet = page.get_by_test_id("sketch-sheet")
    sheet.wait_for()
    # O retangulo do modelo usa parametros: aparece com as cotas que o servidor resolveu.
    page.get_by_test_id("sketch-entity-0").wait_for()
    assert page.get_by_test_id("entity-0-w").input_value() == "largura"

    # Desenhar um circulo no plano: centro e um ponto da borda.
    def at(x_mm, y_mm):
        return page.evaluate(
            """([x, y]) => {
                const svg = document.querySelector('[data-testid=sketch-sheet]');
                const p = svg.createSVGPoint();
                p.x = x; p.y = -y;
                const s = p.matrixTransform(svg.getScreenCTM());
                return [s.x, s.y];
            }""",
            [x_mm, y_mm],
        )

    page.get_by_test_id("sketch-tool-circulo").click()
    page.mouse.click(*at(5, 5))
    page.mouse.click(*at(9, 5))
    page.get_by_test_id("entity-1").wait_for()
    assert page.get_by_test_id("entity-1-d").input_value() == "8 mm"
    assert page.get_by_test_id("entity-1-center-0").input_value() == "5 mm"
    assert page.get_by_test_id("entity-1-center-1").input_value() == "5 mm"
    wait_built(page)
    # Circulo somado dentro do retangulo nao muda a area.
    assert mass_kg(page) == pytest.approx(start, rel=1e-9)

    # Recortar: vira um furo de 8 mm. A massa cai na proporcao da area.
    page.get_by_test_id("entity-1").get_by_label("Efeito").select_option("subtrair")
    wait_built(page)
    hole = math.pi * 4**2 / (40 * 30)
    assert mass_kg(page) == pytest.approx(start * (1 - hole), rel=1e-6)
    # Editar a cota: diametro 4 mm.
    commit(page, "entity-1-d", "4 mm")
    wait_built(page)
    assert mass_kg(page) == pytest.approx(start * (1 - hole / 4), rel=1e-6)

    # Retangulo desenhado com dois cliques e linha e arco pelo teclado (botoes).
    page.get_by_test_id("sketch-tool-retangulo").click()
    page.mouse.click(*at(-18, -13))
    page.mouse.click(*at(-10, -9))
    page.get_by_test_id("entity-2").wait_for()
    assert page.get_by_test_id("entity-2-w").input_value() == "8 mm"
    assert page.get_by_test_id("entity-2-h").input_value() == "4 mm"
    assert page.get_by_test_id("entity-2-center-0").input_value() == "-14 mm"
    wait_built(page)
    page.get_by_test_id("entity-remove-2").click()
    page.get_by_test_id("entity-2").wait_for(state="detached")

    # Trocar o esboco por um contorno de linhas e um arco: meio disco de raio 10 mm.
    page.get_by_test_id("entity-remove-1").click()
    page.get_by_test_id("sketch-tool-linha").click()
    page.mouse.click(*at(-10, 0))
    page.mouse.click(*at(10, 0))
    page.keyboard.press("Escape")
    page.get_by_test_id("sketch-tool-arco").click()
    page.mouse.click(*at(10, 0))
    page.mouse.click(*at(0, 10))
    page.mouse.click(*at(-10, 0))
    page.get_by_test_id("entity-2").wait_for()
    page.get_by_test_id("entity-remove-0").click()
    page.get_by_test_id("entity-2").wait_for(state="detached")
    wait_built(page)
    assert mass_kg(page) == pytest.approx(start * (math.pi * 10**2 / 2) / (40 * 30), rel=1e-5)
    assert page.get_by_test_id("sketch-entity-1").evaluate("el => el.tagName") == "path"

    # A peca construida aparece ao trocar para a vista da peca.
    page.get_by_test_id("shop-show-piece").click()
    piece = drawn_piece(page)
    assert piece["high"][1] - piece["low"][1] == pytest.approx(0.010, abs=2e-5)
    assert outside == [] and problems == [], (outside, problems)
    page.context.close()


def test_export_downloads_step_stl_and_3mf(server, browser):
    pytest.importorskip("build123d", exc_type=ImportError)
    from bancada.cad import check_stl

    page, outside, problems = open_page(browser, server, query="/?e2e")
    open_shop_example(page)
    workshop(page)
    page.get_by_test_id("shop-new").click()
    wait_built(page)
    files = {}
    for fmt in ("step", "stl", "3mf"):
        with page.expect_download() as download:
            page.get_by_test_id(f"shop-export-{fmt}").click()
        assert download.value.suggested_filename == f"peca.{fmt}"
        files[fmt] = Path(download.value.path()).read_bytes()
        assert f"peca.{fmt}" in page.get_by_test_id("shop-export-note").inner_text()
    assert files["step"].startswith(b"ISO-10303-21")
    assert files["3mf"][:2] == b"PK"
    check = check_stl(files["stl"])
    assert check.watertight
    assert check.volume_mm3 == pytest.approx(40 * 30 * 4, rel=1e-6)
    assert outside == [] and problems == [], (outside, problems)
    page.context.close()


SLOW_SCRIPT = "import time\n\n\ndef build(params):\n    time.sleep(600)\n"
BOX_SCRIPT = (
    "import build123d as bd\n\n\n"
    "def build(params):\n"
    '    return bd.Box(params["lado"], params["lado"], params["altura"])\n'
)


def test_script_timeout_is_a_message_and_the_server_keeps_answering(
    server, browser, tmp_path, monkeypatch
):
    pytest.importorskip("build123d", exc_type=ImportError)
    project = tmp_path / "projeto"
    project.mkdir()
    (project / "lento.py").write_text(SLOW_SCRIPT, encoding="utf-8")
    (project / "caixa.py").write_text(BOX_SCRIPT, encoding="utf-8")
    monkeypatch.setenv("BANCADA_PROJECT_DIR", str(project))
    monkeypatch.setenv("BANCADA_CAD_SCRIPT_TIMEOUT", "5")

    page, outside, problems = open_page(browser, server, query="/?e2e")
    open_shop_example(page)
    workshop(page)
    page.get_by_test_id("shop-new-script").click()
    commit(page, "script-path", "lento.py")
    # Enquanto o script espera o tempo limite, o servidor responde a outro pedido.
    page.locator("[data-testid=shop][data-state=construindo]").wait_for()
    health = page.evaluate(
        """async () => {
            const t0 = performance.now();
            const reply = await fetch('/api/health');
            return [reply.status, performance.now() - t0];
        }"""
    )
    assert health[0] == 200 and health[1] < 2000, health
    wait_built(page, "erro", timeout=60_000)
    text = page.get_by_test_id("shop-error").inner_text()
    assert "tempo limite de 5 s" in text and "lento.py" in text

    # Caminho fora da pasta do projeto: recusado, tambem como mensagem.
    commit(page, "script-path", "../fora.py")
    wait_built(page, "erro")
    assert "fora" in page.get_by_test_id("shop-error").inner_text()

    # Um script que funciona, na mesma tela: caixa de 20 x 20 x 10 mm.
    monkeypatch.setenv("BANCADA_CAD_SCRIPT_TIMEOUT", "120")
    commit(page, "script-path", "caixa.py")
    wait_built(page, "erro")  # faltam os parametros: o erro do script aparece
    for name, value in (("lado", "20 mm"), ("altura", "10 mm")):
        page.get_by_label("Nome do parâmetro novo").fill(name)
        page.get_by_label("Valor do parâmetro novo").fill(value)
        page.get_by_label("Adicionar parâmetro").click()
    wait_built(page)
    assert "caixa: 20,0 × 20,0 × 10,0 mm" in page.get_by_test_id("shop-status").inner_text()
    assert float(page.get_by_test_id("shop-volume").get_attribute("data-m3")) == pytest.approx(
        4e-6, rel=1e-9
    )
    assert outside == [] and problems == [], (outside, problems)
    page.context.close()


@pytest.mark.parametrize(
    ("scheme", "width"), [("light", 1440), ("dark", 1440), ("light", 1024), ("dark", 1024)]
)
def test_screenshots_workshop(server, browser, scheme, width):
    """Capturas da oficina (web/screenshots/oficina-*): o suporte do motor aberto, e
    o esboco do perfil dele."""
    pytest.importorskip("build123d", exc_type=ImportError)
    SHOTS.mkdir(exist_ok=True)
    tag = f"{scheme}-{width}"
    context = browser.new_context(viewport={"width": width, "height": 900}, color_scheme=scheme)
    page = context.new_page()
    problems = []
    page.on("pageerror", lambda exc: problems.append(str(exc)))
    page.goto(server + "/?e2e")
    page.get_by_test_id("palette").wait_for()
    open_shop_example(page)
    workshop(page)
    open_template(page, "motor_bracket", motor_part=MOTOR, material_id=MATERIAL)
    wait_built(page)
    page.get_by_test_id("feature-furos_flange").locator(".tree-label").click()
    page.get_by_test_id("shop-mount-flange").wait_for()
    page.mouse.move(5, 5)
    page.wait_for_timeout(1200)
    page.screenshot(path=str(SHOTS / f"oficina-{tag}.png"))
    page.get_by_test_id("feature-perfil").locator(".tree-label").click()
    # Linha horizontal tem caixa de altura zero: existe, mas nao conta como visivel.
    page.get_by_test_id("sketch-entity-5").wait_for(state="attached")
    page.mouse.move(5, 5)
    page.wait_for_timeout(400)
    page.screenshot(path=str(SHOTS / f"oficina-esboco-{tag}.png"))
    for name in ("oficina", "oficina-esboco"):
        assert (SHOTS / f"{name}-{tag}.png").stat().st_size > 20_000
    assert problems == []
    context.close()
