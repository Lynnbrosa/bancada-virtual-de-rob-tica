"""O caminho de quem abre o programa pela primeira vez, no navegador de verdade: primeira
tela, percurso, espera, erro que se conserta, veredito que se le e robo trocado.

So roda com BANCADA_E2E=1 e web/dist compilado, como test_e2e.py, de onde vem os
auxiliares. Onde o teste precisa de uma demora ou de uma resposta especifica do
servidor, ele atrasa ou responde o pedido no navegador (page.route); nenhum numero de
peca e inventado.
"""

from __future__ import annotations

import json

import pytest

from tests import test_e2e as base

# O servidor e o navegador sao os de tests/test_e2e.py.
browser = base.browser
server = base.server

pytestmark = base.pytestmark
SHOTS = base.SHOTS
EXAMPLES = ["braco_de_mesa", "crawler_tubulacao", "quadrupede", "robo_4_rodas"]


@pytest.fixture
def page(browser, server):
    page, outside, problems = base.open_page(browser, server, query="/?e2e")
    yield page
    page.unroute_all(behavior="ignoreErrors")
    page.context.close()
    assert outside == [] and problems == []


def open_robot(page, name="robo_4_rodas"):
    page.get_by_test_id("open-project").select_option(name)
    page.wait_for_function(
        "n => document.querySelector('[data-testid=robot-name]')?.textContent === n", arg=name
    )
    base.wait_checked(page)


def verdicts(page, samples=20):
    page.get_by_test_id("verdict-samples").fill(str(samples))
    page.get_by_test_id("verdict-run").click()
    page.get_by_test_id("verdict-table").wait_for(timeout=120_000)


def step(page, name):
    return page.get_by_test_id(f"step-{name}")


def slow(page, pattern, seconds):
    """Atrasa a resposta real do servidor sem travar o laco do Playwright."""

    def handler(route):
        reply = route.fetch()
        page.wait_for_timeout(int(seconds * 1000))
        route.fulfill(response=reply)

    page.route(pattern, handler)


def test_first_screen_shows_the_examples_and_the_ways_in(page):
    assert page.locator("h1").inner_text() == "Teste o robô antes de comprar as peças"
    # Sem robo, nada de linha do tempo, inspetor ou missao vazios.
    for test_id in ("steps", "inspector", "mission-panel", "timeline-scrubber"):
        assert page.get_by_test_id(test_id).count() == 0
    for name in EXAMPLES:
        card = page.get_by_test_id(f"start-open-{name}")
        page.wait_for_function(
            """n => document.querySelector(`[data-testid=start-open-${n}]`)
                ?.dataset.drawn === 'true'""",
            arg=name,
            timeout=60_000,
        )
        # Motores e massa sao os que o servidor calculou para o exemplo.
        project = page.request.get(f"{page.url.split('?')[0]}api/projects/{name}").json()
        reply = page.request.post(
            f"{page.url.split('?')[0]}api/check",
            data={"robot": project["robot"], "scenario": project["scenario"], "project": name},
        ).json()
        text = card.inner_text()
        assert project["mission"]["name"] in text
        assert f"{len(reply['motors'])} motores" in text
        shown = float(text.split(" kg")[0].split()[-1].replace(",", "."))
        assert shown == pytest.approx(reply["bom"]["total_mass"], rel=5e-3)

    # Desenhar os cartoes nao pode disparar a decomposicao da colisao, de minutos.
    used = page.evaluate("performance.getEntriesByType('resource').map((r) => r.name)")
    assert sum(url.endswith("/api/scene") for url in used) >= len(EXAMPLES)
    assert not any(url.endswith("/api/check") for url in used)

    page.get_by_test_id("start-new-wheeled").click()
    page.get_by_test_id("wheeled-dialog").wait_for()
    page.get_by_test_id("wheeled-dialog").get_by_text("Cancelar").click()
    with page.expect_file_chooser() as chooser:
        page.get_by_test_id("start-import").click()
    chooser.value.set_files(str(base.ROOT / "examples" / "robo_4_rodas" / "robo.yaml"))
    page.get_by_test_id("tree-body-chassi").wait_for()
    assert page.get_by_test_id("start").count() == 0

    # O cartao abre o exemplo.
    page.reload()
    page.get_by_test_id("start-open-quadrupede").click()
    page.wait_for_function(
        "() => document.querySelector('[data-testid=robot-name]')?.textContent === 'quadrupede'"
    )


def test_steps_follow_the_project_to_the_verdict(page):
    open_robot(page)
    assert "Pronta" in step(page, "montagem").inner_text()
    assert "Não rodou" in step(page, "simulacao").inner_text()
    assert "Não calculado" in step(page, "veredito").inner_text()
    step(page, "ligacoes").click()
    assert page.get_by_test_id("view-tab-eletrica").get_attribute("aria-selected") == "true"
    step(page, "simulacao").click()
    page.wait_for_function("() => document.activeElement?.dataset.testid === 'sim-run'")
    base.simulate(page, 1)
    assert "simulados" in step(page, "simulacao").inner_text()
    # Avisos da corrida com nome, e o atrito estimado dito como tal.
    summary = page.get_by_test_id("sim-summary").inner_text()
    assert "Piso com modelo aproximado" in summary and "Arrasto do fluido limitado" in summary
    assert "world_approximate" not in summary and "fluid_drag_limited" not in summary
    assert "estimado" in page.get_by_test_id("friction-estimated").inner_text()
    step(page, "veredito").click()
    page.wait_for_function("() => document.activeElement?.dataset.testid === 'verdict-run'")
    assert page.get_by_test_id("verdict-empty").is_visible()
    verdicts(page)
    count = page.get_by_test_id("verdict-card-count").inner_text()
    rows = page.get_by_test_id("verdict-row").count()
    failing = page.locator("[data-testid=verdict-row] .status[data-status=nao_passa]").count()
    text = step(page, "veredito").inner_text()
    assert (f"Não passa em {failing}" if failing else f"/{rows}") in text, count
    # Editar deixa a corrida e o veredito para tras.
    page.get_by_test_id("tree-body-chassi").click()
    page.get_by_test_id("field-mass").fill("700 g")
    page.get_by_test_id("field-mass").press("Enter")
    base.wait_checked(page)
    assert "Desatualizado" in step(page, "veredito").inner_text()
    assert "Versão anterior" in step(page, "simulacao").inner_text()


def test_another_robot_does_not_keep_the_verdict(page):
    open_robot(page)
    verdicts(page)
    assert page.get_by_test_id("verdict-card").count() == 1
    open_robot(page, "braco_de_mesa")
    assert page.get_by_test_id("verdict-card").count() == 0
    assert "Não calculado" in step(page, "veredito").inner_text()
    # Desfazer a abertura traz o robo anterior, e nao o veredito de outro.
    page.get_by_test_id("undo").click()
    page.get_by_test_id("tree-body-chassi").wait_for()
    assert page.get_by_test_id("verdict-card").count() == 0


def test_a_late_verdict_of_the_previous_robot_is_dropped(page):
    open_robot(page)
    held = []
    page.route("**/api/verdict", lambda route: held.append(route))
    page.get_by_test_id("verdict-samples").fill("20")
    page.get_by_test_id("verdict-run").click()
    page.get_by_test_id("verdict-progress").wait_for()
    open_robot(page, "braco_de_mesa")
    assert page.get_by_test_id("verdict-progress").count() == 0
    assert len(held) == 1
    with page.expect_response("**/api/verdict", timeout=120_000):
        held[0].continue_()
    page.wait_for_timeout(300)
    assert page.get_by_test_id("verdict-card").count() == 0
    assert "Não calculado" in step(page, "veredito").inner_text()


def test_waiting_says_what_is_happening_and_for_how_long(page):
    active = [{"piece": "suporte_motor", "stage": "colisao", "seconds": 12.0}]
    page.route("**/api/compiling", lambda route: route.fulfill(json={"active": active}))
    slow(page, "**/api/check", 5)
    page.get_by_test_id("open-project").select_option("robo_4_rodas_oficina")
    progress = page.get_by_test_id("check-progress")
    progress.wait_for()
    page.get_by_test_id("check-progress-piece").wait_for()
    assert "suporte_motor" in progress.inner_text()
    assert "partes convexas" in progress.inner_text()
    first = page.get_by_test_id("check-progress-time").inner_text()
    page.wait_for_function(
        "t => document.querySelector('[data-testid=check-progress-time]')?.textContent !== t",
        arg=first,
    )
    progress.wait_for(state="detached", timeout=60_000)
    base.wait_checked(page)
    page.unroute("**/api/check")

    slow(page, "**/api/verdict", 2.5)
    page.get_by_test_id("verdict-samples").fill("20")
    page.get_by_test_id("verdict-run").click()
    page.get_by_test_id("verdict-progress").wait_for()
    assert "Calculando" in step(page, "veredito").inner_text()
    page.get_by_test_id("verdict-table").wait_for(timeout=120_000)
    assert page.get_by_test_id("verdict-progress").count() == 0


def test_verdict_reads_as_words_scale_and_what_to_fill(page):
    page.set_viewport_size({"width": 1024, "height": 900})
    base.create_wheeled(page, "robo_leitura")
    with page.expect_response("**/api/verdict", timeout=120_000) as reply:
        verdicts(page)
    result = {v["test_id"]: v for v in reply.value.json()["verdicts"]}
    card = page.get_by_test_id("verdict-card")
    v = result[card.get_attribute("data-test")]
    assert v["explanation"] in card.inner_text()
    pct = str(round(abs(v["margin"]) * 100))
    if 0 <= v["margin"] < 2:
        assert f"Sobra {pct}%" in page.get_by_test_id("verdict-sentence").inner_text()
    # A regua mostra a razao que o servidor deu; o que move a margem tambem e dele.
    scale = card.get_by_test_id("margin-scale")
    assert float(scale.get_attribute("data-ratio")) == pytest.approx(
        v["capacity"] / v["demand"], rel=1e-3
    )
    assert card.locator("[data-testid=verdict-drivers] li").count() == min(3, len(v["drivers"]))
    # Em 1024 a tabela cabe, sem coluna cortada.
    assert page.evaluate(
        """() => {
            const t = document.querySelector('[data-testid=verdict-table]');
            return t.getBoundingClientRect().right <=
                t.closest('.dock-scroll').getBoundingClientRect().right + 1;
        }"""
    )
    # Com veredito primeiro, do pior para o melhor.
    order = page.eval_on_selector_all(
        "[data-testid=verdict-row] .status", "els => els.map(e => e.dataset.status)"
    )
    rank = ["nao_passa", "passa_com_margem_baixa", "passa"]
    levels = [rank.index(s) if s in rank else 3 for s in order]
    assert levels == sorted(levels)

    # Teste que so espera a missao leva ao campo; preenchido, ganha veredito.
    assert result["locomocao.velocidade"]["status"] == "nao_avaliado"
    row = page.locator("[data-testid=verdict-row][data-test='locomocao.velocidade']")
    row.get_by_test_id("verdict-fill").click()
    page.wait_for_function("() => document.activeElement?.dataset.testid === 'mission-min_speed'")
    page.get_by_test_id("mission-min_speed").fill("0.1 m/s")
    page.get_by_test_id("mission-min_speed").press("Enter")
    base.wait_checked(page)
    page.get_by_test_id("verdict-run").click()
    page.locator("[data-testid=verdict-run][data-fresh=true]").wait_for(timeout=120_000)
    assert row.locator(".status").get_attribute("data-status") != "nao_avaliado"
    assert row.get_by_test_id("verdict-fill").count() == 0


def test_errors_name_the_place_and_lead_to_it(page):
    open_robot(page)
    page.get_by_test_id("tree-body-chassi").click()
    page.get_by_test_id("field-mass").fill("0.6")
    page.get_by_test_id("field-mass").press("Enter")
    panel = page.get_by_test_id("error-panel")
    panel.wait_for()
    go = panel.get_by_test_id("error-go").first
    assert go.inner_text() == "Corpo chassi, massa"
    assert "1 erro" in step(page, "montagem").inner_text()
    assert "Em espera" in step(page, "ligacoes").inner_text()
    page.get_by_test_id("tree-body-roda_de").click()
    go.click()
    assert page.get_by_test_id("inspector").locator("h2").inner_text() == "Corpo chassi"
    page.get_by_test_id("error-undo").click()
    panel.wait_for(state="detached")
    base.wait_checked(page)

    # Erro de ligacao: o painel leva a vista eletrica.
    page.get_by_test_id("remove-wire-w5").click()
    panel.wait_for()
    page.get_by_test_id("error-open-wiring").click()
    assert page.get_by_test_id("view-tab-eletrica").get_attribute("aria-selected") == "true"
    page.get_by_test_id("undo").click()
    panel.wait_for(state="detached")

    # Aviso de acao recusada fecha no X.
    page.get_by_test_id("import-input").set_input_files(
        {"name": "ruim.yaml", "mimeType": "text/yaml", "buffer": b"a: [1"}
    )
    panel.wait_for()
    page.get_by_test_id("notice-close").click()
    panel.wait_for(state="detached")


def test_requests_carry_the_project_and_the_world_is_named(page):
    sent = []
    page.on(
        "request",
        lambda r: (
            sent.append((r.url.rsplit("/", 1)[1], json.loads(r.post_data)))
            if r.url.endswith(("/api/check", "/api/verdict"))
            else None
        ),
    )
    open_robot(page, "crawler_tubulacao")
    assert sent[-1][0] == "check" and sent[-1][1]["project"] == "crawler_tubulacao"
    # O cano do cenario tem nome e aparece na cena, sem entrar na mira do ponteiro.
    world = page.get_by_test_id("scenario-world")
    assert world.input_value() == "pipe"
    assert world.locator("option:checked").inner_text() == "Cano"
    page.wait_for_function(
        """() => {
            let n = 0;
            window.__bancadaView?.scene.traverse((o) => {
                if (o.userData.world) n += 1;
            });
            return n > 0;
        }"""
    )
    verdicts(page)
    assert sent[-1][0] == "verdict" and sent[-1][1]["project"] == "crawler_tubulacao"
    # Fora de rampa e plano preencher a missao nao resolve: a tela nao sugere isso.
    assert page.get_by_test_id("verdict-fill").count() == 0


def test_motor_shaft_is_flat_only_near_the_tip(page):
    parts = page.request.get(f"{page.url.split('?')[0]}api/parts").json()
    motor = next(p for p in parts if p["id"] == base.MOTOR)
    shaft = next(s for s in motor["geometry"]["envelope"] if s.get("flat"))
    assert 0 < shaft["flat_length"] < shaft["length"]
    open_robot(page)
    face = shaft["flat"] - shaft["diameter"] / 2
    cut = page.wait_for_function(
        """([length, radius, face, at]) => {
            // A malha do eixo vem no referencial da peca: volta para o da forma (at)
            // e e reconhecida pelo raio e pelo comprimento da API.
            const near = (a, c) => Math.abs(a - c) < 1e-5;
            const dot = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
            let found = null;
            window.__bancadaView?.scene.traverse((o) => {
                const p = o.geometry?.attributes?.position;
                if (found || !o.isMesh || !p) return;
                const points = [];
                for (let i = 0; i < p.count; i++) {
                    const v = [p.getX(i), p.getY(i), p.getZ(i)].map((c, k) => c - at.pos[k]);
                    points.push([dot(v, at.x), dot(v, at.y), dot(v, at.z)]);
                }
                const z = points.map((q) => q[2]);
                const y = points.map((q) => q[1]);
                if (!near(Math.min(...z), 0) || !near(Math.max(...z), length)) return;
                if (!near(Math.max(...y), radius)) return;
                const flat = points.filter((q) => near(q[0], face)).map((q) => q[2]);
                const round = points.filter((q) => q[0] > face + 1e-5).map((q) => q[2]);
                if (flat.length && round.length) {
                    found = { flat: Math.min(...flat), round: Math.max(...round) };
                }
            });
            return found;
        }""",
        arg=[shaft["length"], shaft["diameter"] / 2, face, shaft["at"]],
    ).json_value()
    start = shaft["length"] - shaft["flat_length"]
    assert cut["flat"] == pytest.approx(start, abs=1e-5)
    assert cut["round"] == pytest.approx(start, abs=1e-5)


@pytest.mark.parametrize("width", [1440, 1024])
@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_screenshots_of_the_path(browser, server, scheme, width):
    """Primeira tela, erro e veredito, para conferir o desenho (web/screenshots)."""
    SHOTS.mkdir(exist_ok=True)
    page, _, problems = base.open_page(browser, server, scheme)
    page.set_viewport_size({"width": width, "height": 900})

    def shot(name):
        page.wait_for_timeout(700)
        path = SHOTS / f"percurso-depois-{name}-{scheme}-{width}.png"
        page.screenshot(path=str(path))
        assert path.stat().st_size > 20_000

    page.wait_for_function(
        """() => {
            const cards = [...document.querySelectorAll('.example')];
            return cards.length > 0 && cards.every((c) => c.dataset.drawn === 'true');
        }""",
        timeout=60_000,
    )
    shot("inicio")
    open_robot(page)
    slow(page, "**/api/verdict", 3)
    page.get_by_test_id("verdict-samples").fill("100")
    page.get_by_test_id("verdict-run").click()
    page.get_by_test_id("verdict-progress").wait_for()
    page.wait_for_timeout(700)
    shot("espera")
    page.get_by_test_id("verdict-table").wait_for(timeout=120_000)
    shot("veredito")
    page.get_by_test_id("tree-body-chassi").click()
    page.get_by_test_id("field-mass").fill("0.6")
    page.get_by_test_id("field-mass").press("Enter")
    page.get_by_test_id("error-panel").wait_for()
    shot("erro")
    open_robot(page, "crawler_tubulacao")
    shot("cano")
    assert problems == []
    page.context.close()


def test_side_columns_fold_and_a_step_opens_what_it_needs(page):
    open_robot(page)
    canvas = page.get_by_test_id("viewport")
    narrow = canvas.bounding_box()["width"]
    page.get_by_test_id("toggle-left").click()
    page.get_by_test_id("toggle-right").click()
    assert not page.get_by_test_id("palette").is_visible()
    assert not page.get_by_test_id("sim-panel").is_visible()
    assert canvas.bounding_box()["width"] > narrow + 500
    # Simular fica junto da vista 3D, com a duracao e o cenario da coluna recolhida.
    page.get_by_test_id("timeline-run").click()
    page.locator("[data-testid=step-simulacao][data-tone=ok]").wait_for(timeout=60_000)
    # A escolha vale para a proxima visita.
    page.reload()
    open_robot(page)
    assert not page.get_by_test_id("palette").is_visible()
    # A etapa abre a coluna e a secao fechadas, e mostra onde parou.
    page.get_by_test_id("toggle-right").click()
    page.get_by_test_id("mission-panel").locator("summary").click()
    assert not page.get_by_test_id("verdict-run").is_visible()
    page.get_by_test_id("toggle-right").click()
    step(page, "veredito").click()
    page.locator("[data-testid=verdict-run].revealed").wait_for()
    assert page.get_by_test_id("verdict-run").is_visible()
    assert not page.get_by_test_id("palette").is_visible()
