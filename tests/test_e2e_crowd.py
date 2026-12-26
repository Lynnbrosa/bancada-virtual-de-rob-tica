"""A Multidao na tela: soltar as copias, ve-las correr e ler o resultado, no navegador de
verdade e com o servidor de verdade. Com BANCADA_E2E=1, como test_e2e.py. Sem GPU a corrida
sai em CPU, por isso poucas copias."""

from __future__ import annotations

import pytest

from bancada.physics.batch import gpu_available
from tests import test_e2e as base

browser = base.browser
server = base.server
pytestmark = base.pytestmark
COPIES = "1024" if gpu_available() else "64"


@pytest.fixture
def page(browser, server, request):
    scheme = getattr(request, "param", "light")
    page, outside, problems = base.open_page(browser, server, scheme, query="/?e2e")
    page.get_by_test_id("open-project").select_option("robo_4_rodas")
    page.get_by_test_id("view-tab-multidao").click()
    yield page
    page.context.close()
    assert outside == [] and problems == []


def finished(page):
    page.wait_for_function(
        "document.querySelector('[data-testid=crowd]').dataset.status === 'ended'", timeout=120_000
    )
    page.get_by_test_id("crowd-share").wait_for()


def share(page) -> float:
    return base.number(page, "crowd-share")


def choose(page, copies: str, angle: str):
    page.get_by_test_id("crowd-worlds").select_option(copies)
    page.get_by_test_id("crowd-angle").fill(angle)


@pytest.mark.parametrize("page", ["light", "dark"], indirect=True)
def test_crowd_runs_and_tells_what_decided(page, request):
    choose(page, COPIES, "33")
    page.get_by_test_id("crowd-start").click()
    finished(page)
    assert 0.4 < share(page) < 0.9
    assert int(page.get_by_test_id("crowd").get_attribute("data-frames")) >= 170
    assert "atrito" in page.get_by_test_id("crowd-causes").inner_text().lower()
    assert page.get_by_test_id("crowd-analytic").is_visible()
    assert 15 < base.number(page, "crowd-safe-angle") < 33
    page.wait_for_timeout(1500)
    scheme = request.node.callspec.params["page"]
    page.screenshot(path=base.SHOTS / f"multidao-{scheme}-1440.png")


def test_gentle_slope_everyone_arrives_and_tab_change_is_safe(page):
    choose(page, "64", "10")
    page.get_by_test_id("crowd-start").click()
    page.get_by_test_id("view-tab-3d").click()
    page.get_by_test_id("view-tab-multidao").click()
    finished(page)
    assert share(page) == 1.0
    # Soltar de novo, mais ingreme, troca o resultado inteiro.
    choose(page, "64", "45")
    page.get_by_test_id("crowd-start").click()
    page.wait_for_function(
        "document.querySelector('[data-testid=crowd]').dataset.status !== 'ended'"
    )
    finished(page)
    assert share(page) < 0.1
