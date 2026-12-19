"""Lista de compras: fornecedores, duas moedas, pecas sem preco."""

import csv
import io
from datetime import date

import pytest

from bancada.export.shopping import shopping_list, to_csv, to_markdown
from bancada.parts.schema import Offer
from tests import vehicle


def _offer(supplier, price, currency, url=None):
    return Offer(
        supplier=supplier, price=price, currency=currency, url=url, checked_on=date(2026, 12, 18)
    )


@pytest.fixture
def library():
    """Pecas ficticias: motor com duas ofertas em reais (vale a mais barata), driver
    com oferta em dolar e link, bateria sem oferta nenhuma."""
    lib = dict(vehicle.library())
    motor = lib["teste.motor-ficticio"]
    lib[motor.id] = motor.model_copy(
        update={
            "offers": [
                _offer("Loja Teste", 50.0, "BRL"),
                _offer("Loja Barata", 42.5, "BRL", "https://example.com/motor"),
            ]
        }
    )
    driver = lib["teste.driver-ficticio"]
    lib[driver.id] = driver.model_copy(
        update={"offers": [_offer("Loja Fora", 12.25, "USD", "https://example.com/driver|x")]}
    )
    assert lib["teste.bateria-ficticia"].offers == []
    return lib


def test_shopping_list_groups_by_supplier_and_never_mixes_currencies(library):
    listing = shopping_list(vehicle.robot(), library)
    assert list(listing.by_supplier) == ["Loja Barata", "Loja Fora"]
    (motor,) = listing.by_supplier["Loja Barata"]
    assert (motor.quantity, motor.unit_price, motor.subtotal) == (4, 42.5, 170.0)
    (driver,) = listing.by_supplier["Loja Fora"]
    assert (driver.quantity, driver.currency, driver.subtotal) == (2, "USD", 24.5)
    assert listing.totals == {"BRL": 170.0, "USD": 24.5}
    assert listing.supplier_totals("Loja Fora") == {"USD": 24.5}
    (battery,) = listing.unpriced
    assert battery.part_id == "teste.bateria-ficticia" and battery.quantity == 1
    assert listing.structure[0][0] == "chassi"
    assert "caixa de 300 mm x 180 mm x 50 mm, 1000 g" in listing.structure[0][1]


def test_csv_has_one_row_per_part_and_blank_price_when_unknown(library):
    rows = list(csv.DictReader(io.StringIO(to_csv(shopping_list(vehicle.robot(), library)))))
    assert [r["peca"] for r in rows] == [
        "teste.motor-ficticio",
        "teste.driver-ficticio",
        "teste.bateria-ficticia",
    ]
    motor, driver, battery = rows
    assert motor["fornecedor"] == "Loja Barata" and motor["subtotal"] == "170.00"
    assert motor["link"] == "https://example.com/motor"
    assert motor["preco_conferido_em"] == "2026-12-18"
    assert driver["moeda"] == "USD" and driver["preco_unitario"] == "12.25"
    assert (
        battery["preco_unitario"] == "" and battery["moeda"] == "" and battery["fornecedor"] == ""
    )
    assert battery["quantidade"] == "1"
    # So as pecas com preco somam; por moeda.
    total = {}
    for row in rows:
        if row["subtotal"]:
            total[row["moeda"]] = total.get(row["moeda"], 0.0) + float(row["subtotal"])
    assert total == {"BRL": 170.0, "USD": 24.5}


def test_markdown_shows_totals_per_currency_and_the_unpriced_apart(library):
    text = to_markdown(shopping_list(vehicle.robot(), library))
    assert "# Lista de compras: teste_4rodas" in text
    assert "## Loja Barata" in text and "## Loja Fora" in text
    assert "[comprar](https://example.com/motor)" in text
    assert "Total em Loja Barata: 170.00 BRL" in text
    assert "- 170.00 BRL" in text and "- 24.50 USD" in text
    assert "não são convertidas" in text
    unpriced = text[text.index("## Peças sem preço") : text.index("## Estrutura")]
    assert "teste.bateria-ficticia" in unpriced and "BRL" not in unpriced
    assert "`roda_fl`: cilindro de raio 45 mm" in text
    # Nenhum total que junte moedas, e nenhum numero para a bateria.
    assert "194.50" not in text


def test_robot_with_nothing_priced_says_so():
    lib = dict(vehicle.library())
    motor = lib["teste.motor-ficticio"]
    lib[motor.id] = motor.model_copy(update={"offers": []})
    listing = shopping_list(vehicle.robot(), lib)
    assert listing.by_supplier == {} and listing.totals == {} and len(listing.unpriced) == 3
    text = to_markdown(listing)
    assert "Nenhuma peça deste robô tem oferta" in text and "## Total" not in text
