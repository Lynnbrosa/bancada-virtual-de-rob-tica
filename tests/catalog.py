"""Biblioteca ficticia com escolha: a dos testes (tests/fixtures/parts) mais dois
motores e um driver, tambem ficticios. Usada pelo otimizador e pelo copiloto."""

from __future__ import annotations

from tests import vehicle


def library():
    """A biblioteca ficticia dos testes mais dois motores e um driver, tambem
    ficticios: mesma tensao, pontos de datasheet e precos diferentes."""
    lib = dict(vehicle.library())
    base = lib["teste.motor-ficticio"]

    def motor(part_id: str, speed_rpm: float, torque_kgf_cm: float, price: float):
        return base.model_copy(
            update={
                "id": part_id,
                "model": part_id,
                "no_load_speed": base.no_load_speed.model_copy(update={"value": speed_rpm}),
                "stall_torque": base.stall_torque.model_copy(update={"value": torque_kgf_cm}),
                "offers": [base.offers[0].model_copy(update={"price": price})],
            }
        )

    lib["teste.motor-rapido"] = motor("teste.motor-rapido", 300, 4, 40.0)
    lib["teste.motor-forte"] = motor("teste.motor-forte", 60, 30, 90.0)
    # Driver e bateria ficticios nao tem preco no arquivo: sem preco em todas as
    # pecas o custo total nao e comparavel.
    offer = base.offers[0]
    battery = lib["teste.bateria-ficticia"]
    lib[battery.id] = battery.model_copy(
        update={"offers": [offer.model_copy(update={"price": 120.0})]}
    )
    driver = lib["teste.driver-ficticio"]
    lib["teste.driver-forte"] = driver.model_copy(
        update={
            "id": "teste.driver-forte",
            "offers": [offer.model_copy(update={"price": 35.0})],
            "peak_current": driver.peak_current.model_copy(update={"value": 10}),
            "continuous_current": driver.continuous_current.model_copy(update={"value": 6}),
        }
    )
    return lib
