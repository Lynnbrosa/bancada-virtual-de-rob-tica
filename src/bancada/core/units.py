"""Unidades. Entrada em qualquer unidade (pint); dentro do software, sempre SI base.

Regra: nenhum modulo de simulacao recebe numero com unidade que nao seja SI base.
A conversao acontece uma vez, na borda (leitura de arquivo), e fica registrada.
"""

from __future__ import annotations

from functools import lru_cache

import pint

# Um unico registro para o processo todo. Quantidades de registros diferentes
# nao se misturam no pint, entao ninguem cria outro.
# autoconvert_offset_to_baseunit: deixa "25 degC" virar kelvin absoluto na leitura
# de texto, em vez de o pint recusar a multiplicacao 25 * degC.
ureg = pint.UnitRegistry(autoconvert_offset_to_baseunit=True)


class DimensionError(ValueError):
    """A unidade informada nao tem a dimensao fisica que o campo exige."""


def _unit(unit: str) -> pint.Unit:
    """ureg.Unit com erro do pint traduzido para DimensionError (um ValueError),
    para que o pydantic reporte como erro de validacao do arquivo."""
    try:
        return ureg.Unit(unit)
    except (pint.errors.PintError, AttributeError, TypeError) as exc:
        raise DimensionError(f"unidade desconhecida: '{unit}' ({exc})") from exc


def _quantity(value: float | str, unit: str | None = None) -> pint.Quantity:
    try:
        return ureg.Quantity(value, unit) if unit is not None else ureg.Quantity(value)
    except (pint.errors.PintError, AttributeError, TypeError) as exc:
        raise DimensionError(f"nao consegui ler '{value} {unit or ''}' ({exc})") from exc


# O mesmo par volta milhares de vezes quando se compila uma copia do robo por sorteio
# (verdict/crowd.py), e a conta do pint domina o tempo. O resultado guardado e o proprio
# resultado do pint, entao nenhum numero muda.
@lru_cache(maxsize=65536)
def to_si(value: float, unit: str) -> tuple[float, str]:
    """Converte (valor, unidade) para SI base. Devolve (valor_si, unidade_si).

    Exemplo: (12, "kgf*cm") -> (1.1768, "kilogram * meter ** 2 / second ** 2").
    Temperaturas com offset (degC) viram kelvin absoluto.
    """
    q = _quantity(value, unit).to_base_units()
    return float(q.magnitude), str(q.units)


def convert(value: float, unit: str, to_unit: str) -> float:
    """Converte para uma unidade dada (to_si converte para SI base). Serve para
    mostrar um valor na unidade de referencia do campo, por exemplo em volts."""
    try:
        return float(_quantity(value, unit).to(_unit(to_unit)).magnitude)
    except pint.errors.PintError as exc:
        raise DimensionError(f"nao consegui converter '{unit}' para '{to_unit}' ({exc})") from exc


def check_dimension(unit: str, dimension: str) -> None:
    """Levanta DimensionError se `unit` nao tiver a dimensao `dimension`.

    `dimension` e uma unidade de referencia, por exemplo "N*m" para torque
    ou "ohm" para resistencia. Comparar com unidade de referencia e mais
    legivel num schema do que a notacao "[mass] * [length] ** 2 / [time] ** 2".
    """
    got = _unit(unit).dimensionality
    want = _unit(dimension).dimensionality
    if got != want:
        raise DimensionError(
            f"unidade '{unit}' tem dimensao {got}, mas o campo exige {want} (ex.: {dimension})"
        )


def parse_dimensioned(text: str | float | int, dimension: str) -> float:
    """Le uma cota de projeto como "120 mm" e devolve o valor em SI base.

    Usado para numeros que sao escolha de projeto (comprimento de um braco,
    angulo de uma rampa), que nao tem datasheet. Numero sem unidade e recusado:
    um "120" solto e a origem classica de erro de 1000x.
    """
    if isinstance(text, int | float):
        raise DimensionError(f"valor {text!r} sem unidade; escreva por exemplo '{text} mm'")
    q = _quantity(text)
    if q.dimensionless and _unit(dimension).dimensionality != q.dimensionality:
        raise DimensionError(f"valor '{text}' sem unidade; o campo exige {dimension}")
    check_dimension(str(q.units), dimension)
    return float(q.to_base_units().magnitude)
