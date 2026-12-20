"""Avaliador de expressoes com unidade da oficina. Nao depende do extra `cad`."""

import math

import pytest

from bancada.cad.expr import (
    ExprError,
    Value,
    check_param_name,
    evaluate,
    expect,
    format_value,
    names_in,
    resolve_params,
)

MM = 1e-3


def test_length_units_to_si():
    assert evaluate("3 mm").si == pytest.approx(0.003)
    assert evaluate("3mm").si == pytest.approx(0.003)
    assert evaluate("2.5 cm").si == pytest.approx(0.025)
    assert evaluate("1 m").si == pytest.approx(1.0)
    assert evaluate("1 in").si == pytest.approx(0.0254)
    assert evaluate("1e3 um").si == pytest.approx(0.001)
    assert evaluate("3 mm").kind == "comprimento"


def test_angle_units_to_si():
    assert evaluate("90 deg").si == pytest.approx(math.pi / 2)
    assert evaluate("180 graus").si == pytest.approx(math.pi)
    assert evaluate("0.5 rad").si == pytest.approx(0.5)
    assert evaluate("90 deg").kind == "angulo"


def test_example_from_the_task():
    params = {"espessura": Value(0.004, length=1)}
    v = evaluate("espessura * 2 + 3 mm", params)
    assert v.kind == "comprimento"
    assert v.si == pytest.approx(0.011)


def test_precedence_and_parentheses():
    assert evaluate("2 + 3 * 4").si == pytest.approx(14.0)
    assert evaluate("(2 + 3) * 4").si == pytest.approx(20.0)
    assert evaluate("10 mm - 2 mm * 3").si == pytest.approx(4 * MM)
    assert evaluate("(10 mm - 2 mm) * 3").si == pytest.approx(24 * MM)
    assert evaluate("12 mm / 4 / 3").si == pytest.approx(1 * MM)
    assert evaluate("-(2 mm) + 5 mm").si == pytest.approx(3 * MM)
    assert evaluate("- 2 * - 3").si == pytest.approx(6.0)


def test_dimension_algebra():
    ratio = evaluate("10 mm / 4 mm")
    assert ratio.kind == "numero"
    assert ratio.si == pytest.approx(2.5)
    area = evaluate("2 mm * 3 mm")
    assert area.kind == "composta"
    assert (area.length, area.angle) == (2, 0)
    assert evaluate("2 mm * 3 mm / 1 mm").kind == "comprimento"


def test_adding_length_to_bare_number_is_refused():
    with pytest.raises(ExprError, match="somar comprimento com número puro"):
        evaluate("3 mm + 2")
    with pytest.raises(ExprError, match="subtrair número puro com comprimento"):
        evaluate("2 - 3 mm")


def test_adding_angle_to_bare_number_is_refused():
    # No pint o radiano e adimensional e isto passaria; aqui nao passa.
    with pytest.raises(ExprError, match="ângulo"):
        evaluate("90 deg + 1")
    with pytest.raises(ExprError, match="comprimento com ângulo"):
        evaluate("3 mm + 10 deg")


def test_unknown_name():
    with pytest.raises(ExprError, match="nome desconhecido 'altura'"):
        evaluate("altura * 2", {"largura": Value(0.01, length=1)})


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("sqrt(4)", "chamada de função"),
        ("abs(-3 mm)", "chamada de função"),
        ("largura.real", "atributo"),
        ("(3).real", "atributo"),
        ("largura[0]", "índice"),
        ("2 ** 3", "potência"),
        ("__import__('os')", "não permitido"),
        ("_x + 1", "nome não permitido"),
        ("'texto'", "caractere não permitido"),
        ("3; 4", "caractere não permitido"),
        ("3 if 1 else 2", "condicional"),
        ("3 > 2", "caractere não permitido"),
        ("3 % 2", "caractere não permitido"),
        ("lambda: 3", "caractere não permitido"),
        ("True", "só números"),
        ("3,5 mm", "ponto decimal"),
        ("3 mm 4", "sintaxe"),
        ("2 largura", "sintaxe"),
        ("(3 mm", "sintaxe"),
        ("", "vazia"),
        ("largura mm", "só pode vir logo depois de um número"),
        ("3 / (2 - 2)", "divisão por zero"),
    ],
)
def test_forbidden_constructs(text, message):
    with pytest.raises(ExprError, match=message):
        evaluate(text, {"largura": Value(0.01, length=1)})


def test_function_call_does_not_run_anything(tmp_path):
    marker = tmp_path / "executou"
    with pytest.raises(ExprError):
        evaluate(f"open('{marker.as_posix()}', 'w')")
    assert not marker.exists()


def test_too_long_is_refused():
    with pytest.raises(ExprError, match="longa demais"):
        evaluate("1 + " * 100 + "1")


def test_expect_checks_dimension():
    assert expect(evaluate("3 mm"), "comprimento", "distance") == pytest.approx(0.003)
    with pytest.raises(ExprError, match="distance: esperava comprimento e veio número puro"):
        expect(evaluate("3"), "comprimento", "distance")
    with pytest.raises(ExprError, match="esperava ângulo"):
        expect(evaluate("3 mm"), "angulo", "angle")


def test_format_value():
    assert format_value(evaluate("0.045 m")) == "45 mm"
    assert format_value(evaluate("1.5708 rad")).endswith("graus")
    assert format_value(evaluate("6")) == "6"


def test_resolve_params_in_any_order():
    values = resolve_params(
        {"total": "largura + 2 * aba", "largura": "45 mm", "aba": "5 mm", "n": 6}
    )
    assert values["total"].si == pytest.approx(0.055)
    assert values["n"].kind == "numero"
    assert values["n"].si == 6.0


def test_resolve_params_cycle():
    with pytest.raises(ExprError, match="ciclo: a -> b -> a"):
        resolve_params({"a": "b + 1 mm", "b": "a"})


def test_resolve_params_error_names_the_param():
    with pytest.raises(ExprError, match=r"parâmetro 'aba': .*nome desconhecido 'larg'"):
        resolve_params({"aba": "larg / 2"})


@pytest.mark.parametrize("name", ["m", "mm", "deg", "in", "lambda", "9x", "_x", "é", "a-b", "True"])
def test_bad_param_names(name):
    with pytest.raises(ExprError):
        check_param_name(name)


def test_names_in():
    assert names_in("largura * 2 + 3 mm - aba") == ["largura", "aba"]
