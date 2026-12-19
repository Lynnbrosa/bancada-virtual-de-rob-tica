import math

import pytest

from bancada.core import DimensionError, parse_dimensioned, to_si


def test_rpm_to_rad_per_s():
    # 1 rpm = 2*pi/60 rad/s (definicao).
    value, _ = to_si(60, "rpm")
    assert value == pytest.approx(2 * math.pi)


def test_kgf_cm_to_newton_meter():
    # 1 kgf = 9.80665 N (definicao, CGPM 1901); 1 cm = 0.01 m.
    value, _ = to_si(10, "kgf*cm")
    assert value == pytest.approx(10 * 9.80665 * 0.01)


def test_mah_to_coulomb():
    # 1 mAh = 1e-3 A * 3600 s = 3.6 C.
    value, _ = to_si(2200, "mA*h")
    assert value == pytest.approx(2200 * 3.6)


def test_celsius_becomes_absolute_kelvin():
    value, _ = to_si(25, "degC")
    assert value == pytest.approx(298.15)


def test_parse_dimensioned_converts():
    assert parse_dimensioned("120 mm", "m") == pytest.approx(0.12)
    assert parse_dimensioned("30 deg", "rad") == pytest.approx(math.pi / 6)


def test_parse_dimensioned_rejects_bare_number():
    with pytest.raises(DimensionError):
        parse_dimensioned(120, "m")
    with pytest.raises(DimensionError):
        parse_dimensioned("120", "m")


def test_parse_dimensioned_rejects_wrong_dimension():
    with pytest.raises(DimensionError):
        parse_dimensioned("120 kg", "m")
