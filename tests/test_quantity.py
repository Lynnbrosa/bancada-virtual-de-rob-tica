import pytest
from pydantic import BaseModel, ValidationError

from bancada.core import Quantity, quantity_of

DS = {"url": "https://example.com/x.pdf", "page": 2}


def test_datasheet_requires_url():
    with pytest.raises(ValidationError, match=r"source\.url"):
        Quantity(value=1, unit="V", source={"note": "sem url"}, confidence="datasheet")


def test_estimado_requires_note():
    with pytest.raises(ValidationError, match=r"source\.note"):
        Quantity(value=1, unit="V", source={}, confidence="estimado")


def test_medido_requires_note():
    with pytest.raises(ValidationError, match=r"source\.note"):
        Quantity(value=1, unit="V", source=DS, confidence="medido")


def test_unknown_unit_rejected():
    with pytest.raises(ValidationError):
        Quantity(value=1, unit="volts_inventados", source=DS, confidence="datasheet")


def test_si_value_is_derived():
    q = Quantity(value=500, unit="mA", source=DS, confidence="datasheet")
    assert q.si == pytest.approx(0.5)


def test_dimension_is_enforced():
    class M(BaseModel):
        torque: quantity_of("N*m")

    M(torque={"value": 10, "unit": "kgf*cm", "source": DS, "confidence": "datasheet"})
    with pytest.raises(ValidationError, match="dimensao"):
        M(torque={"value": 12, "unit": "V", "source": DS, "confidence": "datasheet"})


def test_negative_tolerance_rejected():
    with pytest.raises(ValidationError):
        Quantity(value=1, unit="V", source=DS, confidence="datasheet", tol_rel=-0.1)
