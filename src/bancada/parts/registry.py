"""Registro de todas as categorias de peca.

Uma categoria nova entra em tres lugares: a classe, esta lista e uma peca de
exemplo em tests/fixtures/parts/ (o teste cobra as tres).
"""

from __future__ import annotations

from typing import Annotated, Union, get_args

from pydantic import Field

from bancada.parts.actuators import BrushlessMotor, Esc, LinearActuator, Servo, StepperMotor
from bancada.parts.electronics import Microcontroller, SingleBoardComputer, VoltageRegulator
from bancada.parts.mechanics import (
    Bearing,
    Belt,
    Fastener,
    Gear,
    Gripper,
    Material,
    Pulley,
    StructuralProfile,
    Track,
    Wheel,
)
from bancada.parts.schema import Battery, DCGearMotor, MotorDriver, PartBase
from bancada.parts.sensors import Camera, CurrentSensor, Encoder, ForceSensor, Imu, RangeSensor

_MODELS: tuple[type[PartBase], ...] = (
    # atuadores
    DCGearMotor,
    BrushlessMotor,
    Servo,
    StepperMotor,
    LinearActuator,
    # energia e eletronica
    Battery,
    MotorDriver,
    Esc,
    VoltageRegulator,
    Microcontroller,
    SingleBoardComputer,
    # sensores
    Camera,
    Imu,
    RangeSensor,
    Encoder,
    CurrentSensor,
    ForceSensor,
    # mecanica
    Wheel,
    Track,
    Gripper,
    Bearing,
    Gear,
    Pulley,
    Belt,
    Fastener,
    StructuralProfile,
    Material,
)


def _category(model: type[PartBase]) -> str:
    return get_args(model.model_fields["category"].annotation)[0]


PART_MODELS: dict[str, type[PartBase]] = {_category(m): m for m in _MODELS}

Part = Annotated[Union[_MODELS], Field(discriminator="category")]  # noqa: UP007
