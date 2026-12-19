"""Cenarios. Fase 0 fixa plano e rampa (o que a Fase 1 usa). Os demais tipos
(degraus, terreno procedural, cano, agua, varredura 3D) entram na Fase 7 como
novos membros da uniao, sem mudar os existentes."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from bancada.core.quantity import quantity_of
from bancada.core.units import parse_dimensioned
from bancada.robot.schema import Angle, Length

Friction = quantity_of("dimensionless")


class Plane(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["plane"]
    # Atrito e numero fisico do cenario: carrega fonte e confianca.
    friction: Friction


class Ramp(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["ramp"]
    angle: Angle
    length: Length
    width: Length
    friction: Friction


World = Annotated[Plane | Ramp, Field(discriminator="type")]


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    name: str
    world: World
    # Constante documentada: gravidade padrao 9.80665 m/s^2 (CGPM 1901).
    # Pode ser trocada por cenario (Lua, Marte), em texto com unidade.
    gravity: Annotated[float, BeforeValidator(lambda v: parse_dimensioned(v, "m/s^2"))] = Field(
        default="9.80665 m/s^2", validate_default=True
    )
    # Temperatura ambiente. Tambem e a temperatura de referencia das resistencias
    # de datasheet (os datasheets usados informam valores a 25 degC).
    ambient_temperature: Annotated[float, BeforeValidator(lambda v: parse_dimensioned(v, "K"))] = (
        Field(default="25 degC", validate_default=True)
    )
