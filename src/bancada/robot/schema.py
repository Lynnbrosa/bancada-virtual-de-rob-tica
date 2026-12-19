"""Descricao do robo (formato proprio, YAML ou JSON). Gera MJCF na Fase 1.

Fase 0 fixa so a forma do arquivo. Cotas de projeto sao texto com unidade
("120 mm"); numero solto e recusado. Massa e inercia de um corpo saem do
material e da geometria quando nao informadas (Fase 1).
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from bancada.core.units import parse_dimensioned


def _dim(dimension: str):
    return BeforeValidator(lambda v: parse_dimensioned(v, dimension))


Length = Annotated[float, _dim("m")]
Angle = Annotated[float, _dim("rad")]
MassValue = Annotated[float, _dim("kg")]
Vec3Length = tuple[Length, Length, Length]
Vec3Angle = tuple[Angle, Angle, Angle]


class Pose(BaseModel):
    model_config = ConfigDict(extra="forbid")

    xyz: Vec3Length = (0.0, 0.0, 0.0)
    # Roll, pitch, yaw extrinsecos (mesma convencao do URDF).
    rpy: Vec3Angle = (0.0, 0.0, 0.0)


class Box(BaseModel):
    model_config = ConfigDict(extra="forbid")
    shape: Literal["box"]
    size: Vec3Length


class Cylinder(BaseModel):
    model_config = ConfigDict(extra="forbid")
    shape: Literal["cylinder"]
    radius: Length
    length: Length


class Sphere(BaseModel):
    model_config = ConfigDict(extra="forbid")
    shape: Literal["sphere"]
    radius: Length


class Mesh(BaseModel):
    model_config = ConfigDict(extra="forbid")
    shape: Literal["mesh"]
    # STL, OBJ ou STEP, relativo ao arquivo do robo.
    file: str
    # Unidade em que a malha foi exportada. STL nao guarda unidade.
    file_unit: Literal["mm", "cm", "m", "in"]


Geometry = Annotated[Box | Cylinder | Sphere | Mesh, Field(discriminator="shape")]


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    geometry: Geometry
    pose: Pose = Pose()
    # id de uma peca da categoria material (Fase 4). Na Fase 1, `mass` e obrigatoria
    # quando nao ha material.
    material: str | None = None
    mass: MassValue | None = None


class Joint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    type: Literal["fixed", "hinge", "slide", "ball", "free"]
    parent: str
    child: str
    pose: Pose = Pose()
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)


class Mount(BaseModel):
    """Uma peca da biblioteca montada num corpo. E daqui que saem BOM, custo e peso."""

    model_config = ConfigDict(extra="forbid")

    name: str
    part: str
    body: str
    pose: Pose = Pose()
    # Para atuadores: a junta que a peca aciona.
    drives_joint: str | None = None


class Wire(BaseModel):
    """Ligacao eletrica entre dois terminais, no formato "montagem.terminal"."""

    model_config = ConfigDict(extra="forbid")

    a: str = Field(pattern=r"^[^.]+\.[^.]+$")
    b: str = Field(pattern=r"^[^.]+\.[^.]+$")


class Robot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    name: str
    bodies: list[Body]
    joints: list[Joint] = []
    mounts: list[Mount] = []
    wires: list[Wire] = []
    # Referencia ao controlador (Fase 3). Vazio na Fase 1: comando em malha aberta.
    controller: str | None = None
