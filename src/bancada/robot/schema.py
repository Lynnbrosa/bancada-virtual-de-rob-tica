"""Descricao do robo (formato proprio, YAML ou JSON). Gera MJCF na Fase 1.

Fase 0 fixa so a forma do arquivo. Cotas de projeto sao texto com unidade
("120 mm"); numero solto e recusado. Massa e inercia de um corpo saem do
material e da geometria quando nao informadas (Fase 1).
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from bancada.cad.schema import PecaDoc
from bancada.core.quantity import quantity_of
from bancada.core.units import parse_dimensioned


def _dim(dimension: str):
    return BeforeValidator(lambda v: parse_dimensioned(v, dimension))


Length = Annotated[float, _dim("m")]
Angle = Annotated[float, _dim("rad")]
MassValue = Annotated[float, _dim("kg")]
Vec3Length = tuple[Length, Length, Length]
Vec3Angle = tuple[Angle, Angle, Angle]
DragCoefficient = quantity_of("dimensionless")
ReferenceArea = quantity_of("m^2")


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


class Solid(BaseModel):
    """Peca construida na oficina (Fase 6B): `piece` e o nome de uma peca em
    `Robot.pieces` ou do arquivo `<piece>.peca.yaml` ao lado do robo. Massa e
    inercia saem do solido exato e do material da peca; `Body.mass` fica vazio."""

    model_config = ConfigDict(extra="forbid")
    shape: Literal["solido"]
    piece: str = Field(pattern=r"^[a-z0-9][a-z0-9_]*$")


Geometry = Annotated[Box | Cylinder | Sphere | Mesh | Solid, Field(discriminator="shape")]


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    geometry: Geometry
    pose: Pose = Pose()
    # id de uma peca da categoria material (Fase 4). Na Fase 1, `mass` e obrigatoria
    # quando nao ha material.
    material: str | None = None
    mass: MassValue | None = None
    # Arrasto proprio do corpo em agua ou vento (physics/fluid.py). Numero fisico:
    # Quantity, com fonte e confianca. Sem eles vale a constante da forma e a area
    # projetada; corpo de malha ou solido da oficina nao tem constante e, em
    # cenario com fluido, exige drag_coefficient.
    drag_coefficient: DragCoefficient | None = None
    reference_area: ReferenceArea | None = None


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
    """Ligacao eletrica entre duas pontas, cada uma no formato "montagem.nome".

    `nome` e um pino da peca ("motor_de.M1") ou um terminal inteiro
    ("motor_de.power"). Ligar terminal com terminal quer dizer ligar os pinos dos
    dois em ordem direta; so a ligacao pino a pino consegue expressar uma inversao.
    O `id` e estavel: e por ele que a interface e a colaboracao enderecam o fio.
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    a: str = Field(pattern=r"^[^.]+\.[^.]+$")
    b: str = Field(pattern=r"^[^.]+\.[^.]+$")


class Robot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Versao 2 (Fase 6B): fio com id e ponta em pino. Documento da versao 1 e lido
    # e migrado em `_migrate` (so ganha os ids); `robot/wiring.py` troca fios de
    # terminal por fios de pino quando a biblioteca tem os pinos.
    schema_version: Literal[2] = 2
    name: str
    bodies: list[Body]
    joints: list[Joint] = []
    mounts: list[Mount] = []
    wires: list[Wire] = []
    # Pecas da oficina embutidas no documento, pelo nome (Fase 6B). O documento do
    # robo fica completo sozinho; a mesma peca pode ser usada por varios corpos.
    pieces: dict[str, PecaDoc] = {}
    # Referencia ao controlador (Fase 3). Vazio na Fase 1: comando em malha aberta.
    controller: str | None = None
    # Como a raiz se liga ao mundo. "free": junta livre (veiculo, robo com pernas).
    # "fixed": a raiz fica presa ao mundo, sem junta (braco de mesa parafusado).
    base: Literal["free", "fixed"] = "free"

    @model_validator(mode="before")
    @classmethod
    def _migrate(cls, data):
        """Versao 1 para 2, e ids para fios que chegam sem (a interface cria fio sem
        id). Os ids novos sao w1, w2... pulando os que ja existem."""
        if not isinstance(data, dict):
            return data
        version = data.get("schema_version", 1)
        if version not in (1, 2):
            return data
        wires = data.get("wires") or []
        if not all(isinstance(w, dict) for w in wires):
            return data
        used = {w["id"] for w in wires if "id" in w}
        fixed, n = [], 0
        for wire in wires:
            if "id" not in wire:
                n += 1
                while f"w{n}" in used:
                    n += 1
                wire = {"id": f"w{n}", **wire}
                used.add(wire["id"])
            fixed.append(wire)
        return {**data, "schema_version": 2, "wires": fixed}

    @model_validator(mode="after")
    def _wire_ids_are_unique(self) -> Robot:
        ids = [w.id for w in self.wires]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            raise ValueError(f"fios com id repetido: {', '.join(dup)}")
        return self
