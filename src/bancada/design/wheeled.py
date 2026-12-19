"""Gerador parametrico de robo de rodas: de poucas cotas para a descricao completa.

E o ponto de partida do editor ("novo robo de rodas") e o espaco de busca do
design generativo (Fase 6): quem varia sao as cotas e os ids das pecas; corpos,
juntas, montagens e fios saem daqui sempre do mesmo jeito.

Convencao (a mesma de examples/robo_4_rodas): x para a frente, z para cima,
z = 0 no chao. O centro do chassi fica na altura dos eixos.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from bancada.parts.schema import Battery, DCGearMotor, MotorDriver, PartBase
from bancada.robot.schema import Length, MassValue, Robot


class WheeledSpec(BaseModel):
    """Cotas de projeto de um robo de rodas com um motor por roda. Cotas sao
    escolhas de quem projeta (texto com unidade), nao numeros fisicos com fonte."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    wheels: Literal[4, 6] = 4
    chassis_length: Length
    chassis_width: Length
    chassis_height: Length
    chassis_mass: MassValue
    wheel_radius: Length
    wheel_width: Length
    wheel_mass: MassValue
    # Distancia entre o primeiro e o ultimo eixo, e entre os centros das rodas
    # esquerda e direita.
    wheelbase: Length
    track: Length
    motor: str
    driver: str
    battery: str

    @model_validator(mode="after")
    def _geometry_is_buildable(self) -> WheeledSpec:
        for name in (
            "chassis_length",
            "chassis_width",
            "chassis_height",
            "chassis_mass",
            "wheel_radius",
            "wheel_width",
            "wheel_mass",
            "wheelbase",
            "track",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} tem que ser maior que zero")
        if self.wheel_radius <= self.chassis_height / 2:
            raise ValueError(
                "o chassi encosta no chão: wheel_radius tem que ser maior que "
                "metade de chassis_height (o centro do chassi fica na altura dos eixos)"
            )
        if self.track - self.wheel_width <= self.chassis_width:
            raise ValueError(
                "as rodas entram no chassi: track menos wheel_width tem que ser maior "
                "que chassis_width"
            )
        axle_gap = self.wheelbase / (self.wheels // 2 - 1)
        if axle_gap <= 2 * self.wheel_radius:
            raise ValueError(
                "as rodas se tocam: a distância entre eixos vizinhos tem que ser maior "
                "que o diâmetro da roda"
            )
        return self

    @property
    def ground_clearance(self) -> float:
        return self.wheel_radius - self.chassis_height / 2


class DesignError(ValueError):
    pass


def _m(value: float) -> str:
    return f"{value:.6g} m"


def _kg(value: float) -> str:
    return f"{value:.6g} kg"


def _typed(library: dict[str, PartBase], part_id: str, kind: type, what: str) -> PartBase:
    part = library.get(part_id)
    if part is None:
        raise DesignError(f"{what}: a peça '{part_id}' não está na biblioteca")
    if not isinstance(part, kind):
        raise DesignError(f"{what}: a peça '{part_id}' é da categoria {part.category}")
    return part


def wheeled_robot(spec: WheeledSpec, library: dict[str, PartBase]) -> dict:
    """A descricao do robo no formato de arquivo (cotas em texto com unidade).

    Um driver para cada `channels` motores, na ordem dos eixos; todos os drivers
    na mesma bateria. O resultado valida como Robot.
    """
    _typed(library, spec.motor, DCGearMotor, "motor")
    driver = _typed(library, spec.driver, MotorDriver, "driver")
    _typed(library, spec.battery, Battery, "bateria")

    axles = spec.wheels // 2
    r, half_track = spec.wheel_radius, spec.track / 2
    xs = [spec.wheelbase / 2 - i * spec.wheelbase / (axles - 1) for i in range(axles)]
    # Motor entre o centro e a lateral do chassi, alinhado com o eixo da roda.
    motor_y = spec.chassis_width / 4
    top = r + spec.chassis_height / 2

    bodies = [
        {
            "name": "chassi",
            "geometry": {
                "shape": "box",
                "size": [_m(spec.chassis_length), _m(spec.chassis_width), _m(spec.chassis_height)],
            },
            "pose": {"xyz": [_m(0), _m(0), _m(r)]},
            "mass": _kg(spec.chassis_mass),
        }
    ]
    joints, motors, wires = [], [], []
    for i, x in enumerate(xs, start=1):
        for side, sign in (("e", 1.0), ("d", -1.0)):
            tag = f"{i}{side}"
            bodies.append(
                {
                    "name": f"roda_{tag}",
                    "geometry": {
                        "shape": "cylinder",
                        "radius": _m(r),
                        "length": _m(spec.wheel_width),
                    },
                    # Cilindro tem eixo em z: -90 graus em x leva o eixo para +y, e
                    # velocidade positiva da junta passa a ser rodar para a frente.
                    "pose": {
                        "xyz": [_m(x), _m(sign * half_track), _m(r)],
                        "rpy": ["-90 deg", "0 deg", "0 deg"],
                    },
                    "mass": _kg(spec.wheel_mass),
                }
            )
            joints.append(
                {
                    "name": f"eixo_{tag}",
                    "type": "hinge",
                    "parent": "chassi",
                    "child": f"roda_{tag}",
                    "axis": [0, 0, 1],
                }
            )
            motors.append(
                {
                    "name": f"motor_{tag}",
                    "part": spec.motor,
                    "body": "chassi",
                    "pose": {"xyz": [_m(x), _m(sign * motor_y), _m(r)]},
                    "drives_joint": f"eixo_{tag}",
                }
            )

    mounts = [
        {
            "name": "bateria",
            "part": spec.battery,
            "body": "chassi",
            "pose": {"xyz": [_m(0), _m(0), _m(r)]},
        }
    ]
    n_drivers = math.ceil(len(motors) / driver.channels)
    for d in range(n_drivers):
        # Drivers em cima do chassi, espalhados ao longo do comprimento.
        x = spec.chassis_length * ((d + 0.5) / n_drivers - 0.5) * -0.6
        mounts.append(
            {
                "name": f"driver_{d + 1}",
                "part": spec.driver,
                "body": "chassi",
                "pose": {"xyz": [_m(x), _m(0), _m(top)]},
            }
        )
        wires.append({"a": f"driver_{d + 1}.vin", "b": "bateria.out"})
    for k, motor in enumerate(motors):
        d, channel = divmod(k, driver.channels)
        wires.append({"a": f"{motor['name']}.power", "b": f"driver_{d + 1}.m{channel + 1}"})
    mounts += motors

    doc = {"name": spec.name, "bodies": bodies, "joints": joints, "mounts": mounts, "wires": wires}
    Robot.model_validate(doc)
    return doc
