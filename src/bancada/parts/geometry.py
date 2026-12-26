"""Corpo, pontos de fixacao e pinos de uma peca (Fase 6B).

Tres blocos opcionais de PartBase:

- `model_3d`: de onde vem o modelo 3D do fabricante e sob qual licenca.
- `envelope`: o corpo de reserva, feito de primitivas com cotas da propria peca.
  E o que aparece na cena quando o modelo do fabricante nao foi baixado, e e o que
  o CI usa. Pertence a bancada (Apache-2.0).
- `mounts`: pontos de fixacao nomeados, onde outra peca encaixa.
- `pins`: pinos eletricos.

Referencial da peca: cada peca declara o seu em `frame` (texto). Todas as posicoes
abaixo sao nesse referencial. A regra da fonte vale aqui tambem: posicao e cota sao
Quantity ou Placement, ambos com fonte e confianca.
"""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from bancada.core.quantity import Confidence, Source, quantity_of
from bancada.core.units import check_dimension, to_si

Length = quantity_of("m")
Voltage = quantity_of("V")
Current = quantity_of("A")

Vec3 = tuple[float, float, float]


def _unit(v: Vec3, what: str) -> Vec3:
    n = math.sqrt(sum(c * c for c in v))
    if n < 1e-9:
        raise ValueError(f"{what} nao pode ser o vetor nulo")
    return (v[0] / n, v[1] / n, v[2] / n)


class Placement(BaseModel):
    """Um referencial dentro da peca: origem, eixo Z e, opcionalmente, eixo X.

    Um unico registro de fonte para a posicao e a orientacao, porque as duas saem
    do mesmo desenho ou da mesma medicao.
    """

    model_config = ConfigDict(extra="forbid")

    xyz: Vec3 = (0.0, 0.0, 0.0)
    unit: str = "mm"
    # Direcao do eixo Z do referencial (para onde o ponto "aponta": o eixo sai da
    # peca, a normal da face sai do material).
    axis: Vec3 = (0.0, 0.0, 1.0)
    # Direcao de referencia para o eixo X (onde fica o chanfro do eixo D, o primeiro
    # furo do circulo). Projetada no plano perpendicular a `axis`.
    ref: Vec3 | None = None
    source: Source
    confidence: Confidence

    @model_validator(mode="after")
    def _check(self) -> Placement:
        check_dimension(self.unit, "m")
        if self.confidence is Confidence.DATASHEET and not self.source.url:
            raise ValueError("confidence=datasheet exige source.url")
        if self.confidence in (Confidence.MEDIDO, Confidence.ESTIMADO) and not self.source.note:
            raise ValueError(f"confidence={self.confidence.value} exige source.note")
        z = _unit(self.axis, "axis")
        if self.ref is not None:
            r = _unit(self.ref, "ref")
            if abs(sum(a * b for a, b in zip(z, r, strict=True))) > 1 - 1e-6:
                raise ValueError("ref nao pode ser paralelo a axis")
        return self

    @property
    def xyz_si(self) -> Vec3:
        return tuple(to_si(c, self.unit)[0] for c in self.xyz)  # type: ignore[return-value]

    def rotation(self) -> tuple[Vec3, Vec3, Vec3]:
        """Colunas X, Y, Z do referencial, ortonormais e de mao direita.

        Gram-Schmidt: Z e `axis` normalizado; X e `ref` menos sua projecao em Z,
        normalizado; Y = Z x X. Sem `ref`, X e escolhido de forma deterministica
        (o eixo do mundo menos alinhado com Z).
        """
        z = _unit(self.axis, "axis")
        if self.ref is not None:
            r = self.ref
        else:
            k = min(range(3), key=lambda i: abs(z[i]))
            r = tuple(1.0 if i == k else 0.0 for i in range(3))
        d = sum(a * b for a, b in zip(r, z, strict=True))
        x = _unit(tuple(a - d * b for a, b in zip(r, z, strict=True)), "ref")  # type: ignore[arg-type]
        y = (
            z[1] * x[2] - z[2] * x[1],
            z[2] * x[0] - z[0] * x[2],
            z[0] * x[1] - z[1] * x[0],
        )
        return x, y, z


class PartModel(BaseModel):
    """Modelo 3D do fabricante. O arquivo so entra no repo se `redistributable`."""

    model_config = ConfigDict(extra="forbid")

    source_url: str
    # Quando `source_url` e um ZIP: o arquivo dentro dele.
    source_member: str | None = None
    # Identificador SPDX, ou "nao_declarada" quando o fabricante nao diz.
    license: str
    redistributable: bool
    # Soma do arquivo baixado de `source_url`; conferida a cada download.
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    # Caminho no repo, relativo ao arquivo da peca. So para modelo redistribuivel.
    file: str | None = None
    file_unit: Literal["mm", "cm", "m", "in"] = "mm"
    # O referencial da peca escrito nas coordenadas do arquivo: onde, no arquivo,
    # ficam a origem e os eixos declarados em `frame`.
    placement: Placement | None = None

    @model_validator(mode="after")
    def _license_rules(self) -> PartModel:
        if self.file is not None and not self.redistributable:
            raise ValueError(
                "model.file so pode existir quando redistributable=true: modelo sem "
                "licenca de redistribuicao fica fora do repo (so o link)"
            )
        if self.redistributable and self.license == "nao_declarada":
            raise ValueError("redistributable=true exige uma licenca declarada")
        return self


class EnvelopeBox(BaseModel):
    model_config = ConfigDict(extra="forbid")
    shape: Literal["box"]
    name: str | None = None
    # Tamanho ao longo de X, Y e Z do referencial `at`; a caixa e centrada em X e Y
    # e cresce em +Z a partir da origem de `at`.
    size_x: Length
    size_y: Length
    size_z: Length
    at: Placement


class EnvelopeCylinder(BaseModel):
    model_config = ConfigDict(extra="forbid")
    shape: Literal["cylinder"]
    name: str | None = None
    diameter: Length
    # O cilindro cresce em +Z a partir da origem de `at`.
    length: Length
    at: Placement
    # Eixo D: distancia da face do chanfro ate o lado oposto do eixo. O chanfro fica
    # do lado +X do referencial `at`.
    flat: Length | None = None
    # Comprimento do chanfro, medido a partir da ponta do eixo. Sem ele, o chanfro
    # ocupa o eixo inteiro.
    flat_length: Length | None = None


EnvelopeShape = Annotated[EnvelopeBox | EnvelopeCylinder, Field(discriminator="shape")]


def envelope_center(shapes: list[EnvelopeBox | EnvelopeCylinder]) -> Vec3:
    """Centro de massa do corpo de reserva, no referencial da peca, em metros.

    Media dos centros das formas ponderada pelo volume: supoe densidade uniforme,
    porque a peca nao informa onde fica o centro de massa. Num motorredutor, com caixa
    de metal e encoder leve, o centro real fica um pouco mais perto da flange. Sem
    envelope, a origem da peca.
    """
    total, center = 0.0, [0.0, 0.0, 0.0]
    for s in shapes:
        if isinstance(s, EnvelopeBox):
            volume, height = s.size_x.si * s.size_y.si * s.size_z.si, s.size_z.si
        else:
            volume, height = math.pi * s.diameter.si**2 / 4 * s.length.si, s.length.si
        # As duas formas crescem em +Z a partir da origem de `at`.
        z = s.at.rotation()[2]
        for i in range(3):
            center[i] += volume * (s.at.xyz_si[i] + z[i] * height / 2)
        total += volume
    if total == 0.0:
        return (0.0, 0.0, 0.0)
    return (center[0] / total, center[1] / total, center[2] / total)


class MountType(StrEnum):
    EIXO_D = "eixo_d"
    FURO_D = "furo_d"
    CIRCULO_DE_FUROS = "circulo_de_furos"
    FACE = "face"


class MountPoint(BaseModel):
    """Ponto de fixacao: onde outra peca encaixa.

    Convencao do referencial: Z aponta para fora da peca (o eixo sai, a normal da
    face sai do material). Duas pecas encaixadas ficam com os Z opostos e os X
    alinhados.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_]*$")
    type: MountType
    at: Placement
    # eixo_d e furo_d
    diameter: Length | None = None
    flat: Length | None = None
    length: Length | None = None
    # eixo_d: comprimento do chanfro a partir da ponta (sem ele, o eixo inteiro).
    flat_length: Length | None = None
    # circulo_de_furos: o primeiro furo fica em +X do referencial `at`.
    count: int | None = Field(default=None, ge=1)
    circle_diameter: Length | None = None
    # roscado: furo com rosca na peca; passante: furo liso para o parafuso atravessar.
    hole: Literal["roscado", "passante"] | None = None
    thread: str | None = Field(default=None, pattern=r"^M\d+(\.\d+)?$")
    hole_diameter: Length | None = None
    max_depth: Length | None = None

    @model_validator(mode="after")
    def _fields_for_type(self) -> MountPoint:
        if self.type in (MountType.EIXO_D, MountType.FURO_D):
            if self.diameter is None:
                raise ValueError(f"ponto '{self.name}': {self.type.value} exige diameter")
        elif self.type is MountType.CIRCULO_DE_FUROS:
            missing = [
                k
                for k in ("count", "circle_diameter", "hole", "thread")
                if getattr(self, k) is None
            ]
            if missing:
                raise ValueError(
                    f"ponto '{self.name}': circulo_de_furos exige {', '.join(missing)}"
                )
        return self


class PinRole(StrEnum):
    ALIMENTACAO = "alimentacao"
    TERRA = "terra"
    MOTOR = "motor"
    PWM = "pwm"
    ENCODER = "encoder"
    I2C = "i2c"
    SINAL = "sinal"


class PinDirection(StrEnum):
    ENTRADA = "entrada"
    SAIDA = "saida"
    BIDIRECIONAL = "bidirecional"
    PASSIVO = "passivo"


class Pin(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_+\-]*$")
    # Agrupa pinos no terminal que a compilacao le (power, m1, vin, out...).
    terminal: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9_]*$")
    role: PinRole
    direction: PinDirection
    # Faixa de tensao que o pino aceita (entrada) ou entrega (saida), em relacao ao
    # terra da peca. Obrigatoria para tudo que nao e terra.
    voltage_min: Voltage | None = None
    voltage_max: Voltage | None = None
    max_current: Current | None = None
    # Pino que precisa estar ligado para a peca funcionar.
    required: bool = False

    @model_validator(mode="after")
    def _voltage_range(self) -> Pin:
        if self.role is not PinRole.TERRA and (
            self.voltage_min is None or self.voltage_max is None
        ):
            raise ValueError(f"pino '{self.name}': informe voltage_min e voltage_max")
        if (
            self.voltage_min is not None
            and self.voltage_max is not None
            and self.voltage_min.si > self.voltage_max.si
        ):
            raise ValueError(f"pino '{self.name}': voltage_min maior que voltage_max")
        return self


def unique_names(items: list, what: str) -> None:
    names = [i.name for i in items]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"{what} com nome repetido: {', '.join(dup)}")
