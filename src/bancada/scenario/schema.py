"""Cenarios. Fase 0 fixa plano e rampa (o que a Fase 1 usa). Os demais tipos
(degraus, terreno procedural, cano, agua, vento, areia e lama, objetos soltos,
varredura 3D) entraram na Fase 7 como novos membros da uniao, sem mudar os
existentes.

Regras dos membros novos:
- Todo mundo tem `friction` (o atrito do piso) no primeiro nivel: o Monte Carlo,
  o relatorio e a calibracao leem `scenario.world.friction` sem olhar o tipo.
- Numero fisico (atrito, densidade, viscosidade, massa, coeficiente de arrasto)
  e Quantity, com fonte e confianca. Cota de projeto do cenario (altura do
  degrau, diametro do cano, nivel da agua, velocidade do vento) e texto com
  unidade, como o angulo e o comprimento da rampa.
- Todo mundo novo aceita `objects` (corpos soltos) e os fluidos opcionais
  `water` e `wind` (por exemplo um cano alagado). Os tipos "water" e "wind" sao
  o piso plano com o fluido.

Como cada mundo vira MJCF: scenario/worlds.py. Forcas de fluido: physics/fluid.py.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from bancada.core.quantity import quantity_of
from bancada.core.units import parse_dimensioned
from bancada.robot.schema import Angle, Box, Cylinder, Length, Pose, Sphere

Friction = quantity_of("dimensionless")
Density = quantity_of("kg/m^3")
Viscosity = quantity_of("Pa*s")
MassQuantity = quantity_of("kg")
LengthQuantity = quantity_of("m")
AreaQuantity = quantity_of("m^2")
DragCoefficient = quantity_of("dimensionless")

Velocity = Annotated[float, BeforeValidator(lambda v: parse_dimensioned(v, "m/s"))]
Vec3Velocity = tuple[Velocity, Velocity, Velocity]
ShapeName = Literal["sphere", "box", "cylinder", "mesh"]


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


# --- Fase 7: fluidos, objetos e mundos novos ---


class WaterFluid(BaseModel):
    """Agua parada (ou com correnteza uniforme) abaixo de um nivel horizontal.

    O modelo de forcas (empuxo de Arquimedes e arrasto) esta em physics/fluid.py.
    """

    model_config = ConfigDict(extra="forbid")

    # Altura da superficie livre, em z do mundo (z = 0 e a origem do cenario; a
    # gravidade aponta para -z). Abaixo dela e agua, acima nao ha agua.
    level: Length
    density: Density
    # Correnteza uniforme (vetor no mundo). Padrao: agua parada.
    current: Vec3Velocity = Field(default=("0 m/s", "0 m/s", "0 m/s"), validate_default=True)
    # Viscosidade dinamica. Se informada, liga o arrasto linear de Stokes
    # (F = 6 pi mu r v), somado ao quadratico. Sem ela, so o quadratico.
    viscosity: Viscosity | None = None
    # Coeficiente de arrasto por forma, quando se quer trocar a constante
    # documentada de physics/fluid.py (DEFAULT_DRAG_COEFFICIENT).
    drag_coefficients: dict[ShapeName, DragCoefficient] = {}


class WindFluid(BaseModel):
    """Vento uniforme e constante: o ar se move com `velocity` em todo o espaco
    acima da agua (ou em todo o espaco, se nao ha agua)."""

    model_config = ConfigDict(extra="forbid")

    velocity: Vec3Velocity
    air_density: Density
    drag_coefficients: dict[ShapeName, DragCoefficient] = {}


class LooseObject(BaseModel):
    """Corpo solto no mundo, para manipular: caixa, cilindro ou esfera com massa."""

    model_config = ConfigDict(extra="forbid")

    name: str
    geometry: Annotated[Box | Cylinder | Sphere, Field(discriminator="shape")]
    # Massa e numero fisico: com fonte (medida em balanca, catalogo, estimativa).
    mass: MassQuantity
    # Pose do centro do objeto no referencial do cenario (o mesmo do robo: x para
    # a frente, z para cima, z = 0 no piso sob a origem).
    pose: Pose = Pose()
    # Atrito do objeto. Sem ele, usa o atrito do mundo. O contato usa o maior dos
    # dois coeficientes (regra do MuJoCo), exceto em areia e lama, onde vale o do
    # terreno.
    friction: Friction | None = None
    # Arrasto proprio do objeto no fluido. Sem eles, usa a constante da forma e a
    # area projetada na direcao do escoamento (physics/fluid.py).
    drag_coefficient: DragCoefficient | None = None
    reference_area: AreaQuantity | None = None


class _NewWorld(BaseModel):
    """Campos comuns aos mundos da Fase 7."""

    model_config = ConfigDict(extra="forbid")

    friction: Friction
    objects: list[LooseObject] = []
    water: WaterFluid | None = None
    wind: WindFluid | None = None

    @model_validator(mode="after")
    def _object_names_unique(self):
        names = [o.name for o in self.objects]
        if len(names) != len(set(names)):
            raise ValueError("nomes de objetos soltos repetidos")
        return self


class Arena(_NewWorld):
    """Piso plano com objetos soltos."""

    type: Literal["arena"]


class Steps(_NewWorld):
    """Degraus ou escada reta subindo em +x. O degrau i (1 a count) tem o topo em
    z = i * height e comeca em x = approach + (i - 1) * depth. O ultimo degrau e
    o patamar, com comprimento `landing`."""

    type: Literal["steps"]
    height: Length
    depth: Length
    count: int = Field(ge=1, le=200)
    width: Length
    # Distancia em x da origem (onde o robo nasce) ate o primeiro espelho.
    approach: Length = Field(default="0.5 m", validate_default=True)
    landing: Length = Field(default="1 m", validate_default=True)


class Terrain(_NewWorld):
    """Terreno irregular procedural (heightfield). Gerador: soma de cossenos com
    fase e direcao sorteadas pela semente (scenario/heightfield.py), deterministico.

    `amplitude` e o valor RMS da altura. `correlation_length` e o comprimento L
    da autocorrelacao gaussiana C(r) = amplitude^2 * exp(-r^2 / (2 L^2)).
    """

    type: Literal["terrain"]
    seed: int = Field(ge=0)
    amplitude: Length
    correlation_length: Length
    length: Length
    width: Length
    # Passo da grade. Padrao: correlation_length / 8.
    resolution: Length | None = None
    # Raio em torno da origem em que o terreno e achatado em z = 0, para o robo
    # nascer apoiado. A transicao ate o terreno cheio ocupa um correlation_length.
    flat_radius: Length = Field(default="0.3 m", validate_default=True)
    # Quantos cossenos sao somados.
    modes: int = Field(default=64, ge=8, le=1024)


class Pipe(_NewWorld):
    """Cano reto; o robo anda por dentro. O eixo segue +x e sobe com `angle`
    (como a rampa). A parede e um poligono de `segments` placas planas tangentes
    ao raio interno: o raio confere no meio de cada placa e sobra
    1 / cos(pi / segments) - 1 nos vertices (0,48% com 32 placas)."""

    type: Literal["pipe"]
    inner_diameter: Length
    length: Length
    angle: Angle = Field(default="0 deg", validate_default=True)
    wall_thickness: Length = Field(default="5 mm", validate_default=True)
    segments: int = Field(default=32, ge=8, le=128)
    # Distancia da boca de baixo ate o ponto onde o robo nasce, ao longo do eixo.
    # Padrao: o meio do cano.
    start: Length | None = None
    # Tampas planas nas duas bocas.
    end_caps: bool = False
    # Rotulo do material da parede (PVC, concreto). So documenta de onde veio o
    # atrito; nao entra em conta nenhuma.
    material: str | None = None
    # Lama ou lodo no fundo do cano: o mesmo modelo APROXIMADO de SoftGround, sem
    # o afundamento. Com este campo o atrito `friction` passa a ser imposto pela
    # parede (nao o maior entre parede e roda) e o rolamento sofre um torque
    # resistente de ate rolling_resistance * forca normal. Vale para a parede
    # toda, nao so para o fundo. Nao validado contra ensaio: o resultado sai marcado.
    rolling_resistance: LengthQuantity | None = None

    @model_validator(mode="after")
    def _check(self):
        if self.segments % 2:
            raise ValueError("segments tem que ser par (uma placa fica centrada embaixo)")
        if self.start is not None and not 0 < self.start < self.length:
            raise ValueError("start tem que ficar dentro do cano (entre 0 e length)")
        return self


class Water(WaterFluid):
    """Piso plano em z = 0 com agua ate `level`."""

    type: Literal["water"]
    friction: Friction
    objects: list[LooseObject] = []
    wind: WindFluid | None = None


class Wind(WindFluid):
    """Piso plano em z = 0 com vento uniforme."""

    type: Literal["wind"]
    friction: Friction
    objects: list[LooseObject] = []


class SoftGround(_NewWorld):
    """Areia ou lama, como piso plano. APROXIMACAO NAO VALIDADA contra ensaio.

    O modelo (scenario/worlds.py) tem tres partes: atrito de deslizamento
    `friction` imposto pelo terreno (nao o maior entre terreno e roda);
    resistencia ao rolamento por um braco de alavanca `rolling_resistance`
    (torque = braco * forca normal); e afundamento por contato macio, ajustado
    para um corpo em repouso afundar perto de `sinkage`. O afundamento do MuJoCo
    nao depende da pressao de contato, entao nao reproduz a mecanica dos solos
    (Bekker). Os tipos "sand" e "mud" usam o mesmo modelo; o que muda sao os
    numeros que o arquivo informa.

    O que foi medido (em corpo solto e num robo de 4 rodas; nao e validacao):
    atrito de deslizamento dentro de 0,5% do parametro; torque a mais nas rodas
    acionadas igual a braco * peso dentro de 0,5%; afundamento igual ao pedido so
    para um ponto de contato parado (metade com dois, cerca de 0,4 no robo de
    4 rodas), e quase zero quando o corpo rola com resistencia ao rolamento.
    Trate `sinkage` como efeito visual de repouso, nao como fisica de solo.
    """

    type: Literal["sand", "mud"]
    rolling_resistance: LengthQuantity | None = None
    sinkage: LengthQuantity | None = None


class Scan(_NewWorld):
    """Varredura 3D real: malha STL ou OBJ como chao estatico. A malha e
    convertida em mapa de alturas (o maior z de cada celula); balancos e tuneis
    se perdem. Nuvem de pontos nao e lida."""

    type: Literal["scan"]
    # Caminho relativo ao arquivo do cenario.
    file: str
    file_unit: Literal["mm", "cm", "m", "in"]
    # Passo da grade do mapa de alturas.
    resolution: Length
    # Deslocamento aplicado a malha, para escolher onde fica a origem do cenario.
    offset: tuple[Length, Length, Length] = Field(
        default=("0 m", "0 m", "0 m"), validate_default=True
    )
    # O robo nasce na maior altura do terreno dentro deste raio em torno da origem.
    spawn_radius: Length = Field(default="0.2 m", validate_default=True)


World = Annotated[
    Plane | Ramp | Arena | Steps | Terrain | Pipe | Water | Wind | SoftGround | Scan,
    Field(discriminator="type"),
]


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
