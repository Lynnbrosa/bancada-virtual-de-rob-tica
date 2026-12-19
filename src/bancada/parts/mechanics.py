"""Mecanica: rodas, esteiras, garras, rolamentos, engrenagens, polias, correias,
parafusos, perfis estruturais e materiais."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from bancada.parts.schema import (
    Angle,
    AngularSpeed,
    Area,
    Current,
    Density,
    Dimensionless,
    Force,
    Length,
    LinearDensity,
    Mass,
    PartBase,
    Pressure,
    SecondMoment,
    Temperature,
    ThermalConductivity,
    Time,
    Voltage,
)


class Wheel(PartBase):
    """Roda. O atrito com o piso nao fica aqui: e do par roda e piso, e entra pelo
    cenario, medido."""

    category: Literal["wheel"]
    diameter: Length
    width: Length
    bore: Length | None = Field(default=None, description="furo do cubo")
    tire_material: str | None = None
    max_load: Force | None = None


class Track(PartBase):
    """Esteira (so a cinta; rodas dentadas e roletes sao outras pecas)."""

    category: Literal["track"]
    pitch: Length
    width: Length
    length: Length | None = Field(default=None, description="comprimento total da cinta fechada")
    linear_density: LinearDensity | None = None
    material: str | None = None
    max_tension: Force | None = None


class Gripper(PartBase):
    """Garra pronta (com atuador)."""

    category: Literal["gripper"]
    fingers: int = Field(ge=2)
    stroke: Length = Field(description="abertura total entre os dedos")
    grip_force: Force = Field(description="força de aperto máxima")
    payload: Mass | None = Field(default=None, description="carga recomendada pelo fabricante")
    closing_time: Time | None = None
    supply_voltage: Voltage | None = None
    max_current: Current | None = None


class Bearing(PartBase):
    """Rolamento."""

    category: Literal["bearing"]
    type: Literal["ball", "roller", "needle", "thrust", "plain"]
    bore: Length
    outer_diameter: Length
    width: Length
    dynamic_load_rating: Force
    static_load_rating: Force
    max_speed: AngularSpeed | None = None

    @model_validator(mode="after")
    def _bore_inside(self) -> Bearing:
        if self.bore.si >= self.outer_diameter.si:
            raise ValueError("bore precisa ser menor que outer_diameter")
        return self


class Gear(PartBase):
    """Engrenagem."""

    category: Literal["gear"]
    type: Literal["spur", "helical", "bevel", "worm", "internal"]
    module: Length = Field(description="módulo (diâmetro primitivo dividido pelo número de dentes)")
    teeth: int = Field(ge=1)
    face_width: Length
    pressure_angle: Angle
    bore: Length | None = None
    material: str | None = None


class Pulley(PartBase):
    """Polia sincronizadora."""

    category: Literal["pulley"]
    profile: str = Field(description="perfil do dente (GT2, HTD 3M, T5)")
    pitch: Length
    teeth: int = Field(ge=1)
    belt_width: Length = Field(description="largura de correia que a polia aceita")
    bore: Length


class Belt(PartBase):
    """Correia sincronizadora."""

    category: Literal["belt"]
    profile: str = Field(description="perfil do dente (GT2, HTD 3M, T5)")
    pitch: Length
    width: Length
    length: Length | None = Field(
        default=None, description="comprimento da correia fechada; vazio se vendida por metro"
    )
    max_tension: Force | None = Field(default=None, description="tração de trabalho permitida")
    reinforcement: str | None = Field(default=None, description="fibra de vidro, aço, aramida")


class Fastener(PartBase):
    """Parafuso, porca ou similar, de norma."""

    category: Literal["fastener"]
    type: Literal["screw", "nut", "washer", "threaded_insert", "standoff"]
    standard: str | None = Field(default=None, description="norma (ISO 4762, DIN 912)")
    thread: str = Field(description="rosca (M3, M4x0.7)")
    nominal_diameter: Length
    thread_pitch: Length | None = None
    length: Length | None = None
    property_class: str | None = Field(
        default=None, description="classe de resistência (8.8, 12.9, A2-70)"
    )
    proof_load: Force | None = None


class StructuralProfile(PartBase):
    """Perfil estrutural (aluminio extrudado, tubo, barra). Propriedades da secao;
    o comprimento e do projeto."""

    category: Literal["structural_profile"]
    profile: str = Field(description="designação (2020 slot 6, tubo 20x2)")
    material: str
    area: Area
    second_moment_x: SecondMoment
    second_moment_y: SecondMoment
    linear_density: LinearDensity


class Material(PartBase):
    """Material. Valores de material macico e isotropico.

    Peca impressa em 3D e anisotropica e depende de orientacao e preenchimento:
    isso nao se le de datasheet de filamento, e fica nao validado ate ensaiar
    corpos de prova (ARCHITECTURE.md, secao 11).
    """

    category: Literal["material"]
    density: Density
    youngs_modulus: Pressure
    yield_strength: Pressure | None = None
    ultimate_strength: Pressure | None = None
    poisson_ratio: Dimensionless | None = None
    thermal_conductivity: ThermalConductivity | None = None
    max_service_temperature: Temperature | None = Field(
        default=None, description="temperatura máxima de uso (em polímeros, a de deflexão)"
    )
    # Atrito e do par de superficies, nao de um material so. A chave diz contra o
    # que foi medido ("aco_seco", "concreto", "pvc_molhado").
    friction_coefficients: dict[str, Dimensionless] = Field(
        default={}, description="atrito estático contra outra superfície, por nome da superfície"
    )
