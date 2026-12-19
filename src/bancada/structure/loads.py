"""Casos de carga para a analise estrutural.

Dataclasses simples, em SI, sem depender do modulo sim: quem tem as forcas da
simulacao (reacao de motor, carga de roda) chama as funcoes daqui e entrega um
`LoadCase` ao solver.

Faces sao escolhidas por regra geometrica: um `Selector` recebe pontos no
formato (3, N) (centros das faces de contorno da malha) e devolve um booleano
por ponto.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

Selector = Callable[[np.ndarray], np.ndarray]


def plane(axis: int, value: float, tol: float = 1e-9) -> Selector:
    """Regra geometrica: pontos com coordenada `axis` (0 = x, 1 = y, 2 = z)
    igual a `value`, com folga `tol` em metros."""
    if axis not in (0, 1, 2):
        raise ValueError("axis precisa ser 0, 1 ou 2")

    def select(x: np.ndarray) -> np.ndarray:
        return np.abs(x[axis] - value) <= tol

    return select


def box_region(lower: Sequence[float], upper: Sequence[float]) -> Selector:
    """Regra geometrica: pontos dentro da caixa [lower, upper] (bordas inclusas)."""
    lo = np.asarray(lower, dtype=float).reshape(3, 1)
    hi = np.asarray(upper, dtype=float).reshape(3, 1)

    def select(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float).reshape(3, -1)
        return np.all((x >= lo) & (x <= hi), axis=0)

    return select


def _vec3(value: Sequence[float], name: str) -> tuple[float, float, float]:
    arr = np.asarray(value, dtype=float)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} precisa ter 3 valores finitos")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


@dataclass(frozen=True)
class Support:
    """Apoio: deslocamento nulo numa face, por componente.

    fixed = (True, True, True) e engaste. (True, False, False) prende so o
    deslocamento em x (apoio deslizante), util para tracao pura sem impedir a
    contracao lateral.
    """

    face: Selector
    fixed: tuple[bool, bool, bool] = (True, True, True)

    def __post_init__(self) -> None:
        if len(self.fixed) != 3 or not any(self.fixed):
            raise ValueError("fixed precisa ter 3 booleanos e prender ao menos uma componente")


@dataclass(frozen=True)
class FaceTraction:
    """Tensao de superficie uniforme numa face, vetor em Pa (N/m^2)."""

    face: Selector
    traction: tuple[float, float, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "traction", _vec3(self.traction, "traction"))


@dataclass(frozen=True)
class FaceForce:
    """Forca total em N espalhada uniformemente numa face (tensao = F / area)."""

    face: Selector
    force: tuple[float, float, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "force", _vec3(self.force, "force"))


@dataclass(frozen=True)
class FaceWrench:
    """Forca (N) e momento (N m) aplicados numa face.

    O momento e dado em relacao a `point`. O solver espalha o par na face com a
    distribuicao linear estaticamente equivalente (ver fem.py). Vale o principio
    de Saint-Venant: longe da face, a tensao so depende da resultante; perto da
    face a tensao calculada NAO representa parafusos nem contato real.
    """

    face: Selector
    force: tuple[float, float, float]
    moment: tuple[float, float, float]
    point: tuple[float, float, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "force", _vec3(self.force, "force"))
        object.__setattr__(self, "moment", _vec3(self.moment, "moment"))
        object.__setattr__(self, "point", _vec3(self.point, "point"))


FaceLoad = FaceTraction | FaceForce | FaceWrench


@dataclass(frozen=True)
class LoadCase:
    """Um caso de carga: apoios, cargas de face e aceleracao de corpo.

    acceleration: aceleracao do campo de forca de corpo em m/s^2 (gravidade:
    (0, 0, -g), com g vindo do cenario). A forca por volume e densidade vezes
    essa aceleracao.
    """

    name: str
    supports: tuple[Support, ...]
    loads: tuple[FaceLoad, ...] = ()
    acceleration: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "supports", tuple(self.supports))
        object.__setattr__(self, "loads", tuple(self.loads))
        if not self.supports:
            raise ValueError("o caso de carga precisa de pelo menos um apoio")
        if self.acceleration is not None:
            object.__setattr__(self, "acceleration", _vec3(self.acceleration, "acceleration"))


@dataclass(frozen=True)
class PointForce:
    """Forca (N) com ponto de aplicacao (m), como sai de uma simulacao."""

    force: tuple[float, float, float]
    point: tuple[float, float, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "force", _vec3(self.force, "force"))
        object.__setattr__(self, "point", _vec3(self.point, "point"))


def resultant(
    forces: Sequence[PointForce],
    about: Sequence[float],
    torques: Sequence[Sequence[float]] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Resultante de um conjunto de forcas e binarios, reduzida ao ponto `about`.

    Estatica: F = soma f_i; M = soma (p_i - about) x f_i + soma dos binarios.
    Binario puro (torque livre) nao depende do ponto.
    """
    origin = np.asarray(_vec3(about, "about"))
    total_force = np.zeros(3)
    total_moment = np.zeros(3)
    for item in forces:
        f = np.asarray(item.force)
        total_force += f
        total_moment += np.cross(np.asarray(item.point) - origin, f)
    for torque in torques:
        total_moment += np.asarray(_vec3(torque, "torque"))
    return total_force, total_moment


def wrench_on_face(
    face: Selector,
    forces: Sequence[PointForce],
    about: Sequence[float],
    torques: Sequence[Sequence[float]] = (),
) -> FaceWrench:
    """Junta forcas com ponto de aplicacao e binarios numa carga de face."""
    force, moment = resultant(forces, about, torques)
    return FaceWrench(face=face, force=tuple(force), moment=tuple(moment), point=tuple(about))


def motor_flange_reaction(
    face: Selector,
    shaft_axis: Sequence[float],
    shaft_point: Sequence[float],
    torque_on_load: float,
    shaft_force: Sequence[float] = (0.0, 0.0, 0.0),
) -> FaceWrench:
    """Carga que um motor passa para a estrutura pela flange.

    shaft_axis: direcao do eixo. shaft_point: ponto do eixo onde a carga externa
    atua (m). torque_on_load: torque (N m) que o motor faz na carga em torno de
    shaft_axis, regra da mao direita. shaft_force: forca (N) que a carga faz no
    eixo nesse ponto (radial de correia ou roda, axial de helice).

    Terceira lei de Newton: se o motor faz +T na carga, a carga faz -T no
    conjunto motor, e esse binario chega a estrutura pela flange. A forca no
    eixo passa pelos mancais e chega a flange com a mesma linha de acao. Regime
    permanente: a inercia do rotor acelerando nao entra aqui.
    """
    axis = np.asarray(_vec3(shaft_axis, "shaft_axis"))
    norm = float(np.linalg.norm(axis))
    if norm == 0.0:
        raise ValueError("shaft_axis não pode ser o vetor nulo")
    reaction_torque = -float(torque_on_load) * axis / norm
    return wrench_on_face(
        face,
        forces=[PointForce(force=tuple(shaft_force), point=tuple(shaft_point))],
        about=shaft_point,
        torques=[tuple(reaction_torque)],
    )


def simple_case(
    name: str,
    fixed_face: Selector,
    loads: Sequence[FaceLoad],
    acceleration: Sequence[float] | None = None,
) -> LoadCase:
    """Atalho: uma face engastada e uma lista de cargas."""
    return LoadCase(
        name=name,
        supports=(Support(face=fixed_face),),
        loads=tuple(loads),
        acceleration=None if acceleration is None else tuple(acceleration),
    )
