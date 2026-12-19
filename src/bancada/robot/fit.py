"""Encaixe de dois pontos de fixacao (Fase 6B, item 3).

Um ponto de fixacao (`bancada.parts.geometry.MountPoint`) tem um referencial dentro
da sua peca: origem, Z para fora da peca, X de referencia (o chanfro do eixo D, o
primeiro furo do circulo). Duas pecas encaixadas ficam com as origens no mesmo
lugar, os Z opostos e os X alinhados.

Tudo aqui e algebra de corpo rigido, sem fisica: um referencial e um par (R, t),
R ortonormal 3x3 com as colunas X, Y, Z e t em metros.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from bancada.parts.geometry import MountPoint, MountType

# Folga diametral maxima entre eixo e furo para a bancada considerar que encaixam.
# Constante de projeto da bancada, nao de uma peca: acima disso o cubo fica solto
# no eixo e o encaixe nao transmite torque de forma previsivel. 0,2 mm cobre o
# ajuste deslizante de pecas impressas (o furo impresso costuma sair de 0,1 a
# 0,2 mm menor que o nominal, por isso o modelo pede folga).
MAX_SHAFT_CLEARANCE = 0.2e-3  # m
# Diferenca maxima entre os diametros dos dois circulos de furos. Parafuso M3 em
# furo passante de 3,4 mm (ISO 273, serie media) tem 0,4 mm de folga diametral,
# entao 0,2 mm de erro no circulo ainda monta.
MAX_CIRCLE_MISMATCH = 0.2e-3  # m
# Folga exatamente no limite conta como dentro: 6,2 mm - 6 mm em ponto flutuante
# da 0,2 mm mais 5e-19 m. Um nanometro absorve o arredondamento.
LIMIT_EPS = 1e-9  # m

# Rotacao de 180 graus em torno de X: leva o referencial de um ponto ao do seu par
# (X igual, Y e Z invertidos).
_FLIP = np.diag([1.0, -1.0, -1.0])


@dataclass(frozen=True)
class Frame:
    """Referencial: `rot` com as colunas X, Y, Z; `pos` a origem, em metros."""

    rot: np.ndarray
    pos: np.ndarray

    @staticmethod
    def identity() -> Frame:
        return Frame(np.eye(3), np.zeros(3))

    def __matmul__(self, other: Frame) -> Frame:
        """Composicao: `other` esta escrito no referencial `self`."""
        return Frame(self.rot @ other.rot, self.pos + self.rot @ other.pos)

    def inverse(self) -> Frame:
        return Frame(self.rot.T, -self.rot.T @ self.pos)


def mount_frame(point: MountPoint) -> Frame:
    """Referencial do ponto de fixacao, escrito no referencial da sua peca."""
    x, y, z = point.at.rotation()
    return Frame(np.column_stack([x, y, z]), np.array(point.at.xyz_si))


def rotation_about_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class Compatibility:
    ok: bool
    reason: str  # vazio quando ok; em portugues, para a interface
    # Numero de posicoes angulares equivalentes (furos do circulo); 1 quando o
    # encaixe so tem uma orientacao (eixo D) e 0 quando e livre (face com face).
    positions: int = 1


def _mm(value: float) -> str:
    return f"{value * 1e3:.2f}".rstrip("0").rstrip(".").replace(".", ",") + " mm"


def compatible(moving: MountPoint, fixed: MountPoint) -> Compatibility:
    """Diz se dois pontos encaixam e, quando nao, por que."""
    types = {moving.type, fixed.type}
    if types == {MountType.EIXO_D, MountType.FURO_D}:
        shaft, bore = (moving, fixed) if moving.type is MountType.EIXO_D else (fixed, moving)
        clearance = bore.diameter.si - shaft.diameter.si
        if clearance < 0:
            return Compatibility(
                False,
                f"o eixo de {_mm(shaft.diameter.si)} não entra no furo de {_mm(bore.diameter.si)}",
            )
        if clearance > MAX_SHAFT_CLEARANCE + LIMIT_EPS:
            return Compatibility(
                False,
                f"folga de {_mm(clearance)} entre o eixo de {_mm(shaft.diameter.si)} e o furo de "
                f"{_mm(bore.diameter.si)}; o máximo é {_mm(MAX_SHAFT_CLEARANCE)}",
            )
        if (shaft.flat is None) != (bore.flat is None):
            return Compatibility(False, "um lado tem chanfro (perfil D) e o outro é redondo")
        if shaft.flat is not None:
            flat_gap = bore.flat.si - shaft.flat.si
            if flat_gap < -LIMIT_EPS or flat_gap > MAX_SHAFT_CLEARANCE + LIMIT_EPS:
                return Compatibility(
                    False,
                    f"o chanfro não casa: eixo com {_mm(shaft.flat.si)} entre faces e furo com "
                    f"{_mm(bore.flat.si)}",
                )
        return Compatibility(True, "")
    if types == {MountType.CIRCULO_DE_FUROS}:
        if moving.count != fixed.count:
            return Compatibility(
                False, f"um círculo tem {moving.count} furos e o outro tem {fixed.count}"
            )
        mismatch = abs(moving.circle_diameter.si - fixed.circle_diameter.si)
        if mismatch > MAX_CIRCLE_MISMATCH + LIMIT_EPS:
            return Compatibility(
                False,
                f"os círculos de furos têm diâmetros diferentes: {_mm(moving.circle_diameter.si)} "
                f"e {_mm(fixed.circle_diameter.si)}",
            )
        if moving.thread != fixed.thread:
            return Compatibility(
                False, f"as roscas são diferentes: {moving.thread} e {fixed.thread}"
            )
        if {moving.hole, fixed.hole} != {"roscado", "passante"}:
            return Compatibility(
                False,
                "um lado precisa ter furo roscado e o outro furo passante; os dois são "
                f"{moving.hole}s",
            )
        return Compatibility(True, "", positions=moving.count)
    if types == {MountType.FACE}:
        return Compatibility(True, "", positions=0)
    return Compatibility(
        False, f"um ponto do tipo {moving.type.value} não encaixa em um do tipo {fixed.type.value}"
    )


def solve(
    moving: MountPoint,
    fixed: MountPoint,
    fixed_part: Frame,
    *,
    position: int = 0,
    angle: float = 0.0,
) -> Frame:
    """Referencial da peca que se move, no mesmo referencial em que `fixed_part`
    esta escrito, para o ponto `moving` casar com o ponto `fixed`.

    Derivacao. Sejam W_f o referencial do ponto fixo no mundo (W_f = P_f . M_f, com
    P_f a peca fixa e M_f o ponto na peca) e M_m o ponto que se move na sua peca.
    O par de W_f e W_f . S, com S = Rz(theta) . diag(1, -1, -1): Z oposto, X
    alinhado depois de girar theta em torno do eixo comum. Queremos P_m tal que
    P_m . M_m = W_f . S, logo P_m = W_f . S . M_m^-1.

    `position` escolhe o furo do circulo (theta = position . 2 pi / count) e
    `angle` soma um giro livre em torno do eixo (so faz sentido em face com face).
    """
    check = compatible(moving, fixed)
    if not check.ok:
        raise ValueError(check.reason)
    theta = angle
    if check.positions > 1:
        theta += (position % check.positions) * 2.0 * math.pi / check.positions
    target = fixed_part @ mount_frame(fixed) @ Frame(rotation_about_z(theta) @ _FLIP, np.zeros(3))
    return target @ mount_frame(moving).inverse()


def mate_error(
    moving: MountPoint, fixed: MountPoint, moving_part: Frame, fixed_part: Frame
) -> tuple[float, float]:
    """Erro do encaixe: (distancia entre as origens em metros, angulo em radianos
    entre o Z de um ponto e o oposto do Z do outro). Mede o que `solve` promete e
    serve para conferir um encaixe que veio de outro lugar."""
    a = moving_part @ mount_frame(moving)
    b = fixed_part @ mount_frame(fixed)
    distance = float(np.linalg.norm(a.pos - b.pos))
    cos = float(np.clip(np.dot(a.rot[:, 2], -b.rot[:, 2]), -1.0, 1.0))
    return distance, math.acos(cos)


def rpy_from_rotation(rot: np.ndarray) -> tuple[float, float, float]:
    """Roll, pitch, yaw extrinsecos (convencao do URDF, a mesma de `Pose.rpy`):
    R = Rz(yaw) . Ry(pitch) . Rx(roll). Inversa de `compile.rotation_from_rpy`.

    pitch = -asin(R[2,0]); fora do travamento (|R[2,0]| < 1): roll = atan2(R[2,1],
    R[2,2]) e yaw = atan2(R[1,0], R[0,0]). No travamento (pitch = +-90 graus) roll e
    yaw giram em torno do mesmo eixo; fixa-se yaw = 0.
    """
    sy = -float(rot[2, 0])
    if abs(sy) < 1.0 - 1e-12:
        pitch = math.asin(sy)
        roll = math.atan2(float(rot[2, 1]), float(rot[2, 2]))
        yaw = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
    else:
        pitch = math.copysign(math.pi / 2.0, sy)
        yaw = 0.0
        roll = math.atan2(sy * float(rot[0, 1]), float(rot[1, 1]))
    return roll, pitch, yaw
