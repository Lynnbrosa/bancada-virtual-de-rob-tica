"""Conta de referencia do robo de esteiras: rampa e giro no lugar.

Hipoteses: solo duro, atrito de Coulomb igual em toda direcao, peso W dividido por igual
entre as duas esteiras, pressao uniforme no comprimento L de cada uma e largura da cinta
pequena perto da distancia B entre elas.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def traction_angle(mu: float) -> float:
    """Rampa maxima por atrito. A cinta traciona com o peso inteiro, entao mu * W * cos(a)
    = W * sin(a), e tan(a) = mu, seja qual for a distribuicao do peso ao longo dela."""
    return math.atan(mu)


def turning_moment(mu: float, weight: float, length: float) -> float:
    """Momento que resiste ao giro quando o contato so escorrega de lado:
    2 * integral de mu * (W / 2L) * |x| dx em [-L/2, L/2] = mu * W * L / 4."""
    return mu * weight * length / 4


@dataclass(frozen=True)
class PivotTurn:
    force: float  # N, tracao de cada esteira
    yaw_rate: float  # rad/s
    slip: float  # m, distancia do centro instantaneo de escorregamento ate a esteira


def pivot_turn(
    mu: float, weight: float, length: float, tread: float, track_speed: float
) -> PivotTurn:
    """Giro no lugar em regime, com as esteiras em sentidos opostos a `track_speed`.

    Um ponto da cinta a distancia x do meio escorrega com velocidade O * (z, x), onde O e a
    velocidade de giro e z = track_speed / O - B/2. O atrito se opoe a esse vetor. Somando
    ao longo da cinta (a = L/2, p = W / 2L):
      tracao de uma esteira   F = 2 mu p z asinh(a / z)
      momento das duas        M = 2 mu p (a sqrt(z^2 + a^2) - z^2 asinh(a / z))
    Em regime o giro nao acelera: F * B = M, que da z.
    """
    a, p = length / 2, weight / (2 * length)

    def force(z: float) -> float:
        return 2 * mu * p * z * math.asinh(a / z)

    def moment(z: float) -> float:
        return 2 * mu * p * (a * math.hypot(z, a) - z * z * math.asinh(a / z))

    # force * tread - moment cresce de negativo a positivo com z: bissecao em escala log.
    lo, hi = 1e-9 * a, 1e3 * a
    while hi / lo > 1 + 1e-12:
        z = math.sqrt(lo * hi)
        lo, hi = (lo, z) if force(z) * tread > moment(z) else (z, hi)
    return PivotTurn(force=force(z), yaw_rate=track_speed / (tread / 2 + z), slip=z)
