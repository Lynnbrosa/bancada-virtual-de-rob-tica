"""Seguidor de trajetoria por perseguicao pura, para base diferencial ou
skid-steer.

Lei (Coulter, "Implementation of the Pure Pursuit Path Tracking Algorithm",
CMU-RI-TR-92-01, 1992): escolhe-se na trajetoria o ponto que esta a uma
distancia L (distancia de antecipacao) do robo, a frente dele. O arco de
circulo que sai do robo tangente ao rumo e passa por esse ponto tem curvatura

    kappa = 2 * y_L / L^2

onde y_L e a coordenada lateral do ponto no referencial do robo (x para a
frente, y para a esquerda). O comando e velocidade linear v e velocidade
angular w = v * kappa.

Para pequenos desvios de uma reta, com erro lateral e e erro de rumo theta:
y_L = -(e + L * theta), de/dt = v * theta, dtheta/dt = v * kappa, o que da

    e'' + (2 v / L) e' + (2 v^2 / L^2) e = 0

um sistema de segunda ordem com frequencia natural sqrt(2) * v / L e
amortecimento 1 / sqrt(2), cuja resposta a um desvio inicial e0 com rumo
alinhado e

    e(t) = e0 * exp(-v t / L) * (cos(v t / L) + sin(v t / L))

tests/test_control_path.py confere a simulacao com essa expressao.

Cinematica da base diferencial (Siegwart, Nourbakhsh e Scaramuzza,
"Introduction to Autonomous Mobile Robots", 2a ed., secao 3.2):

    v = r * (w_dir + w_esq) / 2          w = r * (w_dir - w_esq) / b

com r o raio da roda e b a bitola. Num skid-steer as rodas de cada lado giram
juntas e o robo so vira escorregando; a mesma formula vale com uma bitola
efetiva maior que a geometrica (Mandow et al., "Experimental kinematics for
wheeled skid-steer mobile robots", IROS 2007). O fator entre as duas depende do
piso e do robo e tem que ser medido: aqui e um parametro, com padrao 1
(diferencial ideal), nao um numero estimado.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Pose2D:
    x: float
    y: float
    heading: float  # rad, 0 = +x, positivo para a esquerda


@dataclass(frozen=True)
class PursuitCommand:
    linear: float  # m/s
    angular: float  # rad/s
    curvature: float  # 1/m
    target: tuple[float, float]  # ponto perseguido, no mundo
    finished: bool  # o fim da trajetoria esta dentro da distancia de antecipacao


def closest_point(path: np.ndarray, x: float, y: float) -> tuple[int, float, float]:
    """Ponto da poligonal mais perto de (x, y): (indice do segmento, fracao no
    segmento, distancia)."""
    p = np.array([x, y])
    a, b = path[:-1], path[1:]
    ab = b - a
    length2 = np.maximum(np.sum(ab * ab, axis=1), 1e-300)
    t = np.clip(np.sum((p - a) * ab, axis=1) / length2, 0.0, 1.0)
    distance = np.linalg.norm(a + t[:, None] * ab - p, axis=1)
    k = int(np.argmin(distance))
    return k, float(t[k]), float(distance[k])


def lookahead_point(
    path: np.ndarray, x: float, y: float, lookahead: float
) -> tuple[np.ndarray, bool]:
    """Primeiro ponto da poligonal, do ponto mais proximo em diante, que esta a
    `lookahead` do robo. Se a trajetoria acaba antes, devolve o ultimo ponto e True.
    Se o robo esta mais longe da trajetoria do que `lookahead` (o circulo nao a
    corta), devolve o ponto mais proximo: o robo vai primeiro ate a trajetoria
    (e o que Coulter prescreve para esse caso).

    Em cada segmento a + t * (b - a), t em [0, 1], a distancia ao robo p vale L
    quando |a - p + t * ab|^2 = L^2, uma equacao de segundo grau em t. Interessa
    a maior raiz (a saida do circulo), limitada ao trecho a frente do ponto mais
    proximo.
    """
    p = np.array([x, y])
    start, t_start, distance = closest_point(path, x, y)
    if distance > lookahead:
        return path[start] + t_start * (path[start + 1] - path[start]), False
    for k in range(start, len(path) - 1):
        a, ab = path[k], path[k + 1] - path[k]
        f = a - p
        qa = float(ab @ ab)
        if qa < 1e-300:
            continue
        qb = 2.0 * float(f @ ab)
        qc = float(f @ f) - lookahead**2
        disc = qb * qb - 4.0 * qa * qc
        if disc < 0:
            continue
        t = (-qb + math.sqrt(disc)) / (2.0 * qa)
        t_min = t_start if k == start else 0.0
        if t_min <= t <= 1.0:
            return a + t * ab, False
    return path[-1].copy(), True


def pure_pursuit(path: np.ndarray, pose: Pose2D, speed: float, lookahead: float) -> PursuitCommand:
    """Comando de perseguicao pura para seguir a poligonal `path` ((M, 2), em
    metros) com velocidade linear `speed`."""
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or path.shape[1] != 2 or len(path) < 2:
        raise ValueError("a trajetória precisa de pelo menos dois pontos (x, y)")
    if lookahead <= 0:
        raise ValueError("a distância de antecipação tem que ser positiva")
    target, finished = lookahead_point(path, pose.x, pose.y, lookahead)
    dx, dy = target[0] - pose.x, target[1] - pose.y
    # Coordenada lateral do ponto no referencial do robo.
    lateral = -math.sin(pose.heading) * dx + math.cos(pose.heading) * dy
    # No fim da trajetoria o ponto fica mais perto que L: a curvatura do arco
    # usa a distancia real ao ponto (mesma geometria, corda menor).
    chord2 = max(dx * dx + dy * dy, 1e-12)
    curvature = 2.0 * lateral / chord2
    return PursuitCommand(
        linear=speed,
        angular=speed * curvature,
        curvature=curvature,
        target=(float(target[0]), float(target[1])),
        finished=finished,
    )


def differential_wheel_speeds(
    linear: float,
    angular: float,
    wheel_radius: float,
    track: float,
    track_factor: float = 1.0,
) -> tuple[float, float]:
    """Velocidade angular das rodas (esquerda, direita), em rad/s, para a base
    andar com velocidade linear e angular dadas. `track_factor` multiplica a
    bitola (bitola efetiva do skid-steer; ver o cabecalho)."""
    half = track * track_factor / 2.0
    return (linear - angular * half) / wheel_radius, (linear + angular * half) / wheel_radius


def unicycle_step(pose: Pose2D, linear: float, angular: float, dt: float) -> Pose2D:
    """Integra exatamente o uniciclo com v e w constantes em dt (arco de circulo):

        x' = v cos(th), y' = v sin(th), th' = w

    Para w = 0 e uma reta. Serve de planta nos testes do seguidor."""
    th = pose.heading
    if abs(angular) < 1e-12:
        return Pose2D(pose.x + linear * dt * math.cos(th), pose.y + linear * dt * math.sin(th), th)
    th2 = th + angular * dt
    radius = linear / angular
    return Pose2D(
        pose.x + radius * (math.sin(th2) - math.sin(th)),
        pose.y - radius * (math.cos(th2) - math.cos(th)),
        th2,
    )
