"""Medidas do mundo feitas no modelo compilado (precisam de MjModel e MjData).

A geracao dos mundos fica em scenario/ (heightfield.py e worlds.py). Aqui estao
as sondas que conferem o que o MuJoCo de fato vai colidir: altura do piso por
raio, alturas de um hfield e raio interno de um cano.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np


def ground_height(
    model: mujoco.MjModel, data: mujoco.MjData, x: float, y: float, *, z_top: float = 100.0
) -> float:
    """Altura do primeiro geom estatico (do corpo 0) abaixo de (x, y, z_top),
    por um raio vertical. `data` tem que estar com a cinematica em dia
    (mj_forward ou mj_kinematics). Devolve nan se o raio nao acha nada."""
    geom_id = np.zeros(1, dtype=np.int32)
    # bodyexclude = -1: nao exclui nenhum corpo; geomgroup None: todos os grupos;
    # flg_static = 1: inclui geoms estaticos.
    dist = mujoco.mj_ray(
        model, data, np.array([x, y, z_top]), np.array([0.0, 0.0, -1.0]), None, 1, -1, geom_id
    )
    if dist < 0 or model.geom_bodyid[geom_id[0]] != 0:
        return math.nan
    return z_top - float(dist)


def hfield_heights(model: mujoco.MjModel, geom_name: str = "ground") -> np.ndarray:
    """Alturas (nrow, ncol) de um geom hfield, no mundo: posicao z do geom mais o
    dado normalizado vezes o tamanho em z. A linha i e o y crescente."""
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    if geom < 0 or model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_HFIELD:
        raise ValueError(f"'{geom_name}' nao e um geom hfield")
    h = int(model.geom_dataid[geom])
    nrow, ncol = int(model.hfield_nrow[h]), int(model.hfield_ncol[h])
    adr = int(model.hfield_adr[h])
    data = np.asarray(model.hfield_data[adr : adr + nrow * ncol], dtype=float).reshape(nrow, ncol)
    return float(model.geom_pos[geom][2]) + data * float(model.hfield_size[h][2])


def pipe_inner_radius(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    axis_point: np.ndarray,
    axis_direction: np.ndarray,
    rays: int = 360,
) -> np.ndarray:
    """Distancia do eixo do cano ate a parede em `rays` direcoes radiais
    igualmente espacadas. Num cano de N placas o menor valor e o raio interno e o
    maior e raio / cos(pi / N). nan onde o raio nao acha parede (fresta)."""
    axis = np.asarray(axis_direction, dtype=float)
    axis = axis / np.linalg.norm(axis)
    helper = np.array([0.0, 1.0, 0.0]) if abs(axis[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    geom_id = np.zeros(1, dtype=np.int32)
    out = np.full(rays, math.nan)
    for i in range(rays):
        ang = 2 * math.pi * i / rays
        direction = math.cos(ang) * u + math.sin(ang) * v
        dist = mujoco.mj_ray(
            model, data, np.asarray(axis_point, dtype=float), direction, None, 1, -1, geom_id
        )
        if dist >= 0:
            out[i] = dist
    return out
