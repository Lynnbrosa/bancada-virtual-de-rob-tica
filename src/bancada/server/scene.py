"""O que o navegador precisa para desenhar: geometria fixa e pose dos corpos.

A simulacao e a fonte da verdade e roda no servidor. O navegador nao calcula
nada de fisica: recebe as formas uma vez (no referencial de cada corpo) e, a
cada quadro, a pose de cada corpo no mundo.

Convencoes do MuJoCo, mantidas aqui: z para cima, metros, quaternio (w, x, y, z).
"""

from __future__ import annotations

import mujoco
import numpy as np

from bancada.parts.schema import PartBase
from bancada.robot.compile import Compiled, _quat, _relative
from bancada.robot.tracks import ROLLER_PREFIX

_SHAPES = {
    mujoco.mjtGeom.mjGEOM_PLANE: "plane",
    mujoco.mjtGeom.mjGEOM_BOX: "box",
    mujoco.mjtGeom.mjGEOM_CYLINDER: "cylinder",
    mujoco.mjtGeom.mjGEOM_SPHERE: "sphere",
    mujoco.mjtGeom.mjGEOM_MESH: "mesh",
}
DIGITS = 5  # 10 micrometros: bem abaixo do que se enxerga


def _list(values) -> list[float]:
    return [round(float(v), DIGITS) for v in np.asarray(values).ravel()]


def _name(model: mujoco.MjModel, kind, index: int) -> str:
    return mujoco.mj_id2name(model, kind, index) or ""


def body_names(compiled: Compiled) -> list[str]:
    """Corpos moveis, na ordem em que as poses sao transmitidas (sem o mundo)."""
    model = compiled.model
    return [_name(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, model.nbody)]


def poses(data: mujoco.MjData) -> list[list[float]]:
    """[x, y, z, qw, qx, qy, qz] de cada corpo movel."""
    return [_list(np.concatenate([data.xpos[b], data.xquat[b]])) for b in range(1, len(data.xpos))]


def _tracks(compiled: Compiled) -> list[dict]:
    """Cada esteira no referencial do corpo que a segura: os centros das duas rodas, a
    orientacao da primeira (o eixo e o z dela), o raio de fora da cinta e a meia largura."""
    bodies = {b.name: b for b in compiled.robot.bodies}
    parent = {j.child: j.parent for j in compiled.robot.joints}
    out = []
    for track in compiled.robot.tracks:
        first = bodies[track.wheels[0]]
        holder = parent[first.name]
        ends = [_relative(bodies[holder].pose, bodies[w].pose) for w in track.wheels]
        out.append(
            {
                "name": track.name,
                "body": holder,
                "ends": [_list(pos) for pos, _ in ends],
                "quat": _list(_quat(ends[0][1])),
                "radius": round(first.geometry.radius, DIGITS),
                "half": round(first.geometry.length / 2, DIGITS),
            }
        )
    return out


def scene(compiled: Compiled, library: dict[str, PartBase]) -> dict:
    model = compiled.model
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    geoms = []
    for g in range(model.ngeom):
        name = _name(model, mujoco.mjtObj.mjOBJ_GEOM, g)
        if name.startswith("mount_"):  # massa pontual da peca montada: nao e forma
            continue
        if name.startswith(ROLLER_PREFIX):  # apoio virtual da esteira: a tela desenha a cinta
            continue
        shape = _SHAPES.get(int(model.geom_type[g]))
        if shape is None:
            continue
        body = int(model.geom_bodyid[g])
        geom = {
            "body": _name(model, mujoco.mjtObj.mjOBJ_BODY, body) if body else "world",
            "shape": shape,
            # plane: meia largura x, meia largura y; box: meias dimensoes;
            # cylinder: raio, meio comprimento; sphere: raio.
            "size": _list(model.geom_size[g]),
            "pos": _list(model.geom_pos[g]),
            "quat": _list(model.geom_quat[g]),
        }
        if shape == "mesh":
            mesh = int(model.geom_dataid[g])
            v0, nv = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
            f0, nf = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
            geom["vertices"] = _list(model.mesh_vert[v0 : v0 + nv])
            geom["faces"] = [int(i) for i in model.mesh_face[f0 : f0 + nf].ravel()]
        geoms.append(geom)

    bodies = {b.name: b for b in compiled.robot.bodies}
    mounts = []
    for mount in compiled.robot.mounts:
        local, _ = _relative(bodies[mount.body].pose, mount.pose)
        part = library[mount.part]
        mounts.append(
            {
                "name": mount.name,
                "part": mount.part,
                "category": part.category,
                "body": mount.body,
                "pos": _list(local),
            }
        )
    return {
        "bodies": body_names(compiled),
        "rest": poses(data),
        "geoms": geoms,
        "mounts": mounts,
        "tracks": _tracks(compiled),
        "uphill": _list(compiled.uphill),
    }
