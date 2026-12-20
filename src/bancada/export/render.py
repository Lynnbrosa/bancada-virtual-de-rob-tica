"""Imagens do robo para o manual, pelo renderizador offscreen do MuJoCo.

Roda como um processo separado (`python -m bancada.export.render modelo.xml
pasta`): sem OpenGL o renderizador pode derrubar o interpretador em vez de
levantar excecao, e isso nao pode levar junto quem esta montando a entrega.
`render_views` chama o processo e devolve as imagens ou o motivo de nao haver.

O PNG e escrito aqui mesmo (zlib e struct da biblioteca padrao), para nao
depender de uma biblioteca de imagem.
"""

from __future__ import annotations

import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

WIDTH, HEIGHT = 960, 720
# (nome do arquivo, legenda, azimute e elevacao da camera em graus). Convencao do
# MuJoCo: azimute 90 olha ao longo de +y; elevacao negativa olha de cima para baixo.
VIEWS = (
    ("visao_geral.png", "Visão geral", 135.0, -25.0),
    ("de_cima.png", "Vista de cima", 90.0, -89.0),
    ("de_lado.png", "Vista de lado", 90.0, -5.0),
)


def png_bytes(image) -> bytes:
    """PNG RGB de 8 bits de uma matriz (altura, largura, 3) uint8.

    Formato (especificacao PNG, W3C): assinatura, bloco IHDR, um bloco IDAT com
    as linhas comprimidas por zlib (cada linha precedida do byte de filtro 0) e
    IEND. Cada bloco: tamanho, tipo, dados, CRC-32 de tipo + dados.
    """
    height, width, channels = image.shape
    if channels != 3 or str(image.dtype) != "uint8":
        raise ValueError("imagem tem que ser (altura, largura, 3) uint8")

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    rows = b"".join(b"\x00" + image[y].tobytes() for y in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows, 6))
        + chunk(b"IEND", b"")
    )


def _render(xml_path: Path, out_dir: Path) -> None:
    import mujoco
    import numpy as np

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    # O framebuffer offscreen padrao e 640 x 480; o manual usa imagens maiores.
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, WIDTH)
    model.vis.global_.offheight = max(model.vis.global_.offheight, HEIGHT)
    # Cores e luz so do desenho (o modelo da simulacao nao define aparencia, e sai
    # cinza escuro sobre cinza escuro): chao claro, corpo raiz azul, os outros corpos
    # alternando entre dois tons, pecas montadas em vermelho, luz da camera mais
    # forte. Nada disso e fisica.
    model.geom_matid[:] = -1
    for geom in range(model.ngeom):
        body = int(model.geom_bodyid[geom])
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""
        if name.startswith("mount_"):
            # Peca montada: no modelo e uma massa pontual, desenhada como esfera.
            model.geom_rgba[geom] = (0.85, 0.1, 0.1, 1.0)
        elif body == 0:
            model.geom_rgba[geom] = (0.93, 0.93, 0.90, 1.0)
        elif body == 1:
            model.geom_rgba[geom] = (0.25, 0.45, 0.75, 1.0)
        else:
            model.geom_rgba[geom] = (0.85, 0.45, 0.15, 1.0) if body % 2 else (0.3, 0.3, 0.32, 1.0)
    model.vis.headlight.ambient[:] = 0.45
    model.vis.headlight.diffuse[:] = 0.7
    model.vis.headlight.specular[:] = 0.1
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # Enquadra os corpos do robo (todos menos o mundo): centro e maior afastamento.
    positions = data.xpos[1:]
    center = (positions.min(axis=0) + positions.max(axis=0)) / 2
    reach = float(np.max(np.linalg.norm(positions - center, axis=1)))
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = center
    camera.distance = max(4.0 * reach, 0.3)
    renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
    try:
        for name, _, azimuth, elevation in VIEWS:
            camera.azimuth, camera.elevation = azimuth, elevation
            renderer.update_scene(data, camera)
            (out_dir / name).write_bytes(png_bytes(renderer.render()))
    finally:
        renderer.close()


def render_views(xml: str, timeout: float = 120.0) -> tuple[dict[str, bytes], str | None]:
    """Renderiza as vistas de VIEWS do modelo MJCF `xml`.

    Devolve ({nome do arquivo: PNG}, None) ou ({}, motivo) se o renderizador nao
    funcionar nesta maquina.
    """
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        (work / "modelo.xml").write_text(xml, encoding="utf-8")
        try:
            result = subprocess.run(
                [sys.executable, "-m", "bancada.export.render", str(work / "modelo.xml"), folder],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return {}, f"o renderizador do MuJoCo não respondeu em {timeout:g} s"
        images = {}
        for name, *_ in VIEWS:
            path = work / name
            if path.is_file():
                images[name] = path.read_bytes()
        if result.returncode != 0 or len(images) != len(VIEWS):
            detail = (result.stderr or result.stdout).strip().splitlines()
            reason = detail[-1] if detail else f"código de saída {result.returncode}"
            return {}, f"o renderizador offscreen do MuJoCo falhou: {reason}"
        return images, None


if __name__ == "__main__":
    _render(Path(sys.argv[1]), Path(sys.argv[2]))
