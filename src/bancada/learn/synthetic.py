"""Gerador de conjunto de dados sintetico rotulado, para qualquer cena do MuJoCo.

Entrada: um modelo, o nome de uma camera dele e a lista de objetos (corpo + classe).
A cada imagem o gerador sorteia, com semente, camera, luzes, pose e aparencia dos
objetos, renderiza com `learn.camera.CameraRenderer` e grava:

    <saida>/images/000000.png            RGB, 8 bits
    <saida>/masks_instance/000000.png    cinza de 16 bits; 0 = fundo, k = instancia k
    <saida>/masks_class/000000.png       cinza de 16 bits; 0 = fundo, k = categoria k
    <saida>/depth/000000.png             cinza de 16 bits; metros = valor * depth_scale
                                         (ou .npy float32 em metros); 0 = sem medida
    <saida>/annotations.json             COCO (images, annotations, categories)

O rotulo sai do mesmo estado que gerou a imagem: mascara e caixa 2D vem da
segmentacao renderizada (ja com oclusao), pose e caixa 3D vem da cinematica.

O que a mesma semente repete, na mesma maquina e versao: annotations.json, mascaras
e profundidade saem iguais byte a byte (o renderizador de rotulos roda sem
antisserrilhado). A imagem RGB pode variar em 1 nivel de 255 em poucos pixels. Medido
em 400 conjuntos numa RTX 5060 (NVIDIA 621.24): com a cena da CPU identica byte a
byte, o driver devolve ora um valor, ora o vizinho, nos mesmos pixels. Com
antisserrilhado 4x foram 33 quadros em 1497; sem antisserrilhado, ou sem sombra,
nenhum. O antisserrilhado e as sombras ficam ligados: desligar mudaria a imagem.

Limites: as poses sorteadas nao passam pela fisica (objetos podem flutuar ou se
atravessar); a camera e de furo ideal (ver learn/camera.py); o ruido e opcional,
gaussiano, com parametros de quem chama.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import quoteattr

import mujoco
import numpy as np

from bancada.learn.camera import (
    CameraRenderer,
    CameraSpec,
    Frame,
    SceneObject,
    SensorNoise,
    camera_mjcf_fragment,
    look_at_quat,
)
from bancada.parts.sensors import Camera
from bancada.robot.compile import rotation_from_rpy

# Casas decimais dos numeros reais no JSON. 1e-6 m e 1e-6 px estao muito abaixo do
# que a renderizacao resolve, e arredondar deixa o annotations.json igual byte a byte
# entre execucoes com a mesma semente.
_JSON_DECIMALS = 6
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class SyntheticError(ValueError):
    pass


# --------------------------------------------------------------------------- PNG


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)


def write_png(path: Path, image: np.ndarray) -> None:
    """Grava PNG sem dependencia externa (zlib da biblioteca padrao).

    Aceita (H, W, 3) uint8 (RGB), (H, W) uint8 e (H, W) uint16 (cinza). Formato do
    PNG (ISO/IEC 15948): assinatura, IHDR, IDAT (linhas com um byte de filtro, aqui
    sempre 0 = sem filtro, comprimidas com deflate), IEND. Amostras de 16 bits vao
    em big-endian.
    """
    if image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3:
        bit_depth, color_type, raw = 8, 2, image
    elif image.dtype == np.uint8 and image.ndim == 2:
        bit_depth, color_type, raw = 8, 0, image
    elif image.dtype == np.uint16 and image.ndim == 2:
        bit_depth, color_type, raw = 16, 0, image.astype(">u2")
    else:
        raise SyntheticError(
            f"write_png: formato não suportado (dtype {image.dtype}, forma {image.shape})"
        )
    height, width = image.shape[:2]
    rows = np.ascontiguousarray(raw).reshape(height, -1).view(np.uint8)
    filtered = np.zeros((height, rows.shape[1] + 1), dtype=np.uint8)
    filtered[:, 1:] = rows
    header = struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0)
    blob = (
        _PNG_SIGNATURE
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(filtered.tobytes(), 6))
        + _png_chunk(b"IEND", b"")
    )
    Path(path).write_bytes(blob)


def read_png(path: Path) -> np.ndarray:
    """Le de volta um PNG gravado por `write_png` (so sem filtro e sem entrelace)."""
    blob = Path(path).read_bytes()
    if blob[:8] != _PNG_SIGNATURE:
        raise SyntheticError(f"{path}: não é um PNG")
    offset, header, payload = 8, None, b""
    while offset < len(blob):
        (length,) = struct.unpack(">I", blob[offset : offset + 4])
        kind = blob[offset + 4 : offset + 8]
        chunk = blob[offset + 8 : offset + 8 + length]
        (crc,) = struct.unpack(">I", blob[offset + 8 + length : offset + 12 + length])
        if crc != zlib.crc32(kind + chunk) & 0xFFFFFFFF:
            raise SyntheticError(f"{path}: CRC errado no bloco {kind!r}")
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", chunk)
        elif kind == b"IDAT":
            payload += chunk
        offset += 12 + length
    if header is None:
        raise SyntheticError(f"{path}: PNG sem IHDR")
    width, height, bit_depth, color_type, _, _, interlace = header
    layouts = {(8, 2): (3, np.uint8), (8, 0): (1, np.uint8), (16, 0): (1, ">u2")}
    if (bit_depth, color_type) not in layouts or interlace != 0:
        raise SyntheticError(f"{path}: variante de PNG que este leitor não cobre")
    channels, dtype = layouts[(bit_depth, color_type)]
    row_bytes = width * channels * (bit_depth // 8)
    data = np.frombuffer(zlib.decompress(payload), dtype=np.uint8).reshape(height, row_bytes + 1)
    if np.any(data[:, 0] != 0):
        raise SyntheticError(f"{path}: PNG com filtro de linha, que este leitor não cobre")
    pixels = np.frombuffer(data[:, 1:].tobytes(), dtype=dtype)
    shape = (height, width, 3) if channels == 3 else (height, width)
    return pixels.reshape(shape).astype(np.uint16 if bit_depth == 16 else np.uint8)


# --------------------------------------------------------------------------- RLE


def rle_encode(mask: np.ndarray) -> dict:
    """RLE nao comprimido do COCO: a mascara e lida coluna por coluna (ordem
    Fortran) e `counts` alterna comprimentos de corridas de 0 e de 1, comecando
    sempre por uma corrida de 0 (que pode ter comprimento 0)."""
    flat = np.asarray(mask, dtype=bool).ravel(order="F")
    change = np.nonzero(flat[1:] != flat[:-1])[0] + 1
    bounds = np.concatenate([[0], change, [len(flat)]])
    counts = np.diff(bounds).tolist()
    if len(flat) > 0 and flat[0]:
        counts = [0, *counts]
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": counts}


def rle_decode(rle: dict) -> np.ndarray:
    height, width = rle["size"]
    counts = rle["counts"]
    if sum(counts) != height * width:
        raise SyntheticError("RLE: a soma das corridas difere do número de pixels")
    values = np.zeros(len(counts), dtype=bool)
    values[1::2] = True
    return np.repeat(values, counts).reshape((height, width), order="F")


# --------------------------------------------------------------- cena de primitivas


@dataclass(frozen=True)
class Primitive:
    """Um solido simples da cena. Dimensoes em metros, pose no mundo.

    `size`: esfera (raio,); caixa (lado_x, lado_y, lado_z) inteiros, como em
    robot/schema.py; cilindro (raio, comprimento), eixo em z.
    `category=None`: o solido aparece na imagem (e oclui) mas nao e rotulado.
    """

    name: str
    shape: str
    size: tuple[float, ...]
    pos: tuple[float, float, float]
    category: str | None = None
    rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rgba: tuple[float, float, float, float] = (0.6, 0.6, 0.6, 1.0)


@dataclass(frozen=True)
class CheckerMaterial:
    """Material com textura xadrez procedural do MuJoCo, de duas cores."""

    name: str
    rgb1: tuple[float, float, float]
    rgb2: tuple[float, float, float]


def _fmt(values) -> str:
    return " ".join(f"{float(v):.9g}" for v in np.atleast_1d(values))


def _quat_from_rpy(rpy) -> np.ndarray:
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(rotation_from_rpy(tuple(rpy))).reshape(9))
    return quat


def primitive_scene(
    primitives: list[Primitive],
    camera_part: Camera,
    *,
    camera_pos=(0.0, 0.0, 0.0),
    camera_target=(1.0, 0.0, 0.0),
    camera_up=(0.0, 0.0, 1.0),
    camera_name: str = "camera",
    light_pos=(0.0, 0.0, 3.0),
    materials: tuple[CheckerMaterial, ...] = (),
    sphere_segments: tuple[int, int] = (128, 64),
) -> tuple[str, list[SceneObject]]:
    """MJCF de uma cena de solidos soltos vista por uma camera da biblioteca, e a
    lista de objetos rotulados (os que tem categoria).

    `sphere_segments`: fatias e pilhas com que o MuJoCo desenha esferas e cilindros.
    A esfera desenhada e um poliedro inscrito; com o padrao do MuJoCo (28 x 16) a
    silhueta mediu 1,2% menos area que o disco analitico, com 128 x 64, 0,1%
    (tests/test_synthetic_geometry.py).
    """
    names = [p.name for p in primitives]
    if len(set(names)) != len(names):
        raise SyntheticError("nomes de sólidos repetidos")
    assets, bodies, objects = [], [], []
    for material in materials:
        tex = quoteattr(material.name + "_tex")
        assets.append(
            f'    <texture name={tex} type="2d" builtin="checker" width="64" height="64" '
            f'rgb1="{_fmt(material.rgb1)}" rgb2="{_fmt(material.rgb2)}"/>'
        )
        assets.append(
            f"    <material name={quoteattr(material.name)} texture={tex} "
            'texuniform="true" texrepeat="8 8"/>'
        )
    for prim in primitives:
        if prim.shape == "sphere" and len(prim.size) == 1:
            shape = f'type="sphere" size="{_fmt(prim.size)}"'
        elif prim.shape == "box" and len(prim.size) == 3:
            shape = f'type="box" size="{_fmt(np.array(prim.size) / 2)}"'
        elif prim.shape == "cylinder" and len(prim.size) == 2:
            shape = f'type="cylinder" size="{_fmt([prim.size[0], prim.size[1] / 2])}"'
        else:
            raise SyntheticError(
                f"sólido '{prim.name}': forma '{prim.shape}' com {len(prim.size)} medidas "
                "não é válida (sphere: 1, box: 3, cylinder: 2)"
            )
        name = quoteattr(prim.name)
        bodies.append(
            f'    <body name={name} pos="{_fmt(prim.pos)}" quat="{_fmt(_quat_from_rpy(prim.rpy))}">'
        )
        bodies.append(f'      <geom name={name} {shape} rgba="{_fmt(prim.rgba)}"/>')
        bodies.append("    </body>")
        if prim.category is not None:
            objects.append(SceneObject(name=prim.name, category=prim.category, body=prim.name))
    camera = camera_mjcf_fragment(
        camera_part, camera_name, camera_pos, look_at_quat(camera_pos, camera_target, camera_up)
    )
    xml = "\n".join(
        [
            '<mujoco model="cena_sintetica">',
            "  <visual>",
            f'    <quality numslices="{sphere_segments[0]}" numstacks="{sphere_segments[1]}"/>',
            "  </visual>",
            "  <asset>",
            *assets,
            "  </asset>",
            "  <worldbody>",
            f'    <light name="luz" pos="{_fmt(light_pos)}" dir="0 0 -1"/>',
            f"    {camera}",
            *bodies,
            "  </worldbody>",
            "</mujoco>",
        ]
    )
    return xml, objects


# ------------------------------------------------------------------ randomizacao


@dataclass(frozen=True)
class PoseRange:
    """Faixa uniforme da pose de um objeto, no mundo: posicao (m) e rpy (rad,
    convencao do URDF, a mesma de robot/compile.py)."""

    xyz_min: tuple[float, float, float]
    xyz_max: tuple[float, float, float]
    rpy_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rpy_max: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class LightRange:
    """Faixa uniforme para todas as luzes do modelo: posicao (m, no mundo) e
    intensidade difusa (0 a 1, mesma nos tres canais). Com `target`, cada luz e
    apontada para esse ponto depois de sorteada a posicao."""

    pos_min: tuple[float, float, float]
    pos_max: tuple[float, float, float]
    intensity: tuple[float, float] = (0.5, 1.0)
    target: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class AppearanceRange:
    """Cor uniforme em [rgb_min, rgb_max] por objeto (todos os geoms do objeto
    recebem a mesma). Com `materials` (nomes de materiais do modelo), sorteia tambem
    entre "sem material" e cada um deles; a textura e modulada pela cor sorteada.
    `extra_geoms`: geoms fora dos objetos (chao, parede) que entram no sorteio."""

    rgb_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rgb_max: tuple[float, float, float] = (1.0, 1.0, 1.0)
    materials: tuple[str, ...] = ()
    extra_geoms: tuple[str, ...] = ()


@dataclass(frozen=True)
class CameraRange:
    """Camera numa casca esferica em torno de `target`, olhando para ele, com z do
    mundo para cima. Distancia em m; azimute e elevacao em rad, faixas uniformes
    (uniforme nos angulos, nao em area da esfera). Elevacao de +-90 graus nao vale
    (visada paralela a z). So para camera presa ao mundo."""

    target: tuple[float, float, float]
    distance: tuple[float, float]
    azimuth: tuple[float, float] = (-math.pi, math.pi)
    elevation: tuple[float, float] = (0.0, math.pi / 3)


@dataclass(frozen=True)
class DatasetConfig:
    n_images: int
    seed: int
    poses: dict[str, PoseRange] = field(default_factory=dict)  # nome do objeto -> faixa
    lights: LightRange | None = None
    appearance: AppearanceRange | None = None
    camera: CameraRange | None = None
    noise: SensorNoise | None = None
    # "png16": inteiro de 16 bits, metros = valor * depth_scale; "npy": float32 em m.
    depth_format: str = "png16"
    # Metros por unidade do PNG de profundidade. 0,001 (1 mm) alcanca 65,535 m;
    # o que passar disso e gravado como 0 (sem medida).
    depth_scale: float = 0.001


def _uniform(rng: np.random.Generator, low, high) -> np.ndarray:
    low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    if np.any(high < low):
        raise SyntheticError(
            f"faixa invertida: mínimo {low.tolist()} maior que máximo {high.tolist()}"
        )
    return rng.uniform(low, high)


class _Randomizer:
    """Aplica os sorteios no modelo e no estado. A ordem dos sorteios e fixa
    (camera, luzes, depois cada objeto na ordem da lista: pose e aparencia), para
    que a mesma semente de a mesma sequencia."""

    def __init__(self, model, data, camera: str, objects: list[SceneObject], config):
        self.model, self.data, self.objects, self.config = model, data, objects, config
        self.cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        by_name = {o.name: o for o in objects}
        for name in config.poses:
            if name not in by_name:
                raise SyntheticError(f"faixa de pose para objeto desconhecido '{name}'")
        if config.camera is not None and int(model.cam_bodyid[self.cam_id]) != 0:
            raise SyntheticError(
                "sorteio de câmera só vale para câmera presa ao mundo; esta está num corpo"
            )
        self.body_id = {
            o.name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, o.body) for o in objects
        }
        # Onde escrever a pose de cada objeto sorteado: junta livre (qpos) ou corpo
        # fixo no mundo (body_pos/body_quat do modelo).
        self.free_qpos: dict[str, int] = {}
        for name in config.poses:
            body = self.body_id[name]
            if int(model.body_parentid[body]) != 0:
                raise SyntheticError(
                    f"objeto '{name}': só dá para sortear pose de corpo filho direto do mundo"
                )
            njnt = int(model.body_jntnum[body])
            if njnt == 0:
                continue
            joint = int(model.body_jntadr[body])
            if njnt == 1 and int(model.jnt_type[joint]) == int(mujoco.mjtJoint.mjJNT_FREE):
                self.free_qpos[name] = int(model.jnt_qposadr[joint])
            else:
                raise SyntheticError(
                    f"objeto '{name}': sorteio de pose pede corpo fixo ou com junta livre"
                )
        self.material_ids = []
        self.extra_geoms = []
        if config.appearance is not None:
            for material in config.appearance.materials:
                mat_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, material)
                if mat_id < 0:
                    raise SyntheticError(f"material '{material}' não existe no modelo")
                self.material_ids.append(mat_id)
            for geom in config.appearance.extra_geoms:
                geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom)
                if geom_id < 0:
                    raise SyntheticError(f"geom '{geom}' não existe no modelo")
                self.extra_geoms.append(geom_id)

    def apply(self, rng: np.random.Generator, object_geoms: list[np.ndarray]) -> None:
        model, config = self.model, self.config
        if config.camera is not None:
            cam = config.camera
            distance = float(_uniform(rng, cam.distance[0], cam.distance[1]))
            azimuth = float(_uniform(rng, cam.azimuth[0], cam.azimuth[1]))
            elevation = float(_uniform(rng, cam.elevation[0], cam.elevation[1]))
            # Coordenadas esfericas em torno do alvo, z para cima.
            offset = distance * np.array(
                [
                    math.cos(elevation) * math.cos(azimuth),
                    math.cos(elevation) * math.sin(azimuth),
                    math.sin(elevation),
                ]
            )
            pos = np.array(cam.target, dtype=float) + offset
            model.cam_pos[self.cam_id] = pos
            model.cam_quat[self.cam_id] = look_at_quat(pos, cam.target)
        if config.lights is not None:
            lights = config.lights
            for light in range(model.nlight):
                pos = _uniform(rng, lights.pos_min, lights.pos_max)
                level = float(_uniform(rng, lights.intensity[0], lights.intensity[1]))
                model.light_pos[light] = pos
                model.light_diffuse[light] = level
                if lights.target is not None:
                    direction = np.array(lights.target, dtype=float) - pos
                    norm = np.linalg.norm(direction)
                    if norm > 0:
                        model.light_dir[light] = direction / norm
        for index, obj in enumerate(self.objects):
            if obj.name in config.poses:
                pose = config.poses[obj.name]
                xyz = _uniform(rng, pose.xyz_min, pose.xyz_max)
                quat = _quat_from_rpy(_uniform(rng, pose.rpy_min, pose.rpy_max))
                if obj.name in self.free_qpos:
                    adr = self.free_qpos[obj.name]
                    self.data.qpos[adr : adr + 3] = xyz
                    self.data.qpos[adr + 3 : adr + 7] = quat
                else:
                    model.body_pos[self.body_id[obj.name]] = xyz
                    model.body_quat[self.body_id[obj.name]] = quat
            if config.appearance is not None:
                self._appearance(rng, object_geoms[index])
        if config.appearance is not None:
            for geom_id in self.extra_geoms:
                self._appearance(rng, np.array([geom_id]))
        mujoco.mj_forward(model, self.data)

    def _appearance(self, rng: np.random.Generator, geoms: np.ndarray) -> None:
        look = self.config.appearance
        rgb = _uniform(rng, look.rgb_min, look.rgb_max)
        material = -1
        if self.material_ids:
            # Indice 0 = sem material; 1..n = materiais da lista.
            choice = int(rng.integers(0, len(self.material_ids) + 1))
            material = -1 if choice == 0 else self.material_ids[choice - 1]
        for geom in geoms:
            self.model.geom_rgba[geom, :3] = rgb
            self.model.geom_matid[geom] = material


# ---------------------------------------------------------------------- escrita


def _rounded(values):
    """Lista aninhada com os reais arredondados; NaN vira null no JSON."""
    array = np.asarray(values, dtype=float)
    if array.ndim == 0:
        value = float(array)
        return None if math.isnan(value) else round(value, _JSON_DECIMALS)
    return [_rounded(item) for item in array]


def depth_to_png16(depth_m: np.ndarray, scale: float) -> np.ndarray:
    """Profundidade em metros -> inteiro de 16 bits: valor = round(Z / scale).
    0 = sem medida (sem geometria, ou Z acima de 65535 * scale)."""
    units = np.rint(depth_m.astype(np.float64) / scale)
    units[units > 65535] = 0
    return units.astype(np.uint16)


def frame_records(frame: Frame, image_id: int, stem: str, depth_file: str) -> tuple[dict, list]:
    """Registro COCO da imagem e as anotacoes (sem `id`) dos objetos visiveis."""
    intr = frame.intrinsics
    objects = []
    annotations = []
    for label in frame.labels:
        objects.append(
            {
                "instance_id": label.instance_id,
                "name": label.name,
                "category_id": label.category_id,
                "visible_pixels": label.area,
                "position_camera": _rounded(label.position_cam),
                "rotation_camera": _rounded(label.rotation_cam),
                "box3d_camera": _rounded(label.box3d_cam),
                "box3d_pixels": _rounded(label.box3d_pixels),
            }
        )
        if label.bbox is None:
            continue
        annotations.append(
            {
                "image_id": image_id,
                "category_id": label.category_id,
                "bbox": list(label.bbox),
                "area": label.area,
                "iscrowd": 0,
                "segmentation": rle_encode(frame.instance_mask == label.instance_id),
                "instance_id": label.instance_id,
            }
        )
    image = {
        "id": image_id,
        "file_name": f"images/{stem}.png",
        "width": intr.width,
        "height": intr.height,
        "mask_instance_file": f"masks_instance/{stem}.png",
        "mask_class_file": f"masks_class/{stem}.png",
        "depth_file": depth_file,
        "intrinsics": {
            k: _rounded(v) if isinstance(v, float) else v for k, v in intr.as_dict().items()
        },
        "camera_position_world": _rounded(frame.camera_position_world),
        "camera_rotation_world": _rounded(frame.camera_rotation_world),
        "objects": objects,
    }
    return image, annotations


_CONVENTIONS = {
    "image": "linha 0 no topo; pixel (coluna j, linha i) cobre [j, j+1) x [i, i+1)",
    "bbox": "[x, y, largura, altura] em pixels, caixa justa da máscara visível",
    "segmentation": "RLE não comprimido do COCO (ordem por coluna, começa por zeros)",
    "camera_frame": "OpenCV: x para a direita, y para baixo, z para a frente",
    "projection": "u = fx * X / Z + cx; v = fy * Y / Z + cy",
    "pose": "p_camera = rotation_camera @ p_objeto + position_camera, em metros",
    "camera_pose": "p_mundo = camera_rotation_world @ p_camera + camera_position_world",
    "box3d": "8 vértices da caixa alinhada ao corpo, sem oclusão; null = atrás da câmera",
    "depth": "Z ao longo do eixo óptico, não ao longo do raio; 0 = sem medida",
}


def generate_dataset(
    model: mujoco.MjModel,
    camera: str,
    objects: list[SceneObject],
    out_dir: Path,
    config: DatasetConfig,
    *,
    categories: list[str] | None = None,
    camera_source: CameraSpec | None = None,
) -> Path:
    """Gera o conjunto em `out_dir` e devolve o caminho de annotations.json.

    O modelo recebido nao e alterado: o gerador trabalha numa copia. `camera_source`
    (de `learn.camera.camera_spec`) entra no JSON para registrar de que peca e de
    que fonte vieram resolucao e campo de visao.
    """
    if config.n_images < 1:
        raise SyntheticError("n_images tem que ser pelo menos 1")
    if config.depth_format not in ("png16", "npy"):
        raise SyntheticError("depth_format tem que ser 'png16' ou 'npy'")
    if config.depth_scale <= 0:
        raise SyntheticError("depth_scale tem que ser positivo")
    out_dir = Path(out_dir)
    for sub in ("images", "masks_instance", "masks_class", "depth"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    work = copy.copy(model)
    data = mujoco.MjData(work)
    mujoco.mj_forward(work, data)
    rng = np.random.default_rng(config.seed)
    randomizer = _Randomizer(work, data, camera, list(objects), config)

    images, annotations = [], []
    with CameraRenderer(work, camera, objects, categories=categories) as renderer:
        object_geoms = renderer.object_geoms
        for index in range(config.n_images):
            randomizer.apply(rng, object_geoms)
            frame = renderer.render(data, noise=config.noise, rng=rng)
            stem = f"{index:06d}"
            write_png(out_dir / "images" / f"{stem}.png", frame.rgb)
            write_png(out_dir / "masks_instance" / f"{stem}.png", frame.instance_mask)
            write_png(out_dir / "masks_class" / f"{stem}.png", frame.class_mask)
            if config.depth_format == "png16":
                depth_file = f"depth/{stem}.png"
                write_png(out_dir / depth_file, depth_to_png16(frame.depth, config.depth_scale))
            else:
                depth_file = f"depth/{stem}.npy"
                np.save(out_dir / depth_file, frame.depth)
            image, image_annotations = frame_records(frame, index + 1, stem, depth_file)
            images.append(image)
            for annotation in image_annotations:
                annotation["id"] = len(annotations) + 1
                annotations.append(annotation)
        category_list = [
            {"id": renderer.category_id(name), "name": name, "supercategory": "objeto"}
            for name in renderer.categories
        ]
        near, far = renderer.clip_range

    info = {
        "description": "Conjunto sintético gerado pelo bancada (learn/synthetic.py)",
        "seed": config.seed,
        "config": dataclasses.asdict(config),
        "depth": {
            "format": config.depth_format,
            "meters_per_unit": config.depth_scale if config.depth_format == "png16" else 1.0,
            "no_measure_value": 0,
        },
        "clip_range_m": [_rounded(near), _rounded(far)],
        "camera_part": camera_source.as_dict() if camera_source is not None else None,
        "not_modeled": [
            "distorção de lente",
            "obturador (rolling ou global)",
            "exposição e desfoque",
            "taxa de quadros (cada imagem é um instante)",
            "física das poses sorteadas (objetos podem flutuar ou se atravessar)",
        ],
        "conventions": _CONVENTIONS,
        "mujoco_version": mujoco.__version__,
    }
    document = {
        "info": info,
        "images": images,
        "annotations": annotations,
        "categories": category_list,
    }
    path = out_dir / "annotations.json"
    text = json.dumps(document, sort_keys=True, indent=1, ensure_ascii=False, allow_nan=False)
    path.write_bytes((text + "\n").encode("utf-8"))
    return path


# -------------------------------------------------------------------- validacao


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_coco(annotations_path: Path) -> list[str]:
    """Confere annotations.json contra o formato COCO e contra as mascaras gravadas.

    Devolve a lista de problemas (vazia = valido). Confere: campos obrigatorios e
    tipos; ids unicos; referencias a imagem e categoria existentes; caixa dentro da
    imagem; RLE do tamanho da imagem; e, relendo o PNG de instancias do disco, que a
    mascara do RLE e a do PNG sao a mesma, que `area` e a contagem de pixels dela,
    que `bbox` e a caixa justa dela e que a mascara de classes traz a categoria.
    """
    annotations_path = Path(annotations_path)
    root = annotations_path.parent
    problems: list[str] = []
    try:
        doc = json.loads(annotations_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"não consegui ler {annotations_path.name}: {exc}"]
    for key in ("images", "annotations", "categories"):
        if not isinstance(doc.get(key), list):
            problems.append(f"falta a lista '{key}'")
    if problems:
        return problems

    categories = {}
    for cat in doc["categories"]:
        if not _is_int(cat.get("id")) or not isinstance(cat.get("name"), str):
            problems.append(f"categoria malformada: {cat}")
        elif cat["id"] in categories or cat["id"] < 1:
            problems.append(f"id de categoria repetido ou menor que 1: {cat['id']}")
        else:
            categories[cat["id"]] = cat["name"]

    images, masks = {}, {}
    for image in doc["images"]:
        ok = (
            _is_int(image.get("id"))
            and isinstance(image.get("file_name"), str)
            and _is_int(image.get("width"))
            and _is_int(image.get("height"))
        )
        if not ok:
            problems.append(f"imagem malformada: {str(image)[:120]}")
            continue
        if image["id"] in images:
            problems.append(f"id de imagem repetido: {image['id']}")
            continue
        images[image["id"]] = image
        shape = (image["height"], image["width"])
        try:
            rgb = read_png(root / image["file_name"])
            if rgb.shape != (*shape, 3):
                problems.append(f"imagem {image['id']}: o PNG não tem o tamanho declarado")
            instance = read_png(root / image["mask_instance_file"])
            classes = read_png(root / image["mask_class_file"])
        except (OSError, KeyError, SyntheticError) as exc:
            problems.append(f"imagem {image['id']}: arquivo ausente ou ilegível ({exc})")
            continue
        if instance.shape != shape or classes.shape != shape:
            problems.append(f"imagem {image['id']}: máscara com tamanho diferente da imagem")
            continue
        masks[image["id"]] = (instance, classes)

    seen_ids = set()
    seen_instances = set()
    for ann in doc["annotations"]:
        tag = f"anotação {ann.get('id')}"
        required = ("id", "image_id", "category_id", "bbox", "area", "iscrowd", "segmentation")
        missing = [key for key in required if key not in ann]
        if missing:
            problems.append(f"{tag}: faltam os campos {missing}")
            continue
        if not _is_int(ann["id"]) or ann["id"] in seen_ids:
            problems.append(f"{tag}: id ausente, não inteiro ou repetido")
            continue
        seen_ids.add(ann["id"])
        if ann["image_id"] not in images:
            problems.append(f"{tag}: image_id {ann['image_id']} não existe")
            continue
        if ann["category_id"] not in categories:
            problems.append(f"{tag}: category_id {ann['category_id']} não existe")
        if ann["iscrowd"] not in (0, 1):
            problems.append(f"{tag}: iscrowd tem que ser 0 ou 1")
        image = images[ann["image_id"]]
        width, height = image["width"], image["height"]
        bbox = ann["bbox"]
        if not (
            isinstance(bbox, list)
            and len(bbox) == 4
            and all(isinstance(v, int | float) and not isinstance(v, bool) for v in bbox)
        ):
            problems.append(f"{tag}: bbox tem que ser [x, y, largura, altura]")
            continue
        x, y, w, h = bbox
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > width or y + h > height:
            problems.append(f"{tag}: bbox {bbox} fora da imagem {width}x{height}")
        rle = ann["segmentation"]
        if not (
            isinstance(rle, dict)
            and rle.get("size") == [height, width]
            and isinstance(rle.get("counts"), list)
            and all(_is_int(c) and c >= 0 for c in rle["counts"])
            and sum(rle["counts"]) == height * width
        ):
            problems.append(f"{tag}: segmentation não é um RLE do tamanho da imagem")
            continue
        mask = rle_decode(rle)
        pixels = int(mask.sum())
        if pixels == 0:
            problems.append(f"{tag}: máscara vazia")
            continue
        if ann["area"] != pixels:
            problems.append(f"{tag}: area {ann['area']} difere da soma da máscara {pixels}")
        rows, cols = np.nonzero(mask)
        tight = [int(cols.min()), int(rows.min())]
        tight += [int(cols.max()) - tight[0] + 1, int(rows.max()) - tight[1] + 1]
        if list(bbox) != tight:
            problems.append(f"{tag}: bbox {bbox} difere da caixa justa da máscara {tight}")
        if ann["image_id"] not in masks:
            continue
        instance, classes = masks[ann["image_id"]]
        instance_id = ann.get("instance_id")
        if not _is_int(instance_id) or instance_id < 1:
            problems.append(f"{tag}: falta instance_id para conferir com a máscara PNG")
            continue
        if (ann["image_id"], instance_id) in seen_instances:
            problems.append(f"{tag}: instância {instance_id} anotada duas vezes na imagem")
        seen_instances.add((ann["image_id"], instance_id))
        if not np.array_equal(instance == instance_id, mask):
            problems.append(f"{tag}: o RLE difere da máscara de instâncias gravada em PNG")
        elif np.any(classes[mask] != ann["category_id"]):
            problems.append(f"{tag}: a máscara de classes não traz a categoria da anotação")

    # Toda instancia presente num PNG tem que ter anotacao (nada rotulado a menos).
    for image_id, (instance, _) in masks.items():
        for instance_id in np.unique(instance):
            if instance_id != 0 and (image_id, int(instance_id)) not in seen_instances:
                problems.append(
                    f"imagem {image_id}: instância {int(instance_id)} está na máscara sem anotação"
                )
    return problems
