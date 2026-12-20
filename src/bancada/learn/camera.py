"""Camera simulada: peca da categoria `camera` -> camera do MuJoCo -> quadro rotulado.

O modelo e o de camera de furo (pinhole) ideal. Resolucao e campo de visao vem da
peca (com a fonte de cada numero). NAO sao modelados: distorcao de lente, obturador
(rolling/global), exposicao, desfoque, taxa de quadros (cada quadro e um instante) e
ruido (o ruido opcional de `SensorNoise` e parametro de quem chama, nao dado da peca).

Convencoes, usadas em todo o modulo:
- Imagem: linha 0 no topo. Coordenadas continuas (u, v) com u para a direita e v para
  baixo; o pixel da coluna j e linha i cobre [j, j+1) x [i, i+1), centro (j+0.5, i+0.5).
  O rasterizador marca o pixel quando o centro cai dentro da figura (conferido em
  tests/test_synthetic_geometry.py).
- Referencial da camera nas saidas: o do OpenCV (x direita, y para baixo, z para a
  frente, ao longo do eixo optico). A camera do MuJoCo usa x direita, y para cima e
  olha para -z; a troca e girar 180 graus em x: R_cv = R_mj @ diag(1, -1, -1).
- Projecao (semelhanca de triangulos da camera de furo):
      u = fx * X / Z + cx        v = fy * Y / Z + cy
- Profundidade: Z em metros (distancia ao longo do eixo optico, nao ao longo do raio).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import mujoco
import numpy as np

from bancada.parts.sensors import Camera

# Lado do pixel usado so para escrever `focal` e `sensorsize` no MJCF. O MuJoCo pede
# os dois em unidade de comprimento, mas a imagem so depende da razao entre eles
# (focal / sensorsize = fx / largura). 1 micrometro e um valor nominal: a peca nao
# informa o tamanho do pixel, e este numero nao aparece em nenhuma saida.
_NOMINAL_PIXEL_PITCH = 1e-6
# Vertice com Z abaixo disto (m) esta no plano da camera ou atras dela: nao projeta.
_MIN_PROJECTION_DEPTH = 1e-9


class CameraError(ValueError):
    pass


@dataclass(frozen=True)
class Intrinsics:
    """Intrinsecos da camera de furo, em pixels."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def matrix(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    def project(self, points_cam: np.ndarray) -> np.ndarray:
        """Projeta pontos (N, 3) do referencial da camera (OpenCV) em (u, v).

        Ponto no plano da camera ou atras dela (Z <= 0) nao tem imagem: sai NaN.
        """
        pts = np.asarray(points_cam, dtype=float).reshape(-1, 3)
        out = np.full((len(pts), 2), np.nan)
        ok = pts[:, 2] > _MIN_PROJECTION_DEPTH
        out[ok, 0] = self.fx * pts[ok, 0] / pts[ok, 2] + self.cx
        out[ok, 1] = self.fy * pts[ok, 1] / pts[ok, 2] + self.cy
        return out

    def as_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
        }


@dataclass(frozen=True)
class CameraSpec:
    """O que a simulacao usa de uma peca `camera`, com a origem de cada numero."""

    part_id: str
    intrinsics: Intrinsics
    # True quando a peca nao traz fov_vertical e fy foi posto igual a fx.
    square_pixels_assumed: bool
    # Taxa maxima da peca (Hz). Guardada para quem agenda quadros; este modulo
    # renderiza instantes e nao a usa.
    frame_rate_hz: float
    # Campo da peca -> fonte (url, pagina, nota) e confianca, como vieram do arquivo.
    sources: dict[str, dict] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "part_id": self.part_id,
            "intrinsics": self.intrinsics.as_dict(),
            "square_pixels_assumed": self.square_pixels_assumed,
            "frame_rate_hz": self.frame_rate_hz,
            "sources": self.sources,
        }


def camera_spec(part: Camera) -> CameraSpec:
    """Intrinsecos a partir da resolucao e do campo de visao da peca.

    Camera de furo com o eixo optico no centro da imagem: a borda da imagem fica a
    meia largura do centro e e vista sob meio campo de visao, entao
        tan(fov_h / 2) = (W / 2) / fx   =>   fx = (W / 2) / tan(fov_h / 2)
        tan(fov_v / 2) = (H / 2) / fy   =>   fy = (H / 2) / tan(fov_v / 2)
        cx = W / 2,  cy = H / 2
    Sem fov_vertical na peca, supoe-se pixel quadrado (fy = fx) e isso fica
    registrado em `square_pixels_assumed`. `focal_length` da peca nao e usado: sem o
    tamanho do pixel ele nao determina a imagem.
    """
    width, height = part.resolution_horizontal, part.resolution_vertical
    fov_h = part.fov_horizontal.si
    if not 0.0 < fov_h < math.pi:
        raise CameraError(
            f"peça '{part.id}': fov_horizontal tem que estar entre 0 e 180 graus "
            "para o modelo de câmera de furo"
        )
    fx = (width / 2) / math.tan(fov_h / 2)
    sources = {"fov_horizontal": _source_of(part.fov_horizontal)}
    if part.fov_vertical is not None:
        fov_v = part.fov_vertical.si
        if not 0.0 < fov_v < math.pi:
            raise CameraError(
                f"peça '{part.id}': fov_vertical tem que estar entre 0 e 180 graus "
                "para o modelo de câmera de furo"
            )
        fy = (height / 2) / math.tan(fov_v / 2)
        sources["fov_vertical"] = _source_of(part.fov_vertical)
        assumed = False
    else:
        fy = fx
        assumed = True
    sources["frame_rate"] = _source_of(part.frame_rate)
    return CameraSpec(
        part_id=part.id,
        intrinsics=Intrinsics(width, height, fx, fy, width / 2, height / 2),
        square_pixels_assumed=assumed,
        frame_rate_hz=part.frame_rate.si,
        sources=sources,
    )


def _source_of(quantity) -> dict:
    return {
        "value": quantity.value,
        "unit": quantity.unit,
        "confidence": quantity.confidence.value,
        "source": quantity.source.model_dump(exclude_none=True),
    }


def look_at_quat(pos, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Quaternion (w, x, y, z) de uma camera do MuJoCo em `pos` olhando para `target`.

    A camera do MuJoCo olha para o -z do proprio referencial, com +y para cima:
        z_cam = (pos - target) / |pos - target|
        x_cam = up x z_cam (normalizado),  y_cam = z_cam x x_cam
    """
    back = np.asarray(pos, dtype=float) - np.asarray(target, dtype=float)
    norm = np.linalg.norm(back)
    if norm == 0.0:
        raise CameraError("look_at_quat: a câmera e o alvo estão no mesmo ponto")
    z_cam = back / norm
    x_cam = np.cross(np.asarray(up, dtype=float), z_cam)
    if np.linalg.norm(x_cam) < 1e-9:
        raise CameraError("look_at_quat: a direção de visada é paralela ao vetor 'up'")
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    rot = np.column_stack([x_cam, y_cam, z_cam])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(rot).reshape(9))
    return quat


def _fmt(values) -> str:
    return " ".join(f"{float(v):.9g}" for v in np.atleast_1d(values))


def camera_mjcf(
    part: Camera, name: str, pos=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0)
) -> ET.Element:
    """O elemento MJCF `<camera>` da peca, com `pos` e `quat` no corpo em que vai montada.

    Usa `resolution`, `focal` e `sensorsize` em vez de `fovy` porque so assim o
    MuJoCo aceita fx diferente de fy. Em pixels: fx = focal_x / sensorsize_x * W.
    """
    intr = camera_spec(part).intrinsics
    pitch = _NOMINAL_PIXEL_PITCH
    return ET.Element(
        "camera",
        {
            "name": name,
            "pos": _fmt(pos),
            "quat": _fmt(quat),
            "resolution": f"{intr.width} {intr.height}",
            "focal": _fmt([intr.fx * pitch, intr.fy * pitch]),
            "sensorsize": _fmt([intr.width * pitch, intr.height * pitch]),
        },
    )


def camera_mjcf_fragment(
    part: Camera, name: str, pos=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0)
) -> str:
    """O mesmo que `camera_mjcf`, em texto, para quem monta o MJCF por linhas."""
    return ET.tostring(camera_mjcf(part, name, pos, quat), encoding="unicode")


def add_camera_to_mjcf(
    xml: str,
    part: Camera,
    name: str,
    *,
    body: str | None = None,
    pos=(0.0, 0.0, 0.0),
    quat=(1.0, 0.0, 0.0, 0.0),
) -> str:
    """Devolve o MJCF com a camera da peca acrescentada ao corpo `body`.

    `body=None` prende a camera ao mundo. `pos` e `quat` sao dados no referencial do
    corpo. Serve para o MJCF de `robot.compile.build_mjcf` (texto) sem mexer nele.
    """
    root = ET.fromstring(xml)
    if body is None:
        parent = root.find("worldbody")
    else:
        parent = next((b for b in root.iter("body") if b.get("name") == body), None)
    if parent is None:
        raise CameraError(f"corpo '{body}' não existe no MJCF; não há onde montar a câmera")
    if any(c.get("name") == name for c in root.iter("camera")):
        raise CameraError(f"já existe uma câmera chamada '{name}' no MJCF")
    parent.append(camera_mjcf(part, name, pos, quat))
    return ET.tostring(root, encoding="unicode")


def intrinsics_from_model(
    model: mujoco.MjModel, camera: str, width: int | None = None, height: int | None = None
) -> Intrinsics:
    """Intrinsecos da camera `camera` como o MuJoCo vai desenha-la.

    Camera com `sensorsize` (as de `camera_mjcf`): fx = focal_x / sensorsize_x * W,
    idem em y, e a resolucao e a do modelo. Camera so com `fovy` (graus, vertical):
    pixel quadrado, fy = fx = (H / 2) / tan(fovy / 2), e a resolucao vem dos
    argumentos `width` e `height`.
    """
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    if cam_id < 0:
        raise CameraError(f"câmera '{camera}' não existe no modelo")
    if int(model.cam_projection[cam_id]) != int(mujoco.mjtProjection.mjPROJ_PERSPECTIVE):
        raise CameraError(f"câmera '{camera}': só a projeção em perspectiva é suportada")
    sensor = np.array(model.cam_sensorsize[cam_id], dtype=float)
    if sensor[0] > 0 and sensor[1] > 0:
        res_w, res_h = (int(v) for v in model.cam_resolution[cam_id])
        if (width, height) not in ((None, None), (res_w, res_h)):
            raise CameraError(
                f"câmera '{camera}': a resolução pedida ({width}x{height}) difere da "
                f"resolução do modelo ({res_w}x{res_h})"
            )
        focal_x, focal_y, principal_x, principal_y = (float(v) for v in model.cam_intrinsic[cam_id])
        if principal_x != 0.0 or principal_y != 0.0:
            raise CameraError(
                f"câmera '{camera}': ponto principal fora do centro não é suportado "
                "(não foi validado contra geometria conhecida)"
            )
        return Intrinsics(
            res_w,
            res_h,
            focal_x / sensor[0] * res_w,
            focal_y / sensor[1] * res_h,
            res_w / 2,
            res_h / 2,
        )
    if width is None or height is None:
        raise CameraError(f"câmera '{camera}' não tem resolução no modelo; informe width e height")
    focal = (height / 2) / math.tan(math.radians(float(model.cam_fovy[cam_id])) / 2)
    return Intrinsics(width, height, focal, focal, width / 2, height / 2)


@dataclass(frozen=True)
class SceneObject:
    """Um objeto rotulado: todos os geoms do corpo `body` e dos corpos filhos dele."""

    name: str
    category: str
    body: str


@dataclass(frozen=True)
class SensorNoise:
    """Ruido gaussiano aditivo, de media zero, independente por pixel.

    Parametros de quem chama: a categoria `camera` nao tem campo de ruido, entao
    estes numeros nao vem de peca e nao foram calibrados contra sensor real.
    """

    # Desvio padrao por canal, em niveis da escala de 8 bits (0 a 255).
    rgb_sigma: float = 0.0
    # Desvio padrao da profundidade, em metros, igual em toda a imagem.
    depth_sigma_m: float = 0.0


@dataclass(frozen=True)
class ObjectLabel:
    instance_id: int
    name: str
    category: str
    category_id: int
    # Caixa justa da mascara visivel, [x, y, w, h] em pixels (formato COCO), ou None
    # se nenhum pixel do objeto aparece (fora do quadro ou todo ocluido).
    bbox: tuple[int, int, int, int] | None
    # Pixels visiveis do objeto (depois de oclusao e recorte pela borda).
    area: int
    # Pose do corpo no referencial da camera (OpenCV): p_cam = R @ p_corpo + t.
    position_cam: np.ndarray
    rotation_cam: np.ndarray
    # Caixa 3D: os 8 vertices da caixa alinhada aos eixos do corpo que contem os
    # geoms do objeto, no referencial da camera (8, 3), e a projecao deles (8, 2).
    # Vertice atras da camera sai NaN na projecao. A caixa 3D ignora oclusao.
    box3d_cam: np.ndarray
    box3d_pixels: np.ndarray


@dataclass(frozen=True)
class Frame:
    rgb: np.ndarray  # (H, W, 3) uint8
    depth: np.ndarray  # (H, W) float32, metros ao longo do eixo optico; 0 = sem geometria
    instance_mask: np.ndarray  # (H, W) uint16; 0 = fundo, k = objects[k - 1]
    class_mask: np.ndarray  # (H, W) uint16; 0 = fundo, k = categories[k - 1]
    labels: list[ObjectLabel]
    intrinsics: Intrinsics
    # Pose da camera no mundo, referencial OpenCV: p_mundo = R @ p_cam + t.
    camera_position_world: np.ndarray
    camera_rotation_world: np.ndarray


# Troca entre o referencial de camera do MuJoCo (y para cima, olha para -z) e o do
# OpenCV (y para baixo, olha para +z): rotacao de 180 graus em torno de x.
_MJ_TO_CV = np.diag([1.0, -1.0, -1.0])


class CameraRenderer:
    """Renderizador offscreen de uma camera do modelo, com os rotulos do quadro.

    Guarda referencia ao `model` recebido (quem randomiza cor, luz ou pose altera esse
    mesmo objeto entre quadros). A unica coisa que o construtor muda no modelo e
    aumentar `vis.global_.offwidth/offheight` quando o framebuffer e menor que a imagem.
    Feche com `close()` ou use como gerenciador de contexto: o contexto OpenGL e do
    processo e nao e liberado sozinho de forma confiavel.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        camera: str,
        objects: list[SceneObject] | tuple[SceneObject, ...] = (),
        *,
        categories: list[str] | None = None,
        width: int | None = None,
        height: int | None = None,
    ):
        self.model = model
        self.camera = camera
        self.intrinsics = intrinsics_from_model(model, camera, width, height)
        self._cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        self.objects = list(objects)
        names = [o.name for o in self.objects]
        if len(set(names)) != len(names):
            raise CameraError("nomes de objetos repetidos")
        if len(self.objects) > 65535:
            raise CameraError("a máscara de 16 bits comporta no máximo 65535 objetos")
        # Sem lista explicita, as categorias saem em ordem alfabetica: o id de cada
        # classe nao depende da ordem em que os objetos foram listados.
        self.categories = (
            list(categories)
            if categories is not None
            else sorted({o.category for o in self.objects})
        )
        if len(set(self.categories)) != len(self.categories):
            raise CameraError("categorias repetidas")
        for obj in self.objects:
            if obj.category not in self.categories:
                raise CameraError(
                    f"objeto '{obj.name}': categoria '{obj.category}' não está na "
                    "lista de categorias"
                )
        self._category_id = {name: i + 1 for i, name in enumerate(self.categories)}

        # Corpo -> instancia (indice do objeto + 1). O geom herda a instancia do corpo
        # mais proximo, subindo a arvore, que seja raiz de um objeto.
        body_instance = np.zeros(model.nbody, dtype=np.int64)
        self._object_body: list[int] = []
        for index, obj in enumerate(self.objects):
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obj.body)
            if body_id <= 0:
                raise CameraError(
                    f"objeto '{obj.name}': corpo '{obj.body}' não existe no modelo "
                    "(o corpo do mundo não pode ser um objeto)"
                )
            if body_instance[body_id] != 0:
                raise CameraError(f"corpo '{obj.body}' usado por dois objetos")
            body_instance[body_id] = index + 1
            self._object_body.append(body_id)
        # Os corpos estao em ordem topologica (pai antes do filho), entao uma passada
        # propaga a instancia do pai para os filhos que nao sao raiz de outro objeto.
        for body_id in range(1, model.nbody):
            if body_instance[body_id] == 0:
                body_instance[body_id] = body_instance[model.body_parentid[body_id]]
        # Tabela geom -> instancia com uma casa a mais no fim: o id -1 (fundo) da
        # segmentacao indexa a ultima posicao, que vale 0.
        self._geom_instance = np.zeros(model.ngeom + 1, dtype=np.uint16)
        self._geom_instance[: model.ngeom] = body_instance[model.geom_bodyid]
        self._instance_class = np.zeros(len(self.objects) + 1, dtype=np.uint16)
        for index, obj in enumerate(self.objects):
            self._instance_class[index + 1] = self._category_id[obj.category]
        self.object_geoms = [
            np.nonzero(self._geom_instance[: model.ngeom] == index + 1)[0]
            for index in range(len(self.objects))
        ]

        intr = self.intrinsics
        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), intr.width)
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), intr.height)
        # Dois renderizadores. O de rotulos (segmentacao e profundidade) nao pode ter
        # antisserrilhado: com multiamostragem, onde duas superficies se encostam a
        # placa tira a media, dentro do pixel, das cores que codificam os ids, e a
        # media de dois ids e um terceiro id (medido aqui: pixels soltos da instancia
        # 1 na base da instancia 3 apoiada numa mesa, que estragavam a caixa 2D; ver
        # tests/test_synthetic_geometry.py), e a profundidade deixa de ser a do
        # centro do pixel.
        # O numero de amostras e lido do modelo na criacao do contexto, entao e
        # zerado so durante a criacao do renderizador de rotulos. O de RGB fica com
        # o antisserrilhado que o modelo pedir.
        samples = int(model.vis.quality.offsamples)
        model.vis.quality.offsamples = 0
        try:
            self._label_renderer = mujoco.Renderer(model, intr.height, intr.width)
        finally:
            model.vis.quality.offsamples = samples
        self._renderer = mujoco.Renderer(model, intr.height, intr.width)

    def __enter__(self) -> CameraRenderer:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._label_renderer is not None:
            self._label_renderer.close()
            self._label_renderer = None

    @property
    def clip_range(self) -> tuple[float, float]:
        """Planos de corte (perto, longe) em metros. Geometria mais perto que o
        primeiro ou mais longe que o segundo nao e desenhada. O MuJoCo os define
        como fracao do tamanho da cena: vis.map.znear/zfar vezes stat.extent."""
        extent = float(self.model.stat.extent)
        return float(self.model.vis.map.znear) * extent, float(self.model.vis.map.zfar) * extent

    def category_id(self, category: str) -> int:
        return self._category_id[category]

    def render(
        self,
        data: mujoco.MjData,
        *,
        noise: SensorNoise | None = None,
        rng: np.random.Generator | None = None,
    ) -> Frame:
        """Renderiza o estado de `data` (ja com mj_forward ou mj_step aplicado)."""
        if self._renderer is None:
            raise CameraError("o renderizador já foi fechado")
        self._renderer.update_scene(data, self.camera)
        rgb = self._renderer.render().copy()
        renderer = self._label_renderer

        # Segmentacao: por pixel, (id, tipo) do elemento desenhado; (-1, -1) no fundo.
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, self.camera)
        seg = renderer.render()
        renderer.disable_segmentation_rendering()
        geom_id = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
        instance_mask = self._geom_instance[geom_id]
        class_mask = self._instance_class[instance_mask]
        has_geometry = seg[..., 0] >= 0

        # Profundidade. O buffer do OpenGL guarda b em [0, 1], nao linear em Z. Com a
        # matriz de perspectiva do glFrustum (planos n e f) e o Z invertido que o
        # MuJoCo usa (b = 1 no plano perto, b = 0 no longe), a profundidade ao longo
        # do eixo optico e
        #     Z = n * f / (n + b * (f - n))
        # (inverter z_ndc = (A * Z + B) / Z da matriz de projecao; no buffer classico,
        # b = 0 perto, a forma e Z = n * f / (f - b * (f - n))). O mujoco.Renderer ja
        # aplica essa conversao e devolve metros; aqui NAO se converte de novo.
        # tests/test_synthetic_geometry.py confere o resultado contra um plano e uma
        # esfera em distancia conhecida. Onde nao ha geometria o buffer vale o plano
        # longe, que depende do tamanho da cena: esses pixels saem 0 (sem medida).
        renderer.enable_depth_rendering()
        renderer.update_scene(data, self.camera)
        depth = renderer.render().astype(np.float32)
        renderer.disable_depth_rendering()
        depth[~has_geometry] = 0.0

        if noise is not None and (noise.rgb_sigma > 0 or noise.depth_sigma_m > 0):
            if rng is None:
                raise CameraError("ruído de sensor pede um gerador com semente (rng)")
            if noise.rgb_sigma > 0:
                noisy = rgb.astype(np.float64) + rng.normal(0.0, noise.rgb_sigma, rgb.shape)
                rgb = np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
            if noise.depth_sigma_m > 0:
                noisy = depth + rng.normal(0.0, noise.depth_sigma_m, depth.shape)
                # Profundidade negativa nao existe; pixel sem geometria continua 0.
                depth = np.where(has_geometry, np.maximum(noisy, 0.0), 0.0).astype(np.float32)

        cam_pos = np.array(data.cam_xpos[self._cam_id])
        cam_rot = np.array(data.cam_xmat[self._cam_id]).reshape(3, 3) @ _MJ_TO_CV
        labels = [
            self._label(data, index, instance_mask, cam_pos, cam_rot)
            for index in range(len(self.objects))
        ]
        return Frame(
            rgb=rgb,
            depth=depth,
            instance_mask=instance_mask,
            class_mask=class_mask,
            labels=labels,
            intrinsics=self.intrinsics,
            camera_position_world=cam_pos,
            camera_rotation_world=cam_rot,
        )

    def _label(self, data, index, instance_mask, cam_pos, cam_rot) -> ObjectLabel:
        obj = self.objects[index]
        body_id = self._object_body[index]
        body_pos = np.array(data.xpos[body_id])
        body_rot = np.array(data.xmat[body_id]).reshape(3, 3)
        # Mundo -> camera: p_cam = R_cam^T @ (p_mundo - t_cam).
        position_cam = cam_rot.T @ (body_pos - cam_pos)
        rotation_cam = cam_rot.T @ body_rot

        corners_body = self._box_corners_in_body(data, index, body_pos, body_rot)
        box3d_cam = (corners_body @ rotation_cam.T) + position_cam
        box3d_pixels = self.intrinsics.project(box3d_cam)

        rows, cols = np.nonzero(instance_mask == index + 1)
        if len(rows) == 0:
            bbox = None
        else:
            x0, y0 = int(cols.min()), int(rows.min())
            bbox = (x0, y0, int(cols.max()) - x0 + 1, int(rows.max()) - y0 + 1)
        return ObjectLabel(
            instance_id=index + 1,
            name=obj.name,
            category=obj.category,
            category_id=self._category_id[obj.category],
            bbox=bbox,
            area=len(rows),
            position_cam=position_cam,
            rotation_cam=rotation_cam,
            box3d_cam=box3d_cam,
            box3d_pixels=box3d_pixels,
        )

    def _box_corners_in_body(self, data, index, body_pos, body_rot) -> np.ndarray:
        """Os 8 vertices, no referencial do corpo, da menor caixa alinhada aos eixos
        do corpo que contem as caixas envolventes (`geom_aabb`: centro e meias
        medidas, no referencial do geom) de todos os geoms do objeto."""
        signs = np.array(
            [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float
        )
        geoms = self.object_geoms[index]
        if len(geoms) == 0:
            return np.zeros((8, 3))
        low = np.full(3, np.inf)
        high = np.full(3, -np.inf)
        for geom in geoms:
            center, half = self.model.geom_aabb[geom, :3], self.model.geom_aabb[geom, 3:]
            local = center + signs * half
            world = local @ np.array(data.geom_xmat[geom]).reshape(3, 3).T + data.geom_xpos[geom]
            in_body = (world - body_pos) @ body_rot
            low = np.minimum(low, in_body.min(axis=0))
            high = np.maximum(high, in_body.max(axis=0))
        center, half = (low + high) / 2, (high - low) / 2
        return center + signs * half
