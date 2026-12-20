"""Camera simulada conferida contra geometria conhecida (criterio da Fase 7).

Cena de todos os testes: camera na origem do mundo olhando para +x, z para cima.
No referencial da camera (OpenCV): Z = x do mundo, X = -y do mundo, Y = -z do mundo.

As tolerancias em pixels saem da discretizacao, nao de ajuste: a borda de uma
figura cai em qualquer lugar dentro de um pixel, entao cada aresta da caixa pode
errar ate 1 px e a area ate (perimetro x 1 px).
"""

import math
import os
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from bancada.learn.camera import (
    CameraError,
    CameraRenderer,
    SceneObject,
    SensorNoise,
    add_camera_to_mjcf,
    camera_spec,
    intrinsics_from_model,
    look_at_quat,
)
from bancada.learn.synthetic import Primitive, primitive_scene
from bancada.parts import load_part
from bancada.robot.compile import build_mjcf
from tests import vehicle

FIXTURES = Path(__file__).parent / "fixtures" / "synthetic"
# Tolerancia de cada aresta de caixa 2D, em pixels (ver o cabecalho).
EDGE_TOL_PX = 1.0


def camera_part():
    """Camera ficticia de 640 x 480 e 60 graus na horizontal, pixel quadrado."""
    return load_part(FIXTURES / "camera_teste.yaml")


def wide_camera():
    """A mesma, com fov_vertical declarado e incompativel com pixel quadrado
    (fx diferente de fy), em 1280 x 720: exercita o caminho geral."""
    base = camera_part()
    return base.model_copy(
        update={
            "id": "teste.camera-sintetica-larga",
            "resolution_horizontal": 1280,
            "resolution_vertical": 720,
            "fov_horizontal": base.fov_horizontal.model_copy(update={"value": 90.0}),
            "fov_vertical": base.fov_horizontal.model_copy(update={"value": 50.0}),
        }
    )


@pytest.fixture(scope="module")
def can_render():
    """Pula os testes de imagem, dizendo o motivo, onde nao ha contexto OpenGL
    (por exemplo Linux sem tela e sem MUJOCO_GL=egl ou osmesa).

    Pular esconde que o criterio da Fase 7 nao foi conferido naquela maquina. Com
    BANCADA_REQUIRE_RENDER=1 no ambiente (para o CI), a falta de contexto vira falha.
    """
    # A sondagem roda num subprocesso: num Linux sem tela o MuJoCo pode abortar o
    # processo (SIGABRT no GLFW) em vez de levantar excecao, o que derrubaria o pytest.
    probe = (
        "import mujoco; m = mujoco.MjModel.from_xml_string('<mujoco><worldbody/></mujoco>'); "
        "mujoco.Renderer(m, 8, 8).close()"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe], capture_output=True, text=True, timeout=120
        )
        failure = (
            None
            if proc.returncode == 0
            else (f"código {proc.returncode}: {(proc.stderr or proc.stdout).strip()[-300:]}")
        )
    except subprocess.TimeoutExpired:
        failure = "a sondagem passou de 120 s"
    if failure is not None:
        reason = f"mujoco.Renderer não criou contexto OpenGL aqui ({failure})"
        if os.environ.get("BANCADA_REQUIRE_RENDER", "") == "1":
            pytest.fail(reason)
        pytest.skip(reason)


def render(primitives, part=None, **scene_kwargs):
    part = part or camera_part()
    xml, objects = primitive_scene(primitives, part, **scene_kwargs)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with CameraRenderer(model, "camera", objects) as renderer:
        return renderer.render(data)


def bbox_edges(label):
    """Caixa [x, y, w, h] -> (esquerda, direita, topo, base) em coordenadas continuas."""
    x, y, w, h = label.bbox
    return np.array([x, x + w, y, y + h], dtype=float)


# ------------------------------------------------------------------ sem renderizar


def test_intrinsics_come_from_part_resolution_and_fov():
    spec = camera_spec(camera_part())
    intr = spec.intrinsics
    # fx = (W / 2) / tan(fov_h / 2): 320 / tan(30 graus) = 320 * sqrt(3).
    assert intr.fx == pytest.approx(320 * math.sqrt(3))
    assert intr.fy == pytest.approx(intr.fx)
    assert (intr.width, intr.height, intr.cx, intr.cy) == (640, 480, 320, 240)
    assert spec.square_pixels_assumed
    assert spec.frame_rate_hz == pytest.approx(30)
    # A fonte do numero acompanha o intrinseco.
    assert spec.sources["fov_horizontal"]["source"] == {
        "url": "https://example.com/ficticio.pdf",
        "page": 2,
    }


def test_intrinsics_with_vertical_fov_do_not_assume_square_pixels():
    spec = camera_spec(wide_camera())
    assert not spec.square_pixels_assumed
    assert spec.intrinsics.fx == pytest.approx(640 / math.tan(math.radians(45)))
    assert spec.intrinsics.fy == pytest.approx(360 / math.tan(math.radians(25)))
    assert "fov_vertical" in spec.sources


def test_fictitious_library_camera_is_accepted():
    part = vehicle.library()["teste.camera-ficticio"]
    intr = camera_spec(part).intrinsics
    assert intr.fx == pytest.approx(1 / math.tan(0.5))


def test_projection_matches_similar_triangles_and_rejects_points_behind():
    intr = camera_spec(camera_part()).intrinsics
    uv = intr.project(np.array([[0.0, 0.0, 2.0], [0.5, -0.25, 2.0], [0.1, 0.1, -1.0]]))
    assert uv[0] == pytest.approx([320, 240])
    assert uv[1] == pytest.approx([320 + intr.fx * 0.25, 240 - intr.fy * 0.125])
    assert np.all(np.isnan(uv[2]))


def test_look_at_points_minus_z_at_the_target():
    quat = look_at_quat((1.0, 2.0, 3.0), (4.0, 2.0, 3.0))
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, quat)
    rot = rot.reshape(3, 3)
    assert -rot[:, 2] == pytest.approx([1, 0, 0], abs=1e-12)  # olha para +x
    assert rot[:, 1] == pytest.approx([0, 0, 1], abs=1e-12)  # y da camera e o "para cima"
    with pytest.raises(CameraError):
        look_at_quat((0, 0, 0), (0, 0, 1))


def test_camera_mounts_on_a_compiled_robot_body():
    xml = build_mjcf(vehicle.robot(), vehicle.library(), vehicle.ramp(0.8))
    part = wide_camera()
    with_camera = add_camera_to_mjcf(
        xml,
        part,
        "frontal",
        body="chassi",
        pos=(0.15, 0.0, 0.05),
        quat=look_at_quat((0, 0, 0), (1, 0, 0)),
    )
    model = mujoco.MjModel.from_xml_string(with_camera)
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "frontal")
    chassis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chassi")
    assert model.cam_bodyid[cam_id] == chassis
    got = intrinsics_from_model(model, "frontal")
    want = camera_spec(part).intrinsics
    assert (got.width, got.height) == (1280, 720)
    # O modelo guarda focal e sensorsize em float32.
    assert got.fx == pytest.approx(want.fx, rel=1e-6)
    assert got.fy == pytest.approx(want.fy, rel=1e-6)
    # O resto do modelo continua o mesmo: so entrou a camera.
    assert model.nbody == mujoco.MjModel.from_xml_string(xml).nbody
    with pytest.raises(CameraError):
        add_camera_to_mjcf(xml, part, "frontal", body="nao_existe")
    with pytest.raises(CameraError):
        add_camera_to_mjcf(with_camera, part, "frontal", body="chassi")


def test_fovy_only_camera_gives_square_pixel_intrinsics():
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><camera name="c" fovy="40"/></worldbody></mujoco>'
    )
    intr = intrinsics_from_model(model, "c", 320, 240)
    assert intr.fy == pytest.approx(120 / math.tan(math.radians(20)), rel=1e-6)
    assert intr.fx == intr.fy
    with pytest.raises(CameraError):
        intrinsics_from_model(model, "c")
    with pytest.raises(CameraError):
        intrinsics_from_model(model, "outra", 320, 240)


# ------------------------------------------------------------------------- esfera

SPHERE_R = 0.1
SPHERE_D = 1.0


def sphere_apparent_radius(focal: float, radius: float, distance: float) -> float:
    """Raio, em pixels, do disco que uma esfera centrada no eixo optico ocupa.

    Derivacao: os raios que saem do centro da camera e tangenciam a esfera formam
    um cone de meio angulo alpha, com sen(alpha) = r / d (triangulo retangulo
    centro da camera, centro da esfera, ponto de tangencia). O plano da imagem fica
    a distancia f do centro, perpendicular ao eixo do cone, e o corta num circulo de
    raio f * tan(alpha) = f * r / sqrt(d^2 - r^2). E maior que f * r / d (a projecao
    do equador): a camera ve o contorno de tangencia, que fica antes do centro.
    """
    return focal * radius / math.sqrt(distance**2 - radius**2)


def test_sphere_mask_area_and_box_match_the_tangent_cone(can_render):
    frame = render([Primitive("bola", "sphere", (SPHERE_R,), (SPHERE_D, 0, 0), "bola")])
    intr = frame.intrinsics
    a = sphere_apparent_radius(intr.fx, SPHERE_R, SPHERE_D)
    label = frame.labels[0]

    want_edges = [intr.cx - a, intr.cx + a, intr.cy - a, intr.cy + a]
    edge_error = np.abs(bbox_edges(label) - want_edges)
    assert edge_error.max() <= EDGE_TOL_PX

    want_area = math.pi * a**2
    area_tol = 2 * math.pi * a  # perimetro x 1 px
    assert abs(label.area - want_area) <= area_tol
    # Medido num PC (RTX 5060, GLFW sobre WGL): arestas a 0,30 px e area 0,09%
    # abaixo. Nao viram limite do teste: outro rasterizador (EGL, OSMesa) pode
    # decidir os pixels de borda de outro jeito, dentro da tolerancia acima.
    assert label.area == int((frame.instance_mask == 1).sum())


def test_default_sphere_tessellation_loses_area(can_render):
    """O que justifica `sphere_segments`: com o padrao do MuJoCo (28 x 16) a esfera
    desenhada e um poliedro inscrito e a silhueta fica menor que o disco."""
    prim = [Primitive("bola", "sphere", (SPHERE_R,), (SPHERE_D, 0, 0), "bola")]
    coarse = render(prim, sphere_segments=(28, 16)).labels[0].area
    fine = render(prim).labels[0].area
    a = sphere_apparent_radius(camera_spec(camera_part()).intrinsics.fx, SPHERE_R, SPHERE_D)
    want = math.pi * a**2
    # Medido: 1,2% a menos com 28 x 16 e 0,09% a menos com 128 x 64. Um poligono
    # regular de 28 lados inscrito ja perde 1 - sen(2 pi / 28) / (2 pi / 28) = 0,8%.
    assert coarse < fine <= want + 2 * math.pi * a
    assert (want - coarse) / want > 0.005


def test_sphere_with_unequal_focals_is_an_ellipse_at_1280x720(can_render):
    # fx != fy: o cone de tangencia e o mesmo, mas o plano da imagem tem escalas
    # diferentes em u e v, entao o disco vira elipse de semieixos a_x e a_y.
    # 1280 x 720 passa do framebuffer padrao do MuJoCo (640 x 480).
    frame = render(
        [Primitive("bola", "sphere", (SPHERE_R,), (SPHERE_D, 0, 0), "bola")], wide_camera()
    )
    intr = frame.intrinsics
    assert frame.rgb.shape == (720, 1280, 3)
    ax = sphere_apparent_radius(intr.fx, SPHERE_R, SPHERE_D)
    ay = sphere_apparent_radius(intr.fy, SPHERE_R, SPHERE_D)
    label = frame.labels[0]
    want_edges = [intr.cx - ax, intr.cx + ax, intr.cy - ay, intr.cy + ay]
    assert np.abs(bbox_edges(label) - want_edges).max() <= EDGE_TOL_PX
    # Perimetro da elipse limitado por cima por 2 * pi * max(ax, ay).
    assert abs(label.area - math.pi * ax * ay) <= 2 * math.pi * max(ax, ay)


def test_depth_at_sphere_center_is_distance_minus_radius(can_render):
    frame = render([Primitive("bola", "sphere", (SPHERE_R,), (SPHERE_D, 0, 0), "bola")])
    # O eixo optico cai no canto comum dos 4 pixels centrais (cx = 320, cy = 240).
    # O centro de cada um esta a 0,5 px do eixo; ali a superficie da esfera esta
    # x^2 / (2 r) ~ 3e-6 m mais longe, abaixo da tolerancia.
    center = frame.depth[239:241, 319:321]
    assert center == pytest.approx(SPHERE_D - SPHERE_R, abs=1e-4)
    # Fora da esfera nao ha geometria: profundidade 0 (sem medida), nao o plano longe.
    assert frame.depth[0, 0] == 0.0
    assert frame.instance_mask[0, 0] == 0


def test_depth_is_along_the_optical_axis_not_along_the_ray(can_render):
    # Parede plana perpendicular ao eixo, face da frente em x = 2 m, cobrindo a
    # imagem inteira. Z e 2 m em todo pixel; ao longo do raio, o canto da imagem
    # estaria a 2 * sqrt(1 + tan(30)^2 + tan(23,4)^2) = 2,47 m.
    wall = Primitive("parede", "box", (0.2, 10.0, 10.0), (2.1, 0, 0), "parede")
    frame = render([wall])
    assert np.all(frame.instance_mask == 1)
    assert float(np.abs(frame.depth - 2.0).max()) < 2e-4
    # Outra distancia, nao redonda, para o acerto nao depender de 2,0 ser exato.
    frame = render([Primitive("parede", "box", (0.2, 10.0, 10.0), (1.837, 0, 0), "parede")])
    assert float(np.abs(frame.depth - 1.737).max()) < 2e-4


# --------------------------------------------------------------------------- cubo


def cube_vertices_cam(center_world, side):
    """Vertices de um cubo alinhado ao mundo, no referencial da camera dos testes
    (Z = x, X = -y, Y = -z do mundo)."""
    half = side / 2
    out = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                x = center_world[0] + sx * half
                y = center_world[1] + sy * half
                z = center_world[2] + sz * half
                out.append([-y, -z, x])
    return np.array(out)


def test_front_facing_cube_box_matches_projected_vertices(can_render):
    center, side = (1.0, 0.0, 0.0), 0.2
    frame = render([Primitive("cubo", "box", (side,) * 3, center, "cubo")])
    intr = frame.intrinsics
    label = frame.labels[0]
    # De frente e centrado so a face da frente aparece (Z = 0,9): a caixa 2D e a
    # projecao dela, +-fx * 0,1 / 0,9, e a mascara e o quadrado cheio.
    half_px = intr.fx * (side / 2) / (center[0] - side / 2)
    want_edges = [intr.cx - half_px, intr.cx + half_px, intr.cy - half_px, intr.cy + half_px]
    assert np.abs(bbox_edges(label) - want_edges).max() <= EDGE_TOL_PX
    assert abs(label.area - (2 * half_px) ** 2) <= 4 * (2 * half_px)  # perimetro x 1 px
    # O mesmo pelos 8 vertices projetados a mao, e pela caixa 3D do rotulo.
    uv = intr.project(cube_vertices_cam(center, side))
    by_hand = [uv[:, 0].min(), uv[:, 0].max(), uv[:, 1].min(), uv[:, 1].max()]
    assert by_hand == pytest.approx(want_edges)
    assert np.sort(label.box3d_pixels, axis=0) == pytest.approx(np.sort(uv, axis=0), abs=1e-3)
    assert label.box3d_cam[:, 2].min() == pytest.approx(0.9, abs=1e-6)


def test_off_axis_cube_box_is_the_hull_of_all_eight_vertices(can_render):
    # Fora do eixo aparecem faces laterais: a caixa 2D e o min/max dos 8 vertices,
    # nao so da face da frente.
    center, side = (1.0, -0.3, 0.2), 0.1
    frame = render([Primitive("cubo", "box", (side,) * 3, center, "cubo")])
    intr = frame.intrinsics
    label = frame.labels[0]
    uv = intr.project(cube_vertices_cam(center, side))
    want_edges = [uv[:, 0].min(), uv[:, 0].max(), uv[:, 1].min(), uv[:, 1].max()]
    assert np.abs(bbox_edges(label) - want_edges).max() <= EDGE_TOL_PX
    box3d = label.box3d_pixels
    got_3d = [box3d[:, 0].min(), box3d[:, 0].max(), box3d[:, 1].min(), box3d[:, 1].max()]
    assert got_3d == pytest.approx(want_edges, abs=1e-3)
    # y do mundo negativo cai a direita do centro; z positivo, acima.
    assert label.bbox[0] > intr.cx
    assert label.bbox[1] + label.bbox[3] < intr.cy


def test_rotated_cube_pose_and_box_follow_the_body(can_render):
    # Cubo girado 30 graus em torno de z do mundo: a caixa 3D gira junto (e do
    # corpo, nao do mundo) e a pose no referencial da camera confere com a mao.
    yaw = math.radians(30)
    center, side = (1.2, 0.1, -0.05), 0.2
    frame = render([Primitive("cubo", "box", (side,) * 3, center, "cubo", rpy=(0, 0, yaw))])
    label = frame.labels[0]
    assert label.position_cam == pytest.approx([-center[1], -center[2], center[0]], abs=1e-9)
    # Eixo x do corpo no mundo: (cos, sen, 0) -> na camera: (-sen, 0, cos).
    assert label.rotation_cam[:, 0] == pytest.approx([-math.sin(yaw), 0, math.cos(yaw)], abs=1e-9)
    half = side / 2
    corners_world = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                x = center[0] + half * (sx * math.cos(yaw) - sy * math.sin(yaw))
                y = center[1] + half * (sx * math.sin(yaw) + sy * math.cos(yaw))
                corners_world.append([-y, -(center[2] + sz * half), x])
    uv = frame.intrinsics.project(np.array(corners_world))
    want_edges = [uv[:, 0].min(), uv[:, 0].max(), uv[:, 1].min(), uv[:, 1].max()]
    assert np.abs(bbox_edges(label) - want_edges).max() <= EDGE_TOL_PX
    assert np.sort(label.box3d_pixels, axis=0) == pytest.approx(np.sort(uv, axis=0), abs=1e-3)


# ------------------------------------------------------------- varios objetos


def test_two_objects_have_disjoint_masks_and_correct_ids(can_render):
    prims = [
        Primitive("bola", "sphere", (0.1,), (1.0, 0.25, 0.0), "esfera"),
        Primitive("cubo", "box", (0.15,) * 3, (1.0, -0.25, 0.0), "caixa"),
        Primitive("pilar", "cylinder", (0.03, 0.4), (1.5, 0.0, 0.0)),  # sem categoria
    ]
    frame = render(prims)
    intr = frame.intrinsics
    ball, cube = frame.labels
    assert (ball.instance_id, cube.instance_id) == (1, 2)
    # Categorias em ordem alfabetica: caixa = 1, esfera = 2.
    assert (ball.category_id, cube.category_id) == (2, 1)
    ball_mask = frame.instance_mask == 1
    cube_mask = frame.instance_mask == 2
    assert ball_mask.any() and cube_mask.any()
    assert not (ball_mask & cube_mask).any()
    assert set(np.unique(frame.instance_mask)) == {0, 1, 2}
    assert np.all(frame.class_mask[ball_mask] == 2)
    assert np.all(frame.class_mask[cube_mask] == 1)
    assert np.all(frame.class_mask[frame.instance_mask == 0] == 0)
    # O pilar sem categoria esta na imagem (tem profundidade) mas e fundo no rotulo.
    assert frame.instance_mask[240, 320] == 0
    assert frame.depth[240, 320] == pytest.approx(1.5 - 0.03, abs=1e-3)
    # Sinal da pose: o centro de cada objeto, projetado, cai na mascara dele.
    # (y do mundo positivo fica a esquerda na imagem.)
    for label in (ball, cube):
        u, v = intr.project(label.position_cam)[0]
        assert frame.instance_mask[int(v), int(u)] == label.instance_id
    assert ball.bbox[0] + ball.bbox[2] < intr.cx < cube.bbox[0]
    assert ball.area + cube.area == int((frame.instance_mask > 0).sum())


def test_label_edges_do_not_blend_into_other_instance_ids(can_render):
    # Com antisserrilhado (multiamostragem), onde um objeto encosta em outra
    # superficie o teste de profundidade varia de amostra para amostra dentro do
    # pixel, a placa tira a media das cores que codificam os ids e a media de dois
    # ids e um terceiro id. Nesta cena (caixa de instancia 3 apoiada numa mesa sem
    # rotulo, vista de cima e de lado) um mujoco.Renderer comum deu pixels soltos
    # das instancias 1 e 2 ao longo da base da caixa, e a caixa 2D das bolas ia de
    # x = 279 a 584 em vez de 512 a 584. CameraRenderer rotula sem multiamostragem:
    # cada mascara tem que caber na projecao da caixa 3D do proprio objeto.
    prims = [
        Primitive("mesa", "box", (2.0, 2.0, 0.02), (0.0, 0.0, -0.01)),
        Primitive("bola_1", "sphere", (0.05,), (0.0, 0.4, 0.3), "bola"),
        Primitive("bola_2", "sphere", (0.05,), (0.0, -0.4, 0.3), "bola"),
        Primitive("caixa", "box", (0.3, 0.2, 0.1), (0.0, 0.0, 0.05), "caixa", rpy=(0, 0, 0.5)),
    ]
    frame = render(prims, camera_pos=(0.8, 0.5, 0.7), camera_target=(0, 0, 0))
    assert set(np.unique(frame.instance_mask)) == {0, 1, 2, 3}
    for label in frame.labels:
        hull = label.box3d_pixels
        left, right, top, bottom = bbox_edges(label)
        assert left >= hull[:, 0].min() - EDGE_TOL_PX and right <= hull[:, 0].max() + EDGE_TOL_PX
        assert top >= hull[:, 1].min() - EDGE_TOL_PX and bottom <= hull[:, 1].max() + EDGE_TOL_PX
    # A caixa toca a casca da propria caixa 3D nos quatro lados (os vertices
    # extremos sao visiveis).
    box = frame.labels[2]
    hull = box.box3d_pixels
    want_edges = [hull[:, 0].min(), hull[:, 0].max(), hull[:, 1].min(), hull[:, 1].max()]
    assert np.abs(bbox_edges(box) - want_edges).max() <= EDGE_TOL_PX


def test_half_occluded_sphere_has_half_the_area(can_render):
    # Placa sem rotulo mais perto da camera, com a borda em y = 0 do mundo. Um
    # plano que contem o eixo optico projeta na reta u = cx a qualquer distancia,
    # entao a placa esconde exatamente a metade esquerda do disco (y > 0).
    prims = [
        Primitive("bola", "sphere", (SPHERE_R,), (SPHERE_D, 0, 0), "bola"),
        Primitive("placa", "box", (0.01, 0.5, 1.0), (0.5, 0.25, 0.0)),
    ]
    frame = render(prims)
    intr = frame.intrinsics
    a = sphere_apparent_radius(intr.fx, SPHERE_R, SPHERE_D)
    label = frame.labels[0]
    want_area = math.pi * a**2 / 2
    assert abs(label.area - want_area) <= math.pi * a + 2 * a  # perimetro do meio disco x 1 px
    want_edges = [intr.cx, intr.cx + a, intr.cy - a, intr.cy + a]
    assert np.abs(bbox_edges(label) - want_edges).max() <= EDGE_TOL_PX
    # A caixa 3D ignora a oclusao: continua a da esfera inteira.
    assert label.box3d_cam[:, 0].min() == pytest.approx(-SPHERE_R, abs=1e-6)
    # Na frente da metade escondida a profundidade e a da placa.
    assert frame.depth[240, 300] == pytest.approx(0.5 - 0.005, abs=1e-3)


def test_fully_hidden_or_out_of_view_object_has_no_box(can_render):
    prims = [
        Primitive("atras", "sphere", (0.05,), (2.0, 0, 0), "bola"),
        Primitive("fora", "sphere", (0.05,), (-1.0, 0, 0), "bola"),  # atras da camera
        Primitive("parede", "box", (0.02, 2.0, 2.0), (1.0, 0, 0)),
    ]
    frame = render(prims)
    hidden, behind = frame.labels
    assert hidden.bbox is None and hidden.area == 0
    assert behind.bbox is None and behind.area == 0
    assert np.all(np.isnan(behind.box3d_pixels))
    assert not np.isnan(hidden.box3d_pixels).any()


def test_child_body_geoms_belong_to_the_parent_object(can_render):
    # Objeto = corpo e filhos: como as esferas `mount_*` que robot/compile.py poe
    # nos corpos, os geoms de um corpo filho entram na mesma instancia.
    xml = add_camera_to_mjcf(
        """<mujoco><worldbody><light pos="0 0 3"/>
        <body name="pai" pos="1 0 0"><geom type="box" size="0.05 0.05 0.05"/>
          <body name="filho" pos="0 0.2 0"><geom type="sphere" size="0.05"/></body>
        </body></worldbody></mujoco>""",
        camera_part(),
        "camera",
        quat=look_at_quat((0, 0, 0), (1, 0, 0)),
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with CameraRenderer(model, "camera", [SceneObject("conjunto", "coisa", "pai")]) as renderer:
        frame = renderer.render(data)
    assert set(np.unique(frame.instance_mask)) == {0, 1}
    intr = frame.intrinsics
    # A borda esquerda e a da esfera filha (y = 0,25 do mundo, a 1 m): cerca de
    # fx * 0,25 px a esquerda do centro (3 px de folga: esfera fora do eixo).
    label = frame.labels[0]
    assert label.bbox[0] == pytest.approx(intr.cx - intr.fx * 0.25, abs=3)
    assert label.box3d_cam[:, 0].min() == pytest.approx(-0.25, abs=1e-6)
    assert label.box3d_cam[:, 0].max() == pytest.approx(0.05, abs=1e-6)
    with pytest.raises(CameraError):
        CameraRenderer(model, "camera", [SceneObject("x", "coisa", "nao_existe")])


# -------------------------------------------------------------------------- ruido


def test_sensor_noise_is_zero_mean_with_the_requested_sigma(can_render):
    wall = Primitive(
        "parede", "box", (0.2, 10.0, 10.0), (2.1, 0, 0), "parede", rgba=(0.5, 0.5, 0.5, 1)
    )
    xml, objects = primitive_scene([wall], camera_part())
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    noise = SensorNoise(rgb_sigma=4.0, depth_sigma_m=0.01)
    with CameraRenderer(model, "camera", objects) as renderer:
        clean = renderer.render(data)
        noisy = renderer.render(data, noise=noise, rng=np.random.default_rng(7))
        again = renderer.render(data, noise=noise, rng=np.random.default_rng(7))
        with pytest.raises(CameraError):
            renderer.render(data, noise=noise)
    # 307200 pixels: o erro padrao da media e sigma / sqrt(N) ~ 2e-5 m e o do desvio
    # sigma / sqrt(2 N) ~ 1e-5 m; as folgas abaixo sao mais de 5 vezes isso.
    depth_error = noisy.depth.astype(float) - clean.depth
    assert depth_error.mean() == pytest.approx(0.0, abs=2e-4)
    assert depth_error.std() == pytest.approx(0.01, rel=0.02)
    # RGB: a parede e clara o bastante para o corte em 0..255 nao pegar; o
    # arredondamento para inteiro soma 1/12 a variancia.
    rgb_error = noisy.rgb.astype(float) - clean.rgb
    assert clean.rgb.min() > 30 and clean.rgb.max() < 225
    assert rgb_error.mean() == pytest.approx(0.0, abs=0.05)
    assert rgb_error.std() == pytest.approx(math.sqrt(4.0**2 + 1 / 12), rel=0.02)
    # O ruido nao mexe nos rotulos, e a mesma semente repete o quadro.
    assert np.array_equal(noisy.instance_mask, clean.instance_mask)
    assert np.array_equal(noisy.rgb, again.rgb) and np.array_equal(noisy.depth, again.depth)
