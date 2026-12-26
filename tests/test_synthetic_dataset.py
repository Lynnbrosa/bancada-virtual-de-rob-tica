"""Gerador de conjunto sintetico: escrita em disco, semente, formato COCO."""

import json
import math

import mujoco
import numpy as np
import pytest

from bancada.learn.camera import SceneObject, SensorNoise, camera_spec
from bancada.learn.synthetic import (
    AppearanceRange,
    CameraRange,
    CheckerMaterial,
    DatasetConfig,
    LightRange,
    PoseRange,
    Primitive,
    SyntheticError,
    depth_to_png16,
    generate_dataset,
    primitive_scene,
    read_png,
    rle_decode,
    rle_encode,
    validate_coco,
    write_png,
)
from tests.test_synthetic_geometry import camera_part, can_render  # noqa: F401 - fixture

MATERIALS = (
    CheckerMaterial("xadrez_a", (0.9, 0.9, 0.9), (0.1, 0.1, 0.1)),
    CheckerMaterial("xadrez_b", (0.9, 0.2, 0.2), (0.2, 0.2, 0.9)),
)


def scene():
    """Mesa (sem rotulo), duas esferas e uma caixa sobre ela, camera presa ao mundo."""
    prims = [
        Primitive("mesa", "box", (1.0, 1.0, 0.02), (0.0, 0.0, -0.01)),
        Primitive("bola_a", "sphere", (0.05,), (0.1, 0.1, 0.05), "bola"),
        Primitive("bola_b", "sphere", (0.04,), (-0.1, 0.1, 0.04), "bola"),
        Primitive("caixa", "box", (0.1, 0.08, 0.06), (0.0, -0.15, 0.03), "caixa"),
    ]
    xml, objects = primitive_scene(
        prims,
        camera_part(),
        camera_pos=(1.0, 0.0, 0.6),
        camera_target=(0.0, 0.0, 0.0),
        materials=MATERIALS,
    )
    return mujoco.MjModel.from_xml_string(xml), objects


def config(seed=11, n_images=3, **changes):
    base = {
        "n_images": n_images,
        "seed": seed,
        "poses": {
            "bola_a": PoseRange((-0.3, -0.3, 0.05), (0.3, 0.3, 0.05)),
            "bola_b": PoseRange((-0.3, -0.3, 0.04), (0.3, 0.3, 0.04)),
            "caixa": PoseRange(
                (-0.3, -0.3, 0.03), (0.3, 0.3, 0.03), (0, 0, -math.pi), (0, 0, math.pi)
            ),
        },
        "lights": LightRange((-1, -1, 1.5), (1, 1, 3), (0.4, 1.0), target=(0, 0, 0)),
        "appearance": AppearanceRange(
            (0.2, 0.2, 0.2), (1, 1, 1), materials=("xadrez_a", "xadrez_b"), extra_geoms=("mesa",)
        ),
        "camera": CameraRange(
            (0, 0, 0), (0.9, 1.4), elevation=(math.radians(20), math.radians(70))
        ),
    }
    base.update(changes)
    return DatasetConfig(**base)


def tree_bytes(root):
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


# ----------------------------------------------------------------- sem renderizar


def test_png_roundtrip_rgb_and_16_bit(tmp_path):
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (7, 5, 3), dtype=np.uint8)
    gray16 = rng.integers(0, 65536, (7, 5), dtype=np.uint16)
    gray16[0, 0], gray16[0, 1] = 0, 65535
    gray8 = rng.integers(0, 256, (7, 5), dtype=np.uint8)
    for name, image in (("rgb", rgb), ("g16", gray16), ("g8", gray8)):
        write_png(tmp_path / f"{name}.png", image)
        back = read_png(tmp_path / f"{name}.png")
        assert back.dtype == image.dtype
        assert np.array_equal(back, image)
    with pytest.raises(SyntheticError):
        write_png(tmp_path / "x.png", np.zeros((2, 2), dtype=np.float32))
    (tmp_path / "lixo.png").write_bytes(b"nao e png")
    with pytest.raises(SyntheticError):
        read_png(tmp_path / "lixo.png")


def test_png_is_readable_by_an_independent_decoder(tmp_path):
    # O leitor do modulo so le o que o escritor do modulo grava; o Pillow, quando
    # instalado, confere que o arquivo e um PNG de verdade (16 bits em big-endian).
    image_module = pytest.importorskip("PIL.Image", exc_type=ImportError)
    rng = np.random.default_rng(1)
    rgb = rng.integers(0, 256, (9, 6, 3), dtype=np.uint8)
    gray16 = rng.integers(0, 65536, (9, 6), dtype=np.uint16)
    write_png(tmp_path / "rgb.png", rgb)
    write_png(tmp_path / "g16.png", gray16)
    with image_module.open(tmp_path / "rgb.png") as img:
        assert np.array_equal(np.asarray(img), rgb)
    with image_module.open(tmp_path / "g16.png") as img:
        assert np.array_equal(np.asarray(img).astype(np.uint16), gray16)


def test_rle_is_column_major_and_starts_with_zeros():
    mask = np.array([[0, 1, 1], [0, 0, 1]], dtype=bool)
    # Por coluna: 0 0 | 1 0 | 1 1  ->  dois zeros, um 1, um zero, dois 1.
    assert rle_encode(mask) == {"size": [2, 3], "counts": [2, 1, 1, 2]}
    # Mascara que comeca em 1: a primeira corrida (de zeros) tem comprimento 0.
    first = np.array([[1, 0], [1, 1]], dtype=bool)
    assert rle_encode(first)["counts"] == [0, 2, 1, 1]
    rng = np.random.default_rng(2)
    for _ in range(20):
        random_mask = rng.random((6, 9)) < 0.4
        assert np.array_equal(rle_decode(rle_encode(random_mask)), random_mask)
    assert rle_encode(np.zeros((3, 4), dtype=bool))["counts"] == [12]
    with pytest.raises(SyntheticError):
        rle_decode({"size": [2, 2], "counts": [3]})


def test_depth_png_scale_and_saturation():
    depth = np.array([[0.0, 1.2344, 1.2346], [65.535, 65.6, 0.0004]], dtype=np.float32)
    units = depth_to_png16(depth, 0.001)
    # round(Z / 0,001): 1,2344 m -> 1234; 1,2346 m -> 1235; acima de 65,535 m -> 0.
    assert units.tolist() == [[0, 1234, 1235], [65535, 0, 0]]
    assert units.dtype == np.uint16


def test_scene_builder_rejects_bad_primitives():
    with pytest.raises(SyntheticError):
        primitive_scene([Primitive("a", "sphere", (0.1, 0.2), (1, 0, 0))], camera_part())
    with pytest.raises(SyntheticError):
        primitive_scene(
            [
                Primitive("a", "sphere", (0.1,), (1, 0, 0)),
                Primitive("a", "sphere", (0.1,), (2, 0, 0)),
            ],
            camera_part(),
        )


# --------------------------------------------------------------------- conjunto


@pytest.fixture(scope="module")
def dataset(can_render, tmp_path_factory):  # noqa: F811
    model, objects = scene()
    root = tmp_path_factory.mktemp("conjunto")
    spec = camera_spec(camera_part())
    path = generate_dataset(model, "camera", objects, root, config(), camera_source=spec)
    return root, path, model, objects


def test_dataset_layout_and_coco_validation(dataset):
    root, path, _, _ = dataset
    assert validate_coco(path) == []
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert [c["name"] for c in doc["categories"]] == ["bola", "caixa"]
    assert [c["id"] for c in doc["categories"]] == [1, 2]
    assert len(doc["images"]) == 3
    assert len(doc["annotations"]) >= 3
    for image in doc["images"]:
        rgb = read_png(root / image["file_name"])
        assert rgb.shape == (480, 640, 3) and rgb.dtype == np.uint8
        assert read_png(root / image["mask_instance_file"]).dtype == np.uint16
        assert read_png(root / image["depth_file"]).dtype == np.uint16
        assert image["intrinsics"]["fx"] == pytest.approx(320 * math.sqrt(3), abs=1e-3)
    # A origem dos numeros da camera vai junto: peca, fonte, suposicao de pixel quadrado.
    camera = doc["info"]["camera_part"]
    assert camera["part_id"] == "teste.camera-sintetica"
    assert camera["square_pixels_assumed"] is True
    assert camera["sources"]["fov_horizontal"]["source"]["url"].startswith("https://example.com")
    assert doc["info"]["depth"] == {
        "format": "png16",
        "meters_per_unit": 0.001,
        "no_measure_value": 0,
    }
    # Nada de caminho absoluto nem data no arquivo.
    text = path.read_text(encoding="utf-8")
    assert str(root) not in text and root.name not in text


def test_annotations_agree_with_masks_depth_and_poses(dataset):
    root, path, _, _ = dataset
    doc = json.loads(path.read_text(encoding="utf-8"))
    by_image = {image["id"]: image for image in doc["images"]}
    for ann in doc["annotations"]:
        image = by_image[ann["image_id"]]
        instance = read_png(root / image["mask_instance_file"])
        mask = instance == ann["instance_id"]
        assert ann["area"] == int(mask.sum())
        x, y, w, h = ann["bbox"]
        assert mask[y : y + h, x : x + w].sum() == ann["area"]
        obj = next(o for o in image["objects"] if o["instance_id"] == ann["instance_id"])
        assert obj["category_id"] == ann["category_id"]
        # A caixa 2D visivel cabe na casca da caixa 3D projetada (1 px de folga):
        # a mascara e um subconjunto da projecao do solido, que cabe na caixa dele.
        corners = np.array(obj["box3d_pixels"], dtype=float)
        assert x >= corners[:, 0].min() - 1 and x + w <= corners[:, 0].max() + 1
        assert y >= corners[:, 1].min() - 1 and y + h <= corners[:, 1].max() + 1
        # Profundidade gravada dentro da mascara: entre a frente e o fundo da caixa
        # 3D do objeto (em Z da camera), com 1 mm de quantizacao.
        depth = read_png(root / image["depth_file"])[mask].astype(float) * 0.001
        z = np.array(obj["box3d_camera"])[:, 2]
        assert depth.min() >= z.min() - 0.002 and depth.max() <= z.max() + 0.002


def test_randomization_respects_the_declared_ranges(dataset):
    _, path, _, _ = dataset
    doc = json.loads(path.read_text(encoding="utf-8"))
    positions = []
    for image in doc["images"]:
        cam_pos = np.array(image["camera_position_world"])
        cam_rot = np.array(image["camera_rotation_world"])
        distance = np.linalg.norm(cam_pos)
        assert 0.9 - 1e-6 <= distance <= 1.4 + 1e-6
        elevation = math.asin(cam_pos[2] / distance)
        assert math.radians(20) - 1e-6 <= elevation <= math.radians(70) + 1e-6
        # A camera olha para o alvo (origem): o eixo z dela aponta de pos para 0.
        assert cam_rot[:, 2] == pytest.approx(-cam_pos / distance, abs=1e-5)
        for obj in image["objects"]:
            world = cam_rot @ np.array(obj["position_camera"]) + cam_pos
            assert np.all(np.abs(world[:2]) <= 0.3 + 1e-5)
            height = {"bola_a": 0.05, "bola_b": 0.04, "caixa": 0.03}[obj["name"]]
            assert world[2] == pytest.approx(height, abs=1e-5)
            positions.append(world)
    # As poses mudam de imagem para imagem.
    assert np.ptp(np.array(positions)[:, 0]) > 0.05


def test_same_seed_gives_identical_labels_and_other_seed_differs(dataset, tmp_path):
    root, _, model, objects = dataset
    spec = camera_spec(camera_part())
    generate_dataset(model, "camera", objects, tmp_path / "igual", config(), camera_source=spec)
    generate_dataset(
        model, "camera", objects, tmp_path / "outro", config(seed=12), camera_source=spec
    )
    first, same, other = (
        tree_bytes(root),
        tree_bytes(tmp_path / "igual"),
        tree_bytes(tmp_path / "outro"),
    )
    assert first.keys() == same.keys()
    # Tudo o que e rotulo repete byte a byte: anotacoes, mascaras e profundidade.
    labels = [k for k in first if not k.startswith("images/")]
    assert {k.split("/")[0] for k in labels} == {
        "annotations.json",
        "masks_instance",
        "masks_class",
        "depth",
    }
    assert [k for k in labels if first[k] != same[k]] == []
    # A imagem RGB nao: com antisserrilhado e sombra o driver de video arredonda alguns
    # pixels para o nivel vizinho de uma execucao para outra (ver learn/synthetic.py).
    # O limite de 1 nivel e o medido. O de pixels e empirico e folgado: o maximo visto
    # foi 3 por imagem; 30 e 0,01% dos 307200.
    for name in (k for k in first if k.startswith("images/")):
        a = read_png(root / name).astype(int)
        b = read_png(tmp_path / "igual" / name).astype(int)
        difference = np.abs(a - b)
        assert difference.max() <= 1, name
        assert (difference > 0).any(axis=-1).sum() <= 30, name
    assert first["annotations.json"] != other["annotations.json"]
    assert first["images/000000.png"] != other["images/000000.png"]


def test_generator_does_not_change_the_callers_model(can_render, tmp_path):  # noqa: F811
    model, objects = scene()
    before = (
        model.body_pos.copy(),
        model.geom_rgba.copy(),
        model.cam_pos.copy(),
        model.light_pos.copy(),
    )
    generate_dataset(model, "camera", objects, tmp_path, config(n_images=1))
    after = (model.body_pos, model.geom_rgba, model.cam_pos, model.light_pos)
    for a, b in zip(before, after, strict=True):
        assert np.array_equal(a, b)


def test_validator_catches_tampered_annotations(dataset, tmp_path):
    _, path, _, _ = dataset
    root = path.parent

    def problems_after(change):
        doc = json.loads(path.read_text(encoding="utf-8"))
        change(doc)
        # O arquivo adulterado fica ao lado do original para achar os PNGs.
        tampered = root / f"adulterado_{len(list(root.glob('adulterado_*')))}.json"
        tampered.write_text(json.dumps(doc), encoding="utf-8")
        found = validate_coco(tampered)
        tampered.unlink()
        return found

    def set_area(doc):
        doc["annotations"][0]["area"] += 1

    def push_bbox_out(doc):
        doc["annotations"][0]["bbox"][0] = 600
        doc["annotations"][0]["bbox"][2] = 100

    def loosen_bbox(doc):
        doc["annotations"][0]["bbox"][2] += 1

    def drop_field(doc):
        del doc["annotations"][0]["segmentation"]

    def wrong_category(doc):
        ann = doc["annotations"][0]
        ann["category_id"] = 2 if ann["category_id"] == 1 else 1

    def unknown_image(doc):
        doc["annotations"][0]["image_id"] = 999

    def shift_mask(doc):
        counts = doc["annotations"][0]["segmentation"]["counts"]
        counts[0] += 1
        counts[-1] -= 1

    def drop_annotation(doc):
        doc["annotations"].pop(0)

    def duplicate_id(doc):
        doc["annotations"][1]["id"] = doc["annotations"][0]["id"]

    expected = [
        (set_area, "area"),
        (push_bbox_out, "fora da imagem"),
        (loosen_bbox, "caixa justa"),
        (drop_field, "faltam os campos"),
        (wrong_category, "máscara de classes"),
        (unknown_image, "image_id"),
        (shift_mask, "difere da máscara de instâncias"),
        (drop_annotation, "sem anotação"),
        (duplicate_id, "repetido"),
    ]
    for change, fragment in expected:
        found = problems_after(change)
        assert any(fragment in p for p in found), (change.__name__, found)
    assert validate_coco(tmp_path / "nao_existe.json") != []


def test_npy_depth_noise_and_free_joint_bodies(can_render, tmp_path):  # noqa: F811
    # Cena escrita a mao: um corpo com junta livre (pose vai em qpos) e um fixo.
    from bancada.learn.camera import add_camera_to_mjcf, look_at_quat

    xml = add_camera_to_mjcf(
        """<mujoco><worldbody><light pos="0 0 3"/>
        <body name="solto" pos="1 0 0"><freejoint/><geom type="sphere" size="0.05"/></body>
        <body name="fixo" pos="1 0.3 0"><geom type="box" size="0.05 0.05 0.05"/></body>
        </worldbody></mujoco>""",
        camera_part(),
        "camera",
        quat=look_at_quat((0, 0, 0), (1, 0, 0)),
    )
    model = mujoco.MjModel.from_xml_string(xml)
    objects = [SceneObject("solto", "bola", "solto"), SceneObject("fixo", "caixa", "fixo")]
    cfg = DatasetConfig(
        n_images=2,
        seed=3,
        poses={"solto": PoseRange((0.8, -0.2, -0.1), (1.2, 0.0, 0.1))},
        noise=SensorNoise(rgb_sigma=2.0, depth_sigma_m=0.002),
        depth_format="npy",
    )
    path = generate_dataset(model, "camera", objects, tmp_path, cfg)
    assert validate_coco(path) == []
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["info"]["depth"]["meters_per_unit"] == 1.0
    assert doc["info"]["config"]["noise"] == {"rgb_sigma": 2.0, "depth_sigma_m": 0.002}
    assert doc["info"]["camera_part"] is None
    seen_x = []
    for image in doc["images"]:
        depth = np.load(tmp_path / image["depth_file"])
        assert depth.dtype == np.float32 and depth.shape == (480, 640)
        loose = next(o for o in image["objects"] if o["name"] == "solto")
        # Camera na origem olhando para +x: Z da camera = x do mundo, X = -y.
        assert 0.8 <= loose["position_camera"][2] <= 1.2
        assert 0.0 <= loose["position_camera"][0] <= 0.2
        seen_x.append(loose["position_camera"][2])
        fixed = next(o for o in image["objects"] if o["name"] == "fixo")
        assert fixed["position_camera"] == pytest.approx([-0.3, 0.0, 1.0], abs=1e-6)
    assert seen_x[0] != seen_x[1]


def test_generator_refuses_what_it_cannot_randomize(can_render, tmp_path):  # noqa: F811
    model, objects = scene()
    with pytest.raises(SyntheticError):
        generate_dataset(
            model,
            "camera",
            objects,
            tmp_path,
            config(poses={"nao_existe": PoseRange((0,) * 3, (0,) * 3)}),
        )
    with pytest.raises(SyntheticError):
        generate_dataset(
            model,
            "camera",
            objects,
            tmp_path,
            config(appearance=AppearanceRange(materials=("nao_existe",))),
        )
    with pytest.raises(SyntheticError):
        generate_dataset(model, "camera", objects, tmp_path, config(depth_format="exr"))
    with pytest.raises(SyntheticError):
        generate_dataset(model, "camera", objects, tmp_path, config(n_images=0))
    with pytest.raises(SyntheticError):
        bad = PoseRange((0.3, 0, 0), (-0.3, 0, 0))
        generate_dataset(model, "camera", objects, tmp_path, config(poses={"caixa": bad}))
