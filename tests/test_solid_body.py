"""Fase 6B, item 8: peca da oficina como corpo do robo, na simulacao."""

import math
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

pytest.importorskip("build123d", exc_type=ImportError)

from bancada.io import load_robot, load_scenario
from bancada.parts import load_library
from bancada.robot.compile import CompileError, build_mjcf, compile_robot
from bancada.robot.schema import Robot
from bancada.robot.solid import ENV_HULL_CACHE_DIR, MIN_HULL_FILL, build_solid_body
from bancada.sim.incline import climb
from tests import vehicle

MATERIAL = "teste.material-ficticio"
ROOT = Path(__file__).parent.parent


@pytest.fixture(autouse=True, scope="module")
def _own_hull_cache(tmp_path_factory):
    """Cascas numa pasta vazia: aqui o CoACD roda de verdade, sem cache do usuario."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(ENV_HULL_CACHE_DIR, str(tmp_path_factory.mktemp("cascas")))
        yield


def density(library) -> float:
    return library[MATERIAL].density.si


def plate(hole: bool) -> dict:
    """Placa de 250 x 160 x 40 mm, do tamanho do chassi do robo de teste, com ou sem
    um furo passante de 60 mm no centro."""
    features = [
        {
            "id": "base",
            "op": "esboco",
            "plane": "XY",
            "offset": "-20 mm",
            "entities": [{"retangulo": {"w": "250 mm", "h": "160 mm"}}],
        },
        {"id": "corpo", "op": "extrudar", "sketch": "base", "distance": "40 mm"},
    ]
    if hole:
        features.append(
            {
                "id": "furo",
                "op": "furo",
                "on": {"face_de": "corpo", "direcao": "+Z"},
                "kind": "passante",
                "d": "60 mm",
            }
        )
    return {"name": "chassi_placa", "material": MATERIAL, "features": features}


def angle_bracket() -> dict:
    """Cantoneira em L: 60 x 60 mm de aba, 5 mm de espessura, 40 mm de largura."""
    return {
        "name": "cantoneira",
        "material": MATERIAL,
        "features": [
            {
                "id": "perfil",
                "op": "esboco",
                "plane": "XZ",
                "entities": [
                    {"retangulo": {"w": "60 mm", "h": "5 mm", "center": ["30 mm", "2.5 mm"]}},
                    {"retangulo": {"w": "5 mm", "h": "60 mm", "center": ["2.5 mm", "30 mm"]}},
                ],
            },
            {"id": "corpo", "op": "extrudar", "sketch": "perfil", "distance": "40 mm"},
        ],
    }


def robot_with(piece: dict, *, bare: bool = True, **body) -> Robot:
    """Robo de teste com o chassi vindo da oficina. Com bare, so o chassi: as pecas
    montadas entram no mesmo corpo do MuJoCo e mudariam massa e inercia."""
    data = vehicle.robot_dict()
    if bare:
        data["bodies"] = data["bodies"][:1]
        data["joints"], data["mounts"], data["wires"] = [], [], []
    chassis = data["bodies"][0]
    chassis["geometry"] = {"shape": "solido", "piece": piece["name"]}
    chassis.pop("mass", None)
    chassis.update(body)
    data["pieces"] = {piece["name"]: piece}
    return Robot.model_validate(data)


def bare_model(robot: Robot, library) -> mujoco.MjModel:
    """So o MJCF: o robo sem bateria nem motores nao passa pela parte eletrica."""
    return mujoco.MjModel.from_xml_string(build_mjcf(robot, library, vehicle.ramp(0.8)))


def chassis_inertia(model):
    """Massa, e tensor de inercia do corpo no centro de massa nos eixos do corpo."""
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chassi")
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, model.body_iquat[body])
    rot = rot.reshape(3, 3)
    return float(model.body_mass[body]), rot @ np.diag(model.body_inertia[body]) @ rot.T


def test_plate_mass_and_inertia_in_mujoco_match_the_formula():
    """Caixa a x b x c: m = rho a b c; Ixx = m (b^2 + c^2) / 12 e analogos."""
    library = vehicle.library()
    model = bare_model(robot_with(plate(False)), library)
    a, b, c = 0.250, 0.160, 0.040
    m = density(library) * a * b * c
    mass, inertia = chassis_inertia(model)
    expected = m / 12 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])
    assert mass == pytest.approx(m, rel=1e-6)
    assert inertia == pytest.approx(expected, rel=1e-6, abs=1e-12)


def test_plate_with_hole_uses_the_solid_not_the_convex_hull():
    """Caixa menos cilindro de raio r no eixo z: m = rho (a b c - pi r^2 c);
    Izz = m_caixa (a^2 + b^2) / 12 - m_furo r^2 / 2. O fecho convexo da peca e a
    caixa cheia; se a inercia viesse dele, a massa do furo nao sairia."""
    library = vehicle.library()
    model = bare_model(robot_with(plate(True)), library)
    a, b, c, r = 0.250, 0.160, 0.040, 0.030
    rho = density(library)
    m_box, m_hole = rho * a * b * c, rho * math.pi * r * r * c
    mass, inertia = chassis_inertia(model)
    izz = m_box * (a * a + b * b) / 12 - m_hole * r * r / 2
    ixx = m_box * (b * b + c * c) / 12 - m_hole * (3 * r * r + c * c) / 12
    # Tolerancia: a malha tem deflexao de 0,01 mm num furo de 30 mm de raio.
    assert mass == pytest.approx(m_box - m_hole, rel=2e-4)
    assert inertia[2, 2] == pytest.approx(izz, rel=2e-4)
    assert inertia[0, 0] == pytest.approx(ixx, rel=2e-4)
    # O furo ocupa 7% da placa: o fecho convexo ainda serve de colisao.
    solid = build_solid_body(robot_with(plate(True)).pieces["chassi_placa"], library)
    assert solid.hull_fill == pytest.approx(1 - math.pi * r * r / (a * b), rel=1e-3)
    assert solid.hull_fill > MIN_HULL_FILL and solid.hulls == ()


def test_concave_piece_is_decomposed_for_collision_and_keeps_the_exact_mass():
    library = vehicle.library()
    robot = robot_with(angle_bracket())
    solid = build_solid_body(robot.pieces["cantoneira"], library)
    # L de abas 60 x 5 mm: area 2 . 60 . 5 - 5 . 5 = 575 mm^2; fecho convexo e o
    # triangulo mais as abas, bem maior. Largura 40 mm.
    volume = 575e-6 * 0.040
    assert solid.volume == pytest.approx(volume, rel=1e-9)
    assert solid.hull_fill < MIN_HULL_FILL
    assert len(solid.hulls) >= 2
    # A sobra das cascas e so de colisao; fica medida e limitada.
    assert 0 <= solid.collision_excess < 0.2

    model = bare_model(robot, library)
    mass, _ = chassis_inertia(model)
    assert mass == pytest.approx(density(library) * volume, rel=1e-6)
    geoms = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in range(model.ngeom)]
    shells = [g for g in geoms if g and g.startswith("chassi_c")]
    assert len(shells) == len(solid.hulls)
    visual = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "chassi")
    assert model.geom_contype[visual] == 0 and model.geom_conaffinity[visual] == 0


def test_explicit_mass_overrides_the_material():
    model = bare_model(robot_with(plate(False), mass="1 kg"), vehicle.library())
    assert chassis_inertia(model)[0] == pytest.approx(1.0, rel=1e-9)


def test_robot_with_workshop_chassis_runs_in_the_simulation():
    """O robo de teste com o chassi vindo da oficina (massa fixada em 1 kg, a do
    chassi original) sobe a mesma rampa que o original sobe."""
    library = vehicle.library()
    robot = robot_with(plate(True), bare=False, mass="1 kg")
    assert climb(robot, library, vehicle.ramp(0.8), math.radians(10))[0]


def test_broken_piece_names_the_feature():
    piece = plate(True)
    piece["features"][2]["d"] = "400 mm"  # furo maior que a placa
    with pytest.raises(CompileError, match="furo"):
        bare_model(robot_with(piece), vehicle.library())


def test_missing_piece_is_a_clear_error():
    data = vehicle.robot_dict()
    data["bodies"][0]["geometry"] = {"shape": "solido", "piece": "nao_existe"}
    data["bodies"][0].pop("mass", None)
    with pytest.raises(CompileError, match="nao_existe"):
        compile_robot(Robot.model_validate(data), vehicle.library(), vehicle.ramp(0.8))


def test_same_piece_is_built_once():
    library = vehicle.library()
    doc = robot_with(angle_bracket()).pieces["cantoneira"]
    assert build_solid_body(doc, library) is build_solid_body(doc, library)
    other = doc.model_copy(update={"name": "cantoneira_2"})
    assert build_solid_body(other, library) is not build_solid_body(doc, library)


@pytest.mark.skipif(
    os.environ.get("BANCADA_SLOW") != "1", reason="decomposicao real; rode com BANCADA_SLOW=1"
)
def test_real_brackets_and_hubs_keep_only_the_wheels_on_the_ground():
    """robo_completo.yaml com suportes e cubos decompostos de verdade (cerca de 1 min).
    A sobra medida em 2026-12-24 foi 2,4% no cubo e 2,9% no suporte; com os parametros
    padrao do CoACD era 3,1% e 4,7%."""
    folder = ROOT / "examples" / "robo_4_rodas_oficina"
    library = load_library(ROOT / "parts").parts
    robot = load_robot(folder / "robo_completo.yaml")
    model = compile_robot(
        robot, library, load_scenario(folder / "rampa.yaml"), base_dir=folder
    ).model
    for name in ("cubo_d", "suporte_motor"):
        body = build_solid_body(robot.pieces[name], library)
        assert len(body.hulls) >= 2
        assert 0 <= body.collision_excess < 0.05, name
    data = mujoco.MjData(model)
    touching = set()
    for _ in range(1500):
        mujoco.mj_step(model, data)
        for contact in data.contact[: data.ncon]:
            touching |= {
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g])
                for g in (contact.geom1, contact.geom2)
            }
    assert touching == {"world", "roda_de", "roda_dd", "roda_te", "roda_td"}
