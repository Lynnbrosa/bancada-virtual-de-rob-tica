"""Modelos parametricos prontos (Fase 6B, item 6).

Criterio de pronto do item: o suporte gerado encaixa no motor 37D pelo encaixe do
item 3 (bancada.robot.fit) sem interferencia, com a intersecao booleana dos solidos
igual a zero dentro de INTERFERENCE_TOL_MM3 (1e-6 mm^3; a razao esta ao lado da
constante, em bancada/cad/templates.py).

O que estes testes NAO provam: a intersecao e contra o CORPO DE RESERVA do motor
(os cilindros do datasheet), nao contra o modelo do fabricante, que nao esta no
repo. O teste contra o STEP so roda onde o arquivo foi baixado e e pulado no resto.

As pecas reais de parts/ sao usadas so para LER cotas. O material e o ficticio de
tests/fixtures/parts com a densidade trocada para um valor nao trivial (RHO): com a
densidade 1 kg/m^3 do arquivo, um teste de massa passaria mesmo se a densidade
fosse ignorada. O motor de 4 furos e ficticio (tests/fixtures/cad/templates/parts).

Sem o extra `cad` os testes sao pulados; com BANCADA_CAD_REQUIRED=1 a falta do
extra vira falha (mesmo padrao de tests/test_cad_build.py).
"""

import functools
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import yaml

from bancada.cad import PecaDoc, build, build_solid, export_stl, load_peca
from bancada.cad import templates as T
from bancada.cad.build import TAP_DRILL_MM
from bancada.cad.part_model import load_in_part_frame, local_path
from bancada.parts import load_library
from bancada.parts.geometry import MountPoint
from bancada.robot import fit
from bancada.robot.fit import Frame
from tests.test_parts import FIXTURES as PART_FIXTURES

if os.environ.get("BANCADA_CAD_REQUIRED") == "1":
    import build123d as bd
else:
    # exc_type=ImportError: no Windows, com o ambiente num caminho longo, o kernel
    # esta instalado mas a DLL nao carrega.
    bd = pytest.importorskip("build123d", exc_type=ImportError)

REAL = Path(__file__).parent.parent / "parts"
TEMPLATE_FIXTURES = Path(__file__).parent / "fixtures" / "cad" / "templates"
MATERIAL = "teste.material-ficticio"
RHO = 1240.0  # kg/m^3, ficticio
TOL = T.INTERFERENCE_TOL_MM3
LOW = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)


@functools.cache
def library() -> dict:
    lib = dict(load_library(PART_FIXTURES).parts)
    mat = lib[MATERIAL]
    lib[MATERIAL] = mat.model_copy(
        update={"density": mat.density.model_copy(update={"value": RHO})}
    )
    return lib


@functools.cache
def real_parts() -> dict:
    return dict(load_library(REAL).parts)


def motor_37d():
    return real_parts()["pololu.37d-12v-50-1-encoder"]


def battery():
    return real_parts()["generico.lipo-3s-2200mah-30c"]


@functools.cache
def fake_motor():
    return load_library(TEMPLATE_FIXTURES / "parts").parts["teste.motor-ficticio-4-furos"]


def mount(obj, name: str) -> MountPoint:
    mounts = obj.doc.mounts if isinstance(obj, T.Template) else obj.mounts
    return next(m for m in mounts if m.name == name)


def mm_params(result) -> dict[str, float]:
    """Parametros resolvidos, em mm (numeros puros nao devem ser lidos daqui)."""
    return {p.name: p.si * 1e3 for p in result.params}


def segment_area(r: float, d: float) -> float:
    """Area do segmento circular cortado por uma corda a distancia d do centro de um
    circulo de raio r: r^2 * acos(d / r) - d * raiz(r^2 - d^2)."""
    return r * r * math.acos(d / r) - d * math.sqrt(r * r - d * d)


@functools.cache
def models() -> dict[str, T.Template]:
    hub = T.d_hub(motor_37d(), MATERIAL)
    body, lid = T.sealed_box(("80 mm", "50 mm", "30 mm"), "3 mm", MATERIAL)
    return {
        "suporte_37d": T.motor_bracket(motor_37d(), MATERIAL),
        "suporte_ficticio": T.motor_bracket(fake_motor(), MATERIAL),
        "cubo": hub,
        "cubo_alivio": T.d_hub(motor_37d(), MATERIAL, round_relief="3.5 mm"),
        "roda_cubo": T.wheel("80 mm", "20 mm", MATERIAL, hub=hub),
        "roda_d": T.wheel("80 mm", "20 mm", MATERIAL, bore="d", motor_part=motor_37d()),
        "placa": T.chassis_plate("200 mm", "120 mm", "3 mm", MATERIAL),
        "placa_lisa": T.chassis_plate(
            "100 mm", "60 mm", "2 mm", MATERIAL, holes=None, corner_radius=None
        ),
        "berco": T.battery_holder(battery(), MATERIAL),
        "caixa_corpo": body,
        "caixa_tampa": lid,
    }


MODEL_IDS = (
    "suporte_37d",
    "suporte_ficticio",
    "cubo",
    "cubo_alivio",
    "roda_cubo",
    "roda_d",
    "placa",
    "placa_lisa",
    "berco",
    "caixa_corpo",
    "caixa_tampa",
)


@functools.cache
def built(model_id: str):
    return build(models()[model_id].doc, library())


# --- Ajudantes da conferencia de interferencia ---------------------------------------


def test_envelope_solid_of_the_motor_has_the_analytic_volume():
    """Corpo e ressalto sao cilindros (pi r^2 L); o eixo D e o circulo menos o
    segmento alem da face plana, que fica a flat - d/2 do centro, so nos ultimos
    flat_length da ponta."""
    motor = motor_37d()
    body, boss, shaft = motor.envelope
    r = shaft.diameter.si * 1e3 / 2
    d_flat = shaft.flat.si * 1e3 - r
    expected = (
        math.pi * (body.diameter.si * 1e3 / 2) ** 2 * body.length.si * 1e3
        + math.pi * (boss.diameter.si * 1e3 / 2) ** 2 * boss.length.si * 1e3
        + math.pi * r * r * shaft.length.si * 1e3
        - segment_area(r, d_flat) * shaft.flat_length.si * 1e3
    )
    assert T.envelope_solid(motor).volume == pytest.approx(expected, rel=1e-9)


def test_envelope_solid_puts_each_shape_in_its_pose_and_the_flat_on_the_ref_side():
    """Eixo do 37D: em y = -7 mm, de z = 6,5 a 22 mm, chanfro do lado +Y (ref)."""
    shaft = T.envelope_solid(motor_37d(), shapes=["eixo"])
    bb = shaft.bounding_box()
    assert (bb.min.Z, bb.max.Z) == pytest.approx((6.5, 22.0), abs=1e-9)
    assert (bb.min.X, bb.max.X) == pytest.approx((-3.0, 3.0), abs=1e-6)
    # Junto ao ressalto o eixo e redondo: de y = -7 - 3 a -7 + 3.
    assert (bb.min.Y, bb.max.Y) == pytest.approx((-10.0, -4.0), abs=1e-6)
    # Nos ultimos 12 mm (z de 10 a 22) a face plana fica em y = -7 + (5,4 - 3).
    bd = T.load_kernel()
    tip = shaft & bd.Pos(0, -7, 16) * bd.Box(20, 20, 12)
    tb = tip.bounding_box()
    assert (tb.min.Y, tb.max.Y) == pytest.approx((-10.0, -4.6), abs=1e-6)
    with pytest.raises(T.TemplateError, match="não tem: asa"):
        T.envelope_solid(motor_37d(), shapes=["asa"])


def test_place_applies_the_rigid_frame_in_metres():
    """Centro de massa de uma caixa fora da origem, depois da pose: R . c + t."""
    box = bd.Pos(10, 20, 30) * bd.Box(4, 6, 8)
    rot = fit.rotation_about_z(math.radians(90)) @ np.diag([1.0, -1.0, -1.0])
    frame = Frame(rot, np.array([0.001, 0.002, 0.003]))
    moved = T.place(box, frame)
    c = moved.center(bd.CenterOf.MASS)
    expected = rot @ np.array([10.0, 20.0, 30.0]) + np.array([1.0, 2.0, 3.0])
    assert (c.X, c.Y, c.Z) == pytest.approx(tuple(expected), abs=1e-9)
    assert moved.volume == pytest.approx(box.volume, rel=1e-12)


def test_interference_volume_measures_a_known_overlap_and_is_zero_for_contact():
    a = bd.Box(10, 10, 10)
    assert T.interference_volume(a, bd.Pos(9, 0, 0) * bd.Box(10, 10, 10)) == pytest.approx(
        100.0, rel=1e-9
    )
    # Faces encostadas e solidos afastados: zero.
    assert T.interference_volume(a, bd.Pos(10, 0, 0) * bd.Box(10, 10, 10)) <= TOL
    assert T.interference_volume(a, bd.Pos(30, 0, 0) * bd.Box(10, 10, 10)) <= TOL


# --- Todos os modelos ------------------------------------------------------------------


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_model_builds_one_valid_solid_with_mass_from_the_material(model_id):
    result = built(model_id)
    assert result.warnings == ()
    assert len(result.solid.solids()) == 1
    assert result.volume > 0
    assert result.mass == pytest.approx(RHO * result.volume, rel=1e-12)
    assert result.material_id == MATERIAL


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_model_exports_a_watertight_stl_within_the_published_tolerance(model_id):
    stl = export_stl(built(model_id).solid)
    assert stl.watertight
    assert stl.within_tolerance


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_model_mounts_validate_and_the_document_survives_yaml(model_id):
    template = models()[model_id]
    doc = template.doc
    assert doc.mounts, "todo modelo declara pontos de fixacao"
    for m in doc.mounts:
        assert MountPoint.model_validate(m.model_dump(mode="json")) == m
    assert built(model_id).mounts == tuple(doc.mounts)
    again = PecaDoc.model_validate(yaml.safe_load(T.dump_peca(doc)))
    assert again == doc
    assert build_solid(again).solid.volume == pytest.approx(built(model_id).solid.volume, rel=1e-12)
    # Toda origem aponta para um parametro que existe ou para uma feature que existe.
    feature_ids = {f.id for f in doc.features}
    for key in template.origins:
        if key.startswith("feature:"):
            assert key.removeprefix("feature:").split(".")[0] in feature_ids
        else:
            assert key in doc.params


def test_no_dash_or_emoji_in_generated_text():
    for template in models().values():
        text = T.dump_peca(template.doc) + " ".join(template.notes)
        text += " ".join(template.origins.values())
        assert "\u2014" not in text and "\u2013" not in text


# --- 1. Suporte do motor ---------------------------------------------------------------------


def test_bracket_params_carry_the_values_read_from_the_motor_with_their_origin():
    template = models()["suporte_37d"]
    p = template.doc.params
    assert p["d_circulo"] == "31 mm"
    assert p["d_corpo"] == "37 mm"
    assert p["d_ressalto"] == "12 mm"
    assert p["d_eixo"] == "6 mm"
    assert (p["ressalto_x"], p["ressalto_y"]) == ("0 mm", "-7 mm")
    # M3 -> 3,4 mm: serie media da ISO 273, a mesma linha citada em robot/fit.py.
    assert T.CLEARANCE_HOLE_MM["M3"] == 3.4
    assert p["d_furo_flange"] == "3.4 mm"
    o = template.origins
    assert "mounts.flange.circle_diameter" in o["d_circulo"] and "datasheet" in o["d_circulo"]
    assert "pololu.37d-12v-50-1-encoder" in o["d_corpo"]
    assert "envelope[1].diameter" in o["d_ressalto"] and "medido" in o["d_ressalto"]
    assert "ISO 273" in o["d_furo_flange"]
    assert "mounts.flange.count" in o["feature:furos_flange.pattern.circular.n"]
    flange = mount(template, "flange")
    motor_flange = mount(motor_37d(), "flange")
    assert flange.count == motor_flange.count == 6
    assert flange.hole == "passante" and flange.thread == "M3"
    assert flange.circle_diameter == motor_flange.circle_diameter
    assert mount(template, "base").type.value == "face"


def motor_poses(motor, bracket: T.Template) -> list[Frame]:
    """Pose do motor no referencial do suporte, em cada posicao angular do circulo."""
    moving, fixed = mount(motor, "flange"), mount(bracket, "flange")
    check = fit.compatible(moving, fixed)
    assert check.ok, check.reason
    return [fit.solve(moving, fixed, Frame.identity(), position=k) for k in range(check.positions)]


def test_bracket_fits_the_37d_motor_in_all_six_positions_with_zero_intersection():
    """Criterio de pronto do item 6, contra o corpo de reserva do motor."""
    bracket = models()["suporte_37d"]
    motor = T.envelope_solid(motor_37d())
    poses = motor_poses(motor_37d(), bracket)
    assert len(poses) == 6
    for pose in poses:
        assert T.interference_volume(built("suporte_37d").solid, T.place(motor, pose)) <= TOL


def test_bracket_with_a_small_opening_interferes_in_every_position():
    """Teste negativo: prova que a conferencia enxerga interferencia. Com a
    abertura de 10 mm o ressalto de 12 mm bate na placa de 4 mm: sobra, por posicao,
    pelo menos a coroa pi/4 * (12^2 - 10^2) * 4 mm^3 fora dos lobulos vizinhos."""
    bracket = models()["suporte_37d"]
    small = build_solid(bracket.doc, {"d_abertura": "10 mm"}).solid
    motor = T.envelope_solid(motor_37d())
    for pose in motor_poses(motor_37d(), bracket):
        assert T.interference_volume(small, T.place(motor, pose)) > 1.0


def screw_pins(motor, thickness_mm: float) -> object:
    """Pinos no diametro nominal da rosca, em cada furo da flange do motor, no
    referencial do motor: de max_depth dentro do motor ate 1 mm alem do suporte."""
    flange = mount(motor, "flange")
    radius = flange.circle_diameter.si * 1e3 / 2
    nominal = float(flange.thread[1:])
    depth = flange.max_depth.si * 1e3
    pins = None
    for k in range(flange.count):
        a = 2 * math.pi * k / flange.count
        pin = bd.Pos(radius * math.cos(a), radius * math.sin(a), -depth) * bd.Cylinder(
            nominal / 2, depth + thickness_mm + 1.0, align=LOW
        )
        pins = pin if pins is None else pins + pin
    return T.place(pins, fit.mount_frame(flange))


@pytest.mark.parametrize(
    "model_id,motor", [("suporte_37d", motor_37d), ("suporte_ficticio", fake_motor)]
)
def test_bracket_holes_line_up_with_the_motor_holes(model_id, motor):
    """O corpo de reserva nao tem furos, entao a intersecao com o motor nao ve se a
    furacao esta no lugar. Aqui um pino no diametro nominal da rosca, em cada furo
    do motor, tem que atravessar o suporte sem tocar nele, em toda posicao."""
    bracket = models()[model_id]
    thickness = mm_params(built(model_id))["espessura"]
    pins = screw_pins(motor(), thickness)
    # Os pinos cruzam mesmo a espessura da placa: sem os furos haveria intersecao.
    blank = build_solid(bracket.doc, {"d_furo_flange": "0.5 mm"}).solid
    for pose in motor_poses(motor(), bracket):
        placed = T.place(pins, pose)
        assert T.interference_volume(built(model_id).solid, placed) <= TOL
        assert T.interference_volume(blank, placed) > 1.0
    # Circulo de furos errado em 2 mm: os pinos batem.
    wrong = build_solid(bracket.doc, {"d_circulo": "d_corpo - 8 mm"}).solid
    pose = motor_poses(motor(), bracket)[0]
    assert T.interference_volume(wrong, T.place(pins, pose)) > 1.0


def test_bracket_generated_from_another_motor_follows_that_motor():
    """Nada do 37D esta fixo no codigo: motor ficticio de 4 furos M4, primeiro furo
    em +Y, eixo deslocado na direcao de um furo."""
    bracket = models()["suporte_ficticio"]
    flange = mount(bracket, "flange")
    assert (flange.count, flange.thread) == (4, "M4")
    assert bracket.doc.params["d_furo_flange"] == "4.5 mm"
    # No referencial do ponto de flange (X para o primeiro furo, que e +Y do motor),
    # o eixo deslocado 5 mm em +Y do motor fica em x = 5.
    assert (bracket.doc.params["ressalto_x"], bracket.doc.params["ressalto_y"]) == ("5 mm", "0 mm")
    motor = T.envelope_solid(fake_motor())
    poses = motor_poses(fake_motor(), bracket)
    assert len(poses) == 4
    small = build_solid(bracket.doc, {"d_abertura": "8 mm"}).solid
    for pose in poses:
        assert T.interference_volume(built("suporte_ficticio").solid, T.place(motor, pose)) <= TOL
        assert T.interference_volume(small, T.place(motor, pose)) > 1.0


def test_fit_refuses_a_four_hole_bracket_on_the_six_hole_motor():
    check = fit.compatible(
        mount(motor_37d(), "flange"), mount(models()["suporte_ficticio"], "flange")
    )
    assert not check.ok
    assert "4 furos" in check.reason or "6 furos" in check.reason
    with pytest.raises(ValueError):
        fit.solve(
            mount(motor_37d(), "flange"),
            mount(models()["suporte_ficticio"], "flange"),
            Frame.identity(),
        )


def test_bracket_with_concentric_shaft_has_a_single_round_opening():
    motor = fake_motor()
    centered = motor.model_copy(
        update={
            "envelope": [
                s.model_copy(
                    update={"at": s.at.model_copy(update={"xyz": (0.0, 0.0, s.at.xyz[2])})}
                )
                for s in motor.envelope
            ]
        }
    )
    bracket = T.motor_bracket(centered, MATERIAL)
    ids = [f.id for f in bracket.doc.features]
    assert "lobulos" not in ids and "d_miolo" not in bracket.doc.params
    result = build(bracket.doc, library())
    assert result.warnings == ()
    solid = T.envelope_solid(centered)
    for pose in motor_poses(centered, bracket):
        assert T.interference_volume(result.solid, T.place(solid, pose)) <= TOL


def test_bracket_thickness_changes_the_volume_as_the_profile_says():
    """V(t) = W * t * (y_topo + y_apoio + t + L) - t * K, com W a largura, L o
    comprimento da base e K a soma das areas dos cortes (furos e abertura), que
    atravessam so a espessura t. Logo V(t2)/t2 - V(t1)/t1 = W * (t2 - t1), sem K."""
    doc = models()["suporte_37d"].doc
    width = mm_params(built("suporte_37d"))["largura"]
    assert width == pytest.approx(37.0 + 2 * 10.0)
    v4 = build_solid(doc).solid.volume
    v6 = build_solid(doc, {"espessura": "6 mm"}).solid.volume
    assert v6 / 6.0 - v4 / 4.0 == pytest.approx(width * 2.0, rel=1e-9)
    # Gerar de novo com a opcao da o mesmo solido e move o ponto `base`.
    again = T.motor_bracket(motor_37d(), MATERIAL, thickness="6 mm")
    assert build_solid(again.doc).solid.volume == pytest.approx(v6, rel=1e-12)
    assert mount(again, "base").at.xyz[1] == pytest.approx(-(37 / 2 + 1 + 6))
    assert mount(models()["suporte_37d"], "base").at.xyz[1] == pytest.approx(-(37 / 2 + 1 + 4))


def test_bracket_base_holes_and_base_mount_are_where_the_document_says():
    """Os furos da base sao o unico `furo` cujo `at` desfaz um centroide fora da
    origem sem pino para conferir: duas faces cilindricas de eixo Y, em
    x = +-x_furo_base e z = -comprimento_base / 2. O ponto `base` fica na face de
    baixo (o Y minimo do solido), no meio dela."""
    result = built("suporte_37d")
    p = mm_params(result)
    centers = set()
    for face in result.solid.faces():
        if face.geom_type != bd.GeomType.CYLINDER:
            continue
        axis = face.axis_of_rotation
        if abs(axis.direction.Y) > 1 - 1e-9:
            assert face.radius == pytest.approx(p["d_furo_base"] / 2)
            centers.add((round(axis.position.X, 6), round(axis.position.Z, 6)))
    half = p["comprimento_base"] / 2
    x_hole = round(p["x_furo_base"], 6)
    assert centers == {(-x_hole, -half), (x_hole, -half)}
    assert p["x_furo_base"] == pytest.approx(57 / 2 - 5)
    base = mount(models()["suporte_37d"], "base")
    bb = result.solid.bounding_box()
    assert base.at.xyz[1] == pytest.approx(bb.min.Y)
    assert base.at.xyz[2] == pytest.approx((bb.min.Z + bb.max.Z) / 2)
    assert base.at.axis == (0.0, -1.0, 0.0)
    # A face que toca o motor fica em z = 0 e a placa cresce para +Z.
    assert bb.max.Z == pytest.approx(p["espessura"])


def test_bracket_refuses_what_it_cannot_build():
    with pytest.raises(T.TemplateError, match="invade os furos"):
        T.motor_bracket(motor_37d(), MATERIAL, opening_clearance="3 mm")
    with pytest.raises(T.TemplateError, match="não tem o ponto de fixação 'flange'"):
        T.motor_bracket(library()["teste.motor-ficticio"], MATERIAL)
    with pytest.raises(T.TemplateError, match="comprimento"):
        T.motor_bracket(motor_37d(), MATERIAL, thickness="4")


def step_interference(step: Path) -> tuple[list[float], float]:
    """Intersecao do suporte do 37D com o modelo lido de `step`, em cada posicao, e
    a tolerancia que vale para modelo importado.

    Tolerancia: a pose do arquivo no referencial da peca (model_3d.placement) foi
    medida com resolucao de 0,01 mm, e a face do motor encosta na placa; um erro de
    0,01 mm nessa direcao vira 0,01 mm vezes a area da face (pi/4 * d_corpo^2) de
    intersecao aparente. Nao e o criterio de 1e-6 mm^3, que vale para o corpo de
    reserva, cujas faces sao exatas.
    """
    motor = motor_37d()
    model = load_in_part_frame(step, motor).scale(1000.0)  # metros -> mm
    body_d = motor.envelope[0].diameter.si * 1e3
    tolerance = 0.01 * math.pi / 4 * body_d**2
    bracket = models()["suporte_37d"]
    volumes = [
        T.interference_volume(built("suporte_37d").solid, T.place(model, pose))
        for pose in motor_poses(motor, bracket)
    ]
    return volumes, tolerance


def test_bracket_against_the_manufacturer_step_when_it_was_downloaded():
    """So roda onde o STEP do fabricante foi baixado (bancada parts model --fetch).
    Onde o arquivo falta, o teste e pulado e so o corpo de reserva foi conferido."""
    step = local_path(motor_37d())
    if not step.exists():
        pytest.skip(f"modelo do fabricante não baixado ({step}); só o corpo de reserva foi testado")
    volumes, tolerance = step_interference(step)
    assert max(volumes) <= tolerance


def test_step_check_plumbing_with_a_stand_in_file(tmp_path, monkeypatch):
    """O caminho do teste acima (ler STEP, levar ao referencial da peca, converter
    para mm, aplicar a pose) exercitado com um arquivo de mentira: o proprio corpo
    de reserva, escrito nas coordenadas do arquivo do fabricante. NAO e o modelo do
    fabricante e nao diz nada sobre ele; so prova que unidades e referencial do
    caminho estao certos, para o teste de cima nao rodar pela primeira vez errado."""
    motor = motor_37d()
    x, y, z = motor.model_3d.placement.rotation()
    in_file = Frame(np.column_stack([x, y, z]), np.array(motor.model_3d.placement.xyz_si))
    monkeypatch.setenv("BANCADA_MODELS_DIR", str(tmp_path))
    step = local_path(motor)
    assert tmp_path in step.parents
    step.parent.mkdir(parents=True)
    bd.export_step(T.place(T.envelope_solid(motor), in_file), str(step))
    volumes, tolerance = step_interference(step)
    assert len(volumes) == 6
    assert max(volumes) <= TOL  # o arquivo de mentira e exato: vale o criterio apertado
    assert tolerance == pytest.approx(0.01 * math.pi / 4 * 37.0**2)
    # Negativo pelo mesmo caminho: o motor 1 mm para dentro da placa aparece.
    shifted = Frame(in_file.rot, in_file.pos + np.array([0.0, 0.0, 1e-3]))
    bd.export_step(T.place(T.envelope_solid(motor), shifted), str(step))
    volumes, _ = step_interference(step)
    assert min(volumes) > 100.0


# --- 2. Cubo -----------------------------------------------------------------------------


def test_hub_bore_is_read_from_the_shaft_and_accepted_by_fit():
    hub = models()["cubo"]
    p = hub.doc.params
    assert (p["d_eixo"], p["chanfro_eixo"], p["comprimento_eixo"]) == ("6 mm", "5.4 mm", "15.5 mm")
    assert "mounts.eixo.diameter" in hub.origins["d_eixo"]
    assert "mounts.eixo.flat" in hub.origins["chanfro_eixo"]
    bore, shaft = mount(hub, "furo"), mount(motor_37d(), "eixo")
    assert bore.diameter.si == pytest.approx(6.1e-3) and bore.flat.si == pytest.approx(5.5e-3)
    check = fit.compatible(bore, shaft)
    assert check.ok, check.reason
    assert bore.diameter.si - shaft.diameter.si <= fit.MAX_SHAFT_CLEARANCE


def test_hub_refuses_a_clearance_the_fit_would_refuse():
    with pytest.raises(T.TemplateError, match="MAX_SHAFT_CLEARANCE"):
        T.d_hub(motor_37d(), MATERIAL, clearance="0.3 mm")
    with pytest.raises(T.TemplateError, match="MAX_SHAFT_CLEARANCE"):
        T.d_hub(motor_37d(), MATERIAL, clearance="-0.1 mm")
    # Exatamente no limite: 6,2 mm - 6 mm em ponto flutuante passa de 0,2 mm por
    # 5e-19 m (medido) e o `fit` recusa. O modelo nunca devolve um cubo que o `fit` recusa:
    # ou gera um cubo compativel, ou falha dizendo por que.
    try:
        edge = T.d_hub(motor_37d(), MATERIAL, clearance="0.2 mm")
    except T.TemplateError as exc:
        assert "não encaixa no eixo" in str(exc)
    else:
        assert fit.compatible(mount(edge, "furo"), mount(motor_37d(), "eixo")).ok
    almost = T.d_hub(motor_37d(), MATERIAL, clearance="0.19 mm")
    assert fit.compatible(mount(almost, "furo"), mount(motor_37d(), "eixo")).ok


def test_hub_volume_matches_the_formula():
    """Flange e corpo sao cilindros; os furos da flange sao cilindros na broca da
    rosca; o furo do eixo e o circulo de raio d_furo/2 menos o segmento alem da face
    plana (a chanfro_furo - d_furo/2 do centro), menos o alivio redondo junto ao
    ressalto (comprimento do eixo menos o do chanfro, 15,5 - 12 = 3,5 mm)."""
    p = mm_params(built("cubo"))
    r = p["d_furo"] / 2
    bore = math.pi * r * r - segment_area(r, p["chanfro_furo"] - r)
    drill = TAP_DRILL_MM["M3"]
    expected = (
        math.pi / 4 * p["d_flange"] ** 2 * p["esp_flange"]
        + math.pi / 4 * p["d_corpo"] ** 2 * (p["comprimento"] - p["esp_flange"])
        - 4 * math.pi / 4 * drill**2 * p["esp_flange"]
        - bore * p["comprimento"]
        - segment_area(r, p["chanfro_furo"] - r) * p["alivio_redondo"]
    )
    assert p["alivio_redondo"] == pytest.approx(3.5, abs=1e-12)
    assert built("cubo").solid.volume == pytest.approx(expected, rel=1e-9)
    # O mesmo alivio pedido a mao da o mesmo solido.
    assert built("cubo_alivio").solid.volume == pytest.approx(built("cubo").solid.volume, rel=1e-9)


def hub_pose(hub: T.Template) -> Frame:
    return fit.solve(mount(hub, "furo"), mount(motor_37d(), "eixo"), Frame.identity())


def test_hub_on_the_d_shaft_has_zero_intersection():
    """Cubo x eixo do corpo de reserva, e cubo x motor inteiro (a face do cubo
    encosta no topo do ressalto)."""
    hub = T.place(built("cubo").solid, hub_pose(models()["cubo"]))
    assert T.interference_volume(hub, T.envelope_solid(motor_37d(), shapes=["eixo"])) <= TOL
    assert T.interference_volume(hub, T.envelope_solid(motor_37d())) <= TOL


def test_hub_interferes_when_the_bore_is_tight_or_the_flat_is_turned():
    """Negativos: furo menor que o eixo, e cubo girado 90 graus em torno do eixo (o
    chanfro do furo deixa de estar de frente para o do eixo)."""
    hub = models()["cubo"]
    shaft = T.envelope_solid(motor_37d(), shapes=["eixo"])
    tight = build_solid(hub.doc, {"folga": "-0.2 mm"}).solid
    assert T.interference_volume(T.place(tight, hub_pose(hub)), shaft) > 1.0
    turned = hub_pose(hub) @ Frame(fit.rotation_about_z(math.pi / 2), np.zeros(3))
    assert T.interference_volume(T.place(built("cubo").solid, turned), shaft) > 1.0


# --- 3. Roda -----------------------------------------------------------------------------


def test_wheel_for_the_hub_bolts_to_its_flange_without_intersection():
    hub, wheel = models()["cubo"], models()["roda_cubo"]
    check = fit.compatible(mount(wheel, "cubo"), mount(hub, "flange"))
    assert check.ok and check.positions == 4
    assert mount(wheel, "cubo").hole == "passante" and mount(hub, "flange").hole == "roscado"
    assert "d_hub" in wheel.origins["d_circulo"]
    motor = T.envelope_solid(motor_37d())
    hub_solid = T.place(built("cubo").solid, hub_pose(hub))
    for k in range(4):
        pose = fit.solve(mount(wheel, "cubo"), mount(hub, "flange"), hub_pose(hub), position=k)
        placed = T.place(built("roda_cubo").solid, pose)
        assert T.interference_volume(placed, hub_solid) <= TOL
        assert T.interference_volume(placed, motor) <= TOL
    # Negativo: furo central menor que o corpo do cubo.
    tight = build_solid(wheel.doc, {"folga_cubo": "-1 mm"}).solid
    pose = fit.solve(mount(wheel, "cubo"), mount(hub, "flange"), hub_pose(hub))
    assert T.interference_volume(T.place(tight, pose), hub_solid) > 1.0


def test_wheel_volume_matches_the_formula_and_follows_the_width():
    p = mm_params(built("roda_cubo"))

    def expected(width: float) -> float:
        ring = math.pi / 4 * (p["diametro"] ** 2 - p["d_furo_central"] ** 2)
        return (ring - 4 * math.pi / 4 * p["d_furo_parafuso"] ** 2) * width

    assert p["d_furo_central"] == pytest.approx(12.2)
    assert built("roda_cubo").solid.volume == pytest.approx(expected(20.0), rel=1e-9)
    wider = build_solid(models()["roda_cubo"].doc, {"largura": "30 mm"}).solid.volume
    assert wider == pytest.approx(expected(30.0), rel=1e-9)


def test_wheel_with_d_bore_fits_the_shaft():
    wheel = models()["roda_d"]
    check = fit.compatible(mount(wheel, "furo"), mount(motor_37d(), "eixo"))
    assert check.ok, check.reason
    pose = fit.solve(mount(wheel, "furo"), mount(motor_37d(), "eixo"), Frame.identity())
    placed = T.place(built("roda_d").solid, pose)
    assert T.interference_volume(placed, T.envelope_solid(motor_37d())) <= TOL
    with pytest.raises(T.TemplateError, match="motor_part"):
        T.wheel("80 mm", "20 mm", MATERIAL, bore="d")
    with pytest.raises(T.TemplateError, match="'cubo' ou 'd'"):
        T.wheel("80 mm", "20 mm", MATERIAL, bore="quadrado")


# --- 4. Placa de chassi ------------------------------------------------------------------


def plate_volume(length, width, t, r, holes, d) -> float:
    """Retangulo com quatro cantos de raio r (perde (4 - pi) r^2 de area) menos os
    furos, tudo vezes a espessura."""
    return (length * width - (4 - math.pi) * r * r - holes * math.pi / 4 * d * d) * t


def test_chassis_plate_volume_matches_the_formula_and_follows_the_thickness():
    doc = models()["placa"].doc
    assert built("placa").solid.volume == pytest.approx(
        plate_volume(200, 120, 3, 3, 15, 3.4), rel=1e-9
    )
    thicker = build_solid(doc, {"espessura": "5 mm"}).solid.volume
    assert thicker == pytest.approx(plate_volume(200, 120, 5, 3, 15, 3.4), rel=1e-9)
    assert built("placa_lisa").solid.volume == pytest.approx(100 * 60 * 2, rel=1e-12)


def test_chassis_plate_grid_is_centred_with_the_asked_count():
    """Os furos sao as unicas faces cilindricas de diametro d_furo: 6 x 2 = 12, com
    o centro do conjunto na origem e a extensao (n - 1) * passo."""
    plate = T.chassis_plate(
        "200 mm", "80 mm", "3 mm", MATERIAL, holes=(6, 2), hole_pitch="25 mm", corner_radius=None
    )
    solid = build_solid(plate.doc).solid
    centers = np.array(
        [
            tuple(f.axis_of_rotation.position)[:2]
            for f in solid.faces()
            if f.geom_type == bd.GeomType.CYLINDER and f.radius == pytest.approx(1.7)
        ]
    )
    unique = np.unique(np.round(centers, 6), axis=0)
    assert len(unique) == 12
    assert unique.mean(axis=0) == pytest.approx((0.0, 0.0), abs=1e-9)
    assert np.ptp(unique[:, 0]) == pytest.approx(125.0) and np.ptp(unique[:, 1]) == pytest.approx(
        25.0
    )
    with pytest.raises(T.TemplateError, match="não cabe"):
        T.chassis_plate("100 mm", "60 mm", "3 mm", MATERIAL, holes=(6, 3))


# --- 5. Berco de bateria -----------------------------------------------------------------


def battery_in_holder():
    """Bateria no referencial do berco, que e o da caixa do corpo de reserva: a pose
    da peca e a inversa do referencial da caixa (a identidade nesta bateria)."""
    part = battery()
    return T.place(T.envelope_solid(part), T.envelope_frame(part.envelope[0]).inverse())


def test_battery_holder_reads_the_pack_and_matches_the_formula():
    holder = models()["berco"]
    p = holder.doc.params
    assert (p["bat_x"], p["bat_y"], p["bat_z"]) == ("106 mm", "34 mm", "24 mm")
    assert "envelope[0].size_x" in holder.origins["bat_x"] and "estimado" in holder.origins["bat_x"]
    assert any("estimado" in n and "Meça" in n for n in holder.notes)
    q = mm_params(built("berco"))
    height = q["piso"] + q["altura_parede"]
    expected = (
        q["ext_x"] * q["ext_y"] * height
        - q["vao_x"] * q["vao_y"] * q["altura_parede"]
        - 2 * math.pi / 4 * q["d_furo_base"] ** 2 * q["piso"]
    )
    assert q["vao_x"] == pytest.approx(107.0) and q["vao_y"] == pytest.approx(35.0)
    assert built("berco").solid.volume == pytest.approx(expected, rel=1e-9)
    thick = build_solid(holder.doc, {"piso": "4 mm"}).solid.volume
    extra = 2.0 * (q["ext_x"] * q["ext_y"] - 2 * math.pi / 4 * q["d_furo_base"] ** 2)
    assert thick - built("berco").solid.volume == pytest.approx(extra, rel=1e-9)


def test_battery_sits_in_the_holder_with_zero_intersection():
    assert T.interference_volume(built("berco").solid, battery_in_holder()) <= TOL


def test_battery_interferes_with_a_holder_that_is_too_tight():
    """Negativo: vao 0,5 mm menor que a bateria de cada lado. A bateria entra nas
    paredes: 2 * 0,5 * (bat_x + bat_y - 2 * 0,5) * altura_parede mm^3."""
    tight = build_solid(models()["berco"].doc, {"folga": "-0.5 mm"}).solid
    expected = 2 * 0.5 * (106 + 34 - 2 * 0.5) * 12.0
    assert T.interference_volume(tight, battery_in_holder()) == pytest.approx(expected, rel=1e-9)


# --- 6. Caixa com canal de o-ring ------------------------------------------------------


def test_oring_rule_is_the_documented_one():
    """Aqui so se confere que o codigo aplica a regra que documenta e que ela e
    consistente; a comparacao com o manual e o teste seguinte."""
    width, depth = T.oring_groove(2.0)
    assert width == pytest.approx(T.ORING_WIDTH_FACTOR * 2.0)
    assert depth == pytest.approx((1 - T.ORING_SQUEEZE) * 2.0)
    # Ocupacao: area do anel (pi d^2 / 4) sobre a do canal (largura * profundidade).
    assert T.oring_gland_fill() == pytest.approx((math.pi * 4 / 4) / (width * depth))
    assert T.oring_gland_fill() < T.ORING_MAX_FILL
    # Perimetro: r = 0 e o retangulo; a = b = 2 r e o circulo.
    assert T.rounded_rectangle_perimeter(10, 4, 0) == pytest.approx(28.0)
    assert T.rounded_rectangle_perimeter(6, 6, 3) == pytest.approx(2 * math.pi * 3)
    p = mm_params(built("caixa_corpo"))
    assert p["largura_canal"] == pytest.approx(width)
    assert p["profundidade_canal"] == pytest.approx(depth)
    assert p["raio_canal_int"] == pytest.approx(T.ORING_CORNER_FACTOR * 2.0)


# Parker O-Ring Handbook, ORD 5700, Design Chart 4-3, p. 4-18, em polegadas: secao W,
# profundidade L, largura G para liquidos e largura G para vacuo e gases.
PARKER_4_3 = [
    (0.070, (0.050, 0.054), (0.101, 0.107), (0.084, 0.089)),
    (0.103, (0.074, 0.080), (0.136, 0.142), (0.120, 0.125)),
    (0.139, (0.101, 0.107), (0.177, 0.187), (0.158, 0.164)),
    (0.210, (0.152, 0.162), (0.270, 0.290), (0.239, 0.244)),
    (0.275, (0.201, 0.211), (0.342, 0.362), (0.309, 0.314)),
]


def test_oring_factors_against_the_parker_face_seal_table():
    inside_liquid = []
    for w, (l_min, l_max), (g_min, g_max), (gas_min, _) in PARKER_4_3:
        width, depth = T.oring_groove(w)
        assert l_min <= depth <= l_max
        assert gas_min <= width <= g_max * 1.03
        # Ocupacao recomendada: de 60% a 85% (p. 3-9).
        assert 0.60 <= math.pi / 4 * w**2 / (width * depth) <= 0.85
        if g_min <= width <= g_max:
            inside_liquid.append(w)
    # Limite publicado na nota da caixa: a largura fixa so segue a coluna de liquidos
    # em duas secoes, e no anel mais fino fica estreita para liquido.
    assert inside_liquid == [0.103, 0.210]
    assert T.oring_groove(0.070)[0] < 0.101


def test_tap_drills_fall_inside_the_minor_diameter_limits():
    """A broca tem que deixar o furo entre o diametro menor basico da rosca interna,
    D1 = d - 2 (5/8) H com H = (raiz de 3 / 2) P (perfil metrico de 60 graus), e o
    maximo da classe 6H (ISO 2306:1972, tabela 1, que comeca em M3)."""
    pitch = {"M2": 0.4, "M2.5": 0.45, "M3": 0.5, "M4": 0.7, "M5": 0.8, "M6": 1.0}
    pitch |= {"M8": 1.25, "M10": 1.5, "M12": 1.75}
    max_6h = {"M3": 2.599, "M4": 3.422, "M5": 4.334, "M6": 5.153}
    max_6h |= {"M8": 6.912, "M10": 8.676, "M12": 10.441}
    assert set(pitch) == set(TAP_DRILL_MM) == set(T.CLEARANCE_HOLE_MM)
    for thread, drill in TAP_DRILL_MM.items():
        nominal = float(thread[1:])
        minor = nominal - 2 * 5 / 8 * math.sqrt(3) / 2 * pitch[thread]
        assert minor < drill <= max_6h.get(thread, nominal)
        # Furo passante deixa o parafuso passar.
        assert T.CLEARANCE_HOLE_MM[thread] > nominal


def test_sealed_box_body_volume_matches_the_formula():
    """Caixa de baixo + aba - cavidade de cantos arredondados - canal - 4 furos.

    Canal: faixa de largura constante w em torno de uma linha de centro fechada de
    comprimento Lc. A area da faixa e Lc * w: nos trechos retos e comprimento vezes
    w, e em cada canto (um quarto de coroa de raios r - w/2 e r + w/2) e
    (pi / 4) * ((r + w/2)^2 - (r - w/2)^2) = (pi / 2) * r * w, o arco vezes w.
    """
    p = mm_params(built("caixa_corpo"))
    w, depth = p["largura_canal"], p["profundidade_canal"]
    center_len = T.rounded_rectangle_perimeter(
        p["canal_int_x"] + w, p["canal_int_y"] + w, p["raio_canal_int"] + w / 2
    )
    cavity = p["int_x"] * p["int_y"] - (4 - math.pi) * p["raio_cavidade"] ** 2
    expected = (
        p["ext_x"] * p["ext_y"] * (p["altura"] - p["esp_aba"])
        + p["aba_x"] * p["aba_y"] * p["esp_aba"]
        - cavity * p["int_z"]
        - center_len * w * depth
        - 4 * math.pi / 4 * TAP_DRILL_MM["M3"] ** 2 * p["esp_aba"]
    )
    assert built("caixa_corpo").solid.volume == pytest.approx(expected, rel=1e-9)
    assert any(f"{center_len:.2f}".replace(".", ",") in n for n in models()["caixa_corpo"].notes)
    # Aba mais grossa: a caixa de baixo encurta e a aba cresce o mesmo tanto; cavidade
    # e canal nao mudam, e os furos (que so atravessam a aba) ficam mais compridos.
    thick = build_solid(models()["caixa_corpo"].doc, {"esp_aba": "6 mm"}).solid.volume
    overhang = p["aba_x"] * p["aba_y"] - p["ext_x"] * p["ext_y"]
    holes = 4 * math.pi / 4 * TAP_DRILL_MM["M3"] ** 2
    assert thick - built("caixa_corpo").solid.volume == pytest.approx(
        (overhang - holes) * (6.0 - p["esp_aba"]), rel=1e-9
    )


def test_lid_closes_the_box_with_aligned_holes_and_zero_intersection():
    body, lid = models()["caixa_corpo"], models()["caixa_tampa"]
    check = fit.compatible(mount(lid, "vedacao"), mount(body, "tampa"))
    assert check.ok
    pose = fit.solve(mount(lid, "vedacao"), mount(body, "tampa"), Frame.identity())
    placed = T.place(built("caixa_tampa").solid, pose)
    assert T.interference_volume(built("caixa_corpo").solid, placed) <= TOL
    # A tampa cobre a aba inteira e fecha o canal: mesma caixa envolvente em X e Y.
    (b_lo, b_hi), l_bb = built("caixa_corpo").bounding_box, placed.bounding_box()
    assert (l_bb.min.X, l_bb.max.X) == pytest.approx((b_lo[0] * 1e3, b_hi[0] * 1e3))
    assert (l_bb.min.Y, l_bb.max.Y) == pytest.approx((b_lo[1] * 1e3, b_hi[1] * 1e3))
    assert l_bb.min.Z == pytest.approx(b_hi[2] * 1e3)
    # Pinos na broca da rosca, nos quatro cantos, atravessam tampa e aba sem tocar.
    p = mm_params(built("caixa_corpo"))
    top = p["altura"]
    pins = None
    for sx in (-1, 1):
        for sy in (-1, 1):
            pin = bd.Pos(sx * p["x_parafuso"], sy * p["y_parafuso"], top - p["esp_aba"] - 1) * (
                bd.Cylinder(TAP_DRILL_MM["M3"] / 2, p["esp_aba"] + 10.0, align=LOW)
            )
            pins = pin if pins is None else pins + pin
    assert T.interference_volume(built("caixa_corpo").solid, pins) <= TOL
    assert T.interference_volume(placed, pins) <= TOL
    # Negativos: tampa 1 mm para baixo entra na aba; tampa sem furos bate nos pinos.
    low = Frame(pose.rot, pose.pos - np.array([0.0, 0.0, 1e-3]))
    assert (
        T.interference_volume(built("caixa_corpo").solid, T.place(built("caixa_tampa").solid, low))
        > 1.0
    )
    assert T.interference_volume(T.place(bd.Box(109.4, 79.4, 3, align=LOW), pose), pins) > 1.0


def test_sealed_box_says_it_does_not_prove_sealing():
    body, lid = models()["caixa_corpo"], models()["caixa_tampa"]
    assert "NAO prova estanqueidade" in T.sealed_box.__doc__
    for template in (body, lid):
        assert any("não testa vedação" in n and "tabela 4-3" in n for n in template.notes)
    assert "simplificação da bancada" in body.origins["compressao"]
    assert "p. 4-18" in body.origins["compressao"]
    assert "não testa vedação" in T.TEMPLATES["sealed_box"].description
    with pytest.raises(T.TemplateError, match="terra"):
        T.sealed_box(("80 mm", "50 mm", "30 mm"), "3 mm", MATERIAL, land="7 mm")
    # Parede grossa: os furos passantes da aba desceriam riscando a parede.
    with pytest.raises(T.TemplateError, match="entrariam na parede"):
        T.sealed_box(("80 mm", "50 mm", "30 mm"), "10 mm", MATERIAL)


# --- Registro ----------------------------------------------------------------------------


GENERATE_ARGS = {
    "motor_bracket": {"motor_part": "pololu.37d-12v-50-1-encoder", "material_id": MATERIAL},
    "d_hub": {"motor_part": "pololu.37d-12v-50-1-encoder", "material_id": MATERIAL},
    "wheel": {"diameter": "80 mm", "width": "20 mm", "material_id": MATERIAL},
    "chassis_plate": {
        "length": "200 mm",
        "width": "120 mm",
        "thickness": "3 mm",
        "material_id": MATERIAL,
    },
    "battery_holder": {"battery_part": "generico.lipo-3s-2200mah-30c", "material_id": MATERIAL},
    "sealed_box": {
        "inner_x": "80 mm",
        "inner_y": "50 mm",
        "inner_z": "30 mm",
        "wall": "3 mm",
        "material_id": MATERIAL,
    },
}


def test_registry_lists_the_six_models_in_portuguese():
    assert set(T.TEMPLATES) == set(GENERATE_ARGS)
    listing = T.list_templates()
    assert json.loads(json.dumps(listing)) == listing
    for entry in listing:
        assert entry["title"] and entry["description"] and entry["pieces"]
        assert all(a["title"] and a["kind"] for a in entry["args"])
        assert any(a["name"] == "material_id" for a in entry["args"])
    assert [e["pieces"] for e in listing if e["id"] == "sealed_box"] == [["corpo", "tampa"]]


@pytest.mark.parametrize("template_id", sorted(GENERATE_ARGS))
def test_registry_generates_each_model_from_plain_arguments(template_id):
    parts = {**real_parts(), **library()}
    out = T.generate(template_id, parts, GENERATE_ARGS[template_id])
    assert len(out) == len(T.TEMPLATES[template_id].pieces)
    for template in out:
        assert build_solid(template.doc).solid.volume > 0
    required = {a.name for a in T.TEMPLATES[template_id].args if a.required}
    assert required <= set(GENERATE_ARGS[template_id])


@pytest.mark.parametrize("template_id", sorted(GENERATE_ARGS))
def test_registry_defaults_are_the_defaults_of_the_functions(template_id):
    """Os padroes do registro estao escritos a mao ao lado dos das funcoes: passar
    todos explicitamente tem que dar o mesmo documento que nao passar nenhum."""
    parts = {**real_parts(), **library()}
    info = T.TEMPLATES[template_id]
    explicit = {a.name: a.default for a in info.args if a.default is not None}
    assert explicit, "todo modelo tem pelo menos uma opcao com padrao"
    plain = T.generate(template_id, parts, GENERATE_ARGS[template_id])
    full = T.generate(template_id, parts, {**explicit, **GENERATE_ARGS[template_id]})
    assert [t.doc for t in full] == [t.doc for t in plain]


def test_registry_reaches_the_optional_branches():
    parts = {**real_parts(), **library()}
    motor_id = "pololu.37d-12v-50-1-encoder"
    (wheel,) = T.generate(
        "wheel", parts, {**GENERATE_ARGS["wheel"], "bore": "d", "motor_part": motor_id}
    )
    assert wheel.doc == models()["roda_d"].doc
    (hub,) = T.generate("d_hub", parts, {**GENERATE_ARGS["d_hub"], "round_relief": "3.5 mm"})
    assert hub.doc == models()["cubo_alivio"].doc
    with pytest.raises(T.TemplateError, match="um de: cubo, d"):
        T.generate("wheel", parts, {**GENERATE_ARGS["wheel"], "bore": "x"})
    with pytest.raises(T.TemplateError, match="número inteiro"):
        T.generate("d_hub", parts, {**GENERATE_ARGS["d_hub"], "bolt_count": "4"})


def test_registry_refuses_bad_requests_in_portuguese():
    parts = {**real_parts(), **library()}
    with pytest.raises(T.TemplateError, match="modelo desconhecido"):
        T.generate("foguete", parts, {})
    with pytest.raises(T.TemplateError, match="exige: motor_part"):
        T.generate("motor_bracket", parts, {"material_id": MATERIAL})
    with pytest.raises(T.TemplateError, match="não está na biblioteca"):
        T.generate("d_hub", parts, {"motor_part": "nao.existe", "material_id": MATERIAL})
    with pytest.raises(T.TemplateError, match="não tem o argumento"):
        T.generate("wheel", parts, {**GENERATE_ARGS["wheel"], "pneu": "sim"})
    plain = T.generate("chassis_plate", parts, {**GENERATE_ARGS["chassis_plate"], "holes_x": 0})
    assert "grade" not in [f.id for f in plain[0].doc.features]


def test_generated_bracket_matches_the_fixture_file():
    """O documento gerado para o motor ficticio, gravado como a oficina gravaria. Se
    a arvore do modelo mudar, este arquivo tem que ser regravado de proposito."""
    path = TEMPLATE_FIXTURES / "suporte_motor_ficticio.peca.yaml"
    doc = models()["suporte_ficticio"].doc
    assert load_peca(path) == doc
    lines = path.read_text(encoding="utf-8").splitlines()
    body = "\n".join(line for line in lines if not line.startswith("#")) + "\n"
    assert body == T.dump_peca(doc)
