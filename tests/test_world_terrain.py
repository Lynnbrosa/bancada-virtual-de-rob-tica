"""Fase 7, mundos de mapa de alturas: terreno procedural e varredura 3D."""

import math
import struct
from pathlib import Path

import mujoco
import numpy as np
import pytest

from bancada.io import load_scenario
from bancada.physics.terrain import ground_height, hfield_heights
from bancada.scenario.heightfield import (
    HeightfieldError,
    mesh_heights,
    procedural_heights,
    read_triangles,
)
from bancada.scenario.schema import Scenario
from bancada.scenario.worlds import WorldError, standalone_mjcf, world_mjcf

WORLDS = Path(__file__).parent / "fixtures" / "worlds"
G = 9.80665


def q(value, unit="dimensionless"):
    return {
        "value": value,
        "unit": unit,
        "source": {"note": "valor escolhido para o teste"},
        "confidence": "estimado",
    }


TERRAIN = {
    "type": "terrain",
    "friction": q(0.7),
    "seed": 7,
    "amplitude": "30 mm",
    "correlation_length": "0.4 m",
    "length": "8 m",
    "width": "6 m",
}


def build(world: dict, bodies=(), base_dir=None):
    scn = Scenario.model_validate({"name": "teste", "world": world})
    wx = world_mjcf(scn.world, base_dir=base_dir)
    model = mujoco.MjModel.from_xml_string(standalone_mjcf(wx, extra_bodies=list(bodies)))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return wx, model, data


# --- terreno procedural ---


def test_same_seed_same_terrain_and_other_seed_other_terrain():
    args = dict(amplitude=0.03, correlation_length=0.4, length=8.0, width=6.0)
    a = procedural_heights(seed=7, **args)
    b = procedural_heights(seed=7, **args)
    c = procedural_heights(seed=8, **args)
    assert np.array_equal(a.z, b.z)
    assert not np.allclose(a.z, c.z, atol=1e-3)
    # Valores fixados: se o gerador (ou o sorteio do numpy) mudar, o terreno de
    # uma semente ja usada mudaria sem aviso. Este teste avisa.
    assert a.z.shape == (121, 161)
    assert a.z[5, 7] == pytest.approx(0.008928568256020702, abs=1e-12)
    assert a.z[40, 100] == pytest.approx(0.05137609515540956, abs=1e-12)
    # O mesmo pelo caminho do cenario: o MJCF gerado e identico, byte a byte.
    scn = Scenario.model_validate({"name": "t", "world": TERRAIN})
    assert standalone_mjcf(world_mjcf(scn.world)) == standalone_mjcf(world_mjcf(scn.world))


def test_compiled_terrain_has_the_requested_rms_and_a_flat_spawn_pad():
    wx, model, _ = build(TERRAIN)
    heights = hfield_heights(model)
    grid = wx.heights
    # O que o MuJoCo guarda (float32, normalizado) e o que foi gerado.
    assert np.abs(heights - grid.z).max() < 1e-6
    gx, gy = np.meshgrid(grid.x, grid.y)
    r = np.hypot(gx, gy)
    full = r >= 0.3 + 0.4  # fora da area achatada e da transicao
    rms = math.sqrt(float((heights[full] ** 2).mean()))
    # Tolerancia publicada: 0,1% da amplitude pedida (medida no modelo compilado).
    assert rms == pytest.approx(0.03, rel=1e-3)
    assert abs(float(heights[full].mean())) < 1e-5
    # Area achatada: o robo nasce em z = 0.
    assert np.abs(heights[r <= 0.3]).max() < 1e-6
    assert np.array_equal(wx.origin, np.zeros(3))


def test_terrain_height_in_the_compiled_model_at_known_points():
    # Terreno nao e simetrico: se linhas ou colunas estivessem trocadas ou
    # espelhadas no hfield, a altura num ponto (x, y) nao bateria.
    wx, model, data = build(TERRAIN)
    grid = wx.heights
    i, j = 37, 131
    assert ground_height(model, data, grid.x[j], grid.y[i]) == pytest.approx(grid.z[i, j], abs=1e-6)
    for x, y in ((2.0, 1.0), (-3.1, 2.2), (1.234, -2.345), (-0.5, -2.9)):
        # Entre pontos da grade o MuJoCo usa dois triangulos por celula e
        # height_at e bilinear: diferenca de ate 0,05 mm neste terreno.
        assert ground_height(model, data, x, y) == pytest.approx(grid.height_at(x, y), abs=5e-5)
    assert abs(grid.height_at(2.0, 1.0) - grid.height_at(-2.0, 1.0)) > 1e-3


def test_autocorrelation_matches_the_gaussian_law_of_the_generator():
    # C(r) = exp(-r^2 / (2 L^2)): em r = L vale exp(-1/2), em r = 2 L vale exp(-2).
    # Media de 20 sementes num terreno de 40 L de lado, sem area achatada.
    length = 0.4
    at_l, at_2l = [], []
    for seed in range(20):
        grid = procedural_heights(
            seed=seed,
            amplitude=1.0,
            correlation_length=length,
            length=16.0,
            width=16.0,
            resolution=0.1,
            flat_radius=0.0,
        )
        z = grid.z - grid.z.mean()
        var = float((z * z).mean())
        for lag, out in ((4, at_l), (8, at_2l)):
            along_x = float((z[:, :-lag] * z[:, lag:]).mean())
            along_y = float((z[:-lag, :] * z[lag:, :]).mean())
            out.append((along_x + along_y) / 2 / var)
    # Tolerancia publicada: 0,03 em valor absoluto da correlacao.
    assert np.mean(at_l) == pytest.approx(math.exp(-0.5), abs=0.03)
    assert np.mean(at_2l) == pytest.approx(math.exp(-2.0), abs=0.03)


def test_sphere_dropped_on_the_terrain_hits_it_at_the_free_fall_time():
    # Queda livre ate a superficie: t = sqrt(2 d / g), com d a distancia do ponto
    # mais baixo da esfera ate o terreno naquele (x, y).
    x, y, r, z0 = 2.0, 1.0, 0.02, 0.6
    ball = (
        f'<body name="bola" pos="{x} {y} {z0}"><freejoint/>'
        f'<geom type="sphere" size="{r}" mass="0.1"/></body>'
    )
    wx, model, data = build(TERRAIN, [ball])
    drop = z0 - r - wx.heights.height_at(x, y)
    hit = None
    for _ in range(1000):
        mujoco.mj_step(model, data)
        if data.ncon > 0:
            hit = data.time
            break
    # Tolerancia publicada: 2 ms (dois passos de simulacao).
    assert hit == pytest.approx(math.sqrt(2 * drop / G), abs=2e-3)
    for _ in range(3000):
        mujoco.mj_step(model, data)
    # Nao atravessa: continua sobre o terreno.
    bx, by, bz = data.qpos[:3]
    assert bz - r > wx.heights.height_at(bx, by) - 1e-3


def test_terrain_errors_are_reported_in_portuguese():
    with pytest.raises(WorldError, match="limite"):
        build({**TERRAIN, "resolution": "1 mm"})
    with pytest.raises(WorldError, match="achatada"):
        build({**TERRAIN, "length": "1 m", "width": "1 m", "flat_radius": "2 m"})


# --- varredura 3D ---


def _write_binary_stl(path: Path, tris: np.ndarray) -> None:
    with path.open("wb") as fh:
        fh.write(b"\0" * 80 + struct.pack("<I", len(tris)))
        for tri in tris:
            fh.write(struct.pack("<12fH", 0.0, 0.0, 0.0, *tri.reshape(-1), 0))


def _pyramid(base: float, height: float) -> np.ndarray:
    """Piramide de base quadrada centrada na origem, com o chao em volta (um
    quadrado de lado 2 * base em z = 0, em 8 triangulos em leque)."""
    apex = [0.0, 0.0, height]
    h = base / 2
    corners = [[-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0]]
    outer = [[-base, -base, 0], [base, -base, 0], [base, base, 0], [-base, base, 0]]
    tris = []
    for i in range(4):
        j = (i + 1) % 4
        tris.append([corners[i], corners[j], apex])
        tris.append([outer[i], outer[j], corners[j]])
        tris.append([outer[i], corners[j], corners[i]])
    return np.array(tris, dtype=float)


def test_scan_fixture_heights_follow_the_mesh_plane_equations():
    path = WORLDS / "varredura.yaml"
    scn = load_scenario(path)
    wx = world_mjcf(scn.world, base_dir=path.parent)
    model = mujoco.MjModel.from_xml_string(standalone_mjcf(wx))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert wx.heights.missing == 0
    # Patamar em z = 0 ate x = 1; dai rampa z = 0,1 (x - 1).
    for x, y in ((-0.8, 0.3), (0.0, 0.0), (0.95, -0.9)):
        assert ground_height(model, data, x, y) == pytest.approx(0.0, abs=1e-6)
    for x, y in ((1.5, 0.0), (2.25, 0.7), (2.9, -0.6)):
        assert ground_height(model, data, x, y) == pytest.approx(0.1 * (x - 1), abs=1e-6)
    assert wx.origin == pytest.approx([0, 0, 0], abs=1e-9)
    assert any("mapa de alturas" in note for note in wx.notes)


def test_sphere_rolls_down_the_scanned_incline_with_five_sevenths_g_sin():
    # Esfera macica rolando sem deslizar num plano inclinado:
    # a = g sen(theta) / (1 + 2/5) = 5/7 g sen(theta) (Halliday, cap. 11).
    path = WORLDS / "varredura.yaml"
    scn = load_scenario(path)
    wx = world_mjcf(scn.world, base_dir=path.parent)
    theta = math.atan(0.1)
    r = 0.03
    normal = np.array([-math.sin(theta), 0.0, math.cos(theta)])
    start = np.array([2.8, 0.0, 0.18]) + normal * (r + 2e-4)
    ball = (
        f'<body name="bola" pos="{float(start[0])!r} 0 {float(start[2])!r}"><freejoint/>'
        f'<geom type="sphere" size="{r}" mass="0.2"/></body>'
    )
    model = mujoco.MjModel.from_xml_string(standalone_mjcf(wx, extra_bodies=[ball]))
    data = mujoco.MjData(model)
    downhill = np.array([-math.cos(theta), 0.0, -math.sin(theta)])
    marks = {}
    for k in range(1, 1201):
        mujoco.mj_step(model, data)
        if k in (300, 1200):
            marks[k] = (data.time, float(data.qvel[:3] @ downhill))
    accel = (marks[1200][1] - marks[300][1]) / (marks[1200][0] - marks[300][0])
    # Tolerancia publicada: 1%.
    assert accel == pytest.approx(5 / 7 * G * math.sin(theta), rel=0.01)
    assert data.qpos[0] > 1.0  # ainda na rampa durante a medida


def test_binary_stl_in_millimetres_becomes_the_right_heightfield(tmp_path):
    _write_binary_stl(tmp_path / "piramide.stl", _pyramid(base=1000.0, height=300.0))
    world = {
        "type": "scan",
        "friction": q(0.7),
        "file": "piramide.stl",
        "file_unit": "mm",
        "resolution": "25 mm",
        "offset": ["0.8 m", "0 m", "0 m"],  # a origem do cenario fica no chao, fora da piramide
    }
    wx, model, data = build(world, base_dir=tmp_path)
    # Apice em x = 0,8 m (por causa do offset), altura 0,3 m.
    assert ground_height(model, data, 0.8, 0.0) == pytest.approx(0.3, abs=1e-6)
    # Face da piramide: altura cai linearmente ate a borda da base (0,5 m do centro).
    assert ground_height(model, data, 1.05, 0.0) == pytest.approx(0.15, abs=1e-6)
    assert ground_height(model, data, 0.8, -0.25) == pytest.approx(0.15, abs=1e-6)
    assert ground_height(model, data, 0.1, 0.3) == pytest.approx(0.0, abs=1e-6)
    assert wx.origin[2] == pytest.approx(0.0, abs=1e-9)
    assert wx.heights.missing == 0


def test_ascii_stl_and_obj_readers_agree(tmp_path):
    tris = _pyramid(base=1.0, height=0.3)
    lines = ["solid t"]
    for tri in tris:
        lines += ["facet normal 0 0 0", "outer loop"]
        lines += [f"vertex {v[0]} {v[1]} {v[2]}" for v in tri]
        lines += ["endloop", "endfacet"]
    lines.append("endsolid t")
    (tmp_path / "a.stl").write_text("\n".join(lines), encoding="ascii")
    obj = [f"v {v[0]} {v[1]} {v[2]}" for v in tris.reshape(-1, 3)]
    obj += [f"f {3 * i + 1}/1/1 {3 * i + 2}/1/1 {3 * i + 3}/1/1" for i in range(len(tris))]
    (tmp_path / "a.obj").write_text("\n".join(obj), encoding="ascii")
    _write_binary_stl(tmp_path / "b.stl", tris)
    for name in ("a.stl", "a.obj", "b.stl"):
        assert read_triangles(tmp_path / name, "m") == pytest.approx(tris, abs=1e-6)
    assert read_triangles(tmp_path / "a.obj", "in") == pytest.approx(tris * 0.0254, abs=1e-9)


def test_scan_is_2_5d_overhangs_are_lost_and_gaps_are_reported(tmp_path):
    # Um tampo de mesa a 0,5 m sobre um chao em z = 0: o mapa de alturas fica com o
    # tampo (o maior z); o vao embaixo some. Limite documentado.
    floor = [[[-1, -1, 0], [1, -1, 0], [1, 1, 0]], [[-1, -1, 0], [1, 1, 0], [-1, 1, 0]]]
    top = [
        [[0, -0.5, 0.5], [1, -0.5, 0.5], [1, 0.5, 0.5]],
        [[0, -0.5, 0.5], [1, 0.5, 0.5], [0, 0.5, 0.5]],
    ]
    grid = mesh_heights(np.array(floor + top, dtype=float), 0.05)
    assert grid.height_at(0.5, 0.0) == pytest.approx(0.5)
    assert grid.height_at(-0.5, 0.0) == pytest.approx(0.0)
    assert grid.missing == 0
    # Malha que nao cobre o retangulo todo (um triangulo so): os pontos sem dado
    # sao contados e o aviso aparece.
    _write_binary_stl(tmp_path / "tri.stl", np.array([[[-1, -1, 0.2], [1, -1, 0.2], [-1, 1, 0.2]]]))
    world = {
        "type": "scan",
        "friction": q(0.7),
        "file": "tri.stl",
        "file_unit": "m",
        "resolution": "100 mm",
        "offset": ["0.5 m", "0.5 m", "0 m"],
    }
    wx, _, _ = build(world, base_dir=tmp_path)
    assert wx.heights.missing > 0
    assert any("não cobre" in note for note in wx.notes)


def test_scan_errors(tmp_path):
    base = {"type": "scan", "friction": q(0.7), "file_unit": "m", "resolution": "50 mm"}
    (tmp_path / "nuvem.ply").write_text("ply", encoding="ascii")
    with pytest.raises(WorldError, match="nuvem de pontos"):
        build({**base, "file": "nuvem.ply"}, base_dir=tmp_path)
    _write_binary_stl(tmp_path / "p.stl", _pyramid(1.0, 0.3))
    with pytest.raises(WorldError, match="fora da varredura"):
        build({**base, "file": "p.stl", "offset": ["5 m", "0 m", "0 m"]}, base_dir=tmp_path)
    with pytest.raises(HeightfieldError, match="limite"):
        mesh_heights(_pyramid(1.0, 0.3), 0.001)


def test_perfectly_flat_scan_compiles_and_keeps_its_height(tmp_path):
    flat = np.array(
        [[[-1, -1, 0.3], [1, -1, 0.3], [1, 1, 0.3]], [[-1, -1, 0.3], [1, 1, 0.3], [-1, 1, 0.3]]],
        dtype=float,
    )
    _write_binary_stl(tmp_path / "plano.stl", flat)
    world = {
        "type": "scan",
        "friction": q(0.7),
        "file": "plano.stl",
        "file_unit": "m",
        "resolution": "100 mm",
    }
    wx, model, data = build(world, base_dir=tmp_path)
    assert ground_height(model, data, 0.3, 0.2) == pytest.approx(0.3, abs=1e-5)
    # O robo nasce em cima do piso varrido, nao em z = 0.
    assert wx.origin == pytest.approx([0, 0, 0.3], abs=1e-6)  # STL guarda float32
