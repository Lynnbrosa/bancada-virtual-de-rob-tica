"""Visao do robo de cano: projecao no cilindro, limites e detector em cena sintetica."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

pytest.importorskip("mujoco", exc_type=ImportError)

from bancada.core.quantity import Confidence, Quantity, Source
from bancada.learn.camera import Intrinsics, camera_spec
from bancada.parts import load_library
from bancada.vision import evaluate as ev
from bancada.vision.cli import DEFAULT_CAMERA, add_vision_parsers
from bancada.vision.detect import (
    MANCHA,
    RACHADURA,
    DetectorParams,
    Prepared,
    _ridges,
    crack_candidates,
    detect,
    nearest_full_ring,
    select,
    stain_candidates,
)
from bancada.vision.limits import limit_at, pixel_footprint, projected_shift
from bancada.vision.pipe_scene import (
    Crack,
    Leak,
    PipeScene,
    _crack_coverage,
    _wrap_gaussian,
    render,
    wall_coordinates,
    wall_points,
)

ROOT = Path(__file__).parent.parent
R = 0.15
Z_RANGE = (0.24, 0.44)
# Tolerancia publicada da largura medida, na cena sintetica: a maior entre os dois.
WIDTH_TOL_ABS = 0.3e-3
WIDTH_TOL_REL = 0.15


@pytest.fixture(scope="module")
def intr() -> Intrinsics:
    return camera_spec(load_library(ROOT / "parts").parts[DEFAULT_CAMERA]).intrinsics


def _straight(width: float) -> Crack:
    return Crack("longitudinal", width, (np.array([[0.28, 0.2], [0.38, 0.2]]),))


def test_known_wall_point_lands_on_the_expected_pixel():
    # f = 1000 px, R = 150 mm, Z = 300 mm: r = f R / Z = 500 px do centro.
    cam = Intrinsics(2000, 1200, 1000.0, 1000.0, 1000.0, 600.0)
    # 12 h (topo), 3 h (direita), 6 h (fundo), 9 h (esquerda).
    arc = np.array([0.0, 0.25, 0.5, 0.75]) * 2 * math.pi * R
    uv = cam.project(wall_points(0.3, arc, R))
    np.testing.assert_allclose(uv, [[1000, 100], [1500, 600], [1000, 1100], [500, 600]], atol=1e-9)


def test_ray_and_projection_are_inverse(intr):
    z, arc = wall_coordinates(intr, R)
    rows, cols = np.array([10, 400, 700, 1290]), np.array([5, 1500, 300, 2200])
    uv = intr.project(wall_points(z[rows, cols], arc[rows, cols], R))
    np.testing.assert_allclose(uv, np.stack([cols + 0.5, rows + 0.5], axis=1), atol=2e-3)


def test_pixel_footprint_matches_the_exact_projection(intr):
    z, dz = 0.3, 1e-6
    axial, around = pixel_footprint(z, R, intr)
    np.testing.assert_allclose(dz / projected_shift(z, dz, R, intr), axial, rtol=1e-4)
    arc = np.radians(np.arange(360)) * R
    a = intr.project(wall_points(z, arc, R))
    b = intr.project(wall_points(z, arc + dz, R))
    np.testing.assert_allclose(dz / np.linalg.norm(b - a, axis=1), around, rtol=1e-4)


def test_robot_at_the_speed_limit_blurs_one_pixel(intr):
    exposure = 2e-3
    limit = limit_at(0.3, R, intr, exposure)
    shift = projected_shift(0.3, limit.max_speed * exposure, R, intr)
    assert shift.max() == pytest.approx(1.0, rel=0.01)
    # Metade da exposicao, o dobro da velocidade.
    assert limit_at(0.3, R, intr, exposure / 2).max_speed == pytest.approx(2 * limit.max_speed)


def test_thin_crack_darkens_the_pixel_in_proportion_to_its_area():
    pixel = 1e-3
    arc = 0.2 + (np.arange(-10, 11) + 0.3) * pixel
    s = np.full(arc.shape, 0.33)
    size = np.full(arc.shape, pixel)
    for width in (0.2e-3, 0.7e-3, 3e-3):
        cover = _crack_coverage(_straight(width), s, arc, size, size, 2 * math.pi * R)
        assert cover.sum() * pixel == pytest.approx(width, rel=1e-5)


def test_turbid_water_lowers_contrast_by_beer_lambert(intr):
    c = Quantity(
        value=2.0, unit="1/m", source=Source(note="valor de teste"), confidence=Confidence.ESTIMADO
    )
    # Contraste de um ponto dentro da rachadura larga contra a parede ao lado dela.
    pixel = np.floor(intr.project(wall_points(0.33, np.array([0.2, 0.212]), R))).astype(int)
    values = []
    for attenuation in (None, c):
        scene = PipeScene(R, 1, (_straight(8e-3),), incrustations=0, attenuation=attenuation)
        image = render(scene, intr, 0.0, z_range=Z_RANGE).image
        patch = [image[v - 1 : v + 2, u - 1 : u + 2].astype(float) for u, v in pixel]
        inside, wall = (((p / 255) ** 2.2).mean() for p in patch)
        values.append(1 - inside / wall)
    assert values[1] / values[0] == pytest.approx(math.exp(-2.0 * math.hypot(0.33, R)), rel=0.12)


def test_wide_cracks_are_seen_hairlines_are_not_and_clean_pipe_stays_silent(intr):
    """Semente so deste teste, fora das de ajuste e de medida. O criterio e o que a optica
    impoe: a rachadura de 0,02 a 0,03 mm cobre menos de um decimo do pixel e some; a de 1 a
    2 mm cobre varios pixels e tem que aparecer. No meio, quem diz e evaluate()."""
    bins = ((0.02, 0.03), (1.0, 2.0))
    out = ev.evaluate(intr, R, Z_RANGE, seed=300, per_bin=3, clean=4, bins=bins)
    hairline, wide = (b["achadas"] for b in out["recall_por_largura"])
    assert hairline == 0
    assert wide == 3
    assert out["cano_limpo"]["alarmes_por_metro"] == 0
    assert out["precisao_rachadura"]["falsas"] == 0


def _wall_only(level: np.ndarray, cols: int = 400) -> Prepared:
    """Parede ja pronta, sem camera: brilho por linha (arco), igual ao longo de s."""
    wall = np.repeat(level[:, None], cols, axis=1).astype(np.float32)
    dark = 1 - wall
    response, angle = _ridges(dark, DetectorParams().scales)
    ring = np.zeros(cols, dtype=bool)
    return Prepared(wall, dark, response * 1e3, angle, ring, 0.0, R, DetectorParams().step)


def test_step_edge_is_not_a_line():
    rows = 1884
    x = np.arange(rows)
    step = 1 - 0.4 / (1 + np.exp(-(x - 600) / 2.0)) + 0.4 / (1 + np.exp(-(x - 1300) / 2.0))
    line = 1 - 0.4 * np.exp(-(((x - 600) / 2.0) ** 2))
    assert crack_candidates(_wall_only(step), 5.0, 0.3) == []
    found = crack_candidates(_wall_only(line), 5.0, 0.3)
    assert len(found) == 1
    assert found[0].points[:, 1].mean() == pytest.approx(600.5 * DetectorParams().step, abs=2e-4)


def _stain_wall(edge_mm: float, run: slice = slice(500, 800), across: slice = slice(150, 210)):
    """Mancha 45% mais escura; `edge_mm` e o desvio padrao do esfumado da borda."""
    step = DetectorParams().step
    wall = np.ones((1884, 400), dtype=np.float32)
    wall[run, across] = 0.55
    wall = ndimage.gaussian_filter(wall, edge_mm * 1e-3 / step)
    blank = np.zeros_like(wall)
    return Prepared(wall, blank, blank, blank, np.zeros(400, dtype=bool), 0.0, R, step)


def test_only_a_dark_patch_with_a_sharp_edge_that_runs_down_is_a_leak_stain():
    params = DetectorParams()

    def stains(prep):
        return select([], stain_candidates(prep, params.stain_depth), R, params)

    sharp = stains(_stain_wall(1.0))
    assert [d.kind for d in sharp] == [MANCHA]
    assert sharp[0].length == pytest.approx(0.150, abs=0.01)
    assert sharp[0].width == pytest.approx(0.030, abs=0.004)
    # Mesma mancha com a borda esfumada em 12 mm, como a ferrugem da cena.
    assert stains(_stain_wall(12.0)) == []
    # Mancha comprida ao longo do cano: agua nao escorre nessa direcao.
    assert stains(_stain_wall(1.0, slice(500, 560), slice(50, 350))) == []


def test_crack_crossing_a_leak_stain_is_still_found(intr):
    # Caso perdido no ajuste ate o teste de degrau passar a ser feito ponto a ponto.
    stain = Leak(s=0.34, arc=0.17, width=0.035, length=0.18, hole=3e-3)
    crack = Crack("longitudinal", 1.5e-3, (np.array([[0.29, 0.26], [0.39, 0.26]]),))
    frame = render(PipeScene(R, 41, (crack,), (stain,)), intr, 0.0, z_range=Z_RANGE)
    found = detect(frame.image, intr, R, 0.0, Z_RANGE).detections
    assert sorted({d.kind for d in found}) == [MANCHA, RACHADURA]
    lines = np.concatenate([d.points for d in found if d.kind == RACHADURA])
    assert np.abs(lines[:, 1] - 0.26).max() < ev.MATCH_DISTANCE
    assert np.ptp(lines[:, 0]) > 0.08


def test_fourier_filter_equals_the_direct_one():
    noise = np.random.default_rng(0).standard_normal((120, 90), dtype=np.float32)
    direct = ndimage.gaussian_filter(noise, (4.0, 30.0), mode="wrap")
    np.testing.assert_allclose(_wrap_gaussian(noise, (4.0, 30.0)), direct, atol=2e-6)


def test_straight_crack_is_found_in_place_with_the_published_width(intr):
    for width in (1.0e-3, 2.5e-3):
        frame = render(PipeScene(R, 41, (_straight(width),)), intr, 0.0, z_range=Z_RANGE)
        found = detect(frame.image, intr, R, 0.0, Z_RANGE).detections
        assert [d.kind for d in found] == [RACHADURA]
        assert found[0].s == pytest.approx(0.33, abs=5e-3)
        assert found[0].clock == pytest.approx(0.2 / (2 * math.pi * R) * 12, abs=0.1)
        assert found[0].length == pytest.approx(0.1, abs=0.01)
        assert found[0].width == pytest.approx(width, abs=max(WIDTH_TOL_ABS, WIDTH_TOL_REL * width))


def test_same_seed_same_image_and_same_detections(intr):
    scene = PipeScene(R, 41, (_straight(2e-3),))
    a = render(scene, intr, 0.0, z_range=Z_RANGE)
    b = render(scene, intr, 0.0, z_range=Z_RANGE)
    assert np.array_equal(a.image, b.image)
    one, two = (detect(f.image, intr, R, 0.0, Z_RANGE).detections for f in (a, b))
    assert [d.as_dict() for d in one] == [d.as_dict() for d in two]


def test_inspection_band_must_show_the_whole_ring(intr):
    with pytest.raises(ValueError, match="volta inteira"):
        detect(np.zeros((intr.height, intr.width, 3), np.uint8), intr, R, 0.0, (0.1, 0.3))
    assert nearest_full_ring(intr, R) < Z_RANGE[0]


def test_tuning_seed_is_refused_for_measurement(intr):
    with pytest.raises(ValueError, match="semente de ajuste"):
        ev.evaluate(intr, R, Z_RANGE, seed=ev.TUNING_SEED)


def test_cli_prints_the_limits_and_rejects_a_bare_number(capsys):
    parser = argparse.ArgumentParser()
    add_vision_parsers(parser.add_subparsers(required=True))
    base = ["visao", "limites", "--parts", str(ROOT / "parts")]
    args = parser.parse_args([*base, "--diametro", "300 mm", "--exposicao", "2 ms"])
    assert args.func(args) == 0
    assert "mm/s" in capsys.readouterr().out
    args = parser.parse_args([*base, "--diametro", "300"])
    assert args.func(args) == 2
    assert "erro:" in capsys.readouterr().err


def test_demo_without_scipy_says_what_to_install(monkeypatch, tmp_path, capsys):
    import sys

    from bancada.cli import main

    for name in [n for n in sys.modules if n.startswith("bancada.vision.")]:
        if not name.endswith(".cli"):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "scipy", None)
    assert main(["visao", "demo", "--saida", str(tmp_path)]) == 2
    assert "--extra vision" in capsys.readouterr().err
