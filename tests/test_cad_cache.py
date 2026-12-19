"""Cache da geometria da oficina. Pecas ficticias."""

import os

import numpy as np
import pytest

from bancada.cad import FeatureError, build, cache_key, cached_build
from tests.test_cad_build import BOX, BOX_PARAMS, A, B, C, library, make_doc

if os.environ.get("BANCADA_CAD_REQUIRED") != "1":
    pytest.importorskip("build123d", exc_type=ImportError)

HOLE = {
    "id": "furo",
    "op": "furo",
    "on": {"face_de": "corpo", "direcao": "+Z"},
    "at": ["7 mm", "3 mm"],
    "kind": "passante",
    "d": "6 mm",
}


def test_miss_then_hit_gives_the_same_numbers(tmp_path):
    doc = make_doc([*BOX, HOLE], BOX_PARAMS)
    direct = build(doc, library())
    first = cached_build(doc, library(), tmp_path)
    second = cached_build(doc, library(), tmp_path)
    assert (first.hit, second.hit) == (False, True)
    assert first.key == second.key == cache_key(doc)
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"{first.key}.brep", f"{first.key}.json"]
    for got in (first.result, second.result):
        assert got.volume == pytest.approx(direct.volume, rel=1e-12)
        assert got.mass == pytest.approx(direct.mass, rel=1e-12)
        assert np.allclose(got.center_of_mass, direct.center_of_mass, atol=1e-14)
        assert np.allclose(got.inertia, direct.inertia, rtol=1e-9, atol=1e-18)
        assert got.features == direct.features
        assert got.params == direct.params
        assert got.warnings == direct.warnings


def test_key_changes_with_params_and_features_but_not_with_material():
    doc = make_doc([*BOX, HOLE], BOX_PARAMS)
    assert cache_key(doc, {"c": "25 mm"}) != cache_key(doc)
    assert cache_key(doc, {"c": BOX_PARAMS["c"]}) == cache_key(doc)
    assert cache_key(make_doc(BOX, BOX_PARAMS)) != cache_key(doc)
    other = doc.model_copy(update={"material": "outro.material", "name": "outro"})
    assert cache_key(other) == cache_key(doc)
    assert len(cache_key(doc)) == 64


def test_param_override_is_a_different_entry(tmp_path):
    doc = make_doc(BOX, BOX_PARAMS)
    base = cached_build(doc, library(), tmp_path)
    tall = cached_build(doc, library(), tmp_path, {"c": "25 mm"})
    assert not tall.hit
    assert tall.result.volume == pytest.approx(base.result.volume * 25.0 / C, rel=1e-9)
    assert cached_build(doc, library(), tmp_path, {"c": "25 mm"}).hit


def test_density_change_is_never_stale(tmp_path):
    """A massa e recalculada a cada leitura: mudar a densidade na biblioteca muda a
    massa mesmo com o solido vindo do cache."""
    doc = make_doc(BOX, BOX_PARAMS)
    first = cached_build(doc, library(1000.0), tmp_path)
    second = cached_build(doc, library(2500.0), tmp_path)
    assert second.hit
    assert first.result.mass == pytest.approx(1000.0 * A * B * C * 1e-9, rel=1e-9)
    assert second.result.mass == pytest.approx(2500.0 * A * B * C * 1e-9, rel=1e-9)


def test_broken_cache_file_is_rebuilt(tmp_path):
    doc = make_doc(BOX, BOX_PARAMS)
    first = cached_build(doc, library(), tmp_path)
    (tmp_path / f"{first.key}.brep").write_text("lixo", encoding="utf-8")
    again = cached_build(doc, library(), tmp_path)
    assert not again.hit
    assert again.result.volume == pytest.approx(first.result.volume, rel=1e-12)
    assert cached_build(doc, library(), tmp_path).hit


def test_failed_build_is_not_cached(tmp_path):
    bad = {"id": "arred", "op": "filete", "target": "corpo", "edges": "todas", "r": "50 mm"}
    doc = make_doc([*BOX, bad], BOX_PARAMS)
    for _ in range(2):
        with pytest.raises(FeatureError) as exc:
            cached_build(doc, library(), tmp_path)
        assert exc.value.feature_id == "arred"
    assert list(tmp_path.iterdir()) == []
