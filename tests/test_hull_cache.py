"""Cache das cascas de colisao (robot/solid.py): disco, chave, concorrencia e estado.

O CoACD e trocado por um falso que conta as chamadas; a decomposicao de verdade e
testada em tests/test_solid_body.py.
"""

import threading

import numpy as np
import pytest

pytest.importorskip("build123d", exc_type=ImportError)
pytest.importorskip("coacd", exc_type=ImportError)

import coacd

from bancada.robot import solid
from bancada.robot.solid import SolidError, build_solid_body
from tests import vehicle
from tests.test_solid_body import angle_bracket, robot_with

TETRA = (
    np.array([[0.0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.01]]),
    np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]),
)
WAIT = 60  # s; so para o teste nao ficar preso se algo quebrar


class FakeCoacd:
    def __init__(self):
        self.calls = 0
        self.error = None
        self.started = threading.Event()
        self.release = threading.Event()
        self.release.set()

    def __call__(self, mesh, **params):
        self.calls += 1
        self.started.set()
        assert self.release.wait(WAIT)
        if self.error is not None:
            raise self.error
        return [[TETRA[0].copy(), TETRA[1].copy()]]


@pytest.fixture
def fake(monkeypatch, tmp_path):
    monkeypatch.setenv(solid.ENV_HULL_CACHE_DIR, str(tmp_path / "cascas"))
    monkeypatch.setattr(solid, "_CACHE", {})
    double = FakeCoacd()
    monkeypatch.setattr(coacd, "run_coacd", double)
    return double


def piece(**change):
    data = angle_bracket()
    data.update(change)
    return robot_with(data).pieces[data["name"]]


def forget(monkeypatch):
    """O que um processo novo ve: memoria vazia, disco como estava."""
    monkeypatch.setattr(solid, "_CACHE", {})


def in_threads(count, work):
    results = [None] * count

    def run(i):
        try:
            results[i] = work()
        except Exception as exc:
            results[i] = exc

    threads = [threading.Thread(target=run, args=(i,), daemon=True) for i in range(count)]
    for t in threads:
        t.start()
    return threads, results


def test_new_process_reads_the_hulls_from_disk(fake, monkeypatch):
    library = vehicle.library()
    first = build_solid_body(piece(), library)
    forget(monkeypatch)
    second = build_solid_body(piece(), library)
    assert fake.calls == 1 and second is not first
    for (v1, f1), (v2, f2) in zip(first.hulls, second.hulls, strict=True):
        assert np.array_equal(v1, v2) and np.array_equal(f1, f2)
    assert second.mass == first.mass and second.inertia == first.inertia
    assert second.collision_excess == first.collision_excess


def test_name_and_material_do_not_redo_the_decomposition(fake):
    library = vehicle.library()
    build_solid_body(piece(), library)
    build_solid_body(piece(name="cantoneira_2"), library)
    assert fake.calls == 1


def test_shape_params_and_version_change_the_key(fake, monkeypatch):
    library = vehicle.library()
    build_solid_body(piece(), library)
    other = angle_bracket()["features"]
    other[1]["distance"] = "41 mm"
    build_solid_body(piece(features=other), library)
    assert fake.calls == 2
    forget(monkeypatch)
    monkeypatch.setattr(solid, "COACD_PARAMS", {**solid.COACD_PARAMS, "threshold": 0.04})
    build_solid_body(piece(), library)
    assert fake.calls == 3
    forget(monkeypatch)
    monkeypatch.setattr(solid, "version", lambda name: "outra")
    build_solid_body(piece(), library)
    assert fake.calls == 4


@pytest.mark.parametrize("content", [b"", b"lixo", "truncado"])
def test_damaged_file_is_redone(fake, monkeypatch, content):
    library = vehicle.library()
    build_solid_body(piece(), library)
    (stored,) = solid.hull_cache_dir().iterdir()
    good = stored.read_bytes()
    stored.write_bytes(good[: len(good) // 2] if content == "truncado" else content)
    forget(monkeypatch)
    assert len(build_solid_body(piece(), library).hulls) == 1
    assert fake.calls == 2
    # Refeito e gravado de novo, sem sobrar arquivo temporario.
    assert [p.suffix for p in solid.hull_cache_dir().iterdir()] == [".npz"]
    assert solid._read_hulls(stored) is not None


def test_folder_that_cannot_be_written_only_loses_the_cache(fake, monkeypatch, tmp_path):
    blocker = tmp_path / "arquivo"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setenv(solid.ENV_HULL_CACHE_DIR, str(blocker / "dentro"))
    assert len(build_solid_body(piece(), vehicle.library()).hulls) == 1


def test_simultaneous_requests_build_once_and_report_the_state(fake):
    library = vehicle.library()
    fake.release.clear()
    threads, results = in_threads(4, lambda: build_solid_body(piece(), library))
    assert fake.started.wait(WAIT)
    (state,) = solid.compiling()
    assert state["piece"] == "cantoneira" and state["stage"] == "colisao"
    assert state["seconds"] >= 0
    # O kernel de CAD fica livre durante a decomposicao: a oficina nao espera.
    assert solid.KERNEL_LOCK.acquire(timeout=5)
    solid.KERNEL_LOCK.release()
    fake.release.set()
    for t in threads:
        t.join(WAIT)
    assert fake.calls == 1
    assert isinstance(results[0], solid.SolidBody)
    assert all(r is results[0] for r in results)
    assert solid.compiling() == []


def test_failure_reaches_everyone_and_the_next_request_tries_again(fake, monkeypatch):
    library = vehicle.library()
    fake.release.clear()
    fake.error = RuntimeError("falha de teste")
    threads, results = in_threads(2, lambda: build_solid_body(piece(), library))
    assert fake.started.wait(WAIT)
    fake.release.set()
    for t in threads:
        t.join(WAIT)
    assert all(isinstance(r, Exception) and "falha de teste" in str(r) for r in results)
    assert solid.compiling() == []
    fake.error = None
    assert len(build_solid_body(piece(), library).hulls) == 1


def test_broken_piece_still_names_the_feature(fake):
    features = angle_bracket()["features"]
    features.append(
        {
            "id": "furo",
            "op": "furo",
            "on": {"face_de": "corpo", "direcao": "+Y"},
            "kind": "passante",
            "d": "400 mm",
        }
    )
    with pytest.raises(SolidError, match="furo"):
        build_solid_body(piece(features=features), vehicle.library())
    assert fake.calls == 0 and solid.compiling() == []
