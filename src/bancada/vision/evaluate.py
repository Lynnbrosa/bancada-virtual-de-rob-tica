"""Avaliacao do detector em cenas sinteticas com verdade conhecida.

Regra: os limiares saem de `tune` na TUNING_SEED; `evaluate` mede em outra semente e
recusa a de ajuste. As duas vem do MESMO gerador de cenas: o resultado diz como o
detector se sai nesta cena sintetica, e nada sobre cano real.

Cada quadro inspeciona uma faixa de parede (z_range) com a volta inteira visivel. O robo
que avanca o comprimento da faixa entre quadros cobre o cano todo, entao "por metro" e
por metro de faixa inspecionada.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial

import numpy as np

from bancada.learn.camera import Intrinsics
from bancada.verdict.crowd import wilson
from bancada.vision.detect import (
    MANCHA,
    RACHADURA,
    Detection,
    DetectorParams,
    crack_candidates,
    detect,
    prepare,
    select,
    stain_candidates,
    wall_distance,
)
from bancada.vision.pipe_scene import PipeScene, random_crack, random_leak, render

TUNING_SEED = 100
TEST_SEED = 200
KINDS = ("longitudinal", "circunferencial", "ramificada")
WIDTH_BINS_MM = ((0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 0.8), (0.8, 3.0))
MATCH_DISTANCE = 4e-3  # m: ponto detectado a menos disto da linha verdadeira conta
MATCH_COVER = 0.3  # fracao da rachadura (a parte dentro da faixa) que precisa ser coberta
LEAK_MATCH_DISTANCE = 30e-3  # m: do contorno detectado ate a origem verdadeira da mancha

# Grade de limiares de tune().
GRID_LOW = (3.5, 5.0, 6.5)
GRID_HIGH = (5.0, 6.0, 7.0, 8.0, 10.0, 13.0)
GRID_LENGTH = (15e-3, 20e-3, 25e-3, 35e-3)
GRID_LINE = (0.0, 0.3, 0.5, 0.7)
GRID_MARGIN = (0.0, 3e-3, 6e-3)
GRID_DEPTH = (0.12, 0.16, 0.2, 0.25, 0.3)
GRID_AREA = (0.5e-3, 1.0e-3, 1.5e-3, 2.0e-3)
GRID_EDGE = (0.0, 0.08, 0.12, 0.16, 0.2, 0.25)


@dataclass(frozen=True)
class Job:
    scene: PipeScene
    width_bin: int | None  # None: quadro sem defeito


def make_jobs(
    radius: float, z_range, seed: int, per_bin: int, clean: int, bins=WIDTH_BINS_MM
) -> list[Job]:
    """`per_bin` quadros com uma rachadura em cada faixa de largura (metade deles tambem
    com mancha de vazamento) e `clean` quadros sem defeito (metade com uma junta)."""
    jobs = []
    order = [(b, k) for b in range(len(bins)) for k in range(per_bin)]
    order += [(None, k) for k in range(clean)]
    for index, (b, k) in enumerate(order):
        rng = np.random.default_rng([seed, index])
        cracks, leaks, joints = (), (), ()
        if b is None:
            joints = (sum(z_range) / 2,) if k % 2 else ()
        else:
            width = rng.uniform(*bins[b]) * 1e-3
            cracks = (random_crack(rng, KINDS[k % 3], width, z_range, radius),)
            leaks = (random_leak(rng, z_range, radius),) if k % 2 else ()
        jobs.append(Job(PipeScene(radius, seed * 1000 + index, cracks, leaks, joints), b))
    return jobs


def _map(work: Callable, jobs: list[Job], processes: int) -> list:
    if processes <= 1:
        return [work(job) for job in jobs]
    with ProcessPoolExecutor(processes) as pool:
        return list(pool.map(work, jobs, chunksize=2))


def _detect_job(intr: Intrinsics, z_range, params: DetectorParams, job: Job) -> list[Detection]:
    frame = render(job.scene, intr, 0.0, z_range=z_range)
    return detect(frame.image, intr, job.scene.radius, 0.0, z_range, params).detections


def _candidates_job(intr: Intrinsics, z_range, params: DetectorParams, job: Job) -> tuple:
    frame = render(job.scene, intr, 0.0, z_range=z_range)
    prep = prepare(frame.image, intr, job.scene.radius, 0.0, z_range, params)
    return (
        {key: crack_candidates(prep, *key) for key in itertools.product(GRID_LOW, GRID_LINE)},
        {depth: stain_candidates(prep, depth) for depth in GRID_DEPTH},
    )


def _near(a: np.ndarray, b: np.ndarray, period: float) -> np.ndarray:
    """Para cada ponto de a: ha ponto de b a menos de MATCH_DISTANCE?"""
    return wall_distance(a, b, period) < MATCH_DISTANCE


def _truth_line(crack, z_range) -> np.ndarray:
    """Pontos a cada ~1 mm da linha verdadeira, so a parte dentro da faixa inspecionada."""
    pts = np.array(
        [
            a + (b - a) * t
            for line in crack.branches
            for a, b in itertools.pairwise(line)
            for t in np.linspace(0, 1, 6)
        ]
    )
    return pts[(pts[:, 0] >= z_range[0]) & (pts[:, 0] <= z_range[1])]


def _touches(points: np.ndarray, leak, period: float) -> bool:
    away = points[:, 1] - leak.arc
    away -= period * np.round(away / period)
    return bool(np.hypot(points[:, 0] - leak.s, away).min() < LEAK_MATCH_DISTANCE)


@dataclass(frozen=True)
class Verdict:
    """O que aconteceu num quadro."""

    crack_found: bool | None  # None: quadro sem rachadura
    cracks_right: int
    cracks_false: int
    leak_found: bool | None
    stains_false: int
    widths_mm: tuple[float, float] | None  # (verdadeira, medida)


def judge(job: Job, z_range, detections: list[Detection]) -> Verdict:
    period = 2 * np.pi * job.scene.radius
    lines = [d for d in detections if d.kind == RACHADURA]
    stains = [d for d in detections if d.kind == MANCHA]
    found, good, widths = None, [], None
    for crack in job.scene.cracks:
        truth = _truth_line(crack, z_range)
        good = [d for d in lines if _near(d.points, truth, period).mean() > 0.5]
        found = False
        if good:
            traced = np.concatenate([d.points for d in good])
            found = bool(_near(truth, traced, period).mean() >= MATCH_COVER)
        if found:
            biggest = max(good, key=lambda d: d.length)
            widths = (crack.width * 1e3, biggest.width * 1e3)
    leak_found, hits = None, 0
    for leak in job.scene.leaks:
        hits = sum(_touches(d.points, leak, period) for d in stains)
        leak_found = hits > 0
    return Verdict(found, len(good), len(lines) - len(good), leak_found, len(stains) - hits, widths)


def _rate(hits: int, n: int) -> dict:
    return {
        "achadas": hits,
        "total": n,
        "recall": hits / n if n else None,
        "wilson_95": [round(x, 3) for x in wilson(hits, n)],
    }


def summarize(jobs: list[Job], verdicts: list[Verdict], z_range, bins=WIDTH_BINS_MM) -> dict:
    pairs = list(zip(jobs, verdicts, strict=True))
    clean = [v for j, v in pairs if j.width_bin is None]
    metres = len(clean) * (z_range[1] - z_range[0])
    alarms = sum(v.cracks_false + v.stains_false for v in clean)
    right = sum(v.cracks_right for v in verdicts)
    false = sum(v.cracks_false for v in verdicts)
    leaks = [v.leak_found for v in verdicts if v.leak_found is not None]

    def width_error(group) -> dict:
        w = np.array([v.widths_mm for v in group if v.widths_mm]).reshape(-1, 2)
        if not len(w):
            return {"n": 0}
        err = w[:, 1] - w[:, 0]
        return {
            "n": len(w),
            "vies": round(float(err.mean()), 3),
            "erro_abs_mediano": round(float(np.median(np.abs(err))), 3),
            "erro_abs_p90": round(float(np.percentile(np.abs(err), 90)), 3),
        }

    by_bin = [[v for j, v in pairs if j.width_bin == i] for i in range(len(bins))]
    return {
        "quadros": {"com_rachadura": len(jobs) - len(clean), "limpos": len(clean)},
        "recall_por_largura": [
            {
                "largura_mm": list(bins[i]),
                **_rate(sum(bool(v.crack_found) for v in group), len(group)),
                "erro_largura_mm": width_error(group),
            }
            for i, group in enumerate(by_bin)
        ],
        "precisao_rachadura": {
            "certas": right,
            "falsas": false,
            "valor": right / (right + false) if right + false else None,
            "wilson_95": [round(x, 3) for x in wilson(right, right + false)],
        },
        "mancha": {
            **_rate(sum(leaks), len(leaks)),
            "falsas_em_todos_os_quadros": sum(v.stains_false for v in verdicts),
        },
        "cano_limpo": {
            "alarmes_rachadura": sum(v.cracks_false for v in clean),
            "alarmes_mancha": sum(v.stains_false for v in clean),
            "metros": round(metres, 3),
            "alarmes_por_metro": alarms / metres if metres else None,
            # Regra de tres (Poisson): zero eventos em L metros, taxa < 3/L com 95%.
            "teto_95_se_zero": 3 / metres if metres and not alarms else None,
        },
        "erro_largura_mm": width_error(verdicts),
    }


def tune(
    intr: Intrinsics, radius: float, z_range, per_bin: int = 9, clean: int = 24, processes: int = 1
) -> tuple[DetectorParams, dict]:
    """Escolhe os limiares na TUNING_SEED, primeiro os da mancha, depois os da rachadura.

    Criterio: defeitos achados menos alarmes falsos (um alarme falso pesa como um defeito
    perdido). Entre combinacoes empatadas, a mais proxima do meio das empatadas, em passos
    da grade: longe da beira onde o resultado muda.
    """
    base = DetectorParams()
    jobs = make_jobs(radius, z_range, TUNING_SEED, per_bin, clean)
    data = _map(partial(_candidates_job, intr, z_range, base), jobs, processes)

    def judged(params: DetectorParams, kind: str) -> list[Verdict]:
        out = []
        for job, (cracks, stains) in zip(jobs, data, strict=True):
            lines = cracks[params.low, params.line_contrast] if kind == RACHADURA else []
            picked = select(lines, stains[params.stain_depth], radius, params)
            out.append(judge(job, z_range, picked))
        return out

    def search(start: DetectorParams, names, grids, kind: str):
        gains = {}
        for index in itertools.product(*(range(len(g)) for g in grids)):
            values = {n: g[i] for n, g, i in zip(names, grids, index, strict=True)}
            verdicts = judged(replace(start, **values), kind)
            if kind == MANCHA:
                gain = sum(bool(v.leak_found) - v.stains_false for v in verdicts)
            else:
                gain = sum(bool(v.crack_found) - v.cracks_false for v in verdicts)
            gains[index] = gain
        best = max(gains.values())
        tied = np.array([i for i, g in gains.items() if g == best])
        middle = tied[np.argmin(((tied - tied.mean(axis=0)) ** 2).sum(axis=1))]
        values = {n: g[i] for n, g, i in zip(names, grids, middle, strict=True)}
        return replace(start, **values), {"ganho": best, "empatadas": len(tied), **values}

    params, stain_log = search(
        base,
        ("stain_depth", "stain_area", "stain_edge"),
        (GRID_DEPTH, GRID_AREA, GRID_EDGE),
        MANCHA,
    )
    params, crack_log = search(
        params,
        ("low", "high", "min_length", "line_contrast", "edge_margin"),
        (GRID_LOW, GRID_HIGH, GRID_LENGTH, GRID_LINE, GRID_MARGIN),
        RACHADURA,
    )
    summary = summarize(jobs, judged(params, RACHADURA), z_range)
    return params, {"mancha": stain_log, "rachadura": crack_log, "no_ajuste": summary}


def evaluate(
    intr: Intrinsics,
    radius: float,
    z_range,
    seed: int = TEST_SEED,
    per_bin: int = 30,
    clean: int = 50,
    params: DetectorParams | None = None,
    processes: int = 1,
    bins=WIDTH_BINS_MM,
) -> dict:
    if seed == TUNING_SEED:
        raise ValueError("a semente de ajuste dos limiares não pode medir o detector")
    params = params or DetectorParams()
    jobs = make_jobs(radius, z_range, seed, per_bin, clean, bins)
    found = _map(partial(_detect_job, intr, z_range, params), jobs, processes)
    verdicts = [judge(job, z_range, dets) for job, dets in zip(jobs, found, strict=True)]
    return {
        "aviso": "imagens sintéticas do mesmo gerador usado no ajuste; não vale para cano real",
        "semente_ajuste": TUNING_SEED,
        "semente_teste": seed,
        **summarize(jobs, verdicts, z_range, bins),
    }
