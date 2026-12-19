"""Quadros "real e simulado lado a lado", para a interface mostrar ao vivo.

`side_by_side` e um gerador: recebe as amostras do robo na ordem em que chegam
(de um arquivo, ou de `FrameReader.poll` numa ligacao ao vivo) e a telemetria ja
simulada do mesmo ensaio, e produz um dict simples por amostra, pronto para virar
JSON. Nao abre ligacao nenhuma e nao conhece o servidor: quem liga isto num
WebSocket e o modulo server.

Formato do quadro:

    {
      "t": 0.125,                      # s desde a primeira amostra real
      "real": {"bus_voltage": 12.1, "current": 3.2, "wheel_speed": [..],
               "accel": [x, y, z], "gyro": [x, y, z], "duty": [..]},
      "sim":  {...mesmas chaves...} ou None fora do trecho simulado,
      "erro": {"bus_voltage": sim - real, "current": ..., "wheel_speed": [..]}
    }

So aparecem as chaves que o robo de fato mediu. A velocidade da roda sai da
diferenca de contagens entre duas amostras seguidas (a primeira amostra nao tem
velocidade), igual em twin/compare.py.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np

from bancada.twin.compare import signals
from bancada.twin.telemetry import Sample, Telemetry


def _simulated_at(simulated: dict[str, np.ndarray], time: np.ndarray, t: float) -> dict:
    out: dict = {}
    for name, values in simulated.items():
        value = float(np.interp(t, time, values))
        prefix = name.rpartition("_")[0]
        if prefix in ("wheel_speed", "accel", "gyro"):
            out.setdefault(prefix, []).append(value)
        else:
            out[name] = value
    return out


def side_by_side(
    real: Iterable[Sample],
    simulated: Telemetry,
    counts_per_rad: float | None = None,
    *,
    delay: float = 0.0,
) -> Iterator[dict]:
    """Um quadro por amostra real. `delay` (s) e o atraso do real em relacao ao
    simulado, como o estimado por twin/compare.py: o simulado e lido em t - delay."""
    sim_signals = signals(simulated, counts_per_rad)
    sim_time = simulated.time - simulated.time[0]
    first: Sample | None = None
    previous: Sample | None = None
    for sample in real:
        if first is None:
            first = sample
        t = sample.time - first.time
        measured: dict = {}
        if sample.bus_voltage is not None:
            measured["bus_voltage"] = sample.bus_voltage
        if sample.current is not None:
            measured["current"] = sample.current
        if (
            counts_per_rad
            and sample.encoder is not None
            and previous is not None
            and previous.encoder is not None
            and sample.time > previous.time
        ):
            interval = sample.time - previous.time
            measured["wheel_speed"] = [
                (now - before) / (counts_per_rad * interval)
                for now, before in zip(sample.encoder, previous.encoder, strict=True)
            ]
        elif sample.wheel_speed is not None:
            measured["wheel_speed"] = list(sample.wheel_speed)
        for name in ("accel", "gyro", "duty"):
            value = getattr(sample, name)
            if value is not None:
                measured[name] = list(value)

        at = t - delay
        model = None
        error: dict = {}
        if 0.0 <= at <= sim_time[-1]:
            model = _simulated_at(sim_signals, sim_time, at)
            if simulated.duty is not None:
                index = int(np.searchsorted(sim_time, at + 1e-9, side="right")) - 1
                model["duty"] = [float(v) for v in simulated.duty[max(index, 0)]]
            for name, value in measured.items():
                if name == "duty" or name not in model:
                    continue
                if isinstance(value, list):
                    if len(value) == len(model[name]):
                        error[name] = [s - r for s, r in zip(model[name], value, strict=True)]
                else:
                    error[name] = model[name] - value
        yield {"t": t, "real": measured, "sim": model, "erro": error}
        previous = sample
