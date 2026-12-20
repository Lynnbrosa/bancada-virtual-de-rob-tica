"""Compara telemetria real e telemetria simulada: alinha no tempo e mede o erro.

Os dois lados passam pela mesma extracao de sinais (`signals`), entao qualquer
convencao (por exemplo a velocidade da roda calculada pela diferenca de contagens)
vale igual para o real e para o simulado e nao entra no erro.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from bancada.twin.telemetry import Telemetry

# Unidade de cada sinal, para quem mostra o erro.
UNITS = {
    "bus_voltage": "V",
    "current": "A",
    "wheel_speed": "rad/s",
    "accel": "m/s^2",
    "gyro": "rad/s",
}
_AXES = ("x", "y", "z")


def unit_of(signal: str) -> str:
    for prefix, unit in UNITS.items():
        if signal.startswith(prefix):
            return unit
    return ""


def signals(telemetry: Telemetry, counts_per_rad: float | None = None) -> dict[str, np.ndarray]:
    """Sinais comparaveis, um vetor por nome, nos instantes de telemetry.time.

    bus_voltage, current, accel_x/y/z, gyro_x/y/z: as colunas como estao.
    wheel_speed_<i>: velocidade media da roda i em cada intervalo de amostragem,
        w = (c[j] - c[j-1]) / (contagens_por_radiano * (t[j] - t[j-1])),
    com a primeira amostra repetindo a segunda. Sem contagens de encoder (ou sem
    contagens_por_radiano), usa a velocidade que o firmware informou, se houver.
    """
    out: dict[str, np.ndarray] = {}
    if telemetry.bus_voltage is not None:
        out["bus_voltage"] = telemetry.bus_voltage
    if telemetry.current is not None:
        out["current"] = telemetry.current
    if telemetry.encoder is not None and counts_per_rad:
        interval = np.diff(telemetry.time)[:, None]
        speed = np.diff(telemetry.encoder, axis=0) / (counts_per_rad * interval)
        speed = np.vstack([speed[:1], speed])
        for i in range(speed.shape[1]):
            out[f"wheel_speed_{i}"] = speed[:, i]
    elif telemetry.wheel_speed is not None:
        for i in range(telemetry.wheel_speed.shape[1]):
            out[f"wheel_speed_{i}"] = telemetry.wheel_speed[:, i]
    for name, column in (("accel", telemetry.accel), ("gyro", telemetry.gyro)):
        if column is not None:
            for i, axis in enumerate(_AXES):
                out[f"{name}_{axis}"] = column[:, i]
    return out


def resample(time: np.ndarray, values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Interpolacao linear de (time, values) nos instantes de `grid`."""
    return np.interp(grid, time, values)


@dataclass(frozen=True)
class Delay:
    seconds: float  # positivo: o sinal medido esta atrasado em relacao a referencia
    correlation: float  # correlacao normalizada no pico, de -1 a 1


def estimate_delay(
    reference: np.ndarray, measured: np.ndarray, period: float, max_delay: float
) -> Delay:
    """Atraso de `measured` em relacao a `reference` (mesma grade uniforme de
    periodo `period`), pelo pico da correlacao cruzada normalizada.

    Para um deslocamento de k amostras, a correlacao de Pearson entre os trechos
    que se sobrepoem:
        c[k] = soma_n (x[n] - mx) * (y[n + k] - my) / (M * sx * sy)
    com x a referencia, y o medido, M o numero de pares, e m e s a media e o
    desvio padrao de cada trecho. Se y(t) = x(t - atraso), c vale 1 em
    k = atraso / periodo (Oppenheim e Schafer, "Discrete-Time Signal Processing",
    sec. 2.10: a correlacao cruzada de um sinal com a copia atrasada dele e a
    autocorrelacao deslocada, cujo maximo fica na origem). Normalizar pelo trecho
    sobreposto, e nao pelo sinal inteiro, evita que o pico seja puxado para zero
    num registro curto.

    Resolucao abaixo de uma amostra: parabola pelos tres pontos em volta do pico,
        d = (c[k-1] - c[k+1]) / (2 * (c[k-1] - 2 c[k] + c[k+1])),
    o vertice da parabola que passa pelos tres pontos.

    So procura atrasos de -max_delay a +max_delay (e nunca mais que metade do
    registro). Sinal constante nao tem pico: devolve atraso 0 e correlacao 0.
    """
    x = np.asarray(reference, dtype=float)
    y = np.asarray(measured, dtype=float)
    if len(x) != len(y):
        raise ValueError("os dois sinais precisam estar na mesma grade")
    n = len(x)
    span = min(round(max_delay / period), n // 2)
    lags = np.arange(-span, span + 1)
    c = np.zeros(len(lags))
    for i, k in enumerate(lags):
        a = x[max(0, -k) : n - max(0, k)]
        b = y[max(0, k) : n - max(0, -k)]
        a = a - a.mean()
        b = b - b.mean()
        scale = math.sqrt(float(a @ a) * float(b @ b))
        c[i] = float(a @ b) / scale if scale > 0 else 0.0
    if not np.any(c):
        return Delay(0.0, 0.0)
    peak = int(np.argmax(c))
    shift = 0.0
    if 0 < peak < len(c) - 1:
        curvature = c[peak - 1] - 2 * c[peak] + c[peak + 1]
        if curvature < 0:
            shift = float((c[peak - 1] - c[peak + 1]) / (2 * curvature))
    return Delay(float((lags[peak] + shift) * period), float(c[peak]))


@dataclass(frozen=True)
class SignalError:
    rms: float  # raiz da media do quadrado de (simulado - real)
    max_abs: float  # maior diferenca em modulo
    # rms dividido pela raiz da media do quadrado do sinal real; None se o real e nulo.
    relative: float | None
    samples: int


def signal_error(real: np.ndarray, simulated: np.ndarray) -> SignalError:
    difference = np.asarray(simulated, dtype=float) - np.asarray(real, dtype=float)
    rms = float(np.sqrt(np.mean(difference**2)))
    level = float(np.sqrt(np.mean(np.asarray(real, dtype=float) ** 2)))
    return SignalError(
        rms=rms,
        max_abs=float(np.max(np.abs(difference))),
        relative=rms / level if level > 0 else None,
        samples=len(difference),
    )


@dataclass
class Comparison:
    time: np.ndarray  # grade comum, no relogio da simulacao
    real: dict[str, np.ndarray]
    simulated: dict[str, np.ndarray]
    delay: Delay
    delay_signal: str | None  # sinal usado para estimar o atraso
    errors: dict[str, SignalError]


def compare(
    real: Telemetry,
    simulated: Telemetry,
    counts_per_rad: float | None = None,
    *,
    max_delay: float | None = None,
    delay_signal: str | None = None,
    period: float | None = None,
) -> Comparison:
    """Alinha a telemetria real com a simulada e mede o erro por sinal.

    1. Extrai os sinais dos dois lados e fica com os que existem em ambos.
    2. Reamostra os dois numa grade uniforme (periodo = o maior dos dois periodos
       de amostragem, para nao inventar resolucao) sobre o trecho comum.
    3. Se `max_delay` for dado, estima o atraso do real em relacao ao simulado
       por correlacao cruzada (`estimate_delay`) no sinal `delay_signal` (padrao:
       o de maior variacao relativa entre os comuns), desloca o real e reamostra.
    4. Erro por sinal: RMS, maximo e relativo.
    """
    a = signals(real, counts_per_rad)
    b = signals(simulated, counts_per_rad)
    names = [name for name in a if name in b]
    if not names:
        raise ValueError("a telemetria real e a simulada não têm nenhum sinal em comum")
    period = period or max(real.period, simulated.period)

    def on_grid(shift: float):
        start = max(real.time[0] - shift, simulated.time[0])
        end = min(real.time[-1] - shift, simulated.time[-1])
        if end - start < 2 * period:
            raise ValueError("a telemetria real e a simulada não se sobrepõem no tempo")
        grid = start + period * np.arange(math.floor((end - start) / period + 1e-9) + 1)
        return (
            grid,
            {n: resample(real.time - shift, a[n], grid) for n in names},
            {n: resample(simulated.time, b[n], grid) for n in names},
        )

    grid, real_on, sim_on = on_grid(0.0)
    delay, chosen = Delay(0.0, 0.0), None
    if max_delay:
        chosen = delay_signal or max(
            names, key=lambda n: float(np.std(sim_on[n]) / (np.sqrt(np.mean(sim_on[n] ** 2)) or 1))
        )
        if chosen not in names:
            raise ValueError(f"sinal '{chosen}' não existe nos dois lados")
        delay = estimate_delay(sim_on[chosen], real_on[chosen], period, max_delay)
        grid, real_on, sim_on = on_grid(delay.seconds)
    return Comparison(
        time=grid,
        real=real_on,
        simulated=sim_on,
        delay=delay,
        delay_signal=chosen,
        errors={n: signal_error(real_on[n], sim_on[n]) for n in names},
    )
