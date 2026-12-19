"""Registro de medicoes no arquivo de cenario."""

from __future__ import annotations

import math
import statistics
from datetime import date
from pathlib import Path

import yaml

from bancada.scenario.schema import Scenario


def friction_from_slip_angles(angles_deg: list[float]) -> tuple[float, float]:
    """Coeficiente de atrito estatico pelo ensaio de plano inclinado.

    Um corpo num plano inclinado comeca a escorregar quando tan(angulo) = mu
    (equilibrio entre m*g*sen e mu*m*g*cos; Halliday, Resnick e Walker,
    "Fundamentos de Fisica", cap. 6). Devolve (media, tolerancia relativa), onde
    a tolerancia e dois desvios padrao amostrais das repeticoes divididos pela
    media (faixa de cerca de 95%, a convencao de tol_rel). Usa o desvio das
    repeticoes, e nao o erro da media, porque o que interessa ao robo e quanto o
    atrito varia de uma tentativa para outra.
    """
    if len(angles_deg) < 2:
        raise ValueError("informe pelo menos duas repeticoes para haver desvio padrao")
    if any(not 0 < a < 90 for a in angles_deg):
        raise ValueError("angulos de escorregamento tem que estar entre 0 e 90 graus")
    values = [math.tan(math.radians(a)) for a in angles_deg]
    mean = statistics.fmean(values)
    return mean, 2 * statistics.stdev(values) / mean


def record_friction(
    path: Path, angles_deg: list[float], note: str | None = None
) -> tuple[float, float]:
    """Grava no cenario o atrito medido, como `medido`, com o metodo na fonte.

    Reescreve o arquivo YAML: comentarios do arquivo original se perdem.
    """
    mean, tol = friction_from_slip_angles(angles_deg)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    listed = ", ".join(f"{a:g}" for a in angles_deg)
    method = (
        f"plano inclinado, tan do angulo de escorregamento, {len(angles_deg)} repeticoes "
        f"({listed} graus), registrado em {date.today().isoformat()}"
    )
    if note:
        method += f"; {note}"
    data["world"]["friction"] = {
        "value": round(mean, 4),
        "unit": "dimensionless",
        "source": {"note": method},
        "confidence": "medido",
        "tol_rel": round(tol, 4),
    }
    Scenario.model_validate(data)  # nao grava arquivo invalido
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return mean, tol
