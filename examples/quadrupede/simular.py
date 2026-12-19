"""Mantem o quadrupede em pe por alguns segundos, na simulacao completa.

Uso, a partir da raiz do repositorio:

    uv run --no-sync python examples/quadrupede/simular.py

O robo nasce na pose de montagem (em pe, agachado, 1 mm acima do chao) e um PID
por junta (bancada.control.pid.PID) segura as oito juntas em zero pelo laco
eletromecanico (bancada.sim.run.run): bateria, drivers e motores entram na conta.

Andar nao foi feito: nao ha marcha neste exemplo.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from controle_de_juntas import Gains, JointPositionControl  # noqa: E402

from bancada.io import load_robot, load_scenario  # noqa: E402
from bancada.parts import load_library  # noqa: E402
from bancada.robot.compile import Compiled, compile_robot  # noqa: E402
from bancada.sim.run import Trace, run  # noqa: E402

# Ganhos de partida, ajustados na simulacao (nao no robo real).
GAINS = Gains(kp=15.0, ki=40.0, kd=0.5)
DURATION = 2.0


@dataclass
class Result:
    compiled: Compiled
    trace: Trace
    joint_angle: np.ndarray  # (passos, motores), rad; o alvo e zero
    # Pares de geoms que se tocaram em algum passo.
    touching: set[tuple[str, str]]


def build() -> Compiled:
    root = HERE.parent.parent
    report = load_library(root / "parts")
    if not report.ok:
        raise SystemExit("biblioteca com erro; rode 'bancada parts validate'")
    return compile_robot(
        load_robot(HERE / "robo.yaml"),
        report.parts,
        load_scenario(HERE / "piso.yaml"),
        base_dir=HERE,
    )


def simulate(duration: float = DURATION) -> Result:
    compiled = build()
    model = compiled.model
    control = JointPositionControl(compiled, {s.joint: 0.0 for s in compiled.motors}, GAINS)
    angle: list[np.ndarray] = []
    touching: set[tuple[str, str]] = set()

    def observer(state, data):
        control.watch(state, data)
        angle.append(control.angle)
        for i in range(data.ncon):
            contact = data.contact[i]
            names = (model.geom(contact.geom1).name, model.geom(contact.geom2).name)
            touching.add(tuple(sorted(names)))

    trace = run(compiled, control, duration, observer=observer)
    return Result(compiled=compiled, trace=trace, joint_angle=np.array(angle), touching=touching)


def main() -> int:
    result = simulate()
    trace, model = result.trace, result.compiled.model
    root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, result.compiled.root_body)
    print(f"massa: {model.body_subtreemass[root]:.3f} kg")
    print(
        f"altura do tronco: {trace.position[0, 2] * 1000:.1f} mm no início, "
        f"{trace.position[-1, 2] * 1000:.1f} mm depois de {DURATION} s"
    )
    print(f"alinhamento com a vertical (1 = em pé): {trace.up_alignment.min():.4f} no mínimo")
    print(
        f"maior erro de junta no fim: {np.degrees(np.abs(result.joint_angle[-1]).max()):.3f} graus"
    )
    print(f"corrente da bateria no fim: {trace.battery_current[-1]:.2f} A")
    print("contatos: " + ", ".join(f"{a} com {b}" for a, b in sorted(result.touching)))
    for note in trace.notes:
        print(f"aviso: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
