"""Leva a ponta do braco de mesa a um alvo, na simulacao completa.

Uso, a partir da raiz do repositorio:

    uv run --no-sync python examples/braco_de_mesa/simular.py

Passos:
1. compila o robo (base fixa no mundo) com as pecas reais de parts/;
2. cinematica inversa (bancada.control.ik.solve_ik) acha os angulos das tres
   juntas que poem a ponta no alvo;
3. um PID por junta (bancada.control.pid.PID) leva as juntas a esses angulos pelo
   laco eletromecanico (bancada.sim.run.run): o PID manda ciclo de trabalho, e
   bateria, driver e motor entram na conta.

O que e conferido (tests/test_example_arm.py): a distancia entre a ponta e o alvo
na media dos ultimos 0,2 s fica abaixo de TOLERANCE. O tempo de chegada NAO e
conferido: a peca do motor nao informa a inercia do rotor, e o transitorio
simulado nao e validado.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from controle_de_juntas import Gains, JointPositionControl, model_with_site  # noqa: E402

from bancada.control.ik import IKResult, solve_ik  # noqa: E402
from bancada.io import load_robot, load_scenario  # noqa: E402
from bancada.parts import load_library  # noqa: E402
from bancada.robot.compile import Compiled, compile_robot  # noqa: E402
from bancada.sim.run import Trace, run  # noqa: E402

# Alvo da ponta no mundo (m): x para a frente, z para cima a partir do tampo.
# Escolha de projeto do exemplo. Fica a 0,26 m do ombro; o alcance maximo, com o
# braco esticado, e 0,40 m (dois elos de 0,20 m).
TARGET = (0.22, 0.12, 0.18)
# Tolerancia publicada: distancia maxima entre a ponta e o alvo em regime (m).
TOLERANCE = 0.002
# Ganhos de partida, ajustados na simulacao (nao no robo real).
GAINS = Gains(kp=15.0, ki=40.0, kd=0.5)
# A referencia das juntas vai da pose de montagem ao alvo neste tempo (s).
MOVE_TIME = 2.0
DURATION = 4.0
# Janela final em que o erro e medido (s).
SETTLED_WINDOW = 0.2
TIP_BODY = "ponta"


@dataclass
class Result:
    compiled: Compiled
    ik: IKResult
    joint_targets: dict[str, float]
    trace: Trace
    tip: np.ndarray  # (passos, 3) posicao da ponta no mundo
    joint_angle: np.ndarray  # (passos, motores)
    # Distancia media entre a ponta e o alvo na janela final (m).
    settled_error: float
    # Numero maximo de contatos em um passo (0 = o braco nao bateu em nada).
    max_contacts: int


def build() -> Compiled:
    root = HERE.parent.parent
    report = load_library(root / "parts")
    if not report.ok:
        raise SystemExit("biblioteca com erro; rode 'bancada parts validate'")
    return compile_robot(
        load_robot(HERE / "robo.yaml"),
        report.parts,
        load_scenario(HERE / "mesa.yaml"),
        base_dir=HERE,
    )


def simulate(target=TARGET, duration: float = DURATION) -> Result:
    compiled = build()
    target = np.asarray(target, dtype=float)
    joints = [slot.joint for slot in compiled.motors]
    ik = solve_ik(model_with_site(compiled, TIP_BODY, TIP_BODY), TIP_BODY, target, joints=joints)
    if not ik.converged:
        raise SystemExit(f"alvo fora do alcance: sobram {ik.error * 1000:.1f} mm")
    model = compiled.model
    qadr = [
        model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in joints
    ]
    targets = {j: float(ik.qpos[a]) for j, a in zip(joints, qadr, strict=True)}
    control = JointPositionControl(compiled, targets, GAINS, move_time=MOVE_TIME)
    tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, TIP_BODY)
    tip, angle, contacts = [], [], [0]

    def observer(state, data):
        control.watch(state, data)
        tip.append(data.xpos[tip_id].copy())
        angle.append(control.angle)
        contacts[0] = max(contacts[0], int(data.ncon))

    trace = run(compiled, control, duration, observer=observer)
    tip_array = np.array(tip)
    window = trace.time >= trace.time[-1] - SETTLED_WINDOW
    error = np.linalg.norm(tip_array - target, axis=1)
    return Result(
        compiled=compiled,
        ik=ik,
        joint_targets=targets,
        trace=trace,
        tip=tip_array,
        joint_angle=np.array(angle),
        settled_error=float(error[window].mean()),
        max_contacts=contacts[0],
    )


def main() -> int:
    result = simulate()
    print(f"alvo da ponta: {TARGET} m")
    print(
        f"cinemática inversa: {result.ik.iterations} iterações, "
        f"resíduo {result.ik.error * 1e6:.2f} µm"
    )
    for joint, value in result.joint_targets.items():
        print(f"  {joint}: {np.degrees(value):7.2f} graus")
    print(
        f"erro da ponta em regime (média dos últimos {SETTLED_WINDOW} s): "
        f"{result.settled_error * 1000:.3f} mm (tolerância {TOLERANCE * 1000:.1f} mm)"
    )
    last = result.trace.motor_current[-1]
    for name, current in zip(result.trace.motor_names, last, strict=True):
        print(f"  corrente para segurar, {name}: {current:+.2f} A")
    for note in result.trace.notes:
        print(f"aviso: {note}")
    return 0 if result.settled_error <= TOLERANCE else 1


if __name__ == "__main__":
    raise SystemExit(main())
