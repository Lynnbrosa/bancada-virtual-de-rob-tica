"""O exemplo do braco de mesa: base fixa, 3 juntas acionadas, pecas reais."""

import mujoco
import numpy as np
import pytest

from bancada.io import load_mission, load_robot, load_scenario
from bancada.parts import load_library
from bancada.parts.geometry import envelope_center
from bancada.power import derive_motor_constants
from bancada.verdict import Status, assess
from tests.examples import EXAMPLES, ROOT, load_script

EXAMPLE = EXAMPLES / "braco_de_mesa"
MOTOR = "pololu.37d-12v-50-1-encoder"
JOINTS = ["giro", "junta_ombro", "junta_cotovelo"]


@pytest.fixture(scope="module")
def script():
    return load_script("braco_de_mesa")


@pytest.fixture(scope="module")
def result(script):
    return script.simulate()


def test_arm_compiles_with_a_fixed_base_and_three_driven_joints(script):
    compiled = script.build()
    model = compiled.model
    assert compiled.fixed_base
    assert "freejoint" not in compiled.xml
    # So as tres juntas acionadas: a base nao tem graus de liberdade.
    assert (model.nq, model.nv) == (3, 3)
    assert [slot.joint for slot in compiled.motors] == JOINTS
    assert {slot.part.id for slot in compiled.motors} == {MOTOR}
    assert len({slot.driver_mount for slot in compiled.motors}) == 2
    # Nada se toca na pose de montagem (a base nao briga com a coluna).
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.ncon == 0


def test_tip_reaches_the_target_within_the_published_tolerance(script, result):
    # Residuo da cinematica inversa (geometria) separado do erro de regime do PID.
    assert result.ik.converged
    assert result.ik.error < 1e-6
    # Tolerancia publicada: 2 mm. Medido: 0,14 mm aos 4 s, ainda caindo (o pico
    # depois do fim do movimento e 1,5 mm aos 2,5 s; abaixo de 0,001 mm aos 10 s).
    assert script.TOLERANCE == 0.002
    assert result.settled_error < script.TOLERANCE
    assert result.settled_error < 0.0005
    # Parado no fim: a ponta nao anda mais de 0,05 mm nos ultimos 0,2 s.
    last = result.tip[-200:]
    assert np.linalg.norm(last - last.mean(axis=0), axis=1).max() < 5e-5
    # O braco nao bateu em nada (nem em si mesmo, nem no tampo) no caminho.
    assert result.max_contacts == 0
    flags = result.trace.flags
    assert not flags["driver_undervoltage"]
    assert not flags["driver_current_limited"]
    assert not flags["battery_over_max_discharge"]
    # Base fixa: nao existe velocidade de raiz.
    assert not result.trace.uphill_velocity.any()
    assert np.ptp(result.trace.position, axis=0).max() == 0.0


def test_holding_torque_matches_gravity_within_the_motor_friction(result):
    """Em regime, parado: o torque eletromagnetico Kt * I de cada motor equilibra o
    torque da gravidade na junta. O atrito seco do motorredutor (Kt * I0, que o
    compilador poe na junta) pode segurar parte da carga, entao a diferenca fica
    dentro desse atrito."""
    compiled = result.compiled
    model = compiled.model
    data = mujoco.MjData(model)
    data.qpos[:] = result.joint_angle[-1]
    mujoco.mj_forward(model, data)
    gravity = np.array([data.qfrc_bias[slot.dof] for slot in compiled.motors])
    friction = derive_motor_constants(compiled.motors[0].part).friction_torque
    held = result.trace.motor_torque[-200:].mean(axis=0)
    assert np.abs(held - gravity).max() < friction
    # O ombro carrega de verdade (nao e um teste de zero contra zero).
    assert abs(gravity[1]) > 5 * friction


def test_shoulder_torque_at_full_reach_matches_the_lever_arm_formula(script):
    """Braco esticado na horizontal: torque no ombro = g * soma(m_i * x_i), com x_i a
    distancia horizontal de cada massa ao eixo do ombro (estatica, soma de
    momentos). Massas e cotas lidas do robo.yaml do exemplo."""
    compiled = script.build()
    model = compiled.model
    robot = compiled.robot
    mass = {b.name: b.mass for b in robot.bodies}
    motor = compiled.motors[0].part
    g = compiled.scenario.gravity
    upper, fore = 0.200, 0.200  # comprimento do braco e do antebraco (m)
    # Motor do cotovelo: origem 7 mm abaixo da junta (o eixo de saida e excentrico) e
    # Y da peca para baixo; o centro do corpo desce ou sobe com ele.
    mount = next(m for m in robot.mounts if m.name == "motor_cotovelo")
    shoulder_z = next(b for b in robot.bodies if b.name == "ombro").pose.xyz[2]
    lever = mount.pose.xyz[2] - envelope_center(motor.envelope)[1] - shoulder_z
    moment = g * (
        mass["braco"] * upper / 2
        + mass["cotovelo"] * upper
        + motor.mass.si * lever
        + mass["antebraco"] * (upper + fore / 2)
        + (mass["ponta"] + mass["carga"]) * (upper + fore)
    )
    data = mujoco.MjData(model)
    # Ombro a +90 graus deita o braco para a frente; cotovelo a -90 alinha o antebraco.
    data.qpos[:] = [0.0, np.pi / 2, -np.pi / 2]
    mujoco.mj_forward(model, data)
    assert data.body("ponta").xpos[0] == pytest.approx(upper + fore, abs=1e-9)
    shoulder = compiled.motors[1].dof
    assert abs(data.qfrc_bias[shoulder]) == pytest.approx(moment, rel=1e-9)
    assert moment == pytest.approx(1.0551, rel=1e-3)
    # O que o README diz: no alcance maximo o ombro passa do torque de carga
    # continua da peca (0,98 N.m) e fica abaixo do torque de motor travado.
    assert motor.max_continuous_torque.si < moment < motor.stall_torque.si
    # O motor substituto no cotovelo responde por mais de um terco desse torque.
    assert g * motor.mass.si * lever / moment > 1 / 3


def test_verdicts_that_assume_a_vehicle_are_not_evaluated_for_the_arm():
    report = load_library(ROOT / "parts")
    assert report.ok, report.errors
    assessment = assess(
        load_robot(EXAMPLE / "robo.yaml"),
        report.parts,
        load_scenario(EXAMPLE / "mesa.yaml"),
        load_mission(EXAMPLE / "missao.yaml"),
        samples=10,
        base_dir=EXAMPLE,
    )
    by_id = {v.test_id: v for v in assessment.verdicts}
    judged = {k for k, v in by_id.items() if v.status is not Status.NAO_AVALIADO}
    assert judged == {"peso"}
    # Ha peca sem preco na biblioteca: o total conhecido e so um piso, e nao da veredito.
    assert "sem preço" in by_id["custo"].explanation
    assert by_id["peso"].status is Status.PASSA
    # 650 g de estrutura (com a carga de 100 g) mais 3 motores, 2 drivers e a bateria.
    assert by_id["peso"].demand == pytest.approx(0.650 + 3 * 0.205 + 2 * 0.018 + 0.166)
    reason = by_id["locomocao.velocidade"].explanation
    assert "presa ao mundo" in reason and "veículo com rodas" in reason
    assert "simulação completa" in by_id["manipulacao"].explanation
