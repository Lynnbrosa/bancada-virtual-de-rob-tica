"""O exemplo do quadrupede: 4 pernas de 2 juntas, 8 motores, em pe no plano."""

import math

import mujoco
import numpy as np
import pytest

from bancada.io import load_mission, load_robot, load_scenario
from bancada.parts import load_library
from bancada.parts.schema import MotorDriver
from bancada.power import derive_motor_constants
from bancada.sim.run import run
from bancada.verdict import Status, assess
from tests.examples import EXAMPLES, ROOT, load_script

EXAMPLE = EXAMPLES / "quadrupede"
LEGS = ["de", "dd", "te", "td"]
FEET = {("ground", f"pe_{leg}") for leg in LEGS}
# Altura do quadril e do centro do tronco na pose de montagem (m): pe de 15 mm
# mais dois elos de 100 mm a 30 graus da vertical.
HIP_HEIGHT = 0.015 + 2 * 0.100 * math.cos(math.radians(30))


@pytest.fixture(scope="module")
def script():
    return load_script("quadrupede")


@pytest.fixture(scope="module")
def result(script):
    return script.simulate()


def test_quadruped_compiles_with_eight_motors_on_four_drivers(script):
    compiled = script.build()
    model = compiled.model
    assert not compiled.fixed_base
    # Raiz livre (7 coordenadas) mais 8 juntas acionadas.
    assert (model.nq, model.nv) == (15, 14)
    assert len(compiled.motors) == 8
    assert {s.joint for s in compiled.motors} == {
        f"junta_{joint}_{leg}" for joint in ("quadril", "joelho") for leg in LEGS
    }
    drivers = {s.driver_mount for s in compiled.motors}
    assert len(drivers) == 4
    assert len({(s.driver_mount, s.driver_channel) for s in compiled.motors}) == 8
    assert all(isinstance(s.driver_part, MotorDriver) for s in compiled.motors)
    # Pose de montagem: o pe fica embaixo do quadril, encostado no chao (1 mm de
    # folga inicial do compilador), e nada se toca.
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.ncon == 0
    for leg in LEGS:
        foot, hip = data.body(f"pe_{leg}").xpos, data.body(f"quadril_{leg}").xpos
        assert foot[:2] == pytest.approx(hip[:2], abs=1e-6)
        assert foot[2] == pytest.approx(0.015 + 0.001, abs=1e-6)
        assert hip[2] == pytest.approx(HIP_HEIGHT + 0.001, abs=1e-6)


def test_stands_for_two_seconds_with_the_joints_held_by_pid(script, result):
    trace = result.trace
    assert script.DURATION == 2.0
    assert trace.time[-1] == pytest.approx(2.0, abs=2e-3)
    # Tolerancias publicadas: tronco a menos de 2 mm da altura de montagem (medido:
    # 0,9 mm abaixo, por afundamento do contato e erro de junta), inclinacao menor
    # que 0,5 grau, juntas a menos de 0,5 grau do alvo (medido: 0,09 grau).
    assert abs(trace.position[-1, 2] - HIP_HEIGHT) < 0.002
    assert trace.up_alignment.min() > math.cos(math.radians(0.5))
    assert np.abs(result.joint_angle[-200:]).max() < math.radians(0.5)
    # Parado: o tronco nao sai do lugar no plano nem oscila no fim.
    assert np.abs(trace.position[-1, :2] - trace.position[0, :2]).max() < 1e-4
    assert np.ptp(trace.position[-200:, 2]) < 1e-5
    # So os quatro pes tocam o chao; nenhum elo bate em outro.
    assert result.touching == FEET
    assert not trace.flags["driver_undervoltage"]
    assert not trace.flags["driver_current_limited"]
    assert not trace.flags["battery_over_max_discharge"]


def test_without_control_the_quadruped_collapses(script):
    """Contraprova: com ciclo de trabalho zero as pernas dobram. E o PID que mantem
    o robo em pe no teste acima, nao o atrito das juntas."""
    compiled = script.build()
    trace = run(compiled, lambda t, omega: np.zeros(8), 2.0)
    assert trace.position[-1, 2] < HIP_HEIGHT - 0.100


def test_joint_torques_match_statics_within_the_motor_friction(result):
    """Perna dianteira esquerda, parada. O chao faz no pe uma forca vertical N e uma
    horizontal H; H nao e determinada pela estatica (o atrito dos pes segura forcas
    internas), mas some na combinacao abaixo.

    Momentos em torno de y, com o pe embaixo do quadril, o joelho 50 mm a frente e
    86,6 mm abaixo do quadril (metade da altura do quadril ao pe):

        t_joelho = -0,050 * N + 0,0866 * H + Wj
        t_quadril =             0,1732 * H - Wq
        t_joelho - t_quadril / 2 = -0,050 * N + Wj + Wq / 2

    Wj e Wq sao os momentos do peso do que fica abaixo do joelho e abaixo do
    quadril. Por simetria, N = M * g / 4. O atrito seco de cada motorredutor
    (Kt * I0) pode segurar parte da carga: a folga e 1,5 vez esse atrito (um do
    joelho mais meio do quadril), 0,070 N.m. Medido em 20 s: diferenca abaixo de
    0,005 N.m, com os torques de joelho e quadril variando devagar (o integrador
    do PID redistribui a carga entre as duas juntas).
    """
    compiled = result.compiled
    model = compiled.model
    g = compiled.scenario.gravity
    mass = {b.name: b.mass for b in compiled.robot.bodies}
    motor = compiled.motors[0].part
    root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, compiled.root_body)
    normal = float(model.body_subtreemass[root]) * g / 4
    forward = 0.100 * math.sin(math.radians(30))  # joelho a frente do quadril (m)
    below_knee = g * (mass["canela_de"] * forward / 2 + mass["pe_de"] * forward)
    below_hip = g * (
        mass["coxa_de"] * forward / 2
        + (mass["joelho_de"] + motor.mass.si) * forward
        + mass["canela_de"] * forward / 2
    )
    expected = -forward * normal + below_knee + below_hip / 2
    names = result.trace.motor_names
    torque = result.trace.motor_torque[-200:].mean(axis=0)
    hip = torque[names.index("motor_quadril_de")]
    knee = torque[names.index("motor_joelho_de")]
    friction = derive_motor_constants(motor).friction_torque
    assert expected == pytest.approx(-0.2505, abs=5e-4)
    assert abs(knee - hip / 2 - expected) < 1.5 * friction
    # Simetria: as quatro pernas fazem o mesmo esforco (traseiras espelhadas).
    for leg, sign in (("dd", 1), ("te", -1), ("td", -1)):
        assert torque[names.index(f"motor_joelho_{leg}")] == pytest.approx(sign * knee, rel=1e-3)
        assert torque[names.index(f"motor_quadril_{leg}")] == pytest.approx(sign * hip, rel=1e-3)


def test_verdicts_that_assume_a_vehicle_are_not_evaluated_for_the_quadruped():
    report = load_library(ROOT / "parts")
    assert report.ok, report.errors
    assessment = assess(
        load_robot(EXAMPLE / "robo.yaml"),
        report.parts,
        load_scenario(EXAMPLE / "piso.yaml"),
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
    # 750 g de estrutura mais 8 motores, 4 drivers e a bateria.
    assert by_id["peso"].demand == pytest.approx(0.750 + 8 * 0.205 + 4 * 0.018 + 0.166)
    reason = by_id["locomocao.velocidade"].explanation
    assert "não anda sobre rodas" in reason and "veículo com rodas" in reason
