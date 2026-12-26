"""Helice em aguas abertas (physics/propeller.py): formula, sinais, submersao, tracao
estatica e a guarda numerica do torque. Coeficientes ficticios, so para a conta."""

import math

import mujoco
import numpy as np
import pytest

from bancada.physics.fluid import FluidModel
from bancada.physics.propeller import PropellerSpec, bind, coefficient, open_water
from bancada.scenario.schema import Scenario

RHO = 1000.0
D = 0.1


def spec(hand=1, jt=None, jq=None, body="helice"):
    return PropellerSpec(body, D, kt0=0.4, kq0=0.05, hand=hand, jt=jt, jq=jq)


def scenario(level="1 m"):
    given = {"source": {"note": "teste"}, "confidence": "estimado"}
    return Scenario.model_validate(
        {
            "name": "agua",
            "world": {
                "type": "water",
                "level": level,
                "density": {"value": RHO, "unit": "kg/m^3", **given},
                "friction": {"value": 0.5, "unit": "dimensionless", **given},
            },
        }
    )


def bench(z=0.5, armature=1e-3):
    """Suporte preso ao mundo com uma helice de eixo +x."""
    return mujoco.MjModel.from_xml_string(
        f"""<mujoco><option timestep="0.001" integrator="implicitfast"/><worldbody>
        <body name="suporte" pos="0 0 {z}"><body name="helice" quat="0.70710678 0 0.70710678 0">
        <joint name="eixo" type="hinge" axis="0 0 1" armature="{armature}"/>
        <geom name="helice" type="cylinder" size="0.008 0.008" mass="0.01"/>
        </body></body></worldbody></mujoco>"""
    )


def fluid_of(model, props, level="1 m"):
    return FluidModel.from_scenario(scenario(level), model, geom_names=["helice"], propellers=props)


def test_thrust_and_torque_at_a_known_point():
    # 10 voltas por segundo: T = 0,4 * 1000 * 100 * 1e-4 = 4 N; Q = 0,05 * 1000 * 100 * 1e-5.
    thrust, torque = open_water(spec(), RHO, 2 * math.pi * 10, 0.0)
    assert thrust == pytest.approx(4.0)
    assert torque == pytest.approx(-0.05)
    # Dobrar a rotacao multiplica por 4; helice parada nao faz nada.
    assert open_water(spec(), RHO, 2 * math.pi * 20, 0.0)[0] == pytest.approx(16.0)
    assert open_water(spec(), RHO, 0.0, 0.3) == (0.0, 0.0)


@pytest.mark.parametrize("hand", [1, -1])
@pytest.mark.parametrize("turn", [1, -1])
def test_signs_of_each_hand(hand, turn):
    thrust, torque = open_water(spec(hand), RHO, turn * 2 * math.pi * 10, 0.0)
    assert thrust == pytest.approx(4.0 * hand * turn)  # rosca direita avanca com o giro
    assert torque == pytest.approx(-0.05 * turn)  # a agua freia o giro, nas duas maos


def test_coefficients_fall_with_the_advance():
    s = spec(jt=1.0, jq=1.25)
    # V = 0,5 m/s, n = 10, D = 0,1: J = 0,5. K_T = 0,4 * 0,5; K_Q = 0,05 * 0,6.
    thrust, torque = open_water(s, RHO, 2 * math.pi * 10, 0.5)
    assert thrust == pytest.approx(2.0)
    assert torque == pytest.approx(-0.03)
    # A mao esquerda girando ao contrario empurra para o mesmo lado, com o mesmo avanco.
    left = open_water(spec(-1, 1.0, 1.25), RHO, -2 * math.pi * 10, 0.5)
    assert left == pytest.approx((2.0, 0.03))
    # Fora da faixa com dado: valor de J = 0 para tras, zero acima do avanco nulo.
    assert coefficient(0.4, 1.0, -0.3) == 0.4
    assert coefficient(0.4, 1.0, 1.2) == 0.0
    assert coefficient(0.4, None, 5.0) == 0.4


def test_bollard_pull_in_the_model():
    model = bench()
    data = mujoco.MjData(model)
    data.qvel[0] = 2 * math.pi * 10
    fluid = fluid_of(model, [spec()])
    report = fluid.apply(model, data)
    assert report.thrust == pytest.approx([4.0, 0.0, 0.0], abs=1e-6)
    wrench = data.xfrc_applied[model.body("helice").id]
    assert wrench[0] == pytest.approx(4.0, rel=1e-6)
    assert wrench[3:] == pytest.approx([-0.05, 0.0, 0.0], abs=1e-6)
    assert not report.drag_limited
    assert any("tração estática" in n for n in fluid.notes)


def test_no_thrust_when_stopped_or_out_of_the_water():
    model = bench(z=0.5)
    data = mujoco.MjData(model)
    assert not fluid_of(model, [spec()]).apply(model, data).thrust.any()
    data.qvel[0] = 60.0
    # Fora da agua, e com o disco (raio de 50 mm) cortando a superficie.
    for level in ("0.1 m", "0.52 m"):
        assert not fluid_of(model, [spec()], level).apply(model, data).thrust.any()
    assert fluid_of(model, [spec()], "0.56 m").apply(model, data).thrust[0] > 0


def test_water_torque_never_reverses_the_spin():
    # Rotor quase sem inercia a 1500 rpm: sem a guarda, um passo inverteria o giro.
    model = bench(armature=0.0)
    data = mujoco.MjData(model)
    data.qvel[0] = 157.0
    fluid = fluid_of(model, [spec()])
    assert fluid.apply(model, data).drag_limited
    for _ in range(50):
        fluid.apply(model, data)
        mujoco.mj_step(model, data)
        assert data.qvel[0] >= -1e-9


def test_spin_down_matches_the_closed_form():
    # So o torque da agua: I dw/dt = -c w^2, entao w = w0 / (1 + c w0 t / I).
    model = bench()
    data = mujoco.MjData(model)
    w0 = data.qvel[0] = 2 * math.pi * 10
    fluid = fluid_of(model, [spec()])
    inertia = bind([spec()], model)[0].inertia
    for _ in range(100):
        fluid.apply(model, data)
        mujoco.mj_step(model, data)
    c = 0.05 * RHO * D**5 / (2 * math.pi) ** 2
    assert data.qvel[0] == pytest.approx(w0 / (1 + c * w0 * 0.1 / inertia), rel=0.02)


def test_without_propeller_nothing_is_added():
    model = bench()
    runs = []
    for props in (None, []):
        data = mujoco.MjData(model)
        data.qvel[0] = 30.0
        fluid = fluid_of(model, props)
        assert fluid.propellers == []
        fluid.apply(model, data)
        runs.append(data.xfrc_applied.copy())
    assert np.array_equal(*runs)
    assert not runs[0][model.body("helice").id][3:].any()


def test_propeller_needs_a_hinge():
    with pytest.raises(ValueError, match="junta de rotação"):
        bind([spec(body="suporte")], bench())
