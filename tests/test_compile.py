import math
import struct

import mujoco
import numpy as np
import pytest

from bancada.power import derive_motor_constants
from bancada.robot.compile import CompileError, build_mjcf, compile_robot, rotation_from_rpy
from bancada.robot.schema import Robot
from bancada.sim.incline import vehicle_case
from bancada.sim.run import run
from tests import vehicle


def test_rpy_convention_matches_urdf():
    # Yaw de 90 graus leva x para y; roll de -90 graus leva z para y.
    assert rotation_from_rpy((0, 0, math.pi / 2)) @ [1, 0, 0] == pytest.approx([0, 1, 0], abs=1e-12)
    assert rotation_from_rpy((-math.pi / 2, 0, 0)) @ [0, 0, 1] == pytest.approx(
        [0, 1, 0], abs=1e-12
    )


def test_total_mass_is_bodies_plus_mounted_parts():
    compiled = compile_robot(vehicle.robot("1 kg"), vehicle.library(), vehicle.ramp(0.8))
    # chassi 1 kg + 4 rodas de 50 g + 4 motores de 100 g + bateria 180 g + 2 drivers de 20 g
    expected = 1.0 + 4 * 0.05 + 4 * 0.1 + 0.18 + 2 * 0.02
    assert vehicle_case(compiled).mass == pytest.approx(expected)


def test_vehicle_geometry_extracted_from_the_model():
    case = vehicle_case(compile_robot(vehicle.robot("1 kg"), vehicle.library(), vehicle.ramp(0.8)))
    assert case.wheelbase == pytest.approx(0.2)
    assert case.com_from_rear == pytest.approx(0.1)  # robo simetrico
    assert case.wheel_radius == pytest.approx(0.045)
    assert (case.motors_front, case.motors_rear) == (2, 2)


def test_ramp_tilts_the_world_not_gravity():
    scenario = vehicle.ramp(0.8, angle="20 deg")
    compiled = compile_robot(vehicle.robot("1 kg"), vehicle.library(), scenario)
    assert compiled.uphill == pytest.approx(
        [math.cos(math.radians(20)), 0, math.sin(math.radians(20))]
    )
    assert compiled.model.opt.gravity == pytest.approx([0, 0, -9.80665])


def _write_box_stl(path, sx, sy, sz):
    """STL binario de uma caixa centrada na origem (12 triangulos)."""
    x, y, z = sx / 2, sy / 2, sz / 2
    v = [
        (-x, -y, -z),
        (x, -y, -z),
        (x, y, -z),
        (-x, y, -z),
        (-x, -y, z),
        (x, -y, z),
        (x, y, z),
        (-x, y, z),
    ]
    faces = [
        (0, 2, 1),
        (0, 3, 2),
        (4, 5, 6),
        (4, 6, 7),
        (0, 1, 5),
        (0, 5, 4),
        (2, 3, 7),
        (2, 7, 6),
        (1, 2, 6),
        (1, 6, 5),
        (3, 0, 4),
        (3, 4, 7),
    ]
    with open(path, "wb") as fh:
        fh.write(b"\0" * 80 + struct.pack("<I", len(faces)))
        for f in faces:
            fh.write(struct.pack("<3f", 0, 0, 0))
            for i in f:
                fh.write(struct.pack("<3f", *v[i]))
            fh.write(struct.pack("<H", 0))


def test_mesh_inertia_matches_analytic_box(tmp_path):
    # Caixa macica de massa m e lados a, b, c: I_x = m * (b^2 + c^2) / 12, etc.
    # A malha esta em milimetros; o robo declara a unidade.
    _write_box_stl(tmp_path / "caixa.stl", 200, 100, 50)
    robot = Robot.model_validate(
        {
            "name": "malha",
            "bodies": [
                {
                    "name": "caixa",
                    "geometry": {"shape": "mesh", "file": "caixa.stl", "file_unit": "mm"},
                    "pose": {"xyz": ["0 mm", "0 mm", "25 mm"]},
                    "mass": "2 kg",
                }
            ],
        }
    )
    # Robo sem motores nao tem parte eletrica: usa so a geracao do MJCF.
    xml = build_mjcf(robot, {}, vehicle.ramp(0.8), base_dir=tmp_path)
    model = mujoco.MjModel.from_xml_string(xml)
    m, a, b, c = 2.0, 0.2, 0.1, 0.05
    expected = sorted([m * (b**2 + c**2) / 12, m * (a**2 + c**2) / 12, m * (a**2 + b**2) / 12])
    assert model.body_mass[1] == pytest.approx(m)
    assert sorted(model.body_inertia[1]) == pytest.approx(expected, rel=1e-4)


def _broken(mutate):
    data = vehicle.robot_dict("1 kg")
    mutate(data)
    return Robot.model_validate(data)


def test_motor_without_driver_wire_is_rejected():
    def mutate(d):
        d["wires"] = [w for w in d["wires"] if w["a"] != "motor_fl.power"]

    with pytest.raises(CompileError, match=r"motor_fl\.power"):
        compile_robot(_broken(mutate), vehicle.library(), vehicle.ramp(0.8))


def test_two_motors_on_one_channel_are_rejected():
    def mutate(d):
        for w in d["wires"]:
            if w["a"] == "motor_fr.power":
                w["b"] = "drv_a.m1"

    with pytest.raises(CompileError, match="ligado a dois motores"):
        compile_robot(_broken(mutate), vehicle.library(), vehicle.ramp(0.8))


def test_channel_beyond_driver_count_is_rejected():
    def mutate(d):
        for w in d["wires"]:
            if w["a"] == "motor_fr.power":
                w["b"] = "drv_a.m3"

    with pytest.raises(CompileError, match="canais m1 a m2"):
        compile_robot(_broken(mutate), vehicle.library(), vehicle.ramp(0.8))


def test_unknown_part_is_rejected():
    def mutate(d):
        d["mounts"][0]["part"] = "nao.existe"

    with pytest.raises(CompileError, match="nao esta na biblioteca"):
        compile_robot(_broken(mutate), vehicle.library(), vehicle.ramp(0.8))


def test_flat_ground_cruise_speed_matches_the_electrical_model():
    # No plano, em regime e sem carga externa, o torque util e zero: I = I0.
    # Entao, com n motores:  V_bus = Voc - R_int * n * I0
    #                        w = (V_bus - (R_motor + R_driver) * I0) / Ke
    # A bateria ficticia cheia tem 12,6 V, acima dos 12 V nominais do motor, por
    # isso a roda passa da velocidade em vazio do datasheet.
    library = vehicle.library()
    compiled = compile_robot(vehicle.robot("1 kg"), library, vehicle.ramp(0.8))
    trace = run(compiled, lambda t, w: np.ones(4), 3.0)
    k = derive_motor_constants(library["teste.motor-ficticio"])
    r_drv = library["teste.driver-ficticio"].on_resistance.si
    r_int = library["teste.bateria-ficticia"].internal_resistance.si
    v_bus = 12.6 - r_int * 4 * k.no_load_current
    w = (v_bus - (k.resistance + r_drv) * k.no_load_current) / k.ke
    assert trace.bus_voltage[-1] == pytest.approx(v_bus, rel=1e-3)
    assert trace.motor_speed[-1] == pytest.approx(np.full(4, w), rel=5e-3)
    assert trace.uphill_velocity[-1] == pytest.approx(w * 0.045, rel=5e-3)
    assert trace.consumed_charge[-1] > 0
