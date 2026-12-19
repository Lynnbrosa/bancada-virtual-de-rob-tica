"""Fase 3: firmware em C++, software in the loop e hardware in the loop.

Criterio de pronto (ARCHITECTURE.md, secao 13): o mesmo arquivo-fonte do PID compila
para PC e para ESP32-S3; em SIL a resposta ao degrau de um motor bate com a solucao
analitica do sistema de primeira ordem com atraso; em HIL (teste marcado, so com a
placa), mesma resposta e taxa de laco medida e registrada.
"""

import json
import math
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bancada.analytic.motor_step import free_spin, joint_inertia
from bancada.cli import main
from bancada.firmware import ControlConfig, FirmwareController, Mode, constant_command, protocol
from bancada.firmware.build import CORE_SOURCES, build_sil, firmware_dir
from bancada.firmware.experiment import BENCH_TIMESTEP, bench_scenario, duty_step
from bancada.firmware.hil import HilBackend, HilError, SerialTransport
from bancada.firmware.loop import counts_per_rad, quantize_duty, step_delay
from bancada.firmware.sil import SilFirmware, VirtualBoard, library
from bancada.power.motor import derive_motor_constants
from bancada.robot.compile import compile_robot
from bancada.sim.run import run
from tests import vehicle
from tests.test_parts import FIXTURES

ROOT = Path(__file__).parent.parent
EXAMPLE = ROOT / "examples" / "robo_4_rodas"
CPR = 48 * 50 / (2 * math.pi)  # contagens por radiano do motor ficticio


def config(**fields) -> ControlConfig:
    return ControlConfig.model_validate({"name": "teste", "loop_rate": "200 Hz", **fields})


def firmware(cfg: ControlConfig, motors: int = 1) -> SilFirmware:
    return SilFirmware(cfg.payload(motors, CPR), cfg.pwm_steps)


def tick(fw: SilFirmware, time_us: int, counts: int = 0) -> float:
    fw.set_time(time_us)
    fw.set_encoder(0, counts)
    fw.poll()
    return fw.duty(0)


@pytest.fixture(scope="module")
def bench():
    return compile_robot(
        vehicle.robot(), vehicle.library(), bench_scenario(), timestep=BENCH_TIMESTEP
    )


# --- o mesmo fonte nos dois alvos --------------------------------------------


def test_same_control_sources_build_for_pc_and_for_esp32():
    root = firmware_dir()
    assert build_sil().is_file()
    # O projeto do ESP32 compila os .cpp de firmware/core, os mesmos da biblioteca do PC.
    ini = (root / "esp32" / "platformio.ini").read_text(encoding="utf-8")
    assert "+<../../core/*.cpp>" in ini and "esp32-s3-devkitc-1" in ini
    assert {Path(s).name for s in CORE_SOURCES} == {p.name for p in root.glob("core/*.cpp")}
    assert "pid.cpp" in {Path(s).name for s in CORE_SOURCES}
    # Codigo restrito: nada de heap nem de excecoes no nucleo.
    for path in root.glob("core/*"):
        text = path.read_text(encoding="utf-8")
        for banned in ("malloc", "new ", "throw", "std::vector", "std::string"):
            assert banned not in text, f"{path.name} usa {banned}"


@pytest.mark.esp32
def test_esp32_s3_build():
    """Compila os dois firmwares do ESP32-S3. Roda so com BANCADA_ESP32_BUILD=1, porque
    baixa a cadeia de compilacao da Espressif (o CI tem um job so para isso)."""
    if os.environ.get("BANCADA_ESP32_BUILD") != "1":
        pytest.skip("defina BANCADA_ESP32_BUILD=1 para compilar para o ESP32-S3")
    pio = shutil.which("pio")
    command = [pio] if pio else [sys.executable, "-m", "platformio"]
    result = subprocess.run(
        [*command, "run", "-d", str(firmware_dir() / "esp32")], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    for env in ("hil", "robo"):
        assert (firmware_dir() / "esp32" / ".pio" / "build" / env / "firmware.bin").is_file()
    assert "control.cpp" in result.stdout or "up-to-date" in result.stdout


# --- protocolo ----------------------------------------------------------------


def test_crc8_matches_the_catalogue_check_value_in_both_languages():
    assert protocol.crc8(b"123456789") == 0xF4
    assert library().bancada_crc8(b"123456789", 9) == 0xF4


def test_firmware_and_python_agree_on_the_frames():
    fw = firmware(config(telemetry_every=1), motors=2)
    fw.set_adc(0, 1234)
    fw.write(protocol.encode_target(Mode.DUTY, [0.25, -0.5]))
    fw.set_time(0)
    fw.poll()
    frames = protocol.FrameParser().feed(fw.read())
    assert [f.type for f in frames] == [protocol.MSG_TELEMETRY]
    telemetry = protocol.decode_telemetry(frames[0].payload)
    assert telemetry.mode == Mode.DUTY and telemetry.adc0 == 1234
    assert telemetry.duty == pytest.approx((0.25, -0.5))


def test_corrupted_frames_are_dropped_and_counted():
    fw = firmware(config())
    frame = bytearray(protocol.encode_target(Mode.DUTY, [0.4]))
    frame[4] ^= 0x10  # um bit trocado na carga
    fw.write(bytes(frame))
    assert tick(fw, 0) == 0.0 and fw.crc_errors == 1 and fw.mode == Mode.IDLE
    errors = fw.crc_errors
    # Lixo antes de um quadro bom nao impede de acha-lo.
    fw.write(b"\x00\xa5\x01" + protocol.encode_target(Mode.DUTY, [0.4]))
    assert tick(fw, 5000) == pytest.approx(0.4) and fw.crc_errors == errors + 1

    parser = protocol.FrameParser()
    good = protocol.encode_target(Mode.SPEED, [1.0])
    assert parser.feed(bytes(frame) + good[:3]) == [] and parser.crc_errors >= 1
    assert [f.type for f in parser.feed(good[3:])] == [protocol.MSG_TARGET]


def test_invalid_configuration_is_refused():
    with pytest.raises(ValueError):
        SilFirmware(config().payload(9, CPR))  # mais motores que o firmware aceita
    with pytest.raises(ValueError):
        SilFirmware(config().payload(1, 0.0))  # encoder sem contagens


# --- PID ----------------------------------------------------------------------


def test_proportional_and_feedforward_terms():
    cfg = config(gains={"kp": 0.1, "kff": 0.02})
    fw = firmware(cfg)
    fw.write(protocol.encode_target(Mode.SPEED, [5.0]))
    tick(fw, 0)
    # Roda parada: u = kff * r + kp * (r - 0) = 0,02 * 5 + 0,1 * 5.
    assert tick(fw, 5000) == pytest.approx(0.6)
    # 10 contagens em 5 ms: w = 10 / (CPR * 0,005).
    speed = 10 / (CPR * 0.005)
    assert tick(fw, 10000, counts=10) == pytest.approx(0.02 * 5 + 0.1 * (5 - speed), rel=1e-5)
    assert fw.speed(0) == pytest.approx(speed, rel=1e-6)


def test_integral_term_accumulates_error_times_time():
    fw = firmware(config(gains={"ki": 2.0}))
    fw.write(protocol.encode_target(Mode.SPEED, [1.0]))
    tick(fw, 0)
    # Erro constante de 1 rad/s: a saida sobe ki * e * dt = 2 * 1 * 0,005 por passo.
    outputs = [tick(fw, 5000 * k) for k in range(1, 6)]
    assert outputs == pytest.approx([0.01 * k for k in range(1, 6)], rel=1e-5)


def test_derivative_term():
    fw = firmware(config(gains={"kd": 0.001}))
    fw.write(protocol.encode_target(Mode.SPEED, [0.0]))
    tick(fw, 0)
    tick(fw, 5000)
    # O erro cai de 0 para -w em um passo: u = kd * (-w) / dt.
    speed = 4 / (CPR * 0.005)
    assert tick(fw, 10000, counts=4) == pytest.approx(-0.001 * speed / 0.005, rel=1e-5)


def test_integrator_does_not_wind_up_while_saturated():
    fw = firmware(config(gains={"kp": 0.05, "ki": 5.0}))
    fw.write(protocol.encode_target(Mode.SPEED, [100.0]))  # inalcancavel: satura em 1
    tick(fw, 0)
    for k in range(1, 400):  # dois segundos saturado, roda parada
        assert tick(fw, 5000 * k) == 1.0
    # Alvo cai para zero. Sem protecao o integrador teria acumulado 5 * 100 * 2 = 1000
    # e a saida ficaria presa em 1 por muito tempo; com ela, sai da saturacao ja.
    fw.write(protocol.encode_target(Mode.SPEED, [0.0]))
    assert tick(fw, 5000 * 400) < 1.0
    assert abs(tick(fw, 5000 * 401)) < 0.2


# --- limites reais do hardware -------------------------------------------------


def test_control_runs_at_the_configured_rate_and_measures_its_own_interval():
    fw = firmware(config(loop_rate="250 Hz"))
    for time_us in range(0, 1_000_000, 500):  # 1 s, chamado a cada 0,5 ms
        fw.set_time(time_us)
        fw.poll()
    assert fw.ticks == 250

    # O relogio de 32 bits da a volta (71,6 min) no meio do ensaio e nada muda.
    fw = firmware(config(gains={"ki": 2.0}))
    start = 2**32 - 12_000
    fw.write(protocol.encode_target(Mode.SPEED, [1.0]))
    tick(fw, start)
    outputs = [tick(fw, start + 5000 * k) for k in range(1, 6)]
    assert outputs == pytest.approx([0.01 * k for k in range(1, 6)], rel=1e-5)


def test_pwm_is_rounded_to_its_resolution():
    fw = firmware(config(pwm_bits=4))  # 15 niveis por sentido
    for k, wanted in enumerate((0.0, 0.03, 0.1, 0.5, 0.97, -0.26, 1.5)):
        fw.write(protocol.encode_target(Mode.DUTY, [wanted]))
        got = tick(fw, 5000 * k)
        assert got == pytest.approx(quantize_duty(wanted, 15))
        assert got * 15 == pytest.approx(round(got * 15), abs=1e-5)
        assert abs(got - min(wanted, 1)) <= 1 / 30 + 1e-6
    ideal = firmware(config())
    ideal.write(protocol.encode_target(Mode.DUTY, [0.03]))
    assert tick(ideal, 0) == pytest.approx(0.03)


def test_encoder_resolution_limits_the_speed_the_firmware_sees(bench):
    cfg = config(link={"command_rate": "100 Hz"})
    controller = FirmwareController(cfg, bench, constant_command(Mode.DUTY, 0.5, 4))
    trace = run(bench, controller, 0.15)
    assert controller.counts_per_rad == pytest.approx(CPR)
    # Contagem = piso(angulo * contagens por radiano), com o angulo da simulacao.
    counts = np.array(controller.log.counts)[:, 0]
    angle = np.cumsum(trace.motor_speed[:, 0]) * BENCH_TIMESTEP
    index = np.round(np.array(controller.log.time) / BENCH_TIMESTEP).astype(int)
    assert np.all(np.abs(counts - np.floor(angle[index] * CPR)) <= 1)
    # A velocidade que o firmware calcula so pode ser multiplo de uma contagem por passo.
    resolution = 1 / (CPR * 0.005)
    measured = controller.backend.firmware.speed(0)
    assert measured / resolution == pytest.approx(round(measured / resolution), abs=1e-3)
    assert measured == pytest.approx(trace.motor_speed[-1, 0], abs=resolution)


def test_bus_voltage_reaches_the_firmware_through_the_adc(bench):
    cfg = config(bus_adc={"bits": 10, "full_scale": "20 V"})
    controller = FirmwareController(cfg, bench, constant_command(Mode.DUTY, 0.5, 4))
    trace = run(bench, controller, 0.1)
    index = np.round(np.array(controller.log.time) / BENCH_TIMESTEP).astype(int)
    # O ADC ve a tensao do passo anterior, arredondada para 20 V / 1023 por contagem.
    volts = np.array(controller.log.adc[1:]) * 20 / 1023
    assert np.all(np.abs(volts - trace.bus_voltage[index[1:] - 1]) <= 0.5 * 20 / 1023 + 1e-9)

    noisy = FirmwareController(
        config(bus_adc={"bits": 12, "full_scale": "20 V", "noise_lsb": 3.0}),
        bench,
        constant_command(Mode.IDLE, 0.0, 4),
    )
    run(bench, noisy, 1.0)  # parado: tensao constante, sobra so o ruido
    assert np.std(noisy.log.adc[1:]) == pytest.approx(3.0, rel=0.25)


def test_lost_commands_and_the_command_timeout(bench):
    # Metade dos comandos se perde, mas chegam o bastante para o firmware seguir.
    cfg = config(link={"command_rate": "100 Hz", "packet_loss": 0.5}, command_timeout="200 ms")
    controller = FirmwareController(cfg, bench, constant_command(Mode.DUTY, 0.5, 4))
    trace = run(bench, controller, 0.5)
    log = controller.log
    assert log.commands_sent + log.commands_lost == 50
    assert 10 <= log.commands_lost <= 40  # binomial(50, 0,5): fora disso a chance e < 1e-4
    assert controller.backend.firmware.timeouts == 0
    assert trace.motor_speed[-1, 0] == pytest.approx(free_spin(bench, 0.5).final_speed, rel=0.01)

    # O PC para de mandar comando: depois do tempo limite o firmware zera o PWM.
    def silent_after(t):
        return Mode.DUTY, [0.5] * 4

    controller = FirmwareController(
        config(link={"command_rate": "100 Hz"}, command_timeout="50 ms"), bench, silent_after
    )
    controller.config.link.packet_loss = 0.0
    run(bench, controller, 0.1)
    assert controller.backend.firmware.timeouts == 0
    original = controller.backend.send
    controller.backend.send = lambda frame: None  # o cabo foi puxado
    trace = run(bench, controller, 0.2)
    controller.backend.send = original
    assert controller.backend.firmware.timeouts == 1
    assert controller.log.duty[-1] == (0.0, 0.0, 0.0, 0.0)


# --- criterio de pronto: degrau contra a primeira ordem com atraso -------------


def test_first_order_model_of_the_free_motor(bench):
    """A constante de tempo e a velocidade final saem das pecas, por formula."""
    k = derive_motor_constants(bench.motors[0].part)
    inertia = joint_inertia(bench)
    # Rotor refletido (peca) mais a roda (cilindro macico em torno do eixo: m r^2 / 2).
    assert inertia == pytest.approx(1e-3 + 0.5 * 0.050 * 0.045**2, rel=1e-6)
    model = free_spin(bench, 0.6)
    r_eff = k.resistance + 0.3 + 0.060 * 4 * 0.6**2
    assert model.time_constant == pytest.approx(inertia * r_eff / (k.kt * k.ke))
    assert model.final_speed == pytest.approx((0.6 * 12.6 - r_eff * 0.2) / k.ke)


def test_step_delay_adds_command_slot_loop_tick_and_latency():
    cfg = config(latency="3 ms", link={"command_rate": "125 Hz"})
    # Pedido em 12 ms: proximo quadro em 16 ms, proximo passo do laco em 20 ms, mais 3 ms.
    assert step_delay(cfg, 0.012) == pytest.approx(0.023)
    assert step_delay(config(), 0.0) == 0.0


@pytest.mark.parametrize(
    "fields, duty, start",
    [
        ({}, 0.6, 0.0),
        ({"latency": "3 ms", "link": {"command_rate": "125 Hz"}}, 0.6, 0.012),
        ({"loop_rate": "50 Hz", "latency": "7 ms", "pwm_bits": 11}, 0.35, 0.031),
        ({"loop_rate": "1 kHz", "latency": "0.5 ms"}, -0.5, 0.0042),
    ],
)
def test_sil_step_response_matches_first_order_with_delay(fields, duty, start):
    cfg = config(**fields)
    result = duty_step(vehicle.robot(), vehicle.library(), cfg, duty, start=start)
    model = result.model
    # PWM arredondado muda o degrau de fato aplicado; o analitico usa o mesmo valor.
    applied = quantize_duty(duty, cfg.pwm_steps)
    assert result.log.duty[-1][0] == pytest.approx(applied)
    reference = free_spin(
        compile_robot(vehicle.robot(), vehicle.library(), bench_scenario()), applied
    ).response(result.trace.time, result.delay)
    error = np.max(np.abs(result.speed - reference)) / abs(model.final_speed)
    assert error < 0.005, f"maior diferenca {error:.3%} da velocidade final"
    # Antes do atraso o motor esta parado; uma constante de tempo depois, em 63%.
    before = result.trace.time < result.delay - 1e-9
    assert np.all(np.abs(result.speed[before]) < 1e-9)
    assert result.linear
    at_tau = np.searchsorted(result.trace.time, result.delay + model.time_constant)
    assert result.speed[at_tau] / reference[-1] == pytest.approx(1 - math.exp(-1), abs=0.01)
    # E o atraso de fato existe: sem ele o erro seria grande.
    no_delay = np.max(np.abs(result.speed - model.response(result.trace.time, 0.0)))
    if result.delay > 2 * BENCH_TIMESTEP:
        assert no_delay / abs(model.final_speed) > 0.05


def test_closed_loop_speed_control_holds_the_target_on_the_ground():
    """Malha fechada no robo inteiro, no chao: PI mais antecipacao segura a velocidade."""
    compiled = compile_robot(vehicle.robot(), vehicle.library(), vehicle.ramp(0.9, "5 deg"))
    cfg = config(gains={"kp": 0.05, "ki": 0.6, "kff": 0.08}, pwm_bits=11, latency="1 ms")
    target = 4.0
    controller = FirmwareController(cfg, compiled, constant_command(Mode.SPEED, target, 4))
    trace = run(compiled, controller, 3.0)
    last = trace.time > 2.0
    # Na media a velocidade e a pedida; o que sobra e o serrilhado do encoder.
    assert np.mean(trace.motor_speed[last], axis=0) == pytest.approx([target] * 4, rel=0.01)
    assert np.std(trace.motor_speed[last, 0]) < 0.1 * target
    assert np.mean(trace.uphill_velocity[last]) == pytest.approx(target * 0.045, rel=0.02)
    # So proporcional deixa erro de regime, como a teoria manda.
    open_cfg = config(gains={"kp": 0.05})
    p_only = FirmwareController(open_cfg, compiled, constant_command(Mode.SPEED, target, 4))
    slow = run(compiled, p_only, 3.0)
    assert np.mean(slow.motor_speed[last, 0]) < 0.8 * target


def test_step_too_strong_for_the_driver_is_flagged_not_hidden():
    """Com 0,8 o driver ficticio entra em limite de corrente na partida: a primeira
    ordem deixa de valer, a simulacao mostra isso e o ensaio avisa."""
    result = duty_step(vehicle.robot(), vehicle.library(), config(), 0.8)
    assert not result.linear and result.trace.flags["driver_current_limited"]
    assert result.max_error > 0.01
    # A velocidade final nao depende do limite: so a partida fica mais lenta.
    assert result.speed[-1] == pytest.approx(result.model.final_speed, rel=0.005)


# --- hardware in the loop -------------------------------------------------------


def test_hil_protocol_against_the_virtual_board_reproduces_sil():
    """A placa virtual roda o mesmo codigo do ESP32 em modo HIL (core/hil.h). O ensaio
    por ela tem que dar exatamente o resultado do software in the loop."""
    cfg = config(latency="3 ms", pwm_bits=10, link={"command_rate": "125 Hz"})
    robot, parts = vehicle.robot(), vehicle.library()
    sil = duty_step(robot, parts, cfg, 0.6, start=0.012)
    payload = cfg.payload(4, CPR)
    hil = duty_step(robot, parts, cfg, 0.6, start=0.012, transport=lambda: VirtualBoard(payload))
    assert hil.log.time == sil.log.time and hil.log.duty == sil.log.duty
    assert np.array_equal(hil.speed, sil.speed)
    assert hil.max_error < 0.005
    stats = hil.hil
    assert stats.steps == len(sil.log.time) and stats.period == pytest.approx(0.005)
    assert stats.round_trip_median > 0 and stats.round_trip_p95 >= stats.round_trip_median


def test_hil_reports_a_board_that_does_not_answer(monkeypatch):
    class Silent:
        def write(self, data):
            return len(data)

        def read(self, size=1):
            return b""

        def close(self):
            pass

    backend = HilBackend(Silent(), config(), 1, CPR, timeout=0.05)
    with pytest.raises(HilError, match="nao respondeu"):
        backend.advance(0, [0], [0])
    # Regra do projeto: sem BANCADA_DRY_RUN=false nada vai para a porta serial.
    monkeypatch.delenv("BANCADA_DRY_RUN", raising=False)
    with pytest.raises(HilError, match="DRY_RUN"):
        SerialTransport("COM_INEXISTENTE")


def test_hil_frames_have_the_layout_the_firmware_expects():
    frame = protocol.encode_hil_sensors(7, 123456, [10, -3, 2**31 + 5], [900])
    assert frame[0] == protocol.SYNC and frame[1] == protocol.MSG_HIL_SENSORS
    seq, time_us, n = struct.unpack_from("<HIB", frame, 3)
    assert (seq, time_us, n) == (7, 123456, 3)
    # Contagem alem de 2^31 da a volta, como o contador de 32 bits do hardware.
    assert struct.unpack_from("<3i", frame, 10) == (10, -3, -(2**31) + 5)
    board = VirtualBoard(config().payload(3, CPR))
    board.write(protocol.encode_target(Mode.DUTY, [0.1, 0.2, 0.3]) + frame)
    reply = protocol.FrameParser().feed(board.read(256))
    actuators = protocol.decode_hil_actuators(reply[0].payload)
    assert actuators.seq == 7 and actuators.duty == pytest.approx((0.1, 0.2, 0.3))


@pytest.mark.hil
def test_hil_step_response_on_the_real_board(tmp_path):
    """Com um ESP32-S3 gravado com o firmware `hil` e ligado por USB:
    BANCADA_DRY_RUN=false BANCADA_HIL_PORT=COM7 pytest -m hil"""
    port = os.environ.get("BANCADA_HIL_PORT")
    if not port:
        pytest.skip("defina BANCADA_HIL_PORT com a porta serial da placa")
    cfg = config(latency="3 ms", link={"command_rate": "125 Hz"})
    robot, parts = vehicle.robot(), vehicle.library()
    sil = duty_step(robot, parts, cfg, 0.6, start=0.012)
    hil = duty_step(robot, parts, cfg, 0.6, start=0.012, transport=lambda: SerialTransport(port))
    assert hil.max_error < 0.005
    assert np.allclose(hil.speed, sil.speed, atol=1e-3 * abs(sil.model.final_speed))
    stats = hil.hil
    record = {
        "measured_rate_hz": stats.measured_rate,
        "round_trip_median_s": stats.round_trip_median,
        "round_trip_p95_s": stats.round_trip_p95,
        "exec_median_us": stats.exec_median_us,
    }
    (tmp_path / "hil.json").write_text(json.dumps(record), encoding="utf-8")
    print(f"taxa de laco medida: {record}")
    assert stats.measured_rate > 0 and stats.exec_median_us > 0


# --- comando ---------------------------------------------------------------------


def test_cli_runs_the_bench_step(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("BANCADA_DRY_RUN", raising=False)
    record = tmp_path / "degrau.json"
    args = [
        "firmware",
        "step",
        str(EXAMPLE / "robo.yaml"),
        str(EXAMPLE / "controle.yaml"),
        "--parts",
        str(ROOT / "parts"),
        "--start",
        "0.012",
        "--port",
        "COM_INEXISTENTE",
        "--record",
        str(record),
    ]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "software in the loop" in out and "placa virtual" in out
    assert "nada foi enviado para COM_INEXISTENTE" in out
    # O motor real nao informa a inercia do rotor: o aviso tem que aparecer.
    assert "inércia do rotor" in out
    data = json.loads(record.read_text(encoding="utf-8"))
    assert data["sil_max_error"] < 0.005 and data["hil"]["virtual_board"] is True
    # 3200 contagens por volta da saida, lidas da peca (64 no motor, reducao 50).
    robot_parts = [
        "robo.yaml",
        "controle.yaml",
    ]
    assert all((EXAMPLE / name).is_file() for name in robot_parts)
    assert main(["firmware", "build"]) == 0


def test_example_control_file_and_encoder_of_the_real_motor():
    from bancada.io import load_control, load_robot
    from bancada.parts import load_library

    cfg = load_control(EXAMPLE / "controle.yaml")
    assert cfg.period_us == 5000 and cfg.pwm_steps == 2047 and cfg.latency == pytest.approx(1e-3)
    parts = load_library(ROOT / "parts").parts
    compiled = compile_robot(load_robot(EXAMPLE / "robo.yaml"), parts, bench_scenario())
    assert counts_per_rad(compiled) == pytest.approx(3200 / (2 * math.pi))
    assert FIXTURES.is_dir()
