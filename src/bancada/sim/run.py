"""O laco de acoplamento eletromecanico (ARCHITECTURE.md, secao 6).

Quem e dono do que: o MuJoCo e dono de posicao, velocidade e contato. Este
modulo e dono de corrente, tensao do barramento, carga da bateria e
temperaturas. O MuJoCo so recebe torque.

A cada passo dt:
  1. le a velocidade das juntas acionadas;
  2. pede o ciclo de trabalho ao controlador;
  3. resolve o barramento (bateria, drivers e motores juntos);
  4. protecao de subtensao dos drivers;
  5. aplica o torque e avanca a fisica;
  6. integra carga consumida e temperaturas.

O torque do motor depende da velocidade (forca contraeletromotriz). Aplicar isso
de forma explicita e instavel numa roda leve e solta: o "amortecimento"
equivalente Kt * Ke / R vezes dt, dividido pela inercia da roda, passa de 2.
Por isso o torque e entregue ao MuJoCo em duas partes: a parte constante no
passo como comando do atuador, e a parte proporcional a velocidade como
amortecimento da junta, que o integrador implicitfast trata de forma implicita.
A perda da caixa quando a carga empurra o motor entra nessas duas partes e no
atrito seco da junta (power/bus.py).
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field

import mujoco
import numpy as np

from bancada.physics.fluid import FluidModel, drag_overrides
from bancada.physics.propeller import propeller_specs
from bancada.power.battery import battery_model
from bancada.power.bus import BusInputs, BusParams, solve_bus
from bancada.power.motor import derive_motor_constants
from bancada.power.thermal import ThermalNode, copper_resistance_factor
from bancada.robot.compile import Compiled

# (tempo em s, velocidade das juntas acionadas em rad/s) -> ciclo de trabalho por motor.
# Um controlador que tenha o metodo observe(tempo, tensao do barramento, corrente da
# bateria) e chamado com esses valores depois de cada passo (e por ai que o firmware
# simulado le o ADC).
Controller = Callable[[float, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class StepState:
    """O estado eletrico de um passo, entregue ao observador junto com o MjData."""

    step: int
    time: float
    bus_voltage: float
    battery_current: float
    motor_current: np.ndarray
    motor_speed: np.ndarray
    winding_temperature: np.ndarray  # nan onde o motor nao tem dados termicos
    uphill_velocity: float


# Chamado depois de cada passo. Serve para transmitir a simulacao ao vivo (servidor
# web) sem guardar a pose de todos os corpos no Trace. Para interromper a
# simulacao, o observador levanta uma excecao.
Observer = Callable[[StepState, mujoco.MjData], None]


@dataclass
class Trace:
    """Series temporais de uma simulacao. Tudo em SI."""

    time: np.ndarray
    bus_voltage: np.ndarray
    battery_current: np.ndarray
    motor_current: np.ndarray  # (passos, motores)
    motor_torque: np.ndarray  # torque do motor no eixo de saida (power/bus.py, em_torque)
    motor_speed: np.ndarray
    winding_temperature: np.ndarray  # nan onde o motor nao tem dados termicos
    consumed_charge: np.ndarray  # C
    position: np.ndarray  # (passos, 3) da raiz, no mundo
    uphill_velocity: np.ndarray  # velocidade da raiz na direcao morro acima
    up_alignment: np.ndarray  # cosseno entre o "para cima" do robo e a normal do chao
    motor_names: list[str]
    # Avisos que qualquer leitor do resultado precisa ver.
    flags: dict[str, bool] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def model_notes(compiled: Compiled) -> list[str]:
    """O que o modelo deste robo nao cobre. Vale para a referencia e para o lote."""
    notes = []
    battery = battery_model(compiled.battery)
    if battery.voc_model != "curva":
        notes.append(f"tensão em aberto da bateria pelo modelo '{battery.voc_model}' (sem curva)")
    if any(m.part.rotor_inertia is None for m in compiled.motors):
        notes.append(
            "motor sem inércia do rotor: usado o valor padrão de regularização; resultados "
            "de regime não dependem dele, mas aceleração e tempo de resposta não são válidos"
        )
    if any(
        not (m.part.thermal_resistance_winding_ambient and m.part.thermal_capacitance)
        for m in compiled.motors
    ):
        notes.append("motor sem dados térmicos: aquecimento do enrolamento não simulado")
    if any(t.friction_torque is None for t in compiled.robot.tracks):
        notes.append("esteira sem atrito interno informado: velocidade e corrente saem otimistas")
    return notes


def run(
    compiled: Compiled,
    controller: Controller,
    duration: float,
    *,
    fixed_current: float = 0.0,
    observer: Observer | None = None,
) -> Trace:
    # Copia: o laco reescreve amortecimento e atrito das juntas acionadas a cada passo.
    model = copy.copy(compiled.model)
    data = mujoco.MjData(model)
    dt = float(model.opt.timestep)
    steps = round(duration / dt)
    n = len(compiled.motors)
    ambient = compiled.scenario.ambient_temperature

    consts = [derive_motor_constants(m.part) for m in compiled.motors]
    r_ref = np.array([k.resistance for k in consts])
    kt = np.array([k.kt for k in consts])
    ke = np.array([k.ke for k in consts])
    drivers = [m.driver_part for m in compiled.motors]
    r_drv = np.array([d.on_resistance.si if d.on_resistance else 0.0 for d in drivers])
    v_drop = np.array([d.voltage_drop.si if d.voltage_drop else 0.0 for d in drivers])
    i_lim = np.array([d.peak_current.si for d in drivers])
    uv_off = np.array(
        [d.undervoltage_shutdown.si if d.undervoltage_shutdown else -np.inf for d in drivers]
    )
    battery = battery_model(compiled.battery)
    dofs = np.array([m.dof for m in compiled.motors])
    dry_friction = model.dof_frictionloss[dofs].copy()  # Kt * I0 (robot/compile.py)
    act = np.array([m.actuator_id for m in compiled.motors])

    nodes: list[ThermalNode | None] = []
    for m in compiled.motors:
        rth, cth = m.part.thermal_resistance_winding_ambient, m.part.thermal_capacitance
        nodes.append(ThermalNode(rth.si, cth.si) if rth and cth else None)
    temperature = np.full(n, ambient)

    notes = model_notes(compiled)

    # Agua e vento do cenario: forcas calculadas em Python a cada passo
    # (physics/fluid.py). Os geoms de volume do robo tem o nome do corpo.
    fluid = FluidModel.from_scenario(
        compiled.scenario,
        model,
        geom_names=[b.name for b in compiled.robot.bodies],
        overrides=drag_overrides(compiled.robot),
        propellers=propeller_specs(compiled.robot),
    )
    notes.extend(fluid.notes)
    if compiled.world is not None:
        notes.extend(compiled.world.notes)
    drag_limited = False

    root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, compiled.root_body)
    normal = compiled.world_rotation @ np.array([0.0, 0.0, 1.0])
    out = {
        "bus_voltage": np.zeros(steps),
        "battery_current": np.zeros(steps),
        "motor_current": np.zeros((steps, n)),
        "motor_torque": np.zeros((steps, n)),
        "motor_speed": np.zeros((steps, n)),
        "winding_temperature": np.full((steps, n), np.nan),
        "consumed_charge": np.zeros(steps),
        "position": np.zeros((steps, 3)),
        "uphill_velocity": np.zeros(steps),
        "up_alignment": np.zeros(steps),
    }
    consumed = 0.0
    undervoltage = current_limited = over_discharge = False
    observe = getattr(controller, "observe", None)

    for k in range(steps):
        t = k * dt
        omega = data.qvel[dofs].copy()
        duty = np.asarray(controller(t, omega), dtype=float)
        r_motor = r_ref * np.array(
            [
                copper_resistance_factor(temperature[i], ambient) if nodes[i] else 1.0
                for i in range(n)
            ]
        )
        params = BusParams(
            r_motor, kt, ke, r_drv, v_drop, i_lim, battery.internal_resistance, fixed_current
        )
        voc = battery.voc(min(consumed / battery.capacity, 1.0))
        enabled = np.ones(n, dtype=bool)
        sol = solve_bus(params, BusInputs(voc, duty, omega, enabled))
        # Subtensao: se o barramento cai abaixo do limiar, as pontes daquele limiar
        # desligam neste passo. Com elas desligadas a tensao volta a subir, entao o
        # estado e reavaliado a cada passo; enquanto a carga pedir mais do que a
        # bateria sustenta, o motor fica sem torque (leitura conservadora do
        # liga-desliga que o chip real faria).
        tripped = sol.bus_voltage < uv_off
        if tripped.any():
            undervoltage = True
            enabled = ~tripped
            sol = solve_bus(params, BusInputs(voc, duty, omega, enabled))
        current_limited |= bool(sol.current_limited.any())
        if observe is not None:
            observe(t, sol.bus_voltage, sol.battery_current)
        over_discharge |= sol.battery_current > battery.max_discharge_current

        data.ctrl[act] = sol.torque_at_rest
        model.dof_damping[dofs] = sol.damping
        model.dof_frictionloss[dofs] = dry_friction + sol.gear_friction
        if fluid.active:
            drag_limited |= fluid.apply(model, data).drag_limited
        mujoco.mj_step(model, data)

        consumed += sol.battery_current * dt
        for i, node in enumerate(nodes):
            if node is not None:
                # Perda por efeito Joule no enrolamento: P = R * I^2.
                loss = r_motor[i] * sol.motor_current[i] ** 2
                temperature[i] = node.step(temperature[i], loss, ambient, dt)
                out["winding_temperature"][k, i] = temperature[i]

        out["bus_voltage"][k] = sol.bus_voltage
        out["battery_current"][k] = sol.battery_current
        out["motor_current"][k] = sol.motor_current
        out["motor_torque"][k] = sol.em_torque
        out["motor_speed"][k] = omega
        out["consumed_charge"][k] = consumed
        out["position"][k] = data.xpos[root_id]
        # Raiz livre: qvel[0:3] e a velocidade linear dela. Base fixa: a raiz nao
        # anda, e qvel[0:3] seriam velocidades de junta.
        if not compiled.fixed_base:
            out["uphill_velocity"][k] = float(data.qvel[0:3] @ compiled.uphill)
        out["up_alignment"][k] = float(data.xmat[root_id].reshape(3, 3)[:, 2] @ normal)
        if observer is not None:
            observer(
                StepState(
                    step=k,
                    time=t,
                    bus_voltage=float(sol.bus_voltage),
                    battery_current=float(sol.battery_current),
                    motor_current=np.asarray(sol.motor_current, dtype=float),
                    motor_speed=omega,
                    winding_temperature=out["winding_temperature"][k],
                    uphill_velocity=float(out["uphill_velocity"][k]),
                ),
                data,
            )

    return Trace(
        time=np.arange(steps) * dt,
        motor_names=[m.mount for m in compiled.motors],
        flags={
            "driver_undervoltage": undervoltage,
            "driver_current_limited": current_limited,
            "battery_over_max_discharge": bool(over_discharge),
            # A carga pedida passou da capacidade. O laco segue com a tensao do fim da
            # curva, entao o que vem depois do esvaziamento nao vale.
            "battery_depleted": bool(consumed >= battery.capacity),
            # Piso com modelo nao validado contra ensaio (areia, lama).
            "world_approximate": compiled.world is not None and compiled.world.approximate,
            # Arrasto explicito cortado para nao inverter a velocidade: resultado
            # invalido, reduza o passo.
            "fluid_drag_limited": drag_limited,
        },
        notes=notes,
        **out,
    )
