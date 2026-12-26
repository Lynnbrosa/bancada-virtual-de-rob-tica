"""As contas de cada teste: o que o robo entrega (capacidade) e o que o teste
exige (exigencia), para um projeto.

`evaluate` e uma funcao pura do projeto. E chamada uma vez no ponto nominal,
uma vez por amostra do Monte Carlo, uma vez por parametro para as elasticidades
e uma vez por peca candidata nas sugestoes de troca. Usa os modelos analiticos
de regime (analytic/), que sao conferidos contra a simulacao nos testes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import mujoco
import numpy as np

from bancada.analytic.incline import max_incline
from bancada.analytic.vehicle import autonomy, axle_slip_ratio, cruise, stall, winding_rise
from bancada.parts.schema import PartBase
from bancada.power.battery import battery_model
from bancada.power.motor import derive_motor_constants
from bancada.power.thermal import _T20_K, COPPER_ALPHA_20C
from bancada.robot.bom import Bom, bill_of_materials
from bancada.robot.compile import Compiled, compile_robot, rotation_from_rpy
from bancada.robot.schema import Body, Box, Cylinder, Joint, Pose, Robot, Sphere
from bancada.scenario.schema import Scenario
from bancada.sim.incline import NotTwoAxles, WheelOffGround, lateral_support, vehicle_case
from bancada.verdict.schema import Mission

PAYLOAD_BODY = "carga_util"

# (id, titulo), na ordem do relatorio.
TESTS: list[tuple[str, str]] = [
    ("locomocao.inclinacao_maxima", "Inclinação máxima"),
    ("locomocao.velocidade", "Velocidade com carga"),
    ("locomocao.patinagem", "Patinagem"),
    ("estabilidade.tombamento", "Tombamento"),
    ("manipulacao", "Manipulação"),
    ("energia.autonomia_tempo", "Autonomia em tempo"),
    ("energia.autonomia_distancia", "Autonomia em distância"),
    ("termico.motor_carga_continua", "Motor em carga contínua"),
    ("termico.enrolamento", "Temperatura do enrolamento"),
    ("termico.driver_corrente_continua", "Driver em corrente contínua"),
    ("eletrico.pico_bateria", "Pico de corrente na bateria"),
    ("eletrico.pico_driver", "Pico de corrente no driver"),
    ("eletrico.subtensao_driver", "Subtensão do driver"),
    ("eletrico.brownout_mcu", "Brownout do microcontrolador"),
    ("estrutural.tensao", "Tensão nas peças"),
    ("custo", "Custo"),
    ("peso", "Peso"),
]
TITLES = dict(TESTS)


@dataclass(frozen=True)
class Metric:
    unit: str = ""
    capacity: float | None = None
    demand: float | None = None
    explanation: str = ""
    # Preenchido quando nao ha como dar veredito.
    reason: str = ""
    notes: tuple[str, ...] = ()
    # Peca apontada como gargalo quando a conta nao passa por parametros
    # sorteados (custo e peso).
    bottleneck: str | None = None

    @property
    def ratio(self) -> float:
        """capacidade / exigencia, ou nan quando o teste nao tem veredito."""
        if self.capacity is None or self.demand is None or not self.demand > 0:
            return math.nan
        return self.capacity / self.demand


@dataclass(frozen=True)
class Design:
    robot: Robot
    library: dict[str, PartBase]
    scenario: Scenario
    mission: Mission
    base_dir: Path | None = None
    # Pasta do arquivo do cenario: a malha de uma varredura 3D e relativa a ela.
    scenario_dir: Path | None = None


def _compile(design: Design, robot: Robot) -> Compiled:
    return compile_robot(
        robot,
        design.library,
        design.scenario,
        base_dir=design.base_dir,
        scenario_dir=design.scenario_dir,
    )


def root_body(robot: Robot) -> str:
    children = {j.child for j in robot.joints}
    return next(b.name for b in robot.bodies if b.name not in children)


def with_payload(robot: Robot, mission: Mission) -> Robot:
    """O robo com a carga util da missao presa ao corpo raiz como massa pontual."""
    if mission.payload is None:
        return robot
    # model_construct: os valores ja estao em SI (o schema so aceita texto com unidade).
    body = Body.model_construct(
        name=PAYLOAD_BODY,
        geometry=Sphere.model_construct(shape="sphere", radius=0.005),
        pose=Pose.model_construct(xyz=mission.payload.position, rpy=(0.0, 0.0, 0.0)),
        material=None,
        mass=mission.payload.mass,
    )
    joint = Joint.model_construct(
        name=f"{PAYLOAD_BODY}_fixa",
        type="fixed",
        parent=root_body(robot),
        child=PAYLOAD_BODY,
        pose=Pose.model_construct(xyz=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0)),
        axis=(0.0, 0.0, 1.0),
    )
    return robot.model_copy(
        update={"bodies": [*robot.bodies, body], "joints": [*robot.joints, joint]}
    )


# Distancia ao eixo de giro (m) ate a qual um corpo soldado conta como "no eixo"
# (cubo de roda). Bem abaixo de qualquer meia barra de elo.
_ON_AXIS = 0.001


def wheelless_reason(robot: Robot, library: dict[str, PartBase]) -> str | None:
    """Por que os modelos de veiculo (analytic/vehicle.py, sim/incline.py) nao valem
    para este robo, ou None quando ele pode ser um veiculo com rodas.

    O criterio e positivo, pela estrutura: base presa ao mundo, ou nenhuma junta
    acionada que possa ser uma roda. Uma junta acionada NAO e roda quando o corpo
    que ela gira e um elo de perna ou de braco: tem outra junta movel abaixo dele,
    ou carrega um corpo soldado fora do eixo de giro (a barra do elo; um cubo de
    roda soldado no eixo nao conta). Tambem nao e roda quando o corpo e uma caixa,
    ou um cilindro que nao gira em torno do proprio eixo (o eixo do cilindro e o
    z do corpo). Robo com ao menos uma roda segue pelo caminho de veiculo, com os
    erros de sempre se estiver malformado.
    """
    if robot.base == "fixed":
        return "A base deste robô é presa ao mundo: ele não se desloca."
    bodies = {b.name: b for b in robot.bodies}
    joints = {j.name: j for j in robot.joints}
    below: dict[str, list[Joint]] = {}
    for j in robot.joints:
        below.setdefault(j.parent, []).append(j)
    driven = [
        joints[m.drives_joint]
        for m in robot.mounts
        if m.drives_joint in joints and m.part in library
    ]
    if not driven:
        return None

    def is_link(joint: Joint) -> bool:
        """O corpo girado carrega junta movel ou massa soldada fora do eixo."""
        hub = bodies[joint.child]
        axis = rotation_from_rpy(hub.pose.rpy) @ np.array(joint.axis, dtype=float)
        axis /= np.linalg.norm(axis)
        pending = list(below.get(hub.name, []))
        while pending:
            j = pending.pop()
            if j.type != "fixed":
                return True
            offset = np.array(bodies[j.child].pose.xyz) - np.array(hub.pose.xyz)
            if np.linalg.norm(offset - (offset @ axis) * axis) > _ON_AXIS:
                return True
            pending.extend(below.get(j.child, []))
        return False

    def may_be_wheel(joint: Joint) -> bool:
        if joint.type != "hinge" or is_link(joint):
            return False
        g = bodies[joint.child].geometry
        if isinstance(g, Box):
            return False
        if isinstance(g, Cylinder):
            x, y, z = joint.axis
            return math.hypot(x, y) <= 1e-6 * abs(z)
        return True

    if any(may_be_wheel(j) for j in driven):
        return None
    return "Nenhuma junta acionada deste robô é uma roda: ele não anda sobre rodas."


_BROWNOUT_REASON = (
    "O robô ainda não descreve o microcontrolador nem o regulador que o alimenta. "
    "O teste entra quando essas duas peças forem escolhidas."
)
_STRUCTURE_REASON = "Depende da análise por elementos finitos, que entra na Fase 8."


def _evaluate_wheelless(design: Design, why: str) -> tuple[dict[str, Metric], Bom]:
    """Robo sem rodas, com roda fora do chao ou sem dois eixos com motor: so custo e
    peso tem conta. Os outros testes saem sem veredito, com o motivo; nenhum numero de
    veiculo e mostrado."""
    mission, library = design.mission, design.library
    robot = with_payload(design.robot, mission)
    compiled = _compile(design, robot)
    reason = (
        f"{why} A conta deste teste usa o modelo analítico de veículo com rodas em dois "
        "eixos, que não vale aqui. Use a simulação completa para avaliar."
    )
    out = {test_id: Metric(reason=reason) for test_id, _ in TESTS}
    out["manipulacao"] = Metric(
        reason=(
            "Alcance, carga nas juntas e força de aperto ainda não têm conta analítica nos "
            "vereditos. Use a simulação completa para avaliar."
        )
    )
    out["eletrico.brownout_mcu"] = Metric(unit="V", reason=_BROWNOUT_REASON)
    out["estrutural.tensao"] = Metric(reason=_STRUCTURE_REASON)
    bom = bill_of_materials(design.robot, library)
    out["custo"] = _cost(bom, mission)
    # Massa total do modelo compilado (estrutura mais pecas montadas), sem dinamica.
    root = mujoco.mj_name2id(compiled.model, mujoco.mjtObj.mjOBJ_BODY, compiled.root_body)
    payload = mission.payload.mass if mission.payload else 0.0
    out["peso"] = _weight(bom, float(compiled.model.body_subtreemass[root]) - payload, mission)
    return out, bom


def _deg(x: float) -> float:
    return math.degrees(x)


def _n(x: float, digits: int) -> str:
    """Numero para os textos do relatorio, com virgula decimal."""
    return f"{x:.{digits}f}".replace(".", ",")


# Motivo de parada de analytic.vehicle.autonomy, por extenso.
_ENDED_BY = {
    "fim da carga": "o fim da carga",
    "barramento abaixo do minimo": "o barramento cair abaixo da tensão mínima",
    "limite de corrente do driver": "o driver limitar a corrente",
    "motor nao vence a carga": "o motor deixar de vencer a carga",
    "sem tracao": "as rodas patinarem sem subir",
    "tombamento": "o robô tombar",
}
_VOC_NOTE = {
    "curva": "Tensão em aberto da bateria pela curva de descarga da peça.",
    "linear": (
        "Sem curva de descarga: a tensão em aberto da bateria cai em linha reta da carga "
        "completa até o corte. Uma bateria real segura a tensão por mais tempo."
    ),
    "constante": "Sem curva de descarga: tensão em aberto da bateria constante no valor nominal.",
}
_REASON = {
    "limite de corrente do driver": "o driver limita a corrente antes",
    "motor nao vence a carga": "o motor não vence a carga",
    "sem tracao": "falta atrito, e as rodas patinam sem subir",
    "tombamento": "o centro de massa sai de entre os eixos e o robô tomba",
}


def evaluate(design: Design) -> tuple[dict[str, Metric], Bom]:
    mission, library = design.mission, design.library
    why = wheelless_reason(design.robot, library)
    if why is not None:
        return _evaluate_wheelless(design, why)
    robot = with_payload(design.robot, mission)
    compiled = _compile(design, robot)
    try:
        case = vehicle_case(compiled)
    except (NotTwoAxles, WheelOffGround) as exc:
        text = str(exc)
        return _evaluate_wheelless(design, f"{text[0].upper()}{text[1:]}.")
    motor = compiled.motors[0].part
    driver = compiled.motors[0].driver_part
    battery = battery_model(compiled.battery)
    k = derive_motor_constants(motor)
    slope = mission.slope
    n = case.motors_front + case.motors_rear
    payload = mission.payload.mass if mission.payload else 0.0
    out: dict[str, Metric] = {}

    # Locomocao -----------------------------------------------------------
    lim = max_incline(case)
    torque_txt = (
        "sobra torque"
        if lim.torque_angle >= math.pi / 2 - 1e-9
        else f"torque {_n(_deg(lim.torque_angle), 1)}°"
    )
    out["locomocao.inclinacao_maxima"] = Metric(
        unit="°",
        capacity=_deg(lim.angle),
        demand=_deg(mission.min_max_incline) if mission.min_max_incline else None,
        explanation=(
            f"Sobe até {_n(_deg(lim.angle), 1)}°, limitado por {_BINDING[lim.binding]}. Limites "
            f"isolados: tração {_n(_deg(lim.traction_angle), 1)}°, {torque_txt}, "
            f"tombamento {_n(_deg(lim.tipping_angle), 1)}°."
        ),
    )

    c = cruise(case, slope)
    available, needed, axle = axle_slip_ratio(case, slope)
    speed_notes = ["Sem resistência ao rolamento: a velocidade real é um pouco menor."]
    if c.feasible and needed > 0 and available < needed:
        speed_notes.append(
            f"O eixo {axle} patina nesta inclinação: a conta supõe rodas sem patinar e a "
            "velocidade real é menor (na simulação, até 5% menor nos casos testados)."
        )
    out["locomocao.velocidade"] = Metric(
        unit="m/s",
        capacity=c.speed,
        demand=mission.min_speed,
        explanation=(
            f"A {_n(_deg(slope), 1)}° com comando máximo: {_n(c.speed, 2)} m/s, "
            f"{_n(c.motor_current, 2)} A por motor, barramento em {_n(c.bus_voltage, 2)} V."
            if c.feasible
            else f"Não sobe {_n(_deg(slope), 1)}°: {_REASON[c.reason]}."
        ),
        notes=tuple(speed_notes),
    )

    if needed > 0:
        out["locomocao.patinagem"] = Metric(
            unit="N",
            capacity=available,
            demand=needed,
            explanation=(
                f"A {_n(_deg(slope), 1)}°, o eixo {axle} precisa transmitir {_n(needed, 2)} N e "
                f"tem {_n(available, 2)} N de atrito disponível. Abaixo disso as rodas desse eixo "
                "patinam, mesmo que o robô continue subindo pelo outro eixo."
            ),
        )
    else:
        out["locomocao.patinagem"] = Metric(
            unit="N",
            reason=(
                "Em piso plano e velocidade constante não há força de tração a transmitir; "
                "informe uma inclinação de trabalho."
            ),
        )

    # Estabilidade --------------------------------------------------------
    h = case.com_height
    directions = {
        "de frente para a subida": math.atan2(case.com_from_rear, h),
        "de frente para a descida": math.atan2(case.wheelbase - case.com_from_rear, h),
        "de lado": math.atan2(lateral_support(compiled), h),
    }
    worst = min(directions, key=directions.get)
    required = max(slope, mission.min_max_incline or 0.0)
    out["estabilidade.tombamento"] = Metric(
        unit="°",
        capacity=_deg(directions[worst]),
        demand=_deg(required) if required > 0 else None,
        explanation=(
            "Ângulo estático de tombamento: "
            + ", ".join(f"{_n(_deg(a), 1)}° {name}" for name, a in directions.items())
            + f". Centro de massa a {_n(h * 1000, 0)} mm do chão, "
            f"{_n(case.com_from_rear * 1000, 0)} mm à frente do eixo traseiro "
            f"(entre-eixos {_n(case.wheelbase * 1000, 0)} mm)."
        ),
        notes=(
            "Estática, parado ou em velocidade constante: aceleração e frenagem reduzem a "
            "margem. Só a direção de frente para a subida foi conferida na simulação.",
        ),
    )

    out["manipulacao"] = Metric(
        reason=(
            "Este robô não tem garra nem braço. Força de aperto, carga nas juntas e alcance "
            "entram com o exemplo do braço robótico."
        )
    )

    # Energia -------------------------------------------------------------
    floor = max(
        battery.cutoff_voltage,
        driver.supply_voltage_min.si,
        driver.undervoltage_shutdown.si if driver.undervoltage_shutdown else 0.0,
    )
    a = autonomy(
        case, slope, capacity=battery.capacity, voc_of_fraction=battery.voc, min_bus_voltage=floor
    )
    energy_notes = [
        _VOC_NOTE[battery.voc_model],
        "Não inclui o consumo dos eletrônicos fixos (o robô ainda não descreve "
        "microcontrolador nem sensores).",
    ]
    if slope < math.radians(2):
        energy_notes.append(
            "Em piso quase plano a única carga modelada é o atrito interno do motor; sem "
            "resistência ao rolamento, a autonomia real é menor."
        )
    energy_text = (
        f"Subindo {_n(_deg(slope), 1)}° sem parar, com comando máximo: {_n(a.time / 60, 0)} min e "
        f"{_n(a.distance, 0)} m, até {_ENDED_BY.get(a.ended_by, a.ended_by)}."
        if c.feasible
        else f"Não sobe {_n(_deg(slope), 1)}°: {_REASON[c.reason]}."
    )
    if math.isnan(a.time):
        idle = Metric(
            reason=(
                "O modelo não prevê consumo nenhum neste piso (sem atrito interno no motor, "
                "sem rampa): não há autonomia a calcular."
            )
        )
        out["energia.autonomia_tempo"] = replace(idle, unit="min")
        out["energia.autonomia_distancia"] = replace(idle, unit="m")
    else:
        out["energia.autonomia_tempo"] = Metric(
            unit="min",
            capacity=a.time / 60,
            demand=mission.min_autonomy_time / 60 if mission.min_autonomy_time else None,
            explanation=energy_text,
            notes=tuple(energy_notes),
        )
        out["energia.autonomia_distancia"] = Metric(
            unit="m",
            capacity=a.distance,
            demand=mission.min_autonomy_distance,
            explanation=energy_text,
            notes=tuple(energy_notes),
        )

    # Termico -------------------------------------------------------------
    where = f"Subindo {_n(_deg(slope), 1)}° em regime"
    if motor.max_continuous_torque is None:
        out["termico.motor_carga_continua"] = Metric(
            unit="N·m", reason=f"A peça {motor.id} não informa torque máximo em carga contínua."
        )
    elif not c.wheel_torque > 0:
        out["termico.motor_carga_continua"] = Metric(
            unit="N·m",
            capacity=motor.max_continuous_torque.si,
            reason="Sem carga modelada em piso plano; informe uma inclinação de trabalho.",
        )
    else:
        out["termico.motor_carga_continua"] = Metric(
            unit="N·m",
            capacity=motor.max_continuous_torque.si,
            demand=c.wheel_torque,
            explanation=(
                f"{where}, cada motor entrega {_n(c.wheel_torque, 3)} N·m; o fabricante recomenda "
                f"até {_n(motor.max_continuous_torque.si, 3)} N·m em carga contínua."
            ),
        )

    rth, t_max = motor.thermal_resistance_winding_ambient, motor.max_winding_temperature
    if rth is None or t_max is None:
        out["termico.enrolamento"] = Metric(
            unit="K",
            reason=(
                f"A peça {motor.id} não tem resistência térmica nem temperatura máxima do "
                "enrolamento. O aquecimento não é simulado até esses valores serem medidos."
            ),
        )
    else:
        ambient = design.scenario.ambient_temperature
        # Coeficiente do cobre referido a temperatura ambiente (power/thermal.py).
        alpha = COPPER_ALPHA_20C / (1 + COPPER_ALPHA_20C * (ambient - _T20_K))
        rise = winding_rise(k.resistance, rth.si, c.motor_current, alpha)
        out["termico.enrolamento"] = Metric(
            unit="K",
            capacity=t_max.si - ambient,
            demand=rise,
            explanation=(
                f"{where}, o enrolamento estabiliza {_n(rise, 0)} K acima do ambiente; o limite "
                f"deixa {_n(t_max.si - ambient, 0)} K."
            ),
        )

    out["termico.driver_corrente_continua"] = Metric(
        unit="A",
        capacity=driver.continuous_current.si,
        demand=c.motor_current,
        explanation=(
            f"{where}, cada canal conduz {_n(c.motor_current, 2)} A; o driver suporta "
            f"{_n(driver.continuous_current.si, 1)} A contínuos por canal."
        ),
    )

    if not c.feasible:
        # Sem regime de subida, a carga calculada e so o minimo que o motor teria que
        # vencer: se ja passa do limite, nao passa; se cabe nele, nao prova nada.
        for test_id in (
            "termico.motor_carga_continua",
            "termico.enrolamento",
            "termico.driver_corrente_continua",
        ):
            metric = out[test_id]
            if metric.ratio >= 1:
                out[test_id] = Metric(
                    unit=metric.unit,
                    capacity=metric.capacity,
                    reason=(
                        f"O robô não sobe {_n(_deg(slope), 1)}° ({_REASON[c.reason]}): não há "
                        "subida em regime para avaliar."
                    ),
                )

    # Eletrico ------------------------------------------------------------
    full = stall(case)
    out["eletrico.pico_bateria"] = Metric(
        unit="A",
        capacity=battery.max_discharge_current,
        demand=full.battery_current,
        explanation=(
            f"Com os {n} motores travados e bateria cheia, a bateria entrega "
            f"{_n(full.battery_current, 1)} A; o limite de descarga é "
            f"{_n(battery.max_discharge_current, 0)} A."
        ),
    )
    out["eletrico.pico_driver"] = Metric(
        unit="A",
        capacity=case.current_limit,
        demand=full.unlimited_current,
        explanation=(
            f"Motor travado com bateria cheia pede {_n(full.unlimited_current, 2)} A; o driver "
            f"limita em {_n(case.current_limit, 0)} A por canal."
        ),
    )
    low = stall(case, voc=battery.voc(1.0))
    threshold = max(
        driver.supply_voltage_min.si,
        driver.undervoltage_shutdown.si if driver.undervoltage_shutdown else 0.0,
    )
    out["eletrico.subtensao_driver"] = Metric(
        unit="V",
        capacity=low.bus_voltage,
        demand=threshold,
        explanation=(
            f"Pior caso: {n} motores travados com a bateria no fim da carga. O barramento cai "
            f"para {_n(low.bus_voltage, 2)} V; o driver precisa de {_n(threshold, 1)} V."
        ),
    )
    out["eletrico.brownout_mcu"] = Metric(unit="V", reason=_BROWNOUT_REASON)

    out["estrutural.tensao"] = Metric(reason=_STRUCTURE_REASON)

    # Custo e peso --------------------------------------------------------
    bom = bill_of_materials(design.robot, library)
    out["custo"] = _cost(bom, mission)
    out["peso"] = _weight(bom, case.mass - payload, mission)
    return out, bom


def _weight(bom: Bom, robot_mass: float, mission: Mission) -> Metric:
    heaviest = max(bom.lines, key=lambda line: (line.unit_mass or 0.0) * line.quantity)
    parts_heaviest = (heaviest.unit_mass or 0.0) * heaviest.quantity
    return Metric(
        unit="kg",
        capacity=mission.max_mass,
        demand=robot_mass,
        explanation=(
            f"O robô pesa {_n(robot_mass, 3)} kg sem a carga útil: "
            f"{_n(bom.structure_mass, 3)} kg de estrutura e {_n(bom.parts_mass, 3)} kg de peças."
        ),
        bottleneck=heaviest.part_id if parts_heaviest > bom.structure_mass else None,
    )


_BINDING = {"tracao": "tração", "torque": "torque", "tombamento": "tombamento"}


def _cost(bom: Bom, mission: Mission) -> Metric:
    notes = ["Só as peças da biblioteca: a estrutura (chassi, rodas, fixação) não tem preço."]
    if bom.unpriced:
        notes.append(f"Sem preço na biblioteca: {', '.join(bom.unpriced)}. O total é um piso.")
    if not bom.cost_by_currency:
        return Metric(reason="Nenhuma peça do robô tem preço na biblioteca.", notes=tuple(notes))
    if len(bom.cost_by_currency) > 1:
        totals = ", ".join(f"{_n(v, 2)} {c}" for c, v in bom.cost_by_currency.items())
        return Metric(
            reason=f"Preços em moedas diferentes ({totals}); a bancada não converte moeda.",
            notes=tuple(notes),
        )
    currency, total = next(iter(bom.cost_by_currency.items()))
    priciest = max(
        (line for line in bom.lines if line.offer),
        key=lambda line: line.offer.price * line.quantity,
    )
    text = f"As peças somam {_n(total, 2)} {currency}."
    if mission.budget is not None and mission.budget.currency != currency:
        return Metric(
            unit=currency,
            demand=total,
            reason=(
                f"{text} O orçamento está em {mission.budget.currency}; a bancada não "
                "converte moeda."
            ),
            notes=tuple(notes),
        )
    if mission.budget is not None and bom.unpriced and total <= mission.budget.value:
        # O total e um piso: se ele ja estoura o orcamento, nao passa; se cabe, nao se sabe.
        return Metric(
            unit=currency,
            demand=total,
            reason=(
                f"{text} Cabe no orçamento de {_n(mission.budget.value, 2)} {currency}, mas há "
                f"peça sem preço ({', '.join(bom.unpriced)}) e o total real é maior."
            ),
            notes=tuple(notes),
        )
    return Metric(
        unit=currency,
        capacity=mission.budget.value if mission.budget else None,
        demand=total,
        explanation=text,
        notes=tuple(notes),
        bottleneck=priciest.part_id,
    )
