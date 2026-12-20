"""Ponte H chaveada no ngspice, para conferir o modelo de regime de `bancada.power`.

O que `power.solve_bus` afirma (src/bancada/power/bus.py), para um motor:

    d * V_bus = (R_motor + R_driver) * I + Ke * w          (malha media do motor)
    V_bus     = Voc - R_int * (I_fixa + d * I)              (bateria)

E um modelo de valor medio: troca a onda PWM pela media dela. Este modulo monta
o circuito chaveado de verdade e mede a media, para ver se as duas contas batem.

Circuito (duty positivo; com duty negativo as pernas A e B trocam de papel):

    Vbat --Vib(0 V)-- Rint --+-- bus          Cbus e Ifixa de bus para o terra
                             |
              SHA (PWM) -----+----- SHB (aberta)
                   |                    |
                   a --Vim(0 V)-- Rm -- Lm -- Vemf -- b
                   |                    |
              SLA (PWM negado)      SLB (fechada)
                   |                    |
                  terra               terra

Hipoteses do circuito, e por que sao as do `solve_bus`:

1. `on_resistance` da peca e a soma lado alto + lado baixo (ver MotorDriver em
   src/bancada/parts/schema.py). Cada uma das quatro chaves leva a metade. No
   tempo ligado a corrente passa por SHA e SLB; no desligado, por SLA e SLB. Nos
   dois casos a malha ve R_motor + on_resistance, que e o Rt do `solve_bus`.
2. Decaimento lento: no tempo desligado o motor fica em curto pelas duas chaves
   de baixo. A tensao media no motor e entao d * V_bus. Com roda livre por
   diodo ou com a ponte aberta a media seria outra e a conta nao bateria.
3. Barramento firme: `solve_bus` usa um V_bus so, constante dentro do periodo do
   PWM, com a bateria vendo a corrente media d * I. Isso exige capacitor no
   barramento com R_int * C bem maior que o periodo. Sem capacitor a bateria ve
   a corrente inteira I durante o tempo ligado, e a media vira
       I = (d * (Voc - R_int * I_fixa) - Ke * w) / (Rt + d * R_int)
   (o termo d^2 * R_int do `solve_bus` vira d * R_int). `mean_current_without_bus_capacitor`
   da essa conta, e o teste mostra a diferenca.
4. Chaves ideais e bidirecionais, sem tempo morto. As duas chaves da perna que
   chaveia saem do mesmo sinal e do mesmo limiar: nunca conduzem juntas nem
   abrem juntas.

Com as chaves bidirecionais o circuito e linear por trechos, e a media da
malha do motor e exata para qualquer indutancia. O que sobra de erro vem da
ondulacao: a bateria ve a media da corrente so no tempo ligado, que difere da
media do periodo quando a corrente ondula. Por isso a indutancia do ensaio tem
que dar L / Rt de varios periodos.

Sinal: corrente do motor positiva de `a` para `b`, a mesma do `solve_bus`
(duty positivo e motor parado dao corrente positiva).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from bancada.circuit import ngspice
from bancada.circuit.netlist import (
    GROUND,
    Capacitor,
    Circuit,
    Component,
    CurrentSource,
    Inductor,
    Pulse,
    Resistor,
    Switch,
    SwitchModel,
    Transient,
    VoltageSource,
    to_spice,
)
from bancada.power import BusInputs, BusParams, solve_bus

# Resistencia da chave aberta. Com 12 V deixa passar 12 uA, desprezivel perto
# das correntes de motor; maior que isso so piora a convergencia do ngspice.
SWITCH_OFF_RESISTANCE = 1e6  # ohm
# Bordas do PWM, como fracao do periodo. O limiar das chaves fica no meio da
# borda, entao o duty efetivo e exato (ver `_pwm_source`).
EDGE_FRACTION = 1e-3


@dataclass(frozen=True)
class HBridgeCase:
    """Um ponto de operacao: os mesmos numeros que entram em `solve_bus`, mais o
    que so o circuito chaveado precisa (indutancia, PWM, capacitor)."""

    voc: float  # V, tensao em aberto da bateria
    battery_resistance: float  # ohm
    motor_resistance: float  # ohm
    ke: float  # V*s/rad
    omega: float  # rad/s
    driver_on_resistance: float  # ohm, lado alto + lado baixo (como na peca)
    duty: float  # [-1, 1]
    pwm_frequency: float  # Hz
    motor_inductance: float  # H
    bus_capacitance: float = 0.0  # F; 0 = sem capacitor de barramento
    fixed_current: float = 0.0  # A, consumo dos eletronicos


@dataclass(frozen=True)
class HBridgeMeans:
    motor_current: float  # A, media no tempo
    battery_current: float  # A, media no tempo
    bus_voltage: float  # V, media no tempo


def regime_reference(case: HBridgeCase) -> HBridgeMeans:
    """O que `power.solve_bus` da para o mesmo ponto (sem limite de corrente)."""
    one = np.ones(1)
    params = BusParams(
        motor_resistance=one * case.motor_resistance,
        kt=one * case.ke,  # nao entra na corrente; so no torque, que nao e usado aqui
        ke=one * case.ke,
        driver_resistance=one * case.driver_on_resistance,
        driver_voltage_drop=one * 0.0,
        driver_current_limit=one * math.inf,
        battery_resistance=case.battery_resistance,
        fixed_current=case.fixed_current,
    )
    inputs = BusInputs(
        voc=case.voc,
        duty=one * case.duty,
        omega=one * case.omega,
        enabled=np.ones(1, dtype=bool),
    )
    solution = solve_bus(params, inputs)
    return HBridgeMeans(
        motor_current=float(solution.motor_current[0]),
        battery_current=solution.battery_current,
        bus_voltage=solution.bus_voltage,
    )


def mean_current_without_bus_capacitor(case: HBridgeCase) -> float:
    """Corrente media do motor sem capacitor no barramento, com ondulacao pequena.

    No tempo ligado (fracao |d|) a bateria ve a corrente inteira do motor:
        V_bus_ligado = Voc - R_int * (I_fixa + |I|)
    Media da malha do motor (s = sinal do duty):
        s * |d| * V_bus_ligado = Rt * I + Ke * w
    Resolvendo para I (com s * |I| = I, que vale quando a corrente tem o sinal do duty):
        I = (d * (Voc - R_int * I_fixa) - Ke * w) / (Rt + |d| * R_int)
    """
    rt = case.motor_resistance + case.driver_on_resistance
    drive = case.duty * (case.voc - case.battery_resistance * case.fixed_current)
    return (drive - case.ke * case.omega) / (rt + abs(case.duty) * case.battery_resistance)


def _pwm_source(case: HBridgeCase) -> VoltageSource:
    """Fonte de controle de 0 a 1 V. As chaves trocam em 0,5 V, no meio da
    borda; com subida e descida iguais (tr), o tempo acima do limiar e
    width + tr. Para dar |d| * T exatos: width = |d| * T - tr."""
    period = 1.0 / case.pwm_frequency
    d = abs(case.duty)
    if d == 0.0:
        return VoltageSource("Vpwm", "pwm", GROUND, dc=0.0)
    if d == 1.0:
        return VoltageSource("Vpwm", "pwm", GROUND, dc=1.0)
    edge = EDGE_FRACTION * period
    width = d * period - edge
    if width <= 0 or width + 2 * edge >= period:
        raise ValueError(
            f"duty de {case.duty} perto demais de 0 ou de 1 para bordas de "
            f"{EDGE_FRACTION:g} do período; use 0, 1 ou um valor entre "
            f"{2 * EDGE_FRACTION:g} e {1 - 2 * EDGE_FRACTION:g}"
        )
    return VoltageSource(
        "Vpwm", "pwm", GROUND, pulse=Pulse(0.0, 1.0, 0.0, edge, edge, width, period)
    )


def simulation_window(
    case: HBridgeCase, settle_time_constants: float, average_periods: int
) -> tuple[float, float]:
    """(inicio da janela de media, fim da simulacao), em segundos, os dois em
    multiplos inteiros do periodo do PWM. O transitorio tem duas constantes de
    tempo: L / Rt (motor) e R_int * C (barramento); espera-se
    `settle_time_constants` vezes a soma das duas antes de medir."""
    period = 1.0 / case.pwm_frequency
    rt = case.motor_resistance + case.driver_on_resistance
    tau = case.motor_inductance / rt + case.battery_resistance * case.bus_capacitance
    # O 1e-9 evita que um arredondamento (294,0000001) custe um periodo a mais.
    settle_periods = math.ceil(settle_time_constants * tau / period - 1e-9)
    start = settle_periods * period
    return start, start + average_periods * period


def h_bridge_circuit(
    case: HBridgeCase,
    settle_time_constants: float = 10.0,
    average_periods: int = 20,
    steps_per_period: int = 200,
) -> Circuit:
    if not -1.0 <= case.duty <= 1.0:
        raise ValueError(f"duty fora de [-1, 1]: {case.duty}")
    if not (case.pwm_frequency > 0 and case.motor_inductance > 0):
        raise ValueError("frequência do PWM e indutância do motor têm que ser maiores que zero")
    # Perna que chaveia (pwm) e perna parada em baixo (fix).
    pwm_leg, fix_leg = ("a", "b") if case.duty >= 0 else ("b", "a")
    period = 1.0 / case.pwm_frequency
    _, stop = simulation_window(case, settle_time_constants, average_periods)

    components: list[Component] = [
        VoltageSource("Vbat", "batp", GROUND, dc=case.voc),
        # Amperimetro: i(Vib) e a corrente que a bateria entrega.
        VoltageSource("Vib", "batp", "batx", dc=0.0),
    ]
    if case.battery_resistance > 0:
        components.append(Resistor("Rint", "batx", "bus", case.battery_resistance))
    else:
        # Bateria ideal: outra fonte de 0 V no lugar da resistencia.
        components.append(VoltageSource("Vint", "batx", "bus", dc=0.0))
    if case.bus_capacitance > 0:
        components.append(Capacitor("Cbus", "bus", GROUND, case.bus_capacitance))
    if case.fixed_current != 0:
        components.append(CurrentSource("Ifix", "bus", GROUND, dc=case.fixed_current))
    components += [
        _pwm_source(case),
        VoltageSource("Von", "von", GROUND, dc=1.0),
        # As quatro chaves. Controle = v(+) - v(-), limiar 0,5 V.
        Switch("SH" + pwm_leg, "bus", pwm_leg, "pwm", GROUND, "chave"),  # fecha com PWM alto
        Switch("SL" + pwm_leg, pwm_leg, GROUND, "von", "pwm", "chave"),  # fecha com PWM baixo
        Switch("SH" + fix_leg, "bus", fix_leg, GROUND, "von", "chave"),  # sempre aberta
        Switch("SL" + fix_leg, fix_leg, GROUND, "von", GROUND, "chave"),  # sempre fechada
        # Amperimetro: i(Vim) e a corrente do motor, de a para b.
        VoltageSource("Vim", "a", "m1", dc=0.0),
        Resistor("Rm", "m1", "m2", case.motor_resistance),
        Inductor("Lm", "m2", "m3", case.motor_inductance),
        # Forca contraeletromotriz Ke * w: opoe-se a corrente de a para b quando w > 0.
        VoltageSource("Vemf", "m3", "b", dc=case.ke * case.omega),
    ]
    model = SwitchModel(
        name="chave",
        on_resistance=case.driver_on_resistance / 2.0,
        off_resistance=SWITCH_OFF_RESISTANCE,
        threshold=0.5,
    )
    step = period / steps_per_period
    return Circuit(
        title=f"ponte H, duty {case.duty:g}, {case.pwm_frequency:g} Hz",
        components=tuple(components),
        models=(model,),
        analyses=(Transient(step=step, stop=stop, max_step=step),),
        saves=("i(Vim)", "i(Vib)", "v(bus)"),
    )


def simulate_h_bridge(
    case: HBridgeCase,
    settings: ngspice.NgspiceSettings | None = None,
    settle_time_constants: float = 10.0,
    average_periods: int = 20,
    steps_per_period: int = 200,
) -> HBridgeMeans:
    """Roda a ponte no ngspice e devolve as medias no tempo, sobre
    `average_periods` periodos inteiros depois do transitorio."""
    circuit = h_bridge_circuit(case, settle_time_constants, average_periods, steps_per_period)
    result = ngspice.run(to_spice(circuit), settings)
    plot = result.plot("transient")
    time = plot.vector("time")
    start, stop = simulation_window(case, settle_time_constants, average_periods)
    # O ultimo ponto do ngspice pode ficar um arredondamento antes do fim pedido.
    stop = min(stop, float(time[-1]))
    return HBridgeMeans(
        motor_current=ngspice.mean_over_window(time, plot.vector("i(Vim)"), start, stop),
        battery_current=ngspice.mean_over_window(time, plot.vector("i(Vib)"), start, stop),
        bus_voltage=ngspice.mean_over_window(time, plot.vector("v(bus)"), start, stop),
    )
