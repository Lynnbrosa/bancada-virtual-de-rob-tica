"""Barramento: bateria, drivers e motores resolvidos juntos, num passo so.

Para cada motor i, com ciclo de trabalho d_i em [-1, 1] (PWM, sinal = sentido):

    tensao media no motor:   d_i * V_bus
    forca que sobra:         e_i = d_i * V_bus - Ke_i * w_i
    malha do motor:          e_i = Rt_i * I_i + Vd_i * sgn(I_i)
                             Rt_i = R_motor_i + R_driver_i
    corrente tirada da bateria por esse motor:  d_i * I_i
    bateria:                 V_bus = Voc - R_int * (I_fixa + soma_i d_i * I_i)

A corrente da bateria e d_i * I_i, e nao I_i, porque a ponte H em PWM se comporta
como um conversor abaixador: a corrente do motor so passa pela bateria durante a
fracao d_i do periodo; no resto circula pela ponte (Mohan, Undeland e Robbins,
"Power Electronics", cap. 7, conversor em ponte completa com PWM).

A queda Vd do driver (transistor bipolar, diodo) se opoe a corrente, e nao ao
comando: ela so gasta energia. Resolvendo a malha para I, com o limite do driver:

    I_i(e) = 0                                  se |e| <= Vd   (zona morta)
    I_i(e) = sgn(e) * (|e| - Vd) / Rt           se Vd < |e| <= Vd + Rt * I_lim
    I_i(e) = sgn(e) * I_lim                     acima disso    (driver no limite)

Existe uma solucao, e uma so. Com x = V_bus, a solucao e o zero de

    f(x) = x - Voc + R_int * (I_fixa + soma_i d_i * I_i(d_i * x - Ke_i * w_i))

Cada I_i(e) e continua e nunca decresce; logo d_i * I_i(d_i * x - ...) nunca
decresce em x (o sinal de d_i entra duas vezes), e f(x) cresce pelo menos tanto
quanto x: f(b) - f(a) >= b - a para b > a. Entao f e continua, vai de -inf a +inf
e cruza o zero exatamente uma vez. Vale para qualquer comando e velocidade, com
R_int >= 0, Rt > 0, Vd >= 0 e I_lim >= 0, que e o que as pecas dao.

f(x) e feita de trechos de reta, com ate 4 quebras por motor (e_i = +-Vd e
e_i = +-(Vd + Rt * I_lim)). Acha-se o par de quebras vizinhas que cerca o zero;
entre elas o regime de cada motor e fixo e o sistema e linear em V_bus:

    V_bus = [Voc - R_int * (I_fixa - soma_livres d_i * (Ke_i * w_i + Vd_i * s_i) / Rt_i
                            + soma_no_limite d_i * s_i * I_lim_i)]
            / [1 + R_int * soma_livres d_i^2 / Rt_i]          com s_i = sgn(e_i)

A versao anterior marcava quem estourava o limite e nunca desmarcava: com motores
empurrando e freando juntos, podia parar com um motor no limite sem que a tensao
final o pusesse la.

Perda da caixa de reducao. Kt / Ke e o rendimento da caixa com o motor empurrando
(power/motor.py). Quando a carga empurra o motor (I * w < 0), a potencia vai no
outro sentido e a perda tem que sair do lado da carga: o torque que a carga vence
por ampere e Ke / rendimento, e nao Ke * rendimento. A peca nao informa o rendimento
nesse sentido. HIPOTESE: e o mesmo do sentido direto, a convencao de rendimento
constante e simetrico (MathWorks, Simscape Driveline, "Model Gears with Losses",
adota a mesma no bloco Simple Gear). Entao

    |T| = Kt * |I|          motor empurra (I * w >= 0)
    |T| = Ke^2 / Kt * |I|   carga empurra (I * w < 0); no minimo Kt * |I|

e a energia fecha: a carga entrega |T * w| >= Ke * |w * I|, que e o que vira
eletricidade e calor no cobre e no driver, para qualquer Kt e Ke positivos. (Kt > Ke
daria rendimento maior que 1: ai fica Kt * |I|, que ja passa de Ke * |I|.)

O torque a mais, K_x * I com K_x = max(Ke^2 / Kt - Kt, 0), vai para a fisica de dois
jeitos. Com I = I_0 - Ke * w / Rt (I_0 e a corrente que o mesmo comando daria parado):
  - a parte -K_x * Ke * w / Rt entra no amortecimento, implicita e exata;
  - a parte K_x * I_0, se empurra no sentido do giro (freio regenerativo: a corrente
    inverte antes de a roda parar), entra no torque constante do passo;
  - se empurra contra o giro (o comando manda para um lado e a carga leva para o
    outro), entra como atrito seco da junta, `gear_friction` = K_x * |I_0|. Como
    torque ela mudaria de valor de um salto quando a roda para, e a roda tremeria.
    O atrito seco do MuJoCo e regularizado: perto da velocidade zero ele cede um
    pouco (milimetros por segundo num robo de 12 a 20 kg), e a perda da caixa ali sai
    menor que a calculada.

Hipotese: indutancia do motor desprezada (corrente em regime a cada passo).
Vale quando o passo de simulacao e bem maior que L / R do motor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Velocidade (rad/s no eixo de saida) abaixo da qual a roda conta como parada e a carga
# nao "empurra" o motor (convencao: uma volta em 17 horas). Sem isso, o ruido de
# arredondamento de uma roda parada (1e-17 rad/s) ligaria o atrito da caixa e seguraria
# a partida por um passo.
REST_SPEED = 1e-4


@dataclass(frozen=True)
class BusParams:
    """Parametros por motor (vetores de mesmo tamanho) e do barramento."""

    motor_resistance: np.ndarray  # ohm, ja corrigida pela temperatura
    kt: np.ndarray  # N*m/A
    ke: np.ndarray  # V*s/rad
    driver_resistance: np.ndarray  # ohm (0 se o driver informa queda de tensao)
    driver_voltage_drop: np.ndarray  # V (0 se o driver informa resistencia)
    driver_current_limit: np.ndarray  # A
    battery_resistance: float  # ohm
    fixed_current: float = 0.0  # A, consumo dos eletronicos


@dataclass(frozen=True)
class BusInputs:
    voc: float  # V, tensao em aberto da bateria agora
    duty: np.ndarray  # [-1, 1] por motor
    omega: np.ndarray  # rad/s no eixo de saida, por motor
    enabled: np.ndarray  # bool por motor; False = ponte desligada, motor solto


@dataclass(frozen=True)
class BusSolution:
    bus_voltage: float  # V
    battery_current: float  # A
    motor_current: np.ndarray  # A
    current_limited: np.ndarray  # bool
    # Torque do motor no eixo de saida (N*m): Kt * I, ou Ke^2 / Kt * I no freio
    # regenerativo. Os atritos secos (Kt * I0 e `gear_friction`) nao entram aqui: quem
    # os aplica e a fisica, e com a roda quase parada eles seguram so o que falta.
    em_torque: np.ndarray
    # Linearizacao em torno da velocidade atual:
    # em_torque = torque_at_rest - damping * w. A fisica soma -gear_friction * sgn(w).
    # A fisica integra o termo de amortecimento de forma implicita.
    torque_at_rest: np.ndarray
    damping: np.ndarray
    # Parte da perda da caixa que entra como atrito seco a somar na junta (N*m, >= 0).
    gear_friction: np.ndarray


def solve_bus(params: BusParams, inputs: BusInputs) -> BusSolution:
    d = np.clip(np.asarray(inputs.duty, dtype=float), -1.0, 1.0)
    w = np.asarray(inputs.omega, dtype=float)
    on = np.asarray(inputs.enabled, dtype=bool)
    d = np.where(on, d, 0.0)

    rt = params.motor_resistance + params.driver_resistance
    emf = params.ke * w
    drop = params.driver_voltage_drop
    r_int = params.battery_resistance
    i_lim = params.driver_current_limit
    top = drop + rt * i_lim  # |e| a partir do qual o driver esta no limite

    def piece(probe: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Regime de cada motor com V_bus = probe: (sentido, no limite, conduzindo)."""
        e = d * probe - emf
        clamped = on & (np.abs(e) > top)
        free = on & ~clamped & ((np.abs(e) > drop) | (drop == 0))
        return np.sign(e), clamped, free

    def solve_piece(side: np.ndarray, clamped: np.ndarray, free: np.ndarray) -> float:
        """A conta linear do cabecalho para um regime dado."""
        back = emf + drop * side
        num = inputs.voc - r_int * (
            params.fixed_current
            - np.sum(d[free] * back[free] / rt[free])
            + np.sum(d[clamped] * side[clamped] * i_lim[clamped])
        )
        return num / (1.0 + r_int * np.sum(d[free] ** 2 / rt[free]))

    # Atalho: o regime em Voc quase sempre e o da solucao. Se a tensao que ele da cai
    # no mesmo regime, ela e um zero de f, e o zero e unico. Senao, procura o trecho.
    regime = piece(inputs.voc)
    v_bus = solve_piece(*regime)
    if not all(np.array_equal(a, b) for a, b in zip(regime, piece(v_bus), strict=True)):
        regime = piece(_probe(params, inputs.voc, d[on], rt[on], emf[on], on))
        v_bus = solve_piece(*regime)
    side, clamped, free = regime
    current = np.where(free, (d * v_bus - emf - drop * side) / rt, 0.0)
    current = np.where(clamped, side * i_lim, current)

    battery_current = params.fixed_current + float(np.sum(d * current))
    damping = np.where(free, params.kt * params.ke / rt, 0.0)
    motor_torque = params.kt * current
    torque_at_rest = np.where(free, motor_torque + damping * w, motor_torque)

    # Carga empurrando o motor: a perda da caixa (cabecalho).
    driven = (current * w < 0) & (np.abs(w) > REST_SPEED)
    extra = np.where(driven, np.maximum(params.ke**2 / params.kt - params.kt, 0.0), 0.0)
    rest_current = np.where(free, current + params.ke * w / rt, current)
    with_motion = rest_current * w >= 0
    damping = damping + np.where(free, extra * params.ke / rt, 0.0)
    torque_at_rest = torque_at_rest + np.where(with_motion, extra * rest_current, 0.0)
    gear_friction = np.where(with_motion, 0.0, extra * np.abs(rest_current))
    return BusSolution(
        bus_voltage=float(v_bus),
        battery_current=battery_current,
        motor_current=current,
        current_limited=clamped,
        em_torque=motor_torque + extra * current + gear_friction * np.sign(w),
        torque_at_rest=torque_at_rest,
        damping=damping,
        gear_friction=gear_friction,
    )


def _probe(
    params: BusParams,
    voc: float,
    d: np.ndarray,
    rt: np.ndarray,
    emf: np.ndarray,
    on: np.ndarray,
) -> float:
    """Uma tensao no mesmo trecho de reta que o zero de f (cabecalho). `d`, `rt` e
    `emf` sao so dos motores com a ponte ligada."""
    drop, i_lim = params.driver_voltage_drop[on], params.driver_current_limit[on]
    top = drop + rt * i_lim
    moving = d != 0
    levels = np.array([-top, -drop, drop, top])[:, moving]
    breaks = ((emf[moving] + levels) / d[moving]).ravel()
    breaks = breaks[np.isfinite(breaks)]
    e = d * breaks[:, None] - emf
    current = np.sign(e) * np.clip((np.abs(e) - drop) / rt, 0.0, i_lim)
    f = breaks - voc + params.battery_resistance * (params.fixed_current + current @ d)
    low = breaks[f <= 0].max(initial=-np.inf)
    high = breaks[f > 0].min(initial=np.inf)
    if np.isfinite(low) and np.isfinite(high):
        return (low + high) / 2
    if np.isfinite(low):
        return low + 1.0
    return high - 1.0 if np.isfinite(high) else 0.0
