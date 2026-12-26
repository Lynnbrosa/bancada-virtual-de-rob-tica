"""Simulacao em lote: N mundos do mesmo robo em paralelo, com o acoplamento
eletromecanico (ARCHITECTURE.md, secoes 6 e 7).

Para que serve: Monte Carlo grande, otimizacao e aprendizado por reforco. O que
vira numero de relatorio e reconferido na referencia (sim/run.py, MuJoCo em CPU,
float64).

Dois motores de fisica, mesma API:

- "warp": MuJoCo Warp. Em GPU (device "cuda:0") a fisica roda em float32 e os
  passos entre duas leituras sao gravados num grafo CUDA (um lancamento por
  chamada de `step`, em vez de centenas de lancamentos de kernel por passo).
- "mujoco": um MjModel e um MjData nativos por mundo, em threads (o MuJoCo solta
  o GIL dentro de mj_step). Float64, mesmo solver da referencia. E o caminho de
  CPU quando nao ha GPU e a ponte de teste entre a referencia e a GPU.

A parte eletrica (bateria, drivers, motores, termico) e a mesma conta de
power/bus.py, power/battery.py e power/thermal.py, escrita duas vezes em forma
vetorizada: em numpy (mundos x motores, usada pelo motor "mujoco") e num kernel
Warp (usada pelo motor "warp"). As duas rodam em float64; so a fisica da GPU e
float32. tests/test_batch_power.py confere as duas contra power.solve_bus.

Como em sim/run.py, o torque do motor vai para a fisica em duas partes: a parte
constante como comando do atuador e a parte proporcional a velocidade (forca
contraeletromotriz) como amortecimento da junta, que o integrador implicitfast
trata de forma implicita. A perda da caixa com a carga empurrando o motor soma no
atrito seco da junta (power/bus.py). Por isso a interface nao e o `step(joint_torque)` da
secao 5: o acoplamento mora dentro do passo do lote.

Parametros por mundo (`WorldParams`): constantes eletricas ja derivadas e os
campos do modelo MuJoCo que mudam de mundo para mundo (massa, inercia, atrito).
`WorldParams.from_compiled` monta isso a partir de uma lista de robos
compilados, um por mundo: e o caminho exato para o Monte Carlo sobre as pecas
(verdict/sampling.py), porque cada mundo e o mesmo objeto que a referencia
simularia.

Limites declarados:
- um unico robo com raiz livre, uma bateria, motores DC (o que compile_robot
  aceita hoje);
- todos os mundos tem a mesma estrutura (mesmos corpos, juntas e geometrias);
  cota que muda a geometria (raio de roda) nao entra em lote;
- a curva de tensao em aberto da bateria e a temperatura ambiente sao as do
  mundo nominal;
- o controlador nao recebe `observe(t, v, i)` como em sim/run.py: ele le o
  estado do lote a cada chamada.
"""

from __future__ import annotations

import concurrent.futures
import copy
import dataclasses
import itertools
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import mujoco
import numpy as np

from bancada.power.battery import battery_model
from bancada.power.bus import REST_SPEED
from bancada.power.motor import derive_motor_constants
from bancada.power.thermal import COPPER_ALPHA_20C
from bancada.robot.compile import Compiled
from bancada.scenario.schema import Water, Wind

try:  # dependencia opcional: sem ela so existe o motor "mujoco"
    import mujoco_warp as mjw
    import warp as wp
except ImportError:  # pragma: no cover - depende do ambiente
    mjw = None
    wp = None

# 20 degC em kelvin: temperatura de referencia do coeficiente do cobre (IEC 60028).
T20_K = 293.15

# Campos do MjModel que podem mudar de mundo para mundo. De body_subtreemass em
# diante sao constantes derivadas da massa (mj_setConst), que tem que acompanhar.
# Os tres ultimos so valem no motor "mujoco": o modelo do MuJoCo Warp 4.2.0 nao
# tem dof_M0 nem dof_length, e guarda bvh_aabb em outro formato (a caixa
# envolvente do corpo, que difere de decimos de milimetro entre mundos e nao
# entra na colisao de primitivas contra plano).
# Fica de fora `stat.meaninertia` (um escalar do modelo, que so escala o criterio
# de parada do solver): no motor "warp" vale o do mundo nominal.
MODEL_FIELDS = (
    "geom_friction",
    "body_mass",
    "body_inertia",
    "body_ipos",
    "body_iquat",
    "dof_frictionloss",
    "dof_armature",
    "body_subtreemass",
    "body_invweight0",
    "dof_invweight0",
    "actuator_acc0",
    "dof_M0",
    "dof_length",
    "bvh_aabb",
)
MUJOCO_ONLY_FIELDS = ("dof_M0", "dof_length", "bvh_aabb")
# Campos que podem diferir sem importar: o amortecimento das juntas acionadas e
# reescrito a cada passo.
_IGNORED_FIELDS = ("dof_damping",)

FLAG_UNDERVOLTAGE = 1
FLAG_CURRENT_LIMITED = 2
FLAG_OVER_DISCHARGE = 4


def not_simulated(compiled: Compiled) -> list[str]:
    """O que este robo ou cenario tem e o lote nao calcula (a simulacao de sim/run.py sim).
    Correr assim daria um numero errado com cara de certo, entao o lote recusa."""
    world = compiled.scenario.world
    missing = []
    if any(b.propeller is not None for b in compiled.robot.bodies):
        missing.append("hélice")
    if compiled.robot.tracks:
        missing.append("esteira")
    if isinstance(world, Water) or getattr(world, "water", None) is not None:
        missing.append("água")
    if isinstance(world, Wind) or getattr(world, "wind", None) is not None:
        missing.append("vento")
    return missing


class BatchError(ValueError):
    pass


@dataclass(frozen=True)
class WorldParams:
    """Parametros de N mundos. Vetores (N,) por mundo e (N, motores) por motor, em SI."""

    motor_resistance: np.ndarray  # ohm, na temperatura de referencia
    kt: np.ndarray  # N*m/A
    ke: np.ndarray  # V*s/rad
    driver_resistance: np.ndarray  # ohm
    driver_voltage_drop: np.ndarray  # V
    driver_current_limit: np.ndarray  # A
    driver_undervoltage: np.ndarray  # V; -inf = sem protecao
    thermal_resistance: np.ndarray  # K/W; nan = motor sem dados termicos
    thermal_capacitance: np.ndarray  # J/K; nan = motor sem dados termicos
    battery_resistance: np.ndarray  # ohm
    battery_capacity: np.ndarray  # C
    battery_max_discharge: np.ndarray  # A
    fixed_current: np.ndarray  # A, consumo dos eletronicos
    # Curva de tensao em aberto (fracao de carga consumida -> V) e ambiente: comuns.
    curve_x: np.ndarray
    curve_v: np.ndarray
    ambient: float  # K
    # Campos do modelo MuJoCo por mundo: nome -> vetor (N, ...). So os de MODEL_FIELDS.
    model_fields: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n_worlds(self) -> int:
        return self.motor_resistance.shape[0]

    @property
    def n_motors(self) -> int:
        return self.motor_resistance.shape[1]

    @classmethod
    def from_compiled(
        cls, compiled: Sequence[Compiled], *, fixed_current: float = 0.0
    ) -> WorldParams:
        """Um mundo por robo compilado. O primeiro e o nominal: da a estrutura, a
        curva da bateria e a temperatura ambiente."""
        if not compiled:
            raise BatchError("o lote precisa de pelo menos um mundo")
        nominal = compiled[0]
        rows = [_electrical(c) for c in compiled]
        stacked = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
        battery = battery_model(nominal.battery)
        fields = {}
        for name in MODEL_FIELDS:
            fields[name] = np.stack([np.array(getattr(c.model, name)) for c in compiled])
        for c in compiled[1:]:
            _check_same_structure(nominal.model, c.model)
        return cls(
            fixed_current=np.full(len(compiled), float(fixed_current)),
            curve_x=np.array(battery.curve_x),
            curve_v=np.array(battery.curve_v),
            ambient=float(nominal.scenario.ambient_temperature),
            model_fields=fields,
            **stacked,
        )

    @classmethod
    def nominal(
        cls, compiled: Compiled, n_worlds: int, *, fixed_current: float = 0.0
    ) -> WorldParams:
        """N mundos identicos ao robo compilado."""
        one = cls.from_compiled([compiled], fixed_current=fixed_current)
        return one.take(np.zeros(n_worlds, dtype=int))

    def take(self, index: np.ndarray) -> WorldParams:
        """Os mundos de indices `index` (com repeticao, se houver)."""
        index = np.asarray(index, dtype=int)
        changes = {}
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            if f.name in ("curve_x", "curve_v", "ambient"):
                continue
            if f.name == "model_fields":
                changes[f.name] = {k: v[index] for k, v in value.items()}
            else:
                changes[f.name] = value[index]
        return dataclasses.replace(self, **changes)

    def with_friction(self, friction: np.ndarray) -> WorldParams:
        """Coeficiente de atrito de deslizamento por mundo, (N,). Vale para todas
        as geometrias: o MuJoCo usa o maior entre os dois corpos em contato, entao
        mudar so o chao nao teria efeito."""
        mu = np.asarray(friction, dtype=float)
        if mu.shape != (self.n_worlds,):
            raise BatchError("atrito: esperado um valor por mundo")
        geom_friction = self.model_fields["geom_friction"].copy()
        geom_friction[:, :, 0] = mu[:, None]
        return dataclasses.replace(
            self, model_fields={**self.model_fields, "geom_friction": geom_friction}
        )

    def with_root_mass_scale(self, compiled: Compiled, scale: np.ndarray) -> WorldParams:
        """Multiplica massa e inercia do corpo raiz por `scale` (N,): a mesma forma
        com outra densidade. As constantes derivadas da massa sao recalculadas pelo
        MuJoCo (mj_setConst) em CPU, mundo a mundo. A referencia equivalente e o
        mesmo MjModel alterado do mesmo jeito (ver `reference_model`)."""
        scale = np.asarray(scale, dtype=float)
        if scale.shape != (self.n_worlds,):
            raise BatchError("massa: esperado um fator por mundo")
        root = mujoco.mj_name2id(compiled.model, mujoco.mjtObj.mjOBJ_BODY, compiled.root_body)
        fields = {k: v.copy() for k, v in self.model_fields.items()}
        for w in range(self.n_worlds):
            model = copy.copy(compiled.model)
            for name in MODEL_FIELDS:
                getattr(model, name)[...] = fields[name][w]
            model.body_mass[root] *= scale[w]
            model.body_inertia[root] *= scale[w]
            mujoco.mj_setConst(model, mujoco.MjData(model))
            for name in MODEL_FIELDS:
                fields[name][w] = getattr(model, name)
        return dataclasses.replace(self, model_fields=fields)

    def reference_model(self, compiled: Compiled, world: int) -> mujoco.MjModel:
        """MjModel de CPU com os campos do mundo `world` (para reconferir um mundo
        na referencia). So cobre os campos do modelo; a parte eletrica da referencia
        vem das pecas."""
        model = copy.copy(compiled.model)
        for name in MODEL_FIELDS:
            getattr(model, name)[...] = self.model_fields[name][world]
        return model


def _electrical(c: Compiled) -> dict[str, np.ndarray]:
    """As constantes eletricas de um robo compilado, como sim/run.py as monta."""
    consts = [derive_motor_constants(m.part) for m in c.motors]
    drivers = [m.driver_part for m in c.motors]
    battery = battery_model(c.battery)

    def thermal(name: str) -> np.ndarray:
        values = []
        for m in c.motors:
            rth, cth = m.part.thermal_resistance_winding_ambient, m.part.thermal_capacitance
            both = rth is not None and cth is not None
            values.append(getattr(m.part, name).si if both else np.nan)
        return np.array(values)

    return {
        "motor_resistance": np.array([k.resistance for k in consts]),
        "kt": np.array([k.kt for k in consts]),
        "ke": np.array([k.ke for k in consts]),
        "driver_resistance": np.array(
            [d.on_resistance.si if d.on_resistance else 0.0 for d in drivers]
        ),
        "driver_voltage_drop": np.array(
            [d.voltage_drop.si if d.voltage_drop else 0.0 for d in drivers]
        ),
        "driver_current_limit": np.array([d.peak_current.si for d in drivers]),
        "driver_undervoltage": np.array(
            [d.undervoltage_shutdown.si if d.undervoltage_shutdown else -np.inf for d in drivers]
        ),
        "thermal_resistance": thermal("thermal_resistance_winding_ambient"),
        "thermal_capacitance": thermal("thermal_capacitance"),
        "battery_resistance": np.array(battery.internal_resistance),
        "battery_capacity": np.array(battery.capacity),
        "battery_max_discharge": np.array(battery.max_discharge_current),
    }


def _check_same_structure(a: mujoco.MjModel, b: mujoco.MjModel) -> None:
    """Recusa mundos cujo modelo difere em algo que o lote nao leva por mundo."""
    for name in dir(a):
        if name.startswith("_") or name in MODEL_FIELDS or name in _IGNORED_FIELDS:
            continue
        try:
            x = getattr(a, name)
        except Exception:
            continue
        if not isinstance(x, np.ndarray) or x.dtype.kind not in "fiub":
            continue
        y = getattr(b, name)
        if x.shape == y.shape and x.tobytes() == y.tobytes():
            continue  # caminho rapido: identicos bit a bit
        if x.shape != y.shape or not np.array_equal(x, y, equal_nan=x.dtype.kind == "f"):
            raise BatchError(
                f"o campo '{name}' do modelo difere entre os mundos e o lote não o leva "
                "por mundo (os mundos precisam ter a mesma estrutura e as mesmas cotas)"
            )


# --- parte eletrica vetorizada em numpy -------------------------------------------


@dataclass
class ElectricalState:
    """Estado e ultimas saidas da parte eletrica, (N,) ou (N, motores)."""

    consumed: np.ndarray  # C
    energy: np.ndarray  # J tirados da quimica da bateria: integral de Voc * I
    temperature: np.ndarray  # K
    bus_voltage: np.ndarray
    battery_current: np.ndarray
    motor_current: np.ndarray
    em_torque: np.ndarray
    omega: np.ndarray  # velocidade usada na ultima solucao
    flags: np.ndarray  # bits FLAG_*

    @classmethod
    def initial(cls, p: WorldParams) -> ElectricalState:
        n, m = p.n_worlds, p.n_motors
        return cls(
            consumed=np.zeros(n),
            energy=np.zeros(n),
            temperature=np.full((n, m), p.ambient),
            bus_voltage=np.zeros(n),
            battery_current=np.zeros(n),
            motor_current=np.zeros((n, m)),
            em_torque=np.zeros((n, m)),
            omega=np.zeros((n, m)),
            flags=np.zeros(n, dtype=np.int32),
        )


def solve_bus_batch(
    p: WorldParams,
    motor_resistance: np.ndarray,
    voc: np.ndarray,
    duty: np.ndarray,
    omega: np.ndarray,
    enabled: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """power.bus.solve_bus para N mundos de uma vez.

    Mesmas equacoes e mesmo metodo (ver o cabecalho de power/bus.py): acha o
    trecho de reta que contem a unica solucao e resolve o sistema linear dele.
    Devolve (tensao do barramento (N,), corrente por motor (N, m), quem ficou em
    limite de corrente (N, m), quem esta na zona morta do driver (N, m)).
    """
    d = np.where(enabled, np.clip(duty, -1.0, 1.0), 0.0)
    rt = motor_resistance + p.driver_resistance
    emf = p.ke * omega
    drop, i_lim = p.driver_voltage_drop, p.driver_current_limit
    r_int = p.battery_resistance
    top = drop + rt * i_lim
    with np.errstate(divide="ignore", invalid="ignore"):
        breaks = np.concatenate([(emf + b) / d for b in (-top, -drop, drop, top)], axis=1)
    usable = np.isfinite(breaks)
    x = np.where(usable, breaks, 0.0)
    e = d[:, None, :] * x[:, :, None] - emf[:, None, :]
    current = np.sign(e) * np.clip(
        (np.abs(e) - drop[:, None, :]) / rt[:, None, :], 0.0, i_lim[:, None, :]
    )
    total = p.fixed_current[:, None] + np.sum(d[:, None, :] * current, axis=2)
    below = x - voc[:, None] + r_int[:, None] * total <= 0
    low = np.where(usable & below, x, -np.inf).max(axis=1)
    high = np.where(usable & ~below, x, np.inf).min(axis=1)
    has_low, has_high = np.isfinite(low), np.isfinite(high)
    low0, high0 = np.where(has_low, low, 0.0), np.where(has_high, high, 0.0)
    probe = np.where(
        has_low & has_high,
        (low0 + high0) / 2,
        np.where(has_low, low0 + 1.0, np.where(has_high, high0 - 1.0, 0.0)),
    )

    e = d * probe[:, None] - emf
    side = np.sign(e)
    clamped = enabled & (np.abs(e) > top)
    free = enabled & ~clamped & ((np.abs(e) > drop) | (drop == 0))
    back = emf + drop * side
    num = voc - r_int * (
        p.fixed_current
        - np.sum(np.where(free, d * back / rt, 0.0), axis=1)
        + np.sum(np.where(clamped, d * side * i_lim, 0.0), axis=1)
    )
    v_bus = num / (1.0 + r_int * np.sum(np.where(free, d * d / rt, 0.0), axis=1))
    current = np.where(free, (d * v_bus[:, None] - back) / rt, 0.0)
    current = np.where(clamped, side * i_lim, current)
    return v_bus, current, clamped, enabled & ~clamped & ~free


def electrical_step(
    p: WorldParams, s: ElectricalState, duty: np.ndarray, omega: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Um passo da parte eletrica para N mundos: os itens 3, 4 e 6 do laco de
    sim/run.py. Atualiza `s` e devolve (torque em velocidade zero, amortecimento,
    parte da perda da caixa que e atrito seco), os tres (N, motores), que e o que a
    fisica recebe. O terceiro soma no atrito seco da junta.
    """
    has_thermal = ~np.isnan(p.thermal_resistance)
    # Resistencia do cobre com a temperatura: R(T) = R20 * (1 + alpha20 * (T - 20 degC))
    # (IEC 60028), como razao entre a temperatura atual e a de referencia.
    factor = (1.0 + COPPER_ALPHA_20C * (s.temperature - T20_K)) / (
        1.0 + COPPER_ALPHA_20C * (p.ambient - T20_K)
    )
    r_motor = p.motor_resistance * np.where(has_thermal, factor, 1.0)
    fraction = np.minimum(s.consumed / p.battery_capacity, 1.0)
    voc = np.interp(fraction, p.curve_x, p.curve_v)

    everyone = np.ones(duty.shape, dtype=bool)
    v_bus, _, _, _ = solve_bus_batch(p, r_motor, voc, duty, omega, everyone)
    # Subtensao: as pontes cujo limiar ficou acima do barramento desligam neste
    # passo e o barramento e resolvido de novo (mesma leitura de sim/run.py). Num
    # mundo sem desligamento a segunda solucao e identica a primeira.
    tripped = v_bus[:, None] < p.driver_undervoltage
    enabled = ~tripped
    v_bus, current, clamped, dead = solve_bus_batch(p, r_motor, voc, duty, omega, enabled)

    d = np.where(enabled, np.clip(duty, -1.0, 1.0), 0.0)
    battery_current = p.fixed_current + np.sum(d * current, axis=1)
    free = enabled & ~clamped & ~dead
    rt = r_motor + p.driver_resistance
    damping = np.where(free, p.kt * p.ke / rt, 0.0)
    motor_torque = p.kt * current
    torque_at_rest = np.where(free, motor_torque + damping * omega, motor_torque)
    # Perda da caixa quando a carga empurra o motor (cabecalho de power/bus.py).
    driven = (current * omega < 0) & (np.abs(omega) > REST_SPEED)
    extra = np.where(driven, np.maximum(p.ke**2 / p.kt - p.kt, 0.0), 0.0)
    rest_current = np.where(free, current + p.ke * omega / rt, current)
    with_motion = rest_current * omega >= 0
    damping = damping + np.where(free, extra * p.ke / rt, 0.0)
    torque_at_rest = torque_at_rest + np.where(with_motion, extra * rest_current, 0.0)
    gear_friction = np.where(with_motion, 0.0, extra * np.abs(rest_current))

    s.flags |= np.where(tripped.any(axis=1), FLAG_UNDERVOLTAGE, 0).astype(np.int32)
    s.flags |= np.where(clamped.any(axis=1), FLAG_CURRENT_LIMITED, 0).astype(np.int32)
    s.flags |= np.where(battery_current > p.battery_max_discharge, FLAG_OVER_DISCHARGE, 0).astype(
        np.int32
    )
    s.consumed = s.consumed + battery_current * dt
    # Energia que sai da quimica da celula: P = Voc * I (inclui a perda na
    # resistencia interna, R_int * I^2, alem do que chega ao barramento).
    s.energy = s.energy + voc * battery_current * dt
    # No termico de primeira ordem, solucao exata com potencia constante no passo
    # (power/thermal.py): T(t + dt) = T_inf + (T - T_inf) * exp(-dt / (Rth * C)).
    with np.errstate(invalid="ignore"):
        t_inf = p.ambient + r_motor * current**2 * p.thermal_resistance
        decay = np.exp(-dt / (p.thermal_resistance * p.thermal_capacitance))
        heated = t_inf + (s.temperature - t_inf) * decay
    s.temperature = np.where(has_thermal, heated, s.temperature)
    s.bus_voltage = v_bus
    s.battery_current = battery_current
    s.motor_current = current
    s.em_torque = motor_torque + extra * current + gear_friction * np.sign(omega)
    s.omega = omega.copy()
    return torque_at_rest, damping, gear_friction


# --- a mesma conta em kernel Warp -------------------------------------------------

if wp is not None:

    @wp.func
    def _sign(x: wp.float64) -> wp.float64:
        if x > wp.float64(0.0):
            return wp.float64(1.0)
        if x < wp.float64(0.0):
            return wp.float64(-1.0)
        return wp.float64(0.0)

    @wp.func
    def _solve_bus_world(
        w: int,
        voc: wp.float64,
        fixed: wp.float64,
        r_int: wp.float64,
        duty: wp.array2d(dtype=wp.float64),
        omega: wp.array2d(dtype=wp.float64),
        r_motor: wp.array2d(dtype=wp.float64),
        r_drv: wp.array2d(dtype=wp.float64),
        v_drop: wp.array2d(dtype=wp.float64),
        ke: wp.array2d(dtype=wp.float64),
        i_lim: wp.array2d(dtype=wp.float64),
        enabled: wp.array2d(dtype=wp.int32),
        regime: wp.array2d(dtype=wp.int32),
        current: wp.array2d(dtype=wp.float64),
    ) -> wp.float64:
        """solve_bus de um mundo. `duty` ja vem limitado a [-1, 1]. Escreve
        `current` e `regime` (0 livre, 1 no limite do driver, 2 na zona morta); devolve a
        tensao do barramento."""
        n = duty.shape[1]
        zero = wp.float64(0.0)
        one = wp.float64(1.0)
        low = zero
        high = zero
        # No Warp, int() declara variavel mutavel.
        has_low = int(0)  # noqa: RUF046, UP018
        has_high = int(0)  # noqa: RUF046, UP018
        for j in range(n):
            if enabled[w, j] != 0 and duty[w, j] != zero:
                top = v_drop[w, j] + (r_motor[w, j] + r_drv[w, j]) * i_lim[w, j]
                for k in range(4):
                    level = top
                    if k == 1 or k == 2:
                        level = v_drop[w, j]
                    if k < 2:
                        level = -level
                    x = (ke[w, j] * omega[w, j] + level) / duty[w, j]
                    if not wp.isfinite(x):
                        continue
                    total = fixed
                    for i in range(n):
                        if enabled[w, i] != 0:
                            e = duty[w, i] * x - ke[w, i] * omega[w, i]
                            rt = r_motor[w, i] + r_drv[w, i]
                            cur = wp.clamp((wp.abs(e) - v_drop[w, i]) / rt, zero, i_lim[w, i])
                            total += duty[w, i] * _sign(e) * cur
                    if x - voc + r_int * total <= zero:
                        if has_low == 0 or x > low:
                            low = x
                        has_low = 1
                    else:
                        if has_high == 0 or x < high:
                            high = x
                        has_high = 1
        probe = zero
        if has_low != 0 and has_high != 0:
            probe = (low + high) / wp.float64(2.0)
        elif has_low != 0:
            probe = low + one
        elif has_high != 0:
            probe = high - one

        s_back = zero
        s_d2 = zero
        s_clamp = zero
        for i in range(n):
            current[w, i] = zero
            regime[w, i] = 0
            if enabled[w, i] != 0:
                d = duty[w, i]
                rt = r_motor[w, i] + r_drv[w, i]
                e = d * probe - ke[w, i] * omega[w, i]
                if wp.abs(e) > v_drop[w, i] + rt * i_lim[w, i]:
                    regime[w, i] = 1
                    current[w, i] = _sign(e) * i_lim[w, i]
                    s_clamp += d * current[w, i]
                elif wp.abs(e) > v_drop[w, i] or v_drop[w, i] == zero:
                    s_back += d * (ke[w, i] * omega[w, i] + v_drop[w, i] * _sign(e)) / rt
                    s_d2 += d * d / rt
                else:
                    regime[w, i] = 2
        v_bus = (voc - r_int * (fixed - s_back + s_clamp)) / (one + r_int * s_d2)
        for i in range(n):
            if enabled[w, i] != 0 and regime[w, i] == 0:
                d = duty[w, i]
                emf = ke[w, i] * omega[w, i]
                back = emf + v_drop[w, i] * _sign(d * probe - emf)
                current[w, i] = (d * v_bus - back) / (r_motor[w, i] + r_drv[w, i])
        return v_bus

    @wp.kernel
    def _electrical_kernel(
        dt: wp.float64,
        ambient: wp.float64,
        alpha: wp.float64,
        t20: wp.float64,
        dof: wp.array(dtype=wp.int32),
        act: wp.array(dtype=wp.int32),
        curve_x: wp.array(dtype=wp.float64),
        curve_v: wp.array(dtype=wp.float64),
        r_ref: wp.array2d(dtype=wp.float64),
        kt: wp.array2d(dtype=wp.float64),
        ke: wp.array2d(dtype=wp.float64),
        r_drv: wp.array2d(dtype=wp.float64),
        v_drop: wp.array2d(dtype=wp.float64),
        i_lim: wp.array2d(dtype=wp.float64),
        uv_off: wp.array2d(dtype=wp.float64),
        rth: wp.array2d(dtype=wp.float64),
        cth: wp.array2d(dtype=wp.float64),
        has_thermal: wp.array2d(dtype=wp.int32),
        r_int: wp.array(dtype=wp.float64),
        capacity: wp.array(dtype=wp.float64),
        max_discharge: wp.array(dtype=wp.float64),
        fixed: wp.array(dtype=wp.float64),
        dry_friction: wp.array2d(dtype=wp.float64),
        duty_in: wp.array2d(dtype=wp.float64),
        qvel: wp.array2d(dtype=float),
        # estado
        consumed: wp.array(dtype=wp.float64),
        energy: wp.array(dtype=wp.float64),
        temperature: wp.array2d(dtype=wp.float64),
        # saidas
        bus_voltage: wp.array(dtype=wp.float64),
        battery_current: wp.array(dtype=wp.float64),
        motor_current: wp.array2d(dtype=wp.float64),
        em_torque: wp.array2d(dtype=wp.float64),
        omega: wp.array2d(dtype=wp.float64),
        flags: wp.array(dtype=wp.int32),
        # rascunho
        duty: wp.array2d(dtype=wp.float64),
        r_motor: wp.array2d(dtype=wp.float64),
        enabled: wp.array2d(dtype=wp.int32),
        regime: wp.array2d(dtype=wp.int32),
        # o que a fisica recebe
        ctrl: wp.array2d(dtype=float),
        dof_damping: wp.array2d(dtype=float),
        dof_frictionloss: wp.array2d(dtype=float),
    ):
        """electrical_step (acima) para o mundo `w`, na mesma ordem de contas."""
        w = wp.tid()
        n = dof.shape[0]
        zero = wp.float64(0.0)
        one = wp.float64(1.0)

        for i in range(n):
            omega[w, i] = wp.float64(qvel[w, dof[i]])
            duty[w, i] = wp.clamp(duty_in[w, i], -one, one)
            factor = one
            if has_thermal[w, i] != 0:
                factor = (one + alpha * (temperature[w, i] - t20)) / (one + alpha * (ambient - t20))
            r_motor[w, i] = r_ref[w, i] * factor
            enabled[w, i] = 1

        # Tensao em aberto: interpolacao linear na curva, como numpy.interp.
        fraction = wp.min(consumed[w] / capacity[w], one)
        last = curve_x.shape[0] - 1
        voc = curve_v[last]
        if fraction <= curve_x[0]:
            voc = curve_v[0]
        else:
            for k in range(last):
                if fraction <= curve_x[k + 1]:
                    span = curve_x[k + 1] - curve_x[k]
                    voc = (
                        curve_v[k] + (curve_v[k + 1] - curve_v[k]) * (fraction - curve_x[k]) / span
                    )
                    break

        v_bus = _solve_bus_world(
            w,
            voc,
            fixed[w],
            r_int[w],
            duty,
            omega,
            r_motor,
            r_drv,
            v_drop,
            ke,
            i_lim,
            enabled,
            regime,
            motor_current,
        )
        n_tripped = int(0)  # noqa: RUF046, UP018 - idem
        for i in range(n):
            if v_bus < uv_off[w, i]:
                enabled[w, i] = 0
                n_tripped += 1
        if n_tripped > 0:
            flags[w] = flags[w] | 1
            v_bus = _solve_bus_world(
                w,
                voc,
                fixed[w],
                r_int[w],
                duty,
                omega,
                r_motor,
                r_drv,
                v_drop,
                ke,
                i_lim,
                enabled,
                regime,
                motor_current,
            )

        i_bat = fixed[w]
        for i in range(n):
            cur = motor_current[w, i]
            d = duty[w, i]
            if enabled[w, i] == 0:
                d = zero
            i_bat += d * cur
            torque = kt[w, i] * cur
            extra = zero
            if cur * omega[w, i] < zero and wp.abs(omega[w, i]) > wp.float64(REST_SPEED):
                extra = wp.max(ke[w, i] * ke[w, i] / kt[w, i] - kt[w, i], zero)
            rest_current = cur
            damping = zero
            gear_damping = zero
            if enabled[w, i] != 0 and regime[w, i] == 0:
                back = ke[w, i] / (r_motor[w, i] + r_drv[w, i])
                damping = kt[w, i] * back
                gear_damping = extra * back
                rest_current = cur + back * omega[w, i]
            else:
                if regime[w, i] == 1:
                    flags[w] = flags[w] | 2
            at_rest = torque + damping * omega[w, i]
            gear = zero
            if rest_current * omega[w, i] >= zero:
                at_rest += extra * rest_current
            else:
                gear = extra * wp.abs(rest_current)
            em_torque[w, i] = torque + extra * cur + gear * _sign(omega[w, i])
            ctrl[w, act[i]] = wp.float32(at_rest)
            dof_damping[w, dof[i]] = wp.float32(damping + gear_damping)
            dof_frictionloss[w, dof[i]] = wp.float32(dry_friction[w, i] + gear)
            if has_thermal[w, i] != 0:
                t_inf = ambient + r_motor[w, i] * cur * cur * rth[w, i]
                decay = wp.exp(-dt / (rth[w, i] * cth[w, i]))
                temperature[w, i] = t_inf + (temperature[w, i] - t_inf) * decay
        if i_bat > max_discharge[w]:
            flags[w] = flags[w] | 4
        consumed[w] = consumed[w] + i_bat * dt
        energy[w] = energy[w] + voc * i_bat * dt
        bus_voltage[w] = v_bus
        battery_current[w] = i_bat


def _dry_friction(p: WorldParams, dofs: np.ndarray) -> np.ndarray:
    """Atrito seco das juntas acionadas (Kt * I0, robot/compile.py), (N, motores).
    Zero quando os parametros nao vem de um robo compilado (so a parte eletrica)."""
    if "dof_frictionloss" not in p.model_fields:
        return np.zeros((p.n_worlds, p.n_motors))
    return p.model_fields["dof_frictionloss"][:, dofs].astype(float)


class _WarpElectrical:
    """Vetores Warp da parte eletrica de N mundos e o lancamento do kernel."""

    def __init__(self, p: WorldParams, dt: float, dofs: np.ndarray, acts: np.ndarray, device: str):
        self.p = p
        self.dt = dt
        self.device = device
        n, m = p.n_worlds, p.n_motors

        def arr(a, dtype=wp.float64):
            return wp.array(np.ascontiguousarray(a), dtype=dtype, device=device)

        def zeros(shape, dtype=wp.float64):
            return wp.zeros(shape, dtype=dtype, device=device)

        self.dof = arr(dofs.astype(np.int32), wp.int32)
        self.act = arr(acts.astype(np.int32), wp.int32)
        self.params = [
            arr(p.curve_x),
            arr(p.curve_v),
            arr(p.motor_resistance),
            arr(p.kt),
            arr(p.ke),
            arr(p.driver_resistance),
            arr(p.driver_voltage_drop),
            arr(p.driver_current_limit),
            arr(p.driver_undervoltage),
            # Motor sem dados termicos: o valor nao e usado (has_thermal = 0).
            arr(np.nan_to_num(p.thermal_resistance, nan=1.0)),
            arr(np.nan_to_num(p.thermal_capacitance, nan=1.0)),
            arr((~np.isnan(p.thermal_resistance)).astype(np.int32), wp.int32),
            arr(p.battery_resistance),
            arr(p.battery_capacity),
            arr(p.battery_max_discharge),
            arr(p.fixed_current),
            arr(_dry_friction(p, dofs)),
        ]
        self.duty_in = zeros((n, m))
        self.consumed = zeros(n)
        self.energy = zeros(n)
        self.temperature = wp.full((n, m), p.ambient, dtype=wp.float64, device=device)
        self.bus_voltage = zeros(n)
        self.battery_current = zeros(n)
        self.motor_current = zeros((n, m))
        self.em_torque = zeros((n, m))
        self.omega = zeros((n, m))
        self.flags = zeros(n, wp.int32)
        self.scratch = [
            zeros((n, m)),
            zeros((n, m)),
            zeros((n, m), wp.int32),
            zeros((n, m), wp.int32),
        ]

    def reset(self) -> None:
        for a in (
            self.duty_in,
            self.consumed,
            self.energy,
            self.bus_voltage,
            self.battery_current,
            self.motor_current,
            self.em_torque,
            self.omega,
            self.flags,
        ):
            a.zero_()
        self.temperature.fill_(self.p.ambient)

    def launch(self, qvel, ctrl, dof_damping, dof_frictionloss) -> None:
        wp.launch(
            _electrical_kernel,
            dim=self.p.n_worlds,
            inputs=[
                wp.float64(self.dt),
                wp.float64(self.p.ambient),
                wp.float64(COPPER_ALPHA_20C),
                wp.float64(T20_K),
                self.dof,
                self.act,
                *self.params,
                self.duty_in,
                qvel,
                self.consumed,
                self.energy,
                self.temperature,
                self.bus_voltage,
                self.battery_current,
                self.motor_current,
                self.em_torque,
                self.omega,
                self.flags,
                *self.scratch,
                ctrl,
                dof_damping,
                dof_frictionloss,
            ],
            device=self.device,
        )

    def raw(self) -> dict[str, np.ndarray]:
        return {
            "flags": self.flags.numpy(),
            "temperature": self.temperature.numpy(),
            "bus_voltage": self.bus_voltage.numpy(),
            "battery_current": self.battery_current.numpy(),
            "motor_current": self.motor_current.numpy(),
            "em_torque": self.em_torque.numpy(),
            "omega": self.omega.numpy(),
            "consumed": self.consumed.numpy(),
            "energy": self.energy.numpy(),
        }


def electrical_step_warp(
    p: WorldParams,
    s: ElectricalState,
    duty: np.ndarray,
    omega: np.ndarray,
    dt: float,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`electrical_step` feito pelo kernel Warp, com a mesma assinatura. Existe
    para o teste que aceita a segunda implementacao: mesma entrada, mesma saida.

    A velocidade e o torque passam por float32 (e o tipo da fisica do Warp); o
    resto da conta e float64.
    """
    if wp is None:
        raise BatchError("electrical_step_warp precisa do pacote mujoco-warp instalado")
    wp.config.quiet = True
    wp.init()
    n, m = p.n_worlds, p.n_motors
    index = np.arange(m)
    e = _WarpElectrical(p, dt, index, index, device)
    e.duty_in.assign(np.ascontiguousarray(duty, dtype=float))
    e.consumed.assign(s.consumed)
    e.energy.assign(s.energy)
    e.temperature.assign(s.temperature)
    e.flags.assign(s.flags)
    qvel = wp.array(np.ascontiguousarray(omega, dtype=np.float32), dtype=float, device=device)
    ctrl = wp.zeros((n, m), dtype=float, device=device)
    damping = wp.zeros((n, m), dtype=float, device=device)
    friction = wp.zeros((n, m), dtype=float, device=device)
    e.launch(qvel, ctrl, damping, friction)
    raw = e.raw()
    s.consumed, s.energy, s.temperature = raw["consumed"], raw["energy"], raw["temperature"]
    s.bus_voltage, s.battery_current = raw["bus_voltage"], raw["battery_current"]
    s.motor_current, s.em_torque = raw["motor_current"], raw["em_torque"]
    s.omega, s.flags = raw["omega"], raw["flags"]
    gear = friction.numpy().astype(float) - _dry_friction(p, index)
    return ctrl.numpy().astype(float), damping.numpy().astype(float), gear


# --- estado lido do lote ----------------------------------------------------------


@dataclass(frozen=True)
class BatchState:
    """O que se le do lote depois de um `step`. Tudo em SI, numpy, (N,) ou (N, m).

    As grandezas eletricas sao as da solucao do ultimo passo de fisica (antes de
    avancar), como numa linha do Trace de sim/run.py. Posicao, velocidade e
    alinhamento sao lidos do estado ja integrado (depois do passo). No Trace a
    velocidade tambem e a de depois do passo, mas posicao e alinhamento vem de
    `data.xpos` / `data.xmat`, que o MuJoCo so atualiza no inicio do passo
    seguinte: a posicao da linha k daqui corresponde a da linha k + 1 de la.
    """

    time: float  # s, instante da ultima solucao eletrica
    steps: int  # passos de fisica dados desde o reset
    bus_voltage: np.ndarray
    battery_current: np.ndarray
    motor_current: np.ndarray
    motor_torque: np.ndarray  # torque do motor no eixo de saida (power/bus.py)
    motor_speed: np.ndarray  # velocidade usada na ultima solucao eletrica
    wheel_speed: np.ndarray  # velocidade das juntas acionadas agora (depois do passo)
    winding_temperature: np.ndarray  # nan onde o motor nao tem dados termicos
    consumed_charge: np.ndarray  # C
    battery_energy: np.ndarray  # J, integral de Voc * I
    position: np.ndarray  # (N, 3) da raiz, no mundo
    uphill_distance: np.ndarray  # deslocamento da raiz morro acima desde o reset
    uphill_velocity: np.ndarray
    up_alignment: np.ndarray  # cosseno entre o "para cima" do robo e a normal do chao
    undervoltage: np.ndarray  # bool: algum driver desligou por subtensao desde o reset
    current_limited: np.ndarray  # bool
    over_discharge: np.ndarray  # bool


def _root_up_axis(quat: np.ndarray) -> np.ndarray:
    """Terceira coluna da matriz de rotacao de um quaternio unitario (w, x, y, z):
    o eixo z do corpo no mundo, isto e, o produto q (0, 0, 1) q* escrito por
    extenso. Conferido contra o mju_quat2Mat do MuJoCo e contra giros de 90 graus
    em tests/test_batch_reference.py."""
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    return np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], axis=1)


class BatchSim:
    """N mundos do mesmo robo, avancados juntos.

    `step(duty)` da `substeps` passos de fisica com o ciclo de trabalho fixo e
    `read()` devolve o estado. Um controlador que roda a 50 Hz com passo de 1 ms
    usa substeps=20.
    """

    def __init__(
        self,
        compiled: Compiled,
        worlds: WorldParams,
        *,
        engine: str = "warp",
        device: str | None = None,
        substeps: int = 1,
        threads: int | None = None,
        nconmax: int | None = None,
        njmax: int | None = None,
    ):
        if worlds.n_motors != len(compiled.motors):
            raise BatchError("os parâmetros dos mundos não são deste robô")
        if substeps < 1:
            raise BatchError("substeps tem que ser pelo menos 1")
        model = compiled.model
        if model.njnt == 0 or int(model.jnt_type[0]) != int(mujoco.mjtJoint.mjJNT_FREE):
            raise BatchError("o lote supõe um robô com raiz livre na primeira junta")
        if missing := not_simulated(compiled):
            raise BatchError(f"o lote ainda não calcula {' nem '.join(missing)}")
        self.compiled = compiled
        self.worlds = worlds
        self.engine = engine
        self.substeps = substeps
        self.dt = float(model.opt.timestep)
        self.n_worlds = worlds.n_worlds
        self.n_motors = worlds.n_motors
        self.dofs = np.array([m.dof for m in compiled.motors])
        self.acts = np.array([m.actuator_id for m in compiled.motors])
        self._normal = compiled.world_rotation @ np.array([0.0, 0.0, 1.0])
        self._origin = np.array(model.qpos0[0:3])
        self._has_thermal = ~np.isnan(worlds.thermal_resistance)
        self._steps = 0
        if engine == "warp":
            if wp is None:
                raise BatchError("o motor 'warp' precisa do pacote mujoco-warp instalado")
            self._impl = _WarpEngine(self, device, nconmax, njmax)
        elif engine == "mujoco":
            self._impl = _MujocoEngine(self, threads)
        else:
            raise BatchError(f"motor de lote desconhecido: '{engine}' (use 'warp' ou 'mujoco')")
        self.device = self._impl.device

    def reset(self) -> None:
        self._steps = 0
        self._impl.reset()

    def step(self, duty: np.ndarray) -> None:
        duty = np.asarray(duty, dtype=float)
        if duty.shape != (self.n_worlds, self.n_motors):
            raise BatchError(
                f"duty: esperado ({self.n_worlds}, {self.n_motors}), recebido {duty.shape}"
            )
        self._impl.advance(duty)
        self._steps += self.substeps

    def read(self) -> BatchState:
        raw = self._impl.raw()
        qpos, qvel, flags = raw["qpos"], raw["qvel"], raw["flags"]
        temperature = np.where(self._has_thermal, raw["temperature"], np.nan)
        return BatchState(
            time=max(self._steps - 1, 0) * self.dt,
            steps=self._steps,
            bus_voltage=raw["bus_voltage"],
            battery_current=raw["battery_current"],
            motor_current=raw["motor_current"],
            motor_torque=raw["em_torque"],
            motor_speed=raw["omega"],
            wheel_speed=qvel[:, self.dofs].astype(float),
            winding_temperature=temperature,
            consumed_charge=raw["consumed"],
            battery_energy=raw["energy"],
            position=qpos[:, 0:3].astype(float),
            uphill_distance=(qpos[:, 0:3] - self._origin) @ self.compiled.uphill,
            uphill_velocity=qvel[:, 0:3].astype(float) @ self.compiled.uphill,
            up_alignment=_root_up_axis(qpos[:, 3:7].astype(float)) @ self._normal,
            undervoltage=(flags & FLAG_UNDERVOLTAGE) != 0,
            current_limited=(flags & FLAG_CURRENT_LIMITED) != 0,
            over_discharge=(flags & FLAG_OVER_DISCHARGE) != 0,
        )

    def body_poses(self) -> np.ndarray:
        """(N, corpos moveis, 7) float32: posicao e quaternio (w, x, y, z) de cada corpo no
        mundo, para desenhar. So depois de um `step`. O MuJoCo atualiza xpos e xquat no
        inicio do passo, entao esta pose esta um passo de fisica atras de `read()`."""
        xpos, xquat = self._impl.body_frames()
        return np.concatenate([xpos[:, 1:], xquat[:, 1:]], axis=2).astype(np.float32)

    def overflow(self) -> str | None:
        """Texto do problema se algum mundo estourou a memoria reservada de contatos
        ou restricoes (so no motor 'warp'); None se esta tudo certo. Com estouro, o
        resultado daquele mundo nao vale."""
        return self._impl.overflow()


class _MujocoEngine:
    """Um MjModel e um MjData nativos por mundo, avancados em threads."""

    def __init__(self, sim: BatchSim, threads: int | None):
        self.sim = sim
        self.device = "cpu"
        p = sim.worlds
        self.models = []
        for w in range(sim.n_worlds):
            model = copy.copy(sim.compiled.model)
            for name in MODEL_FIELDS:
                getattr(model, name)[...] = p.model_fields[name][w]
            model.dof_damping[sim.dofs] = 0.0
            self.models.append(model)
        self.datas = [mujoco.MjData(m) for m in self.models]
        self.threads = threads or min(os.cpu_count() or 1, sim.n_worlds)
        self.pool = (
            concurrent.futures.ThreadPoolExecutor(self.threads) if self.threads > 1 else None
        )
        bounds = np.linspace(0, sim.n_worlds, self.threads + 1).astype(int)
        self.chunks = [(a, b) for a, b in itertools.pairwise(bounds) if b > a]
        self.dry_friction = _dry_friction(p, sim.dofs)
        self.state = ElectricalState.initial(p)

    def reset(self) -> None:
        for model, data in zip(self.models, self.datas, strict=True):
            mujoco.mj_resetData(model, data)
            model.dof_damping[self.sim.dofs] = 0.0
        self.state = ElectricalState.initial(self.sim.worlds)

    def _advance_chunk(
        self, lo: int, hi: int, torque: np.ndarray, damping: np.ndarray, friction: np.ndarray
    ) -> None:
        dofs, acts = self.sim.dofs, self.sim.acts
        for w in range(lo, hi):
            model, data = self.models[w], self.datas[w]
            data.ctrl[acts] = torque[w]
            model.dof_damping[dofs] = damping[w]
            model.dof_frictionloss[dofs] = friction[w]
            mujoco.mj_step(model, data)

    def advance(self, duty: np.ndarray) -> None:
        sim = self.sim
        for _ in range(sim.substeps):
            omega = np.stack([d.qvel[sim.dofs] for d in self.datas])
            torque, damping, gear = electrical_step(sim.worlds, self.state, duty, omega, sim.dt)
            friction = self.dry_friction + gear
            if self.pool is None:
                self._advance_chunk(0, sim.n_worlds, torque, damping, friction)
            else:
                jobs = [
                    self.pool.submit(self._advance_chunk, lo, hi, torque, damping, friction)
                    for lo, hi in self.chunks
                ]
                for job in jobs:
                    job.result()

    def raw(self) -> dict[str, np.ndarray]:
        s = self.state
        return {
            "qpos": np.stack([d.qpos for d in self.datas]),
            "qvel": np.stack([d.qvel for d in self.datas]),
            "flags": s.flags.copy(),
            "temperature": s.temperature.copy(),
            "bus_voltage": s.bus_voltage.copy(),
            "battery_current": s.battery_current.copy(),
            "motor_current": s.motor_current.copy(),
            "em_torque": s.em_torque.copy(),
            "omega": s.omega.copy(),
            "consumed": s.consumed.copy(),
            "energy": s.energy.copy(),
        }

    def body_frames(self) -> tuple[np.ndarray, np.ndarray]:
        return np.stack([d.xpos for d in self.datas]), np.stack([d.xquat for d in self.datas])

    def overflow(self) -> str | None:
        return None


class _WarpEngine:
    """MuJoCo Warp: fisica e parte eletrica no mesmo dispositivo."""

    def __init__(self, sim: BatchSim, device: str | None, nconmax: int | None, njmax: int | None):
        self.sim = sim
        wp.config.quiet = True
        wp.init()
        if device is None:
            device = "cuda:0" if wp.is_cuda_available() else "cpu"
        self.device = device
        p = sim.worlds
        n = sim.n_worlds
        mjm = copy.copy(sim.compiled.model)
        mjm.dof_damping[sim.dofs] = 0.0
        # O MuJoCo Warp reserva espaco so para as juntas que tem atrito seco aqui, e a
        # perda da caixa (power/bus.py) pode dar atrito depois a quem comeca com zero.
        # O valor certo de cada mundo entra logo abaixo e a cada passo.
        mjm.dof_frictionloss[sim.dofs] = np.maximum(mjm.dof_frictionloss[sim.dofs], 1e-9)
        mjd = mujoco.MjData(mjm)
        mujoco.mj_forward(mjm, mjd)
        # Memoria de contato e de restricao por mundo. O padrao e o dobro do que o
        # robo usa parado no chao (medido aqui, em CPU), com um minimo: sobra para
        # o robo tombar e encostar o chassi. `overflow()` diz se nao bastou.
        self.nconmax = nconmax or max(16, 2 * mjd.ncon)
        self.njmax = njmax or max(48, 2 * mjd.nefc)

        with wp.ScopedDevice(device):
            self.model = mjw.put_model(mjm)
            self.data = mjw.put_data(mjm, mjd, nworld=n, nconmax=self.nconmax, njmax=self.njmax)
            for name in MODEL_FIELDS:
                if name not in MUJOCO_ONLY_FIELDS:
                    self._set_model_field(name, mjm, p.model_fields[name])
            damping = np.tile(np.array(mjm.dof_damping, dtype=np.float32), (n, 1))
            self.model.dof_damping = wp.array(damping, dtype=float)
            self.electrical = _WarpElectrical(p, sim.dt, sim.dofs, sim.acts, device)
            # Uma rodada fora do grafo carrega (e compila, na primeira vez) os
            # kernels; depois o estado volta ao inicio.
            self._one_step()
            self.graph = None
            if wp.get_device(device).is_cuda:
                self.reset()
                with wp.ScopedCapture() as capture:
                    for _ in range(sim.substeps):
                        self._one_step()
                self.graph = capture.graph
            self.reset()

    def _set_model_field(self, name: str, mjm: mujoco.MjModel, values: np.ndarray) -> None:
        """Troca o campo (1, ...) do modelo Warp por um (N, ...) com um valor por mundo."""
        current = getattr(self.model, name)
        nominal = np.array(getattr(mjm, name), dtype=np.float32)
        # Confere que o campo do Warp e uma copia direta do campo do MuJoCo (mesma
        # ordem de componentes). Se uma versao futura mudar a convencao, falha aqui
        # em vez de simular com numeros trocados.
        if current.shape[0] != 1 or not np.allclose(
            current.numpy()[0].reshape(nominal.shape), nominal, rtol=1e-6, atol=1e-12
        ):
            raise BatchError(
                f"o campo '{name}' do MuJoCo Warp não tem o formato esperado; "
                "o lote não sabe preenchê-lo por mundo nesta versão"
            )
        setattr(
            self.model,
            name,
            wp.array(np.ascontiguousarray(values, dtype=np.float32), dtype=current.dtype),
        )

    def _one_step(self) -> None:
        self.electrical.launch(
            self.data.qvel, self.data.ctrl, self.model.dof_damping, self.model.dof_frictionloss
        )
        mjw.step(self.model, self.data)

    def reset(self) -> None:
        with wp.ScopedDevice(self.device):
            mjw.reset_data(self.model, self.data)
            self.electrical.reset()

    def advance(self, duty: np.ndarray) -> None:
        with wp.ScopedDevice(self.device):
            self.electrical.duty_in.assign(np.ascontiguousarray(duty))
            if self.graph is not None:
                wp.capture_launch(self.graph)
            else:
                for _ in range(self.sim.substeps):
                    self._one_step()

    def raw(self) -> dict[str, np.ndarray]:
        raw = self.electrical.raw()
        raw["qpos"] = self.data.qpos.numpy()
        raw["qvel"] = self.data.qvel.numpy()
        return raw

    def body_frames(self) -> tuple[np.ndarray, np.ndarray]:
        return self.data.xpos.numpy(), self.data.xquat.numpy()

    def overflow(self) -> str | None:
        nefc = int(self.data.nefc.numpy().max())
        nacon = int(self.data.nacon.numpy()[0])
        if nefc >= self.njmax:
            return f"restrições no limite reservado (njmax={self.njmax})"
        if nacon >= self.data.naconmax:
            return f"contatos no limite reservado (nconmax={self.nconmax} por mundo)"
        return None


# --- rodar um lote inteiro --------------------------------------------------------

# (tempo em s, estado do lote) -> ciclo de trabalho (N, motores). Chamado antes de
# cada `step`; na primeira chamada o estado e o do reset (grandezas eletricas em zero).
BatchController = Callable[[float, BatchState], np.ndarray]


@dataclass
class BatchTrace:
    """Series de um lote: uma linha por chamada de `step` (a cada `substeps` passos
    de fisica), eixo 1 = mundo. Mesmos nomes do Trace de sim/run.py; sobre o
    alinhamento da posicao, ver BatchState."""

    time: np.ndarray  # (linhas,)
    bus_voltage: np.ndarray  # (linhas, N)
    battery_current: np.ndarray
    motor_current: np.ndarray  # (linhas, N, motores)
    motor_torque: np.ndarray
    motor_speed: np.ndarray
    winding_temperature: np.ndarray
    consumed_charge: np.ndarray
    battery_energy: np.ndarray
    position: np.ndarray  # (linhas, N, 3)
    uphill_velocity: np.ndarray
    up_alignment: np.ndarray
    flags: dict[str, np.ndarray]  # nome -> bool (N,)
    notes: list[str] = field(default_factory=list)


_SERIES = (
    "bus_voltage",
    "battery_current",
    "motor_current",
    "motor_torque",
    "motor_speed",
    "winding_temperature",
    "consumed_charge",
    "battery_energy",
    "position",
    "uphill_velocity",
    "up_alignment",
)


def run_batch(sim: BatchSim, controller: BatchController, duration: float) -> BatchTrace:
    """Reinicia o lote e o roda por `duration` segundos, guardando uma linha por `step`."""
    sim.reset()
    calls = round(duration / (sim.dt * sim.substeps))
    rows: dict[str, list[np.ndarray]] = {name: [] for name in _SERIES}
    times = []
    state = sim.read()
    for k in range(calls):
        t = k * sim.substeps * sim.dt
        sim.step(np.asarray(controller(t, state), dtype=float))
        state = sim.read()
        times.append(state.time)
        for name in _SERIES:
            rows[name].append(getattr(state, name))
    notes = []
    problem = sim.overflow()
    if problem is not None:
        notes.append(f"memória do lote insuficiente: {problem}; resultado não vale")
    return BatchTrace(
        time=np.array(times),
        flags={
            "driver_undervoltage": state.undervoltage,
            "driver_current_limited": state.current_limited,
            "battery_over_max_discharge": state.over_discharge,
        },
        notes=notes,
        **{name: np.stack(values) for name, values in rows.items()},
    )


def gpu_available() -> bool:
    """True se o MuJoCo Warp esta instalado e ha GPU CUDA visivel."""
    if wp is None:
        return False
    wp.config.quiet = True
    wp.init()
    return bool(wp.is_cuda_available())
