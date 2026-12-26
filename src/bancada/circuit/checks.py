"""Checagens automaticas do esquema. Cada regra devolve achados com componente,
valor, limite e margem.

As regras nao simulam nada: recebem os valores ja calculados (corrente de cada
trilha, potencia de cada componente, corrente de cada pino, niveis logicos) e
os limites, e comparam. De onde vem cada numero fica com quem chama: corrente e
potencia saem do ngspice ou do `Trace`; limites saem da peca (Quantity com fonte).

Quando falta o limite, o achado sai com status "sem_dado": a regra nao aprova o
que nao conseguiu conferir.
"""

from __future__ import annotations

from dataclasses import dataclass

from bancada.parts.electronics import Microcontroller

OK = "ok"
VIOLATED = "violado"
NO_DATA = "sem_dado"

# 1 mil = 0,001 polegada = 25,4 um (definicao da polegada internacional).
MIL_M = 25.4e-6
# Espessura nominal do cobre de 1 oz/ft^2: 1,37 mil (34,8 um). Cobre de 2 oz e o
# dobro. NAO conferido em fonte primaria: ha calculadora que usa 1,378 mil (35 um),
# 0,6% a mais, o que muda a corrente admissivel em 0,4%.
COPPER_1OZ_THICKNESS_M = 1.37 * MIL_M

# IPC-2221 (Generic Standard on Printed Board Design), secao 6.2, graficos de
# capacidade de corrente de condutor (figura 6-4). A norma e paga e NAO foi aberta.
# A formula abaixo e o ajuste usual dessas curvas, com constantes e expoentes lidos
# em 2026-12-24 em duas fontes secundarias que concordam:
#     digikey.ca/en/resources/conversion-calculators/conversion-calculator-pcb-trace-width
#     smps.us/pcb-calculator.html
#     I = k * dT^0.44 * A^0.725
# I em ampere, dT (aquecimento da trilha acima do ambiente) em kelvin, A (area
# da secao da trilha) em mil^2. k = 0,048 para camada externa e 0,024 para
# camada interna. Os graficos sao empiricos. A faixa que o achado usa para avisar
# de extrapolacao (ate 35 A, de 10 a 100 K, ate 400 mil de largura) NAO foi
# encontrada em nenhuma pagina aberta: e so um aviso, nao muda a conta.
IPC2221_K = {"externa": 0.048, "interna": 0.024}
IPC2221_DT_EXPONENT = 0.44
IPC2221_AREA_EXPONENT = 0.725


@dataclass(frozen=True)
class Finding:
    rule: str  # "corrente_de_trilha", "dissipacao", "corrente_de_pino", "nivel_logico"
    component: str
    quantity: str  # o que foi comparado
    value: float | None
    limit: float | None
    unit: str
    # Folga relativa ao limite: positiva sobra, negativa estoura.
    # Limite maximo: (limite - valor) / limite. Limite minimo: (valor - limite) / limite.
    margin: float | None
    status: str  # "ok", "violado" ou "sem_dado"
    message: str

    @property
    def ok(self) -> bool:
        return self.status == OK


def _fmt(value: float) -> str:
    return format(value, ".4g").replace(".", ",")


def _max_finding(
    rule: str, component: str, quantity: str, value: float, limit: float, unit: str, note: str = ""
) -> Finding:
    margin = (limit - value) / limit
    status = OK if value <= limit else VIOLATED
    verb = "dentro do" if status == OK else "acima do"
    message = (
        f"{component}: {quantity} de {_fmt(value)} {unit}, {verb} limite de "
        f"{_fmt(limit)} {unit} (margem de {_fmt(100 * margin)}%){note}"
    )
    return Finding(rule, component, quantity, value, limit, unit, margin, status, message)


def _no_data(rule: str, component: str, quantity: str, unit: str, why: str) -> Finding:
    message = f"{component}: {quantity} não conferida: {why}"
    return Finding(rule, component, quantity, None, None, unit, None, NO_DATA, message)


# --- regra 1: corrente de trilha contra largura (IPC-2221) ---------------------------


@dataclass(frozen=True)
class TraceSegment:
    name: str  # a net ou o trecho
    width: float  # m
    copper_thickness: float  # m
    layer: str  # "externa" ou "interna"
    current: float  # A, a corrente que a trilha carrega (valor eficaz ou continuo)


def ipc2221_current_capacity(
    width: float, copper_thickness: float, temperature_rise: float, layer: str
) -> float:
    """Corrente (A) que a trilha carrega com aquecimento `temperature_rise` (K),
    pela formula da IPC-2221 no topo deste arquivo. Largura e espessura em metro."""
    if layer not in IPC2221_K:
        raise ValueError(f"camada desconhecida: '{layer}' (use 'externa' ou 'interna')")
    if not (width > 0 and copper_thickness > 0 and temperature_rise > 0):
        raise ValueError("largura, espessura e aquecimento têm que ser maiores que zero")
    area_mil2 = (width / MIL_M) * (copper_thickness / MIL_M)
    return (
        IPC2221_K[layer] * temperature_rise**IPC2221_DT_EXPONENT * area_mil2**IPC2221_AREA_EXPONENT
    )


def check_trace_current(segments: list[TraceSegment], temperature_rise: float) -> list[Finding]:
    """Uma trilha passa se a corrente dela nao passa da capacidade IPC-2221 para
    o aquecimento admitido `temperature_rise` (K)."""
    findings = []
    for seg in segments:
        limit = ipc2221_current_capacity(
            seg.width, seg.copper_thickness, temperature_rise, seg.layer
        )
        outside = limit > 35.0 or not 10.0 <= temperature_rise <= 100.0 or seg.width > 400 * MIL_M
        note = "; fora da faixa em que a IPC-2221 vale, conta extrapolada" if outside else ""
        findings.append(
            _max_finding(
                "corrente_de_trilha",
                seg.name,
                "corrente na trilha",
                abs(seg.current),
                limit,
                "A",
                note,
            )
        )
    return findings


# --- regra 2: dissipacao contra potencia nominal --------------------------------------


@dataclass(frozen=True)
class Dissipation:
    component: str
    power: float  # W dissipados (da simulacao: V * I, ou R * I^2)
    rated_power: float | None  # W, do datasheet do componente; None = nao informado


def check_dissipation(items: list[Dissipation]) -> list[Finding]:
    findings = []
    for item in items:
        if item.rated_power is None:
            findings.append(
                _no_data(
                    "dissipacao",
                    item.component,
                    "potência dissipada",
                    "W",
                    "o componente não informa a potência nominal",
                )
            )
            continue
        findings.append(
            _max_finding(
                "dissipacao",
                item.component,
                "potência dissipada",
                item.power,
                item.rated_power,
                "W",
            )
        )
    return findings


# --- regra 3: pino de microcontrolador sobrecarregado ---------------------------------


def check_mcu_pin_current(
    name: str, part: Microcontroller, pin_currents: dict[str, float]
) -> list[Finding]:
    """Corrente de cada pino contra `pin_current_max` e a soma contra
    `total_pin_current_max`, os dois lidos da peca. `pin_currents`: pino -> A
    (o modulo conta: fornecer e drenar pesam igual)."""
    findings = []
    for pin, current in pin_currents.items():
        component = f"{name}.{pin}"
        if part.pin_current_max is None:
            findings.append(
                _no_data(
                    "corrente_de_pino",
                    component,
                    "corrente no pino",
                    "A",
                    f"a peça {part.id} não informa pin_current_max",
                )
            )
            continue
        findings.append(
            _max_finding(
                "corrente_de_pino",
                component,
                "corrente no pino",
                abs(current),
                part.pin_current_max.si,
                "A",
            )
        )
    total = sum(abs(c) for c in pin_currents.values())
    if part.total_pin_current_max is None:
        findings.append(
            _no_data(
                "corrente_de_pino",
                name,
                "soma das correntes dos pinos",
                "A",
                f"a peça {part.id} não informa total_pin_current_max",
            )
        )
    else:
        findings.append(
            _max_finding(
                "corrente_de_pino",
                name,
                "soma das correntes dos pinos",
                total,
                part.total_pin_current_max.si,
                "A",
            )
        )
    return findings


# --- regra 4: niveis logicos entre saida e entrada -------------------------------------


@dataclass(frozen=True)
class LogicOutput:
    name: str  # "montagem.pino"
    voh_min: float | None  # V, menor tensao que a saida garante em nivel alto
    vol_max: float | None  # V, maior tensao que a saida garante em nivel baixo
    high_max: float | None = None  # V, maior tensao que a saida pode por (a alimentacao dela)


@dataclass(frozen=True)
class LogicInput:
    name: str
    vih_min: float | None  # V, menor tensao que a entrada garante ler como alto
    vil_max: float | None  # V, maior tensao que a entrada garante ler como baixo
    max_voltage: float | None = None  # V, maior tensao que o pino aguenta


def _min_finding(component: str, quantity: str, value: float, limit: float) -> Finding:
    margin = (value - limit) / limit
    status = OK if value >= limit else VIOLATED
    verb = "atinge o" if status == OK else "abaixo do"
    message = (
        f"{component}: {quantity} de {_fmt(value)} V, {verb} mínimo de {_fmt(limit)} V "
        f"(margem de {_fmt(100 * margin)}%)"
    )
    return Finding("nivel_logico", component, quantity, value, limit, "V", margin, status, message)


def check_logic_levels(links: list[tuple[LogicOutput, LogicInput]]) -> list[Finding]:
    """Para cada ligacao saida -> entrada (margens de ruido de familia logica,
    Horowitz e Hill, "The Art of Electronics", cap. 10):

        nivel alto:  VOH(min) da saida >= VIH(min) da entrada
        nivel baixo: VOL(max) da saida <= VIL(max) da entrada
        sobretensao: maior tensao da saida <= tensao maxima do pino de entrada

    Limiar nao informado vira "sem_dado", nunca "ok".
    """
    findings = []
    for out, inp in links:
        link = f"{out.name} -> {inp.name}"
        if out.voh_min is None or inp.vih_min is None:
            findings.append(
                _no_data("nivel_logico", link, "nível alto", "V", "falta VOH da saída ou VIH")
            )
        else:
            findings.append(
                _min_finding(link, "nível alto (VOH contra VIH)", out.voh_min, inp.vih_min)
            )
        if out.vol_max is None or inp.vil_max is None:
            findings.append(
                _no_data("nivel_logico", link, "nível baixo", "V", "falta VOL da saída ou VIL")
            )
        else:
            findings.append(
                _max_finding(
                    "nivel_logico",
                    link,
                    "nível baixo (VOL contra VIL)",
                    out.vol_max,
                    inp.vil_max,
                    "V",
                )
            )
        if out.high_max is None or inp.max_voltage is None:
            findings.append(
                _no_data(
                    "nivel_logico",
                    link,
                    "tensão no pino de entrada",
                    "V",
                    "falta a tensão máxima da saída ou a que a entrada aguenta",
                )
            )
        else:
            findings.append(
                _max_finding(
                    "nivel_logico",
                    link,
                    "tensão no pino de entrada",
                    out.high_max,
                    inp.max_voltage,
                    "V",
                )
            )
    return findings
