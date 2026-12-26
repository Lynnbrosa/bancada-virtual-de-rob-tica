"""Relatorio HTML dos vereditos: um arquivo so, sem dependencia externa, que abre
em qualquer navegador e imprime.

Cada numero do relatorio vem de um Verdict, da lista de materiais ou de um
Quantity de peca; a ultima secao lista todos os parametros com fonte, confianca
e tolerancia.
"""

from __future__ import annotations

import json
import math
from datetime import date
from html import escape

from bancada import __version__
from bancada.core.quantity import Quantity
from bancada.parts.schema import PartBase
from bancada.robot.schema import Robot
from bancada.scenario.schema import Scenario
from bancada.verdict import sampling
from bancada.verdict.crosscheck import SimCheck
from bancada.verdict.run import LOW_MARGIN, Assessment
from bancada.verdict.schema import Mission, Status, Verdict

GROUPS = {
    "locomocao": "Locomoção",
    "estabilidade": "Estabilidade",
    "manipulacao": "Manipulação",
    "energia": "Energia",
    "termico": "Térmico",
    "eletrico": "Elétrico",
    "estrutural": "Estrutural",
    "custo": "Custo e peso",
    "peso": "Custo e peso",
}

STATUS_LABEL = {
    Status.PASSA: "Passa",
    Status.MARGEM_BAIXA: "Margem baixa",
    Status.NAO_PASSA: "Não passa",
    Status.NAO_VALIDADO: "Não validado",
    Status.NAO_AVALIADO: "Sem veredito",
}
STATUS_CLASS = {
    Status.PASSA: "ok",
    Status.MARGEM_BAIXA: "warn",
    Status.NAO_PASSA: "bad",
    Status.NAO_VALIDADO: "none",
    Status.NAO_AVALIADO: "none",
}
# Icones de traco (16 px, traco 1,5): o status nunca depende so da cor.
STATUS_ICON = {
    "ok": '<path d="M3.5 8.5l3 3 6-7"/>',
    "warn": '<path d="M8 2.5l6 10.5H2z"/><path d="M8 6.5v3.5M8 12v.2"/>',
    "bad": '<path d="M4 4l8 8M12 4l-8 8"/>',
    "none": '<path d="M4 8h8"/>',
}

FIELD_LABEL = {
    "friction": "atrito com o piso",
    "mass": "massa",
    "nominal_voltage": "tensão nominal",
    "no_load_speed": "velocidade em vazio",
    "no_load_current": "corrente em vazio",
    "stall_torque": "torque de travamento",
    "stall_current": "corrente de travamento",
    "gear_ratio": "redução",
    "terminal_resistance": "resistência terminal",
    "rotor_inertia": "inércia do rotor",
    "max_continuous_torque": "torque em carga contínua",
    "thermal_resistance_winding_ambient": "resistência térmica do enrolamento",
    "thermal_capacitance": "capacidade térmica",
    "max_winding_temperature": "temperatura máxima do enrolamento",
    "capacity": "capacidade",
    "internal_resistance": "resistência interna",
    "max_discharge_current": "corrente máxima de descarga",
    "cutoff_voltage": "tensão de corte",
    "full_charge_voltage": "tensão com carga completa",
    "supply_voltage_min": "tensão mínima de alimentação",
    "supply_voltage_max": "tensão máxima de alimentação",
    "continuous_current": "corrente contínua",
    "peak_current": "limite de corrente",
    "on_resistance": "resistência de condução",
    "voltage_drop": "queda de tensão",
    "undervoltage_shutdown": "desligamento por subtensão",
    "undervoltage_hysteresis": "histerese de subtensão",
    "thermal_resistance_junction_ambient": "resistência térmica da junção",
    "max_junction_temperature": "temperatura máxima da junção",
}
CONFIDENCE_LABEL = {"datasheet": "datasheet", "medido": "medido", "estimado": "estimado"}


def num(x: float, digits: int | None = None) -> str:
    """Numero com virgula decimal. Sem `digits`, tres algarismos significativos."""
    if not math.isfinite(x):
        return "sem limite"
    if digits is None:
        magnitude = abs(x)
        digits = 0 if magnitude >= 100 else 1 if magnitude >= 10 else 2 if magnitude >= 1 else 3
    return f"{x:.{digits}f}".replace(".", ",")


def margin_text(m: float, as_multiple: bool | None = None) -> str:
    """Margem em porcento; folgas grandes viram multiplo da exigencia.
    `as_multiple` forca um dos formatos, para uma faixa sair toda no mesmo."""
    if as_multiple is None:
        as_multiple = m >= 2
    if as_multiple:
        return f"{num(m + 1, 1)}×"
    return f"{m * 100:+.0f}%".replace("-", "−")


def range_text(v: Verdict) -> str:
    multiple = v.margin >= 2
    return f"{margin_text(v.margin_p05, multiple)} a {margin_text(v.margin_p95, multiple)}"


_UNIT_TEXT = {"mohm": "mΩ", "ohm": "Ω", "dimensionless": "", "degC": "°C"}


def unit_text(unit: str) -> str:
    """Unidade como se escreve, a partir da grafia do pint usada nos arquivos."""
    return _UNIT_TEXT.get(unit, unit.replace("*", "·").replace("^2", "²"))


def _value(x: float | None, unit: str) -> str:
    if x is None:
        return "-"
    gap = "" if unit == "°" else " "
    return f"{num(x)}{gap}{escape(unit)}".strip()


def _status(v: Verdict) -> str:
    css = STATUS_CLASS[v.status]
    icon = '<svg class="icon" viewBox="0 0 16 16" aria-hidden="true">' + STATUS_ICON[css] + "</svg>"
    return f'<span class="status {css}">{icon}<span>{STATUS_LABEL[v.status]}</span></span>'


def _owner(owner: str, library: dict[str, PartBase]) -> str:
    if owner == sampling.SCENARIO:
        return "cenário"
    part = library[owner]
    return escape(f"{part.manufacturer} {part.model}")


def _group(test_id: str) -> str:
    return GROUPS[test_id.split(".")[0]]


# Grafico de margens --------------------------------------------------------


def _margin_chart(judged: list[Verdict]) -> str:
    """Uma linha por teste: faixa de 90% e ponto nominal de capacidade / exigencia,
    em escala logaritmica, com a exigencia marcada em 1x."""
    lows = [1 + v.margin_p05 for v in judged] + [1 + v.margin for v in judged]
    highs = [1 + v.margin_p95 for v in judged] + [1 + v.margin for v in judged]
    lo = min(0.5, *(x for x in lows if x > 0)) / 1.15
    hi = max(2.0, *highs) * 1.15
    span = math.log(hi / lo)

    def pos(ratio: float) -> float:
        ratio = min(max(ratio, lo), hi)
        return 100 * math.log(ratio / lo) / span

    ticks = [t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500) if lo < t < hi]
    grid = "".join(
        f'<i class="tick{" one" if t == 1 else ""}" style="left:{pos(t):.2f}%"></i>' for t in ticks
    )
    rows = []
    for v in judged:
        a, b, m = pos(1 + v.margin_p05), pos(1 + v.margin_p95), pos(1 + v.margin)
        tip = f"{v.title}: {margin_text(v.margin)} de margem; faixa de 90% de {range_text(v)}"
        rows.append(
            f'<div class="mrow" title="{escape(tip)}">'
            f'<div class="mname">{escape(v.title)}</div>'
            f'<div class="track">{grid}'
            f'<i class="band" style="left:{a:.2f}%;width:{max(b - a, 0.6):.2f}%"></i>'
            f'<i class="dot" style="left:{m:.2f}%"></i></div>'
            f'<div class="mval">{margin_text(v.margin)}</div>'
            f"<div>{_status(v)}</div></div>"
        )
    labels = "".join(
        f'<span style="left:{pos(t):.2f}%">'
        f"{'exigência' if t == 1 else num(t, 0 if t >= 1 else 1) + '×'}</span>"
        for t in ticks
    )
    return (
        '<div class="margins">'
        + "".join(rows)
        + f'<div class="mrow axis"><div></div><div class="track labels">{labels}</div>'
        "<div></div><div></div></div></div>"
        '<p class="caption">Capacidade dividida pela exigência, em escala logarítmica. '
        "O ponto é o valor nominal; a barra é a faixa de 90% do Monte Carlo. "
        "À esquerda da linha de exigência o teste não passa.</p>"
    )


# Graficos de linha ---------------------------------------------------------


def _line_chart(title, unit, time, values, reference, ramp_up) -> str:
    w, h, left, right, top, bottom = 320, 196, 44, 12, 16, 28
    lo, hi = min(float(values.min()), reference), max(float(values.max()), reference)
    # Serie que mal sai do lugar (a tensao do barramento): o eixo acompanha a faixa
    # dos dados, senao a curva vira uma reta. Nos outros casos o eixo parte do zero.
    zoomed = lo > 0 and (hi - lo) < 0.2 * hi
    pad = (hi - lo) * 0.15 or 1.0
    hi += pad
    lo = lo - pad if zoomed else min(lo, 0.0)
    t_max = float(time[-1])

    def x(t: float) -> float:
        return left + (w - left - right) * t / t_max

    def y(v: float) -> float:
        return h - bottom - (h - top - bottom) * (v - lo) / (hi - lo)

    step = _nice_step(hi - lo)
    grid_values = [k * step for k in range(math.ceil(lo / step), math.floor(hi / step) + 1)]
    grid = "".join(
        f'<line class="grid" x1="{left}" x2="{w - right}" y1="{y(g):.1f}" y2="{y(g):.1f}"/>'
        f'<text class="axis" x="{left - 6}" y="{y(g) + 3.5:.1f}" text-anchor="end">'
        f"{num(g, 0 if step >= 1 else 1 if step >= 0.1 else 2 if step >= 0.01 else 3)}</text>"
        for g in grid_values
    )
    xticks = "".join(
        f'<text class="axis" x="{x(t):.1f}" y="{h - 10}" text-anchor="middle">{t}</text>'
        for t in range(0, int(t_max) + 1, 2)
    )
    path = "M" + " L".join(f"{x(t):.1f} {y(v):.1f}" for t, v in zip(time, values, strict=True))
    # O rotulo da referencia vai para o lado da linha em que sobra mais espaco.
    label_y = y(reference) - 6 if hi - reference > reference - lo else y(reference) + 14
    points = json.dumps(
        {"t": [round(float(t), 3) for t in time], "v": [round(float(v), 4) for v in values]}
    )
    return (
        f'<figure class="line"><figcaption>{escape(title)} <span>{escape(unit)}</span></figcaption>'
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{escape(title)} ao longo do tempo" '
        f'data-points=\'{points}\' data-unit="{escape(unit)}" data-box="{left},{w - right},'
        f'{top},{h - bottom},{t_max},{lo},{hi}">'
        f"{grid}{xticks}"
        f'<text class="axis" x="{w - right}" y="{h - 10}" text-anchor="end">s</text>'
        f'<line class="mark" x1="{x(ramp_up):.1f}" x2="{x(ramp_up):.1f}" y1="{top}" '
        f'y2="{h - bottom}"/>'
        f'<line class="ref" x1="{left}" x2="{w - right}" y1="{y(reference):.1f}" '
        f'y2="{y(reference):.1f}"/>'
        f'<text class="reflabel" x="{w - right}" y="{label_y:.1f}" text-anchor="end">'
        f"analítico {num(reference)} {escape(unit)}</text>"
        f'<path class="series" d="{path}"/>'
        '<g class="hover" visibility="hidden"><line class="cross"/><circle r="4"/>'
        '<text class="tip"/></g>'
        "</svg></figure>"
    )


def _nice_step(span: float) -> float:
    raw = span / 4
    power = 10 ** math.floor(math.log10(raw))
    return next(m * power for m in (1, 2, 5, 10) if m * power >= raw)


# Secoes ----------------------------------------------------------------------


def _summary(verdicts: list[Verdict]) -> str:
    counts = {s: sum(1 for v in verdicts if v.status is s) for s in Status}
    parts = [
        (counts[Status.PASSA], "passam", "passa"),
        (counts[Status.MARGEM_BAIXA], "com margem baixa", "com margem baixa"),
        (counts[Status.NAO_PASSA], "não passam", "não passa"),
        (counts[Status.NAO_AVALIADO] + counts[Status.NAO_VALIDADO], "sem veredito", "sem veredito"),
    ]
    return "".join(
        f'<div class="stat"><b>{n}</b><span>{one if n == 1 else many}</span></div>'
        for n, many, one in parts
    )


def _verdict_table(verdicts: list[Verdict], library) -> str:
    rows, group = [], None
    for v in verdicts:
        if _group(v.test_id) != group:
            group = _group(v.test_id)
            rows.append(f'<tr class="group"><th colspan="8">{group}</th></tr>')
        if v.margin is None:
            rows.append(
                f"<tr><td>{escape(v.title)}</td><td>{_status(v)}</td>"
                f'<td class="n">{_value(v.capacity, v.unit)}</td>'
                f'<td class="n">{_value(v.demand, v.unit)}</td>'
                '<td class="n">-</td><td class="n">-</td><td class="n">-</td><td>-</td></tr>'
            )
            continue
        top = v.drivers[0] if v.drivers else None
        moves = (
            f"{FIELD_LABEL.get(top.parameter, top.parameter)}, {_owner(top.owner, library)}"
            if top
            else "-"
        )
        rows.append(
            f"<tr><td>{escape(v.title)}</td><td>{_status(v)}</td>"
            f'<td class="n">{_value(v.capacity, v.unit)}</td>'
            f'<td class="n">{_value(v.demand, v.unit)}</td>'
            f'<td class="n">{margin_text(v.margin)}</td>'
            f'<td class="n">{range_text(v)}</td>'
            f'<td class="n">{v.pass_fraction * 100:.0f}%</td>'
            f"<td>{moves}</td></tr>"
        )
    return (
        '<div class="scroll"><table><thead><tr><th>Teste</th><th>Veredito</th>'
        '<th class="n">Entrega</th><th class="n">Exige</th><th class="n">Margem</th>'
        '<th class="n">Faixa de 90%</th><th class="n">Passa em</th>'
        "<th>O que mais move a margem</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def _detail(v: Verdict, library) -> str:
    out = [
        f"<article><header><h3>{escape(v.title)}</h3>{_status(v)}</header>"
        f"<p>{escape(v.explanation)}</p>"
    ]
    if v.margin is not None:
        confidence = (
            f"Confiança: <b>{CONFIDENCE_LABEL[v.confidence.value]}</b>, a pior entre os "
            "parâmetros que movem a margem."
            if v.confidence
            else "Nenhum parâmetro incerto move esta margem."
        )
        out.append(
            f"<p>Margem de {margin_text(v.margin)}; em {v.pass_fraction * 100:.0f}% das "
            f"{v.samples} amostras o teste passa. {confidence}</p>"
        )
    if v.drivers:
        rows = "".join(
            f"<tr><td>{FIELD_LABEL.get(d.parameter, d.parameter)}</td>"
            f"<td>{_owner(d.owner, library)}</td>"
            f'<td><span class="conf {d.confidence.value}">{CONFIDENCE_LABEL[d.confidence.value]}'
            f'</span></td><td class="n">{num(d.elasticity, 2).replace("-", "−")}%</td>'
            f'<td class="n">{d.variance_share * 100:.0f}%</td></tr>'
            for d in v.drivers
        )
        out.append(
            '<div class="scroll"><table class="small"><thead><tr><th>Parâmetro</th><th>De</th>'
            '<th>Confiança</th><th class="n">Efeito de +1%</th>'
            '<th class="n">Parte da incerteza</th></tr></thead>'
            f"<tbody>{rows}</tbody></table></div>"
        )
    if v.status in (Status.NAO_PASSA, Status.MARGEM_BAIXA):
        if v.suggestions:
            items = []
            for s in v.suggestions:
                cost = (
                    f", {s.cost_delta:+.2f} {s.currency}".replace(".", ",").replace("-", "−")
                    if s.cost_delta is not None
                    else ", diferença de custo desconhecida"
                )
                items.append(
                    f"<li>Trocar {_owner(s.replace_part_id, library)} por "
                    f"{_owner(s.with_part_id, library)}: {escape(s.effect)}{cost}. "
                    "Recalculado com a peça trocada; o encaixe mecânico não foi conferido.</li>"
                )
            out.append(f'<ul class="notes">{"".join(items)}</ul>')
        elif v.bottleneck_part_id:
            out.append(
                f'<p class="muted">A peça que limita é {_owner(v.bottleneck_part_id, library)}. '
                "A biblioteca não tem outra peça da mesma categoria que melhore esta margem.</p>"
            )
    if v.notes:
        out.append(
            '<ul class="notes">' + "".join(f"<li>{escape(n)}</li>" for n in v.notes) + "</ul>"
        )
    out.append("</article>")
    return "".join(out)


def _details(verdicts: list[Verdict], library) -> str:
    out, group = [], None
    for v in verdicts:
        if _group(v.test_id) != group:
            group = _group(v.test_id)
            out.append(f'<h2 class="sub">{group}</h2>')
        out.append(_detail(v, library))
    return "".join(out)


def _sim_section(sim: SimCheck | None) -> str:
    if sim is None:
        return (
            "<section><h2>Conferência na simulação</h2>"
            '<p class="muted">Não rodada neste relatório.</p></section>'
        )
    rows = "".join(
        f"<tr><td>{escape(r.label)}</td>"
        f'<td class="n">{_value(r.analytic, r.unit)}</td>'
        f'<td class="n">{_value(r.simulated, r.unit)}</td>'
        f'<td class="n">{r.difference * 100:+.1f}%</td></tr>'.replace(".", ",").replace("+", "+")
        for r in sim.rows
    )
    by_label = {r.label: r for r in sim.rows}
    charts = ""
    if "Velocidade" in by_label:
        charts = (
            '<div class="charts">'
            + "".join(
                _line_chart(
                    title, unit, sim.time, values, by_label[label].analytic, sim.ramp_up_time
                )
                for title, unit, values, label in (
                    ("Velocidade morro acima", "m/s", sim.speed, "Velocidade"),
                    ("Tensão do barramento", "V", sim.bus_voltage, "Tensão do barramento"),
                    ("Corrente por motor", "A", sim.motor_current, "Corrente por motor"),
                )
            )
            + (
                '</div><p class="caption">Subida a partir do repouso na inclinação de trabalho. '
                f"O comando sobe de zero ao máximo em {num(sim.ramp_up_time, 0)} s "
                "(linha vertical). A linha horizontal é o valor analítico de regime.</p>"
            )
        )
    flags = {
        "driver_undervoltage": "o driver desligou por subtensão",
        "driver_current_limited": "o driver limitou a corrente",
        "battery_over_max_discharge": "a bateria passou da corrente máxima de descarga",
        "battery_depleted": (
            "a carga pedida passou da capacidade da bateria; o que vem depois disso não vale"
        ),
        "world_approximate": (
            "o piso usa um modelo aproximado, não validado contra ensaio; trate tração e "
            "consumo como estimativa"
        ),
        "fluid_drag_limited": (
            "o arrasto do fluido foi limitado para a conta não divergir; o resultado não é "
            "válido, reduza o passo da simulação"
        ),
    }
    notes = [f"Na simulação, {flags.get(k, k)}." for k, on in sim.flags.items() if on]
    notes += [n[0].upper() + n[1:] + "." for n in sim.notes]
    if not sim.climbed:
        notes.insert(0, "Na simulação o robô não sobe a inclinação de trabalho.")
    note_list = (
        '<ul class="notes">' + "".join(f"<li>{escape(n)}</li>" for n in notes) + "</ul>"
        if notes
        else ""
    )
    return (
        "<section><h2>Conferência na simulação</h2>"
        "<p>O Monte Carlo usa os modelos analíticos de regime. Aqui o projeto nominal roda na "
        f"simulação completa, a {num(math.degrees(sim.slope), 1)}°, e os dois resultados ficam "
        "lado a lado.</p>"
        '<div class="scroll"><table class="small"><thead><tr><th>Grandeza</th>'
        '<th class="n">Analítico</th><th class="n">Simulado</th><th class="n">Diferença</th>'
        f"</tr></thead><tbody>{rows}</tbody></table></div>{charts}{note_list}</section>"
    )


def _bom_section(assessment: Assessment) -> str:
    bom = assessment.bom
    rows = []
    for line in bom.lines:
        offer = line.offer
        price = f"{offer.price:.2f} {offer.currency}".replace(".", ",") if offer else "sem preço"
        subtotal = (
            f"{offer.price * line.quantity:.2f} {offer.currency}".replace(".", ",")
            if offer
            else "sem preço"
        )
        supplier = "-"
        if offer:
            name = escape(offer.supplier)
            supplier = f'<a href="{escape(offer.url)}">{name}</a>' if offer.url else name
            supplier += f' <span class="muted">em {offer.checked_on.strftime("%d/%m/%Y")}</span>'
        mass = f"{num(line.unit_mass * 1000, 0)} g" if line.unit_mass is not None else "-"
        rows.append(
            f"<tr><td>{escape(line.model)}<br><code>{escape(line.part_id)}</code></td>"
            f'<td class="n">{line.quantity}</td><td class="n">{mass}</td>'
            f'<td class="n">{price}</td><td class="n">{subtotal}</td><td>{supplier}</td></tr>'
        )
    totals = (
        ", ".join(f"{v:.2f} {c}".replace(".", ",") for c, v in bom.cost_by_currency.items())
        or "sem preço"
    )
    rows.append(
        '<tr class="total"><td>Total das peças</td><td></td>'
        f'<td class="n">{num(bom.parts_mass * 1000, 0)} g</td><td></td>'
        f'<td class="n">{totals}</td><td></td></tr>'
        "<tr><td>Estrutura (chassi, rodas)</td><td></td>"
        f'<td class="n">{num(bom.structure_mass * 1000, 0)} g</td><td></td>'
        '<td class="n">sem preço</td><td></td></tr>'
    )
    return (
        "<section><h2>Lista de materiais</h2>"
        '<div class="scroll"><table><thead><tr><th>Peça</th><th class="n">Qtd.</th>'
        '<th class="n">Massa un.</th><th class="n">Preço un.</th><th class="n">Subtotal</th>'
        "<th>Fornecedor</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div></section>"
    )


def _source(q: Quantity) -> str:
    bits = []
    if q.source.url:
        page = f", p. {q.source.page}" if q.source.page else ""
        host = q.source.url.split("/")[2] if "//" in q.source.url else q.source.url
        bits.append(f'<a href="{escape(q.source.url)}">{escape(host)}</a>{page}')
    if q.source.note:
        bits.append(escape(q.source.note))
    return "; ".join(bits) or "-"


def _parameter_rows(owner: str, fields, tolerances) -> str:
    rows = []
    for name, q in fields:
        p = tolerances.get((owner, name))
        if p is None:
            tolerance = "exato" if q.tol_rel == 0 else "não sorteado"
        else:
            tolerance = f"±{p.tolerance * 100:.0f}%" + (" (padrão)" if p.default_tolerance else "")
        rows.append(
            f"<tr><td>{FIELD_LABEL.get(name, name)}</td>"
            f'<td class="n">{f"{q.value:g}".replace(".", ",")} {escape(unit_text(q.unit))}</td>'
            f'<td><span class="conf {q.confidence.value}">'
            f"{CONFIDENCE_LABEL[q.confidence.value]}</span></td>"
            f'<td class="n">{tolerance}</td><td class="src">{_source(q)}</td></tr>'
        )
    return "".join(rows)


def _sources_section(assessment, robot: Robot, library, scenario: Scenario) -> str:
    tolerances = {p.key: p for p in assessment.parameters}
    head = (
        '<div class="scroll"><table class="small"><thead><tr><th>Parâmetro</th>'
        '<th class="n">Valor</th><th>Confiança</th><th class="n">Tolerância</th><th>Fonte</th>'
        "</tr></thead><tbody>"
    )
    out = ["<section><h2>Parâmetros e fontes</h2>"]
    for part_id in sorted({m.part for m in robot.mounts}):
        part = library[part_id]
        fields = [
            (name, getattr(part, name))
            for name in type(part).model_fields
            if isinstance(getattr(part, name), Quantity)
        ]
        review = "revisada" if part.review_status.value == "aprovado" else "ainda não revisada"
        out.append(
            f"<h3>{escape(part.manufacturer)} {escape(part.model)} "
            f'<span class="muted">{review}</span></h3>'
            + head
            + _parameter_rows(part_id, fields, tolerances)
            + "</tbody></table></div>"
        )
    out.append(
        f"<h3>Cenário: {escape(scenario.name)}</h3>"
        + head
        + _parameter_rows(sampling.SCENARIO, [("friction", scenario.world.friction)], tolerances)
        + "</tbody></table></div></section>"
    )
    return "".join(out)


def _mission_line(mission: Mission) -> str:
    bits = [f"inclinação de trabalho de {num(math.degrees(mission.slope), 1)}°"]
    if mission.payload:
        bits.append(f"carga útil de {num(mission.payload.mass, 2)} kg")
    return ", ".join(bits)


def _method(assessment: Assessment) -> str:
    discarded = (
        f" {assessment.discarded} amostras foram descartadas porque o projeto sorteado não "
        "pôde ser avaliado."
        if assessment.discarded
        else ""
    )
    return (
        '<section><h2>Como ler</h2><ul class="notes">'
        "<li>Margem é a capacidade dividida pela exigência, menos um. Folgas acima de 200% "
        "aparecem como múltiplo da exigência.</li>"
        f"<li>Não passa: margem nominal negativa. Margem baixa: menos de {LOW_MARGIN * 100:.0f}% "
        "de folga, ou mais de 5% das amostras não passam. Sem veredito: falta o requisito, "
        "falta o dado na peça ou o módulo ainda não existe; o texto do teste diz qual.</li>"
        f"<li>Monte Carlo com {assessment.samples} amostras (semente {assessment.seed}) sobre "
        f"{len(assessment.parameters)} parâmetros. Cada tolerância é lida como a faixa de 95% "
        f"de uma lognormal; sem tolerância declarada vale o padrão por confiança (datasheet "
        f"10%, medido 5%, estimado 30%).{discarded}</li>"
        "<li>Todas as unidades de uma mesma peça variam juntas, e os parâmetros são sorteados "
        "de forma independente. As massas e cotas da estrutura são de projeto e não são "
        "sorteadas.</li>"
        "<li>Efeito de +1%: quanto a razão entre capacidade e exigência muda quando o "
        "parâmetro cresce 1%. Parte da incerteza: quanto da variação da margem no Monte Carlo "
        "acompanha aquele parâmetro.</li>"
        "<li>Os modelos de regime não incluem resistência ao rolamento nem o consumo dos "
        "eletrônicos fixos.</li></ul></section>"
    )


def render(
    assessment: Assessment,
    robot: Robot,
    library: dict[str, PartBase],
    scenario: Scenario,
    mission: Mission,
    sim: SimCheck | None = None,
    generated: date | None = None,
) -> str:
    generated = generated or date.today()
    verdicts = assessment.verdicts
    judged = [v for v in verdicts if v.margin is not None]
    unreviewed = sorted(
        {m.part for m in robot.mounts if library[m.part].review_status.value != "aprovado"}
    )
    warning = (
        f'<p class="warn-note">{len(unreviewed)} das peças deste robô ainda não foram revisadas '
        "por uma pessoa. Os vereditos valem o que esses arquivos valerem.</p>"
        if unreviewed
        else ""
    )
    chart = _margin_chart(judged) if judged else ""
    body = (
        f'<header class="top"><p class="kicker">bancada {escape(__version__)} · relatório de '
        f"vereditos · {generated.strftime('%d/%m/%Y')}</p>"
        f"<h1>{escape(robot.name)}</h1>"
        f'<p class="lede">Missão: {escape(mission.name)}. Cenário: {escape(scenario.name)}, '
        f"{_mission_line(mission)}.</p></header>"
        f'<section class="stats">{_summary(verdicts)}</section>{warning}'
        f"<section><h2>Margem por teste</h2>{chart}</section>"
        f"<section><h2>Vereditos</h2>{_verdict_table(verdicts, library)}</section>"
        f'<section class="details"><h2>Cada teste</h2>{_details(verdicts, library)}</section>'
        f"{_sim_section(sim)}{_bom_section(assessment)}"
        f"{_sources_section(assessment, robot, library, scenario)}{_method(assessment)}"
    )
    return (
        '<!DOCTYPE html><html lang="pt-BR"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{escape(robot.name)}: relatório de vereditos</title>"
        f"<style>{CSS}</style></head><body><main>{body}</main>"
        f"<script>{SCRIPT}</script></body></html>"
    )


CSS = """
:root{color-scheme:light;--bg:#fbfbfa;--surface:#fff;--line:rgba(27,29,31,.1);
--text:#1b1d1f;--text2:#565b60;--text3:#868b90;--accent:#1b64be;--series:#257de0;
--ok:#0b7a1e;--warn:#8a5a00;--bad:#b3261e;--band:rgba(37,125,224,.28)}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#141516;--surface:#1b1c1e;
--line:rgba(236,238,240,.12);--text:#eceef0;--text2:#a9aeb3;--text3:#7d8388;--accent:#6aabf1;
--series:#338ced;--ok:#4cc35f;--warn:#e0a83a;--bad:#f0807a;--band:rgba(51,140,237,.34)}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);
font:400 15px/1.55 ui-sans-serif,"Segoe UI",system-ui,sans-serif;
font-variant-numeric:tabular-nums}
main{max-width:1040px;margin:0 auto;padding:48px 32px 96px}
h1{font-size:32px;line-height:1.2;font-weight:600;margin:4px 0 8px}
h2{font-size:20px;font-weight:600;margin:0 0 16px}
h2.sub{font-size:13px;font-weight:500;color:var(--text3);margin:32px 0 4px}
h3{font-size:15px;font-weight:600;margin:0}
p{margin:0 0 12px}
section{margin-top:56px}
a{color:var(--accent);text-decoration:none}a:hover{text-decoration:underline}
a:focus-visible{outline:2px solid var(--accent);outline-offset:2px;border-radius:4px}
code,td.n,.mval,.kicker,.axis,.tip,.labels{
font-family:ui-monospace,"Cascadia Mono",Consolas,monospace}
code{font-size:12px;color:var(--text3)}
.kicker{font-size:12px;color:var(--text3);margin:0}
.lede{color:var(--text2);max-width:68ch;margin:0}
.muted,.caption{color:var(--text3)}
.caption{font-size:13px;max-width:76ch;margin-top:12px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:0;margin-top:32px;
border-top:1px solid var(--line);border-bottom:1px solid var(--line)}
.stat{padding:16px 16px 16px 0}
.stat+.stat{padding-left:16px;border-left:1px solid var(--line)}
.stat b{display:block;font-size:28px;line-height:1.1;font-weight:600}
.stat span{font-size:13px;color:var(--text2)}
.warn-note{margin:16px 0 0;font-size:13px;color:var(--text2);padding-left:12px;
border-left:2px solid var(--warn)}
.status{display:inline-flex;align-items:center;gap:6px;font-size:13px;font-weight:500;
white-space:nowrap}
.icon{width:16px;height:16px;fill:none;stroke:currentColor;stroke-width:1.5;
stroke-linecap:round;stroke-linejoin:round;flex:none}
.status.ok{color:var(--ok)}.status.warn{color:var(--warn)}.status.bad{color:var(--bad)}
.status.none{color:var(--text3)}
.margins{background:var(--surface);border:1px solid var(--line);border-radius:12px;
padding:16px 20px 8px}
.mrow{display:grid;grid-template-columns:200px minmax(0,1fr) 64px 124px;gap:16px;
align-items:center;height:32px}
.mrow:hover:not(.axis) .mname{color:var(--text)}
.mname{font-size:13px;color:var(--text2);white-space:nowrap;overflow:hidden;
text-overflow:ellipsis}
.mval{font-size:13px;text-align:right}
.track{position:relative;height:32px}
.track i{position:absolute;display:block}
.tick{top:0;bottom:0;width:1px;background:var(--line)}
.tick.one{background:var(--text3)}
.band{top:13px;height:6px;border-radius:3px;background:var(--band)}
.dot{top:11px;width:10px;height:10px;margin-left:-5px;border-radius:50%;
background:var(--series);box-shadow:0 0 0 2px var(--surface)}
.axis{height:24px}
.labels span{position:absolute;top:4px;transform:translateX(-50%);font-size:11px;
color:var(--text3);white-space:nowrap}
.scroll{overflow-x:auto}
table{width:100%;min-width:720px;border-collapse:collapse;font-size:13px}
th,td{text-align:left;padding:8px 12px 8px 0;border-bottom:1px solid var(--line);
vertical-align:top}
thead th{font-weight:500;color:var(--text3);white-space:nowrap}
th.n,td.n{text-align:right;white-space:nowrap;font-size:12.5px}
tr.group th{padding-top:20px;font-weight:500;color:var(--text3);border-bottom-color:transparent}
tr.total td{font-weight:600}
table.small{margin:12px 0;min-width:480px}
td.src{color:var(--text2);max-width:420px}
.conf{font-size:12px;color:var(--text2);white-space:nowrap}
.conf::before{content:"";display:inline-block;width:6px;height:6px;border-radius:50%;
margin-right:6px;background:var(--text3);vertical-align:1px}
.conf.medido::before{background:var(--ok)}.conf.estimado::before{background:var(--warn)}
.details article{padding:20px 0;border-bottom:1px solid var(--line);max-width:820px}
.details header{display:flex;align-items:baseline;justify-content:space-between;gap:16px;
margin-bottom:8px}
.details p{color:var(--text2)}
.notes{margin:8px 0 0;padding-left:20px;color:var(--text2);font-size:13px;max-width:76ch}
.notes li{margin:4px 0}
section>h3{margin:28px 0 4px}
section>h3 .muted{font-weight:400;font-size:13px;margin-left:8px}
.charts{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;margin-top:20px}
figure{margin:0;background:var(--surface);border:1px solid var(--line);border-radius:12px;
padding:12px 12px 4px}
figcaption{font-size:13px;font-weight:500;margin-bottom:4px}
figcaption span{color:var(--text3);font-weight:400}
figure svg{display:block;width:100%;height:auto;touch-action:none}
.grid{stroke:var(--line);stroke-width:1}
.mark{stroke:var(--line);stroke-width:1}
.ref{stroke:var(--text3);stroke-width:1}
.series{fill:none;stroke:var(--series);stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.axis,.reflabel{font-size:10.5px;fill:var(--text3)}
.reflabel{fill:var(--text2);font-family:inherit}
.hover .cross{stroke:var(--text3);stroke-width:1}
.hover circle{fill:var(--series);stroke:var(--surface);stroke-width:2}
.tip{font-size:11px;fill:var(--text);paint-order:stroke;stroke:var(--surface);stroke-width:4px}
@media (max-width:760px){main{padding:32px 16px 64px}h1{font-size:26px}
.stats{grid-template-columns:repeat(2,1fr)}
.stat:nth-child(3){padding-left:0;border-left:0}
.stat:nth-child(n+3){border-top:1px solid var(--line)}
.mrow{grid-template-columns:minmax(0,1fr) 56px 16px;gap:0 12px;height:auto;padding:8px 0}
.mrow>.mname{grid-column:1}.mrow>.mval{grid-column:2;grid-row:1}
.mrow>div:last-child{grid-column:3;grid-row:1}.mrow .status span{display:none}
.mrow>.track{grid-column:1/-1;grid-row:2}
.mrow.axis{padding:0}.mrow.axis>div:not(.track){display:none}.mrow.axis>.track{grid-row:1}
.charts{grid-template-columns:1fr}}
@media print{body{background:#fff}main{padding:0;max-width:none}
section{break-inside:avoid-page}.details article{break-inside:avoid}}
"""

# Cruz e valor sob o cursor nos graficos de linha.
SCRIPT = """
document.querySelectorAll('figure.line svg').forEach(function(svg){
  var d=JSON.parse(svg.dataset.points),b=svg.dataset.box.split(',').map(Number);
  var g=svg.querySelector('.hover'),line=g.querySelector('line'),dot=g.querySelector('circle'),
      tip=g.querySelector('text'),unit=svg.dataset.unit;
  function move(e){
    var r=svg.getBoundingClientRect(),px=(e.clientX-r.left)*320/r.width;
    var t=Math.max(0,Math.min(b[4],(px-b[0])/(b[1]-b[0])*b[4])),i=0,best=1e9;
    for(var k=0;k<d.t.length;k++){var q=Math.abs(d.t[k]-t);if(q<best){best=q;i=k;}}
    var x=b[0]+(b[1]-b[0])*d.t[i]/b[4],y=b[3]-(b[3]-b[2])*(d.v[i]-b[5])/(b[6]-b[5]);
    line.setAttribute('x1',x);line.setAttribute('x2',x);
    line.setAttribute('y1',b[2]);line.setAttribute('y2',b[3]);
    dot.setAttribute('cx',x);dot.setAttribute('cy',y);
    var right=x>b[1]-96;
    tip.setAttribute('x',right?x-8:x+8);tip.setAttribute('y',Math.max(b[2]+10,y-10));
    tip.setAttribute('text-anchor',right?'end':'start');
    tip.textContent=d.v[i].toFixed(2).replace('.',',')+' '+unit+' em '+
      d.t[i].toFixed(2).replace('.',',')+' s';
    g.setAttribute('visibility','visible');
  }
  svg.addEventListener('pointermove',move);svg.addEventListener('pointerdown',move);
  svg.addEventListener('pointerleave',function(){g.setAttribute('visibility','hidden');});
});
"""
