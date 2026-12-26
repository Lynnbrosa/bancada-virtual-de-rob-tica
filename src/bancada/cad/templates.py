"""Modelos parametricos prontos da oficina (Fase 6B, item 6).

Cada funcao le cotas de uma peca da biblioteca (pontos de fixacao e corpo de
reserva) e devolve um `Template`: o documento da oficina (`PecaDoc`, a arvore de
features editavel, nao um solido pronto), de onde veio cada parametro (`origins`) e
avisos para quem vai fabricar (`notes`).

Regras deste arquivo:

- Toda cota lida de uma peca vira um parametro do documento com o valor lido, em
  texto com unidade, e uma entrada em `origins` dizendo a peca e o campo. O schema
  do documento nao tem lugar para a origem de um parametro, por isso ela vai ao lado.
  Chaves de `origins`: o nome do parametro, ou "feature:<id>.<campo>" para o que o
  schema guarda como inteiro fora dos parametros (a contagem de um padrao).
- Toda cota de projeto (espessura, folga, margem) e um parametro com valor padrao,
  que a funcao aceita como opcao em texto com unidade ("4 mm").
- O avaliador de expressoes nao tem raiz nem trigonometria. Onde a geometria
  precisaria delas, a arvore usa `padrao_circular` e `padrao_linear` em vez de
  coordenadas calculadas, e o que sobra (um unico diametro, `d_miolo`) e calculado
  aqui e marcado em `origins` como calculado.
- A origem do referencial de cada modelo fica no ponto de encaixe principal (o
  centro do circulo de furos na face que toca o motor, a boca do furo D, o assento
  da bateria), com a espessura crescendo para longe dele.

Limites conhecidos (valem para todos os modelos):

- Os pontos de fixacao (`mounts`) do documento sao numeros fixos, calculados com os
  valores padrao dos parametros. Quem mudar um parametro na oficina muda o solido,
  nao os pontos. O ponto principal de cada modelo fica na origem e nao depende de
  parametro; os outros dependem (cada funcao diz quais). Gerar o modelo de novo com
  a opcao trocada atualiza tudo.
- `furo` posiciona pelo centroide da face (ver bancada.cad.build). Aqui `furo` so e
  usado em face cujo centroide e conhecido e nao muda com os cortes anteriores;
  o resto dos cortes usa ferramentas em coordenadas absolutas (esboco em plano
  nomeado, extrudar, subtracao).
- Nenhum modelo foi impresso nem montado. As folgas padrao sao valores de projeto,
  nao medidos em impressora nenhuma.

Conferencia de interferencia: `envelope_solid` monta o corpo de reserva de uma peca
como solido do kernel, `place` aplica a pose devolvida por `bancada.robot.fit.solve`
e `interference_volume` mede a intersecao booleana. O corpo de reserva sao as caixas
e os cilindros do datasheet, nao o modelo do fabricante.

build123d so e importado dentro das funcoes que constroem solido.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import yaml

from bancada.cad.build import TAP_DRILL_MM, load_kernel
from bancada.cad.expr import ExprError, Value, evaluate, resolve_params
from bancada.cad.schema import PecaDoc
from bancada.core.quantity import Quantity
from bancada.parts.geometry import (
    EnvelopeBox,
    EnvelopeCylinder,
    MountPoint,
    MountType,
)
from bancada.robot.fit import MAX_SHAFT_CLEARANCE, Frame, compatible, mount_frame

MM_PER_M = 1000.0

# Furo passante para parafuso metrico, em mm: serie media da ISO 273 (diametro do
# furo de passagem por rosca). A linha M3 -> 3,4 mm e a mesma citada em
# bancada.robot.fit (MAX_CIRCLE_MISMATCH). As nove linhas foram conferidas em
# 2026-12-24 na tabela da secao 2 da IS 1821:1987, que e identica a ISO 273:1979:
# law.resource.org/pub/in/bis/S01/is.1821.1987.pdf (pagina 6 do PDF).
CLEARANCE_HOLE_MM: dict[str, float] = {
    "M2": 2.4,
    "M2.5": 2.9,
    "M3": 3.4,
    "M4": 4.5,
    "M5": 5.5,
    "M6": 6.6,
    "M8": 9.0,
    "M10": 11.0,
    "M12": 13.5,
}

# Canal de o-ring para vedacao estatica de face (o anel e apertado entre o fundo do
# canal e a tampa plana). Regra de projeto, com d2 o diametro da secao do anel:
#
#   profundidade do canal = (1 - ORING_SQUEEZE) * d2
#   largura do canal      = ORING_WIDTH_FACTOR * d2
#
# Fonte: Parker O-Ring Handbook, ORD 5700, Design Chart 4-3 (canal de vedacao de
# face), p. 4-18, lido em 2026-12-24 em
# mfc.arizona.edu/sites/default/files/2022-02/parker_o-ring_handbook.pdf (pagina 98
# do PDF). O manual nao da fatores: da profundidade e largura por secao de anel. Os
# dois fatores abaixo sao simplificacao da bancada sobre essa tabela:
# - compressao: a tabela da de 19% a 32% (secao de 1,78 mm) e de 20% a 30% (2,62 e
#   3,53 mm). 25% fica dentro da faixa de profundidade de todas as secoes;
# - largura: 1,35 so cai dentro da faixa "liquidos" para 2,62 e 5,33 mm. Para
#   1,78 mm a tabela pede mais (1,44 a 1,53; vacuo e gases, 1,20 a 1,27) e para as
#   outras um pouco menos (ate 1,345 em 3,53 mm). Em todas fica entre o minimo de
#   gases e o maximo de liquidos. Anel fino com liquido que incha a borracha: use a
#   largura da tabela, pelo parametro fator_largura.
# tests/test_cad_templates.py confere os fatores contra a tabela, secao por secao.
ORING_SQUEEZE = 0.25
ORING_WIDTH_FACTOR = 1.35
# Raio interno minimo do canal nos cantos, em multiplos da secao, para o anel nao
# dobrar: no minimo 3, idealmente 6 (mesmo manual, secao 4.3, p. 4-3).
ORING_CORNER_FACTOR = 3.0
# Ocupacao maxima do canal pelo anel (area da secao do anel sobre a area da secao do
# canal). Acima disso nao sobra espaco para o anel se deformar nem dilatar. O manual
# pede de 60% a 85%, com 75% de ideal (secao 3.7, p. 3-9).
ORING_MAX_FILL = 0.85

# Volume de intersecao, em mm^3, abaixo do qual duas pecas sao consideradas sem
# interferencia. 1e-6 mm^3 e o volume de um cubo de 0,01 mm de lado: muito acima do
# ruido do kernel (tolerancia padrao do OpenCascade de 1e-7 mm; faces encostadas
# devolvem intersecao vazia) e muito abaixo de qualquer interferencia que importe
# numa montagem (uma folga de 0,1 mm estourada em 1 mm^2 de area ja da 0,1 mm^3).
INTERFERENCE_TOL_MM3 = 1e-6

# Quanto uma ferramenta de corte passa alem do material, em mm, para o corte nao
# ter faces coincidentes com as da peca.
_CUT_OVERSHOOT = "1 mm"
_LENGTH_UNITS = ("um", "mm", "cm", "m", "in", "ft")
_DESIGN_NOTE = "cota de projeto do modelo paramétrico da bancada"


class TemplateError(ValueError):
    """O modelo nao pode ser gerado com essa peca ou essas opcoes. Mensagem em
    portugues, para a tela."""


@dataclass(frozen=True)
class Template:
    """Um modelo gerado: o documento da oficina e de onde veio cada cota."""

    doc: PecaDoc
    # parametro (ou "feature:<id>.<campo>") -> "peca X, campo Y (confianca)".
    origins: dict[str, str]
    # Avisos em portugues para quem vai fabricar ou montar.
    notes: tuple[str, ...] = ()


# --- Leitura das pecas --------------------------------------------------------------


def _num(x: float) -> str:
    x = round(float(x), 9)
    if x == 0:
        x = 0.0
    return f"{x:.10g}"


def _mm_text(mm: float) -> str:
    return f"{_num(mm)} mm"


def _pt_mm(mm: float) -> str:
    """Comprimento para texto que a pessoa le (avisos e erros): virgula decimal."""
    return _num(mm).replace(".", ",") + " mm"


def _quantity_text(q: Quantity) -> str:
    """Texto da cota lida, na unidade do arquivo da peca quando a oficina a aceita."""
    if q.unit in _LENGTH_UNITS:
        return f"{_num(q.value)} {q.unit}"
    return _mm_text(q.si * MM_PER_M)


def _origin(part: Any, field: str, q: Any = None) -> str:
    text = f"peça {part.id}, {field}"
    if q is None:
        return text
    conf = getattr(q.confidence, "value", str(q.confidence))
    tol = getattr(q, "tol_rel", None)
    if tol:
        return f"{text} ({conf}, tolerância declarada de {tol:.0%})"
    return f"{text} ({conf})"


def _mount(part: Any, name: str, kind: MountType) -> MountPoint:
    for m in part.mounts:
        if m.name == name:
            if m.type is not kind:
                raise TemplateError(
                    f"o ponto '{name}' da peça {part.id} é do tipo {m.type.value}; este modelo "
                    f"precisa de um ponto do tipo {kind.value}"
                )
            return m
    raise TemplateError(f"a peça {part.id} não tem o ponto de fixação '{name}'")


def _envelope_index(part: Any, name: str) -> int:
    for i, item in enumerate(part.envelope):
        if item.name == name:
            return i
    raise TemplateError(f"o corpo de reserva (envelope) da peça {part.id} não tem a forma '{name}'")


def _cylinder(part: Any, name: str) -> tuple[int, EnvelopeCylinder]:
    i = _envelope_index(part, name)
    item = part.envelope[i]
    if not isinstance(item, EnvelopeCylinder):
        raise TemplateError(f"a forma '{name}' da peça {part.id} não é um cilindro")
    return i, item


def envelope_frame(item: Any) -> Frame:
    """Referencial de uma forma do corpo de reserva, escrito no referencial da peca."""
    x, y, z = item.at.rotation()
    return Frame(np.column_stack([x, y, z]), np.array(item.at.xyz_si))


# --- Parametros e pedacos do documento ------------------------------------------------


def _values(params: Mapping[str, str], numbers: Iterable[str] = ()) -> dict[str, Value]:
    """Resolve os parametros e confere que sao comprimentos (menos os de `numbers`)."""
    try:
        values = resolve_params(dict(params))
    except ExprError as exc:
        raise TemplateError(str(exc)) from exc
    pure = set(numbers)
    for name, v in values.items():
        want = "numero" if name in pure else "comprimento"
        if v.kind != want:
            hint = "um número sem unidade" if want == "numero" else "um comprimento, como '3 mm'"
            raise TemplateError(f"parâmetro '{name}': '{params[name]}' tem que ser {hint}")
    return values


def _length_option(text: Any, what: str) -> str:
    """Confere uma opcao de comprimento ('4 mm') e devolve o texto."""
    if isinstance(text, bool) or not isinstance(text, str):
        raise TemplateError(f"{what}: escreva o comprimento em texto com unidade, como '4 mm'")
    try:
        v = evaluate(text)
    except ExprError as exc:
        raise TemplateError(f"{what}: {exc}") from exc
    if v.kind != "comprimento":
        raise TemplateError(f"{what}: '{text}' tem que ser um comprimento, como '4 mm'")
    return text


def _clearance_hole(thread: str) -> float:
    if thread not in CLEARANCE_HOLE_MM:
        known = ", ".join(CLEARANCE_HOLE_MM)
        raise TemplateError(f"rosca '{thread}' fora da tabela de furos passantes ({known})")
    return CLEARANCE_HOLE_MM[thread]


def _tap_drill(thread: str) -> float:
    if thread not in TAP_DRILL_MM:
        known = ", ".join(TAP_DRILL_MM)
        raise TemplateError(f"rosca '{thread}' fora da tabela de brocas ({known})")
    return TAP_DRILL_MM[thread]


def _sketch(fid: str, plane: str, entities: list[dict], offset: str | None = None) -> dict:
    out: dict[str, Any] = {"id": fid, "op": "esboco", "plane": plane, "entities": entities}
    if offset is not None:
        out["offset"] = offset
    return out


def _rect(w: str, h: str, center: tuple[str, str] | None = None, mode: str | None = None) -> dict:
    ent: dict[str, Any] = {"w": w, "h": h}
    if center is not None:
        ent["center"] = list(center)
    if mode is not None:
        ent["mode"] = mode
    return {"retangulo": ent}


def _circle(d: str, center: tuple[str, str] | None = None) -> dict:
    ent: dict[str, Any] = {"d": d}
    if center is not None:
        ent["center"] = list(center)
    return {"circulo": ent}


def _line(a: tuple[str, str], b: tuple[str, str]) -> dict:
    return {"linha": {"start": list(a), "end": list(b)}}


def _extrude(fid: str, sketch: str, distance: str, **extra: Any) -> dict:
    return {"id": fid, "op": "extrudar", "sketch": sketch, "distance": distance, **extra}


def _face(feature: str, direction: str) -> dict:
    return {"face_de": feature, "direcao": direction}


def _at(xyz_mm: tuple[float, float, float], axis: tuple, ref: tuple, note: str) -> dict:
    return {
        "xyz": [round(float(c), 9) + 0.0 for c in xyz_mm],
        "unit": "mm",
        "axis": list(axis),
        "ref": list(ref),
        "source": {"note": note},
        "confidence": "estimado",
    }


def _design_q(mm: float, note: str) -> dict:
    return {
        "value": round(float(mm), 9),
        "unit": "mm",
        "source": {"note": note},
        "confidence": "estimado",
    }


def _face_mount(name: str, xyz_mm: tuple, axis: tuple, ref: tuple, note: str) -> dict:
    return {"name": name, "type": "face", "at": _at(xyz_mm, axis, ref, note)}


def _doc(name: str, material: str, params: dict, features: list, mounts: list) -> PecaDoc:
    return PecaDoc.model_validate(
        {
            "name": name,
            "material": material,
            "params": params,
            "features": features,
            "mounts": mounts,
        }
    )


def dump_peca(doc: PecaDoc) -> str:
    """Texto YAML do documento, pronto para gravar como `<nome>.peca.yaml`."""
    return yaml.safe_dump(
        doc.model_dump(mode="json", exclude_none=True), sort_keys=False, allow_unicode=True
    )


# --- 1. Suporte em L para motor com flange de circulo de furos ---------------------------


def motor_bracket(
    motor_part: Any,
    material_id: str,
    *,
    thickness: str = "4 mm",
    base_length: str = "30 mm",
    side_margin: str = "10 mm",
    top_margin: str = "4 mm",
    body_clearance: str = "1 mm",
    opening_clearance: str = "0.5 mm",
    base_thread: str = "M3",
    flange_mount: str = "flange",
    body_shape: str = "corpo",
    boss_shape: str | None = "ressalto",
    shaft_shape: str = "eixo",
    name: str = "suporte_motor",
) -> Template:
    """Suporte em L para motor preso pela face, por um circulo de furos roscados.

    Le da peca: o ponto `flange_mount` (contagem, diametro do circulo, rosca) e, do
    corpo de reserva, o diametro do corpo e a posicao e os diametros do ressalto e
    do eixo de saida.

    Referencial do suporte: o mesmo do ponto de flange do motor. Origem no centro
    do circulo de furos, na face da placa que toca o motor; +X aponta para o
    primeiro furo; +Z sai da face do motor, no sentido do eixo. A placa vertical
    ocupa z de 0 a `espessura`; a base fica em -Y, embaixo do corpo do motor, e se
    estende para -Z por `comprimento_base`.

    Furos da flange: passantes, no diametro da serie media da ISO 273 para a rosca
    lida (CLEARANCE_HOLE_MM).

    Abertura central: o motor pode ser montado em qualquer das posicoes angulares
    do circulo de furos, e em cada uma o ressalto (fora de centro) cai num lugar.
    A abertura e a uniao dos circulos do ressalto com folga em todas as posicoes
    (`padrao_circular`) mais um miolo central que tira a ilha que sobraria no meio.
    Com eixo concentrico a abertura e um circulo so.

    Pontos de fixacao: `flange` (circulo_de_furos, passante; na origem, nao depende
    de parametro) e `base` (face de baixo; depende de espessura, folga_corpo e
    comprimento_base).

    Nao validado: resistencia do suporte (ver o modulo de estrutura), acesso de
    chave aos parafusos e o comprimento do parafuso contra `max_depth` do motor,
    que so sai como aviso em `notes`.
    """
    flange = _mount(motor_part, flange_mount, MountType.CIRCULO_DE_FUROS)
    if flange.hole != "roscado":
        raise TemplateError(
            f"o ponto '{flange_mount}' da peça {motor_part.id} tem furo {flange.hole}; o suporte "
            "gerado tem furo passante e só encaixa em flange de furo roscado"
        )
    assert flange.count is not None and flange.circle_diameter is not None
    assert flange.thread is not None
    d_hole = _clearance_hole(flange.thread)
    d_base_hole = _clearance_hole(base_thread)

    # Posicao de cada cilindro do corpo de reserva no referencial do ponto de flange.
    to_flange = mount_frame(flange).inverse()

    def in_flange(shape_name: str) -> tuple[int, EnvelopeCylinder, np.ndarray]:
        i, item = _cylinder(motor_part, shape_name)
        rel = to_flange @ envelope_frame(item)
        if abs(abs(float(rel.rot[2, 2])) - 1.0) > 1e-9:
            raise TemplateError(
                f"a forma '{shape_name}' da peça {motor_part.id} não é paralela ao eixo do ponto "
                f"'{flange_mount}'; este modelo não cobre esse caso"
            )
        return i, item, rel.pos * MM_PER_M

    i_body, body, body_pos = in_flange(body_shape)
    if math.hypot(body_pos[0], body_pos[1]) > 1e-6:
        raise TemplateError(
            f"o corpo '{body_shape}' da peça {motor_part.id} não é concêntrico com o círculo de "
            "furos; este modelo não cobre esse caso"
        )
    i_shaft, shaft, shaft_pos = in_flange(shaft_shape)
    passing = [(shaft.diameter, f"envelope[{i_shaft}].diameter", "d_eixo")]
    if boss_shape is not None and any(s.name == boss_shape for s in motor_part.envelope):
        i_boss, boss, boss_pos = in_flange(boss_shape)
        if math.hypot(boss_pos[0] - shaft_pos[0], boss_pos[1] - shaft_pos[1]) > 1e-6:
            raise TemplateError(
                f"o ressalto '{boss_shape}' e o eixo '{shaft_shape}' da peça {motor_part.id} não "
                "são concêntricos; este modelo não cobre esse caso"
            )
        passing.append((boss.diameter, f"envelope[{i_boss}].diameter", "d_ressalto"))
    # O que tem que passar pela abertura e o maior dos dois diametros.
    widest = max(passing, key=lambda p: p[0].si)[2]
    off_x, off_y = float(shaft_pos[0]), float(shaft_pos[1])
    offset = math.hypot(off_x, off_y)
    concentric = offset <= 1e-6

    params: dict[str, str] = {
        "espessura": _length_option(thickness, "thickness"),
        "comprimento_base": _length_option(base_length, "base_length"),
        "aba_lateral": _length_option(side_margin, "side_margin"),
        "margem_topo": _length_option(top_margin, "top_margin"),
        "folga_corpo": _length_option(body_clearance, "body_clearance"),
        "folga_abertura": _length_option(opening_clearance, "opening_clearance"),
        "d_corpo": _quantity_text(body.diameter),
        "d_circulo": _quantity_text(flange.circle_diameter),
        "d_furo_flange": _mm_text(d_hole),
        "d_furo_base": _mm_text(d_base_hole),
    }
    origins: dict[str, str] = {
        "d_corpo": _origin(motor_part, f"envelope[{i_body}].diameter", body.diameter),
        "d_circulo": _origin(
            motor_part, f"mounts.{flange_mount}.circle_diameter", flange.circle_diameter
        ),
        "d_furo_flange": (
            f"furo passante para {flange.thread}, série média da ISO 273 (tabela "
            f"CLEARANCE_HOLE_MM); rosca lida de peça {motor_part.id}, mounts.{flange_mount}.thread"
        ),
        "d_furo_base": f"furo passante para {base_thread}, série média da ISO 273",
        "feature:furos_flange.pattern.circular.n": _origin(
            motor_part, f"mounts.{flange_mount}.count"
        ),
    }
    for q, field, pname in passing:
        params[pname] = _quantity_text(q)
        origins[pname] = _origin(motor_part, field, q)
    shaft_at = f"envelope[{i_shaft}].at.xyz, no referencial de mounts.{flange_mount}"
    params["ressalto_x"] = _mm_text(off_x)
    params["ressalto_y"] = _mm_text(off_y)
    origins["ressalto_x"] = _origin(motor_part, shaft_at, shaft.at)
    origins["ressalto_y"] = _origin(motor_part, shaft_at, shaft.at)
    params["d_abertura"] = f"{widest} + 2 * folga_abertura"
    if not concentric:
        # Diametro do miolo: o circulo que passa pelos centros dos lobulos. Seria
        # 2 * raiz(ressalto_x^2 + ressalto_y^2), mas o avaliador nao tem raiz.
        params["d_miolo"] = _mm_text(2.0 * offset)
        origins["d_miolo"] = (
            "calculado: 2 * hipotenusa(ressalto_x, ressalto_y). O avaliador de expressões não "
            "tem raiz; se mudar ressalto_x ou ressalto_y, refaça este valor"
        )
    params.update(
        {
            "largura": "d_corpo + 2 * aba_lateral",
            "y_topo": "d_corpo / 2 + margem_topo",
            "y_apoio": "d_corpo / 2 + folga_corpo",
            "y_fundo": "y_apoio + espessura",
            "x_furo_base": "largura / 2 - aba_lateral / 2",
        }
    )
    v = _values(params)

    def mm(pname: str) -> float:
        return v[pname].si * MM_PER_M

    # --- conferencias de projeto, com os valores padrao ---
    n = flange.count
    r_circle = mm("d_circulo") / 2
    if mm("d_circulo") + mm("d_furo_flange") >= mm("d_corpo"):
        raise TemplateError(
            f"o círculo de furos ({_pt_mm(mm('d_circulo'))}) não cabe na face do corpo "
            f"({_pt_mm(mm('d_corpo'))}); este modelo só cobre flange dentro da face do motor"
        )
    lobes = [
        (
            off_x * math.cos(2 * math.pi * k / n) - off_y * math.sin(2 * math.pi * k / n),
            off_x * math.sin(2 * math.pi * k / n) + off_y * math.cos(2 * math.pi * k / n),
        )
        for k in range(n)
    ]
    holes = [
        (r_circle * math.cos(2 * math.pi * k / n), r_circle * math.sin(2 * math.pi * k / n))
        for k in range(n)
    ]
    web = min(
        math.dist(c, h) - mm("d_abertura") / 2 - mm("d_furo_flange") / 2
        for c in lobes
        for h in holes
    )
    if not web > 0:
        raise TemplateError(
            "a abertura central invade os furos da flange (parede de "
            f"{_pt_mm(web)}): diminua a folga da abertura"
        )
    reach = offset + mm("d_abertura") / 2
    if reach >= min(mm("y_topo"), mm("y_apoio"), mm("largura") / 2):
        raise TemplateError("a abertura central não cabe na placa; aumente as margens")
    if mm("comprimento_base") <= 2 * mm("d_furo_base") or mm("aba_lateral") <= mm("d_furo_base"):
        raise TemplateError(
            "a base é pequena demais para os furos de fixação: aumente base_length ou side_margin"
        )

    # --- arvore ---
    # Perfil em L no plano YZ (x2d = +Y, y2d = +Z), extrudado para os dois lados em X.
    corners = [
        ("y_topo", "0 mm"),
        ("y_topo", "espessura"),
        ("-y_fundo", "espessura"),
        ("-y_fundo", "-comprimento_base"),
        ("-y_apoio", "-comprimento_base"),
        ("-y_apoio", "0 mm"),
    ]
    outline = [_line(a, corners[(i + 1) % len(corners)]) for i, a in enumerate(corners)]
    cut = f"espessura + 2 * {_CUT_OVERSHOOT}"
    features: list[dict] = [
        _sketch("perfil", "YZ", outline),
        _extrude("corpo", "perfil", "largura / 2", symmetric=True),
        # A face +Z do corpo e a frente da placa, um retangulo de y = -y_fundo a
        # y_topo: o centroide fica em y = (y_topo - y_fundo) / 2, e `at` desfaz isso
        # para o circulo de furos ficar centrado na origem.
        {
            "id": "furos_flange",
            "op": "furo",
            "on": _face("corpo", "+Z"),
            "at": ["0 mm", "-(y_topo - y_fundo) / 2"],
            "pattern": {"circular": {"n": n, "d": "d_circulo"}},
            "kind": "passante",
            "d": "d_furo_flange",
        },
        _sketch(
            "esb_lobulo",
            "XY",
            [_circle("d_abertura", ("ressalto_x", "ressalto_y"))],
            offset=f"-{_CUT_OVERSHOOT}",
        ),
        _extrude("lobulo", "esb_lobulo", cut),
    ]
    if concentric:
        opening = "lobulo"
    else:
        features += [
            {"id": "lobulos", "op": "padrao_circular", "of": "lobulo", "n": n, "axis": "Z"},
            _sketch("esb_miolo", "XY", [_circle("d_miolo")], offset=f"-{_CUT_OVERSHOOT}"),
            _extrude("miolo", "esb_miolo", cut),
            {"id": "abertura", "op": "uniao", "of": ["lobulos", "miolo"]},
        ]
        opening = "abertura"
        origins["feature:lobulos.n"] = _origin(motor_part, f"mounts.{flange_mount}.count")
    features += [
        {"id": "com_abertura", "op": "subtracao", "target": "furos_flange", "tools": [opening]},
        # A face -Y e o fundo da base (x2d = +X, y2d = +Z), de z = -comprimento_base a
        # espessura: centroide em z = (espessura - comprimento_base) / 2. Os furos
        # ficam no meio do trecho que esta embaixo do motor, z = -comprimento_base / 2.
        {
            "id": "suporte",
            "op": "furo",
            "on": _face("com_abertura", "-Y"),
            "at": ["-x_furo_base", "-espessura / 2"],
            "pattern": {"linear": {"n": 2, "step": ["2 * x_furo_base", "0 mm"]}},
            "kind": "passante",
            "d": "d_furo_base",
        },
    ]

    note = f"{_DESIGN_NOTE} motor_bracket, gerado para a peça {motor_part.id}"
    mounts = [
        {
            "name": "flange",
            "type": "circulo_de_furos",
            "at": _at((0, 0, 0), (0, 0, -1), (1, 0, 0), note),
            "count": n,
            # Mesma cota do motor, com a fonte do motor.
            "circle_diameter": flange.circle_diameter,
            "hole": "passante",
            "thread": flange.thread,
            "hole_diameter": _design_q(d_hole, f"ISO 273, série média, para {flange.thread}"),
        },
        _face_mount(
            "base",
            (0, -mm("y_fundo"), (mm("espessura") - mm("comprimento_base")) / 2),
            (0, -1, 0),
            (1, 0, 0),
            note,
        ),
    ]
    notes = [
        f"Parede mínima entre a abertura central e os furos da flange: {_pt_mm(round(web, 3))}.",
        "Os pontos de fixação foram calculados com os valores padrão dos parâmetros; o ponto "
        "'base' muda se espessura, folga_corpo ou comprimento_base mudarem.",
    ]
    if flange.max_depth is not None:
        depth = flange.max_depth.si * MM_PER_M
        notes.append(
            f"Parafuso {flange.thread}: atravessa {_pt_mm(mm('espessura'))} de suporte e pode "
            f"entrar no máximo {_pt_mm(depth)} no motor (max_depth da peça). O comprimento "
            "do parafuso não é conferido."
        )
    return Template(_doc(name, material_id, params, features, mounts), origins, tuple(notes))


# --- 2. Cubo para eixo D ---------------------------------------------------------------


def _shaft_params(
    motor_part: Any, shaft_mount: str, clearance: str
) -> tuple[MountPoint, dict[str, str], dict[str, str]]:
    """Parametros do furo para o eixo lido de `shaft_mount`, com a folga de encaixe.

    A mesma folga diametral c vai no diametro e na cota do chanfro. Com os centros
    coincidentes, o furo tem raio (d + c) / 2 e a face plana a (chanfro - d / 2) +
    c / 2 do centro, o que da cota entre faces chanfro + c e folga radial uniforme
    de c / 2 em todo o perfil.
    """
    shaft = _mount(motor_part, shaft_mount, MountType.EIXO_D)
    assert shaft.diameter is not None
    try:
        c = evaluate(_length_option(clearance, "clearance")).si
    except ExprError as exc:  # ja conferido em _length_option
        raise TemplateError(str(exc)) from exc
    if c < 0 or c > MAX_SHAFT_CLEARANCE + 1e-12:
        raise TemplateError(
            f"folga de encaixe '{clearance}' fora da faixa aceita pelo encaixe da bancada: de 0 "
            f"a {_pt_mm(MAX_SHAFT_CLEARANCE * MM_PER_M)} (MAX_SHAFT_CLEARANCE)"
        )
    params = {
        "d_eixo": _quantity_text(shaft.diameter),
        "folga": clearance,
        "d_furo": "d_eixo + folga",
    }
    origins = {
        "d_eixo": _origin(motor_part, f"mounts.{shaft_mount}.diameter", shaft.diameter),
        "folga": (
            "folga diametral de encaixe; o encaixe da bancada aceita de 0 a "
            f"{_pt_mm(MAX_SHAFT_CLEARANCE * MM_PER_M)} (bancada.robot.fit.MAX_SHAFT_CLEARANCE)"
        ),
    }
    if shaft.flat is not None:
        params["chanfro_eixo"] = _quantity_text(shaft.flat)
        params["chanfro_furo"] = "chanfro_eixo + folga"
        origins["chanfro_eixo"] = _origin(motor_part, f"mounts.{shaft_mount}.flat", shaft.flat)
    return shaft, params, origins


def _bore_features(target: str, result: str, length: str, has_flat: bool) -> list[dict]:
    """Furo do eixo (perfil D quando ha chanfro), aberto de z = 0 para +Z.

    O perfil e um circulo menos um retangulo que comeca na face plana, em
    x = chanfro_furo - d_furo / 2; o centro do retangulo, de largura d_furo, fica
    entao em x = chanfro_furo. O chanfro fica do lado +X.
    """
    entities = [_circle("d_furo")]
    if has_flat:
        entities.append(_rect("d_furo", "2 * d_furo", ("chanfro_furo", "0 mm"), "subtrair"))
    return [
        _sketch("esb_furo_eixo", "XY", entities, offset=f"-{_CUT_OVERSHOOT}"),
        _extrude("ferramenta_furo_eixo", "esb_furo_eixo", f"{length} + 2 * {_CUT_OVERSHOOT}"),
        {"id": result, "op": "subtracao", "target": target, "tools": ["ferramenta_furo_eixo"]},
    ]


def _bore_mount(v: Mapping[str, Value], length_mm: float, note: str, shaft: MountPoint) -> dict:
    """Ponto `furo` do modelo. Confere com o proprio `fit.compatible` que o furo
    gerado encaixa no eixo lido: a faixa de folga conferida em _shaft_params e a
    mesma regra, mas quem decide o encaixe e o `fit` (que, por arredondamento de
    ponto flutuante, pode recusar a folga exatamente igual ao limite)."""
    out = {
        "name": "furo",
        "type": "furo_d",
        "at": _at((0, 0, 0), (0, 0, -1), (1, 0, 0), note),
        "diameter": _design_q(v["d_furo"].si * MM_PER_M, note),
        "length": _design_q(length_mm, note),
    }
    if "chanfro_furo" in v:
        out["flat"] = _design_q(v["chanfro_furo"].si * MM_PER_M, note)
    check = compatible(MountPoint.model_validate(out), shaft)
    if not check.ok:
        raise TemplateError(f"o furo gerado não encaixa no eixo: {check.reason}")
    return out


def d_hub(
    motor_part: Any,
    material_id: str,
    *,
    clearance: str = "0.1 mm",
    length: str | None = None,
    body_diameter: str = "2 * d_eixo",
    flange_thickness: str = "4 mm",
    round_relief: str | None = None,
    bolt_count: int = 4,
    bolt_circle: str = "d_corpo + 8 mm",
    flange_diameter: str = "d_circulo + 8 mm",
    bolt_thread: str = "M3",
    shaft_mount: str = "eixo",
    name: str = "cubo_d",
) -> Template:
    """Cubo de roda para o eixo D lido do ponto `shaft_mount` do motor.

    Le da peca: diametro, cota do chanfro e comprimento do eixo. O furo sai com a
    folga diametral `clearance` no diametro e na cota do chanfro, dentro do que
    `bancada.robot.fit.compatible` aceita (MAX_SHAFT_CLEARANCE).

    Referencial do cubo: origem na boca do furo, no centro (a face que encosta no
    ressalto do motor); +Z ao longo do eixo, para a ponta; o chanfro fica em +X. A
    flange para a roda fica do lado do motor, de z = 0 a `esp_flange`, com furos
    roscados (so o furo liso da broca; a rosca nao e modelada); o corpo vai ate
    z = `comprimento` (por padrao o comprimento do eixo).

    Pontos de fixacao: `furo` (furo_d, na origem; nao depende de parametro) e
    `flange` (circulo_de_furos roscado, em z = esp_flange).

    Limites: nao ha parafuso de travamento nem outra retencao axial. Por padrao o
    furo tem perfil D no comprimento todo. Se o eixo real tiver um trecho redondo
    junto ao ressalto (o eixo do motor 37D tem, segundo a nota da peca), o cubo nao
    chega ate a origem. O comprimento desse trecho nao e campo da peca, entao o
    modelo nao o le: quem souber o valor passa `round_relief`, que abre a boca do
    furo no diametro cheio (sem chanfro) nessa profundidade.
    """
    shaft, params, origins = _shaft_params(motor_part, shaft_mount, clearance)
    if length is None:
        if shaft.length is None:
            raise TemplateError(
                f"o ponto '{shaft_mount}' da peça {motor_part.id} não informa o comprimento do "
                "eixo; passe a opção length"
            )
        params["comprimento_eixo"] = _quantity_text(shaft.length)
        origins["comprimento_eixo"] = _origin(
            motor_part, f"mounts.{shaft_mount}.length", shaft.length
        )
        length = "comprimento_eixo"
    if isinstance(bolt_count, bool) or not isinstance(bolt_count, int) or bolt_count < 2:
        raise TemplateError("bolt_count tem que ser um inteiro maior ou igual a 2")
    drill = _tap_drill(bolt_thread)
    params.update(
        {
            "comprimento": length,
            "d_corpo": body_diameter,
            "esp_flange": flange_thickness,
            "d_circulo": bolt_circle,
            "d_flange": flange_diameter,
        }
    )
    if round_relief is None and shaft.flat is not None and shaft.flat_length is not None:
        # Trecho redondo junto ao ressalto: comprimento do eixo menos o do chanfro,
        # os dois campos da peca. A boca do furo abre redonda nesse trecho.
        if shaft.length is None:
            raise TemplateError("eixo com flat_length e sem length: não dá o trecho redondo")
        round_relief = _mm_text((shaft.length.si - shaft.flat_length.si) * MM_PER_M)
        params["alivio_redondo"] = round_relief
        origins["alivio_redondo"] = _origin(
            motor_part, f"mounts.{shaft_mount}.length - flat_length", shaft.flat_length
        )
    elif round_relief is not None:
        params["alivio_redondo"] = _length_option(round_relief, "round_relief")
        origins["alivio_redondo"] = (
            "opção round_relief: comprimento do trecho redondo do eixo junto ao ressalto, "
            "informado por quem gerou o modelo; não é campo da peça"
        )
    v = _values(params)

    def mm(pname: str) -> float:
        return v[pname].si * MM_PER_M

    if mm("d_corpo") <= mm("d_furo"):
        raise TemplateError("o corpo do cubo tem que ser maior que o furo do eixo")
    if mm("comprimento") <= mm("esp_flange"):
        raise TemplateError("o comprimento do cubo tem que ser maior que a espessura da flange")
    if mm("d_circulo") - drill <= mm("d_corpo") or mm("d_circulo") + drill >= mm("d_flange"):
        raise TemplateError(
            "o círculo de furos da flange tem que ficar entre o corpo do cubo e a borda da flange"
        )

    features: list[dict] = [
        _sketch("esb_flange", "XY", [_circle("d_flange")]),
        _extrude("flange", "esb_flange", "esp_flange"),
        _sketch("esb_corpo", "XY", [_circle("d_corpo")], offset="esp_flange"),
        _extrude("corpo", "esb_corpo", "comprimento - esp_flange"),
        {"id": "bruto", "op": "uniao", "of": ["flange", "corpo"]},
        # A face -Z e o disco inteiro da flange (centroide na origem). Os furos
        # atravessam so a flange: o circulo fica fora do corpo.
        {
            "id": "furos_roda",
            "op": "furo",
            "on": _face("bruto", "-Z"),
            "pattern": {"circular": {"n": bolt_count, "d": "d_circulo"}},
            "kind": "rosca",
            "thread": bolt_thread,
        },
    ]
    if round_relief is None or shaft.flat is None:
        features += _bore_features("furos_roda", "cubo", "comprimento", shaft.flat is not None)
    else:
        if not 0 < mm("alivio_redondo") < mm("comprimento"):
            raise TemplateError("round_relief tem que ser maior que zero e menor que o cubo")
        features += [
            *_bore_features("furos_roda", "com_furo_d", "comprimento", True),
            _sketch("esb_alivio", "XY", [_circle("d_furo")], offset=f"-{_CUT_OVERSHOOT}"),
            _extrude("ferramenta_alivio", "esb_alivio", f"alivio_redondo + {_CUT_OVERSHOOT}"),
            {
                "id": "cubo",
                "op": "subtracao",
                "target": "com_furo_d",
                "tools": ["ferramenta_alivio"],
            },
        ]
    note = f"{_DESIGN_NOTE} d_hub, gerado para a peça {motor_part.id}"
    mounts = [
        _bore_mount(v, mm("comprimento"), note, shaft),
        {
            "name": "flange",
            "type": "circulo_de_furos",
            "at": _at((0, 0, mm("esp_flange")), (0, 0, 1), (1, 0, 0), note),
            "count": bolt_count,
            "circle_diameter": _design_q(mm("d_circulo"), note),
            "hole": "roscado",
            "thread": bolt_thread,
            "hole_diameter": _design_q(drill, f"broca para {bolt_thread} (TAP_DRILL_MM)"),
        },
    ]
    notes = (
        "Sem retenção axial: o cubo não tem parafuso de travamento.",
        (
            "O furo tem perfil D no comprimento todo. Se o eixo real tiver trecho redondo junto "
            "ao ressalto, o cubo para antes de encostar; isso não é conferido. A opção "
            "round_relief abre a boca do furo para esse trecho."
            if round_relief is None
            else f"A boca do furo é redonda nos primeiros {_pt_mm(mm('alivio_redondo'))} "
            "(round_relief), valor informado por quem gerou o modelo e não conferido contra a peça."
        ),
        "Os furos da flange são lisos, no diâmetro da broca da rosca; a rosca não é modelada.",
        "O ponto 'flange' foi calculado com esp_flange padrão e não acompanha o parâmetro.",
    )
    return Template(_doc(name, material_id, params, features, mounts), origins, notes)


# --- 3. Roda ---------------------------------------------------------------------------


def wheel(
    diameter: str,
    width: str,
    material_id: str,
    *,
    bore: str = "cubo",
    hub: Template | None = None,
    motor_part: Any = None,
    clearance: str = "0.1 mm",
    hub_body_diameter: str = "12 mm",
    hub_clearance: str = "0.2 mm",
    bolt_count: int = 4,
    bolt_circle: str = "20 mm",
    bolt_thread: str = "M3",
    shaft_mount: str = "eixo",
    name: str = "roda",
) -> Template:
    """Roda: um disco com furo D (`bore="d"`) ou com furacao para o cubo (`bore="cubo"`).

    `bore="cubo"`: furo central para o corpo do cubo passar, com `hub_clearance`
    diametral, e um circulo de furos passantes (ISO 273, serie media) para os
    parafusos que entram na flange do cubo. Passando `hub` (o Template devolvido por
    `d_hub`), contagem, circulo, rosca e diametro do corpo sao lidos dele; sem `hub`
    valem as opcoes, cujos padroes sao os do `d_hub` para um eixo de 6 mm.

    `bore="d"`: exige `motor_part`; o furo D e o mesmo do `d_hub`, lido do ponto
    `shaft_mount`.

    Referencial: origem no centro da face que fica do lado do motor; +Z ao longo do
    eixo; a roda ocupa z de 0 a `largura`. O ponto de fixacao (`cubo` ou `furo`)
    fica na origem e nao depende de parametro.

    E so geometria: sem pneu, sem atrito e sem raio efetivo sob carga. A roda da
    simulacao continua vindo da peca da categoria roda.
    """
    params: dict[str, str] = {
        "diametro": _length_option(diameter, "diameter"),
        "largura": _length_option(width, "width"),
    }
    origins: dict[str, str] = {}
    features: list[dict] = [
        _sketch("esb_roda", "XY", [_circle("diametro")]),
        _extrude("disco", "esb_roda", "largura"),
    ]
    note = f"{_DESIGN_NOTE} wheel"
    notes: list[str] = ["Só geometria: sem pneu, sem atrito e sem raio efetivo sob carga."]

    if bore == "d":
        if motor_part is None:
            raise TemplateError("roda com furo D: informe a peça do motor (motor_part)")
        shaft, shaft_params, shaft_origins = _shaft_params(motor_part, shaft_mount, clearance)
        params.update(shaft_params)
        origins.update(shaft_origins)
        v = _values(params)
        if v["diametro"].si <= v["d_furo"].si:
            raise TemplateError("a roda tem que ser maior que o furo do eixo")
        if shaft.flat is not None and shaft.flat_length is not None and shaft.length is not None:
            # Chanfro so na ponta do eixo: a boca do furo abre redonda no trecho
            # junto ao ressalto (comprimento do eixo menos o do chanfro, da peca).
            params["alivio_redondo"] = _mm_text((shaft.length.si - shaft.flat_length.si) * MM_PER_M)
            origins["alivio_redondo"] = _origin(
                motor_part, f"mounts.{shaft_mount}.length - flat_length", shaft.flat_length
            )
            features += [
                *_bore_features("disco", "com_furo_d", "largura", True),
                _sketch("esb_alivio", "XY", [_circle("d_furo")], offset=f"-{_CUT_OVERSHOOT}"),
                _extrude("ferramenta_alivio", "esb_alivio", f"alivio_redondo + {_CUT_OVERSHOOT}"),
                {
                    "id": "roda",
                    "op": "subtracao",
                    "target": "com_furo_d",
                    "tools": ["ferramenta_alivio"],
                },
            ]
        else:
            features += _bore_features("disco", "roda", "largura", shaft.flat is not None)
        bore_note = f"{note}, para {motor_part.id}"
        mounts = [_bore_mount(v, v["largura"].si * MM_PER_M, bore_note, shaft)]
        notes.append("Sem retenção axial: a roda não tem parafuso de travamento.")
        return Template(_doc(name, material_id, params, features, mounts), origins, tuple(notes))

    if bore != "cubo":
        raise TemplateError("bore tem que ser 'cubo' ou 'd'")
    if hub is not None:
        hub_flange = next((m for m in hub.doc.mounts if m.name == "flange"), None)
        if hub_flange is None or hub_flange.type is not MountType.CIRCULO_DE_FUROS:
            raise TemplateError("o modelo passado em hub não tem o ponto 'flange' de um cubo")
        if "d_corpo" not in hub.doc.params:
            raise TemplateError("o modelo passado em hub não tem o parâmetro d_corpo")
        assert hub_flange.count is not None and hub_flange.circle_diameter is not None
        assert hub_flange.thread is not None
        hub_values = _values(hub.doc.params)
        bolt_count = hub_flange.count
        bolt_thread = hub_flange.thread
        bolt_circle = _quantity_text(hub_flange.circle_diameter)
        hub_body_diameter = _mm_text(hub_values["d_corpo"].si * MM_PER_M)
        source = f"modelo {hub.doc.name} (d_hub)"
        origins["d_circulo"] = f"{source}, ponto flange, circle_diameter"
        origins["d_cubo"] = f"{source}, parâmetro d_corpo"
        origins["feature:roda.pattern.circular.n"] = f"{source}, ponto flange, count"
        origins["d_furo_parafuso"] = (
            f"furo passante para {bolt_thread}, série média da ISO 273; rosca de {source}"
        )
    else:
        origins["d_furo_parafuso"] = f"furo passante para {bolt_thread}, série média da ISO 273"
    if isinstance(bolt_count, bool) or not isinstance(bolt_count, int) or bolt_count < 2:
        raise TemplateError("bolt_count tem que ser um inteiro maior ou igual a 2")
    d_bolt = _clearance_hole(bolt_thread)
    params.update(
        {
            "d_cubo": hub_body_diameter,
            "folga_cubo": _length_option(hub_clearance, "hub_clearance"),
            "d_furo_central": "d_cubo + folga_cubo",
            "d_circulo": bolt_circle,
            "d_furo_parafuso": _mm_text(d_bolt),
        }
    )
    v = _values(params)

    def mm(pname: str) -> float:
        return v[pname].si * MM_PER_M

    if mm("d_circulo") - mm("d_furo_parafuso") <= mm("d_furo_central"):
        raise TemplateError("o círculo de furos tem que ficar fora do furo central da roda")
    if mm("d_circulo") + mm("d_furo_parafuso") >= mm("diametro"):
        raise TemplateError("o círculo de furos não cabe na roda")
    features += [
        # Furo central primeiro: depois dele o centroide das faces continua na origem.
        {
            "id": "furo_central",
            "op": "furo",
            "on": _face("disco", "+Z"),
            "kind": "passante",
            "d": "d_furo_central",
        },
        {
            "id": "roda",
            "op": "furo",
            "on": _face("furo_central", "-Z"),
            "pattern": {"circular": {"n": bolt_count, "d": "d_circulo"}},
            "kind": "passante",
            "d": "d_furo_parafuso",
        },
    ]
    mounts = [
        {
            "name": "cubo",
            "type": "circulo_de_furos",
            "at": _at((0, 0, 0), (0, 0, -1), (1, 0, 0), note),
            "count": bolt_count,
            "circle_diameter": _design_q(mm("d_circulo"), note),
            "hole": "passante",
            "thread": bolt_thread,
            "hole_diameter": _design_q(d_bolt, f"ISO 273, série média, para {bolt_thread}"),
        }
    ]
    return Template(_doc(name, material_id, params, features, mounts), origins, tuple(notes))


# --- 4. Placa de chassi ------------------------------------------------------------------


def chassis_plate(
    length: str,
    width: str,
    thickness: str,
    material_id: str,
    *,
    holes: tuple[int, int] | None = (5, 3),
    hole_pitch: str = "20 mm",
    hole_thread: str = "M3",
    corner_radius: str | None = "3 mm",
    name: str = "placa_chassi",
) -> Template:
    """Placa retangular com furacao em grade.

    `holes` e (colunas ao longo de X, fileiras ao longo de Y); None gera a placa sem
    furos. A grade e centrada na placa, com passo `hole_pitch` nas duas direcoes, e
    os furos sao passantes para `hole_thread` (ISO 273, serie media). A quantidade
    de furos fica nas features `fileira` e `grade` (campo n), fora dos parametros,
    porque o schema guarda contagem como inteiro.

    Referencial: origem no centro da face de baixo; +X ao longo do comprimento; +Z
    para cima. Pontos de fixacao: `fundo` (na origem) e `topo` (em z = espessura;
    depende do parametro espessura).
    """
    params: dict[str, str] = {
        "comprimento": _length_option(length, "length"),
        "largura": _length_option(width, "width"),
        "espessura": _length_option(thickness, "thickness"),
    }
    origins: dict[str, str] = {}
    features: list[dict] = [
        _sketch("esb_placa", "XY", [_rect("comprimento", "largura")]),
        _extrude("placa", "esb_placa", "espessura"),
    ]
    last = "placa"
    if corner_radius is not None:
        params["raio_canto"] = _length_option(corner_radius, "corner_radius")
        features.append(
            {
                "id": "cantos",
                "op": "filete",
                "target": last,
                "edges": {"paralelas_a": "Z"},
                "r": "raio_canto",
            }
        )
        last = "cantos"
    if holes is not None:
        nx, ny = holes
        for count in (nx, ny):
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                raise TemplateError("holes tem que ser um par de inteiros positivos, como (5, 3)")
        params["passo"] = _length_option(hole_pitch, "hole_pitch")
        params["d_furo"] = _mm_text(_clearance_hole(hole_thread))
        origins["d_furo"] = f"furo passante para {hole_thread}, série média da ISO 273"
    v = _values(params)

    def mm(pname: str) -> float:
        return v[pname].si * MM_PER_M

    if corner_radius is not None and 2 * mm("raio_canto") >= min(mm("comprimento"), mm("largura")):
        raise TemplateError("o raio dos cantos não cabe na placa")
    if holes is not None:
        nx, ny = holes
        margin = mm("raio_canto") if corner_radius is not None else 0.0
        if (nx - 1) * mm("passo") + mm("d_furo") + margin >= mm("comprimento") or (ny - 1) * mm(
            "passo"
        ) + mm("d_furo") + margin >= mm("largura"):
            raise TemplateError(
                f"a grade de {nx} x {ny} furos com passo {_pt_mm(mm('passo'))} não cabe na placa"
            )
        features += [
            # Primeiro furo no canto da grade; a grade e centrada na origem.
            _sketch(
                "esb_furo",
                "XY",
                [_circle("d_furo", (f"-{nx - 1} * passo / 2", f"-{ny - 1} * passo / 2"))],
                offset=f"-{_CUT_OVERSHOOT}",
            ),
            _extrude("pino", "esb_furo", f"espessura + 2 * {_CUT_OVERSHOOT}"),
            {
                "id": "fileira",
                "op": "padrao_linear",
                "of": "pino",
                "n": nx,
                "step": ["passo", "0 mm", "0 mm"],
            },
            {
                "id": "grade",
                "op": "padrao_linear",
                "of": "fileira",
                "n": ny,
                "step": ["0 mm", "passo", "0 mm"],
            },
            {"id": "chassi", "op": "subtracao", "target": last, "tools": ["grade"]},
        ]
    note = f"{_DESIGN_NOTE} chassis_plate"
    mounts = [
        _face_mount("fundo", (0, 0, 0), (0, 0, -1), (1, 0, 0), note),
        _face_mount("topo", (0, 0, mm("espessura")), (0, 0, 1), (1, 0, 0), note),
    ]
    notes = ("O ponto 'topo' foi calculado com a espessura padrão e não acompanha o parâmetro.",)
    return Template(_doc(name, material_id, params, features, mounts), origins, notes)


# --- 5. Berco de bateria -----------------------------------------------------------------


def battery_holder(
    battery_part: Any,
    material_id: str,
    *,
    clearance: str = "0.5 mm",
    wall: str = "2 mm",
    floor: str = "2 mm",
    wall_height: str = "bat_z / 2",
    hole_thread: str = "M3",
    shape: str | None = None,
    name: str = "berco_bateria",
) -> Template:
    """Berco (bandeja aberta em cima) para a bateria, lido do corpo de reserva.

    Le da peca a caixa do corpo de reserva (a unica, ou a de nome `shape`): tamanhos
    em X, Y e Z. O vao tem `clearance` de folga de cada lado em X e em Y.

    Referencial do berco: o mesmo da caixa lida (`envelope_frame`). Origem no centro
    do assento, onde a bateria apoia; +Z para cima; +X ao longo do comprimento. A
    bateria nao tem ponto de fixacao na biblioteca, entao a pose dela no berco e a
    identidade por construcao, nao uma solucao de `fit.solve`.

    Pontos de fixacao: `apoio` (face, na origem) e `base` (face de baixo, em
    z = -piso; depende do parametro piso). Dois furos passantes no piso para fixar o
    berco; a cabeca do parafuso fica embaixo da bateria e nao tem rebaixo.

    Nao ha cinta nem tampa: a bateria so esta contida para os lados e para baixo.
    """
    boxes = [
        (i, s)
        for i, s in enumerate(battery_part.envelope)
        if isinstance(s, EnvelopeBox) and (shape is None or s.name == shape)
    ]
    if len(boxes) != 1:
        which = f"de nome '{shape}'" if shape is not None else "única"
        raise TemplateError(
            f"o corpo de reserva da peça {battery_part.id} não tem uma caixa {which}; "
            "o berço precisa de exatamente uma"
        )
    i_box, box = boxes[0]
    params: dict[str, str] = {
        "bat_x": _quantity_text(box.size_x),
        "bat_y": _quantity_text(box.size_y),
        "bat_z": _quantity_text(box.size_z),
        "folga": _length_option(clearance, "clearance"),
        "parede": _length_option(wall, "wall"),
        "piso": _length_option(floor, "floor"),
        "altura_parede": wall_height,
        "vao_x": "bat_x + 2 * folga",
        "vao_y": "bat_y + 2 * folga",
        "ext_x": "vao_x + 2 * parede",
        "ext_y": "vao_y + 2 * parede",
        "passo_furos": "bat_x / 2",
        "d_furo_base": _mm_text(_clearance_hole(hole_thread)),
    }
    origins = {
        "bat_x": _origin(battery_part, f"envelope[{i_box}].size_x", box.size_x),
        "bat_y": _origin(battery_part, f"envelope[{i_box}].size_y", box.size_y),
        "bat_z": _origin(battery_part, f"envelope[{i_box}].size_z", box.size_z),
        "d_furo_base": f"furo passante para {hole_thread}, série média da ISO 273",
    }
    v = _values(params)

    def mm(pname: str) -> float:
        return v[pname].si * MM_PER_M

    if min(mm("folga"), mm("parede"), mm("piso"), mm("altura_parede")) <= 0:
        raise TemplateError("folga, parede, piso e altura da parede têm que ser maiores que zero")
    if mm("d_furo_base") >= mm("vao_y") or mm("passo_furos") + mm("d_furo_base") >= mm("vao_x"):
        raise TemplateError("os furos de fixação não cabem no piso do berço")
    features: list[dict] = [
        _sketch("esb_externo", "XY", [_rect("ext_x", "ext_y")], offset="-piso"),
        _extrude("bloco", "esb_externo", "piso + altura_parede"),
        # Face -Z do bloco inteiro: retangulo com centroide na origem (x2d = +X).
        {
            "id": "furos_base",
            "op": "furo",
            "on": _face("bloco", "-Z"),
            "at": ["-passo_furos / 2", "0 mm"],
            "pattern": {"linear": {"n": 2, "step": ["passo_furos", "0 mm"]}},
            "kind": "passante",
            "d": "d_furo_base",
        },
        _sketch("esb_vao", "XY", [_rect("vao_x", "vao_y")]),
        _extrude("vao", "esb_vao", f"altura_parede + {_CUT_OVERSHOOT}"),
        {"id": "berco", "op": "subtracao", "target": "furos_base", "tools": ["vao"]},
    ]
    note = f"{_DESIGN_NOTE} battery_holder, gerado para a peça {battery_part.id}"
    mounts = [
        _face_mount("apoio", (0, 0, 0), (0, 0, 1), (1, 0, 0), note),
        _face_mount("base", (0, 0, -mm("piso")), (0, 0, -1), (1, 0, 0), note),
    ]
    notes = [
        "Sem cinta nem tampa: a bateria só está contida para os lados e para baixo.",
        "A cabeça dos parafusos de fixação fica embaixo da bateria, sem rebaixo.",
        "O ponto 'base' foi calculado com o piso padrão e não acompanha o parâmetro.",
    ]
    for axis, q in (("X", box.size_x), ("Y", box.size_y)):
        conf = getattr(q.confidence, "value", str(q.confidence))
        spread = (q.tol_rel or 0.0) * q.si * MM_PER_M
        if conf == "estimado" or spread > 2 * mm("folga"):
            notes.append(
                f"O tamanho da bateria em {axis} ({_pt_mm(q.si * MM_PER_M)}) é {conf}"
                + (f", com tolerância de ±{_pt_mm(round(spread, 3))}" if spread else "")
                + f"; a folga total do vão é {_pt_mm(2 * mm('folga'))}. Meça a bateria "
                "comprada antes de fabricar."
            )
    return Template(_doc(name, material_id, params, features, mounts), origins, tuple(notes))


# --- 6. Caixa com tampa e canal de o-ring ------------------------------------------------


def oring_groove(section: float) -> tuple[float, float]:
    """(largura, profundidade) do canal para um anel de secao `section`, na mesma
    unidade. Regra de vedacao estatica de face: ver ORING_SQUEEZE."""
    return ORING_WIDTH_FACTOR * section, (1.0 - ORING_SQUEEZE) * section


def oring_gland_fill(squeeze: float = ORING_SQUEEZE, width_factor: float = ORING_WIDTH_FACTOR):
    """Ocupacao do canal: area da secao do anel sobre a area da secao do canal.

    Anel de secao circular de diametro d2: area pi * d2^2 / 4. Canal retangular de
    largura k * d2 e profundidade (1 - s) * d2: area k * (1 - s) * d2^2. A razao nao
    depende de d2: (pi / 4) / (k * (1 - s)).
    """
    return (math.pi / 4.0) / (width_factor * (1.0 - squeeze))


def rounded_rectangle_perimeter(a: float, b: float, r: float) -> float:
    """Perimetro de um retangulo a x b com os quatro cantos arredondados de raio r:
    os lados retos perdem 2 r cada (8 r no total) e os quatro quartos de circulo
    somam uma circunferencia, 2 pi r."""
    return 2.0 * (a + b) - 8.0 * r + 2.0 * math.pi * r


def sealed_box(
    inner_size: tuple[str, str, str],
    wall: str,
    material_id: str,
    *,
    floor: str | None = None,
    oring_section: str = "2 mm",
    land: str = "2 mm",
    screw_zone: str = "8 mm",
    screw_thread: str = "M3",
    lid_thickness: str = "3 mm",
    name: str = "caixa",
) -> tuple[Template, Template]:
    """Caixa com tampa aparafusada e canal para o-ring: (corpo, tampa).

    "Estanque" e INTENCAO DE PROJETO. A bancada gera o canal por uma regra de
    compressao documentada (ORING_SQUEEZE, ORING_WIDTH_FACTOR, ORING_CORNER_FACTOR:
    simplificacao da tabela do Parker O-Ring Handbook, ver as constantes) e
    NAO prova estanqueidade: nao ha teste de vedacao, nem modelo do acabamento da
    superficie, da rigidez da tampa entre parafusos ou da porosidade da peca
    impressa.

    Corpo: caixa de paredes `wall` e piso `floor`, com uma aba no topo. Na face da
    aba ficam, de dentro para fora: uma terra de largura `land`, o canal do anel,
    outra terra e a faixa dos parafusos (`screw_zone`), com quatro furos roscados
    nos cantos, por fora do anel. Os cantos da cavidade, do canal e do anel sao
    arredondados e concentricos, entao `inner_size` e a caixa livre ANTES de
    arredondar os cantos verticais (raio `raio_cavidade`).

    Tampa: placa plana com quatro furos passantes; a face de baixo aperta o anel.

    Referencial do corpo: origem no centro da face de baixo, +Z para cima. Pontos:
    `base` (na origem) e `tampa` (face do topo, em z = piso + int_z). Referencial da
    tampa: origem no centro da face de vedacao (a de baixo), +Z para cima. Pontos:
    `vedacao` (na origem) e `topo`.

    O comprimento da linha de centro do canal (para escolher o anel ou cortar
    cordao) vai em `notes` do corpo.
    """
    if len(inner_size) != 3:
        raise TemplateError("inner_size tem que ter três comprimentos: (x, y, z)")
    drill = _tap_drill(screw_thread)
    d_through = _clearance_hole(screw_thread)
    shared: dict[str, str] = {
        "int_x": _length_option(inner_size[0], "inner_size[0]"),
        "int_y": _length_option(inner_size[1], "inner_size[1]"),
        "d_oring": _length_option(oring_section, "oring_section"),
        "fator_largura": _num(ORING_WIDTH_FACTOR),
        "largura_canal": "fator_largura * d_oring",
        "terra": _length_option(land, "land"),
        "zona_parafuso": _length_option(screw_zone, "screw_zone"),
        "aba": "2 * terra + largura_canal + zona_parafuso",
        "aba_x": "int_x + 2 * aba",
        "aba_y": "int_y + 2 * aba",
        "x_parafuso": "int_x / 2 + aba - zona_parafuso / 2",
        "y_parafuso": "int_y / 2 + aba - zona_parafuso / 2",
    }
    rule = (
        "simplificação da bancada sobre o Parker O-Ring Handbook, ORD 5700, vedação de face "
        "(tabela 4-3, p. 4-18; cantos, p. 4-3)"
    )
    params: dict[str, str] = {
        **shared,
        "int_z": _length_option(inner_size[2], "inner_size[2]"),
        "parede": _length_option(wall, "wall"),
        "piso": _length_option(floor, "floor") if floor is not None else "parede",
        "compressao": _num(ORING_SQUEEZE),
        "profundidade_canal": "(1 - compressao) * d_oring",
        "fator_canto": _num(ORING_CORNER_FACTOR),
        "raio_canal_int": "fator_canto * d_oring",
        "raio_canal_ext": "raio_canal_int + largura_canal",
        "raio_cavidade": "raio_canal_int - terra",
        "canal_int_x": "int_x + 2 * terra",
        "canal_int_y": "int_y + 2 * terra",
        "canal_ext_x": "canal_int_x + 2 * largura_canal",
        "canal_ext_y": "canal_int_y + 2 * largura_canal",
        "esp_aba": "profundidade_canal + 3 mm",
        "altura": "piso + int_z",
        "ext_x": "int_x + 2 * parede",
        "ext_y": "int_y + 2 * parede",
    }
    origins = {
        "compressao": f"compressão nominal da seção do anel; {rule}",
        "fator_largura": f"largura do canal sobre a seção do anel; {rule}",
        "fator_canto": f"raio interno mínimo do canal nos cantos, em seções do anel; {rule}",
    }
    numbers = ("compressao", "fator_largura", "fator_canto")
    v = _values(params, numbers)

    def mm(pname: str) -> float:
        return v[pname].si * MM_PER_M

    if min(mm(p) for p in ("int_x", "int_y", "int_z", "parede", "piso", "d_oring", "terra")) <= 0:
        raise TemplateError("tamanhos, parede, piso, seção do anel e terra têm que ser positivos")
    if not mm("raio_cavidade") > 0:
        raise TemplateError(
            f"a terra ({_pt_mm(mm('terra'))}) tem que ser menor que o raio interno do canal "
            f"({_pt_mm(mm('raio_canal_int'))} = {_num(ORING_CORNER_FACTOR)} x a seção do anel)"
        )
    if 2 * mm("raio_cavidade") >= min(mm("int_x"), mm("int_y")):
        raise TemplateError("a cavidade é pequena demais para o raio dos cantos do canal")
    # Os furos roscados sao passantes e ficam por fora da caixa de baixo, de modo
    # que so atravessam a aba. Com parede grossa eles desceriam riscando a parede.
    if mm("aba") - mm("zona_parafuso") / 2 - drill / 2 <= mm("parede"):
        raise TemplateError(
            f"com parede de {_pt_mm(mm('parede'))} os furos dos parafusos entrariam na parede da "
            "caixa: diminua a parede ou aumente a terra (land)"
        )
    if mm("altura") <= mm("esp_aba") or mm("zona_parafuso") <= d_through:
        raise TemplateError("a caixa é baixa demais para a aba, ou a faixa de parafusos é estreita")
    fill = oring_gland_fill()
    if fill > ORING_MAX_FILL:
        raise TemplateError("a regra do canal está inconsistente: ocupação acima do máximo")

    def rounded(prefix: str, x: str, y: str, r: str, offset: str, height: str) -> list[dict]:
        return [
            _sketch(f"esb_{prefix}", "XY", [_rect(x, y)], offset=offset),
            _extrude(f"{prefix}_reto", f"esb_{prefix}", height),
            {
                "id": prefix,
                "op": "filete",
                "target": f"{prefix}_reto",
                "edges": {"paralelas_a": "Z"},
                "r": r,
            },
        ]

    def corner_holes(target: str, last: str, kind: dict) -> list[dict]:
        # Dois furos por feature, em cantos opostos: o par e simetrico em relacao ao
        # centro da face, entao o centroide (a origem de `at`) nao sai do lugar.
        return [
            {
                "id": "furos_a",
                "op": "furo",
                "on": _face(target, "+Z"),
                "at": ["-x_parafuso", "-y_parafuso"],
                "pattern": {"linear": {"n": 2, "step": ["2 * x_parafuso", "2 * y_parafuso"]}},
                **kind,
            },
            {
                "id": last,
                "op": "furo",
                "on": _face("furos_a", "+Z"),
                "at": ["-x_parafuso", "y_parafuso"],
                "pattern": {"linear": {"n": 2, "step": ["2 * x_parafuso", "-2 * y_parafuso"]}},
                **kind,
            },
        ]

    body_features: list[dict] = [
        _sketch("esb_caixa", "XY", [_rect("ext_x", "ext_y")]),
        _extrude("caixa", "esb_caixa", "altura - esp_aba"),
        _sketch("esb_aba", "XY", [_rect("aba_x", "aba_y")], offset="altura - esp_aba"),
        _extrude("aba_solida", "esb_aba", "esp_aba"),
        {"id": "bruto", "op": "uniao", "of": ["caixa", "aba_solida"]},
        *corner_holes("bruto", "furado", {"kind": "rosca", "thread": screw_thread}),
        *rounded(
            "cavidade", "int_x", "int_y", "raio_cavidade", "piso", f"int_z + {_CUT_OVERSHOOT}"
        ),
        {"id": "oco", "op": "subtracao", "target": "furado", "tools": ["cavidade"]},
        # Canal: prisma externo arredondado menos prisma interno arredondado. O
        # interno e mais comprido nos dois sentidos para nao deixar face coincidente.
        *rounded(
            "canal_ext",
            "canal_ext_x",
            "canal_ext_y",
            "raio_canal_ext",
            "altura - profundidade_canal",
            f"profundidade_canal + {_CUT_OVERSHOOT}",
        ),
        *rounded(
            "canal_int",
            "canal_int_x",
            "canal_int_y",
            "raio_canal_int",
            f"altura - profundidade_canal - {_CUT_OVERSHOOT}",
            f"profundidade_canal + 3 * {_CUT_OVERSHOOT}",
        ),
        {"id": "anel", "op": "subtracao", "target": "canal_ext", "tools": ["canal_int"]},
        {"id": "corpo", "op": "subtracao", "target": "oco", "tools": ["anel"]},
    ]
    note = f"{_DESIGN_NOTE} sealed_box"
    body_mounts = [
        _face_mount("base", (0, 0, 0), (0, 0, -1), (1, 0, 0), note),
        _face_mount("tampa", (0, 0, mm("altura")), (0, 0, 1), (1, 0, 0), note),
    ]
    width_mm, depth_mm = mm("largura_canal"), mm("profundidade_canal")
    center_x = mm("canal_int_x") + width_mm
    center_y = mm("canal_int_y") + width_mm
    center_r = mm("raio_canal_int") + width_mm / 2
    center_len = rounded_rectangle_perimeter(center_x, center_y, center_r)
    not_proven = (
        "Estanqueidade é intenção de projeto: a bancada não testa vedação. O canal usa fatores "
        "fixos tirados da tabela 4-3 do Parker O-Ring Handbook (p. 4-18), que dá profundidade e "
        "largura por seção de anel. Para anel de 1,78 mm com líquido a tabela pede canal mais "
        "largo, de 1,44 a 1,53 vezes a seção: confira a linha do seu anel antes de fabricar."
    )
    body_notes = (
        not_proven,
        f"Canal para anel de seção {_pt_mm(mm('d_oring'))}: largura {_pt_mm(width_mm)}, "
        f"profundidade {_pt_mm(depth_mm)} (compressão nominal de {ORING_SQUEEZE:.0%}), "
        f"ocupação do canal de {fill:.0%}.",
        f"Linha de centro do canal: {_pt_mm(round(center_len, 2))} de comprimento, cantos de "
        f"raio {_pt_mm(center_r)}. Escolha o anel por esse comprimento ou corte e cole cordão.",
        "Quatro parafusos, um em cada canto: a rigidez da tampa entre parafusos não é conferida.",
        "O ponto 'tampa' foi calculado com piso e int_z padrão e não acompanha os parâmetros.",
    )
    body = Template(
        _doc(f"{name}_corpo", material_id, params, body_features, body_mounts), origins, body_notes
    )

    lid_params = {
        **shared,
        "esp_tampa": _length_option(lid_thickness, "lid_thickness"),
        "d_furo_parafuso": _mm_text(d_through),
    }
    lid_origins = {
        "fator_largura": origins["fator_largura"],
        "d_furo_parafuso": f"furo passante para {screw_thread}, série média da ISO 273",
    }
    lv = _values(lid_params, ("fator_largura",))
    lid_features: list[dict] = [
        _sketch("esb_tampa", "XY", [_rect("aba_x", "aba_y")]),
        _extrude("placa", "esb_tampa", "esp_tampa"),
        *corner_holes("placa", "tampa", {"kind": "passante", "d": "d_furo_parafuso"}),
    ]
    lid_mounts = [
        _face_mount("vedacao", (0, 0, 0), (0, 0, -1), (1, 0, 0), note),
        _face_mount("topo", (0, 0, lv["esp_tampa"].si * MM_PER_M), (0, 0, 1), (1, 0, 0), note),
    ]
    lid_notes = (
        not_proven,
        "Os parâmetros da aba são os mesmos do corpo: mude nos dois documentos ou gere de novo.",
        f"Broca dos furos do corpo: {_pt_mm(drill)} para {screw_thread}.",
    )
    lid = Template(
        _doc(f"{name}_tampa", material_id, lid_params, lid_features, lid_mounts),
        lid_origins,
        lid_notes,
    )
    return body, lid


# --- Conferencia de interferencia ----------------------------------------------------------


def envelope_solid(part: Any, shapes: Iterable[str] | None = None) -> Any:
    """Corpo de reserva da peca como solido do kernel, em mm, no referencial da peca.

    Caixas (centradas em X e Y, crescendo em +Z de `at`) e cilindros (crescendo em
    +Z de `at`), cada um na pose do seu `at`. Cilindro com `flat` e eixo D: tira-se
    o que passa da face plana, que fica em x = flat - d / 2 do lado +X de `at`, no
    comprimento todo do cilindro (e o que o schema da peca diz; se o eixo real so
    tem chanfro num trecho, o corpo de reserva e menor que a peca nesse trecho).

    `shapes`: nomes das formas a incluir; None inclui todas.
    """
    bd = load_kernel()
    wanted = None if shapes is None else set(shapes)
    low = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    solid = None
    found: set[str] = set()
    for item in part.envelope:
        if wanted is not None and item.name not in wanted:
            continue
        if item.name:
            found.add(item.name)
        x, _, z = item.at.rotation()
        origin = tuple(c * MM_PER_M for c in item.at.xyz_si)
        plane = bd.Plane(origin=origin, x_dir=x, z_dir=z)
        if isinstance(item, EnvelopeBox):
            local = bd.Box(
                item.size_x.si * MM_PER_M,
                item.size_y.si * MM_PER_M,
                item.size_z.si * MM_PER_M,
                align=low,
            )
        else:
            d = item.diameter.si * MM_PER_M
            length = item.length.si * MM_PER_M
            local = bd.Cylinder(d / 2, length, align=low)
            if item.flat is not None:
                x_flat = item.flat.si * MM_PER_M - d / 2
                # O chanfro ocupa so os ultimos flat_length da ponta, quando informado.
                flat_len = length if item.flat_length is None else item.flat_length.si * MM_PER_M
                z0 = length - flat_len
                local = local - bd.Pos(x_flat, 0, z0) * bd.Box(
                    d, 2 * d, flat_len + 1.0, align=(bd.Align.MIN, bd.Align.CENTER, bd.Align.MIN)
                )
        placed = plane * local
        solid = placed if solid is None else solid + placed
    if wanted is not None and wanted - found:
        missing = ", ".join(sorted(wanted - found))
        raise TemplateError(f"o corpo de reserva da peça {part.id} não tem: {missing}")
    if solid is None:
        raise TemplateError(f"a peça {part.id} não tem corpo de reserva (envelope)")
    return solid


def place(solid: Any, frame: Frame) -> Any:
    """Copia do solido (mm) na pose `frame` (metros), por movimento rigido."""
    bd = load_kernel()
    rot = np.asarray(frame.rot, dtype=float)
    pos = np.asarray(frame.pos, dtype=float) * MM_PER_M
    plane = bd.Plane(
        origin=tuple(float(c) for c in pos),
        x_dir=tuple(float(c) for c in rot[:, 0]),
        z_dir=tuple(float(c) for c in rot[:, 2]),
    )
    return solid.moved(bd.Location(plane))


def interference_volume(a: Any, b: Any) -> float:
    """Volume da intersecao booleana de dois solidos, em mm^3. Compare com
    INTERFERENCE_TOL_MM3. Intersecao vazia (None ou lista vazia do kernel) e zero."""
    common = a & b
    if common is None:
        return 0.0
    if isinstance(common, list | tuple):
        return float(sum(float(getattr(s, "volume", 0.0)) for s in common))
    return float(getattr(common, "volume", 0.0))


# --- Registro para o servidor ----------------------------------------------------------------


@dataclass(frozen=True)
class TemplateArg:
    name: str
    # "peca" (id de peca da biblioteca), "material" (id de material), "comprimento"
    # (texto com unidade), "inteiro" ou "escolha".
    kind: str
    title: str
    default: Any = None
    required: bool = False
    choices: tuple[str, ...] = ()
    # Para kind "peca": o que a peca precisa ter para servir.
    needs: str = ""


@dataclass(frozen=True)
class TemplateInfo:
    id: str
    title: str
    description: str
    # Nome de cada documento devolvido, na ordem.
    pieces: tuple[str, ...]
    args: tuple[TemplateArg, ...]
    func: Callable[..., Any]


def _chassis_from_args(
    length: str,
    width: str,
    thickness: str,
    material_id: str,
    holes_x: int = 5,
    holes_y: int = 3,
    **options: Any,
) -> Template:
    holes = None if holes_x == 0 or holes_y == 0 else (holes_x, holes_y)
    return chassis_plate(length, width, thickness, material_id, holes=holes, **options)


def _box_from_args(
    inner_x: str, inner_y: str, inner_z: str, wall: str, material_id: str, **options: Any
) -> tuple[Template, Template]:
    return sealed_box((inner_x, inner_y, inner_z), wall, material_id, **options)


def _material_arg() -> TemplateArg:
    return TemplateArg("material_id", "material", "Material", required=True)


def _len_arg(name: str, title: str, default: str | None = None) -> TemplateArg:
    return TemplateArg(name, "comprimento", title, default=default, required=default is None)


TEMPLATES: dict[str, TemplateInfo] = {
    t.id: t
    for t in (
        TemplateInfo(
            "motor_bracket",
            "Suporte em L para motor",
            "Suporte em L para motor preso pela face, com a furação lida da própria peça.",
            ("suporte",),
            (
                TemplateArg(
                    "motor_part",
                    "peca",
                    "Motor",
                    required=True,
                    needs="ponto 'flange' (círculo de furos roscados) e corpo de reserva com "
                    "'corpo' e 'eixo'",
                ),
                _material_arg(),
                _len_arg("thickness", "Espessura", "4 mm"),
                _len_arg("base_length", "Comprimento da base", "30 mm"),
                _len_arg("side_margin", "Aba lateral", "10 mm"),
                _len_arg("top_margin", "Margem no topo", "4 mm"),
                _len_arg("body_clearance", "Folga embaixo do corpo do motor", "1 mm"),
                _len_arg("opening_clearance", "Folga radial da abertura central", "0.5 mm"),
            ),
            motor_bracket,
        ),
        TemplateInfo(
            "d_hub",
            "Cubo para eixo D",
            "Cubo de roda com furo D para o eixo do motor e flange com furos roscados.",
            ("cubo",),
            (
                TemplateArg(
                    "motor_part", "peca", "Motor", required=True, needs="ponto 'eixo' (eixo D)"
                ),
                _material_arg(),
                _len_arg("clearance", "Folga diametral do encaixe", "0.1 mm"),
                _len_arg("flange_thickness", "Espessura da flange", "4 mm"),
                TemplateArg(
                    "round_relief",
                    "comprimento",
                    "Trecho redondo do eixo junto ao ressalto (opcional)",
                ),
                TemplateArg("bolt_count", "inteiro", "Furos da flange", default=4),
            ),
            d_hub,
        ),
        TemplateInfo(
            "wheel",
            "Roda",
            "Disco com furo D ou com furação para o cubo. Só geometria, sem pneu.",
            ("roda",),
            (
                _len_arg("diameter", "Diâmetro"),
                _len_arg("width", "Largura"),
                _material_arg(),
                TemplateArg("bore", "escolha", "Furo", default="cubo", choices=("cubo", "d")),
                TemplateArg(
                    "motor_part", "peca", "Motor (para furo D)", needs="ponto 'eixo' (eixo D)"
                ),
                _len_arg("hub_body_diameter", "Diâmetro do corpo do cubo", "12 mm"),
                _len_arg("bolt_circle", "Círculo de furos do cubo", "20 mm"),
                TemplateArg("bolt_count", "inteiro", "Furos do cubo", default=4),
            ),
            wheel,
        ),
        TemplateInfo(
            "chassis_plate",
            "Placa de chassi",
            "Placa retangular com furação em grade.",
            ("placa",),
            (
                _len_arg("length", "Comprimento"),
                _len_arg("width", "Largura"),
                _len_arg("thickness", "Espessura"),
                _material_arg(),
                TemplateArg("holes_x", "inteiro", "Furos ao longo do comprimento", default=5),
                TemplateArg("holes_y", "inteiro", "Furos ao longo da largura", default=3),
                _len_arg("hole_pitch", "Passo da grade", "20 mm"),
            ),
            _chassis_from_args,
        ),
        TemplateInfo(
            "battery_holder",
            "Berço de bateria",
            "Bandeja para a bateria, com o vão lido do corpo de reserva da peça.",
            ("berco",),
            (
                TemplateArg(
                    "battery_part",
                    "peca",
                    "Bateria",
                    required=True,
                    needs="corpo de reserva com uma caixa",
                ),
                _material_arg(),
                _len_arg("clearance", "Folga de cada lado", "0.5 mm"),
                _len_arg("wall", "Parede", "2 mm"),
                _len_arg("floor", "Piso", "2 mm"),
            ),
            battery_holder,
        ),
        TemplateInfo(
            "sealed_box",
            "Caixa com tampa e canal de o-ring",
            "Corpo e tampa com canal para o-ring. Estanqueidade é intenção de projeto: a "
            "bancada não testa vedação.",
            ("corpo", "tampa"),
            (
                _len_arg("inner_x", "Interno em X"),
                _len_arg("inner_y", "Interno em Y"),
                _len_arg("inner_z", "Interno em Z"),
                _len_arg("wall", "Parede"),
                _material_arg(),
                _len_arg("oring_section", "Seção do o-ring", "2 mm"),
                _len_arg("lid_thickness", "Espessura da tampa", "3 mm"),
            ),
            _box_from_args,
        ),
    )
}


def list_templates() -> list[dict]:
    """Os modelos, em dicionarios simples, para o servidor listar."""
    return [
        {
            "id": t.id,
            "title": t.title,
            "description": t.description,
            "pieces": list(t.pieces),
            "args": [
                {
                    "name": a.name,
                    "kind": a.kind,
                    "title": a.title,
                    "default": a.default,
                    "required": a.required,
                    "choices": list(a.choices),
                    "needs": a.needs,
                }
                for a in t.args
            ],
        }
        for t in TEMPLATES.values()
    ]


def generate(template_id: str, library: Any, args: Mapping[str, Any]) -> tuple[Template, ...]:
    """Gera um modelo do registro. `args` traz texto, inteiros e ids de peca; os ids
    de peca (argumentos do tipo "peca") sao trocados pela peca de `library`
    (dicionario id -> peca ou LoadReport). Devolve sempre uma tupla de Template, na
    ordem de `pieces`."""
    info = TEMPLATES.get(template_id)
    if info is None:
        raise TemplateError(f"modelo desconhecido: '{template_id}'")
    parts = getattr(library, "parts", library)
    known = {a.name: a for a in info.args}
    call: dict[str, Any] = {}
    for key, value in args.items():
        arg = known.get(key)
        if arg is None:
            raise TemplateError(f"o modelo '{template_id}' não tem o argumento '{key}'")
        if value is None:
            continue
        if arg.kind == "peca":
            if value not in parts:
                raise TemplateError(f"a peça '{value}' não está na biblioteca")
            value = parts[value]
        elif arg.kind == "inteiro":
            if isinstance(value, bool) or not isinstance(value, int):
                raise TemplateError(f"o argumento '{key}' tem que ser um número inteiro")
        elif arg.kind == "escolha" and value not in arg.choices:
            raise TemplateError(f"o argumento '{key}' tem que ser um de: {', '.join(arg.choices)}")
        elif arg.kind == "material" and (not isinstance(value, str) or not value):
            raise TemplateError("material_id tem que ser o id de um material da biblioteca")
        call[key] = value
    missing = [a.name for a in info.args if a.required and a.name not in call]
    if missing:
        raise TemplateError(f"o modelo '{template_id}' exige: {', '.join(missing)}")
    out = info.func(**call)
    return out if isinstance(out, tuple) else (out,)


__all__ = [
    "CLEARANCE_HOLE_MM",
    "INTERFERENCE_TOL_MM3",
    "ORING_CORNER_FACTOR",
    "ORING_MAX_FILL",
    "ORING_SQUEEZE",
    "ORING_WIDTH_FACTOR",
    "TEMPLATES",
    "Template",
    "TemplateArg",
    "TemplateError",
    "TemplateInfo",
    "battery_holder",
    "chassis_plate",
    "d_hub",
    "dump_peca",
    "envelope_frame",
    "envelope_solid",
    "generate",
    "interference_volume",
    "list_templates",
    "motor_bracket",
    "oring_gland_fill",
    "oring_groove",
    "place",
    "rounded_rectangle_perimeter",
    "sealed_box",
    "wheel",
]
