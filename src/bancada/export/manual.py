"""Manual de montagem gerado do arquivo do robo, em Markdown e em HTML autonomo.

Etapas, nesta ordem:
  1. os corpos da estrutura (o que fabricar ou separar);
  2. a montagem mecanica, a partir do corpo raiz (o chassi) e seguindo as juntas:
     primeiro as pecas presas ao raiz, depois cada junta que sai dele com o corpo
     filho e as pecas presas a esse filho, e assim por diante;
  3. as ligacoes eletricas, na ordem do arquivo.

O manual so diz o que o arquivo do robo diz. Parafusos, bitola de fio, torque de
aperto e ferramentas nao estao no documento do robo e por isso nao aparecem; o
manual avisa disso no fim. Poses sao as do arquivo: referencial do robo, x para a
frente, z para cima, z = 0 no chao.

Imagens: vistas do modelo pelo renderizador offscreen do MuJoCo (export/render.py).
Se ele nao funcionar na maquina, o manual sai sem imagens e com o aviso.
"""

from __future__ import annotations

import base64
import html
import math
from dataclasses import dataclass, field
from pathlib import Path

from bancada.export.render import VIEWS, render_views
from bancada.export.shopping import describe_geometry
from bancada.parts.schema import PartBase
from bancada.robot.compile import build_mjcf
from bancada.robot.schema import Mount, Pose, Robot
from bancada.robot.tracks import describe_belt
from bancada.scenario.schema import Scenario

IMAGE_DIR = "imagens"
_JOINT_NAMES = {
    "fixed": "fixa (sem movimento)",
    "hinge": "de rotação",
    "slide": "deslizante",
    "ball": "esférica",
    "free": "livre",
}


class ManualError(ValueError):
    pass


@dataclass
class Step:
    title: str
    items: list[str] = field(default_factory=list)


@dataclass
class Section:
    title: str
    intro: str
    steps: list[Step] = field(default_factory=list)


@dataclass
class Manual:
    robot: str
    sections: list[Section]
    images: dict[str, bytes] = field(default_factory=dict)  # nome do arquivo -> PNG
    warnings: list[str] = field(default_factory=list)
    closing: list[str] = field(default_factory=list)

    @property
    def steps(self) -> list[Step]:
        return [step for section in self.sections for step in section.steps]


def _pose(pose: Pose) -> str:
    text = "posição x = {:g} mm, y = {:g} mm, z = {:g} mm".format(*(v * 1000 for v in pose.xyz))
    if any(abs(a) > 1e-12 for a in pose.rpy):
        text += ", giro (roll, pitch, yaw) = ({:g}°, {:g}°, {:g}°)".format(
            *(math.degrees(a) for a in pose.rpy)
        )
    return text


def _part_name(mount: Mount, library: dict[str, PartBase]) -> str:
    part = library.get(mount.part)
    if part is None:
        return f"`{mount.part}` (peça fora da biblioteca)"
    return f"{part.manufacturer} {part.model} (`{mount.part}`)"


def drawing_scenario() -> Scenario:
    """Plano so para desenhar o robo. O atrito nao e usado: nada e simulado."""
    return Scenario.model_validate(
        {
            "name": "desenho",
            "world": {
                "type": "plane",
                "friction": {
                    "value": 1.0,
                    "unit": "dimensionless",
                    "source": {"note": "cenario de desenho do manual; nada e simulado nele"},
                    "confidence": "estimado",
                    "tol_rel": 0,
                },
            },
        }
    )


def build_manual(
    robot: Robot,
    library: dict[str, PartBase],
    *,
    render: bool = True,
    base_dir: Path | None = None,
) -> Manual:
    bodies = {body.name: body for body in robot.bodies}
    children = {joint.child for joint in robot.joints}
    roots = [name for name in bodies if name not in children]
    if len(roots) != 1:
        raise ManualError(f"o robô precisa de exatamente um corpo raiz; achei {roots}")
    root = roots[0]
    mounts_on: dict[str, list[Mount]] = {name: [] for name in bodies}
    for mount in robot.mounts:
        if mount.body not in bodies:
            raise ManualError(f"montagem '{mount.name}' cita corpo inexistente '{mount.body}'")
        mounts_on[mount.body].append(mount)
    driver_of = {m.drives_joint: m for m in robot.mounts if m.drives_joint}

    # --- 1. corpos ---
    structure = Section(
        "Corpos da estrutura",
        "Separe ou fabrique os corpos abaixo. As cotas são as do arquivo do robô.",
    )
    for body in robot.bodies:
        items = [f"Geometria: {describe_geometry(body.geometry)}."]
        if body.mass is not None:
            items.append(f"Massa de projeto: {body.mass * 1000:g} g.")
        if body.material:
            items.append(f"Material: `{body.material}`.")
        role = " (corpo raiz: a montagem começa por ele)" if body.name == root else ""
        structure.steps.append(Step(f"Corpo `{body.name}`{role}", items))
    for track in robot.tracks:
        belt = describe_belt(robot, track)
        around = f"Vai em volta de `{track.wheels[0]}` e `{track.wheels[1]}`."
        structure.steps.append(
            Step(f"Esteira `{track.name}`", [f"{belt[0].upper()}{belt[1:]}.", around])
        )

    # --- 2. montagem mecanica, em largura a partir do raiz ---
    assembly = Section(
        "Montagem mecânica",
        "Poses no referencial do robô: x para a frente, z para cima, z = 0 no chão.",
    )

    def mount_items(body: str) -> list[str]:
        items = []
        for mount in mounts_on[body]:
            text = f"`{mount.name}`: {_part_name(mount, library)}, {_pose(mount.pose)}."
            if mount.drives_joint:
                text += f" Aciona a junta `{mount.drives_joint}`."
            items.append(text)
        return items

    assembly.steps.append(
        Step(
            f"Posicionar o corpo raiz `{root}`",
            [f"Corpo `{root}`: {_pose(bodies[root].pose)}."],
        )
    )
    if mounts_on[root]:
        assembly.steps.append(Step(f"Prender as peças em `{root}`", mount_items(root)))
    queue = [root]
    placed = {root}
    while queue:
        parent = queue.pop(0)
        for joint in robot.joints:
            if joint.parent != parent:
                continue
            child = bodies[joint.child]
            items = [
                f"Corpo `{joint.child}`: {_pose(child.pose)}.",
                f"Junta {_JOINT_NAMES[joint.type]}"
                + (
                    ""
                    if joint.type in ("fixed", "ball", "free")
                    else " em torno do eixo ({:g}, {:g}, {:g}) do corpo `{}`".format(
                        *joint.axis, joint.child
                    )
                )
                + ".",
            ]
            motor = driver_of.get(joint.name)
            if motor is not None:
                items.append(
                    f"Junta acionada por `{motor.name}` ({_part_name(motor, library)}), "
                    f"preso em `{motor.body}`."
                )
            assembly.steps.append(
                Step(f"Junta `{joint.name}`: montar `{joint.child}` em `{parent}`", items)
            )
            if mounts_on[joint.child]:
                assembly.steps.append(
                    Step(f"Prender as peças em `{joint.child}`", mount_items(joint.child))
                )
            placed.add(joint.child)
            queue.append(joint.child)
    missing = [name for name in bodies if name not in placed]
    if missing:
        raise ManualError(f"corpos sem caminho de juntas até o raiz: {missing}")

    # --- 3. ligacoes eletricas ---
    wiring = Section(
        "Ligações elétricas",
        "Uma ligação por linha do arquivo do robô, no formato montagem.terminal, na ordem "
        "em que aparecem no arquivo.",
    )
    by_name = {mount.name: mount for mount in robot.mounts}
    for index, wire in enumerate(robot.wires, start=1):
        ends = []
        for end in (wire.a, wire.b):
            mount_name, terminal = end.split(".", 1)
            mount = by_name.get(mount_name)
            what = _part_name(mount, library) if mount else "montagem inexistente no arquivo"
            ends.append(f"terminal `{terminal}` de `{mount_name}` ({what})")
        wiring.steps.append(
            Step(f"Ligação {index}: `{wire.a}` a `{wire.b}`", [f"Ligar o {ends[0]} ao {ends[1]}."])
        )
    if not robot.wires:
        wiring.intro = "O arquivo do robô não descreve nenhuma ligação elétrica."

    manual = Manual(robot.name, [structure, assembly, wiring])
    manual.closing = [
        "Este manual lista só o que o arquivo do robô descreve. Parafusos e outras "
        "fixações, bitola e comprimento dos fios, conectores, torque de aperto e "
        "ferramentas não constam do arquivo e por isso não aparecem aqui.",
        "As poses das peças são as posições de montagem do modelo; o encaixe mecânico "
        "entre peça e corpo não é conferido pela bancada.",
    ]
    if render:
        try:
            xml = build_mjcf(robot, library, drawing_scenario(), base_dir=base_dir)
            manual.images, reason = render_views(xml)
        except (ValueError, OSError) as error:
            reason = f"não foi possível montar o modelo para desenhar: {error}"
        if reason:
            manual.warnings.append(f"Manual sem imagens: {reason}.")
        else:
            manual.closing.append(
                "As imagens são vistas do modelo de simulação. Nelas cada peça montada é uma "
                "esfera vermelha pequena na posição de montagem, não a forma real da peça, e "
                "as cores são só do desenho."
            )
    else:
        manual.warnings.append("Manual sem imagens: a renderização não foi pedida.")
    return manual


def to_markdown(manual: Manual) -> str:
    lines = [f"# Manual de montagem: {manual.robot}", ""]
    lines += [f"> {warning}" for warning in manual.warnings]
    if manual.warnings:
        lines.append("")
    for name, caption, *_ in VIEWS:
        if name in manual.images:
            lines += [f"![{caption}]({IMAGE_DIR}/{name})", ""]
    number = 0
    for index, section in enumerate(manual.sections, start=1):
        lines += [f"## {index}. {section.title}", "", section.intro, ""]
        for step in section.steps:
            number += 1
            lines += [f"### Etapa {number}. {step.title}", ""]
            lines += [f"- {item}" for item in step.items]
            lines.append("")
    lines += ["## Limites deste manual", ""]
    lines += [f"- {text}" for text in manual.closing]
    lines.append("")
    return "\n".join(lines)


def _inline(text: str) -> str:
    """Escapa o texto e troca `codigo` por <code>."""
    parts = html.escape(text).split("`")
    out = []
    for index, part in enumerate(parts):
        out.append(f"<code>{part}</code>" if index % 2 else part)
    return "".join(out)


_STYLE = (
    "body{font-family:system-ui,sans-serif;max-width:52rem;margin:2rem auto;padding:0 1rem;"
    "line-height:1.5;color:#1c1c1c}h1,h2,h3{line-height:1.2}h3{margin-top:1.5rem}"
    "code{background:#f0f0f0;padding:0 .25rem;border-radius:3px}"
    "figure{margin:1rem 0}img{max-width:100%;border:1px solid #ccc}"
    ".aviso{border-left:4px solid #b8860b;background:#fdf6e3;padding:.5rem 1rem}"
)


def to_html(manual: Manual) -> str:
    """HTML de arquivo unico: estilo embutido e imagens em base64."""
    title = f"Manual de montagem: {html.escape(manual.robot)}"
    out = [
        "<!DOCTYPE html>",
        '<html lang="pt-BR"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{title}</title><style>{_STYLE}</style></head><body>",
        f"<h1>{title}</h1>",
    ]
    out += [f'<p class="aviso">{_inline(warning)}</p>' for warning in manual.warnings]
    for name, caption, *_ in VIEWS:
        if name in manual.images:
            data = base64.b64encode(manual.images[name]).decode("ascii")
            out.append(
                f'<figure><img alt="{html.escape(caption)}" src="data:image/png;base64,{data}">'
                f"<figcaption>{html.escape(caption)}</figcaption></figure>"
            )
    number = 0
    for index, section in enumerate(manual.sections, start=1):
        out += [f"<h2>{index}. {_inline(section.title)}</h2>", f"<p>{_inline(section.intro)}</p>"]
        for step in section.steps:
            number += 1
            out.append(f"<h3>Etapa {number}. {_inline(step.title)}</h3>")
            out.append("<ul>" + "".join(f"<li>{_inline(i)}</li>" for i in step.items) + "</ul>")
    out.append("<h2>Limites deste manual</h2>")
    out.append("<ul>" + "".join(f"<li>{_inline(text)}</li>" for text in manual.closing) + "</ul>")
    out.append("</body></html>")
    return "\n".join(out) + "\n"


def write_manual(manual: Manual, out_dir: Path) -> list[Path]:
    """Grava manual.md, manual.html e imagens/*.png em `out_dir`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = [out_dir / "manual.md", out_dir / "manual.html"]
    written[0].write_text(to_markdown(manual), encoding="utf-8")
    written[1].write_text(to_html(manual), encoding="utf-8")
    if manual.images:
        (out_dir / IMAGE_DIR).mkdir(exist_ok=True)
        for name, data in manual.images.items():
            path = out_dir / IMAGE_DIR / name
            path.write_bytes(data)
            written.append(path)
    return written
