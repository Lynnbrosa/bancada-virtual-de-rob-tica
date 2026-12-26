"""Comandos da visao do robo de cano: `bancada visao limites` e `bancada visao demo`."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

DEFAULT_CAMERA = "raspberrypi.camera-module-3-wide"


def _setup(args: argparse.Namespace):
    """(intrinsecos, raio em m, exposicao em s ou None); ValueError com a causa."""
    from bancada.core.units import parse_dimensioned
    from bancada.learn.camera import camera_spec
    from bancada.parts import load_library

    report = load_library(Path(args.parts or os.environ.get("BANCADA_PARTS_DIR", "parts")))
    if not report.ok:
        raise ValueError("biblioteca com erro; rode 'bancada parts validate'")
    part = report.parts.get(args.camera)
    if part is None or part.category != "camera":
        raise ValueError(f"não há câmera '{args.camera}' na biblioteca de peças")
    diameter = parse_dimensioned(args.diametro, "m")
    exposure = parse_dimensioned(args.exposicao, "s") if args.exposicao else None
    if diameter <= 0 or (exposure is not None and exposure <= 0):
        raise ValueError("diâmetro e exposição têm que ser maiores que zero")
    return camera_spec(part).intrinsics, diameter / 2, exposure


def cmd_limits(args: argparse.Namespace) -> int:
    from bancada.vision.limits import RESOLVED_PIXELS, table

    try:
        intr, radius, exposure = _setup(args)
    except ValueError as exc:
        print(f"erro: {exc}", file=sys.stderr)
        return 2
    print(f"{args.camera} no eixo de um cano de {2e3 * radius:.0f} mm, {intr.width}x{intr.height}")
    print("distância  pixel na parede (mm)  menor rachadura (mm)       velocidade máx.")
    print("  (mm)      ao longo   na volta  circunfer.  longitud.   (borrão de 1 pixel)")
    for row in table(radius, intr, exposure):
        speed = f"{row.max_speed * 1e3:8.0f} mm/s" if row.max_speed else "  sem exposição"
        print(
            f"{row.z * 1e3:6.0f}  {row.pixel_axial * 1e3:10.2f} {row.pixel_around * 1e3:10.2f}"
            f" {row.min_circumferential_crack * 1e3:11.2f}"
            f" {row.min_longitudinal_crack * 1e3:10.2f}   {speed}"
        )
    print(
        f"Menor rachadura = {RESOLVED_PIXELS:.0f} pixels na largura, só pela geometria. Para o "
        "quadro inteiro nítido vale a velocidade da primeira linha."
    )
    print("Não inclui foco, distorção da lente, vibração, obturador rolante nem água.")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    try:
        from bancada.vision.evaluate import evaluate
        from bancada.vision.limits import nearest_full_ring
        from bancada.vision.report import NOTICE, write_demo
    except ModuleNotFoundError as exc:
        if exc.name is None or exc.name.split(".")[0] != "scipy":
            raise
        print("erro: falta o scipy; instale com: uv sync --extra vision", file=sys.stderr)
        return 2

    try:
        intr, radius, exposure = _setup(args)
        start = 1.06 * nearest_full_ring(intr, radius)
        z_range = (start, start + 0.2)
        evaluation = (
            evaluate(intr, radius, z_range, processes=args.processos) if args.avaliar else None
        )
        png, data = write_demo(
            Path(args.saida), intr, args.camera, radius, z_range, exposure, evaluation
        )
    except (OSError, ValueError) as exc:
        print(f"erro: {exc}", file=sys.stderr)
        return 2
    print(f"imagem: {png}\nnúmeros: {data}\n{NOTICE}")
    return 0


def add_vision_parsers(sub) -> None:
    vision = sub.add_parser("visao", help="visão do robô de cano: limites da câmera e demonstração")
    vsub = vision.add_subparsers(dest="vision_command", required=True)

    def common(parser) -> None:
        parser.add_argument("--camera", default=DEFAULT_CAMERA, help="id da peça de câmera")
        parser.add_argument("--diametro", default="300 mm", help='diâmetro interno, ex.: "300 mm"')
        parser.add_argument("--exposicao", help='tempo de exposição, ex.: "2 ms"')
        parser.add_argument("--parts", help="pasta da biblioteca de peças")

    lim = vsub.add_parser("limites", help="menor rachadura visível e velocidade máxima")
    common(lim)
    lim.set_defaults(func=cmd_limits)

    demo = vsub.add_parser("demo", help="gera uma imagem sintética com as detecções e um JSON")
    common(demo)
    demo.add_argument("--saida", required=True, help="pasta onde gravar visao.png e visao.json")
    demo.add_argument(
        "--avaliar", action="store_true", help="mede também o detector (alguns minutos)"
    )
    demo.add_argument("--processos", type=int, default=1, help="processos usados por --avaliar")
    demo.set_defaults(func=cmd_demo)
