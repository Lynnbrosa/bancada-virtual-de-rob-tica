"""Pecas da oficina prontas para impressao: STEP, STL e 3MF de cada peca do robo.

As pecas sao as de `robot.pieces` e as de arquivos `<nome>.peca.yaml` ao lado do
robo que algum corpo usa (geometry: {shape: solido, piece: <nome>}). Cada uma e
construida pelo kernel de CAD (bancada.cad), girada para a mesa de impressao
(cad.orient_for_print, uma heuristica: maior face plana para baixo) e exportada
nos tres formatos a partir do MESMO solido orientado.

Criterio de aceite do STL (Fase 9): malha estanque e volume igual ao do solido
dentro da tolerancia derivada em bancada/cad/export.py (deflexao da malha vezes a
area, mais o arredondamento de float32). Os dois numeros sao medidos em cada
exportacao e vao para o LEIA-ME. STL reprovado nao e entregue: o arquivo nao e
gravado, e o 3MF (que sai da mesma triangulacao do kernel e nao tem conferencia
propria aqui) tambem nao. O STEP e a geometria exata e sai sempre.

Sem o extra `cad` instalado nada e exportado e o motivo volta como aviso.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from bancada.parts.schema import PartBase
from bancada.robot.schema import Robot

README_FILE = "LEIA-ME.md"


@dataclass
class PieceExport:
    name: str
    material: str
    volume: float  # m^3, do solido exato
    mass: float  # kg, volume vezes a densidade do material
    files: list[Path]
    watertight: bool
    triangles: int
    volume_error_rel: float  # |V_malha - V_solido| / V_solido, medido
    volume_tolerance_rel: float  # limite derivado para esse erro
    within_tolerance: bool
    # Area da face apoiada na mesa (mm^2); None se nenhuma face plana serviu.
    face_area_mm2: float | None
    orientation_note: str
    size_mm: tuple[float, float, float]  # caixa envolvente ja orientada

    @property
    def accepted(self) -> bool:
        return self.watertight and self.within_tolerance


@dataclass
class PartsExport:
    files: list[Path] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    pieces: list[PieceExport] = field(default_factory=list)


def piece_names(robot: Robot) -> list[str]:
    """Pecas embutidas no documento e as que os corpos referenciam, sem repetir."""
    names = list(robot.pieces)
    for body in robot.bodies:
        piece = getattr(body.geometry, "piece", None)
        if piece and piece not in names:
            names.append(piece)
    return names


def export_pieces(
    robot: Robot,
    library: dict[str, PartBase],
    folder: Path,
    *,
    base_dir: Path | None = None,
) -> PartsExport:
    """Exporta as pecas da oficina de `robot` em `folder`. `base_dir` e a pasta do
    arquivo do robo (onde ficam os `.peca.yaml` referenciados)."""
    from bancada import cad
    from bancada.robot.solid import SolidError, piece_doc

    out = PartsExport()
    names = piece_names(robot)
    if not names:
        out.warnings.append(
            "Peças para impressão: o robô não tem peças da oficina "
            "(nenhum corpo com `shape: solido` e nada em `pieces`)."
        )
        return out
    try:
        cad.load_kernel()
    except cad.KernelUnavailableError as error:
        out.warnings.append(f"Peças para impressão fora da entrega: {error}")
        return out

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        try:
            doc = piece_doc(robot, name, base_dir)
            built = cad.build(doc, library)
            oriented, orientation = cad.orient_for_print(built.solid)
            step = folder / f"{name}.step"
            cad.export_step(oriented, step)
            stl = cad.export_stl(oriented)
        except cad.FeatureError as error:
            out.warnings.append(
                f"Peça '{name}' fora da entrega: feature '{error.feature_id}': {error.reason}"
            )
            continue
        except (cad.CadError, SolidError, ValueError, OSError) as error:
            out.warnings.append(f"Peça '{name}' fora da entrega: {error}")
            continue
        files = [step]
        accepted = stl.watertight and stl.within_tolerance
        if accepted:
            (folder / f"{name}.stl").write_bytes(stl.data)
            files.append(folder / f"{name}.stl")
            try:
                cad.export_3mf(oriented, folder / f"{name}.3mf")
                files.append(folder / f"{name}.3mf")
            except (cad.CadError, OSError) as error:
                out.warnings.append(f"Peça '{name}': o 3MF não foi gerado ({error})")
        else:
            reason = (
                "a malha não saiu estanque"
                if not stl.watertight
                else f"o volume da malha difere do sólido em {stl.volume_error_rel:.2e}, "
                f"acima do limite de {stl.volume_tolerance_rel:.2e}"
            )
            out.warnings.append(
                f"Peça '{name}': STL e 3MF não entregues ({reason}); só o STEP foi gravado"
            )
        box = oriented.bounding_box()
        out.pieces.append(
            PieceExport(
                name=name,
                material=doc.material,
                volume=built.volume,
                mass=built.mass,
                files=files,
                watertight=stl.watertight,
                triangles=stl.check.triangles,
                volume_error_rel=stl.volume_error_rel,
                volume_tolerance_rel=stl.volume_tolerance_rel,
                within_tolerance=stl.within_tolerance,
                face_area_mm2=orientation.face_area_mm2,
                orientation_note=orientation.note,
                size_mm=(float(box.size.X), float(box.size.Y), float(box.size.Z)),
            )
        )
        out.files += files
    if out.pieces:
        readme = folder / README_FILE
        readme.write_text(_readme(out), encoding="utf-8")
        out.files.append(readme)
    return out


def _readme(result: PartsExport) -> str:
    lines = [
        "# Peças para impressão",
        "",
        "Cada peça sai em STEP (geometria exata), STL e 3MF (malha), em milímetros, já "
        "girada para a mesa de impressão e apoiada em Z = 0.",
        "",
        "| Peça | Material | Volume (cm³) | Massa (g) | Tamanho na mesa (mm) | Arquivos |",
        "|---|---|---|---|---|---|",
    ]
    for piece in result.pieces:
        size = " x ".join(f"{v:.1f}" for v in piece.size_mm)
        files = ", ".join(f"`{p.name}`" for p in piece.files)
        lines.append(
            f"| `{piece.name}` | `{piece.material}` | {piece.volume * 1e6:.2f} | "
            f"{piece.mass * 1e3:.1f} | {size} | {files} |"
        )
    lines += [
        "",
        "## Conferência do STL",
        "",
        "Medido em cada arquivo: a malha é estanque (toda aresta com exatamente dois "
        "triângulos, de sentidos opostos) e o volume da malha bate com o do sólido dentro "
        "do limite derivado da deflexão da malha.",
        "",
        "| Peça | Triângulos | Estanque | Erro de volume | Limite | Aceito |",
        "|---|---|---|---|---|---|",
    ]
    for piece in result.pieces:
        lines.append(
            f"| `{piece.name}` | {piece.triangles} | {'sim' if piece.watertight else 'NÃO'} | "
            f"{piece.volume_error_rel:.2e} | {piece.volume_tolerance_rel:.2e} | "
            f"{'sim' if piece.accepted else 'NÃO'} |"
        )
    lines += ["", "## Orientação", ""]
    for piece in result.pieces:
        area = (
            f"face de {piece.face_area_mm2:.0f} mm² na mesa"
            if piece.face_area_mm2 is not None
            else "nenhuma face plana apoiada"
        )
        lines.append(f"- `{piece.name}`: {area}. {piece.orientation_note}")
    lines += [
        "",
        "## O que não foi conferido",
        "",
        "- O 3MF sai do mesmo sólido orientado, mas a malha dele não passa pela "
        "conferência acima (só a do STL).",
        "- A massa é volume vezes a densidade do material da biblioteca, com peça maciça. "
        "Preenchimento, paredes e suportes do fatiador mudam a massa impressa.",
        "- Nada foi fatiado nem impresso pela bancada.",
    ]
    lines += [f"- Atenção: {warning}." for warning in result.warnings]
    return "\n".join(lines) + "\n"
