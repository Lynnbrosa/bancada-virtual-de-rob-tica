"""Modelo 3D de uma peca da biblioteca: baixar, medir e converter (Fase 6B, item 2).

O arquivo da peca guarda so o link do modelo do fabricante quando a licenca nao
permite redistribuir (decisao 6B-D2). Este modulo:

- baixa o arquivo para uma pasta local fora do repo, so por comando explicito, e
  confere a soma sha256 registrada na peca;
- le o STEP, leva-o para o referencial da peca e mede o que da para comparar com o
  corpo de reserva (`envelope`), cujas cotas vem do datasheet;
- gera o GLB que a interface mostra.

Criterio (decisao 6B-D5): diametro e comprimento de cada cilindro do corpo de
reserva dentro de `TOLERANCE` do que se mede no modelo. O volume so e informado.
"""

from __future__ import annotations

import hashlib
import io
import os
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from bancada.core.units import to_si
from bancada.parts.geometry import EnvelopeBox, EnvelopeCylinder
from bancada.parts.schema import PartBase

# Tolerancia relativa publicada do criterio do item 2 (decisao 6B-D5).
TOLERANCE = 0.01
# Quanto o raio de uma face do modelo pode diferir do raio do corpo de reserva
# para ser considerada a mesma superficie. Maior que TOLERANCE de proposito: a
# busca tem que achar a face mesmo quando ela reprova no criterio.
_SEARCH_RADIUS = 0.05
# Desalinhamento maximo entre o eixo da face e o eixo do cilindro de reserva.
_AXIS_ANGLE_COS = 0.9995  # cerca de 1,8 grau
_AXIS_OFFSET = 0.25e-3  # m
_MAX_DOWNLOAD = 64 * 1024 * 1024  # bytes; modelos de peca tem alguns MB


class PartModelError(ValueError):
    pass


def models_dir() -> Path:
    """Pasta local dos modelos baixados. Fora do repo; trocavel por env."""
    return Path(os.environ.get("BANCADA_MODELS_DIR", Path.home() / ".bancada" / "models"))


def local_path(part: PartBase) -> Path:
    model = _model_of(part)
    name = model.source_member or model.source_url.rsplit("/", 1)[-1]
    return models_dir() / part.id / Path(name).name


def _model_of(part: PartBase):
    if part.model_3d is None:
        raise PartModelError(f"a peça '{part.id}' não tem modelo 3D registrado (model_3d)")
    return part.model_3d


def fetch(part: PartBase, *, opener=urllib.request.urlopen) -> Path:
    """Baixa o modelo do fabricante para `models_dir()` e confere a soma.

    E leitura, mas so acontece por comando (`bancada parts model <peca> --fetch`).
    Nada e baixado ao abrir a interface nem ao validar a biblioteca. So aceita
    https. Devolve o caminho do arquivo pronto para `measure`.
    """
    model = _model_of(part)
    if not model.source_url.lower().startswith("https://"):
        raise PartModelError("só baixo modelo por https")
    with opener(model.source_url) as reply:
        data = reply.read(_MAX_DOWNLOAD + 1)
    if len(data) > _MAX_DOWNLOAD:
        raise PartModelError("arquivo maior que o limite de 64 MB; não baixei")
    digest = hashlib.sha256(data).hexdigest()
    if model.sha256 and digest != model.sha256:
        raise PartModelError(
            f"a soma do arquivo baixado ({digest[:12]}...) não é a registrada na peça "
            f"({model.sha256[:12]}...); o fabricante trocou o arquivo ou o download falhou"
        )
    if model.source_member:
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                data = archive.read(model.source_member)
        except (zipfile.BadZipFile, KeyError) as exc:
            raise PartModelError(
                f"não achei '{model.source_member}' dentro do arquivo baixado"
            ) from exc
    target = local_path(part)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return target


# --------------------------------------------------------------------------
# Medicao
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Comparison:
    what: str  # "corpo: diametro"
    datasheet: float  # m, do corpo de reserva
    measured: float | None  # m, do modelo; None quando a superficie nao foi achada
    note: str = ""

    @property
    def relative(self) -> float | None:
        if self.measured is None:
            return None
        return self.measured / self.datasheet - 1.0

    @property
    def ok(self) -> bool:
        return self.relative is not None and abs(self.relative) <= TOLERANCE


@dataclass(frozen=True)
class ModelReport:
    solids: int
    volume: float  # m^3; so informado (o fabricante nao publica volume)
    size: tuple[float, float, float]  # m; caixa envolvente no referencial da peca
    comparisons: list[Comparison] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.comparisons) and all(c.ok for c in self.comparisons)


def _kernel():
    try:
        import build123d
    except ImportError as exc:  # extra ausente, ou DLL que nao carrega no Windows
        raise PartModelError(
            "o kernel de CAD não carregou. Instale com `uv sync --extra cad`; no Windows, se o "
            "erro falar de nome de arquivo longo, aponte UV_PROJECT_ENVIRONMENT para um "
            f"caminho curto. Detalhe: {exc}"
        ) from exc
    return build123d


def _to_part_frame(part: PartBase):
    """(R, t, escala): ponto_peca = R^T . (ponto_arquivo . escala - t), em metros.

    `model_3d.placement` e o referencial da peca escrito nas coordenadas do arquivo.
    """
    model = _model_of(part)
    scale = to_si(1.0, model.file_unit)[0]
    if model.placement is None:  # o arquivo ja esta no referencial da peca
        return np.eye(3), np.zeros(3), scale
    x, y, z = model.placement.rotation()
    return np.column_stack([x, y, z]), np.array(model.placement.xyz_si), scale


def load_in_part_frame(step: Path, part: PartBase):
    """Le o STEP e devolve o solido no referencial da peca, em metros."""
    bd = _kernel()
    rot, origin, scale = _to_part_frame(part)
    try:
        shape = bd.import_step(str(step))
    except Exception as exc:  # o kernel levanta tipos proprios do OpenCascade
        raise PartModelError(f"não consegui ler o STEP '{step.name}': {exc}") from exc
    shape = shape.scale(scale)
    inverse = np.eye(4)
    inverse[:3, :3] = rot.T
    inverse[:3, 3] = -rot.T @ origin
    return shape.transform_geometry(bd.Matrix(inverse.tolist()))


def _coaxial(pos, direction, origin, axis) -> bool:
    """Duas retas (ponto e direcao) sao o mesmo eixo, dentro das folgas do modulo."""
    if abs(float(direction @ axis)) < _AXIS_ANGLE_COS:
        return False
    offset = pos - origin
    return float(np.linalg.norm(offset - (offset @ axis) * axis)) <= _AXIS_OFFSET


def measure(step: Path, part: PartBase) -> ModelReport:
    """Mede o modelo e compara com cada forma do corpo de reserva.

    Diametro de um cilindro: procuram-se as faces cilindricas do modelo coaxiais
    com ele e de raio proximo; vale o da face de maior area.

    Comprimento: medido por eixo, nao por cilindro. Cilindros do corpo de reserva
    que compartilham o mesmo eixo (o ressalto e o eixo de saida do motor) sao
    somados, e do lado do modelo mede-se a extensao, ao longo desse eixo, de todas
    as faces cilindricas coaxiais que cabem no maior raio do grupo. Medir cilindro a
    cilindro nao funciona em modelo real: no STEP do motor 37D a superficie do eixo
    de saida continua por dentro do ressalto, e o corpo de 37 mm e feito de trechos
    de diametros diferentes (caixa de reducao, motor, encoder).

    Caixa: so quando o corpo de reserva e uma caixa unica; compara-se a caixa
    envolvente do modelo nos eixos dela.
    """
    bd = _kernel()
    shape = load_in_part_frame(step, part)
    box = shape.bounding_box()
    size = (box.max.X - box.min.X, box.max.Y - box.min.Y, box.max.Z - box.min.Z)
    comparisons: list[Comparison] = []

    cylinders = []
    for face in shape.faces():
        if face.geom_type != bd.GeomType.CYLINDER:
            continue
        axis = face.axis_of_rotation
        cylinders.append(
            (
                float(face.radius),
                np.array(tuple(axis.position)),
                np.array(tuple(axis.direction)),
                float(face.area),
                np.array([tuple(v) for v in face.vertices()]),
            )
        )

    # --- diametro de cada cilindro, e os cilindros agrupados por eixo ---
    groups: list[dict] = []
    for i, item in enumerate(part.envelope):
        label = item.name or f"forma {i + 1}"
        x, y, z = (np.array(v) for v in item.at.rotation())
        origin = np.array(item.at.xyz_si)
        if isinstance(item, EnvelopeCylinder):
            radius = item.diameter.si / 2.0
            same_radius = [
                (area, r)
                for r, pos, direction, area, _ in cylinders
                if _coaxial(pos, direction, origin, z) and abs(r / radius - 1.0) <= _SEARCH_RADIUS
            ]
            measured = 2.0 * max(same_radius)[1] if same_radius else None
            note = "" if same_radius else "nenhuma face cilíndrica coaxial desse raio no modelo"
            comparisons.append(Comparison(f"{label}: diâmetro", item.diameter.si, measured, note))
            for group in groups:
                if _coaxial(origin, z, group["origin"], group["axis"]):
                    break
            else:
                group = {"origin": origin, "axis": z, "labels": [], "ends": [], "radius": 0.0}
                groups.append(group)
            start = float((origin - group["origin"]) @ group["axis"])
            end = start + item.length.si * float(z @ group["axis"])
            group["labels"].append(label)
            group["ends"] += [start, end]
            group["radius"] = max(group["radius"], radius)
        elif isinstance(item, EnvelopeBox) and len(part.envelope) == 1:
            corners = np.array(
                [
                    (cx, cy, cz)
                    for cx in (box.min.X, box.max.X)
                    for cy in (box.min.Y, box.max.Y)
                    for cz in (box.min.Z, box.max.Z)
                ]
            )
            for axis_name, axis, expected in (
                ("X", x, item.size_x.si),
                ("Y", y, item.size_y.si),
                ("Z", z, item.size_z.si),
            ):
                along = (corners - origin) @ axis
                comparisons.append(
                    Comparison(
                        f"{label}: tamanho em {axis_name}",
                        expected,
                        float(along.max() - along.min()),
                    )
                )

    # --- comprimento por eixo ---
    for group in groups:
        what = f"{' + '.join(group['labels'])}: comprimento ao longo do eixo"
        expected = max(group["ends"]) - min(group["ends"])
        along = [
            (vertices - group["origin"]) @ group["axis"]
            for r, pos, direction, _, vertices in cylinders
            if len(vertices)
            and r <= group["radius"] * (1.0 + _SEARCH_RADIUS)
            and _coaxial(pos, direction, group["origin"], group["axis"])
        ]
        if not along:
            comparisons.append(
                Comparison(what, expected, None, "nenhuma face cilíndrica coaxial no modelo")
            )
            continue
        along = np.concatenate(along)
        comparisons.append(Comparison(what, expected, float(along.max() - along.min())))

    return ModelReport(
        solids=len(shape.solids()),
        volume=float(shape.volume),
        size=size,
        comparisons=comparisons,
    )


def write_glb(step: Path, part: PartBase, out: Path) -> Path:
    """GLB do modelo no referencial da peca, em metros (a unidade do glTF)."""
    bd = _kernel()
    shape = load_in_part_frame(step, part)
    out.parent.mkdir(parents=True, exist_ok=True)
    bd.export_gltf(shape, str(out), binary=True, unit=bd.Unit.M)
    return out


def format_report(part: PartBase, report: ModelReport) -> str:
    """Texto do comando, em portugues, com a tolerancia publicada."""

    def mm(value: float) -> str:
        return f"{value * 1e3:.2f}".replace(".", ",")

    lines = [
        f"{part.id}: {report.solids} sólido(s); caixa envolvente "
        f"{mm(report.size[0])} x {mm(report.size[1])} x {mm(report.size[2])} mm; "
        f"volume {report.volume * 1e9:.0f} mm³ (só informado: o fabricante não publica)",
        f"tolerância do critério: {TOLERANCE:.0%}",
    ]
    for c in report.comparisons:
        if c.measured is None:
            lines.append(f"  NÃO MEDIDO  {c.what}: datasheet {mm(c.datasheet)} mm ({c.note})")
            continue
        status = "ok        " if c.ok else "FORA      "
        lines.append(
            f"  {status}  {c.what}: datasheet {mm(c.datasheet)} mm, modelo "
            f"{mm(c.measured)} mm ({c.relative:+.2%})".replace(".", ",")
        )
    if not report.comparisons:
        lines.append("  a peça não tem corpo de reserva (envelope) para comparar")
    return "\n".join(lines)
