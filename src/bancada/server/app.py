"""Servidor local da interface web (FastAPI).

Tudo o que e fisica acontece aqui: o navegador edita a descricao do robo,
manda para ca e desenha o que volta. O servidor so escuta em 127.0.0.1, nao
grava arquivo nenhum e nao fala com sistema externo.

Os pedidos com robo e cenario aceitam `project` (nome do projeto aberto): os caminhos
relativos do documento (malha, peca, varredura 3D) passam a valer a partir da pasta
dele. Sem `project` valem a partir da area de trabalho, como antes.

Rotas (todas sob /api):
    GET  /health, /parts, /projects, /projects/{nome}[?scenario=arquivo.yaml]
    GET  /projects/{nome}/files   nomes dos arquivos do projeto (robo, cenario, missao)
    GET  /compiling         pecas da oficina em construcao agora, com etapa e tempo
    POST /import            texto YAML ou JSON -> documento
    POST /export            documento -> texto YAML
    POST /template/wheeled  cotas -> descricao do robo
    POST /check             robo + cenario -> erros, cena 3D, lista de materiais
    POST /scene             idem -> so a cena 3D, sem a colisao fina das pecas concavas:
                            barato, para miniaturas; as recusas sao as do /check
    POST /robot/meshes      robo -> malha de desenho e pontos de fixacao de cada corpo
                            feito na oficina
    POST /cad/build         peca da oficina (documento ou script do projeto) -> massa,
                            inercia, caixa, parametros, pontos de fixacao e malha
    POST /cad/export        idem -> arquivo STEP, STL ou 3MF (os dois ultimos
                            orientados para impressao)
    GET  /cad/templates     modelos prontos de peca
    POST /cad/templates/{id}  argumentos -> documentos de peca do modelo
    GET  /parts/models, /parts/{id}/model.glb   modelo 3D local da peca, se houver
    POST /wiring            robo -> achados das ligacoes eletricas (sem compilar)
    POST /wiring/expand     robo -> fios de terminal trocados por fios de pino
    POST /fit               dois pontos de fixacao -> pose do encaixe ou o motivo
    POST /verdict           robo + cenario + missao -> vereditos com Monte Carlo
    POST /report            idem -> relatorio HTML
    WS   /simulate          robo + cenario -> quadros da simulacao, ao vivo
    WS   /twin              gemeo ao vivo (bancada.server.live)
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import threading
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote, urlparse

import numpy as np
import yaml
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from bancada import __version__
from bancada.core.quantity import Quantity
from bancada.design import DesignError, WheeledSpec, wheeled_robot
from bancada.parts import load_library
from bancada.parts.geometry import MountPoint
from bancada.parts.schema import PartBase
from bancada.parts.spec import field_specs
from bancada.robot import fit as fit_mod
from bancada.robot.bom import bill_of_materials
from bancada.robot.compile import CompileError, compile_robot, rotation_from_rpy
from bancada.robot.schema import Mesh, Pose, Robot, Solid
from bancada.robot.solid import KERNEL_LOCK, compiling
from bancada.robot.wiring import (
    WiringError,
    check_motor_supply,
    check_wiring,
    expand_terminal_wires,
)
from bancada.scenario.schema import Scan, Scenario
from bancada.server import scene as scene_mod
from bancada.sim.run import StepState, run
from bancada.verdict.schema import Mission

FRAME_RATE = 60.0  # quadros por segundo de simulacao transmitidos
MAX_DURATION = 120.0  # s; limite de uma simulacao pedida pela interface
RAMP_UP_TIME = 1.0  # s; o comando sobe em rampa para nao dar tranco na partida
# O cenario pode ter outro nome (cano.yaml, mesa.yaml): ver _scenario_file. Quando a
# pasta tem um com este nome, e ele que abre.
PROJECT_FILES = {"robot": "robo.yaml", "scenario": "rampa.yaml", "mission": "missao.yaml"}
# Malha de desenho das pecas da oficina: deflexao em mm. E so para a tela; a malha
# da fisica e a de bancada.robot.solid (0,01 mm). Com 0,05 mm um furo de 3,4 mm sai
# com cerca de 20 lados.
DRAW_DEFLECTION_MM = 0.05
DRAW_MESH_DIGITS = 6  # casas em metros: 1 micrometro
DRAW_MESH_CACHE = 64  # pecas guardadas em memoria
# Solidos da oficina guardados em memoria, para exportar sem construir de novo.
CAD_SOLID_CACHE = 16
# Pasta do projeto para pecas por script. Sem ela vale a pasta do exemplo aberto.
ENV_PROJECT_DIR = "BANCADA_PROJECT_DIR"
CAD_EXPORT_TYPES = {
    "step": "model/step",
    "stl": "model/stl",
    "3mf": "model/3mf",
}


PROJECT_NAME = r"^[\w-]+$"


class _Stopped(Exception):
    """A interface fechou a ligacao: a simulacao para."""


class CheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    robot: dict
    scenario: dict
    # Projeto aberto: os caminhos relativos do documento valem a partir da pasta dele.
    project: str | None = Field(default=None, pattern=PROJECT_NAME)


class VerdictRequest(CheckRequest):
    mission: dict
    samples: int = Field(default=500, ge=10, le=20000)
    seed: int = 0
    # Confere o ponto nominal na simulacao completa (mais lento).
    simulate: bool = False


class TextRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(max_length=2_000_000)


class FitEnd(BaseModel):
    """Uma ponta do encaixe: ponto de uma peca da biblioteca (`part` e `name`) ou um
    ponto passado inteiro (`point`), para peca construida na oficina."""

    model_config = ConfigDict(extra="forbid")
    part: str | None = None
    name: str | None = None
    point: MountPoint | None = None

    @model_validator(mode="after")
    def _one_form(self) -> FitEnd:
        if (self.point is None) == (self.part is None or self.name is None):
            raise ValueError("informe `part` e `name`, ou `point`")
        return self


class FitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    moving: FitEnd
    fixed: FitEnd
    fixed_pose: Pose = Pose()
    position: int = 0
    angle: float = 0.0


class DocumentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document: dict


class MeshesRequest(DocumentRequest):
    project: str | None = Field(default=None, pattern=PROJECT_NAME)


class CadRequest(BaseModel):
    """Uma peca da oficina: o documento (arvore de features) ou o CAMINHO de um
    script dentro da pasta do projeto. O texto de um script nunca vem da pagina."""

    model_config = ConfigDict(extra="forbid")
    document: dict | None = None
    script: str | None = Field(default=None, max_length=400)
    # Nome do projeto de exemplo aberto; so vale sem BANCADA_PROJECT_DIR.
    project: str | None = Field(default=None, pattern=PROJECT_NAME)
    # So para script: material e parametros (o documento ja traz os seus).
    material: str | None = None
    params: dict[str, str | int | float] | None = None

    @model_validator(mode="after")
    def _one_source(self) -> CadRequest:
        if (self.document is None) == (self.script is None):
            raise ValueError("informe `document` ou `script`")
        return self


class CadExportRequest(CadRequest):
    format: Literal["step", "stl", "3mf"]


class TemplateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    args: dict[str, Any] = {}


def _errors(exc: ValidationError, what: str) -> list[dict]:
    return [
        {
            "where": ".".join([what, *[str(p) for p in e["loc"]]]),
            # O pydantic prefixa as mensagens dos validadores proprios.
            "message": e["msg"].removeprefix("Value error, "),
        }
        for e in exc.errors()
    ]


def _fail(errors: list[dict]) -> HTTPException:
    return HTTPException(status_code=422, detail=errors)


def _parse(model: type[BaseModel], data: dict, what: str) -> Any:
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise _fail(_errors(exc, what)) from exc


def _no_external_mesh(robot: Robot) -> None:
    """Malha so entra por caminho relativo dentro da pasta do projeto: a interface
    nao pode fazer o servidor abrir um arquivo qualquer do disco."""
    for body in robot.bodies:
        if isinstance(body.geometry, Mesh):
            path = Path(body.geometry.file)
            if path.is_absolute() or ".." in path.parts:
                raise _fail(
                    [
                        {
                            "where": f"robot.bodies.{body.name}.geometry.file",
                            "message": "caminho de malha tem que ser relativo à pasta do projeto",
                        }
                    ]
                )


def _no_external_scan(scenario: Scenario) -> None:
    """Mesma regra da malha do robo para o arquivo de uma varredura 3D."""
    if isinstance(scenario.world, Scan):
        path = Path(scenario.world.file)
        if path.is_absolute() or path.drive or path.root or ".." in path.parts:
            raise _fail(
                [
                    {
                        "where": "scenario.world.file",
                        "message": "caminho da varredura tem que ser relativo à pasta do projeto",
                    }
                ]
            )


def _read_yaml(path: Path) -> Any:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise _fail([{"where": path.name, "message": f"não é YAML válido: {exc}"}]) from exc


def _scenario_files(folder: Path) -> tuple[list[str], list[str]]:
    """Cenarios da pasta de um projeto e arquivos YAML que nao abrem. Cenario e o
    arquivo com a chave `world`, e nao "o que sobra": a pasta pode ter controle,
    outro robo, cotas."""
    found: list[str] = []
    broken: list[str] = []
    others = (PROJECT_FILES["robot"], PROJECT_FILES["mission"])
    for path in sorted((*folder.glob("*.yaml"), *folder.glob("*.yml"))):
        if path.name in others or not path.is_file():
            continue
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (yaml.YAMLError, UnicodeDecodeError):
            broken.append(path.name)
            continue
        if isinstance(data, dict) and "world" in data:
            found.append(path.name)
    return found, broken


def _scenario_file(folder: Path, wanted: str | None = None) -> str | None:
    """Nome do cenario do projeto. O pedido explicito vale; senao o nome padrao;
    senao o unico cenario da pasta. Mais de um sem nome padrao e recusado: escolher
    um deles mudaria os vereditos sem o usuario saber."""
    default = PROJECT_FILES["scenario"]
    found, broken = _scenario_files(folder)
    if wanted is not None:
        if wanted in found:
            return wanted
        message = f"o projeto não tem o cenário '{wanted}'"
        raise HTTPException(status_code=404, detail=[{"where": "scenario", "message": message}])
    if (folder / default).is_file():
        return default
    if len(found) > 1:
        message = (
            f"o projeto tem mais de um cenário ({', '.join(found)}) e nenhum se chama "
            f"{default}. Deixe só um na pasta, dê o nome {default} ao principal ou "
            "escolha um com ?scenario=nome.yaml"
        )
        raise HTTPException(status_code=409, detail=[{"where": "scenario", "message": message}])
    if found:
        return found[0]
    if broken:
        message = f"nenhum cenário legível; não é YAML válido: {', '.join(broken)}"
        raise _fail([{"where": "scenario", "message": message}])
    return None


def _part_summary(part: PartBase) -> dict:
    specs = []
    for spec in field_specs(type(part)):
        value = getattr(part, spec.name, None)
        if isinstance(value, Quantity):
            specs.append(
                {
                    "name": spec.name,
                    "value": value.value,
                    "unit": value.unit,
                    "confidence": value.confidence.value,
                }
            )
    offer = min(part.offers, key=lambda o: o.price) if part.offers else None
    return {
        "id": part.id,
        "category": part.category,
        "manufacturer": part.manufacturer,
        "model": part.model,
        "review_status": part.review_status.value,
        "mass": part.mass.si if part.mass else None,
        "price": {"value": offer.price, "currency": offer.currency} if offer else None,
        "specs": specs,
        "geometry": _part_geometry(part),
    }


def _placement(at) -> dict:
    """Referencial em SI: origem em metros e as colunas X, Y, Z da rotacao."""
    x, y, z = at.rotation()
    return {"pos": list(at.xyz_si), "x": list(x), "y": list(y), "z": list(z)}


def _si(quantity) -> float | None:
    return quantity.si if quantity is not None else None


def _mount_info(m: MountPoint) -> dict:
    """Ponto de fixacao em SI, no referencial de quem o declara."""
    return {
        "name": m.name,
        "type": m.type.value,
        "at": _placement(m.at),
        "diameter": _si(m.diameter),
        "flat": _si(m.flat),
        # Comprimento do chanfro a partir da ponta; null = chanfro no comprimento todo.
        "flat_length": _si(m.flat_length),
        "length": _si(m.length),
        "count": m.count,
        "circle_diameter": _si(m.circle_diameter),
        "hole": m.hole,
        "thread": m.thread,
        "hole_diameter": _si(m.hole_diameter),
    }


def _body_point(m: MountPoint) -> dict:
    """O ponto nas duas formas que a interface usa: `info` (SI, para desenhar) e
    `point` (o documento do ponto, que volta inteiro no pedido de encaixe)."""
    return {"info": _mount_info(m), "point": m.model_dump(mode="json", exclude_none=True)}


def _draw_mesh(vertices: Any, faces: Any) -> dict:
    """Malha do kernel (mm) no formato da tela: listas planas, vertices em metros."""
    return {
        "vertices": [
            round(float(v) * 1e-3, DRAW_MESH_DIGITS) for v in np.asarray(vertices).ravel()
        ],
        "faces": [int(i) for i in np.asarray(faces).ravel()],
    }


def _part_geometry(part: PartBase) -> dict | None:
    """Corpo de reserva, pontos de fixacao e pinos da peca (Fase 6B), em SI. None
    quando a peca nao tem nenhum dos tres: a interface desenha so um marcador."""
    if not (part.envelope or part.mounts or part.pins):
        return None
    envelope = []
    for shape in part.envelope:
        item = {"shape": shape.shape, "name": shape.name, "at": _placement(shape.at)}
        if shape.shape == "box":
            item["size"] = [shape.size_x.si, shape.size_y.si, shape.size_z.si]
        else:
            item.update(diameter=shape.diameter.si, length=shape.length.si, flat=_si(shape.flat))
            item["flat_length"] = _si(shape.flat_length)
        envelope.append(item)
    mounts = [_mount_info(m) for m in part.mounts]
    pins = [
        {
            "name": p.name,
            "terminal": p.terminal,
            "role": p.role.value,
            "direction": p.direction.value,
            "voltage_min": _si(p.voltage_min),
            "voltage_max": _si(p.voltage_max),
            "required": p.required,
        }
        for p in part.pins
    ]
    model = part.model_3d
    return {
        "frame": part.frame,
        "envelope": envelope,
        "mounts": mounts,
        "pins": pins,
        "model": None
        if model is None
        else {
            "source_url": model.source_url,
            "license": model.license,
            "redistributable": model.redistributable,
        },
    }


def _bom(robot: Robot, library: dict[str, PartBase]) -> dict:
    bom = bill_of_materials(robot, library)
    return {
        "lines": [
            {
                "part": line.part_id,
                "model": line.model,
                "quantity": line.quantity,
                "mass": line.unit_mass,
                "price": line.offer.price if line.offer else None,
                "currency": line.offer.currency if line.offer else None,
            }
            for line in bom.lines
        ],
        "total_mass": bom.total_mass,
        "cost": bom.cost_by_currency,
        "unpriced": bom.unpriced,
    }


def _finite(value: float) -> float | None:
    return round(float(value), 5) if math.isfinite(value) else None


def create_app(
    parts_dir: Path = Path("parts"),
    workspace: Path = Path("examples"),
    web_dir: Path | None = None,
    folders: Mapping[str, Path] | None = None,
) -> FastAPI:
    """`folders`: projetos abertos fora da area de trabalho, por nome. Quem abre a pasta
    e o programa (desktop/); a pagina so conhece o nome."""
    app = FastAPI(
        title="bancada", version=__version__, docs_url="/api/docs", openapi_url="/api/openapi.json"
    )
    workspace = Path(workspace)
    opened: Mapping[str, Path] = folders if folders is not None else {}

    def library() -> dict[str, PartBase]:
        # Relida a cada pedido: a biblioteca e pequena e muda enquanto se trabalha.
        report = load_library(Path(parts_dir))
        if not report.ok:
            raise HTTPException(
                status_code=500,
                detail=[
                    {"where": str(path), "message": "peça com erro; rode `bancada parts validate`"}
                    for path, _ in report.errors
                ],
            )
        return report.parts

    def project_dir(name: str | None) -> Path:
        """Pasta de onde saem os caminhos relativos do robo e do cenario."""
        if name is None:
            return workspace
        folder = opened.get(name, workspace / name)
        if not folder.is_dir():
            raise _fail([{"where": "project", "message": f"projeto '{name}' não encontrado"}])
        return folder

    def compiled_of(req: CheckRequest, lib: dict[str, PartBase], *, draft: bool = False):
        robot = _parse(Robot, req.robot, "robot")
        scenario = _parse(Scenario, req.scenario, "scenario")
        _no_external_mesh(robot)
        _no_external_scan(scenario)
        base = project_dir(req.project)
        try:
            return compile_robot(
                robot, lib, scenario, base_dir=base, scenario_dir=base, draft=draft
            )
        except CompileError as exc:
            raise _fail([{"where": "robot", "message": str(exc)}]) from exc
        except (ValueError, OSError) as exc:  # malha ilegivel, MuJoCo recusou o modelo
            raise _fail([{"where": "robot", "message": str(exc)}]) from exc

    @app.get("/api/health")
    def health() -> dict:
        return {"name": "bancada", "version": __version__}

    @app.get("/api/parts")
    def parts() -> list[dict]:
        return [_part_summary(p) for p in library().values()]

    # Modelo 3D real da peca, quando o arquivo do fabricante ja esta nesta maquina
    # (`bancada parts model <id> --fetch`). O servidor nunca baixa nada: sem arquivo
    # local a resposta e 404 e a interface desenha o corpo de reserva.
    def _local_model(part: PartBase) -> Path | None:
        from bancada.cad import part_model

        try:
            source = part_model.local_path(part)
        except part_model.PartModelError:  # peca sem model_3d
            return None
        return source if source.is_file() else None

    @app.get("/api/parts/models")
    def part_models() -> list[str]:
        """Ids das pecas que tem modelo local, para a interface so pedir esses."""
        return [p.id for p in library().values() if _local_model(p) is not None]

    @app.get("/api/parts/{part_id}/model.glb")
    def part_model_glb(part_id: str) -> FileResponse:
        from bancada.cad import part_model

        part = library().get(part_id)
        source = _local_model(part) if part is not None else None
        if part is None or source is None:
            raise HTTPException(status_code=404, detail="sem modelo 3D local para esta peça")
        glb = source if source.suffix.lower() == ".glb" else source.with_suffix(".glb")
        if glb != source and (not glb.is_file() or glb.stat().st_mtime < source.stat().st_mtime):
            # Convertido uma vez e guardado ao lado do STEP. Nome temporario e troca
            # atomica: dois pedidos ao mesmo tempo nao deixam um arquivo pela metade.
            partial = glb.with_name(f"{glb.stem}.{threading.get_ident()}.partial.glb")
            try:
                part_model.write_glb(source, part, partial)
                partial.replace(glb)
            except Exception as exc:  # kernel de CAD ausente ou STEP ilegivel
                partial.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=404, detail=f"o modelo local não pôde ser convertido: {exc}"
                ) from exc
        return FileResponse(glb, media_type="model/gltf-binary")

    @app.get("/api/projects/{name}/visual")
    def body_visual(name: str, file: str) -> FileResponse:
        """Desenho detalhado de um corpo (GLB), so de dentro da pasta do projeto."""
        base = project_dir(name).resolve()
        path = (base / file).resolve()
        inside = path.is_relative_to(base) and path.suffix.lower() == ".glb"
        if not inside or not path.is_file():
            raise HTTPException(status_code=404, detail="desenho não encontrado neste projeto")
        return FileResponse(path, media_type="model/gltf-binary")

    # Malha de desenho dos corpos `shape: solido`. A cena de /api/check tambem traz
    # malhas, mas sao as da fisica: recentradas pelo MuJoCo, misturadas com as cascas
    # de colisao e so existem quando o robo inteiro compila. Aqui a peca e construida
    # pelo kernel de CAD e devolvida no proprio referencial, que e o do corpo.
    draw_meshes: dict[str, dict] = {}
    draw_lock = threading.Lock()
    # O kernel de CAD nao e seguro entre threads: um pedido de cada vez. E a mesma trava
    # da compilacao do robo (robot/solid.py), que a solta durante a parte demorada.
    cad_lock = KERNEL_LOCK
    cad_solids: dict[tuple[str, str], Any] = {}

    @app.post("/api/robot/meshes")
    def robot_meshes(req: MeshesRequest) -> dict:
        """`bodies`: corpo -> peca. `meshes`: peca -> vertices (x, y, z em metros, no
        referencial da peca) e faces (tres indices por triangulo, normal para fora).
        `errors`: peca -> motivo, para a peca que nao pode ser construida."""
        from bancada import cad
        from bancada.robot.solid import SolidError, piece_doc

        robot = _parse(Robot, req.document, "robot")
        base = project_dir(req.project)
        bodies: dict[str, str] = {}
        meshes: dict[str, dict] = {}
        mounts: dict[str, list[dict]] = {}
        errors: dict[str, str] = {}
        for body in robot.bodies:
            if not isinstance(body.geometry, Solid):
                continue
            name = body.geometry.piece
            bodies[body.name] = name
            if name in meshes or name in errors:
                continue
            try:
                doc = piece_doc(robot, name, base)
                # Os pontos de fixacao sao dados do documento: valem mesmo quando a
                # peca nao pode ser construida.
                mounts[name] = [_body_point(m) for m in doc.mounts]
                # A chave cobre parametros e features; material e nome ficam de fora,
                # e nenhum dos dois muda a forma.
                key = cad.cache_key(doc)
                with draw_lock:
                    mesh = draw_meshes.get(key)
                if mesh is None:
                    with cad_lock:
                        mesh = _draw_mesh(
                            *cad.tessellate(cad.build_solid(doc).solid, DRAW_DEFLECTION_MM)
                        )
                    with draw_lock:
                        while len(draw_meshes) >= DRAW_MESH_CACHE:
                            draw_meshes.pop(next(iter(draw_meshes)))
                        draw_meshes[key] = mesh
                meshes[name] = mesh
            except cad.FeatureError as exc:
                errors[name] = f"feature '{exc.feature_id}': {exc.reason}"
            except (SolidError, cad.CadError, cad.ExprError) as exc:
                errors[name] = str(exc)
        return {"bodies": bodies, "meshes": meshes, "mounts": mounts, "errors": errors}

    # --- Oficina de CAD ---------------------------------------------------------
    #
    # Nenhuma destas rotas derruba o servidor: falha de feature, de expressao, de
    # material, de script ou do proprio kernel volta como {ok: false, feature,
    # message}, com status 200 em /cad/build e /cad/templates e 422 em /cad/export
    # (que, quando da certo, devolve o arquivo).

    def _cad_failure(exc: Exception, raw: dict | None = None) -> dict:
        from bancada import cad

        feature = None
        kind = "erro"
        if isinstance(exc, cad.FeatureError):
            feature, message, kind = exc.feature_id, exc.reason, "feature"
        elif isinstance(exc, ValidationError):
            first = _errors(exc, "peca")[0]
            message = f"{first['where']}: {first['message']}"
            loc = exc.errors()[0]["loc"]
            features = (raw or {}).get("features")
            if (
                len(loc) >= 2
                and loc[0] == "features"
                and isinstance(loc[1], int)
                and isinstance(features, list)
                and loc[1] < len(features)
                and isinstance(features[loc[1]], dict)
            ):
                found = features[loc[1]].get("id")
                feature = found if isinstance(found, str) else None
            if feature is None:
                # Erro da arvore inteira (referencia a feature que nao existe, furo
                # sem diametro): a mensagem do validador cita a feature.
                cited = re.search(r"(?:feature|furo) '([a-z][a-z0-9_]*)'", message)
                feature = cited.group(1) if cited else None
            kind = "documento"
        elif isinstance(exc, cad.ScriptError):
            message, kind = str(exc), f"script:{exc.kind}"
        elif isinstance(exc, cad.MaterialError):
            message, kind = str(exc), "material"
        elif isinstance(exc, cad.CadError | cad.ExprError):
            message = str(exc)
        else:  # o kernel levantou algo que a oficina nao previu
            message = f"o kernel de CAD falhou: {type(exc).__name__}: {exc}"
            kind = "kernel"
        return {"ok": False, "feature": feature, "message": message, "kind": kind}

    def _sketches(doc: Any) -> dict[str, dict]:
        """Os esbocos com as expressoes ja resolvidas (metros, no referencial 2D do
        esboco), para a pagina desenhar sem refazer a conta das expressoes. Esboco
        com expressao que nao resolve fica de fora; o erro aparece na construcao."""
        from bancada import cad

        try:
            values = cad.resolve_params(doc.params)
        except cad.ExprError:
            return {}

        def si(text: str) -> float:
            return float(cad.evaluate(text, values).si)

        def pt(point: tuple[str, str]) -> list[float]:
            return [si(point[0]), si(point[1])]

        out: dict[str, dict] = {}
        for f in doc.features:
            if f.op != "esboco":
                continue
            try:
                entities = []
                for e in f.entities:
                    if e.retangulo is not None:
                        r = e.retangulo
                        item = {"type": "retangulo", "w": si(r.w), "h": si(r.h)}
                        item.update(center=pt(r.center), mode=r.mode)
                    elif e.circulo is not None:
                        c = e.circulo
                        item = {"type": "circulo", "d": si(c.d), "center": pt(c.center)}
                        item["mode"] = c.mode
                    elif e.linha is not None:
                        item = {"type": "linha", "start": pt(e.linha.start), "end": pt(e.linha.end)}
                    else:
                        a = e.arco
                        item = {"type": "arco", "start": pt(a.start), "end": pt(a.end)}
                        item["through"] = pt(a.through)
                    entities.append(item)
                out[f.id] = {"offset": si(f.offset), "entities": entities}
            except cad.ExprError:
                continue
        return out

    def _project_dir(req: CadRequest) -> Path:
        from bancada import cad

        env = os.environ.get(ENV_PROJECT_DIR, "").strip()
        if env:
            return Path(env)
        if req.project is None:
            raise cad.ScriptError(
                "caminho",
                "peça por script precisa de uma pasta de projeto: abra um projeto ou "
                f"defina {ENV_PROJECT_DIR}",
            )
        return workspace / req.project

    def _cad_result(req: CadRequest) -> Any:
        """BuildResult da peca pedida. Levanta os erros da oficina."""
        from bancada import cad
        from bancada.cad.script import script_params

        lib = library()
        if req.document is not None:
            doc = cad.PecaDoc.model_validate(req.document)
            cad.find_material(lib, doc.material)
            key = (cad.cache_key(doc), doc.model_dump_json(include={"name", "material", "mounts"}))
            with cad_lock:
                cached = cad_solids.get(key)
                if cached is None:
                    cached = cad.build(doc, lib)
                    while len(cad_solids) >= CAD_SOLID_CACHE:
                        cad_solids.pop(next(iter(cad_solids)))
                    cad_solids[key] = cached
                else:
                    # A densidade pode ter mudado na biblioteca: mede de novo, sem
                    # construir de novo.
                    cached = cad.result_from_solid(
                        cached.name,
                        cached.solid,
                        doc.material,
                        lib,
                        params=cached.params,
                        features=cached.features,
                        mounts=cached.mounts,
                        warnings=cached.warnings,
                    )
            return cached
        if not req.material:
            raise cad.MaterialError("peça por script precisa de um material")
        cad.find_material(lib, req.material)
        project = _project_dir(req)
        real = cad.resolve_script(project, req.script)
        _, resolved = script_params(req.params)
        # O subprocesso do script roda fora da trava do kernel: enquanto ele espera
        # (ate o tempo limite), as outras rotas continuam respondendo.
        solid = cad.run_script(project, req.script, req.params)
        with cad_lock:
            return cad.result_from_solid(real.stem, solid, req.material, lib, params=resolved)

    @app.post("/api/cad/build")
    def cad_build(req: CadRequest) -> dict:
        """Constroi a peca e mede o solido exato. Tudo em SI; a malha e so de desenho."""
        from bancada import cad

        sketches: dict[str, dict] = {}
        try:
            if req.document is not None:
                sketches = _sketches(cad.PecaDoc.model_validate(req.document))
            result = _cad_result(req)
            with cad_lock:
                mesh = _draw_mesh(*cad.tessellate(result.solid, DRAW_DEFLECTION_MM))
        except HTTPException:
            raise
        except Exception as exc:
            return {**_cad_failure(exc, req.document), "sketches": sketches}
        lo, hi = result.bounding_box
        return {
            "ok": True,
            "name": result.name,
            "volume": result.volume,
            "mass": result.mass,
            "center_of_mass": list(result.center_of_mass),
            "inertia": [list(row) for row in result.inertia],
            "bounding_box": {"min": list(lo), "max": list(hi)},
            "material": {
                "id": result.material_id,
                "density": result.density,
                "confidence": result.density_confidence,
                "source": result.density_source,
                "review_status": result.material_review_status,
            },
            "params": [asdict(p) for p in result.params],
            "features": [asdict(f) for f in result.features],
            "mounts": [_body_point(m) for m in result.mounts],
            "warnings": list(result.warnings),
            "sketches": sketches,
            "mesh": mesh,
            "kernel_version": result.kernel_version,
        }

    @app.post("/api/cad/export")
    def cad_export(req: CadExportRequest) -> Response:
        """Arquivo da peca, em mm. STL e 3MF saem orientados para impressao (maior
        face plana na mesa). Cabecalhos X-Bancada-*: nome do arquivo e, no STL, se a
        malha saiu fechada e dentro da tolerancia de volume."""
        from bancada import cad

        headers: dict[str, str] = {}
        try:
            result = _cad_result(req)
            with cad_lock:
                if req.format == "step":
                    data = cad.export_step(result.solid)
                elif req.format == "stl":
                    stl = cad.export_stl(result.solid, orient=True)
                    data = stl.data
                    headers["X-Bancada-Watertight"] = "1" if stl.watertight else "0"
                    headers["X-Bancada-Within-Tolerance"] = "1" if stl.within_tolerance else "0"
                else:
                    oriented, _ = cad.orient_for_print(result.solid)
                    data = cad.export_3mf(oriented)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=422, detail=_cad_failure(exc, req.document)) from exc
        filename = f"{result.name}.{req.format}"
        headers["X-Bancada-Filename"] = quote(filename)
        headers["Content-Disposition"] = f"attachment; filename*=UTF-8''{quote(filename)}"
        return Response(data, media_type=CAD_EXPORT_TYPES[req.format], headers=headers)

    @app.get("/api/cad/templates")
    def cad_templates() -> list[dict]:
        from bancada.cad import templates

        return templates.list_templates()

    @app.post("/api/cad/templates/{template_id}")
    def cad_template(template_id: str, req: TemplateRequest) -> dict:
        """Gera os documentos de um modelo pronto. `origins` diz de que peca e campo
        saiu cada cota; `notes` sao os avisos do modelo."""
        from bancada.cad import templates

        try:
            generated = templates.generate(template_id, library(), req.args)
            pieces = [
                {
                    "name": t.doc.name,
                    "document": t.doc.model_dump(mode="json", exclude_none=True),
                    "yaml": templates.dump_peca(t.doc),
                    "origins": dict(t.origins),
                    "notes": list(t.notes),
                }
                for t in generated
            ]
        except HTTPException:
            raise
        except Exception as exc:
            if isinstance(exc, templates.TemplateError):
                return {"ok": False, "feature": None, "message": str(exc), "kind": "modelo"}
            return _cad_failure(exc)
        return {"ok": True, "pieces": pieces}

    @app.get("/api/projects")
    def projects() -> list[str]:
        if not workspace.is_dir():
            return []
        return sorted(p.name for p in workspace.iterdir() if (p / PROJECT_FILES["robot"]).is_file())

    def existing_project(name: str) -> Path:
        folder = opened.get(name, workspace / name)
        if not re.fullmatch(PROJECT_NAME, name) or not folder.is_dir():
            raise HTTPException(status_code=404, detail="projeto não encontrado")
        return folder

    @app.get("/api/projects/{name}")
    def project(name: str, scenario: str | None = None) -> dict:
        # So estas tres chaves: a resposta volta inteira em /check e /verdict, que
        # recusam campo desconhecido. Os nomes dos arquivos estao em /files.
        folder = existing_project(name)
        out = {}
        for key, default in PROJECT_FILES.items():
            filename = _scenario_file(folder, scenario) if key == "scenario" else default
            path = folder / filename if filename is not None else None
            out[key] = _read_yaml(path) if path is not None and path.is_file() else None
        return out

    @app.get("/api/projects/{name}/files")
    def project_files(name: str) -> dict:
        """Nome de cada arquivo do projeto, para salvar com o nome que ele ja tem (o
        servidor nao grava nada). `scenarios` lista todos os cenarios da pasta;
        `scenario` e null quando nao ha nenhum ou quando a escolha e ambigua."""
        folder = existing_project(name)
        found, _ = _scenario_files(folder)
        try:
            chosen = _scenario_file(folder)
        except HTTPException:
            chosen = None
        named = {k: PROJECT_FILES[k] for k in ("robot", "mission")}
        return {
            **{k: f if (folder / f).is_file() else None for k, f in named.items()},
            "scenario": chosen,
            "scenarios": found,
        }

    @app.get("/api/compiling")
    def compiling_now() -> dict:
        """Pecas da oficina que o servidor esta construindo para a fisica agora. Nao ha
        percentual: a decomposicao convexa nao informa quanto falta."""
        return {"active": compiling()}

    @app.post("/api/import")
    def import_document(req: TextRequest) -> dict:
        try:
            document = yaml.safe_load(req.text)  # JSON e um subconjunto de YAML
        except yaml.YAMLError as exc:
            raise _fail([{"where": "arquivo", "message": f"não é YAML nem JSON: {exc}"}]) from exc
        if not isinstance(document, dict):
            raise _fail([{"where": "arquivo", "message": "o arquivo não contém um documento"}])
        return {"document": document}

    @app.post("/api/export", response_class=PlainTextResponse)
    def export_document(req: DocumentRequest) -> str:
        return yaml.safe_dump(req.document, sort_keys=False, allow_unicode=True, width=100)

    @app.post("/api/template/wheeled")
    def template_wheeled(spec: dict) -> dict:
        parsed = _parse(WheeledSpec, spec, "spec")
        try:
            return {"robot": wheeled_robot(parsed, library())}
        except DesignError as exc:
            raise _fail([{"where": "spec", "message": str(exc)}]) from exc

    @app.post("/api/wiring")
    def wiring(req: DocumentRequest) -> dict:
        """Checagem das ligacoes, sem compilar: a vista eletrica chama a cada fio."""
        lib = library()
        robot = _parse(Robot, req.document, "robot")
        try:
            report = check_wiring(robot, lib)
            warnings = check_motor_supply(robot, lib)
        except WiringError as exc:
            raise _fail([{"where": "robot", "message": str(exc)}]) from exc
        return {
            "findings": [asdict(f) for f in (*report.findings, *warnings)],
            "unchecked": list(report.unchecked),
            # O documento como a bancada o le: versao 2, todo fio com id.
            "wires": [w.model_dump() for w in robot.wires],
        }

    @app.post("/api/wiring/expand")
    def wiring_expand(req: DocumentRequest) -> dict:
        """Troca fios de terminal por fios de pino (documento antigo ou gabarito)."""
        lib = library()
        robot = _parse(Robot, req.document, "robot")
        try:
            expanded = expand_terminal_wires(robot, lib)
        except WiringError as exc:
            raise _fail([{"where": "robot", "message": str(exc)}]) from exc
        return {"wires": [w.model_dump() for w in expanded.wires]}

    @app.post("/api/fit")
    def fit(req: FitRequest) -> dict:
        """Encaixe de dois pontos de fixacao. Devolve a pose da peca que se move no
        referencial em que `fixed_pose` esta escrito, ou o motivo de nao encaixar."""
        lib = library()

        def point_of(ref: FitEnd) -> MountPoint:
            if ref.point is not None:
                return ref.point
            if ref.part not in lib:
                raise _fail([{"where": "fit", "message": f"peça '{ref.part}' não existe"}])
            for m in lib[ref.part].mounts:
                if m.name == ref.name:
                    return m
            raise _fail(
                [{"where": "fit", "message": f"a peça '{ref.part}' não tem o ponto '{ref.name}'"}]
            )

        moving, fixed = point_of(req.moving), point_of(req.fixed)
        check = fit_mod.compatible(moving, fixed)
        if not check.ok:
            return {"ok": False, "reason": check.reason, "positions": 0, "pose": None}
        fixed_part = fit_mod.Frame(
            rotation_from_rpy(req.fixed_pose.rpy), np.array(req.fixed_pose.xyz)
        )
        solved = fit_mod.solve(moving, fixed, fixed_part, position=req.position, angle=req.angle)
        return {
            "ok": True,
            "reason": "",
            "positions": check.positions,
            "pose": {
                "xyz": [float(v) for v in solved.pos],
                "rpy": list(fit_mod.rpy_from_rotation(solved.rot)),
            },
        }

    def overview(req: CheckRequest, *, draft: bool) -> dict:
        lib = library()
        compiled = compiled_of(req, lib, draft=draft)
        return {
            "scene": scene_mod.scene(compiled, lib),
            "bom": _bom(compiled.robot, lib),
            "motors": [m.mount for m in compiled.motors],
        }

    @app.post("/api/check")
    def check(req: CheckRequest) -> dict:
        return overview(req, draft=False)

    @app.post("/api/scene")
    def draft_scene(req: CheckRequest) -> dict:
        """A resposta do /check sem decompor a colisao, que na primeira vez pode levar
        minutos. As cascas de colisao nao vem na cena; o resto e igual."""
        return overview(req, draft=True)

    def assessment_of(req: VerdictRequest):
        from bancada.verdict import assess
        from bancada.verdict.crosscheck import simulate_nominal

        lib = library()
        compiled = compiled_of(req, lib)  # mesmos erros de montagem do /check
        mission = _parse(Mission, req.mission, "mission")
        robot, scenario = compiled.robot, compiled.scenario
        # Num projeto, robo e cenario ficam na mesma pasta: sem `scenario_dir` o
        # compilador usa a do robo.
        base = project_dir(req.project)
        try:
            result = assess(
                robot,
                lib,
                scenario,
                mission,
                samples=req.samples,
                seed=req.seed,
                base_dir=base,
            )
            sim = (
                simulate_nominal(robot, lib, scenario, mission, base_dir=base)
                if req.simulate
                else None
            )
        except ValueError as exc:
            raise _fail([{"where": "robot", "message": str(exc)}]) from exc
        return result, robot, lib, scenario, mission, sim

    @app.post("/api/verdict")
    def verdict(req: VerdictRequest) -> dict:
        result, *_ = assessment_of(req)
        return {
            "samples": result.samples,
            "seed": result.seed,
            "discarded": result.discarded,
            "verdicts": [json.loads(v.model_dump_json()) for v in result.verdicts],
        }

    @app.post("/api/report", response_class=HTMLResponse)
    def report(req: VerdictRequest) -> HTMLResponse:
        from bancada.report import render

        result, robot, lib, scenario, mission, sim = assessment_of(req)
        html = render(result, robot, lib, scenario, mission, sim)
        name = re.sub(r"[^\w-]+", "-", robot.name).strip("-") or "robo"
        headers = {"Content-Disposition": f'attachment; filename="relatorio-{name}.html"'}
        return HTMLResponse(html, headers=headers)

    @app.websocket("/api/simulate")
    async def simulate(ws: WebSocket) -> None:
        # WebSocket nao passa pela politica de mesma origem do navegador: sem esta
        # checagem, qualquer pagina aberta poderia mandar o servidor simular.
        origin = ws.headers.get("origin")
        if origin and urlparse(origin).netloc != ws.headers.get("host"):
            await ws.close(code=1008)
            return
        await ws.accept()
        try:
            message = await ws.receive_json()
            duration = float(message.get("duration", 5.0))
            throttle = float(message.get("throttle", 1.0))
            if not 0 < duration <= MAX_DURATION or not -1 <= throttle <= 1:
                raise _fail(
                    [
                        {
                            "where": "simulate",
                            "message": f"duração até {MAX_DURATION:g} s e comando entre -1 e 1",
                        }
                    ]
                )
            request = CheckRequest(
                robot=message["robot"],
                scenario=message["scenario"],
                project=message.get("project"),
            )

            # Em outra thread: compilar uma peca concava pode demorar, e aqui dentro
            # travaria o laco de eventos, isto e, o servidor inteiro.
            def prepare():
                parts = library()
                return parts, compiled_of(request, parts)

            lib, compiled = await asyncio.to_thread(prepare)
        except HTTPException as exc:
            await ws.send_json({"type": "error", "errors": exc.detail})
            await ws.close()
            return
        except (KeyError, TypeError, ValueError, ValidationError) as exc:
            await ws.send_json(
                {"type": "error", "errors": [{"where": "simulate", "message": str(exc)}]}
            )
            await ws.close()
            return
        except WebSocketDisconnect:
            return

        motors = len(compiled.motors)
        dt = float(compiled.model.opt.timestep)
        every = max(1, round(1.0 / (FRAME_RATE * dt)))
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()

        def controller(t: float, omega: np.ndarray) -> np.ndarray:
            return np.full(motors, throttle * min(t / RAMP_UP_TIME, 1.0))

        def observer(state: StepState, data) -> None:
            if stop.is_set():
                raise _Stopped
            if state.step % every:
                return
            frame = {
                "type": "frame",
                "t": round(state.time, 5),
                "poses": scene_mod.poses(data),
                "bus_voltage": _finite(state.bus_voltage),
                "battery_current": _finite(state.battery_current),
                "motor_current": [_finite(v) for v in state.motor_current],
                "motor_speed": [_finite(v) for v in state.motor_speed],
                "winding_temperature": [_finite(v) for v in state.winding_temperature],
                "uphill_velocity": _finite(state.uphill_velocity),
            }
            loop.call_soon_threadsafe(queue.put_nowait, frame)

        def work() -> None:
            try:
                trace = run(compiled, controller, duration, observer=observer)
                end = {
                    "type": "end",
                    "flags": trace.flags,
                    "notes": trace.notes,
                    "summary": {
                        "distance": _finite(
                            float((trace.position[-1] - trace.position[0]) @ compiled.uphill)
                        ),
                        "final_speed": _finite(trace.uphill_velocity[-1]),
                        "min_bus_voltage": _finite(trace.bus_voltage.min()),
                        "peak_battery_current": _finite(trace.battery_current.max()),
                        "upright": bool(trace.up_alignment.min() > 0.5),
                    },
                }
            except _Stopped:
                end = None
            except Exception as exc:  # o erro vai para a interface, nao some no thread
                end = {"type": "error", "errors": [{"where": "simulate", "message": str(exc)}]}
            loop.call_soon_threadsafe(queue.put_nowait, end)

        worker = asyncio.create_task(asyncio.to_thread(work))
        try:
            await ws.send_json(
                {
                    "type": "start",
                    "scene": scene_mod.scene(compiled, lib),
                    "motors": [m.mount for m in compiled.motors],
                    "duration": duration,
                    "frame_period": every * dt,
                    "ambient_temperature": compiled.scenario.ambient_temperature,
                }
            )
            while True:
                item = await queue.get()
                if item is None:
                    break
                await ws.send_json(item)
                if item["type"] != "frame":
                    break
            await ws.close()
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            stop.set()
            await worker

    # Gemeo ao vivo (WS /api/twin). Tem que entrar antes do mount de "/": depois
    # dele o StaticFiles responde por toda rota que ainda nao existe.
    from bancada.server.live import live_router

    app.include_router(live_router(Path(parts_dir), workspace))

    from bancada.server.crowd import crowd_router

    def crowd_inputs(message: dict):
        robot = _parse(Robot, message.get("robot"), "robot")
        scenario = _parse(Scenario, message.get("scenario"), "scenario")
        _no_external_mesh(robot)
        _no_external_scan(scenario)
        return robot, library(), scenario, project_dir(message.get("project"))

    app.include_router(crowd_router(crowd_inputs))

    if web_dir is None:
        web_dir = Path(__file__).resolve().parents[3] / "web" / "dist"
    if Path(web_dir).is_dir():
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
    else:

        @app.get("/", response_class=PlainTextResponse)
        def no_interface() -> str:
            return (
                "A interface web ainda não foi compilada. Na pasta web/, rode "
                "`npm install` e `npm run build`, e reinicie o servidor.\n"
                "A API está em /api (documentação em /api/docs)."
            )

    return app
