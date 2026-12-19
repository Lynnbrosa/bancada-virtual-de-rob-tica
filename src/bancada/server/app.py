"""Servidor local da interface web (FastAPI).

Tudo o que e fisica acontece aqui: o navegador edita a descricao do robo,
manda para ca e desenha o que volta. O servidor so escuta em 127.0.0.1, nao
grava arquivo nenhum e nao fala com sistema externo.

Rotas (todas sob /api):
    GET  /health, /parts, /projects, /projects/{nome}
    POST /import            texto YAML ou JSON -> documento
    POST /export            documento -> texto YAML
    POST /template/wheeled  cotas -> descricao do robo
    POST /check             robo + cenario -> erros, cena 3D, lista de materiais
    POST /robot/meshes      robo -> malha de desenho de cada corpo feito na oficina
    GET  /parts/models, /parts/{id}/model.glb   modelo 3D local da peca, se houver
    POST /wiring            robo -> achados das ligacoes eletricas (sem compilar)
    POST /wiring/expand     robo -> fios de terminal trocados por fios de pino
    POST /fit               dois pontos de fixacao -> pose do encaixe ou o motivo
    POST /verdict           robo + cenario + missao -> vereditos com Monte Carlo
    POST /report            idem -> relatorio HTML
    WS   /simulate          robo + cenario -> quadros da simulacao, ao vivo
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import yaml
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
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
from bancada.robot.wiring import (
    WiringError,
    check_motor_supply,
    check_wiring,
    expand_terminal_wires,
)
from bancada.scenario.schema import Scenario
from bancada.server import scene as scene_mod
from bancada.sim.run import StepState, run
from bancada.verdict.schema import Mission

FRAME_RATE = 60.0  # quadros por segundo de simulacao transmitidos
MAX_DURATION = 120.0  # s; limite de uma simulacao pedida pela interface
RAMP_UP_TIME = 1.0  # s; o comando sobe em rampa para nao dar tranco na partida
PROJECT_FILES = {"robot": "robo.yaml", "scenario": "rampa.yaml", "mission": "missao.yaml"}
# Malha de desenho das pecas da oficina: deflexao em mm. E so para a tela; a malha
# da fisica e a de bancada.robot.solid (0,01 mm). Com 0,05 mm um furo de 3,4 mm sai
# com cerca de 20 lados.
DRAW_DEFLECTION_MM = 0.05
DRAW_MESH_DIGITS = 6  # casas em metros: 1 micrometro
DRAW_MESH_CACHE = 64  # pecas guardadas em memoria


class _Stopped(Exception):
    """A interface fechou a ligacao: a simulacao para."""


class CheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    robot: dict
    scenario: dict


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
        envelope.append(item)
    mounts = [
        {
            "name": m.name,
            "type": m.type.value,
            "at": _placement(m.at),
            "diameter": _si(m.diameter),
            "flat": _si(m.flat),
            "length": _si(m.length),
            "count": m.count,
            "circle_diameter": _si(m.circle_diameter),
            "hole": m.hole,
            "thread": m.thread,
            "hole_diameter": _si(m.hole_diameter),
        }
        for m in part.mounts
    ]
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
) -> FastAPI:
    app = FastAPI(
        title="bancada", version=__version__, docs_url="/api/docs", openapi_url="/api/openapi.json"
    )
    workspace = Path(workspace)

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

    def compiled_of(req: CheckRequest, lib: dict[str, PartBase]):
        robot = _parse(Robot, req.robot, "robot")
        scenario = _parse(Scenario, req.scenario, "scenario")
        _no_external_mesh(robot)
        try:
            return compile_robot(robot, lib, scenario, base_dir=workspace)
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

    # Malha de desenho dos corpos `shape: solido`. A cena de /api/check tambem traz
    # malhas, mas sao as da fisica: recentradas pelo MuJoCo, misturadas com as cascas
    # de colisao e so existem quando o robo inteiro compila. Aqui a peca e construida
    # pelo kernel de CAD e devolvida no proprio referencial, que e o do corpo.
    draw_meshes: dict[str, dict] = {}
    draw_lock = threading.Lock()

    @app.post("/api/robot/meshes")
    def robot_meshes(req: DocumentRequest) -> dict:
        """`bodies`: corpo -> peca. `meshes`: peca -> vertices (x, y, z em metros, no
        referencial da peca) e faces (tres indices por triangulo, normal para fora).
        `errors`: peca -> motivo, para a peca que nao pode ser construida."""
        from bancada import cad
        from bancada.robot.solid import SolidError, piece_doc

        robot = _parse(Robot, req.document, "robot")
        bodies: dict[str, str] = {}
        meshes: dict[str, dict] = {}
        errors: dict[str, str] = {}
        for body in robot.bodies:
            if not isinstance(body.geometry, Solid):
                continue
            name = body.geometry.piece
            bodies[body.name] = name
            if name in meshes or name in errors:
                continue
            try:
                doc = piece_doc(robot, name, workspace)
                # A chave cobre parametros e features; material e nome ficam de fora,
                # e nenhum dos dois muda a forma.
                key = cad.cache_key(doc)
                with draw_lock:
                    mesh = draw_meshes.get(key)
                if mesh is None:
                    vertices, faces = cad.tessellate(cad.build_solid(doc).solid, DRAW_DEFLECTION_MM)
                    mesh = {
                        "vertices": [
                            round(float(v) * 1e-3, DRAW_MESH_DIGITS)
                            for v in np.asarray(vertices).ravel()
                        ],
                        "faces": [int(i) for i in np.asarray(faces).ravel()],
                    }
                    with draw_lock:
                        while len(draw_meshes) >= DRAW_MESH_CACHE:
                            draw_meshes.pop(next(iter(draw_meshes)))
                        draw_meshes[key] = mesh
                meshes[name] = mesh
            except cad.FeatureError as exc:
                errors[name] = f"feature '{exc.feature_id}': {exc.reason}"
            except (SolidError, cad.CadError, cad.ExprError) as exc:
                errors[name] = str(exc)
        return {"bodies": bodies, "meshes": meshes, "errors": errors}

    @app.get("/api/projects")
    def projects() -> list[str]:
        if not workspace.is_dir():
            return []
        return sorted(p.name for p in workspace.iterdir() if (p / PROJECT_FILES["robot"]).is_file())

    @app.get("/api/projects/{name}")
    def project(name: str) -> dict:
        if not re.fullmatch(r"[\w-]+", name) or not (workspace / name).is_dir():
            raise HTTPException(status_code=404, detail="projeto não encontrado")
        out = {}
        for key, filename in PROJECT_FILES.items():
            path = workspace / name / filename
            out[key] = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else None
        return out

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

    @app.post("/api/check")
    def check(req: CheckRequest) -> dict:
        lib = library()
        compiled = compiled_of(req, lib)
        return {
            "scene": scene_mod.scene(compiled, lib),
            "bom": _bom(compiled.robot, lib),
            "motors": [m.mount for m in compiled.motors],
        }

    def assessment_of(req: VerdictRequest):
        from bancada.verdict import assess
        from bancada.verdict.crosscheck import simulate_nominal

        lib = library()
        compiled = compiled_of(req, lib)  # mesmos erros de montagem do /check
        mission = _parse(Mission, req.mission, "mission")
        robot, scenario = compiled.robot, compiled.scenario
        try:
            result = assess(
                robot,
                lib,
                scenario,
                mission,
                samples=req.samples,
                seed=req.seed,
                base_dir=workspace,
            )
            sim = (
                simulate_nominal(robot, lib, scenario, mission, base_dir=workspace)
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
            lib = library()
            compiled = compiled_of(
                CheckRequest(robot=message["robot"], scenario=message["scenario"]), lib
            )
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
