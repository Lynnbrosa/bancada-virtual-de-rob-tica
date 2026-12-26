"""Gemeo digital ao vivo: WebSocket que manda o real e o simulado lado a lado.

Ligacao no servidor (src/bancada/server/app.py, dentro de create_app):

    from bancada.server.live import live_router
    app.include_router(live_router(parts_dir, workspace))

Rota: WebSocket /api/twin. O cliente manda uma mensagem JSON:

    {
      "robot": {...}, "scenario": {...},        # os mesmos documentos de /api/simulate
      "source": {"file": "robo_x/ensaio.csv"}   # arquivo gravado, relativo a area de trabalho
             ou {"address": "serial:COM7"}      # ao vivo: serial:PORTA, udp:PORTA, tcp:HOST:PORTA
             ou os dois (o arquivo e a reserva quando BANCADA_DRY_RUN impede a ligacao),
      "project": "robo_x",   # opcional: pasta de onde valem os caminhos do robo e do cenario
      "control": {...},      # opcional: arquivo de controle, para o ADC do barramento
      "samples": 1000,       # opcional, so ao vivo: quantas amostras ler
      "max_delay": 0.0       # opcional, so arquivo: estima o atraso ate este valor (s)
    }

e recebe:

    {"type": "start", "live": bool, "origin": "...", "warning": str ou null,
     "motors": [...], "counts_per_rad": float, "delay": float}
    {"type": "frame", "t": ..., "real": {...}, "sim": {...}, "erro": {...}}   (um por amostra)
    {"type": "end", "samples": N, "errors": {sinal: {"rms", "max", "relative"}}}
  ou
    {"type": "error", "errors": [{"where": ..., "message": ...}]}

Regra do DRY_RUN: porta serial e socket so sao abertos com BANCADA_DRY_RUN=false
(bancada.twin.telemetry.open_transport recusa). Com o padrao, um pedido ao vivo usa
o arquivo gravado e diz isso em "warning"; sem arquivo, vira erro.

Ao vivo, as amostras chegam em blocos (BLOCK). A cada bloco a simulacao e refeita
desde o comeco do ensaio com o ciclo de trabalho medido ate ali, e os quadros novos
sao enviados: o simulado acompanha o real com um bloco de atraso. Refazer do comeco
custa tempo que cresce com o ensaio; por isso o limite MAX_SAMPLES. Nao ha robo
nesta maquina: o caminho ao vivo so foi exercitado com uma ligacao falsa em memoria.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlparse

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from bancada.firmware.config import ControlConfig
from bancada.parts import load_library
from bancada.robot.compile import CompileError
from bancada.robot.schema import Robot
from bancada.scenario.schema import Scenario
from bancada.twin import telemetry as tm
from bancada.twin.compare import compare
from bancada.twin.live import side_by_side
from bancada.twin.simulate import TwinError, replay_duty, simulate_telemetry
from bancada.twin.telemetry import Sample, Telemetry, TelemetryError

MAX_SAMPLES = 5000
# Maior ensaio aceito, em segundos de telemetria.
MAX_DURATION = 120.0
# Amostras por bloco no modo ao vivo.
BLOCK = 50
# Segundos sem chegar amostra ate desistir de uma ligacao ao vivo.
IDLE_TIMEOUT = 5.0


class LiveError(ValueError):
    def __init__(self, where: str, message: str) -> None:
        super().__init__(message)
        self.where = where


def _recorded_path(workspace: Path, name: str) -> Path:
    """Arquivo de telemetria dentro da area de trabalho; nada fora dela e lido."""
    root = workspace.resolve()
    path = (root / name).resolve()
    if root != path and root not in path.parents:
        raise LiveError("source", "o arquivo de telemetria tem que ficar na área de trabalho")
    if not path.is_file():
        raise LiveError("source", f"arquivo de telemetria não encontrado: {name}")
    return path


def _finite(value):
    """JSON nao tem NaN nem infinito: viram null."""
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite(item) for item in value]
    if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
        return None
    return value


def _live_blocks(transport, bus_adc, samples: int) -> Iterator[list[Sample]]:
    """Blocos de amostras de uma ligacao ja aberta. Fecha a ligacao no fim."""
    try:
        reader = tm.FrameReader(transport, bus_adc)
        reader.request_twin_telemetry()
        left = samples
        while left > 0:
            block = reader.read(min(BLOCK, left), idle_timeout=IDLE_TIMEOUT)
            left -= len(block)
            yield block
    finally:
        transport.close()


class _Session:
    """Um pedido ja conferido: de onde vem o real e como simular."""

    def __init__(self, message: dict, parts_dir: Path, workspace: Path) -> None:
        # Importado aqui para este modulo nao depender de app.py ao ser carregado
        # (app.py e quem inclui este router).
        from bancada.server.app import PROJECT_NAME, _no_external_mesh, _no_external_scan

        if not isinstance(message, dict):
            raise LiveError("twin", "o pedido tem que ser um objeto JSON")
        try:
            self.robot = Robot.model_validate(message.get("robot"))
        except ValidationError as error:
            raise LiveError("robot", str(error)) from error
        try:
            self.scenario = Scenario.model_validate(message.get("scenario"))
        except ValidationError as error:
            raise LiveError("scenario", str(error)) from error
        _no_external_mesh(self.robot)
        _no_external_scan(self.scenario)
        self.bus_adc = None
        if message.get("control") is not None:
            try:
                self.bus_adc = ControlConfig.model_validate(message["control"]).bus_adc
            except ValidationError as error:
                raise LiveError("control", str(error)) from error
        report = load_library(Path(parts_dir))
        if not report.ok:
            raise LiveError("parts", "biblioteca com erro; rode `bancada parts validate`")
        self.library = report.parts
        self.workspace = Path(workspace)
        self.base_dir = self.workspace
        project = message.get("project")
        if project is not None:
            if not re.fullmatch(PROJECT_NAME, str(project)):
                raise LiveError("project", "nome de projeto inválido")
            self.base_dir = self.workspace / str(project)
            if not self.base_dir.is_dir():
                raise LiveError("project", f"projeto '{project}' não encontrado")
        self.motors = [m.name for m in self.robot.mounts if m.drives_joint]

        source = message.get("source")
        if not isinstance(source, dict) or not (source.get("file") or source.get("address")):
            raise LiveError("source", "informe source.file (arquivo gravado) ou source.address")
        self.address = source.get("address")
        self.file = (
            _recorded_path(self.workspace, str(source["file"])) if source.get("file") else None
        )
        self.samples = int(message.get("samples", 1000))
        self.max_delay = float(message.get("max_delay", 0.0))
        if not 3 <= self.samples <= MAX_SAMPLES:
            raise LiveError("samples", f"de 3 a {MAX_SAMPLES} amostras")
        if not 0 <= self.max_delay <= 5.0:
            raise LiveError("max_delay", "atraso máximo entre 0 e 5 s")

        self.warning: str | None = None
        self.live = False
        self.transport = None
        self.recorded: Telemetry | None = None
        if self.address is not None and not tm.dry_run():
            self.transport = tm.open_transport(str(self.address))
            self.live = True
        else:
            if self.file is None:
                raise LiveError(
                    "source",
                    "BANCADA_DRY_RUN está ligado (padrão): a ligação ao vivo não é aberta e "
                    "não há arquivo gravado. Informe source.file ou rode o servidor com "
                    "BANCADA_DRY_RUN=false",
                )
            if self.address is not None:
                self.warning = (
                    f"BANCADA_DRY_RUN está ligado (padrão): '{self.address}' não foi aberto; "
                    f"usando o arquivo gravado {self.file.name}"
                )
            self.recorded = tm.read_telemetry(self.file)
            self._check(self.recorded)

    def _check(self, telemetry: Telemetry) -> None:
        if len(telemetry.time) > MAX_SAMPLES:
            raise LiveError("source", f"telemetria com mais de {MAX_SAMPLES} amostras")
        if telemetry.time[-1] - telemetry.time[0] > MAX_DURATION:
            raise LiveError("source", f"ensaio com mais de {MAX_DURATION:g} s")

    def simulate(self, telemetry: Telemetry):
        self._check(telemetry)
        return simulate_telemetry(
            self.robot,
            self.library,
            self.scenario,
            telemetry.time,
            replay_duty(telemetry, len(self.motors)),
            base_dir=self.base_dir,
            scenario_dir=self.base_dir,
        )

    def close(self) -> None:
        if self.transport is not None:
            self.transport.close()
            self.transport = None


def _error(where: str, message: str) -> dict:
    return {"type": "error", "errors": [{"where": where, "message": message}]}


def live_router(parts_dir: Path = Path("parts"), workspace: Path = Path("examples")) -> APIRouter:
    router = APIRouter()

    @router.websocket("/api/twin")
    async def twin(ws: WebSocket) -> None:
        # Mesma checagem de origem de /api/simulate: WebSocket nao passa pela politica
        # de mesma origem do navegador, e este aqui pode abrir uma porta serial.
        origin = ws.headers.get("origin")
        if origin and urlparse(origin).netloc != ws.headers.get("host"):
            await ws.close(code=1008)
            return
        await ws.accept()
        session = None
        try:
            message = await ws.receive_json()
            try:
                session = await asyncio.to_thread(_Session, message, parts_dir, workspace)
            except LiveError as error:
                await ws.send_json(_error(error.where, str(error)))
                return
            except TelemetryError as error:
                await ws.send_json(_error("source", str(error)))
                return
            except Exception as error:  # HTTPException de app.py (malha externa) e afins
                detail = getattr(error, "detail", None)
                if isinstance(detail, list):
                    await ws.send_json({"type": "error", "errors": detail})
                else:
                    await ws.send_json(_error("twin", str(error)))
                return

            if session.live:
                blocks = _live_blocks(session.transport, session.bus_adc, session.samples)
                session.transport = None  # quem fecha agora e o gerador
            else:
                blocks = iter([list(session.recorded.samples())])

            def next_block():
                return next(blocks, None)

            collected: list[Sample] = []
            started = False
            run = None
            delay = 0.0
            try:
                while True:
                    block = await asyncio.to_thread(next_block)
                    if block is None:
                        break
                    collected.extend(block)
                    origin_name = tm.ORIGIN_ROBOT if session.live else session.recorded.origin
                    telemetry = (
                        tm.from_samples(collected, origin_name)
                        if session.live
                        else session.recorded
                    )
                    run = await asyncio.to_thread(session.simulate, telemetry)
                    if not started:
                        if not session.live and session.max_delay > 0:
                            delay = compare(
                                telemetry,
                                run.telemetry,
                                run.counts_per_rad,
                                max_delay=session.max_delay,
                            ).delay.seconds
                        await ws.send_json(
                            {
                                "type": "start",
                                "live": session.live,
                                "origin": origin_name,
                                "warning": session.warning,
                                "motors": session.motors,
                                "counts_per_rad": run.counts_per_rad,
                                "delay": delay,
                            }
                        )
                        started = True
                    frames = list(
                        side_by_side(collected, run.telemetry, run.counts_per_rad, delay=delay)
                    )
                    for frame in frames[len(collected) - len(block) :]:
                        await ws.send_json(_finite({"type": "frame", **frame}))
            except (TelemetryError, TwinError, CompileError, LiveError) as error:
                await ws.send_json(_error("twin", str(error)))
                return
            except (ValueError, OSError) as error:  # malha ilegivel, MuJoCo recusou o modelo
                await ws.send_json(_error("robot", str(error)))
                return
            finally:
                close = getattr(blocks, "close", None)
                if close is not None:
                    close()  # fecha a ligacao ao vivo

            errors = {}
            if run is not None and len(collected) >= 3:
                telemetry = tm.from_samples(collected, tm.ORIGIN_UNKNOWN)
                result = compare(
                    telemetry,
                    run.telemetry,
                    run.counts_per_rad,
                    max_delay=0.0 if session.live else session.max_delay,
                )
                errors = {
                    name: {"rms": e.rms, "max": e.max_abs, "relative": e.relative}
                    for name, e in result.errors.items()
                }
            await ws.send_json(
                _finite({"type": "end", "samples": len(collected), "errors": errors})
            )
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            if session is not None:
                session.close()
            try:
                await ws.close()
            except RuntimeError:
                pass

    return router
