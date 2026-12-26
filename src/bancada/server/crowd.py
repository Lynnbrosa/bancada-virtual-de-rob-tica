"""WS /api/crowd: a multidao (verdict/crowd.py) ao vivo para o navegador.

O pedido e um JSON com robo, cenario e numero de copias. A resposta sao JSONs de
progresso, um "start" com a cena, um quadro BINARIO por leitura do lote e um "end" com
o desfecho de cada copia. Quadro binario, em float32 little endian:

    [t, poses (mundos x corpos x 7), distancia (mundos), corrente (mundos), situacao (mundos)]

Em JSON um quadro de mil robos teria perto de 1 MB; em binario tem 150 kB.
Uma multidao por vez: duas dividiriam a memoria da placa de video.
"""

from __future__ import annotations

import asyncio
import math
import threading
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from bancada.parts.schema import PartBase
from bancada.robot.schema import Robot
from bancada.scenario.schema import Plane, Ramp, Scenario
from bancada.server import scene as scene_mod
from bancada.verdict import crowd as crowd_mod

MIN_COPIES, MAX_COPIES = 16, 2048
MAX_DURATION = 15.0  # s
MAX_ANGLE = 60.0  # graus
MAX_GOAL = 100.0  # m
PROGRESS_EVERY = 16  # copias entre dois avisos de progresso

# (mensagem do cliente) -> robo, biblioteca, cenario e pasta do projeto. Vem de app.py,
# que faz as mesmas recusas das outras rotas.
Inputs = Callable[[dict], tuple[Robot, dict[str, PartBase], Scenario, Path | None]]


# Resposta imediata a quem espera outra corrida terminar.
WAITING = {"type": "progress", "done": 0, "total": 0}


class _Stopped(Exception):
    pass


def _errors(where: str, message: str) -> dict:
    return {"type": "error", "errors": [{"where": where, "message": message}]}


def _number(message: dict, key: str, default: float, lo: float, hi: float, label: str) -> float:
    try:
        value = float(message.get(key, default))
    except (TypeError, ValueError):
        raise ValueError(f"{label}: use um número") from None
    if not lo <= value <= hi:  # nan tambem cai aqui
        raise ValueError(f"{label}: use um valor entre {lo:g} e {hi:g}")
    return value


def _footprint(compiled) -> list[float]:
    """Comprimento e largura (m) da caixa que envolve o robo em repouso: a esfera
    envolvente de cada forma movel, entao a folga na tela sobra um pouco."""
    import mujoco

    model = compiled.model
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    moving = [g for g in range(model.ngeom) if model.geom_bodyid[g] != 0]
    local = data.geom_xpos[moving] @ compiled.world_rotation
    reach = model.geom_rbound[moving][:, None]
    size = (local + reach).max(axis=0) - (local - reach).min(axis=0)
    return [round(float(size[0]), 4), round(float(size[1]), 4)]


def _start(crowd: crowd_mod.Crowd, race: crowd_mod.Race, library: dict[str, PartBase]) -> dict:
    nominal = crowd.nominal
    return {
        "type": "start",
        "scene": scene_mod.scene(nominal, library),
        "bodies": scene_mod.body_names(nominal),
        "worlds": len(crowd.compiled),
        "frame_period": race.period,
        "duration": race.duration,
        "goal": race.goal,
        "angle_deg": round(math.degrees(math.asin(float(nominal.uphill[2]))), 4),
        "uphill": [round(float(v), 6) for v in nominal.uphill],
        "lateral": [round(float(v), 6) for v in nominal.world_rotation[:, 1]],
        "size": _footprint(nominal),
        "device": race.device,
        "parameters": [
            {"owner": p.owner, "field": p.field, "tolerance": p.tolerance} for p in crowd.params
        ],
        "factors": np.round(crowd.factors, 4).tolist(),
    }


def pack(frame: crowd_mod.Frame) -> bytes:
    parts = [
        [frame.time],
        frame.poses.ravel(),
        frame.distance,
        frame.battery_current,
        frame.status,
    ]
    return np.concatenate([np.asarray(p, dtype="<f4") for p in parts]).tobytes()


def _end(outcome: crowd_mod.Outcome, race: crowd_mod.Race, elapsed: float) -> dict:
    paper = None
    if outcome.analytic_share is not None:
        paper = {
            "share": outcome.analytic_share,
            "agreement": outcome.agreement,
            "limits_deg": np.round(np.degrees(outcome.limits), 3).tolist(),
        }
    return {
        "type": "end",
        "outcomes": outcome.outcomes.tolist(),
        "arrival": [None if math.isnan(t) else round(float(t), 4) for t in outcome.arrival],
        "counts": {str(code): n for code, n in outcome.counts.items()},
        "share": outcome.share,
        "interval": list(outcome.interval),
        "causes": [
            {"owner": p.owner, "field": p.field, "strength": round(s, 4)} for p, s in outcome.causes
        ],
        "analytic": paper,
        "elapsed": round(elapsed, 3),
        "speedup": round(race.sim.n_worlds * race.duration / elapsed, 1),
        "notes": outcome.notes,
    }


def crowd_router(inputs: Inputs) -> APIRouter:
    router = APIRouter()
    busy = threading.Lock()

    def work(message: dict, send: Callable[[dict | bytes], None]) -> None:
        copies = int(
            _number(message, "worlds", 1024, MIN_COPIES, MAX_COPIES, "quantidade de cópias")
        )
        duration = _number(
            message, "duration", 6.0, crowd_mod.MIN_DURATION, MAX_DURATION, "duração, em s"
        )
        goal = _number(message, "goal", 1.0, 0.05, MAX_GOAL, "distância da meta, em m")
        throttle = _number(message, "throttle", 1.0, 0.0, 1.0, "comando dos motores")
        angle = message.get("angle_deg")
        if angle is not None:
            angle = math.radians(_number(message, "angle_deg", 0, 0, MAX_ANGLE, "inclinação"))
        robot, library, scenario, base = inputs(message)
        if not isinstance(scenario.world, Plane | Ramp):
            raise ValueError("a multidão corre em piso plano ou rampa; este cenário é outro mundo")
        if isinstance(scenario.world, Ramp) and not 0 <= scenario.world.angle <= math.radians(
            MAX_ANGLE
        ):
            raise ValueError(f"inclinação do cenário: use de 0 a {MAX_ANGLE:g} graus")
        seed = int(_number(message, "seed", 0, 0, 2**32 - 1, "semente"))

        def progress(done: int, total: int) -> None:
            if done % PROGRESS_EVERY == 0 or done == total:
                send({"type": "progress", "done": done, "total": total})

        crowd = crowd_mod.prepare(
            robot,
            library,
            crowd_mod.on_slope(scenario, angle),
            copies,
            seed,
            base_dir=base,
            progress=progress,
        )
        race = crowd_mod.Race(crowd, duration=duration, goal=goal, throttle=throttle)
        send(_start(crowd, race, library))
        started = time.perf_counter()
        for frame in race.frames():
            send(pack(frame))
        elapsed = time.perf_counter() - started
        send(_end(race.finish(), race, elapsed))

    @router.websocket("/api/crowd")
    async def crowd(ws: WebSocket) -> None:
        # Mesma checagem de origem de /api/simulate.
        origin = ws.headers.get("origin")
        if origin and urlparse(origin).netloc != ws.headers.get("host"):
            await ws.close(code=1008)
            return
        await ws.accept()
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()

        def send(item) -> None:
            if stop.is_set():
                raise _Stopped
            loop.call_soon_threadsafe(queue.put_nowait, item)

        def guarded(message: dict) -> None:
            if busy.locked():
                loop.call_soon_threadsafe(queue.put_nowait, dict(WAITING))
            if not busy.acquire(timeout=10):  # a anterior termina no proximo quadro dela
                last = _errors("crowd", "já há uma multidão correndo em outra janela")
                loop.call_soon_threadsafe(queue.put_nowait, last)
                loop.call_soon_threadsafe(queue.put_nowait, None)
                return
            try:
                work(message, send)
            except _Stopped:
                pass
            except HTTPException as exc:
                last = {"type": "error", "errors": exc.detail}
                loop.call_soon_threadsafe(queue.put_nowait, last)
            except Exception as exc:  # o erro vai para a tela, nao some na thread
                loop.call_soon_threadsafe(queue.put_nowait, _errors("crowd", str(exc)))
            finally:
                busy.release()
                loop.call_soon_threadsafe(queue.put_nowait, None)

        async def watch() -> None:
            # O cliente nao manda mais nada; receber serve para saber que ele saiu,
            # tambem durante o preparo.
            try:
                while True:
                    await ws.receive()
            except (WebSocketDisconnect, RuntimeError):
                stop.set()

        worker = watcher = None
        try:
            message = await ws.receive_json()
            if not isinstance(message, dict):
                raise ValueError("pedido inválido")
            worker = asyncio.create_task(asyncio.to_thread(guarded, message))
            watcher = asyncio.create_task(watch())
            while (item := await queue.get()) is not None:
                await (ws.send_bytes(item) if isinstance(item, bytes) else ws.send_json(item))
            await ws.close()
        except (KeyError, ValueError, ValidationError) as exc:  # KeyError: quadro binario
            await ws.send_json(_errors("crowd", str(exc)))
            await ws.close()
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            stop.set()
            if watcher is not None:
                watcher.cancel()
            if worker is not None:
                await worker

    return router
