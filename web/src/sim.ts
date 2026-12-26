// Simulacao ao vivo: abre o WebSocket, guarda todos os quadros em memoria e
// mantem o cursor de tempo. Fica fora do redutor porque os quadros chegam a 60
// por segundo; os componentes assinam so o que precisam (resumo ou cursor).
// Nenhuma conta de fisica aqui: os quadros sao desenhados como chegam.

import { useSyncExternalStore } from "react";
import type { ApiError, Doc, Frame, Scene, SimEnd } from "./types";

export type SimStatus = "idle" | "connecting" | "running" | "ended" | "stopped" | "error";

interface SimState {
  status: SimStatus;
  scene: Scene | null;
  motors: string[];
  duration: number;
  // Revisao do documento que foi simulada, para avisar quando o projeto muda.
  revision: number;
  ambient: number | null;
  frames: Frame[];
  end: SimEnd | null;
  errors: ApiError[];
  cursor: number;
  playing: boolean;
  // Durante a corrida o cursor acompanha o ultimo quadro, ate o usuario mexer nele.
  following: boolean;
}

const state: SimState = {
  status: "idle",
  scene: null,
  motors: [],
  duration: 0,
  revision: -1,
  ambient: null,
  frames: [],
  end: null,
  errors: [],
  cursor: 0,
  playing: false,
  following: false,
};

let socket: WebSocket | null = null;
let version = 0;
let scheduled = false;
const metaListeners = new Set<() => void>();
const cursorListeners = new Set<() => void>();

// Avisa no maximo uma vez por quadro de tela, mesmo com varios quadros chegando.
function notifyMeta(): void {
  if (scheduled) return;
  scheduled = true;
  requestAnimationFrame(() => {
    scheduled = false;
    version += 1;
    metaListeners.forEach((fn) => fn());
  });
}

function setCursor(t: number): void {
  if (t === state.cursor) return;
  state.cursor = t;
  cursorListeners.forEach((fn) => fn());
}

export function lastTime(): number {
  return state.frames.length ? state.frames[state.frames.length - 1].t : 0;
}

// Indice do quadro mostrado no tempo t: o ultimo com tempo <= t.
export function frameIndexAt(t: number): number {
  const frames = state.frames;
  let lo = 0;
  let hi = frames.length - 1;
  if (hi < 0) return -1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (frames[mid].t <= t + 1e-9) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

export function frameAtCursor(): Frame | null {
  const i = frameIndexAt(state.cursor);
  return i < 0 ? null : state.frames[i];
}

let playHandle = 0;

function stopPlayback(): void {
  state.playing = false;
  cancelAnimationFrame(playHandle);
}

export const sim = {
  get: () => state,

  start(doc: Doc, duration: number, throttle: number, revision: number): void {
    sim.stop();
    stopPlayback();
    Object.assign(state, {
      status: "connecting",
      scene: null,
      motors: [],
      duration,
      revision,
      frames: [],
      end: null,
      errors: [],
      cursor: 0,
      following: true,
    });
    cursorListeners.forEach((fn) => fn());
    notifyMeta();
    const scheme = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${scheme}://${location.host}/api/simulate`);
    socket = ws;
    ws.onopen = () => ws.send(JSON.stringify({ robot: doc.robot, scenario: doc.scenario, project: doc.project, duration, throttle }));
    ws.onmessage = (event) => {
      if (socket !== ws) return;
      const message = JSON.parse(event.data as string);
      if (message.type === "start") {
        state.status = "running";
        state.scene = message.scene;
        state.motors = message.motors;
        state.ambient = message.ambient_temperature ?? null;
      } else if (message.type === "frame") {
        state.frames.push(message as Frame);
        if (state.following) setCursor(message.t);
      } else if (message.type === "end") {
        state.status = "ended";
        state.end = message as SimEnd;
        state.following = false;
      } else if (message.type === "error") {
        state.status = "error";
        state.errors = message.errors ?? [];
        state.following = false;
      }
      notifyMeta();
    };
    ws.onerror = () => {
      if (socket !== ws || state.status === "ended" || state.status === "error") return;
      state.status = "error";
      state.errors = [{ where: "simulate", message: "a ligação com o servidor caiu. Confira se `bancada serve` continua aberto no terminal e simule de novo" }];
      notifyMeta();
    };
    ws.onclose = () => {
      if (socket !== ws) return;
      socket = null;
      if (state.status === "connecting" || state.status === "running") {
        state.status = state.frames.length ? "stopped" : "error";
        if (!state.frames.length) {
          state.errors = [{ where: "simulate", message: "o servidor fechou a ligação antes de simular" }];
        }
        state.following = false;
        notifyMeta();
      }
    };
  },

  // Outro projeto foi aberto: a corrida anterior nao diz nada sobre ele.
  reset(): void {
    sim.stop();
    stopPlayback();
    Object.assign(state, { status: "idle", scene: null, motors: [], frames: [], end: null, errors: [], cursor: 0 });
    cursorListeners.forEach((fn) => fn());
    notifyMeta();
  },

  // Fechar a ligacao e o que faz o servidor parar a simulacao.
  stop(): void {
    if (!socket) return;
    const ws = socket;
    socket = null;
    ws.close();
    if (state.status === "connecting" || state.status === "running") {
      state.status = state.frames.length ? "stopped" : "idle";
      state.following = false;
      notifyMeta();
    }
  },

  seek(t: number): void {
    stopPlayback();
    state.following = false;
    setCursor(Math.max(0, Math.min(t, lastTime())));
    notifyMeta();
  },

  play(): void {
    if (!state.frames.length) return;
    state.following = false;
    state.playing = true;
    if (state.cursor >= lastTime() - 1e-6) setCursor(0);
    let before = performance.now();
    const tick = (now: number) => {
      if (!state.playing) return;
      const t = state.cursor + (now - before) / 1000;
      before = now;
      if (t >= lastTime()) {
        setCursor(lastTime());
        state.playing = false;
        notifyMeta();
        return;
      }
      setCursor(t);
      playHandle = requestAnimationFrame(tick);
    };
    playHandle = requestAnimationFrame(tick);
    notifyMeta();
  },

  pause(): void {
    stopPlayback();
    state.following = false;
    notifyMeta();
  },
};

const subscribeMeta = (fn: () => void) => {
  metaListeners.add(fn);
  return () => metaListeners.delete(fn);
};
const subscribeCursor = (fn: () => void) => {
  cursorListeners.add(fn);
  return () => cursorListeners.delete(fn);
};

// Re-renderiza quando muda o resumo da simulacao (estado, numero de quadros).
export function useSim(): SimState {
  useSyncExternalStore(subscribeMeta, () => version);
  return state;
}

export function useCursor(): number {
  return useSyncExternalStore(subscribeCursor, () => state.cursor);
}
