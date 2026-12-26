// Multidao ao vivo: abre o WebSocket /api/crowd, guarda cada quadro binario como
// chegou (Float32Array) e mantem o cursor de tempo. Mesmo arranjo de sim.ts: fora do
// redutor, e os componentes assinam so o resumo ou so o cursor.
// Nenhuma conta de fisica aqui: posicoes, distancias, correntes e desfechos vem do
// servidor. A tela so ordena as distancias de cada quadro para desenhar o grafico.

import { useSyncExternalStore } from "react";
import type { ApiError, CrowdEnd, CrowdStart, Doc } from "./types";

export type CrowdStatus = "idle" | "connecting" | "preparing" | "running" | "ended" | "stopped" | "error";

// O mundo 0 e o robo nominal (tudo no valor da ficha): aparece na tela, mas nao entra
// em nenhuma contagem. As copias sorteadas sao os mundos 1 em diante.
export const NOMINAL = 0;

// Situacao de um robo num quadro, e desfecho no fim (0 so existe durante a corrida).
export const CLIMBING = 0;
export const ARRIVED = 1;
export const TIPPED = 3;

export interface CrowdSettings {
  worlds: number;
  // null: a inclinacao do cenario.
  angle: number | null;
  goal: number;
  duration: number;
}

// Menor, mediana e maior distancia de um quadro, so entre as copias sorteadas.
export type Spread = [number, number, number];

interface CrowdState {
  status: CrowdStatus;
  settings: CrowdSettings;
  progress: { done: number; total: number } | null;
  start: CrowdStart | null;
  // Uma corrida nova tem outro numero: a cena 3D e refeita quando ele muda.
  run: number;
  revision: number;
  frames: Float32Array[];
  times: number[];
  spread: Spread[];
  end: CrowdEnd | null;
  errors: ApiError[];
  cursor: number;
  playing: boolean;
  // O resultado so aparece quando a corrida termina na tela (ou se o usuario pedir).
  revealed: boolean;
  selected: number | null;
}

const state: CrowdState = {
  status: "idle",
  settings: { worlds: 1024, angle: null, goal: 1, duration: 6 },
  progress: null,
  start: null,
  run: 0,
  revision: -1,
  frames: [],
  times: [],
  spread: [],
  end: null,
  errors: [],
  cursor: 0,
  playing: false,
  revealed: false,
  selected: null,
};

let socket: WebSocket | null = null;
let version = 0;
let scheduled = false;
const metaListeners = new Set<() => void>();
const cursorListeners = new Set<() => void>();

function notifyMeta(): void {
  if (scheduled) return;
  scheduled = true;
  requestAnimationFrame(() => {
    scheduled = false;
    version += 1;
    metaListeners.forEach((fn) => fn());
  });
}

// Ao soltar outra multidao a tela tem que largar a anterior antes de alguem ler o
// cursor: o resumo avisa na hora, e so depois o cursor.
function notifyRelease(): void {
  version += 1;
  metaListeners.forEach((fn) => fn());
  cursorListeners.forEach((fn) => fn());
}

function setCursor(t: number): void {
  if (t === state.cursor) return;
  state.cursor = t;
  cursorListeners.forEach((fn) => fn());
}

export const crowdLastTime = () => (state.times.length ? state.times[state.times.length - 1] : 0);

// Indice do ultimo quadro com tempo <= cursor; -1 sem quadros.
export function crowdFrameIndex(): number {
  const times = state.times;
  let lo = 0;
  let hi = times.length - 1;
  if (hi < 0) return -1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (times[mid] <= state.cursor + 1e-6) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

// A corrida inteira ja passou na tela: vale o desfecho, nao a situacao do quadro.
export const crowdFinished = () =>
  state.end !== null && state.revealed && state.times.length > 0 && state.cursor >= crowdLastTime() - 1e-6;

// Onde comeca, dentro do quadro, a lista de um valor por robo.
export function crowdOffset(field: "distance" | "current" | "situation"): number {
  const start = state.start;
  if (!start) return 0;
  const base = 1 + start.worlds * start.bodies.length * 7;
  return base + start.worlds * (field === "distance" ? 0 : field === "current" ? 1 : 2);
}

let playHandle = 0;
let before = 0;

function tick(now: number): void {
  if (!state.playing) return;
  const last = crowdLastTime();
  const t = Math.min(state.cursor + Math.max(0, now - before) / 1000, last);
  before = now;
  setCursor(t);
  // Com a corrida ainda chegando, o cursor espera o proximo quadro.
  if (state.status !== "running" && t >= last) {
    state.playing = false;
    if (state.end) state.revealed = true;
    notifyMeta();
    return;
  }
  playHandle = requestAnimationFrame(tick);
}

function startPlayback(): void {
  cancelAnimationFrame(playHandle);
  state.playing = true;
  before = performance.now();
  playHandle = requestAnimationFrame(tick);
}

function stopPlayback(): void {
  state.playing = false;
  cancelAnimationFrame(playHandle);
}

function release(): void {
  stopPlayback();
  Object.assign(state, {
    progress: null,
    start: null,
    frames: [],
    times: [],
    spread: [],
    end: null,
    errors: [],
    cursor: 0,
    revealed: false,
    selected: null,
  });
}

function fail(errors: ApiError[]): void {
  state.status = "error";
  state.errors = errors;
  stopPlayback();
  notifyMeta();
}

function receiveFrame(buffer: ArrayBuffer): boolean {
  const start = state.start;
  if (!start) return false;
  const expected = 1 + start.worlds * (start.bodies.length * 7 + 3);
  if (buffer.byteLength !== expected * 4) return false;
  const frame = new Float32Array(buffer);
  const from = crowdOffset("distance");
  const sorted = frame.slice(from + 1, from + start.worlds).sort();
  state.frames.push(frame);
  state.times.push(frame[0]);
  state.spread.push([sorted[0], sorted[sorted.length >> 1], sorted[sorted.length - 1]]);
  if (state.frames.length === 1) {
    setCursor(frame[0]);
    startPlayback();
  }
  return true;
}

export const crowd = {
  get: () => state,

  configure(patch: Partial<CrowdSettings>): void {
    state.settings = { ...state.settings, ...patch };
    notifyMeta();
  },

  start(doc: Doc, revision: number, angle: number): void {
    crowd.stop();
    release();
    const { worlds, goal, duration } = state.settings;
    state.status = "connecting";
    state.revision = revision;
    state.run += 1;
    notifyRelease();
    const scheme = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${scheme}://${location.host}/api/crowd`);
    ws.binaryType = "arraybuffer";
    socket = ws;
    ws.onopen = () =>
      ws.send(
        JSON.stringify({
          robot: doc.robot,
          scenario: doc.scenario,
          project: doc.project,
          worlds,
          duration,
          // Todos com os motores no maximo e sempre o mesmo sorteio, para comparar uma
          // troca de peca. Na placa de video a contagem ainda varia uns poucos robos.
          throttle: 1,
          seed: 1,
          goal,
          angle_deg: angle,
        }),
      );
    ws.onmessage = (event) => {
      if (socket !== ws) return;
      if (typeof event.data !== "string") {
        if (receiveFrame(event.data as ArrayBuffer)) return notifyMeta();
        socket = null;
        ws.close();
        fail([{ where: "multidão", message: "o servidor mandou um quadro num formato que esta tela não conhece. Atualize a página e solte de novo" }]);
        return;
      }
      const message = JSON.parse(event.data);
      if (message.type === "progress") {
        state.status = "preparing";
        state.progress = { done: message.done, total: message.total };
      } else if (message.type === "start") {
        state.status = "running";
        state.start = message as CrowdStart;
      } else if (message.type === "end") {
        state.status = "ended";
        state.end = message as CrowdEnd;
        // Pausada pelo usuario antes do fim: nao ha corrida passando para esperar.
        if (!state.playing) state.revealed = true;
      } else if (message.type === "error") {
        fail(message.errors ?? []);
      }
      notifyMeta();
    };
    ws.onerror = () => {
      if (socket !== ws || state.status === "ended" || state.status === "error") return;
      fail([{ where: "multidão", message: "a ligação com o servidor caiu. Confira se `bancada serve` continua aberto no terminal e solte de novo" }]);
    };
    ws.onclose = () => {
      if (socket !== ws) return;
      socket = null;
      if (state.status === "ended" || state.status === "error") return;
      if (state.frames.length) state.status = "stopped";
      else fail([{ where: "multidão", message: "o servidor fechou a ligação antes de soltar os robôs" }]);
      notifyMeta();
    };
  },

  // Outro projeto foi aberto: solta os quadros da corrida anterior.
  reset(): void {
    crowd.stop();
    release();
    state.status = "idle";
    state.settings = { ...state.settings, angle: null };
    notifyRelease();
  },

  // Fechar a ligacao e o que faz o servidor parar.
  stop(): void {
    if (!socket) return;
    const ws = socket;
    socket = null;
    ws.close();
    if (state.status !== "ended" && state.status !== "error") {
      state.status = state.frames.length ? "stopped" : "idle";
      notifyMeta();
    }
  },

  seek(t: number): void {
    stopPlayback();
    setCursor(Math.max(state.times[0] ?? 0, Math.min(t, crowdLastTime())));
    if (state.end) state.revealed = true;
    notifyMeta();
  },

  play(): void {
    if (!state.frames.length) return;
    if (state.status !== "running" && state.cursor >= crowdLastTime() - 1e-6) setCursor(state.times[0]);
    startPlayback();
    notifyMeta();
  },

  pause(): void {
    stopPlayback();
    if (state.end) state.revealed = true;
    notifyMeta();
  },

  reveal(): void {
    state.revealed = true;
    notifyMeta();
  },

  select(world: number | null): void {
    state.selected = world;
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

export function useCrowd(): CrowdState {
  useSyncExternalStore(subscribeMeta, () => version);
  return state;
}

export const useCrowdCursor = () => useSyncExternalStore(subscribeCursor, () => state.cursor);
// Muda so quando o quadro mostrado muda, nao a cada passo do relogio.
export const useCrowdFrameIndex = () => useSyncExternalStore(subscribeCursor, crowdFrameIndex);
