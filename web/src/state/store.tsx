// Estado da interface: um unico redutor. O documento so muda por operacoes
// (ops.ts); o resto e estado de tela (selecao, respostas do servidor, comparacao).
// Os quadros da simulacao ficam fora daqui (sim.ts): chegam a 60 por segundo e
// nao fazem parte do documento.

import { createContext, useContext, type Dispatch } from "react";
import type {
  ApiError,
  BodyMountPoint,
  CheckResult,
  Doc,
  Json,
  Part,
  Selection,
  Snapshot,
  VerdictResult,
  WiringResult,
} from "../types";
import { applyBatch, replay, type LogEntry, type Op } from "./ops";

// Encaixe lembrado pela interface para uma montagem que entrou por encaixe: e o
// que o controle de girar entre as posicoes do circulo de furos precisa. Nao vai
// para o documento do robo (o schema nao tem esse campo).
export interface FitMemo {
  // Ponto da peca que se moveu.
  moving: string;
  // Onde encaixou: ponto de outra montagem, ou ponto de um corpo.
  fixed: { kind: "mount" | "body"; owner: string; point: string };
  positions: number;
  position: number;
  // A pose que este encaixe gravou (JSON). O controle de posicoes so vale
  // enquanto a montagem esta nessa pose: depois de desfazer, mover a mao ou
  // reaproveitar o nome, o encaixe lembrado nao descreve mais a montagem.
  pose: string;
}

export interface FitMessage {
  ok: boolean;
  text: string;
}

// O que da cena depende: corpos, juntas e cenario. Enquanto isso nao muda, a
// ultima cena valida continua valendo para desenhar e arrastar, mesmo com erro em
// outra parte do documento (uma peca recem montada ainda sem fios, por exemplo).
export function structureKey(doc: Doc): string {
  return JSON.stringify([doc.robot.bodies, doc.robot.joints ?? [], doc.scenario]);
}

export interface State {
  doc: Doc | null;
  revision: number;
  past: LogEntry[];
  future: LogEntry[];
  selection: Selection;
  parts: Part[];
  projects: string[];
  // Ultima cena valida (continua desenhada quando ha erro) e os erros atuais.
  check: CheckResult | null;
  checkedRevision: number;
  checking: boolean;
  // Quando comecou a validacao em curso (ms, performance.now), para dizer ha quanto
  // tempo ela roda. Continua o mesmo quando uma edicao refaz o pedido.
  checkingSince: number | null;
  errors: ApiError[];
  // structureKey do documento que gerou `check`.
  checkedStructure: string;
  // Aba do centro. Separada de `view`, que toda edicao leva de volta para "edit".
  tab: "3d" | "eletrica" | "oficina" | "multidao";
  // Achados das ligacoes (POST /api/wiring) e a revisao a que pertencem.
  wiring: WiringResult | null;
  wiringRevision: number;
  wiringErrors: ApiError[];
  // Pontos de fixacao por corpo: os que a peca da oficina de cada corpo `solido`
  // declara. Saem do documento do robo (solidMesh.ts pede ao servidor e a vista 3D
  // despacha "body-points"), entao valem depois de abrir, desfazer e refazer.
  bodyPoints: Record<string, BodyMountPoint[]>;
  // Encaixes lembrados, por nome de montagem, e a ultima mensagem de encaixe.
  fits: Record<string, FitMemo>;
  fitMessage: FitMessage | null;
  // Peca sendo arrastada do catalogo (id), para mostrar os pontos de fixacao.
  dragPart: string | null;
  view: "edit" | "sim";
  dock: "charts" | "verdicts" | "compare";
  verdicts: VerdictResult | null;
  verdictRevision: number;
  verdictBusy: boolean;
  verdictSince: number | null;
  verdictErrors: ApiError[];
  snapshots: Snapshot[];
  notice: ApiError[];
  // Quantas vezes o robo foi trocado por outro (abrir, criar, importar, desfazer uma
  // abertura). Uma resposta pedida para o robo anterior nao vale para este.
  loads: number;
  // Formulario do robo de rodas aberto (barra de cima ou primeira tela).
  newRobot: boolean;
}

export type Action =
  | { type: "edit"; ops: Op[]; label: string; select?: Selection }
  | { type: "undo" }
  | { type: "redo" }
  | { type: "select"; selection: Selection }
  | { type: "library"; parts: Part[]; projects: string[] }
  | { type: "checking"; at: number }
  | { type: "checked"; revision: number; result: CheckResult }
  | { type: "check-failed"; revision: number; errors: ApiError[] }
  | { type: "tab"; tab: State["tab"] }
  | { type: "wiring-done"; revision: number; result: WiringResult }
  | { type: "wiring-failed"; revision: number; errors: ApiError[] }
  | { type: "body-points"; points: Record<string, BodyMountPoint[]> }
  | { type: "fit-memo"; mount: string; memo: FitMemo }
  | { type: "fit-message"; message: FitMessage | null }
  | { type: "drag-part"; part: string | null }
  | { type: "view"; view: "edit" | "sim" }
  | { type: "dock"; dock: State["dock"] }
  | { type: "verdict-start"; at: number }
  | { type: "verdict-done"; revision: number; loads: number; result: VerdictResult }
  | { type: "verdict-failed"; loads: number; errors: ApiError[] }
  | { type: "new-robot"; open: boolean }
  | { type: "snapshot"; name: string }
  | { type: "snapshot-remove"; index: number }
  // Salvo numa pasta: so troca o projeto a que o documento pertence.
  | { type: "saved"; project: string }
  | { type: "notice"; errors: ApiError[] };

export const initialState: State = {
  doc: null,
  revision: 0,
  past: [],
  future: [],
  selection: null,
  parts: [],
  projects: [],
  check: null,
  checkedRevision: -1,
  checking: false,
  checkingSince: null,
  errors: [],
  checkedStructure: "",
  tab: "3d",
  wiring: null,
  wiringRevision: -1,
  wiringErrors: [],
  bodyPoints: {},
  fits: {},
  fitMessage: null,
  dragPart: null,
  view: "edit",
  dock: "charts",
  verdicts: null,
  verdictRevision: -1,
  verdictBusy: false,
  verdictSince: null,
  verdictErrors: [],
  snapshots: [],
  notice: [],
  loads: 0,
  newRobot: false,
};

const EMPTY: Doc = { robot: { name: "", bodies: [] }, scenario: {}, mission: {} };

function selectionStillExists(doc: Doc, selection: Selection): Selection {
  if (!selection) return null;
  const robot = doc.robot;
  if (selection.kind === "wire") return (robot.wires ?? []).some((w) => w.id === selection.name) ? selection : null;
  const list = selection.kind === "body" ? robot.bodies : selection.kind === "joint" ? robot.joints : robot.mounts;
  return (list ?? []).some((item) => item.name === selection.name) ? selection : null;
}

// Os pontos de fixacao acompanham o corpo quando ele troca de nome.
function renamedBodies(points: State["bodyPoints"], ops: Op[]): State["bodyPoints"] {
  let out = points;
  for (const op of ops) {
    if (op.op === "rename" && op.entity === "body" && out[op.name]) {
      const { [op.name]: moved, ...rest } = out;
      out = { ...rest, [op.to]: moved };
    }
  }
  return out;
}

// Outro robo entrou no lugar do atual: nada do que o servidor respondeu sobre o
// anterior vale para ele. Um veredito que ficasse na tela seria o de outro robo.
function changedRobot(state: State, doc: Doc, ops: Op[]): Partial<State> {
  if (!ops.some((op) => op.op === "load")) return {};
  const fresh: Partial<State> = {
    check: null,
    checkedStructure: "",
    checking: false,
    checkingSince: null,
    errors: [],
    wiring: null,
    bodyPoints: {},
    fits: {},
    fitMessage: null,
  };
  // Importar so o cenario ou a missao mantem o robo: o veredito fica, desatualizado.
  if (doc.robot === state.doc?.robot) return fresh;
  return {
    ...fresh,
    loads: state.loads + 1,
    verdicts: null,
    verdictRevision: -1,
    verdictBusy: false,
    verdictSince: null,
    verdictErrors: [],
    dock: state.dock === "verdicts" ? "charts" : state.dock,
  };
}

export function reducer(state: State, action: Action): State {
  switch (action.type) {
    case "edit": {
      if (action.ops.length === 0) return state;
      const { doc, entry } = applyBatch(state.doc ?? EMPTY, action.ops, action.label);
      return {
        ...state,
        doc,
        revision: state.revision + 1,
        // O primeiro carregamento nao tem para onde voltar.
        past: state.doc === null ? [] : [...state.past, entry],
        future: [],
        selection: selectionStillExists(doc, action.select !== undefined ? action.select : state.selection),
        view: "edit",
        bodyPoints: renamedBodies(state.bodyPoints, action.ops),
        notice: [],
        ...changedRobot(state, doc, action.ops),
      };
    }
    case "undo": {
      const entry = state.past[state.past.length - 1];
      if (!entry || !state.doc) return state;
      const doc = replay(state.doc, entry.inverse);
      return {
        ...state,
        doc,
        revision: state.revision + 1,
        past: state.past.slice(0, -1),
        future: [entry, ...state.future],
        selection: selectionStillExists(doc, state.selection),
        view: "edit",
        ...changedRobot(state, doc, entry.inverse),
      };
    }
    case "redo": {
      const entry = state.future[0];
      if (!entry || !state.doc) return state;
      const doc = replay(state.doc, entry.ops);
      return {
        ...state,
        doc,
        revision: state.revision + 1,
        past: [...state.past, entry],
        future: state.future.slice(1),
        selection: selectionStillExists(doc, state.selection),
        view: "edit",
        ...changedRobot(state, doc, entry.ops),
      };
    }
    case "select":
      return { ...state, selection: action.selection };
    case "library":
      return { ...state, parts: action.parts, projects: action.projects };
    case "checking":
      return { ...state, checking: true, checkingSince: state.checkingSince ?? action.at };
    case "checked":
      if (action.revision !== state.revision) return state;
      return {
        ...state,
        check: action.result,
        checkedRevision: action.revision,
        checkedStructure: state.doc ? structureKey(state.doc) : "",
        checking: false,
        checkingSince: null,
        errors: [],
      };
    case "check-failed":
      if (action.revision !== state.revision) return state;
      return { ...state, checking: false, checkingSince: null, errors: action.errors };
    case "tab":
      return { ...state, tab: action.tab };
    case "wiring-done":
      if (action.revision !== state.revision) return state;
      return { ...state, wiring: action.result, wiringRevision: action.revision, wiringErrors: [] };
    case "wiring-failed":
      if (action.revision !== state.revision) return state;
      return { ...state, wiring: null, wiringRevision: action.revision, wiringErrors: action.errors };
    case "body-points":
      return { ...state, bodyPoints: action.points };
    case "fit-memo":
      return { ...state, fits: { ...state.fits, [action.mount]: action.memo } };
    case "fit-message":
      // A mensagem aparece por cima da vista 3D.
      return { ...state, fitMessage: action.message, tab: action.message ? "3d" : state.tab };
    case "drag-part":
      return { ...state, dragPart: action.part };
    case "view":
      // A simulacao e vista na aba 3D: quem a pede da aba eletrica e levado para la.
      return { ...state, view: action.view, tab: action.view === "sim" ? "3d" : state.tab };
    case "dock":
      return { ...state, dock: action.dock };
    case "verdict-start":
      // A tabela de vereditos fica no painel de baixo da aba 3D.
      return { ...state, verdictBusy: true, verdictSince: action.at, verdictErrors: [], tab: "3d", dock: "verdicts" };
    case "verdict-done":
      if (action.loads !== state.loads) return state;
      return {
        ...state,
        verdictBusy: false,
        verdictSince: null,
        verdicts: action.result,
        verdictRevision: action.revision,
        dock: "verdicts",
      };
    case "verdict-failed":
      if (action.loads !== state.loads) return state;
      return { ...state, verdictBusy: false, verdictSince: null, verdictErrors: action.errors };
    case "new-robot":
      return { ...state, newRobot: action.open };
    case "snapshot": {
      if (!state.doc) return state;
      const fresh = state.verdicts && state.verdictRevision === state.revision;
      const bomFresh = state.check && state.checkedRevision === state.revision;
      const snapshot: Snapshot = {
        name: action.name,
        doc: state.doc,
        bom: bomFresh ? state.check!.bom : null,
        verdicts: fresh ? state.verdicts!.verdicts : null,
      };
      return { ...state, snapshots: [...state.snapshots, snapshot], dock: "compare" };
    }
    case "snapshot-remove":
      return { ...state, snapshots: state.snapshots.filter((_, i) => i !== action.index) };
    case "saved":
      if (!state.doc || state.doc.project === action.project) return { ...state, notice: [] };
      return { ...state, doc: { ...state.doc, project: action.project }, notice: [] };
    case "notice":
      return { ...state, notice: action.errors };
  }
}

export const StoreContext = createContext<{ state: State; dispatch: Dispatch<Action> }>({
  state: initialState,
  dispatch: () => undefined,
});

export const useStore = () => useContext(StoreContext);

// Cenario e missao de partida para um robo criado do zero. O atrito e um numero
// fisico (precisa de fonte): aqui e uma estimativa declarada como tal.
export function defaultScenario(): Json {
  return {
    name: "rampa",
    world: {
      type: "ramp",
      angle: "0 deg",
      length: "20 m",
      width: "4 m",
      friction: {
        value: 0.7,
        unit: "dimensionless",
        source: { note: "estimativa inicial da interface para roda de borracha em piso seco; medir antes de confiar" },
        confidence: "estimado",
        tol_rel: 0.3,
      },
    },
  };
}

export function defaultMission(): Json {
  return { name: "missão", slope: "0 deg" };
}
