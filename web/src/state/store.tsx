// Estado da interface: um unico redutor. O documento so muda por operacoes
// (ops.ts); o resto e estado de tela (selecao, respostas do servidor, comparacao).
// Os quadros da simulacao ficam fora daqui (sim.ts): chegam a 60 por segundo e
// nao fazem parte do documento.

import { createContext, useContext, type Dispatch } from "react";
import type { ApiError, CheckResult, Doc, Json, Part, Selection, Snapshot, VerdictResult } from "../types";
import { applyBatch, replay, type LogEntry, type Op } from "./ops";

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
  errors: ApiError[];
  view: "edit" | "sim";
  dock: "charts" | "verdicts" | "compare";
  verdicts: VerdictResult | null;
  verdictRevision: number;
  verdictBusy: boolean;
  verdictErrors: ApiError[];
  snapshots: Snapshot[];
  notice: ApiError[];
}

export type Action =
  | { type: "edit"; ops: Op[]; label: string; select?: Selection }
  | { type: "undo" }
  | { type: "redo" }
  | { type: "select"; selection: Selection }
  | { type: "library"; parts: Part[]; projects: string[] }
  | { type: "checking" }
  | { type: "checked"; revision: number; result: CheckResult }
  | { type: "check-failed"; revision: number; errors: ApiError[] }
  | { type: "view"; view: "edit" | "sim" }
  | { type: "dock"; dock: State["dock"] }
  | { type: "verdict-start" }
  | { type: "verdict-done"; revision: number; result: VerdictResult }
  | { type: "verdict-failed"; errors: ApiError[] }
  | { type: "snapshot"; name: string }
  | { type: "snapshot-remove"; index: number }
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
  errors: [],
  view: "edit",
  dock: "charts",
  verdicts: null,
  verdictRevision: -1,
  verdictBusy: false,
  verdictErrors: [],
  snapshots: [],
  notice: [],
};

const EMPTY: Doc = { robot: { name: "", bodies: [] }, scenario: {}, mission: {} };

function selectionStillExists(doc: Doc, selection: Selection): Selection {
  if (!selection) return null;
  const robot = doc.robot;
  if (selection.kind === "wire") return Number(selection.name) < (robot.wires ?? []).length ? selection : null;
  const list = selection.kind === "body" ? robot.bodies : selection.kind === "joint" ? robot.joints : robot.mounts;
  return (list ?? []).some((item) => item.name === selection.name) ? selection : null;
}

export function reducer(state: State, action: Action): State {
  switch (action.type) {
    case "edit": {
      if (action.ops.length === 0) return state;
      const { doc, entry } = applyBatch(state.doc ?? EMPTY, action.ops, action.label);
      const loaded = action.ops.some((op) => op.op === "load");
      return {
        ...state,
        doc,
        revision: state.revision + 1,
        // O primeiro carregamento nao tem para onde voltar.
        past: state.doc === null ? [] : [...state.past, entry],
        future: [],
        selection: selectionStillExists(doc, action.select !== undefined ? action.select : state.selection),
        view: "edit",
        check: loaded ? null : state.check,
        notice: [],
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
      };
    }
    case "select":
      return { ...state, selection: action.selection };
    case "library":
      return { ...state, parts: action.parts, projects: action.projects };
    case "checking":
      return { ...state, checking: true };
    case "checked":
      if (action.revision !== state.revision) return state;
      return { ...state, check: action.result, checkedRevision: action.revision, checking: false, errors: [] };
    case "check-failed":
      if (action.revision !== state.revision) return state;
      return { ...state, checking: false, errors: action.errors };
    case "view":
      return { ...state, view: action.view };
    case "dock":
      return { ...state, dock: action.dock };
    case "verdict-start":
      return { ...state, verdictBusy: true, verdictErrors: [] };
    case "verdict-done":
      return { ...state, verdictBusy: false, verdicts: action.result, verdictRevision: action.revision, dock: "verdicts" };
    case "verdict-failed":
      return { ...state, verdictBusy: false, verdictErrors: action.errors };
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
