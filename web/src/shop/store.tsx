// Estado da oficina: a peca aberta (arvore de features ou script do projeto), o
// historico de desfazer e a ultima resposta de construcao do servidor. Fica fora
// do estado do robo: a peca so entra no documento do robo pelo painel de uso no robo.

import { createContext, useContext, useEffect, type Dispatch } from "react";
import { api, errorsOf } from "../api";
import type { BuildFail, BuildOk, BuildReply, PecaDoc, ResolvedSketch, ScriptPiece, TemplateInfo } from "./doc";

const BUILD_DELAY = 250; // ms sem editar antes de pedir a construcao

export interface ShopState {
  doc: PecaDoc | null;
  script: ScriptPiece | null;
  // Projeto de exemplo cuja pasta vale para pecas por script.
  project: string;
  revision: number;
  past: PecaDoc[];
  future: PecaDoc[];
  // Feature selecionada na arvore.
  selected: string | null;
  // Entidade destacada do esboco selecionado (posicao na lista).
  entity: number | null;
  // Ultima construcao que deu certo (continua desenhada quando a atual falha).
  build: BuildOk | null;
  // Revisao da ultima resposta, boa ou ruim, e a falha dessa revisao.
  builtRevision: number;
  failure: BuildFail | null;
  sketches: Record<string, ResolvedSketch>;
  busy: boolean;
  // De onde veio cada cota e os avisos do modelo pronto que gerou a peca.
  origins: Record<string, string>;
  notes: string[];
  templates: TemplateInfo[];
}

export type ShopAction =
  | { type: "open"; doc: PecaDoc; origins?: Record<string, string>; notes?: string[] }
  | { type: "open-script"; script: ScriptPiece; project: string }
  | { type: "close" }
  | { type: "edit"; doc: PecaDoc; select?: string | null; entity?: number | null }
  | { type: "entity"; index: number | null }
  | { type: "script"; script: ScriptPiece; project?: string }
  | { type: "undo" }
  | { type: "redo" }
  | { type: "select"; id: string | null }
  | { type: "building" }
  | { type: "replied"; revision: number; reply: BuildReply }
  | { type: "templates"; templates: TemplateInfo[] };

export const initialShop: ShopState = {
  doc: null,
  script: null,
  project: "",
  revision: 0,
  past: [],
  future: [],
  selected: null,
  entity: null,
  build: null,
  builtRevision: -1,
  failure: null,
  sketches: {},
  busy: false,
  origins: {},
  notes: [],
  templates: [],
};

const stillThere = (doc: PecaDoc, id: string | null) => (id !== null && doc.features.some((f) => f.id === id) ? id : null);

export function shopReducer(state: ShopState, action: ShopAction): ShopState {
  switch (action.type) {
    case "open":
      return {
        ...initialShop,
        templates: state.templates,
        project: state.project,
        doc: action.doc,
        revision: state.revision + 1,
        origins: action.origins ?? {},
        notes: action.notes ?? [],
      };
    case "open-script":
      return {
        ...initialShop,
        templates: state.templates,
        script: action.script,
        project: action.project,
        revision: state.revision + 1,
      };
    case "close":
      return { ...initialShop, templates: state.templates, project: state.project, revision: state.revision + 1 };
    case "edit": {
      if (!state.doc) return state;
      const selected = action.select !== undefined ? action.select : state.selected;
      return {
        ...state,
        doc: action.doc,
        revision: state.revision + 1,
        past: [...state.past, state.doc],
        future: [],
        selected: stillThere(action.doc, selected),
        entity: action.entity !== undefined ? action.entity : selected === state.selected ? state.entity : null,
      };
    }
    case "entity":
      return { ...state, entity: action.index };
    case "script":
      return { ...state, script: action.script, project: action.project ?? state.project, revision: state.revision + 1 };
    case "undo": {
      const doc = state.past[state.past.length - 1];
      if (!doc || !state.doc) return state;
      return {
        ...state,
        doc,
        revision: state.revision + 1,
        past: state.past.slice(0, -1),
        future: [state.doc, ...state.future],
        selected: stillThere(doc, state.selected),
        entity: null,
      };
    }
    case "redo": {
      const doc = state.future[0];
      if (!doc || !state.doc) return state;
      return {
        ...state,
        doc,
        revision: state.revision + 1,
        past: [...state.past, state.doc],
        future: state.future.slice(1),
        selected: stillThere(doc, state.selected),
        entity: null,
      };
    }
    case "select":
      return { ...state, selected: action.id, entity: null };
    case "building":
      return { ...state, busy: true };
    case "replied": {
      if (action.revision !== state.revision) return state;
      const reply = action.reply;
      return {
        ...state,
        busy: false,
        builtRevision: action.revision,
        build: reply.ok ? reply : state.build,
        failure: reply.ok ? null : reply,
        sketches: reply.sketches ?? state.sketches,
      };
    }
    case "templates":
      return { ...state, templates: action.templates };
  }
}

export const ShopContext = createContext<{ shop: ShopState; shopDispatch: Dispatch<ShopAction> }>({
  shop: initialShop,
  shopDispatch: () => undefined,
});

export const useShop = () => useContext(ShopContext);

// Construcao no servidor a cada mudanca, depois de uma pausa. Pedido antigo e
// cancelado; resposta de revisao antiga e descartada pelo redutor.
export function useShopBuild(shop: ShopState, shopDispatch: Dispatch<ShopAction>): void {
  const { doc, script, project, revision } = shop;
  useEffect(() => {
    if (!doc && !(script && script.script.trim() !== "")) return;
    const abort = new AbortController();
    const timer = setTimeout(() => {
      shopDispatch({ type: "building" });
      const request = doc
        ? api.cadBuild({ document: doc }, abort.signal)
        : api.cadBuild({ ...script!, project: project || undefined }, abort.signal);
      request
        .then((reply) => shopDispatch({ type: "replied", revision, reply }))
        .catch((exc) => {
          if ((exc as Error).name === "AbortError") return;
          const message = errorsOf(exc)
            .map((e) => e.message)
            .join("; ");
          shopDispatch({ type: "replied", revision, reply: { ok: false, feature: null, message, kind: "servidor" } });
        });
    }, BUILD_DELAY);
    return () => {
      clearTimeout(timer);
      abort.abort();
    };
  }, [doc, script, project, revision, shopDispatch]);
}
