// Modo programa: quando a pagina roda na janela da bancada, `window.pywebview.api` da
// acesso a projetos em pasta (src/bancada/desktop). No navegador a ponte nao existe e
// nada daqui aparece na tela.

import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Dialog } from "./components/ui";
import { useStore } from "./state/store";
import type { Doc } from "./types";

export interface Recent {
  name: string;
  path: string;
}
export interface Draft {
  robot: string;
  saved_at: string;
}
type Reply<T = object> = ({ ok: true; cancelled?: boolean } & T) | { ok: false; conflict?: boolean; message: string };
interface Opened {
  project?: string;
  path?: string;
}
interface Bridge {
  hello(): Promise<Reply<{ recents: Recent[]; draft: Draft | null; start: string | null }>>;
  open(): Promise<Reply<Opened>>;
  open_recent(path: string): Promise<Reply<Opened>>;
  save(name: string | null, doc: unknown, force: boolean): Promise<Reply<Opened>>;
  save_as(name: string | null, doc: unknown): Promise<Reply<Opened>>;
  recents(): Promise<Reply<{ recents: Recent[] }>>;
  keep_draft(name: string | null, doc: unknown): Promise<Reply>;
  recover_draft(): Promise<Reply<{ doc: Doc; project: string | null }>>;
  discard_draft(): Promise<Reply>;
  status(robot: string, dirty: boolean): Promise<Reply>;
}

declare global {
  interface Window {
    pywebview?: { api?: Bridge };
  }
}

const DRAFT_DELAY = 1500; // ms sem mudanca antes de guardar o rascunho

const files = (doc: Doc) => ({ robot: doc.robot, scenario: doc.scenario, mission: doc.mission });
const fingerprint = (doc: Doc) => JSON.stringify(files(doc));

export interface Desktop {
  // Ha mudanca que nao esta em disco. Robo novo, importado ou recuperado ja comeca assim.
  dirty: boolean;
  recents: Recent[];
  draft: Draft | null;
  open: () => void;
  openRecent: (path: string) => void;
  save: () => void;
  saveAs: () => void;
  overwrite: () => void;
  recover: () => void;
  discard: () => void;
}

interface Context {
  desktop: Desktop | null;
  // Chamado ao abrir um projeto: o que veio do disco e o ponto sem mudancas.
  markOpened: (doc: Doc) => void;
  // Projeto que a ponte ja abriu e a pagina ainda tem que carregar.
  pending: string | null;
  clearPending: () => void;
}
const DesktopContext = createContext<Context>({
  desktop: null,
  markOpened: () => undefined,
  pending: null,
  clearPending: () => undefined,
});
export const useDesktop = () => useContext(DesktopContext);

function useBridge(): Bridge | null {
  const [bridge, setBridge] = useState<Bridge | null>(window.pywebview?.api?.hello ? window.pywebview.api : null);
  useEffect(() => {
    // As funcoes da ponte so existem depois deste aviso do pywebview.
    const ready = () => setBridge(window.pywebview?.api ?? null);
    window.addEventListener("pywebviewready", ready);
    return () => window.removeEventListener("pywebviewready", ready);
  }, []);
  return bridge;
}

export function DesktopProvider(props: { children: ReactNode }) {
  const { state, dispatch } = useStore();
  const bridge = useBridge();
  const doc = state.doc;
  const current = useRef(doc);
  current.current = doc;
  // O que esta em disco, por projeto: desfazer uma abertura volta ao projeto anterior.
  const [saved, setSaved] = useState<Record<string, string>>({});
  const [recents, setRecents] = useState<Recent[]>([]);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [conflict, setConflict] = useState<string | null>(null);
  const [pending, setPending] = useState<string | null>(null);
  const greeted = useRef(false);
  const drafted = useRef(false);

  const markOpened = useCallback((opened: Doc) => {
    if (opened.project) setSaved((all) => ({ ...all, [opened.project!]: fingerprint(opened) }));
  }, []);

  const print = useMemo(() => (bridge && doc ? fingerprint(doc) : ""), [bridge, doc]);
  const dirty = doc !== null && saved[doc.project ?? ""] !== print;

  const fail = useCallback(
    (message: string) => dispatch({ type: "notice", errors: [{ where: "arquivo", message }] }),
    [dispatch],
  );

  useEffect(() => {
    if (!bridge || greeted.current) return;
    greeted.current = true;
    void bridge.hello().then((reply) => {
      if (!reply.ok) return fail(reply.message);
      setRecents(reply.recents);
      setDraft(reply.draft);
      if (reply.start) setPending(reply.start);
    });
  }, [bridge, fail]);

  const robot = doc?.robot.name ?? "";
  useEffect(() => {
    void bridge?.status(robot, dirty);
  }, [bridge, robot, dirty]);

  // Rascunho: some quando o trabalho e salvo (no Python) ou volta ao que esta em disco.
  useEffect(() => {
    if (!bridge || !doc) return;
    if (!dirty) {
      if (drafted.current) void bridge.discard_draft();
      drafted.current = false;
      return;
    }
    const timer = setTimeout(() => {
      drafted.current = true;
      void bridge.keep_draft(doc.project ?? null, files(doc)).then((reply) => !reply.ok && fail(reply.message));
    }, DRAFT_DELAY);
    return () => clearTimeout(timer);
  }, [bridge, doc, dirty, fail]);

  const desktop = useMemo<Desktop | null>(() => {
    if (!bridge) return null;
    const opened = (reply: Reply<Opened>) => {
      if (!reply.ok) fail(reply.message);
      else if (reply.project) setPending(reply.project);
    };
    const refresh = () => void bridge.recents().then((r) => r.ok && setRecents(r.recents));
    const write = async (how: "save" | "save_as" | "force") => {
      // Um campo em edicao so entra no documento quando perde o foco.
      (document.activeElement as HTMLElement | null)?.blur?.();
      await new Promise((done) => setTimeout(done, 0));
      const now = current.current;
      if (!now) return;
      const name = now.project ?? null;
      const reply =
        how === "save_as" ? await bridge.save_as(name, files(now)) : await bridge.save(name, files(now), how === "force");
      if (!reply.ok) return reply.conflict ? setConflict(reply.message) : fail(reply.message);
      if (!reply.project) return; // cancelado
      const project = reply.project;
      setSaved((all) => ({ ...all, [project]: fingerprint(now) }));
      setConflict(null);
      dispatch({ type: "saved", project });
      refresh();
    };
    return {
      dirty,
      recents,
      draft,
      open: () => void bridge.open().then(opened),
      openRecent: (path) => void bridge.open_recent(path).then(opened),
      save: () => void write("save"),
      saveAs: () => void write("save_as"),
      overwrite: () => void write("force"),
      recover: () =>
        void bridge.recover_draft().then((reply) => {
          if (!reply.ok) return fail(reply.message);
          setDraft(null);
          dispatch({
            type: "edit",
            label: "recuperar rascunho",
            ops: [{ op: "load", doc: { ...reply.doc, project: reply.project ?? undefined } }],
            select: null,
          });
        }),
      discard: () => void bridge.discard_draft().then(() => setDraft(null)),
    };
  }, [bridge, dirty, recents, draft, dispatch, fail]);

  useEffect(() => {
    if (!desktop) return;
    const onKey = (event: KeyboardEvent) => {
      if (!(event.ctrlKey || event.metaKey) || event.altKey) return;
      const key = event.key.toLowerCase();
      if (key === "s" && event.shiftKey) desktop.saveAs();
      else if (key === "s") desktop.save();
      else if (key === "o") desktop.open();
      else return;
      event.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [desktop]);

  const value = useMemo(
    () => ({ desktop, markOpened, pending, clearPending: () => setPending(null) }),
    [desktop, markOpened, pending],
  );
  return (
    <DesktopContext.Provider value={value}>
      {props.children}
      {conflict && desktop && (
        <Dialog title="O arquivo mudou no disco" onClose={() => setConflict(null)} testId="save-conflict">
          <p>
            {conflict}. Se você sobrescrever, a versão que está no disco fica guardada com a extensão .bak.
          </p>
          <div className="button-row end">
            <button type="button" className="button" onClick={() => setConflict(null)}>
              Cancelar
            </button>
            <button type="button" className="button" data-testid="conflict-save-as" onClick={desktop.saveAs}>
              Salvar como
            </button>
            <button type="button" className="button primary" data-testid="conflict-force" onClick={desktop.overwrite}>
              Sobrescrever
            </button>
          </div>
        </Dialog>
      )}
    </DesktopContext.Provider>
  );
}
