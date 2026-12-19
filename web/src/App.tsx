// Arranjo da tela e os dois efeitos globais: carregar a biblioteca e validar o
// documento no servidor depois de cada mudanca.

import { useEffect, useMemo, useReducer } from "react";
import { api, errorsOf } from "./api";
import { Dock } from "./components/Dock";
import { Inspector } from "./components/Inspector";
import { BomPanel, Palette, Tree } from "./components/LeftColumn";
import { MissionPanel, ScenarioPanel } from "./components/RightColumn";
import { TopBar, useProjectActions } from "./components/TopBar";
import { ErrorList } from "./components/ui";
import { Viewport } from "./components/Viewport";
import { initialState, reducer, StoreContext, useStore } from "./state/store";

const CHECK_DELAY = 300; // ms sem editar antes de validar

function Start() {
  const { state } = useStore();
  const actions = useProjectActions();
  return (
    <div className="start" data-testid="start">
      <h1>Nenhum robô aberto</h1>
      <p className="muted">
        Abra um projeto de exemplo, crie um robô de rodas a partir das cotas ou importe um arquivo YAML ou JSON, pelos
        botões da barra de cima.
      </p>
      {state.projects.length > 0 && (
        <div className="button-row">
          {state.projects.map((name) => (
            <button key={name} type="button" className="button" data-testid={`start-open-${name}`} onClick={() => actions.openProject(name)}>
              Abrir {name}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

function Workspace() {
  const { state, dispatch } = useStore();
  const { doc, revision } = state;

  useEffect(() => {
    Promise.all([api.parts(), api.projects()])
      .then(([parts, projects]) => dispatch({ type: "library", parts, projects }))
      .catch((exc) => dispatch({ type: "notice", errors: errorsOf(exc) }));
  }, [dispatch]);

  // Validacao: espera o usuario parar de editar, cancela o pedido anterior.
  useEffect(() => {
    if (!doc) return;
    const abort = new AbortController();
    const timer = setTimeout(() => {
      dispatch({ type: "checking" });
      api
        .check(doc, abort.signal)
        .then((result) => dispatch({ type: "checked", revision, result }))
        .catch((exc) => {
          if ((exc as Error).name !== "AbortError") dispatch({ type: "check-failed", revision, errors: errorsOf(exc) });
        });
    }, CHECK_DELAY);
    return () => {
      clearTimeout(timer);
      abort.abort();
    };
  }, [doc, revision, dispatch]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const tag = (event.target as HTMLElement | null)?.tagName;
      // Dentro de um campo, Ctrl+Z e do proprio campo.
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (!(event.ctrlKey || event.metaKey)) return;
      const key = event.key.toLowerCase();
      if (key === "z" && !event.shiftKey) dispatch({ type: "undo" });
      else if (key === "y" || (key === "z" && event.shiftKey)) dispatch({ type: "redo" });
      else return;
      event.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [dispatch]);

  const errors = [...state.errors, ...state.notice];
  return (
    <div className="app" data-testid="app" data-revision={state.revision} data-checked={state.checkedRevision}>
      <TopBar />
      <aside className="column left">
        <Palette />
        <div className="column-scroll">
          <Tree />
          <BomPanel />
        </div>
      </aside>
      <main className="center">
        {errors.length > 0 && (
          <div className="error-panel" data-testid="error-panel">
            <h2>{state.errors.length > 0 ? "O projeto tem erros" : "Não foi possível"}</h2>
            <ErrorList errors={errors} />
          </div>
        )}
        {doc ? <Viewport /> : <Start />}
        <Dock />
      </main>
      <aside className="column right">
        <Inspector />
        <ScenarioPanel />
        <MissionPanel />
      </aside>
    </div>
  );
}

export function App() {
  const [state, dispatch] = useReducer(reducer, initialState);
  const store = useMemo(() => ({ state, dispatch }), [state]);
  return (
    <StoreContext.Provider value={store}>
      <Workspace />
    </StoreContext.Provider>
  );
}
