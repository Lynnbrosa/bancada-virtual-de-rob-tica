// Arranjo da tela e os efeitos globais: carregar a biblioteca e, depois de cada
// mudanca, validar o documento e conferir as ligacoes eletricas no servidor.

import { useEffect, useMemo, useReducer } from "react";
import { api, errorsOf } from "./api";
import { Palette } from "./components/Catalog";
import { Crowd } from "./components/Crowd";
import { Dock } from "./components/Dock";
import { Electrical } from "./components/Electrical";
import { ErrorPanel } from "./components/ErrorPanel";
import { Inspector } from "./components/Inspector";
import { BomPanel, Tree } from "./components/LeftColumn";
import { MissionPanel, ScenarioPanel } from "./components/RightColumn";
import { ShopCenter, ShopLeft, ShopRight } from "./components/Shop";
import { Start } from "./components/Start";
import { Steps } from "./components/Steps";
import { TopBar, useProjectActions } from "./components/TopBar";
import { Viewport } from "./components/Viewport";
import { crowd } from "./crowd";
import { sim } from "./sim";
import { initialShop, ShopContext, shopReducer, useShop, useShopBuild } from "./shop/store";
import { DesktopProvider, useDesktop } from "./desktop";
import { initialState, reducer, StoreContext, useStore, type State } from "./state/store";
import type { BodyMountPoint } from "./types";

const CHECK_DELAY = 300; // ms sem editar antes de validar
const WIRING_DELAY = 150; // ms; a conferencia das ligacoes e leve e nao compila nada
const E2E = new URLSearchParams(location.search).has("e2e");

// Abas do centro. Na oficina as duas colunas laterais passam a ser as da peca.
const TABS: { id: State["tab"]; label: string }[] = [
  { id: "3d", label: "Vista 3D" },
  { id: "eletrica", label: "Elétrica" },
  { id: "oficina", label: "Oficina" },
  { id: "multidao", label: "Multidão" },
];

function ViewTabs() {
  const { state, dispatch } = useStore();
  const problems = state.wiringRevision === state.revision ? (state.wiring?.findings ?? []) : [];
  const errors = problems.filter((f) => f.severity === "erro").length;
  return (
    <div className="tabs view-tabs" role="tablist" aria-label="Vistas do projeto">
      {TABS.map((tab) => (
        <button
          key={tab.id}
          type="button"
          role="tab"
          aria-selected={state.tab === tab.id}
          className={state.tab === tab.id ? "tab active" : "tab"}
          data-testid={`view-tab-${tab.id}`}
          onClick={() => dispatch({ type: "tab", tab: tab.id })}
        >
          {tab.label}
          {tab.id === "eletrica" && errors > 0 && (
            <span className="count bad" data-testid="view-tab-errors">
              {errors === 1 ? "1 erro" : `${errors} erros`}
            </span>
          )}
        </button>
      ))}
    </div>
  );
}

function Workspace() {
  const { state, dispatch } = useStore();
  const { shop, shopDispatch } = useShop();
  const { doc, revision } = state;
  const inShop = doc !== null && state.tab === "oficina";
  // Na multidao a cena usa a largura toda: as colunas ficam montadas, so escondidas.
  const inCrowd = doc !== null && state.tab === "multidao";
  useShopBuild(shop, shopDispatch);
  const { pending, clearPending } = useDesktop();
  const { openProject } = useProjectActions();
  useEffect(() => {
    if (pending === null) return;
    clearPending();
    void openProject(pending);
    // So quando a ponte abre outro projeto: openProject muda a cada desenho da tela.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pending]);

  useEffect(() => {
    Promise.all([api.parts(), api.projects()])
      .then(([parts, projects]) => dispatch({ type: "library", parts, projects }))
      .catch((exc) => dispatch({ type: "notice", errors: errorsOf(exc) }));
  }, [dispatch]);

  // Outro robo na tela (inclusive por desfazer): a corrida guardada nao e dele.
  useEffect(() => {
    sim.reset();
    crowd.reset();
  }, [state.loads]);

  // Validacao: espera o usuario parar de editar, cancela o pedido anterior.
  useEffect(() => {
    if (!doc) return;
    const abort = new AbortController();
    const timer = setTimeout(() => {
      dispatch({ type: "checking", at: performance.now() });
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

  // Ligacoes eletricas: mesma espera, pedido proprio. Nao depende de o robo
  // compilar, entao os achados aparecem mesmo com o projeto incompleto.
  useEffect(() => {
    if (!doc) return;
    const abort = new AbortController();
    const timer = setTimeout(() => {
      api
        .wiring(doc.robot, abort.signal)
        .then((result) => dispatch({ type: "wiring-done", revision, result }))
        .catch((exc) => {
          if ((exc as Error).name !== "AbortError") dispatch({ type: "wiring-failed", revision, errors: errorsOf(exc) });
        });
    }, WIRING_DELAY);
    return () => {
      clearTimeout(timer);
      abort.abort();
    };
  }, [doc, revision, dispatch]);

  // Gancho do teste automatico (so com ?e2e na URL): entrega pontos de fixacao de
  // corpos, que hoje nenhuma tela produz. E a mesma acao que a oficina vai usar.
  useEffect(() => {
    if (!E2E) return;
    (window as unknown as { __bancadaSetBodyPoints?: unknown }).__bancadaSetBodyPoints = (
      points: Record<string, BodyMountPoint[]>,
    ) => dispatch({ type: "body-points", points });
  }, [dispatch]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const tag = (event.target as HTMLElement | null)?.tagName;
      // Dentro de um campo, Ctrl+Z e do proprio campo.
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (!(event.ctrlKey || event.metaKey)) return;
      const key = event.key.toLowerCase();
      // Na oficina, desfazer e refazer sao os da peca.
      const undo = () => (inShop ? shopDispatch({ type: "undo" }) : dispatch({ type: "undo" }));
      const redo = () => (inShop ? shopDispatch({ type: "redo" }) : dispatch({ type: "redo" }));
      if (key === "z" && !event.shiftKey) undo();
      else if (key === "y" || (key === "z" && event.shiftKey)) redo();
      else return;
      event.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [dispatch, shopDispatch, inShop]);

  return (
    <div
      className={inCrowd ? "app alone" : doc ? "app" : "app empty"}
      data-testid="app"
      data-revision={state.revision}
      data-checked={state.checkedRevision}
      data-wiring={state.wiringRevision}
    >
      <TopBar />
      <aside className="column left" hidden={inCrowd}>
        {inShop ? (
          <ShopLeft />
        ) : (
          <>
            <Palette />
            <div className="column-scroll">
              <Tree />
              <BomPanel />
            </div>
          </>
        )}
      </aside>
      <main className="center">
        {doc && <ViewTabs />}
        {doc && !inShop && !inCrowd && <Steps />}
        <ErrorPanel />
        {/* A vista 3D continua montada por baixo da eletrica: guarda a camera e nao
            desmonta os rotulos HTML da cena no meio de um quadro. */}
        {doc ? <Viewport hidden={state.tab !== "3d"} /> : <Start />}
        {doc && state.tab === "eletrica" && <Electrical />}
        {inCrowd && <Crowd />}
        {inShop && <ShopCenter />}
        {doc && state.tab === "3d" && <Dock />}
      </main>
      {doc && (
        <aside className="column right" hidden={inCrowd}>
          {inShop ? (
            <ShopRight />
          ) : (
            <>
              <Inspector />
              <ScenarioPanel />
              <MissionPanel />
            </>
          )}
        </aside>
      )}
    </div>
  );
}

export function App() {
  const [state, dispatch] = useReducer(reducer, initialState);
  const store = useMemo(() => ({ state, dispatch }), [state]);
  const [shop, shopDispatch] = useReducer(shopReducer, initialShop);
  const shopStore = useMemo(() => ({ shop, shopDispatch }), [shop]);
  return (
    <StoreContext.Provider value={store}>
      <ShopContext.Provider value={shopStore}>
        <DesktopProvider>
          <Workspace />
        </DesktopProvider>
      </ShopContext.Provider>
    </StoreContext.Provider>
  );
}
