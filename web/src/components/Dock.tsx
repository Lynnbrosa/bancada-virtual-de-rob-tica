// Faixa de baixo do centro: linha do tempo, e abas de graficos, vereditos
// (Verdicts.tsx) e comparacao entre versoes guardadas.

import { Pause, Play, Trash2 } from "lucide-react";
import { lastTime, sim, useCursor, useSim } from "../sim";
import { useRunSettings, useRunSim } from "../simRun";
import { useStore } from "../state/store";
import type { Snapshot, Verdict } from "../types";
import { marginText, num } from "../units";
import { Charts } from "./Charts";
import { ICON, IconButton, statusLabel } from "./ui";
import { VerdictCard, VerdictTable } from "./Verdicts";

export function Timeline() {
  const s = useSim();
  const t = useCursor();
  const { state, dispatch } = useStore();
  const end = lastTime();
  const has = s.frames.length > 0;
  const { run, busy } = useRunSim();
  const { duration } = useRunSettings();
  return (
    <div className="timeline" data-testid="timeline">
      {busy ? (
        <button type="button" className="button timeline-run" data-testid="timeline-stop" onClick={() => sim.stop()}>
          Parar
        </button>
      ) : (
        <button
          type="button"
          className="button primary timeline-run"
          title={`Simular ${duration} s no cenário da coluna da direita`}
          data-testid="timeline-run"
          onClick={run}
        >
          Simular
        </button>
      )}
      <IconButton
        label={s.playing ? "Pausar" : "Reproduzir"}
        disabled={!has}
        testId="timeline-play"
        onClick={() => {
          if (s.playing) sim.pause();
          else {
            dispatch({ type: "view", view: "sim" });
            sim.play();
          }
        }}
      >
        {s.playing ? <Pause {...ICON} /> : <Play {...ICON} />}
      </IconButton>
      <input
        type="range"
        className="scrubber"
        aria-label="Tempo da simulação"
        min={0}
        max={end || 1}
        step={0.001}
        value={Math.min(t, end || 1)}
        disabled={!has}
        data-testid="timeline-scrubber"
        onChange={(e) => {
          dispatch({ type: "view", view: "sim" });
          sim.seek(Number(e.target.value));
        }}
      />
      <span className="timeline-time mono" data-testid="timeline-time">
        {num(t, 2)} / {num(end, 2)} s
      </span>
      {has && (
        <button
          type="button"
          className="button quiet"
          data-testid="view-toggle"
          onClick={() => dispatch({ type: "view", view: state.view === "sim" ? "edit" : "sim" })}
        >
          {state.view === "sim" ? "Voltar à edição" : "Ver a simulação"}
        </button>
      )}
      {has && s.revision !== state.revision && <span className="stale-note small">versão anterior</span>}
    </div>
  );
}

interface CompareRow {
  label: string;
  cells: { text: string; value: number | null; status?: Verdict["status"] }[];
  better: "low" | "high";
}

function compareRows(snapshots: Snapshot[]): CompareRow[] {
  const rows: CompareRow[] = [
    {
      label: "Massa total",
      better: "low",
      cells: snapshots.map((s) => ({ value: s.bom?.total_mass ?? null, text: s.bom ? `${num(s.bom.total_mass)} kg` : "sem lista válida" })),
    },
  ];
  const currencies = [...new Set(snapshots.flatMap((s) => Object.keys(s.bom?.cost ?? {})))];
  for (const currency of currencies) {
    rows.push({
      label: `Custo (${currency})`,
      better: "low",
      cells: snapshots.map((s) => {
        const value = s.bom?.cost[currency] ?? null;
        const unpriced = s.bom?.unpriced.length ?? 0;
        return {
          value,
          text: value === null ? "-" : `${num(value, 2)}${unpriced ? ` (${unpriced} sem preço)` : ""}`,
        };
      }),
    });
  }
  const tests = new Map<string, string>();
  for (const s of snapshots) for (const v of s.verdicts ?? []) tests.set(v.test_id, v.title);
  for (const [id, title] of tests) {
    rows.push({
      label: title,
      better: "high",
      cells: snapshots.map((s) => {
        const v = s.verdicts?.find((x) => x.test_id === id);
        if (!v) return { value: null, text: "sem veredito guardado" };
        return { value: v.margin, text: marginText(v.margin), status: v.status };
      }),
    });
  }
  return rows;
}

function CompareTable() {
  const { state, dispatch } = useStore();
  const snapshots = state.snapshots;
  if (snapshots.length === 0) {
    return (
      <p className="dock-empty">
        Use "Guardar versão" no painel da missão para guardar o projeto atual. Com duas ou mais versões, a tabela
        mostra massa, custo e a margem de cada teste lado a lado.
      </p>
    );
  }
  const rows = compareRows(snapshots);
  return (
    <div className="dock-scroll">
      <table className="table compare" data-testid="compare-table">
        <thead>
          <tr>
            <th>Medida</th>
            {snapshots.map((s, i) => (
              <th key={i} className="n">
                <span className="compare-head">
                  {s.name}
                  <IconButton label={`Tirar ${s.name} da comparação`} onClick={() => dispatch({ type: "snapshot-remove", index: i })}>
                    <Trash2 {...ICON} />
                  </IconButton>
                </span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => {
            const values = row.cells.map((c) => c.value).filter((v): v is number => v !== null);
            const best = values.length ? (row.better === "low" ? Math.min(...values) : Math.max(...values)) : null;
            // So marca o melhor quando ha diferenca entre as versoes.
            const mark = snapshots.length > 1 && values.some((v) => v !== best);
            return (
              <tr key={row.label}>
                <td>{row.label}</td>
                {row.cells.map((cell, i) => {
                  const isBest = mark && cell.value !== null && cell.value === best;
                  return (
                    <td key={i} className={isBest ? "n best" : "n"} data-best={isBest}>
                      <span className="mono">{cell.text}</span>
                      {isBest && <span className="tag best-tag">melhor</span>}
                      {cell.status && <div className="small muted">{statusLabel(cell.status)}</div>}
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

const TABS = [
  { id: "charts", label: "Gráficos" },
  { id: "verdicts", label: "Vereditos" },
  { id: "compare", label: "Comparação" },
] as const;

export function Dock() {
  const { state, dispatch } = useStore();
  const s = useSim();
  const idle = state.dock === "charts" && s.frames.length === 0 && s.status !== "connecting" && s.status !== "running";
  return (
    <div className={state.dock !== "charts" ? "dock tables" : idle ? "dock idle" : "dock"}>
      <Timeline />
      <div className="tabs" role="tablist">
        {TABS.map((tab) => (
          <button
            key={tab.id}
            type="button"
            role="tab"
            aria-selected={state.dock === tab.id}
            className={state.dock === tab.id ? "tab active" : "tab"}
            data-testid={`tab-${tab.id}`}
            onClick={() => dispatch({ type: "dock", dock: tab.id })}
          >
            {tab.label}
            {tab.id === "compare" && state.snapshots.length > 0 && <span className="count">{state.snapshots.length}</span>}
          </button>
        ))}
      </div>
      <div className="dock-body" role="tabpanel">
        {state.dock === "charts" && <VerdictCard />}
        {state.dock === "charts" &&
          (idle ? (
            <p className="dock-empty" data-testid="charts-empty">
              Simule para ver os gráficos: tensão do barramento, correntes, velocidades e temperatura, todos no mesmo eixo
              de tempo.
            </p>
          ) : (
            <Charts />
          ))}
        {state.dock === "verdicts" && <VerdictTable />}
        {state.dock === "compare" && <CompareTable />}
      </div>
    </div>
  );
}
