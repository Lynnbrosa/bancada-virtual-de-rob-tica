// Faixa de baixo do centro: linha do tempo, e abas de graficos, vereditos e
// comparacao entre versoes guardadas.

import { Check, Minus, Pause, Play, Trash2, TriangleAlert, X } from "lucide-react";
import { lastTime, sim, useCursor, useSim } from "../sim";
import { useStore } from "../state/store";
import type { Snapshot, Verdict } from "../types";
import { marginText, num } from "../units";
import { Charts } from "./Charts";
import { ICON, IconButton, StatusBadge, statusLabel } from "./ui";

export function Timeline() {
  const s = useSim();
  const t = useCursor();
  const { state, dispatch } = useStore();
  const end = lastTime();
  const has = s.frames.length > 0;
  return (
    <div className="timeline" data-testid="timeline">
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

// Do pior para o melhor, entre os testes que tem veredito. Os que ficaram sem
// veredito (nao validado, nao avaliado) nao decidem o projeto: sao contados a parte.
const SEVERITY: Verdict["status"][] = ["nao_passa", "passa_com_margem_baixa", "passa"];
const judged = (v: Verdict) => SEVERITY.includes(v.status);
const STATUS_CSS: Record<Verdict["status"], string> = {
  passa: "ok",
  passa_com_margem_baixa: "warn",
  nao_passa: "bad",
  nao_validado: "none",
  nao_avaliado: "none",
};

// O teste que decide o projeto: entre os que tem veredito, o de pior status e, no
// empate, o de menor margem. Sem nenhum com veredito, o primeiro da lista.
function decisive(verdicts: Verdict[]): Verdict | null {
  let worst: Verdict | null = null;
  const pool = verdicts.some(judged) ? verdicts.filter(judged) : verdicts.slice(0, 1);
  for (const v of pool) {
    if (!worst) {
      worst = v;
      continue;
    }
    const a = SEVERITY.indexOf(v.status);
    const b = SEVERITY.indexOf(worst.status);
    if (a < b || (a === b && (v.margin ?? Infinity) < (worst.margin ?? Infinity))) worst = v;
  }
  return worst;
}

// Veredito do projeto em destaque, acima dos graficos. Mostra o teste decisivo
// (regra em `decisive`), a margem dele e a peca que limita; os outros testes
// ficam na aba Vereditos. Nenhum numero novo: tudo vem da resposta do servidor.
function VerdictCard() {
  const { state, dispatch } = useStore();
  const result = state.verdicts;
  const v = result ? decisive(result.verdicts) : null;
  if (!result || !v) return null;
  const css = STATUS_CSS[v.status] ?? "none";
  const Icon = css === "ok" ? Check : css === "warn" ? TriangleAlert : css === "bad" ? X : Minus;
  const total = result.verdicts.filter(judged).length;
  const failing = result.verdicts.filter((x) => x.status === "nao_passa").length;
  // Testes sem veredito ficam ao lado do status, no mesmo peso: um "Passa" sozinho
  // diria mais do que o calculo diz.
  const unvalidated = result.verdicts.filter((x) => x.status === "nao_validado").length;
  const unassessed = result.verdicts.filter((x) => x.status === "nao_avaliado").length;
  const open = [
    unvalidated > 0 ? `${unvalidated} ${unvalidated === 1 ? "não validado" : "não validados"}` : "",
    unassessed > 0 ? `${unassessed} sem veredito` : "",
  ].filter(Boolean);
  const stale = state.verdictRevision !== state.revision;
  const unreviewed = result.verdicts.some((x) => x.uses_unreviewed_parts);
  const part = v.bottleneck_part_id ? state.parts.find((p) => p.id === v.bottleneck_part_id) : undefined;
  const multiple = v.margin !== null && v.margin >= 2;
  return (
    <section className={`verdict-card ${css}`} data-testid="verdict-card" data-status={v.status} data-test={v.test_id} aria-label="Veredito do projeto">
      <div className="verdict-head">
        <span className={`verdict-status status ${css}`}>
          <Icon size={20} strokeWidth={1.75} aria-hidden />
          <span>{statusLabel(v.status)}</span>
          {judged(v) && open.length > 0 && (
            <span className="verdict-open" data-testid="verdict-card-open">
              · {open.join(", ")}
            </span>
          )}
        </span>
        <span className="verdict-test">{v.title}</span>
      </div>
      <dl className="verdict-facts">
        <div>
          <dt>Margem</dt>
          <dd className="mono" data-testid="verdict-card-margin">
            {marginText(v.margin)}
          </dd>
          {v.margin_p05 !== null && v.margin_p95 !== null && (
            <dd className="small muted mono">
              {marginText(v.margin_p05, multiple)} a {marginText(v.margin_p95, multiple)} em 90%
            </dd>
          )}
        </div>
        <div>
          <dt>Gargalo</dt>
          <dd data-testid="verdict-card-bottleneck" title={part ? part.model : undefined}>
            {part ? part.model : (v.bottleneck_part_id ?? "-")}
          </dd>
          {part && <dd className="small muted mono">{part.id}</dd>}
        </div>
        <div>
          <dt>Testes</dt>
          <dd className="mono" data-testid="verdict-card-count">
            {total - failing} de {total} passam
          </dd>
          <dd className="small">
            <button type="button" className="link" data-testid="verdict-card-all" onClick={() => dispatch({ type: "dock", dock: "verdicts" })}>
              Ver todos
            </button>
          </dd>
        </div>
      </dl>
      {(stale || unreviewed) && (
        <p className="verdict-notes small">
          {stale && <strong className="stale-note">O projeto mudou depois deste cálculo: refaça os vereditos. </strong>}
          {unreviewed && <span className="tag warn">usa peça não revisada</span>}
        </p>
      )}
    </section>
  );
}

function VerdictTable() {
  const { state } = useStore();
  const result = state.verdicts;
  if (!result) {
    return <p className="dock-empty">Preencha a missão e use "Vereditos" para avaliar o projeto.</p>;
  }
  const stale = state.verdictRevision !== state.revision;
  return (
    <div className="dock-scroll">
      <p className="muted small table-note">
        Monte Carlo com {result.samples} amostras{result.discarded ? `, ${result.discarded} descartadas` : ""}.
        {stale && <strong className="stale-note"> O projeto mudou depois deste cálculo: refaça os vereditos.</strong>}
      </p>
      <table className="table" data-testid="verdict-table">
        <thead>
          <tr>
            <th>Teste</th>
            <th>Status</th>
            <th className="n">Margem</th>
            <th className="n">Faixa de 90%</th>
            <th className="n">Passa em</th>
            <th>Gargalo e sugestão</th>
          </tr>
        </thead>
        <tbody>
          {result.verdicts.map((v) => (
            <VerdictRow key={v.test_id} v={v} />
          ))}
        </tbody>
      </table>
    </div>
  );
}

function VerdictRow({ v }: { v: Verdict }) {
  const multiple = v.margin !== null && v.margin >= 2;
  return (
    <tr data-testid="verdict-row" data-test={v.test_id}>
      <td>
        <div>{v.title}</div>
        <div className="muted small">{v.explanation}</div>
        {v.notes.map((note, i) => (
          <div key={i} className="muted small">
            {note}
          </div>
        ))}
        {v.uses_unreviewed_parts && <span className="tag warn">usa peça não revisada</span>}
      </td>
      <td>
        <StatusBadge status={v.status} />
      </td>
      <td className="n">{marginText(v.margin)}</td>
      <td className="n">
        {v.margin_p05 === null || v.margin_p95 === null
          ? "-"
          : `${marginText(v.margin_p05, multiple)} a ${marginText(v.margin_p95, multiple)}`}
      </td>
      <td className="n">{v.pass_fraction === null ? "-" : `${num(v.pass_fraction * 100, 0)}%`}</td>
      <td>
        {v.bottleneck_part_id ? <code>{v.bottleneck_part_id}</code> : <span className="muted">-</span>}
        {v.suggestions.map((s, i) => (
          <div key={i} className="small suggestion">
            Trocar <code>{s.replace_part_id}</code> por <code>{s.with_part_id}</code>: {s.effect} (margem depois{" "}
            {marginText(s.margin_after)}
            {s.cost_delta !== null ? `, custo ${s.cost_delta >= 0 ? "+" : "−"}${num(Math.abs(s.cost_delta), 2)} ${s.currency ?? ""}` : ""})
          </div>
        ))}
      </td>
    </tr>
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
              Os gráficos aparecem aqui quando uma simulação roda: tensão do barramento, correntes, velocidades e
              temperatura, todos no mesmo eixo de tempo.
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
