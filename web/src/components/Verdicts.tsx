// Vereditos: o cartao do teste que decide o projeto e a tabela de todos os testes.
// Nenhum numero novo: capacidade, exigencia, margem, faixa e o que mexe na margem
// vem da resposta do servidor.

import { Check, Minus, TriangleAlert, X } from "lucide-react";
import { useStore } from "../state/store";
import type { Doc, Verdict } from "../types";
import { marginText, num } from "../units";
import {
  amount,
  decisive,
  isCeiling,
  judged,
  marginSentence,
  missingRequirement,
  parameterLabel,
  sides,
  signed,
  sorted,
  STATUS_CSS,
} from "../verdictText";
import { reveal } from "./reveal";
import { StatusBadge, statusLabel } from "./ui";
import { Waiting } from "./Waiting";

const SCALE_MAX = 2; // a regua vai ate duas vezes o exigido; alem disso, uma seta
const TOP_DRIVERS = 3;

const at = (ratio: number) => `${(Math.min(Math.max(ratio, 0), SCALE_MAX) / SCALE_MAX) * 100}%`;

// Regua da margem: o traco do meio e o exigido, o ponto e o disponivel e a faixa e o
// intervalo de 90% do Monte Carlo. A esquerda do traco, nao passa.
function MarginScale({ v, labels = false }: { v: Verdict; labels?: boolean }) {
  if (v.margin === null) return null;
  const ratio = v.margin + 1;
  const low = v.margin_p05 === null ? null : v.margin_p05 + 1;
  const high = v.margin_p95 === null ? null : v.margin_p95 + 1;
  const beyond = ratio > SCALE_MAX;
  const { capacity, demand } = sides(v);
  const multiple = v.margin >= 2;
  const range =
    v.margin_p05 !== null && v.margin_p95 !== null
      ? `; em 90% das amostras, de ${marginText(v.margin_p05, multiple)} a ${marginText(v.margin_p95, multiple)}`
      : "";
  const text = `${capacity} ${amount(v.capacity, v.unit)}, ${demand.toLowerCase()} ${amount(v.demand, v.unit)}, margem ${marginText(v.margin)}${range}`;
  return (
    <div
      className={labels ? "scale labelled" : "scale"}
      role="img"
      aria-label={text}
      title={text}
      data-testid="margin-scale"
      data-ratio={ratio.toFixed(4)}
    >
      <div className="scale-track">
        {low !== null && high !== null && low < SCALE_MAX && (
          <i className="scale-band" style={{ left: at(low), right: `calc(100% - ${at(high)})` }} />
        )}
        <i className="scale-need" />
        {beyond ? (
          <i className={`scale-beyond ${STATUS_CSS[v.status]}`} />
        ) : (
          <i className={`scale-dot ${STATUS_CSS[v.status]}`} style={{ left: at(ratio) }} />
        )}
      </div>
      {labels && (
        <div className="scale-labels small muted" aria-hidden>
          <span>não passa</span>
          <span>{isCeiling(v) ? "no teto" : "exigido"}</span>
          <span>{beyond ? `${num(ratio, 1)}×, fora da régua` : "2×"}</span>
        </div>
      )}
    </div>
  );
}

// O que mais mexe na margem, com o efeito que o servidor calculou para +1%.
function Drivers({ v }: { v: Verdict }) {
  const { state } = useStore();
  if (!v.drivers || !judged(v)) return null;
  if (v.drivers.length === 0) {
    return (
      <p className="small muted">
        Nenhum dado de peça nem o atrito move esta margem de forma relevante: ela sai das cotas e massas do robô e do que
        a missão pede.
      </p>
    );
  }
  return (
    <ul className="drivers small" data-testid="verdict-drivers">
      {v.drivers.slice(0, TOP_DRIVERS).map((d) => {
        const part = state.parts.find((p) => p.id === d.owner);
        return (
          <li key={`${d.owner}.${d.parameter}`}>
            <span>
              {parameterLabel(d.parameter)}
              <span className="muted"> · {d.owner === "cenario" ? "cenário" : (part?.model ?? d.owner)}</span>
            </span>
            <span className="mono">+1% dá {signed(d.elasticity, 2)}%</span>
          </li>
        );
      })}
    </ul>
  );
}

function Suggestions({ v }: { v: Verdict }) {
  const { state } = useStore();
  const model = (id: string) => state.parts.find((p) => p.id === id)?.model ?? id;
  if (v.suggestions.length === 0) {
    if (v.status !== "nao_passa" && v.status !== "passa_com_margem_baixa") return null;
    return (
      <p className="small muted" data-testid="verdict-no-swap">
        {v.bottleneck_part_id
          ? "A biblioteca não tem outra peça que melhore esta margem."
          : "Nenhuma peça sozinha limita este teste, então não há troca de peça a sugerir."}
      </p>
    );
  }
  return (
    <ul>
      {v.suggestions.map((s, i) => (
        <li key={i} className="small suggestion">
          Trocar <span title={s.replace_part_id}>{model(s.replace_part_id)}</span> por{" "}
          <span title={s.with_part_id}>{model(s.with_part_id)}</span>: {s.effect} (margem depois {marginText(s.margin_after)}
          {s.cost_delta !== null ? `, custo ${signed(s.cost_delta, 2)} ${s.currency ?? ""}` : ""})
        </li>
      ))}
    </ul>
  );
}

function Pair({ v }: { v: Verdict }) {
  const { capacity, demand } = sides(v);
  if (v.capacity === null && v.demand === null) return <span className="muted">-</span>;
  return (
    <dl className="pair-facts">
      {v.capacity !== null && (
        <div>
          <dt>{capacity}</dt>
          <dd className="mono">{amount(v.capacity, v.unit)}</dd>
        </div>
      )}
      {v.demand !== null && (
        <div>
          <dt>{demand}</dt>
          <dd className="mono">{amount(v.demand, v.unit)}</dd>
        </div>
      )}
    </dl>
  );
}

// Testes que so esperam um requisito da missao.
function MissingRequirements({ verdicts, doc }: { verdicts: Verdict[]; doc: Doc }) {
  const waiting = verdicts.flatMap((v) => missingRequirement(v, doc) ?? []);
  if (waiting.length === 0) return null;
  return (
    <p className="small verdict-missing" data-testid="verdict-missing">
      {waiting.length === 1 ? "1 teste está sem veredito" : `${waiting.length} testes estão sem veredito`} porque a missão
      não diz o que pede.{" "}
      <button type="button" className="link" data-testid="verdict-missing-go" onClick={() => reveal(`mission-${waiting[0].key}`)}>
        Preencher a missão
      </button>
    </p>
  );
}

// O teste decisivo em destaque (regra em verdictText.ts). `full`: na aba Vereditos,
// com a explicacao e o que mudar; sem isso, a versao curta acima dos graficos.
export function VerdictCard({ full = false }: { full?: boolean }) {
  const { state, dispatch } = useStore();
  const result = state.verdicts;
  const v = result ? decisive(result.verdicts) : null;
  if (!result || !v || !state.doc) return null;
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
    <section
      className={`verdict-card ${css}`}
      data-testid="verdict-card"
      data-status={v.status}
      data-test={v.test_id}
      aria-label="Veredito do projeto"
    >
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
        {judged(v) && (
          <span className="verdict-test">
            {v.status === "nao_passa" ? "Pior teste" : "Teste com a menor folga"}: <strong>{v.title}</strong>
          </span>
        )}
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
            {part ? part.model : (v.bottleneck_part_id ?? "Nenhuma peça")}
          </dd>
          {part && <dd className="small muted mono">{part.id}</dd>}
        </div>
        <div>
          <dt>Testes</dt>
          <dd className="mono" data-testid="verdict-card-count">
            {total - failing} de {total} passam
          </dd>
          {!full && (
            <dd className="small">
              <button
                type="button"
                className="link"
                data-testid="verdict-card-all"
                onClick={() => dispatch({ type: "dock", dock: "verdicts" })}
              >
                Ver todos
              </button>
            </dd>
          )}
        </div>
      </dl>
      {v.margin !== null && (
        <div className="verdict-reading">
          <p data-testid="verdict-sentence">
            {marginSentence(v)}{" "}
            <span className="muted">
              {sides(v).capacity} <span className="mono">{amount(v.capacity, v.unit)}</span>, {sides(v).demand.toLowerCase()}{" "}
              <span className="mono">{amount(v.demand, v.unit)}</span>.
            </span>
          </p>
          <MarginScale v={v} labels />
        </div>
      )}
      {full && judged(v) && (
        <div className="verdict-why">
          <div>
            <h3>Por quê</h3>
            <p>{v.explanation}</p>
          </div>
          <div>
            <h3>O que mais mexe nesta margem</h3>
            <Drivers v={v} />
            <Suggestions v={v} />
          </div>
        </div>
      )}
      <div className="verdict-notes small">
        {stale && <strong className="stale-note">O projeto mudou depois deste cálculo: refaça os vereditos. </strong>}
        {!stale && <MissingRequirements verdicts={result.verdicts} doc={state.doc} />}
        {unreviewed && <span className="tag warn">usa peça não revisada</span>}
      </div>
    </section>
  );
}

export function VerdictTable() {
  const { state } = useStore();
  const result = state.verdicts;
  const running = state.verdictBusy && (
    <Waiting title="Calculando os vereditos" since={state.verdictSince} testId="verdict-progress">
      <p className="small muted">
        Cada amostra do Monte Carlo refaz os testes com as tolerâncias das peças sorteadas. Menos amostras terminam antes
        e deixam a faixa de 90% menos precisa.
      </p>
    </Waiting>
  );
  if (!result) {
    if (running) return running;
    return (
      <div className="dock-empty" data-testid="verdict-empty">
        <p>
          Cada teste compara o que o robô tem com o que a missão pede e diz se passa, com que margem e qual peça limita.
          Preencha a missão na coluna da direita e calcule.
        </p>
        <button type="button" className="button" onClick={() => reveal("verdict-run")}>
          Ir para a missão
        </button>
      </div>
    );
  }
  const { decided, open } = sorted(result.verdicts);
  return (
    <div className="dock-scroll">
      {running}
      <VerdictCard full />
      <table className="table verdicts" data-testid="verdict-table">
        <thead>
          <tr>
            <th>Teste</th>
            <th>Resultado</th>
            <th className="n">Margem</th>
            <th>Comparação</th>
          </tr>
        </thead>
        {decided.length > 0 && (
          <tbody>
            {decided.map((v) => (
              <VerdictRow key={v.test_id} v={v} />
            ))}
          </tbody>
        )}
        {open.length > 0 && (
          <tbody>
            <tr className="group">
              <th colSpan={4} scope="rowgroup">
                Sem veredito <span className="count">{open.length}</span>
              </th>
            </tr>
            {open.map((v) => (
              <VerdictRow key={v.test_id} v={v} />
            ))}
          </tbody>
        )}
      </table>
      <p className="muted small table-note">
        Monte Carlo com {result.samples} amostras{result.discarded ? `, ${result.discarded} descartadas` : ""}. Margem é
        o disponível dividido pelo exigido, menos 1. Na régua, o traço é o exigido (no custo e no peso, o teto da missão) e a faixa cobre 90% das amostras.
      </p>
    </div>
  );
}

function VerdictRow({ v }: { v: Verdict }) {
  const { state } = useStore();
  const multiple = v.margin !== null && v.margin >= 2;
  const part = state.parts.find((p) => p.id === v.bottleneck_part_id);
  const missing = state.doc && state.verdictRevision === state.revision ? missingRequirement(v, state.doc) : null;
  return (
    <tr data-testid="verdict-row" data-test={v.test_id}>
      <td>
        <div className="verdict-title">{v.title}</div>
        <div className="small verdict-explanation">{v.explanation}</div>
        {v.notes.map((note, i) => (
          <div key={i} className="muted small">
            {note}
          </div>
        ))}
        {v.bottleneck_part_id && (
          <div className="small">
            <span className="muted">Gargalo: </span>
            <span title={v.bottleneck_part_id}>{part?.model ?? v.bottleneck_part_id}</span>
          </div>
        )}
        <Suggestions v={v} />
        {missing && (
          <button type="button" className="link small" data-testid="verdict-fill" onClick={() => reveal(`mission-${missing.key}`)}>
            Preencher "{missing.label}" na missão
          </button>
        )}
      </td>
      <td>
        <StatusBadge status={v.status} />
      </td>
      <td className="n">{marginText(v.margin)}</td>
      <td className="verdict-compare">
        <MarginScale v={v} />
        <Pair v={v} />
        {v.margin_p05 !== null && v.margin_p95 !== null && (
          <div className="muted small">
            {marginText(v.margin_p05, multiple)} a {marginText(v.margin_p95, multiple)} em 90%
            {v.pass_fraction !== null && `, passa em ${num(v.pass_fraction * 100, 0)}% das amostras`}
          </div>
        )}
      </td>
    </tr>
  );
}
