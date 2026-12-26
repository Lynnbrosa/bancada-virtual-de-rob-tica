// Aba Multidao: o comando, a cena 3D com a contagem ao vivo, a linha do tempo e o
// resultado. Todos os numeros vem do servidor (crowd.ts); aqui so texto e desenho.

import { Pause, Play, Square, Users, X } from "lucide-react";
import { useEffect, useState } from "react";
import {
  ARRIVED,
  CLIMBING,
  crowd,
  crowdFinished,
  crowdLastTime,
  crowdOffset,
  NOMINAL,
  TIPPED,
  useCrowd,
  useCrowdCursor,
  useCrowdFrameIndex,
} from "../crowd";
import { useStore } from "../state/store";
import type { CrowdStart, Json, Part } from "../types";
import { num, parseAngle } from "../units";
import { parameterLabel, signed } from "../verdictText";
import { DistanceChart, SlopeCurve } from "./CrowdCharts";
import { CrowdView } from "./CrowdView";
import { ErrorList, ICON, IconButton } from "./ui";

const WORLDS = [64, 256, 1024, 2048];
const MAX_ANGLE = 45;
const OUTCOMES: { code: number; many: string; one: string }[] = [
  { code: 1, many: "chegaram", one: "chegou" },
  { code: 2, many: "patinaram", one: "patinou" },
  { code: 3, many: "tombaram", one: "tombou" },
  { code: 4, many: "sem força", one: "ficou sem força" },
  { code: 5, many: "desligaram", one: "desligou" },
  { code: 6, many: "lentos", one: "lento: subia, mas não deu tempo" },
];
const color = (code: number) => `var(--crowd-${code})`;

// Porcentagem inteira, sem arredondar "quase todos" para 100% nem "quase nenhum" para 0%.
function percent(share: number): string {
  const whole = Math.round(share * 100);
  const rough = (whole === 100 && share < 1) || (whole === 0 && share > 0);
  return `${num(share * 100, rough ? 1 : 0)}%`;
}

const ownerLabel = (owner: string, parts: Part[]) =>
  owner === "cenario" ? "cenário" : (parts.find((p) => p.id === owner)?.model ?? owner);

const plain = (value: number) => String(value).replace(".", ",");
const numeric = (text: string) => Number(text.trim().replace(",", "."));

// Campo numerico que so vale ao sair ou no Enter; fora da faixa, volta ao que era.
function NumberField(props: { label: string; unit: string; value: number; min: number; max: number; testId: string; onCommit: (v: number) => void }) {
  const [draft, setDraft] = useState(plain(props.value));
  useEffect(() => setDraft(plain(props.value)), [props.value]);
  const commit = () => {
    const v = numeric(draft);
    if (draft.trim() !== "" && Number.isFinite(v) && v >= props.min && v <= props.max) props.onCommit(v);
    else setDraft(plain(props.value));
  };
  return (
    <label className="crowd-field">
      <span className="row-label">
        {props.label} ({props.unit})
      </span>
      <input
        className="input mono"
        inputMode="decimal"
        value={draft}
        title={`De ${plain(props.min)} a ${plain(props.max)} ${props.unit}`}
        data-testid={props.testId}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => e.key === "Enter" && commit()}
      />
    </label>
  );
}

function Command({ angle }: { angle: number }) {
  const s = useCrowd();
  const { state } = useStore();
  const doc = state.doc!;
  const busy = s.status === "connecting" || s.status === "preparing" || s.status === "running";
  return (
    <div className="crowd-command">
      <label className="crowd-field">
        <span className="row-label">Cópias</span>
        <select className="input" value={s.settings.worlds} data-testid="crowd-worlds" onChange={(e) => crowd.configure({ worlds: Number(e.target.value) })}>
          {WORLDS.map((n) => (
            <option key={n} value={n}>
              {n}
            </option>
          ))}
        </select>
      </label>
      <label className="crowd-field wide">
        <span className="row-label">
          Inclinação <strong className="mono">{num(angle, 1)}°</strong>
        </span>
        <input
          type="range"
          className="scrubber"
          min={0}
          max={MAX_ANGLE}
          step={0.5}
          value={angle}
          data-testid="crowd-angle"
          onChange={(e) => crowd.configure({ angle: Number(e.target.value) })}
        />
      </label>
      <NumberField label="Meta" unit="m" value={s.settings.goal} min={0.1} max={10} testId="crowd-goal" onCommit={(goal) => crowd.configure({ goal })} />
      <NumberField label="Duração" unit="s" value={s.settings.duration} min={1.5} max={15} testId="crowd-duration" onCommit={(duration) => crowd.configure({ duration })} />
      {busy ? (
        <button type="button" className="button" data-testid="crowd-stop" onClick={() => crowd.stop()}>
          <Square {...ICON} aria-hidden /> Parar
        </button>
      ) : (
        <button
          type="button"
          className="button primary"
          disabled={doc.robot.bodies.length === 0}
          data-testid="crowd-start"
          onClick={() => crowd.start(doc, state.revision, angle)}
        >
          <Users {...ICON} aria-hidden /> Soltar a multidão
        </button>
      )}
    </div>
  );
}

// Contagem do quadro mostrado, sem o robo nominal. Terminada a corrida, os desfechos.
function LiveCount({ start }: { start: CrowdStart }) {
  const s = useCrowd();
  const index = useCrowdFrameIndex();
  const frame = s.frames[index];
  const counts = new Array<number>(7).fill(0);
  const finished = crowdFinished();
  const from = crowdOffset("situation");
  if (finished) for (let w = 1; w < start.worlds; w++) counts[s.end!.outcomes[w]] += 1;
  else if (frame) for (let w = 1; w < start.worlds; w++) counts[frame[from + w]] += 1;
  else counts[CLIMBING] = start.worlds - 1;
  const rows = finished
    ? OUTCOMES.filter((o) => counts[o.code] > 0).map((o) => ({ code: o.code, label: o.many }))
    : [
        { code: CLIMBING, label: "subindo" },
        { code: ARRIVED, label: "chegaram" },
        { code: TIPPED, label: "tombaram" },
      ];
  // Quem escorregou metros para baixo saiu da vista: sem avisar, a cena pareceria melhor
  // do que o resultado.
  const slid = (s.spread[index]?.[0] ?? 0) < -2;
  return (
    <>
      <ul className="crowd-live" data-testid="crowd-live">
        {rows.map((row) => (
          <li key={row.code} data-testid={`crowd-live-${row.code}`} data-value={counts[row.code]}>
            <i className="swatch" style={{ background: color(row.code) }} />
            <strong>{counts[row.code]}</strong> {row.label}
          </li>
        ))}
      </ul>
      {slid && <p className="crowd-slid">Quem escorregou desceu a rampa. Afaste com a roda do mouse para ver.</p>}
    </>
  );
}

function Selected({ start }: { start: CrowdStart }) {
  const s = useCrowd();
  const { state } = useStore();
  const index = useCrowdFrameIndex();
  const world = s.selected;
  if (world === null)
    return (
      <div className="crowd-card quiet">
        <span>Clique num robô para ver o sorteio dele.</span>
        <button type="button" className="button quiet" data-testid="crowd-nominal" onClick={() => crowd.select(NOMINAL)}>
          Ver o nominal
        </button>
      </div>
    );
  const frame = s.frames[index];
  const finished = crowdFinished();
  const code = finished ? s.end!.outcomes[world] : frame ? frame[crowdOffset("situation") + world] : CLIMBING;
  const arrival = finished ? s.end!.arrival[world] : null;
  const label = code === CLIMBING ? "subindo" : (OUTCOMES.find((o) => o.code === code)?.one ?? "");
  const factors = start.factors[world] ?? [];
  const far = start.parameters
    .map((p, i) => ({ ...p, off: (factors[i] ?? 1) - 1 }))
    .filter((p) => Math.abs(p.off) >= 0.005)
    .sort((a, b) => Math.abs(b.off) - Math.abs(a.off))
    .slice(0, 4);
  return (
    <div className="crowd-card" data-testid="crowd-selected" data-world={world} data-outcome={code}>
      <header>
        <h2>{world === NOMINAL ? "Robô nominal" : `Robô ${world}`}</h2>
        <IconButton label="Fechar" onClick={() => crowd.select(null)}>
          <X {...ICON} />
        </IconButton>
      </header>
      <p className="crowd-state">
        <i className="swatch" style={{ background: color(code) }} />
        {label}
        {typeof arrival === "number" ? ` em ${num(arrival, 1)} s` : ""}
      </p>
      {frame && (
        <dl>
          <dt>Distância</dt>
          <dd className="mono">{num(frame[crowdOffset("distance") + world], 2)} m</dd>
          <dt>Corrente</dt>
          <dd className="mono">{num(frame[crowdOffset("current") + world], 1)} A</dd>
        </dl>
      )}
      {world === NOMINAL ? (
        <p className="muted small">Todas as peças no valor da ficha. Fica fora das contagens.</p>
      ) : (
        <>
          <h3>Mais longe do valor da ficha</h3>
          <ul className="crowd-off">
            {far.map((p) => (
              <li key={`${p.owner}.${p.field}`}>
                <span title={ownerLabel(p.owner, state.parts)}>{parameterLabel(p.field)}</span>
                <span className="mono">{signed(p.off * 100, 0)}%</span>
              </li>
            ))}
          </ul>
        </>
      )}
    </div>
  );
}

function CrowdTimeline() {
  const s = useCrowd();
  const t = useCrowdCursor();
  const last = crowdLastTime();
  // Durante a corrida o fim da barra ja e a duracao pedida.
  const end = s.status === "running" ? Math.max(last, s.start?.duration ?? 0) : last;
  return (
    <div className="timeline">
      <IconButton label={s.playing ? "Pausar" : t >= last ? "Repetir" : "Reproduzir"} testId="crowd-play" onClick={() => (s.playing ? crowd.pause() : crowd.play())}>
        {s.playing ? <Pause {...ICON} /> : <Play {...ICON} />}
      </IconButton>
      <input
        type="range"
        className="scrubber"
        aria-label="Tempo da corrida"
        min={0}
        max={end || 1}
        step={0.001}
        value={Math.min(t, end || 1)}
        data-testid="crowd-scrubber"
        onChange={(e) => crowd.seek(Number(e.target.value))}
      />
      <span className="timeline-time mono" data-testid="crowd-time">
        {num(t, 2)} / {num(end, 2)} s
      </span>
    </div>
  );
}

function Result({ start }: { start: CrowdStart }) {
  const s = useCrowd();
  const { state } = useStore();
  const end = s.end;
  if (!end || !s.revealed) {
    return (
      <div className="crowd-result">
        <section>
          <p className="crowd-wait">
            {end
              ? `Cálculo pronto em ${num(end.elapsed, 1)} s. A corrida passa em tempo real e o resultado vem no fim.`
              : s.status === "running"
                ? "Correndo. O resultado vem no fim da corrida."
                : "Corrida interrompida: sem resultado. Os quadros que chegaram continuam na linha do tempo."}
          </p>
          {end && (
            <button type="button" className="button" data-testid="crowd-reveal" onClick={() => crowd.reveal()}>
              Ver o resultado já
            </button>
          )}
        </section>
        <DistanceChart start={start} />
      </div>
    );
  }
  const drawn = start.worlds - 1;
  const curve = end.analytic?.limits_deg;
  return (
    <div className={curve ? "crowd-result four" : "crowd-result three"}>
      <section>
        <p className="crowd-share" data-testid="crowd-share" data-value={end.share}>
          <strong>{percent(end.share)}</strong> chegaram
        </p>
        <p className="muted">
          {end.counts["1"] ?? 0} de {drawn}. Com 95% de confiança, entre {percent(end.interval[0])} e {percent(end.interval[1])}.
        </p>
        <ul className="crowd-bars">
          {OUTCOMES.map((o) => {
            const n = end.counts[String(o.code)] ?? 0;
            return (
              <li key={o.code} className={n === 0 ? "zero" : ""} data-testid={`crowd-count-${o.code}`} data-value={n}>
                <span>{o.many}</span>
                <span className="crowd-track">
                  <i style={{ width: `${(100 * n) / Math.max(1, drawn)}%`, background: color(o.code) }} />
                </span>
                <span className="mono">{n}</span>
              </li>
            );
          })}
        </ul>
      </section>
      <section>
        <h2>O que decidiu</h2>
        <div data-testid="crowd-causes" data-count={end.causes.length}>
          {end.causes.length === 0 ? (
            <p className="muted">
              {end.share === 0 || end.share === 1
                ? "Todas tiveram o mesmo fim: não há o que comparar."
                : `Nenhuma tolerância se destacou do acaso com ${drawn} cópias.`}
            </p>
          ) : (
            <ul className="crowd-causes">
              {end.causes.slice(0, 4).map((c) => (
                <li key={`${c.owner}.${c.field}`} data-owner={c.owner} data-field={c.field}>
                  <span>
                    {parameterLabel(c.field)} <span className="muted small">{ownerLabel(c.owner, state.parts)}</span>
                  </span>
                  <span className="crowd-track" title={`Força ${num(c.strength, 2)}, de 0 a 1`}>
                    <i style={{ width: `${Math.max(0, Math.min(1, c.strength)) * 100}%` }} />
                  </span>
                </li>
              ))}
            </ul>
          )}
        </div>
        {end.analytic && (
          <p className="crowd-analytic" data-testid="crowd-analytic" data-value={end.analytic.agreement}>
            A conta no papel concorda em <strong>{percent(end.analytic.agreement)}</strong> dos robôs. Ela previa {percent(end.analytic.share)} subindo.
          </p>
        )}
        <p className="crowd-analytic">
          <strong>{num(end.speedup, 0)} vezes</strong> mais rápido que o tempo real: {drawn} cópias e o nominal, {num(start.duration, 1)} s cada, em{" "}
          {num(end.elapsed, 1)} s {start.device === "GPU" ? "na placa de vídeo" : "no processador"}.
        </p>
      </section>
      {curve && <SlopeCurve start={start} counts={end.counts} limits={curve} />}
      <DistanceChart start={start} />
      {end.notes.length > 0 && (
        <ul className="crowd-notes" data-testid="crowd-notes">
          {end.notes.map((note, i) => (
            <li key={i}>{note}</li>
          ))}
        </ul>
      )}
    </div>
  );
}

export function Crowd() {
  const s = useCrowd();
  const { state } = useStore();
  const doc = state.doc!;
  const world = (doc.scenario.world ?? {}) as Json;
  const scenarioAngle = world.type === "ramp" ? ((parseAngle(world.angle) ?? 0) * 180) / Math.PI : 0;
  const angle = s.settings.angle ?? Math.max(0, Math.min(MAX_ANGLE, scenarioAngle));
  const progress = s.progress;
  return (
    <div className="crowd" role="tabpanel" aria-label="Multidão" data-testid="crowd" data-status={s.status} data-frames={s.frames.length} data-playing={s.playing}>
      <Command angle={angle} />
      <div className="crowd-stage">
        {s.start && s.status !== "error" ? (
          <>
            <CrowdView start={s.start} run={s.run} />
            <div className="crowd-over left">
              <LiveCount start={s.start} />
              {s.revision !== state.revision && (
                <p className="crowd-stale" data-testid="crowd-stale">
                  O projeto mudou depois desta corrida: o resultado é do robô anterior.
                </p>
              )}
            </div>
            <div className="crowd-over right">
              <Selected start={s.start} />
            </div>
            <p className="crowd-alone">Cada robô está sozinho na própria física. Lado a lado só na tela: por isso um atravessa o outro.</p>
          </>
        ) : (
          <div className="crowd-message">
            {s.status === "error" ? (
              <div className="crowd-problem">
                <h2>A multidão não saiu</h2>
                <ErrorList errors={s.errors} testId="crowd-error" />
              </div>
            ) : s.status === "connecting" || s.status === "preparing" ? (
              <div className="crowd-prepare" role="status" data-testid="crowd-progress" data-done={progress?.done ?? 0} data-total={progress?.total ?? s.settings.worlds}>
                <p>
                  {!progress
                    ? "Conferindo o robô"
                    : progress.total === 0
                      ? "Esperando a corrida anterior terminar"
                      : `Sorteando peças: ${progress.done} de ${progress.total}`}
                </p>
                <span className="crowd-track">
                  <i style={{ width: `${progress ? (100 * progress.done) / Math.max(1, progress.total) : 0}%` }} />
                </span>
              </div>
            ) : doc.robot.bodies.length === 0 ? (
              <p>Este projeto ainda não tem robô. Monte um na Vista 3D para soltar a multidão.</p>
            ) : (
              <div className="crowd-intro">
                <h1>Um robô sobe. E mil cópias dele?</h1>
                <p>
                  Nenhuma peça sai da fábrica igual à ficha. Aqui, cada cópia do seu robô recebe um sorteio dentro da tolerância de
                  cada peça e do atrito, e todas sobem a rampa ao mesmo tempo, com os motores no máximo.
                </p>
              </div>
            )}
          </div>
        )}
      </div>
      {s.start && s.frames.length > 0 && s.status !== "error" && (
        <>
          <CrowdTimeline />
          <Result start={s.start} />
        </>
      )}
    </div>
  );
}
