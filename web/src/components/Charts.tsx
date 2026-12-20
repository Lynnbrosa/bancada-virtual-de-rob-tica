// Graficos da simulacao, em SVG, todos no mesmo eixo de tempo e com a mesma
// linha de cursor. Passar o ponteiro ou clicar num grafico move o cursor, e a
// vista 3D acompanha. Os valores sao os que o servidor mandou; aqui so se desenha.

import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { frameAtCursor, lastTime, sim, useCursor, useSim } from "../sim";
import type { Frame } from "../types";
import { useStore } from "../state/store";
import { num } from "../units";

interface ChartDef {
  id: string;
  title: string;
  unit: string;
  perMotor: boolean;
  values: (frame: Frame) => (number | null)[];
  empty?: string;
}

const KELVIN = 273.15;
const CHARTS: ChartDef[] = [
  { id: "bus_voltage", title: "Tensão do barramento", unit: "V", perMotor: false, values: (f) => [f.bus_voltage] },
  { id: "battery_current", title: "Corrente da bateria", unit: "A", perMotor: false, values: (f) => [f.battery_current] },
  { id: "motor_current", title: "Corrente por motor", unit: "A", perMotor: true, values: (f) => f.motor_current },
  { id: "motor_speed", title: "Velocidade por motor", unit: "rad/s", perMotor: true, values: (f) => f.motor_speed },
  {
    id: "winding_temperature",
    title: "Temperatura do enrolamento",
    unit: "°C",
    perMotor: true,
    // O servidor manda em kelvin; aqui so muda a escala de leitura.
    values: (f) => f.winding_temperature.map((v) => (v === null ? null : v - KELVIN)),
    empty: "sem dados térmicos do motor",
  },
  { id: "uphill_velocity", title: "Velocidade na subida", unit: "m/s", perMotor: false, values: (f) => [f.uphill_velocity] },
];

const HEIGHT = 124;
const PAD = { left: 40, right: 8, top: 8, bottom: 20 };
const MAX_POINTS = 600;
const SLOTS = 6;

// Passo "redondo" para as marcas do eixo.
function ticks(min: number, max: number, count: number): number[] {
  if (!(max > min)) return [min];
  const raw = (max - min) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw;
  const out: number[] = [];
  for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}

function useWidth(): [React.RefObject<HTMLDivElement | null>, number] {
  const ref = useRef<HTMLDivElement | null>(null);
  const [width, setWidth] = useState(320);
  useEffect(() => {
    if (!ref.current) return;
    const observer = new ResizeObserver(([entry]) => setWidth(Math.max(160, Math.floor(entry.contentRect.width))));
    observer.observe(ref.current);
    return () => observer.disconnect();
  }, []);
  return [ref, width];
}

interface Plot {
  paths: string[];
  yTicks: { y: number; label: string }[];
  hasData: boolean;
  // Faixa do eixo vertical, para por o ponto do cursor na mesma escala das linhas.
  min: number;
  max: number;
}

function buildPlot(def: ChartDef, frames: Frame[], width: number, tMax: number): Plot {
  const w = width - PAD.left - PAD.right;
  const h = HEIGHT - PAD.top - PAD.bottom;
  const stride = Math.max(1, Math.ceil(frames.length / MAX_POINTS));
  const picked: Frame[] = [];
  for (let i = 0; i < frames.length; i += stride) picked.push(frames[i]);
  if (frames.length && picked[picked.length - 1] !== frames[frames.length - 1]) picked.push(frames[frames.length - 1]);
  const rows = picked.map((f) => def.values(f));
  let min = Infinity;
  let max = -Infinity;
  for (const row of rows) for (const v of row) if (v !== null) (min = Math.min(min, v)), (max = Math.max(max, v));
  if (min === Infinity) return { paths: [], yTicks: [], hasData: false, min: 0, max: 1 };
  if (max - min < 1e-9) (min -= 0.5), (max += 0.5);
  const pad = (max - min) * 0.08;
  min -= pad;
  max += pad;
  const x = (t: number) => PAD.left + (t / tMax) * w;
  const y = (v: number) => PAD.top + (1 - (v - min) / (max - min)) * h;
  const count = rows[0]?.length ?? 0;
  const paths: string[] = [];
  for (let s = 0; s < count; s++) {
    let d = "";
    let pen = false;
    rows.forEach((row, i) => {
      const v = row[s];
      if (v === null || v === undefined) {
        pen = false;
        return;
      }
      d += `${pen ? "L" : "M"}${x(picked[i].t).toFixed(1)},${y(v).toFixed(1)}`;
      pen = true;
    });
    paths.push(d);
  }
  // Casas decimais pelo passo das marcas: marcas vizinhas nunca saem com o mesmo texto.
  const marks = ticks(min, max, 3);
  const step = marks.length > 1 ? marks[1] - marks[0] : 1;
  const digits = Math.max(0, Math.min(4, Math.ceil(-Math.log10(step) - 1e-9)));
  const yTicks = marks.map((v) => ({ y: y(v), label: num(v, digits) }));
  return { paths, yTicks, hasData: true, min, max };
}

const seriesColor = (i: number) => (i < SLOTS ? `var(--cat-${i + 1})` : "var(--text3)");

// Cursor de tempo: a linha vertical e, em cada serie, um ponto no valor do quadro
// mostrado (o mesmo quadro da vista 3D). Com uma serie so, o valor vai escrito ao
// lado do ponto; com varias, os valores ficam na legenda.
function CursorMark({ def, plot, width, tMax }: { def: ChartDef; plot: Plot; width: number; tMax: number }) {
  const t = useCursor();
  const x = PAD.left + (Math.min(t, tMax) / tMax) * (width - PAD.left - PAD.right);
  const frame = frameAtCursor();
  const values = frame ? def.values(frame) : [];
  const h = HEIGHT - PAD.top - PAD.bottom;
  const y = (v: number) => PAD.top + (1 - (v - plot.min) / (plot.max - plot.min)) * h;
  const single = !def.perMotor && values.length > 0 && values[0] !== null ? values[0] : null;
  const flip = x > width - PAD.right - 72;
  return (
    <g>
      <line
        className="cursor-line"
        data-testid="chart-cursor"
        data-x={x.toFixed(2)}
        x1={x}
        x2={x}
        y1={PAD.top}
        y2={HEIGHT - PAD.bottom}
      />
      {values.map((v, i) =>
        v === null || v === undefined ? null : (
          <circle
            key={i}
            className="cursor-dot"
            data-testid="chart-cursor-dot"
            cx={x}
            cy={y(v)}
            r={3.5}
            style={{ fill: def.perMotor ? seriesColor(i) : "var(--series)" }}
          />
        ),
      )}
      {single !== null && (
        <text
          className="cursor-value"
          data-testid="chart-cursor-value"
          x={flip ? x - 8 : x + 8}
          y={y(single) - 8 < PAD.top + 10 ? y(single) + 16 : y(single) - 8}
          textAnchor={flip ? "end" : "start"}
        >
          {num(single)} {def.unit}
        </text>
      )}
    </g>
  );
}

// Valores no instante do cursor: a leitura exata, sem depender da cor da linha.
function Readout({ def, names }: { def: ChartDef; names: string[] }) {
  useCursor();
  const frame = frameAtCursor();
  const values = frame ? def.values(frame) : [];
  if (!def.perMotor) {
    return (
      <span className="chart-value" data-testid={`chart-value-${def.id}`}>
        {values.length && values[0] !== null ? `${num(values[0])} ${def.unit}` : "-"}
      </span>
    );
  }
  return (
    <ul className="legend">
      {names.map((name, i) => (
        <li key={name}>
          <i className="swatch line" style={{ background: seriesColor(i) }} />
          <span className="legend-name">{name}</span>
          <span className="chart-value">{values[i] === null || values[i] === undefined ? "-" : num(values[i])}</span>
        </li>
      ))}
    </ul>
  );
}

const Chart = memo(function Chart(props: {
  def: ChartDef;
  frames: Frame[];
  count: number;
  tMax: number;
  names: string[];
  onSeek: () => void;
}) {
  const { def, frames, tMax } = props;
  const [ref, width] = useWidth();
  // `count` entra nas dependencias: a lista de quadros cresce no mesmo array.
  const plot = useMemo(() => buildPlot(def, frames, width, tMax), [def, frames, props.count, width, tMax]);
  const w = width - PAD.left - PAD.right;
  const seek = (event: React.PointerEvent<SVGSVGElement>) => {
    if (!frames.length) return;
    const box = event.currentTarget.getBoundingClientRect();
    props.onSeek();
    sim.seek(((event.clientX - box.left - PAD.left) / w) * tMax);
  };
  const xTicks = ticks(0, tMax, 4);
  return (
    <figure className="chart" data-testid={`chart-${def.id}`} data-has-data={plot.hasData}>
      <figcaption>
        <span className="chart-title">
          {def.title} <span className="muted">{def.unit}</span>
        </span>
        {plot.hasData && !def.perMotor && <Readout def={def} names={props.names} />}
      </figcaption>
      <div ref={ref} className="chart-plot">
        {!plot.hasData ? (
          <p className="chart-empty" style={{ height: HEIGHT }}>
            {frames.length ? (def.empty ?? "sem dados") : "sem simulação"}
          </p>
        ) : (
          <svg width={width} height={HEIGHT} role="img" aria-label={`${def.title} ao longo do tempo`} onPointerMove={seek} onPointerDown={seek}>
            {plot.yTicks.map((tick, i) => (
              <g key={i}>
                <line className="grid" x1={PAD.left} x2={width - PAD.right} y1={tick.y} y2={tick.y} />
                <text className="axis" x={PAD.left - 6} y={tick.y + 3.5} textAnchor="end">
                  {tick.label}
                </text>
              </g>
            ))}
            {xTicks.map((t, i) => (
              <text key={i} className="axis" x={PAD.left + (t / tMax) * w} y={HEIGHT - 4} textAnchor={i === 0 ? "start" : "middle"}>
                {num(t, tMax >= 10 ? 0 : 1)}
                {i === xTicks.length - 1 ? " s" : ""}
              </text>
            ))}
            {plot.paths.map((d, i) => (
              <path key={i} className="series" d={d} style={{ stroke: def.perMotor ? seriesColor(i) : "var(--series)" }} data-testid="chart-series" />
            ))}
            <CursorMark def={def} plot={plot} width={width} tMax={tMax} />
          </svg>
        )}
      </div>
      {plot.hasData && def.perMotor && <Readout def={def} names={props.names} />}
    </figure>
  );
});

export function Charts() {
  const s = useSim();
  const { state, dispatch } = useStore();
  const view = useRef(state.view);
  view.current = state.view;
  // Mexer no cursor leva a vista 3D para a simulacao.
  const onSeek = useCallback(() => {
    if (view.current !== "sim") dispatch({ type: "view", view: "sim" });
  }, [dispatch]);
  // Durante a corrida o eixo ja mostra a duracao pedida; depois, o que foi simulado.
  const running = s.status === "running" || s.status === "connecting";
  const tMax = Math.max(running ? s.duration : lastTime(), 1e-3);
  return (
    <div className="charts" data-testid="charts" data-frames={s.frames.length}>
      {CHARTS.map((def) => (
        <Chart key={def.id} def={def} frames={s.frames} count={s.frames.length} tMax={tMax} names={s.motors} onSeek={onSeek} />
      ))}
    </div>
  );
}
