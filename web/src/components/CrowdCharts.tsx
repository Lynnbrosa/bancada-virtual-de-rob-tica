// Graficos da multidao, no padrao visual de Charts.tsx: a distancia no tempo e a
// chance de subir conforme a inclinacao. As distancias e os limites de cada copia sao
// os do servidor; aqui so se conta e se desenha.

import { useEffect, useMemo, useRef, useState, type RefObject } from "react";
import { crowd, crowdFrameIndex, crowdLastTime, useCrowd, useCrowdCursor } from "../crowd";
import type { CrowdStart } from "../types";
import { num } from "../units";

const HEIGHT = 128;
const PAD = { left: 38, right: 10, top: 10, bottom: 20 };
const SAFE = 0.95;
const MAX_SLOPE = 60;

function ticks(min: number, max: number, count: number): number[] {
  const raw = (max - min) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((v) => v >= raw) ?? raw;
  const out: number[] = [];
  for (let v = Math.ceil(min / step); v * step <= max + step * 1e-9; v++) out.push(v * step);
  return out;
}

function useWidth(): [RefObject<HTMLDivElement | null>, number] {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(240);
  useEffect(() => {
    if (!ref.current) return;
    const observer = new ResizeObserver(([entry]) => setWidth(Math.max(160, Math.floor(entry.contentRect.width))));
    observer.observe(ref.current);
    return () => observer.disconnect();
  }, []);
  return [ref, width];
}

// Distancia no tempo: a faixa vai do pior ao melhor robo, a linha e a mediana.
export function DistanceChart({ start }: { start: CrowdStart }) {
  const s = useCrowd();
  const t = useCrowdCursor();
  const [ref, width] = useWidth();
  const tMax = Math.max(start.duration, crowdLastTime(), 1e-3);
  const count = s.frames.length;
  const plot = useMemo(() => {
    let max = start.goal * 1.15;
    let min = 0;
    for (const [low, , high] of s.spread) {
      max = Math.max(max, high);
      min = Math.min(min, low);
    }
    const x = (v: number) => PAD.left + (v / tMax) * (width - PAD.left - PAD.right);
    const y = (v: number) => PAD.top + (1 - (v - min) / (max - min)) * (HEIGHT - PAD.top - PAD.bottom);
    const stride = Math.max(1, Math.ceil(count / 300));
    const picked: number[] = [];
    for (let i = 0; i < count; i += stride) picked.push(i);
    if (count && picked[picked.length - 1] !== count - 1) picked.push(count - 1);
    const line = (k: number, list: number[]) => list.map((i) => `${x(s.times[i]).toFixed(1)},${y(s.spread[i][k]).toFixed(1)}`).join("L");
    const band = count > 1 ? `M${line(2, picked)}L${line(0, [...picked].reverse())}Z` : "";
    return { x, y, min, max, band, median: count > 1 ? `M${line(1, picked)}` : "" };
    // `count` entra nas dependencias: as listas crescem no mesmo array.
  }, [s.spread, s.times, count, width, tMax, start.goal]);
  const now = s.spread[crowdFrameIndex()];
  const cx = plot.x(Math.min(t, tMax));
  const seek = (e: React.PointerEvent<SVGSVGElement>) => {
    if (e.buttons !== 1) return;
    const box = e.currentTarget.getBoundingClientRect();
    crowd.seek(((e.clientX - box.left - PAD.left) / (width - PAD.left - PAD.right)) * tMax);
  };
  const marks = ticks(0, tMax, 4);
  // Marcas a menos de 14 px uma da outra ficariam encavaladas.
  const levels = ticks(plot.min, plot.max, 3).filter((v, i, all) => i === 0 || plot.y(all[i - 1]) - plot.y(v) >= 14);
  return (
    <figure className="chart" data-testid="crowd-chart">
      <figcaption>
        <span className="chart-title">
          Distância percorrida <span className="muted">m</span>
        </span>
        {now && <span className="chart-value">mediana {num(now[1], 2)}</span>}
      </figcaption>
      <div ref={ref} className="chart-plot">
        <svg width={width} height={HEIGHT} role="img" aria-label="Distância percorrida no tempo: do pior ao melhor robô, com a mediana" onPointerDown={seek} onPointerMove={seek}>
          {levels.map((v) => (
            <g key={v}>
              <line className="grid" x1={PAD.left} x2={width - PAD.right} y1={plot.y(v)} y2={plot.y(v)} />
              <text className="axis" x={PAD.left - 6} y={plot.y(v) + 3.5} textAnchor="end">
                {num(v, plot.max - plot.min > 6 ? 0 : 1)}
              </text>
            </g>
          ))}
          {marks.map((v, i) => (
            <text key={v} className="axis" x={plot.x(v)} y={HEIGHT - 4} textAnchor={i === 0 ? "start" : i === marks.length - 1 ? "end" : "middle"}>
              {num(v, 1)}
              {i === marks.length - 1 ? " s" : ""}
            </text>
          ))}
          <path className="crowd-band" d={plot.band} />
          <path className="series" d={plot.median} style={{ stroke: "var(--series)" }} />
          <line className="crowd-goal-line" x1={PAD.left} x2={width - PAD.right} y1={plot.y(start.goal)} y2={plot.y(start.goal)} />
          <text className="cursor-value" x={PAD.left + 4} y={plot.y(start.goal) - 5}>
            meta
          </text>
          <line className="cursor-line" x1={cx} x2={cx} y1={PAD.top} y2={HEIGHT - PAD.bottom} />
          {now && <circle className="cursor-dot" cx={cx} cy={plot.y(now[1])} r={3.5} style={{ fill: "var(--series)" }} />}
        </svg>
      </div>
      <p className="muted small">Faixa: do pior ao melhor robô.</p>
    </figure>
  );
}

// Fracao das copias sorteadas que ainda sobe em cada inclinacao, pela conta analitica,
// com um ponto no que a simulacao deu na inclinacao corrida.
export function SlopeCurve({ start, counts, limits }: { start: CrowdStart; counts: Record<string, number>; limits: number[] }) {
  const [ref, width] = useWidth();
  // Sem o mundo 0, que e o nominal.
  const sorted = useMemo(() => limits.slice(1).filter(Number.isFinite).sort((a, b) => a - b), [limits]);
  const x = (v: number) => PAD.left + (Math.min(v, MAX_SLOPE) / MAX_SLOPE) * (width - PAD.left - PAD.right);
  const y = (v: number) => PAD.top + (1 - v) * (HEIGHT - PAD.top - PAD.bottom);
  const path = useMemo(() => {
    let d = "";
    let below = 0;
    for (let a = 0; a <= MAX_SLOPE; a += 0.5) {
      while (below < sorted.length && sorted[below] <= a) below += 1;
      d += `${d ? "L" : "M"}${x(a).toFixed(1)},${y(1 - below / Math.max(1, sorted.length)).toFixed(1)}`;
    }
    return d;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sorted, width]);
  if (sorted.length === 0) return null;
  // Maior inclinacao com pelo menos 95% das copias no limite ou abaixo dele.
  const safe = sorted[Math.floor((1 - SAFE) * sorted.length + 1e-9)];
  // Subiu na simulacao: chegou a meta ou ainda subia quando o tempo acabou.
  const climbed = ((counts["1"] ?? 0) + (counts["6"] ?? 0)) / Math.max(1, start.worlds - 1);
  const right = start.angle_deg > MAX_SLOPE * 0.6;
  return (
    <figure className="chart" data-testid="crowd-curve">
      <figcaption>
        <span className="chart-title">Chance de subir</span>
        <span className="crowd-safe" data-testid="crowd-safe-angle" data-value={safe}>
          {safe > 0 ? (
            <>
              Conte com até <strong>{num(Math.floor(safe), 0)}°</strong>
            </>
          ) : (
            "Nem no plano 95% das cópias andam"
          )}
        </span>
      </figcaption>
      <div ref={ref} className="chart-plot">
        <svg width={width} height={HEIGHT} role="img" aria-label="Fração das cópias que sobe em cada inclinação, de 0 a 60 graus">
          {[0, 0.5, 1].map((v) => (
            <g key={v}>
              <line className="grid" x1={PAD.left} x2={width - PAD.right} y1={y(v)} y2={y(v)} />
              <text className="axis" x={PAD.left - 6} y={y(v) + 3.5} textAnchor="end">
                {v * 100}%
              </text>
            </g>
          ))}
          {[0, 15, 30, 45, 60].map((v) => (
            <text key={v} className="axis" x={x(v)} y={HEIGHT - 4} textAnchor={v === 0 ? "start" : v === MAX_SLOPE ? "end" : "middle"}>
              {v}°
            </text>
          ))}
          {safe > 0 && <line className="crowd-goal-line" x1={x(safe)} x2={x(safe)} y1={y(1)} y2={y(0)} />}
          <path className="series" d={path} style={{ stroke: "var(--series)" }} />
          <circle className="cursor-dot" cx={x(start.angle_deg)} cy={y(climbed)} r={4.5} style={{ fill: "var(--crowd-1)" }} />
          <text className="cursor-value" x={x(start.angle_deg) + (right ? -9 : 9)} y={Math.max(PAD.top + 10, y(climbed) + 4)} textAnchor={right ? "end" : "start"}>
            simulado {num(climbed * 100, 0)}%
          </text>
        </svg>
      </div>
      <p className="muted small">
        Até aí 95% sobem{Number.isFinite(limits[0]) ? `; o robô nominal vai até ${num(limits[0], 1)}°` : ""}. Só a subida: não considera bateria nem temperatura.
      </p>
    </figure>
  );
}
