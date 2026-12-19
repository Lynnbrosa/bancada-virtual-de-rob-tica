// Esboco 2D da oficina: desenhar linha, retangulo, circulo e arco no plano e ver
// as cotas. O desenho e em milimetros no referencial 2D do esboco. Entidade nova
// entra no documento com valores literais ("12.5 mm"); as cotas se editam nos
// campos do painel da direita, que aceitam expressoes com parametros. Quem
// resolve as expressoes e o servidor: enquanto a resposta nao chega, so o que e
// literal aparece. Restricoes geometricas nao existem aqui.

import { useEffect, useMemo, useRef, useState } from "react";
import { entityKind, type Entity, type EntityKind, type FaceRef, type Feature, type ResolvedSketch, type SketchEntity } from "../shop/doc";
import { num, parseLength } from "../units";

type P = [number, number]; // mm

const TOOLS: { id: EntityKind | "selecionar"; label: string; hint: string }[] = [
  { id: "selecionar", label: "Selecionar", hint: "Clique numa entidade para ver os campos dela" },
  { id: "linha", label: "Linha", hint: "Clique o começo e depois cada ponto; Esc termina" },
  { id: "retangulo", label: "Retângulo", hint: "Clique um canto e depois o canto oposto" },
  { id: "circulo", label: "Círculo", hint: "Clique o centro e depois um ponto da borda" },
  { id: "arco", label: "Arco", hint: "Clique o começo, um ponto do meio e o fim" },
];

// Eixos do referencial 2D por plano (tabela do topo de bancada/cad/build.py).
const AXES: Record<string, [string, string]> = {
  XY: ["X", "Y"],
  XZ: ["X", "Z"],
  YZ: ["Y", "Z"],
  "+Z": ["X", "Y"],
  "-Z": ["X", "−Y"],
  "-Y": ["X", "Z"],
  "+Y": ["X", "−Z"],
  "+X": ["Y", "Z"],
  "-X": ["Y", "−Z"],
};

const SNAP = 0.5; // mm
const snap = (v: number) => Math.round(v / SNAP) * SNAP;
const text = (v: number) => `${Math.round(v * 1000) / 1000} mm`;
const pt = (p: P): [string, string] => [text(p[0]), text(p[1])];

function literal(point: unknown): P | null {
  if (!Array.isArray(point) || point.length !== 2) return null;
  const [x, y] = [parseLength(point[0]), parseLength(point[1])];
  return x === null || y === null ? null : [x * 1e3, y * 1e3];
}
const literalLength = (value: unknown) => {
  const v = parseLength(value);
  return v === null ? null : v * 1e3;
};

// Uma entidade em numeros (mm): dos literais do documento ou, quando ha expressao,
// da resposta do servidor para a mesma posicao.
type Drawn =
  | { type: "retangulo"; w: number; h: number; center: P; mode: string }
  | { type: "circulo"; d: number; center: P; mode: string }
  | { type: "linha"; start: P; end: P }
  | { type: "arco"; start: P; through: P; end: P };

const mm = (p: number[]): P => [p[0] * 1e3, p[1] * 1e3];

function fromServer(e: SketchEntity): Drawn {
  if (e.type === "retangulo") return { type: e.type, w: e.w * 1e3, h: e.h * 1e3, center: mm(e.center), mode: e.mode };
  if (e.type === "circulo") return { type: e.type, d: e.d * 1e3, center: mm(e.center), mode: e.mode };
  if (e.type === "linha") return { type: e.type, start: mm(e.start), end: mm(e.end) };
  return { type: e.type, start: mm(e.start), through: mm(e.through), end: mm(e.end) };
}

function fromDocument(entity: Entity): Drawn | null {
  if (entity.retangulo) {
    const r = entity.retangulo;
    const [w, h, c] = [literalLength(r.w), literalLength(r.h), literal(r.center ?? ["0 mm", "0 mm"])];
    return w === null || h === null || !c ? null : { type: "retangulo", w, h, center: c, mode: r.mode ?? "somar" };
  }
  if (entity.circulo) {
    const c = entity.circulo;
    const [d, centre] = [literalLength(c.d), literal(c.center ?? ["0 mm", "0 mm"])];
    return d === null || !centre ? null : { type: "circulo", d, center: centre, mode: c.mode ?? "somar" };
  }
  if (entity.linha) {
    const [a, b] = [literal(entity.linha.start), literal(entity.linha.end)];
    return a && b ? { type: "linha", start: a, end: b } : null;
  }
  if (entity.arco) {
    const [a, t, b] = [literal(entity.arco.start), literal(entity.arco.through), literal(entity.arco.end)];
    return a && t && b ? { type: "arco", start: a, through: t, end: b } : null;
  }
  return null;
}

// Centro e raio do circulo por tres pontos; null quando estao alinhados.
function circleThrough(a: P, b: P, c: P): { centre: P; radius: number } | null {
  const d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]));
  if (Math.abs(d) < 1e-9) return null;
  const [a2, b2, c2] = [a[0] ** 2 + a[1] ** 2, b[0] ** 2 + b[1] ** 2, c[0] ** 2 + c[1] ** 2];
  const x = (a2 * (b[1] - c[1]) + b2 * (c[1] - a[1]) + c2 * (a[1] - b[1])) / d;
  const y = (a2 * (c[0] - b[0]) + b2 * (a[0] - c[0]) + c2 * (b[0] - a[0])) / d;
  return { centre: [x, y], radius: Math.hypot(a[0] - x, a[1] - y) };
}

// Caminho SVG do arco por tres pontos (y da tela e o inverso do y do esboco).
function arcPath(start: P, through: P, end: P): string {
  const circle = circleThrough(start, through, end);
  if (!circle) return `M ${start[0]} ${-start[1]} L ${end[0]} ${-end[1]}`;
  const cross = (through[0] - start[0]) * (end[1] - start[1]) - (through[1] - start[1]) * (end[0] - start[0]);
  const angle = (p: P) => Math.atan2(p[1] - circle.centre[1], p[0] - circle.centre[0]);
  let sweepAngle = angle(end) - angle(start);
  // cross > 0: o ponto do meio fica a esquerda da corda, o arco gira no sentido horario.
  if (cross > 0) while (sweepAngle > 0) sweepAngle -= 2 * Math.PI;
  else while (sweepAngle < 0) sweepAngle += 2 * Math.PI;
  const large = Math.abs(sweepAngle) > Math.PI ? 1 : 0;
  // Com o y invertido na tela, sentido anti-horario do esboco e sweep 0.
  const sweep = cross > 0 ? 1 : 0;
  return `M ${start[0]} ${-start[1]} A ${circle.radius} ${circle.radius} 0 ${large} ${sweep} ${end[0]} ${-end[1]}`;
}

function extent(drawn: (Drawn | null)[]): { min: P; max: P } {
  const xs: number[] = [0];
  const ys: number[] = [0];
  const add = (p: P) => {
    xs.push(p[0]);
    ys.push(p[1]);
  };
  for (const d of drawn) {
    if (!d) continue;
    if (d.type === "retangulo") {
      add([d.center[0] - d.w / 2, d.center[1] - d.h / 2]);
      add([d.center[0] + d.w / 2, d.center[1] + d.h / 2]);
    } else if (d.type === "circulo") {
      add([d.center[0] - d.d / 2, d.center[1] - d.d / 2]);
      add([d.center[0] + d.d / 2, d.center[1] + d.d / 2]);
    } else if (d.type === "linha") {
      add(d.start);
      add(d.end);
    } else {
      add(d.start);
      add(d.through);
      add(d.end);
    }
  }
  return { min: [Math.min(...xs), Math.min(...ys)], max: [Math.max(...xs), Math.max(...ys)] };
}

export function ShopSketch(props: {
  feature: Feature;
  resolved: ResolvedSketch | undefined;
  selected: number | null;
  onSelect: (index: number | null) => void;
  onChange: (feature: Feature, selectEntity: number | null) => void;
}) {
  const { feature } = props;
  const entities = (feature.entities as Entity[]) ?? [];
  const svg = useRef<SVGSVGElement>(null);
  const [tool, setTool] = useState<EntityKind | "selecionar">("selecionar");
  const [pending, setPending] = useState<P[]>([]);
  const [chainStart, setChainStart] = useState<P | null>(null);
  const [cursor, setCursor] = useState<P | null>(null);
  const [zoom, setZoom] = useState(1);

  const drawn = useMemo(() => {
    const server = props.resolved && props.resolved.entities.length === entities.length ? props.resolved.entities : null;
    return entities.map((entity, i) => {
      const local = fromDocument(entity);
      if (local) return local;
      return server && server[i].type === entityKind(entity) ? fromServer(server[i]) : null;
    });
  }, [entities, props.resolved]);
  const waiting = drawn.filter((d) => d === null).length;

  // Enquadramento: o que ha no esboco, com margem; no minimo 40 mm de lado.
  const box = useMemo(() => {
    const { min, max } = extent(drawn);
    const span = Math.max(40, (max[0] - min[0]) * 1.5, (max[1] - min[1]) * 1.5) * zoom;
    return { cx: (min[0] + max[0]) / 2, cy: (min[1] + max[1]) / 2, span };
  }, [drawn, zoom]);
  const viewBox = `${box.cx - box.span / 2} ${-box.cy - box.span / 2} ${box.span} ${box.span}`;
  const fine = box.span <= 160;

  const reset = () => {
    setPending([]);
    setChainStart(null);
  };
  useEffect(reset, [tool, feature.id]);
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") reset();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const toSketch = (event: { clientX: number; clientY: number }): P | null => {
    const matrix = svg.current?.getScreenCTM();
    if (!matrix || !svg.current) return null;
    const point = svg.current.createSVGPoint();
    point.x = event.clientX;
    point.y = event.clientY;
    const local = point.matrixTransform(matrix.inverse());
    return [snap(local.x), snap(-local.y)];
  };

  const append = (added: Entity[]) => {
    const next = [...entities, ...added];
    props.onChange({ ...feature, entities: next }, next.length - 1);
  };

  const click = (event: React.MouseEvent) => {
    const p = toSketch(event);
    if (!p) return;
    if (tool === "selecionar") return props.onSelect(null);
    const points = [...pending, p];
    if (tool === "retangulo" && points.length === 2) {
      const [a, b] = points;
      if (a[0] === b[0] || a[1] === b[1]) return;
      append([
        {
          retangulo: {
            w: text(Math.abs(b[0] - a[0])),
            h: text(Math.abs(b[1] - a[1])),
            center: pt([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]),
            mode: "somar",
          },
        },
      ]);
      return setPending([]);
    }
    if (tool === "circulo" && points.length === 2) {
      const d = Math.round(2 * Math.hypot(points[1][0] - points[0][0], points[1][1] - points[0][1]) * 10) / 10;
      if (d <= 0) return;
      append([{ circulo: { d: text(d), center: pt(points[0]), mode: "somar" } }]);
      return setPending([]);
    }
    if (tool === "linha" && points.length === 2) {
      const [a, b] = points;
      if (a[0] === b[0] && a[1] === b[1]) return;
      append([{ linha: { start: pt(a), end: pt(b) } }]);
      // Clicar de volta no primeiro ponto fecha o contorno e termina.
      const closed = chainStart !== null && b[0] === chainStart[0] && b[1] === chainStart[1];
      if (closed) return reset();
      if (chainStart === null) setChainStart(a);
      return setPending([b]);
    }
    if (tool === "arco" && points.length === 3) {
      const [a, t, b] = points;
      if (!circleThrough(a, t, b)) return setPending([a]);
      append([{ arco: { start: pt(a), through: pt(t), end: pt(b) } }]);
      if (chainStart === null) setChainStart(a);
      return setPending([b]);
    }
    setPending(points);
  };

  const plane = feature.plane as string | FaceRef;
  const axes = AXES[typeof plane === "string" ? plane : plane.direcao] ?? ["u", "v"];
  const stroke = box.span / 400; // espessura de traco em mm para ~1,5 px
  const label = box.span / 56;
  const hint = TOOLS.find((t) => t.id === tool)!.hint;
  const preview: P[] = cursor && pending.length > 0 ? [...pending, cursor] : pending;

  return (
    <div className="sketch" data-testid="shop-sketch">
      <div className="sketch-bar" role="toolbar" aria-label="Ferramentas do esboço">
        {TOOLS.map((t) => (
          <button
            key={t.id}
            type="button"
            className={tool === t.id ? "button active" : "button"}
            aria-pressed={tool === t.id}
            data-testid={`sketch-tool-${t.id}`}
            onClick={() => setTool(t.id)}
          >
            {t.label}
          </button>
        ))}
        <span className="sketch-hint muted">{hint}</span>
        <span className="sketch-zoom">
          <button type="button" className="button" aria-label="Afastar" onClick={() => setZoom((z) => Math.min(8, z * 1.4))}>
            −
          </button>
          <button type="button" className="button" aria-label="Aproximar" onClick={() => setZoom((z) => Math.max(0.2, z / 1.4))}>
            +
          </button>
        </span>
      </div>
      <svg
        ref={svg}
        className={tool === "selecionar" ? "sketch-sheet" : "sketch-sheet drawing"}
        viewBox={viewBox}
        preserveAspectRatio="xMidYMid meet"
        role="img"
        aria-label={`Esboço ${feature.id}: ${entities.length} ${entities.length === 1 ? "entidade" : "entidades"}`}
        data-testid="sketch-sheet"
        onClick={click}
        onMouseMove={(e) => setCursor(toSketch(e))}
        onMouseLeave={() => setCursor(null)}
      >
        <defs>
          <pattern id="sketch-mm" width="1" height="1" patternUnits="userSpaceOnUse">
            <path d="M 1 0 L 0 0 0 1" className="sketch-grid-1" />
          </pattern>
          <pattern id="sketch-cm" width="10" height="10" patternUnits="userSpaceOnUse">
            {fine && <rect width="10" height="10" fill="url(#sketch-mm)" />}
            <path d="M 10 0 L 0 0 0 10" className="sketch-grid-10" />
          </pattern>
        </defs>
        <rect x={box.cx - box.span * 4} y={-box.cy - box.span * 4} width={box.span * 8} height={box.span * 8} fill="url(#sketch-cm)" />
        <line className="sketch-axis" x1={box.cx - box.span * 4} x2={box.cx + box.span * 4} y1={0} y2={0} />
        <line className="sketch-axis" y1={-box.cy - box.span * 4} y2={-box.cy + box.span * 4} x1={0} x2={0} />
        <text className="sketch-axis-label" x={box.cx + box.span / 2 - label * 1.6} y={-label * 0.4} fontSize={label}>
          {axes[0]}
        </text>
        <text className="sketch-axis-label" x={label * 0.4} y={-box.cy - box.span / 2 + label * 1.3} fontSize={label}>
          {axes[1]}
        </text>
        {drawn.map((d, i) => {
          if (!d) return null;
          const cls = `sketch-entity${props.selected === i ? " selected" : ""}${"mode" in d && d.mode === "subtrair" ? " cut" : ""}`;
          const pick = (event: React.MouseEvent) => {
            if (tool !== "selecionar") return;
            event.stopPropagation();
            props.onSelect(i);
          };
          const common = { className: cls, strokeWidth: stroke * (props.selected === i ? 1.8 : 1.2), onClick: pick, "data-testid": `sketch-entity-${i}` };
          if (d.type === "retangulo") {
            const [x, y] = [d.center[0] - d.w / 2, -d.center[1] - d.h / 2];
            return (
              <g key={i}>
                <rect {...common} x={x} y={y} width={d.w} height={d.h} />
                <text className="sketch-cota" fontSize={label} x={d.center[0]} y={y + d.h + label * 1.3} textAnchor="middle">
                  {num(d.w, 2)}
                </text>
                <text className="sketch-cota" fontSize={label} x={x - label * 0.5} y={-d.center[1] + label * 0.35} textAnchor="end">
                  {num(d.h, 2)}
                </text>
              </g>
            );
          }
          if (d.type === "circulo") {
            return (
              <g key={i}>
                <circle {...common} cx={d.center[0]} cy={-d.center[1]} r={d.d / 2} />
                <text className="sketch-cota" fontSize={label} x={d.center[0]} y={-d.center[1] - d.d / 2 - label * 0.5} textAnchor="middle">
                  ⌀ {num(d.d, 2)}
                </text>
              </g>
            );
          }
          if (d.type === "linha") {
            const length = Math.hypot(d.end[0] - d.start[0], d.end[1] - d.start[1]);
            // A cota fica ao lado do meio da linha, do lado de fora do traco.
            const nx = (d.end[1] - d.start[1]) / (length || 1);
            const ny = -(d.end[0] - d.start[0]) / (length || 1);
            return (
              <g key={i}>
                <line {...common} x1={d.start[0]} y1={-d.start[1]} x2={d.end[0]} y2={-d.end[1]} />
                <text
                  className="sketch-cota"
                  fontSize={label}
                  x={(d.start[0] + d.end[0]) / 2 + nx * label * 0.8}
                  y={-(d.start[1] + d.end[1]) / 2 - ny * label * 0.8 + label * 0.35}
                  textAnchor={nx > 0.3 ? "start" : nx < -0.3 ? "end" : "middle"}
                >
                  {num(length, 2)}
                </text>
              </g>
            );
          }
          const circle = circleThrough(d.start, d.through, d.end);
          return (
            <g key={i}>
              <path {...common} d={arcPath(d.start, d.through, d.end)} />
              {circle && (
                <text className="sketch-cota" fontSize={label} x={d.through[0] + label * 0.4} y={-d.through[1] - label * 0.4}>
                  R {num(circle.radius, 2)}
                </text>
              )}
            </g>
          );
        })}
        {/* O que esta sendo desenhado agora. */}
        {tool === "retangulo" && preview.length === 2 && (
          <rect
            className="sketch-preview"
            strokeWidth={stroke}
            x={Math.min(preview[0][0], preview[1][0])}
            y={-Math.max(preview[0][1], preview[1][1])}
            width={Math.abs(preview[1][0] - preview[0][0])}
            height={Math.abs(preview[1][1] - preview[0][1])}
          />
        )}
        {tool === "circulo" && preview.length === 2 && (
          <circle
            className="sketch-preview"
            strokeWidth={stroke}
            cx={preview[0][0]}
            cy={-preview[0][1]}
            r={Math.hypot(preview[1][0] - preview[0][0], preview[1][1] - preview[0][1])}
          />
        )}
        {(tool === "linha" || tool === "arco") && preview.length >= 2 && (
          <polyline className="sketch-preview" strokeWidth={stroke} points={preview.map((p) => `${p[0]},${-p[1]}`).join(" ")} />
        )}
        {pending.map((p, i) => (
          <circle key={i} className="sketch-point" cx={p[0]} cy={-p[1]} r={stroke * 2.2} />
        ))}
      </svg>
      <div className="sketch-foot small muted">
        <span>Grade de 1 mm, traço forte a cada 10 mm; o clique prende a cada 0,5 mm.</span>
        {typeof plane !== "string" && <span>Origem no centro da face {plane.direcao} de {plane.face_de}.</span>}
        {waiting > 0 && (
          <span data-testid="sketch-waiting">
            {waiting === 1 ? "1 entidade com expressão espera" : `${waiting} entidades com expressão esperam`} a peça ser construída para aparecer.
          </span>
        )}
        <span className="mono sketch-cursor" data-testid="sketch-cursor">
          {cursor ? `${num(cursor[0], 1)} ; ${num(cursor[1], 1)} mm` : ""}
        </span>
      </div>
    </div>
  );
}
