// Vista eletrica: cada montagem e um bloco com seus pinos, agrupados por
// terminal; os fios do documento sao desenhados entre os pinos. Clicar num pino e
// depois em outro cria o fio. Os fios daqui SAO os do documento: tudo passa pelas
// mesmas operacoes (ops.ts), entao desfazer, refazer e a arvore veem a mesma coisa.
//
// A posicao dos blocos e so da interface: fica no localStorage, por nome de robo,
// e nunca entra no documento. Os achados vem do servidor (POST /api/wiring, pedido
// em App.tsx a cada mudanca); aqui nao ha regra eletrica nenhuma.

import { TriangleAlert, X } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { categorySlot, directionLabel, endNames, hasPins, roleLabel } from "../categories";
import { addWireOp } from "../state/ops";
import { useStore } from "../state/store";
import type { Finding, Mount, Part, PinInfo, Robot } from "../types";
import { voltageRange } from "../units";
import { ErrorList, ICON } from "./ui";

// Medidas do desenho, em pixels. A posicao de cada pino sai destas contas, nao de
// medir a tela: e o que deixa o fio chegar no pino sem depender do navegador.
const BLOCK_W = 212;
const HEAD_H = 48;
const NOTE_H = 24;
const GROUP_H = 20;
const PIN_H = 40;
const FOOT_H = 8;
const COLUMN_GAP = 72;
const ROW_GAP = 20;
const MARGIN = 24;
const PORT = 4; // distancia do conector para fora da borda do bloco
const GRID = 4;
const SMALL_ICON = { size: 12, strokeWidth: 2 } as const;

type Severity = "erro" | "aviso";
type XY = [number, number];

interface PinRow {
  end: string;
  name: string;
  pin: PinInfo | null;
  y: number;
}

interface Block {
  mount: Mount;
  part: Part | undefined;
  checked: boolean;
  groups: { label: string; y: number }[];
  pins: PinRow[];
  height: number;
}

// Linhas do bloco: um grupo por terminal, na ordem em que a peca declara os pinos.
// Peca sem pinos mostra os terminais da categoria. Ponta escrita num fio que nao e
// pino nem terminal conhecido aparece tambem, num grupo a parte: nada do que esta
// no documento fica escondido.
function buildBlock(robot: Robot, mount: Mount, part: Part | undefined): Block {
  const checked = hasPins(part);
  const groups: Block["groups"] = [];
  const pins: PinRow[] = [];
  let y = HEAD_H + (checked ? 0 : NOTE_H);
  const add = (label: string, rows: { name: string; pin: PinInfo | null }[]) => {
    if (rows.length === 0) return;
    groups.push({ label, y });
    y += GROUP_H;
    for (const row of rows) {
      pins.push({ end: `${mount.name}.${row.name}`, name: row.name, pin: row.pin, y });
      y += PIN_H;
    }
  };
  const known = new Set<string>();
  if (checked) {
    const declared = part!.geometry!.pins;
    const terminals: string[] = [];
    for (const pin of declared) {
      const terminal = pin.terminal ?? "";
      if (!terminals.includes(terminal)) terminals.push(terminal);
      known.add(pin.name);
    }
    for (const terminal of terminals) {
      add(
        terminal || "sem terminal",
        declared.filter((p) => (p.terminal ?? "") === terminal).map((pin) => ({ name: pin.name, pin })),
      );
    }
  } else {
    const names = endNames(part);
    names.forEach((name) => known.add(name));
    add("terminais", names.map((name) => ({ name, pin: null })));
  }
  const extra: string[] = [];
  for (const wire of robot.wires ?? []) {
    for (const end of [wire.a, wire.b]) {
      const [owner, ...rest] = end.split(".");
      const name = rest.join(".");
      if (owner === mount.name && !known.has(name) && !extra.includes(name)) extra.push(name);
    }
  }
  add(checked ? "fora dos pinos da peça" : "outras pontas", extra.map((name) => ({ name, pin: null })));
  return { mount, part, checked, groups, pins, height: y + FOOT_H };
}

// Coluna de partida: fontes a esquerda, quem comanda no meio, o resto a direita.
const SOURCES = ["battery", "voltage_regulator"];
const CONTROL = ["motor_driver", "esc", "microcontroller", "single_board_computer"];
const columnOf = (category: string) => (SOURCES.includes(category) ? 0 : CONTROL.includes(category) ? 1 : 2);

function autoLayout(blocks: Block[]): Record<string, XY> {
  const out: Record<string, XY> = {};
  const next = [MARGIN, MARGIN, MARGIN];
  for (const block of blocks) {
    const column = columnOf(block.part?.category ?? "");
    out[block.mount.name] = [MARGIN + column * (BLOCK_W + COLUMN_GAP), next[column]];
    next[column] += block.height + ROW_GAP;
  }
  return out;
}

const storageKey = (robot: string) => `bancada.eletrica.${robot}`;

function readStored(robot: string): Record<string, XY> {
  try {
    const parsed = JSON.parse(localStorage.getItem(storageKey(robot)) ?? "{}");
    const out: Record<string, XY> = {};
    for (const [name, value] of Object.entries(parsed ?? {})) {
      if (Array.isArray(value) && value.length === 2 && value.every((v) => typeof v === "number" && Number.isFinite(v))) {
        out[name] = [value[0], value[1]];
      }
    }
    return out;
  } catch {
    return {};
  }
}

function writeStored(robot: string, positions: Record<string, XY>): void {
  try {
    if (Object.keys(positions).length === 0) localStorage.removeItem(storageKey(robot));
    else localStorage.setItem(storageKey(robot), JSON.stringify(positions));
  } catch {
    // Sem armazenamento (modo privado, cota cheia): a posicao vale so nesta sessao.
  }
}

// O que fazer diante de cada erro. A regra e a mensagem vem do servidor; aqui so o
// passo seguinte. "ligacao" fica de fora: a mensagem dela ja diz o que mudar.
const NEXT_STEP: Record<string, string> = {
  pino_obrigatorio: "Falta um fio neste pino. Clique aqui para achá-lo na vista e ligue-o ao pino de destino.",
  polaridade: "Remova este fio e ligue positivo com positivo e terra com terra.",
  saida_em_saida: "Duas saídas não podem dividir a mesma rede. Remova um dos fios e ligue cada saída a uma entrada.",
  tensao: "Remova o fio e use uma fonte dentro da faixa que o pino aceita, escrita ao lado do nome dele.",
};

const worst = (a: Severity | undefined, b: Severity): Severity => (a === "erro" || b === "erro" ? "erro" : "aviso");

function SeverityMark({ severity }: { severity: Severity }) {
  return severity === "erro" ? <X {...SMALL_ICON} aria-hidden /> : <TriangleAlert {...SMALL_ICON} aria-hidden />;
}

export function Electrical() {
  const { state, dispatch } = useStore();
  const robot = state.doc!.robot;
  const sel = state.selection;
  const [pending, setPending] = useState<string | null>(null);
  const [refusal, setRefusal] = useState("");
  const [stored, setStored] = useState<Record<string, XY>>(() => readStored(robot.name));
  const [dragging, setDragging] = useState<{ name: string; at: XY } | null>(null);
  const grab = useRef<{ name: string; pointer: XY; origin: XY; moved: boolean } | null>(null);
  const pinButtons = useRef(new Map<string, HTMLButtonElement>());

  useEffect(() => setStored(readStored(robot.name)), [robot.name]);
  // Um pino pendente que sumiu (montagem removida, desfazer) deixa de estar pendente.
  useEffect(() => {
    if (pending && !(robot.mounts ?? []).some((m) => m.name === pending.split(".")[0])) setPending(null);
  }, [robot, pending]);

  const blocks = useMemo(
    () => (robot.mounts ?? []).map((m) => buildBlock(robot, m, state.parts.find((p) => p.id === m.part))),
    [robot, state.parts],
  );
  const auto = useMemo(() => autoLayout(blocks), [blocks]);
  const positionOf = (name: string): XY =>
    dragging?.name === name ? dragging.at : (stored[name] ?? auto[name] ?? [MARGIN, MARGIN]);

  // Achados por pino e por fio. So valem para a revisao que o servidor conferiu.
  const wiring = state.wiring;
  const fresh = state.wiringRevision === state.revision;
  const findings: Finding[] = wiring?.findings ?? [];
  const pinSeverity = new Map<string, Severity>();
  const wireSeverity = new Map<string, Severity>();
  for (const f of findings) {
    for (const pin of f.pins) pinSeverity.set(pin, worst(pinSeverity.get(pin), f.severity));
    for (const wire of f.wires) wireSeverity.set(wire, worst(wireSeverity.get(wire), f.severity));
  }
  const missing = new Set(findings.filter((f) => f.rule === "pino_obrigatorio").flatMap((f) => f.pins));
  const errorCount = findings.filter((f) => f.severity === "erro").length;
  const warningCount = findings.length - errorCount;

  const anchors = new Map<string, { block: string; y: number }>();
  for (const block of blocks) {
    const [, by] = positionOf(block.mount.name);
    for (const row of block.pins) anchors.set(row.end, { block: block.mount.name, y: by + row.y + PIN_H / 2 });
  }

  const wires = robot.wires ?? [];
  const selectedWire = sel?.kind === "wire" ? wires.find((w) => w.id === sel.name) : undefined;

  const removeWire = (id: string) =>
    dispatch({ type: "edit", label: `remover fio ${id}`, ops: [{ op: "remove", entity: "wire", name: id }] });

  const clickPin = (end: string) => {
    setRefusal("");
    if (pending === null) return setPending(end);
    if (pending === end) return setPending(null);
    const same = wires.find((w) => (w.a === pending && w.b === end) || (w.a === end && w.b === pending));
    if (same) {
      setRefusal(`Já existe um fio entre ${pending} e ${end} (${same.id}).`);
      setPending(null);
      return;
    }
    const { op, id } = addWireOp(robot, pending, end);
    dispatch({ type: "edit", label: `ligar ${pending} a ${end}`, ops: [op], select: { kind: "wire", name: id } });
    setPending(null);
  };

  const move = (name: string, at: XY, save: boolean) => {
    const snapped: XY = [Math.max(GRID, Math.round(at[0] / GRID) * GRID), Math.max(GRID, Math.round(at[1] / GRID) * GRID)];
    if (!save) return setDragging({ name, at: snapped });
    const next = { ...stored, [name]: snapped };
    setDragging(null);
    setStored(next);
    writeStored(robot.name, next);
  };

  const resetLayout = () => {
    setStored({});
    writeStored(robot.name, {});
  };

  const showFinding = (finding: Finding) => {
    if (finding.wires.length > 0) dispatch({ type: "select", selection: { kind: "wire", name: finding.wires[0] } });
    const button = finding.pins.map((pin) => pinButtons.current.get(pin)).find((b) => b);
    if (button) {
      button.scrollIntoView({ block: "nearest", inline: "nearest" });
      button.focus();
    }
  };

  let width = 0;
  let height = 0;
  for (const block of blocks) {
    const [x, y] = positionOf(block.mount.name);
    width = Math.max(width, x + BLOCK_W + MARGIN + 48);
    height = Math.max(height, y + block.height + MARGIN);
  }

  const hint = pending
    ? `Ligando ${pending}: escolha o outro pino. Esc cancela.`
    : refusal ||
      (selectedWire
        ? `Fio ${selectedWire.id}: ${selectedWire.a} com ${selectedWire.b}.`
        : "Clique num pino e depois em outro para criar um fio.");

  return (
    <div
      className="electrical"
      data-testid="electrical"
      role="tabpanel"
      aria-label="Vista elétrica"
      onKeyDown={(e) => {
        const tag = (e.target as HTMLElement).tagName;
        if (e.key === "Escape" && pending) {
          setPending(null);
          e.stopPropagation();
        } else if ((e.key === "Delete" || e.key === "Backspace") && selectedWire && tag !== "INPUT" && tag !== "SELECT") {
          removeWire(selectedWire.id);
          e.preventDefault();
        }
      }}
    >
      <div className="electrical-bar">
        <p className={pending ? "electrical-hint pending" : "electrical-hint"} aria-live="polite" data-testid="electrical-hint">
          {hint}
        </p>
        <button
          type="button"
          className="button"
          disabled={!selectedWire}
          data-testid="wire-remove"
          onClick={() => selectedWire && removeWire(selectedWire.id)}
        >
          Remover fio
        </button>
        <button
          type="button"
          className="button"
          disabled={Object.keys(stored).length === 0}
          data-testid="layout-reset"
          onClick={resetLayout}
        >
          Reorganizar blocos
        </button>
      </div>

      <div className="electrical-canvas">
        {blocks.length === 0 ? (
          <p className="viewport-message">
            Este robô ainda não tem peças montadas. Monte peças pelo catálogo, na vista 3D, e elas aparecem aqui como
            blocos.
          </p>
        ) : (
          <div className="electrical-sheet" style={{ width, height }}>
            <svg className="wires" width={width} height={height} aria-label="Fios">
              {wires.map((wire) => {
                const a = anchors.get(wire.a);
                const b = anchors.get(wire.b);
                if (!a || !b) return null; // ponta sem bloco: o achado "ligacao" diz qual
                const [xa] = positionOf(a.block);
                const [xb] = positionOf(b.block);
                // Blocos lado a lado: o fio sai pelas bordas que se olham. Na mesma
                // coluna (ou no mesmo bloco): sai e volta pela direita.
                const apart = Math.abs(xa - xb) >= BLOCK_W;
                const sideA = !apart || xb > xa ? 1 : -1;
                const sideB = !apart ? 1 : -sideA;
                const ax = xa + (sideA > 0 ? BLOCK_W + PORT : -PORT);
                const bx = xb + (sideB > 0 ? BLOCK_W + PORT : -PORT);
                const reach = apart ? Math.max(28, Math.min(120, Math.abs(bx - ax) / 2)) : 44;
                const d = `M ${ax} ${a.y} C ${ax + sideA * reach} ${a.y}, ${bx + sideB * reach} ${b.y}, ${bx} ${b.y}`;
                const severity = fresh ? wireSeverity.get(wire.id) : undefined;
                const selected = selectedWire?.id === wire.id;
                return (
                  <g
                    key={wire.id}
                    className={`wire-group${selected ? " selected" : ""}${severity ? ` ${severity}` : ""}`}
                    role="button"
                    tabIndex={0}
                    aria-pressed={selected}
                    aria-label={`Fio ${wire.id}: ${wire.a} com ${wire.b}${severity ? `, com ${severity}` : ""}`}
                    data-testid={`wire-${wire.id}`}
                    data-severity={severity ?? "nenhum"}
                    data-a={wire.a}
                    data-b={wire.b}
                    onClick={() => dispatch({ type: "select", selection: { kind: "wire", name: wire.id } })}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        dispatch({ type: "select", selection: { kind: "wire", name: wire.id } });
                        e.preventDefault();
                      }
                    }}
                  >
                    <path className="wire-hit" d={d} />
                    <path className="wire" d={d} />
                    <circle className="wire-end" cx={ax} cy={a.y} r={3} />
                    <circle className="wire-end" cx={bx} cy={b.y} r={3} />
                  </g>
                );
              })}
            </svg>

            {blocks.map((block) => {
              const name = block.mount.name;
              const [x, y] = positionOf(name);
              const chosen = sel?.kind === "mount" && sel.name === name;
              return (
                <section
                  key={name}
                  className={`block${chosen ? " selected" : ""}${dragging?.name === name ? " dragging" : ""}`}
                  style={{ left: x, top: y, width: BLOCK_W, height: block.height }}
                  data-testid={`block-${name}`}
                  data-checked={block.checked}
                  data-x={x}
                  data-y={y}
                  aria-label={`Bloco ${name}`}
                >
                  <div
                    className="block-head"
                    style={{ height: HEAD_H }}
                    tabIndex={0}
                    role="button"
                    aria-label={`${name}, ${block.part?.model ?? block.mount.part}. Setas movem o bloco; Enter seleciona a montagem.`}
                    data-testid={`block-head-${name}`}
                    onPointerDown={(e) => {
                      if (e.button !== 0) return;
                      grab.current = { name, pointer: [e.clientX, e.clientY], origin: [x, y], moved: false };
                      e.currentTarget.setPointerCapture(e.pointerId);
                    }}
                    onPointerMove={(e) => {
                      const g = grab.current;
                      if (!g || g.name !== name) return;
                      const dx = e.clientX - g.pointer[0];
                      const dy = e.clientY - g.pointer[1];
                      if (!g.moved && Math.hypot(dx, dy) < 4) return;
                      g.moved = true;
                      move(name, [g.origin[0] + dx, g.origin[1] + dy], false);
                    }}
                    onPointerUp={(e) => {
                      const g = grab.current;
                      grab.current = null;
                      if (!g || g.name !== name) return;
                      if (g.moved) move(name, [g.origin[0] + e.clientX - g.pointer[0], g.origin[1] + e.clientY - g.pointer[1]], true);
                      else dispatch({ type: "select", selection: { kind: "mount", name } });
                    }}
                    onPointerCancel={() => {
                      grab.current = null;
                      setDragging(null);
                    }}
                    onKeyDown={(e) => {
                      const step = e.shiftKey ? 64 : 16;
                      const delta: Record<string, XY> = {
                        ArrowLeft: [-step, 0],
                        ArrowRight: [step, 0],
                        ArrowUp: [0, -step],
                        ArrowDown: [0, step],
                      };
                      if (delta[e.key]) {
                        move(name, [x + delta[e.key][0], y + delta[e.key][1]], true);
                        e.preventDefault();
                      } else if (e.key === "Enter" || e.key === " ") {
                        dispatch({ type: "select", selection: { kind: "mount", name } });
                        e.preventDefault();
                      }
                    }}
                  >
                    <span className="block-name">
                      <i className="swatch" style={{ background: `var(--cat-${categorySlot(block.part?.category ?? "")})` }} />
                      {name}
                    </span>
                    <span className="block-part" title={block.part?.model ?? block.mount.part}>
                      {block.part?.model ?? `${block.mount.part} (fora da biblioteca)`}
                    </span>
                  </div>
                  {!block.checked && (
                    <p className="block-note" style={{ top: HEAD_H, height: NOTE_H }}>
                      sem pinos: não checada
                    </p>
                  )}
                  {block.groups.map((group) => (
                    <h3 key={`${group.label}-${group.y}`} className="block-group" style={{ top: group.y, height: GROUP_H }}>
                      {group.label}
                    </h3>
                  ))}
                  {block.pins.map((row) => {
                    const severity = fresh ? pinSeverity.get(row.end) : undefined;
                    const range = row.pin ? voltageRange(row.pin.voltage_min, row.pin.voltage_max) : "";
                    const detail = row.pin ? `${roleLabel(row.pin.role)} · ${directionLabel(row.pin.direction)}` : "terminal";
                    const count = wires.filter((w) => w.a === row.end || w.b === row.end).length;
                    return (
                      <button
                        key={row.end}
                        type="button"
                        ref={(el) => {
                          if (el) pinButtons.current.set(row.end, el);
                          else pinButtons.current.delete(row.end);
                        }}
                        className={`pin${pending === row.end ? " pending" : ""}${severity ? ` ${severity}` : ""}`}
                        style={{ top: row.y, height: PIN_H }}
                        aria-pressed={pending === row.end}
                        aria-label={[
                          row.end,
                          detail.replace(" · ", ", "),
                          range,
                          row.pin?.required ? "obrigatório" : "",
                          count === 1 ? "1 fio" : `${count} fios`,
                          severity ? `com ${severity}` : "",
                        ]
                          .filter(Boolean)
                          .join(", ")}
                        data-testid={`pin-${row.end}`}
                        data-severity={severity ?? "nenhum"}
                        data-wires={count}
                        onClick={() => clickPin(row.end)}
                      >
                        <span className="pin-name mono">
                          {row.name}
                          {severity && <SeverityMark severity={severity} />}
                        </span>
                        <span className="pin-range mono">{range}</span>
                        <span className="pin-detail">
                          {detail}
                          {fresh && missing.has(row.end) ? (
                            <strong className="pin-missing"> · falta ligar</strong>
                          ) : row.pin?.required ? (
                            " · obrigatório"
                          ) : (
                            ""
                          )}
                        </span>
                      </button>
                    );
                  })}
                </section>
              );
            })}
          </div>
        )}
      </div>

      <section className={fresh ? "findings" : "findings stale"} data-testid="findings" data-fresh={fresh} aria-label="Achados das ligações">
        <header className="findings-head">
          <h2>Ligações</h2>
          <span className="muted" data-testid="findings-summary" data-errors={errorCount} data-warnings={warningCount}>
            {state.wiringErrors.length > 0
              ? "não foi possível conferir"
              : !wiring
                ? "conferindo"
                : findings.length === 0
                  ? "nenhum problema encontrado"
                  : [
                      errorCount > 0 ? `${errorCount} ${errorCount === 1 ? "erro" : "erros"}` : "",
                      warningCount > 0 ? `${warningCount} ${warningCount === 1 ? "aviso" : "avisos"}` : "",
                    ]
                      .filter(Boolean)
                      .join(", ")}
          </span>
        </header>
        <ErrorList errors={state.wiringErrors} testId="wiring-errors" />
        {findings.length > 0 && (
          <ul className="finding-list">
            {findings.map((finding, i) => (
              <li key={i}>
                <button
                  type="button"
                  className={`finding ${finding.severity}`}
                  data-testid="finding"
                  data-severity={finding.severity}
                  data-rule={finding.rule}
                  onClick={() => showFinding(finding)}
                >
                  <span className="finding-kind">
                    {finding.severity === "erro" ? <X {...ICON} aria-hidden /> : <TriangleAlert {...ICON} aria-hidden />}
                    {finding.severity === "erro" ? "Erro" : "Aviso"}
                  </span>
                  <span className="finding-text">
                    {finding.message}
                    {finding.severity === "erro" && NEXT_STEP[finding.rule] && (
                      <span className="finding-step">{NEXT_STEP[finding.rule]}</span>
                    )}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        )}
        {(wiring?.unchecked.length ?? 0) > 0 && (
          <p className="muted small" data-testid="unchecked">
            Sem pinos na biblioteca, não checadas: {wiring!.unchecked.join(", ")}.
          </p>
        )}
      </section>
    </div>
  );
}
