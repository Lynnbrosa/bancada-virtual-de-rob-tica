// Coluna esquerda: biblioteca de pecas, arvore da estrutura e lista de materiais.

import { Plus, Trash2 } from "lucide-react";
import { useMemo, useState } from "react";
import { categoryLabel, categorySlot, mountBaseName, terminalOptions } from "../categories";
import { removeBodyOps, removeJointOps, removeMountOps, uniqueName, type Op } from "../state/ops";
import { useStore } from "../state/store";
import type { Part, Robot, Selection } from "../types";
import { num } from "../units";
import { ICON, IconButton, Panel } from "./ui";

export const PART_MIME = "application/x-bancada-part";

export function newMount(robot: Robot, part: Part, body: string, xyz: string[]) {
  const names = (robot.mounts ?? []).map((m) => m.name);
  return { name: uniqueName(names, mountBaseName(part.category)), part: part.id, body, pose: { xyz } };
}

export function Palette() {
  const { state, dispatch } = useStore();
  const [query, setQuery] = useState("");
  const [picked, setPicked] = useState<string | null>(null);
  const robot = state.doc?.robot;

  const groups = useMemo(() => {
    const q = query.trim().toLowerCase();
    const shown = state.parts.filter(
      (p) => !q || `${p.id} ${p.model} ${p.manufacturer} ${categoryLabel(p.category)}`.toLowerCase().includes(q),
    );
    const byCategory = new Map<string, Part[]>();
    for (const p of shown) byCategory.set(p.category, [...(byCategory.get(p.category) ?? []), p]);
    return [...byCategory.entries()].sort(([a], [b]) => categoryLabel(a).localeCompare(categoryLabel(b)));
  }, [state.parts, query]);

  // Corpo de destino: o corpo selecionado, ou o corpo da montagem selecionada.
  const sel = state.selection;
  const target =
    sel?.kind === "body" ? sel.name : sel?.kind === "mount" ? robot?.mounts?.find((m) => m.name === sel.name)?.body : undefined;
  const part = state.parts.find((p) => p.id === picked);
  const targetBody = robot?.bodies.find((b) => b.name === target);

  const add = () => {
    if (!robot || !part || !targetBody) return;
    // Sem arrastar nao ha ponto de soltura: a peca entra no centro do corpo.
    const mount = newMount(robot, part, targetBody.name, targetBody.pose?.xyz ?? ["0 mm", "0 mm", "0 mm"]);
    dispatch({
      type: "edit",
      label: `montar ${part.model}`,
      ops: [{ op: "add", entity: "mount", value: mount }],
      select: { kind: "mount", name: mount.name },
    });
  };

  return (
    <Panel title="Peças" testId="palette" className="palette">
      <input
        className="input"
        type="search"
        placeholder="Buscar por modelo, fabricante ou categoria"
        aria-label="Buscar peças"
        value={query}
        data-testid="palette-search"
        onChange={(e) => setQuery(e.target.value)}
      />
      <div className="palette-list">
        {groups.length === 0 && <p className="muted">Nenhuma peça encontrada.</p>}
        {groups.map(([category, parts]) => (
          <div key={category} className="palette-group">
            <h3>
              <i className="swatch" style={{ background: `var(--cat-${categorySlot(category)})` }} />
              {categoryLabel(category)}
            </h3>
            {parts.map((p) => (
              <button
                key={p.id}
                type="button"
                className={p.id === picked ? "part picked" : "part"}
                draggable
                aria-pressed={p.id === picked}
                data-testid={`part-${p.id}`}
                onClick={() => setPicked(p.id)}
                onDragStart={(e) => {
                  e.dataTransfer.setData(PART_MIME, p.id);
                  e.dataTransfer.setData("text/plain", p.id);
                  e.dataTransfer.effectAllowed = "copy";
                  setPicked(p.id);
                }}
              >
                <span className="part-model" title={p.model}>
                  {p.model}
                </span>
                <span className="part-meta">
                  <span>{p.manufacturer}</span>
                  <span>{p.mass === null ? "massa não informada" : `${num(p.mass * 1000, 0)} g`}</span>
                  <span>{p.price ? `${p.price.currency} ${num(p.price.value, 2)}` : "sem preço"}</span>
                  {p.review_status !== "aprovado" && <span className="tag warn">não revisada</span>}
                </span>
              </button>
            ))}
          </div>
        ))}
      </div>
      <div className="palette-foot">
        <button
          type="button"
          className="button"
          disabled={!part || !targetBody}
          data-testid="add-part"
          onClick={add}
        >
          Adicionar ao corpo selecionado
        </button>
        <p className="muted small">
          {!robot
            ? "Abra ou crie um robô para montar peças."
            : !part
              ? "Escolha uma peça, ou arraste-a para um corpo na vista 3D."
              : !targetBody
                ? "Selecione um corpo na estrutura ou na vista 3D."
                : `${part.model} entra no centro de ${targetBody.name}.`}
        </p>
      </div>
    </Panel>
  );
}

function TreeGroup(props: {
  title: string;
  kind: NonNullable<Selection>["kind"];
  items: { name: string; label: string; detail?: string; swatch?: string }[];
  onAdd?: () => void;
  onRemove: (name: string) => void;
  addLabel: string;
}) {
  const { state, dispatch } = useStore();
  const sel = state.selection;
  return (
    <div className="tree-group">
      <div className="tree-head">
        <h3>
          {props.title} <span className="count">{props.items.length}</span>
        </h3>
        {props.onAdd && (
          <IconButton label={props.addLabel} onClick={props.onAdd} testId={`add-${props.kind}`}>
            <Plus {...ICON} />
          </IconButton>
        )}
      </div>
      <ul>
        {props.items.map((item) => {
          const selected = sel?.kind === props.kind && sel.name === item.name;
          return (
            <li key={item.name} className={selected ? "tree-item selected" : "tree-item"}>
              <button
                type="button"
                className="tree-label"
                aria-current={selected}
                data-testid={`tree-${props.kind}-${item.name}`}
                onClick={() => dispatch({ type: "select", selection: { kind: props.kind, name: item.name } })}
              >
                {item.swatch && <i className="swatch" style={{ background: item.swatch }} />}
                <span className="tree-name">{item.label}</span>
                {item.detail && <span className="tree-detail">{item.detail}</span>}
              </button>
              <IconButton
                label={`Remover ${item.label}`}
                onClick={() => props.onRemove(item.name)}
                testId={`remove-${props.kind}-${item.name}`}
              >
                <Trash2 {...ICON} />
              </IconButton>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

export function Tree() {
  const { state, dispatch } = useStore();
  const robot = state.doc?.robot;
  if (!robot) {
    return (
      <Panel title="Estrutura" testId="tree">
        <p className="muted">Nenhum robô aberto.</p>
      </Panel>
    );
  }
  const joints = robot.joints ?? [];
  const mounts = robot.mounts ?? [];
  const wires = robot.wires ?? [];
  const edit = (label: string, ops: Op[], select?: Selection) => dispatch({ type: "edit", label, ops, select });
  const partOf = (id: string) => state.parts.find((p) => p.id === id);

  const addBody = () => {
    const name = uniqueName(robot.bodies.map((b) => b.name), "corpo");
    const ops: Op[] = [
      {
        op: "add",
        entity: "body",
        value: {
          name,
          geometry: { shape: "box", size: ["50 mm", "50 mm", "50 mm"] },
          pose: { xyz: ["0 mm", "0 mm", "150 mm"] },
          mass: "100 g",
        },
      },
    ];
    // Corpo novo entra preso ao primeiro corpo: a estrutura continua sendo uma arvore.
    if (robot.bodies.length > 0) {
      ops.push({
        op: "add",
        entity: "joint",
        value: {
          name: uniqueName(joints.map((j) => j.name), `junta_${name}`),
          type: "fixed",
          parent: robot.bodies[0].name,
          child: name,
        },
      });
    }
    edit("adicionar corpo", ops, { kind: "body", name });
  };

  const addJoint = () => {
    if (robot.bodies.length < 2) return;
    const name = uniqueName(joints.map((j) => j.name), "junta");
    const child = robot.bodies[robot.bodies.length - 1].name;
    edit(
      "adicionar junta",
      [{ op: "add", entity: "joint", value: { name, type: "fixed", parent: robot.bodies[0].name, child } }],
      { kind: "joint", name },
    );
  };

  const addWire = () => {
    const ends = terminalOptions(robot, state.parts);
    if (ends.length < 2) return;
    edit("adicionar fio", [{ op: "add", entity: "wire", value: { a: ends[0], b: ends[1] } }], {
      kind: "wire",
      name: String(wires.length),
    });
  };

  return (
    <Panel title="Estrutura" testId="tree" className="tree">
      <TreeGroup
        title="Corpos"
        kind="body"
        addLabel="Adicionar corpo"
        items={robot.bodies.map((b) => ({ name: b.name, label: b.name, detail: b.geometry.shape }))}
        onAdd={addBody}
        onRemove={(name) => edit(`remover ${name}`, removeBodyOps(robot, name))}
      />
      <TreeGroup
        title="Juntas"
        kind="joint"
        addLabel="Adicionar junta"
        items={joints.map((j) => ({ name: j.name, label: j.name, detail: `${j.parent} > ${j.child}` }))}
        onAdd={robot.bodies.length >= 2 ? addJoint : undefined}
        onRemove={(name) => edit(`remover ${name}`, removeJointOps(robot, name))}
      />
      <TreeGroup
        title="Montagens"
        kind="mount"
        addLabel="Adicionar montagem"
        items={mounts.map((m) => ({
          name: m.name,
          label: m.name,
          detail: m.body,
          swatch: `var(--cat-${categorySlot(partOf(m.part)?.category ?? "")})`,
        }))}
        onRemove={(name) => edit(`remover ${name}`, removeMountOps(robot, name))}
      />
      <TreeGroup
        title="Fios"
        kind="wire"
        addLabel="Adicionar fio"
        items={wires.map((w, i) => ({ name: String(i), label: `${w.a} - ${w.b}` }))}
        onAdd={addWire}
        onRemove={(name) => edit("remover fio", [{ op: "remove", entity: "wire", name }])}
      />
    </Panel>
  );
}

export function BomPanel() {
  const { state } = useStore();
  const bom = state.check?.bom;
  if (!bom) return null;
  const stale = state.checkedRevision !== state.revision;
  return (
    <Panel title="Lista de materiais" testId="bom" className={stale ? "stale" : ""}>
      <table className="table compact">
        <thead>
          <tr>
            <th>Peça</th>
            <th className="n">Qtd.</th>
            <th className="n">Massa</th>
            <th className="n">Preço</th>
          </tr>
        </thead>
        <tbody>
          {bom.lines.map((line) => (
            <tr key={line.part}>
              <td title={line.part}>{line.model}</td>
              <td className="n">{line.quantity}</td>
              <td className="n">{line.mass === null ? "-" : `${num(line.mass * 1000 * line.quantity, 0)} g`}</td>
              <td className="n">
                {line.price === null ? "sem preço" : `${line.currency} ${num(line.price * line.quantity, 2)}`}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="muted small">A massa total inclui a estrutura (corpos), além das peças acima.</p>
    </Panel>
  );
}
