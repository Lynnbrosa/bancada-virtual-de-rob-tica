// Coluna esquerda, abaixo do catalogo (Catalog.tsx): arvore da estrutura e lista
// de materiais.

import { Plus, Trash2 } from "lucide-react";
import { categorySlot, endpointOptions } from "../categories";
import { addWireOp, removeBodyOps, removeJointOps, removeMountOps, uniqueName, type Op } from "../state/ops";
import { useStore } from "../state/store";
import type { Selection } from "../types";
import { num } from "../units";
import { ICON, IconButton, Panel } from "./ui";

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
    const ends = endpointOptions(robot, state.parts);
    if (ends.length < 2) return;
    const { op, id } = addWireOp(robot, ends[0], ends[1]);
    edit("adicionar fio", [op], { kind: "wire", name: id });
  };

  return (
    <Panel title="Estrutura" testId="tree" className="tree" collapsible>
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
        items={wires.map((w) => ({ name: w.id, label: `${w.a} - ${w.b}`, detail: w.id }))}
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
    <Panel title="Lista de materiais" testId="bom" className={stale ? "stale" : ""} collapsible>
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
