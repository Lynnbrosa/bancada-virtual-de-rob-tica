// Operacoes sobre o documento (robo, cenario, missao) e o redutor puro que as aplica.
//
// Pronto para colaboracao: toda edicao da interface e uma operacao sobre uma
// entidade com nome ({op: "set", entity: "body", name: "chassi", path: ["pose",
// "xyz"], value: [...]}, add, remove, rename), nunca uma mutacao solta. Desfazer e
// refazer saem do registro dessas operacoes (cada uma tem a inversa calculada
// antes de ser aplicada). Sao exatamente estas operacoes que uma camada CRDT
// replicaria depois: Yjs no navegador e pycrdt no servidor, com cada entidade
// virando um Y.Map dentro de um Y.Array e cada "set" virando uma escrita num
// caminho. Aqui nao ha sincronizacao por rede; so o formato que a permite.
// Corpos, juntas e montagens sao enderecados pelo nome; fios, pelo `id` (o campo
// `name` de uma operacao sobre fio carrega o id).

import type { Body, Doc, Joint, Mount, Robot, Wire } from "../types";

export type ListEntity = "body" | "joint" | "mount" | "wire";
export type RootEntity = "robot" | "scenario" | "mission";
export type Entity = ListEntity | RootEntity;
export type Path = (string | number)[];

export type Op =
  // value undefined apaga a chave (campo opcional vazio).
  | { op: "set"; entity: Entity; name: string; path: Path; value: unknown }
  | { op: "add"; entity: ListEntity; value: unknown; index?: number }
  | { op: "remove"; entity: ListEntity; name: string }
  | { op: "rename"; entity: "body" | "joint" | "mount"; name: string; to: string }
  | { op: "load"; doc: Doc };

const LIST_KEY: Record<ListEntity, "bodies" | "joints" | "mounts" | "wires"> = {
  body: "bodies",
  joint: "joints",
  mount: "mounts",
  wire: "wires",
};

type Item = Record<string, unknown>;

function listOf(robot: Robot, entity: ListEntity): Item[] {
  return ((robot[LIST_KEY[entity]] as unknown) ?? []) as Item[];
}

// Chave que endereca o item: o id no fio, o nome nos demais.
const keyOf = (entity: ListEntity, item: Item): string => String(entity === "wire" ? item.id : item.name);

function indexOf(robot: Robot, entity: ListEntity, name: string): number {
  return listOf(robot, entity).findIndex((item) => keyOf(entity, item) === name);
}

function getIn(target: unknown, path: Path): unknown {
  let node = target;
  for (const key of path) {
    if (node === null || typeof node !== "object") return undefined;
    node = (node as Record<string | number, unknown>)[key];
  }
  return node;
}

function setIn(target: unknown, path: Path, value: unknown): unknown {
  if (path.length === 0) return value;
  const [key, ...rest] = path;
  if (Array.isArray(target)) {
    const copy = target.slice();
    copy[key as number] = setIn(copy[key as number], rest, value);
    return copy;
  }
  const copy: Record<string, unknown> = { ...((target as Record<string, unknown>) ?? {}) };
  const next = setIn(copy[key as string], rest, value);
  if (next === undefined && rest.length === 0) delete copy[key as string];
  else copy[key as string] = next;
  return copy;
}

function withList(doc: Doc, entity: ListEntity, items: Item[]): Doc {
  return { ...doc, robot: { ...doc.robot, [LIST_KEY[entity]]: items } };
}

function endpoint(text: string, from: string, to: string): string {
  const [mount, ...terminal] = text.split(".");
  return mount === from ? [to, ...terminal].join(".") : text;
}

// Trocar um nome leva junto quem aponta para ele.
function rename(robot: Robot, entity: "body" | "joint" | "mount", from: string, to: string): Robot {
  const next: Robot = { ...robot };
  if (entity === "body") {
    next.bodies = robot.bodies.map((b: Body) => (b.name === from ? { ...b, name: to } : b));
    next.joints = (robot.joints ?? []).map((j: Joint) => ({
      ...j,
      parent: j.parent === from ? to : j.parent,
      child: j.child === from ? to : j.child,
    }));
    next.mounts = (robot.mounts ?? []).map((m: Mount) => (m.body === from ? { ...m, body: to } : m));
  } else if (entity === "joint") {
    next.joints = (robot.joints ?? []).map((j: Joint) => (j.name === from ? { ...j, name: to } : j));
    next.mounts = (robot.mounts ?? []).map((m: Mount) =>
      m.drives_joint === from ? { ...m, drives_joint: to } : m,
    );
  } else {
    next.mounts = (robot.mounts ?? []).map((m: Mount) => (m.name === from ? { ...m, name: to } : m));
    // O fio continua o mesmo (mesmo id); so as pontas acompanham o nome novo.
    next.wires = (robot.wires ?? []).map((w: Wire) => ({
      ...w,
      a: endpoint(w.a, from, to),
      b: endpoint(w.b, from, to),
    }));
  }
  return next;
}

// Aplica uma operacao. Operacao que nao encontra o alvo nao faz nada (e o que
// uma replica faria com uma edicao sobre algo ja removido).
export function applyOp(doc: Doc, op: Op): Doc {
  switch (op.op) {
    case "load":
      return op.doc;
    case "set": {
      if (op.entity === "robot" || op.entity === "scenario" || op.entity === "mission") {
        return { ...doc, [op.entity]: setIn(doc[op.entity], op.path, op.value) };
      }
      const i = indexOf(doc.robot, op.entity, op.name);
      if (i < 0) return doc;
      const items = listOf(doc.robot, op.entity).slice();
      items[i] = setIn(items[i], op.path, op.value) as Item;
      return withList(doc, op.entity, items);
    }
    case "add": {
      const items = listOf(doc.robot, op.entity).slice();
      items.splice(op.index ?? items.length, 0, op.value as Item);
      return withList(doc, op.entity, items);
    }
    case "remove": {
      const i = indexOf(doc.robot, op.entity, op.name);
      if (i < 0) return doc;
      const items = listOf(doc.robot, op.entity).slice();
      items.splice(i, 1);
      return withList(doc, op.entity, items);
    }
    case "rename":
      if (indexOf(doc.robot, op.entity, op.name) < 0) return doc;
      return { ...doc, robot: rename(doc.robot, op.entity, op.name, op.to) };
  }
}

// A operacao que desfaz `op` quando aplicada ao resultado de applyOp(doc, op).
export function invertOp(doc: Doc, op: Op): Op | null {
  switch (op.op) {
    case "load":
      return { op: "load", doc };
    case "set": {
      let target: unknown;
      if (op.entity === "robot" || op.entity === "scenario" || op.entity === "mission") {
        target = doc[op.entity];
      } else {
        const i = indexOf(doc.robot, op.entity, op.name);
        if (i < 0) return null;
        target = listOf(doc.robot, op.entity)[i];
      }
      return { ...op, value: getIn(target, op.path) };
    }
    case "add":
      return { op: "remove", entity: op.entity, name: keyOf(op.entity, op.value as Item) };
    case "remove": {
      const i = indexOf(doc.robot, op.entity, op.name);
      if (i < 0) return null;
      return { op: "add", entity: op.entity, value: listOf(doc.robot, op.entity)[i], index: i };
    }
    case "rename":
      if (indexOf(doc.robot, op.entity, op.name) < 0) return null;
      return { op: "rename", entity: op.entity, name: op.to, to: op.name };
  }
}

export interface LogEntry {
  label: string;
  ops: Op[];
  inverse: Op[];
}

// Um gesto do usuario = um lote = um passo de desfazer.
export function applyBatch(doc: Doc, ops: Op[], label: string): { doc: Doc; entry: LogEntry } {
  const inverse: Op[] = [];
  let current = doc;
  for (const op of ops) {
    const inv = invertOp(current, op);
    if (inv) inverse.unshift(inv);
    current = applyOp(current, op);
  }
  return { doc: current, entry: { label, ops, inverse } };
}

export const replay = (doc: Doc, ops: Op[]): Doc => ops.reduce(applyOp, doc);

// --- lotes prontos para os gestos que mexem em mais de uma entidade ---

// Nome livre: "driver" se nao ha nenhum; senao o proximo numero ("driver_3").
export function uniqueName(taken: string[], base: string): string {
  let highest = taken.includes(base) ? 1 : 0;
  for (const name of taken) {
    if (name.startsWith(`${base}_`) && /^\d+$/.test(name.slice(base.length + 1))) {
      highest = Math.max(highest, Number(name.slice(base.length + 1)));
    }
  }
  return highest === 0 ? base : `${base}_${highest + 1}`;
}

// Proximo id livre no formato do servidor: w1, w2..., pulando os que ja existem.
export function nextWireId(robot: Robot): string {
  const taken = new Set((robot.wires ?? []).map((w) => w.id));
  let n = 1;
  while (taken.has(`w${n}`)) n += 1;
  return `w${n}`;
}

export function addWireOp(robot: Robot, a: string, b: string): { op: Op; id: string } {
  const id = nextWireId(robot);
  return { id, op: { op: "add", entity: "wire", value: { id, a, b } } };
}

function wireRemovals(robot: Robot, mounts: string[]): Op[] {
  return (robot.wires ?? [])
    .filter((w) => mounts.includes(w.a.split(".")[0]) || mounts.includes(w.b.split(".")[0]))
    .map((w) => ({ op: "remove", entity: "wire", name: w.id }));
}

export function removeMountOps(robot: Robot, name: string): Op[] {
  return [...wireRemovals(robot, [name]), { op: "remove", entity: "mount", name }];
}

export function removeJointOps(robot: Robot, name: string): Op[] {
  const ops: Op[] = (robot.mounts ?? [])
    .filter((m) => m.drives_joint === name)
    .map((m) => ({ op: "set", entity: "mount", name: m.name, path: ["drives_joint"], value: undefined }));
  return [...ops, { op: "remove", entity: "joint", name }];
}

export function removeBodyOps(robot: Robot, name: string): Op[] {
  const mounts = (robot.mounts ?? []).filter((m) => m.body === name).map((m) => m.name);
  const joints = (robot.joints ?? []).filter((j) => j.parent === name || j.child === name);
  const ops: Op[] = wireRemovals(robot, mounts);
  for (const m of mounts) ops.push({ op: "remove", entity: "mount", name: m });
  for (const j of joints) {
    for (const m of robot.mounts ?? []) {
      if (m.drives_joint === j.name && !mounts.includes(m.name)) {
        ops.push({ op: "set", entity: "mount", name: m.name, path: ["drives_joint"], value: undefined });
      }
    }
    ops.push({ op: "remove", entity: "joint", name: j.name });
  }
  ops.push({ op: "remove", entity: "body", name });
  return ops;
}
