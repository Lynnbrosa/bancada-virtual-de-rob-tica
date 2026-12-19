// Documento de peca da oficina (PecaDoc do servidor) e as operacoes puras sobre
// ele. A pagina so edita o documento; quem resolve expressoes, constroi o solido e
// mede massa e inercia e o servidor (POST /api/cad/build).

import type { BodyMountPoint, Json } from "../types";

export type Direction = "+X" | "-X" | "+Y" | "-Y" | "+Z" | "-Z";
export const DIRECTIONS: Direction[] = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"];
export type PlaneName = "XY" | "XZ" | "YZ";
export interface FaceRef {
  face_de: string;
  direcao: Direction;
}
export type Point2 = [string, string];
export type Point3 = [string, string, string];

export interface Entity {
  retangulo?: { w: string; h: string; center?: Point2; mode?: "somar" | "subtrair" };
  circulo?: { d: string; center?: Point2; mode?: "somar" | "subtrair" };
  linha?: { start: Point2; end: Point2 };
  arco?: { start: Point2; through: Point2; end: Point2 };
}
export type EntityKind = "retangulo" | "circulo" | "linha" | "arco";

export type EdgeSelection = "todas" | { de?: string; paralelas_a?: "X" | "Y" | "Z"; da_face?: Direction };

export type Op =
  | "esboco"
  | "extrudar"
  | "revolucionar"
  | "furo"
  | "filete"
  | "chanfro"
  | "casca"
  | "padrao_linear"
  | "padrao_circular"
  | "uniao"
  | "subtracao";

// Uma feature como vai no documento. Os campos dependem de `op`; o servidor valida.
export interface Feature {
  id: string;
  op: Op;
  [field: string]: unknown;
}

export interface PecaDoc {
  schema_version: 1;
  name: string;
  material: string;
  params: Record<string, string>;
  features: Feature[];
  mounts?: Json[];
}

export const OPS: { op: Op; label: string; hint: string }[] = [
  { op: "esboco", label: "Esboço", hint: "Desenho 2D num plano ou numa face" },
  { op: "extrudar", label: "Extrudar", hint: "Dá altura a um esboço" },
  { op: "revolucionar", label: "Revolucionar", hint: "Gira um esboço em torno de um eixo" },
  { op: "furo", label: "Furo", hint: "Furo numa face, sozinho ou em padrão" },
  { op: "filete", label: "Filete", hint: "Arredonda arestas" },
  { op: "chanfro", label: "Chanfro", hint: "Corta arestas em ângulo" },
  { op: "casca", label: "Casca", hint: "Esvazia o sólido deixando parede" },
  { op: "padrao_linear", label: "Padrão linear", hint: "Cópias em linha" },
  { op: "padrao_circular", label: "Padrão circular", hint: "Cópias em torno de um eixo" },
  { op: "uniao", label: "União", hint: "Junta sólidos" },
  { op: "subtracao", label: "Subtração", hint: "Tira sólidos de outro" },
];

export const opLabel = (op: string) => OPS.find((o) => o.op === op)?.label ?? op;

const ID = /^[a-z][a-z0-9_]*$/;
export const validId = (text: string) => ID.test(text);
const PIECE_NAME = /^[a-z0-9][a-z0-9_]*$/;
export const validPieceName = (text: string) => PIECE_NAME.test(text);

export const sketchesBefore = (doc: PecaDoc, index: number) =>
  doc.features.slice(0, index).filter((f) => f.op === "esboco").map((f) => f.id);
export const solidsBefore = (doc: PecaDoc, index: number) =>
  doc.features.slice(0, index).filter((f) => f.op !== "esboco").map((f) => f.id);

function freeId(doc: PecaDoc, base: string): string {
  const used = new Set(doc.features.map((f) => f.id));
  if (!used.has(base)) return base;
  for (let n = 2; ; n += 1) if (!used.has(`${base}_${n}`)) return `${base}_${n}`;
}

const ID_BASE: Record<Op, string> = {
  esboco: "esboco",
  extrudar: "extrusao",
  revolucionar: "revolucao",
  furo: "furo",
  filete: "filete",
  chanfro: "chanfro",
  casca: "casca",
  padrao_linear: "padrao_linear",
  padrao_circular: "padrao_circular",
  uniao: "uniao",
  subtracao: "subtracao",
};

// Feature nova, no fim da arvore, apontando para o que ja existe. Devolve o motivo
// quando a operacao ainda nao tem em que se apoiar.
export function newFeature(doc: PecaDoc, op: Op): { feature: Feature } | { reason: string } {
  const end = doc.features.length;
  const sketches = sketchesBefore(doc, end);
  const solids = solidsBefore(doc, end);
  const sketch = sketches[sketches.length - 1];
  const solid = solids[solids.length - 1];
  const id = freeId(doc, ID_BASE[op]);
  const needSketch = { reason: "faça um esboço antes" };
  const needSolid = { reason: "a peça ainda não tem um sólido: extrude ou revolucione um esboço antes" };
  switch (op) {
    case "esboco":
      return { feature: { id, op, plane: "XY", offset: "0 mm", entities: [{ retangulo: { w: "20 mm", h: "20 mm", center: ["0 mm", "0 mm"], mode: "somar" } }] } };
    case "extrudar":
      return sketch ? { feature: { id, op, sketch, distance: "5 mm", reverse: false, symmetric: false } } : needSketch;
    case "revolucionar":
      return sketch ? { feature: { id, op, sketch, axis: "Y", angle: "360 deg" } } : needSketch;
    case "furo":
      return solid
        ? { feature: { id, op, on: { face_de: solid, direcao: "+Z" }, at: ["0 mm", "0 mm"], kind: "passante", d: "3 mm" } }
        : needSolid;
    case "filete":
      return solid ? { feature: { id, op, target: solid, edges: "todas", r: "1 mm" } } : needSolid;
    case "chanfro":
      return solid ? { feature: { id, op, target: solid, edges: "todas", c: "1 mm" } } : needSolid;
    case "casca":
      return solid ? { feature: { id, op, target: solid, thickness: "2 mm", open: ["+Z"] } } : needSolid;
    case "padrao_linear":
      return solid ? { feature: { id, op, of: solid, n: 2, step: ["10 mm", "0 mm", "0 mm"] } } : needSolid;
    case "padrao_circular":
      return solid
        ? { feature: { id, op, of: solid, n: 4, axis: "Z", center: ["0 mm", "0 mm", "0 mm"], angle: "360 deg" } }
        : needSolid;
    case "uniao":
      return solids.length >= 2 ? { feature: { id, op, of: solids.slice(-2) } } : { reason: "a união precisa de dois sólidos" };
    case "subtracao":
      return solids.length >= 2
        ? { feature: { id, op, target: solids[solids.length - 2], tools: [solid] } }
        : { reason: "a subtração precisa de dois sólidos: o alvo e a ferramenta" };
  }
}

// Troca o id de uma feature e leva junto quem a cita.
export function renameFeature(doc: PecaDoc, from: string, to: string): PecaDoc {
  const swap = (value: unknown) => (value === from ? to : value);
  const features = doc.features.map((f) => {
    const next: Feature = { ...f, id: f.id === from ? to : f.id };
    for (const key of ["sketch", "target", "of"]) {
      if (typeof next[key] === "string") next[key] = swap(next[key]);
    }
    for (const key of ["of", "tools"]) {
      if (Array.isArray(next[key])) next[key] = (next[key] as unknown[]).map(swap);
    }
    for (const key of ["on", "plane"]) {
      const ref = next[key] as FaceRef | string | undefined;
      if (ref && typeof ref === "object" && ref.face_de === from) next[key] = { ...ref, face_de: to };
    }
    const edges = next.edges as EdgeSelection | undefined;
    if (edges && typeof edges === "object" && edges.de === from) next.edges = { ...edges, de: to };
    return next;
  });
  return { ...doc, features };
}

export function withFeature(doc: PecaDoc, index: number, feature: Feature): PecaDoc {
  const features = doc.features.slice();
  features[index] = feature;
  return { ...doc, features };
}

export function moveFeature(doc: PecaDoc, index: number, delta: -1 | 1): PecaDoc {
  const to = index + delta;
  if (to < 0 || to >= doc.features.length) return doc;
  const features = doc.features.slice();
  [features[index], features[to]] = [features[to], features[index]];
  return { ...doc, features };
}

export function removeFeature(doc: PecaDoc, index: number): PecaDoc {
  return { ...doc, features: doc.features.filter((_, i) => i !== index) };
}

export function entityKind(entity: Entity): EntityKind {
  if (entity.retangulo) return "retangulo";
  if (entity.circulo) return "circulo";
  if (entity.linha) return "linha";
  return "arco";
}

export const ENTITY_LABEL: Record<EntityKind, string> = {
  retangulo: "Retângulo",
  circulo: "Círculo",
  linha: "Linha",
  arco: "Arco",
};

// Milimetros com tres casas, sem zeros sobrando: o texto que vai para o documento.
export function mmText(metres: number): string {
  const v = Math.round(metres * 1e6) / 1e3;
  return `${Object.is(v, -0) ? 0 : v} mm`;
}

// --- Resposta de /api/cad/build ---

export type SketchEntity =
  | { type: "retangulo"; w: number; h: number; center: number[]; mode: string }
  | { type: "circulo"; d: number; center: number[]; mode: string }
  | { type: "linha"; start: number[]; end: number[] }
  | { type: "arco"; start: number[]; through: number[]; end: number[] };

export interface ResolvedSketch {
  offset: number;
  entities: SketchEntity[];
}

export interface BuildOk {
  ok: true;
  name: string;
  volume: number;
  mass: number;
  center_of_mass: number[];
  inertia: number[][];
  bounding_box: { min: number[]; max: number[] };
  material: { id: string; density: number; confidence: string; source: string; review_status: string };
  params: { name: string; expression: string; si: number; kind: string; text: string }[];
  features: { id: string; op: string; volume: number | null }[];
  mounts: BodyMountPoint[];
  warnings: string[];
  sketches: Record<string, ResolvedSketch>;
  mesh: { vertices: number[]; faces: number[] };
  kernel_version: string;
}

export interface BuildFail {
  ok: false;
  feature: string | null;
  message: string;
  kind: string;
  sketches?: Record<string, ResolvedSketch>;
}

export type BuildReply = BuildOk | BuildFail;

export interface TemplateArg {
  name: string;
  kind: "peca" | "material" | "comprimento" | "inteiro" | "escolha";
  title: string;
  default: string | number | null;
  required: boolean;
  choices: string[];
  needs: string;
}

export interface TemplateInfo {
  id: string;
  title: string;
  description: string;
  pieces: string[];
  args: TemplateArg[];
}

export interface TemplatePiece {
  name: string;
  document: PecaDoc;
  yaml: string;
  origins: Record<string, string>;
  notes: string[];
}

export type TemplateReply = { ok: true; pieces: TemplatePiece[] } | BuildFail;

// Peca por script: so o caminho dentro da pasta do projeto. O texto do script
// nunca sai da pagina.
export interface ScriptPiece {
  script: string;
  material: string;
  params: Record<string, string>;
}

export function emptyPiece(material: string): PecaDoc {
  return {
    schema_version: 1,
    name: "peca",
    material,
    params: { largura: "40 mm", comprimento: "30 mm", espessura: "4 mm" },
    features: [
      {
        id: "base",
        op: "esboco",
        plane: "XY",
        offset: "0 mm",
        entities: [{ retangulo: { w: "largura", h: "comprimento", center: ["0 mm", "0 mm"], mode: "somar" } }],
      },
      { id: "corpo", op: "extrudar", sketch: "base", distance: "espessura", reverse: false, symmetric: false },
    ],
    mounts: [],
  };
}
