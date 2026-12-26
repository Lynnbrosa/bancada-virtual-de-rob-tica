// De onde vem um erro do servidor, em palavras: "robot.bodies.0.mass" vira "Corpo
// chassi, massa", com o lugar da tela em que se conserta. O texto do erro continua o
// do servidor, e o caminho original continua a vista.

import type { ApiError, Doc, Selection } from "./types";

export interface Place {
  label: string;
  selection?: Exclude<Selection, null>;
  // Campo da coluna da direita (data-testid) que resolve o erro.
  field?: string;
}

const FIELD: Record<string, string> = {
  name: "nome",
  mass: "massa",
  material: "material",
  geometry: "forma",
  size: "tamanho",
  radius: "raio",
  length: "comprimento",
  file: "arquivo",
  piece: "peça da oficina",
  pose: "",
  xyz: "posição",
  rpy: "rotação",
  type: "tipo",
  parent: "corpo pai",
  child: "corpo filho",
  axis: "eixo",
  part: "peça",
  body: "corpo",
  drives_joint: "junta acionada",
  a: "ponta de",
  b: "ponta para",
};
const LISTS = {
  bodies: { kind: "body", label: "Corpo" },
  joints: { kind: "joint", label: "Junta" },
  mounts: { kind: "mount", label: "Montagem" },
  wires: { kind: "wire", label: "Fio" },
} as const;
const SCENARIO: Record<string, [string, string]> = {
  angle: ["ângulo da rampa", "scenario-angle"],
  friction: ["atrito", "scenario-friction"],
};
const MISSION: Record<string, [string, string]> = {
  slope: ["inclinação de trabalho", "mission-slope"],
  payload: ["carga útil", "mission-payload-mass"],
  min_max_incline: ["subir pelo menos", "mission-min_max_incline"],
  min_speed: ["velocidade mínima", "mission-min_speed"],
  min_autonomy_time: ["autonomia (tempo)", "mission-min_autonomy_time"],
  min_autonomy_distance: ["autonomia (distância)", "mission-min_autonomy_distance"],
  max_mass: ["massa máxima", "mission-max_mass"],
  budget: ["orçamento", "mission-budget"],
};

const known = (table: Record<string, [string, string]>, path: string[]) => path.map((p) => table[p]).find(Boolean);

export function placeOf(error: ApiError, doc: Doc | null): Place | null {
  const [root, ...path] = error.where.split(".");
  if (root === "scenario" || root === "mission") {
    const found = known(root === "scenario" ? SCENARIO : MISSION, path);
    const label = root === "scenario" ? "Cenário" : "Missão";
    return found ? { label: `${label}, ${found[0]}`, field: found[1] } : { label };
  }
  if (root !== "robot" || !doc) return null;
  const list = LISTS[path[0] as keyof typeof LISTS];
  if (list) {
    const items = (doc.robot[path[0] as keyof typeof LISTS] ?? []) as { name?: string; id?: string }[];
    const item = items[Number(path[1])];
    const name = item?.name ?? item?.id;
    if (!name) return { label: list.label };
    const field = [...path.slice(2)].reverse().map((p) => FIELD[p]).find(Boolean);
    return { label: `${list.label} ${name}${field ? `, ${field}` : ""}`, selection: { kind: list.kind, name } };
  }
  // Erro do robo inteiro: o servidor cita entre aspas a montagem ou o corpo.
  for (const [, quoted] of error.message.matchAll(/'([^']+)'/g)) {
    const name = quoted.split(".")[0];
    if ((doc.robot.mounts ?? []).some((m) => m.name === name)) {
      return { label: `Montagem ${name}`, selection: { kind: "mount", name } };
    }
    if (doc.robot.bodies.some((b) => b.name === name)) return { label: `Corpo ${name}`, selection: { kind: "body", name } };
    if ((doc.robot.joints ?? []).some((j) => j.name === name)) {
      return { label: `Junta ${name}`, selection: { kind: "joint", name } };
    }
  }
  return { label: "Robô" };
}
