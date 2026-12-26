// Aparencia dos materiais da vista 3D, por papel visual. E so desenho: nenhuma
// cota, massa ou atrito sai daqui, e a fisica nao le estes valores. Quem decide
// o papel e a forma que o servidor mandou (corpo) ou a categoria da peca.

import type { Geom, Robot } from "./types";

export interface Look {
  color: string;
  metalness: number;
  roughness: number;
}

export const LOOK = {
  aluminum: { color: "#b4b8bd", metalness: 0.9, roughness: 0.52 },
  rubber: { color: "#1d1e20", metalness: 0, roughness: 0.94 },
  flank: { color: "#2c2d30", metalness: 0, roughness: 0.78 },
  hub: { color: "#b3b7bb", metalness: 0.9, roughness: 0.42 },
  pcb: { color: "#1d6a44", metalness: 0.1, roughness: 0.5 },
  shrink: { color: "#25405e", metalness: 0.05, roughness: 0.42 },
  gunmetal: { color: "#8f949a", metalness: 0.95, roughness: 0.4 },
  steel: { color: "#dcdfe2", metalness: 1, roughness: 0.24 },
  bronze: { color: "#b98a4a", metalness: 0.85, roughness: 0.36 },
} satisfies Record<string, Look>;

// Corpo do robo. A cena nao diz o que e chassi e o que e roda: a regra e a forma
// (cilindro e esfera rolam, caixa e malha sao estrutura). E uma leitura visual.
export const isWheel = (geom: Geom) => geom.shape === "cylinder" || geom.shape === "sphere";

export type Role = "roda" | "helice" | "estrutura";

// Com o documento do robo da para ler melhor: cilindro so e roda se gira em torno do
// proprio eixo (junta hinge em z). Casco, mastro e cubo de helice nao sao pneu.
export function bodyRole(robot: Robot | null | undefined, geom: Geom): Role {
  if (!isWheel(geom)) return "estrutura";
  const body = robot?.bodies.find((b) => b.name === geom.body);
  if (!robot || !body) return "roda";
  if (body.propeller) return "helice";
  if (geom.shape !== "cylinder") return "roda";
  const joint = robot.joints?.find((j) => j.child === body.name);
  const [x, y, z] = joint?.axis ?? [0, 0, 1];
  return joint?.type === "hinge" && Math.abs(z) > Math.hypot(x, y) ? "roda" : "estrutura";
}

const ROLE_LOOK: Record<Role, Look> = { roda: LOOK.rubber, helice: LOOK.bronze, estrutura: LOOK.aluminum };
export const bodyLook = (role: Role): Look => ROLE_LOOK[role];

// Pas da helice, so desenho: o diametro e a mao saem do documento; o numero de pas, a
// corda e o passo sao proporcoes de desenho (a fisica usa os coeficientes, nao isto).
export const BLADES = { count: 5, chord: 0.5, pitch: 0.6 };

// Peca montada: pela categoria e pelo nome do solido do corpo de reserva. Categoria
// sem papel visual definido fica na cor da categoria, como no catalogo.
export function partLook(category: string, shapeName: string, categoryColor: string): Look {
  if (category === "motor_driver") return LOOK.pcb;
  if (category === "battery") return LOOK.shrink;
  if (category === "dc_gearmotor") return shapeName === "eixo" ? LOOK.steel : LOOK.gunmetal;
  return { color: categoryColor, metalness: 0.05, roughness: 0.75 };
}
