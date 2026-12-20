// Aparencia dos materiais da vista 3D, por papel visual. E so desenho: nenhuma
// cota, massa ou atrito sai daqui, e a fisica nao le estes valores. Quem decide
// o papel e a forma que o servidor mandou (corpo) ou a categoria da peca.

import type { Geom } from "./types";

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
} satisfies Record<string, Look>;

// Corpo do robo. A cena nao diz o que e chassi e o que e roda: a regra e a forma
// (cilindro e esfera rolam, caixa e malha sao estrutura). E uma leitura visual.
export const isWheel = (geom: Geom) => geom.shape === "cylinder" || geom.shape === "sphere";
export const bodyLook = (geom: Geom): Look => (isWheel(geom) ? LOOK.rubber : LOOK.aluminum);

// Peca montada: pela categoria e pelo nome do solido do corpo de reserva. Categoria
// sem papel visual definido fica na cor da categoria, como no catalogo.
export function partLook(category: string, shapeName: string, categoryColor: string): Look {
  if (category === "motor_driver") return LOOK.pcb;
  if (category === "battery") return LOOK.shrink;
  if (category === "dc_gearmotor") return shapeName === "eixo" ? LOOK.steel : LOOK.gunmetal;
  return { color: categoryColor, metalness: 0.05, roughness: 0.75 };
}
