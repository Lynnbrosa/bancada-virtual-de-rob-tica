// O que a interface sabe sobre categorias de peca: nome para ler, cor do
// marcador e terminais eletricos.

import type { Part, Robot } from "./types";

const LABEL: Record<string, string> = {
  battery: "Baterias",
  motor_driver: "Drivers de motor",
  dc_gearmotor: "Motores com redução",
};
const BASE: Record<string, string> = { battery: "bateria", motor_driver: "driver", dc_gearmotor: "motor" };
// Posicao fixa na paleta categorica (styles.css, --cat-1 a --cat-6): a cor segue
// a categoria, nunca a ordem em que aparece.
const SLOT: Record<string, number> = { dc_gearmotor: 1, battery: 2, motor_driver: 3 };

export const categoryLabel = (category: string) => LABEL[category] ?? category;
export const mountBaseName = (category: string) => BASE[category] ?? "peca";
export const categorySlot = (category: string) => SLOT[category] ?? 6;

// Terminais por categoria. O servidor nao informa os terminais de uma peca (nem
// quantos canais tem um driver), entao a lista sai das regras de compile.py:
// bateria.out, driver.vin e driver.mN, motor.power. Terminais ja usados nos fios
// do documento entram sempre, para nunca esconder o que esta escrito.
const TERMINALS: Record<string, string[]> = {
  battery: ["out"],
  motor_driver: ["vin", "m1", "m2", "m3", "m4"],
  dc_gearmotor: ["power"],
};

export function terminalOptions(robot: Robot, parts: Part[]): string[] {
  const out: string[] = [];
  for (const mount of robot.mounts ?? []) {
    const category = parts.find((p) => p.id === mount.part)?.category ?? "";
    for (const terminal of TERMINALS[category] ?? []) out.push(`${mount.name}.${terminal}`);
  }
  for (const wire of robot.wires ?? []) {
    for (const end of [wire.a, wire.b]) if (!out.includes(end)) out.push(end);
  }
  return out;
}
