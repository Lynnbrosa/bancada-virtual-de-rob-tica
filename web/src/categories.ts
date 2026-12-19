// O que a interface sabe sobre categorias de peca: nome para ler, cor do
// marcador, pontas eletricas e os nomes de papel, sentido e tipo de ponto.

import type { Part, Robot } from "./types";

const LABEL: Record<string, string> = {
  battery: "Baterias",
  motor_driver: "Drivers de motor",
  dc_gearmotor: "Motores com redução",
  bearing: "Rolamentos",
  belt: "Correias",
  brushless_motor: "Motores brushless",
  camera: "Câmeras",
  current_sensor: "Sensores de corrente",
  encoder: "Encoders",
  esc: "ESCs",
  fastener: "Fixadores",
  force_sensor: "Sensores de força",
  gear: "Engrenagens",
  gripper: "Garras",
  imu: "IMUs",
  linear_actuator: "Atuadores lineares",
  material: "Materiais",
  microcontroller: "Microcontroladores",
  pulley: "Polias",
  range_sensor: "Sensores de distância",
  servo: "Servos",
  single_board_computer: "Computadores de placa única",
  stepper_motor: "Motores de passo",
  structural_profile: "Perfis estruturais",
  track: "Esteiras",
  voltage_regulator: "Reguladores de tensão",
  wheel: "Rodas",
};
const BASE: Record<string, string> = { battery: "bateria", motor_driver: "driver", dc_gearmotor: "motor" };
// Posicao fixa na paleta categorica (styles.css, --cat-1 a --cat-6): a cor segue
// a categoria, nunca a ordem em que aparece.
const SLOT: Record<string, number> = { dc_gearmotor: 1, battery: 2, motor_driver: 3 };

export const categoryLabel = (category: string) => LABEL[category] ?? category;
export const mountBaseName = (category: string) => BASE[category] ?? "peca";
export const categorySlot = (category: string) => SLOT[category] ?? 6;

// Terminais por categoria, para peca SEM bloco de pinos: o servidor so informa
// pinos, entao a lista sai das regras de compile.py (bateria.out, driver.vin e
// driver.mN, motor.power). Peca com pinos usa os pinos.
const TERMINALS: Record<string, string[]> = {
  battery: ["out"],
  motor_driver: ["vin", "m1", "m2", "m3", "m4"],
  dc_gearmotor: ["power"],
};

export const hasPins = (part: Part | undefined) => (part?.geometry?.pins.length ?? 0) > 0;
export const hasBody = (part: Part | undefined) => (part?.geometry?.envelope.length ?? 0) > 0;

// Nomes das pontas de uma montagem: os pinos da peca ou, sem pinos, os terminais
// da categoria.
export function endNames(part: Part | undefined): string[] {
  if (hasPins(part)) return part!.geometry!.pins.map((p) => p.name);
  return TERMINALS[part?.category ?? ""] ?? [];
}

// Todas as pontas possiveis ("montagem.nome"). Pontas ja usadas nos fios do
// documento entram sempre, para nunca esconder o que esta escrito.
export function endpointOptions(robot: Robot, parts: Part[]): string[] {
  const out: string[] = [];
  for (const mount of robot.mounts ?? []) {
    const part = parts.find((p) => p.id === mount.part);
    for (const name of endNames(part)) out.push(`${mount.name}.${name}`);
  }
  for (const wire of robot.wires ?? []) {
    for (const end of [wire.a, wire.b]) if (!out.includes(end)) out.push(end);
  }
  return out;
}

const ROLE: Record<string, string> = {
  alimentacao: "alimentação",
  terra: "terra",
  motor: "motor",
  pwm: "PWM",
  encoder: "encoder",
  i2c: "I2C",
  sinal: "sinal",
};
const DIRECTION: Record<string, string> = {
  entrada: "entrada",
  saida: "saída",
  bidirecional: "bidirecional",
  passivo: "passivo",
};
export const roleLabel = (role: string) => ROLE[role] ?? role;
export const directionLabel = (direction: string) => DIRECTION[direction] ?? direction;

const MOUNT_TYPE: Record<string, string> = {
  eixo_d: "eixo D",
  furo_d: "furo D",
  circulo_de_furos: "círculo de furos",
  face: "face",
};
export const mountTypeLabel = (type: string) => MOUNT_TYPE[type] ?? type;
