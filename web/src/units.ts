// Leitura de cotas so para GEOMETRIA DE EDICAO (arrastar uma peca no 3D exige
// saber onde ela esta no referencial do robo). Nao ha fisica aqui: o servidor
// continua sendo quem valida e converte unidades de verdade. Unidade
// desconhecida devolve null e a interface recusa o gesto em vez de chutar.

import type { Pose } from "./types";

const LENGTH: Record<string, number> = { um: 1e-6, mm: 1e-3, cm: 1e-2, dm: 0.1, m: 1, in: 0.0254 };
const ANGLE: Record<string, number> = { deg: Math.PI / 180, rad: 1 };

function parse(text: unknown, table: Record<string, number>): number | null {
  if (typeof text !== "string") return null;
  const match = /^\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*([a-zA-Z]+)\s*$/.exec(text);
  if (!match) return null;
  const factor = table[match[2]];
  return factor === undefined ? null : Number(match[1]) * factor;
}

export const parseLength = (text: unknown) => parse(text, LENGTH);
export const parseAngle = (text: unknown) => parse(text, ANGLE);

export type Vec3 = [number, number, number];
export type Mat3 = [Vec3, Vec3, Vec3];

function vec(values: unknown[] | undefined, fn: (t: unknown) => number | null): Vec3 | null {
  if (values === undefined) return [0, 0, 0];
  if (!Array.isArray(values) || values.length !== 3) return null;
  const out = values.map(fn);
  return out.some((v) => v === null) ? null : (out as Vec3);
}

// R = Rz(yaw) Ry(pitch) Rx(roll), a mesma convencao de rotation_from_rpy no servidor.
export function rotationFromRpy([r, p, y]: Vec3): Mat3 {
  const [cr, sr, cp, sp, cy, sy] = [Math.cos(r), Math.sin(r), Math.cos(p), Math.sin(p), Math.cos(y), Math.sin(y)];
  return [
    [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
    [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
    [-sp, cp * sr, cp * cr],
  ];
}

export function mulVec(m: Mat3, v: Vec3): Vec3 {
  return [
    m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
    m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
    m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
  ];
}

export interface ParsedPose {
  xyz: Vec3;
  rot: Mat3;
}

export function parsePose(pose: Pose | undefined): ParsedPose | null {
  const xyz = vec(pose?.xyz, parseLength);
  const rpy = vec(pose?.rpy, parseAngle);
  return xyz && rpy ? { xyz, rot: rotationFromRpy(rpy) } : null;
}

// Ponto no referencial de um corpo -> referencial do robo em repouso.
export function bodyLocalToRobot(body: ParsedPose, local: Vec3): Vec3 {
  const r = mulVec(body.rot, local);
  return [body.xyz[0] + r[0], body.xyz[1] + r[1], body.xyz[2] + r[2]];
}

// Metros -> texto "N mm" com um decimo de milimetro.
export function mm(value: number): string {
  const v = Math.round(value * 1e4) / 10;
  return `${Object.is(v, -0) ? 0 : v} mm`;
}

export const mmVec = (v: Vec3): string[] => v.map(mm);

// Pose que vem de um encaixe: milesimo de milimetro e decimo de milesimo de grau,
// para o arredondamento do texto nao desfazer o que o servidor calculou.
export function fineMm(value: number): string {
  const v = Math.round(value * 1e6) / 1e3;
  return `${Object.is(v, -0) ? 0 : v} mm`;
}

export function fineDeg(radians: number): string {
  const v = Math.round(((radians * 180) / Math.PI) * 1e4) / 1e4;
  return `${Object.is(v, -0) ? 0 : v} deg`;
}

export function transpose(m: Mat3): Mat3 {
  return [
    [m[0][0], m[1][0], m[2][0]],
    [m[0][1], m[1][1], m[2][1]],
    [m[0][2], m[1][2], m[2][2]],
  ];
}

export function mulMat(a: Mat3, b: Mat3): Mat3 {
  const bt = transpose(b);
  return a.map((row) => bt.map((col) => row[0] * col[0] + row[1] * col[1] + row[2] * col[2])) as Mat3;
}

// Pose de uma montagem no referencial do seu corpo. As duas poses do documento
// estao no referencial do robo (compile.py, _relative): local = corpo^-1 . montagem.
export function mountLocal(body: ParsedPose, mount: ParsedPose): ParsedPose {
  const inv = transpose(body.rot);
  const d: Vec3 = [mount.xyz[0] - body.xyz[0], mount.xyz[1] - body.xyz[1], mount.xyz[2] - body.xyz[2]];
  return { xyz: mulVec(inv, d), rot: mulMat(inv, mount.rot) };
}

// Faixa de tensao para ler: "9 a 12,6 V". Sem faixa (pino de terra) devolve "".
export function voltageRange(min: number | null, max: number | null): string {
  if (min === null || max === null) return "";
  const text = (v: number) => String(Math.round(v * 100) / 100).replace(".", ",");
  return min === max ? `${text(max)} V` : `${text(min)} a ${text(max)} V`;
}

// Numeros para ler: virgula decimal, como no relatorio.
export function num(x: number | null | undefined, digits?: number): string {
  if (x === null || x === undefined || !Number.isFinite(x)) return "-";
  if (digits === undefined) {
    const a = Math.abs(x);
    digits = a >= 100 ? 0 : a >= 10 ? 1 : a >= 1 ? 2 : 3;
  }
  return x.toFixed(digits).replace(".", ",");
}

export function marginText(m: number | null, asMultiple?: boolean): string {
  if (m === null) return "-";
  const multiple = asMultiple ?? m >= 2;
  if (multiple) return `${num(m + 1, 1)}×`;
  const pct = Math.round(m * 100);
  return `${pct > 0 ? "+" : pct < 0 ? "−" : ""}${Math.abs(pct)}%`;
}
