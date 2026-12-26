// Leitura de um veredito em palavras: ordem dos testes, o teste que decide, o que a
// margem quer dizer e de onde tirar o requisito que falta. Nenhuma conta nova: so
// texto e ordem sobre os campos que o servidor devolveu.

import type { Doc, Json, Verdict } from "./types";
import { num, parseAngle } from "./units";

// Do pior para o melhor, entre os testes que tem veredito. Os que ficaram sem
// veredito (nao validado, nao avaliado) nao decidem o projeto: sao contados a parte.
const SEVERITY: Verdict["status"][] = ["nao_passa", "passa_com_margem_baixa", "passa"];
export const judged = (v: Verdict) => SEVERITY.includes(v.status);

export const STATUS_CSS: Record<Verdict["status"], "ok" | "warn" | "bad" | "none"> = {
  passa: "ok",
  passa_com_margem_baixa: "warn",
  nao_passa: "bad",
  nao_validado: "none",
  nao_avaliado: "none",
};

// Pior status primeiro e, no empate, a menor margem.
const worstFirst = (a: Verdict, b: Verdict) =>
  SEVERITY.indexOf(a.status) - SEVERITY.indexOf(b.status) || (a.margin ?? Infinity) - (b.margin ?? Infinity);

export function sorted(verdicts: Verdict[]): { decided: Verdict[]; open: Verdict[] } {
  return { decided: verdicts.filter(judged).sort(worstFirst), open: verdicts.filter((v) => !judged(v)) };
}

// O teste que decide o projeto. Sem nenhum com veredito, o primeiro da lista.
export const decisive = (verdicts: Verdict[]): Verdict | null => sorted(verdicts).decided[0] ?? verdicts[0] ?? null;

export function amount(value: number | null, unit: string): string {
  if (value === null) return "-";
  if (/^[A-Z]{3}$/.test(unit)) return `${unit} ${num(value, 2)}`;
  return unit === "°" ? `${num(value, 1)}°` : `${num(value)} ${unit}`.trim();
}

// Em custo e peso o teto e da missao e o consumo e do robo; nos outros a capacidade
// e o que ha disponivel e a exigencia e o que o teste cobra.
const CEILING = new Set(["custo", "peso"]);
export const isCeiling = (v: Verdict) => CEILING.has(v.test_id);
export function sides(v: Verdict): { capacity: string; demand: string } {
  return isCeiling(v)
    ? { capacity: "Teto da missão", demand: "Este robô" }
    : { capacity: "Disponível", demand: "Exigido" };
}

// Margem = capacidade / exigencia - 1 (verdict/schema.py).
export function marginSentence(v: Verdict): string {
  if (v.margin === null) return "";
  const pct = Math.round(Math.abs(v.margin) * 100);
  if (isCeiling(v)) {
    if (v.margin < 0) return "Este robô passa do teto da missão.";
    return pct === 0 ? "Este robô está no teto da missão." : "Este robô fica abaixo do teto da missão.";
  }
  if (v.margin < 0) return `Falta ${pct}% para chegar ao que o teste exige.`;
  if (v.margin >= 2) return `O disponível é ${num(v.margin + 1, 1)} vezes o que o teste exige.`;
  return pct === 0 ? "Fica no limite do que o teste exige." : `Sobra ${pct}% acima do que o teste exige.`;
}

// Campo da missao que da o requisito do teste, quando e so isso que falta: o
// servidor calculou um dos lados e o outro depende de um campo vazio. Robo ou
// cenario que o modelo nao cobre nao entra aqui (la preencher a missao nao resolve).
const REQUIREMENT: Record<string, { key: string; label: string }> = {
  "locomocao.inclinacao_maxima": { key: "min_max_incline", label: "Subir pelo menos" },
  "locomocao.velocidade": { key: "min_speed", label: "Velocidade mínima" },
  "estabilidade.tombamento": { key: "min_max_incline", label: "Subir pelo menos" },
  "energia.autonomia_tempo": { key: "min_autonomy_time", label: "Autonomia (tempo)" },
  "energia.autonomia_distancia": { key: "min_autonomy_distance", label: "Autonomia (distância)" },
  "termico.motor_carga_continua": { key: "slope", label: "Inclinação de trabalho" },
  custo: { key: "budget", label: "Orçamento" },
  peso: { key: "max_mass", label: "Massa máxima" },
};

export function missingRequirement(v: Verdict, doc: Doc): { key: string; label: string } | null {
  if (v.status !== "nao_avaliado" || (v.capacity === null) === (v.demand === null)) return null;
  const world = ((doc.scenario.world ?? {}) as Json).type;
  if (world !== "ramp" && world !== "plane") return null;
  const need = REQUIREMENT[v.test_id];
  if (!need) return null;
  const value = doc.mission[need.key];
  const empty = need.key === "slope" ? value === undefined || parseAngle(value) === 0 : value === undefined;
  return empty ? need : null;
}

// Nome dos parametros, igual ao do relatorio HTML (report/html.py, FIELD_LABEL).
const PARAMETER: Record<string, string> = {
  friction: "atrito com o piso",
  mass: "massa",
  nominal_voltage: "tensão nominal",
  no_load_speed: "velocidade em vazio",
  no_load_current: "corrente em vazio",
  stall_torque: "torque de travamento",
  stall_current: "corrente de travamento",
  gear_ratio: "redução",
  terminal_resistance: "resistência terminal",
  rotor_inertia: "inércia do rotor",
  max_continuous_torque: "torque em carga contínua",
  thermal_resistance_winding_ambient: "resistência térmica do enrolamento",
  thermal_capacitance: "capacidade térmica",
  max_winding_temperature: "temperatura máxima do enrolamento",
  capacity: "capacidade",
  internal_resistance: "resistência interna",
  max_discharge_current: "corrente máxima de descarga",
  cutoff_voltage: "tensão de corte",
  full_charge_voltage: "tensão com carga completa",
  supply_voltage_min: "tensão mínima de alimentação",
  supply_voltage_max: "tensão máxima de alimentação",
  continuous_current: "corrente contínua",
  peak_current: "limite de corrente",
  on_resistance: "resistência de condução",
  voltage_drop: "queda de tensão",
  undervoltage_shutdown: "desligamento por subtensão",
  undervoltage_hysteresis: "histerese de subtensão",
  thermal_resistance_junction_ambient: "resistência térmica da junção",
  max_junction_temperature: "temperatura máxima da junção",
};
export const parameterLabel = (name: string) => PARAMETER[name] ?? name;

export const signed = (value: number, digits: number) => `${value < 0 ? "−" : "+"}${num(Math.abs(value), digits)}`;
