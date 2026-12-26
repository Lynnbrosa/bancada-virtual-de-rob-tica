// Colunas laterais recolhidas ou nao. Guardado no navegador: quem recolheu para ver o
// robo maior encontra a tela do mesmo jeito na proxima vez.

import { useSyncExternalStore } from "react";

export type Side = "left" | "right";
const KEY = "bancada.colunas";
const listeners = new Set<() => void>();

function stored(): Record<Side, boolean> {
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) ?? "{}") as Partial<Record<Side, unknown>>;
    return { left: saved.left === true, right: saved.right === true };
  } catch {
    return { left: false, right: false };
  }
}

// true = recolhida.
let collapsed = stored();

export function setCollapsed(side: Side, value: boolean): void {
  if (collapsed[side] === value) return;
  collapsed = { ...collapsed, [side]: value };
  try {
    localStorage.setItem(KEY, JSON.stringify(collapsed));
  } catch {
    // Navegador sem armazenamento: vale so ate fechar a pagina.
  }
  listeners.forEach((notify) => notify());
}

const subscribe = (notify: () => void) => {
  listeners.add(notify);
  return () => listeners.delete(notify);
};

export const useCollapsed = () => useSyncExternalStore(subscribe, () => collapsed);
