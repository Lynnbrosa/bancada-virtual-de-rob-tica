// Duracao e comando da simulacao, e o ato de simular: o mesmo para o botao ao lado da
// linha do tempo e para o da coluna direita.

import { useSyncExternalStore } from "react";
import { sim, useSim } from "./sim";
import { useStore } from "./state/store";

interface RunSettings {
  duration: string;
  throttle: string;
}

let settings: RunSettings = { duration: "5", throttle: "1" };
const listeners = new Set<() => void>();

export function setRunSettings(change: Partial<RunSettings>): void {
  settings = { ...settings, ...change };
  listeners.forEach((notify) => notify());
}

const subscribe = (notify: () => void) => {
  listeners.add(notify);
  return () => listeners.delete(notify);
};

export const useRunSettings = () => useSyncExternalStore(subscribe, () => settings);

const parsed = (input: string): number | null => {
  const n = Number(input.trim().replace(",", "."));
  return input.trim() !== "" && Number.isFinite(n) ? n : null;
};

export function useRunSim(): { run: () => void; busy: boolean } {
  const { state, dispatch } = useStore();
  const { duration, throttle } = useRunSettings();
  const s = useSim();
  const run = () => {
    if (!state.doc) return;
    const d = parsed(duration);
    const th = parsed(throttle);
    if (d === null || th === null) {
      dispatch({ type: "notice", errors: [{ where: "simulação", message: "duração e comando têm que ser números" }] });
      return;
    }
    dispatch({ type: "view", view: "sim" });
    dispatch({ type: "dock", dock: "charts" });
    sim.start(state.doc, d, th, state.revision);
  };
  return { run, busy: s.status === "connecting" || s.status === "running" };
}
