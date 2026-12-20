// Cores da vista 3D por tema. O three.js nao le variaveis CSS, entao os mesmos
// valores de styles.css (--cat-1 a --cat-6, --accent) estao repetidos aqui.

import { useSyncExternalStore } from "react";

export interface Theme {
  dark: boolean;
  sky: string;
  bounce: string;
  // Fundo da vista (o mesmo --view de styles.css) e o tapete de medida.
  backdrop: string;
  mat: string;
  matLine: string;
  matLine100: string;
  matLineMeter: string;
  matInk: string;
  // Linhas de cota desenhadas na cena.
  cota: string;
  edge: string;
  accent: string;
  markerRing: string;
  categories: string[];
}

const LIGHT: Theme = {
  dark: false,
  sky: "#ffffff",
  bounce: "#b9bbbd",
  backdrop: "#f3f3f1",
  mat: "#e4e9e5",
  matLine: "#cfd7d1",
  matLine100: "#b4c0b8",
  matLineMeter: "#8c9c93",
  matInk: "#6c7c73",
  cota: "#3a3f44",
  edge: "#565b60",
  accent: "#1b64be",
  markerRing: "#ffffff",
  categories: ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"],
};

const DARK: Theme = {
  dark: true,
  sky: "#eceef0",
  bounce: "#5a5f64",
  backdrop: "#17181a",
  mat: "#1d2522",
  matLine: "#28332f",
  matLine100: "#34433d",
  matLineMeter: "#4c6058",
  matInk: "#84998f",
  cota: "#c9ced3",
  edge: "#1b1c1e",
  accent: "#6aabf1",
  markerRing: "#141516",
  categories: ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23"],
};

const query = window.matchMedia("(prefers-color-scheme: dark)");
const subscribe = (fn: () => void) => {
  query.addEventListener("change", fn);
  return () => query.removeEventListener("change", fn);
};

export function useTheme(): Theme {
  return useSyncExternalStore(subscribe, () => query.matches) ? DARK : LIGHT;
}
