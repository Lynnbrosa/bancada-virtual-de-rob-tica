// Cores da vista 3D por tema. O three.js nao le variaveis CSS, entao os mesmos
// valores de styles.css (--cat-1 a --cat-6, --accent) estao repetidos aqui.

import { useSyncExternalStore } from "react";

export interface Theme {
  dark: boolean;
  sky: string;
  ground: string;
  bounce: string;
  grid: string;
  gridMajor: string;
  body: string;
  bodyDark: string;
  edge: string;
  accent: string;
  markerRing: string;
  categories: string[];
}

const LIGHT: Theme = {
  dark: false,
  sky: "#ffffff",
  ground: "#eeeeec",
  bounce: "#b9bbbd",
  grid: "#dcdddd",
  gridMajor: "#bfc2c4",
  body: "#d4d6d8",
  bodyDark: "#6b7075",
  edge: "#565b60",
  accent: "#1b64be",
  markerRing: "#ffffff",
  categories: ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"],
};

const DARK: Theme = {
  dark: true,
  sky: "#eceef0",
  ground: "#232527",
  bounce: "#5a5f64",
  grid: "#2e3033",
  gridMajor: "#44484c",
  body: "#8b9197",
  bodyDark: "#4a4e53",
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
