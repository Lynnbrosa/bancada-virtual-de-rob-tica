// Miniaturas do catalogo: o corpo de reserva de cada peca desenhado uma vez num
// unico renderizador fora da tela e guardado como imagem (data URL) por peca e
// por tema. Nenhuma imagem vem de fora.

import * as THREE from "three";
import { categorySlot } from "./categories";
import { partSolids } from "./partGeometry";
import { partLook } from "./sceneLook";
import type { Theme } from "./theme";
import type { Part } from "./types";

const SIZE = 144; // pixels; a miniatura aparece com 56 px de lado

let renderer: THREE.WebGLRenderer | null = null;
let unavailable = false;
const cache = new Map<string, string | null>();

function rendererOnce(): THREE.WebGLRenderer | null {
  if (renderer || unavailable) return renderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    renderer.setSize(SIZE, SIZE, false);
    renderer.setClearColor(0x000000, 0);
  } catch {
    unavailable = true;
  }
  return renderer;
}

// Imagem do corpo da peca, ou null quando a peca nao tem corpo para desenhar ou
// o navegador nao tem WebGL.
export function thumbnail(part: Part, theme: Theme): string | null {
  const key = `${part.id}|${theme.dark ? "dark" : "light"}`;
  if (cache.has(key)) return cache.get(key)!;
  const solids = partSolids(part);
  const gl = solids ? rendererOnce() : null;
  if (!solids || !gl) {
    cache.set(key, null);
    return null;
  }
  const scene = new THREE.Scene();
  scene.add(new THREE.HemisphereLight(theme.sky, theme.bounce, 2.2));
  const sun = new THREE.DirectionalLight(0xffffff, 1.8);
  sun.position.set(0.6, -0.5, 1.4);
  scene.add(sun);
  // A cor do material da cena (sem o brilho de metal: aqui nao ha ambiente para refletir).
  const envelope = part.geometry?.envelope ?? [];
  const fills = solids.solids.map(
    (_, i) =>
      new THREE.MeshStandardMaterial({
        color: partLook(part.category, envelope[i]?.name ?? "", theme.categories[categorySlot(part.category) - 1]).color,
        roughness: 0.75,
        metalness: 0.05,
      }),
  );
  const line = new THREE.LineBasicMaterial({ color: theme.edge });
  solids.solids.forEach((g, i) => scene.add(new THREE.Mesh(g, fills[i])));
  for (const g of solids.edges) scene.add(new THREE.LineSegments(g, line));

  // Mesma direcao de olhar da vista 3D, sem perspectiva: z para cima.
  const r = solids.radius * 1.08;
  const camera = new THREE.OrthographicCamera(-r, r, r, -r, 0.001, solids.radius * 8 + 1);
  camera.up.set(0, 0, 1);
  camera.position.copy(solids.center).add(new THREE.Vector3(1.6, -2.1, 1.3).normalize().multiplyScalar(solids.radius * 4));
  camera.lookAt(solids.center);
  gl.render(scene, camera);
  const url = gl.domElement.toDataURL("image/png");
  fills.forEach((m) => m.dispose());
  line.dispose();
  cache.set(key, url);
  return url;
}
