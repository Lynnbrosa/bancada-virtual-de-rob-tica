// Desenho detalhado de um corpo (GLB da pasta do projeto, campo `visual` do corpo).
// So aparencia: a fisica continua com a forma simples do documento, e a tela diz isso.
// Arquivo ausente ou ilegivel: o corpo volta para a forma simples, sem erro.

import { useEffect, useMemo, useState } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import type { Robot } from "./types";

// O nome de cada solido no GLB comeca com o material: "aluminio__placa_lateral".
const MATERIALS: Record<string, THREE.MeshStandardMaterialParameters> = {
  aluminio: { color: "#bfc4c9", metalness: 0.9, roughness: 0.42 },
  aluminio_preto: { color: "#2e3135", metalness: 0.75, roughness: 0.5 },
  aco: { color: "#dcdfe2", metalness: 1, roughness: 0.26 },
  latao: { color: "#b98a4a", metalness: 0.9, roughness: 0.34 },
  borracha: { color: "#1b1c1e", metalness: 0, roughness: 0.92 },
  plastico_preto: { color: "#232529", metalness: 0, roughness: 0.55 },
  plastico_cinza: { color: "#7d838a", metalness: 0, roughness: 0.6 },
  acrilico: { color: "#cfe6f2", metalness: 0, roughness: 0.06, transparent: true, opacity: 0.2, depthWrite: false },
  vidro: { color: "#0d1622", metalness: 0.1, roughness: 0.04, transparent: true, opacity: 0.82 },
  led: { color: "#fffaf0", emissive: "#fff3d6", emissiveIntensity: 0.9, roughness: 0.4 },
  pcb: { color: "#1d6a44", metalness: 0.1, roughness: 0.5 },
  azul: { color: "#2b78c2", metalness: 0.1, roughness: 0.4 },
  amarelo: { color: "#e0ab22", metalness: 0, roughness: 0.5 },
};
const FALLBACK = "plastico_cinza";

// Nomes maiores primeiro: "aluminio_preto__x" nao pode cair em "aluminio".
const KNOWN = Object.keys(MATERIALS).sort((a, b) => b.length - a.length);
function materialOf(object: THREE.Object3D): string {
  for (let o: THREE.Object3D | null = object; o; o = o.parent) {
    const found = KNOWN.find((name) => o!.name.startsWith(`${name}__`));
    if (found) return found;
  }
  return FALLBACK;
}

// Uma malha por material: um robo com centenas de parafusos vira poucos desenhos.
function build(root: THREE.Object3D): THREE.Group {
  // O glTF e sempre y para cima; o corpo (e a cena) sao z para cima.
  root.rotation.x = Math.PI / 2;
  root.updateMatrixWorld(true);
  const byMaterial = new Map<string, THREE.BufferGeometry[]>();
  root.traverse((object) => {
    const mesh = object as THREE.Mesh;
    if (!mesh.isMesh) return;
    const flat = mesh.geometry.index ? mesh.geometry.toNonIndexed() : mesh.geometry.clone();
    if (!flat.getAttribute("normal")) flat.computeVertexNormals();
    for (const name of Object.keys(flat.attributes)) {
      if (name !== "position" && name !== "normal") flat.deleteAttribute(name);
    }
    flat.applyMatrix4(mesh.matrixWorld);
    const material = materialOf(mesh);
    byMaterial.set(material, [...(byMaterial.get(material) ?? []), flat]);
  });
  const group = new THREE.Group();
  for (const [name, parts] of byMaterial) {
    const merged = mergeGeometries(parts);
    parts.forEach((g) => g.dispose());
    if (!merged) continue;
    const mesh = new THREE.Mesh(merged, new THREE.MeshStandardMaterial(MATERIALS[name]));
    const clear = name === "acrilico";
    mesh.castShadow = !clear;
    mesh.receiveShadow = !clear;
    if (clear) mesh.renderOrder = 2;
    group.add(mesh);
  }
  return group;
}

const cache = new Map<string, Promise<THREE.Group | null>>();
function load(project: string, file: string): Promise<THREE.Group | null> {
  const url = `/api/projects/${encodeURIComponent(project)}/visual?file=${encodeURIComponent(file)}`;
  if (!cache.has(url)) {
    cache.set(
      url,
      fetch(url)
        .then((r) => (r.ok ? r.arrayBuffer() : null))
        .then((data) => (data ? new GLTFLoader().parseAsync(data, "") : null))
        .then((gltf) => (gltf ? build(gltf.scene) : null))
        .catch(() => null),
    );
  }
  return cache.get(url)!;
}

// corpo -> desenho pronto, so dos corpos cujo arquivo existe no projeto aberto.
export function useBodyModels(robot: Robot | undefined, project: string | undefined): Map<string, THREE.Group> {
  const key = useMemo(
    () => JSON.stringify([project ?? "", (robot?.bodies ?? []).filter((b) => b.visual).map((b) => [b.name, b.visual!.file])]),
    [robot, project],
  );
  const [models, setModels] = useState<Map<string, THREE.Group>>(new Map());
  useEffect(() => {
    const [name, wanted] = JSON.parse(key) as [string, [string, string][]];
    setModels(new Map());
    if (!name || wanted.length === 0) return;
    let live = true;
    Promise.all(wanted.map(async ([body, file]) => [body, await load(name, file)] as const)).then((all) => {
      if (!live) return;
      // Copia por corpo: quatro rodas usam o mesmo arquivo em quatro lugares.
      setModels(new Map(all.flatMap(([body, model]) => (model ? [[body, model.clone(true)] as const] : []))));
    });
    return () => {
      live = false;
    };
  }, [key]);
  return models;
}
