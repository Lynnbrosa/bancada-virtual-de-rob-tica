// Modelo 3D real da peca (GLB), quando o servidor tem o arquivo do fabricante
// nesta maquina. A interface pergunta uma vez quais pecas tem modelo local e so
// pede esses; qualquer falha deixa a peca com o corpo de reserva (envelope).
// Nada vem de fora: o pedido e sempre ao proprio servidor.

import { useEffect, useState } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import type { Part } from "./types";

let listed: Promise<Set<string>> | null = null;
const models = new Map<string, Promise<THREE.Object3D | null>>();

function localModels(): Promise<Set<string>> {
  listed ??= fetch("/api/parts/models")
    .then((r) => (r.ok ? r.json() : []))
    .then((ids: string[]) => new Set(ids))
    .catch(() => new Set<string>());
  return listed;
}

async function load(id: string): Promise<THREE.Object3D | null> {
  if (!(await localModels()).has(id)) return null;
  try {
    const response = await fetch(`/api/parts/${encodeURIComponent(id)}/model.glb`);
    if (!response.ok) return null;
    const data = await response.arrayBuffer();
    const gltf = await new GLTFLoader().parseAsync(data, "");
    // O glTF e sempre y para cima; a peca (e a cena) sao z para cima.
    gltf.scene.rotation.x = Math.PI / 2;
    const root = new THREE.Group();
    root.add(gltf.scene);
    root.updateMatrixWorld(true);
    return root;
  } catch {
    return null;
  }
}

// O modelo da peca, ou null enquanto carrega, quando nao ha modelo local ou
// quando ele nao pode ser lido. So pecas com modelo registrado sao consultadas.
export function usePartModel(part: Part | undefined): THREE.Object3D | null {
  const id = part?.geometry?.model ? part.id : null;
  const [model, setModel] = useState<THREE.Object3D | null>(null);
  useEffect(() => {
    setModel(null);
    if (id === null) return;
    let live = true;
    if (!models.has(id)) models.set(id, load(id));
    models.get(id)!.then((m) => live && setModel(m));
    return () => {
      live = false;
    };
  }, [id]);
  return model;
}
