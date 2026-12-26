// Malha de desenho dos corpos feitos na oficina (`shape: solido`). O servidor
// constroi a peca com o kernel de CAD e devolve vertices em metros no referencial
// da peca, que e o do corpo. A cena de /api/check tambem traz malhas, mas sao as
// da fisica (recentradas, com as cascas de colisao): servem de reserva enquanto
// esta resposta nao chega ou quando a peca nao pode ser construida.

import { useEffect, useMemo, useState } from "react";
import * as THREE from "three";
import { toCreasedNormals } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { api } from "./api";
import type { BodyMountPoint, Robot } from "./types";

// Aresta mais fechada que isto fica viva; mais aberta, a luz passa suave (o
// contorno de um furo, o raio de um canto).
const CREASE = (30 * Math.PI) / 180;

export interface SolidMeshes {
  // corpo -> geometria da sua peca.
  byBody: Map<string, THREE.BufferGeometry>;
  // peca -> motivo de nao ter sido construida.
  errors: Record<string, string>;
  // corpo -> pontos de fixacao da sua peca, no referencial do corpo. null enquanto
  // o servidor nao respondeu para este robo.
  points: Record<string, BodyMountPoint[]> | null;
}

const EMPTY: SolidMeshes = { byBody: new Map(), errors: {}, points: null };
const NO_SOLIDS: SolidMeshes = { byBody: new Map(), errors: {}, points: {} };

export function useSolidMeshes(robot: Robot | undefined, project: string | undefined): SolidMeshes {
  // So o que muda a forma entra na chave: mover um corpo nao refaz a malha.
  const key = useMemo(() => {
    const solids = (robot?.bodies ?? [])
      .filter((b) => b.geometry.shape === "solido")
      .map((b) => [b.name, b.geometry.piece ?? ""]);
    return solids.length > 0 ? JSON.stringify([solids, robot?.pieces ?? {}, project ?? ""]) : "";
  }, [robot, project]);
  const [meshes, setMeshes] = useState<SolidMeshes>(EMPTY);

  useEffect(() => {
    if (!key || !robot) {
      setMeshes((was) => (was.points !== null && Object.keys(was.points).length > 0 ? NO_SOLIDS : EMPTY));
      return;
    }
    const abort = new AbortController();
    const made: THREE.BufferGeometry[] = [];
    api
      .meshes(robot, project, abort.signal)
      .then((reply) => {
        const byPiece = new Map<string, THREE.BufferGeometry>();
        for (const [piece, mesh] of Object.entries(reply.meshes)) {
          const indexed = new THREE.BufferGeometry();
          indexed.setAttribute("position", new THREE.Float32BufferAttribute(mesh.vertices, 3));
          indexed.setIndex(mesh.faces);
          const geometry = toCreasedNormals(indexed, CREASE);
          indexed.dispose();
          made.push(geometry);
          byPiece.set(piece, geometry);
        }
        const byBody = new Map<string, THREE.BufferGeometry>();
        const points: Record<string, BodyMountPoint[]> = {};
        for (const [body, piece] of Object.entries(reply.bodies)) {
          const geometry = byPiece.get(piece);
          if (geometry) byBody.set(body, geometry);
          const declared = reply.mounts?.[piece] ?? [];
          if (declared.length > 0) points[body] = declared;
        }
        setMeshes({ byBody, errors: reply.errors, points });
      })
      .catch(() => {
        // Sem resposta (ou pedido cancelado): a cena desenha a malha da fisica.
      });
    return () => {
      abort.abort();
      made.forEach((g) => g.dispose());
    };
    // `key` resume o que do robo importa aqui.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  return meshes;
}
