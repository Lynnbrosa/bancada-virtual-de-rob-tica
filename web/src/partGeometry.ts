// Corpo de reserva de uma peca (envelope: caixas e cilindros) em geometria do
// three.js, no referencial da peca. Usado pela vista 3D e pelas miniaturas do
// catalogo, para as duas desenharem a mesma coisa. So desenho: nenhuma cota e
// calculada aqui, todas vem do servidor em SI.

import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import type { EnvelopeShape, Part, Placement } from "./types";

// Referencial -> matriz: colunas X, Y, Z e a origem.
export function placementMatrix(at: Placement): THREE.Matrix4 {
  const [x, y, z] = [at.x, at.y, at.z].map((v) => new THREE.Vector3(v[0], v[1], v[2]));
  return new THREE.Matrix4().makeBasis(x, y, z).setPosition(at.pos[0], at.pos[1], at.pos[2]);
}

// Cilindro de z = 0 a z = length. O do three.js tem o eixo em Y: gira para Z e sobe
// meio comprimento.
function roundBar(radius: number, length: number): THREE.BufferGeometry {
  return new THREE.CylinderGeometry(radius, radius, length, 40).rotateX(Math.PI / 2).translate(0, 0, length / 2);
}

function shapeGeometry(shape: EnvelopeShape): THREE.BufferGeometry {
  let geometry: THREE.BufferGeometry;
  if (shape.shape === "box") {
    // Centrada em X e Y, cresce em +Z a partir da origem.
    const [sx, sy, sz] = shape.size;
    geometry = new THREE.BoxGeometry(sx, sy, sz).translate(0, 0, sz / 2);
  } else if (shape.flat === null) {
    geometry = roundBar(shape.diameter / 2, shape.length);
  } else {
    // Eixo D: circulo cortado por uma corda em x = flat - r (a face do chanfro fica
    // a `flat` do lado oposto, que esta em x = -r), extrudado em +Z.
    const r = shape.diameter / 2;
    const cut = Math.min(Math.max(shape.flat - r, -r), r);
    const half = Math.acos(cut / r);
    const profile = new THREE.Shape();
    profile.absarc(0, 0, r, half, 2 * Math.PI - half, false);
    profile.closePath();
    // O chanfro ocupa so os ultimos `flat_length` da ponta (z = length); o resto do
    // eixo e redondo. Os dois trechos saem numa geometria so: uma por forma do corpo.
    const cutLength = Math.min(shape.flat_length ?? shape.length, shape.length);
    const round = shape.length - cutLength;
    geometry = new THREE.ExtrudeGeometry(profile, { depth: cutLength, bevelEnabled: false, curveSegments: 32 });
    if (round > 1e-6) {
      geometry.translate(0, 0, round);
      geometry = mergeGeometries([roundBar(r, round).toNonIndexed(), geometry]);
    }
  }
  return geometry.applyMatrix4(placementMatrix(shape.at));
}

export interface PartSolids {
  solids: THREE.BufferGeometry[];
  edges: THREE.BufferGeometry[];
  // Esfera que contem o corpo todo, para enquadrar a miniatura.
  center: THREE.Vector3;
  radius: number;
}

const cache = new Map<string, PartSolids | null>();

// Geometria do corpo da peca, ou null quando a peca nao tem envelope. Uma vez por
// peca: as geometrias sao compartilhadas por todas as montagens e pela miniatura.
export function partSolids(part: Part): PartSolids | null {
  if (cache.has(part.id)) return cache.get(part.id)!;
  const envelope = part.geometry?.envelope ?? [];
  let result: PartSolids | null = null;
  if (envelope.length > 0) {
    const solids = envelope.map(shapeGeometry);
    const box = new THREE.Box3();
    for (const g of solids) {
      g.computeBoundingBox();
      box.union(g.boundingBox!);
    }
    const sphere = box.getBoundingSphere(new THREE.Sphere());
    result = {
      solids,
      edges: solids.map((g) => new THREE.EdgesGeometry(g, 30)),
      center: sphere.center,
      radius: sphere.radius,
    };
  }
  cache.set(part.id, result);
  return result;
}
