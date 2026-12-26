// Imagem de um robo inteiro para a primeira tela: as formas e as poses da cena que o
// servidor devolveu, com as pecas montadas, sobre o tapete de medida (linhas a cada 10
// e 100 mm, na escala do robo). So desenho; o renderizador some quando a lista acaba.

import * as THREE from "three";
import { categorySlot } from "./categories";
import { partSolids } from "./partGeometry";
import { BLADES, bodyLook, bodyRole, LOOK, partLook, type Look } from "./sceneLook";
import type { Theme } from "./theme";
import type { Geom, Part, Robot, Scene } from "./types";
import { mountLocal, parseLength, parsePose, type Vec3 } from "./units";

const WIDTH = 640;
const HEIGHT = 400;
const GRID_REACH = 1.2; // m para cada lado da origem do piso

const quat = (q: number[]) => new THREE.Quaternion(q[1], q[2], q[3], q[0]);
const at = (pos: number[], q: THREE.Quaternion) =>
  new THREE.Matrix4().compose(new THREE.Vector3(pos[0], pos[1], pos[2]), q, new THREE.Vector3(1, 1, 1));

function shapeOf(geom: Geom): THREE.BufferGeometry | null {
  const [a, b, c] = geom.size;
  if (geom.shape === "box") return new THREE.BoxGeometry(2 * a, 2 * b, 2 * c);
  if (geom.shape === "cylinder") return new THREE.CylinderGeometry(a, a, 2 * b, 48).rotateX(Math.PI / 2);
  if (geom.shape === "sphere") return new THREE.SphereGeometry(a, 32, 16);
  if (geom.shape !== "mesh" || !geom.vertices || !geom.faces) return null;
  const mesh = new THREE.BufferGeometry();
  mesh.setAttribute("position", new THREE.Float32BufferAttribute(geom.vertices, 3));
  mesh.setIndex(geom.faces);
  const flat = mesh.toNonIndexed();
  flat.computeVertexNormals();
  return flat;
}

function grid(step: number, skip: number, color: string): THREE.LineSegments {
  const points: number[] = [];
  const n = Math.round(GRID_REACH / step);
  for (let i = -n; i <= n; i++) {
    if (skip > 0 && i % skip === 0) continue;
    const c = i * step;
    points.push(c, -GRID_REACH, 0, c, GRID_REACH, 0, -GRID_REACH, c, 0, GRID_REACH, c, 0);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(points, 3));
  return new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ color }));
}

export class RobotPainter {
  private gl: THREE.WebGLRenderer | null = null;

  constructor() {
    try {
      this.gl = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
      this.gl.setSize(WIDTH, HEIGHT, false);
      this.gl.shadowMap.enabled = true;
    } catch {
      this.gl = null; // sem WebGL: o cartao fica sem imagem
    }
  }

  dispose(): void {
    this.gl?.dispose();
    this.gl?.forceContextLoss();
    this.gl = null;
  }

  paint(scene: Scene, robot: Robot, parts: Part[], theme: Theme): string | null {
    const gl = this.gl;
    if (!gl) return null;
    const world = new THREE.Scene();
    world.background = new THREE.Color(theme.mat);
    const extent = new THREE.Box3();
    const add = (geometry: THREE.BufferGeometry, matrix: THREE.Matrix4, look: Look, own: boolean) => {
      // Sem ambiente para refletir, metal puro sai preto: so a cor do material.
      const mesh = new THREE.Mesh(
        geometry,
        new THREE.MeshStandardMaterial({ color: look.color, roughness: 0.7, metalness: 0.05 }),
      );
      mesh.applyMatrix4(matrix);
      mesh.castShadow = mesh.receiveShadow = true;
      mesh.userData.own = own;
      world.add(mesh);
      extent.expandByObject(mesh);
    };

    const placed = new Map(scene.bodies.map((name, i) => [name, at(scene.rest[i], quat(scene.rest[i].slice(3)))]));
    for (const geom of scene.geoms) {
      const body = placed.get(geom.body);
      if (!body) continue; // piso, parede ou cano: aqui aparece so o robo
      const geometry = shapeOf(geom);
      if (!geometry) continue;
      const matrix = body.clone().multiply(at(geom.pos, quat(geom.quat)));
      const role = bodyRole(robot, geom);
      add(geometry, matrix, bodyLook(role), true);
      const propeller = robot.bodies.find((b) => b.name === geom.body)?.propeller;
      const tip = role === "helice" && propeller ? (parseLength(propeller.diameter) ?? 0) / 2 : 0;
      const span = (tip - geom.size[0]) / 2;
      for (let k = 0; span > 0 && k < BLADES.count; k++) {
        const pitch = propeller?.hand === "right" ? BLADES.pitch : -BLADES.pitch;
        // Duas faces: a miniatura nao liga o material dos dois lados.
        for (const turn of [0, Math.PI]) {
          const blade = new THREE.CircleGeometry(1, 20)
            .rotateX(turn)
            .scale(span * 1.05, (tip * BLADES.chord) / 2, 1)
            .rotateX(pitch)
            .translate(geom.size[0] + span, 0, 0)
            .rotateZ((k * 2 * Math.PI) / BLADES.count);
          add(blade, matrix, LOOK.bronze, true);
        }
      }
      if (geom.shape === "cylinder" && role === "roda") {
        const [radius, half] = geom.size;
        add(new THREE.CylinderGeometry(radius * 0.55, radius * 0.55, 2 * half * 1.02, 40).rotateX(Math.PI / 2), matrix, LOOK.hub, true);
      }
    }
    for (const mount of robot.mounts ?? []) {
      const part = parts.find((p) => p.id === mount.part);
      const solids = part ? partSolids(part) : null;
      const body = placed.get(mount.body);
      const bodyPose = parsePose(robot.bodies.find((b) => b.name === mount.body)?.pose);
      const pose = parsePose(mount.pose);
      if (!part || !solids || !body || !bodyPose || !pose) continue;
      const local = mountLocal(bodyPose, pose);
      const r = local.rot;
      const column = (k: 0 | 1 | 2) => new THREE.Vector3(...([r[0][k], r[1][k], r[2][k]] as Vec3));
      const matrix = body.clone().multiply(
        new THREE.Matrix4().makeBasis(column(0), column(1), column(2)).setPosition(...local.xyz),
      );
      const color = theme.categories[categorySlot(part.category) - 1];
      solids.solids.forEach((geometry, i) =>
        add(geometry, matrix, partLook(part.category, part.geometry?.envelope[i]?.name ?? "", color), false),
      );
    }
    if (extent.isEmpty()) return null;

    const sphere = extent.getBoundingSphere(new THREE.Sphere());
    const floor = scene.geoms.find((g) => g.shape === "plane");
    if (floor) {
      const ground = new THREE.Group();
      ground.add(grid(0.01, 10, theme.matLine), grid(0.1, 0, theme.matLineMeter));
      const shade = new THREE.Mesh(
        new THREE.PlaneGeometry(2 * GRID_REACH, 2 * GRID_REACH),
        new THREE.ShadowMaterial({ transparent: true, opacity: theme.dark ? 0.5 : 0.25 }),
      );
      shade.receiveShadow = true;
      shade.position.z = 0.0005;
      shade.userData.own = true;
      ground.add(shade);
      ground.applyMatrix4(at(floor.pos, quat(floor.quat)));
      world.add(ground);
    }

    world.add(new THREE.HemisphereLight(theme.sky, theme.bounce, 2.2));
    const sun = new THREE.DirectionalLight(0xffffff, 2);
    sun.position.copy(sphere.center).add(new THREE.Vector3(-0.45, -0.75, 1.6).multiplyScalar(sphere.radius * 3));
    sun.target.position.copy(sphere.center);
    sun.castShadow = true;
    sun.shadow.mapSize.set(1024, 1024);
    sun.shadow.normalBias = 0.002;
    const reach = sphere.radius * 1.6;
    Object.assign(sun.shadow.camera, { left: -reach, right: reach, top: reach, bottom: -reach, near: 0.01, far: sphere.radius * 12 });
    world.add(sun, sun.target);

    // Mesma direcao de olhar da vista 3D.
    const camera = new THREE.PerspectiveCamera(30, WIDTH / HEIGHT, 0.01, 50);
    camera.up.set(0, 0, 1);
    const distance = (sphere.radius * 0.94) / Math.sin((camera.fov * Math.PI) / 360);
    camera.position.copy(sphere.center).add(new THREE.Vector3(1.15, -1.75, 1.0).normalize().multiplyScalar(distance));
    camera.lookAt(sphere.center);
    world.fog = new THREE.Fog(theme.mat, distance + sphere.radius, distance + sphere.radius * 6);

    gl.render(world, camera);
    const url = gl.domElement.toDataURL("image/png");
    world.traverse((object) => {
      const drawn = object as THREE.Mesh | THREE.LineSegments;
      if (!(drawn as THREE.Mesh).isMesh && !(drawn as THREE.LineSegments).isLineSegments) return;
      // A geometria das pecas e compartilhada com a vista 3D (partGeometry.ts).
      if (drawn.userData.own !== false) drawn.geometry.dispose();
      (drawn.material as THREE.Material).dispose();
    });
    sun.shadow.dispose();
    return url;
  }
}
