// Cena 3D da multidao. Uma malha instanciada por forma do robo: cada copia e uma
// matriz (pose do corpo no mundo dela x pose da forma no corpo) mais um deslocamento
// so de tela, que espalha as copias numa grade de largada sobre uma rampa unica.
// As poses sao as do servidor, quadro a quadro, sem interpolar.

import { OrbitControls } from "@react-three/drei";
import { Canvas, useFrame, useThree, type ThreeEvent } from "@react-three/fiber";
import { useEffect, useMemo, useRef, type RefObject } from "react";
import * as THREE from "three";
import { crowd, crowdFinished, crowdFrameIndex, crowdOffset, NOMINAL, useCrowd } from "../crowd";
import { isWheel, LOOK } from "../sceneLook";
import { useTheme, type Theme } from "../theme";
import type { CrowdStart, Geom } from "../types";
import { num } from "../units";
import { Mat, Surroundings } from "./SceneDress";

const E2E = new URLSearchParams(location.search).has("e2e");
const DRAG_PIXELS = 4;
const STILL = window.matchMedia("(prefers-reduced-motion: reduce)");
const noRaycast = () => null;

// Cor por situacao e desfecho (0 a 6). Os mesmos valores de --crowd-0 a --crowd-6 em
// styles.css: o three.js nao le variaveis CSS.
const PAINT = {
  light: ["#c3c7cb", "#00b894", "#f2a600", "#b3261e", "#6b4fc8", "#ee7fac", "#257de0"],
  dark: ["#a9afb5", "#00a888", "#e0a83a", "#f0807a", "#a08cf0", "#e24d8b", "#338ced"],
};

interface Layout {
  // Deslocamento de cada mundo na tela, x y z.
  offsets: Float32Array;
  up: THREE.Vector3;
  side: THREE.Vector3;
  normal: THREE.Vector3;
  basis: THREE.Quaternion;
  // Ponto do chao embaixo do robo nominal, em repouso.
  ground: THREE.Vector3;
  nose: number;
  width: number;
  depth: number;
  body: number;
}

function layoutOf(start: CrowdStart): Layout {
  const { scene, worlds } = start;
  const up = new THREE.Vector3(start.uphill[0], start.uphill[1], start.uphill[2]).normalize();
  const lateral = new THREE.Vector3(start.lateral[0], start.lateral[1], start.lateral[2]).normalize();
  const normal = new THREE.Vector3().crossVectors(up, lateral).normalize();
  if (normal.z < 0) normal.negate();
  const side = new THREE.Vector3().crossVectors(normal, up).normalize();
  const basis = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(up, side, normal));
  const [length, breadth] = start.size;
  const pitchF = Math.max(length * 1.5, 0.02);
  const pitchL = Math.max(breadth * 1.35, 0.02);
  // Largada mais larga do que funda.
  const columns = Math.max(1, Math.min(worlds, Math.ceil(Math.sqrt((worlds * 1.5 * pitchF) / pitchL))));
  const rows = Math.ceil(worlds / columns);
  const offsets = new Float32Array(worlds * 3);
  const middle = Math.floor((columns - 1) / 2);
  for (let w = 0; w < worlds; w++) {
    // O nominal larga no meio da primeira fileira.
    const slot = w === NOMINAL ? middle : w === middle ? NOMINAL : w;
    const row = Math.floor(slot / columns);
    const inRow = Math.min(columns, worlds - row * columns);
    // Fileiras alternadas meio passo para o lado, como numa largada.
    const across = ((slot % columns) - (inRow - 1) / 2 + (row % 2 ? 0.25 : -0.25)) * pitchL;
    const back = -row * pitchF;
    offsets[w * 3] = up.x * back + side.x * across;
    offsets[w * 3 + 1] = up.y * back + side.y * across;
    offsets[w * 3 + 2] = up.z * back + side.z * across;
  }
  const rest = scene.rest[0] ?? [0, 0, 0];
  const root = new THREE.Vector3(rest[0], rest[1], rest[2]);
  const plane = scene.geoms.find((g) => g.body === "world" && g.shape === "plane");
  const on = plane ? new THREE.Vector3(plane.pos[0], plane.pos[1], plane.pos[2]) : root;
  const ground = root.clone().addScaledVector(normal, -root.clone().sub(on).dot(normal));
  return {
    offsets,
    up,
    side,
    normal,
    basis,
    ground,
    nose: length / 2,
    width: columns * pitchL,
    depth: (rows - 1) * pitchF + length,
    body: Math.max(length, breadth),
  };
}

interface Piece {
  mesh: THREE.InstancedMesh;
  // Indice do corpo nas poses e a pose da forma no corpo (rotacao 3x3 por linhas, posicao).
  body: number;
  local: number[];
  painted: boolean;
}

function geometryOf(geom: Geom): THREE.BufferGeometry | null {
  const [a, b, c] = geom.size;
  if (geom.shape === "box") return new THREE.BoxGeometry(2 * a, 2 * b, 2 * c);
  if (geom.shape === "sphere") return new THREE.SphereGeometry(a, 16, 10);
  if (geom.shape === "cylinder") return new THREE.CylinderGeometry(a, a, 2 * b, 20).rotateX(Math.PI / 2);
  if (geom.shape === "mesh" && geom.vertices && geom.faces) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(geom.vertices, 3));
    g.setIndex(geom.faces);
    g.computeVertexNormals();
    return g;
  }
  return null;
}

interface Built {
  pieces: Piece[];
  // Cubos das rodas: usam a mesma lista de matrizes da roda.
  hubs: THREE.InstancedMesh[];
  shadow: THREE.InstancedMesh;
  dispose: () => void;
}

function build(start: CrowdStart, layout: Layout): Built {
  const n = start.worlds;
  const moving = start.scene.geoms.filter((g) => g.shape !== "plane" && g.body !== "world" && start.bodies.includes(g.body));
  const onlyWheels = moving.every(isWheel);
  const pieces: Piece[] = [];
  const hubs: THREE.InstancedMesh[] = [];
  const instanced = (geometry: THREE.BufferGeometry, material: THREE.Material) => {
    const mesh = new THREE.InstancedMesh(geometry, material, n);
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.frustumCulled = false;
    // Esfera fixa e enorme: os robos andam, e a calculada no primeiro clique envelheceria.
    mesh.boundingSphere = new THREE.Sphere(layout.ground.clone(), 1e5);
    return mesh;
  };
  for (const geom of moving) {
    const geometry = geometryOf(geom);
    if (!geometry) continue;
    const painted = onlyWheels || !isWheel(geom);
    const material = new THREE.MeshStandardMaterial(painted ? { color: "#ffffff", metalness: 0.15, roughness: 0.55 } : LOOK.rubber);
    const mesh = instanced(geometry, material);
    if (painted) {
      mesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(n * 3).fill(1), 3);
      mesh.instanceColor.setUsage(THREE.DynamicDrawUsage);
    }
    const [w, x, y, z] = geom.quat;
    const m = new THREE.Matrix4().makeRotationFromQuaternion(new THREE.Quaternion(x, y, z, w)).elements;
    pieces.push({
      mesh,
      body: start.bodies.indexOf(geom.body),
      local: [m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10], geom.pos[0], geom.pos[1], geom.pos[2]],
      painted,
    });
    if (geom.shape === "cylinder" && !painted) {
      const [a, b] = geom.size;
      const hub = instanced(
        new THREE.CylinderGeometry(a * 0.56, a * 0.56, 2 * b + 0.0012, 14).rotateX(Math.PI / 2),
        new THREE.MeshStandardMaterial(LOOK.hub),
      );
      hub.instanceMatrix = mesh.instanceMatrix;
      hub.raycast = noRaycast;
      hubs.push(hub);
    }
  }
  // Sombra de contato: uma mancha no chao por robo, em vez de mapa de sombra.
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 64;
  const ctx = canvas.getContext("2d")!;
  const fade = ctx.createRadialGradient(32, 32, 8, 32, 32, 32);
  fade.addColorStop(0, "rgba(0,0,0,0.55)");
  fade.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = fade;
  ctx.fillRect(0, 0, 64, 64);
  const texture = new THREE.CanvasTexture(canvas);
  const shadow = instanced(
    new THREE.PlaneGeometry(start.size[0] * 1.5, start.size[1] * 1.5).applyQuaternion(layout.basis),
    new THREE.MeshBasicMaterial({ map: texture, transparent: true, depthWrite: false }),
  );
  shadow.raycast = noRaycast;
  shadow.renderOrder = 1;
  const all = [...pieces.map((p) => p.mesh), ...hubs, shadow];
  return {
    pieces,
    hubs,
    shadow,
    dispose: () => {
      texture.dispose();
      for (const mesh of all) {
        mesh.geometry.dispose();
        (mesh.material as THREE.Material).dispose();
        mesh.dispose();
      }
    },
  };
}

// Escreve as matrizes de todas as copias direto nas listas da placa de video, sem
// criar objeto por copia. Sem quadro ainda, todas ficam na pose de repouso.
function place(built: Built, layout: Layout, start: CrowdStart, frame: Float32Array | null): void {
  const { worlds, bodies, scene } = start;
  const stride = bodies.length * 7;
  const { offsets, normal, ground } = layout;
  for (const piece of built.pieces) {
    const out = piece.mesh.instanceMatrix.array as Float32Array;
    const l = piece.local;
    const poses: ArrayLike<number> = frame ?? scene.rest[scene.bodies.indexOf(bodies[piece.body])] ?? [0, 0, 0, 1, 0, 0, 0];
    for (let w = 0; w < worlds; w++) {
      const i = frame ? 1 + w * stride + piece.body * 7 : 0;
      const qw = poses[i + 3], qx = poses[i + 4], qy = poses[i + 5], qz = poses[i + 6];
      const r0 = 1 - 2 * (qy * qy + qz * qz), r1 = 2 * (qx * qy - qw * qz), r2 = 2 * (qx * qz + qw * qy);
      const r3 = 2 * (qx * qy + qw * qz), r4 = 1 - 2 * (qx * qx + qz * qz), r5 = 2 * (qy * qz - qw * qx);
      const r6 = 2 * (qx * qz - qw * qy), r7 = 2 * (qy * qz + qw * qx), r8 = 1 - 2 * (qx * qx + qy * qy);
      const o = w * 16;
      for (let c = 0; c < 3; c++) {
        out[o + c * 4] = r0 * l[c] + r1 * l[3 + c] + r2 * l[6 + c];
        out[o + c * 4 + 1] = r3 * l[c] + r4 * l[3 + c] + r5 * l[6 + c];
        out[o + c * 4 + 2] = r6 * l[c] + r7 * l[3 + c] + r8 * l[6 + c];
        out[o + c * 4 + 3] = 0;
      }
      out[o + 12] = r0 * l[9] + r1 * l[10] + r2 * l[11] + poses[i] + offsets[w * 3];
      out[o + 13] = r3 * l[9] + r4 * l[10] + r5 * l[11] + poses[i + 1] + offsets[w * 3 + 1];
      out[o + 14] = r6 * l[9] + r7 * l[10] + r8 * l[11] + poses[i + 2] + offsets[w * 3 + 2];
      out[o + 15] = 1;
    }
    piece.mesh.instanceMatrix.needsUpdate = true;
  }
  const out = built.shadow.instanceMatrix.array as Float32Array;
  const poses: ArrayLike<number> = frame ?? scene.rest[0] ?? [0, 0, 0];
  for (let w = 0; w < worlds; w++) {
    const i = frame ? 1 + w * stride : 0;
    const x = poses[i], y = poses[i + 1], z = poses[i + 2];
    const h = (x - ground.x) * normal.x + (y - ground.y) * normal.y + (z - ground.z) * normal.z - 0.002;
    const o = w * 16;
    out[o] = out[o + 5] = out[o + 10] = out[o + 15] = 1;
    out[o + 12] = x - h * normal.x + offsets[w * 3];
    out[o + 13] = y - h * normal.y + offsets[w * 3 + 1];
    out[o + 14] = z - h * normal.z + offsets[w * 3 + 2];
  }
  built.shadow.instanceMatrix.needsUpdate = true;
}

function paint(built: Built, start: CrowdStart, palette: THREE.Color[], frame: Float32Array | null): void {
  const outcomes = crowdFinished() ? crowd.get().end!.outcomes : null;
  const from = crowdOffset("situation");
  for (const piece of built.pieces) {
    if (!piece.painted) continue;
    const out = piece.mesh.instanceColor!.array as Float32Array;
    for (let w = 0; w < start.worlds; w++) {
      const color = palette[outcomes ? outcomes[w] : frame ? frame[from + w] : 0] ?? palette[0];
      out[w * 3] = color.r;
      out[w * 3 + 1] = color.g;
      out[w * 3 + 2] = color.b;
    }
    piece.mesh.instanceColor!.needsUpdate = true;
  }
}

// Faixa pintada na rampa, atravessada, com o texto logo acima dela.
function Stripe(props: { x: number; layout: Layout; theme: Theme; checker: boolean; text: string }) {
  const { layout, theme, checker, text } = props;
  const band = Math.max(0.04, layout.body * (checker ? 0.6 : 0.2));
  const width = layout.width + layout.body;
  const height = layout.body * 1.1;
  const [strip, words, aspect] = useMemo(() => {
    const a = document.createElement("canvas");
    a.width = a.height = 32;
    const ink = a.getContext("2d")!;
    ink.fillStyle = checker ? "#ffffff" : theme.cota;
    ink.fillRect(0, 0, 32, 32);
    if (checker) {
      ink.fillStyle = "#1b1d1f";
      ink.fillRect(0, 0, 16, 16);
      ink.fillRect(16, 16, 16, 16);
    }
    const t = new THREE.CanvasTexture(a);
    t.wrapS = THREE.RepeatWrapping;
    t.magFilter = THREE.NearestFilter;
    t.colorSpace = THREE.SRGBColorSpace;
    t.repeat.set(checker ? Math.round(width / band) : 1, 1);
    const b = document.createElement("canvas");
    const font = '600 72px ui-sans-serif, "Segoe UI", system-ui, sans-serif';
    const ctx = b.getContext("2d")!;
    ctx.font = font;
    b.width = Math.ceil(ctx.measureText(text).width) + 16;
    b.height = 96;
    // Mudar o tamanho do canvas zera o contexto.
    ctx.font = font;
    ctx.fillStyle = theme.cota;
    ctx.textBaseline = "middle";
    ctx.fillText(text, 8, 50);
    const u = new THREE.CanvasTexture(b);
    u.colorSpace = THREE.SRGBColorSpace;
    u.anisotropy = 8;
    return [t, u, b.width / b.height] as const;
  }, [theme, checker, width, band, text]);
  useEffect(
    () => () => {
      strip.dispose();
      words.dispose();
    },
    [strip, words],
  );
  // No plano da rampa: X morro acima. O texto se le de quem olha de baixo para cima.
  return (
    <group position={[props.x, 0, 0]} rotation={[0, 0, -Math.PI / 2]}>
      <mesh position={[0, band / 2, 0.003]} raycast={noRaycast} renderOrder={2}>
        <planeGeometry args={[width, band]} />
        <meshBasicMaterial map={strip} transparent depthWrite={false} polygonOffset polygonOffsetFactor={-2} />
      </mesh>
      <mesh position={[Math.min(layout.width * 0.25, layout.body * 7), band + height * 0.62, 0.003]} raycast={noRaycast} renderOrder={2}>
        <planeGeometry args={[height * aspect, height]} />
        <meshBasicMaterial map={words} transparent depthWrite={false} polygonOffset polygonOffsetFactor={-2} />
      </mesh>
    </group>
  );
}

// A rampa como um solido: o tapete de medida em cima e as laterais ate o chao.
function Ramp({ layout, theme, low, high }: { layout: Layout; theme: Theme; low: number; high: number }) {
  const half = Math.ceil(layout.width / 2 + layout.body * 1.5);
  const top = useMemo<Geom>(() => {
    const center = layout.ground.clone().addScaledVector(layout.up, (low + high) / 2);
    const q = layout.basis;
    return { body: "world", shape: "plane", size: [(high - low) / 2, half, 0], pos: center.toArray(), quat: [q.w, q.x, q.y, q.z] };
  }, [layout, low, high, half]);
  const sides = useMemo(() => {
    const at = (x: number, y: number) => layout.ground.clone().addScaledVector(layout.up, x).addScaledVector(layout.side, y);
    const loop = [at(low, half), at(low, -half), at(high, -half), at(high, half)];
    const floor = Math.min(...loop.map((p) => p.z)) - 0.04;
    const points: THREE.Vector3[] = [];
    const drop = (p: THREE.Vector3) => new THREE.Vector3(p.x, p.y, floor);
    loop.forEach((p, i) => {
      const next = loop[(i + 1) % 4];
      points.push(p, drop(p), next, next, drop(p), drop(next));
    });
    return { geometry: new THREE.BufferGeometry().setFromPoints(points), floor };
  }, [layout, low, high, half]);
  useEffect(() => () => sides.geometry.dispose(), [sides]);
  return (
    <>
      <Mat geom={top} theme={theme} />
      <mesh geometry={sides.geometry} dispose={null} raycast={noRaycast}>
        <meshBasicMaterial color={theme.matLine100} side={THREE.DoubleSide} />
      </mesh>
      <mesh position={[layout.ground.x, layout.ground.y, sides.floor - 0.002]} raycast={noRaycast}>
        <planeGeometry args={[600, 600]} />
        <meshBasicMaterial color={theme.dark ? "#1d1f21" : "#e9e9e6"} />
      </mesh>
    </>
  );
}

// Enquadra a largada e a meta da primeira fileira de perto: numa multidao grande as
// fileiras do fundo e as pontas ficam fora, para os robos aparecerem grandes.
function frameAll(camera: THREE.PerspectiveCamera, layout: Layout, goal: number): THREE.Vector3 {
  const corners: THREE.Vector3[] = [];
  const wide = Math.min(layout.width, layout.body * 17);
  for (const x of [-Math.min(layout.depth, layout.body * 7), layout.nose + goal + layout.body * 2])
    for (const y of [-0.5, 0.5])
      for (const z of [0, layout.body])
        corners.push(
          layout.ground.clone().addScaledVector(layout.up, x).addScaledVector(layout.side, y * wide).addScaledVector(layout.normal, z),
        );
  const center = corners.reduce((sum, p) => sum.add(p), new THREE.Vector3()).multiplyScalar(1 / corners.length);
  // De baixo e de lado, rente a rampa.
  const from = new THREE.Vector3().addScaledVector(layout.up, -0.62).addScaledVector(layout.side, -0.74).addScaledVector(layout.normal, 0.3).normalize();
  const p = new THREE.Vector3();
  for (let far = layout.body * 3; far < 300; far *= 1.03) {
    camera.position.copy(center).addScaledVector(from, far);
    camera.lookAt(center);
    camera.updateMatrixWorld();
    if (corners.every((c) => p.copy(c).project(camera).z < 1 && Math.abs(p.x) < 1 && Math.abs(p.y) < 0.95)) break;
  }
  return center;
}

function CrowdScene({ start, run, theme, tags }: { start: CrowdStart; run: number; theme: Theme; tags: RefObject<HTMLDivElement | null> }) {
  const s = useCrowd();
  const layout = useMemo(() => layoutOf(start), [start]);
  const built = useMemo(() => build(start, layout), [start, layout]);
  useEffect(() => () => built.dispose(), [built]);
  const palette = useMemo(() => PAINT[theme.dark ? "dark" : "light"].map((c) => new THREE.Color(c)), [theme]);
  const camera = useThree((three) => three.camera) as THREE.PerspectiveCamera;
  const size = useThree((three) => three.size);
  const controls = useRef<any>(null);
  const ring = useRef<THREE.Mesh>(null);
  const drawn = useRef("");
  const scratch = useMemo(() => new THREE.Vector3(), []);
  // Quanto a camera ja andou morro acima atras da multidao, ate o usuario mexer nela.
  const followed = useRef(0);
  const touched = useRef(false);

  // Outra corrida com a mesma grade mantem a camera onde o usuario deixou.
  const framing = `${start.worlds}|${start.size.join()}|${start.angle_deg}|${start.goal}`;
  useEffect(() => {
    const center = frameAll(camera, layout, start.goal);
    followed.current = 0;
    touched.current = STILL.matches;
    controls.current?.target.copy(center);
    controls.current?.update();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [framing]);

  // A rampa cobre ate onde o robo mais longe chegou, em passos de 2 m.
  const farthest = s.spread.length ? s.spread[s.spread.length - 1] : null;
  const ahead = Math.max(start.goal + 1, farthest ? farthest[2] + 0.5 : 0);
  const behind = layout.depth + Math.max(0.6, farthest ? 0.5 - farthest[0] : 0);
  const high = 2 * Math.ceil((ahead + layout.nose) / 2);
  const low = -2 * Math.ceil(behind / 2);

  // Onde esta, na tela 3D, o corpo raiz de um robo no quadro mostrado.
  const rootOf = (world: number, out: THREE.Vector3) => {
    const frame = crowd.get().frames[crowdFrameIndex()];
    const i = frame ? 1 + world * start.bodies.length * 7 : 0;
    const p: ArrayLike<number> = frame ?? start.scene.rest[0] ?? [0, 0, 0];
    const o = layout.offsets;
    return out.set(p[i] + o[world * 3], p[i + 1] + o[world * 3 + 1], p[i + 2] + o[world * 3 + 2]);
  };

  useFrame((_, delta) => {
    const index = crowdFrameIndex();
    const spread = crowd.get().spread[index];
    if (spread && !touched.current && controls.current) {
      // Um terco do que a mediana andou: a multidao avanca na tela e a meta nao some.
      const want = Math.max(0, spread[1]) / 3;
      const step = (want - followed.current) * (1 - Math.exp(-2 * Math.min(delta, 0.1)));
      followed.current += step;
      camera.position.addScaledVector(layout.up, step);
      controls.current.target.addScaledVector(layout.up, step);
      controls.current.update();
    }
    const key = `${run}|${index}|${crowdFinished()}|${theme.dark}`;
    if (key !== drawn.current) {
      drawn.current = key;
      const frame = crowd.get().frames[index] ?? null;
      place(built, layout, start, frame);
      paint(built, start, palette, frame);
    }
    const selected = crowd.get().selected;
    if (ring.current) {
      ring.current.visible = selected !== null;
      if (selected !== null) {
        rootOf(selected, scratch);
        const h = (scratch.x - layout.ground.x) * layout.normal.x + (scratch.y - layout.ground.y) * layout.normal.y + (scratch.z - layout.ground.z) * layout.normal.z;
        ring.current.position.copy(scratch).addScaledVector(layout.normal, 0.004 - h);
      }
    }
    // Rotulos em HTML comum por cima da tela: o nominal e o robo escolhido.
    tags.current?.querySelectorAll<HTMLElement>("[data-world]").forEach((tag) => {
      const p = rootOf(Number(tag.dataset.world), scratch).addScaledVector(layout.normal, layout.body * 0.55).project(camera);
      tag.style.visibility = p.z < 1 && Math.abs(p.x) < 1 && Math.abs(p.y) < 1 ? "visible" : "hidden";
      tag.style.transform = `translate(${(((p.x + 1) / 2) * size.width).toFixed(1)}px, ${(((1 - p.y) / 2) * size.height).toFixed(1)}px) translate(-50%, -100%)`;
    });
  });

  // Gancho do teste automatico (so com ?e2e na URL): onde clicar para achar um robo.
  if (E2E)
    (window as unknown as { __bancadaCrowdPoint?: unknown }).__bancadaCrowdPoint = (world: number) => {
      const p = rootOf(world, new THREE.Vector3()).project(camera);
      return [((p.x + 1) / 2) * size.width, ((1 - p.y) / 2) * size.height];
    };

  const pick = (e: ThreeEvent<MouseEvent>) => {
    if (e.delta > DRAG_PIXELS || e.instanceId === undefined) return;
    e.stopPropagation();
    crowd.select(e.instanceId);
  };
  return (
    <>
      <Surroundings theme={theme} reach={Math.max(1, Math.hypot(layout.width, layout.depth) / 5)} />
      {/* Luz mais baixa que a da vista 3D: a cor do robo tem que bater com a da legenda. */}
      <hemisphereLight args={[theme.sky, theme.bounce, 0.7]} position={[0, 0, 1]} />
      <directionalLight intensity={1.2} position={[-3, -5, 8]} />
      <Ramp layout={layout} theme={theme} low={low} high={high} />
      <group position={layout.ground} quaternion={layout.basis}>
        <Stripe x={layout.nose} layout={layout} theme={theme} checker={false} text="Largada" />
        <Stripe x={layout.nose + start.goal} layout={layout} theme={theme} checker text={`Meta da 1ª fileira: ${num(start.goal, 2)} m`} />
      </group>
      <primitive object={built.shadow} dispose={null} />
      {built.pieces.map((piece, i) => (
        <primitive key={`p${run}-${i}`} object={piece.mesh} dispose={null} onClick={pick} />
      ))}
      {built.hubs.map((mesh, i) => (
        <primitive key={`h${run}-${i}`} object={mesh} dispose={null} />
      ))}
      <mesh ref={ring} quaternion={layout.basis} visible={false} renderOrder={5} raycast={noRaycast}>
        <ringGeometry args={[layout.body * 0.78, layout.body * 0.92, 48]} />
        <meshBasicMaterial color={theme.accent} transparent depthTest={false} side={THREE.DoubleSide} />
      </mesh>
      <OrbitControls
        ref={controls}
        onStart={() => {
          touched.current = true;
        }}
        makeDefault enableDamping={false} minDistance={0.2} maxDistance={150} />
    </>
  );
}

export function CrowdView({ start, run }: { start: CrowdStart; run: number }) {
  const s = useCrowd();
  const theme = useTheme();
  const tags = useRef<HTMLDivElement>(null);
  const downAt = useRef<[number, number]>([0, 0]);
  return (
    <div
      className="crowd-canvas"
      data-testid="crowd-canvas"
      onPointerDownCapture={(e) => {
        downAt.current = [e.clientX, e.clientY];
      }}
    >
      <Canvas
        flat
        dpr={[1, 2]}
        camera={{ position: [-4, -4, 2], up: [0, 0, 1], fov: 34, near: 0.05, far: 600 }}
        onPointerMissed={(e) => {
          if (Math.hypot(e.clientX - downAt.current[0], e.clientY - downAt.current[1]) <= DRAG_PIXELS) crowd.select(null);
        }}
      >
        <CrowdScene start={start} run={run} theme={theme} tags={tags} />
      </Canvas>
      <div ref={tags} className="crowd-tags" aria-hidden>
        {/* Um rotulo por vez: os dois podem cair no mesmo lugar da tela. */}
        <span className="cota" data-world={s.selected ?? NOMINAL}>
          {s.selected === null || s.selected === NOMINAL ? "robô nominal" : `robô ${s.selected}`}
        </span>
      </div>
    </div>
  );
}
