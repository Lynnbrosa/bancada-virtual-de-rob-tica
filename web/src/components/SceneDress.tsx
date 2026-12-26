// O que veste a cena 3D: a luz de ambiente, o piso como tapete de medida (grade
// de 10 mm, marcada a cada 100 mm, com numeros), a cota do angulo da rampa, o
// rastro do chassi e a cota da distancia percorrida, e o acabamento das rodas.
// Tudo aqui e desenho por cima do que o servidor mandou: as cotas mostradas saem
// do plano desenhado e das poses dos quadros, nunca de uma conta de fisica.

import { Edges, Html, Line } from "@react-three/drei";
import { useFrame, useThree } from "@react-three/fiber";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { frameAtCursor, frameIndexAt, sim, useSim } from "../sim";
import { BLADES, LOOK } from "../sceneLook";
import type { Theme } from "../theme";
import type { Geom, Scene, SceneTrack } from "../types";
import { num, type Vec3 } from "../units";

const noRaycast = () => null;
const quat = (q: number[]) => new THREE.Quaternion(q[1], q[2], q[3], q[0]);

// Reflexo para os metais: uma sala clara gerada aqui mesmo (nenhum arquivo).
export function Surroundings({ theme, reach }: { theme: Theme; reach: number }) {
  const gl = useThree((three) => three.gl);
  const scene = useThree((three) => three.scene);
  useEffect(() => {
    const pmrem = new THREE.PMREMGenerator(gl);
    const room = new RoomEnvironment();
    const texture = pmrem.fromScene(room, 0.04).texture;
    scene.environment = texture;
    scene.environmentIntensity = 0.55;
    return () => {
      scene.environment = null;
      texture.dispose();
      pmrem.dispose();
    };
  }, [gl, scene]);
  return (
    <>
      <color attach="background" args={[theme.backdrop]} />
      {/* O tapete tem 20 m: ao longe ele some no fundo em vez de cortar no horizonte. */}
      <fog attach="fog" args={[theme.backdrop, Math.max(2.5, reach * 12), Math.max(14, reach * 60)]} />
    </>
  );
}

// Ladrilho de 1 m com 2000 px: 10 mm sao 20 px exatos, entao nenhuma linha cai
// em meio pixel. A textura repete; os numeros ficam em MatNumbers.
const TILE = 2000;

function matTexture(theme: Theme): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = TILE;
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = theme.mat;
  ctx.fillRect(0, 0, TILE, TILE);
  const step = TILE / 100;
  ctx.fillStyle = theme.matLine;
  for (let i = 1; i < 100; i++) {
    if (i % 10 === 0) continue;
    ctx.fillRect(i * step - 1, 0, 2, TILE);
    ctx.fillRect(0, i * step - 1, TILE, 2);
  }
  ctx.fillStyle = theme.matLine100;
  for (let i = 10; i < 100; i += 10) {
    ctx.fillRect(i * step - 2, 0, 4, TILE);
    ctx.fillRect(0, i * step - 2, TILE, 4);
  }
  // A linha do metro fica na borda do ladrilho: metade de cada lado.
  ctx.fillStyle = theme.matLineMeter;
  for (const edge of [0, TILE - 3]) {
    ctx.fillRect(edge, 0, 3, TILE);
    ctx.fillRect(0, edge, TILE, 3);
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

// Piso (plano ou rampa) como tapete de medida.
export function Mat({ geom, theme }: { geom: Geom; theme: Theme }) {
  const [hx, hy] = geom.size;
  const anisotropy = useThree((three) => three.gl.capabilities.getMaxAnisotropy());
  const texture = useMemo(() => matTexture(theme), [theme]);
  useEffect(() => () => texture.dispose(), [texture]);
  useEffect(() => {
    texture.anisotropy = anisotropy;
    texture.repeat.set(2 * hx, 2 * hy);
    // As linhas do metro passam pela origem do plano, qualquer que seja o tamanho.
    texture.offset.set(-(hx % 1), -(hy % 1));
    texture.needsUpdate = true;
  }, [texture, anisotropy, hx, hy]);
  return (
    <group position={geom.pos as Vec3} quaternion={quat(geom.quat)}>
      {/* Tapete sem iluminacao (a cor exata do tema) e, por cima, so a sombra. */}
      <mesh>
        <planeGeometry args={[2 * hx, 2 * hy]} />
        <meshBasicMaterial map={texture} />
      </mesh>
      <mesh receiveShadow position={[0, 0, 0.001]} raycast={noRaycast}>
        <planeGeometry args={[2 * hx, 2 * hy]} />
        <shadowMaterial transparent opacity={theme.dark ? 0.5 : 0.22} />
      </mesh>
    </group>
  );
}

const numberTextures = new Map<string, THREE.CanvasTexture>();

function numberTexture(text: string, theme: Theme): THREE.CanvasTexture {
  const key = `${theme.dark ? "d" : "l"}|${text}`;
  let texture = numberTextures.get(key);
  if (!texture) {
    const canvas = document.createElement("canvas");
    canvas.width = 192;
    canvas.height = 64;
    const ctx = canvas.getContext("2d")!;
    ctx.font = '600 44px ui-monospace, "Cascadia Mono", Consolas, monospace';
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillStyle = theme.matInk;
    ctx.fillText(text, 4, 34);
    texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.anisotropy = 8;
    numberTextures.set(key, texture);
  }
  return texture;
}

const LABEL_W = 0.066;
const LABEL_H = 0.022;
const SPAN = 7; // numeros para cada lado do robo

// Numeracao do tapete, em mm a partir da origem do plano: uma regua ao longo de X
// (do lado da camera inicial) e outra ao longo de Y, so perto do robo. Os numeros
// ficam presos ao tapete; o que anda com o robo e a janela de numeros desenhados.
export function MatNumbers(props: { geom: Geom; theme: Theme; root: THREE.Vector3; clearance: number }) {
  const { geom, theme } = props;
  const inverse = useMemo(
    () => new THREE.Matrix4().compose(new THREE.Vector3(...(geom.pos as Vec3)), quat(geom.quat), new THREE.Vector3(1, 1, 1)).invert(),
    [geom],
  );
  const [cell, setCell] = useState<[number, number]>([0, 0]);
  const local = useRef(new THREE.Vector3());
  useFrame(() => {
    local.current.copy(props.root).applyMatrix4(inverse);
    const ix = Math.round(local.current.x / 0.1);
    const iy = Math.round(local.current.y / 0.1);
    if (ix !== cell[0] || iy !== cell[1]) setCell([ix, iy]);
  });
  const margin = Math.ceil((props.clearance + 0.02) / 0.1) * 0.1;
  const row = cell[1] * 0.1 - margin;
  // A regua de Y so muda de coluna a cada 500 mm, para nao piscar enquanto o robo anda.
  const column = Math.floor((cell[0] * 0.1 - margin - 0.2) / 0.5) * 0.5;
  const labels: { key: string; x: number; y: number; text: string }[] = [];
  for (let k = cell[0] - SPAN; k <= cell[0] + SPAN; k++) {
    if (Math.abs(k * 0.1 - column) < 0.05) continue; // o canto fica com a regua de Y
    labels.push({ key: `x${k}`, x: k * 0.1 + 0.004, y: row - 0.015, text: k === 0 ? "0 mm" : String(k * 100) });
  }
  for (let k = Math.round(row / 0.1); k <= cell[1] + SPAN; k++) {
    labels.push({ key: `y${k}`, x: column + 0.004, y: k * 0.1 - 0.015, text: k === 0 ? "0 mm" : String(k * 100) });
  }
  return (
    <group position={geom.pos as Vec3} quaternion={quat(geom.quat)}>
      {labels.map((label) => (
        <mesh key={label.key} position={[label.x + LABEL_W / 2, label.y, 0.0016]} renderOrder={2} raycast={noRaycast}>
          <planeGeometry args={[LABEL_W, LABEL_H]} />
          <meshBasicMaterial map={numberTexture(label.text, theme)} transparent depthWrite={false} />
        </mesh>
      ))}
    </group>
  );
}

// Referencial das cotas: origem no chao embaixo do corpo raiz em repouso, X morro
// acima, Z na normal do piso e Y para o lado da camera inicial. `angle` e a
// inclinacao do plano desenhado, em radianos.
export interface Datum {
  origin: THREE.Vector3;
  uphill: THREE.Vector3;
  side: THREE.Vector3;
  normal: THREE.Vector3;
  basis: THREE.Quaternion;
  angle: number;
  start: THREE.Vector3;
}

export function datumOf(scene: Scene, ground: Geom): Datum | null {
  const rest = scene.rest[0];
  if (!rest || scene.uphill.length !== 3) return null;
  const normal = new THREE.Vector3(0, 0, 1).applyQuaternion(quat(ground.quat));
  const uphill = new THREE.Vector3(...(scene.uphill as Vec3));
  // Morro acima tem que estar no plano desenhado; se nao estiver, nao ha cota.
  if (Math.abs(uphill.dot(normal)) > 1e-3 || uphill.lengthSq() < 0.5) return null;
  uphill.normalize();
  const side = new THREE.Vector3().crossVectors(uphill, normal).normalize();
  const start = new THREE.Vector3(rest[0], rest[1], rest[2]);
  const height = start.clone().sub(new THREE.Vector3(...(ground.pos as Vec3))).dot(normal);
  const origin = start.clone().addScaledVector(normal, 0.0015 - height);
  const basis = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(uphill, side, normal));
  return { origin, uphill, side, normal, basis, angle: Math.acos(Math.min(1, Math.abs(normal.z))), start };
}

// Angulo da rampa cotado: a horizontal tracejada, a linha da rampa, o arco e o
// valor. O valor e o do plano que esta desenhado (a cena), nao o do formulario.
// O desenho abre para o lado de baixo da rampa: ali a horizontal fica acima do
// piso (morro acima ela entraria no chao).
export function RampAngle(props: { datum: Datum; theme: Theme; offset: number; root: THREE.Vector3 }) {
  const { datum, theme, offset } = props;
  const anchor = useRef<THREE.Group>(null);
  // A cota anda com o robo (no chao, ao lado dele): numa rampa de 20 m ela ficaria
  // para tras logo no comeco da reproducao.
  useFrame(() => {
    if (!anchor.current) return;
    anchor.current.position
      .copy(props.root)
      .addScaledVector(datum.normal, -props.root.clone().sub(datum.origin).dot(datum.normal))
      .addScaledVector(datum.side, offset);
  });
  const degrees = (datum.angle * 180) / Math.PI;
  const length = Math.max(0.12, offset);
  const parts = useMemo(() => {
    // No referencial das cotas a rampa e o eixo X; a horizontal desce `angle` em torno de Y.
    const flat = new THREE.Vector3(-Math.cos(datum.angle), 0, Math.sin(datum.angle));
    if (datum.uphill.z < 0) flat.z = -flat.z;
    const arc: Vec3[] = [];
    for (let i = 0; i <= 24; i++) {
      const v = new THREE.Vector3(-1, 0, 0).lerp(flat, i / 24).normalize().multiplyScalar(length * 0.7);
      arc.push([v.x, v.y, v.z]);
    }
    const mid = new THREE.Vector3(-1, 0, 0).lerp(flat, 0.5).normalize().multiplyScalar(length + 0.03);
    return { flat: flat.multiplyScalar(length), arc, mid };
  }, [datum, length]);
  if (degrees < 0.05) return null;
  return (
    <group ref={anchor} quaternion={datum.basis}>
      <Line points={[[0, 0, 0], [-length, 0, 0]]} color={theme.cota} lineWidth={1.5} raycast={noRaycast} />
      <Line
        points={[[0, 0, 0], [parts.flat.x, parts.flat.y, parts.flat.z]]}
        color={theme.cota}
        lineWidth={1.5}
        dashed
        dashSize={0.008}
        gapSize={0.006}
        raycast={noRaycast}
      />
      <Line points={parts.arc} color={theme.cota} lineWidth={1.5} raycast={noRaycast} />
      <Html position={parts.mid} center zIndexRange={[9, 5]} style={{ pointerEvents: "none" }}>
        <div className="cota" data-testid="cota-angle" data-degrees={degrees.toFixed(3)}>
          {num(degrees, 1)}°
        </div>
      </Html>
    </group>
  );
}

// Durante a reproducao: o rastro do corpo raiz no chao, do inicio ate o cursor,
// e a distancia cotada. A distancia e a mesma do resumo do servidor: o
// deslocamento do corpo raiz projetado na direcao morro acima.
export function Travel({ datum, theme, offset }: { datum: Datum; theme: Theme; offset: number }) {
  const s = useSim();
  const count = s.frames.length;
  const trail = useRef<any>(null);
  const far = useRef<THREE.Group>(null);
  const span = useRef<THREE.Group>(null);
  const tag = useRef<THREE.Group>(null);
  const text = useRef<HTMLDivElement>(null);
  const points = useMemo(() => {
    const frames = sim.get().frames;
    const out: Vec3[] = [];
    const p = new THREE.Vector3();
    for (const frame of frames) {
      const root = frame.poses[0];
      if (!root) continue;
      p.set(root[0], root[1], root[2]);
      // Cada ponto desce ate o chao pela normal do piso.
      p.addScaledVector(datum.normal, -p.clone().sub(datum.origin).dot(datum.normal));
      out.push([p.x, p.y, p.z]);
    }
    return out;
    // `count` entra nas dependencias: a lista de quadros cresce no mesmo array.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [count, datum]);

  // Inicio da cota: o primeiro quadro, como no resumo do servidor (nao o repouso).
  const first = count > 0 ? sim.get().frames[0].poses[0] : null;
  const start = useMemo(() => (first ? new THREE.Vector3(first[0], first[1], first[2]) : datum.start.clone()), [first, datum]);
  const origin = useMemo(
    () => start.clone().addScaledVector(datum.normal, -start.clone().sub(datum.origin).dot(datum.normal)),
    [start, datum],
  );

  useFrame(() => {
    const root = frameAtCursor()?.poses[0];
    const d = root ? new THREE.Vector3(root[0], root[1], root[2]).sub(start).dot(datum.uphill) : 0;
    const shown = Math.abs(d) > 1e-4;
    if (trail.current?.geometry) trail.current.geometry.instanceCount = Math.max(0, Math.min(points.length - 1, frameIndexAt(sim.get().cursor)));
    if (far.current) far.current.position.x = d;
    if (span.current) {
      span.current.scale.x = shown ? d : 1e-6;
      span.current.visible = shown;
    }
    if (tag.current) tag.current.position.x = d / 2;
    if (text.current) {
      const label = `${num(d * 1000, 0)} mm`;
      if (text.current.textContent !== label) text.current.textContent = label;
      text.current.dataset.meters = d.toFixed(5);
    }
  });

  const tick: Vec3[] = [
    [-0.006, offset - 0.006, 0],
    [0.006, offset + 0.006, 0],
  ];
  const extension: Vec3[] = [
    [0, offset * 0.35, 0],
    [0, offset + 0.012, 0],
  ];
  return (
    <>
      {points.length > 1 && <Line ref={trail} points={points} color={theme.accent} lineWidth={2.5} raycast={noRaycast} />}
      <group position={origin} quaternion={datum.basis}>
        <Line points={extension} color={theme.cota} lineWidth={1} raycast={noRaycast} />
        <Line points={tick} color={theme.cota} lineWidth={1.5} raycast={noRaycast} />
        <group ref={far}>
          <Line points={extension} color={theme.cota} lineWidth={1} raycast={noRaycast} />
          <Line points={tick} color={theme.cota} lineWidth={1.5} raycast={noRaycast} />
        </group>
        <group ref={span}>
          <Line points={[[0, offset, 0], [1, offset, 0]]} color={theme.cota} lineWidth={1.5} raycast={noRaycast} />
        </group>
        <group ref={tag} position={[0, offset, 0]}>
          <Html center zIndexRange={[9, 5]} style={{ pointerEvents: "none" }}>
            <div ref={text} className="cota" data-testid="cota-distance" />
          </Html>
        </group>
      </group>
    </>
  );
}

// Pas da helice em volta do cubo (eixo z do cilindro). Ver BLADES em sceneLook.ts.
export function PropellerBlades({ hub, radius, hand }: { hub: number; radius: number; hand: "left" | "right" }) {
  const span = (radius - hub) / 2;
  if (!(span > 0)) return null;
  return (
    <>
      {Array.from({ length: BLADES.count }, (_, k) => (
        <group key={k} rotation={[0, 0, (k * 2 * Math.PI) / BLADES.count]}>
          <mesh
            castShadow
            raycast={noRaycast}
            position={[hub + span, 0, 0]}
            rotation={[hand === "right" ? BLADES.pitch : -BLADES.pitch, 0, 0]}
            scale={[span * 1.05, (radius * BLADES.chord) / 2, 1]}
          >
            <circleGeometry args={[1, 28]} />
            <meshStandardMaterial {...LOOK.bronze} side={THREE.DoubleSide} />
          </mesh>
        </group>
      ))}
    </>
  );
}

// Cinta da esteira em volta das duas rodas. Por fora tem o raio que a fisica usa; a
// espessura (6% do raio) e so desenho. A cinta desenhada nao corre.
export function Belt({ track, body, edge }: { track: SceneTrack; body: string; edge: string | null }) {
  const { geometry, matrix } = useMemo(() => {
    const [a, b] = track.ends.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
    const along = b.clone().sub(a);
    const half = along.length() / 2;
    const axis = new THREE.Vector3(0, 0, 1).applyQuaternion(quat(track.quat));
    const x = along.normalize();
    const basis = new THREE.Matrix4().makeBasis(x, axis.clone().cross(x), axis);
    basis.setPosition(a.clone().add(b).multiplyScalar(0.5));
    const loop = (path: THREE.Path, r: number) => {
      path.moveTo(-half, -r);
      path.lineTo(half, -r);
      path.absarc(half, 0, r, -Math.PI / 2, Math.PI / 2, false);
      path.lineTo(-half, r);
      path.absarc(-half, 0, r, Math.PI / 2, (3 * Math.PI) / 2, false);
    };
    const shape = new THREE.Shape();
    loop(shape, track.radius + 0.0002);
    const hole = new THREE.Path();
    loop(hole, track.radius * 0.94);
    shape.holes.push(hole);
    const depth = 2 * (track.half + 0.0002);
    const g = new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: false, curveSegments: 32 });
    g.translate(0, 0, -depth / 2);
    return { geometry: g, matrix: basis };
  }, [track]);
  useEffect(() => () => geometry.dispose(), [geometry]);
  return (
    <group matrix={matrix} matrixAutoUpdate={false}>
      <mesh geometry={geometry} castShadow receiveShadow userData={{ body }}>
        <meshStandardMaterial {...LOOK.rubber} />
        {edge !== null && <Edges threshold={30} color={edge} raycast={noRaycast} />}
      </mesh>
    </group>
  );
}

// Acabamento da roda, so visual: o flanco do pneu e o cubo nas duas faces do
// cilindro que o servidor mandou. Proporcoes de desenho, sem valor fisico.
export function WheelDress({ radius, half }: { radius: number; half: number }) {
  return (
    <>
      {[1, -1].map((face) => (
        <group key={face} position={[0, 0, face * (half + 0.0003)]} rotation={[face > 0 ? 0 : Math.PI, 0, 0]}>
          <mesh raycast={noRaycast}>
            <ringGeometry args={[radius * 0.6, radius * 0.9, 64]} />
            <meshStandardMaterial {...LOOK.flank} />
          </mesh>
          <mesh raycast={noRaycast} receiveShadow>
            <circleGeometry args={[radius * 0.56, 48]} />
            <meshStandardMaterial {...LOOK.hub} />
          </mesh>
          <mesh raycast={noRaycast} position={[0, 0, 0.0002]}>
            <ringGeometry args={[radius * 0.1, radius * 0.16, 32]} />
            <meshStandardMaterial {...LOOK.rubber} />
          </mesh>
        </group>
      ))}
    </>
  );
}
