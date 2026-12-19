// Vista 3D da oficina: a peca construida pelo servidor em cima de uma bancada
// milimetrada (1 mm, traco forte a cada 10 mm), com os pontos de fixacao que o
// documento declara. So desenho: a malha, a caixa e os pontos vem do servidor.

import { Edges, Html, OrbitControls } from "@react-three/drei";
import { Canvas, useThree } from "@react-three/fiber";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { toCreasedNormals } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { mountTypeLabel } from "../categories";
import { placementMatrix } from "../partGeometry";
import { LOOK } from "../sceneLook";
import type { BuildOk } from "../shop/doc";
import { useTheme, type Theme } from "../theme";
import type { MountPointInfo } from "../types";
import { Surroundings } from "./SceneDress";

const E2E = new URLSearchParams(location.search).has("e2e");
const CREASE = (30 * Math.PI) / 180;
const noRaycast = () => null;
// Ladrilho de 100 mm com 1000 px: 1 mm sao 10 px exatos.
const TILE = 1000;
const TILE_M = 0.1;
const BENCH_M = 1.2;

function benchTexture(theme: Theme): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = TILE;
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = theme.mat;
  ctx.fillRect(0, 0, TILE, TILE);
  const step = TILE / 100;
  ctx.fillStyle = theme.matLine;
  for (let i = 1; i < 100; i++) {
    if (i % 10 === 0) continue;
    ctx.fillRect(i * step, 0, 1, TILE);
    ctx.fillRect(0, i * step, TILE, 1);
  }
  ctx.fillStyle = theme.matLine100;
  for (let i = 10; i < 100; i += 10) {
    ctx.fillRect(i * step - 1, 0, 2, TILE);
    ctx.fillRect(0, i * step - 1, TILE, 2);
  }
  // A linha dos 100 mm fica na borda do ladrilho: metade de cada lado.
  ctx.fillStyle = theme.matLineMeter;
  for (const edge of [0, TILE - 2]) {
    ctx.fillRect(edge, 0, 2, TILE);
    ctx.fillRect(0, edge, TILE, 2);
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.repeat.set(BENCH_M / TILE_M, BENCH_M / TILE_M);
  return texture;
}

// A bancada fica na face de baixo da peca; as linhas de 100 mm passam por x = 0 e
// y = 0 do referencial da peca.
function Bench({ theme, z }: { theme: Theme; z: number }) {
  const anisotropy = useThree((three) => three.gl.capabilities.getMaxAnisotropy());
  const texture = useMemo(() => benchTexture(theme), [theme]);
  useEffect(() => {
    texture.anisotropy = anisotropy;
    texture.needsUpdate = true;
    return () => texture.dispose();
  }, [texture, anisotropy]);
  return (
    <group position={[0, 0, z]}>
      <mesh raycast={noRaycast}>
        <planeGeometry args={[BENCH_M, BENCH_M]} />
        <meshBasicMaterial map={texture} />
      </mesh>
      <mesh receiveShadow position={[0, 0, 0.00005]} raycast={noRaycast}>
        <planeGeometry args={[BENCH_M, BENCH_M]} />
        <shadowMaterial transparent opacity={theme.dark ? 0.5 : 0.2} />
      </mesh>
    </group>
  );
}

// Origem do referencial da peca: tres tracos de 10 mm (x, y, z).
function Origin({ theme }: { theme: Theme }) {
  const axes: [number, number, number][] = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  return (
    <group>
      {axes.map((axis, i) => {
        const geometry = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(0, 0, 0),
          new THREE.Vector3(axis[0] * 0.01, axis[1] * 0.01, axis[2] * 0.01),
        ]);
        return (
          <lineSegments key={i} geometry={geometry} renderOrder={11} raycast={noRaycast}>
            <lineBasicMaterial color={theme.categories[[1, 5, 0][i]]} depthTest={false} transparent />
          </lineSegments>
        );
      })}
    </group>
  );
}

function MountGizmo({ info, theme, label }: { info: MountPointInfo; theme: Theme; label: boolean }) {
  const matrix = useMemo(() => placementMatrix(info.at), [info]);
  const circle = info.type === "circulo_de_furos" && info.circle_diameter !== null;
  const radius = circle ? info.circle_diameter! / 2 : info.diameter !== null ? info.diameter / 2 + 0.001 : 0.004;
  const hole = Math.max((info.hole_diameter ?? 0) / 2, 0.0015);
  const holes = circle ? Array.from({ length: info.count ?? 0 }, (_, k) => (2 * Math.PI * k) / (info.count ?? 1)) : [];
  const material = <meshBasicMaterial color={theme.accent} depthTest={false} transparent side={THREE.DoubleSide} />;
  return (
    <group matrix={matrix} matrixAutoUpdate={false} userData={{ shopMount: info.name }}>
      <mesh renderOrder={12} raycast={noRaycast}>
        <ringGeometry args={[radius, radius + 0.0006, 48]} />
        {material}
      </mesh>
      {holes.map((angle) => (
        <mesh key={angle} renderOrder={12} raycast={noRaycast} position={[radius * Math.cos(angle), radius * Math.sin(angle), 0]}>
          <circleGeometry args={[hole, 16]} />
          {material}
        </mesh>
      ))}
      {/* A normal do ponto: para onde a outra peca encosta. */}
      <mesh renderOrder={12} raycast={noRaycast} position={[0, 0, 0.005]} rotation={[Math.PI / 2, 0, 0]}>
        <cylinderGeometry args={[0.0003, 0.0003, 0.01, 8]} />
        {material}
      </mesh>
      {label && (
        <Html position={[0, 0, 0.011]} center zIndexRange={[20, 10]} style={{ pointerEvents: "none" }}>
          <div className="marker-label" data-testid={`shop-mount-${info.name}`}>
            <strong>{info.name}</strong>
            <span>{mountTypeLabel(info.type)}</span>
          </div>
        </Html>
      )}
    </group>
  );
}

function Piece({ build, theme, fitKey }: { build: BuildOk; theme: Theme; fitKey: number }) {
  const three = useThree();
  const controls = useRef<any>(null);
  const geometry = useMemo(() => {
    const indexed = new THREE.BufferGeometry();
    indexed.setAttribute("position", new THREE.Float32BufferAttribute(build.mesh.vertices, 3));
    indexed.setIndex(build.mesh.faces);
    const creased = toCreasedNormals(indexed, CREASE);
    indexed.dispose();
    return creased;
  }, [build.mesh]);
  useEffect(() => () => geometry.dispose(), [geometry]);
  // Os rotulos HTML entram um quadro depois da cena: montados junto com o canvas,
  // eles disputam com a ligacao dos eventos e um deles fica vazio.
  const [labels, setLabels] = useState(false);
  useEffect(() => {
    const id = requestAnimationFrame(() => setLabels(true));
    return () => cancelAnimationFrame(id);
  }, []);

  if (E2E) {
    (window as unknown as { __bancadaShop?: unknown }).__bancadaShop = {
      camera: three.camera,
      scene: three.scene,
      canvas: three.gl.domElement,
    };
  }

  // Enquadra ao abrir uma peca (fitKey muda); editar um parametro nao mexe na camera.
  const box = build.bounding_box;
  const boxRef = useRef(box);
  boxRef.current = box;
  useEffect(() => {
    const { min, max } = boxRef.current;
    const centre = new THREE.Vector3((min[0] + max[0]) / 2, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2);
    const radius = Math.max(0.01, Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) / 2);
    const camera = three.camera as THREE.PerspectiveCamera;
    // O campo de visao e vertical: numa vista mais alta que larga, afasta para caber.
    const narrow = Math.max(1, 1 / Math.max(0.2, camera.aspect));
    const distance = (radius / Math.sin((camera.fov * Math.PI) / 360)) * 1.25 * narrow;
    const direction = new THREE.Vector3(0.62, -0.72, 0.5).normalize();
    camera.position.copy(centre).addScaledVector(direction, distance);
    camera.near = Math.max(0.0005, distance / 200);
    camera.far = 20;
    camera.updateProjectionMatrix();
    three.invalidate();
    if (controls.current) {
      controls.current.target.copy(centre);
      controls.current.update();
    }
    // So ao trocar de peca.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fitKey]);

  const reach = Math.max(0.05, box.max[0] - box.min[0], box.max[1] - box.min[1], box.max[2] - box.min[2]);
  return (
    <>
      <Surroundings theme={theme} reach={Math.max(0.3, reach)} />
      <hemisphereLight args={[theme.sky, theme.bounce, 0.55]} />
      <directionalLight
        castShadow
        position={[box.max[0] + reach * 0.8, box.min[1] - reach * 1.1, box.max[2] + reach * 2]}
        intensity={1.9}
        shadow-mapSize={[2048, 2048]}
        shadow-camera-left={-reach * 1.5}
        shadow-camera-right={reach * 1.5}
        shadow-camera-top={reach * 1.5}
        shadow-camera-bottom={-reach * 1.5}
        shadow-camera-near={0.001}
        shadow-camera-far={reach * 8}
        shadow-bias={-0.0002}
      />
      <Bench theme={theme} z={box.min[2]} />
      <mesh geometry={geometry} dispose={null} castShadow receiveShadow userData={{ shopPiece: true }}>
        <meshStandardMaterial {...LOOK.aluminum} />
        <Edges threshold={30} color={theme.edge} raycast={noRaycast} />
      </mesh>
      <Origin theme={theme} />
      {build.mounts.map((m) => (
        <MountGizmo key={m.info.name} info={m.info} theme={theme} label={labels} />
      ))}
      <OrbitControls ref={controls} makeDefault enableDamping={false} minDistance={0.01} maxDistance={3} />
    </>
  );
}

export function ShopView({ build, fitKey }: { build: BuildOk; fitKey: number }) {
  const theme = useTheme();
  return (
    <Canvas
      shadows="percentage"
      flat
      // A peca fica parada: so redesenha quando algo muda (camera, peca, tema).
      frameloop="demand"
      dpr={[1, 2]}
      camera={{ position: [0.12, -0.14, 0.1], up: [0, 0, 1], fov: 38, near: 0.001, far: 20 }}
    >
      <Piece build={build} theme={theme} fitKey={fitKey} />
    </Canvas>
  );
}
