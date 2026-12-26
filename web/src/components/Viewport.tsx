// Vista 3D. Desenha a cena que o servidor devolveu (formas no referencial de
// cada corpo, pose de cada corpo no mundo) e nada mais: nenhuma fisica aqui.
// Convencoes do servidor: z para cima, metros, quaternio (w, x, y, z); o three.js
// quer (x, y, z, w) e cilindro ao longo de y, por isso as conversoes abaixo.

import { Edges, Html, OrbitControls, TransformControls } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { RotateCcw, RotateCw, X } from "lucide-react";
import { Component, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import * as THREE from "three";
import { errorsOf } from "../api";
import { useBodyModels } from "../bodyModel";
import { categoryLabel, categorySlot, mountTypeLabel } from "../categories";
import { refit, type FitTarget } from "../fit";
import { partSolids, placementMatrix } from "../partGeometry";
import { usePartModel } from "../partModel";
import { bodyLook, bodyRole, LOOK, partLook } from "../sceneLook";
import { frameAtCursor, useCursor, useSim } from "../sim";
import { useSolidMeshes } from "../solidMesh";
import { structureKey, useStore } from "../state/store";
import { useTheme, type Theme } from "../theme";
import type { EnvelopeShape, Geom, Mount, MountPointInfo, Part, Robot, Scene } from "../types";
import { bodyLocalToRobot, mmVec, mountLocal, mulVec, num, parseLength, parsePose, type Vec3 } from "../units";
import { newMount, PART_MIME, usePlaceByFit } from "./Catalog";
import { Belt, datumOf, Mat, MatNumbers, PropellerBlades, RampAngle, Surroundings, Travel, WheelDress } from "./SceneDress";
import { ICON, IconButton } from "./ui";
import { CheckWaiting } from "./Waiting";

// Tem que valer antes de criar camera e controles: z e o "para cima".
THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

const MARKER_RADIUS = 0.008;
const DRAG_PIXELS = 4;
// Soltar uma peca a ate esta distancia (na tela) de um ponto de fixacao pede o
// encaixe nesse ponto. E distancia de mira, nao uma cota do robo.
const SNAP_PIXELS = 36;

// Um clique numa seta do gizmo tambem chega a cena como clique: sem isto ele
// trocaria ou limparia a selecao.
let gizmoReleasedAt = -Infinity;
const gizmoJustReleased = () => performance.now() - gizmoReleasedAt < 300;
const E2E = new URLSearchParams(location.search).has("e2e");
// Arestas e pontos de fixacao sao so desenho: nao entram na mira do ponteiro.
// (Sem isto uma linha conta como atingida a ate 1 m do raio e rouba o clique.)
const noRaycast = () => null;

function quat(q: number[]): THREE.Quaternion {
  return new THREE.Quaternion(q[1], q[2], q[3], q[0]);
}

function GeomMesh({ geom, robot, edge }: { geom: Geom; robot: Robot | null; edge: string | null }) {
  const role = bodyRole(robot, geom);
  const propeller = role === "helice" ? robot?.bodies.find((b) => b.name === geom.body)?.propeller : null;
  const diameter = propeller ? parseLength(propeller.diameter) : null;
  const meshGeometry = useMemo(() => {
    if (geom.shape !== "mesh" || !geom.vertices || !geom.faces) return null;
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(geom.vertices, 3));
    g.setIndex(geom.faces);
    g.computeVertexNormals();
    return g;
  }, [geom]);
  const [a, b, c] = geom.size;
  return (
    <group position={geom.pos as Vec3} quaternion={quat(geom.quat)}>
      <mesh
        castShadow
        receiveShadow
        userData={{ body: geom.body }}
        rotation={geom.shape === "cylinder" ? [Math.PI / 2, 0, 0] : [0, 0, 0]}
        geometry={meshGeometry ?? undefined}
      >
        {/* Tamanhos do servidor sao meias dimensoes. */}
        {geom.shape === "box" && <boxGeometry args={[2 * a, 2 * b, 2 * c]} />}
        {geom.shape === "cylinder" && <cylinderGeometry args={[a, a, 2 * b, 48]} />}
        {geom.shape === "sphere" && <sphereGeometry args={[a, 32, 16]} />}
        <meshStandardMaterial {...bodyLook(role)} />
        {/* Com luz e sombra a forma se le sozinha: aresta so para marcar a selecao. */}
        {edge !== null && geom.shape !== "mesh" && <Edges threshold={30} color={edge} raycast={noRaycast} />}
      </mesh>
      {geom.shape === "cylinder" && role === "roda" && <WheelDress radius={a} half={b} />}
      {propeller && diameter !== null && <PropellerBlades hub={a} radius={diameter / 2} hand={propeller.hand} />}
    </group>
  );
}

// Parede do mundo (cano, degrau, terreno): translucida e desenhada antes do robo
// (mistura propria na fila dos opacos, sem gravar profundidade), para nada cobrir o
// robo la dentro. Fora da mira do ponteiro.
function WorldGeom({ geom, theme }: { geom: Geom; theme: Theme }) {
  const geometry = useMemo(() => {
    if (geom.shape !== "mesh" || !geom.vertices || !geom.faces) return null;
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(geom.vertices, 3));
    g.setIndex(geom.faces);
    g.computeVertexNormals();
    return g;
  }, [geom]);
  const [a, b, c] = geom.size;
  return (
    <group position={geom.pos as Vec3} quaternion={quat(geom.quat)}>
      <mesh
        raycast={noRaycast}
        renderOrder={-1}
        userData={{ world: true }}
        rotation={geom.shape === "cylinder" ? [Math.PI / 2, 0, 0] : [0, 0, 0]}
        geometry={geometry ?? undefined}
      >
        {geom.shape === "box" && <boxGeometry args={[2 * a, 2 * b, 2 * c]} />}
        {geom.shape === "cylinder" && <cylinderGeometry args={[a, a, 2 * b, 48]} />}
        {geom.shape === "sphere" && <sphereGeometry args={[a, 32, 16]} />}
        <meshStandardMaterial
          color={theme.matInk}
          blending={THREE.CustomBlending}
          blendSrcAlpha={THREE.OneFactor}
          blendDstAlpha={THREE.OneMinusSrcAlphaFactor}
          opacity={0.25}
          depthWrite={false}
          side={THREE.BackSide}
        />
      </mesh>
    </group>
  );
}

// Corpo feito de uma peca da oficina: a malha vem no referencial do proprio corpo.
function SolidMesh({ body, geometry, edge }: { body: string; geometry: THREE.BufferGeometry; edge: string | null }) {
  return (
    <mesh geometry={geometry} dispose={null} castShadow receiveShadow userData={{ body, solid: true }}>
      <meshStandardMaterial {...LOOK.aluminum} />
      {edge !== null && <Edges threshold={30} color={edge} raycast={noRaycast} />}
    </mesh>
  );
}

// Corpo com desenho detalhado. Selecionado, mostra tambem o contorno da forma que a
// fisica usa (as arestas das formas simples, sem as faces).
function DrawnBody({ body, model, geoms, edge }: { body: string; model: THREE.Object3D; geoms: Geom[]; edge: string | null }) {
  useMemo(() => model.traverse((o) => void (o.userData.body = body)), [model, body]);
  return (
    <>
      <primitive object={model} dispose={null} />
      {edge !== null &&
        geoms
          .filter((g) => g.shape !== "mesh" && g.shape !== "plane")
          .map((g, k) => (
            <group key={k} position={g.pos as Vec3} quaternion={quat(g.quat)}>
              <mesh raycast={noRaycast} rotation={g.shape === "cylinder" ? [Math.PI / 2, 0, 0] : [0, 0, 0]}>
                {g.shape === "box" && <boxGeometry args={[2 * g.size[0], 2 * g.size[1], 2 * g.size[2]]} />}
                {g.shape === "cylinder" && <cylinderGeometry args={[g.size[0], g.size[0], 2 * g.size[1], 48]} />}
                {g.shape === "sphere" && <sphereGeometry args={[g.size[0], 32, 16]} />}
                <meshBasicMaterial transparent opacity={0} depthWrite={false} />
                <Edges threshold={30} color={edge} raycast={noRaycast} />
              </mesh>
            </group>
          ))}
    </>
  );
}

// Onde a montagem fica dentro do grupo do seu corpo.
interface Local {
  pos: Vec3;
  quat: THREE.Quaternion;
}

// Ponto de fixacao desenhado no seu referencial: um anel no plano do ponto e uma
// haste no sentido do Z (para fora da peca). No circulo de furos, um disco por
// furo, o primeiro em +X. Sem teste de profundidade: aparece mesmo dentro do corpo.
function PointGizmo(props: { info: MountPointInfo; target: FitTarget; theme: Theme; active: boolean; label: boolean }) {
  const { info, theme } = props;
  const matrix = useMemo(() => placementMatrix(info.at), [info]);
  const circle = info.type === "circulo_de_furos" && info.circle_diameter !== null;
  const radius = circle ? info.circle_diameter! / 2 : info.diameter !== null ? info.diameter / 2 + 0.001 : 0.004;
  const hole = Math.max((info.hole_diameter ?? 0) / 2, 0.0015);
  const holes = circle ? Array.from({ length: info.count ?? 0 }, (_, k) => (2 * Math.PI * k) / (info.count ?? 1)) : [];
  const material = (
    <meshBasicMaterial
      color={props.active ? theme.categories[1] : theme.accent}
      depthTest={false}
      transparent
      side={THREE.DoubleSide}
    />
  );
  return (
    <group matrix={matrix} matrixAutoUpdate={false} userData={{ fitPoint: props.target }}>
      <mesh renderOrder={12} raycast={noRaycast}>
        <ringGeometry args={[radius, radius + (props.active ? 0.0016 : 0.0009), 48]} />
        {material}
      </mesh>
      {holes.map((angle) => (
        <mesh key={angle} renderOrder={12} raycast={noRaycast} position={[radius * Math.cos(angle), radius * Math.sin(angle), 0]}>
          <circleGeometry args={[hole, 16]} />
          {material}
        </mesh>
      ))}
      <mesh renderOrder={12} raycast={noRaycast} position={[0, 0, 0.006]} rotation={[Math.PI / 2, 0, 0]}>
        <cylinderGeometry args={[0.0004, 0.0004, 0.012, 8]} />
        {material}
      </mesh>
      {props.label && (
        <Html position={[0, 0, 0.014]} center zIndexRange={[20, 10]} style={{ pointerEvents: "none" }}>
          <div className="marker-label" data-testid={`fit-point-${props.target.owner}.${info.name}`}>
            <strong>
              {props.target.owner}.{info.name}
            </strong>
            <span>{mountTypeLabel(info.type)}</span>
          </div>
        </Html>
      )}
    </group>
  );
}

// Rotulo na face de cima da caixa: so o modelo e o fabricante que estao na ficha
// da peca. Ocupa a face que o envelope da; nenhuma medida sai daqui.
function PartLabel({ shape, lines }: { shape: EnvelopeShape & { shape: "box" }; lines: string[] }) {
  const [sx, sy, sz] = shape.size;
  const matrix = useMemo(() => placementMatrix(shape.at), [shape]);
  const texture = useMemo(() => {
    const canvas = document.createElement("canvas");
    canvas.width = 512;
    canvas.height = Math.max(64, Math.round((512 * sy * 0.56) / (sx * 0.86)));
    const ctx = canvas.getContext("2d")!;
    ctx.fillStyle = "#e9e6dc";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#1b1d1f";
    ctx.textBaseline = "middle";
    ctx.font = `600 ${Math.round(canvas.height * 0.34)}px ui-sans-serif, "Segoe UI", system-ui, sans-serif`;
    ctx.fillText(lines[0], 20, canvas.height * 0.36, canvas.width - 40);
    ctx.font = `400 ${Math.round(canvas.height * 0.24)}px ui-sans-serif, "Segoe UI", system-ui, sans-serif`;
    ctx.fillStyle = "#3a3f44";
    ctx.fillText(lines[1], 20, canvas.height * 0.74, canvas.width - 40);
    const t = new THREE.CanvasTexture(canvas);
    t.colorSpace = THREE.SRGBColorSpace;
    t.anisotropy = 8;
    return t;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sx, sy, lines[0], lines[1]]);
  useEffect(() => () => texture.dispose(), [texture]);
  return (
    <group matrix={matrix} matrixAutoUpdate={false}>
      <mesh position={[0, 0, sz + 0.0002]} raycast={noRaycast} receiveShadow>
        <planeGeometry args={[sx * 0.86, sy * 0.56]} />
        <meshStandardMaterial map={texture} color="#b9b9b9" roughness={0.7} metalness={0} />
      </mesh>
    </group>
  );
}

// Uma peca montada: o corpo de reserva da peca (envelope) ou, sem ele, o
// marcador. As arestas tambem sao desenhadas sem teste de profundidade, fracas,
// para a peca continuar visivel quando esta dentro de um corpo.
function MountedPart(props: {
  mount: Mount;
  part: Part | undefined;
  local: Local;
  theme: Theme;
  selected: boolean;
  showPoints: boolean;
  activePoint: FitTarget | null;
  register: (key: string, object: THREE.Object3D | null) => void;
  onSelect: () => void;
}) {
  const { mount, part, theme } = props;
  const [hover, setHover] = useState(false);
  const category = part?.category ?? "";
  const color = theme.categories[categorySlot(category) - 1];
  const solids = part ? partSolids(part) : null;
  const envelope = part?.geometry?.envelope ?? [];
  // Modelo real da peca, quando o servidor tem o arquivo local; senao o envelope.
  const source = usePartModel(part);
  const model = useMemo(() => {
    if (!source) return null;
    const copy = source.clone(true);
    const material = new THREE.MeshStandardMaterial(partLook(category, "", color));
    copy.traverse((object) => {
      const mesh = object as THREE.Mesh;
      if (!mesh.isMesh) return;
      mesh.material = material;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.userData = { ...mesh.userData, mount: mount.name };
    });
    return copy;
  }, [source, category, color, mount.name]);
  const click = (e: { delta: number; stopPropagation: () => void }) => {
    if (e.delta > DRAG_PIXELS || gizmoJustReleased()) return;
    e.stopPropagation();
    props.onSelect();
  };
  // O raio do ponteiro pode atravessar varias pecas: o rotulo e so da primeira.
  const point = (e: { intersections: { object: THREE.Object3D }[] }) =>
    setHover(e.intersections.find((hit) => hit.object.userData.mount)?.object.userData.mount === mount.name);
  return (
    <group
      position={props.local.pos}
      quaternion={props.local.quat}
      ref={(o) => props.register(`mount:${mount.name}`, o)}
      userData={{ mountGroup: mount.name, model: model ? "glb" : solids ? "corpo" : "marcador" }}
    >
      {solids ? (
        <>
          {model ? (
            <primitive object={model} onClick={click} onPointerMove={point} onPointerOut={() => setHover(false)} />
          ) : (
            solids.solids.map((geometry, i) => (
              <mesh
                key={i}
                geometry={geometry}
                dispose={null}
                castShadow
                receiveShadow
                userData={{ mount: mount.name }}
                onClick={click}
                onPointerMove={point}
                onPointerOut={() => setHover(false)}
              >
                <meshStandardMaterial {...partLook(category, envelope[i]?.name ?? "", color)} />
              </mesh>
            ))
          )}
          {!model && category === "battery" && part && envelope[0]?.shape === "box" && (
            <PartLabel shape={envelope[0]} lines={[part.model, part.manufacturer]} />
          )}
          {/* Com o modelo real, o aramado do corpo de reserva so marca a selecao. */}
          {(!model || props.selected) && solids.edges.map((geometry, i) => (
            <group key={i}>
              {!model && (
                <lineSegments geometry={geometry} dispose={null} raycast={noRaycast}>
                  <lineBasicMaterial color={props.selected ? theme.accent : theme.edge} />
                </lineSegments>
              )}
              <lineSegments geometry={geometry} dispose={null} renderOrder={8} raycast={noRaycast}>
                <lineBasicMaterial
                  color={props.selected ? theme.accent : theme.edge}
                  depthTest={false}
                  transparent
                  opacity={props.selected ? 0.9 : 0.22}
                />
              </lineSegments>
            </group>
          ))}
        </>
      ) : (
        <>
          {props.selected && (
            <mesh renderOrder={8} scale={1.7}>
              <sphereGeometry args={[MARKER_RADIUS, 20, 12]} />
              <meshBasicMaterial color={theme.accent} depthTest={false} transparent />
            </mesh>
          )}
          {/* Anel na cor do fundo: separa o marcador do cinza do corpo. */}
          <mesh renderOrder={9} scale={1.28}>
            <sphereGeometry args={[MARKER_RADIUS, 20, 12]} />
            <meshBasicMaterial color={theme.markerRing} depthTest={false} transparent />
          </mesh>
          {/* Sem teste de profundidade: a peca aparece mesmo dentro do corpo. */}
          <mesh
            renderOrder={10}
            userData={{ mount: mount.name, marker: true }}
            onClick={click}
            onPointerOver={() => setHover(true)}
            onPointerOut={() => setHover(false)}
          >
            <sphereGeometry args={[MARKER_RADIUS, 20, 12]} />
            <meshBasicMaterial color={color} depthTest={false} transparent />
          </mesh>
        </>
      )}
      {props.showPoints &&
        (part?.geometry?.mounts ?? []).map((info) => {
          const target: FitTarget = { kind: "mount", owner: mount.name, point: info.name };
          const active = sameTarget(props.activePoint, target);
          return (
            <PointGizmo
              key={info.name}
              info={info}
              target={target}
              theme={theme}
              active={active}
              label={active || (props.selected && props.activePoint === null)}
            />
          );
        })}
      {hover && (
        <Html position={[0, 0, MARKER_RADIUS * 2]} center zIndexRange={[20, 10]} style={{ pointerEvents: "none" }}>
          <div className="marker-label">
            <strong>{mount.name}</strong>
            <span>{part?.model ?? mount.part}</span>
            <span>{categoryLabel(category)}</span>
          </div>
        </Html>
      )}
    </group>
  );
}

const sameTarget = (a: FitTarget | null, b: FitTarget) =>
  a !== null && a.kind === b.kind && a.owner === b.owner && a.point === b.point;

interface Pending {
  kind: "body" | "mount";
  name: string;
}

function SceneView(props: {
  scene: Scene;
  showSim: boolean;
  editable: boolean;
  theme: Theme;
  bridge: React.MutableRefObject<Bridge | null>;
  fitKey: number;
  activePoint: FitTarget | null;
  // corpo -> desenho detalhado; vazio quando a tela mostra as formas da fisica.
  models: Map<string, THREE.Object3D>;
}) {
  const { scene, showSim, theme } = props;
  const { state, dispatch } = useStore();
  const three = useThree();
  const controls = useRef<any>(null);
  const objects = useRef(new Map<string, THREE.Object3D>());
  const light = useRef<THREE.DirectionalLight>(null);
  const rootNow = useRef(new THREE.Vector3());
  const lastRoot = useRef<THREE.Vector3 | null>(null);
  const dragging = useRef(false);
  // Corpo arrastado fica onde foi solto ate o servidor devolver a cena nova.
  const held = useRef<{ index: number; position: THREE.Vector3 } | null>(null);
  const [target, setTarget] = useState<THREE.Object3D | null>(null);
  const sel = state.selection;
  const robot = state.doc?.robot;
  const solidMeshes = useSolidMeshes(robot, state.doc?.project);
  // Os pontos de fixacao dos corpos feitos na oficina alimentam o encaixe.
  const solidPoints = solidMeshes.points;
  useEffect(() => {
    if (solidPoints !== null) dispatch({ type: "body-points", points: solidPoints });
  }, [solidPoints, dispatch]);

  // Pose de cada montagem no referencial do seu corpo, a partir do documento (o
  // servidor so devolve a posicao). Unidade que a interface nao le: fica a posicao
  // da ultima cena valida, sem rotacao.
  const locals = useMemo(() => {
    const out = new Map<string, Local>();
    for (const mount of robot?.mounts ?? []) {
      const body = parsePose(robot?.bodies.find((b) => b.name === mount.body)?.pose);
      const pose = parsePose(mount.pose);
      if (body && pose) {
        const local = mountLocal(body, pose);
        const r = local.rot;
        const basis = new THREE.Matrix4().makeBasis(
          new THREE.Vector3(r[0][0], r[1][0], r[2][0]),
          new THREE.Vector3(r[0][1], r[1][1], r[2][1]),
          new THREE.Vector3(r[0][2], r[1][2], r[2][2]),
        );
        out.set(mount.name, { pos: local.xyz, quat: new THREE.Quaternion().setFromRotationMatrix(basis) });
      } else {
        const known = scene.mounts.find((m) => m.name === mount.name);
        if (known) out.set(mount.name, { pos: known.pos as Vec3, quat: new THREE.Quaternion() });
      }
    }
    return out;
  }, [robot, scene]);
  // Durante o arrasto de uma peca que tem pontos de fixacao, todos os pontos da
  // cena aparecem: sao os destinos possiveis.
  const dragged = state.parts.find((p) => p.id === state.dragPart);
  const offering = props.editable && (dragged?.geometry?.mounts.length ?? 0) > 0;

  props.bridge.current = { camera: three.camera, scene: three.scene, canvas: three.gl.domElement };
  // Gancho do teste automatico (so com ?e2e na URL): deixa o teste achar na tela
  // um ponto do mundo para arrastar o gizmo e soltar pecas.
  if (E2E) (window as unknown as { __bancadaView?: Bridge }).__bancadaView = props.bridge.current;

  const register = (key: string, object: THREE.Object3D | null) => {
    if (object) objects.current.set(key, object);
    else objects.current.delete(key);
  };

  useEffect(() => {
    // Ao soltar o corpo raiz a camera nao deve pular junto com a cena nova.
    if (held.current) lastRoot.current = null;
    held.current = null;
  }, [scene, state.errors]);

  // Esfera que contem o robo em repouso: para enquadrar a camera e para afastar
  // as cotas e a regua do corpo. So leitura das formas que o servidor mandou.
  const extent = useMemo(() => {
    const box = new THREE.Box3();
    const p = new THREE.Vector3();
    scene.geoms.forEach((g) => {
      if (g.body === "world") return;
      const rest = scene.rest[scene.bodies.indexOf(g.body)];
      if (!rest) return;
      const place = new THREE.Matrix4()
        .compose(
          new THREE.Vector3(rest[0], rest[1], rest[2]),
          new THREE.Quaternion(rest[4], rest[5], rest[6], rest[3]),
          new THREE.Vector3(1, 1, 1),
        )
        .multiply(new THREE.Matrix4().compose(new THREE.Vector3(g.pos[0], g.pos[1], g.pos[2]), quat(g.quat), new THREE.Vector3(1, 1, 1)));
      if (g.shape === "mesh" && g.vertices) {
        for (let i = 0; i < g.vertices.length; i += 3) {
          box.expandByPoint(p.set(g.vertices[i], g.vertices[i + 1], g.vertices[i + 2]).applyMatrix4(place));
        }
        return;
      }
      // Meias dimensoes no referencial da forma; o cilindro tem o eixo em Z.
      const [a, b, c] = g.size;
      const half = g.shape === "box" ? [a, b, c] : g.shape === "cylinder" ? [a, a, b] : [a, a, a];
      for (const sx of [-1, 1]) {
        for (const sy of [-1, 1]) {
          for (const sz of [-1, 1]) box.expandByPoint(p.set(sx * half[0], sy * half[1], sz * half[2]).applyMatrix4(place));
        }
      }
    });
    const root = scene.rest[0] ?? [0, 0, 0];
    if (box.isEmpty()) return { center: new THREE.Vector3(root[0], root[1], root[2]), radius: 0.1, reach: 0.1 };
    const sphere = box.getBoundingSphere(new THREE.Sphere());
    // `reach`: ate onde o robo chega para o lado, a partir do corpo raiz.
    const reach = Math.max(Math.abs(box.min.y - root[1]), Math.abs(box.max.y - root[1]));
    return { center: sphere.center, radius: sphere.radius, reach };
  }, [scene]);

  // Enquadra o robo, em tres quartos, quando um projeto novo aparece: a esfera do
  // robo cabe na menor dimensao da vista.
  useEffect(() => {
    const camera = three.camera as THREE.PerspectiveCamera;
    const vertical = (camera.fov * Math.PI) / 360;
    const horizontal = Math.atan(Math.tan(vertical) * (three.size.width / Math.max(1, three.size.height)));
    const distance = extent.radius / Math.sin(Math.min(vertical, horizontal));
    const root = scene.rest[0] ?? [0, 0, 0];
    camera.position.copy(extent.center).add(new THREE.Vector3(1.15, -1.75, 1.0).normalize().multiplyScalar(distance));
    controls.current?.target.copy(extent.center);
    controls.current?.update();
    lastRoot.current = new THREE.Vector3(root[0], root[1], root[2]);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [props.fitKey]);

  // Alvo do gizmo: o corpo ou a montagem selecionada, so na edicao.
  useEffect(() => {
    const key = sel && (sel.kind === "body" || sel.kind === "mount") ? `${sel.kind}:${sel.name}` : null;
    setTarget(props.editable && key ? (objects.current.get(key) ?? null) : null);
  }, [sel, props.editable, scene, locals]);

  // Antes das cotas e da regua (os filhos leem `rootNow` no mesmo quadro).
  useFrame(() => {
    const poses = showSim ? (frameAtCursor()?.poses ?? scene.rest) : scene.rest;
    scene.bodies.forEach((name, i) => {
      const group = objects.current.get(`body:${name}`);
      const p = poses[i];
      if (!group || !p) return;
      if (!showSim && sel?.kind === "body" && sel.name === name && dragging.current) return;
      if (!showSim && held.current?.index === i) {
        group.position.copy(held.current.position);
      } else {
        group.position.set(p[0], p[1], p[2]);
      }
      group.quaternion.set(p[4], p[5], p[6], p[3]);
    });
    // A camera acompanha o corpo raiz: na simulacao o robo anda metros.
    const p = poses[0];
    if (p) {
      const root = new THREE.Vector3(p[0], p[1], p[2]);
      if (lastRoot.current && !dragging.current && !held.current) {
        const delta = root.clone().sub(lastRoot.current);
        if (delta.lengthSq() > 0) {
          three.camera.position.add(delta);
          controls.current?.target.add(delta);
          controls.current?.update();
        }
      }
      if (!dragging.current && !held.current) lastRoot.current = root;
      rootNow.current.copy(root);
      if (light.current) {
        // Luz de luminaria: alta, um pouco a frente e do lado da camera inicial.
        light.current.position.set(root.x - 0.45, root.y - 0.75, root.z + 1.5);
        light.current.target.position.copy(root);
        light.current.target.updateMatrixWorld();
      }
    }
  });

  const refuse = (message: string) => dispatch({ type: "notice", errors: [{ where: "vista 3D", message }] });

  // Fim do arrasto: a posicao nova vira pose.xyz no referencial do robo, em mm.
  const commitDrag = () => {
    dragging.current = false;
    gizmoReleasedAt = performance.now();
    if (!robot || !sel || !target) return;
    const pending: Pending = { kind: sel.kind as "body" | "mount", name: sel.name };
    if (pending.kind === "body") {
      const i = scene.bodies.indexOf(pending.name);
      const body = robot.bodies.find((b) => b.name === pending.name);
      const pose = parsePose(body?.pose);
      const rest = scene.rest[i];
      if (!body || !rest) return;
      if (!pose) return refuse(`não sei ler as unidades da pose de ${pending.name}; edite pelo inspetor`);
      const delta = target.position.clone().sub(new THREE.Vector3(rest[0], rest[1], rest[2]));
      if (delta.length() < 1e-5) return;
      // Deslocamento no mundo -> referencial do corpo em repouso -> referencial do robo.
      delta.applyQuaternion(new THREE.Quaternion(rest[4], rest[5], rest[6], rest[3]).invert());
      const moved = mulVec(pose.rot, [delta.x, delta.y, delta.z]);
      const xyz: Vec3 = [pose.xyz[0] + moved[0], pose.xyz[1] + moved[1], pose.xyz[2] + moved[2]];
      held.current = { index: i, position: target.position.clone() };
      dispatch({
        type: "edit",
        label: `mover ${pending.name}`,
        ops: [{ op: "set", entity: "body", name: pending.name, path: ["pose", "xyz"], value: mmVec(xyz) }],
      });
    } else {
      const mount = robot.mounts?.find((m) => m.name === pending.name);
      const body = robot.bodies.find((b) => b.name === mount?.body);
      const pose = parsePose(body?.pose);
      if (!mount || !body) return;
      if (!pose) return refuse(`não sei ler as unidades da pose de ${body.name}; edite pelo inspetor`);
      const p = target.position;
      // Clique sem arrasto: nada mudou, nada entra no registro.
      const was = locals.get(pending.name)?.pos;
      if (was && Math.hypot(p.x - was[0], p.y - was[1], p.z - was[2]) < 1e-5) return;
      dispatch({
        type: "edit",
        label: `mover ${pending.name}`,
        ops: [
          {
            op: "set",
            entity: "mount",
            name: pending.name,
            path: ["pose", "xyz"],
            value: mmVec(bodyLocalToRobot(pose, [p.x, p.y, p.z])),
          },
        ],
      });
    }
  };

  const ground = scene.geoms.filter((g) => g.shape === "plane");
  const datum = useMemo(() => (ground[0] ? datumOf(scene, ground[0]) : null), [scene]); // eslint-disable-line react-hooks/exhaustive-deps
  const cotaOffset = extent.reach + 0.03;
  return (
    <>
      <Surroundings theme={theme} reach={extent.radius} />
      <hemisphereLight args={[theme.sky, theme.bounce, 1.1]} position={[0, 0, 1]} />
      <directionalLight
        ref={light}
        intensity={2.0}
        castShadow
        shadow-mapSize={[2048, 2048]}
        shadow-bias={-0.0004}
        shadow-normalBias={0.002}
        shadow-radius={7}
      >
        <orthographicCamera attach="shadow-camera" args={[-0.7, 0.7, 0.7, -0.7, 0.1, 4]} />
      </directionalLight>
      {ground.map((g, i) => (
        <Mat key={i} geom={g} theme={theme} />
      ))}
      {scene.geoms
        .filter((g) => g.body === "world" && g.shape !== "plane")
        .map((g, i) => (
          <WorldGeom key={i} geom={g} theme={theme} />
        ))}
      {ground[0] && <MatNumbers geom={ground[0]} theme={theme} root={rootNow.current} clearance={extent.reach} />}
      {datum && <RampAngle datum={datum} theme={theme} offset={cotaOffset} root={rootNow.current} />}
      {datum && showSim && <Travel datum={datum} theme={theme} offset={cotaOffset} />}
      {scene.bodies.map((name, i) => {
        const selected = sel?.kind === "body" && sel.name === name;
        const rest = scene.rest[i];
        const model = props.models.get(name);
        const solid = model ? undefined : solidMeshes.byBody.get(name);
        return (
          <group
            key={name}
            ref={(o) => register(`body:${name}`, o)}
            userData={{ bodyGroup: name }}
            position={[rest[0], rest[1], rest[2]]}
            onClick={(e) => {
              // Soltar depois de arrastar (girar a camera, puxar o gizmo) nao e clique.
              if (e.delta > DRAG_PIXELS || gizmoJustReleased()) return;
              // Um marcador no mesmo raio tem preferencia: ele e desenhado por cima.
              if (e.intersections.some((hit) => hit.object.userData.marker)) return;
              e.stopPropagation();
              // Segundo clique no corpo ja selecionado: passa para a peca que esta
              // por baixo, dentro dele (a bateria dentro do chassi, por exemplo).
              const inside = selected ? e.intersections.find((hit) => hit.object.userData.mount) : undefined;
              dispatch({
                type: "select",
                selection: inside ? { kind: "mount", name: inside.object.userData.mount } : { kind: "body", name },
              });
            }}
          >
            {solid && <SolidMesh body={name} geometry={solid} edge={selected ? theme.accent : null} />}
            {model && (
              <DrawnBody
                body={name}
                model={model}
                geoms={scene.geoms.filter((g) => g.body === name)}
                edge={selected ? theme.accent : null}
              />
            )}
            {scene.geoms
              // Com a malha da oficina, as malhas da fisica desse corpo (a da massa e
              // as cascas de colisao) nao sao desenhadas.
              .filter((g) => !model && g.body === name && !(solid && g.shape === "mesh"))
              .map((g, k) => (
                <GeomMesh
                  key={k}
                  geom={g}
                  robot={robot ?? null}
                  edge={selected ? theme.accent : null}
                />
              ))}
            {/* O desenho detalhado do corpo ja traz a propria cinta. */}
            {!model &&
              (scene.tracks ?? [])
                .filter((t) => t.body === name)
                .map((t) => <Belt key={t.name} track={t} body={name} edge={selected ? theme.accent : null} />)}
            {(robot?.mounts ?? [])
              .filter((m) => m.body === name && locals.has(m.name))
              .map((m) => {
                const chosen = sel?.kind === "mount" && sel.name === m.name;
                return (
                  <MountedPart
                    key={m.name}
                    mount={m}
                    part={state.parts.find((p) => p.id === m.part)}
                    local={locals.get(m.name)!}
                    theme={theme}
                    selected={chosen}
                    showPoints={offering || (chosen && !showSim)}
                    activePoint={props.activePoint}
                    register={register}
                    onSelect={() => dispatch({ type: "select", selection: { kind: "mount", name: m.name } })}
                  />
                );
              })}
            {/* Pontos de fixacao do corpo (pecas da oficina): hoje a lista e vazia. */}
            {(offering || (selected && !showSim)) &&
              (state.bodyPoints[name] ?? []).map((bp) => {
                const target: FitTarget = { kind: "body", owner: name, point: bp.info.name };
                const active = sameTarget(props.activePoint, target);
                return (
                  <PointGizmo
                    key={bp.info.name}
                    info={bp.info}
                    target={target}
                    theme={theme}
                    active={active}
                    label={active || (selected && props.activePoint === null)}
                  />
                );
              })}
          </group>
        );
      })}
      <OrbitControls ref={controls} makeDefault enableDamping={false} minDistance={0.05} maxDistance={30} />
      {target && (
        <TransformControls
          object={target}
          mode="translate"
          size={1.4}
          onMouseDown={() => {
            dragging.current = true;
          }}
          onMouseUp={commitDrag}
        />
      )}
    </>
  );
}

export interface Bridge {
  camera: THREE.Camera;
  scene: THREE.Scene;
  canvas: HTMLCanvasElement;
}

class Boundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  render() {
    if (this.state.failed) {
      return <p className="viewport-message">A vista 3D não pôde ser iniciada neste navegador (WebGL indisponível).</p>;
    }
    return this.props.children;
  }
}

// Leitura do que a vista mostra: tempo do cursor e posicao x do corpo raiz. Os
// atributos data- servem ao teste automatico e saem da mesma pose desenhada.
function PoseReadout({ scene, showSim }: { scene: Scene; showSim: boolean }) {
  const t = useCursor();
  const pose = showSim ? (frameAtCursor()?.poses[0] ?? scene.rest[0]) : scene.rest[0];
  const x = pose ? pose[0] : 0;
  return (
    <div
      className="pose-readout mono"
      data-testid="pose-readout"
      data-view={showSim ? "sim" : "edit"}
      data-cursor-time={t.toFixed(4)}
      data-chassis-x={x.toFixed(5)}
    >
      {showSim ? `t = ${num(t, 2)} s · ${scene.bodies[0]} x = ${num(x, 3)} m` : "em repouso"}
    </div>
  );
}

// Mensagem do ultimo encaixe e, para a montagem selecionada que entrou por
// encaixe num circulo de furos, o controle de girar entre as posicoes.
function FitBar() {
  const { state, dispatch } = useStore();
  const [busy, setBusy] = useState(false);
  const robot = state.doc?.robot;
  const sel = state.selection;
  const mount = sel?.kind === "mount" ? robot?.mounts?.find((m) => m.name === sel.name) : undefined;
  const remembered = mount ? state.fits[mount.name] : undefined;
  const memo = remembered && JSON.stringify(mount!.pose) === remembered.pose ? remembered : undefined;
  const message = state.fitMessage;

  const turn = async (step: number) => {
    if (!robot || !mount || !memo || busy) return;
    setBusy(true);
    try {
      const position = (memo.position + step + memo.positions) % memo.positions;
      const outcome = await refit(robot, state.bodyPoints, mount.part, memo, position);
      if (!outcome.ok) {
        dispatch({ type: "fit-message", message: { ok: false, text: `Não foi possível girar ${mount.name}: ${outcome.reason}` } });
        return;
      }
      dispatch({
        type: "edit",
        label: `girar o encaixe de ${mount.name}`,
        ops: [{ op: "set", entity: "mount", name: mount.name, path: ["pose"], value: outcome.pose }],
      });
      dispatch({ type: "fit-memo", mount: mount.name, memo: outcome.memo });
    } catch (exc) {
      dispatch({ type: "notice", errors: errorsOf(exc) });
    } finally {
      setBusy(false);
    }
  };

  if (!message && !(memo && memo.positions > 1)) return null;
  return (
    <>
      {message && (
        <div
          className={message.ok ? "fit-note" : "fit-note bad"}
          role={message.ok ? "status" : "alert"}
          data-testid="fit-message"
          data-ok={message.ok}
        >
          <span>{message.text}</span>
          <IconButton label="Fechar a mensagem" onClick={() => dispatch({ type: "fit-message", message: null })}>
            <X {...ICON} />
          </IconButton>
        </div>
      )}
      {mount && memo && memo.positions > 1 && (
        <div className="fit-note" data-testid="fit-positions" data-position={memo.position} data-positions={memo.positions}>
          <span>
            {mount.name}.{memo.moving} em {memo.fixed.owner}.{memo.fixed.point}: posição {memo.position + 1} de{" "}
            {memo.positions}
          </span>
          <IconButton label="Girar para a posição anterior" disabled={busy} testId="fit-prev" onClick={() => turn(-1)}>
            <RotateCcw {...ICON} />
          </IconButton>
          <IconButton label="Girar para a posição seguinte" disabled={busy} testId="fit-next" onClick={() => turn(1)}>
            <RotateCw {...ICON} />
          </IconButton>
        </div>
      )}
    </>
  );
}

const NO_MODELS = new Map<string, THREE.Object3D>();

export function Viewport({ hidden = false }: { hidden?: boolean }) {
  // Desenho detalhado dos corpos ou as formas simples que a fisica usa.
  const [plain, setPlain] = useState(false);
  const { state, dispatch } = useStore();
  const s = useSim();
  const theme = useTheme();
  const bridge = useRef<Bridge | null>(null);
  const [fitKey, setFitKey] = useState(0);
  const hadScene = useRef(false);
  const [over, setOver] = useState(false);
  const [activePoint, setActivePoint] = useState<FitTarget | null>(null);
  const downAt = useRef<[number, number] | null>(null);
  const placeByFit = usePlaceByFit();
  const models = useBodyModels(state.doc?.robot, state.doc?.project);
  // O que o desenho mostra e a fisica nao tem: uma frase por corpo, sem repetir.
  const drawnOnly = [...new Set((state.doc?.robot.bodies ?? []).flatMap((b) => (models.has(b.name) && b.visual?.note ? [b.visual.note] : [])))];

  const showSim = state.view === "sim" && s.scene !== null && s.frames.length > 0;
  const scene = showSim ? s.scene : (state.check?.scene ?? null);
  // A cena guarda corpos, juntas e piso. Enquanto essa parte do documento e a
  // mesma da ultima cena valida, da para desenhar e arrastar, mesmo com erro em
  // outro lugar (peca recem montada ainda sem fios); as montagens saem do documento.
  const structure = useMemo(() => (state.doc ? structureKey(state.doc) : ""), [state.doc]);
  const current = state.check !== null && structure === state.checkedStructure;
  const stale = !showSim && !current;
  const editable = !showSim && current;

  // So quando a espera impede de mexer: cena por chegar ou de uma estrutura anterior.
  const waiting =
    !showSim && !current && state.checking && state.checkingSince !== null ? <CheckWaiting since={state.checkingSince} /> : null;

  useEffect(() => {
    const has = state.check !== null;
    if (has && !hadScene.current) setFitKey((k) => k + 1);
    hadScene.current = has;
  }, [state.check]);

  // Ponto de fixacao desenhado mais perto do ponteiro, dentro da distancia de mira.
  const nearestPoint = (clientX: number, clientY: number): FitTarget | null => {
    const b = bridge.current;
    if (!b) return null;
    const box = b.canvas.getBoundingClientRect();
    let best: FitTarget | null = null;
    let bestDistance = SNAP_PIXELS;
    const world = new THREE.Vector3();
    b.scene.traverse((object) => {
      const target = object.userData.fitPoint as FitTarget | undefined;
      if (!target) return;
      object.updateWorldMatrix(true, false);
      world.setFromMatrixPosition(object.matrixWorld).project(b.camera);
      if (world.z > 1) return; // atras da camera
      const x = box.left + ((world.x + 1) / 2) * box.width;
      const y = box.top + ((1 - world.y) / 2) * box.height;
      const distance = Math.hypot(x - clientX, y - clientY);
      if (distance < bestDistance) {
        best = target;
        bestDistance = distance;
      }
    });
    return best;
  };

  const drop = async (event: React.DragEvent) => {
    event.preventDefault();
    setOver(false);
    setActivePoint(null);
    const partId = event.dataTransfer.getData(PART_MIME) || event.dataTransfer.getData("text/plain");
    const { clientX, clientY } = event;
    const part = state.parts.find((p) => p.id === partId);
    const robot = state.doc?.robot;
    const b = bridge.current;
    const refuse = (message: string) => dispatch({ type: "notice", errors: [{ where: "vista 3D", message }] });
    dispatch({ type: "drag-part", part: null });
    if (!part || !robot || !b) return;
    if (!editable) return refuse("solte peças com a estrutura válida e fora da reprodução da simulação");

    // Perto de um ponto de fixacao: encaixe. O servidor diz se serve e onde fica.
    const near = (part.geometry?.mounts.length ?? 0) > 0 ? nearestPoint(clientX, clientY) : null;
    if (near) return placeByFit(part, near);

    const box = b.canvas.getBoundingClientRect();
    const ndc = new THREE.Vector2(((clientX - box.left) / box.width) * 2 - 1, -((clientY - box.top) / box.height) * 2 + 1);
    const ray = new THREE.Raycaster();
    ray.setFromCamera(ndc, b.camera);
    const hit = ray.intersectObjects(b.scene.children, true).find((h) => h.object.userData.body);
    if (!hit) return refuse("solte a peça em cima de um corpo ou perto de um ponto de fixação");
    const name = hit.object.userData.body as string;
    let group: THREE.Object3D | null = hit.object;
    while (group && group.userData.bodyGroup !== name) group = group.parent;
    const body = robot.bodies.find((x) => x.name === name);
    const pose = parsePose(body?.pose);
    if (!group || !body) return;
    if (!pose) return refuse(`não sei ler as unidades da pose de ${name}; use o botão do catálogo`);
    // Ponto de soltura: mundo -> referencial do corpo -> referencial do robo em repouso.
    const local = group.worldToLocal(hit.point.clone());
    const mount = newMount(robot, part, name, { xyz: mmVec(bodyLocalToRobot(pose, [local.x, local.y, local.z])) });
    dispatch({ type: "fit-message", message: null });
    dispatch({
      type: "edit",
      label: `montar ${part.model}`,
      ops: [{ op: "add", entity: "mount", value: mount }],
      select: { kind: "mount", name: mount.name },
    });
  };

  return (
    <div
      className={`viewport${stale ? " stale" : ""}${over ? " over" : ""}`}
      data-testid="viewport"
      role="tabpanel"
      aria-label="Vista 3D"
      hidden={hidden}
      onDragOver={(e) => {
        if (e.dataTransfer.types.includes(PART_MIME)) {
          e.preventDefault();
          e.dataTransfer.dropEffect = "copy";
          setOver(true);
          const near = nearestPoint(e.clientX, e.clientY);
          setActivePoint((was) => (near === null ? null : was && sameTarget(was, near) ? was : near));
        }
      }}
      onPointerDownCapture={(e) => {
        downAt.current = [e.clientX, e.clientY];
      }}
      onDragLeave={() => {
        setOver(false);
        setActivePoint(null);
      }}
      onDrop={drop}
    >
      {scene ? (
        <>
          <Boundary>
            <Canvas
              shadows="percentage"
              flat
              dpr={[1, 2]}
              // Escondida atras de outra aba, a cena para de desenhar: sem tamanho na
              // tela, cada quadro virava uma tarefa de segundos e travava a pagina.
              frameloop={hidden ? "never" : "always"}
              camera={{ position: [0.5, -0.65, 0.4], up: [0, 0, 1], fov: 38, near: 0.01, far: 80 }}
              onPointerMissed={(event) => {
                const from = downAt.current;
                if (gizmoJustReleased()) return;
                if (from && Math.hypot(event.clientX - from[0], event.clientY - from[1]) > DRAG_PIXELS) return;
                dispatch({ type: "select", selection: null });
              }}
            >
              <SceneView
                scene={scene}
                showSim={showSim}
                editable={editable}
                theme={theme}
                bridge={bridge}
                fitKey={fitKey}
                activePoint={activePoint}
                models={plain ? NO_MODELS : models}
              />
            </Canvas>
          </Boundary>
          <PoseReadout scene={scene} showSim={showSim} />
          {models.size > 0 && (
            <div className="drawing-note" data-testid="drawing-note">
              {!plain && drawnOnly.length > 0 && (
                <details>
                  <summary data-testid="drawing-only">Parte é só desenho: ver o quê</summary>
                  <ul>
                    {drawnOnly.map((note) => (
                      <li key={note}>{note}</li>
                    ))}
                  </ul>
                </details>
              )}
              <button type="button" className="btn small" data-testid="toggle-physics-shapes" aria-pressed={plain} onClick={() => setPlain(!plain)}>
                {plain ? "Ver o desenho detalhado" : "Ver as formas da física"}
              </button>
            </div>
          )}
          <div className="viewport-notes">
            {waiting}
            {stale && state.errors.length > 0 && (
              <p className="viewport-badge" data-testid="stale-badge">
                Mostrando a última versão válida
              </p>
            )}
            <FitBar />
          </div>
        </>
      ) : (
        <div className="viewport-message">
          {waiting ?? <p>{state.errors.length > 0 ? "Ainda não há uma versão válida para desenhar." : "Carregando a cena."}</p>}
        </div>
      )}
    </div>
  );
}
