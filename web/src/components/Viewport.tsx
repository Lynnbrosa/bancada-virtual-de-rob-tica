// Vista 3D. Desenha a cena que o servidor devolveu (formas no referencial de
// cada corpo, pose de cada corpo no mundo) e nada mais: nenhuma fisica aqui.
// Convencoes do servidor: z para cima, metros, quaternio (w, x, y, z); o three.js
// quer (x, y, z, w) e cilindro ao longo de y, por isso as conversoes abaixo.

import { Edges, Html, OrbitControls, TransformControls } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Component, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import * as THREE from "three";
import { categoryLabel, categorySlot } from "../categories";
import { frameAtCursor, useCursor, useSim } from "../sim";
import { useStore } from "../state/store";
import { useTheme, type Theme } from "../theme";
import type { Geom, Scene, SceneMount } from "../types";
import { bodyLocalToRobot, mmVec, mulVec, num, parsePose, type Vec3 } from "../units";
import { newMount, PART_MIME } from "./LeftColumn";

// Tem que valer antes de criar camera e controles: z e o "para cima".
THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

const MARKER_RADIUS = 0.008;
const DRAG_PIXELS = 4;

// Um clique numa seta do gizmo tambem chega a cena como clique: sem isto ele
// trocaria ou limparia a selecao.
let gizmoReleasedAt = -Infinity;
const gizmoJustReleased = () => performance.now() - gizmoReleasedAt < 300;
const E2E = new URLSearchParams(location.search).has("e2e");

function quat(q: number[]): THREE.Quaternion {
  return new THREE.Quaternion(q[1], q[2], q[3], q[0]);
}

function GeomMesh({ geom, color, edge }: { geom: Geom; color: string; edge: string }) {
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
        <meshStandardMaterial color={color} roughness={0.75} metalness={0.05} />
        {geom.shape !== "mesh" && <Edges threshold={30} color={edge} />}
      </mesh>
    </group>
  );
}

// Chao (plano ou rampa) com uma grade discreta de 100 mm, mais forte a cada metro.
// A grade e uma textura de 1 m x 1 m repetida, nao linhas: segmentos de 20 m que
// passam por tras da camera somem em alguns rasterizadores.
function Ground({ geom, theme }: { geom: Geom; theme: Theme }) {
  const [hx, hy] = geom.size;
  const anisotropy = useThree((three) => three.gl.capabilities.getMaxAnisotropy());
  const texture = useMemo(() => {
    const size = 1024;
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = size;
    const ctx = canvas.getContext("2d")!;
    ctx.fillStyle = theme.ground;
    ctx.fillRect(0, 0, size, size);
    const cell = size / 10;
    ctx.fillStyle = theme.grid;
    for (let i = 1; i < 10; i++) {
      ctx.fillRect(Math.round(i * cell) - 1, 0, 2, size);
      ctx.fillRect(0, Math.round(i * cell) - 1, size, 2);
    }
    // A linha do metro fica na borda do ladrilho: metade de cada lado.
    ctx.fillStyle = theme.gridMajor;
    for (const edge of [0, size - 2]) {
      ctx.fillRect(edge, 0, 2, size);
      ctx.fillRect(0, edge, size, 2);
    }
    const t = new THREE.CanvasTexture(canvas);
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.colorSpace = THREE.SRGBColorSpace;
    t.anisotropy = anisotropy;
    return t;
  }, [theme, anisotropy]);
  useEffect(() => () => texture.dispose(), [texture]);
  useEffect(() => {
    texture.repeat.set(2 * hx, 2 * hy);
  }, [texture, hx, hy]);
  return (
    <group position={geom.pos as Vec3} quaternion={quat(geom.quat)}>
      {/* Chao sem iluminacao (a cor exata do tema) e, por cima, so a sombra. */}
      <mesh>
        <planeGeometry args={[2 * hx, 2 * hy]} />
        <meshBasicMaterial map={texture} />
      </mesh>
      <mesh receiveShadow position={[0, 0, 0.001]}>
        <planeGeometry args={[2 * hx, 2 * hy]} />
        <shadowMaterial transparent opacity={theme.dark ? 0.45 : 0.16} />
      </mesh>
    </group>
  );
}

function Marker(props: {
  mount: SceneMount;
  model: string;
  theme: Theme;
  selected: boolean;
  register: (key: string, object: THREE.Object3D | null) => void;
  onSelect: () => void;
}) {
  const [hover, setHover] = useState(false);
  const color = props.theme.categories[categorySlot(props.mount.category) - 1];
  return (
    <group position={props.mount.pos as Vec3} ref={(o) => props.register(`mount:${props.mount.name}`, o)}>
      {props.selected && (
        <mesh renderOrder={8} scale={1.7}>
          <sphereGeometry args={[MARKER_RADIUS, 20, 12]} />
          <meshBasicMaterial color={props.theme.accent} depthTest={false} transparent />
        </mesh>
      )}
      {/* Anel na cor do fundo: separa o marcador do cinza do corpo. */}
      <mesh renderOrder={9} scale={1.28}>
        <sphereGeometry args={[MARKER_RADIUS, 20, 12]} />
        <meshBasicMaterial color={props.theme.markerRing} depthTest={false} transparent />
      </mesh>
      {/* Sem teste de profundidade: a peca aparece mesmo dentro do corpo. */}
      <mesh
        renderOrder={10}
        userData={{ mount: props.mount.name }}
        onClick={(e) => {
          if (e.delta > DRAG_PIXELS || gizmoJustReleased()) return;
          e.stopPropagation();
          props.onSelect();
        }}
        onPointerOver={() => setHover(true)}
        onPointerOut={() => setHover(false)}
      >
        <sphereGeometry args={[MARKER_RADIUS, 20, 12]} />
        <meshBasicMaterial color={color} depthTest={false} transparent />
      </mesh>
      {hover && (
        <Html position={[0, 0, MARKER_RADIUS * 2]} center zIndexRange={[20, 10]} style={{ pointerEvents: "none" }}>
          <div className="marker-label">
            <strong>{props.mount.name}</strong>
            <span>{props.model}</span>
            <span>{categoryLabel(props.mount.category)}</span>
          </div>
        </Html>
      )}
    </group>
  );
}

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
}) {
  const { scene, showSim, theme } = props;
  const { state, dispatch } = useStore();
  const three = useThree();
  const controls = useRef<any>(null);
  const objects = useRef(new Map<string, THREE.Object3D>());
  const light = useRef<THREE.DirectionalLight>(null);
  const lastRoot = useRef<THREE.Vector3 | null>(null);
  const dragging = useRef(false);
  // Corpo arrastado fica onde foi solto ate o servidor devolver a cena nova.
  const held = useRef<{ index: number; position: THREE.Vector3 } | null>(null);
  const [target, setTarget] = useState<THREE.Object3D | null>(null);
  const sel = state.selection;
  const robot = state.doc?.robot;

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

  // Enquadra o robo quando um projeto novo aparece.
  useEffect(() => {
    let radius = 0.1;
    scene.geoms.forEach((g) => {
      if (g.body === "world") return;
      const i = scene.bodies.indexOf(g.body);
      const p = scene.rest[i] ?? [0, 0, 0];
      radius = Math.max(radius, Math.hypot(p[0], p[1], p[2]) + Math.max(...g.size));
    });
    const root = scene.rest[0] ?? [0, 0, 0];
    const center = new THREE.Vector3(root[0], root[1], root[2]);
    three.camera.position.copy(center).add(new THREE.Vector3(1.6, -2.1, 1.3).multiplyScalar(radius));
    controls.current?.target.copy(center);
    controls.current?.update();
    lastRoot.current = center.clone();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [props.fitKey]);

  // Alvo do gizmo: o corpo ou a montagem selecionada, so na edicao.
  useEffect(() => {
    const key = sel && (sel.kind === "body" || sel.kind === "mount") ? `${sel.kind}:${sel.name}` : null;
    setTarget(props.editable && key ? (objects.current.get(key) ?? null) : null);
  }, [sel, props.editable, scene]);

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
      if (light.current) {
        light.current.position.set(root.x + 0.6, root.y - 0.5, root.z + 1.4);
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
      const was = scene.mounts.find((m) => m.name === pending.name)?.pos;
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
  return (
    <>
      <hemisphereLight args={[theme.sky, theme.bounce, 2.2]} position={[0, 0, 1]} />
      <directionalLight ref={light} intensity={1.8} castShadow shadow-mapSize={[2048, 2048]} shadow-bias={-0.0004} shadow-radius={6}>
        <orthographicCamera attach="shadow-camera" args={[-0.7, 0.7, 0.7, -0.7, 0.1, 4]} />
      </directionalLight>
      {ground.map((g, i) => (
        <Ground key={i} geom={g} theme={theme} />
      ))}
      {scene.bodies.map((name, i) => {
        const selected = sel?.kind === "body" && sel.name === name;
        const rest = scene.rest[i];
        return (
          <group
            key={name}
            ref={(o) => register(`body:${name}`, o)}
            userData={{ bodyGroup: name }}
            position={[rest[0], rest[1], rest[2]]}
            onClick={(e) => {
              // Uma montagem no mesmo raio tem preferencia: ela pode estar dentro do corpo.
              // Soltar depois de arrastar (girar a camera, puxar o gizmo) nao e clique.
              if (e.delta > DRAG_PIXELS || gizmoJustReleased()) return;
              if (e.intersections.some((hit) => hit.object.userData.mount)) return;
              e.stopPropagation();
              dispatch({ type: "select", selection: { kind: "body", name } });
            }}
          >
            {scene.geoms
              .filter((g) => g.body === name)
              .map((g, k) => (
                <GeomMesh
                  key={k}
                  geom={g}
                  color={g.shape === "cylinder" || g.shape === "sphere" ? theme.bodyDark : theme.body}
                  edge={selected ? theme.accent : theme.edge}
                />
              ))}
            {scene.mounts
              .filter((m) => m.body === name)
              .map((m) => (
                <Marker
                  key={m.name}
                  mount={m}
                  model={state.parts.find((p) => p.id === m.part)?.model ?? m.part}
                  theme={theme}
                  selected={sel?.kind === "mount" && sel.name === m.name}
                  register={register}
                  onSelect={() => dispatch({ type: "select", selection: { kind: "mount", name: m.name } })}
                />
              ))}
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

export function Viewport() {
  const { state, dispatch } = useStore();
  const s = useSim();
  const theme = useTheme();
  const bridge = useRef<Bridge | null>(null);
  const [fitKey, setFitKey] = useState(0);
  const hadScene = useRef(false);
  const [over, setOver] = useState(false);
  const downAt = useRef<[number, number] | null>(null);

  const showSim = state.view === "sim" && s.scene !== null && s.frames.length > 0;
  const scene = showSim ? s.scene : (state.check?.scene ?? null);
  const stale = !showSim && (state.errors.length > 0 || state.checkedRevision !== state.revision);
  const editable = !showSim && !stale;

  useEffect(() => {
    const has = state.check !== null;
    if (has && !hadScene.current) setFitKey((k) => k + 1);
    hadScene.current = has;
  }, [state.check]);

  const drop = (event: React.DragEvent) => {
    event.preventDefault();
    setOver(false);
    const partId = event.dataTransfer.getData(PART_MIME) || event.dataTransfer.getData("text/plain");
    const part = state.parts.find((p) => p.id === partId);
    const robot = state.doc?.robot;
    const b = bridge.current;
    const refuse = (message: string) => dispatch({ type: "notice", errors: [{ where: "vista 3D", message }] });
    if (!part || !robot || !b) return;
    if (!editable) return refuse("solte peças com o projeto válido e fora da reprodução da simulação");
    const box = b.canvas.getBoundingClientRect();
    const ndc = new THREE.Vector2(
      ((event.clientX - box.left) / box.width) * 2 - 1,
      -((event.clientY - box.top) / box.height) * 2 + 1,
    );
    const ray = new THREE.Raycaster();
    ray.setFromCamera(ndc, b.camera);
    const hit = ray.intersectObjects(b.scene.children, true).find((h) => h.object.userData.body);
    if (!hit) return refuse("solte a peça em cima de um corpo");
    const name = hit.object.userData.body as string;
    let group: THREE.Object3D | null = hit.object;
    while (group && group.userData.bodyGroup !== name) group = group.parent;
    const body = robot.bodies.find((x) => x.name === name);
    const pose = parsePose(body?.pose);
    if (!group || !body) return;
    if (!pose) return refuse(`não sei ler as unidades da pose de ${name}; use o botão da biblioteca`);
    // Ponto de soltura: mundo -> referencial do corpo -> referencial do robo em repouso.
    const local = group.worldToLocal(hit.point.clone());
    const mount = newMount(robot, part, name, mmVec(bodyLocalToRobot(pose, [local.x, local.y, local.z])));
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
      onDragOver={(e) => {
        if (e.dataTransfer.types.includes(PART_MIME)) {
          e.preventDefault();
          e.dataTransfer.dropEffect = "copy";
          setOver(true);
        }
      }}
      onPointerDownCapture={(e) => {
        downAt.current = [e.clientX, e.clientY];
      }}
      onDragLeave={() => setOver(false)}
      onDrop={drop}
    >
      {scene ? (
        <>
          <Boundary>
            <Canvas
              shadows="percentage"
              flat
              dpr={[1, 2]}
              camera={{ position: [0.5, -0.65, 0.4], up: [0, 0, 1], fov: 38, near: 0.01, far: 80 }}
              onPointerMissed={(event) => {
                const from = downAt.current;
                if (gizmoJustReleased()) return;
                if (from && Math.hypot(event.clientX - from[0], event.clientY - from[1]) > DRAG_PIXELS) return;
                dispatch({ type: "select", selection: null });
              }}
            >
              <SceneView scene={scene} showSim={showSim} editable={editable} theme={theme} bridge={bridge} fitKey={fitKey} />
            </Canvas>
          </Boundary>
          <PoseReadout scene={scene} showSim={showSim} />
          {stale && state.errors.length > 0 && (
            <p className="viewport-badge" data-testid="stale-badge">
              Mostrando a última versão válida
            </p>
          )}
        </>
      ) : (
        <p className="viewport-message">
          {state.errors.length > 0 ? "Ainda não há uma versão válida para desenhar." : "Carregando a cena."}
        </p>
      )}
    </div>
  );
}
