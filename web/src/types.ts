// Formas dos documentos e das respostas do servidor. As cotas ficam como texto
// com unidade ("120 mm"): o navegador nao converte nem valida, so edita.

export type Dim = string;

export interface Pose {
  xyz?: Dim[];
  rpy?: Dim[];
}

export interface Geometry {
  shape: "box" | "cylinder" | "sphere" | "mesh" | "solido";
  size?: Dim[];
  radius?: Dim;
  length?: Dim;
  file?: string;
  file_unit?: string;
  // `solido`: nome de uma peca da oficina, em `Robot.pieces`.
  piece?: string;
}

export interface Body {
  name: string;
  geometry: Geometry;
  pose?: Pose;
  material?: string | null;
  mass?: Dim | null;
  // Helice: a tela so le o diametro e a mao para desenhar as pas.
  propeller?: { diameter: Dim; hand: "left" | "right" } | null;
  // Desenho detalhado (GLB do projeto) e o que nele nao existe na fisica.
  visual?: { file: string; note?: string | null } | null;
}

export interface Joint {
  name: string;
  type: "fixed" | "hinge" | "slide" | "ball" | "free";
  parent: string;
  child: string;
  pose?: Pose;
  axis?: number[];
}

export interface Mount {
  name: string;
  part: string;
  body: string;
  pose?: Pose;
  drives_joint?: string | null;
}

// Fio da versao 2 do documento: id estavel e pontas "montagem.pino" (ou
// "montagem.terminal" em peca sem pinos).
export interface Wire {
  id: string;
  a: string;
  b: string;
}

export interface Robot {
  schema_version?: number;
  name: string;
  bodies: Body[];
  joints?: Joint[];
  mounts?: Mount[];
  wires?: Wire[];
  // Pecas da oficina embutidas no documento. A interface nao as edita ainda: so
  // preserva e manda de volta ao servidor.
  pieces?: Record<string, Json>;
  controller?: string | null;
}

// Cenario e missao sao tratados como documentos genericos: a interface edita
// alguns campos conhecidos e preserva o resto.
export type Json = Record<string, unknown>;

export interface Doc {
  // Pasta do projeto aberto: os caminhos relativos do documento valem a partir dela.
  // Viaja com o documento, entao desfazer uma abertura traz o projeto anterior.
  project?: string;
  robot: Robot;
  scenario: Json;
  mission: Json;
}

export interface ApiError {
  where: string;
  message: string;
}

export interface Part {
  id: string;
  category: string;
  manufacturer: string;
  model: string;
  review_status: string;
  mass: number | null;
  price: { value: number; currency: string } | null;
  specs: { name: string; value: number; unit: string; confidence: string }[];
  geometry: PartGeometry | null;
}

// Referencial em SI: origem (m) e as colunas X, Y, Z da rotacao, escritos no
// referencial da peca (ou do corpo, para ponto de fixacao de corpo).
export interface Placement {
  pos: number[];
  x: number[];
  y: number[];
  z: number[];
}

// Caixa: centrada em X e Y do `at`, cresce em +Z. Cilindro: eixo em +Z do `at`,
// de z = 0 a z = length; `flat` (eixo D) e a distancia da face do chanfro ao lado
// oposto, com o chanfro do lado +X. `flat_length` e quanto do comprimento tem
// chanfro, a partir da ponta (z = length); ausente ou null = o comprimento todo.
export type EnvelopeShape =
  | { shape: "box"; name: string | null; at: Placement; size: number[] }
  | { shape: "cylinder"; name: string | null; at: Placement; diameter: number; length: number; flat: number | null; flat_length?: number | null };

export interface MountPointInfo {
  name: string;
  type: "eixo_d" | "furo_d" | "circulo_de_furos" | "face";
  at: Placement;
  diameter: number | null;
  flat: number | null;
  flat_length?: number | null;
  length: number | null;
  count: number | null;
  circle_diameter: number | null;
  hole: string | null;
  thread: string | null;
  hole_diameter: number | null;
}

export interface PinInfo {
  name: string;
  terminal: string | null;
  role: "alimentacao" | "terra" | "motor" | "pwm" | "encoder" | "i2c" | "sinal";
  direction: "entrada" | "saida" | "bidirecional" | "passivo";
  voltage_min: number | null;
  voltage_max: number | null;
  required: boolean;
}

export interface PartGeometry {
  frame: string | null;
  envelope: EnvelopeShape[];
  mounts: MountPointInfo[];
  pins: PinInfo[];
  model: { source_url: string; license: string; redistributable: boolean } | null;
}

// Ponto de fixacao de um corpo (pecas da oficina de CAD, etapa seguinte). `info`
// e o ponto em SI no referencial do corpo, no mesmo formato dos pontos das pecas
// da biblioteca: serve para desenhar e para achar o ponto mais perto. `point` e o
// documento do ponto como o servidor o valida (MountPoint, com fonte): vai
// inteiro no pedido de encaixe. A interface nao deriva um do outro.
export interface BodyMountPoint {
  info: MountPointInfo;
  point: Json;
}

export interface Finding {
  severity: "erro" | "aviso";
  rule: "tensao" | "polaridade" | "saida_em_saida" | "pino_obrigatorio" | "ligacao";
  message: string;
  wires: string[];
  pins: string[];
}

export interface WiringResult {
  findings: Finding[];
  unchecked: string[];
  wires: Wire[];
}

export interface FitEnd {
  part?: string;
  name?: string;
  point?: Json;
}

export interface FitResult {
  ok: boolean;
  reason: string;
  positions: number;
  pose: { xyz: number[]; rpy: number[] } | null;
}

export interface Geom {
  body: string;
  shape: "plane" | "box" | "cylinder" | "sphere" | "mesh";
  size: number[];
  pos: number[];
  quat: number[];
  vertices?: number[];
  faces?: number[];
}

// Resposta de /api/robot/meshes: vertices (x, y, z em metros, no referencial da
// peca) e faces (tres indices por triangulo).
export interface MeshesResult {
  bodies: Record<string, string>;
  meshes: Record<string, { vertices: number[]; faces: number[] }>;
  // peca -> pontos de fixacao que o documento da peca declara.
  mounts?: Record<string, BodyMountPoint[]>;
  errors: Record<string, string>;
}

export interface SceneMount {
  name: string;
  part: string;
  category: string;
  body: string;
  pos: number[];
}

// Esteira no referencial do corpo que a segura; o eixo das rodas e o z de `quat`.
export interface SceneTrack {
  name: string;
  body: string;
  ends: [number[], number[]];
  quat: number[];
  radius: number;
  half: number;
}

export interface Scene {
  bodies: string[];
  rest: number[][];
  geoms: Geom[];
  mounts: SceneMount[];
  tracks?: SceneTrack[];
  uphill: number[];
}

export interface BomLine {
  part: string;
  model: string;
  quantity: number;
  mass: number | null;
  price: number | null;
  currency: string | null;
}

export interface Bom {
  lines: BomLine[];
  total_mass: number;
  cost: Record<string, number>;
  unpriced: string[];
}

export interface CheckResult {
  scene: Scene;
  bom: Bom;
  motors: string[];
}

// Peca da oficina que o servidor esta construindo agora para a fisica.
export interface CompilingPiece {
  piece: string;
  stage: "solido" | "espera" | "colisao";
  seconds: number;
}

export interface Frame {
  t: number;
  poses: number[][];
  bus_voltage: number | null;
  battery_current: number | null;
  motor_current: (number | null)[];
  motor_speed: (number | null)[];
  winding_temperature: (number | null)[];
  uphill_velocity: number | null;
}

export interface SimEnd {
  flags: unknown;
  notes: string[];
  summary: {
    distance: number | null;
    final_speed: number | null;
    min_bus_voltage: number | null;
    peak_battery_current: number | null;
    upright: boolean;
  };
}

export interface Suggestion {
  replace_part_id: string;
  with_part_id: string;
  effect: string;
  margin_after: number;
  cost_delta: number | null;
  currency: string | null;
}

// Um parametro que move a margem. `owner` e o id da peca ou "cenario"; elasticidade e
// quantos por cento a razao capacidade / exigencia muda com 1% a mais no parametro.
export interface Driver {
  owner: string;
  parameter: string;
  confidence: string;
  elasticity: number;
  variance_share: number;
}

export interface Verdict {
  test_id: string;
  title: string;
  status: "passa" | "passa_com_margem_baixa" | "nao_passa" | "nao_validado" | "nao_avaliado";
  capacity: number | null;
  demand: number | null;
  unit: string;
  margin: number | null;
  margin_p05: number | null;
  margin_p95: number | null;
  pass_fraction: number | null;
  samples: number;
  confidence: string | null;
  bottleneck_part_id: string | null;
  uses_unreviewed_parts: boolean;
  drivers?: Driver[];
  suggestions: Suggestion[];
  explanation: string;
  notes: string[];
}

export interface VerdictResult {
  samples: number;
  seed: number;
  discarded: number;
  verdicts: Verdict[];
}

export interface Snapshot {
  name: string;
  doc: Doc;
  bom: Bom | null;
  verdicts: Verdict[] | null;
}

export type Selection =
  | { kind: "body" | "joint" | "mount"; name: string }
  | { kind: "wire"; name: string }
  | null;

// Multidao (WS /api/crowd): a mensagem que abre a corrida e a que fecha. Os quadros
// sao binarios; a ordem dos numeros esta em crowd.ts. As listas por mundo tem uma
// copia a mais do que o pedido: o mundo 0, nominal, fora de counts, share e interval.
export interface CrowdStart {
  scene: Scene;
  bodies: string[];
  worlds: number;
  frame_period: number;
  duration: number;
  goal: number;
  angle_deg: number;
  uphill: number[];
  lateral: number[];
  size: number[];
  device: "GPU" | "CPU";
  // `owner` e o id da peca ou "cenario".
  parameters: { owner: string; field: string; tolerance: number }[];
  // Por mundo, um fator por parametro: 1 e o valor da peca.
  factors: number[][];
}

export interface CrowdEnd {
  outcomes: number[];
  arrival: (number | null)[];
  counts: Record<string, number>;
  share: number;
  interval: [number, number];
  causes: { owner: string; field: string; strength: number }[];
  // `limits_deg`: inclinacao maxima de cada mundo pela conta analitica, 0 = nominal.
  analytic: { share: number; agreement: number; limits_deg?: number[] } | null;
  elapsed: number;
  speedup: number;
  notes: string[];
}
