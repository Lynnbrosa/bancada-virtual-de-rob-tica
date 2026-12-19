// Formas dos documentos e das respostas do servidor. As cotas ficam como texto
// com unidade ("120 mm"): o navegador nao converte nem valida, so edita.

export type Dim = string;

export interface Pose {
  xyz?: Dim[];
  rpy?: Dim[];
}

export interface Geometry {
  shape: "box" | "cylinder" | "sphere" | "mesh";
  size?: Dim[];
  radius?: Dim;
  length?: Dim;
  file?: string;
  file_unit?: string;
}

export interface Body {
  name: string;
  geometry: Geometry;
  pose?: Pose;
  material?: string | null;
  mass?: Dim | null;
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

export interface Wire {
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
  controller?: string | null;
}

// Cenario e missao sao tratados como documentos genericos: a interface edita
// alguns campos conhecidos e preserva o resto.
export type Json = Record<string, unknown>;

export interface Doc {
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

export interface SceneMount {
  name: string;
  part: string;
  category: string;
  body: string;
  pos: number[];
}

export interface Scene {
  bodies: string[];
  rest: number[][];
  geoms: Geom[];
  mounts: SceneMount[];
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
