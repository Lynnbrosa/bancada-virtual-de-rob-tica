// Chamadas ao servidor local. Todo erro vira uma lista {where, message}, seja
// qual for a forma em que o servidor respondeu.

import type {
  ApiError,
  CheckResult,
  CompilingPiece,
  Doc,
  FitEnd,
  FitResult,
  Json,
  MeshesResult,
  Part,
  Pose,
  Robot,
  VerdictResult,
  Wire,
  WiringResult,
} from "./types";
import type { BuildReply, PecaDoc, TemplateInfo, TemplateReply } from "./shop/doc";

// Uma peca da oficina no pedido: o documento, ou o caminho de um script do projeto.
export type CadSource =
  | { document: PecaDoc }
  | { script: string; material: string; params: Record<string, string>; project?: string };

export class ApiFailure extends Error {
  errors: ApiError[];
  constructor(errors: ApiError[]) {
    super(errors.map((e) => `${e.where}: ${e.message}`).join("; "));
    this.errors = errors;
  }
}

function normalise(detail: unknown, status: number): ApiError[] {
  if (Array.isArray(detail)) {
    return detail.map((item) => {
      const e = item as Record<string, unknown>;
      if (typeof e.where === "string") return { where: e.where, message: String(e.message) };
      // Erro de validacao do proprio FastAPI: {loc, msg}.
      const loc = Array.isArray(e.loc) ? e.loc.filter((p) => p !== "body").join(".") : "pedido";
      return { where: loc || "pedido", message: String(e.msg ?? "pedido inválido") };
    });
  }
  if (typeof detail === "string") return [{ where: "servidor", message: detail }];
  // Falha da oficina de CAD: {ok: false, feature, message}.
  if (detail !== null && typeof detail === "object" && typeof (detail as { message?: unknown }).message === "string") {
    const failure = detail as { feature?: string | null; message: string };
    return [{ where: failure.feature ? `operação ${failure.feature}` : "oficina", message: failure.message }];
  }
  return [{ where: "servidor", message: `erro ${status}` }];
}

async function request(path: string, body?: unknown, signal?: AbortSignal): Promise<Response> {
  let reply: Response;
  try {
    reply = await fetch(path, {
      method: body === undefined ? "GET" : "POST",
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    });
  } catch (exc) {
    if ((exc as Error).name === "AbortError") throw exc;
    throw new ApiFailure([{ where: "servidor", message: "sem resposta do servidor local. Confira se `bancada serve` continua aberto no terminal e recarregue a página" }]);
  }
  if (!reply.ok) {
    let detail: unknown = null;
    try {
      detail = (await reply.json()).detail;
    } catch {
      detail = null;
    }
    throw new ApiFailure(normalise(detail, reply.status));
  }
  return reply;
}

const json = async <T>(path: string, body?: unknown, signal?: AbortSignal): Promise<T> =>
  (await request(path, body, signal)).json() as Promise<T>;

export const api = {
  parts: () => json<Part[]>("/api/parts"),
  projects: () => json<string[]>("/api/projects"),
  project: (name: string, signal?: AbortSignal) =>
    json<{ robot: Robot; scenario: Json | null; mission: Json | null }>(
      `/api/projects/${encodeURIComponent(name)}`,
      undefined,
      signal,
    ),
  importText: async (text: string) => (await json<{ document: Json }>("/api/import", { text })).document,
  exportYaml: async (document: unknown) => (await request("/api/export", { document })).text(),
  wheeled: async (spec: Json) => (await json<{ robot: Robot }>("/api/template/wheeled", spec)).robot,
  check: (doc: Doc, signal?: AbortSignal) =>
    json<CheckResult>("/api/check", { robot: doc.robot, scenario: doc.scenario, project: doc.project }, signal),
  // Mesma resposta, sem a decomposicao da colisao: serve so para desenhar e listar.
  draft: (doc: Doc, signal?: AbortSignal) =>
    json<CheckResult>("/api/scene", { robot: doc.robot, scenario: doc.scenario, project: doc.project }, signal),
  // Malha de desenho dos corpos feitos na oficina (`shape: solido`).
  meshes: (robot: Robot, project: string | undefined, signal?: AbortSignal) =>
    json<MeshesResult>("/api/robot/meshes", { document: robot, project }, signal),
  // O que o servidor esta construindo agora: so para dizer na tela o que demora.
  compiling: async (signal?: AbortSignal) =>
    (await json<{ active: CompilingPiece[] }>("/api/compiling", undefined, signal)).active,
  // Achados das ligacoes eletricas, sem compilar: a vista eletrica chama a cada fio.
  wiring: (robot: Robot, signal?: AbortSignal) => json<WiringResult>("/api/wiring", { document: robot }, signal),
  // Fios de terminal viram fios de pino, com ids novos. So ao carregar um documento.
  expandWires: async (robot: Robot) => (await json<{ wires: Wire[] }>("/api/wiring/expand", { document: robot })).wires,
  // Encaixe de dois pontos de fixacao. A conta e so do servidor.
  fit: (moving: FitEnd, fixed: FitEnd, fixedPose: Pose, position: number) =>
    json<FitResult>("/api/fit", { moving, fixed, fixed_pose: fixedPose, position }),
  // Oficina de CAD. Falha de feature volta como resposta ({ok: false}), nao como erro.
  cadBuild: (source: CadSource, signal?: AbortSignal) => json<BuildReply>("/api/cad/build", source, signal),
  cadExport: async (source: CadSource & { format: "step" | "stl" | "3mf" }) => {
    const reply = await request("/api/cad/export", source);
    return {
      name: decodeURIComponent(reply.headers.get("X-Bancada-Filename") ?? `peca.${source.format}`),
      blob: await reply.blob(),
      // So o STL traz a conferencia da malha.
      watertight: reply.headers.get("X-Bancada-Watertight") !== "0",
      withinTolerance: reply.headers.get("X-Bancada-Within-Tolerance") !== "0",
    };
  },
  cadTemplates: () => json<TemplateInfo[]>("/api/cad/templates"),
  cadTemplate: (id: string, args: Record<string, unknown>) =>
    json<TemplateReply>(`/api/cad/templates/${encodeURIComponent(id)}`, { args }),
  verdict: (doc: Doc, samples: number) => json<VerdictResult>("/api/verdict", { ...doc, samples }),
  report: async (doc: Doc, samples: number) => {
    const reply = await request("/api/report", { ...doc, samples });
    const header = reply.headers.get("Content-Disposition") ?? "";
    const name = /filename="([^"]+)"/.exec(header)?.[1] ?? "relatorio.html";
    return { name, html: await reply.text() };
  },
};

export function errorsOf(exc: unknown): ApiError[] {
  if (exc instanceof ApiFailure) return exc.errors;
  return [{ where: "interface", message: String((exc as Error)?.message ?? exc) }];
}

export function download(name: string, content: BlobPart, type: string): void {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
