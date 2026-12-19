// Chamadas ao servidor local. Todo erro vira uma lista {where, message}, seja
// qual for a forma em que o servidor respondeu.

import type { ApiError, CheckResult, Doc, Json, Part, Robot, VerdictResult } from "./types";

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
    throw new ApiFailure([{ where: "servidor", message: "sem resposta do servidor local" }]);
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
  project: (name: string) =>
    json<{ robot: Robot; scenario: Json | null; mission: Json | null }>(
      `/api/projects/${encodeURIComponent(name)}`,
    ),
  importText: async (text: string) => (await json<{ document: Json }>("/api/import", { text })).document,
  exportYaml: async (document: unknown) => (await request("/api/export", { document })).text(),
  wheeled: async (spec: Json) => (await json<{ robot: Robot }>("/api/template/wheeled", spec)).robot,
  check: (doc: Doc, signal?: AbortSignal) =>
    json<CheckResult>("/api/check", { robot: doc.robot, scenario: doc.scenario }, signal),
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

export function download(name: string, text: string, type: string): void {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
