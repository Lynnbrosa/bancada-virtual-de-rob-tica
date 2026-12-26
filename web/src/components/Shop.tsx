// Oficina de pecas: a arvore de features (historico), os parametros com nome, o
// esboco 2D, a peca construida pelo servidor e a passagem da peca para o robo.
// Tres pedacos, um por coluna da tela: ShopLeft, ShopCenter e ShopRight.

import { ArrowDown, ArrowUp, Plus, Redo2, Trash2, Undo2, X } from "lucide-react";
import { Fragment, useEffect, useRef, useState } from "react";
import { api, download, errorsOf } from "../api";
import { categoryLabel, mountTypeLabel } from "../categories";
import {
  DIRECTIONS,
  emptyPiece,
  ENTITY_LABEL,
  entityKind,
  moveFeature,
  newFeature,
  opLabel,
  OPS,
  removeFeature,
  renameFeature,
  sketchesBefore,
  solidsBefore,
  validId,
  validPieceName,
  withFeature,
  type EdgeSelection,
  type Entity,
  type EntityKind,
  type FaceRef,
  type Feature,
  type Op as FeatureOp,
  type PecaDoc,
  type Point2,
  type TemplateInfo,
  type TemplatePiece,
} from "../shop/doc";
import { useShop } from "../shop/store";
import { uniqueName, type Op } from "../state/ops";
import { useStore } from "../state/store";
import type { ApiError, Part } from "../types";
import { num } from "../units";
import { ShopSketch } from "./ShopSketch";
import { ShopView } from "./ShopView";
import { Dialog, ErrorList, FieldRow, ICON, IconButton, Panel, SelectRow, TextField } from "./ui";

const ZERO2: Point2 = ["0 mm", "0 mm"];
const AXIS_OPTIONS = ["X", "Y", "Z"].map((v) => ({ value: v, label: v }));
const DIRECTION_OPTIONS = DIRECTIONS.map((v) => ({ value: v, label: v }));
const NONE = "";

const CONFIDENCE: Record<string, string> = {
  datasheet: "da folha de dados",
  medido: "medido",
  estimado: "estimado",
};

function useMaterials() {
  const { state } = useStore();
  return state.parts.filter((p) => p.category === "material");
}

const materialOptions = (materials: ReturnType<typeof useMaterials>) =>
  materials.map((m) => ({ value: m.id, label: `${m.model} (${m.id})` }));

// --- coluna esquerda: peca, parametros e historico ---------------------------------

// Pecas para escolher num modelo: primeiro as que ja estao no robo, depois por categoria.
function partGroups(parts: Part[], used: Set<string>): [string, Part[]][] {
  const out = new Map<string, Part[]>();
  for (const p of parts) {
    if (p.category === "material") continue;
    const label = used.has(p.id) ? "Já no robô" : categoryLabel(p.category);
    out.set(label, [...(out.get(label) ?? []), p]);
  }
  return [...out.entries()].sort(([a], [b]) => (a === "Já no robô" ? -1 : b === "Já no robô" ? 1 : a.localeCompare(b)));
}

function TemplateDialog({ initial, onClose }: { initial?: string; onClose: () => void }) {
  const { state } = useStore();
  const { shop, shopDispatch } = useShop();
  const materials = useMaterials();
  const [id, setId] = useState(initial ?? shop.templates[0]?.id ?? "");
  const form = useRef<HTMLDivElement>(null);
  const [values, setValues] = useState<Record<string, string>>({});
  const [errors, setErrors] = useState<ApiError[]>([]);
  const [busy, setBusy] = useState(false);
  const [pieces, setPieces] = useState<TemplatePiece[]>([]);
  const template: TemplateInfo | undefined = shop.templates.find((t) => t.id === id);

  useEffect(() => {
    if (!id && shop.templates[0]) setId(shop.templates[0].id);
  }, [id, shop.templates]);
  useEffect(() => {
    setValues({});
    setErrors([]);
    setPieces([]);
  }, [id]);

  const valueOf = (name: string, fallback: string) => values[name] ?? fallback;
  const open = (piece: TemplatePiece) => {
    shopDispatch({ type: "open", doc: piece.document, origins: piece.origins, notes: piece.notes });
    onClose();
  };

  // O material que o modelo sugere, quando a biblioteca o tem; senao o primeiro.
  const materialDefault = (suggested: unknown) =>
    materials.find((m) => m.id === suggested)?.id ?? materials[0]?.id ?? "";

  const generate = async () => {
    if (!template) return;
    const args: Record<string, unknown> = {};
    const empty: typeof template.args = [];
    for (const arg of template.args) {
      const fallback =
        arg.kind === "material" ? materialDefault(arg.default) : arg.default === null || arg.default === undefined ? "" : String(arg.default);
      const raw = valueOf(arg.name, fallback).trim();
      if (raw === "" && arg.required) empty.push(arg);
      if (raw === "") continue;
      args[arg.name] = arg.kind === "inteiro" ? Number(raw) : raw;
    }
    // Campo obrigatorio vazio: diz qual pelo nome que esta na tela e leva o foco a ele.
    if (empty.length > 0) {
      setErrors(
        empty.map((arg) => ({
          where: arg.title,
          message: arg.kind === "peca" ? "escolha uma peça da biblioteca para gerar o modelo" : "preencha este campo para gerar o modelo",
        })),
      );
      form.current?.querySelector<HTMLElement>(`[data-testid="template-arg-${empty[0].name}"]`)?.focus();
      return;
    }
    setBusy(true);
    setErrors([]);
    try {
      const reply = await api.cadTemplate(template.id, args);
      if (!reply.ok) setErrors([{ where: template.title, message: reply.message }]);
      else if (reply.pieces.length === 1) open(reply.pieces[0]);
      else setPieces(reply.pieces);
    } catch (exc) {
      setErrors(errorsOf(exc));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog title="Abrir modelo pronto" onClose={onClose} testId="template-dialog">
      {shop.templates.length === 0 ? (
        <p className="muted">O servidor não devolveu modelos prontos.</p>
      ) : (
        <div className="form-stack" ref={form}>
          <SelectRow
            label="Modelo"
            value={id}
            testId="template-id"
            options={shop.templates.map((t) => ({ value: t.id, label: t.title }))}
            onChange={setId}
          />
          {template && <p className="inline-note">{template.description}</p>}
          {template?.args.map((arg) => {
            // Campo que ja vem preenchido nao precisa do aviso de opcional.
            const filled = arg.default !== null && arg.default !== undefined;
            const label = arg.required || filled ? arg.title : `${arg.title} (opcional)`;
            const testId = `template-arg-${arg.name}`;
            const set = (text: string) => setValues((v) => ({ ...v, [arg.name]: text }));
            if (arg.kind === "peca") {
              const used = new Set((state.doc?.robot.mounts ?? []).map((m) => m.part));
              return (
                <div key={arg.name}>
                  <div className="row">
                    <span className="row-label">{label}</span>
                    <div className="row-control">
                      <select
                        className="input"
                        aria-label={label}
                        value={valueOf(arg.name, "")}
                        data-testid={testId}
                        onChange={(e) => set(e.target.value)}
                      >
                        <option value="">{arg.required ? "Escolha a peça" : "Nenhuma"}</option>
                        {partGroups(state.parts, used).map(([group, parts]) => (
                          <optgroup key={group} label={group}>
                            {parts.map((p) => (
                              <option key={p.id} value={p.id}>
                                {p.model} ({p.id})
                              </option>
                            ))}
                          </optgroup>
                        ))}
                      </select>
                    </div>
                  </div>
                  {arg.needs && <p className="inline-note indent">Precisa de: {arg.needs}.</p>}
                </div>
              );
            }
            if (arg.kind === "material") {
              return (
                <SelectRow
                  key={arg.name}
                  label={label}
                  value={valueOf(arg.name, materialDefault(arg.default))}
                  testId={testId}
                  options={materialOptions(materials)}
                  onChange={set}
                />
              );
            }
            if (arg.kind === "escolha") {
              return (
                <SelectRow
                  key={arg.name}
                  label={label}
                  value={valueOf(arg.name, String(arg.default ?? ""))}
                  testId={testId}
                  options={arg.choices.map((c) => ({ value: c, label: c }))}
                  onChange={set}
                />
              );
            }
            return (
              <FieldRow
                key={arg.name}
                label={label}
                value={valueOf(arg.name, arg.default === null || arg.default === undefined ? "" : String(arg.default))}
                placeholder={arg.kind === "inteiro" ? "número inteiro" : "ex.: 40 mm"}
                testId={testId}
                onCommit={set}
              />
            );
          })}
          <ErrorList errors={errors} testId="template-errors" />
          {pieces.length > 0 && (
            <div className="form-stack" data-testid="template-pieces">
              <p className="inline-note">O modelo gera {pieces.length} peças. A oficina edita uma de cada vez: escolha qual abrir.</p>
              <div className="button-row">
                {pieces.map((piece) => (
                  <button key={piece.name} type="button" className="button" data-testid={`template-open-${piece.name}`} onClick={() => open(piece)}>
                    Abrir {piece.name}
                  </button>
                ))}
              </div>
            </div>
          )}
          <div className="button-row end">
            <button type="button" className="button primary" data-testid="template-generate" disabled={busy || !template} onClick={generate}>
              {busy ? "Gerando" : "Gerar peça"}
            </button>
          </div>
        </div>
      )}
    </Dialog>
  );
}

function ParamsPanel({ doc }: { doc: PecaDoc }) {
  const { shop, shopDispatch } = useShop();
  const [name, setName] = useState("");
  const [value, setValue] = useState("");
  const [problem, setProblem] = useState("");
  const resolved = new Map((shop.build?.params ?? []).map((p) => [p.name, p]));
  const fresh = shop.builtRevision === shop.revision && shop.failure === null;
  const edit = (params: Record<string, string>) => shopDispatch({ type: "edit", doc: { ...doc, params } });

  const add = () => {
    const key = name.trim();
    if (!/^[a-z_][a-z0-9_]*$/i.test(key)) return setProblem("o nome começa com letra e só tem letras, números e _");
    if (key in doc.params) return setProblem(`já existe um parâmetro ${key}`);
    if (value.trim() === "") return setProblem("escreva o valor, por exemplo 4 mm");
    setProblem("");
    setName("");
    setValue("");
    edit({ ...doc.params, [key]: value.trim() });
  };

  return (
    <Panel title="Parâmetros" testId="shop-params">
      {Object.keys(doc.params).length === 0 && <p className="muted small">Nenhum parâmetro. As cotas podem citar parâmetros pelo nome.</p>}
      <ul className="param-list">
        {Object.entries(doc.params).map(([key, expression]) => {
          const r = resolved.get(key);
          const literal = r && r.text.replace(/\s/g, "") === expression.replace(/\s/g, "");
          return (
            <li key={key} className="param" title={shop.origins[key]}>
              <span className="param-name mono">
                {/* Nome comprido quebra no sublinhado, em vez de ser cortado. */}
                {key.split("_").map((word, i) => (
                  <Fragment key={i}>
                    {i > 0 && "_"}
                    {i > 0 && <wbr />}
                    {word}
                  </Fragment>
                ))}
              </span>
              <TextField
                value={expression}
                label={`Valor de ${key}`}
                testId={`param-${key}`}
                onCommit={(text) => text.trim() !== "" && edit({ ...doc.params, [key]: text.trim() })}
              />
              <IconButton
                label={`Remover o parâmetro ${key}`}
                onClick={() => {
                  const { [key]: _gone, ...rest } = doc.params;
                  edit(rest);
                }}
              >
                <Trash2 {...ICON} />
              </IconButton>
              {/* Valor resolvido pelo servidor, quando a expressao nao e um literal. */}
              {fresh && r && !literal && (
                <span className="param-value mono muted" data-testid={`param-value-${key}`}>
                  = {r.text}
                </span>
              )}
            </li>
          );
        })}
      </ul>
      <form
        className="param param-new"
        onSubmit={(e) => {
          e.preventDefault();
          add();
        }}
      >
        <input className="input mono" value={name} placeholder="nome" aria-label="Nome do parâmetro novo" data-testid="param-new-name" onChange={(e) => setName(e.target.value)} />
        <input className="input mono" value={value} placeholder="ex.: 4 mm" aria-label="Valor do parâmetro novo" data-testid="param-new-value" onChange={(e) => setValue(e.target.value)} />
        <button type="submit" className="icon-button" title="Adicionar parâmetro" aria-label="Adicionar parâmetro" data-testid="param-add">
          <Plus {...ICON} />
        </button>
      </form>
      {problem && (
        <p className="inline-note bad" role="alert">
          {problem}
        </p>
      )}
    </Panel>
  );
}

function featureDetail(f: Feature): string {
  if (f.op === "esboco") {
    const plane = f.plane as string | FaceRef;
    return typeof plane === "string" ? `plano ${plane}` : `face ${plane.direcao} de ${plane.face_de}`;
  }
  if (f.op === "extrudar" || f.op === "revolucionar") return String(f.sketch);
  if (f.op === "furo") return `${(f.on as FaceRef).face_de} ${(f.on as FaceRef).direcao}`;
  if (f.op === "uniao") return (f.of as string[]).join(" + ");
  if (f.op === "subtracao") return `${f.target} − ${(f.tools as string[]).join(", ")}`;
  return String(f.target ?? f.of ?? "");
}

function HistoryPanel({ doc }: { doc: PecaDoc }) {
  const { shop, shopDispatch } = useShop();
  const [reason, setReason] = useState("");
  const add = (op: FeatureOp) => {
    const made = newFeature(doc, op);
    if ("reason" in made) return setReason(made.reason);
    setReason("");
    shopDispatch({ type: "edit", doc: { ...doc, features: [...doc.features, made.feature] }, select: made.feature.id });
  };
  return (
    <Panel
      title="Histórico"
      testId="shop-history"
      actions={
        <label className="select-button">
          <Plus {...ICON} aria-hidden />
          <select aria-label="Adicionar operação" value="" data-testid="feature-add" onChange={(e) => e.target.value && add(e.target.value as FeatureOp)}>
            <option value="">Adicionar</option>
            {OPS.map((o) => (
              <option key={o.op} value={o.op} title={o.hint}>
                {o.label}
              </option>
            ))}
          </select>
        </label>
      }
    >
      {reason && (
        <p className="inline-note bad" role="alert" data-testid="feature-add-reason">
          Não deu para adicionar: {reason}.
        </p>
      )}
      <ol className="history">
        {doc.features.map((f, i) => {
          const failed = shop.failure?.feature === f.id && shop.builtRevision === shop.revision;
          return (
            <li
              key={f.id}
              className={`tree-item${shop.selected === f.id ? " selected" : ""}${failed ? " failed" : ""}`}
              data-testid={`feature-${f.id}`}
              data-failed={failed || undefined}
            >
              <button
                type="button"
                className="tree-label"
                title={`${opLabel(f.op)} ${f.id}: ${featureDetail(f)}`}
                aria-current={shop.selected === f.id}
                onClick={() => shopDispatch({ type: "select", id: shop.selected === f.id ? null : f.id })}
              >
                <span className="history-step mono">{i + 1}</span>
                <span className="tree-name">
                  {opLabel(f.op)} <span className="mono">{f.id}</span>
                </span>
                {failed && <span className="tree-detail">com erro</span>}
              </button>
              <IconButton label={`Subir ${f.id}`} disabled={i === 0} testId={`feature-up-${f.id}`} onClick={() => shopDispatch({ type: "edit", doc: moveFeature(doc, i, -1) })}>
                <ArrowUp {...ICON} />
              </IconButton>
              <IconButton
                label={`Descer ${f.id}`}
                disabled={i === doc.features.length - 1}
                testId={`feature-down-${f.id}`}
                onClick={() => shopDispatch({ type: "edit", doc: moveFeature(doc, i, 1) })}
              >
                <ArrowDown {...ICON} />
              </IconButton>
              <IconButton
                label={`Apagar ${f.id}`}
                disabled={doc.features.length === 1}
                testId={`feature-remove-${f.id}`}
                onClick={() => shopDispatch({ type: "edit", doc: removeFeature(doc, i) })}
              >
                <Trash2 {...ICON} />
              </IconButton>
            </li>
          );
        })}
      </ol>
      <p className="muted small">A peça é o sólido da última operação. Cada operação só cita as que vêm antes dela.</p>
    </Panel>
  );
}

function ScriptPanel() {
  const { state } = useStore();
  const { shop, shopDispatch } = useShop();
  const materials = useMaterials();
  const script = shop.script!;
  const [name, setName] = useState("");
  const [value, setValue] = useState("");
  const set = (patch: Partial<typeof script>) => shopDispatch({ type: "script", script: { ...script, ...patch } });
  return (
    <Panel
      title="Peça por script"
      testId="shop-script"
      actions={
        <IconButton label="Fechar a peça" onClick={() => shopDispatch({ type: "close" })}>
          <X {...ICON} />
        </IconButton>
      }
    >
      <p className="inline-note">
        O servidor roda um arquivo <span className="mono">.py</span> que já está na pasta do projeto, com tempo limite. A página só envia o
        caminho, nunca o código.
      </p>
      <SelectRow
        label="Projeto"
        value={shop.project}
        testId="script-project"
        options={state.projects.map((p) => ({ value: p, label: p }))}
        onChange={(project) => shopDispatch({ type: "script", script, project })}
      />
      <FieldRow label="Arquivo" value={script.script} placeholder="ex.: pecas/suporte.py" testId="script-path" onCommit={(text) => set({ script: text.trim() })} />
      <SelectRow label="Material" value={script.material} testId="script-material" options={materialOptions(materials)} onChange={(material) => set({ material })} />
      <h3 className="sub">Parâmetros do script</h3>
      <ul className="param-list">
        {Object.entries(script.params).map(([key, expression]) => (
          <li key={key} className="param">
            <span className="param-name mono">{key}</span>
            <TextField value={expression} label={`Valor de ${key}`} onCommit={(text) => set({ params: { ...script.params, [key]: text.trim() } })} />
            <IconButton
              label={`Remover o parâmetro ${key}`}
              onClick={() => {
                const { [key]: _gone, ...rest } = script.params;
                set({ params: rest });
              }}
            >
              <Trash2 {...ICON} />
            </IconButton>
          </li>
        ))}
      </ul>
      <form
        className="param param-new"
        onSubmit={(e) => {
          e.preventDefault();
          if (name.trim() === "" || value.trim() === "") return;
          set({ params: { ...script.params, [name.trim()]: value.trim() } });
          setName("");
          setValue("");
        }}
      >
        <input className="input mono" value={name} placeholder="nome" aria-label="Nome do parâmetro novo" onChange={(e) => setName(e.target.value)} />
        <input className="input mono" value={value} placeholder="ex.: 20 mm" aria-label="Valor do parâmetro novo" onChange={(e) => setValue(e.target.value)} />
        <button type="submit" className="icon-button" title="Adicionar parâmetro" aria-label="Adicionar parâmetro">
          <Plus {...ICON} />
        </button>
      </form>
    </Panel>
  );
}

export function ShopLeft() {
  const { state, dispatch } = useStore();
  const { shop, shopDispatch } = useShop();
  const materials = useMaterials();
  const [templates, setTemplates] = useState(false);
  const doc = shop.doc;
  const pieces = Object.keys(state.doc?.robot.pieces ?? {});

  useEffect(() => {
    if (shop.templates.length > 0) return;
    api
      .cadTemplates()
      .then((list) => shopDispatch({ type: "templates", templates: list }))
      .catch((exc) => dispatch({ type: "notice", errors: errorsOf(exc) }));
  }, [shop.templates.length, shopDispatch, dispatch]);

  if (shop.script) {
    return (
      <div className="column-scroll" data-testid="shop-left">
        <ScriptPanel />
      </div>
    );
  }

  if (!doc) {
    return (
      <div className="column-scroll" data-testid="shop-left">
        <Panel title="Peça" testId="shop-open">
          <p className="inline-note">Comece de um modelo pronto, de uma peça em branco ou de uma peça que já está no robô.</p>
          <div className="button-stack">
            <button type="button" className="button primary" data-testid="shop-open-template" onClick={() => setTemplates(true)}>
              Abrir modelo pronto
            </button>
            <button
              type="button"
              className="button"
              data-testid="shop-new"
              disabled={materials.length === 0}
              title={materials.length === 0 ? "A biblioteca não tem nenhum material" : undefined}
              onClick={() => shopDispatch({ type: "open", doc: emptyPiece(materials[0].id) })}
            >
              Peça em branco
            </button>
            <button
              type="button"
              className="button"
              data-testid="shop-new-script"
              disabled={materials.length === 0}
              onClick={() =>
                shopDispatch({
                  type: "open-script",
                  script: { script: "", material: materials[0].id, params: {} },
                  project: state.projects[0] ?? "",
                })
              }
            >
              Peça por script
            </button>
          </div>
          {pieces.length > 0 && (
            <>
              <h3 className="sub">Peças do robô</h3>
              <ul>
                {pieces.map((name) => (
                  <li key={name} className="tree-item">
                    <button
                      type="button"
                      className="tree-label"
                      data-testid={`shop-open-piece-${name}`}
                      onClick={() => shopDispatch({ type: "open", doc: state.doc!.robot.pieces![name] as unknown as PecaDoc })}
                    >
                      <span className="tree-name mono">{name}</span>
                      <span className="tree-detail">editar</span>
                    </button>
                  </li>
                ))}
              </ul>
            </>
          )}
        </Panel>
        {templates && <TemplateDialog onClose={() => setTemplates(false)} />}
      </div>
    );
  }

  return (
    <div className="column-scroll" data-testid="shop-left">
      <Panel
        title="Peça"
        testId="shop-piece"
        actions={
          <>
            <IconButton label="Desfazer na peça" disabled={shop.past.length === 0} testId="shop-undo" onClick={() => shopDispatch({ type: "undo" })}>
              <Undo2 {...ICON} />
            </IconButton>
            <IconButton label="Refazer na peça" disabled={shop.future.length === 0} testId="shop-redo" onClick={() => shopDispatch({ type: "redo" })}>
              <Redo2 {...ICON} />
            </IconButton>
            <IconButton label="Fechar a peça" testId="shop-close" onClick={() => shopDispatch({ type: "close" })}>
              <X {...ICON} />
            </IconButton>
          </>
        }
      >
        <FieldRow
          label="Nome"
          value={doc.name}
          testId="shop-name"
          onCommit={(text) => {
            const name = text.trim();
            if (!validPieceName(name)) {
              dispatch({ type: "notice", errors: [{ where: "nome da peça", message: "use letras minúsculas, números e _ (ex.: suporte_motor)" }] });
              return;
            }
            shopDispatch({ type: "edit", doc: { ...doc, name } });
          }}
        />
      </Panel>
      <ParamsPanel doc={doc} />
      <HistoryPanel doc={doc} />
    </div>
  );
}

// --- centro: a peca e o esboco -------------------------------------------------------

function boxText(build: { bounding_box: { min: number[]; max: number[] } }): string {
  const { min, max } = build.bounding_box;
  return [0, 1, 2].map((i) => num((max[i] - min[i]) * 1e3, 1)).join(" × ");
}

// Leva a coluna da direita ate o botao que poe a peca no robo: numa tela baixa ele
// fica abaixo da massa e dos pontos de fixacao, fora da vista.
function showUse() {
  const button = document.querySelector<HTMLElement>("[data-testid=shop-use-place]");
  button?.scrollIntoView({ block: "end" });
  button?.focus({ preventScroll: true });
}

export function ShopCenter() {
  const { state: app } = useStore();
  const { shop, shopDispatch } = useShop();
  const [template, setTemplate] = useState<string | null>(null);
  const [mode, setMode] = useState<"peca" | "esboco">("esboco");
  const [fitKey, setFitKey] = useState(0);
  const doc = shop.doc;
  const index = doc ? doc.features.findIndex((f) => f.id === shop.selected) : -1;
  const feature = doc && index >= 0 ? doc.features[index] : null;
  const sketch = feature?.op === "esboco" ? feature : null;
  const open = doc !== null || shop.script !== null;
  const answered = shop.builtRevision === shop.revision;
  const state = !open ? "vazio" : !answered ? "construindo" : shop.failure ? "erro" : "ok";
  const pieceName = shop.build?.name;

  // Peca nova na tela: enquadra de novo.
  useEffect(() => setFitKey((k) => k + 1), [pieceName]);

  const showSketch = sketch !== null && mode === "esboco";
  return (
    <div
      className="shop-center"
      role="tabpanel"
      aria-label="Oficina"
      data-testid="shop"
      data-state={state}
      data-shop-revision={shop.revision}
      data-shop-built={shop.builtRevision}
    >
      <div className="shop-bar">
        <span className={`shop-state ${state}`} data-testid="shop-status" data-state={state} aria-live="polite">
          {state === "vazio" && "Nenhuma peça aberta"}
          {state === "construindo" && "Construindo a peça"}
          {state === "ok" && shop.build && `${shop.build.name}: ${boxText(shop.build)} mm`}
          {state === "erro" && "A peça não pôde ser construída"}
        </span>
        <div className="shop-bar-actions">
          {sketch && (
            <div className="segmented" role="group" aria-label="O que mostrar">
              <button type="button" className={showSketch ? "button active" : "button"} aria-pressed={showSketch} data-testid="shop-show-sketch" onClick={() => setMode("esboco")}>
                Esboço {sketch.id}
              </button>
              <button type="button" className={!showSketch ? "button active" : "button"} aria-pressed={!showSketch} data-testid="shop-show-piece" onClick={() => setMode("peca")}>
                Peça
              </button>
            </div>
          )}
          {doc && app.doc && (
            <button type="button" className="button" data-testid="shop-go-use" onClick={showUse}>
              Usar no robô
            </button>
          )}
        </div>
      </div>
      {state === "erro" && shop.failure && (
        <div className="shop-error" role="alert" data-testid="shop-error" data-feature={shop.failure.feature ?? ""}>
          <strong>{shop.failure.feature ? `Operação ${shop.failure.feature}` : "Peça"}</strong>
          <span>{shop.failure.message}</span>
          {shop.build && <span className="muted">A vista mostra a última versão que deu certo.</span>}
        </div>
      )}
      <div className={`shop-stage${state === "erro" || state === "construindo" ? " stale" : ""}`}>
        {showSketch && doc ? (
          <ShopSketch
            feature={sketch}
            resolved={shop.sketches[sketch.id]}
            selected={shop.entity}
            onSelect={(i) => shopDispatch({ type: "entity", index: i })}
            onChange={(next, entity) => shopDispatch({ type: "edit", doc: withFeature(doc, index, next), entity })}
          />
        ) : shop.build ? (
          <ShopView build={shop.build} fitKey={fitKey} />
        ) : !open && shop.templates.length > 0 ? (
          <div className="shop-start" data-testid="shop-start">
            <h2>Comece por um modelo pronto</h2>
            <p className="muted">
              Escolha o mais parecido com a peça de que você precisa, ajuste as medidas em Parâmetros e clique em Colocar no robô.
            </p>
            <ul>
              {shop.templates.map((t) => (
                <li key={t.id}>
                  <button type="button" className="shop-start-item" data-testid={`shop-start-${t.id}`} onClick={() => setTemplate(t.id)}>
                    <span className="shop-start-title">{t.title}</span>
                    <span className="muted">{t.description}</span>
                  </button>
                </li>
              ))}
            </ul>
          </div>
        ) : (
          <p className="viewport-message">
            {!open
              ? "Abra um modelo pronto ou comece uma peça em branco, na coluna da esquerda."
              : state === "erro"
                ? "Ainda não há uma versão da peça para desenhar."
                : "Construindo a peça."}
          </p>
        )}
      </div>
      {template !== null && <TemplateDialog initial={template} onClose={() => setTemplate(null)} />}
    </div>
  );
}

// --- coluna direita: formulario da operacao, massa, exportar, usar no robo -----------

interface FormProps {
  doc: PecaDoc;
  index: number;
  feature: Feature;
  update: (patch: Record<string, unknown>) => void;
}

function Expr(props: { f: FormProps; field: string; label: string; placeholder?: string }) {
  const { feature, update } = props.f;
  return (
    <FieldRow
      label={props.label}
      value={String(feature[props.field] ?? "")}
      placeholder={props.placeholder ?? "ex.: 5 mm ou um parâmetro"}
      testId={`field-${props.field}`}
      onCommit={(text) => update({ [props.field]: text.trim() === "" ? undefined : text.trim() })}
    />
  );
}

function Point(props: { label: string; value: string[]; onCommit: (value: string[]) => void; testId?: string }) {
  return (
    <div className="row">
      <span className="row-label">{props.label}</span>
      <div className="row-control vec">
        {props.value.map((v, i) => (
          <TextField
            key={i}
            label={`${props.label} ${i + 1}`}
            value={v}
            testId={props.testId ? `${props.testId}-${i}` : undefined}
            onCommit={(text) => {
              const next = props.value.slice();
              next[i] = text.trim() || "0 mm";
              props.onCommit(next);
            }}
          />
        ))}
      </div>
    </div>
  );
}

function Check(props: { label: string; checked: boolean; onChange: (checked: boolean) => void; testId?: string }) {
  return (
    <label className="check">
      <input type="checkbox" checked={props.checked} data-testid={props.testId} onChange={(e) => props.onChange(e.target.checked)} />
      <span>{props.label}</span>
    </label>
  );
}

function Ref(props: { f: FormProps; field: string; label: string; options: string[] }) {
  return (
    <SelectRow
      label={props.label}
      value={String(props.f.feature[props.field] ?? "")}
      testId={`field-${props.field}`}
      options={props.options.map((v) => ({ value: v, label: v }))}
      onChange={(value) => props.f.update({ [props.field]: value })}
    />
  );
}

function Count(props: { label: string; value: number; onCommit: (n: number) => void; testId?: string }) {
  return (
    <FieldRow
      label={props.label}
      value={String(props.value)}
      testId={props.testId}
      onCommit={(text) => {
        const n = Number(text);
        if (Number.isInteger(n) && n >= 1) props.onCommit(n);
      }}
    />
  );
}

function MultiRef(props: { label: string; value: string[]; options: string[]; onChange: (value: string[]) => void; testId: string }) {
  return (
    <fieldset className="checks">
      <legend className="row-label">{props.label}</legend>
      {props.options.map((option) => (
        <Check
          key={option}
          label={option}
          checked={props.value.includes(option)}
          testId={`${props.testId}-${option}`}
          onChange={(on) => props.onChange(on ? [...props.value, option] : props.value.filter((v) => v !== option))}
        />
      ))}
    </fieldset>
  );
}

function EdgesRows({ f }: { f: FormProps }) {
  const edges = (f.feature.edges ?? "todas") as EdgeSelection;
  const rule = typeof edges === "object" ? edges : null;
  const solids = solidsBefore(f.doc, f.index);
  const setRule = (patch: Record<string, string | undefined>) => {
    const next = { ...(rule ?? {}), ...patch } as Record<string, string | undefined>;
    for (const key of Object.keys(next)) if (!next[key]) delete next[key];
    // Regra sem nenhum criterio nao vale: volta para todas.
    f.update({ edges: Object.keys(next).length > 0 ? next : "todas" });
  };
  return (
    <>
      <SelectRow
        label="Arestas"
        value={rule ? "regra" : "todas"}
        testId="field-edges"
        options={[
          { value: "todas", label: "Todas" },
          { value: "regra", label: "Por regra" },
        ]}
        onChange={(v) => f.update({ edges: v === "todas" ? "todas" : { paralelas_a: "Z" } })}
      />
      {rule && (
        <>
          <SelectRow
            label="Paralelas a"
            value={rule.paralelas_a ?? NONE}
            options={[{ value: NONE, label: "Qualquer direção" }, ...AXIS_OPTIONS]}
            onChange={(v) => setRule({ paralelas_a: v || undefined })}
          />
          <SelectRow
            label="Da face"
            value={rule.da_face ?? NONE}
            options={[{ value: NONE, label: "Qualquer face" }, ...DIRECTION_OPTIONS]}
            onChange={(v) => setRule({ da_face: v || undefined })}
          />
          <SelectRow
            label="Criadas por"
            value={rule.de ?? NONE}
            options={[{ value: NONE, label: "Qualquer operação" }, ...solids.map((s) => ({ value: s, label: s }))]}
            onChange={(v) => setRule({ de: v || undefined })}
          />
        </>
      )}
    </>
  );
}

const HOLE_KINDS = [
  { value: "passante", label: "Passante" },
  { value: "cego", label: "Cego" },
  { value: "escareado", label: "Escareado" },
  { value: "rosca", label: "Para rosca" },
];

function HoleRows({ f }: { f: FormProps }) {
  const { feature, update } = f;
  const on = feature.on as FaceRef;
  const kind = String(feature.kind);
  const pattern = feature.pattern as { circular?: { n: number; d: string; start?: string }; linear?: { n: number; step: Point2 } } | undefined;
  const patternKind = pattern?.circular ? "circular" : pattern?.linear ? "linear" : NONE;
  // Cada tipo de furo aceita campos diferentes: trocar o tipo tira os que nao valem.
  const setKind = (next: string) => {
    const d = (feature.d as string) ?? "3 mm";
    if (next === "passante") update({ kind: next, d, depth: undefined, head_d: undefined, thread: undefined });
    else if (next === "cego") update({ kind: next, d, depth: feature.depth ?? "5 mm", head_d: undefined, thread: undefined });
    else if (next === "escareado") update({ kind: next, d, head_d: feature.head_d ?? "6 mm", head_angle: feature.head_angle ?? "90 deg", thread: undefined });
    else update({ kind: next, thread: feature.thread ?? "M3", d: undefined, head_d: undefined });
  };
  return (
    <>
      <SelectRow
        label="Na face de"
        value={on.face_de}
        testId="field-face-de"
        options={solidsBefore(f.doc, f.index).map((s) => ({ value: s, label: s }))}
        onChange={(face_de) => update({ on: { ...on, face_de } })}
      />
      <SelectRow label="Voltada para" value={on.direcao} testId="field-direcao" options={DIRECTION_OPTIONS} onChange={(direcao) => update({ on: { ...on, direcao } })} />
      <Point label="Posição na face" value={(feature.at as string[]) ?? ZERO2} testId="field-at" onCommit={(at) => update({ at })} />
      <SelectRow label="Tipo" value={kind} testId="field-kind" options={HOLE_KINDS} onChange={setKind} />
      {kind !== "rosca" && <Expr f={f} field="d" label="Diâmetro" />}
      {kind === "rosca" && <FieldRow label="Rosca" value={String(feature.thread ?? "")} placeholder="ex.: M3" testId="field-thread" onCommit={(text) => update({ thread: text.trim() })} />}
      {kind !== "passante" && <Expr f={f} field="depth" label={kind === "cego" ? "Profundidade" : "Profundidade (opcional)"} />}
      {kind === "escareado" && (
        <>
          <Expr f={f} field="head_d" label="Diâmetro do cone" />
          <Expr f={f} field="head_angle" label="Ângulo do cone" placeholder="ex.: 90 deg" />
        </>
      )}
      <SelectRow
        label="Padrão"
        value={patternKind}
        testId="field-pattern"
        options={[
          { value: NONE, label: "Um furo só" },
          { value: "circular", label: "Círculo de furos" },
          { value: "linear", label: "Fila de furos" },
        ]}
        onChange={(v) =>
          update({
            pattern: v === "circular" ? { circular: { n: 4, d: "20 mm", start: "0 deg" } } : v === "linear" ? { linear: { n: 2, step: ["10 mm", "0 mm"] } } : undefined,
          })
        }
      />
      {pattern?.circular && (
        <>
          <Count label="Furos" value={pattern.circular.n} testId="field-pattern-n" onCommit={(n) => update({ pattern: { circular: { ...pattern.circular!, n } } })} />
          <FieldRow label="Diâmetro do círculo" value={pattern.circular.d} testId="field-pattern-d" onCommit={(d) => update({ pattern: { circular: { ...pattern.circular!, d: d.trim() } } })} />
          <FieldRow
            label="Ângulo do primeiro"
            value={pattern.circular.start ?? "0 deg"}
            onCommit={(start) => update({ pattern: { circular: { ...pattern.circular!, start: start.trim() || "0 deg" } } })}
          />
        </>
      )}
      {pattern?.linear && (
        <>
          <Count label="Furos" value={pattern.linear.n} testId="field-pattern-n" onCommit={(n) => update({ pattern: { linear: { ...pattern.linear!, n } } })} />
          <Point label="Passo" value={pattern.linear.step} onCommit={(step) => update({ pattern: { linear: { ...pattern.linear!, step } } })} />
        </>
      )}
    </>
  );
}

const ENTITY_DEFAULT: Record<EntityKind, Entity> = {
  retangulo: { retangulo: { w: "20 mm", h: "10 mm", center: ["0 mm", "0 mm"], mode: "somar" } },
  circulo: { circulo: { d: "10 mm", center: ["0 mm", "0 mm"], mode: "somar" } },
  linha: { linha: { start: ["0 mm", "0 mm"], end: ["10 mm", "0 mm"] } },
  arco: { arco: { start: ["10 mm", "0 mm"], through: ["7 mm", "7 mm"], end: ["0 mm", "10 mm"] } },
};
const MODES = [
  { value: "somar", label: "Soma ao esboço" },
  { value: "subtrair", label: "Recorta do esboço" },
];

function SketchRows({ f }: { f: FormProps }) {
  const { feature, update } = f;
  const plane = feature.plane as string | FaceRef;
  const entities = (feature.entities as Entity[]) ?? [];
  const solids = solidsBefore(f.doc, f.index);
  // A entidade destacada e a mesma do desenho, que fica na coluna do meio.
  const { shop, shopDispatch } = useShop();
  const picked = shop.entity;
  const pick = (i: number | null) => shopDispatch({ type: "entity", index: i });
  const setEntity = (i: number, entity: Entity) => update({ entities: entities.map((e, k) => (k === i ? entity : e)) });
  const move = (i: number, delta: number) => {
    const next = entities.slice();
    [next[i], next[i + delta]] = [next[i + delta], next[i]];
    update({ entities: next });
  };

  return (
    <>
      <SelectRow
        label="Plano"
        value={typeof plane === "string" ? plane : "face"}
        testId="field-plane"
        options={[
          { value: "XY", label: "XY" },
          { value: "XZ", label: "XZ" },
          { value: "YZ", label: "YZ" },
          ...(solids.length > 0 || typeof plane !== "string" ? [{ value: "face", label: "Face de um sólido" }] : []),
        ]}
        onChange={(v) => update({ plane: v === "face" ? { face_de: solids[solids.length - 1], direcao: "+Z" } : v })}
      />
      {typeof plane !== "string" && (
        <>
          <SelectRow
            label="Face de"
            value={plane.face_de}
            options={solids.map((s) => ({ value: s, label: s }))}
            onChange={(face_de) => update({ plane: { ...plane, face_de } })}
          />
          <SelectRow label="Voltada para" value={plane.direcao} options={DIRECTION_OPTIONS} onChange={(direcao) => update({ plane: { ...plane, direcao } })} />
        </>
      )}
      <Expr f={f} field="offset" label="Afastamento" placeholder="ex.: 0 mm" />
      <h3 className="sub">Entidades e cotas</h3>
      <ol className="entities">
        {entities.map((entity, i) => {
          const kind = entityKind(entity);
          const head = (
            <header className="entity-head">
              <button type="button" className="link" data-testid={`entity-pick-${i}`} onClick={() => pick(picked === i ? null : i)}>
                {i + 1}. {ENTITY_LABEL[kind]}
              </button>
              <span className="entity-actions">
                <IconButton label={`Subir a entidade ${i + 1}`} disabled={i === 0} onClick={() => move(i, -1)}>
                  <ArrowUp {...ICON} />
                </IconButton>
                <IconButton label={`Descer a entidade ${i + 1}`} disabled={i === entities.length - 1} onClick={() => move(i, 1)}>
                  <ArrowDown {...ICON} />
                </IconButton>
                <IconButton
                  label={`Apagar a entidade ${i + 1}`}
                  disabled={entities.length === 1}
                  testId={`entity-remove-${i}`}
                  onClick={() => update({ entities: entities.filter((_, k) => k !== i) })}
                >
                  <Trash2 {...ICON} />
                </IconButton>
              </span>
            </header>
          );
          const t = `entity-${i}`;
          return (
            <li key={i} className={picked === i ? "entity selected" : "entity"} data-testid={t}>
              {head}
              {entity.retangulo && (
                <>
                  <FieldRow label="Largura" value={entity.retangulo.w} testId={`${t}-w`} onCommit={(w) => setEntity(i, { retangulo: { ...entity.retangulo!, w: w.trim() } })} />
                  <FieldRow label="Altura" value={entity.retangulo.h} testId={`${t}-h`} onCommit={(h) => setEntity(i, { retangulo: { ...entity.retangulo!, h: h.trim() } })} />
                  <Point label="Centro" value={entity.retangulo.center ?? ZERO2} testId={`${t}-center`} onCommit={(c) => setEntity(i, { retangulo: { ...entity.retangulo!, center: c as Point2 } })} />
                  <SelectRow
                    label="Efeito"
                    value={entity.retangulo.mode ?? "somar"}
                    options={MODES}
                    onChange={(mode) => setEntity(i, { retangulo: { ...entity.retangulo!, mode: mode as "somar" | "subtrair" } })}
                  />
                </>
              )}
              {entity.circulo && (
                <>
                  <FieldRow label="Diâmetro" value={entity.circulo.d} testId={`${t}-d`} onCommit={(d) => setEntity(i, { circulo: { ...entity.circulo!, d: d.trim() } })} />
                  <Point label="Centro" value={entity.circulo.center ?? ZERO2} testId={`${t}-center`} onCommit={(c) => setEntity(i, { circulo: { ...entity.circulo!, center: c as Point2 } })} />
                  <SelectRow
                    label="Efeito"
                    value={entity.circulo.mode ?? "somar"}
                    options={MODES}
                    onChange={(mode) => setEntity(i, { circulo: { ...entity.circulo!, mode: mode as "somar" | "subtrair" } })}
                  />
                </>
              )}
              {entity.linha && (
                <>
                  <Point label="Começo" value={entity.linha.start} testId={`${t}-start`} onCommit={(p) => setEntity(i, { linha: { ...entity.linha!, start: p as Point2 } })} />
                  <Point label="Fim" value={entity.linha.end} testId={`${t}-end`} onCommit={(p) => setEntity(i, { linha: { ...entity.linha!, end: p as Point2 } })} />
                </>
              )}
              {entity.arco && (
                <>
                  <Point label="Começo" value={entity.arco.start} testId={`${t}-start`} onCommit={(p) => setEntity(i, { arco: { ...entity.arco!, start: p as Point2 } })} />
                  <Point label="Passa por" value={entity.arco.through} testId={`${t}-through`} onCommit={(p) => setEntity(i, { arco: { ...entity.arco!, through: p as Point2 } })} />
                  <Point label="Fim" value={entity.arco.end} testId={`${t}-end`} onCommit={(p) => setEntity(i, { arco: { ...entity.arco!, end: p as Point2 } })} />
                </>
              )}
            </li>
          );
        })}
      </ol>
      <div className="button-row" role="group" aria-label="Adicionar entidade">
        {(Object.keys(ENTITY_DEFAULT) as EntityKind[]).map((kind) => (
          <button key={kind} type="button" className="button" data-testid={`entity-add-${kind}`} onClick={() => update({ entities: [...entities, ENTITY_DEFAULT[kind]] })}>
            <Plus {...ICON} aria-hidden />
            {ENTITY_LABEL[kind]}
          </button>
        ))}
      </div>
      <p className="muted small">Linhas e arcos formam, na ordem, um contorno fechado: o fim de um é o começo do seguinte.</p>
    </>
  );
}

function FeatureRows({ f }: { f: FormProps }) {
  const { feature, update, doc, index } = f;
  const sketches = sketchesBefore(doc, index);
  const solids = solidsBefore(doc, index);
  switch (feature.op) {
    case "esboco":
      return <SketchRows f={f} />;
    case "extrudar":
      return (
        <>
          <Ref f={f} field="sketch" label="Esboço" options={sketches} />
          <Expr f={f} field="distance" label="Distância" />
          <Check label="Para o lado oposto da normal" checked={Boolean(feature.reverse)} testId="field-reverse" onChange={(reverse) => update({ reverse })} />
          <Check label="Metade para cada lado" checked={Boolean(feature.symmetric)} testId="field-symmetric" onChange={(symmetric) => update({ symmetric })} />
        </>
      );
    case "revolucionar":
      return (
        <>
          <Ref f={f} field="sketch" label="Esboço" options={sketches} />
          <SelectRow
            label="Eixo do esboço"
            value={String(feature.axis)}
            testId="field-axis"
            options={[
              { value: "X", label: "Horizontal do esboço" },
              { value: "Y", label: "Vertical do esboço" },
            ]}
            onChange={(axis) => update({ axis })}
          />
          <Expr f={f} field="angle" label="Ângulo" placeholder="ex.: 360 deg" />
        </>
      );
    case "furo":
      return <HoleRows f={f} />;
    case "filete":
      return (
        <>
          <Ref f={f} field="target" label="Sólido" options={solids} />
          <EdgesRows f={f} />
          <Expr f={f} field="r" label="Raio" />
        </>
      );
    case "chanfro":
      return (
        <>
          <Ref f={f} field="target" label="Sólido" options={solids} />
          <EdgesRows f={f} />
          <Expr f={f} field="c" label="Cateto" />
        </>
      );
    case "casca":
      return (
        <>
          <Ref f={f} field="target" label="Sólido" options={solids} />
          <Expr f={f} field="thickness" label="Parede" />
          <MultiRef label="Faces abertas" value={(feature.open as string[]) ?? []} options={DIRECTIONS} testId="field-open" onChange={(open) => update({ open })} />
        </>
      );
    case "padrao_linear":
      return (
        <>
          <Ref f={f} field="of" label="Sólido" options={solids} />
          <Count label="Cópias" value={Number(feature.n)} testId="field-n" onCommit={(n) => update({ n })} />
          <Point label="Passo (x, y, z)" value={feature.step as string[]} testId="field-step" onCommit={(step) => update({ step })} />
        </>
      );
    case "padrao_circular":
      return (
        <>
          <Ref f={f} field="of" label="Sólido" options={solids} />
          <Count label="Cópias" value={Number(feature.n)} testId="field-n" onCommit={(n) => update({ n })} />
          <SelectRow label="Eixo" value={String(feature.axis)} testId="field-axis" options={AXIS_OPTIONS} onChange={(axis) => update({ axis })} />
          <Point label="Centro (x, y, z)" value={(feature.center as string[]) ?? ["0 mm", "0 mm", "0 mm"]} testId="field-center" onCommit={(center) => update({ center })} />
          <Expr f={f} field="angle" label="Ângulo total" placeholder="ex.: 360 deg" />
        </>
      );
    case "uniao":
      return <MultiRef label="Sólidos" value={feature.of as string[]} options={solids} testId="field-of" onChange={(of) => update({ of })} />;
    case "subtracao":
      return (
        <>
          <Ref f={f} field="target" label="Alvo" options={solids} />
          <MultiRef
            label="Ferramentas"
            value={feature.tools as string[]}
            options={solids.filter((s) => s !== feature.target)}
            testId="field-tools"
            onChange={(tools) => update({ tools })}
          />
        </>
      );
  }
}

function FeaturePanel({ doc, index }: { doc: PecaDoc; index: number }) {
  const { dispatch } = useStore();
  const { shop, shopDispatch } = useShop();
  const feature = doc.features[index];
  const update = (patch: Record<string, unknown>) => {
    const next: Feature = { ...feature, ...patch };
    for (const key of Object.keys(next)) if (next[key] === undefined) delete next[key];
    shopDispatch({ type: "edit", doc: withFeature(doc, index, next) });
  };
  const failed = shop.failure?.feature === feature.id && shop.builtRevision === shop.revision;
  return (
    <Panel title={`${opLabel(feature.op)} ${feature.id}`} testId="shop-feature">
      <FieldRow
        label="Id"
        value={feature.id}
        testId="field-id"
        onCommit={(text) => {
          const to = text.trim();
          if (!validId(to) || doc.features.some((x) => x.id === to)) {
            dispatch({
              type: "notice",
              errors: [{ where: "id da operação", message: `"${text}" não serve: comece com letra minúscula, use só letras, números e _, sem repetir` }],
            });
            return;
          }
          shopDispatch({ type: "edit", doc: renameFeature(doc, feature.id, to), select: to });
        }}
      />
      <FeatureRows f={{ doc, index, feature, update }} />
      {failed && (
        <p className="inline-note bad" role="alert" data-testid="feature-error">
          {shop.failure!.message}
        </p>
      )}
    </Panel>
  );
}

function sci(x: number): string {
  if (x === 0 || !Number.isFinite(x)) return "0";
  const exponent = Math.floor(Math.log10(Math.abs(x)));
  const mantissa = x / 10 ** exponent;
  return `${mantissa.toFixed(2).replace(".", ",")}e${exponent}`;
}

function MassPanel() {
  const { shop, shopDispatch } = useShop();
  const materials = useMaterials();
  const build = shop.build;
  const doc = shop.doc;
  const fresh = shop.builtRevision === shop.revision && shop.failure === null;
  const material = doc ? doc.material : (shop.script?.material ?? "");
  // Produto de inercia que e so ruido numerico (peca simetrica) aparece como zero.
  const floor = build ? 1e-9 * Math.max(build.inertia[0][0], build.inertia[1][1], build.inertia[2][2]) : 0;
  return (
    <Panel title="Material e massa" testId="shop-mass">
      {doc && (
        <SelectRow label="Material" value={material} testId="shop-material" options={materialOptions(materials)} onChange={(id) => shopDispatch({ type: "edit", doc: { ...doc, material: id } })} />
      )}
      {!build ? (
        <p className="muted small">A massa aparece quando a peça for construída.</p>
      ) : (
        <>
          <dl className={fresh ? "facts shop-facts" : "facts shop-facts stale"} data-testid="shop-facts">
            <dt>Massa</dt>
            <dd className="mono" data-testid="shop-mass-value" data-kg={build.mass}>
              {num(build.mass * 1e3, build.mass < 0.01 ? 2 : 1)} g
            </dd>
            <dt>Volume</dt>
            <dd className="mono" data-testid="shop-volume" data-m3={build.volume}>
              {num(build.volume * 1e6, 2)} cm³
            </dd>
            <dt className="wide">Centro de massa</dt>
            <dd className="mono wide">{build.center_of_mass.map((v) => num(v * 1e3, 2)).join(" ; ")} mm</dd>
            <dt className="wide">Ixx, Iyy, Izz</dt>
            <dd className="mono wide" data-testid="shop-inertia">
              {[0, 1, 2].map((i) => sci(build.inertia[i][i])).join(" · ")}
            </dd>
            <dt className="wide">Ixy, Ixz, Iyz</dt>
            <dd className="mono wide">{[build.inertia[0][1], build.inertia[0][2], build.inertia[1][2]].map((v) => sci(Math.abs(v) < floor ? 0 : v)).join(" · ")}</dd>
            <dt>Densidade</dt>
            <dd className="mono">{num(build.material.density, 0)} kg/m³</dd>
          </dl>
          <p className="inline-note" data-testid="shop-density-source">
            Massa e inércia do sólido exato (não da malha); inércia em kg·m², no centro de massa. Densidade de {build.material.id},{" "}
            {CONFIDENCE[build.material.confidence] ?? build.material.confidence}
            {build.material.review_status === "nao_revisado" ? ", material ainda não revisado" : ""}
            {build.material.source ? `. Fonte: ${build.material.source}` : ""}.
          </p>
          {build.warnings.map((w) => (
            <p key={w} className="inline-note warn">
              {w}
            </p>
          ))}
        </>
      )}
    </Panel>
  );
}

function MountsPanel() {
  const { shop } = useShop();
  const mounts = shop.build?.mounts ?? [];
  return (
    <Panel title="Pontos de fixação" testId="shop-mounts">
      {mounts.length === 0 ? (
        <p className="muted small">Esta peça não declara pontos de fixação. No robô ela entra como corpo, mas nada encaixa nela pelo arraste.</p>
      ) : (
        <>
          <ul className="mount-list">
            {mounts.map((m) => (
              <li key={m.info.name} data-testid={`shop-mount-row-${m.info.name}`}>
                <span className="mono">{m.info.name}</span>
                <span className="muted">
                  {mountTypeLabel(m.info.type)}
                  {m.info.type === "circulo_de_furos" && m.info.count !== null && m.info.circle_diameter !== null
                    ? `, ${m.info.count} × ${m.info.thread ?? ""} em ⌀ ${num(m.info.circle_diameter * 1e3, 1)} mm`
                    : ""}
                </span>
                <span className="mono muted">{m.info.at.pos.map((v) => num(v * 1e3, 1)).join(" ; ")} mm</span>
              </li>
            ))}
          </ul>
          <p className="muted small">Declarados no documento da peça, no referencial dela. Mudar um parâmetro não os move: confira depois de editar.</p>
        </>
      )}
    </Panel>
  );
}

function ExportPanel() {
  const { shop } = useShop();
  const [busy, setBusy] = useState("");
  const [errors, setErrors] = useState<ApiError[]>([]);
  const [note, setNote] = useState("");
  const source = shop.doc ? { document: shop.doc } : shop.script ? { ...shop.script, project: shop.project || undefined } : null;
  const run = async (format: "step" | "stl" | "3mf") => {
    if (!source) return;
    setBusy(format);
    setErrors([]);
    setNote("");
    try {
      const file = await api.cadExport({ ...source, format });
      download(file.name, file.blob, file.blob.type);
      if (format === "stl" && !(file.watertight && file.withinTolerance)) {
        setNote("O STL saiu com malha aberta ou fora da tolerância de volume: confira antes de imprimir.");
      } else if (format !== "step") {
        setNote(`${file.name}: orientado para impressão, com a maior face plana na mesa.`);
      } else setNote(`${file.name}: nos eixos da peça, em milímetros.`);
    } catch (exc) {
      setErrors(errorsOf(exc));
    } finally {
      setBusy("");
    }
  };
  return (
    <Panel title="Exportar" testId="shop-export">
      <div className="button-row">
        {(["step", "stl", "3mf"] as const).map((format) => (
          <button key={format} type="button" className="button" data-testid={`shop-export-${format}`} disabled={!source || busy !== ""} onClick={() => run(format)}>
            {busy === format ? "Gerando" : format.toUpperCase()}
          </button>
        ))}
      </div>
      {note && (
        <p className="inline-note" data-testid="shop-export-note">
          {note}
        </p>
      )}
      <ErrorList errors={errors} testId="shop-export-errors" />
    </Panel>
  );
}

function UsePanel({ doc }: { doc: PecaDoc }) {
  const { state, dispatch } = useStore();
  const { shop } = useShop();
  const robot = state.doc?.robot;
  const [bodyName, setBodyName] = useState("");
  const [parent, setParent] = useState("");
  const [xyz, setXyz] = useState(["0 mm", "0 mm", "0 mm"]);
  const [rpy, setRpy] = useState(["0 deg", "0 deg", "0 deg"]);
  if (!robot) return null;
  const bodies = robot.bodies.map((b) => b.name);
  const name = bodyName.trim() || uniqueName(bodies, doc.name);
  const parentName = parent || bodies[0] || "";
  const inRobot = robot.pieces?.[doc.name] !== undefined;
  const same = inRobot && JSON.stringify(robot.pieces![doc.name]) === JSON.stringify(doc);
  const users = robot.bodies.filter((b) => b.geometry.shape === "solido" && b.geometry.piece === doc.name).map((b) => b.name);
  const ready = shop.builtRevision === shop.revision && shop.failure === null;
  const piece: Op = { op: "set", entity: "robot", name: "", path: ["pieces", doc.name], value: doc };

  const place = () => {
    if (bodies.includes(name) || name.includes(".")) {
      dispatch({ type: "notice", errors: [{ where: "nome do corpo", message: `"${name}" não serve: já existe ou tem ponto` }] });
      return;
    }
    const ops: Op[] = [piece, { op: "add", entity: "body", value: { name, geometry: { shape: "solido", piece: doc.name }, pose: { xyz, rpy } } }];
    // Corpo novo entra soldado a outro: a estrutura continua sendo uma arvore.
    if (parentName) {
      ops.push({
        op: "add",
        entity: "joint",
        value: { name: uniqueName((robot.joints ?? []).map((j) => j.name), `solda_${name}`), type: "fixed", parent: parentName, child: name },
      });
    }
    dispatch({ type: "edit", label: `usar a peça ${doc.name}`, ops, select: { kind: "body", name } });
    dispatch({ type: "tab", tab: "3d" });
    setBodyName("");
  };

  return (
    <Panel title="Usar no robô" testId="shop-use">
      <p className="inline-note">
        A peça vai embutida no documento do robô e vira um corpo sólido: massa e inércia do sólido exato, e os pontos de fixação dela passam a
        aceitar encaixe pelo arraste.
      </p>
      <FieldRow label="Nome do corpo" value={bodyName} placeholder={name} mono={false} testId="shop-use-name" onCommit={setBodyName} />
      {bodies.length > 0 && (
        <SelectRow label="Soldado a" value={parentName} testId="shop-use-parent" options={bodies.map((b) => ({ value: b, label: b }))} onChange={setParent} />
      )}
      <Point label="Posição" value={xyz} testId="shop-use-xyz" onCommit={setXyz} />
      <Point label="Rotação (rpy)" value={rpy} testId="shop-use-rpy" onCommit={setRpy} />
      <div className="button-row">
        <button type="button" className="button primary" data-testid="shop-use-place" disabled={!ready} title={ready ? undefined : "Espere a peça ser construída sem erro"} onClick={place}>
          Colocar no robô
        </button>
        {inRobot && (
          <button
            type="button"
            className="button"
            data-testid="shop-use-update"
            disabled={!ready || same}
            onClick={() => dispatch({ type: "edit", label: `atualizar a peça ${doc.name}`, ops: [piece] })}
          >
            Atualizar a peça no robô
          </button>
        )}
      </div>
      {inRobot && (
        <p className="muted small" data-testid="shop-use-state">
          {users.length > 0 ? `Em uso por ${users.join(", ")}. ` : "Já está no documento do robô, sem corpo que a use. "}
          {same ? "O robô tem esta versão." : "O robô tem uma versão diferente desta."}
        </p>
      )}
    </Panel>
  );
}

export function ShopRight() {
  const { shop } = useShop();
  const doc = shop.doc;
  const index = doc ? doc.features.findIndex((f) => f.id === shop.selected) : -1;
  if (!doc && !shop.script) {
    return (
      <div className="column-scroll" data-testid="shop-right">
        <Panel title="Oficina">
          <p className="muted">
            Aqui ficam o formulário da operação selecionada, a massa e a inércia da peça, a exportação e a passagem da peça para o robô.
          </p>
        </Panel>
      </div>
    );
  }
  return (
    <div className="column-scroll" data-testid="shop-right">
      {doc && index >= 0 && <FeaturePanel doc={doc} index={index} />}
      {doc && index < 0 && (
        <Panel title="Operação">
          <p className="muted small">Escolha uma operação no histórico para editar os campos dela, ou adicione uma nova.</p>
        </Panel>
      )}
      <MassPanel />
      <MountsPanel />
      {doc ? (
        <UsePanel doc={doc} />
      ) : (
        <Panel title="Usar no robô" testId="shop-use">
          <p className="muted small">Peça por script não entra no robô: o documento do robô só guarda peças de árvore de operações.</p>
        </Panel>
      )}
      <ExportPanel />
      {shop.notes.length > 0 && (
        <Panel title="Avisos do modelo" testId="shop-notes">
          <ul className="notes">
            {shop.notes.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
        </Panel>
      )}
    </div>
  );
}
