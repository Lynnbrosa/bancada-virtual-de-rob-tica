// Barra de cima: abrir, criar, importar e baixar; desfazer e refazer; massa e custo.

import { Download, FolderOpen, Plus, Redo2, Save, SaveAll, Undo2, Upload } from "lucide-react";
import { useRef, useState } from "react";
import { api, download, errorsOf } from "../api";
import { categoryLabel } from "../categories";
import { useDesktop } from "../desktop";
import { sim } from "../sim";
import { defaultMission, defaultScenario, useStore } from "../state/store";
import type { ApiError, Doc, Json, Robot } from "../types";
import { num } from "../units";
import { Dialog, ErrorList, ICON, IconButton } from "./ui";

const DIMENSIONS: { key: string; label: string; initial: string }[] = [
  { key: "chassis_length", label: "Comprimento do chassi", initial: "250 mm" },
  { key: "chassis_width", label: "Largura do chassi", initial: "160 mm" },
  { key: "chassis_height", label: "Altura do chassi", initial: "40 mm" },
  { key: "chassis_mass", label: "Massa do chassi", initial: "600 g" },
  { key: "wheel_radius", label: "Raio da roda", initial: "45 mm" },
  { key: "wheel_width", label: "Largura da roda", initial: "10 mm" },
  { key: "wheel_mass", label: "Massa da roda", initial: "30 g" },
  { key: "wheelbase", label: "Entre-eixos", initial: "180 mm" },
  { key: "track", label: "Bitola", initial: "220 mm" },
];
const PART_FIELDS: { key: string; label: string; category: string }[] = [
  { key: "motor", label: "Motor", category: "dc_gearmotor" },
  { key: "driver", label: "Driver", category: "motor_driver" },
  { key: "battery", label: "Bateria", category: "battery" },
];

function WheeledDialog(props: { onClose: () => void; onCreate: (robot: Robot) => void }) {
  const { state } = useStore();
  const [spec, setSpec] = useState<Record<string, string>>(() => {
    const initial: Record<string, string> = { name: "robo_novo", wheels: "4" };
    for (const d of DIMENSIONS) initial[d.key] = d.initial;
    for (const f of PART_FIELDS) initial[f.key] = state.parts.find((p) => p.category === f.category)?.id ?? "";
    return initial;
  });
  const [errors, setErrors] = useState<ApiError[]>([]);
  const [busy, setBusy] = useState(false);
  const field = (key: string) => ({
    value: spec[key],
    onChange: (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) => setSpec({ ...spec, [key]: e.target.value }),
  });

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    setBusy(true);
    try {
      props.onCreate(await api.wheeled({ ...spec, wheels: Number(spec.wheels) }));
    } catch (exc) {
      setErrors(errorsOf(exc));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog title="Novo robô de rodas" onClose={props.onClose} testId="wheeled-dialog">
      <form onSubmit={submit} className="form">
        <p className="muted small">
          Um motor por roda, um driver para cada dois motores e uma bateria. As cotas são texto com unidade, por
          exemplo 250 mm ou 0.6 kg.
        </p>
        <div className="form-grid">
          <label>
            <span>Nome</span>
            <input className="input" data-testid="spec-name" required {...field("name")} />
          </label>
          <label>
            <span>Rodas</span>
            <select className="input" data-testid="spec-wheels" {...field("wheels")}>
              <option value="4">4</option>
              <option value="6">6</option>
            </select>
          </label>
          {DIMENSIONS.map((d) => (
            <label key={d.key}>
              <span>{d.label}</span>
              <input className="input mono" data-testid={`spec-${d.key}`} spellCheck={false} {...field(d.key)} />
            </label>
          ))}
        </div>
        <div className="form-grid single">
          {PART_FIELDS.map((f) => {
            const options = state.parts.filter((p) => p.category === f.category);
            return (
              <label key={f.key}>
                <span>
                  {f.label} <span className="muted">({categoryLabel(f.category).toLowerCase()})</span>
                </span>
                <select className="input" data-testid={`spec-${f.key}`} {...field(f.key)}>
                  {options.length === 0 && <option value="">nenhuma peça desta categoria na biblioteca</option>}
                  {options.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.model}
                      {p.review_status !== "aprovado" ? " (não revisada)" : ""}
                    </option>
                  ))}
                </select>
              </label>
            );
          })}
        </div>
        <ErrorList errors={errors} testId="wheeled-errors" />
        <div className="button-row end">
          <button type="button" className="button" onClick={props.onClose}>
            Cancelar
          </button>
          <button type="submit" className="button primary" disabled={busy} data-testid="spec-create">
            Criar robô
          </button>
        </div>
      </form>
    </Dialog>
  );
}

export function useProjectActions() {
  const { state, dispatch } = useStore();
  const { markOpened } = useDesktop();
  const fail = (exc: unknown) => dispatch({ type: "notice", errors: errorsOf(exc) });

  const load = (doc: Doc, label: string) => {
    sim.reset();
    dispatch({ type: "edit", label, ops: [{ op: "load", doc }], select: null });
  };
  // Todo robo entra na versao 2: cada fio com id e, onde a peca tem pinos, com as
  // pontas em pinos. So aqui, na entrada: o servidor renumera os ids ao expandir,
  // e depois de carregado o id de um fio nao muda mais.
  const normalised = async (robot: Robot): Promise<Robot> => {
    const wires = robot.wires ?? [];
    let next = wires;
    if (wires.length > 0 && (robot.schema_version !== 2 || wires.some((w) => !w.id))) {
      try {
        next = await api.expandWires(robot);
      } catch {
        // Documento que o servidor nao le (peca fora da biblioteca, por exemplo):
        // so os ids, e o erro aparece na validacao.
        const taken = new Set(wires.map((w) => w.id).filter(Boolean));
        let n = 0;
        next = wires.map((w) => {
          if (w.id) return w;
          do n += 1;
          while (taken.has(`w${n}`));
          return { ...w, id: `w${n}` };
        });
      }
    }
    return { ...robot, schema_version: 2, wires: next };
  };
  const withRobot = async (robot: Robot, label: string) =>
    load(
      {
        robot: await normalised(robot),
        scenario: state.doc?.scenario ?? defaultScenario(),
        mission: state.doc?.mission ?? defaultMission(),
      },
      label,
    );

  return {
    withRobot,
    openProject: async (name: string) => {
      try {
        const project = await api.project(name);
        const doc: Doc = {
          robot: await normalised(project.robot),
          scenario: project.scenario ?? defaultScenario(),
          mission: project.mission ?? defaultMission(),
          project: name,
        };
        markOpened(doc);
        load(doc, `abrir ${name}`);
      } catch (exc) {
        fail(exc);
      }
    },
    importFile: async (file: File) => {
      try {
        const document = await api.importText(await file.text());
        // O arquivo pode ser um robo, um cenario ou uma missao.
        if (Array.isArray(document.bodies)) await withRobot(document as unknown as Robot, `importar ${file.name}`);
        else if (!state.doc) throw new Error("abra ou importe um robô antes de importar cenário ou missão");
        else if (document.world) load({ ...state.doc, scenario: document as Json }, `importar cenário ${file.name}`);
        else load({ ...state.doc, mission: document as Json }, `importar missão ${file.name}`);
      } catch (exc) {
        fail(exc);
      }
    },
    exportYaml: async () => {
      if (!state.doc) return;
      try {
        const text = await api.exportYaml(state.doc.robot);
        download(`${state.doc.robot.name.replace(/[^\w-]+/g, "-") || "robo"}.yaml`, text, "application/yaml");
      } catch (exc) {
        fail(exc);
      }
    },
  };
}

// Botao com o seletor de arquivo por tras: barra de cima e primeira tela.
export function ImportButton(props: { testId: string; inputTestId?: string; label: string }) {
  const actions = useProjectActions();
  const fileInput = useRef<HTMLInputElement>(null);
  return (
    <>
      <button type="button" className="button" data-testid={props.testId} onClick={() => fileInput.current?.click()}>
        <Upload {...ICON} aria-hidden /> {props.label}
      </button>
      <input
        ref={fileInput}
        type="file"
        accept=".yaml,.yml,.json"
        hidden
        data-testid={props.inputTestId}
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) actions.importFile(file);
          e.target.value = "";
        }}
      />
    </>
  );
}

export function TopBar() {
  const { state, dispatch } = useStore();
  const actions = useProjectActions();
  const { desktop } = useDesktop();
  const bom = state.check?.bom;
  const stale = state.checkedRevision !== state.revision;
  const cost = bom ? Object.entries(bom.cost) : [];
  const lastUndo = state.past[state.past.length - 1]?.label;
  const nextRedo = state.future[0]?.label;

  return (
    <header className="topbar">
      <div className="brand">bancada</div>
      <div className="topbar-group">
        {desktop && (
          <button type="button" className="button" data-testid="desktop-open" title="Abrir pasta de projeto (Ctrl+O)" onClick={desktop.open}>
            <FolderOpen {...ICON} aria-hidden /> Abrir
          </button>
        )}
        <label className="select-button">
          <FolderOpen {...ICON} aria-hidden />
          <select
            aria-label="Abrir projeto de exemplo"
            value=""
            data-testid="open-project"
            onChange={(e) => e.target.value && actions.openProject(e.target.value)}
          >
            <option value="">Abrir exemplo</option>
            {state.projects.map((name) => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
          </select>
        </label>
        <button type="button" className="button" data-testid="new-wheeled" onClick={() => dispatch({ type: "new-robot", open: true })}>
          <Plus {...ICON} aria-hidden /> Novo robô de rodas
        </button>
        <ImportButton testId="import-file" inputTestId="import-input" label="Importar" />
        {desktop ? (
          <>
            <button
              type="button"
              className="button"
              disabled={!state.doc || !desktop.dirty}
              data-testid="desktop-save"
              title="Salvar (Ctrl+S)"
              onClick={desktop.save}
            >
              <Save {...ICON} aria-hidden /> {state.doc && !desktop.dirty ? "Salvo" : "Salvar"}
            </button>
            <IconButton label="Salvar como (Ctrl+Shift+S)" disabled={!state.doc} testId="desktop-save-as" onClick={desktop.saveAs}>
              <SaveAll {...ICON} />
            </IconButton>
          </>
        ) : (
          <button type="button" className="button" disabled={!state.doc} data-testid="export-yaml" onClick={actions.exportYaml}>
            <Download {...ICON} aria-hidden /> Baixar YAML
          </button>
        )}
      </div>
      <div className="topbar-group">
        <IconButton
          label={lastUndo ? `Desfazer: ${lastUndo} (Ctrl+Z)` : "Desfazer (Ctrl+Z)"}
          disabled={state.past.length === 0}
          testId="undo"
          onClick={() => dispatch({ type: "undo" })}
        >
          <Undo2 {...ICON} />
        </IconButton>
        <IconButton
          label={nextRedo ? `Refazer: ${nextRedo} (Ctrl+Y)` : "Refazer (Ctrl+Y)"}
          disabled={state.future.length === 0}
          testId="redo"
          onClick={() => dispatch({ type: "redo" })}
        >
          <Redo2 {...ICON} />
        </IconButton>
      </div>
      <div className="topbar-name" data-testid="robot-name" title={state.doc?.robot.name}>
        {state.doc?.robot.name ?? ""}
      </div>
      {bom && (
        <dl className={stale ? "stats stale" : "stats"} data-testid="stats" data-stale={stale}>
          <div>
            <dt>Massa</dt>
            <dd data-testid="total-mass" data-value={bom.total_mass.toFixed(5)}>
              {num(bom.total_mass)} kg
            </dd>
          </div>
          <div>
            <dt>Custo</dt>
            <dd data-testid="total-cost" data-value={(cost[0]?.[1] ?? 0).toFixed(2)}>
              {cost.length ? cost.map(([currency, value]) => `${currency} ${num(value, 2)}`).join(" + ") : "-"}
            </dd>
          </div>
          <div>
            <dt>Sem preço</dt>
            <dd data-testid="unpriced" data-value={bom.unpriced.length} title={bom.unpriced.join(", ")}>
              {bom.unpriced.length === 0
                ? "nenhuma"
                : bom.unpriced.length === 1
                  ? "1 peça fora do custo"
                  : `${bom.unpriced.length} peças fora do custo`}
            </dd>
          </div>
        </dl>
      )}
      {state.newRobot && (
        <WheeledDialog
          onClose={() => dispatch({ type: "new-robot", open: false })}
          onCreate={async (robot) => {
            await actions.withRobot(robot, "novo robô de rodas");
            dispatch({ type: "new-robot", open: false });
          }}
        />
      )}
    </header>
  );
}
