// Coluna direita, abaixo do inspetor: cenario e simulacao, missao e vereditos.

import { Play, Square } from "lucide-react";
import { useState } from "react";
import { api, download, errorsOf } from "../api";
import { sim, useSim } from "../sim";
import type { Op, Path } from "../state/ops";
import { useStore } from "../state/store";
import type { Json } from "../types";
import { num } from "../units";
import { ErrorList, FieldRow, ICON, Panel, SelectRow, VecRow } from "./ui";

const get = (target: unknown, path: Path): unknown =>
  path.reduce<unknown>((node, key) => (node && typeof node === "object" ? (node as Json)[key as string] : undefined), target);
const text = (value: unknown) => (value === undefined || value === null ? "" : String(value));
// Numero puro digitado pelo usuario (aceita virgula). Texto invalido segue como
// esta para o servidor recusar com a mensagem dele.
const numeric = (input: string): unknown => {
  const n = Number(input.trim().replace(",", "."));
  return input.trim() !== "" && Number.isFinite(n) ? n : input;
};

const FLAGS: Record<string, string> = {
  driver_undervoltage: "Driver desligou por subtensão",
  driver_current_limited: "Driver limitou a corrente",
  battery_over_max_discharge: "Bateria acima da descarga máxima",
};
const STATUS_TEXT: Record<string, string> = {
  idle: "Nenhuma simulação ainda",
  connecting: "Abrindo a simulação",
  running: "Simulando",
  ended: "Simulação concluída",
  stopped: "Simulação interrompida",
  error: "A simulação falhou",
};

export function ScenarioPanel() {
  const { state, dispatch } = useStore();
  const s = useSim();
  const [duration, setDuration] = useState("5");
  const [throttle, setThrottle] = useState("1");
  const doc = state.doc;
  if (!doc) return null;
  const world = (doc.scenario.world ?? {}) as Json;
  const set = (path: Path, value: unknown, label: string) =>
    dispatch({ type: "edit", label, ops: [{ op: "set", entity: "scenario", name: "", path, value } as Op] });
  const busy = s.status === "connecting" || s.status === "running";

  const run = () => {
    const d = numeric(duration);
    const th = numeric(throttle);
    if (typeof d !== "number" || typeof th !== "number") {
      dispatch({ type: "notice", errors: [{ where: "simulação", message: "duração e comando têm que ser números" }] });
      return;
    }
    dispatch({ type: "view", view: "sim" });
    dispatch({ type: "dock", dock: "charts" });
    sim.start(doc, d, th, state.revision);
  };

  const setType = (type: string) => {
    if (type === world.type) return;
    const next: Json =
      type === "ramp"
        ? { type, angle: "0 deg", length: "20 m", width: "4 m", friction: world.friction }
        : { type, friction: world.friction };
    set(["world"], next, "tipo de piso");
  };

  const summary = s.end?.summary;
  const flags = (s.end?.flags ?? {}) as Record<string, boolean>;
  return (
    <Panel title="Cenário e simulação" testId="sim-panel">
      <SelectRow
        label="Piso"
        value={text(world.type)}
        options={[
          { value: "ramp", label: "Rampa" },
          { value: "plane", label: "Plano" },
        ]}
        onChange={setType}
      />
      {world.type === "ramp" && (
        <FieldRow
          label="Ângulo da rampa"
          value={text(world.angle)}
          testId="scenario-angle"
          onCommit={(t) => set(["world", "angle"], t, "ângulo da rampa")}
        />
      )}
      <FieldRow
        label="Atrito"
        value={text(get(world, ["friction", "value"])).replace(".", ",")}
        testId="scenario-friction"
        onCommit={(t) => set(["world", "friction", "value"], numeric(t), "atrito do piso")}
      />
      <div className="row">
        <span className="row-label">Duração (s)</span>
        <div className="row-control">
          <input
            className="input mono"
            inputMode="decimal"
            aria-label="Duração em segundos"
            value={duration}
            data-testid="sim-duration"
            onChange={(e) => setDuration(e.target.value)}
          />
        </div>
      </div>
      <div className="row">
        <span className="row-label">Comando (-1 a 1)</span>
        <div className="row-control">
          <input
            className="input mono"
            inputMode="decimal"
            aria-label="Comando dos motores, de -1 a 1"
            value={throttle}
            data-testid="sim-throttle"
            onChange={(e) => setThrottle(e.target.value)}
          />
        </div>
      </div>
      <div className="button-row">
        <button type="button" className="button primary" disabled={busy} data-testid="sim-run" onClick={run}>
          <Play {...ICON} aria-hidden /> Simular
        </button>
        <button type="button" className="button" disabled={!busy} data-testid="sim-stop" onClick={() => sim.stop()}>
          <Square {...ICON} aria-hidden /> Parar
        </button>
      </div>
      <p className="sim-status" data-testid="sim-status" data-status={s.status} data-frames={s.frames.length}>
        {STATUS_TEXT[s.status]}
        {s.frames.length > 0 && <span className="muted"> · {s.frames.length} quadros</span>}
      </p>
      {s.frames.length > 0 && s.revision !== state.revision && (
        <p className="stale-note small" data-testid="sim-stale">
          O projeto mudou depois desta simulação: os gráficos e a reprodução são da versão anterior.
        </p>
      )}
      <ErrorList errors={s.errors} testId="sim-errors" />
      {summary && (
        <div data-testid="sim-summary">
          <dl className="facts">
            <dt>Distância na direção da subida</dt>
            <dd>{num(summary.distance)} m</dd>
            <dt>Velocidade final</dt>
            <dd>{num(summary.final_speed)} m/s</dd>
            <dt>Tensão mínima do barramento</dt>
            <dd>{num(summary.min_bus_voltage)} V</dd>
            <dt>Pico de corrente da bateria</dt>
            <dd>{num(summary.peak_battery_current)} A</dd>
            <dt>Terminou em pé</dt>
            <dd>{summary.upright ? "sim" : "não, tombou"}</dd>
            {Object.entries(flags).map(([key, on]) => (
              <FlagRow key={key} label={FLAGS[key] ?? key} on={Boolean(on)} />
            ))}
          </dl>
          {s.end!.notes.length > 0 && (
            <>
              <h3 className="sub">Notas da simulação</h3>
              <ul className="notes" data-testid="sim-notes">
                {s.end!.notes.map((note, i) => (
                  <li key={i}>{note}</li>
                ))}
              </ul>
            </>
          )}
        </div>
      )}
    </Panel>
  );
}

function FlagRow({ label, on }: { label: string; on: boolean }) {
  return (
    <>
      <dt>{label}</dt>
      <dd className={on ? "flag-on" : ""}>{on ? "sim" : "não"}</dd>
    </>
  );
}

export function MissionPanel() {
  const { state, dispatch } = useStore();
  const [samples, setSamples] = useState("500");
  const [snapshotName, setSnapshotName] = useState("");
  const [reportBusy, setReportBusy] = useState(false);
  const doc = state.doc;
  if (!doc) return null;
  const mission = doc.mission;
  const set = (path: Path, value: unknown, label: string) =>
    dispatch({ type: "edit", label, ops: [{ op: "set", entity: "mission", name: "", path, value } as Op] });
  const opt = (key: string, label: string, placeholder: string) => (
    <FieldRow
      label={label}
      value={text(mission[key])}
      placeholder={placeholder}
      testId={`mission-${key}`}
      onCommit={(t) => set([key], t.trim() === "" ? undefined : t, label.toLowerCase())}
    />
  );
  const payload = mission.payload as Json | undefined;
  const budget = mission.budget as Json | undefined;
  const count = () => {
    const n = numeric(samples);
    return typeof n === "number" ? Math.round(n) : 500;
  };

  const verdicts = async () => {
    dispatch({ type: "verdict-start" });
    const revision = state.revision;
    try {
      dispatch({ type: "verdict-done", revision, result: await api.verdict(doc, count()) });
    } catch (exc) {
      dispatch({ type: "verdict-failed", errors: errorsOf(exc) });
    }
  };
  const report = async () => {
    setReportBusy(true);
    try {
      const { name, html } = await api.report(doc, count());
      download(name, html, "text/html");
    } catch (exc) {
      dispatch({ type: "verdict-failed", errors: errorsOf(exc) });
    } finally {
      setReportBusy(false);
    }
  };

  return (
    <Panel title="Missão e vereditos" testId="mission-panel">
      <FieldRow label="Nome" mono={false} value={text(mission.name)} onCommit={(t) => set(["name"], t, "nome da missão")} />
      <FieldRow
        label="Inclinação de trabalho"
        value={text(mission.slope)}
        placeholder="ex.: 15 deg"
        testId="mission-slope"
        onCommit={(t) => set(["slope"], t.trim() === "" ? undefined : t, "inclinação de trabalho")}
      />
      <FieldRow
        label="Carga útil"
        value={text(payload?.mass)}
        placeholder="ex.: 500 g (opcional)"
        testId="mission-payload-mass"
        onCommit={(t) =>
          t.trim() === ""
            ? set(["payload"], undefined, "remover carga útil")
            : set(["payload"], { position: ["0 mm", "0 mm", "0 mm"], ...payload, mass: t }, "carga útil")
        }
      />
      {payload && (
        <VecRow
          label="Posição da carga"
          values={(payload.position as string[] | undefined) ?? []}
          onCommit={(v) => set(["payload", "position"], v, "posição da carga")}
        />
      )}
      {opt("min_max_incline", "Subir pelo menos", "ex.: 20 deg")}
      {opt("min_speed", "Velocidade mínima", "ex.: 0.5 m/s")}
      {opt("min_autonomy_time", "Autonomia (tempo)", "ex.: 20 min")}
      {opt("min_autonomy_distance", "Autonomia (distância)", "ex.: 500 m")}
      {opt("max_mass", "Massa máxima", "ex.: 2.5 kg")}
      <div className="row">
        <span className="row-label">Orçamento</span>
        <div className="row-control pair">
          <input
            className="input mono"
            aria-label="Moeda do orçamento"
            placeholder="USD"
            defaultValue={text(budget?.currency)}
            key={`c-${text(budget?.currency)}`}
            onBlur={(e) => {
              const currency = e.target.value.trim().toUpperCase();
              if (currency === text(budget?.currency)) return;
              if (currency === "" && budget?.value === undefined) set(["budget"], undefined, "remover orçamento");
              else set(["budget"], { ...budget, currency }, "moeda do orçamento");
            }}
          />
          <input
            className="input mono"
            aria-label="Valor do orçamento"
            placeholder="valor"
            defaultValue={text(budget?.value)}
            key={`v-${text(budget?.value)}`}
            data-testid="mission-budget"
            onBlur={(e) => {
              if (e.target.value === text(budget?.value)) return;
              if (e.target.value.trim() === "") set(["budget"], undefined, "remover orçamento");
              else set(["budget"], { currency: "USD", ...budget, value: numeric(e.target.value) }, "orçamento");
            }}
          />
        </div>
      </div>
      <div className="row">
        <span className="row-label">Amostras do Monte Carlo</span>
        <div className="row-control">
          <input
            className="input mono"
            inputMode="numeric"
            aria-label="Amostras do Monte Carlo"
            value={samples}
            data-testid="verdict-samples"
            onChange={(e) => setSamples(e.target.value)}
          />
        </div>
      </div>
      <div className="button-row">
        <button type="button" className="button primary" disabled={state.verdictBusy}
          data-testid="verdict-run"
          data-fresh={state.verdicts !== null && state.verdictRevision === state.revision && !state.verdictBusy}
          onClick={verdicts}
        >
          {state.verdictBusy ? "Calculando" : "Vereditos"}
        </button>
        <button type="button" className="button" disabled={reportBusy} data-testid="report-export" onClick={report}>
          {reportBusy ? "Gerando" : "Exportar relatório"}
        </button>
      </div>
      <ErrorList errors={state.verdictErrors} testId="verdict-errors" />
      <h3 className="sub">Comparar projetos</h3>
      <div className="row-control pair wide-first">
        <input
          className="input"
          aria-label="Nome da versão a guardar"
          placeholder={`${doc.robot.name || "versão"} ${state.snapshots.length + 1}`}
          value={snapshotName}
          data-testid="snapshot-name"
          onChange={(e) => setSnapshotName(e.target.value)}
        />
        <button
          type="button"
          className="button"
          data-testid="snapshot-save"
          onClick={() => {
            dispatch({
              type: "snapshot",
              name: snapshotName.trim() || `${doc.robot.name || "versão"} ${state.snapshots.length + 1}`,
            });
            setSnapshotName("");
          }}
        >
          Guardar versão
        </button>
      </div>
      <p className="muted small">
        Guarda o projeto atual com a lista de materiais e os vereditos que estiverem em dia.{" "}
        {state.snapshots.length > 0 && `${state.snapshots.length} na comparação.`}
      </p>
    </Panel>
  );
}
