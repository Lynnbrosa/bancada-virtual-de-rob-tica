// O percurso do projeto, do robo montado ao veredito: em que pe esta cada etapa e um
// clique para chegar nela. Tudo sai do estado que os outros paineis ja usam.

import { Check, LoaderCircle, Minus, TriangleAlert, X } from "lucide-react";
import { lastTime, useSim } from "../sim";
import { useStore } from "../state/store";
import { num } from "../units";
import { decisive, judged, STATUS_CSS } from "../verdictText";
import { reveal } from "./reveal";
import { duration, useElapsed } from "./Waiting";
import { ICON } from "./ui";

type Tone = "ok" | "warn" | "bad" | "none" | "busy";
const MARK = { ok: Check, warn: TriangleAlert, bad: X, none: Minus, busy: LoaderCircle };
const many = (n: number, one: string, more: string) => `${n} ${n === 1 ? one : more}`;

export function Steps() {
  const { state, dispatch } = useStore();
  const s = useSim();
  const checking = useElapsed(state.checking ? state.checkingSince : null);
  const judging = useElapsed(state.verdictBusy ? state.verdictSince : null);

  const wired = state.wiringRevision === state.revision ? state.wiring : null;
  const wiringErrors = wired?.findings.filter((f) => f.severity === "erro").length ?? 0;
  const wiringWarnings = wired?.findings.filter((f) => f.severity === "aviso").length ?? 0;

  const build = (): [Tone, string] => {
    // O servidor recusa montar robo com erro de ligacao: a pendencia e da outra etapa.
    if (state.errors.length > 0) {
      return wiringErrors > 0 ? ["none", "Em espera"] : ["bad", many(state.errors.length, "erro", "erros")];
    }
    if (state.checkedRevision === state.revision) return ["ok", "Pronta"];
    return ["busy", checking >= 1 ? `Conferindo, ${duration(checking)}` : "Conferindo"];
  };
  const wiring = (): [Tone, string] => {
    if (state.wiringErrors.length > 0 && state.wiringRevision === state.revision) {
      // Documento que o servidor nao le (cota sem unidade, por exemplo): a pendencia
      // esta na montagem.
      return state.errors.length > 0 ? ["none", "Em espera"] : ["bad", "Não conferidas"];
    }
    if (!wired) return ["busy", "Conferindo"];
    if (wiringErrors > 0) return ["bad", many(wiringErrors, "erro", "erros")];
    if (wiringWarnings > 0) return ["warn", many(wiringWarnings, "aviso", "avisos")];
    return ["ok", "Sem erro"];
  };
  const simulation = (): [Tone, string] => {
    if (s.status === "connecting") return ["busy", "Preparando"];
    if (s.status === "running") return ["busy", `Simulando, ${num(lastTime(), 1)} s`];
    if (s.status === "error") return ["bad", "Falhou"];
    if (s.frames.length === 0) return ["none", "Não rodou"];
    if (s.revision !== state.revision) return ["warn", "Versão anterior"];
    return s.status === "stopped" ? ["none", "Interrompida"] : ["ok", `${num(lastTime(), 1)} s simulados`];
  };
  const verdict = (): [Tone, string] => {
    if (state.verdictBusy) return ["busy", `Calculando, ${duration(judging)}`];
    if (state.verdictErrors.length > 0) return ["bad", "Falhou"];
    if (!state.verdicts) return ["none", "Não calculado"];
    if (state.verdictRevision !== state.revision) return ["warn", "Desatualizado"];
    const all = state.verdicts.verdicts;
    const worst = decisive(all);
    if (!worst || !judged(worst)) return ["none", "Sem veredito"];
    const failing = all.filter((v) => v.status === "nao_passa").length;
    if (failing > 0) return ["bad", `Não passa em ${failing}`];
    // De quantos: os testes sem veredito contam no total, para o "passa" nao dizer
    // mais do que o calculo diz.
    return [STATUS_CSS[worst.status] as Tone, `Passa em ${all.filter(judged).length}/${all.length}`];
  };

  const steps = [
    { id: "montagem", label: "Montagem", state: build(), go: () => dispatch({ type: "tab", tab: "3d" }) },
    { id: "ligacoes", label: "Ligações", state: wiring(), go: () => dispatch({ type: "tab", tab: "eletrica" }) },
    {
      id: "simulacao",
      label: "Simulação",
      state: simulation(),
      go: () => {
        dispatch({ type: "tab", tab: "3d" });
        dispatch({ type: "dock", dock: "charts" });
        reveal("sim-run");
      },
    },
    {
      id: "veredito",
      label: "Veredito",
      state: verdict(),
      go: () => {
        dispatch({ type: "tab", tab: "3d" });
        dispatch({ type: "dock", dock: "verdicts" });
        reveal("verdict-run");
      },
    },
  ];

  return (
    <nav className="steps" aria-label="Etapas do projeto" data-testid="steps">
      {steps.map(({ id, label, state: [tone, text], go }) => {
        const Mark = MARK[tone];
        return (
          <button key={id} type="button" className="step" data-testid={`step-${id}`} data-tone={tone} onClick={go}>
            <Mark {...ICON} aria-hidden className={`step-mark ${tone}${tone === "busy" ? " spinner" : ""}`} />
            <span className="step-text">
              <span className="step-label">{label}</span>
              <span className="step-state">{text}</span>
            </span>
          </button>
        );
      })}
    </nav>
  );
}
