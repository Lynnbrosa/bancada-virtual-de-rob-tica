// Primeira tela, sem robo aberto: o que o programa responde, os exemplos desenhados de
// verdade e os outros dois jeitos de comecar. O que cada cartao mostra (missao, motores,
// massa, imagem) vem do arquivo do exemplo e da montagem feita pelo servidor.

import { Plus } from "lucide-react";
import { useEffect, useState } from "react";
import { api, errorsOf } from "../api";
import { useDesktop } from "../desktop";
import { RobotPainter } from "../robotThumb";
import { defaultScenario, useStore } from "../state/store";
import { useTheme } from "../theme";
import type { CheckResult, Robot } from "../types";
import { num } from "../units";
import { ImportButton, useProjectActions } from "./TopBar";
import { ICON } from "./ui";

interface Example {
  mission?: string;
  robot?: Robot;
  check?: CheckResult;
  error?: string;
}

const STEPS: { title: string; text: string }[] = [
  { title: "Monte", text: "Abra um exemplo ou crie o seu. Arraste peças do catálogo para cima do robô." },
  { title: "Ligue", text: "Na vista elétrica, clique num pino e depois no outro para criar o fio." },
  { title: "Simule", text: "Escolha o piso e veja o robô andar, com tensão e corrente no mesmo relógio." },
  { title: "Leia o veredito", text: "Diga o que a missão pede. Cada teste mostra se passa, com que margem e qual peça limita." },
];

export function Start() {
  const { state, dispatch } = useStore();
  const actions = useProjectActions();
  const theme = useTheme();
  const { desktop } = useDesktop();
  const [examples, setExamples] = useState<Record<string, Example>>({});
  const [images, setImages] = useState<Record<string, string>>({});
  const [opening, setOpening] = useState<string | null>(null);

  // Um exemplo por vez: o servidor monta cada robo, e a tela ja responde antes disso.
  useEffect(() => {
    const abort = new AbortController();
    const put = (name: string, value: Example) => setExamples((all) => ({ ...all, [name]: { ...all[name], ...value } }));
    const run = async () => {
      for (const name of state.projects) {
        try {
          const project = await api.project(name, abort.signal);
          const mission = typeof project.mission?.name === "string" ? project.mission.name : undefined;
          put(name, { mission, robot: project.robot });
          const doc = { robot: project.robot, scenario: project.scenario ?? defaultScenario(), mission: {}, project: name };
          put(name, { check: await api.draft(doc, abort.signal) });
        } catch (exc) {
          if (abort.signal.aborted) return;
          put(name, { error: errorsOf(exc)[0]?.message });
        }
      }
    };
    void run();
    return () => abort.abort();
  }, [state.projects]);

  // As imagens saem depois, uma por quadro de tela, e de novo quando o tema muda.
  useEffect(() => {
    const ready = state.projects.filter((name) => examples[name]?.check && !images[`${name}|${theme.dark}`]);
    if (ready.length === 0) return;
    const handle = requestAnimationFrame(() => {
      const painter = new RobotPainter();
      const drawn: Record<string, string> = {};
      for (const name of ready) {
        const { check, robot } = examples[name];
        const url = painter.paint(check!.scene, robot!, state.parts, theme);
        drawn[`${name}|${theme.dark}`] = url ?? "sem imagem";
      }
      painter.dispose();
      setImages((all) => ({ ...all, ...drawn }));
    });
    return () => cancelAnimationFrame(handle);
  }, [examples, images, theme, state.parts, state.projects]);

  const open = async (name: string) => {
    setOpening(name);
    await actions.openProject(name);
    setOpening(null);
  };

  return (
    <div className="start" data-testid="start">
      <div className="start-page">
        <header>
          <h1>Teste o robô antes de comprar as peças</h1>
          <p>
            A bancada simula motor, driver, bateria e piso com os dados de cada peça e responde, teste por teste, se o robô
            faz o que você precisa.
          </p>
        </header>

        {desktop?.draft && (
          <section className="draft" data-testid="draft">
            <p>
              <strong>{desktop.draft.robot || "Robô sem nome"}</strong> tem mudanças que não foram salvas
              {desktop.draft.saved_at && ` (${new Date(desktop.draft.saved_at).toLocaleString("pt-BR", { dateStyle: "short", timeStyle: "short" })})`}
            </p>
            <div className="button-row">
              <button type="button" className="button primary" data-testid="draft-recover" onClick={desktop.recover}>
                Recuperar
              </button>
              <button type="button" className="button" data-testid="draft-discard" onClick={desktop.discard}>
                Descartar
              </button>
            </div>
          </section>
        )}

        {desktop && desktop.recents.length > 0 && (
          <section>
            <h2>Projetos recentes</h2>
            <ul className="recents" data-testid="recents">
              {desktop.recents.map((recent) => (
                <li key={recent.path}>
                  <button type="button" onClick={() => desktop.openRecent(recent.path)}>
                    <span>{recent.name}</span>
                    <span className="small muted" title={recent.path}>
                      {recent.path}
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          </section>
        )}

        {state.projects.length > 0 && (
          <section>
            <h2>Comece por um exemplo</h2>
            <ul className="examples">
              {state.projects.map((name) => {
                const example = examples[name];
                const image = images[`${name}|${theme.dark}`];
                return (
                  <li key={name}>
                    <button
                      type="button"
                      className="example"
                      disabled={opening !== null}
                      data-testid={`start-open-${name}`}
                      data-drawn={image !== undefined && image.startsWith("data:")}
                      onClick={() => open(name)}
                    >
                      <span className="example-image">
                        {image?.startsWith("data:") && <img src={image} alt="" draggable={false} />}
                      </span>
                      <span className="example-name">{name}</span>
                      <span className="example-mission">{example?.mission ?? ""}</span>
                      <span className="example-facts small muted">
                        {opening === name
                          ? "Abrindo"
                          : example?.error
                            ? "Abre com erro: veja o motivo na tela do projeto"
                            : example?.check
                              ? `${example.check.motors.length} motores, ${num(example.check.bom.total_mass)} kg`
                              : ""}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          </section>
        )}

        <section>
          <h2>Ou traga o seu</h2>
          <div className="button-row">
            <button
              type="button"
              className="button"
              data-testid="start-new-wheeled"
              onClick={() => dispatch({ type: "new-robot", open: true })}
            >
              <Plus {...ICON} aria-hidden /> Novo robô de rodas
            </button>
            <ImportButton testId="start-import" label="Importar YAML ou JSON" />
          </div>
        </section>

        <section>
          <h2>Do robô ao veredito</h2>
          <ol className="start-steps">
            {STEPS.map((step) => (
              <li key={step.title}>
                <strong>{step.title}</strong>
                <p>{step.text}</p>
              </li>
            ))}
          </ol>
        </section>
      </div>
    </div>
  );
}
