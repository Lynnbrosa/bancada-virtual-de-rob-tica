// Espera com nome: o que o servidor esta fazendo e ha quanto tempo. O tempo e o do
// relogio; nao ha percentual nem previsao, porque o servidor nao informa quanto falta.

import { LoaderCircle } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import { api } from "../api";
import type { CompilingPiece } from "../types";
import { ICON } from "./ui";

const POLL = 2000; // ms entre perguntas sobre as pecas em construcao

export function useElapsed(since: number | null): number {
  const [now, setNow] = useState(() => performance.now());
  useEffect(() => {
    if (since === null) return;
    setNow(performance.now());
    const timer = setInterval(() => setNow(performance.now()), 1000);
    return () => clearInterval(timer);
  }, [since]);
  return since === null ? 0 : Math.max(0, Math.floor((now - since) / 1000));
}

export const duration = (seconds: number) =>
  seconds < 60 ? `${seconds} s` : `${Math.floor(seconds / 60)} min ${String(seconds % 60).padStart(2, "0")} s`;

export function Waiting(props: { title: string; since: number | null; testId: string; children?: ReactNode }) {
  const seconds = useElapsed(props.since);
  return (
    <div className="waiting" data-testid={props.testId}>
      <LoaderCircle {...ICON} className="spinner" aria-hidden />
      <div>
        <p className="waiting-title" role="status">
          {props.title}
        </p>
        {props.children}
      </div>
      <span className="mono waiting-time" data-testid={`${props.testId}-time`}>
        {duration(seconds)}
      </span>
    </div>
  );
}

const STAGE: Record<CompilingPiece["stage"], string> = {
  solido: "construindo o sólido",
  espera: "na fila para dividir em partes convexas",
  colisao: "dividindo em partes convexas para o contato",
};

// Validacao demorada: aparece depois de um segundo, com as pecas da oficina que o
// servidor diz estar construindo.
export function CheckWaiting({ since }: { since: number }) {
  const seconds = useElapsed(since);
  const [pieces, setPieces] = useState<CompilingPiece[]>([]);
  useEffect(() => {
    const abort = new AbortController();
    let timer = 0;
    const ask = async () => {
      try {
        setPieces(await api.compiling(abort.signal));
      } catch {
        if (abort.signal.aborted) return;
        setPieces([]); // sem resposta: fica so o tempo decorrido
      }
      timer = window.setTimeout(ask, POLL);
    };
    timer = window.setTimeout(ask, 1000);
    return () => {
      abort.abort();
      clearTimeout(timer);
    };
  }, []);
  if (seconds < 1) return null;
  return (
    <Waiting title="Montando o modelo de física do robô" since={since} testId="check-progress">
      {pieces.map((p) => (
        <p key={p.piece} className="small" data-testid="check-progress-piece">
          Peça <span className="mono">{p.piece}</span>: {STAGE[p.stage] ?? p.stage}
        </p>
      ))}
      {pieces.length > 0 && (
        <p className="small muted">
          Peça com rebaixo ou em L pode levar minutos na primeira vez. O resultado fica guardado e a próxima abertura é
          mais rápida.
        </p>
      )}
      <p className="small muted">Mover peças na vista 3D volta quando terminar. Os campos continuam editáveis.</p>
    </Waiting>
  );
}
