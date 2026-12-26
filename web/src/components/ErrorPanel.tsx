// Painel de erros acima da vista: o que esta errado, onde se conserta e como voltar.

import { Undo2, X } from "lucide-react";
import { placeOf } from "../errors";
import { useStore } from "../state/store";
import type { ApiError } from "../types";
import { reveal } from "./reveal";
import { ICON, IconButton } from "./ui";

function Item({ error }: { error: ApiError }) {
  const { state, dispatch } = useStore();
  const place = placeOf(error, state.doc);
  const go =
    place?.selection || place?.field
      ? () => {
          if (place.selection) {
            dispatch({ type: "select", selection: place.selection });
            reveal("inspector");
          } else reveal(place.field!);
        }
      : null;
  return (
    <li>
      <div className="error-place">
        {go ? (
          <button type="button" className="link" data-testid="error-go" onClick={go}>
            {place!.label}
          </button>
        ) : (
          place && <span>{place.label}</span>
        )}
        <code>{error.where}</code>
      </div>
      <span>{error.message}</span>
    </li>
  );
}

export function ErrorPanel() {
  const { state, dispatch } = useStore();
  const { errors, notice } = state;
  if (errors.length === 0 && notice.length === 0) return null;
  const lastEdit = state.past[state.past.length - 1]?.label;
  const wiring =
    state.wiringRevision === state.revision && (state.wiring?.findings ?? []).some((f) => f.severity === "erro");
  return (
    <div className="error-panel" data-testid="error-panel">
      {errors.length > 0 && (
        <section role="alert">
          <header className="error-head">
            <h2>O projeto tem erros</h2>
            <span className="small muted">A simulação e os vereditos voltam quando eles forem corrigidos.</span>
            <div className="error-actions">
              {wiring && state.tab !== "eletrica" && (
                <button
                  type="button"
                  className="button"
                  data-testid="error-open-wiring"
                  onClick={() => dispatch({ type: "tab", tab: "eletrica" })}
                >
                  Abrir a vista elétrica
                </button>
              )}
              {lastEdit && (
                <button type="button" className="button" data-testid="error-undo" title={`Desfazer: ${lastEdit}`} onClick={() => dispatch({ type: "undo" })}>
                  <Undo2 {...ICON} aria-hidden /> Desfazer
                </button>
              )}
            </div>
          </header>
          <ul className="error-list">
            {errors.map((e, i) => (
              <Item key={i} error={e} />
            ))}
          </ul>
        </section>
      )}
      {notice.length > 0 && (
        <section role="alert">
          <header className="error-head">
            <h2>Não foi possível</h2>
            <div className="error-actions">
              <IconButton label="Fechar o aviso" testId="notice-close" onClick={() => dispatch({ type: "notice", errors: [] })}>
                <X {...ICON} />
              </IconButton>
            </div>
          </header>
          <ul className="error-list">
            {notice.map((e, i) => (
              <Item key={i} error={e} />
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
