// Pecas pequenas de formulario usadas por todos os paineis.

import { Check, ChevronDown, Minus, TriangleAlert, X } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import type { ApiError, Verdict } from "../types";

export const ICON = { size: 16, strokeWidth: 1.5 } as const;

// Campo de texto que so confirma ao sair ou no Enter: uma confirmacao = uma
// operacao = um passo de desfazer. O texto vai como foi digitado ("120 mm").
export function TextField(props: {
  value: string;
  onCommit: (text: string) => void;
  testId?: string;
  label?: string;
  placeholder?: string;
  mono?: boolean;
}) {
  const [draft, setDraft] = useState(props.value);
  useEffect(() => setDraft(props.value), [props.value]);
  const commit = () => {
    if (draft !== props.value) props.onCommit(draft);
  };
  return (
    <input
      className={props.mono === false ? "input" : "input mono"}
      type="text"
      spellCheck={false}
      autoComplete="off"
      value={draft}
      aria-label={props.label}
      placeholder={props.placeholder}
      data-testid={props.testId}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === "Enter") commit();
        if (e.key === "Escape") setDraft(props.value);
      }}
    />
  );
}

// Linha de formulario com um campo de texto.
export function FieldRow(props: {
  label: string;
  value: string;
  onCommit: (text: string) => void;
  testId?: string;
  placeholder?: string;
  mono?: boolean;
}) {
  return (
    <div className="row">
      <span className="row-label">{props.label}</span>
      <div className="row-control">
        <TextField {...props} />
      </div>
    </div>
  );
}

export function SelectRow(props: {
  label: string;
  value: string;
  options: { value: string; label: string }[];
  onChange: (value: string) => void;
  testId?: string;
}) {
  const known = props.options.some((o) => o.value === props.value);
  return (
    <div className="row">
      <span className="row-label">{props.label}</span>
      <div className="row-control">
        <select
          className="input"
          aria-label={props.label}
          value={props.value}
          data-testid={props.testId}
          onChange={(e) => props.onChange(e.target.value)}
        >
          {!known && <option value={props.value}>{props.value || "(vazio)"}</option>}
          {props.options.map((o) => (
            <option key={o.value} value={o.value}>
              {o.label}
            </option>
          ))}
        </select>
      </div>
    </div>
  );
}

// Tres cotas lado a lado (x, y, z).
export function VecRow(props: {
  label: string;
  values: string[];
  onCommit: (values: string[]) => void;
  testId?: string;
}) {
  return (
    <div className="row">
      <span className="row-label">{props.label}</span>
      <div className="row-control vec">
        {[0, 1, 2].map((i) => (
          <TextField
            key={i}
            label={`${props.label} ${"xyz"[i]}`}
            value={props.values[i] ?? ""}
            testId={props.testId ? `${props.testId}-${i}` : undefined}
            onCommit={(text) => {
              const next = [0, 1, 2].map((k) => props.values[k] ?? "");
              next[i] = text;
              props.onCommit(next);
            }}
          />
        ))}
      </div>
    </div>
  );
}

export function Panel(props: {
  title: string;
  children: ReactNode;
  actions?: ReactNode;
  testId?: string;
  className?: string;
  // O titulo abre e fecha a secao; comeca aberta. Para as secoes longas das colunas.
  collapsible?: boolean;
}) {
  if (props.collapsible) {
    return (
      <section className={`panel collapsible ${props.className ?? ""}`} data-testid={props.testId}>
        <details open>
          <summary className="panel-head">
            <h2>{props.title}</h2>
            <ChevronDown {...ICON} aria-hidden className="panel-chevron" />
          </summary>
          <div className="panel-body">{props.children}</div>
        </details>
      </section>
    );
  }
  return (
    <section className={`panel ${props.className ?? ""}`} data-testid={props.testId}>
      <header className="panel-head">
        <h2>{props.title}</h2>
        {props.actions && <div className="panel-actions">{props.actions}</div>}
      </header>
      <div className="panel-body">{props.children}</div>
    </section>
  );
}

export function IconButton(props: {
  label: string;
  onClick: () => void;
  children: ReactNode;
  disabled?: boolean;
  testId?: string;
}) {
  return (
    <button
      type="button"
      className="icon-button"
      title={props.label}
      aria-label={props.label}
      disabled={props.disabled}
      data-testid={props.testId}
      onClick={(e) => {
        e.stopPropagation();
        props.onClick();
      }}
    >
      {props.children}
    </button>
  );
}

export function ErrorList(props: { errors: ApiError[]; testId?: string }) {
  if (props.errors.length === 0) return null;
  return (
    <ul className="error-list" role="alert" data-testid={props.testId}>
      {props.errors.map((e, i) => (
        <li key={i}>
          <code>{e.where}</code>
          <span>{e.message}</span>
        </li>
      ))}
    </ul>
  );
}

const STATUS: Record<Verdict["status"], { css: string; label: string }> = {
  passa: { css: "ok", label: "Passa" },
  passa_com_margem_baixa: { css: "warn", label: "Margem baixa" },
  nao_passa: { css: "bad", label: "Não passa" },
  nao_validado: { css: "none", label: "Não validado" },
  nao_avaliado: { css: "none", label: "Sem veredito" },
};

export const statusLabel = (status: Verdict["status"]) => STATUS[status]?.label ?? status;

// O status nunca depende so da cor: icone e texto juntos.
export function StatusBadge({ status }: { status: Verdict["status"] }) {
  const { css, label } = STATUS[status] ?? { css: "none", label: status };
  const Icon = css === "ok" ? Check : css === "warn" ? TriangleAlert : css === "bad" ? X : Minus;
  return (
    <span className={`status ${css}`} data-status={status}>
      <Icon {...ICON} aria-hidden />
      <span>{label}</span>
    </span>
  );
}

export function Dialog(props: { title: string; onClose: () => void; children: ReactNode; testId?: string; wide?: boolean }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") props.onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });
  return (
    <div className="backdrop" onMouseDown={(e) => e.target === e.currentTarget && props.onClose()}>
      <div
        className={props.wide ? "dialog wide" : "dialog"}
        role="dialog"
        aria-modal="true"
        aria-label={props.title}
        data-testid={props.testId}
      >
        <header className="dialog-head">
          <h2>{props.title}</h2>
          <IconButton label="Fechar" onClick={props.onClose}>
            <X {...ICON} />
          </IconButton>
        </header>
        <div className="dialog-body">{props.children}</div>
      </div>
    </div>
  );
}
