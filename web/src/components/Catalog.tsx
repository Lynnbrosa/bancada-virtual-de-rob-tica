// Catalogo de pecas (coluna esquerda): miniatura do corpo, busca por texto e
// filtro por categoria. Uma peca entra no robo arrastada para a vista 3D ou pelo
// botao, no centro do corpo selecionado.

import { useEffect, useMemo, useState } from "react";
import { errorsOf } from "../api";
import { categoryLabel, categorySlot, hasBody, mountBaseName, mountTypeLabel } from "../categories";
import { fitPart, type FitTarget } from "../fit";
import { uniqueName } from "../state/ops";
import { useStore } from "../state/store";
import { useTheme } from "../theme";
import { thumbnail } from "../thumbs";
import type { Part, Pose, Robot } from "../types";
import { num } from "../units";
import { Panel } from "./ui";

export const PART_MIME = "application/x-bancada-part";

export function newMount(robot: Robot, part: Part, body: string, pose: Pose) {
  const names = (robot.mounts ?? []).map((m) => m.name);
  return { name: uniqueName(names, mountBaseName(part.category)), part: part.id, body, pose };
}

// Monta a peca encaixada num ponto de fixacao: pede a conta ao servidor, grava a
// montagem na pose devolvida ou mostra o motivo de nao encaixar. E o mesmo
// caminho para soltar a peca na vista 3D e para o botao do catalogo.
export function usePlaceByFit() {
  const { state, dispatch } = useStore();
  return async (part: Part, target: FitTarget) => {
    const robot = state.doc?.robot;
    if (!robot) return;
    const where = `${target.owner}.${target.point}`;
    try {
      const outcome = await fitPart(robot, state.bodyPoints, part, target);
      if (!outcome.ok) {
        dispatch({
          type: "fit-message",
          message: { ok: false, text: `${part.model} não encaixa em ${where}. ${outcome.reason}` },
        });
        return;
      }
      const mount = newMount(robot, part, outcome.body, outcome.pose);
      dispatch({
        type: "edit",
        label: `encaixar ${part.model}`,
        ops: [{ op: "add", entity: "mount", value: mount }],
        select: { kind: "mount", name: mount.name },
      });
      dispatch({ type: "fit-memo", mount: mount.name, memo: outcome.memo });
      dispatch({
        type: "fit-message",
        message: { ok: true, text: `${mount.name}.${outcome.memo.moving} encaixado em ${where}.` },
      });
    } catch (exc) {
      dispatch({ type: "notice", errors: errorsOf(exc) });
    }
  };
}

// Miniatura: o corpo da peca desenhado uma vez (thumbs.ts). Sem corpo, um
// marcador na cor da categoria e o rotulo "sem modelo" ao lado.
function Thumb({ part }: { part: Part }) {
  const theme = useTheme();
  const [src, setSrc] = useState<string | null>(null);
  const drawn = hasBody(part);
  // Depois de montar: desenhar no meio da renderizacao travaria a lista.
  useEffect(() => {
    setSrc(drawn ? thumbnail(part, theme) : null);
  }, [part, theme, drawn]);
  return (
    <span className="part-thumb" data-testid={`thumb-${part.id}`} data-model={drawn ? "corpo" : "nenhum"}>
      {src ? (
        <img src={src} alt="" draggable={false} />
      ) : (
        <i className="swatch" style={{ background: `var(--cat-${categorySlot(part.category)})` }} />
      )}
    </span>
  );
}

// Texto de busca sem acento e em minusculas: "bateria lipo" acha "LiPo", em
// qualquer ordem das palavras.
const plain = (text: string) => text.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();

export function Palette() {
  const { state, dispatch } = useStore();
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState("");
  const [picked, setPicked] = useState<string | null>(null);
  const [fitTarget, setFitTarget] = useState("");
  const placeByFit = usePlaceByFit();
  const robot = state.doc?.robot;

  // Pontos de fixacao que existem no robo: os das pecas montadas e os dos corpos.
  // E o caminho sem arrastar (teclado) para o encaixe.
  const targets = useMemo(() => {
    const out: { target: FitTarget; label: string }[] = [];
    for (const mount of robot?.mounts ?? []) {
      for (const point of state.parts.find((p) => p.id === mount.part)?.geometry?.mounts ?? []) {
        out.push({
          target: { kind: "mount", owner: mount.name, point: point.name },
          label: `${mount.name}.${point.name} (${mountTypeLabel(point.type)})`,
        });
      }
    }
    for (const body of robot?.bodies ?? []) {
      for (const point of state.bodyPoints[body.name] ?? []) {
        out.push({
          target: { kind: "body", owner: body.name, point: point.info.name },
          label: `${body.name}.${point.info.name} (${mountTypeLabel(point.info.type)})`,
        });
      }
    }
    return out;
  }, [robot, state.parts, state.bodyPoints]);

  const categories = useMemo(() => {
    const count = new Map<string, number>();
    for (const p of state.parts) count.set(p.category, (count.get(p.category) ?? 0) + 1);
    return [...count.entries()].sort(([a], [b]) => categoryLabel(a).localeCompare(categoryLabel(b)));
  }, [state.parts]);

  const groups = useMemo(() => {
    const words = plain(query).split(/\s+/).filter(Boolean);
    const shown = state.parts.filter((p) => {
      if (category && p.category !== category) return false;
      const text = plain(`${p.id} ${p.model} ${p.manufacturer} ${categoryLabel(p.category)}`);
      return words.every((word) => text.includes(word));
    });
    const byCategory = new Map<string, Part[]>();
    for (const p of shown) byCategory.set(p.category, [...(byCategory.get(p.category) ?? []), p]);
    return [...byCategory.entries()].sort(([a], [b]) => categoryLabel(a).localeCompare(categoryLabel(b)));
  }, [state.parts, query, category]);
  const shownCount = groups.reduce((n, [, parts]) => n + parts.length, 0);

  // Corpo de destino: o corpo selecionado, ou o corpo da montagem selecionada. Sem
  // selecao, o corpo base (o que nao e filho de nenhuma junta).
  const sel = state.selection;
  const chosen =
    sel?.kind === "body" ? sel.name : sel?.kind === "mount" ? robot?.mounts?.find((m) => m.name === sel.name)?.body : undefined;
  const part = state.parts.find((p) => p.id === picked);
  const targetBody =
    robot?.bodies.find((b) => b.name === chosen) ??
    robot?.bodies.find((b) => !(robot.joints ?? []).some((j) => j.child === b.name));

  const add = () => {
    if (!robot || !part || !targetBody) return;
    // Sem arrastar nao ha ponto de soltura: a peca entra no centro do corpo.
    const mount = newMount(robot, part, targetBody.name, { xyz: targetBody.pose?.xyz ?? ["0 mm", "0 mm", "0 mm"] });
    dispatch({
      type: "edit",
      label: `montar ${part.model}`,
      ops: [{ op: "add", entity: "mount", value: mount }],
      select: { kind: "mount", name: mount.name },
    });
  };

  return (
    <Panel title="Peças" testId="palette" className="palette">
      <div className="palette-filters">
        <input
          className="input"
          type="search"
          placeholder="Buscar por modelo ou fabricante"
          aria-label="Buscar peças"
          value={query}
          data-testid="palette-search"
          onChange={(e) => setQuery(e.target.value)}
        />
        <select
          className="input"
          aria-label="Filtrar por categoria"
          value={category}
          data-testid="palette-category"
          onChange={(e) => setCategory(e.target.value)}
        >
          <option value="">Todas as categorias ({state.parts.length})</option>
          {categories.map(([id, count]) => (
            <option key={id} value={id}>
              {categoryLabel(id)} ({count})
            </option>
          ))}
        </select>
      </div>
      <div className="palette-list" data-testid="palette-list" data-count={shownCount}>
        {groups.length === 0 && (
          <div className="palette-empty">
            <p className="muted">
              Nenhuma peça encontrada
              {query.trim() && ` para "${query.trim()}"`}
              {category && ` em ${categoryLabel(category)}`}.
            </p>
            {(query.trim() || category) && (
              <button
                type="button"
                className="button"
                data-testid="palette-clear"
                onClick={() => {
                  setQuery("");
                  setCategory("");
                }}
              >
                Mostrar todas as peças
              </button>
            )}
          </div>
        )}
        {groups.map(([group, parts]) => (
          <div key={group} className="palette-group">
            <h3>
              <i className="swatch" style={{ background: `var(--cat-${categorySlot(group)})` }} />
              {categoryLabel(group)}
            </h3>
            {parts.map((p) => (
              <button
                key={p.id}
                type="button"
                className={p.id === picked ? "part picked" : "part"}
                draggable
                aria-pressed={p.id === picked}
                data-testid={`part-${p.id}`}
                onClick={() => setPicked(p.id)}
                onDragStart={(e) => {
                  e.dataTransfer.setData(PART_MIME, p.id);
                  e.dataTransfer.setData("text/plain", p.id);
                  e.dataTransfer.effectAllowed = "copy";
                  setPicked(p.id);
                  dispatch({ type: "drag-part", part: p.id });
                }}
                onDragEnd={() => dispatch({ type: "drag-part", part: null })}
              >
                <Thumb part={p} />
                <span className="part-text">
                  <span className="part-model" title={p.model}>
                    {p.model}
                  </span>
                  <span className="part-meta">
                    <span>{p.manufacturer}</span>
                    <span>{p.mass === null ? "massa não informada" : `${num(p.mass * 1000, 0)} g`}</span>
                    <span>{p.price ? `${p.price.currency} ${num(p.price.value, 2)}` : "sem preço"}</span>
                    {!hasBody(p) && <span>sem modelo</span>}
                    {p.review_status !== "aprovado" && <span className="tag warn">não revisada</span>}
                  </span>
                </span>
              </button>
            ))}
          </div>
        ))}
      </div>
      <div className="palette-foot">
        <button
          type="button"
          className="button"
          disabled={!part || !targetBody}
          data-testid="add-part"
          onClick={add}
        >
          {part && targetBody ? `Adicionar a ${targetBody.name}` : "Adicionar ao robô"}
        </button>
        {/* A peca escolhida pode estar fora da lista filtrada: o nome diz o que vai entrar. */}
        {part && targetBody && (
          <p className="palette-picked small" title={part.model}>
            {part.model}
          </p>
        )}
        <p className="muted small">
          {!robot
            ? "Abra ou crie um robô para montar peças."
            : !part
              ? "Escolha uma peça, ou arraste-a para um corpo ou um ponto de fixação na vista 3D."
              : !targetBody
                ? "Este robô ainda não tem corpo. Crie um em Corpos, na estrutura."
                : targetBody.name === chosen
                  ? `Entra no centro de ${targetBody.name}.`
                  : `Entra no centro de ${targetBody.name}. Para mudar, selecione outro corpo na estrutura ou na vista 3D.`}
        </p>
        {part && (part.geometry?.mounts.length ?? 0) > 0 && targets.length > 0 && (
          <div className="palette-fit">
            <select
              className="input"
              aria-label="Ponto de fixação de destino"
              value={fitTarget}
              data-testid="fit-target"
              onChange={(e) => setFitTarget(e.target.value)}
            >
              <option value="">Ponto de fixação</option>
              {targets.map((t, i) => (
                <option key={t.label} value={String(i)}>
                  {t.label}
                </option>
              ))}
            </select>
            <button
              type="button"
              className="button"
              disabled={fitTarget === "" || !targets[Number(fitTarget)]}
              data-testid="fit-part"
              onClick={() => placeByFit(part, targets[Number(fitTarget)].target)}
            >
              Encaixar
            </button>
          </div>
        )}
      </div>
    </Panel>
  );
}
