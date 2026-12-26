import { setCollapsed, type Side } from "../columns";

const MARK_MS = 1600; // tempo do contorno que mostra onde a tela parou

// Leva a pessoa ate um campo ou botao de outra coluna: abre a coluna e a secao se
// estiverem recolhidas, rola ate ele, poe o foco e contorna por um instante (o foco
// posto por codigo depois de um clique de mouse nao desenha anel).
// Espera a tela trocar de aba antes de procurar.
export function reveal(testId: string): void {
  setTimeout(() => {
    const target = document.querySelector<HTMLElement>(`[data-testid="${testId}"]`);
    if (!target) return;
    const side = target.closest<HTMLElement>(".column[data-side]")?.dataset.side as Side | undefined;
    if (side) setCollapsed(side, false);
    target.closest("details")?.setAttribute("open", "");
    // Um quadro para a coluna aberta existir na tela antes de rolar.
    requestAnimationFrame(() => {
      target.scrollIntoView({ block: "center" });
      target.focus({ preventScroll: true });
      target.classList.add("revealed");
      setTimeout(() => target.classList.remove("revealed"), MARK_MS);
    });
  }, 50);
}
