// Leva a pessoa ate um campo ou botao de outra coluna: rola ate ele e poe o foco.
// Espera a tela trocar de aba antes de procurar.
export function reveal(testId: string): void {
  setTimeout(() => {
    const target = document.querySelector<HTMLElement>(`[data-testid="${testId}"]`);
    target?.scrollIntoView({ block: "center" });
    target?.focus({ preventScroll: true });
  }, 50);
}
