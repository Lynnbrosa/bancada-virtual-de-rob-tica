# Interface web da bancada

Editor 3D, simulação ao vivo, gráficos, vereditos e comparação de projetos, no
navegador. Toda a física roda no servidor Python (`bancada serve`): a interface
edita a descrição do robô, envia para o servidor e desenha o que volta. Nada sai
da máquina: não há chamadas a serviços externos, fontes remotas nem telemetria.

Pilha: Vite, React e TypeScript; three.js por meio de `@react-three/fiber` e
`@react-three/drei`; ícones `lucide-react`. Os gráficos são SVG escritos à mão.

## Instalar

Precisa de Node 20 ou mais novo e do ambiente Python do projeto (`uv`).

```
cd web
npm install
```

Na raiz do repositório, as dependências do servidor:

```
uv sync --extra dev
```

## Rodar em desenvolvimento

Dois terminais. O servidor Python, na raiz do repositório:

```
uv run bancada serve --port 8011
```

E o Vite, que recarrega a tela a cada mudança e repassa `/api` (HTTP e
WebSocket) para `127.0.0.1:8011`:

```
cd web
npm run dev
```

Abra `http://localhost:5173`.

## Compilar

```
cd web
npm run build
```

O resultado fica em `web/dist`. Com essa pasta presente, `uv run bancada serve`
entrega a interface em `/` (reinicie o servidor depois da primeira compilação).
`npm run build` também confere os tipos (`tsc --noEmit`).

## Teste de ponta a ponta

O teste abre a interface compilada num Chromium de verdade (Playwright), com um
servidor iniciado pelo próprio teste numa porta livre.

```
uv sync --extra dev --extra e2e
uv run playwright install chromium
cd web && npm run build && cd ..
BANCADA_E2E=1 uv run pytest tests/test_e2e.py
```

No PowerShell: `$env:BANCADA_E2E = "1"; uv run pytest tests/test_e2e.py`.

Sem `BANCADA_E2E=1`, ou sem `web/dist`, os testes aparecem como pulados, e o
`uv run pytest` normal não precisa de navegador. O teste `test_screenshots`
regrava as capturas de `web/screenshots/` (editor e simulação, temas claro e
escuro, 1440 x 900).

## Como o código está organizado

- `src/state/ops.ts`: as operações sobre o documento (`set`, `add`, `remove`,
  `rename`, `load`) e o redutor puro que as aplica. Desfazer e refazer saem do
  registro dessas operações. São elas que uma camada CRDT replicaria depois
  (Yjs no navegador, pycrdt no servidor); não há sincronização por rede hoje.
- `src/state/store.tsx`: o redutor único do estado da tela.
- `src/sim.ts`: o WebSocket da simulação, os quadros em memória e o cursor de
  tempo. Fica fora do redutor porque os quadros chegam a 60 por segundo.
- `src/api.ts`: chamadas HTTP; todo erro vira uma lista `{where, message}`.
- `src/units.ts`: leitura de cotas (`mm`, `cm`, `m`, `in`, `deg`, `rad`) usada só
  para converter o ponto arrastado ou solto na vista 3D para o referencial do
  robô. Não é física: quem valida unidades continua sendo o servidor.
- `src/components/`: barra de cima, biblioteca, estrutura, vista 3D, linha do
  tempo, gráficos, inspetor, cenário, missão, vereditos e comparação.
- `src/styles.css`: as mesmas variáveis de cor e as mesmas escolhas de tipo do
  relatório HTML (`src/bancada/report/html.py`), nos temas claro e escuro.

## Ganchos para teste

Tudo o que o teste toca tem `data-testid`. O elemento `pose-readout` da vista 3D
expõe `data-cursor-time` (tempo do cursor, em segundos) e `data-chassis-x`
(posição x do corpo raiz mostrado, em metros). Com `?e2e` na URL, a vista 3D
publica a câmera em `window.__bancadaView`, para o teste achar na tela um ponto
do mundo ao arrastar o gizmo e soltar peças.
