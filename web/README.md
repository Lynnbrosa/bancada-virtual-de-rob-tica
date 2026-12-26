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
BANCADA_E2E=1 uv run pytest tests/test_e2e.py tests/test_e2e_6b.py tests/test_e2e_percurso.py
```

No PowerShell: `$env:BANCADA_E2E = "1"; uv run pytest tests/test_e2e.py`.

Sem `BANCADA_E2E=1`, ou sem `web/dist`, os testes aparecem como pulados, e o
`uv run pytest` normal não precisa de navegador. O teste `test_screenshots`
regrava as capturas de `web/screenshots/` (editor e simulação, temas claro e
escuro, 1440 x 900). `tests/test_e2e_6b.py` cobre o catálogo, o encaixe, a vista
elétrica, as cotas da cena, o cartão de veredito e o modelo 3D local da peça, e
grava `cena-3d-*.png`, `cena-3d-repouso-*.png`, `catalogo-3d-*.png` e
`eletrica-*.png` (1440 e 1024 de largura, temas claro e escuro). Também abre o
exemplo `robo_4_rodas_oficina`, confere que o chassi é desenhado com a malha da
peça da oficina e grava `cena-oficina-*-1440.png`. `tests/test_e2e_oficina.py`
cobre a oficina de peças: o suporte do motor do modelo pronto até o cartão de
veredito, parâmetro que refaz a peça nas duas cenas, erro de operação, esboço,
exportação e script com tempo limite; grava `oficina-*.png` e
`oficina-esboco-*.png`. O primeiro teste dele demora minutos, porque a primeira
compilação do robô com uma peça em L passa pela decomposição convexa.
`tests/test_e2e_percurso.py` cobre o caminho de quem chega: a primeira tela, o
percurso, as esperas, os erros que levam ao campo, a leitura do veredito e a troca
de robô; grava `percurso-depois-*.png` (os `percurso-antes-*.png` são da interface
anterior e não se regravam). Os quatro arquivos sobem o servidor com
`BANCADA_MODELS_DIR` numa pasta vazia, para a vista desenhar o mesmo corpo em
qualquer máquina.

## Como o código está organizado

- `src/state/ops.ts`: as operações sobre o documento (`set`, `add`, `remove`,
  `rename`, `load`) e o redutor puro que as aplica. Desfazer e refazer saem do
  registro dessas operações. São elas que uma camada CRDT replicaria depois
  (Yjs no navegador, pycrdt no servidor); não há sincronização por rede hoje.
  Corpos, juntas e montagens são endereçados pelo nome; fios, pelo `id`.
- `src/state/store.tsx`: o redutor único do estado da tela.
- `src/sim.ts`: o WebSocket da simulação, os quadros em memória e o cursor de
  tempo. Fica fora do redutor porque os quadros chegam a 60 por segundo.
- `src/api.ts`: chamadas HTTP; todo erro vira uma lista `{where, message}`.
- `src/units.ts`: leitura de cotas (`mm`, `cm`, `m`, `in`, `deg`, `rad`) usada só
  para converter o ponto arrastado ou solto na vista 3D para o referencial do
  robô. Não é física: quem valida unidades continua sendo o servidor.
- `src/partGeometry.ts` e `src/thumbs.ts`: o corpo de reserva da peça (envelope)
  em geometria do three.js, e a miniatura do catálogo desenhada com ele uma vez
  por peça e por tema.
- `src/sceneLook.ts`: os materiais da cena por papel visual (alumínio, borracha,
  placa, termorretrátil, metal do motor). São só aparência: a física não os lê.
- `src/partModel.ts`: o modelo 3D real da peça (`GET /api/parts/{id}/model.glb`),
  pedido só para as peças que o servidor lista em `GET /api/parts/models`; sem
  modelo local a peça fica com o envelope.
- `src/solidMesh.ts`: a malha dos corpos feitos na oficina (`shape: solido`),
  pedida a `POST /api/robot/meshes` quando a forma muda. Enquanto ela não chega,
  a vista desenha a malha da física que vem na cena.
  A mesma resposta traz os pontos de fixação de cada peça (`mounts`), que viram
  os pontos de encaixe dos corpos (a ação `body-points` do estado).
- `src/shop/doc.ts` e `src/shop/store.tsx`: o documento da peça da oficina
  (operações em ordem, parâmetros, pontos de fixação), as edições sobre ele e o
  estado da tela da oficina, com desfazer e refazer próprios. A cada edição a
  peça é refeita por `POST /api/cad/build`; a conta de volume, massa e inércia é
  do servidor.
- `src/components/Shop.tsx`, `ShopView.tsx` e `ShopSketch.tsx`: a aba Oficina
  (abrir modelo pronto, histórico, parâmetros, formulários das operações, massa
  e inércia, pontos de fixação, exportar, usar no robô), a vista 3D da peça e o
  esboço 2D em SVG. Peça por script entra só pelo caminho do arquivo na pasta do
  projeto: a página nunca envia código.
- `src/components/SceneDress.tsx`: a luz de ambiente, o piso como tapete de
  medida (grade de 10 mm, marcada a cada 100 mm, numerada em mm), a cota do
  ângulo da rampa, o rastro e a cota da distância durante a reprodução.
- `src/verdictText.ts` e `src/components/Verdicts.tsx`: a ordem dos testes, o que a
  margem quer dizer em palavras, a régua (traço no exigido, ponto no disponível,
  faixa de 90%) e o requisito da missão que falta. Só texto e ordem: capacidade,
  exigência, margem e o que mexe nela vêm do servidor.
- `src/errors.ts` e `src/components/ErrorPanel.tsx`: o `where` de um erro vira o
  nome do item e o campo em que se conserta.
- `src/components/Start.tsx` e `src/robotThumb.ts`: a primeira tela, com cada
  exemplo montado pelo servidor e desenhado uma vez por tema.
- `src/components/Steps.tsx` e `Waiting.tsx`: em que pé está cada etapa, e o que o
  servidor está fazendo (`GET /api/compiling`) com o tempo decorrido. Não há
  percentual, porque o servidor não informa quanto falta.
- `src/fit.ts`: o pedido de encaixe (`POST /api/fit`). O navegador só propõe o
  par de pontos; a conta é do servidor.
- `src/components/`: barra de cima, catálogo (`Catalog.tsx`), estrutura, vista 3D,
  vista elétrica (`Electrical.tsx`), linha do tempo, gráficos, inspetor, cenário,
  missão, vereditos e comparação.
- `src/styles.css`: as mesmas variáveis de cor e as mesmas escolhas de tipo do
  relatório HTML (`src/bancada/report/html.py`), nos temas claro e escuro.

## Ganchos para teste

Tudo o que o teste toca tem `data-testid`. O elemento `pose-readout` da vista 3D
expõe `data-cursor-time` (tempo do cursor, em segundos) e `data-chassis-x`
(posição x do corpo raiz mostrado, em metros). Com `?e2e` na URL, a vista 3D
publica a câmera em `window.__bancadaView`, para o teste achar na tela um ponto
do mundo ao arrastar o gizmo e soltar peças, e `window.__bancadaSetBodyPoints`
entrega pontos de fixação de corpos à mão (a ação `body-points` do estado; no
uso normal eles vêm das peças da oficina). A vista da oficina publica
`window.__bancadaShop`, e o elemento `shop` expõe `data-state`,
`data-shop-revision` e `data-shop-built` (a revisão da peça e a última que o
servidor construiu). O elemento `app` expõe `data-revision`,
`data-checked` e `data-wiring`: a revisão do documento, a última validada e a
última com as ligações conferidas.
