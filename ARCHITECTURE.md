# ARCHITECTURE

Bancada virtual de robótica. Nome do pacote: `bancada`.

Estado deste documento: Fase 0 aprovada em 2026-12-18, com as decisões D1 a D6 registradas na seção 12. Fase 1 aprovada (seção 15, PR 1 aberto para `main`). Fase 2 aprovada (seção 16, PR 2 aberto para `main`). Fase 3 aprovada (seção 17; o ensaio na placa real segue pendente). Fase 4 construída e aguardando revisão (seção 18; PR 4 aberto, CI verde). Fases 5 e 6 construídas e aguardando revisão (seções 19 e 20). Atualização de 2026-12-19: as Fases 0 a 6 estão na `main` (PRs 1 a 6 mesclados). Fase 6B em desenho (seção 21), aguardando aprovação.
Pesquisa feita em 2026-12-18. Versões e licenças abaixo foram lidas nessa data nas páginas indicadas; o que não foi confirmado em fonte primária está marcado como "não verificado".

## 1. A regra que segura tudo

Cada número que o software mostra vem de uma destas três origens, e o software sabe dizer qual:

1. uma peça com fonte (URL do datasheet e página),
2. uma física testada contra caso analítico,
3. um teste real calibrado.

Consequências práticas, já refletidas nos schemas da Fase 0:

- Todo parâmetro de peça é um `Quantity`: valor, unidade, fonte, confiança (`datasheet`, `medido`, `estimado`) e tolerância. `datasheet` sem URL não valida. `medido` e `estimado` sem nota explicando o método não validam.
- Unidade errada não valida: um campo de torque recusa "12 V".
- Número sem unidade não valida: cota de projeto é texto ("120 mm"), nunca `120`.
- Um veredito herda a pior confiança entre os parâmetros do gargalo e diz se usou peça não revisada.
- Modelo físico que ainda não passou em caso analítico ou medição produz status `nao_validado`, nunca `passa`.

## 2. Arsenal

Consultei `Lynnbrosa/arsenal` (cópia local, `INDEX.md` e os ramos IA e ML, 3D e Blender, Código).

Não existe ramo nem Núcleo de robótica ou simulação física. Nenhuma skill do acervo cobre MuJoCo, URDF, KiCad, ngspice, firmware embarcado ou elementos finitos. Nenhum estilo visual se aplica à Fase 0 (não há entrega visual).

O que se aplica, por fase:

| Skill do Arsenal | Onde entra |
|---|---|
| `probabl-skills:python-env-manager`, `probabl-skills:python-code-style` | Fase 0: ambiente com uv, estilo com ruff |
| `wshobson-agents/python-testing-patterns`, `wshobson-agents/github-actions-templates` | Fase 0: pytest e CI |
| `superpowers:test-driven-development` | Todas as fases: teste analítico antes da fórmula |
| `scientific-agent-skills/optimize-for-gpu` | Fases 6 e 7 |
| `scientific-agent-skills/lab-hardware-cad` (build123d, STEP/STL) | Fases 8 e 9 |
| `scientific-agent-skills/pufferlib`, `stable-baselines3` | Fase 7, como referência; a recomendação é RSL-RL (seção 4) |
| `wshobson-agents/fastapi-templates`, `open-design/skills/threejs` | Fase 5 |
| `unslop`, `design-taste-frontend`, `frontend-design` | Fase 5 e relatório HTML da Fase 2 (toda entrega visual) |

Sugestão para o inbox do Arsenal: criar um ramo de robótica e simulação com o que esta pesquisa levantou.

## 3. Achados que mudam decisões já tomadas

Três decisões do prompt original não se sustentavam como escritas neste PC. Cada uma virou decisão explícita, aprovada na seção 12. A evidência fica registrada aqui.

**MJX com JAX não usa a GPU no Windows nativo.** A documentação do JAX lista GPU NVIDIA em Windows nativo como "no" e em WSL2 como "experimental"; os wheels CUDA são só de Linux ([docs.jax.dev](https://docs.jax.dev/en/latest/installation.html)). Este PC não tem nenhuma distro WSL instalada. Além disso, a própria documentação do MuJoCo hoje posiciona MJX-JAX para cenas pequenas e gradientes aproximados e aponta o resto para MuJoCo Warp ([mjx](https://mujoco.readthedocs.io/en/latest/mjx.html)); o Brax foi descontinuado em favor de Warp mais Playground ([brax](https://github.com/google/brax)).

Testei a alternativa neste PC, em Windows nativo, Python 3.12, `mujoco` 4.2.0, `mujoco-warp` 4.2.0, `warp-lang` 1.20.1, RTX 5060 de 8 GB:

| Mundos em paralelo | Passos por segundo | Altura final (CPU: 0,0484 m) |
|---|---|---|
| 1024 | 325 mil | 0,0484 m |
| 4096 | 1,33 milhão | 0,0484 m |

A cena é uma caixa caindo num plano, a mais simples possível. O teste prova que o caminho funciona nesta máquina e bate com o MuJoCo de CPU; não prova desempenho com um robô de verdade. O tamanho de lote que cabe em 8 GB será medido por robô, não prometido.

**PySpice está parado.** Última versão 1.5, de maio de 2021, README diz "até ngspice 34" (o atual é 47), licença GPLv3 ([PySpice](https://github.com/PySpice-org/PySpice)).

**Python 3.11 ficou apertado como piso.** As versões atuais de pint (0.26.2), build123d (0.15.0), dolfinx e MuJoCo Playground exigem 3.12 ou mais.

## 4. Estado da arte: o que reaproveitar

### Física

| Ferramenta | Versão, licença | Reaproveitar | Não reaproveitar, e por quê |
|---|---|---|---|
| MuJoCo | 4.2.0 (2026-12-16), Apache-2.0. Wheels para Windows, cp311 a cp315 | Núcleo de física de referência (CPU). `mjSpec` para montar o modelo em código. Heightfield, sensores, câmeras | O atuador de motor DC embutido (3.7.0) não modela barramento compartilhado com bateria; usamos atuador de torque e o nosso modelo elétrico. Atenção: a 4.0 removeu `composite` e o plugin `cable` |
| MuJoCo MJX (JAX) | 4.2.0, Apache-2.0 | Segundo backend em lote, só em Linux ou nuvem, quando precisar de gradiente | Sem GPU no Windows nativo. Sem flex, sem SDF, cilindro só colide com primitiva, malhas convexas limitadas a dezenas de vértices, até 10x mais lento que o C em cena única |
| MuJoCo Warp | 4.2.0, Apache-2.0. PyPI marca "Alpha"; o changelog do MuJoCo 3.5.0 o tornou oficial | Backend em lote padrão: roda no Windows nativo (testado), cobre todas as juntas, geoms, tendões, fluido e sensores | Sem solver PGS nem noslip, precisão float32, diferenciação experimental. Por isso todo resultado em lote é validado contra a CPU |
| MuJoCo Playground | 1.1.1, Apache-2.0, Python 3.12+ | Referência de ambientes e de treino com RSL-RL sobre Warp | Não vira dependência. Suporte a Windows não verificado |
| Newton | 1.9.0 (2026-12-10), Apache-2.0, Linux Foundation | Candidato futuro para lama por MPM acoplado ao MuJoCo Warp | Superfície de API grande demais para o núcleo da Fase 1 |
| Genesis | 1.6.0, Apache-2.0 | Nada no núcleo. Referência futura para corpo mole | Os números de velocidade divulgados foram contestados ([análise](https://stoneztao.substack.com/p/the-new-hyped-genesis-simulator-is)); não é base para vereditos |
| Isaac Sim, Isaac Lab | Sim 6.3.0 (núcleo Apache-2.0, Kit e assets com licença NVIDIA); Lab 3.0.0 | No máximo alvo de exportação para nuvem | Mínimo oficial é RTX 4080 com 16 GB ([requisitos](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html)); a RTX 5060 de 8 GB fica abaixo |
| Drake | 1.60.0, BSD-3 | Plugin opcional em Linux para otimização de trajetória | Sem wheels para Windows |
| Gazebo | Jetty (LTS), suporte a Windows "best effort" | Só como alvo de exportação SDF e ponte ROS 2 | Segundo motor de física duplicaria a validação |
| PyBullet | 3.2.7 (2025-01), zlib | Nada | Wheels atuais só para Linux e até cp311. Evitar |

### Circuito e eletrotérmico

| Ferramenta | Versão, licença | Reaproveitar | Não reaproveitar, e por quê |
|---|---|---|---|
| ngspice | 47 (2026-08-11), BSD modificada. Binário e DLL para Windows | Simulador de circuito. `ngSpice_Init_Sync` e fontes `EXTERNAL` permitem passo travado com a física ([sharedspice.h](https://sourceforge.net/p/ngspice/ngspice/ci/master/tree/src/include/ngspice/sharedspice.h)) | `d_cosim` é para HDL digital, não serve de gancho de física. Sintaxe exata das fontes externas ainda não lida no manual |
| PySpice | 1.5 (2021), GPLv3 | Nada | Parado; ver seção 3 |
| spicelib | 1.6.4 (2026-10), GPL-3.0 | Referência de como ler arquivos `.raw` | Importar GPL contamina a licença do projeto. Camada própria: subprocesso para lote, `ctypes` na DLL para passo travado |
| KiCad | 10.0.9 | `kicad-cli sch export netlist` roda sem interface ([cli](https://docs.kicad.org/10.0/en/cli/cli.html)). SKiDL 3.0.0 (MIT) gera esquema editável | API IPC no KiCad 10 exige a interface aberta e cobre só PCB. `kiutils` e `kicad-skip` sem versão desde 2024 |
| OpenModelica | 1.27.1, AGPL para não membros | FMPy como importador opcional de FMU | Dependência externa pesada e AGPL para resolver EDOs de primeira ordem que cabem em 50 linhas de Python auditável |

### Estrutura, CAD e malha

| Ferramenta | Versão, licença | Reaproveitar | Não reaproveitar, e por quê |
|---|---|---|---|
| FEniCSx (dolfinx) | 0.12.0, LGPL-3.0 | Backend opcional em Linux para casos grandes | Fora do PyPI principal; no Windows vem sem PETSc. Não passa no requisito "roda no Windows" |
| scikit-fem | 12.0.2, BSD-3, Python puro | Elasticidade linear em tetraedros, instala por pip no Windows | Exemplo pronto é em hexaedros; a troca de elemento precisa ser verificada contra viga analítica |
| pytetwild, tetgen | 0.4.2 (MPL-2.0), 0.8.4 | Gerar tetraedros a partir de STL | Gmsh tem conflito de licença entre site (GPL com exceção) e PyPI (AGPL); só por subprocesso, se for usado |
| build123d | 0.15.0 (2026-12-18), Apache-2.0, Python 3.12+ | Gerar peças paramétricas, STEP, STL, 3MF | Suporte a 3MF não reconfirmado nesta pesquisa |
| CadQuery | 2.8.0, Apache-2.0 | Importar STEP do Fusion 360 (mesmo núcleo OCP do build123d) | Duas APIs de CAD no projeto seria redundante; build123d como principal |
| trimesh | 5.2.5, MIT | Massa e inércia por malha, leitura de STL e OBJ | API de inércia a reconfirmar na Fase 1 com teste contra sólido analítico |
| CoACD, Open3D | 1.0.14 (MIT), 0.20.0 (MIT) | Decomposição convexa para colisão; nuvem de pontos para malha | Só entram na Fase 7 |
| urdf2mjcf, yourdfpy, rod | 0.2.39, 0.0.60, 0.5.0 | Conversores e leitores de URDF e SDF | O `sdformat` do PyPI é de 2019 e GPL, não é o oficial. Não achei formato unificado estabelecido; o formato próprio com exportadores se justifica |

### Design generativo, otimização, aprendizado

| Ferramenta | Reaproveitar | Limite |
|---|---|---|
| RoboGrammar (MIT, arquivado) | A ideia central: gramática que só gera projetos válidos | Peças abstratas, sem elétrica |
| Text2Robot (Apache-2.0) | O fluxo texto para corpo para treino para robô físico | Eletrônica fixa, montagem manual |
| RoboMorph, DiffHand, Evolution Gym | LLM num laço evolutivo com simulação dando nota; co-design diferenciável | Não usam peças reais |
| Wilhelm et al. 2026 ([arXiv](https://arxiv.org/abs/2609.33423)) | LLM constrói modelo de engenharia explícito e um otimizador formal escolhe os componentes | 0 de 30 projetos gerados direto pelo LLM eram viáveis. Confirma: o copiloto propõe, o simulador decide |
| RoboBuilder 2026 ([arXiv](https://arxiv.org/abs/2611.23855)) | Agentes projetando com peças padrão | 0 de 15 projetos que passavam na simulação inicial cruzaram o percurso real. Confirma a calibração (módulo 12) como parte do núcleo, não enfeite |
| Optuna 5.1.0 | Otimizador principal: espaços categóricos e condicionais nativos, GPSampler em lote com restrições e multiobjetivo | CMA-ES não lida bem com restrições |
| BoTorch, pymoo | Alternativas se o Optuna não bastar | Mais trabalho de integração |
| RSL-RL 6.1.0 | PPO para treino sobre MuJoCo Warp | Caminho documentado pelo Playground só em Linux e macOS |

Não encontrei ferramenta aberta que cubra o caminho inteiro (texto, peças reais, simulação eletromecânica e de firmware acoplada, veredito, arquivos de construção). Não encontrar não prova que não existe.

### Ingestão, web, colaboração

| Ferramenta | Reaproveitar | Limite |
|---|---|---|
| API do Claude com PDF | Extração com citação de página ([citations](https://platform.claude.com/docs/en/build-with-claude/citations)) | A citação não aponta para imagem: valor lido de gráfico não tem citação automática e nasce `estimado`. Na Fase 4 as citações da API foram trocadas por saída estruturada com conferência local (seção 18) |
| Docling (MIT), PyMuPDF (AGPL: descartado pela D3; a Fase 4 usa pdfplumber, MIT) | Texto e tabelas como segunda leitura independente | Acerto de tabela na faixa de 60% em benchmark de fornecedor: revisão humana obrigatória |
| LineFormer | Digitalizar curvas | Devolve pixels; calibração de eixo é à parte. Não usado na Fase 4: as curvas saem do traçado vetorial do PDF |
| React, react-three-fiber, urdf-loaders | Editor 3D | |
| Viser (Apache-2.0) | Visualizador das Fases 1 a 4, antes do editor existir | |
| MuJoCo WASM oficial | Pré-visualização offline no navegador, mais tarde | Ainda "WIP" segundo o próprio README |
| Yjs com pycrdt 0.14.13 (MIT) | Colaboração com backend Python | |

## 5. Módulos e interfaces

```
src/bancada/
  core/        unidades (pint na borda, SI dentro), Quantity, Source, Confidence   [Fase 0]
  parts/       schemas por categoria, carregador da biblioteca                      [Fase 0, cresce na 4]
  robot/       descrição do robô; compilador para MJCF; import e export URDF, SDF   [schema na 0, resto na 1]
  scenario/    mundos                                                               [schema na 0, resto na 1 e 7]
  physics/     interface Backend; MuJoCo CPU; MuJoCo Warp em lote                   [Fase 1, lote na 6]
  power/       motor, driver, bateria, térmico, brownout                            [Fase 1]
  sim/         o laço de acoplamento (seção 6)                                      [Fase 1]
  analytic/    casos analíticos de referência (inclinação máxima)                   [Fase 1]
  io.py        leitura dos arquivos de robô e cenário                               [Fase 1]
  verdict/     testes, Monte Carlo, gargalo, sugestão; relatório HTML               [schema na 0, resto na 2]
  firmware/    ponte SIL e HIL; o código C++ fica em firmware/ na raiz              [Fase 3]
  ingest/      datasheet PDF para arquivo de peça não revisado                      [Fase 4]
  server/      FastAPI, WebSocket                                                   [Fase 5]
  copilot/     Claude por API direta; gerador de candidatos                         [Fase 6]
  optimize/    busca mista (peças e dimensões)                                      [Fase 6]
  learn/       RL, dados sintéticos                                                 [Fase 7]
  circuit/     KiCad, ngspice                                                       [Fase 8]
  structure/   malha, elementos finitos                                             [Fase 8]
  export/      STL, 3MF, lista de compras, manual                                   [Fase 9]
  twin/        telemetria, calibração                                               [Fase 9]
  cli.py                                                                            [Fase 0]
parts/         a biblioteca (dados, um YAML por peça)
examples/      robô de rodas, braço, quadrúpede, crawler de tubulação
firmware/      núcleo de controle em C++ e HALs
web/           frontend
tests/
```

Dependências entre módulos só apontam para baixo nesta ordem: `core`, `parts`, `robot` e `scenario`, `physics` e `power`, `sim`, `verdict`, e daí para cima. `copilot`, `optimize` e `server` só falam com a API pública de `sim` e `verdict`. Nenhum módulo de simulação lê arquivo nem variável de ambiente; recebem objetos já validados.

Interfaces centrais (assinaturas, a implementar nas fases indicadas):

```python
# robot
compile_mjcf(robot: Robot, library: Library, scenario: Scenario) -> CompiledModel
bill_of_materials(robot: Robot, library: Library) -> BOM          # custo, peso, itens sem preço

# physics
class Backend(Protocol):
    def reset(self, model: CompiledModel, n_worlds: int) -> State: ...
    def step(self, state: State, joint_torque: Array) -> State: ...   # Array: (n_worlds, n_atuadores)
    def read(self, state: State) -> Observation: ...                  # velocidades, contatos, sensores

# power
solve_bus(params: PowerParams, duty: Array, omega: Array, state: PowerState) -> BusSolution
step_thermal(params, losses: Array, state: PowerState, dt: float) -> PowerState

# sim
run(robot, scenario, controller, duration, backend, overrides=None) -> Trace

# verdict
evaluate(test: TestSpec, robot, scenario, library, samples: int) -> Verdict
```

Formato do arquivo de peça (já implementado e testado): ver `src/bancada/parts/schema.py` e os exemplos fictícios em `tests/fixtures/parts/`.

## 6. O laço de acoplamento eletromecânico

Quem é dono do quê: o MuJoCo é dono de posição, velocidade e contato. `power` é dono de corrente, tensão do barramento, carga da bateria e temperaturas. O MuJoCo só recebe torque nas juntas; nunca vê volts.

A cada passo de física `dt` (ponto de partida 1 ms, parâmetro do cenário):

1. Ler as velocidades das juntas acionadas.
2. Se for tique do firmware (frequência de loop configurada, múltiplo inteiro de `dt`): entregar leituras de sensor com ruído, atraso e quantização; receber PWM.
3. Resolver o barramento num sistema só, sem atraso de um passo: tensão em aberto da bateria pela carga, menos a queda na resistência interna pela corrente total (ciclo de trabalho vezes a corrente de cada motor, mais o consumo fixo); em cada motor, tensão aplicada menos força contraeletromotriz menos queda do driver, dividida pela resistência, com o limite de corrente do driver. O balanço de corrente em função da tensão do barramento é contínuo e estritamente crescente, então tem uma raiz só, achada também com limite de corrente e regeneração (prova no cabeçalho de `power/bus.py`). A queda do driver se opõe à corrente: enquanto a tensão que sobra é menor que ela, a corrente é zero (zona morta). Quando a carga empurra o motor, a peça não informa o rendimento da caixa nesse sentido; o modelo usa o mesmo do sentido direto, uma hipótese que falta medir num ensaio de descida.
4. Brownout: se o barramento cai abaixo do mínimo do regulador ou do microcontrolador pelo tempo de retenção da peça, o controlador reinicia e os PWMs vão a zero.
5. Torque do motor = constante de torque vezes corrente, menos perdas da redução. Aplicar e avançar a física.
6. Integrar carga consumida e o térmico (rede RC de primeira ordem por motor, driver e bateria, perdas por efeito Joule). O térmico pode rodar a cada N passos.

Hipótese declarada: a indutância do motor é desprezada (elétrica quase estática), o que vale quando `dt` é bem maior que L/R. Quando a peça informar a indutância e a condição falhar, o passo 3 passa a integrar a corrente de forma implícita. A condição é checada na carga do robô e aparece no relatório.

As equações de `power` são escritas uma vez para vetores (numpy na CPU). A versão em lote para GPU é uma segunda implementação, e o teste que a aceita é: mesma entrada, mesma saída que a de CPU dentro de tolerância float32.

## 7. Backends de física

- **Referência:** MuJoCo em CPU, float64. Todo veredito mostrado ao usuário vem daqui ou foi reconferido aqui.
- **Lote:** MuJoCo Warp, para Monte Carlo grande, otimização e RL. O melhor candidato de uma busca em lote é sempre resimulado na referência antes de virar número de relatório.
- **Gradiente:** MJX-JAX, opcional, só Linux ou Colab.
- Nuvem: o mesmo código de lote roda em Colab ou outra GPU Linux; a escolha do dispositivo é configuração.

## 8. Eletrônica (Fase 8)

Dois modos, com custos diferentes:

- **Lote (padrão):** netlist exportada pelo `kicad-cli`, simulada no ngspice por subprocesso com as cargas tiradas do `Trace` (pior caso de corrente, partida, travamento). Serve para as checagens automáticas e para dimensionar regulador e filtros.
- **Passo travado (quando pedido):** ngspice carregado como DLL por `ctypes`; a cada passo de física o laço informa as fontes externas (força contraeletromotriz, PWM) e lê correntes. Mais lento; só para investigar um transitório específico. Não roda em lote na GPU.

O modelo analítico do módulo 4 continua sendo o padrão dos vereditos; o ngspice o confere num teste de regressão (mesmo circuito simples, mesma corrente).

## 9. Firmware (Fase 3)

Recomendação: **núcleo de controle em C++17 restrito (sem heap, sem exceções) atrás de uma HAL fina**, compilado de duas formas a partir do mesmo código-fonte:

- como biblioteca nativa que o Python carrega e avança em passo travado (software in the loop), o padrão usado por ArduPilot e PX4;
- com PlatformIO para ESP32-S3. (Esta linha dizia que a plataforma traria o core Arduino 4.0.0; estava errada, ver a correção na seção 17.)

Alternativas e por que não: MicroPython é mais simples mas não representa o tempo real do firmware final e limita a frequência de loop; Rust `embedded-hal` é sólido mas aumenta a barreira para quem vai editar o controle; Zephyr `native_sim` exige Linux.

Limites honestos: a compilação para PC não exercita drivers reais, interrupções nem temporização. O hardware in the loop cobre isso. A taxa de loop alcançável por USB no Windows não foi medida por ninguém que eu tenha achado; 1 kHz é hipótese e será medida na Fase 3 (o driver CDC padrão do Windows não expõe ajuste de latência, e conversores FTDI têm temporizador padrão de 16 ms).

ROS 2: ponte opcional, fora do núcleo, que publica o `Trace` e assina comandos.

## 10. Interface e colaboração (Fase 5)

- Backend: FastAPI. A simulação roda no backend (é a fonte da verdade) e transmite estado por WebSocket. O navegador só desenha.
- Frontend: React com TypeScript e react-three-fiber. Gráficos de corrente, tensão e temperatura lidos do mesmo `Trace` e sincronizados pelo tempo de simulação.
- Colaboração: a descrição do robô já é um documento de entidades com nome estável (corpos, juntas, montagens, fios). Edições são operações sobre essas entidades, o que casa com CRDT. Quando chegar a hora: Yjs no navegador, pycrdt no servidor. Nada disso é construído antes da Fase 5.

## 11. O que ainda não dá para validar

Estes modelos entram, mas saem como `nao_validado` até existir caso analítico ou medição:

| Modelo | Por que não valida ainda | Caminho para validar |
|---|---|---|
| Afundamento em areia e lama | Depende de parâmetros de solo que só medição dá | Ensaio físico simples e calibração (módulo 12) |
| Esteiras | O MuJoCo não tem esteira nativa; qualquer aproximação precisa de comparação com o real | Teste de tração em bancada |
| Arrasto na água em forma arbitrária | Coeficiente de arrasto depende da forma | Caso analítico só para esfera e cilindro; resto calibrado |
| Resistência de peça impressa (orientação, preenchimento) | Anisotropia varia por impressora e material | Corpos de prova impressos e ensaiados |
| Curvas digitalizadas de datasheet | Erro de digitalização | Revisão humana; nascem `estimado` |
| Política treinada funcionando no robô real | Diferença simulação e realidade | Randomização de domínio mais calibração; medido no robô |

Tolerâncias padrão do Monte Carlo quando a peça não declara a sua (convenção do projeto, configurável, e o relatório avisa quando usou o padrão): `datasheet` 10%, `medido` 5%, `estimado` 30%. São pontos de partida conservadores, não números com fonte; por isso ficam visíveis e a serem substituídos por tolerância declarada.

## 12. Decisões tomadas (aprovadas em 2026-12-18)

| | Decisão | Escolha |
|---|---|---|
| D1 | Backend em lote na GPU | MuJoCo Warp no Windows nativo. MJX-JAX fica como backend opcional em Linux ou nuvem, para quando precisar de gradiente |
| D2 | Ponte para o ngspice | Camada própria: subprocesso para lote, `ctypes` na DLL para passo travado. Sem PySpice |
| D3 | Licença | Apache-2.0. Não importar código GPL; uso por subprocesso é permitido |
| D4 | Piso de Python | 3.12. O CI testa 3.12 e 3.13 |
| D5 | Nome | Pacote `bancada`; repositório `Lynnbrosa/bancada-virtual-de-rob-tica` |
| D6 | Peças da Fase 1 | Motor Pololu 37D 12 V 50:1 com encoder (item 4753), bateria LiPo 3S 2200 mAh de 30C ou mais, duas placas duplas Pololu VNH5019 (item 2507), um motor por canal |

### D6: escolha do driver

O TB6612FNG foi descartado: 1,2 A médios por canal e pico de 3,2 A em pulso único de 10 ms ([datasheet Toshiba](https://toshiba.semicon-storage.com/info/TB6612FNG_datasheet_en_20141001.pdf?did=10660&prodName=TB6612FNG), p. 3), contra cerca de 5,4 A de corrente de travamento do motor. Além disso, a tensão máxima de operação dele é 13,5 V, quase sem folga para um 3S carregado a 12,6 V.

Motor, para referência ([datasheet Pololu 37D rev. 1.2](https://www.pololu.com/file/0J1736/pololu-37d-metal-gearmotors-rev-1-2.pdf), p. 13): travamento em torno de 5,4 A e 210 kg·mm a 12 V, 200 rpm em vazio. A página do produto arredonda para 5,5 A e 21 kg·cm e dá 200 mA em vazio, contra 0,12 A na curva; essa divergência entra como tolerância do parâmetro. A própria Pololu avisa que os valores de travamento são extrapolações teóricas (p. 1, nota 2) e recomenda carga contínua de até 10 kg·cm.

Comparação dos dois candidatos, lida nos datasheets:

| | VNH5019A-E ([ST, rev. 11, 2017](https://www.st.com/resource/en/datasheet/vnh5019a-e.pdf)) | BTS7960B ([Infineon, rev. 1.1, 2004](https://www.infineon.com/dgdl/Infineon-BTS7960-DS-v01_01-en.pdf?fileId=db3a304412b407950112b43945006d5d)) |
|---|---|---|
| Tensão de operação | 5,5 a 24 V (p. 11) | 5,5 a 27,5 V (p. 8) |
| Resistência do caminho completo, típica a 25 °C | 18 mΩ, ponte H inteira num chip (p. 11) | 32 mΩ, porque são dois chips em série, 16 mΩ cada (p. 10) |
| Limite de corrente, mínimo | 30 A (p. 12) | 34 A no lado baixo (p. 17) |
| Subtensão | desliga em 4,5 V típico, 5,5 V máximo (p. 12) | desliga entre 4,0 e 5,4 V (p. 17) |
| Leitura de corrente | razão especificada a partir de 3 A, deriva de 19% nesse ponto (p. 13) | razão especificada a partir de 5 A, com faixa de 3k a 14k nesse ponto (p. 21) |
| Modelo térmico no datasheet | rede RC e curvas de impedância térmica (p. 26 a 30) | resistências térmicas e 35 K/W junção-ambiente com 6 cm² de cobre (p. 22) |
| Situação comercial | DigiKey lista como ativo | DigiKey lista como obsoleto, fora de fabricação |
| Placa | Pololu informa 12 A contínuos e 30 A de pico, 5,5 a 24 V ([carrier](https://www.pololu.com/product/1451)) | módulo IBT-2 sem especificação medida; um relato de fórum mediu 148 °C no chip após 6 minutos a 6,6 A |

Os dois aguentam com folga o travamento do motor. **Recomendo o VNH5019**, por três razões que pesam para um simulador que não pode mentir:

1. O número do datasheet descreve o chip que está na placa. O BTS7960 está fora de fabricação e a procedência do chip nos módulos IBT-2 não é verificável; os parâmetros nasceriam `estimado` mesmo copiados do datasheet.
2. Um chip por motor, com metade da resistência de caminho e uma placa com corrente contínua declarada pelo fabricante da placa.
3. Datasheet mais recente e com modelo térmico pronto para o módulo 4.

O que o BTS7960 tem a favor é o preço do módulo. Não é a mesma especificação, então a regra de escolher o mais barato entre equivalentes não se aplica aqui.

Consequências para a Fase 1, já anotadas:

- Em nenhum dos dois o driver limita a corrente (mínimo de 30 A contra 5,4 A de travamento). Quem limita é a bateria: quatro motores travados pedem cerca de 22 A, perto de 10C num pack de 2200 mAh. O limite de descarga e a resistência interna do pack passam a ser os parâmetros críticos.
- Com o barramento afundando, o desligamento por subtensão do driver (até 5,5 V) entra no modelo junto com o brownout do microcontrolador.
- A leitura de corrente do driver não é especificada abaixo de 3 A, e o motor trabalha entre 0,12 e 2,7 A na faixa recomendada. Leitura de corrente simulada nessa faixa sai como `nao_validado`; para telemetria confiável o robô precisa de um sensor de corrente dedicado.

A resistência interna da bateria entra como `estimado` até ser medida. As divergências entre os documentos da Pololu entram como tolerância dos parâmetros. Os arquivos das três peças estão em `parts/`, todos `nao_revisado` até você aprovar. Não verificado nesta pesquisa: situação do VNH5019 e do BTS7960 nos sites dos fabricantes (as páginas não abriram) e as condições de teste dos 12 A da Pololu.

## 13. Fases e critério de pronto

Cada fase fecha quando o teste automatizado indicado passa no CI (Windows e Linux).

**Fase 0. Arquitetura.** Fechada em 2026-12-18. Este documento, schemas (`Quantity`, peças de três categorias, robô, cenário, veredito), CLI `bancada parts validate`, CI.

**Fase 1. Prova do núcleo.** Robô de 4 rodas, rampa, acoplamento com térmico. O caso analítico precisa dizer qual limite manda, senão "dentro de 5%" não é testável. A inclinação máxima é a menor de três:

- Tração: a soma, nas rodas, do menor valor entre a força que o motor entrega e o atrito disponível (coeficiente vezes a normal daquela roda, que muda com a transferência de peso na rampa) tem que igualar o peso vezes o seno do ângulo. Com tração nas quatro rodas e torque sobrando, reduz a tangente do ângulo igual ao coeficiente de atrito.
- Torque: o torque de partida com a bateria já afundada (corrente de cada motor igual à tensão em aberto menos a queda do driver, dividida pela soma da resistência do motor, do driver e de n vezes a resistência interna, para n motores iguais em paralelo), respeitando o limite de corrente do driver, vezes n, dividido pelo raio da roda, igual ao peso vezes o seno do ângulo.
- Tombamento: tangente do ângulo igual à distância horizontal do centro de massa ao contato traseiro dividida pela altura do centro de massa.

Teste: três variantes do mesmo robô, cada uma construída para que um limite diferente mande. Na simulação, busca por bisseção do maior ângulo em que o robô, partindo parado na rampa, sustenta velocidade positiva por um tempo definido. Os três têm que bater com o analítico dentro de 5%. Testes unitários adicionais: derivação das constantes do motor a partir dos pontos do datasheet, queda de tensão da bateria, resposta térmica ao degrau contra a exponencial analítica, massa e inércia de malha contra sólido conhecido. Risco conhecido: o contato do MuJoCo é macio e o cone de atrito pode ser piramidal; os parâmetros de contato serão fixados e documentados para o caso de tração fechar.

**Fase 2. Vereditos.** Todos os testes do módulo 9 com Monte Carlo e relatório HTML. Teste: num robô sintético com resposta analítica conhecida, o Monte Carlo reproduz média e percentis analíticos; o gargalo apontado é o parâmetro que de fato limita; a sugestão de troca, resimulada, entrega o ganho anunciado.

**Fase 3. Firmware.** Teste: o mesmo arquivo-fonte do PID compila para PC e para ESP32-S3; em SIL, a resposta ao degrau de um motor bate com a solução analítica do sistema de primeira ordem com atraso; em HIL (teste marcado, roda só com a placa conectada), mesma resposta dentro de tolerância e taxa de loop medida e registrada.

**Fase 4. Biblioteca em escala.** Teste: sobre um conjunto de datasheets com gabarito conferido à mão, a ingestão acerta valor e página acima de um limiar medido e publicado; toda peça gerada nasce `nao_revisado`; todas as categorias têm schema e ao menos uma peça real aprovada.

**Fase 5. Interface web.** Teste de ponta a ponta com Playwright: montar o robô de rodas no editor, simular, ver os gráficos sincronizados, exportar relatório.

**Fase 6. Copiloto e design generativo.** Teste: com a resposta do Claude gravada (sem rede no CI), um pedido gera de 3 a 10 candidatos que usam só ids da biblioteca e todos validam; num problema com ótimo conhecido (escolha de motor e diâmetro de roda para uma rampa), o otimizador chega ao ótimo; o resultado em lote confere com a referência em CPU.

**Fase 6B. Oficina de peças e catálogo visual.** Desenho na seção 21, aguardando aprovação. Critérios por entregável lá.

**Fase 7. Mundos, câmeras, RL.** Teste: empuxo contra Arquimedes; velocidade terminal contra arrasto analítico; máscaras e caixas sintéticas conferidas contra a geometria conhecida; uma política treinada supera o controlador clássico de base numa tarefa definida.

**Fase 8. Eletrônica e estrutura.** Teste: divisor e filtro RC no ngspice contra a fórmula; ponte H no ngspice contra o modelo do módulo 4; viga em balanço em elementos finitos contra a teoria de vigas; netlist do KiCad importada e esquema inicial gerado abre no `kicad-cli`.

**Fase 9. Bancada real e gêmeo digital.** Teste: STL e 3MF exportados são estanques e têm o volume do sólido; a calibração, alimentada com telemetria gerada por uma simulação de parâmetros alterados, recupera esses parâmetros e reduz o erro.

## 14. Regras fixas (como ficam garantidas)

- Sem framework de agente, sem n8n, sem Make: o copiloto chama a API do Claude direto; a chave entra por `ANTHROPIC_API_KEY`.
- `DRY_RUN=true` por padrão; qualquer função que escreva fora da máquina passa por um único ponto que checa a variável.
- Configuração por variável de ambiente ou arquivo; `.env.example` só com placeholders.
- Toda fórmula física com comentário de origem e teste contra caso analítico; o CI falha sem o teste.
- Edição cirúrgica por fase. Sem em-dash, sem emoji, sem trailer de coautoria nos commits.

## 15. Fase 1: o que foi construído e o que ela mostrou

Estado: critério de pronto atendido em teste automatizado. Aguardando sua revisão para fechar.

### Resultado

A inclinação máxima simulada bate com o cálculo analítico em todos os regimes que podem limitar a subida. Cada caso roda duas simulações: a 95% do ângulo analítico o robô tem que subir, a 105% não pode (`tests/test_incline.py`, `tests/test_example_robot.py`).

| Caso | Quem limita | Analítico | Simulado | Diferença |
|---|---|---|---|---|
| Robô exemplo, peças reais, atrito 0,7 | tração | 34,99° | 34,88° | −0,3% |
| Peças fictícias, robô leve, atrito 0,6 | tração | 30,96° | 30,88° | −0,3% |
| Peças fictícias, carga de 12 kg | torque, pelo limite de corrente do driver | 23,86° | 23,78° | −0,3% |
| Peças fictícias, carga de 12 kg, bateria fraca | torque, pela queda de tensão da bateria | coberto pelo teste de 95% e 105% | | dentro de 5% |
| Peças fictícias, chassi alto | tombamento | 34,40° | 33,37° | −3,0% |

Os ângulos simulados da tabela vêm da busca por bisseção rodada durante o desenvolvimento; o teste automatizado garante a faixa de 5%, não o valor exato.

Para o robô exemplo: sobra torque (os quatro motores entregam muito mais força do que o peso pede) e o tombamento só viria a 62°. O limite é a tração, ou seja, **a inclinação máxima deste robô é o coeficiente de atrito da roda com o piso, que hoje é um chute**. Medir esse atrito vale mais do que qualquer refinamento do modelo. Rode `uv run bancada incline examples/robo_4_rodas/robo.yaml examples/robo_4_rodas/rampa.yaml` para ver o relatório.

### Três coisas que a prova ensinou

1. **Faltava a inércia do rotor.** Sem ela, a roda simulada pesa só a própria roda, dezenas de vezes menos do que o conjunto real com rotor e redução. Roda leve patinando entra em oscilação (a roda quica a 20 Hz e perde contato metade do tempo) e a tração no limite saiu 6,6% abaixo do analítico. A Pololu não publica a inércia do rotor. A solução adotada: campo opcional `rotor_inertia` na peça; quando ausente, a simulação usa um valor padrão documentado (`DEFAULT_ROTOR_INERTIA` em `robot/compile.py`) e avisa. Um teste confere que o resultado de regime não muda com dez vezes mais inércia. Acelerações e tempos de resposta dependem desse valor e ficam não validados até ele ser medido.
2. **O teste precisa ser quase estático.** Com o comando subindo em 0,5 s, a aceleração da arrancada transferia peso para trás e o robô tombava 14% antes do ângulo estático. O protocolo agora sobe o comando em 4 s. Os 3% que restam no caso de tombamento são, em boa parte, a aceleração residual da subida do comando.
3. **O datasheet do motor não fecha consigo mesmo.** O texto dá 210 kg·mm de travamento; a reta ajustada da mesma página cruza zero em 200 kg·mm. No ponto de potência máxima o modelo dá 105 rpm e o datasheet informa 98 rpm. A diferença de 5% entrou como tolerância da peça. Nenhum modelo pode ser mais exato do que isso sem medir o motor.

### Decisões de modelo tomadas na Fase 1

- A corrente que a bateria entrega a um motor em PWM é o ciclo de trabalho vezes a corrente do motor (a ponte H se comporta como conversor abaixador). A conservação de energia do barramento é testada.
- A força contraeletromotriz entra na física como amortecimento da junta, integrado de forma implícita. Aplicada de forma explícita, é instável numa roda solta.
- O atrito interno do motorredutor (corrente em vazio vezes a constante de torque) entra como atrito seco na junta.
- A rampa é um plano inclinado infinito para colisão; comprimento e largura do cenário só definem o desenho. A gravidade não é girada.
- Subtensão do driver: se o barramento cai abaixo do limiar, a ponte desliga naquele passo. Leitura conservadora do liga e desliga que o chip real faria.

### O que a Fase 1 não cobre

- **Térmico com peças reais.** O modelo térmico existe, está acoplado (a resistência do enrolamento sobe com a temperatura) e é testado contra a solução analítica e contra uma integração independente. Mas a Pololu não publica nenhum dado térmico do motor, então o robô exemplo roda sem aquecimento e o relatório diz isso. Fica para a calibração.
- **Brownout do microcontrolador.** Entra com a peça do microcontrolador, na Fase 3.
- **Importação de STEP** e massa por material. STL e OBJ funcionam, com inércia conferida contra sólido analítico.
- **Resistência ao rolamento.** Não modelada, nem na simulação nem no analítico.
- **Peça de roda.** O exemplo usa cotas de projeto (raio de 45 mm, 30 g). Falta escolher a roda real.

### Sensor de corrente: decisão (2026-12-18)

O sensor do próprio driver não serve na faixa de trabalho (seção 12). Decidido:

**Agora: um INA226 no positivo da bateria**, depois do conector e antes da divisão para as duas placas de driver, com shunt de 2 mΩ e 3 W. Texas Instruments INA226 ([datasheet SBOS547C](https://www.ti.com/lit/ds/symlink/ina226.pdf)): tensão de barramento de 0 a 36 V, faixa do shunt de ±81,92 mV com passo de 2,5 µV, erro de ganho máximo de 0,1%, alimentação de 2,7 a 5,5 V (p. 1 e 5).

- Mede tensão e corrente do barramento no mesmo instante. É o par de números que calibra a resistência interna da bateria (degrau de carga: variação de tensão dividida pela variação de corrente), a capacidade real (integrando a corrente) e a autonomia.
- Ali a tensão de modo comum é contínua, o uso para o qual o INA226 foi feito.
- Com 2 mΩ: fundo de escala de 40,96 A, passo de 1,25 mA. Com os quatro motores travados (cerca de 22 A) o shunt dissipa perto de 1 W.
- Atenção na compra: segundo uma fonte secundária (não verificada em página de vendedor), os módulos baratos de INA226 vêm com shunt de 0,1 Ω, o que dá fundo de escala de 0,82 A. Nesse caso o shunt tem que ser trocado.

**Depois, por motor: direto de INA240**, sem passar pelo INA226. Em série com um dos fios de cada motor a tensão de modo comum chaveia com o PWM (0 a 12,6 V, até 20 kHz); o datasheet do INA226 não especifica rejeição a PWM (só recomenda filtro de entrada e avisa sobre transientes perto dos harmônicos da amostragem de 500 kHz, p. 14), e o INA240 ([datasheet SBOS662C](https://www.ti.com/lit/ds/symlink/ina240.pdf)) é feito para esse ponto: rejeição de modo comum de 93 dB a 50 kHz (p. 5). A saída dele é analógica, então depende do conversor do microcontrolador ou de um conversor externo; isso se decide quando a medição por motor entrar.

- Conferência cruzada que o modelo do barramento dá de graça: a soma do ciclo de trabalho vezes a corrente de cada motor tem que igualar a corrente da bateria menos o consumo fixo.
- Medir a alimentação de cada placa de driver não separa os motores, porque os dois canais da placa dupla compartilham a entrada.

O pino de leitura de corrente do VNH5019 continua ligado como redundância grosseira acima de 3 A. Preços não foram levantados.

### Pendências que dependem de você

- **Atrito:** ensaio de plano inclinado com 5 repetições. Para registrar: `uv run bancada scenario set-friction examples/robo_4_rodas/rampa.yaml 34.5 35.1 33.8 34.9 35.3` (um ângulo de escorregamento por repetição, em graus). O comando grava a média das tangentes, dois desvios padrão das repetições como tolerância (faixa de cerca de 95%), a confiança `medido` e o método na fonte.
- **Roda:** aguardando a escolha da roda real; o exemplo usa cotas de projeto.
- **Peças:** aprovar os três arquivos em `parts/` (hoje `nao_revisado`).

## 16. Fase 2: vereditos e relatório

Estado: construída, aguardando sua revisão. O critério da seção 13 passa em teste automatizado, com uma ressalva que está logo abaixo.

### O que existe

- `bancada verdict <robô> <cenário> <missão>` avalia o projeto contra uma missão e grava um relatório HTML de arquivo único (e, com `--json`, os vereditos para outros programas).
- A **missão** (`verdict/schema.py`, exemplo em `examples/robo_4_rodas/missao.yaml`) traz as exigências de quem projeta: inclinação de trabalho, carga útil, inclinação mínima a vencer, velocidade, autonomia, orçamento e peso máximo. Não são números físicos e não carregam fonte. Requisito ausente = o teste mostra a capacidade, sem veredito.
- Cada **veredito** traz: passa, margem baixa ou não passa; capacidade e exigência; margem; faixa de 90% do Monte Carlo; fração das amostras em que passa; pior confiança entre os parâmetros que movem a margem; os parâmetros que mais movem a margem, com o efeito de 1% e a parte da incerteza que cada um explica; a peça gargalo; e sugestões de troca recalculadas.

### Ressalva: 13 dos 17 testes dão veredito

O módulo 9 pede locomoção, estabilidade, manipulação, energia, térmico, elétrico, estrutural, custo e peso. Quatro testes saem como "sem veredito", cada um dizendo por quê, em vez de mostrar um número que não dá para validar:

| Teste | Por que não há veredito | Quando entra |
|---|---|---|
| Manipulação | O robô de rodas não tem garra nem braço | Com o exemplo do braço |
| Temperatura do enrolamento | A Pololu não publica dados térmicos do motor | Quando forem medidos (o modelo já existe e é testado) |
| Brownout do microcontrolador | O robô ainda não descreve microcontrolador nem regulador | Fase 3 |
| Tensão nas peças | Depende de elementos finitos | Fase 8 |

Os outros 13: inclinação máxima, velocidade com carga, patinagem, tombamento, autonomia em tempo e em distância, motor em carga contínua, driver em corrente contínua, pico de corrente na bateria, pico de corrente no driver, subtensão do driver, custo e peso.

### Como o número sai

- **Monte Carlo sobre os modelos analíticos de regime** (`analytic/`), não sobre a simulação completa: uma avaliação do projeto leva 4 ms, uma simulação leva cerca de 1 s. Para isso valer, cada modelo analítico é conferido contra a simulação acoplada nos testes (`tests/test_vehicle_models.py`): velocidade, corrente e tensão em regime dentro de 1%, o eixo que patina e onde, o travamento contra o solucionador do barramento. E o relatório roda o ponto nominal na simulação e mostra os dois lado a lado.
- **Sorteio** (`verdict/sampling.py`): cada `tol_rel` é lido como a faixa de 95% de uma lognormal com mediana no valor nominal. Lognormal porque há tolerâncias grandes (a resistência do driver vai do típico ao dobro) e uma normal sortearia valores negativos. Sem tolerância declarada vale o padrão por confiança da seção 11.
- **`tol_rel: 0` significa exato** e tira o parâmetro do sorteio: condição de ensaio (tensão nominal do motor), limite de especificação (tensão mínima do driver), valor de rótulo. As peças reais foram marcadas assim.
- **Simplificações declaradas:** as quatro unidades de um mesmo motor variam juntas (a tolerância é tratada como incerteza do modelo da peça, o lado conservador); os parâmetros são independentes entre si; massas e cotas da estrutura são de projeto e não são sorteadas; temperaturas e curvas tabeladas não são sorteadas.
- **Status:** não passa se a margem nominal é negativa; margem baixa se a folga é menor que 20% ou se mais de 5% das amostras não passam. O limiar de 20% é convenção do projeto (`LOW_MARGIN` em `verdict/run.py`).
- **O que move a margem:** elasticidade por diferença finita (1% a mais em cada parâmetro, um por vez). A peça gargalo é a dona do parâmetro de maior elasticidade, se ela passar de 0,2; quando o que manda é o atrito do cenário, não há peça gargalo e o relatório diz isso.
- **Sugestão de troca:** para teste que não passa ou tem margem baixa, cada peça da biblioteca da mesma categoria é posta no lugar do gargalo e o projeto inteiro é recalculado. Só aparece o que melhora a margem, com a diferença de custo e a lista dos outros testes que passariam a não passar. O encaixe mecânico não é conferido.

### O que os vereditos do robô exemplo dizem

Com a missão de exemplo (rampa de 15°, 500 g de carga, valores a trocar pelos seus), os 12 testes avaliados passam e 5 saem sem veredito. O que vale registrar:

- **O custo sai sem veredito** desde 2026-12-24: a bateria do exemplo não tem preço, e a soma sem ela não prova que o robô cabe no orçamento. A menor folga passou a ser o peso (+44%).
- **Inclinação máxima e patinagem dependem só do atrito estimado.** O atrito explica toda a incerteza dos dois testes. É o mesmo recado da Fase 1, agora com número: a faixa de 90% da inclinação máxima vai de +47% a +104% de margem só por causa dele.
- **O robô está superdimensionado em potência.** O motor trabalha a 7% do torque contínuo recomendado e o driver a 2% da corrente contínua. Há espaço para motor e driver menores e mais baratos, mas a biblioteca ainda não tem alternativas para a bancada sugerir.

### Limites desta fase

- Sem resistência ao rolamento e sem o consumo dos eletrônicos fixos. Em piso plano a única carga modelada é o atrito interno do motor, e a autonomia sai otimista; o relatório avisa.
- A autonomia supõe subida contínua com comando máximo. Perfis de missão (trechos, paradas) não existem ainda.
- A tensão em aberto da bateria cai em linha reta da carga completa ao corte, porque a peça não tem curva de descarga.
- No tombamento, só a direção de frente para a subida foi conferida na simulação; de lado e de frente para a descida são a mesma estática, sem simulação.
- A biblioteca tem uma peça por categoria, então nenhuma sugestão de troca aparece com peças reais. O mecanismo é testado com peças fictícias, inclusive com a simulação confirmando o ganho anunciado.
- O cenário aceita o atrito medido pelo comando da seção 15; a convenção de `tol_rel` (faixa de 95%) passou a valer também ali: o comando grava dois desvios padrão das repetições.

## 17. Fase 3: firmware, software in the loop e hardware in the loop

Estado: construída, aguardando sua revisão. Duas das três partes do critério da seção 13 passam em teste automatizado. A terceira, o ensaio na placa de verdade, está pronta para rodar mas **não foi executada: não há ESP32 ligado nesta máquina**.

### O que existe

- **Firmware em C++17 restrito** (`firmware/core/`): sem heap, sem exceções, sem RTTI. `pid.cpp` (PID com proteção de windup), `control.cpp` (velocidade das rodas em malha fechada, tempo limite de comando, telemetria), `protocol.cpp` (quadros com CRC-8), `hal.h` (a interface única: tempo, encoder, ADC, PWM, comunicação).
- **Três implementações da HAL**, com o mesmo `control.cpp` por cima:
  - `firmware/sil/sil.cpp`: simulação. Compila para uma biblioteca que o Python carrega.
  - `firmware/core/hil.h`: hardware in the loop. Os sensores chegam do PC pela serial.
  - `firmware/esp32/src/main.cpp`: periféricos do ESP32-S3 (LEDC, interrupções de quadratura, ADC).
- **Ponte com a simulação** (`src/bancada/firmware/`): `FirmwareController` é um controlador como qualquer outro para `sim.run`. A cada passo da física ele mostra o relógio e os sensores ao firmware e aplica o PWM que voltar.
- **Arquivo de controle** (`examples/robo_4_rodas/controle.yaml`): ganhos, frequência do laço e os limites do hardware.
- **Comandos:** `bancada firmware build` e `bancada firmware step <robô> <controle> [--port COM7]`.

### Critério de pronto

| Parte do critério | Como é testado | Resultado |
|---|---|---|
| O mesmo fonte do PID compila para PC e para ESP32-S3 | `tests/test_firmware.py` compila a biblioteca do PC em todo teste; o job `esp32` do CI compila os dois firmwares do ESP32-S3 com PlatformIO a partir dos mesmos `.cpp` | passa (local: Windows; CI: a conferir) |
| Em SIL, o degrau de um motor bate com a primeira ordem com atraso | quatro casos com frequência de laço, latência, taxa de comando e resolução de PWM diferentes, contra `analytic/motor_step.py` | passa, maior diferença de 0,15% da velocidade final (limite do teste: 0,5%) |
| Em HIL, mesma resposta e taxa de laço medida | teste marcado `hil`, que só roda com `BANCADA_HIL_PORT` | **não executado: falta a placa** |

O que o lado do PC do HIL tem de validado sem a placa: o código que roda no ESP32 em modo HIL (`core/hil.h`) também é compilado para o PC como "placa virtual", e o ensaio feito através dela reproduz o SIL bit a bit. Isso prova o protocolo e o passo travado. Não prova nada sobre USB, temporização nem o ESP32 em si.

### Como o atraso do degrau é calculado

O degrau pedido num instante só chega ao motor depois de três esperas em série, todas do arquivo de controle: o próximo quadro de comando, o próximo passo do laço e a latência. O analítico usa essa soma como atraso (`firmware/loop.py`, `step_delay`), e o teste confirma que sem ela a diferença passa de 5%.

### Limites reais simulados

| Limite | Como entra | Teste |
|---|---|---|
| Frequência do laço | o próprio firmware decide quando rodar, pelo relógio que recebe | 250 passos em 1 s a 250 Hz; relógio de 32 bits dando a volta |
| Resolução do encoder | o firmware recebe contagens inteiras, calculadas do ângulo da simulação | a velocidade medida é sempre múltiplo de uma contagem por passo |
| Resolução do PWM | arredondamento na HAL, igual nas três implementações | saída em múltiplos do nível |
| Latência | fila entre o passo de controle e o motor | o atraso do degrau |
| ADC | tensão do barramento em contagens, com resolução e ruído | leitura dentro de meia contagem; desvio do ruído |
| Perda de pacote | fração dos quadros de comando descartada | com 50% de perda o robô segue; sem comando, o firmware para no tempo limite |

### Três coisas que a fase mostrou

- **A resolução do encoder manda no laço.** Com 3200 contagens por volta e laço de 200 Hz, uma contagem por passo vale 0,39 rad/s (3,7 rpm). É o serrilhado que o PID enxerga; subir a frequência do laço piora, não melhora.
- **Degrau forte demais não é de primeira ordem.** Com 0,8 de ciclo de trabalho o driver fictício entra em limite de corrente na partida e a resposta se afasta 1,4% do analítico. A simulação está certa; o ensaio agora avisa quando isso acontece em vez de reportar um erro falso.
- **Um teste achou um defeito no firmware.** Lixo na serial com cara de cabeçalho fazia o leitor de quadros engolir o início do quadro seguinte. Corrigido para o caso em que o byte ruim é o próprio início de quadro; o caso geral (lixo que imita um cabeçalho inteiro) ainda custa um quadro, e o seguinte é lido normalmente.

### Correção de um erro meu da Fase 0

A seção 9 dizia que a plataforma do PlatformIO traria o core Arduino 4.0.0 sobre ESP-IDF 6.1.1. Não é o que acontece: `platform = espressif32` resolveu para a versão 6.13.0, com o core Arduino 2.0.17. O firmware compila nela e a versão está fixada em `platformio.ini`. O código do PWM tem as duas formas da API do LEDC (por canal até o core 2, por pino a partir do 3); só a do core 2 foi compilada.

### O que a Fase 3 não cobre

- **Ensaio na placa.** Para rodar: gravar o firmware com `pio run -e hil -t upload` dentro de `firmware/esp32/`, e então `BANCADA_DRY_RUN=false uv run bancada firmware step examples/robo_4_rodas/robo.yaml examples/robo_4_rodas/controle.yaml --port <porta> --record hil.json`. A taxa de laço por USB no Windows continua sem medida.
- **HAL do hardware real.** `main.cpp` no modo `robo` compila, mas nunca rodou num ESP32. Os pinos em `firmware/esp32/include/board_config.h` são marcadores, não uma pinagem conferida.
- **Constante de tempo do motor real.** A Pololu não publica a inércia do rotor. O ensaio do robô exemplo usa o valor de regularização (1e-3 kg·m²) e avisa: os 10,7 ms que ele mostra não são do motor de verdade. O ensaio na placa com o motor ligado é o caminho para medir.
- **Brownout do microcontrolador.** Continua sem veredito. Depende de duas peças que não estão escolhidas: a placa do microcontrolador e o regulador que a alimenta a partir da bateria.
- **Ganhos do exemplo.** Os do `controle.yaml` são ponto de partida, não ajuste feito no robô.
- **ROS 2.** A ponte opcional não foi feita.
- **Indutância do motor.** O modelo elétrico continua sem ela, então a primeira ordem é a resposta inteira. Num motor real existe um segundo polo, rápido, que só o ensaio na placa com o motor mostra.

### Regra do DRY_RUN

A porta serial da placa conta como sistema externo. Com `BANCADA_DRY_RUN` no padrão (ligado), `bancada firmware step --port` não abre a porta: roda o ensaio na placa virtual e diz isso. Gravar o firmware na placa é sempre um comando seu (`pio ... -t upload`); a bancada não grava nada.

### Compilador

O firmware do PC é compilado com o Zig (pacote `ziglang`, no extra `dev`), que traz um clang para Windows e Linux sem instalar nada no sistema. A primeira compilação leva cerca de 2 minutos no Windows; depois fica em cache por hash dos fontes. Outro compilador entra por `BANCADA_CXX`.

## 18. Fase 4: biblioteca em escala e ingestão de datasheets

Estado: construída, aguardando sua revisão. **O critério da seção 13 não fecha inteiro**: duas das três partes dependem de coisas que só você pode fazer ou autorizar.

| Parte do critério | Situação |
|---|---|
| Toda peça gerada nasce `nao_revisado` | passa em teste; a única escrita de `aprovado` no código é o comando de aprovação, que exige o nome de quem revisou |
| Todas as categorias têm schema | passa: 27 categorias, cada uma com classe, registro, gabarito e uma peça fictícia de teste |
| Ao menos uma peça real aprovada por categoria | **não atendido**: 0 de 27. Só uma pessoa aprova. `bancada parts coverage --strict` é o teste que fecha isto |
| Acerto de valor e página acima de um limiar medido e publicado | **não medido**. O medidor existe e é testado, mas não há credencial da API neste PC, e o gabarito são peças aprovadas, que ainda não existem. Nenhum limiar foi publicado porque nenhum foi medido |

A chamada à API do Claude nunca rodou de verdade. Os testes cobrem o pedido (contra a assinatura do SDK instalado), o tratamento da resposta e os erros, com um cliente falso.

### Categorias

27 categorias em `src/bancada/parts/` (`schema.py`, `actuators.py`, `electronics.py`, `sensors.py`, `mechanics.py`), reunidas em `registry.py`: motor DC com redução, brushless, ESC, servo, motor de passo, atuador linear, bateria, driver, regulador, microcontrolador, computador embarcado, câmera, IMU, sensor de distância (ToF e LiDAR), encoder, sensor de corrente, sensor de força, roda, esteira, garra, rolamento, engrenagem, polia, correia, parafuso, perfil estrutural e material.

A regra da fonte vale para todas, e há um teste por categoria: unidade de dimensão errada não valida e número sem fonte não valida. `bancada parts template <categoria>` gera o arquivo em branco, que de propósito não valida enquanto não for preenchido.

Os schemas das categorias novas ainda não são consumidos pela simulação. Os campos foram escolhidos pelo que os módulos futuros vão precisar e podem mudar quando esses módulos forem construídos.

### Ingestão: quem lê e quem confere

```
PDF -> pdf.py (texto, palavras e traçados por página)
    -> extract.py (Claude: valor como impresso, unidade, página, citação)
    -> verify.py (o número está na página citada? a citação está? a citação contém o número?)
    -> draft.py (só o que conferiu entra; unidade conferida pelo pint)
    -> rascunhos/<id>.yaml (nao_revisado) + <id>.ingest.json (o que entrou, o que ficou de fora e por quê)
```

O modelo extrai; o código confere. Um valor só entra na peça se o número estiver impresso na página citada, se a citação estiver nessa página e se a citação contiver o número. Citação parafraseada (80% ou mais das palavras na página) entra marcada como fraca; abaixo disso é rejeitada. O que é rejeitado fica fora do arquivo e aparece no relatório com o motivo. Se faltar campo obrigatório, o rascunho diz `INCOMPLETO` e não valida como peça.

O modelo não converte unidade: devolve o número e a unidade como impressos, e o `pint` converte. Assim um erro de conversão não passa escondido.

O que a conferência não pega: um número certo atribuído ao campo errado quando os dois estão na mesma página (a corrente em vazio no lugar da de travamento). Para isso existe a revisão humana e o medidor de acerto.

Mudanças em relação à seção 4, que foi escrita antes de construir:

- **Citações da API não são usadas.** São incompatíveis com saída estruturada no mesmo pedido. A saída estruturada com conferência local cobre o mesmo papel e é verificável sem confiar no modelo.
- **pdfplumber (MIT) no lugar do PyMuPDF.** O PyMuPDF é AGPL, o que conflita com a decisão D3.
- **LineFormer não é usado.** Curvas são lidas do desenho vetorial do PDF, sem modelo de visão.

### Curvas desenhadas

`curves.py` lê curvas de gráficos vetoriais: acha os eixos, calibra a escala pelos números do eixo (linear ou logarítmica, por mínimos quadrados), prende cada número à marca ou linha de grade mais próxima, amostra as Bézier e simplifica o traçado. Contra a função com que o gráfico de teste foi desenhado, o erro fica abaixo de 0,2% da faixa do eixo.

Curva digitalizada entra sempre como `estimado`, nunca `datasheet`, com a incerteza da escala na nota. Se o gráfico tem mais de uma curva, ou se os eixos não têm a dimensão que o campo pede (descarga em mAh em vez de fração de carga), a curva fica pendente e a escolha é de uma pessoa, com `bancada ingest curve`.

### Revisão e aprovação

- `bancada parts review <peça> --pdf <datasheet>` mostra cada valor, o mesmo valor na unidade de referência do campo (para pegar erro de unidade), a citação, e confere se o número está na página citada.
- `bancada parts approve <peça> --reviewer NOME [--pdf ...] [--to PASTA]` grava `aprovado`, quem revisou e quando. O schema recusa peça aprovada sem assinatura. Com `--pdf`, recusa se algum número não estiver na página.
- `bancada parts coverage` conta peças e aprovadas por categoria.
- `bancada ingest bench --pdfs PASTA` mede o acerto contra as peças aprovadas que têm `<id>.pdf` na pasta: achou, valor certo (em SI, tolerância de 0,5%), página certa.

### Configuração

| Variável | Padrão | O que faz |
|---|---|---|
| `ANTHROPIC_API_KEY` ou login `ant auth login` | sem padrão | credencial da API |
| `BANCADA_INGEST_MODEL` | `claude-opus-5-5` | modelo da extração |
| `BANCADA_INGEST_FALLBACK` | `default` | se o modelo recusar, a API refaz em outro modelo e o relatório registra qual respondeu; `off` desliga |

### Limites

- **PDF escaneado não é aceito.** Sem camada de texto não há como conferir, e a ingestão recusa em vez de aceitar sem conferência. OCR não foi implementado.
- **Gráfico em imagem (raster) não é lido.** Só traçado vetorial. Eixo à direita ou em cima, e números de eixo convertidos em contorno, também não.
- **O PDF inteiro vai para a API da Anthropic.** É uma leitura, não uma escrita, e por isso não passa pelo `BANCADA_DRY_RUN`; acontece só quando você roda `bancada ingest datasheet` sem `--recorded`. Não use com documento confidencial.
- **Limite de 32 MB e 600 páginas por PDF.** Acima disso a ingestão recusa; não corta.
- **As três peças reais da Fase 1 não foram conferidas contra os PDFs** com `parts review --pdf`: os datasheets não foram baixados. Várias grandezas delas ainda estão sem página citada, o que a revisão aponta.
- **"Milhares de peças"** é meta, não estado: a biblioteca real tem 3 peças, nenhuma aprovada.

## 19. Fase 5: interface web com editor 3D

Estado: construída, aguardando sua revisão. O critério da seção 13 passa em teste automatizado: `tests/test_e2e.py` abre a página num Chromium de verdade, monta o robô de rodas pelo formulário com as três peças reais, acrescenta e remove uma peça, simula 2 s, confere os gráficos e que mover o cursor do tempo muda o gráfico e a pose mostrada, roda os vereditos e baixa o relatório. São 6 testes, que rodam com `BANCADA_E2E=1` e a página compilada; sem isso ficam pulados. O CI ganhou o job `e2e`, que ainda não rodou no GitHub.

### Divisão

- **Servidor** (`server/`, FastAPI): não tem física própria. Valida o documento, compila, simula numa thread e transmite. Um teste compara os quadros transmitidos com uma simulação direta.
- **Página** (`web/`, Vite, React, TypeScript, three.js por react-three-fiber): edita o documento do robô, manda para o servidor e desenha o que volta. Nenhuma conta física no navegador. Gráficos em SVG próprio, sem biblioteca.
- **Primeira tela** (`Start.tsx`): exemplos desenhados em 3D, criar pelo formulário ou importar. Com um robô aberto, a barra de etapas (Montagem, Ligações, Simulação, Veredito) mostra o estado de cada uma. Testes em `tests/test_e2e_percurso.py`.
- **Gerador** (`design/wheeled.py`): de poucas cotas para o robô completo, com o eixo de cada motor na linha da roda. É o "novo robô de rodas" do editor e o espaço de busca da Fase 6.

### API

| Rota | O que faz |
|---|---|
| `GET /api/parts`, `/api/projects`, `/api/projects/{nome}` | biblioteca e projetos da pasta de trabalho |
| `POST /api/import`, `/api/export` | texto YAML ou JSON para documento e de volta |
| `POST /api/template/wheeled` | robô a partir das cotas |
| `POST /api/check` | valida e devolve a cena 3D, a lista de materiais e os motores |
| `POST /api/scene` | o mesmo, sem decompor a colisão; só para desenhar (miniaturas da primeira tela) |
| `GET /api/compiling` | peça e estágio que o servidor está compilando agora |
| `GET /api/projects/{nome}/files` | nomes dos arquivos do projeto e os cenários que ele tem |
| `POST /api/verdict`, `/api/report` | os mesmos vereditos e o mesmo relatório HTML da linha de comando |
| `WS /api/simulate` | `start` com a cena, `frame` a 60 por segundo simulado (poses, tensão, correntes, velocidades, temperatura), `end` com resumo, avisos e notas |

Erros de validação voltam como lista de `{where, message}`. A simulação para quando o navegador fecha a ligação.

### O que a página faz

Abrir um exemplo, criar pelo formulário, importar e baixar YAML; vista 3D com seleção, arrastar corpo ou montagem pelo gizmo e arrastar peça da paleta para um corpo (com caminho por botão); árvore de corpos, juntas, montagens e fios; validação a cada mudança, mantendo a última cena válida esmaecida; simulação ao vivo com linha do tempo; seis gráficos com cursor único ligado à vista 3D; editor de missão, vereditos e relatório; comparação de projetos lado a lado; desfazer e refazer.

### Colaboração

Não foi construída. O que ficou pronto para ela: toda edição é uma operação sobre uma entidade nomeada (`set`, `add`, `remove`, `rename`, `load`), aplicada por um redutor puro (`web/src/state/ops.ts`), e desfazer e refazer saem do registro de operações. São essas operações que uma camada CRDT (Yjs no navegador, pycrdt no servidor) replicaria. Os fios ainda são endereçados por índice e precisariam de id estável.

### Segurança

O servidor escuta só em 127.0.0.1 e não tem autenticação. Não grava arquivo nenhum: abrir e salvar passam pelo navegador. O WebSocket recusa páginas de outra origem. Malha só por caminho relativo, sem `..`. A página não faz pedido a nenhum outro servidor (cada teste confere).

### Limites

- **Visto só em Chromium sem placa de vídeo** (WebGL por software), em 1440 e 1024 px. Não foi olhado em outro navegador nem em celular.
- **Nunca exercitado**: corpos de malha, robô de 6 rodas pela página, comando negativo, gráfico de temperatura com dados reais (o motor real não tem dados térmicos), custo em mais de uma moeda, atalhos de teclado de desfazer.
- **Arrastar um corpo move só ele**: montagens e corpos filhos ficam onde estavam.
- **Montagem nova só pela paleta**; a árvore não tem botão para isso.
- **Depois de uma edição a simulação anterior continua na tela**, marcada como de versão anterior.
- **Só o robô de rodas tem formulário.** Outros robôs entram por arquivo.
- **Sem tela para o copiloto, o otimizador, a ingestão e o firmware.**
- **A página é um arquivo JavaScript só, de 1,3 MB** (353 kB comprimido).
- **Compilar a página exige Node**; `web/dist` não vai para o repositório.

## 20. Fase 6: copiloto e design generativo

Estado: construída, aguardando sua revisão. **O critério da seção 13 não fecha inteiro**: duas das três partes passam em teste; a terceira (lote na GPU) não foi construída.

| Parte do critério | Situação |
|---|---|
| Com a resposta do Claude gravada, um pedido gera de 3 a 10 candidatos que usam só ids da biblioteca e todos validam | passa em teste (`tests/test_copilot.py`), sem rede |
| Num problema com ótimo conhecido (motor e diâmetro de roda para uma rampa), o otimizador chega ao ótimo | passa em teste (`tests/test_optimize.py`): mesmo motor e mesma velocidade da varredura exaustiva, e raio dentro de 15% da fórmula fechada |
| O resultado em lote confere com a referência em CPU | **não atendido**: a avaliação em lote na GPU (MuJoCo Warp, D1) não foi construída. Toda avaliação roda em série na CPU |

A chamada à API do Claude nunca rodou de verdade: não há credencial neste PC. Os testes cobrem o pedido (contra a assinatura do SDK instalado), a conferência da resposta e os erros.

### O que a busca avalia

Um candidato é um conjunto de genes sobre o gerador de robô de rodas (`design/wheeled.py`): escolhas (ids de motor, driver e bateria) e cotas contínuas (raio da roda, distância entre eixos, bitola, dimensões e massas do chassi e das rodas). Avaliar um candidato é gerar o robô e rodar as mesmas contas dos vereditos (`verdict/metrics.py`), cerca de 20 ms por candidato. Essas contas são os modelos analíticos de regime, conferidos contra a simulação desde a Fase 2; o vencedor do problema de teste é conferido de novo na simulação completa, com diferença abaixo de 5%.

Restrições: todo teste que a missão exige tem que passar. Objetivo: um só, escolhido pelo nome (`menor_custo`, `menor_massa`, `maior_velocidade`, `maior_autonomia`, `maior_inclinacao`, `maior_folga`). Um candidato que não passa nunca ganha de um que passa; entre os que não passam, ganha o que falta menos. Custo só entra como objetivo quando todas as peças têm preço e na mesma moeda.

### Os dois métodos (`optimize/search.py`)

- `grid`: varredura exaustiva das escolhas vezes uma grade regular das cotas. É a referência dos testes.
- `evolve`: algoritmo evolutivo (mu + lambda) com cruzamento uniforme, mutação que encolhe ao longo das gerações e torneio de dois, seguido de ajuste fino das cotas do melhor por busca em padrão (Hooke e Jeeves). Mesma semente, mesmo resultado.

Não há otimização bayesiana. O evolutivo foi o escolhido porque lida direto com a mistura de escolhas discretas e cotas contínuas e porque cada avaliação é barata.

### O problema de ótimo conhecido

Motor DC a tensão constante: `w = w0 (1 - T / Ts)`. Com `n` motores dividindo a força `F = m g sen(theta)`, cada um leva `T = F r / n`, então `v(r) = w0 r (1 - F r / (n Ts))`. A velocidade é máxima em `r* = n Ts / (2 F)`, onde vale `w0 n Ts / (4 F)`: ganha o motor de maior produto `w0 Ts`. O modelo completo tem ainda a queda de tensão da bateria e do driver e o atrito do motor, que deslocam o ótimo um pouco para baixo; por isso o teste compara com a fórmula com folga (15%) e com a varredura exaustiva de 1 mm de passo sem folga.

O mesmo teste mostra o efeito de um requisito: com objetivo de menor custo, o motor mais barato não sobe a rampa com a carga e nunca ganha; entre os que sobem, a velocidade mínima pedida decide.

### Copiloto (`copilot/`)

1. **O Claude propõe, a bancada calcula.** O modelo recebe o pedido e o catálogo (os números dos arquivos de peça) e devolve, em saída estruturada: o que entendeu, os requisitos da missão (só o que o pedido diz; o resto fica nulo), o objetivo, o que a bancada não sabe avaliar e de 3 a 10 candidatos (ids de peça e cotas). O prompt proíbe números de desempenho. Os ids são restritos, no próprio schema, aos da biblioteca.
2. **A proposta é conferida** (`parse_proposal`): quantidade de candidatos, nomes, ids existentes e da categoria certa, cotas positivas. Um id fora da biblioteca recusa a proposta inteira.
3. **Cada candidato vira um robô.** O que não fecha geometricamente fica na comparação, com o motivo, e não é avaliado.
4. **Refinamento opcional**: o otimizador ajusta raio da roda, distância entre eixos e bitola em torno do proposto (40%, 25% e 25%). Só fica se for melhor; o que mudou é listado. Peças não mudam nessa etapa.
5. **Vereditos com Monte Carlo** para todos, e conferência do ponto nominal na simulação completa (desligável).
6. **Explicação montada pelo código**, só com números dos vereditos do próprio candidato. A frase do modelo sobre cada candidato aparece à parte, rotulada como proposta.

Chamada direta pelo SDK da Anthropic, sem framework de agente: modelo `claude-opus-5-5` (troca por `BANCADA_COPILOT_MODEL`), pensamento adaptativo, esforço alto, streaming. A troca de modelo em recusa segue a mesma regra da ingestão (`BANCADA_COPILOT_FALLBACK=off` desliga). `--save-answer` grava a resposta para repetir o pedido sem chamar a API; `--recorded` a lê.

### Comandos

```
bancada copilot "um robô que sobe 15 graus com 500 g" --scenario examples/robo_4_rodas/rampa.yaml --out out/copiloto
bancada copilot "..." --scenario ... --recorded examples/copiloto/rampa_15_graus.json
bancada design optimize --spec examples/copiloto/cotas.yaml --scenario examples/robo_4_rodas/rampa.yaml \
    --mission examples/robo_4_rodas/missao.yaml --objective maior_velocidade --range "wheel_radius=30 mm:70 mm"
```

`examples/copiloto/rampa_15_graus.json` é uma proposta escrita à mão com as peças reais, para experimentar sem credencial; o próprio arquivo diz que não veio do Claude.

### Limites

- **Só robô de 4 rodas em plano ou rampa.** É o único arquétipo que tem gerador e modelos analíticos. Os vereditos supõem dois eixos: um robô de 6 rodas compila e simula, mas não recebe veredito, e o copiloto o recusa. Braço, garra, esteira, pernas, cano, lama e água vão para a lista do que não é avaliado, que aparece no resultado.
- **Sem GPU.** A busca não usa simulação em lote. Para este arquétipo não faz falta (uma busca inteira leva segundos), mas é o que vai limitar buscas que precisem da simulação completa (terreno irregular, aprendizado por reforço, Fase 7).
- **A biblioteca real tem uma peça por categoria.** Com ela o copiloto só pode variar cotas. A escolha entre peças é exercitada com peças fictícias nos testes.
- **Posição da bateria não é variável de busca**: o gerador a põe no centro do chassi.
- **A carga é posta no centro do tampo do chassi** de cada candidato; o resultado avisa.
- **O pedido e o catálogo de peças vão para a API da Anthropic**, sem passar pelo `BANCADA_DRY_RUN` (tratado como leitura, como na ingestão; a decisão é sua).
- **Requisitos saem do texto do pedido pela leitura do modelo.** Confira a linha "entendido" e a missão gravada antes de confiar no resultado.
- **A interface web não tem tela do copiloto nem do otimizador.** Os candidatos gravados em `--out` abrem no editor pelo botão de importar.

## 21. Fase 6B: oficina de peças e catálogo visual

Estado: desenho aprovado em 2026-12-19, com as decisões 6B-D1 a 6B-D7 como recomendado e três ajustes (registrados no fim da seção). Em construção: passo 1, prova de instalação. Entra antes da Fase 7. Pesquisa de licenças feita em 2026-12-19, só por leitura de página; nenhum modelo 3D foi baixado.

Motivo: hoje o robô só é montado com caixas e cilindros, e as peças da biblioteca aparecem na vista 3D como esferas coloridas. Esta fase traz o corpo real das peças, o encaixe entre elas, a ligação elétrica pino a pino e a construção de peças estruturais, tudo ligado à física e à eletrônica que já existem.

### Arsenal

O Arsenal não tem skill nem repo de CAD paramétrico. O ramo `3d-blender` é de Blender (malha, rig, render) e não se aplica ao kernel. Aplicam-se: three.js e react-three-fiber (já em uso na Fase 5), `unslop` e `design-taste-frontend` para as telas novas, `dataviz` se a vista elétrica ganhar gráfico.

### O que já existe e é reaproveitado

| Pedaço | Onde | Como entra |
|---|---|---|
| Schema de peça com regra da fonte | `parts/schema.py`, `core/quantity.py` | Os três blocos novos usam `Quantity`; nada de número solto |
| Campo `model_3d` da peça | `PartBase.model_3d` | Substituído pelo bloco `model` (migração: caminho antigo vira `model.file`) |
| Montagens e fios do robô | `robot/schema.py` (`Mount`, `Wire`) | `Mount` continua; fio ganha id e passa a ligar pinos |
| Leitura dos terminais na compilação | `robot/compile.py` (`_other_end`, `power`, `m1`, `vin`) | Passa a agrupar pinos por terminal; a física não muda |
| Redutor de operações | `web/src/state/ops.ts` | Fio endereçado por id em vez de índice (a ressalva escrita no próprio arquivo) |
| Paleta e vista 3D | `LeftColumn.tsx`, `Viewport.tsx` | Paleta ganha miniatura e busca; a esfera vira o GLB da peça |
| Bloqueio de malha fora do projeto | `server/app.py` (`_no_external_mesh`) | Mesma regra para arquivos de peça da oficina |
| Gerador de robô de rodas | `design/wheeled.py` | Os modelos paramétricos prontos seguem o mesmo padrão |

**Correção de uma premissa.** O prompt da fase diz que massa e inércia por malha e densidade já existem. Não existem por inteiro: hoje `mass` é obrigatória em todo corpo, e o MuJoCo só distribui essa massa pela forma da malha para obter a inércia. Massa a partir de densidade de material não está implementada (o erro de compilação diz isso). Esta fase implementa, pelo sólido exato e não pela malha.

### Achados da pesquisa (2026-12-19)

| Assunto | Fato | Fonte | Consequência |
|---|---|---|---|
| Modelo do motor 37D | A Pololu publica um ZIP de 7 MB com os STEP da linha 37D | pololu.com/product/4753/resources | Existe modelo de fabricante |
| Modelo do shield VNH5019 | STEP de 8 MB, válido para placas depois de dez/2014 | pololu.com/product/2507/resources | Idem |
| Licença dos modelos Pololu | **Não declarada.** Só o rodapé de copyright; não há página de termos | páginas de produto e de recursos | Sem licença, redistribuir não está autorizado. O repo guarda só o link |
| Modelos 3D do KiCad | CC-BY-SA 4.0 com exceção; a exceção vale para projetos que usam a biblioteca, não para redistribuir partes dela | kicad.org/libraries/license | Podem entrar no repo, em pasta própria, mantendo CC-BY-SA e atribuição. Não podem virar Apache |
| build123d | Apache-2.0. A 0.15.0 (um dia de vida) trocou o kernel para `nanocct`; a 0.14.0 usa `cadquery-ocp-novtk` | PyPI | Decisão 6B-D1 |
| Kernel OpenCascade | LGPL-2.1 com exceção OCCT, em qualquer das duas versões | PyPI `nanocct` | É dependência instalada, não código copiado; não é GPL nem AGPL. Cabe na D3, mas registro aqui |
| Exportadores do build123d | STEP, STL, 3MF (via lib3mf), glTF binário (GLB) | docs de import e export | Não precisa de conversor extra |
| CoACD | MIT, 1.0.14, wheels para Windows e Linux | PyPI | Decomposição convexa sobe da Fase 7 para cá |

Não verificado: se o ZIP da Pololu traz licença dentro; a profundidade do chanfro do eixo D (está só no PDF de dimensões, que não foi aberto); o 3MF no Windows; a instalação do build123d em Python 3.13 no Windows.

### 1. Peça com corpo, pontos de fixação e pinos

Três blocos opcionais em `PartBase`, todos com `Quantity` (valor, unidade, fonte, confiança):

```yaml
model:
  source_url: https://www.pololu.com/file/0J1868/37d-gearmotor-3d-models.zip
  source_member: nome-do-step-dentro-do-zip     # quando a origem é um ZIP
  license: nao_declarada                         # ou SPDX: CC-BY-SA-4.0, Apache-2.0
  redistributable: false                         # false: o arquivo nunca entra no repo
  sha256: ...                                    # preenchido no primeiro download
  frame: {xyz: [...], rpy: [...]}                # do referencial do arquivo para o da peça
mounts:
  - name: eixo
    type: eixo_d            # eixo_d | furo_d | circulo_de_furos | face
    gender: macho
    pose: {xyz: [...], rpy: [...]}
    diameter: {value: 6, unit: mm, source: {...}, confidence: datasheet}
    flat: {...}             # distância do chanfro ao lado oposto
  - name: flange
    type: circulo_de_furos
    gender: femea           # furo roscado na peça
    count: 6
    circle_diameter: {...}  # 31 mm: derivado, hexágono regular de lado 15,5 mm
    thread: M3
    max_depth: {...}        # 3 mm
pins:
  - name: M+
    terminal: power         # agrupa pinos no terminal que a compilação já lê
    role: motor             # alimentacao | terra | motor | pwm | encoder | i2c | sinal
    direction: passivo      # entrada | saida | bidirecional | passivo
    voltage: {min: {...}, max: {...}}
    required: true
```

Nomes: no documento do robô, `mounts` já significa "peça montada num corpo". Na peça, `mounts` passa a significar "pontos de fixação", como o prompt pede. Para não confundir no código, a classe da peça se chama `MountPoint` e a do robô continua `Mount`; na interface, "ponto de fixação" e "montagem".

`direction` não estava no pedido e é necessária: sem ela não há como detectar saída ligada em saída.

Teste: as 3 peças reais validam com os blocos; pino ou ponto de fixação com número sem fonte é recusado. Limite: a bateria é genérica e não tem desenho de fabricante, então seus pinos e sua caixa entram como `estimado`, com nota.

### 2. Importação de peças prontas

`bancada parts model fetch <peça>`: baixa `source_url` para `~/.bancada/models/` (fora do repo), confere ou grava o `sha256`. É leitura, mas só acontece por este comando explícito; nada baixa sozinho.

`bancada parts model <peça> --step arquivo.step`: lê o STEP com build123d, gera o GLB, mede volume e caixa envolvente e compara com as dimensões da própria peça (diâmetro 37 mm, comprimento 70 mm sem o eixo, eixo de 16 mm). Tolerância publicada no relatório do comando: 1% em comprimento; volume só é comparado quando a peça tem um volume de referência, e o do motor não tem (a Pololu não publica), então o relatório mostra o volume medido e a densidade média implícita pela massa de 205 g, sem veredito de volume. O critério do prompt ("o volume bate com o datasheet") não tem como ser atendido como escrito para esta peça; proponho o comprimento, o diâmetro e o eixo como critério, e o volume como número informado.

Como os modelos Pololu não são redistribuíveis, o GLB derivado também fica fora do repo. Duas consequências:

- **O teste com o STEP real do 37D só roda onde o arquivo foi baixado.** No CI ele é pulado; o CI testa o mesmo caminho com um STEP sintético gerado pelo build123d.
- **Corpo de reserva.** Toda peça com `mounts` e dimensões ganha um corpo gerado pela bancada a partir das próprias cotas (cilindro de 37 x 70 mm, eixo D, seis furos). É nosso, Apache-2.0, vai no repo e é o que aparece quando o modelo do fabricante não foi baixado. A interface indica qual dos dois está na tela.

### 3. Catálogo visual e encaixe

- Paleta: miniatura, busca por texto, filtro por categoria. A miniatura é renderizada no navegador a partir do GLB e guardada em cache; o servidor não ganha renderizador.
- Cena: `GET /api/parts/{id}/model.glb` devolve o modelo do fabricante, se baixado, ou o corpo de reserva.
- Encaixe: o navegador só propõe o par (ponto solto perto de ponto compatível). **A conta do encaixe é uma só, no servidor** (`robot/fit.py`, `POST /api/fit`), para não haver duas implementações divergindo. Ela devolve a pose da montagem que faz os dois referenciais coincidirem, com o eixo Z de um oposto ao do outro.
- Compatibilidade por tipo, gênero e cotas: `eixo_d` com `furo_d` de mesmo diâmetro e chanfro; `circulo_de_furos` com outro de mesma contagem, diâmetro e rosca; `face` com `face`. A folga aceita entre cotas é uma constante documentada. Incompatível devolve o motivo em texto ("eixo de 6 mm não entra em furo de 4 mm").
- O documento do robô ganha `fits` (lista de pares `montagem.ponto`). A pose continua gravada; o encaixe é conferido na validação, e pose que não bate com o encaixe declarado é erro.

Teste: para pares em poses aleatórias, o erro depois do encaixe fica abaixo de 0,01 mm e 0,01 grau.

### 4. Vista elétrica 2D

- Aba nova em SVG: cada montagem é um bloco com seus pinos; clique num pino e depois em outro cria o fio.
- **Fio passa a ligar pinos e ganha id.** Hoje o fio liga terminais (`motor.power` com `driver.m1`), e nesse nível não dá para expressar polaridade invertida. Proponho `schema_version: 2` do robô: `Wire` com `id` e pontas `montagem.pino`. Documento na versão 1 é lido e migrado (cada fio de terminal vira os fios de seus pinos, com ids `w1`, `w2`...). O exemplo `robo_4_rodas` é regravado na versão 2. A compilação agrupa os pinos por `terminal` e chega aos mesmos motores, canais e bateria de hoje. Dois testes com o exemplo `robo_4_rodas`: a migração da versão 1 (guardada como fixture) produz exatamente o documento da versão 2 do exemplo, e o modelo compilado é idêntico antes e depois.
- Checagens, uma função por erro em `robot/electrical.py`, chamadas pela validação que já roda a cada edição: tensão fora da faixa do pino; polaridade invertida na alimentação; saída ligada em saída; pino obrigatório sem ligação. Motor ligado invertido não é erro: é aviso de sentido trocado.
- O critério "gera o mesmo documento do exemplo" passa a ser contra o exemplo na versão 2.

### 5. Oficina

Arquivo da peça construída (`*.peca.yaml`), no projeto:

```yaml
name: suporte_motor
material: generico.pla
params: {espessura: 4 mm, largura: 45 mm}
features:
  - {id: base, op: esboco, plane: XY, entities: [{retangulo: {w: largura, h: 50 mm}}]}
  - {id: corpo, op: extrudar, sketch: base, distance: espessura}
  - {id: furos, op: furo, on: {face_de: corpo, direcao: +Z}, pattern: {circular: {n: 6, d: 31 mm}}, kind: passante, d: 3.2 mm}
mounts: [...]
```

- **Kernel no servidor.** `POST /api/cad/build` recebe a árvore, executa com build123d e devolve GLB, volume, massa, centro de massa, tensor de inércia e, em caso de falha, a feature que falhou. Resultado guardado em cache pela soma da árvore. O navegador só mostra.
- **Parâmetros.** Expressões com unidade avaliadas por um avaliador próprio e restrito (soma, produto, parênteses, nomes de parâmetro); nada de `eval`.
- **Esboço.** Entidades com cotas explícitas que podem citar parâmetros. Sem resolvedor de restrições (fora de escopo).
- **Seleção de arestas e faces.** É o ponto frágil de todo CAD paramétrico: se a árvore muda, "a aresta 7" deixa de ser a mesma. A oficina seleciona por regra (todas as arestas de uma feature, as paralelas a um eixo, a face voltada para uma direção), nunca por índice. Limite: não dá para filetar uma aresta escolhida solta com o mouse; a seleção por clique vira a regra mais próxima.
- **Massa e inércia** vêm das propriedades do sólido exato (integração do OpenCascade) vezes a densidade do material da biblioteca. Teste contra as fórmulas de caixa, cilindro e caixa com furo passante (inércia do furo subtraída pelo teorema dos eixos paralelos).
- **Peça por script.** Arquivo `.py` com build123d que devolve o sólido. Executar script é executar código: o servidor só roda scripts que já estão na pasta do projeto, nunca um enviado pela página. O script roda num subprocesso separado, com tempo limite dado por `BANCADA_CAD_SCRIPT_TIMEOUT` (segundos; padrão documentado no `.env.example`). Erro do script ou estouro do tempo voltam como mensagem na oficina; o servidor continua de pé. Limite: subprocesso isola falha e tempo, não é uma caixa de areia; o script tem o mesmo acesso a disco e rede do usuário.
- Corpo do robô ganha a geometria `shape: solido`, que aponta para o arquivo da peça. Os pontos de fixação da peça construída entram no encaixe do item 3.

### 6. Modelos paramétricos prontos

`design/templates/`: funções que leem os `mounts` e as cotas de uma peça da biblioteca e devolvem uma árvore da oficina: suporte do 37D (furação tirada da própria peça), cubo para eixo D, roda, placa de chassi, suporte de bateria, caixa estanque com tampa e canal de o-ring. Cada um abre na oficina.

Teste: o suporte encaixado no motor tem interseção de sólidos igual a zero. Com o STEP real, o teste roda só onde foi baixado; no CI roda contra o corpo de reserva. Limite da caixa estanque: a bancada gera a geometria do canal a partir de uma regra de compressão documentada, mas não prova estanqueidade.

### 7. Exportação

STEP, STL e 3MF. Teste: STL estanque (toda aresta em exatamente dois triângulos) e volume da malha igual ao do sólido dentro da tolerância de tesselação, que é publicada. "Orientada para impressão" é uma heurística (maior face plana para baixo, menor área em balanço) e o comando diz isso; não é otimização de resistência.

### 8. Na simulação

- `shape: solido` compila para malha no MJCF, com massa e inércia vindas do sólido (escritas explícitas, sem depender da malha).
- Colisão: o MuJoCo colide com a casca convexa de cada malha. Peça cujo volume é próximo do da sua casca convexa usa a própria malha; as outras passam por decomposição convexa (CoACD). O limiar é uma constante documentada.
- Teste de ponta a ponta com Playwright: criar o suporte na oficina, encaixar o motor, ligar motor, driver e bateria na vista elétrica, simular na rampa, ver o veredito.

### Dependências novas

Extra opcional `cad`: `build123d` e `coacd`. O núcleo, a simulação e os vereditos continuam funcionando sem ele; a oficina e a importação de STEP avisam que o extra falta.

### Ordem de construção

1. Prova de instalação: build123d e CoACD em Windows e Linux, Python 3.12 e 3.13, no CI. Se falhar em alguma combinação, paro e aviso antes de seguir.
2. Blocos da peça e dados das 3 peças (item 1).
3. Fios por pino com id, migração e checagens (item 4, parte de dados).
4. Kernel: árvore, massa e inércia, exportação (itens 5 e 7, sem tela).
5. Importação de STEP, corpo de reserva, encaixe (itens 2 e 3, sem tela).
6. Modelos prontos e colisão (itens 6 e 8).
7. Telas: catálogo, vista elétrica, oficina; teste de ponta a ponta.

### Decisões que preciso de você

| | Decisão | Recomendo |
|---|---|---|
| 6B-D1 | Versão do build123d | Fixar na 0.14.x. A 0.15.0 tem um dia e kernel novo; subir depois, com os testes analíticos como rede |
| 6B-D2 | Modelos Pololu | Guardar só o link, baixar por comando, e usar o corpo de reserva no repo. Em paralelo, você pode pedir permissão à Pololu por escrito |
| 6B-D3 | Modelos do KiCad | Não trazer nesta fase: as 3 peças não precisam. Quando precisar, pasta própria sob CC-BY-SA 4.0 |
| 6B-D4 | Fio por pino, robô na versão 2 com migração | Sim; sem isso não há checagem de polaridade |
| 6B-D5 | Critério do item 2 | Diâmetro, comprimento e eixo dentro de 1%; volume só informado |
| 6B-D6 | Peça por script roda código | Só arquivos da pasta do projeto, nunca pela página |
| 6B-D7 | Baixar agora os dois arquivos da Pololu neste PC (ZIP de 7 MB do 37D e STEP de 8 MB do shield) para medir e conferir se há licença dentro | Sim |

Aprovadas em 2026-12-19 como recomendado, com três ajustes seus: na D6, subprocesso com tempo limite por env e erro devolvido à oficina (texto do item 5); na D7, se os arquivos não trouxerem licença, fica só o link e o corpo de reserva; na D4, teste de migração da versão 1 para a 2 com o exemplo `robo_4_rodas` (texto do item 4).

### Passo 1: prova de instalação (2026-12-19)

`tests/test_cad_install.py` e o job `cad` do CI (Windows e Linux, Python 3.12 e 3.13). Não testa código da bancada; testa se o kernel faz o que a fase precisa: volume de caixa e cilindro, corte booleano, tensor de inércia de caixa com furo contra a fórmula, exportação em STEP, STL, 3MF e GLB, ida e volta de STEP, decomposição convexa de um L.

Neste PC (Windows 11, Python 3.12, build123d 0.14.0, cadquery-ocp-novtk 8.0.1.1.0, CoACD 1.0.14) os oito testes passam. Dois achados:

- **Caminho longo no Windows.** Com o ambiente virtual numa pasta de caminho longo (179 caracteres até `site-packages`), importar o kernel falha com "The filename or extension is too long": as DLLs do OpenCascade ficam com nomes de até 252 caracteres. Com o ambiente num caminho curto funciona. A oficina vai detectar esse erro e dizer o que fazer (`UV_PROJECT_ENVIRONMENT` apontando para um caminho curto).
- **A decomposição convexa sobra volume.** No L de teste, com o limiar padrão, as cascas somam cerca de 10% a mais que o sólido. Isso só afeta a colisão; massa e inércia vêm sempre do sólido exato. O limiar entra como constante documentada no item 8.

### Resultado da 6B-D7 (2026-12-19)

Os dois arquivos da Pololu foram baixados para uma pasta temporária fora do repo e lidos. **Nenhum traz licença**: o ZIP do 37D tem só nove arquivos STEP, e os cabeçalhos dos STEP (SolidWorks 2016) não têm texto de licença nem de copyright. Vale o combinado: no repo fica só o link e o corpo de reserva.

| Arquivo | sha256 | Medido | Datasheet |
|---|---|---|---|
| `37d-gearmotor-50-70-encoder.step` (dentro do ZIP `a4baf9f6...9c455`) | do ZIP | um sólido; caixa envolvente 36,88 x 41,23 x 92,10 mm; volume 60 610 mm³ | diâmetro 37 mm (diferença de 0,3%); 70 mm de corpo mais 16 mm de eixo |
| `pololu-dual-vnh5019-motor-driver-shield.step` | `6be194f3...2f9e2` | um sólido; 65,02 x 51,31 x 7,67 mm | 65,0 x 51,3 x 9,7 mm |

Leitura: os 41,23 mm do motor incluem o que sai do cilindro na traseira (encoder e terminais), e os 92,10 mm incluem eixo e ressalto da caixa; a separação entre corpo, ressalto e eixo ainda não foi medida no sólido e é o que o comando do item 2 vai fazer. A altura do shield no modelo é menor que a do datasheet; a causa provável são os conectores, não conferida. Com os 205 g do datasheet, a densidade média implícita do motor é 3,4 g/cm³, o que mostra que o sólido é maciço e não serve para inércia: a massa da peça continua vindo do datasheet.

### Passos 2 e 3: o que foi construído (2026-12-19)

O que saiu diferente do desenho acima vale mais que o desenho; os nomes abaixo são os do código.

**Peça (`parts/geometry.py`).** O bloco do modelo 3D chama-se `model_3d`, não `model`: `model` já é o nome do modelo do fabricante. Os campos novos da peça são `frame` (texto que descreve o referencial da peça; obrigatório quando há corpo ou ponto de fixação), `model_3d`, `envelope`, `mounts` e `pins`.

- `Placement` é um referencial dentro da peça: `xyz`, `axis` (o eixo Z) e `ref` (de onde sai o eixo X), com fonte e confiança. Não há quatérnio nem roll, pitch, yaw no arquivo da peça: eixo e referência são o que se lê num desenho.
- `envelope` é o corpo de reserva: caixas e cilindros (o cilindro aceita `flat`, o chanfro do eixo D). É o que a interface desenha e o que vai no repo quando o modelo do fabricante não pode ir.
- `MountPoint` tem quatro tipos: `eixo_d`, `furo_d`, `circulo_de_furos` e `face`. Não há campo de gênero: o par é dado pelo tipo (eixo com furo) e por `hole` (`roscado` com `passante`). Convenção: Z sai da peça; duas peças encaixadas têm os Z opostos e os X alinhados.
- `Pin` tem `role` (alimentação, terra, motor, pwm, encoder, i2c, sinal), `direction` (entrada, saída, bidirecional, passivo), faixa de tensão e `terminal`, que agrupa os pinos no terminal que a compilação já conhecia (`power`, `m1`, `vin`, `out`).
- As cotas do motor marcadas `medido` foram medidas no STEP do fabricante, não na peça física. As cores dos fios do encoder e as faixas de tensão dos pinos vêm da página do produto de memória e estão marcadas como não reconferidas. As três peças seguem `nao_revisado`.

**Fios (`robot/schema.py`, `robot/wiring.py`).** O documento do robô está na versão 2: cada fio tem `id` e as pontas são `montagem.pino`. Documento da versão 1 é lido sem erro: a leitura só dá os ids (`w1`, `w2`...); `expand_terminal_wires` troca cada fio de terminal pelos fios dos seus pinos (alimentação com alimentação, terra com terra, o resto na ordem). Fio de terminal continua válido, e é o que resta para peça sem bloco `pins`.

- Teste de migração pedido na 6B-D4: `tests/fixtures/robot/robo_4_rodas_v1.yaml` migrado é igual, campo a campo, ao `examples/robo_4_rodas/robo.yaml` da versão 2, e os dois compilam no mesmo modelo (mesmos motores, canais, massas, inércias e geometrias).
- Checagens, uma função e um teste por regra: `polaridade` (alimentação ligada em terra), `saida_em_saida` (duas saídas na mesma rede), `tensao` (a fonte passa do máximo de quem recebe, ou cai abaixo do mínimo de uma entrada de alimentação), `pino_obrigatorio` (pino `required` sem fio) e `ligacao` (ponta que não existe).
- **A compilação recusa robô com erro de ligação.** Antes, um motor com um só dos dois pinos ligados compilava.
- Motor acima da tensão nominal é aviso, não erro: a LiPo 3S cheia dá 12,6 V num motor de 12 V (+5%), e isso aparece nos quatro motores do exemplo.
- Limite: peça sem `pins` não é checada, e o resultado lista quais ficaram de fora. Corrente por pino ainda não é checada aqui (a checagem de corrente fica com o módulo de eletrônica da Fase 8).

**Encaixe (`robot/fit.py`).** `compatible(a, b)` diz se dois pontos encaixam e por que não; `solve` devolve a pose da peça que se move. Derivação: com W o referencial do ponto fixo no mundo e M o do ponto que se move na sua peça, a pose é W · S · M⁻¹, com S = Rz(θ) · diag(1, −1, −1).

- Critério de pronto do item 3: em 200 poses aleatórias o erro ficou abaixo de 10⁻¹² m e 10⁻⁶ rad, contra o limite de 0,01 mm e 0,01 grau; continua dentro do limite depois de passar por roll, pitch, yaw, que é como o documento do robô guarda a pose.
- Duas constantes de projeto da bancada, documentadas no código: folga máxima de 0,2 mm entre eixo e furo e diferença máxima de 0,2 mm entre dois círculos de furos.
- Não há checagem de interferência no encaixe em si; ela é feita por interseção de sólidos no item 6.

**Servidor.** `/api/parts` devolve a geometria de cada peça em SI; `/api/wiring` checa as ligações sem compilar; `/api/wiring/expand` troca fios de terminal por fios de pino; `/api/fit` resolve um encaixe ou devolve o motivo.

### Passos 4 a 8: o que foi construído (2026-12-19)

| Item | Critério de pronto | Situação |
|---|---|---|
| 1. Corpo, fixação e pinos | 3 peças validam; peça sem fonte recusada | passa em teste |
| 2. Importação de STEP | STEP do 37D gera GLB; dimensões dentro de 1% | passa com o STEP real neste PC; no CI, STEP sintético |
| 3. Catálogo e encaixe | erro abaixo de 0,01 mm e 0,01 grau | passa (erro abaixo de 1e-12 m) |
| 4. Vista elétrica | ligar pela vista gera o documento do `robo_4_rodas`; teste por erro | passa no navegador (Chromium) |
| 5. Oficina | caixa, cilindro e furo batem com a fórmula; mudar parâmetro refaz | kernel passa; tela no navegador conferida pelo e2e do item 8 |
| 6. Modelos prontos | suporte encaixa no 37D com interseção zero | passa contra o corpo de reserva; contra o STEP real só onde o arquivo foi baixado |
| 7. Exportação | STL estanque com o volume do sólido | passa |
| 8. Tudo na simulação | e2e ponta a ponta | ver o relatório da tela da oficina |

- `robot/solid.py`: corpo sólido com massa e inércia do sólido exato; colisão pelo fecho convexo, ou por decomposição convexa (CoACD) quando o fecho enche menos de 90% do volume. Cache por documento e material: o Monte Carlo e o servidor recompilam o mesmo robô muitas vezes.
- `cad/templates.py`: suporte do 37D, cubo para eixo D, roda, placa de chassi, berço de bateria e caixa com canal de o-ring. O eixo do 37D tem chanfro só nos últimos 12 mm (`flat_length`); cubo e roda abrem a boca do furo redonda no trecho junto ao ressalto.
- `examples/robo_4_rodas_oficina`: chassi como placa da oficina, mesmas massas; inclinação máxima e vereditos iguais aos do `robo_4_rodas` dentro de 1%, menos tombamento e patinagem (até 4%), porque a placa sobe o centro de massa 3,8 mm. `robo_completo.yaml` traz suportes e cubos; a primeira compilação leva cerca de 1 min (decomposição convexa) e as seguintes menos de 1 s, porque as cascas ficam em disco (`BANCADA_HULL_CACHE_DIR`); os vereditos não foram rodados nele.
- Material `generico.pla`: densidade e módulo da ficha Ingeo 4043D (barra injetada), `estimado`, `nao_revisado`. Peça impressa é menos rígida: há fabricante que declara de 2,3 a 2,4 GPa em corpo impresso, contra 3,6 GPa da ficha. Com massa explícita no corpo, a densidade só distribui a inércia.
- Cena 3D: tapete de medida em mm, ângulo da rampa cotado, rastro com distância, materiais só visuais. O modelo do fabricante aparece quando baixado (`GET /api/parts/{id}/model.glb`); sem ele, o corpo de reserva.

## 22. Fase 7: mundos, fluidos, lote na GPU, controle, aprendizado e dados sintéticos

| Critério | Situação |
|---|---|
| Empuxo contra Arquimedes | passa (linha d'água dentro de 0,01 mm; momento metacêntrico 0,025%) |
| Velocidade terminal contra arrasto analítico | passa (0,01% em regime; 0,5% no transitório) |
| Máscaras e caixas contra a geometria | passa neste PC (1 px por aresta) e no CI (job `render`, EGL). Com a mesma semente, os rótulos são idênticos byte a byte; o RGB pode variar 1 nível em poucos pixels, por conta da GPU |
| Lote na GPU contra a CPU (pendente da Fase 6) | passa: 1e-4 nas séries, 2e-4 na distância; com escorregamento só as integrais conferem |
| Política treinada supera o controlador clássico | supera o PID de velocidade ajustado (-12% de energia, intervalos separados); perde por 4,6 J para um limitador de tensão clássico com a mesma observação. **Decisão do dono.** |

- `scenario/worlds.py` gera o chão de cada mundo (arena, degraus, terreno, cano, água, vento, areia, lama, varredura); plano e rampa geram o mesmo MJCF de antes. `physics/fluid.py` aplica empuxo e arrasto a cada passo em `sim/run.py`.
- Areia e lama são aproximações (`world_approximate` no relatório). O afundamento só vale parado e não depende de massa nem de pressão. O cano é um polígono de placas: rolamento ao longo do eixo conferido, movimento lateral não.
- Coeficientes de arrasto conferidos em 2026-12-24 (Hoerner p. 3-17 em reprodução do MIT; NACA TN 2960). São valores de forma, não medidos no corpo; a roda, cilindro curto, sai superestimada.
- Fora de plano e rampa, os vereditos que usam os modelos de piso saem não avaliados; custo e peso valem. Robô sem rodas (braço, quadrúpede) também: os vereditos de veículo saem não avaliados.
- `physics/batch.py`: MuJoCo Warp (extra `gpu`), até 4,7 milhões de passos por segundo com 4096 mundos na RTX 5060.
- `control/`: PID com anti-windup, pure pursuit, cinemática inversa por mínimos quadrados amortecidos, LQR.
- `learn/`: ambiente de subida, CEM, câmeras com intrínsecos da peça, dados sintéticos em COCO com máscaras, caixas e profundidade.
- Exemplos: `crawler_tubulacao` (esteiras aproximadas por rodas, sem câmera), `braco_de_mesa` (ponta a 0,13 mm do alvo), `quadrupede` (em pé por PID). O motor 37D substitui servos que a biblioteca não tem. `tests/test_motor_mounting.py` confere, em cada exemplo, que o eixo do motor está na linha da junta e que os corpos dos motores não se atravessam.
- **Pose e massa da peça montada:** a pose é a da origem da peça (no motor, a face da flange); a massa vai para o centro do corpo de reserva, supondo densidade uniforme. A inércia própria da peça não entra. O programa ainda não avisa quando duas peças se atravessam: só o teste dos exemplos confere, e só entre motores.

## 23. Fase 8: eletrônica e estrutura

| Critério | Situação |
|---|---|
| Divisor e filtro RC no ngspice contra a fórmula | escrito; roda só no CI (job `circuit`), sem ngspice neste PC |
| Ponte H no ngspice contra o módulo 4 | idem |
| Viga em balanço contra a teoria de vigas | passa (flecha -0,34%, tensão +0,76%, tolerância 2%) |
| Netlist do KiCad importada; esquema gerado abre no `kicad-cli` | netlist passa; `.kicad_sch` gerado e conferido por releitura; abrir no `kicad-cli` só no CI (job `kicad`) |

- `circuit/`: ponte própria para o ngspice, leitura de netlist do KiCad, checagens, geração de netlist e de esquema (`.kicad_sch` no formato do KiCad 7, que as versões 8 a 10 abrem).
- `structure/`: elementos finitos com scikit-fem e malha por pytetwild (`<0.3`, para não puxar vtk). O tetgen foi descartado porque o binário é AGPL. Peça impressa sempre sai `nao_validado`: não há ensaio de orientação e preenchimento.

## 24. Fase 9: da tela para a bancada e gêmeo digital

| Critério | Situação |
|---|---|
| STL e 3MF estanques com o volume do sólido | STL passa (placa do exemplo: erro de volume 9e-7); 3MF sai do mesmo sólido, sem conferência própria |
| Calibração recupera parâmetros alterados e reduz o erro | passa com telemetria sintética (atrito, resistência interna e inércia do rotor dentro de 0,36%, tolerância 3%) |

- `bancada twin compare|calibrate` e `bancada deliver [--with-parts]`: lista de compras, manual, firmware empacotado e peças da oficina em STEP, STL e 3MF orientados.
- `server/live.py`: WebSocket `/api/twin` com real e simulado lado a lado; com `BANCADA_DRY_RUN` no padrão não abre porta nem rede.
- O firmware emite o quadro 0x83 quando o PC pede; corrente e IMU não existem na HAL, então a calibração ao vivo fica sem corrente.
- Nada foi conferido com robô físico: a calibração é simulação contra simulação, então o erro do próprio modelo não aparece.

## 25. O programa em janela própria

`bancada app [pasta]` (extra `desktop`) abre as telas da seção 19 numa janela nativa com o pywebview (BSD-3), que no Windows usa o WebView2 do sistema. O cálculo continua no mesmo processo Python; o modo navegador (`bancada serve`) não mudou e é o que os testes usam.

- **Quem grava arquivo.** Só `desktop/projects.py`. O servidor web continua sem gravar nada, e a página nunca manda um caminho: a pasta é escolhida na janela do sistema, e a página recebe um nome.
- **Salvar.** Regrava só o arquivo cujo conteúdo mudou, guarda a versão anterior em `.bak` e recusa se o arquivo mudou no disco depois de aberto (a tela pergunta). Os comentários do YAML não sobrevivem ao salvar; ficam no `.bak`. Exemplo aberto é sempre salvo como cópia, com as malhas que ele usa.
- **Rascunho.** O trabalho não salvo vai para `~/.bancada/rascunho.json` (ou `BANCADA_STATE_DIR`) e é oferecido na abertura seguinte.
- **Verificação.** A página é testada no Chromium com a ponte de verdade (`tests/test_e2e_desktop.py`). A janela nativa tem um teste que só roda com `BANCADA_DESKTOP=1`: passou no Windows 11, com a cena na RTX 5060. **No Linux a janela nunca foi aberta**, e o motor de navegador lá é outro (WebKitGTK).

Falta: tarefas longas em segundo plano, painel do ESP32 e do gêmeo digital, instalador.

## 26. Multidão: o Monte Carlo com a simulação completa

Mil cópias do robô, cada uma com as tolerâncias das peças e o atrito sorteados (`verdict/sampling.py`), sobem a mesma rampa ao mesmo tempo na GPU, ao vivo na tela. `verdict/crowd.py` prepara, corre e classifica; `server/crowd.py` transmite (WebSocket `/api/crowd`, quadros binários).

Os vereditos da seção 16 sorteiam sobre os modelos de regime, porque a simulação completa era lenta demais. Aqui o sorteio passa pela simulação completa, e os dois caminhos se conferem **cópia a cópia**.

| Conferência (`robo_4_rodas`, 6 s, meta de 1 m) | Resultado |
|---|---|
| 256 cópias a 33° e 256 a 40°, simulação contra conta analítica | concordam em todas |
| 1024 cópias a 33° | concordam em mais de 99% (99,1% e 99,5% em duas corridas) |
| Limite de atrito contra a tangente da inclinação | passa em teste, fora de uma faixa de 2% em torno do limite |
| Cópia nominal contra a simulação de referência | distância dentro de 0,5% |

- **Desempenho medido na RTX 5060:** 1024 cópias preparam em 4,5 s e 6 s de corrida levam 6,2 s. O preparo custava 49 ms por cópia e caiu para cerca de 5 ms guardando as conversões de unidade já feitas (`core/units.to_si`); nenhum número muda.
- **Desfechos:** chegou, patinou (rodas girando sem avançar), tombou (mais de 60° da normal), sem força (rodas paradas ou empurradas para trás), desligou (subtensão do driver), lento (subia, mas não deu tempo). Entre chegar e tombar vale o que acontece primeiro; "desligou" só aparece em quem não chegou nem tombou.
- **O que decidiu:** correlação ao quadrado entre o fator sorteado e ter chegado, só acima do que o acaso daria (0,1% de chance de uma causa falsa, somando todos os parâmetros). Não separa parâmetros que agem juntos.
- **Recusas:** roda que empurra para trás com comando positivo (o robô andaria para trás e sairia como "patinou"), base fixa, rodas de raios diferentes, corrida de menos de 1,5 s. Se a conta analítica discordar da simulação em mais de 10% das cópias, a curva por inclinação some da tela.
- **Limites:** as cópias não se tocam, lado a lado só na tela. Os quatro motores de uma cópia recebem o mesmo fator. Só piso plano e rampa, robô de rodas de mesmo raio. O comando sobe em 1 s, mais rápido que o ensaio quase estático da seção 15, então perto do limite de tombamento a simulação pode tombar antes da conta. Sem GPU roda em CPU, bem mais devagar.
- **Repetição:** o sorteio é idêntico com a mesma semente, mas a física na GPU é em precisão simples e paralela. Entre duas corridas iguais, algumas cópias no limite trocaram de desfecho (a 40°, 227 patinaram e 6 tombaram numa, 223 e 10 na outra; as que chegaram foram as mesmas 20 em número).

## 27. Robôs de inspeção: hélice, esteira e desenho por corpo

O alvo e a distância até ele estão em [INSPECAO.md](INSPECAO.md). Os exemplos são `examples/crawler_inspecao` (cano drenado) e `examples/nadador_inspecao` (cano cheio).

### Hélice

`Body.propeller` põe empuxo e torque de hélice num corpo que gira (`physics/propeller.py`): curvas KT e KQ em reta pelo avanço, aplicadas junto com empuxo de Arquimedes e arrasto. Os coeficientes do nadador foram lidos num gráfico da série B de Wageningen e entram como `estimado`. Em regime o nadador bate com a conta dentro de 1% na velocidade.

### Esteira

`Robot.tracks` liga duas rodas do mesmo lado por uma cinta (`robot/tracks.py`). O MuJoCo não tem cinta: o trecho de baixo vira uma fila de roletes virtuais entre as duas rodas, e todas as juntas da esteira giram presas umas às outras. O raio da roda no documento é o da face de fora da borracha.

| Conferência (`tests/test_tracks.py`) | Conta | Tolerância do teste |
|---|---|---|
| Velocidade em reta | ω r | 1% |
| Rampa máxima com motor só atrás | tan(α) = μ, porque a cinta traciona com o peso inteiro | 3% |
| Giro no lugar e força por esteira, a 20% de potência | pressão uniforme e atrito de Coulomb (`analytic/track.py`) | 4% |
| O mesmo com outra massa, atrito e medidas | idem | 4% no giro, 6% na força |
| O mesmo a 90% de potência | idem | 8% no giro, 17% na força |
| Inércia da cinta | m r² na roda | 1% |
| Atrito interno e resistência ao rolamento do terreno | torque a mais no motor | 5% e 3% |

- **O contato precisou de ajuste próprio.** Com os valores de fábrica do MuJoCo o robô de esteiras trepidava ao girar no lugar, com giro 30% lento e força 43% maior. Causa: no contato macio, a velocidade de escorregamento entra também na força normal, e o apoio que escorrega mais rouba carga dos vizinhos. A esteira usa amortecimento de atrito menor e apoio mais macio, só nos contatos dela. O valor foi escolhido olhando giro, robô parado na rampa e arrancada ao mesmo tempo, e conferido depois em casos fora do ajuste.
- **O mesmo efeito existe nas rodas comuns, menor.** Um robô de 4 rodas girando no lugar sai 6 a 8% mais lento que a conta de quatro apoios. Reta e rampa não são afetadas. Não foi corrigido, para não mudar os números já validados.
- **Não modelado:** garras da borracha em solo mole, folga e tensão da cinta, cinta saindo da roda dentada. Sem `friction_torque` informado, a simulação avisa que velocidade e corrente saem otimistas.
- **Vereditos:** saem "sem veredito", porque a conta de veículo supõe dois eixos de rodas.

### Desenho por corpo

`Body.visual` aponta um GLB do projeto que só a tela lê. A física continua nas formas simples, com teste que compara as duas simulações número a número. A tela lista o que é só desenho e tem um botão para ver as formas da física.

### Visão no cano

`bancada visao limites` calcula, só pela geometria da câmera, a menor rachadura visível e a velocidade máxima sem borrar. `bancada visao demo` (extra `vision`) gera um cano sintético com defeitos e marca o que o detector acha (`vision/`). O detector é clássico, sem rede neural: desenrola a parede do cano e procura linha escura fina e mancha escura de borda nítida.

Medido uma vez, com os limiares congelados, em 230 quadros sintéticos de uma semente que não serviu de ajuste:

| Medida | Resultado |
|---|---|
| Rachadura de 0,1 a 0,2 mm | 29 de 30 achadas |
| Rachadura de 0,2 a 3 mm | 90 de 90 achadas |
| Rachadura abaixo de 0,05 mm | nenhuma de 30 |
| Rachadura marcada que não existe | 2 em 156 |
| Mancha de vazamento | 90 de 90 achadas, nenhuma falsa |
| Cano limpo | nenhum alarme em 10 m |

**Isso não vale para cano real.** A imagem sintética não tem desfoque, borrão, distorção de lente, compressão nem água turva. Para escolher câmera vale a conta de `limites`, mais exigente: a 227 mm da parede, 0,49 mm ao longo do cano e 0,73 mm em volta dele. Rachadura com menos de 25 mm não é reportada, rachadura ramificada pode sair em dois pedaços, e depósito ou pintura de borda nítida deve dar alarme falso.

### Lote na GPU

`BatchSim` e a Multidão recusam robô com hélice ou esteira e cenário com água ou vento. Antes, água e vento eram ignorados sem aviso.
