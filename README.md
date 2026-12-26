# bancada

Bancada virtual de robótica: o lugar onde se cria um robô do zero e se sabe,
antes de gastar um real, se ele funciona. Nome provisório.

Estado: Fase 6. Simula um robô de rodas numa rampa, com motor, driver e bateria
acoplados à física; dá vereditos de uma missão com Monte Carlo e relatório HTML; e
roda o firmware de controle (C++) dentro da simulação, o mesmo código que compila
para o ESP32-S3. Tem interface web local com editor 3D e simulação ao vivo, um
otimizador de peças e cotas e um copiloto que transforma um pedido em texto em
projetos candidatos comparados. O ensaio com a placa de verdade ainda não foi
feito, a chamada à API do Claude ainda não rodou (falta credencial) e a busca
roda só na CPU.

## Rodar

```
uv sync --extra dev
uv run pytest
uv run bancada parts validate parts
uv run bancada incline examples/robo_4_rodas/robo.yaml examples/robo_4_rodas/rampa.yaml
uv run bancada verdict examples/robo_4_rodas/robo.yaml examples/robo_4_rodas/rampa.yaml examples/robo_4_rodas/missao.yaml
uv run bancada firmware step examples/robo_4_rodas/robo.yaml examples/robo_4_rodas/controle.yaml
uv run bancada parts coverage parts
uv run bancada parts template servo
uv run bancada ingest datasheet datasheet.pdf --category dc_gearmotor --url https://exemplo.com/datasheet.pdf
uv run bancada design optimize --spec examples/copiloto/cotas.yaml --scenario examples/robo_4_rodas/rampa.yaml --mission examples/robo_4_rodas/missao.yaml --objective maior_velocidade --range "wheel_radius=30 mm:70 mm"
uv run bancada copilot "um robô que sobe 15 graus com 500 g, o mais leve possível" --scenario examples/robo_4_rodas/rampa.yaml --recorded examples/copiloto/rampa_15_graus.json
```

Interface web (precisa do Node 20 ou mais novo para compilar a página, uma vez):

```
cd web && npm ci && npm run build && cd ..
uv run bancada serve
```

Abre em http://127.0.0.1:8000. O servidor só atende a própria máquina e não grava
arquivos: abrir e salvar passam pelo navegador. Detalhes em `web/README.md`.

Como programa, em janela própria (com a página já compilada pelo passo acima):

```
uv sync --extra desktop --extra cad --extra gpu
uv run bancada app
uv run bancada app --atalho
```

O último comando cria o atalho "Bancada", que abre o programa sem terminal: na área de
trabalho no Windows, no menu de aplicativos no Linux. No programa, abrir e salvar usam uma
pasta de projeto (`robo.yaml`, `rampa.yaml` e `missao.yaml`), e a versão anterior de cada
arquivo regravado fica em `.bak`. O que não foi salvo vira rascunho e é oferecido na próxima
vez. Recentes, rascunho e `erro.log` ficam em `~/.bancada` (ou em `BANCADA_STATE_DIR`).

No Windows, deixe o projeto numa pasta de caminho curto (por exemplo `C:\bancada`): numa pasta
de caminho longo o kernel da Oficina não carrega. Crie o atalho depois de escolher a pasta.

Na aba **Multidão**, mil cópias do robô sobem a mesma rampa ao mesmo tempo, cada uma com as
tolerâncias das peças sorteadas, com a física calculada na placa de vídeo (extra `gpu`; sem
ele roda em CPU, com menos cópias em tempo razoável).

## A regra

Cada número que o software mostra vem de uma peça com fonte, de uma física
testada contra caso analítico ou de um teste real calibrado.
