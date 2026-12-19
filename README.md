# bancada

Bancada virtual de robótica: o lugar onde se cria um robô do zero e se sabe,
antes de gastar um real, se ele funciona. Nome provisório.

Estado: Fase 2. Simula um robô de rodas numa rampa, com motor, driver e bateria
acoplados à física, e dá vereditos de uma missão (locomoção, estabilidade, energia,
térmico, elétrico, custo e peso) com Monte Carlo sobre as tolerâncias das peças e
relatório HTML.

## Rodar

```
uv sync --extra dev
uv run pytest
uv run bancada parts validate parts
uv run bancada incline examples/robo_4_rodas/robo.yaml examples/robo_4_rodas/rampa.yaml
uv run bancada verdict examples/robo_4_rodas/robo.yaml examples/robo_4_rodas/rampa.yaml examples/robo_4_rodas/missao.yaml
```

## A regra

Cada número que o software mostra vem de uma peça com fonte, de uma física
testada contra caso analítico ou de um teste real calibrado.
