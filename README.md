# bancada

Bancada virtual de robótica: o lugar onde se cria um robô do zero e se sabe,
antes de gastar um real, se ele funciona. Nome provisório.

Estado: Fase 4. Simula um robô de rodas numa rampa, com motor, driver e bateria
acoplados à física; dá vereditos de uma missão com Monte Carlo e relatório HTML; e
roda o firmware de controle (C++) dentro da simulação, o mesmo código que compila
para o ESP32-S3. O ensaio com a placa de verdade ainda não foi feito.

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
```

## A regra

Cada número que o software mostra vem de uma peça com fonte, de uma física
testada contra caso analítico ou de um teste real calibrado.
