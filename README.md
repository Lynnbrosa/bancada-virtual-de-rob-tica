# bancada

Bancada virtual de robótica: o lugar onde se cria um robô do zero e se sabe,
antes de gastar um real, se ele funciona. Nome provisório.

Estado: Fase 0 (arquitetura, schemas, CI). Nada simula ainda.
Leia [ARCHITECTURE.md](ARCHITECTURE.md).

## Rodar

```
uv sync --extra dev
uv run pytest
uv run bancada parts validate tests/fixtures/parts
```

## A regra

Cada número que o software mostra vem de uma peça com fonte, de uma física
testada contra caso analítico ou de um teste real calibrado.
