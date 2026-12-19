# Biblioteca de peças

Um arquivo YAML por peça, validado por `bancada parts validate`.

Peça real só entra com o modelo exato confirmado e cada valor apontando para a
página do datasheet. Toda peça nasce `nao_revisado` e só um humano aprova. O
formato está em `src/bancada/parts/schema.py`.

Hoje: o motor, o driver e a bateria da Fase 1.
