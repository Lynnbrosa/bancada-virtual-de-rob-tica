# Biblioteca de peças

Um arquivo YAML por peça, validado por `bancada parts validate`.

Peça real só entra com o modelo exato confirmado e cada valor apontando para a
página do datasheet. Toda peça nasce `nao_revisado` e só uma pessoa aprova. Os
formatos das 27 categorias estão em `src/bancada/parts/`.

Hoje: o motor, o driver e a bateria da Fase 1, nenhum aprovado.

## Como uma peça entra

1. À mão: `bancada parts template <categoria>` gera o arquivo em branco.
   Ou pelo datasheet: `bancada ingest datasheet <pdf> --category <categoria> --url <URL>`
   gera um rascunho em `rascunhos/`, fora desta pasta.
2. Revisar: `bancada parts review <arquivo> --pdf <pdf>` mostra cada valor, a
   página citada e se o número está mesmo nela.
3. Aprovar: `bancada parts approve <arquivo> --reviewer "Seu Nome" --pdf <pdf> --to parts/<pasta>`
   assina e move para cá. Peça aprovada sem assinatura não valida.

`bancada parts coverage` mostra quantas peças aprovadas há por categoria.
