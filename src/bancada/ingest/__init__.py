"""Ingestao de datasheets: de um PDF para um arquivo de peca nao revisado.

    pdf.py      le o PDF: texto, palavras com posicao e tracados vetoriais
    extract.py  pede a um extrator (o Claude, pela API) valor, unidade, pagina e citacao
    verify.py   confere, sem modelo nenhum, se cada numero esta na pagina citada
    curves.py   digitaliza curvas desenhadas em vetor, calibrando pelos eixos
    draft.py    monta o arquivo da peca, sempre `nao_revisado`, e o relatorio
    bench.py    mede o acerto da ingestao contra pecas ja aprovadas

O extrator propoe; quem decide o que entra e a conferencia. Um numero que nao
aparece na pagina citada nao entra no arquivo, e o relatorio diz por que.
"""


class IngestError(RuntimeError):
    """Falha da ingestao com mensagem para quem esta usando o comando."""
