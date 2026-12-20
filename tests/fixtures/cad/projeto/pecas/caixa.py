"""Script de peca ficticio para os testes: uma caixa com as cotas dos parametros
(em mm, como o build123d trabalha)."""

import build123d as bd


def build(params):
    return bd.Box(params["largura"], params["profundidade"], params["altura"])
