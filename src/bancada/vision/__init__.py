"""Visao do robo de cano: cena sintetica, detector classico, limites e avaliacao.

A camera ve a rachadura e a mancha, nao a vazao: vazamento em rede pressurizada costuma
exigir tambem sensor acustico ou de pressao. A mancha que escorre so existe em cano
drenado.

Numeros medidos em 2026-12-25 com `evaluate.evaluate` na semente 200, uma vez so, com os
limiares de `DetectorParams` ajustados na semente 100 por `evaluate.tune`. Cano de 300 mm,
Camera Module 3 Wide a 2304 x 1296, parede entre 240 e 440 mm da camera. 180 quadros com
uma rachadura (30 por faixa; metade tambem com mancha) e 50 limpos (metade com junta).

    largura (mm)   achadas   recall   Wilson 95%      erro abs. da largura, mediano / p90
    0,02 a 0,05     0 / 30    0,00    0,00 a 0,11     -
    0,05 a 0,10     9 / 30    0,30    0,17 a 0,48     0,05 / 0,09 mm
    0,10 a 0,20    29 / 30    0,97    0,83 a 0,99     0,05 / 0,10 mm
    0,20 a 0,40    30 / 30    1,00    0,89 a 1,00     0,04 / 0,09 mm
    0,40 a 0,80    30 / 30    1,00    0,89 a 1,00     0,04 / 0,07 mm
    0,80 a 3,00    30 / 30    1,00    0,89 a 1,00     0,06 / 0,27 mm

    rachadura: 154 deteccoes certas, 2 falsas (as 2 em quadros com defeito)
    mancha: 90 / 90 achadas (Wilson 0,96 a 1,00), nenhuma falsa
    cano limpo: 0 alarmes em 10 m, ou seja, menos de 0,3 por metro com 95% (regra de tres)

ISTO NAO E DESEMPENHO EM CANO REAL. Ajuste e medida usam o mesmo gerador de cenas, com
textura, ruido e contraste escolhidos em pipe_scene.py. A imagem nao tem desfoque, borrao
de movimento, distorcao da lente nem compressao, por isso o detector acha rachadura mais
fina que o pixel; para comprar camera, use a conta de limits.py (2 pixels na largura). As
rachaduras da cena tem de 70 a 130 mm; as menores que `min_length` nao sao reportadas.
"""
