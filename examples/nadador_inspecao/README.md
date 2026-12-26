# Nadador de inspeção

Robô que percorre um cano de 300 mm cheio de água, para filmar rachaduras e vazamentos. Duas hélices contrarrotativas, dois motores Pololu 37D, um driver duplo e uma bateria 3S.

Arquivos: `robo.yaml`, `cano.yaml` (o cenário) e `missao.yaml`.

## Flutuabilidade

| Corpo | Volume |
|---|---|
| Casco, 120 mm de diâmetro e 240 mm de comprimento | 2714,34 cm³ |
| Quilha de aço, 110 x 40 x 12 mm | 52,80 cm³ |
| Dois cubos de hélice, 16 x 16 mm | 6,43 cm³ |
| Total | 2773,57 cm³ |

A 998 kg/m³, a água deslocada pesa 2768,02 g. Motores (410 g), bateria (166 g), driver (18 g), quilha (414,5 g) e cubos (20 g) somam 1028,5 g. O casco com lastro interno fica com o resto: 1739,52 g. O teste aceita diferença de até 0,01% entre peso e empuxo. No robô real, ajuste o lastro na água: 1 g de sobra já faz o robô subir ou descer, porque não há controle de profundidade.

A quilha põe o centro de massa cerca de 1 cm abaixo do centro de empuxo, para o robô não rolar. A posição dela em x (74,93 mm) alinha os dois centros e zera a arfagem parado.

## Hélice

Diâmetro de 80 mm. K_T e K_Q saem do gráfico da série B de Wageningen (5 pás, área 0,75, P/D 1,0) no [material do MIT 2.611, p. 2](https://ocw.mit.edu/courses/2-611-marine-power-and-propulsion-fall-2006/b921c150102f7aaad1edb11b826e119d_03kt_kq_design.pdf): K_T = 0,468 e K_Q = 0,069 com avanço zero, chegando a zero em J = 1,06 e J = 1,13. São leituras de gráfico, marcadas como estimativa.

- A bancada usa uma reta entre esses pontos. A curva fica acima dela: em J = 0,64 a reta dá K_T = 0,185 e o gráfico, 0,22.
- O material usa regressão para Reynolds de 2 milhões. Esta hélice, pequena e lenta, trabalha muito abaixo disso.

## Velocidade

Com ciclo de trabalho de 100% e bateria cheia, a simulação chega a 0,18 m/s, com 0,25 A na bateria (só os motores, sem câmera nem computador). O teste compara com a conta feita à mão (empuxo das hélices igual ao arrasto, com a reta do motor), com tolerância de 2%. Isso confere a conta, não o robô: o arrasto do casco (0,85) é estimativa sem ensaio.

## Câmera

Pose prevista no referencial do robô: `xyz: [105 mm, 0 mm, 89 mm]`, `rpy: [90 deg, 0 deg, 90 deg]`. A lente aponta para a frente (+x), no eixo do cano, atrás de uma janela transparente no nariz.

A `raspberrypi.camera-module-3-wide` existe na biblioteca, mas não está montada: ela exige 3,3 V, e a biblioteca não tem o computador que a alimenta. Ao montar, tire 4 g do lastro do casco.

## O que falta para ser um robô de verdade

- **Motores não são estanques.** Precisam de casco selado e de um retentor em cada eixo. O atrito do retentor não entra na conta.
- **Sem massa adicionada.** A aceleração sai maior que a real; a velocidade em regime não depende disso.
- **Sem efeito de parede.** O cano aumenta o arrasto e muda a hélice, e nada disso é calculado.
- **Sem amortecimento de rotação.** Balanços pequenos de arfagem não morrem na simulação.
- **Água parada**, sem controle de rumo nem de profundidade.
- Os vereditos usam modelo de piso seco e não valem dentro do cano.
