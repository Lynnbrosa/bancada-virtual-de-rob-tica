# Crawler de inspeção de tubulação

Robô de inspeção dentro de um cano de 400 mm alagado, com lama no fundo.

Arquivos: `robo.yaml` (o crawler), `cano.yaml` (o cenário) e `missao.yaml`.

## O que é aproximação

- **Esteiras:** o simulador não tem esteira. Cada esteira está aproximada por duas rodas acionadas do mesmo lado. Tração e consumo são os de um robô de 4 rodas.
- **Câmera:** ficou de fora. A biblioteca não tem peça real da categoria câmera; a massa e o consumo dela não entram.
- **Lama:** atrito imposto pela parede e resistência ao rolamento por braço de alavanca, na parede toda. Não foi validado contra ensaio, e a simulação sai com o aviso `world_approximate`.
- **Água:** empuxo de Arquimedes e arrasto por forma. Sem massa adicionada.
- **Cano:** polígono de 32 placas. O movimento lateral sobre a parede não reproduz o de um cano redondo.
- **Números do cenário:** atrito, resistência ao rolamento e densidade são estimativas, não medidas.

## Vereditos

A simulação (`sim/run.py`) roda neste cenário com cano, água e lama.

Os vereditos ainda não. O módulo de vereditos calcula velocidade, autonomia e picos elétricos com o modelo analítico de piso plano e seco: ele não vê o cano, a água nem a lama. Enquanto isso não for corrigido, um "passa" de velocidade ou de autonomia neste exemplo vale para piso plano, não para o cano, e deve ser lido como sem veredito. Inclinação máxima e a conferência na simulação só existem para rampa e saem como não avaliadas.
