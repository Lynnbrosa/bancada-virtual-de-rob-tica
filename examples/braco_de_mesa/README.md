# Braço robótico de mesa

Braço de 3 juntas acionadas (giro da coluna, ombro e cotovelo) com a base presa à mesa. Leva a ponta, com 100 g de carga, a um alvo no espaço.

Arquivos: `robo.yaml` (o braço), `mesa.yaml` (o cenário), `missao.yaml` (orçamento e massa máxima) e `simular.py` (o roteiro da simulação). O controle de juntas usado aqui e no quadrúpede está em `../controle_de_juntas.py`.

```
uv run --no-sync python examples/braco_de_mesa/simular.py
uv run --no-sync bancada verdict examples/braco_de_mesa/robo.yaml examples/braco_de_mesa/mesa.yaml examples/braco_de_mesa/missao.yaml --no-sim
```

## Peças

Só peças reais da biblioteca: 3 motorredutores Pololu 37D 12 V 50:1 com encoder, 2 drivers Pololu Dual VNH5019 (um canal sobra) e 1 bateria LiPo 3S.

- **O motor é um substituto pesado.** A biblioteca não tem servo nem atuador de junta. Cada junta usa o Pololu 37D, de 205 g. O motor do cotovelo viaja na ponta do braço e responde por 38% do torque no ombro com o braço esticado.
- **Ficaram de fora, por não existirem na biblioteca:** servo, garra, sensor de fim de curso, microcontrolador e regulador. A carga de 100 g entra como massa presa ao antebraço, sem garra.
- **Estrutura:** cotas e massas da base, da coluna e dos elos são escolhas de projeto. Nada foi fabricado.

## Alcance e carga

- Elos de 200 mm: a ponta chega a 400 mm do eixo do ombro, que fica 110 mm acima do tampo.
- Carga na ponta: 100 g.
- Massa total: 1,467 kg (0,650 kg de estrutura, com a carga, e 0,817 kg de peças).
- Braço esticado na horizontal: 1,06 N·m no ombro. Passa do torque de carga contínua do motor (0,98 N·m) e fica abaixo do torque de motor travado (2,06 N·m). O braço segura a carga no alcance máximo, mas não deve ficar parado ali.

## O que a simulação mostra

O alvo do exemplo é a ponta em (220, 120, 180) mm, a 0,26 m do ombro.

1. A cinemática inversa (`control/ik.py`) acha os ângulos das três juntas, com resíduo abaixo de 1 µm.
2. Um PID por junta (`control/pid.py`) leva as juntas a esses ângulos em 2 s pelo laço completo, com bateria, driver e motor.
3. Aos 4 s, fim da simulação do exemplo, a ponta está a 0,13 mm do alvo. A tolerância publicada é 2 mm.

O erro ainda está caindo aos 4 s. Numa simulação de 20 s, ele chega a 1,5 mm logo depois do fim do movimento (aos 2,5 s), cai para 0,13 mm aos 4 s e fica abaixo de 0,001 mm a partir dos 10 s.

Para segurar a pose, o motor do ombro pede 1,36 A e o do cotovelo 0,49 A. O torque de cada motor confere com o da gravidade na junta, dentro do atrito do motorredutor (`tests/test_example_arm.py`).

## O que não foi validado

- **Tempo de chegada:** a peça do motor não informa a inércia do rotor. O transitório simulado não vale como previsão; só a posição final foi conferida.
- **Ganhos do PID:** ajustados na simulação, não no robô real.
- **Encoder:** o controle lê o ângulo exato da simulação. O encoder real tem 64 contagens por volta do motor, 3200 por volta da junta: passos de 0,11°, cerca de 0,8 mm na ponta com o braço esticado. O erro real em regime não fica abaixo disso.
- **Folga da redução e flexão dos elos:** não modeladas.
- **Limites de junta:** o braço não tem batentes. A solução da cinemática inversa pode passar pelo tampo para outros alvos; o roteiro conta os contatos e o teste exige zero.

## Vereditos

Só custo e peso têm veredito. Os testes de locomoção, estabilidade, energia, térmico e pico elétrico usam o modelo de veículo com rodas e saem como não avaliados, com o motivo. Manipulação também sai como não avaliada: alcance e carga nas juntas são conferidos só na simulação e nos testes deste exemplo.

`bancada verdict` precisa de `--no-sim`: a conferência na simulação só existe para veículo em rampa. `bancada incline` não se aplica a este robô e termina com erro.
