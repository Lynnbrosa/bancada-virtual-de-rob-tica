# Quadrúpede pequeno

Quadrúpede de 4 pernas com 2 juntas cada (quadril e joelho), 8 motores. Fica em pé no plano com as juntas mantidas por PID. Andar não foi feito: este exemplo não tem marcha.

Arquivos: `robo.yaml` (o quadrúpede), `piso.yaml` (o cenário), `missao.yaml` (orçamento e massa máxima) e `simular.py` (o roteiro da simulação). O controle de juntas está em `../controle_de_juntas.py`.

```
uv run --no-sync python examples/quadrupede/simular.py
uv run --no-sync bancada verdict examples/quadrupede/robo.yaml examples/quadrupede/piso.yaml examples/quadrupede/missao.yaml --no-sim
```

## Peças

Só peças reais da biblioteca: 8 motorredutores Pololu 37D 12 V 50:1 com encoder, 4 drivers Pololu Dual VNH5019 (um por perna: canal 1 no quadril, canal 2 no joelho) e 1 bateria LiPo 3S.

- **O motor é um substituto pesado.** A biblioteca não tem servo nem atuador de junta. Cada junta usa o Pololu 37D, de 205 g: os 8 motores somam 1,64 kg, 62% da massa do robô. O motor do joelho viaja na ponta da coxa.
- **Ficaram de fora, por não existirem na biblioteca:** servo, sensor de contato nos pés, central inercial, microcontrolador e regulador.
- **Estrutura:** cotas e massas do tronco e das pernas são escolhas de projeto. Nada foi fabricado.

## Geometria

- Tronco de 260 x 120 x 40 mm, com os quadris a 188 mm do chão.
- Coxa e canela de 100 mm, a 30° da vertical, com o pé embaixo do quadril. Joelhos das pernas dianteiras para a frente, das traseiras para trás.
- Massa total: 2,628 kg (0,750 kg de estrutura e 1,878 kg de peças).

## O que a simulação mostra

Em 2 s de simulação completa, com bateria, drivers e motores:

- o tronco fica a 0,9 mm da altura de montagem e não inclina;
- as juntas ficam a menos de 0,1° do alvo;
- só os quatro pés tocam o chão;
- a bateria entrega 0,57 A no fim.

Com o comando em zero, as pernas dobram e o tronco cai: é o PID que mantém o robô em pé.

O torque nos motores confere com a estática da perna, dentro do atrito do motorredutor (`tests/test_example_quadruped.py`). Cada joelho segura cerca de 0,3 N·m, abaixo do torque de carga contínua do motor (0,98 N·m).

## O que não foi validado

- **Marcha:** não existe. Nada aqui diz se o robô anda.
- **Divisão do torque entre quadril e joelho:** o atrito dos pés segura forças horizontais que a estática não determina. O integrador do PID redistribui o torque entre as duas juntas devagar, ao longo de segundos, com a pose parada: em 20 s de simulação o torque do joelho variou entre 0,25 e 0,39 N·m e o do quadril entre 0,01 e 0,27 N·m, com as juntas sempre a menos de 0,1° do alvo e o tronco entre 187,3 e 187,4 mm. Aos 2 s o robô está parado, mas os torques ainda não. O teste confere só a combinação dos dois torques que não depende dessa força; ela ficou a menos de 0,005 N·m do valor da estática nesses 20 s.
- **Atrito do piso:** 0,7 é uma estimativa, não uma medida.
- **Ganhos do PID e transitório:** ajustados na simulação. A peça do motor não informa a inércia do rotor, e a resposta no tempo não vale como previsão.
- **Encoder:** o controle lê o ângulo exato da simulação. O encoder real tem passos de 0,11° na junta.

## Vereditos

Só custo e peso têm veredito. Os testes de locomoção, estabilidade, energia, térmico e pico elétrico usam o modelo de veículo com rodas e saem como não avaliados, com o motivo.

`bancada verdict` precisa de `--no-sim`: a conferência na simulação só existe para veículo em rampa. `bancada incline` não se aplica a este robô e termina com erro.
