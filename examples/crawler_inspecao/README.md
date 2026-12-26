# Crawler de inspeção da rede de água

Robô que anda dentro de um cano de 300 mm de diâmetro interno, drenado, levando uma câmera no eixo do cano para filmar rachaduras e vazamentos. O cano sobe 2 graus e tem uma lâmina de água no fundo.

Arquivos: `robo.yaml` (o crawler), `cano.yaml` (o cenário) e `missao.yaml`.

**Não use este robô em rede de água potável.** Ele não tem materiais certificados para contato com água de consumo nem procedimento de desinfecção, e nada aqui trata disso.

## O robô

- Dois motores Pololu 37D em linha no eixo de trás. As duas rodas da frente giram livres.
- Rodas de 70 mm. Elas encostam na parede pela borda de fora, 33,9 mm acima do fundo do cano: uma lâmina de água mais rasa que isso passa por baixo delas.
- Massa de 1,21 kg, sem fios, parafusos nem computador de bordo.

Folga até a parede, calculada pelas cotas: 21,7 mm nos motores, 32,7 mm no chassi e 44,4 mm no topo das rodas.

## A câmera

O corpo `cabeca_camera` (24 x 30 x 30 mm, 60 g, escolha de projeto) reserva o lugar da câmera. A peça `raspberrypi.camera-module-3-wide` já existe na biblioteca, mas **não está montada**: ela exige 3,3 V, a biblioteca não tem fonte nem computador de bordo que forneça isso, e o robô não compila com pino obrigatório solto.

O consumo da câmera, do computador e da luz não entra em nenhuma conta, e a luz nem está no projeto. Sem ela não há imagem dentro do cano. Para montar a peça depois: `xyz: [87.6 mm, 0 mm, 116 mm]`, `rpy: [-90 deg, 0 deg, -90 deg]`, no corpo `cabeca_camera`.

Pose da câmera, no referencial do robô (x para a frente, y para a esquerda, z para cima, z = 0 no fundo das rodas):

- **Posição:** x = 100 mm, y = 0, z = 116 mm (centro da face da frente da cabeça). Em relação ao centro do chassi: 100, 0 e 72 mm.
- **Direção:** olha para +x, ao longo do cano, com o topo da imagem em +z.
- **No cano:** o centro da cabeça fica no eixo. Na simulação, com o robô parado, ele assenta 0,5 mm abaixo.

## Medido na simulação

Ciclo de trabalho fixo de 30%, bateria cheia, média dos últimos 2 s de 8 s. `tests/test_example_crawler_inspecao.py` repete a comparação.

| | Simulado | Conta com pivotamento | Tolerância do teste |
|---|---|---|---|
| Velocidade do robô | 0,189 m/s | 0,187 m/s | 3% |
| Rotação dos motores | 5,94 rad/s | 5,95 rad/s | 1% |
| Corrente da bateria (só motores) | 0,121 A | 0,120 A | 3% |

A conta simples (peso ao longo do cano mais rolamento, na reta torque x velocidade do motor) dá 0,214 m/s e 0,095 A, e **não** bate com a simulação completa. A diferença é o pivotamento: a parede está inclinada 39 graus onde a roda apoia, então a roda gira sobre si mesma no ponto de contato enquanto rola. Isso gasta torque e faz a roda escorregar cerca de 9%. Sem o atrito de pivotamento, a simulação volta a bater com a conta simples (0,211 m/s e 0,092 A).

## O que é aproximação

- **Pivotamento:** depende do atrito torcional do contato, fixado em 5 mm no código do simulador. Esse número não tem fonte nem ensaio. A comparação acima mostra que a simulação resolve bem o próprio modelo, não que o robô real perderia o mesmo. Rodas cônicas ou inclinadas reduziriam o efeito.
- **Atrito e resistência ao rolamento:** chutes, não medidos. O resultado sai com o aviso `world_approximate`.
- **Água:** o simulador só conhece superfície horizontal parada. No cano inclinado, a lâmina vira uma poça de 15 mm sob o ponto de partida, que seca 0,43 m adiante. Ela não toca o robô no trecho testado, então não exerce força. Água escorrendo não é simulada.
- **Cano:** reto, polígono de 64 placas. Curvas, juntas, degraus, incrustação e raízes ficam de fora.

## O que não foi validado

- Nenhum ensaio com robô ou cano real.
- Vedação: motores, driver e bateria estão expostos. Nada no projeto os protege da água.
- Detecção de rachaduras e vazamentos: este exemplo só posiciona a câmera.
- Vereditos: não funcionam neste exemplo. O cálculo analítico exige dois eixos com motor, este robô tem um, e pedir o veredito termina no erro "o calculo analitico precisa de dois eixos". A `missao.yaml` fica pronta para quando isso mudar.
