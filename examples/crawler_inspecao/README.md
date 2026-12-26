# Crawler de inspeção da rede de água

Robô que anda dentro de um cano de 300 mm de diâmetro interno, drenado, levando uma câmera no eixo do cano para filmar rachaduras e vazamentos. O cano sobe 2 graus e tem uma lâmina de água no fundo.

Arquivos: `robo.yaml` (o crawler), `cano.yaml` (o cenário), `missao.yaml` e `modelo/` (o desenho de cada corpo).

**Não use este robô em rede de água potável.** Ele não tem materiais certificados para contato com água de consumo nem procedimento de desinfecção, e nada aqui trata disso.

## O robô

- Uma esteira de borracha de cada lado, com 14 mm de largura e 160 mm entre eixos. Dois motores Pololu 37D em linha tocam as rodas de trás, e a cinta leva o movimento até as da frente.
- As rodas têm 70 mm até a face de fora da borracha. A esteira encosta na parede pela borda de fora, 33,9 mm acima do fundo do cano: uma lâmina de água mais rasa que isso passa por baixo dela.
- Massa de 1,30 kg, com 45 g por cinta (escolha de projeto), sem fios, parafusos nem computador de bordo.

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
| Velocidade do robô | 0,200 m/s | 0,201 m/s | 3% |
| Rotação dos motores | 5,91 rad/s | 5,91 rad/s | 1% |
| Corrente da bateria (só motores) | 0,125 A | 0,125 A | 3% |

A conta simples (peso ao longo do cano mais rolamento, na reta torque x velocidade do motor) dá 0,214 m/s e 0,097 A, e **não** bate com a simulação completa. A diferença é o pivotamento: a parede está inclinada 39 graus onde a esteira apoia, então cada apoio gira sobre si mesmo enquanto rola. Isso gasta torque e faz a esteira escorregar cerca de 4%. Sem o atrito de pivotamento, a simulação volta a bater com a conta simples (0,211 m/s e 0,094 A).

Com quatro rodas e motor só atrás, a versão anterior deste robô escorregava cerca de 9%, porque só as rodas de trás puxavam. A esteira puxa com o comprimento inteiro.

**A corrente é otimista:** o atrito interno da esteira (cinta dobrando, roletes, dentes) não foi informado, porque não há medida. A simulação avisa. Para informar, use `friction_torque` em cada esteira do `robo.yaml`.

## O que é só desenho

A tela mostra um modelo detalhado (`modelo/*.glb`, gerado por `modelo/gerar.py`). A simulação não lê esses arquivos: ela usa uma caixa, duas esteiras lisas, um tubo e outra caixa, com as cotas e massas do `robo.yaml`.

- **Esteira:** na física ela anda e apoia em todo o comprimento, como uma cinta lisa de 14 mm. O desenho tem a face de fora no mesmo lugar, mas fica preso ao chassi e não corre. As garras da borracha são só desenho.
- **Rodas:** a dentada (atrás, nos motores) e a lisa (na frente) têm 58,6 mm no desenho, para caber dentro da borracha. Elas giram com a simulação.
- **Roletes, suportes laterais, cabine, aletas, conector do cabo, para-choque e dois sensores:** não pesam, não colidem e não estão na lista de peças. A cabine sobe 35 mm acima da caixa do chassi. O cabo não foi desenhado, porque a física não tem cabo puxando o robô.
- **Lente e anel de LEDs:** nenhuma câmera nem luz está montada. O cilindro desenhado passa até 3 mm da caixa de 24 x 30 x 30 mm.
- **Vedações e juntas:** são aparência. O projeto continua sem proteção contra água.

As folgas da seção "O robô" valem para as formas da física. No desenho, fora a borracha, o ponto mais perto da parede é a ponta dos dentes da roda traseira, a 4,8 mm.

Motores, driver e bateria não fazem parte do desenho: a tela mostra as peças montadas da biblioteca.

## O que é aproximação

- **Pivotamento:** depende do atrito torcional do contato, fixado em 5 mm no código do simulador. Esse número não tem fonte nem ensaio. A comparação acima mostra que a simulação resolve bem o próprio modelo, não que o robô real perderia o mesmo. Rodas cônicas ou inclinadas reduziriam o efeito.
- **Atrito e resistência ao rolamento:** chutes, não medidos. O resultado sai com o aviso `world_approximate`.
- **Água:** o simulador só conhece superfície horizontal parada. No cano inclinado, a lâmina vira uma poça de 15 mm sob o ponto de partida, que seca 0,43 m adiante. Ela não toca o robô no trecho testado, então não exerce força. Água escorrendo não é simulada.
- **Cano:** reto, polígono de 64 placas. Curvas, juntas, degraus, incrustação e raízes ficam de fora.

## O que não foi validado

- Nenhum ensaio com robô ou cano real.
- Vedação: motores, driver e bateria estão expostos. Nada no projeto os protege da água.
- Detecção de rachaduras e vazamentos: este exemplo só posiciona a câmera.
- Vereditos: só peso e custo saem. Os outros ficam "sem veredito", porque a conta analítica é de robô de rodas com dois eixos, em piso plano ou rampa. Use a simulação completa.
