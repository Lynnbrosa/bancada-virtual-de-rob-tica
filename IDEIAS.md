# Ideias para a bancada

Lista de 24/12/2026, juntando duas pesquisas: uma sobre quem constrói robôs e produtos vizinhos, outra sobre técnica e artigos. Nada aqui está aprovado nem construído.

**Como ler a evidência.** As páginas foram abertas por agentes de pesquisa, quase sempre por uma ferramenta que devolve um resumo, não o texto bruto. Confira na fonte antes de copiar qualquer número para o projeto. Ordem, esforço e risco são julgamento nosso. Reddit não pôde ser aberto; do Brasil, só a seção em português do fórum Arduino foi lida.

"Bancada" na coluna de validação quer dizer que a ideia só fecha com peça ou robô físico.

## Recomendação

1. **Primeiro, A1 e A2 juntas.** É a dor mais repetida nos fóruns, e a conta do barramento já existe.
2. **Depois, B1 e B2.** Atacam a maior fraqueza do software: nada foi conferido com um robô físico, e a calibração não avisa quando o modelo está errado.
3. **C1 a C4 em paralelo.** São pequenas e independentes.

## A. O que quem constrói robôs mais precisa

| | Ideia | O que a pessoa vê | Evidência | Validação | Esforço |
|---|---|---|---|---|---|
| A1 | **Liga na bateria?** | Tensão da bateria até a placa na partida e no travamento, onde ela se perde e qual troca resolve | Padrão repetido: [ESP32 que reinicia quando os motores partem](https://forum.arduino.cc/t/my-esp32-keeps-resetting-when-the-motors-start/1281735), [brownout com DRV8876](https://forum.pololu.com/t/microcontroller-brownout-reseting-when-controlling-dc-motor/25362) | Circuito resistivo analítico e ngspice; depois bancada | Médio |
| A2 | **Peças populares e ensaio guiado** | "Não tenho datasheet" abre um roteiro de medidas e gera uma peça `medido` com incerteza | [Zumo que não anda com motor barato](https://forum.pololu.com/t/zumo-shield-motors-barely-turning/18611); hoje a biblioteca tem quatro arquivos de peça | Bancada: medir às cegas um motor com datasheet conhecido | Médio |
| A3 | **Meu robô não anda** | Escolhe o sintoma, digita duas ou três tensões, e a tela diz qual medida fazer a seguir | Padrão: muitas perguntas terminam sem causa confirmada | Falhas injetadas na simulação; depois bancada | Médio a grande |
| A4 | **O servo aguenta?** | Pior pose do braço ou da perna, folga de torque por junta, corrente somada | Padrão: [braço com MG996R](https://forum.arduino.cc/t/6dof-robotic-arm-kit-mg996r-servo-dont-work-properly/1226054) | Braço de dois elos analítico contra o MuJoCo; depois bancada | Grande; só torque estático é médio |
| A5 | **Anda reto?** | Desvio esperado em 2 m, com e sem encoder | Recorrente | Raio de curva analítico; depois bancada | Pequeno a médio |

Limite de A1: o modelo é de queda em regime. Transiente rápido, capacitor e ruído ficam fora, então o veredito não pode prometer que a placa não reinicia.

## B. O que torna os números mais confiáveis

| | Ideia | O que permite | Base | Validação | Esforço |
|---|---|---|---|---|---|
| B1 | **Calibração que admite que o modelo está errado** | Intervalo mais largo ou o aviso "o modelo não explica este ensaio" | [Brynjarsdottir e O'Hagan, 2014](https://tonyohagan.co.uk/academic/abs/simmach.html) | Telemetria sintética com um efeito que o modelo não tem; contar quantas vezes o intervalo cobre o valor verdadeiro | Médio |
| B2 | **Qual ensaio fazer agora** | O software escolhe a manobra que mais reduz a dúvida de um veredito | [SPI-Active](https://arxiv.org/html/2505.14266v1) (só a ideia) | Caso linear com fórmula fechada; ensaio escolhido contra aleatório | Pequeno a médio |
| B3 | **Placar previsto contra medido** | "Dos N vereditos conferidos, tantos acertaram" | Intervalo binomial exato | Sintética; o dado de bancada é o próprio produto | Pequeno |
| B4 | **Probabilidade de falha pela simulação completa** | O Monte Carlo deixa de depender só do modelo analítico | [Kramer et al., 2019](https://export.arxiv.org/abs/1905.02679) | Caso com probabilidade exata; Monte Carlo bruto na GPU | Médio |
| B5 | **Temperatura do motor medida pelo próprio motor** | Abre o veredito térmico do enrolamento, hoje sem dados | A resistência do cobre sobe com a temperatura | Exponencial analítica; bancada com termopar | Pequeno |
| B6 | **Areia por teoria de força resistiva** | Afundamento e tração que dependem de peso e largura da roda | [Agarwal, 2019](https://arxiv.org/pdf/1901.10667) | Placa horizontal exata, pontos publicados, caixa de areia | Médio a grande |
| B7 | **Bateria com ramos RC** | Queda de tensão certa em arrancada e pulso | [Dados CC BY 4.0](https://zenodo.org/records/17635366) | Prever um perfil que não entrou no ajuste | Pequeno a médio |
| B8 | **Atrito da redução que depende da carga** | Partida, descida e robô empurrado mais realistas; servos prontos | [BAM, Apache-2.0](https://github.com/Rhoban/bam) | Ângulo de autotravamento analítico; pêndulo na bancada | Médio |

Limites de B6: vale para areia seca e baixa velocidade. **Lama continua sem modelo.** As rodas ensaiadas são maiores que a do robô exemplo.

## C. Pequenas e independentes

| | Ideia | O que a pessoa vê | Validação |
|---|---|---|---|
| C1 | **Conferência de pinos da placa** | Aviso de pino de boot, pino só de entrada ou ADC2 com Wi-Fi, com a página do manual | Uma regra, uma fonte, um teste |
| C2 | **Peso esquecido** | Barra que separa pesado, calculado e não informado (parafusos, fios) | Balança |
| C3 | **Folga da sua impressora** | Imprime um gabarito, mede, e os modelos da Oficina usam aquela folga | Paquímetro |
| C4 | **Exportar URDF conferido** | Arquivo para ROS com relatório de massa, inércia e eixos | Ida e volta pelo MuJoCo |
| C5 | **Já tenho estas peças** | A menor compra que faz a missão passar; depende da A2 | Varredura exaustiva em catálogo pequeno |
| C6 | **Prova de qualidade do copiloto** | Saber se ele piora ao trocar de modelo; precisa de credencial da API | Pedidos com ótimo conhecido |
| C7 | **Vida à fadiga do PLA** | Quantos ciclos o suporte aguenta | Curva publicada; fica `nao_validado` até haver ensaio |
| C8 | **Controle que sobrevive à bateria** | O mesmo ajuste com bateria cheia, média e no fim | Degrau analítico em três tensões; depois bancada |
| C9 | **Peças que se atravessam** | Aviso na montagem quando dois corpos ocupam o mesmo lugar; foi assim que dois exemplos nossos saíram impossíveis de montar | Caixas e cilindros com interseção conhecida |

## Descartadas

- **Calculadora de imposto de importação:** envelhece rápido e foge do núcleo.
- **Simulador fotorrealista ou emulador de muitas placas:** dilui o que a bancada tem de diferente, que é a física acoplada à elétrica.
- **Modo escola:** não achamos professor pedindo, e o ganho não se valida no software.
- **Areia e lama por partículas:** o acoplamento com corpo rígido ainda é experimental.
- **Evoluir forma e controle juntos por aprendizado:** muitas horas de GPU para um ganho que a busca atual já dá em segundos.
- **Trocar nossa calibração pela do MuJoCo:** perderíamos o acoplamento com a parte elétrica.

## Fraquezas do desenho atual apontadas pela pesquisa

1. Nada foi conferido com robô físico. A calibração é simulação contra simulação.
2. O Monte Carlo cobre erro de parâmetro, não erro de modelo. Falta resistência ao rolamento, então a autonomia em piso plano sai otimista.
3. Parâmetros ligados do mesmo motor são sorteados de forma independente.
4. O status usa um percentil de 500 amostras sem dizer o erro dessa estimativa; um caso na fronteira pode mudar com a semente.
5. A biblioteca real tem um motor, um driver, uma bateria e um material, nenhum aprovado.
