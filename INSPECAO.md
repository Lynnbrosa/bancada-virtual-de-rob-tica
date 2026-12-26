# Robôs de inspeção de redes: alvo e distância até ele

Alvo definido pelo dono em 25/12/2026, por uma imagem de referência com dois esquemas técnicos:

- **Crawler:** inspeção de esgoto e drenagem pluvial.
- **Swimmer (nadador):** inspeção de adutoras de água potável.
- **Painel:** mapa (GIS) com IA, juntando visão computacional e acústica.

Este arquivo compara o alvo com o que existe na bancada. "Existe" quer dizer simulado e testado; "ficha" quer dizer que a categoria de peça existe na biblioteca, mas a simulação não a usa.

## Crawler

| Item da referência | Hoje | O que falta |
|---|---|---|
| Esteira de borracha | simulada (`tracks` no documento do robô), conferida em reta, rampa e giro contra conta | atrito interno medido, garras em lodo e a ficha `track` escolhida de um fornecedor |
| Câmera HD | ficha da câmera Raspberry Pi em andamento; o robô leva só um bloco no lugar dela | fonte de 3,3 V ou computador de bordo na biblioteca, para ligar a câmera |
| Anel de LED | luz só no desenho da cena de visão | peça com fluxo luminoso e consumo, e a iluminância na parede |
| Sensor ToF ou ultrassom | ficha `range_sensor` | peça real e leitura simulada dentro do cano |
| Encoder de odometria | no motor, com firmware que lê | erro de distância acumulado, que decide a posição da rachadura no mapa |
| ESP32-S3 ou Raspberry Pi | firmware compila para ESP32-S3; ensaio na placa real pendente | escolha da placa e consumo dela na autonomia |
| Bateria LiPo | existe | nada |
| Cabo umbilical | não existe | arrasto do cabo por metro e queda de tensão; costuma limitar o alcance |

## Nadador

| Item da referência | Hoje | O que falta |
|---|---|---|
| Quatro propulsores subaquáticos | duas hélices com motor escovado dentro do casco | propulsor real com curva de empuxo do fabricante, e física de motor brushless com ESC (hoje só ficha) |
| Carcaça acrílica estanque com o-rings | casco cilíndrico; caixa estanque com o-ring na Oficina | material acrílico com fonte e verificação de pressão externa |
| Domo da câmera | não existe | refração na água e no domo, que muda o campo de visão |
| Hidrofone | não existe | categoria de peça e modelo de som de vazamento, com dado real para validar |
| Sensor de pressão | não existe | categoria de peça |
| IMU | ficha `imu` | leitura simulada |
| Cabo umbilical | não existe | o mesmo do crawler, com arrasto na água |

## Painel

| Item da referência | Hoje | O que falta |
|---|---|---|
| Visão computacional | detector clássico medido em imagem sintética: acha quase toda rachadura acima de 0,1 mm, sem alarme em 10 m de cano limpo | vídeo real rotulado; a imagem sintética não tem borrão, distorção nem água turva |
| Acústica | não existe | gravações reais de vazamento |
| Mapa (GIS) | não existe | traçado da rede, posição por odometria e exportação em GeoJSON |

## Ordem recomendada

1. **Esteira no crawler.** Feita na simulação. Falta medir o atrito interno numa esteira de verdade.
2. **Motor brushless, ESC e propulsor real no nadador.** Sem isso não dá para comprar o propulsor com base no número da bancada.
3. **Cabo umbilical nos dois.** O arrasto cresce com a distância e pode ser o limite do alcance.
4. **Laudo com posição:** cada rachadura com distância, hora no relógio do cano, largura e foto, e exportação em GeoJSON.
5. **Acústica,** só quando houver gravação real para conferir.

## Limites que valem para os dois

- A câmera vê a rachadura e a mancha, não a vazão que escapa.
- Água potável exige materiais e desinfecção próprios para isso. A bancada não verifica essa parte.
- Esgoto pode ter gás inflamável. A bancada não avalia segurança em atmosfera explosiva.
