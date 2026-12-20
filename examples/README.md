# Exemplos

São exemplos, não parte do núcleo. Entram a partir da Fase 1:

- robô de 4 rodas: `robo_4_rodas/` (Fase 1, pronto)
- braço robótico de mesa: `braco_de_mesa/` (pronto; base fixa, 3 juntas, cinemática inversa e PID)
- quadrúpede pequeno: `quadrupede/` (pronto; fica em pé com PID nas 8 juntas, sem marcha)
- crawler de inspeção de tubulação, num cano com água e lama: `crawler_tubulacao/` (pronto; esteiras aproximadas por rodas, sem câmera)

`controle_de_juntas.py` é o controle de posição de juntas usado pelo braço e pelo quadrúpede.

Braço e quadrúpede usam o motorredutor Pololu 37D no lugar de servo, que a biblioteca não tem. O README de cada exemplo diz o que é substituto, o que ficou de fora e o que não foi validado.
