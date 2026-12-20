"""Controle classico em Python, explicito: PID (pid.py), seguidor de trajetoria
para base diferencial (path.py), cinematica inversa por minimos quadrados
amortecidos (ik.py) e LQR (lqr.py).

Serve de linha de base para o aprendizado por reforco (learn/) e de controlador
de simulacao. O PID que roda na placa e o de firmware/core, em C++; este aqui
nao o substitui.
"""
