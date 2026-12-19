"""Firmware: o mesmo codigo de controle na simulacao e no microcontrolador.

O codigo C++ fica em firmware/ na raiz do repositorio. Aqui ficam a compilacao
para o PC, a ponte com a simulacao (software in the loop) e a ponte com a placa
(hardware in the loop).
"""

from bancada.firmware.config import ControlConfig, Mode
from bancada.firmware.loop import FirmwareController, constant_command

__all__ = ["ControlConfig", "FirmwareController", "Mode", "constant_command"]
