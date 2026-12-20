"""Entrega (Fase 9): lista de compras, manual de montagem, firmware empacotado.

As pecas da oficina para impressao (STEP, STL, 3MF) saem de export/parts.py, que usa
o modulo cad, e entram na entrega pela funcao passada a `deliver`.
"""

from bancada.export.bundle import Delivery, deliver
from bancada.export.firmware import FirmwarePackage, package_firmware
from bancada.export.manual import Manual, build_manual, write_manual
from bancada.export.parts import PartsExport, export_pieces
from bancada.export.shopping import ShoppingList, shopping_list

__all__ = [
    "Delivery",
    "FirmwarePackage",
    "Manual",
    "PartsExport",
    "ShoppingList",
    "build_manual",
    "deliver",
    "export_pieces",
    "package_firmware",
    "shopping_list",
    "write_manual",
]
