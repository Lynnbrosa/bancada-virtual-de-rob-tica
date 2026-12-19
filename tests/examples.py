"""Carrega os roteiros de simulacao de examples/ (simular.py) como modulos, para
os testes dos exemplos sem rodas."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
EXAMPLES = ROOT / "examples"


def load_script(example: str):
    """O modulo examples/<example>/simular.py, importado uma vez."""
    name = f"bancada_exemplo_{example}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / example / "simular.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
