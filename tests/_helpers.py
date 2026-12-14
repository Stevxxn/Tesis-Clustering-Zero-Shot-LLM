import importlib.util
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
def cargar(nombre, dependencias=()):
    spec = importlib.util.spec_from_file_location(nombre, ROOT/'scripts'/f'{nombre}.py')
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {n: MagicMock() for n in dependencias}):
        spec.loader.exec_module(mod)
    return mod
