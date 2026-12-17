"""Encaminhe os scripts públicos antigos sem duplicar implementação."""
from importlib import import_module
from runpy import run_module
import sys


def legacy_entry(name: str, target: str) -> None:
    if name == '__main__':
        run_module(target, run_name='__main__', alter_sys=True)
    else:
        # Compatibilidade também para imports de scripts públicos; um único
        # objeto de módulo mantém estado, mocks e referências consistentes.
        sys.modules[name] = import_module(target)
