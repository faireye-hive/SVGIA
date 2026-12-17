"""Entrada histórica: python teste.py executa a suíte em tests/."""
from pathlib import Path
import unittest

# Preserva o endereço de testes individuais: python -m unittest teste.Test.
from tests.test_svgia import Test


def load_tests(_loader, tests, pattern):
    if __name__ == '__main__':
        root = Path(__file__).resolve().parent
        return unittest.TestLoader().discover(str(root / 'tests'), top_level_dir=str(root))
    # Na descoberta pela raiz, os mesmos testes já aparecem no pacote tests.
    return tests if pattern is None else unittest.TestSuite()


if __name__ == '__main__':
    unittest.main()
