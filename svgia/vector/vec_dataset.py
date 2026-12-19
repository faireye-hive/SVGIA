"""Backward-compatible entry point; implementation: engines/vec1/dataset.py."""
from .engines.vec1 import dataset as _engine
from .engines.vec1.dataset import *

def __getattr__(name):
    return getattr(_engine, name)

if __name__ == "__main__":
    _engine.main()
