"""Backward-compatible entry point; implementation: engines/vec2/dataset.py."""
from .engines.vec2 import dataset as _engine
from .engines.vec2.dataset import *

def __getattr__(name):
    return getattr(_engine, name)

if __name__ == "__main__":
    _engine.main()
