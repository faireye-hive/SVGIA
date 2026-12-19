"""Backward-compatible entry point; implementation: engines/vec1/codec.py."""
from .engines.vec1 import codec as _engine
from .engines.vec1.codec import *

def __getattr__(name):
    return getattr(_engine, name)

if __name__ == "__main__":
    _engine.main()
