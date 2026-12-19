"""Backward-compatible entry point; implementation: engines/png_to_svg/converter.py."""
from .engines.png_to_svg import converter as _engine
from .engines.png_to_svg.converter import *

def __getattr__(name):
    return getattr(_engine, name)

if __name__ == "__main__":
    _engine.main()
