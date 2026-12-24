"""Clean-room core subpackage."""
from __future__ import annotations
from importlib import import_module as _import_module
from typing import Any

_SUBMODULES = ('layout', 'psf', 'resist', 'simulate', 'fracture')

def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        return _import_module(f'{__name__}.{name}')
    for m in _SUBMODULES:
        mod = _import_module(f'{__name__}.{m}')
        if hasattr(mod, name):
            return getattr(mod, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
