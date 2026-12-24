"""Compatibility alias for ``ebl_sim.solvers.baselines``."""
from importlib import import_module as _import_module
import sys as _sys
_sys.modules[__name__] = _import_module("ebl_sim.solvers.baselines")
