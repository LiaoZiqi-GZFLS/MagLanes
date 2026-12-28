"""Packaged planar physics. Planning and file inspection need no GPU runtime."""
from importlib import import_module

ID = "maglanes.planar-midpoint-v1"
_EXPORTS = {"SimParams":"params", "DemagFFT":"demag", "Fields":"fields", "PhiloxNoise":"philox"}
__all__ = list(_EXPORTS) + ["ID"]


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module("."+_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
