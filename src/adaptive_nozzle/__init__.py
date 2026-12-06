"""Layered adaptive nozzle engineering package (Strangler-Fig core)."""
from importlib import import_module

__all__ = [
    "cad",
    "config",
    "mission_runner",
    "physics",
    "reporting",
    "simulation",
    "subsystems",
    "verification",
]


def __getattr__(name: str):
    if name in __all__:
        return import_module(f"adaptive_nozzle.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
