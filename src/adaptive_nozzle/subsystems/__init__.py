"""Adaptive nozzle mechanical, thermal, actuator, and hardware preset modules."""
from importlib import import_module

__all__ = ["hardware_and_presets", "remediation_architectures"]


def __getattr__(name: str):
    if name in __all__:
        return import_module(f"adaptive_nozzle.subsystems.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
