"""Plotting and table/CSV export utilities."""
from importlib import import_module

__all__ = ["plot_helpers", "plots"]


def __getattr__(name: str):
    if name in __all__:
        return import_module(f"adaptive_nozzle.reporting.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
