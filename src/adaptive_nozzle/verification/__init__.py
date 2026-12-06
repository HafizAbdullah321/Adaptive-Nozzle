"""Verification diagnostics, sweeps, and evidence audit suites."""
from importlib import import_module

__all__ = [
    "design_chains_and_sweeps",
    "diagnostics_and_metrics",
    "validation_and_audits",
]


def __getattr__(name: str):
    if name in __all__:
        return import_module(f"adaptive_nozzle.verification.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
