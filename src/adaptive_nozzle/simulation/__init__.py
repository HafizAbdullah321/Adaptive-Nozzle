"""Flight dynamics, thermochemistry, motor, nozzle, and Picard solver layers."""
from importlib import import_module

__all__ = [
    "atmosphere_and_flight",
    "motor_and_drag",
    "nozzle_physics",
    "picard_solver",
    "thermo_and_flow_core",
]


def __getattr__(name: str):
    if name in __all__:
        return import_module(f"adaptive_nozzle.simulation.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
