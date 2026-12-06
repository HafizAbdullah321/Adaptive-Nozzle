"""3D AutoCAD DXF, native 3DSOLID script (.scr), and STL CAD exporters."""
from importlib import import_module

__all__ = ["rocket_cad_exporter", "radial_blueprint_plotter", "radial_nozzle_cad_exporter"]


def __getattr__(name: str):
    if name in __all__:
        return import_module(f"adaptive_nozzle.cad.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
