"""Shared pytest bootstrap & path resolution for organized tests/ hierarchy."""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (
    PROJECT_ROOT / "src",
    PROJECT_ROOT,
    PROJECT_ROOT / "tests" / "core",
    PROJECT_ROOT / "tests" / "subsystems",
    PROJECT_ROOT / "tests" / "legacy_phases",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


@pytest.fixture(autouse=True)
def _reset_nozzle_model_between_tests():
    """Isolate mutable NOZZLE_MODEL defaults across tests so test order never leaks config."""

    def _reset():
        ns = sys.modules.get("nozzle_sim_21_v4_evidence")
        if ns is not None and hasattr(ns, "NOZZLE_MODEL") and hasattr(ns, "_NOZZLE_MODEL_DEFAULTS"):
            ns.NOZZLE_MODEL.clear()
            ns.NOZZLE_MODEL.update(ns._NOZZLE_MODEL_DEFAULTS)

    _reset()
    try:
        yield
    finally:
        _reset()


def resolve_project_file(filename: str) -> str:
    """Locate project files whether stored in PROJECT_ROOT or organized under outputs/."""
    candidates = [
        PROJECT_ROOT / filename,
        PROJECT_ROOT / "outputs" / "reports" / filename,
        PROJECT_ROOT / "outputs" / "data" / filename,
        PROJECT_ROOT / "outputs" / "plots" / filename,
    ]
    for cand in candidates:
        if cand.exists():
            return str(cand)
    return str(PROJECT_ROOT / filename)
