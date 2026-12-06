"""Thread-safe global solver guard, UI parameter allowlists, and preset metadata."""
from __future__ import annotations

import contextlib
import math
import pathlib
import threading
from typing import Dict, Iterator, Tuple

from adaptive_nozzle.simulation.motor_and_drag import MOTOR_MODEL
from adaptive_nozzle.simulation.nozzle_physics import NOZZLE_MODEL
from adaptive_nozzle.subsystems.hardware_and_presets import (
    AUTHORITATIVE_MISSION_PRESET,
    SEA_LEVEL_75KM_PRESET,
    SEA_LEVEL_KARMAN_PRESET,
)

ROOT_DIR = pathlib.Path(__file__).resolve().parents[3]
CACHE_TTL = "30m"

# Guards non-reentrant NOZZLE_MODEL / MOTOR_MODEL mutations across concurrent Streamlit sessions.
_SOLVER_LOCK = threading.RLock()

ALLOWED_CONTOUR_TYPES = frozenset({"rao_parabolic", "conical"})
ALLOWED_MASS_TIERS = frozenset({"optimized_composite", "optimistic", "nominal", "conservative"})
ALLOWED_SYNC_ARCHS = frozenset({"rl10b2_master_belt", "distributed_three_motor"})
ALLOWED_CONTROL_LAWS = frozenset({"net_thrust", "pressure_match"})

MASS_TIER_LABELS: Dict[str, str] = {
    "optimized_composite": "Optimized 3D C/C-ZrC (4.32 kg)",
    "optimistic": "Optimistic Ti/phenolic (9.98 kg)",
    "nominal": "Nominal Ti/phenolic (13.39 kg)",
    "conservative": "Conservative heavy (18.80 kg)",
}

SYNC_ARCH_LABELS: Dict[str, str] = {
    "rl10b2_master_belt": "RL10B-2 Single-Master Kevlar Belt (1 motor, 0 skew)",
    "distributed_three_motor": "Distributed 3-Motor Independent Drive (3 motors)",
}

CONTROL_LAW_LABELS: Dict[str, str] = {
    "net_thrust": "Net-thrust maximizing (friction-aware)",
    "pressure_match": "Pure Pe = Pa isentropic match",
}

PRESET_LABELS: Dict[str, str] = {
    "authoritative": "Authoritative baseline (AR 15.13 -> 75, 4.32 kg)",
    "sea_level_75km": "Sea-level 75 km preset",
    "karman": "Sea-level Karman preset",
}

PRESET_DICTS: Dict[str, dict] = {
    "authoritative": AUTHORITATIVE_MISSION_PRESET,
    "sea_level_75km": SEA_LEVEL_75KM_PRESET,
    "karman": SEA_LEVEL_KARMAN_PRESET,
}


def _snapshot_globals() -> Tuple[dict, dict]:
    return dict(NOZZLE_MODEL), dict(MOTOR_MODEL)


def _restore_globals(nozzle_snap: dict, motor_snap: dict) -> None:
    NOZZLE_MODEL.clear()
    NOZZLE_MODEL.update(nozzle_snap)
    MOTOR_MODEL.clear()
    MOTOR_MODEL.update(motor_snap)


@contextlib.contextmanager
def solver_session_guard() -> Iterator[None]:
    """Acquire _SOLVER_LOCK, snapshot shared physics globals, and guarantee restoration."""
    with _SOLVER_LOCK:
        nozzle_snap, motor_snap = _snapshot_globals()
        try:
            yield
        finally:
            _restore_globals(nozzle_snap, motor_snap)


def validate_ui_params(
    preset_key: str,
    throat_area_cm2: float,
    ar0: float,
    ar_max: float,
    payload_ballast_kg: float,
    contour_type: str,
    tau_ms: float = 5.0,
    max_rate_m2_s: float = 0.020,
    mass_tier: str = "optimized_composite",
    sync_arch: str = "rl10b2_master_belt",
    control_law: str = "net_thrust",
) -> None:
    """Validate user inputs against physical and security allowlists before physics execution."""
    if preset_key not in PRESET_DICTS:
        raise ValueError(f"Unsupported mission preset: {preset_key!r}")
    if contour_type not in ALLOWED_CONTOUR_TYPES:
        raise ValueError(f"Unsupported contour type: {contour_type!r}")
    if mass_tier not in ALLOWED_MASS_TIERS:
        raise ValueError(f"Unsupported mechanism mass tier: {mass_tier!r}")
    if sync_arch not in ALLOWED_SYNC_ARCHS:
        raise ValueError(f"Unsupported sync drive architecture: {sync_arch!r}")
    if control_law not in ALLOWED_CONTROL_LAWS:
        raise ValueError(f"Unsupported control law: {control_law!r}")
    for name, val in (
        ("throat_area_cm2", throat_area_cm2),
        ("ar0", ar0),
        ("ar_max", ar_max),
        ("payload_ballast_kg", payload_ballast_kg),
        ("tau_ms", tau_ms),
        ("max_rate_m2_s", max_rate_m2_s),
    ):
        if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"Input {name} must be finite, got {val!r}")
    if not (1.0 <= float(throat_area_cm2) <= 40.0):
        raise ValueError(f"Throat area At must lie in [1.0, 40.0] cm2, got {throat_area_cm2}")
    if float(ar0) < 2.0:
        raise ValueError(f"Core expansion ratio AR0 must be >= 2.0, got {ar0}")
    if float(ar_max) <= float(ar0):
        raise ValueError(f"ARmax ({ar_max}) must exceed AR0 ({ar0})")
    if not (0.0 <= float(payload_ballast_kg) <= 25.0):
        raise ValueError(f"Payload ballast must lie in [0.0, 25.0] kg, got {payload_ballast_kg}")
    if not (1.0 <= float(tau_ms) <= 250.0):
        raise ValueError(f"Actuator latency tau must lie in [1.0, 250.0] ms, got {tau_ms}")
    if not (0.001 <= float(max_rate_m2_s) <= 0.250):
        raise ValueError(f"Actuator area rate maxRate must lie in [0.001, 0.250] m2/s, got {max_rate_m2_s}")
