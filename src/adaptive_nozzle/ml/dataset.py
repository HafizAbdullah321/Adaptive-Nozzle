"""Converged 1-DOF Picard dataset builder & schema validator for surrogate modeling."""
from __future__ import annotations

import concurrent.futures
import contextlib
import datetime
import math
import os
import pathlib
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Tuple, cast

import numpy as np
import pandas as pd
from scipy.stats import qmc

from adaptive_nozzle.simulation.motor_and_drag import MOTOR_MODEL
from adaptive_nozzle.simulation.nozzle_physics import NOZZLE_MODEL
from adaptive_nozzle.simulation.picard_solver import compare_nozzles
from adaptive_nozzle.subsystems.hardware_and_presets import (
    AUTHORITATIVE_MISSION_PRESET,
    physical_ARmax_from_geometry,
    resolve_design_point,
)

ROOT_DIR = pathlib.Path(__file__).resolve().parents[3]
DEFAULT_DATASET_PATH = ROOT_DIR / "outputs" / "data" / "surrogate_1dof_dataset.csv"

SURROGATE_FEATURES: Tuple[str, ...] = (
    "At_cm2",
    "AR0",
    "ARmax",
    "ballast_kg",
    "tau_ms",
)
SURROGATE_TARGETS: Tuple[str, ...] = (
    "fixed_apogee_km",
    "adaptive_apogee_km",
    "gain_pct",
    "hw_limited_pct",
)

FEATURE_BOX: Dict[str, Tuple[float, float]] = {
    "At_cm2": (5.5, 13.5),
    "AR0": (9.0, 22.0),
    "ARmax": (24.0, 105.0),
    "ballast_kg": (0.0, 3.0),
    "tau_ms": (2.0, 100.0),
}


@dataclass(frozen=True)
class SurrogateDatasetResult:
    """Validated training dataset plus sampling and rejection accounting."""

    df: pd.DataFrame
    dataset_path: pathlib.Path
    n_attempted: int
    n_converged: int
    n_rejected: int
    rejection_counts: Dict[str, int]
    missing_values: Dict[str, int]


@contextlib.contextmanager
def _isolated_solver_globals() -> Iterator[None]:
    """Snapshot and restore mutable module globals so dataset generation stays isolated."""
    nozzle_snap = dict(NOZZLE_MODEL)
    motor_snap = dict(MOTOR_MODEL)
    try:
        yield
    finally:
        NOZZLE_MODEL.clear()
        NOZZLE_MODEL.update(nozzle_snap)
        MOTOR_MODEL.clear()
        MOTOR_MODEL.update(motor_snap)


def compute_physical_armax_for_throat(at_cm2: float) -> float:
    """Return airframe physical ARmax limit for a given throat area in cm^2."""
    trial = dict(AUTHORITATIVE_MISSION_PRESET)
    trial["At"] = float(at_cm2) * 1e-4
    return float(physical_ARmax_from_geometry(trial))


def build_trial_params(
    at_cm2: float,
    ar0: float,
    ar_max: float,
    ballast_kg: float,
    tau_ms: float,
) -> dict:
    """Construct resolved parameter dictionary from the 5 surrogate design knobs."""
    trial = dict(AUTHORITATIVE_MISSION_PRESET)
    core_dry = float(cast(float, AUTHORITATIVE_MISSION_PRESET["dryMass"]))
    trial["At"] = float(at_cm2) * 1e-4
    trial["throatAreaCm2"] = float(at_cm2)
    trial["AR0"] = float(ar0)
    trial["ARmax"] = float(ar_max)
    trial["dryMass"] = core_dry + float(ballast_kg)
    trial["payloadBallastKg"] = float(ballast_kg)
    trial["tau"] = float(tau_ms) / 1000.0
    trial["servoResponseTimeS"] = trial["tau"]
    trial["trajectoryBackend"] = "1dof"
    trial["adaptiveBackend"] = "1dof"
    return resolve_design_point(trial)


def validate_dataset_schema(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int], int]:
    """Verify schema completeness, count nulls, and keep only finite physically valid rows."""
    required = list(SURROGATE_FEATURES) + list(SURROGATE_TARGETS)
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")

    missing_counts = {col: int(df[col].isna().sum()) for col in required}
    cleaned = df.dropna(subset=required).copy()
    numeric_mask = pd.Series(True, index=cleaned.index)
    for col in required:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        numeric_mask &= np.isfinite(cleaned[col].to_numpy(dtype=float))

    phys_mask = (
        (cleaned["At_cm2"] > 0.0)
        & (cleaned["AR0"] >= 2.0)
        & (cleaned["ARmax"] > cleaned["AR0"] + 1.0)
        & (cleaned["tau_ms"] > 0.0)
        & (cleaned["fixed_apogee_km"] > 0.0)
        & (cleaned["adaptive_apogee_km"] > 0.0)
    )
    if "phys_armax" in cleaned.columns:
        cleaned["phys_armax"] = pd.to_numeric(cleaned["phys_armax"], errors="coerce")
        phys_mask &= cleaned["ARmax"] <= cleaned["phys_armax"] + 1e-6

    valid = cleaned[numeric_mask & phys_mask].reset_index(drop=True)
    n_dropped = int(len(df) - len(valid))
    return valid, missing_counts, n_dropped


def _run_single_sample_worker(task: Tuple[int, float, float, float, float, float, int]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Evaluate one isolated 1-DOF candidate design point cleanly inside a worker process."""
    idx, at_cm2, ar0, ar_max, ballast, tau_ms, max_iterations = task
    phys_cap = compute_physical_armax_for_throat(at_cm2)
    generated_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with _isolated_solver_globals():
        try:
            trial = build_trial_params(at_cm2, ar0, ar_max, ballast, tau_ms)
            res = compare_nozzles(trial, max_iterations=max_iterations, force_1dof=True)
        except Exception:
            return None, "exception"

        if not bool(res.get("coupling", {}).get("converged", False)):
            return None, "not_converged"

        fx_ap = float(res["fixed"]["apogee"])
        ad_ap = float(res["adaptive"]["apogee"])
        if not (math.isfinite(fx_ap) and math.isfinite(ad_ap)) or fx_ap <= 0.0 or ad_ap <= 0.0:
            return None, "non_physical"

        arl = res.get("areaRatioLimits", {})
        row = {
            "sample_id": idx,
            "At_cm2": round(float(trial["At"]) * 1e4, 5),
            "AR0": round(float(trial["AR0"]), 5),
            "ARmax": round(float(trial["ARmax"]), 5),
            "ballast_kg": round(float(ballast), 5),
            "tau_ms": round(float(tau_ms), 4),
            "phys_armax": round(phys_cap, 4),
            "fixed_apogee_km": round(fx_ap / 1000.0, 5),
            "adaptive_apogee_km": round(ad_ap / 1000.0, 5),
            "gain_pct": round(100.0 * (ad_ap - fx_ap) / fx_ap, 5),
            "hw_limited_pct": round(float(arl.get("percentBurnHardwareLimited", 0.0)), 4),
            "picard_iterations": int(res["coupling"].get("iterationsUsed", 0)),
            "generated_utc": generated_utc,
        }
        return row, None


def generate_surrogate_dataset(
    n_samples: int = 64,
    seed: int = 42,
    out_path: Optional[pathlib.Path] = None,
    max_iterations: int = 4,
    n_workers: Optional[int] = None,
) -> SurrogateDatasetResult:
    """Sample LHS design vectors inside airframe geometry bounds using untouched 1-DOF Picard."""
    if n_samples < 30:
        raise ValueError("n_samples must be at least 30 for train/cal/test splitting")

    target_path = pathlib.Path(out_path) if out_path is not None else DEFAULT_DATASET_PATH
    sampler = qmc.LatinHypercube(d=5, seed=seed)
    unit = sampler.random(n=n_samples)

    candidates: List[Tuple[float, float, float, float, float]] = [
        (
            round(float(cast(float, AUTHORITATIVE_MISSION_PRESET["At"])) * 1e4, 4),
            round(float(cast(float, AUTHORITATIVE_MISSION_PRESET["AR0"])), 4),
            round(float(cast(float, AUTHORITATIVE_MISSION_PRESET["ARmax"])), 4),
            0.0,
            round(float(cast(float, AUTHORITATIVE_MISSION_PRESET.get("tau", 0.005) or 0.005)) * 1000.0, 3),
        )
    ]

    at_lo, at_hi = FEATURE_BOX["At_cm2"]
    bal_lo, bal_hi = FEATURE_BOX["ballast_kg"]
    tau_lo, tau_hi = FEATURE_BOX["tau_ms"]

    for u_at, u_ar0, u_armax, u_bal, u_tau in unit:
        at_cm2 = at_lo + float(u_at) * (at_hi - at_lo)
        phys_cap = compute_physical_armax_for_throat(at_cm2)
        ar0_hi = min(FEATURE_BOX["AR0"][1], phys_cap - 12.0)
        ar0_lo = min(FEATURE_BOX["AR0"][0], ar0_hi - 2.0)
        ar0 = ar0_lo + float(u_ar0) * max(ar0_hi - ar0_lo, 1.0)
        armax_lo = max(ar0 + 4.0, 24.0)
        armax_hi = max(armax_lo + 1.0, phys_cap)
        ar_max = armax_lo + float(u_armax) * (armax_hi - armax_lo)
        ballast = bal_lo + float(u_bal) * (bal_hi - bal_lo)
        # Log-uniform tau sampling gives dense coverage in fast servo regime (2-25 ms) + slow tail.
        log_tau = math.log(tau_lo) + float(u_tau) * (math.log(tau_hi) - math.log(tau_lo))
        tau_ms = math.exp(log_tau)
        candidates.append((at_cm2, ar0, ar_max, ballast, tau_ms))

    tasks = [
        (idx, at_cm2, ar0, ar_max, ballast, tau_ms, max_iterations)
        for idx, (at_cm2, ar0, ar_max, ballast, tau_ms) in enumerate(candidates)
    ]
    workers = n_workers if n_workers is not None else min(6, max(1, (os.cpu_count() or 2) - 1))

    rows: List[Dict[str, Any]] = []
    rejected = {"exception": 0, "not_converged": 0, "non_physical": 0}

    if workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_single_sample_worker, task) for task in tasks]
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                row, err = fut.result()
                done += 1
                if row is not None:
                    rows.append(row)
                elif err is not None:
                    rejected[err] += 1
                if done % 10 == 0 or done == len(tasks):
                    print(f"[ml.dataset] completed {done}/{len(tasks)} LHS 1-DOF evaluations (valid={len(rows)})", flush=True)
        rows.sort(key=lambda r: int(r["sample_id"]))
    else:
        for task in tasks:
            row, err = _run_single_sample_worker(task)
            if row is not None:
                rows.append(row)
            elif err is not None:
                rejected[err] += 1

    raw_df = pd.DataFrame(rows)
    valid_df, missing_counts, n_dropped = validate_dataset_schema(raw_df)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(".csv.tmp")
    valid_df.to_csv(tmp_path, index=False)
    tmp_path.replace(target_path)

    return SurrogateDatasetResult(
        df=valid_df,
        dataset_path=target_path,
        n_attempted=len(candidates),
        n_converged=len(valid_df),
        n_rejected=sum(rejected.values()) + n_dropped,
        rejection_counts=rejected,
        missing_values=missing_counts,
    )


def load_surrogate_dataset(path: Optional[pathlib.Path] = None) -> pd.DataFrame:
    """Load validated surrogate dataset CSV from disk."""
    src = pathlib.Path(path) if path is not None else DEFAULT_DATASET_PATH
    if not src.exists():
        raise FileNotFoundError(f"Surrogate dataset not found at {src}")
    valid_df, _, _ = validate_dataset_schema(pd.read_csv(src))
    return valid_df
