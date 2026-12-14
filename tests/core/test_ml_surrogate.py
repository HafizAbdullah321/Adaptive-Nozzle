"""Tests for the non-authoritative Deep MLP & conformal ML surrogate layer."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from adaptive_nozzle.ml.dataset import (
    SURROGATE_FEATURES,
    SURROGATE_TARGETS,
    compute_physical_armax_for_throat,
    validate_dataset_schema,
)
from adaptive_nozzle.ml.surrogate import (
    evaluate_design_point_with_physics,
    predict_with_conformal_guard,
    train_and_calibrate_surrogate,
)
from adaptive_nozzle.simulation.motor_and_drag import MOTOR_MODEL
from adaptive_nozzle.simulation.nozzle_physics import NOZZLE_MODEL


def _synthetic_smooth_dataset(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for _ in range(n):
        at = float(rng.uniform(6.0, 13.0))
        phys_cap = compute_physical_armax_for_throat(at)
        ar0 = float(rng.uniform(10.0, min(20.0, phys_cap - 15.0)))
        armax = float(rng.uniform(ar0 + 8.0, phys_cap - 1.0))
        ballast = float(rng.uniform(0.0, 2.8))
        tau = float(rng.uniform(3.0, 90.0))

        fixed_km = 940.0 - 18.0 * ballast - 4.0 * (at - 8.0) + 0.4 * ar0
        gain_pct = 2.0 + 0.08 * (armax - ar0) - 0.015 * tau + float(rng.normal(0.0, 0.08))
        adap_km = fixed_km * (1.0 + gain_pct / 100.0)
        hw_lim = max(0.0, min(100.0, 100.0 - 0.8 * armax))
        rows.append({
            "At_cm2": at,
            "AR0": ar0,
            "ARmax": armax,
            "ballast_kg": ballast,
            "tau_ms": tau,
            "phys_armax": phys_cap,
            "fixed_apogee_km": fixed_km,
            "adaptive_apogee_km": adap_km,
            "gain_pct": gain_pct,
            "hw_limited_pct": hw_lim,
        })
    return pd.DataFrame(rows)


def test_schema_validation_filters_invalid_and_infeasible_rows() -> None:
    df = _synthetic_smooth_dataset(10)
    df.loc[0, "gain_pct"] = float("nan")
    df.loc[1, "ARmax"] = 500.0  # exceeds phys_armax
    cleaned, missing, n_dropped = validate_dataset_schema(df)
    assert missing["gain_pct"] == 1
    assert n_dropped == 2
    assert len(cleaned) == 8
    for col in SURROGATE_FEATURES + SURROGATE_TARGETS:
        assert np.all(np.isfinite(cleaned[col].to_numpy(dtype=float)))


def test_conformal_training_and_convex_hull_ood_guard(tmp_path) -> None:
    df = _synthetic_smooth_dataset(90)
    bundle = train_and_calibrate_surrogate(
        df,
        bundle_path=tmp_path / "bundle.joblib",
        report_path=tmp_path / "report.json",
    )
    assert bundle.best_model_name in ("DeepMLP", "RandomForest", "RidgeBaseline")
    comp = {r["model"]: r for r in bundle.eval_report["model_comparison"]}
    assert comp[bundle.best_model_name]["cv_gain_mae_pct"] < comp["NaiveMean"]["cv_gain_mae_pct"]
    assert comp["DeepMLP"]["test_gain_r2"] > 0.75

    # In-envelope prediction around median training sample
    med = df[list(SURROGATE_FEATURES)].median()
    in_pred = predict_with_conformal_guard(
        bundle,
        float(med["At_cm2"]),
        float(med["AR0"]),
        float(med["ARmax"]),
        float(med["ballast_kg"]),
        float(med["tau_ms"]),
    )
    assert in_pred.ood_status in ("COVERED", "SPARSE")
    assert in_pred.gain_lo_pct <= in_pred.gain_pct <= in_pred.gain_hi_pct
    assert in_pred.adaptive_lo_km <= in_pred.adaptive_apogee_km <= in_pred.adaptive_hi_km

    # Geometry-violating ARmax above airframe limit must be flagged OUT_OF_ENVELOPE
    ood_pred = predict_with_conformal_guard(bundle, 8.0, 15.1, 250.0, 0.0, 5.0)
    assert ood_pred.ood_status == "OUT_OF_ENVELOPE"

    # Out-of-box throat area must be flagged OUT_OF_ENVELOPE
    ood_at = predict_with_conformal_guard(bundle, 25.0, 15.1, 45.0, 0.0, 5.0)
    assert ood_at.ood_status == "OUT_OF_ENVELOPE"


def test_exact_physics_cross_check_preserves_global_state() -> None:
    snap_n = dict(NOZZLE_MODEL)
    snap_m = dict(MOTOR_MODEL)
    res = evaluate_design_point_with_physics(8.0, 15.1253, 75.0, 0.0, 5.0, max_iterations=4)
    assert res["converged"] is True
    assert math.isfinite(res["fixed_apogee_km"]) and res["fixed_apogee_km"] > 800.0
    assert math.isfinite(res["adaptive_apogee_km"]) and res["adaptive_apogee_km"] > res["fixed_apogee_km"]
    assert dict(NOZZLE_MODEL) == snap_n
    assert dict(MOTOR_MODEL) == snap_m
