"""Multi-model conformal ML surrogate with Delaunay convex-hull OOD guard and physics verification."""
from __future__ import annotations

import datetime
import json
import math
import pathlib
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, cast

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, QhullError
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from adaptive_nozzle.ml.dataset import (
    DEFAULT_DATASET_PATH,
    FEATURE_BOX,
    ROOT_DIR,
    SURROGATE_FEATURES,
    SURROGATE_TARGETS,
    _isolated_solver_globals,
    build_trial_params,
    compute_physical_armax_for_throat,
    generate_surrogate_dataset,
    load_surrogate_dataset,
    validate_dataset_schema,
)
from adaptive_nozzle.simulation.picard_solver import compare_nozzles

DEFAULT_BUNDLE_PATH = ROOT_DIR / "outputs" / "data" / "surrogate_bundle.joblib"
DEFAULT_EVAL_REPORT_PATH = ROOT_DIR / "outputs" / "reports" / "surrogate_eval_report.json"


def _add_engineered_features(X: np.ndarray) -> np.ndarray:
    """Transform 5 raw physical knobs into 8 engineered modeling features (stateless)."""
    arr = np.asarray(X, dtype=np.float64)
    at_cm2 = np.clip(arr[:, 0], 1.0, None)
    ar0 = np.clip(arr[:, 1], 1.0, None)
    ar_max = np.clip(arr[:, 2], 1.0, None)
    ballast_kg = arr[:, 3]
    tau_ms = np.clip(arr[:, 4], 0.0, None)

    expansion_ratio = ar_max / ar0
    dry_mass_total = 64.32 + ballast_kg
    armax_over_at = ar_max / at_cm2
    log_tau = np.log1p(tau_ms)
    return np.column_stack([arr, expansion_ratio, dry_mass_total, armax_over_at, log_tau])


@dataclass
class SurrogateBundle:
    """Serialized calibrated surrogate bundle with OOD hull and evaluation ledger."""

    feature_names: Tuple[str, ...]
    target_names: Tuple[str, ...]
    best_model_name: str
    best_model: Any
    models: Dict[str, Any]
    hull_scaler: StandardScaler
    hull_Z: np.ndarray
    hull_delaunay: Optional[Delaunay]
    z_min: np.ndarray
    z_max: np.ndarray
    tau_sparse: float
    conformal_q90: np.ndarray
    sparse_multiplier: float
    eval_report: Dict[str, Any]


@dataclass(frozen=True)
class SurrogatePrediction:
    """Single-point surrogate estimate with 90% conformal bounds and OOD guard verdict."""

    fixed_apogee_km: float
    adaptive_apogee_km: float
    gain_pct: float
    gain_lo_pct: float
    gain_hi_pct: float
    adaptive_lo_km: float
    adaptive_hi_km: float
    hw_limited_pct: float
    phys_armax: float
    ood_status: str
    ood_symbol: str
    ood_message: str
    model_used: str
    inference_ms: float


def _build_candidate_estimators(random_state: int = 42) -> Dict[str, Any]:
    """Create baseline, ensemble, and Deep MLP multi-output regression pipelines."""
    featurizer = FunctionTransformer(_add_engineered_features, validate=False)

    def _wrap(core_reg: Any, scale_y: bool = True) -> Any:
        pipe = Pipeline([
            ("features", featurizer),
            ("scaler", StandardScaler()),
            ("reg", core_reg),
        ])
        if not scale_y:
            return pipe
        return TransformedTargetRegressor(regressor=pipe, transformer=StandardScaler())

    return {
        "NaiveMean": DummyRegressor(strategy="mean"),
        "RidgeBaseline": _wrap(Ridge(alpha=1.0), scale_y=True),
        "RandomForest": _wrap(
            RandomForestRegressor(n_estimators=220, max_depth=14, min_samples_leaf=2, random_state=random_state, n_jobs=-1),
            scale_y=False,
        ),
        "DeepMLP": _wrap(
            MLPRegressor(
                hidden_layer_sizes=(96, 64, 32),
                activation="relu",
                alpha=1e-2,
                learning_rate_init=2e-3,
                max_iter=1200,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=30,
                random_state=random_state,
            ),
            scale_y=True,
        ),
    }


def _bootstrap_mae_ci(y_true: np.ndarray, y_pred: np.ndarray, seed: int = 42, n_boot: int = 600) -> Tuple[float, float]:
    """Compute non-parametric 95% bootstrap CI around MAE on held-out test errors."""
    abs_err = np.abs(y_true - y_pred)
    n = len(abs_err)
    if n < 2:
        val = float(np.mean(abs_err)) if n == 1 else 0.0
        return val, val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = abs_err[idx].mean(axis=1)
    return float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def _slice_error_breakdown(df_test: pd.DataFrame, preds_test: np.ndarray) -> List[Dict[str, Any]]:
    """Evaluate held-out error across operational ARmax and servo-latency regimes."""
    gain_idx = SURROGATE_TARGETS.index("gain_pct")
    adap_idx = SURROGATE_TARGETS.index("adaptive_apogee_km")
    y_gain = df_test["gain_pct"].to_numpy(dtype=float)
    y_adap = df_test["adaptive_apogee_km"].to_numpy(dtype=float)
    p_gain = preds_test[:, gain_idx]
    p_adap = preds_test[:, adap_idx]

    slices: List[Tuple[str, np.ndarray]] = [
        ("ARmax < 55", (df_test["ARmax"] < 55.0).to_numpy()),
        ("ARmax >= 55", (df_test["ARmax"] >= 55.0).to_numpy()),
        ("Fast servo (tau < 20 ms)", (df_test["tau_ms"] < 20.0).to_numpy()),
        ("Slow servo (tau >= 20 ms)", (df_test["tau_ms"] >= 20.0).to_numpy()),
    ]
    out: List[Dict[str, Any]] = []
    for label, mask in slices:
        n_s = int(mask.sum())
        if n_s == 0:
            continue
        out.append({
            "slice": label,
            "n": n_s,
            "gain_mae_pct": round(float(np.mean(np.abs(y_gain[mask] - p_gain[mask]))), 4),
            "adaptive_mae_km": round(float(np.mean(np.abs(y_adap[mask] - p_adap[mask]))), 4),
        })
    return out


def _fit_ood_hull(X_train: np.ndarray) -> Tuple[StandardScaler, np.ndarray, Optional[Delaunay], np.ndarray, np.ndarray, float]:
    """Fit scaler-normalized Delaunay convex hull and k-NN sparsity threshold on X_train only."""
    scaler = StandardScaler().fit(X_train)
    Z = scaler.transform(X_train)
    z_min = Z.min(axis=0)
    z_max = Z.max(axis=0)
    hull: Optional[Delaunay] = None
    if Z.shape[0] > Z.shape[1] + 1:
        try:
            hull = Delaunay(Z, qhull_options="QJ")
        except QhullError:
            hull = None

    k_nn = min(5, max(1, Z.shape[0] - 1))
    dists = np.linalg.norm(Z[:, None, :] - Z[None, :, :], axis=2)
    np.fill_diagonal(dists, np.inf)
    knn_means = np.sort(dists, axis=1)[:, :k_nn].mean(axis=1)
    tau_sparse = float(np.percentile(knn_means, 90.0)) if len(knn_means) else float("inf")
    return scaler, Z, hull, z_min, z_max, tau_sparse


def train_and_calibrate_surrogate(
    df: pd.DataFrame,
    bundle_path: Optional[pathlib.Path] = None,
    report_path: Optional[pathlib.Path] = None,
    random_state: int = 42,
) -> SurrogateBundle:
    """Split strictly into train/cal/test, benchmark models via 5-fold CV, calibrate conformal q90."""
    valid_df, missing_counts, n_dropped = validate_dataset_schema(df)
    if len(valid_df) < 30:
        raise ValueError(f"Need at least 30 valid rows to train/calibrate surrogate, got {len(valid_df)}")

    # Strict 60 / 20 / 20 split BEFORE any scaler, hull, or estimator sees test/cal rows.
    idx_all = np.arange(len(valid_df))
    idx_tr_cal, idx_te = train_test_split(idx_all, test_size=0.20, random_state=random_state)
    idx_tr, idx_cal = train_test_split(idx_tr_cal, test_size=0.25, random_state=random_state)

    X_all = valid_df[list(SURROGATE_FEATURES)].to_numpy(dtype=np.float64)
    Y_all = valid_df[list(SURROGATE_TARGETS)].to_numpy(dtype=np.float64)

    X_tr, Y_tr = X_all[idx_tr], Y_all[idx_tr]
    X_cal, Y_cal = X_all[idx_cal], Y_all[idx_cal]
    X_te, Y_te = X_all[idx_te], Y_all[idx_te]

    gain_idx = SURROGATE_TARGETS.index("gain_pct")
    adap_idx = SURROGATE_TARGETS.index("adaptive_apogee_km")

    candidates = _build_candidate_estimators(random_state=random_state)
    kf = KFold(n_splits=min(5, len(X_tr)), shuffle=True, random_state=random_state)

    fitted_models: Dict[str, Any] = {}
    comparison_rows: List[Dict[str, Any]] = []
    cal_residuals_by_model: Dict[str, np.ndarray] = {}
    test_preds_by_model: Dict[str, np.ndarray] = {}

    for name, template in candidates.items():
        oof = np.full_like(Y_tr, np.nan)
        for tr_fold, val_fold in kf.split(X_tr):
            fold_est = clone(template)
            fold_est.fit(X_tr[tr_fold], Y_tr[tr_fold])
            oof[val_fold] = fold_est.predict(X_tr[val_fold])

        cv_gain_mae = float(mean_absolute_error(Y_tr[:, gain_idx], oof[:, gain_idx]))
        cv_gain_rmse = float(root_mean_squared_error(Y_tr[:, gain_idx], oof[:, gain_idx]))
        cv_gain_r2 = float(r2_score(Y_tr[:, gain_idx], oof[:, gain_idx]))
        cv_adap_mae = float(mean_absolute_error(Y_tr[:, adap_idx], oof[:, adap_idx]))
        cv_adap_r2 = float(r2_score(Y_tr[:, adap_idx], oof[:, adap_idx]))

        full_est = clone(template)
        full_est.fit(X_tr, Y_tr)
        fitted_models[name] = full_est

        cal_pred = np.asarray(full_est.predict(X_cal), dtype=np.float64)
        cal_res = np.abs(Y_cal - cal_pred)
        cal_residuals_by_model[name] = cal_res

        t0 = time.perf_counter()
        te_pred = np.asarray(full_est.predict(X_te), dtype=np.float64)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        test_preds_by_model[name] = te_pred

        te_gain_mae = float(mean_absolute_error(Y_te[:, gain_idx], te_pred[:, gain_idx]))
        te_gain_r2 = float(r2_score(Y_te[:, gain_idx], te_pred[:, gain_idx]))
        te_adap_mae = float(mean_absolute_error(Y_te[:, adap_idx], te_pred[:, adap_idx]))
        ci_lo, ci_hi = _bootstrap_mae_ci(Y_te[:, gain_idx], te_pred[:, gain_idx], seed=random_state)

        comparison_rows.append({
            "model": name,
            "cv_gain_mae_pct": round(cv_gain_mae, 4),
            "cv_gain_rmse_pct": round(cv_gain_rmse, 4),
            "cv_gain_r2": round(cv_gain_r2, 4),
            "cv_adaptive_mae_km": round(cv_adap_mae, 4),
            "cv_adaptive_r2": round(cv_adap_r2, 4),
            "test_gain_mae_pct": round(te_gain_mae, 4),
            "test_gain_mae_ci95_pct": [round(ci_lo, 4), round(ci_hi, 4)],
            "test_gain_r2": round(te_gain_r2, 4),
            "test_adaptive_mae_km": round(te_adap_mae, 4),
            "batch_infer_ms": round(infer_ms, 3),
        })

    non_naive = [r for r in comparison_rows if r["model"] != "NaiveMean"]
    best_row = min(non_naive, key=lambda r: float(r["cv_gain_mae_pct"]))
    best_name = str(best_row["model"])
    best_model = fitted_models[best_name]

    # Split-conformal 90% quantile computed strictly on calibration split residuals.
    cal_abs = cal_residuals_by_model[best_name]
    n_cal = cal_abs.shape[0]
    conformal_lvl = min(1.0, math.ceil((n_cal + 1) * 0.90) / max(n_cal, 1))
    conformal_q90 = np.quantile(cal_abs, conformal_lvl, axis=0)

    te_best_pred = test_preds_by_model[best_name]
    te_best_abs = np.abs(Y_te - te_best_pred)
    emp_cov_gain = float(np.mean(te_best_abs[:, gain_idx] <= conformal_q90[gain_idx]))
    emp_cov_adap = float(np.mean(te_best_abs[:, adap_idx] <= conformal_q90[adap_idx]))

    hull_scaler, hull_Z, hull_del, z_min, z_max, tau_sparse = _fit_ood_hull(X_tr)
    slice_rows = _slice_error_breakdown(valid_df.iloc[idx_te], te_best_pred)

    # Single-point latency benchmark
    x_probe = X_te[:1]
    t0_one = time.perf_counter()
    for _ in range(50):
        best_model.predict(x_probe)
    single_infer_ms = ((time.perf_counter() - t0_one) / 50.0) * 1000.0

    eval_report: Dict[str, Any] = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_summary": {
            "n_total": int(len(valid_df)),
            "n_train": int(len(X_tr)),
            "n_cal": int(len(X_cal)),
            "n_test": int(len(X_te)),
            "n_dropped_invalid": int(n_dropped),
            "missing_counts": missing_counts,
            "features": list(SURROGATE_FEATURES),
            "targets": list(SURROGATE_TARGETS),
        },
        "best_model": best_name,
        "model_comparison": comparison_rows,
        "conformal_calibration": {
            "target_coverage": 0.90,
            "q90_fixed_km": round(float(conformal_q90[0]), 4),
            "q90_adaptive_km": round(float(conformal_q90[1]), 4),
            "q90_gain_pct": round(float(conformal_q90[gain_idx]), 4),
            "q90_hw_limited_pct": round(float(conformal_q90[3]), 4),
            "test_empirical_coverage_gain": round(emp_cov_gain, 3),
            "test_empirical_coverage_adaptive": round(emp_cov_adap, 3),
            "sparse_multiplier": 1.5,
        },
        "slice_errors_test": slice_rows,
        "single_point_infer_ms": round(single_infer_ms, 3),
        "scope_notice": (
            "Non-authoritative 1-DOF surrogate trained strictly for fast interactive design exploration; "
            "authoritative mission KPIs, 6-DOF RocketPy telemetry, and NASA-STD-7009A ledgers remain unchanged."
        ),
    }

    bundle = SurrogateBundle(
        feature_names=SURROGATE_FEATURES,
        target_names=SURROGATE_TARGETS,
        best_model_name=best_name,
        best_model=best_model,
        models=fitted_models,
        hull_scaler=hull_scaler,
        hull_Z=hull_Z,
        hull_delaunay=hull_del,
        z_min=z_min,
        z_max=z_max,
        tau_sparse=tau_sparse,
        conformal_q90=np.asarray(conformal_q90, dtype=np.float64),
        sparse_multiplier=1.5,
        eval_report=eval_report,
    )

    out_bundle = pathlib.Path(bundle_path) if bundle_path is not None else DEFAULT_BUNDLE_PATH
    out_bundle.parent.mkdir(parents=True, exist_ok=True)
    tmp_b = out_bundle.with_suffix(".joblib.tmp")
    joblib.dump(bundle, tmp_b)
    tmp_b.replace(out_bundle)

    out_report = pathlib.Path(report_path) if report_path is not None else DEFAULT_EVAL_REPORT_PATH
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(eval_report, indent=2), encoding="utf-8")

    return bundle


def load_or_train_surrogate(
    dataset_path: Optional[pathlib.Path] = None,
    bundle_path: Optional[pathlib.Path] = None,
    report_path: Optional[pathlib.Path] = None,
    n_samples: int = 64,
) -> SurrogateBundle:
    """Load precomputed surrogate bundle from disk, or generate/train if missing."""
    b_path = pathlib.Path(bundle_path) if bundle_path is not None else DEFAULT_BUNDLE_PATH
    if b_path.exists():
        loaded = cast(SurrogateBundle, joblib.load(b_path))
        if (
            isinstance(loaded, SurrogateBundle)
            and tuple(loaded.feature_names) == SURROGATE_FEATURES
            and tuple(loaded.target_names) == SURROGATE_TARGETS
        ):
            return loaded

    d_path = pathlib.Path(dataset_path) if dataset_path is not None else DEFAULT_DATASET_PATH
    if d_path.exists():
        df = load_surrogate_dataset(d_path)
    else:
        ds_res = generate_surrogate_dataset(n_samples=n_samples, out_path=d_path)
        df = ds_res.df

    return train_and_calibrate_surrogate(df, bundle_path=b_path, report_path=report_path)


def check_ood_status(
    bundle: SurrogateBundle,
    at_cm2: float,
    ar0: float,
    ar_max: float,
    ballast_kg: float,
    tau_ms: float,
) -> Tuple[str, str, str, float]:
    """Evaluate geometric validity, box bounds, Delaunay convex hull, and k-NN density."""
    phys_armax = compute_physical_armax_for_throat(at_cm2)
    if ar0 <= 1.0 or ar_max <= ar0 + 1.0:
        return "OUT_OF_ENVELOPE", "OUT", f"Invalid expansion ratio interval (ARmax {ar_max:.1f} <= AR0 {ar0:.1f}).", phys_armax
    if ar_max > phys_armax + 1e-6:
        return (
            "OUT_OF_ENVELOPE",
            "OUT",
            f"Requested ARmax={ar_max:.1f} exceeds physical 0.95*D limit ({phys_armax:.1f}) at At={at_cm2:.1f} cm2.",
            phys_armax,
        )

    vals = [at_cm2, ar0, ar_max, ballast_kg, tau_ms]
    for name, v in zip(SURROGATE_FEATURES, vals, strict=True):
        if not math.isfinite(v):
            return "OUT_OF_ENVELOPE", "OUT", f"Non-finite input {name}={v!r}.", phys_armax
        lo, hi = FEATURE_BOX[name]
        if name != "ARmax" and (v < lo - 1e-6 or v > hi + 1e-6):
            return (
                "OUT_OF_ENVELOPE",
                "OUT",
                f"{name}={v:.2f} sits outside training range [{lo:.1f}, {hi:.1f}].",
                phys_armax,
            )

    x_row = np.array([[at_cm2, ar0, ar_max, ballast_kg, tau_ms]], dtype=np.float64)
    z = bundle.hull_scaler.transform(x_row)[0]
    eps = 1e-6
    in_box = bool(np.all((z >= bundle.z_min - eps) & (z <= bundle.z_max + eps)))
    in_hull = in_box if bundle.hull_delaunay is None else bool(bundle.hull_delaunay.find_simplex(z) >= 0)
    dists = np.linalg.norm(bundle.hull_Z - z, axis=1)
    min_dist = float(np.min(dists))
    k_nn = min(5, bundle.hull_Z.shape[0])
    knn_dist = float(np.sort(dists)[:k_nn].mean())

    if in_box and in_hull:
        if knn_dist <= bundle.tau_sparse:
            return "COVERED", "OK", f"Inside calibrated 1-DOF convex hull (5-NN dist {knn_dist:.2f} <= {bundle.tau_sparse:.2f}).", phys_armax
        return (
            "SPARSE",
            "WARN",
            f"Inside training convex hull in sparse region (5-NN dist {knn_dist:.2f} > {bundle.tau_sparse:.2f}); 1.5x conformal band applied.",
            phys_armax,
        )

    if min_dist <= bundle.tau_sparse:
        return (
            "SPARSE",
            "WARN",
            f"Boundary point within manifold radius of training data (nearest dist {min_dist:.2f} <= {bundle.tau_sparse:.2f}); 1.5x conformal band applied.",
            phys_armax,
        )

    return (
        "OUT_OF_ENVELOPE",
        "OUT",
        "Point lies outside the training convex hull (extrapolation uncalibrated; verify with exact 1-DOF).",
        phys_armax,
    )


def predict_with_conformal_guard(
    bundle: SurrogateBundle,
    at_cm2: float,
    ar0: float,
    ar_max: float,
    ballast_kg: float,
    tau_ms: float,
    model_name: Optional[str] = None,
) -> SurrogatePrediction:
    """Run sub-millisecond surrogate prediction paired with OOD guard and 90% conformal interval."""
    chosen = model_name if (model_name and model_name in bundle.models) else bundle.best_model_name
    est = bundle.models[chosen]
    status, symbol, msg, phys_armax = check_ood_status(bundle, at_cm2, ar0, ar_max, ballast_kg, tau_ms)

    x_row = np.array([[at_cm2, ar0, ar_max, ballast_kg, tau_ms]], dtype=np.float64)
    t0 = time.perf_counter()
    pred = np.asarray(est.predict(x_row), dtype=np.float64)[0]
    infer_ms = (time.perf_counter() - t0) * 1000.0

    mult = bundle.sparse_multiplier if status in ("SPARSE", "OUT_OF_ENVELOPE") else 1.0
    q_eff = bundle.conformal_q90 * mult
    adap_km = float(pred[1])
    gain_pct = float(pred[2])
    hw_pct = float(np.clip(pred[3], 0.0, 100.0))

    return SurrogatePrediction(
        fixed_apogee_km=float(pred[0]),
        adaptive_apogee_km=adap_km,
        gain_pct=gain_pct,
        gain_lo_pct=float(gain_pct - q_eff[2]),
        gain_hi_pct=float(gain_pct + q_eff[2]),
        adaptive_lo_km=float(adap_km - q_eff[1]),
        adaptive_hi_km=float(adap_km + q_eff[1]),
        hw_limited_pct=hw_pct,
        phys_armax=phys_armax,
        ood_status=status,
        ood_symbol=symbol,
        ood_message=msg,
        model_used=chosen,
        inference_ms=round(infer_ms, 3),
    )


def evaluate_design_point_with_physics(
    at_cm2: float,
    ar0: float,
    ar_max: float,
    ballast_kg: float,
    tau_ms: float,
    max_iterations: int = 6,
    lock_ctx: Optional[Callable[[], Any]] = None,
) -> Dict[str, Any]:
    """Run the untouched 1-DOF Picard solver at a candidate point to cross-check the surrogate."""
    ctx = lock_ctx() if lock_ctx is not None else _isolated_solver_globals()
    with ctx:
        t0 = time.perf_counter()
        trial = build_trial_params(at_cm2, ar0, ar_max, ballast_kg, tau_ms)
        res = compare_nozzles(trial, max_iterations=max_iterations, force_1dof=True)
        elapsed_s = time.perf_counter() - t0

    fx_km = float(res["fixed"]["apogee"]) / 1000.0
    ad_km = float(res["adaptive"]["apogee"]) / 1000.0
    gain_pct = 100.0 * (ad_km - fx_km) / max(fx_km, 1e-9)
    arl = res.get("areaRatioLimits", {})
    return {
        "converged": bool(res.get("coupling", {}).get("converged", False)),
        "fixed_apogee_km": fx_km,
        "adaptive_apogee_km": ad_km,
        "gain_pct": gain_pct,
        "hw_limited_pct": float(arl.get("percentBurnHardwareLimited", 0.0)),
        "elapsed_s": round(elapsed_s, 3),
    }
