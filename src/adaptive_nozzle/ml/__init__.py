"""Additive Deep MLP & Conformal Uncertainty Surrogate for AR75 1-DOF Design Exploration.

Strictly non-authoritative read-only layer: trains on converged 1-DOF Picard
simulations, enforces convex-hull out-of-distribution bounds and split-conformal
90% intervals, and keeps all physics solvers and V&V/UQ baselines untouched.
"""
from __future__ import annotations

from adaptive_nozzle.ml.dataset import (
    DEFAULT_DATASET_PATH,
    SURROGATE_FEATURES,
    SURROGATE_TARGETS,
    SurrogateDatasetResult,
    compute_physical_armax_for_throat,
    generate_surrogate_dataset,
    load_surrogate_dataset,
    validate_dataset_schema,
)
from adaptive_nozzle.ml.surrogate import (
    DEFAULT_BUNDLE_PATH,
    DEFAULT_EVAL_REPORT_PATH,
    SurrogateBundle,
    SurrogatePrediction,
    evaluate_design_point_with_physics,
    load_or_train_surrogate,
    predict_with_conformal_guard,
    train_and_calibrate_surrogate,
)

__all__ = [
    "DEFAULT_BUNDLE_PATH",
    "DEFAULT_DATASET_PATH",
    "DEFAULT_EVAL_REPORT_PATH",
    "SURROGATE_FEATURES",
    "SURROGATE_TARGETS",
    "SurrogateBundle",
    "SurrogateDatasetResult",
    "SurrogatePrediction",
    "compute_physical_armax_for_throat",
    "evaluate_design_point_with_physics",
    "generate_surrogate_dataset",
    "load_or_train_surrogate",
    "load_surrogate_dataset",
    "predict_with_conformal_guard",
    "train_and_calibrate_surrogate",
    "validate_dataset_schema",
]
