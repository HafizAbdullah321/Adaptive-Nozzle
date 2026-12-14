"""Backwards-compatible UI state façade re-exporting focused CAD, export, and simulation adapters."""
from __future__ import annotations

import platform
from typing import Any, Dict

import numpy as np
import plotly
import streamlit as st

from adaptive_nozzle.cad.radial_nozzle_cad_exporter import build_radial_nozzle_cad_spec
from adaptive_nozzle.ui.analysis_adapters import (
    build_custom_params,
    compute_break_even_mechanism_mass_kg,
    compute_live_cad_spec_and_metrics,
    compute_live_cad_spec_cached,
    compute_mission_sizing_point,
    compute_radial_flex_mechanics,
    compute_region_breakdown,
    evaluate_solid_motor_suite,
    get_cached_ml_surrogate,
    load_authoritative_cache,
    predict_ml_surrogate_point,
    run_bounded_parametric_sweep,
    run_cached_simulation,
    run_live_vv_audit,
    run_simulation_uncached,
    verify_surrogate_point_exact,
)
from adaptive_nozzle.ui.cad_exports import (
    export_cad_bytes,
    export_complete_engineering_pack_zip,
    export_radial_blueprint_bytes,
    export_radial_cad_bytes,
    save_cad_artifacts_to_disk,
    serialize_active_telemetry,
)
from adaptive_nozzle.ui.cad_viewer import (
    DEFAULT_RADIAL_VISIBLE_LAYERS,
    DEFAULT_VISIBLE_LAYERS,
    LAYER_COLORS,
    LAYER_DESCRIPTIONS,
    RADIAL_LAYER_COLORS,
    RADIAL_LAYER_DESCRIPTIONS,
    _add_mesh3d_layers_to_fig,
    _build_cached_scene,
    _cached_layer_mesh_arrays,
    _cached_radial_layer_mesh_arrays,
    _filter_tris_z_window,
    _scene_cache_key,
    cad_scene_to_plotly_figure,
    compute_deploy_fraction,
)
from adaptive_nozzle.ui.job_runner import active_job_count
from adaptive_nozzle.ui.run_store import get_store_stats
from adaptive_nozzle.ui.solver_guard import (
    _SOLVER_LOCK,
    ALLOWED_CONTOUR_TYPES,
    ALLOWED_CONTROL_LAWS,
    ALLOWED_MASS_TIERS,
    ALLOWED_SYNC_ARCHS,
    CONTROL_LAW_LABELS,
    MASS_TIER_LABELS,
    PRESET_DICTS,
    PRESET_LABELS,
    ROOT_DIR,
    SYNC_ARCH_LABELS,
    _restore_globals,
    _snapshot_globals,
    solver_session_guard,
    validate_ui_params,
)
from adaptive_nozzle.ui.solver_guard import (
    CACHE_TTL as _CACHE_TTL,
)


def collect_runtime_telemetry(cache: Dict[str, Any], active: Dict[str, Any]) -> Dict[str, Any]:
    """Return NFR runtime health, concurrency, security, and observability telemetry."""
    cred = cache.get("credibility") or {}
    store_stats = get_store_stats()
    return {
        "python": platform.python_version(),
        "streamlit": st.__version__,
        "plotly": plotly.__version__,
        "numpy": np.__version__,
        "cache_load_ms": cache.get("load_ms", 0.0),
        "cache_warnings": cache.get("warnings", []),
        "cache_ttl": _CACHE_TTL,
        "thread_lock": "_SOLVER_LOCK (threading.RLock active)",
        "xsrf_protection": "enabled",
        "telemetry_stats": "disabled",
        "burn_samples": int(len(active["burn_df"])) if active.get("burn_df") is not None else 0,
        "last_sim_elapsed_s": active.get("live_res", {}).get("elapsed_s") if active.get("live_res") else None,
        "source_sha256": cred.get("source_sha256", {}),
        "file_status": cache.get("file_status", {}),
        "sqlite_runs": store_stats.get("total_runs", 0),
        "sqlite_pinned": store_stats.get("pinned_runs", 0),
        "sqlite_db_kb": store_stats.get("db_kb", 0.0),
        "bg_jobs_running": active_job_count(),
    }


__all__ = [
    "ALLOWED_CONTOUR_TYPES",
    "ALLOWED_CONTROL_LAWS",
    "ALLOWED_MASS_TIERS",
    "ALLOWED_SYNC_ARCHS",
    "CONTROL_LAW_LABELS",
    "DEFAULT_RADIAL_VISIBLE_LAYERS",
    "DEFAULT_VISIBLE_LAYERS",
    "LAYER_COLORS",
    "LAYER_DESCRIPTIONS",
    "MASS_TIER_LABELS",
    "PRESET_DICTS",
    "PRESET_LABELS",
    "RADIAL_LAYER_COLORS",
    "RADIAL_LAYER_DESCRIPTIONS",
    "ROOT_DIR",
    "SYNC_ARCH_LABELS",
    "_CACHE_TTL",
    "_SOLVER_LOCK",
    "_add_mesh3d_layers_to_fig",
    "_build_cached_scene",
    "_cached_layer_mesh_arrays",
    "_cached_radial_layer_mesh_arrays",
    "_filter_tris_z_window",
    "_restore_globals",
    "_scene_cache_key",
    "_snapshot_globals",
    "build_custom_params",
    "build_radial_nozzle_cad_spec",
    "cad_scene_to_plotly_figure",
    "collect_runtime_telemetry",
    "compute_break_even_mechanism_mass_kg",
    "compute_deploy_fraction",
    "compute_live_cad_spec_and_metrics",
    "compute_live_cad_spec_cached",
    "compute_mission_sizing_point",
    "compute_radial_flex_mechanics",
    "compute_region_breakdown",
    "evaluate_solid_motor_suite",
    "export_cad_bytes",
    "export_complete_engineering_pack_zip",
    "export_radial_blueprint_bytes",
    "export_radial_cad_bytes",
    "get_cached_ml_surrogate",
    "load_authoritative_cache",
    "predict_ml_surrogate_point",
    "run_bounded_parametric_sweep",
    "run_cached_simulation",
    "run_live_vv_audit",
    "run_simulation_uncached",
    "save_cad_artifacts_to_disk",
    "serialize_active_telemetry",
    "solver_session_guard",
    "validate_ui_params",
    "verify_surrogate_point_exact",
]
