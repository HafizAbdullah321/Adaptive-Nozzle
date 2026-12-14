"""Unit tests for SQLite run persistence, background job runner, and global table filter."""
from __future__ import annotations

import json
import time

import pandas as pd
import pytest

from adaptive_nozzle.subsystems.hardware_and_presets import AUTHORITATIVE_MISSION_PRESET
from adaptive_nozzle.ui.job_runner import get_job_status, list_recent_jobs, submit_simulation_job
from adaptive_nozzle.ui.run_store import (
    delete_run,
    get_store_stats,
    init_run_store,
    list_saved_runs,
    load_saved_run,
    rename_run,
    save_simulation_run,
    seed_authoritative_baseline_run,
    set_run_pinned,
)
from adaptive_nozzle.ui.theme_utils import filter_rows_by_query


def _sample_sim_result(adp_km: float = 995.4, mode: str = "Live 1-DOF ISA Sweep") -> dict:
    burn_df = pd.DataFrame({
        "time": [0.0, 20.0, 47.39],
        "adaptiveAreaRatio": [15.13, 62.0, 75.0],
        "fixedAreaRatio": [15.13, 15.13, 15.13],
        "adaptiveTotalThrust": [14000.0, 15200.0, 11000.0],
        "fixedTotalThrust": [14000.0, 14100.0, 10200.0],
    })
    fl_df = pd.DataFrame({
        "t": [0.0, 50.0, 600.0],
        "altitude": [0.0, 65000.0, adp_km * 1000.0],
        "velocity": [0.0, 2400.0, 0.0],
        "acceleration": [30.0, -9.8, -9.8],
        "pressure": [101325.0, 20.0, 0.0],
    })
    return {
        "source_mode": mode,
        "elapsed_s": 0.42,
        "fixed_apogee_km": 933.65,
        "adaptive_apogee_km": adp_km,
        "net_gain_km": adp_km - 933.65,
        "net_gain_pct": 100.0 * (adp_km - 933.65) / 933.65,
        "impulse_fixed_Ns": 715738.0,
        "impulse_adaptive_Ns": 745467.8,
        "isp_fixed_s": 300.17,
        "isp_adaptive_s": 312.63,
        "ar0": 15.125,
        "ar_max": 75.0,
        "burn_df": burn_df,
        "fixed_flight_df": fl_df,
        "adaptive_flight_df": fl_df,
    }


def test_sqlite_run_store_crud_and_security(tmp_path):
    """Verify SQLite run creation, compressed CSV round-trip, pin/rename/delete, and traversal guard."""
    db_p = tmp_path / "runs.db"
    runs_d = tmp_path / "runs"
    init_run_store(db_path=db_p, runs_dir=runs_d)

    pj = json.dumps(AUTHORITATIVE_MISSION_PRESET, default=float, sort_keys=True)
    seed_id = seed_authoritative_baseline_run(
        {"credibility": {"kpis": {"fixed_apogee_km": 933.65, "adaptive_apogee_km": 995.41}}, "burn_df": pd.DataFrame({"time": [0.0]})},
        pj,
        db_path=db_p,
        runs_dir=runs_d,
    )
    assert seed_id == "auth_6dof_baseline"
    # Baseline cannot be deleted
    assert delete_run("auth_6dof_baseline", db_path=db_p, runs_dir=runs_d) is False

    rid = save_simulation_run(
        _sample_sim_result(982.5),
        pj,
        label="Custom Test Run",
        pinned=False,
        db_path=db_p,
        runs_dir=runs_d,
    )
    listed = list_saved_runs(db_path=db_p, runs_dir=runs_d)
    assert any(r["run_id"] == rid and r["label"] == "Custom Test Run" for r in listed)

    loaded = load_saved_run(rid, db_path=db_p, runs_dir=runs_d)
    assert loaded is not None
    assert loaded["adaptive_apogee_km"] == pytest.approx(982.5)
    assert loaded["burn_df"] is not None and len(loaded["burn_df"]) == 3
    assert loaded["adaptive_flight_df"] is not None and len(loaded["adaptive_flight_df"]) == 3

    assert set_run_pinned(rid, True, db_path=db_p, runs_dir=runs_d) is True
    assert rename_run(rid, "Renamed Custom", db_path=db_p, runs_dir=runs_d) is True
    renamed = load_saved_run(rid, db_path=db_p, runs_dir=runs_d)
    assert renamed is not None
    assert renamed["label"] == "Renamed Custom"

    stats = get_store_stats(db_path=db_p, runs_dir=runs_d)
    assert stats["total_runs"] == 2
    assert stats["pinned_runs"] == 2

    with pytest.raises(ValueError, match="Invalid run_id"):
        load_saved_run("../escape", db_path=db_p, runs_dir=runs_d)

    assert delete_run(rid, db_path=db_p, runs_dir=runs_d) is True
    assert load_saved_run(rid, db_path=db_p, runs_dir=runs_d) is None


def test_background_job_runner_executes_and_saves_to_sqlite(tmp_path):
    """Verify non-blocking job submission completes, persists to SQLite, and captures failures cleanly."""
    db_p = tmp_path / "bg_runs.db"
    runs_d = tmp_path / "bg_runs"
    pj = json.dumps({"At": 8e-4, "AR0": 15.125, "ARmax": 75.0})

    def _fast_stub(pjson: str, force_1dof: bool = True, max_iterations: int = 5):
        _ = (pjson, force_1dof, max_iterations)
        time.sleep(0.05)
        return _sample_sim_result(991.2)

    jid = submit_simulation_job(
        pj,
        force_1dof=True,
        label="Stub BG Sweep",
        db_path=db_p,
        runs_dir=runs_d,
        runner_fn=_fast_stub,
    )
    deadline = time.perf_counter() + 5.0
    snap = get_job_status(jid)
    while snap and snap["status"] in ("queued", "running") and time.perf_counter() < deadline:
        time.sleep(0.03)
        snap = get_job_status(jid)

    assert snap is not None and snap["status"] == "completed"
    assert snap["saved_run_id"] is not None
    saved = load_saved_run(snap["saved_run_id"], db_path=db_p, runs_dir=runs_d)
    assert saved is not None and saved["adaptive_apogee_km"] == pytest.approx(991.2)

    def _boom(*_args, **_kwargs):
        raise RuntimeError("synthetic solver failure")

    bad_id = submit_simulation_job(pj, db_path=db_p, runs_dir=runs_d, runner_fn=_boom)
    deadline = time.perf_counter() + 5.0
    bad_snap = get_job_status(bad_id)
    while bad_snap and bad_snap["status"] in ("queued", "running") and time.perf_counter() < deadline:
        time.sleep(0.03)
        bad_snap = get_job_status(bad_id)
    assert bad_snap is not None and bad_snap["status"] == "failed"
    assert "synthetic solver failure" in (bad_snap["error"] or "")
    assert any(j["job_id"] == bad_id for j in list_recent_jobs())


def test_global_table_filter_helper():
    """Verify case-insensitive row filtering across views."""
    rows = [
        {"Check": "Thermal rail clearance", "Status": "PASS"},
        {"Check": "Ball screw L10 fatigue", "Status": "PASS"},
    ]
    assert len(filter_rows_by_query(rows, "thermal")) == 1
    assert len(filter_rows_by_query(rows, "pass")) == 2
    assert len(filter_rows_by_query(rows, "")) == 2
