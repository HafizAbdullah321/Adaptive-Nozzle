"""Non-blocking background solver runner for long-running 1-DOF/6-DOF simulations."""
from __future__ import annotations

import concurrent.futures
import datetime
import json
import pathlib
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

from adaptive_nozzle.ui.run_store import save_simulation_run

_JOB_LOCK = threading.RLock()
_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="ar75_bg_solver")
_JOBS: Dict[str, Dict[str, Any]] = {}
_MAX_JOB_HISTORY = 24


def _trim_old_jobs_locked() -> None:
    if len(_JOBS) <= _MAX_JOB_HISTORY:
        return
    finished = [
        (jid, j["created_perf"])
        for jid, j in _JOBS.items()
        if j["status"] in ("completed", "failed")
    ]
    finished.sort(key=lambda x: x[1])
    while len(_JOBS) > _MAX_JOB_HISTORY and finished:
        old_id, _ = finished.pop(0)
        _JOBS.pop(old_id, None)


def submit_simulation_job(
    params_json: str,
    force_1dof: bool = True,
    max_iterations: int = 5,
    label: Optional[str] = None,
    pinned: bool = False,
    db_path: Optional[pathlib.Path] = None,
    runs_dir: Optional[pathlib.Path] = None,
    runner_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> str:
    """Queue a simulation job on the background worker thread and return its job_id."""
    json.loads(params_json)  # fail fast on malformed params payload
    if runner_fn is None:
        from adaptive_nozzle.ui.analysis_adapters import run_simulation_uncached

        runner_fn = run_simulation_uncached

    job_id = f"job_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}"
    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    mode_label = "1-DOF ISA Picard sweep" if force_1dof else "RocketPy 6-DOF coupled solver"

    with _JOB_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "mode_label": mode_label,
            "force_1dof": bool(force_1dof),
            "params_json": params_json,
            "label": label,
            "created_utc": now_utc,
            "created_perf": time.perf_counter(),
            "started_perf": None,
            "finished_utc": None,
            "elapsed_s": 0.0,
            "error": None,
            "saved_run_id": None,
            "result": None,
        }
        _trim_old_jobs_locked()

    def _run_worker() -> None:
        t0 = time.perf_counter()
        with _JOB_LOCK:
            rec = _JOBS.get(job_id)
            if rec is None:
                return
            rec["status"] = "running"
            rec["started_perf"] = t0
        try:
            sim_res = runner_fn(params_json, force_1dof=force_1dof, max_iterations=max_iterations)
            saved_run_id = save_simulation_run(
                sim_res=sim_res,
                params_json=params_json,
                label=label,
                pinned=pinned,
                db_path=db_path,
                runs_dir=runs_dir,
            )
            elapsed = round(time.perf_counter() - t0, 2)
            done_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            with _JOB_LOCK:
                rec = _JOBS.get(job_id)
                if rec is not None:
                    rec["status"] = "completed"
                    rec["elapsed_s"] = elapsed
                    rec["finished_utc"] = done_utc
                    rec["saved_run_id"] = saved_run_id
                    rec["result"] = sim_res
        except Exception as exc:  # noqa: BLE001
            elapsed = round(time.perf_counter() - t0, 2)
            done_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            with _JOB_LOCK:
                rec = _JOBS.get(job_id)
                if rec is not None:
                    rec["status"] = "failed"
                    rec["elapsed_s"] = elapsed
                    rec["finished_utc"] = done_utc
                    rec["error"] = str(exc)

    _EXECUTOR.submit(_run_worker)
    return job_id


def get_job_status(job_id: Optional[str]) -> Optional[Dict[str, Any]]:
    """Return a snapshot dictionary for a given job_id, including elapsed wall time if running."""
    if not job_id:
        return None
    with _JOB_LOCK:
        rec = _JOBS.get(job_id)
        if rec is None:
            return None
        snap = dict(rec)
        if snap["status"] == "running" and snap["started_perf"] is not None:
            snap["elapsed_s"] = round(time.perf_counter() - float(snap["started_perf"]), 1)
        return snap


def list_recent_jobs(limit: int = 8) -> List[Dict[str, Any]]:
    """Return lightweight metadata snapshots of recent background solver jobs."""
    with _JOB_LOCK:
        items = sorted(_JOBS.values(), key=lambda r: r["created_perf"], reverse=True)[:limit]
        out = []
        for rec in items:
            elapsed = (
                round(time.perf_counter() - float(rec["started_perf"]), 1)
                if rec["status"] == "running" and rec["started_perf"] is not None
                else rec["elapsed_s"]
            )
            out.append({
                "job_id": rec["job_id"],
                "status": rec["status"],
                "mode_label": rec["mode_label"],
                "created_utc": rec["created_utc"],
                "finished_utc": rec["finished_utc"],
                "elapsed_s": elapsed,
                "saved_run_id": rec["saved_run_id"],
                "error": rec["error"],
            })
        return out


def active_job_count() -> int:
    """Count queued or currently executing solver jobs."""
    with _JOB_LOCK:
        return sum(1 for r in _JOBS.values() if r["status"] in ("queued", "running"))
