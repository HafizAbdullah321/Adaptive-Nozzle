"""Lightweight SQLite Run History & Compressed Telemetry Artifact Store.

Stores user 1-DOF / 6-DOF simulation runs, pinned baselines, and metadata in a
single local SQLite file (``outputs/data/workbench_runs.db``) while keeping
compressed time-series dataframes as ``.csv.gz`` files under
``outputs/data/runs/<run_id>/``. Zero external database server required.
"""
from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import pathlib
import re
import shutil
import sqlite3
import threading
import uuid
from typing import Any, Dict, List, Optional

import pandas as pd

ROOT_DIR = pathlib.Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = ROOT_DIR / "outputs" / "data" / "workbench_runs.db"
DEFAULT_RUNS_DIR = ROOT_DIR / "outputs" / "data" / "runs"

_DB_LOCK = threading.RLock()
_VALID_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
_MAX_UNPINNED_RUNS = 30

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_utc TEXT NOT NULL,
    label TEXT NOT NULL,
    source_mode TEXT NOT NULL,
    params_hash TEXT NOT NULL,
    params_json TEXT NOT NULL,
    fixed_apogee_km REAL NOT NULL,
    adaptive_apogee_km REAL NOT NULL,
    net_gain_km REAL NOT NULL,
    net_gain_pct REAL NOT NULL,
    impulse_fixed_Ns REAL NOT NULL,
    impulse_adaptive_Ns REAL NOT NULL,
    isp_fixed_s REAL NOT NULL,
    isp_adaptive_s REAL NOT NULL,
    ar0 REAL NOT NULL,
    ar_max REAL NOT NULL,
    elapsed_s REAL NOT NULL,
    pinned INTEGER NOT NULL DEFAULT 0,
    notes TEXT NOT NULL DEFAULT '',
    burn_rel_path TEXT NOT NULL DEFAULT '',
    fixed_flight_rel_path TEXT NOT NULL DEFAULT '',
    adaptive_flight_rel_path TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_runs_pinned_created
    ON runs (pinned DESC, created_utc DESC);
"""


def _validate_run_id(run_id: str) -> str:
    rid = str(run_id or "").strip()
    if not _VALID_RUN_ID_RE.match(rid) or rid in (".", ".."):
        raise ValueError(f"Invalid run_id: {run_id!r}")
    return rid


def _resolve_paths(
    db_path: Optional[pathlib.Path] = None,
    runs_dir: Optional[pathlib.Path] = None,
) -> tuple[pathlib.Path, pathlib.Path]:
    db_p = pathlib.Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    rd_p = pathlib.Path(runs_dir) if runs_dir is not None else DEFAULT_RUNS_DIR
    return db_p.resolve(), rd_p.resolve()


@contextlib.contextmanager
def _open_conn(db_p: pathlib.Path):
    db_p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_p), timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.executescript(_SCHEMA_SQL)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_run_store(
    db_path: Optional[pathlib.Path] = None,
    runs_dir: Optional[pathlib.Path] = None,
) -> pathlib.Path:
    """Ensure SQLite schema and artifact directory exist cleanly."""
    db_p, rd_p = _resolve_paths(db_path, runs_dir)
    with _DB_LOCK:
        rd_p.mkdir(parents=True, exist_ok=True)
        with _open_conn(db_p):
            pass
    return db_p


def _params_digest(params_json: str) -> str:
    return hashlib.sha256(params_json.encode("utf-8")).hexdigest()[:12]


def _default_label(source_mode: str, params_json: str) -> str:
    try:
        p = json.loads(params_json)
    except Exception:  # noqa: BLE001
        p = {}
    ar0 = float(p.get("AR0", 15.13))
    armax = float(p.get("ARmax", 75.0))
    at_cm2 = float(p.get("At", 8.0e-4)) * 1e4
    law = "NetF" if str(p.get("controlLaw", "net_thrust")) == "net_thrust" else "PePa"
    short_mode = "6-DOF" if "6-DOF" in source_mode else "1-DOF"
    return f"{short_mode} · At {at_cm2:.1f} · AR {ar0:.1f}->{armax:.0f} ({law})"


def seed_authoritative_baseline_run(
    cache: Dict[str, Any],
    params_json: str,
    db_path: Optional[pathlib.Path] = None,
    runs_dir: Optional[pathlib.Path] = None,
) -> Optional[str]:
    """Ensure the canonical disk 6-DOF RocketPy baseline is indexed in SQLite as a pinned run."""
    cred = cache.get("credibility") or {}
    kpis = cred.get("kpis") or {}
    burn_df = cache.get("burn_df")
    if not kpis and (burn_df is None or burn_df.empty):
        return None

    db_p, rd_p = _resolve_paths(db_path, runs_dir)
    run_id = "auth_6dof_baseline"
    with _DB_LOCK:
        rd_p.mkdir(parents=True, exist_ok=True)
        with _open_conn(db_p) as conn:
            row = conn.execute("SELECT run_id FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if row is not None:
                return run_id

            fx_km = float(kpis.get("fixed_apogee_km", 933.65))
            ad_km = float(kpis.get("adaptive_apogee_km", 995.41))
            gain_km = float(kpis.get("net_apogee_gain_km", ad_km - fx_km))
            gain_pct = float(kpis.get("net_apogee_gain_pct", 100.0 * gain_km / max(fx_km, 1e-9)))
            now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, created_utc, label, source_mode, params_hash, params_json,
                    fixed_apogee_km, adaptive_apogee_km, net_gain_km, net_gain_pct,
                    impulse_fixed_Ns, impulse_adaptive_Ns, isp_fixed_s, isp_adaptive_s,
                    ar0, ar_max, elapsed_s, pinned, notes,
                    burn_rel_path, fixed_flight_rel_path, adaptive_flight_rel_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', '', '')
                """,
                (
                    run_id,
                    now_utc,
                    "Authoritative RocketPy 6-DOF Baseline",
                    "Authoritative RocketPy 6-DOF",
                    _params_digest(params_json),
                    params_json,
                    fx_km,
                    ad_km,
                    gain_km,
                    gain_pct,
                    float(kpis.get("fixed_impulse_Ns", 715738.0)),
                    float(kpis.get("adaptive_impulse_Ns", 745467.8)),
                    float(kpis.get("fixed_effective_isp_s", 300.17)),
                    float(kpis.get("adaptive_effective_isp_s", 312.63)),
                    float(cred.get("params", {}).get("AR0", 15.125)),
                    float(cred.get("params", {}).get("ARmax", 75.0)),
                    0.0,
                    1,
                    "Disk-cached RocketPy 6-DOF authoritative baseline",
                ),
            )
    return run_id


def _safe_write_df_gz(df: Optional[pd.DataFrame], rd_p: pathlib.Path, rel_path: str) -> str:
    if df is None or df.empty:
        return ""
    target = (rd_p / rel_path).resolve()
    if rd_p not in target.parents:
        raise RuntimeError(f"Run artifact path escaped boundary: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_target = target.with_suffix(".tmp")
    df.to_csv(tmp_target, index=False, compression="gzip")
    tmp_target.replace(target)
    return rel_path


def _safe_read_df_gz(rd_p: pathlib.Path, rel_path: str) -> Optional[pd.DataFrame]:
    if not rel_path:
        return None
    target = (rd_p / rel_path).resolve()
    if rd_p not in target.parents or not target.exists():
        return None
    return pd.read_csv(target, compression="gzip")


def _prune_old_unpinned(conn: sqlite3.Connection, rd_p: pathlib.Path) -> None:
    rows = conn.execute(
        """
        SELECT run_id FROM runs
        WHERE pinned = 0
        ORDER BY created_utc DESC
        LIMIT -1 OFFSET ?
        """,
        (_MAX_UNPINNED_RUNS,),
    ).fetchall()
    for r in rows:
        rid = _validate_run_id(r["run_id"])
        conn.execute("DELETE FROM runs WHERE run_id = ?", (rid,))
        art_dir = (rd_p / rid).resolve()
        if rd_p in art_dir.parents and art_dir.exists():
            shutil.rmtree(art_dir, ignore_errors=True)


def save_simulation_run(
    sim_res: Dict[str, Any],
    params_json: str,
    label: Optional[str] = None,
    pinned: bool = False,
    notes: str = "",
    db_path: Optional[pathlib.Path] = None,
    runs_dir: Optional[pathlib.Path] = None,
) -> str:
    """Persist a completed simulation run and compressed dataframes to SQLite + disk."""
    db_p, rd_p = _resolve_paths(db_path, runs_dir)
    now = datetime.datetime.now(datetime.timezone.utc)
    stamp = now.strftime("%Y%m%d_%H%M%S")
    run_id = _validate_run_id(f"run_{stamp}_{uuid.uuid4().hex[:6]}")
    source_mode = str(sim_res.get("source_mode", "Live 1-DOF ISA Sweep"))
    run_label = (label or _default_label(source_mode, params_json))[:120]

    with _DB_LOCK:
        rd_p.mkdir(parents=True, exist_ok=True)
        burn_rel = _safe_write_df_gz(sim_res.get("burn_df"), rd_p, f"{run_id}/burn.csv.gz")
        fx_rel = _safe_write_df_gz(sim_res.get("fixed_flight_df"), rd_p, f"{run_id}/fixed_flight.csv.gz")
        ad_rel = _safe_write_df_gz(sim_res.get("adaptive_flight_df"), rd_p, f"{run_id}/adaptive_flight.csv.gz")

        with _open_conn(db_p) as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, created_utc, label, source_mode, params_hash, params_json,
                    fixed_apogee_km, adaptive_apogee_km, net_gain_km, net_gain_pct,
                    impulse_fixed_Ns, impulse_adaptive_Ns, isp_fixed_s, isp_adaptive_s,
                    ar0, ar_max, elapsed_s, pinned, notes,
                    burn_rel_path, fixed_flight_rel_path, adaptive_flight_rel_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    run_label,
                    source_mode,
                    _params_digest(params_json),
                    params_json,
                    float(sim_res.get("fixed_apogee_km", 0.0)),
                    float(sim_res.get("adaptive_apogee_km", 0.0)),
                    float(sim_res.get("net_gain_km", 0.0)),
                    float(sim_res.get("net_gain_pct", 0.0)),
                    float(sim_res.get("impulse_fixed_Ns", 0.0)),
                    float(sim_res.get("impulse_adaptive_Ns", 0.0)),
                    float(sim_res.get("isp_fixed_s", 0.0)),
                    float(sim_res.get("isp_adaptive_s", 0.0)),
                    float(sim_res.get("ar0", 15.125)),
                    float(sim_res.get("ar_max", 75.0)),
                    float(sim_res.get("elapsed_s", 0.0)),
                    1 if pinned else 0,
                    str(notes or "")[:300],
                    burn_rel,
                    fx_rel,
                    ad_rel,
                ),
            )
            _prune_old_unpinned(conn, rd_p)
    return run_id


def list_saved_runs(
    limit: int = 50,
    db_path: Optional[pathlib.Path] = None,
    runs_dir: Optional[pathlib.Path] = None,
) -> List[Dict[str, Any]]:
    """Return saved simulation run metadata ordered by pinned status and recency."""
    db_p, _ = _resolve_paths(db_path, runs_dir)
    if not db_p.exists():
        return []
    with _DB_LOCK:
        with _open_conn(db_p) as conn:
            rows = conn.execute(
                """
                SELECT run_id, created_utc, label, source_mode, params_hash, params_json,
                       fixed_apogee_km, adaptive_apogee_km, net_gain_km, net_gain_pct,
                       impulse_fixed_Ns, impulse_adaptive_Ns, isp_fixed_s, isp_adaptive_s,
                       ar0, ar_max, elapsed_s, pinned, notes,
                       burn_rel_path, fixed_flight_rel_path, adaptive_flight_rel_path
                FROM runs
                ORDER BY pinned DESC, created_utc DESC
                LIMIT ?
                """,
                (max(1, min(int(limit), 200)),),
            ).fetchall()
    return [dict(r) for r in rows]


def load_saved_run(
    run_id: str,
    cache: Optional[Dict[str, Any]] = None,
    db_path: Optional[pathlib.Path] = None,
    runs_dir: Optional[pathlib.Path] = None,
) -> Optional[Dict[str, Any]]:
    """Hydrate a saved run into a UI-ready active/simulation payload dictionary."""
    rid = _validate_run_id(run_id)
    db_p, rd_p = _resolve_paths(db_path, runs_dir)
    if not db_p.exists():
        return None
    with _DB_LOCK:
        with _open_conn(db_p) as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (rid,)).fetchone()
    if row is None:
        return None
    rec = dict(row)

    if rid == "auth_6dof_baseline" and cache is not None and not rec["burn_rel_path"]:
        burn_df = cache.get("burn_df")
        fx_fl = cache.get("fixed_flight_df")
        ad_fl = cache.get("adaptive_flight_df")
    else:
        burn_df = _safe_read_df_gz(rd_p, rec["burn_rel_path"])
        fx_fl = _safe_read_df_gz(rd_p, rec["fixed_flight_rel_path"])
        ad_fl = _safe_read_df_gz(rd_p, rec["adaptive_flight_rel_path"])

    return {
        "run_id": rid,
        "label": rec["label"],
        "source_mode": rec["source_mode"],
        "source_label": f"Saved [{rec['label']}] ({rec['source_mode']})",
        "is_live": rid != "auth_6dof_baseline",
        "params_json": rec["params_json"],
        "fixed_apogee_km": float(rec["fixed_apogee_km"]),
        "adaptive_apogee_km": float(rec["adaptive_apogee_km"]),
        "net_gain_km": float(rec["net_gain_km"]),
        "net_gain_pct": float(rec["net_gain_pct"]),
        "impulse_fixed_Ns": float(rec["impulse_fixed_Ns"]),
        "impulse_adaptive_Ns": float(rec["impulse_adaptive_Ns"]),
        "isp_fixed_s": float(rec["isp_fixed_s"]),
        "isp_adaptive_s": float(rec["isp_adaptive_s"]),
        "ar0": float(rec["ar0"]),
        "ar_max": float(rec["ar_max"]),
        "elapsed_s": float(rec["elapsed_s"]),
        "pinned": bool(rec["pinned"]),
        "created_utc": rec["created_utc"],
        "burn_df": burn_df,
        "fixed_flight_df": fx_fl,
        "adaptive_flight_df": ad_fl,
        "live_res": None,
    }


def set_run_pinned(
    run_id: str,
    pinned: bool,
    db_path: Optional[pathlib.Path] = None,
    runs_dir: Optional[pathlib.Path] = None,
) -> bool:
    """Toggle pinned flag for a saved run."""
    rid = _validate_run_id(run_id)
    db_p, _ = _resolve_paths(db_path, runs_dir)
    if not db_p.exists():
        return False
    with _DB_LOCK:
        with _open_conn(db_p) as conn:
            cur = conn.execute("UPDATE runs SET pinned = ? WHERE run_id = ?", (1 if pinned else 0, rid))
            return cur.rowcount > 0


def rename_run(
    run_id: str,
    new_label: str,
    db_path: Optional[pathlib.Path] = None,
    runs_dir: Optional[pathlib.Path] = None,
) -> bool:
    """Rename a saved run's human-readable label."""
    rid = _validate_run_id(run_id)
    cleaned = str(new_label or "").strip()[:120]
    if not cleaned:
        raise ValueError("Run label cannot be empty.")
    db_p, _ = _resolve_paths(db_path, runs_dir)
    if not db_p.exists():
        return False
    with _DB_LOCK:
        with _open_conn(db_p) as conn:
            cur = conn.execute("UPDATE runs SET label = ? WHERE run_id = ?", (cleaned, rid))
            return cur.rowcount > 0


def delete_run(
    run_id: str,
    db_path: Optional[pathlib.Path] = None,
    runs_dir: Optional[pathlib.Path] = None,
) -> bool:
    """Delete a non-baseline run from SQLite and remove its compressed CSV directory."""
    rid = _validate_run_id(run_id)
    if rid == "auth_6dof_baseline":
        return False
    db_p, rd_p = _resolve_paths(db_path, runs_dir)
    if not db_p.exists():
        return False
    with _DB_LOCK:
        with _open_conn(db_p) as conn:
            cur = conn.execute("DELETE FROM runs WHERE run_id = ?", (rid,))
            deleted = cur.rowcount > 0
        art_dir = (rd_p / rid).resolve()
        if rd_p in art_dir.parents and art_dir.exists():
            shutil.rmtree(art_dir, ignore_errors=True)
    return deleted


def get_store_stats(
    db_path: Optional[pathlib.Path] = None,
    runs_dir: Optional[pathlib.Path] = None,
) -> Dict[str, Any]:
    """Return lightweight observability metrics for the SQLite run ledger."""
    db_p, rd_p = _resolve_paths(db_path, runs_dir)
    if not db_p.exists():
        return {"exists": False, "total_runs": 0, "pinned_runs": 0, "db_kb": 0.0, "db_path": str(db_p)}
    with _DB_LOCK:
        with _open_conn(db_p) as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n_all, COALESCE(SUM(pinned), 0) AS n_pin FROM runs"
            ).fetchone()
    db_kb = round(db_p.stat().st_size / 1024.0, 1) if db_p.exists() else 0.0
    return {
        "exists": True,
        "total_runs": int(row["n_all"]) if row else 0,
        "pinned_runs": int(row["n_pin"]) if row else 0,
        "db_kb": db_kb,
        "db_path": str(db_p),
        "runs_dir": str(rd_p),
    }
