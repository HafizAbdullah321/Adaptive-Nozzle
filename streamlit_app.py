"""AR75 Adaptive Sliding-Petal Rocket Nozzle CAD & Mission Workbench entrypoint."""
from __future__ import annotations

import json
import logging
import pathlib
import sys
from typing import Any, Dict

_ROOT_DIR = pathlib.Path(__file__).resolve().parent
_SRC_DIR = _ROOT_DIR / "src"
for _p in (str(_SRC_DIR), str(_ROOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import streamlit as st

from adaptive_nozzle.subsystems.hardware_and_presets import (
    AUTHORITATIVE_MISSION_PRESET,
    physical_ARmax_from_geometry,
)
from adaptive_nozzle.ui import (
    CONTROL_LAW_LABELS,
    MASS_TIER_LABELS,
    PRESET_LABELS,
    SYNC_ARCH_LABELS,
    build_custom_params,
    inject_premium_workbench_styles,
    load_authoritative_cache,
)
from adaptive_nozzle.ui.job_runner import get_job_status, list_recent_jobs, submit_simulation_job
from adaptive_nozzle.ui.pages import (
    render_envelope_tab as _render_envelope_tab,
)
from adaptive_nozzle.ui.pages import (
    render_fault_tab as _render_fault_tab,
)
from adaptive_nozzle.ui.pages import (
    render_hardware_rigor_tab as _render_hardware_rigor_tab,
)
from adaptive_nozzle.ui.pages import (
    render_hero_cad_fragment as _render_hero_cad_fragment,
)
from adaptive_nozzle.ui.pages import (
    render_kpi_strip as _render_kpi_strip,
)
from adaptive_nozzle.ui.pages import (
    render_margins_tab as _render_margins_tab,
)
from adaptive_nozzle.ui.pages import (
    render_overview_dashboard as _render_overview_dashboard,
)
from adaptive_nozzle.ui.pages import (
    render_systems_and_motor_tab as _render_systems_and_motor_tab,
)
from adaptive_nozzle.ui.pages import (
    render_trade_sweep_tab as _render_trade_sweep_tab,
)
from adaptive_nozzle.ui.pages import (
    render_trajectory_tab as _render_trajectory_tab,
)
from adaptive_nozzle.ui.pages import (
    render_vv_gate_tab as _render_vv_gate_tab,
)
from adaptive_nozzle.ui.run_store import (
    list_saved_runs,
    load_saved_run,
    seed_authoritative_baseline_run,
)
from adaptive_nozzle.ui.theme_utils import (
    NAV_ID_TO_SLUG,
    NAV_ITEMS,
    NAV_SLUG_TO_ID,
)
from adaptive_nozzle.ui.theme_utils import (
    add_region_bands as _add_region_bands,
)
from adaptive_nozzle.ui.theme_utils import (
    apply_dark_plotly_theme as _apply_dark_plotly_theme,
)
from adaptive_nozzle.ui.theme_utils import (
    milestone_times as _milestone_times,
)
from adaptive_nozzle.ui.workbench_state import compute_live_cad_spec_cached, run_cached_simulation

_LOGGER = logging.getLogger("adaptive_nozzle.ui")

__all__ = [
    "_add_region_bands",
    "_apply_dark_plotly_theme",
    "_milestone_times",
    "_render_envelope_tab",
    "_render_fault_tab",
    "_render_hardware_rigor_tab",
    "_render_hero_cad_fragment",
    "_render_kpi_strip",
    "_render_margins_tab",
    "_render_overview_dashboard",
    "_render_systems_and_motor_tab",
    "_render_trade_sweep_tab",
    "_render_trajectory_tab",
    "_render_vv_gate_tab",
    "_resolve_active_dataset",
    "build_custom_params",
    "compute_live_cad_spec_cached",
    "load_authoritative_cache",
]

st.set_page_config(
    page_title="AR75 Adaptive Nozzle Workbench",
    page_icon=":material/rocket_launch:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _navigate_to(nav_id: str) -> None:
    """Update active view cleanly and persist URL query parameter ?nav=... across reloads."""
    target = nav_id if nav_id in NAV_ID_TO_SLUG else "Overview"
    st.session_state["active_nav"] = target
    try:
        st.query_params["nav"] = NAV_ID_TO_SLUG[target]
    except Exception as exc:  # noqa: BLE001
        _LOGGER.debug("Skipping query_params sync outside live session: %s", exc)


def _init_session_state() -> None:
    try:
        q_nav = str(st.query_params.get("nav", "")).strip().lower()
    except Exception:  # noqa: BLE001
        q_nav = ""
    defaults: Dict[str, Any] = {
        "active_nav": NAV_SLUG_TO_ID.get(q_nav, "Overview"),
        "cad_arch_mode": "radial_flex",
        "top_search_filter": "",
        "live_sim_result": None,
        "live_sim_params_json": None,
        "active_saved_run_id": None,
        "pending_solver_mode": None,
        "active_job_id": None,
        "last_solver_error": None,
        "cad_time_slider": 47.39,
        "cad_milestone_ctrl": "End of burn (ARmax)",
        "pinned_snapshot": None,
        "sweep_result": None,
        "live_vv_result": None,
        "_run_store_seeded": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _is_authoritative_default(
    preset_key: str,
    throat_area_cm2: float,
    ar0: float,
    ar_max: float,
    payload_ballast_kg: float,
    contour_type: str,
    enable_two_phase: bool,
    enable_bl_disp: bool,
    enable_seals: bool,
    enable_base_relief: bool,
    tau_ms: float = 5.0,
    max_rate_cm2_s: float = 200.0,
    mass_tier: str = "optimized_composite",
    sync_arch: str = "rl10b2_master_belt",
    control_law: str = "net_thrust",
    enable_maxq_gate: bool = False,
) -> bool:
    return (
        preset_key == "authoritative"
        and abs(throat_area_cm2 - 8.0) < 1e-6
        and abs(ar0 - float(AUTHORITATIVE_MISSION_PRESET["AR0"] or 0.0)) < 1e-3
        and abs(ar_max - float(AUTHORITATIVE_MISSION_PRESET["ARmax"] or 0.0)) < 1e-6
        and abs(payload_ballast_kg) < 1e-6
        and contour_type == "rao_parabolic"
        and enable_two_phase
        and enable_bl_disp
        and enable_seals
        and enable_base_relief
        and abs(tau_ms - float(AUTHORITATIVE_MISSION_PRESET.get("tau", 0.005) or 0.005) * 1000.0) < 1e-3
        and abs(max_rate_cm2_s - float(AUTHORITATIVE_MISSION_PRESET.get("maxRate", 0.02) or 0.02) * 1e4) < 1e-1
        and mass_tier == str(AUTHORITATIVE_MISSION_PRESET.get("mechanismMassTier", "optimized_composite"))
        and sync_arch == str(AUTHORITATIVE_MISSION_PRESET.get("syncDriveArchitecture", "rl10b2_master_belt"))
        and control_law == str(AUTHORITATIVE_MISSION_PRESET.get("controlLaw", "net_thrust"))
        and enable_maxq_gate == bool(AUTHORITATIVE_MISSION_PRESET.get("enableMaxQGate", False))
    )


def _render_sidebar(cache: Dict[str, Any]) -> Dict[str, Any]:
    with st.sidebar:
        with st.container(key="sb_brand"):
            st.html(
                """
                <div style="display:flex;align-items:center;gap:0.7rem;">
                  <div style="width:34px;height:34px;border-radius:10px;background:#2563EB;display:flex;align-items:center;justify-content:center;color:#FFFFFF;font-weight:800;font-size:0.86rem;letter-spacing:-0.02em;box-shadow:0 4px 14px rgba(37,99,235,0.45);">AR</div>
                  <div>
                    <div style="color:#F8FAFC;font-weight:700;font-size:1.02rem;line-height:1.15;">AR75 NozzleLab</div>
                    <div style="color:#64748B;font-size:0.72rem;font-weight:500;">Adaptive Nozzle Suite</div>
                  </div>
                </div>
                """
            )

        active_nav = st.session_state.get("active_nav", "Overview")
        for nav_id, nav_icon, nav_key, _ in NAV_ITEMS:
            if st.button(
                nav_id,
                key=nav_key,
                icon=nav_icon,
                type="primary" if active_nav == nav_id else "secondary",
                width="stretch",
            ):
                _navigate_to(nav_id)
                st.rerun()

        st.html('<hr style="border:none;border-top:1px solid #1E293B;margin:0.65rem 0;">')

        preset_key = (
            st.selectbox(
                "Mission preset",
                options=list(PRESET_LABELS.keys()),
                format_func=lambda k: PRESET_LABELS[k],
                index=0,
            )
            or "authoritative"
        )

        preset_base: Dict[str, Any] = (
            dict(AUTHORITATIVE_MISSION_PRESET)
            if preset_key == "authoritative"
            else build_custom_params(preset_key=preset_key)
        )
        default_at_cm2 = round(float(preset_base["At"]) * 1e4, 2)
        default_ar0 = round(float(preset_base["AR0"]), 2)
        default_tau_ms = round(float(preset_base.get("tau", 0.005)) * 1000.0, 1)
        default_rate_cm2_s = int(round(float(preset_base.get("maxRate", 0.02)) * 1e4))
        default_tier = str(preset_base.get("mechanismMassTier", "optimized_composite"))
        default_sync = str(preset_base.get("syncDriveArchitecture", "rl10b2_master_belt"))
        default_law = str(preset_base.get("controlLaw", "net_thrust"))
        default_maxq = bool(preset_base.get("enableMaxQGate", False))

        with st.expander("Geometry & packaging", expanded=False):
            throat_area_cm2 = st.slider(
                "Throat area At (cm2)",
                min_value=5.0,
                max_value=14.0,
                value=float(default_at_cm2),
                step=0.2,
                help="Controls mass flow, throat radius, and downstream Rao contour scaling live in 3D CAD.",
            )
            tmp_for_limit = dict(preset_base)
            tmp_for_limit["At"] = throat_area_cm2 * 1e-4
            phys_ar_cap = round(physical_ARmax_from_geometry(tmp_for_limit), 1)
            ar0 = st.slider(
                "Core exit ratio AR0",
                min_value=8.0,
                max_value=min(28.0, float(phys_ar_cap - 5.0)),
                value=float(min(default_ar0, phys_ar_cap - 5.0)),
                step=0.1,
            )
            ar_max = st.slider(
                f"Adaptive ARmax limit (envelope <= {phys_ar_cap:.1f})",
                min_value=float(max(ar0 + 2.0, 20.0)),
                max_value=float(max(phys_ar_cap, ar0 + 2.0)),
                value=float(min(float(preset_base["ARmax"]), phys_ar_cap)),
                step=0.5,
            )
            payload_ballast_kg = st.slider(
                "Added payload ballast (+kg)",
                min_value=0.0,
                max_value=3.0,
                value=0.0,
                step=0.1,
                help="Adjusts dry mass above 60.0 kg baseline to explore the 1,000 km USSA-76 ceiling.",
            )
            contour_type = st.segmented_control(
                "Nozzle bell contour",
                options=["rao_parabolic", "conical"],
                format_func=lambda c: "80% Rao TOP" if c == "rao_parabolic" else "15 deg Conical",
                default="rao_parabolic",
            ) or "rao_parabolic"

        with st.expander("Actuator, drivetrain & mass tier", expanded=False):
            mass_tiers = list(MASS_TIER_LABELS.keys())
            mass_tier = (
                st.selectbox(
                    "Mechanism mass tier",
                    options=mass_tiers,
                    index=mass_tiers.index(default_tier) if default_tier in mass_tiers else 0,
                    format_func=lambda k: MASS_TIER_LABELS[k],
                )
                or default_tier
            )
            sync_archs = list(SYNC_ARCH_LABELS.keys())
            sync_arch = (
                st.selectbox(
                    "Synchronization drivetrain",
                    options=sync_archs,
                    index=sync_archs.index(default_sync) if default_sync in sync_archs else 0,
                    format_func=lambda k: SYNC_ARCH_LABELS[k],
                )
                or default_sync
            )
            tau_ms = float(st.slider("Actuator latency tau (ms)", min_value=2.0, max_value=100.0, value=float(min(max(default_tau_ms, 2.0), 100.0)), step=1.0))
            max_rate_cm2_s = float(st.slider("Max area slew rate (cm2/s)", min_value=20, max_value=800, value=int(min(max(default_rate_cm2_s, 20), 800)), step=10))

        with st.expander("Propulsion, aero & control law", expanded=False):
            law_opts = list(CONTROL_LAW_LABELS.keys())
            control_law = (
                st.selectbox(
                    "Expansion control law",
                    options=law_opts,
                    index=law_opts.index(default_law) if default_law in law_opts else 0,
                    format_func=lambda k: CONTROL_LAW_LABELS[k],
                )
                or default_law
            )
            enable_maxq_gate = st.toggle("Max-Q dynamic pressure deployment gate", value=default_maxq)
            enable_two_phase = st.toggle("Two-phase Al2O3 slag & lag", value=True)
            enable_bl_disp = st.toggle("Boundary-layer displacement", value=True)
            enable_seals = st.toggle("RL10 finger-seal leakage", value=True)
            enable_base_relief = st.toggle("Plume base-bleed drag relief", value=True)

        params = build_custom_params(
            preset_key=preset_key,
            throat_area_cm2=throat_area_cm2,
            ar0=ar0,
            ar_max=ar_max,
            payload_ballast_kg=payload_ballast_kg,
            contour_type=contour_type,
            enable_two_phase=enable_two_phase,
            enable_bl_disp=enable_bl_disp,
            enable_seals=enable_seals,
            enable_base_relief=enable_base_relief,
            tau_ms=tau_ms,
            max_rate_m2_s=max_rate_cm2_s / 1e4,
            mass_tier=mass_tier,
            sync_arch=sync_arch,
            control_law=control_law,
            enable_maxq_gate=enable_maxq_gate,
        )
        params_json = json.dumps(params, default=float, sort_keys=True)
        is_default = _is_authoritative_default(
            preset_key, throat_area_cm2, ar0, ar_max, payload_ballast_kg, contour_type,
            enable_two_phase, enable_bl_disp, enable_seals, enable_base_relief,
            tau_ms=tau_ms, max_rate_cm2_s=max_rate_cm2_s, mass_tier=mass_tier,
            sync_arch=sync_arch, control_law=control_law, enable_maxq_gate=enable_maxq_gate,
        )

        with st.expander("Solver & runtime controls", expanded=False):
            if st.button("Run quick 1-DOF sweep", key="btn_run_1dof", icon=":material/speed:", type="primary", width="stretch", help="Submits non-blocking 1-DOF Picard sweep in background & saves to SQLite."):
                st.session_state["pending_solver_mode"] = "1dof"
            if st.button("Run full RocketPy 6-DOF", key="btn_run_6dof", icon=":material/rocket_launch:", width="stretch", help="Submits non-blocking 6-DOF RocketPy trajectory integration in background & saves to SQLite."):
                st.session_state["pending_solver_mode"] = "6dof"
            if st.session_state["live_sim_result"] is not None or st.session_state.get("active_saved_run_id"):
                if st.button("Revert to 6-DOF disk baseline", key="btn_reset_cache", icon=":material/restart_alt:", width="stretch"):
                    st.session_state["live_sim_result"] = None
                    st.session_state["live_sim_params_json"] = None
                    st.session_state["active_saved_run_id"] = None
                    st.session_state["pending_solver_mode"] = None
                    st.session_state["active_job_id"] = None
                    st.session_state["last_solver_error"] = None
                    st.rerun()

            saved = list_saved_runs(limit=15)
            if saved:
                sb_sel = st.selectbox(
                    "Load saved SQLite run",
                    options=[r["run_id"] for r in saved],
                    format_func=lambda rid: next((f"{'[Pinned] ' if x['pinned'] else ''}{x['label']}" for x in saved if x["run_id"] == rid), rid),
                    key="sb_sqlite_run_pick",
                )
                if st.button("Activate selected run", key="btn_sb_load_run", icon=":material/folder_open:", width="stretch"):
                    loaded = load_saved_run(sb_sel, cache=cache)
                    if loaded is not None:
                        st.session_state["live_sim_result"] = loaded
                        st.session_state["live_sim_params_json"] = loaded.get("params_json")
                        st.session_state["active_saved_run_id"] = loaded.get("run_id")
                        st.rerun()

        with st.container(key="sb_profile_footer"):
            st.html(
                """
                <div style="display:flex;align-items:center;gap:0.65rem;">
                  <div style="width:32px;height:32px;border-radius:8px;background:linear-gradient(135deg,#F59E0B,#D97706);color:#0B111E;font-weight:800;font-size:0.78rem;display:flex;align-items:center;justify-content:center;flex-shrink:0;">AR</div>
                  <div style="min-width:0;">
                    <div style="color:#F1F5F9;font-size:0.84rem;font-weight:600;line-height:1.15;">Stage-1 Gate: M&amp;S</div>
                    <div style="color:#64748B;font-size:0.73rem;">TRL 2-3 · S2-S9 Open</div>
                  </div>
                </div>
                """
            )

    return {"params": params, "params_json": params_json, "is_default_authoritative": is_default}


def _queue_pending_solver_job(params_json: str) -> None:
    """Queue clicked solver run non-blockingly into the background executor."""
    mode = st.session_state.get("pending_solver_mode")
    if mode not in ("1dof", "6dof"):
        return
    force_1dof = mode == "1dof"
    st.session_state["pending_solver_mode"] = None
    try:
        st.session_state["last_solver_error"] = None
        job_id = submit_simulation_job(params_json=params_json, force_1dof=force_1dof, max_iterations=5)
        st.session_state["active_job_id"] = job_id
        st.toast(f"Submitted {('1-DOF sweep' if force_1dof else 'RocketPy 6-DOF')} in background — UI stays responsive.")
    except Exception as exc:  # noqa: BLE001
        st.session_state["last_solver_error"] = str(exc)


@st.fragment(run_every="1.5s")
def _render_active_job_monitor_fragment(params_json: str) -> None:
    """Live background-job polling card; auto-activates result and persists to SQLite once complete."""
    job_id = st.session_state.get("active_job_id")
    if not job_id:
        return
    job = get_job_status(job_id)
    if job is None:
        st.session_state["active_job_id"] = None
        return

    status = job["status"]
    if status in ("queued", "running"):
        with st.container(border=True, key="card_bg_job_status"):
            jc1, jc2 = st.columns([4.2, 1.0], vertical_alignment="center")
            with jc1:
                st.info(
                    f"Background **{job['mode_label']}** `{status}` · Elapsed `{job['elapsed_s']:.1f} s` — continue browsing CAD or charts freely.",
                    icon=":material/autorenew:",
                )
            with jc2:
                if st.button("Refresh", key="btn_bg_job_check", width="stretch"):
                    st.rerun()
        return

    if status == "completed" and job.get("result") is not None:
        st.session_state["live_sim_result"] = job["result"]
        st.session_state["live_sim_params_json"] = job.get("params_json", params_json)
        st.session_state["active_saved_run_id"] = job.get("saved_run_id")
        st.session_state["active_job_id"] = None
        st.session_state["last_solver_error"] = None
        st.toast(f"{job['mode_label']} completed in {job['elapsed_s']:.1f} s (saved to SQLite).")
        st.rerun(scope="app")
    elif status == "failed":
        st.session_state["last_solver_error"] = job.get("error") or "Unknown background solver failure"
        st.session_state["active_job_id"] = None
        st.rerun(scope="app")


def _resolve_active_dataset(cache: Dict[str, Any], sidebar_ctx: Dict[str, Any]) -> Dict[str, Any]:
    live_res = st.session_state.get("live_sim_result")
    live_params_json = st.session_state.get("live_sim_params_json")
    active_saved_id = st.session_state.get("active_saved_run_id")
    if live_res is not None and (live_params_json == sidebar_ctx["params_json"] or (active_saved_id and live_res.get("run_id") == active_saved_id)):
        lbl = live_res.get("source_label") or f"{live_res['source_mode']} ({live_res.get('elapsed_s', 0.0):.1f}s)"
        return {
            "source_label": lbl,
            "is_live": bool(live_res.get("is_live", True)),
            "fixed_apogee_km": live_res["fixed_apogee_km"],
            "adaptive_apogee_km": live_res["adaptive_apogee_km"],
            "net_gain_km": live_res["net_gain_km"],
            "net_gain_pct": live_res["net_gain_pct"],
            "impulse_fixed_Ns": live_res["impulse_fixed_Ns"],
            "impulse_adaptive_Ns": live_res["impulse_adaptive_Ns"],
            "isp_fixed_s": live_res["isp_fixed_s"],
            "isp_adaptive_s": live_res["isp_adaptive_s"],
            "burn_df": live_res["burn_df"],
            "adaptive_flight_df": live_res["adaptive_flight_df"],
            "fixed_flight_df": live_res["fixed_flight_df"],
            "live_res": live_res,
        }

    cred = cache.get("credibility") or {}
    kpis = cred.get("kpis") or {}
    burn_df = cache.get("burn_df")
    if burn_df is None or len(burn_df) == 0:
        live_fallback = run_cached_simulation(sidebar_ctx["params_json"], force_1dof=True, max_iterations=4)
        return {
            "source_label": live_fallback["source_mode"],
            "is_live": True,
            "fixed_apogee_km": live_fallback["fixed_apogee_km"],
            "adaptive_apogee_km": live_fallback["adaptive_apogee_km"],
            "net_gain_km": live_fallback["net_gain_km"],
            "net_gain_pct": live_fallback["net_gain_pct"],
            "impulse_fixed_Ns": live_fallback["impulse_fixed_Ns"],
            "impulse_adaptive_Ns": live_fallback["impulse_adaptive_Ns"],
            "isp_fixed_s": live_fallback["isp_fixed_s"],
            "isp_adaptive_s": live_fallback["isp_adaptive_s"],
            "burn_df": live_fallback["burn_df"],
            "adaptive_flight_df": live_fallback["adaptive_flight_df"],
            "fixed_flight_df": live_fallback["fixed_flight_df"],
            "live_res": live_fallback,
        }

    suffix = "" if sidebar_ctx["is_default_authoritative"] else " · CAD morphed; click Run for updated trajectory"
    return {
        "source_label": f"Authoritative RocketPy 6-DOF Baseline{suffix}",
        "is_live": False,
        "fixed_apogee_km": float(kpis.get("fixed_apogee_km", 933.65)),
        "adaptive_apogee_km": float(kpis.get("adaptive_apogee_km", 995.41)),
        "net_gain_km": float(kpis.get("net_apogee_gain_km", 61.77)),
        "net_gain_pct": float(kpis.get("net_apogee_gain_pct", 6.62)),
        "impulse_fixed_Ns": float(kpis.get("fixed_impulse_Ns", 715738.0)),
        "impulse_adaptive_Ns": float(kpis.get("adaptive_impulse_Ns", 745467.8)),
        "isp_fixed_s": float(kpis.get("fixed_effective_isp_s", 300.17)),
        "isp_adaptive_s": float(kpis.get("adaptive_effective_isp_s", 312.63)),
        "burn_df": burn_df,
        "adaptive_flight_df": cache.get("adaptive_flight_df"),
        "fixed_flight_df": cache.get("fixed_flight_df"),
        "live_res": None,
    }


def _render_top_utility_bar(
    spec_bundle: Dict[str, Any],
    source_label: str,
    credibility: Dict[str, Any] | None = None,
) -> None:
    """Render top SaaS search bar, real-time NFR telemetry popover, and primary sweep CTA."""
    const_ok = bool((spec_bundle.get("constraints") or {}).get("allPassed", True))
    gate = (credibility or {}).get("stage1_gate") or {}
    gate_overall = str(gate.get("overall", "NOT_DEMONSTRATED"))
    gate_checks = gate.get("stage1Checks") or []
    finding_ids = [str(c.get("id")) for c in gate_checks if str(c.get("status", "")).upper() == "FINDING"]
    gate_summary = (
        f"G1.1-G1.10 audited ({', '.join(finding_ids)} FINDING; S2-S9 vendor & hot-fire open)"
        if finding_ids
        else "G1.1-G1.10 consistent; S2-S9 vendor & hot-fire open"
    )
    recent_jobs = list_recent_jobs(limit=4)
    with st.container(key="top_utility_bar"):
        u_search, u_alert, u_cta = st.columns([6.2, 0.75, 2.05], vertical_alignment="center", gap="small")
        with u_search:
            st.text_input(
                "Filter tables & checks across views",
                placeholder="Filter subsystems, V&V checks, losses, constraints, or fault cases...",
                label_visibility="collapsed",
                key="top_search_filter",
            )
        with u_alert:
            with st.popover("", icon=":material/notifications:", width="stretch", help="System telemetry & NFR status"):
                st.markdown(f"**Telemetry source:** `{source_label}`")
                st.markdown(f"**Hardware gate:** {'PASS' if const_ok else 'REVIEW CONSTRAINTS'}")
                st.markdown(f"**Stage-1 Gate:** `{gate_overall}` ({gate_summary})")
                if recent_jobs:
                    st.markdown("**Recent background jobs:**")
                    for jb in recent_jobs[:3]:
                        st.caption(f"· `{jb['mode_label']}`: **{jb['status']}** ({jb['elapsed_s']:.1f} s)")
        with u_cta:
            if st.button("Run 1-DOF Sweep", key="top_cta_run_sweep", icon=":material/add:", type="primary", width="stretch"):
                st.session_state["pending_solver_mode"] = "1dof"


def _render_page_header(active_nav: str, spec_bundle: Dict[str, Any], source_label: str) -> None:
    """Render clean view header and operational green-dot status pill."""
    spec = spec_bundle["spec"]
    hw = spec_bundle["hardware"]
    constraints = spec_bundle.get("constraints") or {}
    mech_kg = float(hw.get("massKg", 4.32))
    sync_lbl = "RL10B-2 Belt" if hw.get("syncDriveArchitecture") == "rl10b2_master_belt" else "3-Motor Sync"
    const_ok = bool(constraints.get("allPassed", True))
    pill_cls = "saas-status-pill" if const_ok else "saas-status-pill warn"
    pill_txt = "System Operational" if const_ok else "Review Constraints"

    with st.container(key="page_header_row"):
        h_left, h_right = st.columns([4.4, 1.3], vertical_alignment="center")
        with h_left:
            if active_nav == "Overview":
                st.title("AR75 Adaptive Sliding-Petal Nozzle Workbench")
            else:
                st.title(f"{active_nav} — AR75 Nozzle Workbench")
            st.caption(
                f"{source_label} · Airframe D = {spec.diameter_mm:.0f} mm · L = {spec.airframe_length_mm / 1000:.2f} m · "
                f"AR0 {spec.ar0:.2f} -> ARmax {spec.ar_max:.1f} · {sync_lbl} · {mech_kg:.2f} kg HW"
            )
        with h_right:
            st.html(f'<div style="display:flex;justify-content:flex-end;"><span class="{pill_cls}"><span class="saas-status-dot"></span>{pill_txt}</span></div>')


def main() -> None:
    _init_session_state()
    inject_premium_workbench_styles()
    cache = load_authoritative_cache()

    if not st.session_state.get("_run_store_seeded"):
        default_pj = json.dumps(AUTHORITATIVE_MISSION_PRESET, default=float, sort_keys=True)
        seed_authoritative_baseline_run(cache, default_pj)
        st.session_state["_run_store_seeded"] = True

    sidebar_ctx = _render_sidebar(cache)
    spec_bundle = compute_live_cad_spec_cached(sidebar_ctx["params_json"])

    _queue_pending_solver_job(sidebar_ctx["params_json"])

    active = _resolve_active_dataset(cache, sidebar_ctx)
    header_source = (
        f"Running Solver in Background · {active['source_label']}"
        if st.session_state.get("active_job_id")
        else str(active["source_label"])
    )
    active_nav = st.session_state.get("active_nav", "Overview")
    _render_top_utility_bar(spec_bundle, header_source, credibility=cache.get("credibility"))
    _render_page_header(active_nav, spec_bundle, header_source)

    if st.session_state.get("active_job_id"):
        _render_active_job_monitor_fragment(sidebar_ctx["params_json"])

    if st.session_state.get("last_solver_error"):
        st.error(f"Simulation aborted cleanly: {st.session_state['last_solver_error']}", icon=":material/error:")
    for warn_msg in cache.get("warnings", []):
        st.warning(f"Cache warning ({warn_msg}); using safe defaults.", icon=":material/warning:")

    search_active = str(st.session_state.get("top_search_filter", "")).strip()
    if search_active:
        st.caption(f"Global filter active: `{search_active}`")

    if active_nav == "Overview":
        _render_kpi_strip(active, spec_bundle)
        _render_overview_dashboard(sidebar_ctx["params"], sidebar_ctx["params_json"], spec_bundle, active, cache, navigate_cb=_navigate_to)
    elif active_nav == "3D CAD & Blueprint":
        _render_hero_cad_fragment(sidebar_ctx["params"], sidebar_ctx["params_json"], spec_bundle, active["burn_df"], active=active)
    elif active_nav == "Trajectory & Pe/Pa":
        _render_trajectory_tab(active, params=sidebar_ctx["params"], cache=cache)
    elif active_nav == "Aeroelastic & Thermal":
        _render_margins_tab(active, params=sidebar_ctx["params"])
    elif active_nav == "Motor & Systems":
        _render_systems_and_motor_tab(active, sidebar_ctx["params"], cache)
    elif active_nav == "Trade Sweep & Sizing":
        _render_trade_sweep_tab(sidebar_ctx["params"], sidebar_ctx["params_json"])
    elif active_nav == "BOM & Rigor":
        _render_hardware_rigor_tab(spec_bundle, cache)
    elif active_nav == "Fault & Drivetrain":
        _render_fault_tab(cache)
    elif active_nav == "Envelope & UQ":
        _render_envelope_tab(cache)
    elif active_nav == "V&V & Health":
        _render_vv_gate_tab(cache, active, params_json=sidebar_ctx["params_json"])


if __name__ == "__main__":
    main()
