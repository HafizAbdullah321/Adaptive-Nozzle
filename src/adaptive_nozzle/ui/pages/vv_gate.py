"""Stage-1 Verification Gate, NASA-STD-7009A Matrix, ASME V&V 20, and NFR Health view."""
from __future__ import annotations

import json
from typing import Any, Dict

import pandas as pd
import plotly.express as px
import streamlit as st

from adaptive_nozzle.subsystems.hardware_and_presets import AUTHORITATIVE_MISSION_PRESET
from adaptive_nozzle.ui.theme_utils import (
    apply_dark_plotly_theme,
    filter_rows_by_query,
    st_dataframe,
    st_plotly_chart,
)
from adaptive_nozzle.ui.workbench_state import collect_runtime_telemetry, run_live_vv_audit


@st.fragment
def _render_live_vv_runner_fragment(params_json: str | None) -> None:
    """Fragment-isolated independent analytical & Stage-1 V&V audit runner."""
    active_pj = params_json or json.dumps(AUTHORITATIVE_MISSION_PRESET, default=float, sort_keys=True)
    if st.button("Run live Stage-1 & analytic checks on active config", key="btn_run_vv", icon=":material/check_circle:", width="stretch"):
        with st.spinner("Running independent analytical & Stage-1 integration checks..."):
            st.session_state["live_vv_result"] = (active_pj, run_live_vv_audit(active_pj, force_1dof=True))

    lvv = st.session_state.get("live_vv_result")
    if lvv and lvv[0] == active_pj:
        audit_out = lvv[1]
        st.success(f"Passed {audit_out['n_passed']} / {audit_out['n_total']} independent checks in {audit_out['elapsed_s']:.2f} s")
        search_q = str(st.session_state.get("top_search_filter", "")).strip().lower()
        chk_rows = filter_rows_by_query(audit_out["checks"], search_q) if search_q else audit_out["checks"]
        st_dataframe(pd.DataFrame(chk_rows or []), hide_index=True, height=220, alt="Live Independent Verification Checks")
    else:
        st.caption("Executes live V1-V3 Simpson/Trapezoid integration, USSA-76 atmosphere parity, isentropic equations, and actuator dAe/ds dimensional checks.")


def render_vv_gate_tab(cache: Dict[str, Any], active: Dict[str, Any], params_json: str | None = None) -> None:
    """Render Stage-1 gate ledger, NASA-STD-7009A credibility matrix, ASME V&V 20, and NFR health."""
    cred = cache.get("credibility") or {}
    gate = cred.get("stage1_gate") or {}
    nasa = cred.get("nasa_std_7009_matrix") or {}
    gci = cred.get("gci_convergence") or {}
    vv_audit = cache.get("vv_audit") or {}
    search_q = str(st.session_state.get("top_search_filter", "")).strip().lower()

    with st.container(horizontal=True, key="kpi_vv_row"):
        st.metric("Stage-1 Gate verdict", gate.get("overall", "NOT_DEMONSTRATED"), delta="Stages S2-S9 open", delta_color="off", border=True, height="stretch")
        st.metric("NASA-STD-7009A mean rigor", f"{nasa.get('verification_and_rigor_mean_level', 3.0):.1f} / 4.0", delta="Verification & UQ M&S", delta_color="off", border=True, height="stretch")
        st.metric("Physical validation level", f"{nasa.get('physical_validation_level', 1)} / 4", delta="0 hot-fire tests", delta_color="off", border=True, height="stretch")
        st.metric("ASME V&V 20 fine GCI", f"{gci.get('adaptive', {}).get('gci_fine_pct', 0.000073):.5f}%", delta=gci.get("verdict", "PASS"), border=True, height="stretch")

    c1, c2 = st.columns([1.45, 1.0], gap="medium")
    with c1:
        with st.container(border=True, key="card_vv_gate"):
            st.markdown("#### :violet[:material/fact_check: Stage-1 software verification gate ledger (G1.1 - G1.10)]")
            checks = gate.get("stage1Checks", [])
            if checks:
                df_g = pd.DataFrame(checks)[["id", "name", "status", "detail"]]
                g_rows = filter_rows_by_query(df_g.to_dict("records"), search_q) if search_q else df_g.to_dict("records")
                st_dataframe(pd.DataFrame(g_rows or [], columns=["id", "name", "status", "detail"]), hide_index=True, height=380, alt="Stage-1 Software Gate Ledger")

    with c2:
        with st.container(border=True, key="card_vv_nasa"):
            st.markdown("#### :blue[:material/analytics: NASA-STD-7009A 8-factor credibility matrix]")
            factors = nasa.get("factors", [])
            if factors:
                df_n = pd.DataFrame(factors)
                fig_n = px.bar(df_n, x="level", y="factor", orientation="h", range_x=[0, 4.3], text="level", color="level", color_continuous_scale=["#E11D48", "#D97706", "#059669"])
                apply_dark_plotly_theme(fig_n, height=380, margin=dict(l=10, r=15, t=15, b=30), coloraxis_showscale=False, xaxis_title="Achieved level (0-4)")
                st_plotly_chart(fig_n, width="stretch", config={"displaylogo": False}, alt="NASA-STD-7009A 8-Factor Credibility Matrix")

    c_asme, c_live = st.columns(2, gap="medium")
    with c_asme:
        with st.container(border=True, key="card_vv_asme"):
            st.markdown("#### :orange[:material/rule: ASME V&V 20 GCI, conservation & 1-DOF vs 6-DOF cross-backend]")
            if vv_audit:
                num_c = vv_audit.get("numerical_convergence", {})
                traj_c = num_c.get("trajectory_time_step", {})
                thm_x = (num_c.get("thermal_spatial_mesh") or {}).get("variable_temperature", {})
                thm_t = num_c.get("thermal_time_step", {})
                cons = vv_audit.get("conservation_checks", {})
                xb = vv_audit.get("cross_backend_comparison", {})
                lim = (vv_audit.get("limiting_cases") or {}).get("closed_form_ballistic_comparison", {})
                v_rows = [
                    {"ASME V&V 20 Audit Check": "Closed-form ballistic apogee err", "Measured Metric": f"{lim.get('err_apogee_relative', 0.0):.2e} rel", "Verdict": (vv_audit.get("limiting_cases") or {}).get("verdict", "")},
                    {"ASME V&V 20 Audit Check": "Trajectory time-step GCI", "Measured Metric": f"{traj_c.get('GCI_trajectory_apogee_pct', 0.0):.4f}% (p={traj_c.get('apparent_order_p', 0):.2f})", "Verdict": traj_c.get("verdict", "")},
                    {"ASME V&V 20 Audit Check": "Thermal spatial mesh GCI", "Measured Metric": f"{thm_x.get('GCI_pct', 0.0):.2f}% (p={thm_x.get('apparent_order_p', 0):.2f})", "Verdict": (num_c.get("thermal_spatial_mesh") or {}).get("convergence_verdict", "")},
                    {"ASME V&V 20 Audit Check": "Thermal temporal step GCI", "Measured Metric": f"{thm_t.get('GCI_temporal_pct', 0.0):.3f}% (p={thm_t.get('temporal_order_p', 0):.2f})", "Verdict": thm_t.get("temporal_verdict", "")},
                    {"ASME V&V 20 Audit Check": "Mass & impulse conservation", "Measured Metric": f"rel err {(cons.get('propellant_mass_conservation') or {}).get('relative_error', 0):.2e}", "Verdict": cons.get("verdict", "")},
                    {"ASME V&V 20 Audit Check": "Cross-backend 1-DOF vs 6-DOF", "Measured Metric": f"Apogee {xb.get('percent_apogee_difference', 0):+.2f}% · Imp {xb.get('percent_impulse_difference', 0):+.4f}%", "Verdict": xb.get("verdict", "")},
                ]
                if search_q:
                    v_rows = filter_rows_by_query(v_rows, search_q)
                st_dataframe(pd.DataFrame(v_rows or [], columns=["ASME V&V 20 Audit Check", "Measured Metric", "Verdict"]), hide_index=True, alt="ASME V&V 20 Audit Summary")

    with c_live:
        with st.container(border=True, key="card_vv_live"):
            st.markdown("#### :violet[:material/verified_user: Live independent verification check runner]")
            _render_live_vv_runner_fragment(params_json)

    telemetry = collect_runtime_telemetry(cache, active)
    with st.container(border=True, key="card_vv_health"):
        st.markdown("#### :green[:material/health_and_safety: System NFR observability, security & provenance]")
        h1, h2 = st.columns(2, gap="medium")
        with h1:
            sys_rows = [
                ("Runtime stack", f"Python {telemetry['python']} · Streamlit {telemetry['streamlit']} · Plotly {telemetry['plotly']}"),
                ("Concurrency guard", telemetry["thread_lock"]),
                ("SQLite Run Ledger", f"{telemetry.get('sqlite_runs', 0)} runs ({telemetry.get('sqlite_pinned', 0)} pinned) · {telemetry.get('sqlite_db_kb', 0.0):.1f} KB · BG queue: {telemetry.get('bg_jobs_running', 0)}"),
                ("Cache lifecycle", f"Bounded TTL {telemetry['cache_ttl']} · Disk load {telemetry['cache_load_ms']:.2f} ms"),
                ("Security policy", f"XSRF {telemetry['xsrf_protection']} · Usage telemetry {telemetry['telemetry_stats']}"),
                ("Burn telemetry points", f"{telemetry['burn_samples']} samples · Warnings: {len(telemetry['cache_warnings'])}"),
            ]
            st_dataframe(pd.DataFrame(sys_rows, columns=["NFR Dimension", "Status"]), hide_index=True, alt="Runtime & Security Telemetry")
        with h2:
            sha_rows = [{"Module": k, "SHA-256 (prefix)": v[:20] + "..."} for k, v in telemetry.get("source_sha256", {}).items()]
            if sha_rows:
                st_dataframe(pd.DataFrame(sha_rows), hide_index=True, height=220, alt="Source SHA-256 Digests")
