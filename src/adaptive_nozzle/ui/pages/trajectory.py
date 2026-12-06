"""Trajectory, Region 1/2 Regime Split, and Persistent SQLite A/B Run Comparator view."""
from __future__ import annotations

import json
from typing import Any, Dict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from adaptive_nozzle.simulation.motor_and_drag import trapz
from adaptive_nozzle.subsystems.hardware_and_presets import AUTHORITATIVE_MISSION_PRESET
from adaptive_nozzle.ui.run_store import (
    delete_run,
    list_saved_runs,
    load_saved_run,
    save_simulation_run,
    set_run_pinned,
)
from adaptive_nozzle.ui.theme_utils import (
    add_region_bands,
    apply_dark_plotly_theme,
    filter_rows_by_query,
    st_dataframe,
    st_plotly_chart,
)
from adaptive_nozzle.ui.workbench_state import compute_region_breakdown, serialize_active_telemetry


def _render_run_comparator_section(
    active: Dict[str, Any],
    params: dict,
    cache: Dict[str, Any] | None = None,
) -> None:
    """Persistent SQLite run catalog, A/B delta comparator, and curve overlay."""
    with st.container(border=True, key="card_traj_cmp"):
        st.markdown("#### :orange[:material/compare: Persistent A/B Run Comparator & Telemetry Export]")

        c_pin1, c_pin2 = st.columns(2, gap="small")
        with c_pin1:
            if st.button("Pin current active run as Reference A", key="btn_pin_snapshot", icon=":material/push_pin:", width="stretch"):
                st.session_state["pinned_snapshot"] = {
                    "source_label": active["source_label"],
                    "fixed_apogee_km": active["fixed_apogee_km"],
                    "adaptive_apogee_km": active["adaptive_apogee_km"],
                    "net_gain_km": active["net_gain_km"],
                    "net_gain_pct": active["net_gain_pct"],
                    "impulse_adaptive_Ns": active["impulse_adaptive_Ns"],
                    "isp_adaptive_s": active["isp_adaptive_s"],
                }
        with c_pin2:
            if st.button("Save active run to SQLite library", key="btn_save_sqlite_run", icon=":material/database:", width="stretch"):
                pj = json.dumps(params or AUTHORITATIVE_MISSION_PRESET, default=float, sort_keys=True)
                rid = save_simulation_run(active, pj, pinned=True)
                st.session_state["active_saved_run_id"] = rid
                st.toast(f"Saved & pinned run `{rid}` to SQLite library.")

        saved_runs = list_saved_runs(limit=30)
        snap = st.session_state.get("pinned_snapshot")

        # Interactive SQLite Reference A selector (persisted across reloads)
        ref_data: Dict[str, Any] | None = None
        if saved_runs:
            run_ids = [r["run_id"] for r in saved_runs]
            run_labels = {
                r["run_id"]: f"{'[Pinned] ' if r['pinned'] else ''}{r['label']} ({r['adaptive_apogee_km']:.1f} km)"
                for r in saved_runs
            }
            sel_a = st.selectbox(
                "Compare saved Reference Run A against Active B",
                options=run_ids,
                format_func=lambda rid: run_labels.get(rid, rid),
                key="ab_cmp_run_a_select",
            )
            ref_row = next((r for r in saved_runs if r["run_id"] == sel_a), None)
            if ref_row:
                ref_data = ref_row

        base_a = snap if snap is not None else ref_data
        if base_a:
            cmp_rows = [
                ("Fixed apogee (km)", f"{float(base_a['fixed_apogee_km']):.2f}", f"{active['fixed_apogee_km']:.2f}", f"{active['fixed_apogee_km'] - float(base_a['fixed_apogee_km']):+.2f}"),
                ("Adaptive apogee (km)", f"{float(base_a['adaptive_apogee_km']):.2f}", f"{active['adaptive_apogee_km']:.2f}", f"{active['adaptive_apogee_km'] - float(base_a['adaptive_apogee_km']):+.2f}"),
                ("Net gain (km)", f"{float(base_a['net_gain_km']):+.2f}", f"{active['net_gain_km']:+.2f}", f"{active['net_gain_km'] - float(base_a['net_gain_km']):+.2f}"),
                ("Net gain (%)", f"{float(base_a['net_gain_pct']):+.2f}%", f"{active['net_gain_pct']:+.2f}%", f"{active['net_gain_pct'] - float(base_a['net_gain_pct']):+.2f}%"),
                ("Delivered Isp (s)", f"{float(base_a['isp_adaptive_s']):.2f}", f"{active['isp_adaptive_s']:.2f}", f"{active['isp_adaptive_s'] - float(base_a['isp_adaptive_s']):+.2f}"),
            ]
            st_dataframe(pd.DataFrame(cmp_rows, columns=["Metric", "Reference A", "Active B", "Delta (B - A)"]), hide_index=True, alt="A/B Run Delta Comparison")
        else:
            st.caption("Run any 1-DOF or 6-DOF sweep (auto-saved to SQLite) or pin a snapshot above to inspect A/B deltas.")

        if saved_runs:
            exp_hist = st.expander(
                f"SQLite Run Library ({len(saved_runs)} stored across sessions)",
                expanded=False,
                on_change="rerun",
                key="exp_sqlite_history",
            )
            if exp_hist.open:
                with exp_hist:
                    hist_rows = [{
                        "Pin": "Pinned" if r["pinned"] else "",
                        "Label": r["label"],
                        "Mode": r["source_mode"],
                        "Adp (km)": round(float(r["adaptive_apogee_km"]), 2),
                        "Gain (%)": round(float(r["net_gain_pct"]), 2),
                        "ARmax": round(float(r["ar_max"]), 1),
                        "Created UTC": r["created_utc"],
                    } for r in saved_runs]
                    st_dataframe(pd.DataFrame(hist_rows), hide_index=True, height=190, alt="SQLite Run Library")

                    sel_manage = st.selectbox(
                        "Manage saved run",
                        options=[r["run_id"] for r in saved_runs],
                        format_func=lambda rid: f"{next((x['label'] for x in saved_runs if x['run_id'] == rid), rid)} [{rid[:14]}]",
                        key="sqlite_manage_run_id",
                    )
                    m_rec = next((r for r in saved_runs if r["run_id"] == sel_manage), None)
                    act1, act2, act3 = st.columns(3, gap="small")
                    with act1:
                        if st.button("Load as Active", key="btn_load_sqlite_run", width="stretch"):
                            loaded = load_saved_run(sel_manage, cache=cache)
                            if loaded is not None:
                                st.session_state["live_sim_result"] = loaded
                                st.session_state["live_sim_params_json"] = loaded.get("params_json")
                                st.session_state["active_saved_run_id"] = loaded.get("run_id")
                                st.rerun()
                    with act2:
                        if m_rec is not None:
                            is_p = bool(m_rec["pinned"])
                            if st.button("Unpin" if is_p else "Pin", key="btn_pin_toggle_sqlite", width="stretch"):
                                set_run_pinned(sel_manage, not is_p)
                                st.rerun()
                    with act3:
                        if st.button("Delete", key="btn_del_sqlite_run", disabled=(sel_manage == "auth_6dof_baseline"), width="stretch"):
                            if delete_run(sel_manage):
                                st.rerun()

        exp_traj = st.expander("Export trajectory CSV & summary JSON", expanded=False, on_change="rerun", key="exp_traj_dl")
        if exp_traj.open:
            with exp_traj:
                payload = serialize_active_telemetry(active, params or AUTHORITATIVE_MISSION_PRESET)
                d1, d2, d3 = st.columns(3)
                with d1:
                    st.download_button("Burn CSV", data=payload["burn_csv"], file_name="ar75_burn_timeseries.csv", mime="text/csv", key="dl_csv_burn", width="stretch")
                with d2:
                    st.download_button("Flight CSV", data=payload["flight_csv"] or payload["burn_csv"], file_name="ar75_adaptive_flight.csv", mime="text/csv", key="dl_csv_flight", width="stretch")
                with d3:
                    st.download_button("Summary JSON", data=payload["summary_json"], file_name="ar75_summary.json", mime="application/json", key="dl_json_sum", width="stretch")


def render_trajectory_tab(
    active: Dict[str, Any],
    params: dict | None = None,
    cache: Dict[str, Any] | None = None,
) -> None:
    """Render Region 1/2 analysis, delivered thrust, altitude curve, losses, Pe/Pa, and Run Comparator."""
    burn_df = active["burn_df"]
    ad_fl = active["adaptive_flight_df"]
    fx_fl = active["fixed_flight_df"]
    if burn_df is None or burn_df.empty:
        st.warning("No burn-phase trajectory data available.")
        return

    search_q = str(st.session_state.get("top_search_filter", "")).strip().lower()
    region_data = compute_region_breakdown(active, params or AUTHORITATIVE_MISSION_PRESET)
    t_burn_end = float(burn_df["time"].iloc[-1])

    if region_data:
        r1 = region_data.get("region1")
        r2 = region_data.get("region2")
        tot = region_data.get("total")
        sq = region_data.get("scientific_questions", {})
        t_star = region_data.get("transition_time_s")
        alt_star_km = region_data.get("transition_altitude_km")
        with st.container(border=True, key="card_traj_regions"):
            st.markdown("#### :blue[:material/splitscreen: Region 1 (Active Expansion) vs. Region 2 (ARmax Saturated)]")
            rk1, rk2, rk3, rk4 = st.columns(4, gap="medium")
            with rk1:
                st.metric(
                    "Regime transition (t* & Alt)",
                    f"{float(t_star):.2f} s" if t_star is not None else "No saturation",
                    delta=(
                        f"{float(alt_star_km):.2f} km · {region_data['pct_expanding']:.1f}% R1 / {region_data['pct_saturated']:.1f}% R2"
                        if t_star is not None and alt_star_km is not None
                        else "100% burn inside Region 1"
                    ),
                    delta_color="off",
                    border=True,
                    height="stretch",
                )
            with rk2:
                st.metric(
                    "Region 1 impulse benefit (q1)",
                    f"{float(sq.get('q1_expansionBenefitNs', 0.0)) / 1000.0:+.2f} kN·s",
                    delta=(
                        f"{float(sq.get('q1_expansionBenefitPctOfTotal', 0.0)):.1f}% of gain · Isp {float(r1['ispDiffMeanS']):+.2f} s"
                        if r1
                        else "N/A"
                    ),
                    border=True,
                    height="stretch",
                )
            with rk3:
                st.metric(
                    "Region 2 impulse benefit (q2)",
                    f"{float(sq.get('q2_saturatedBenefitNs', 0.0)) / 1000.0:+.2f} kN·s" if r2 else "0.00 kN·s",
                    delta=(
                        f"{float(sq.get('q2_saturatedBenefitPctOfTotal', 0.0)):.1f}% of gain · Isp {float(r2['ispDiffMeanS']):+.2f} s"
                        if r2
                        else "ARmax not reached"
                    ),
                    border=True,
                    height="stretch",
                )
            with rk4:
                r2_isp_mean = (
                    float(r2["adaptiveIspMeanS"])
                    if r2 is not None
                    else (float(r1["adaptiveIspMeanS"]) if r1 is not None else 0.0)
                )
                r2_delta = (
                    f"+{float(sq.get('q3_saturatedIspAdvantageS', 0.0)):.2f} s · +{float(sq.get('q3_saturatedThrustAdvantageN', 0.0)):.0f} N"
                    if r2 is not None
                    else "Region 1 only"
                )
                st.metric(
                    "Region 2 mean Isp & thrust lead",
                    f"{r2_isp_mean:.1f} s",
                    delta=r2_delta,
                    border=True,
                    height="stretch",
                )

            rc_tbl, rc_fig = st.columns([1.45, 1.0], gap="medium")
            with rc_tbl:
                reg_rows = []
                for lbl, sec, share in (
                    ("Region 1 — Active Expansion", r1, sq.get("q1_expansionBenefitPctOfTotal", 0.0)),
                    ("Region 2 — ARmax Saturated", r2, sq.get("q2_saturatedBenefitPctOfTotal", 0.0)),
                    ("Total Powered Flight", tot, 100.0),
                ):
                    if not sec:
                        continue
                    t0_s, t1_s = sec["timeRangeS"]
                    reg_rows.append({
                        "Operating Window": lbl,
                        "Time Span (s)": f"{t0_s:.2f} -> {t1_s:.2f}",
                        "Burn Share": f"{sec['pctOfBurn']:.1f}%",
                        "Fixed Isp (s)": round(float(sec["fixedIspMeanS"]), 2),
                        "Adaptive Isp (s)": round(float(sec["adaptiveIspMeanS"]), 2),
                        "Impulse Gain (N·s)": round(float(sec["impulseDiffNs"]), 1),
                        "Gain Share": f"{float(share):.1f}%",
                        "Mean Thrust Diff (N)": round(float(sec["thrustDiffMeanN"]), 1),
                        "AR Span": f"{sec['arStartAdaptive']:.1f} -> {sec['arEndAdaptive']:.1f}",
                    })
                st_dataframe(pd.DataFrame(reg_rows), hide_index=True, width="stretch", alt="Region 1 vs Region 2 Operating Windows")

            with rc_fig:
                reg_plot_rows = []
                for short_lbl, sec in (("Region 1 (Active)", r1), ("Region 2 (ARmax Sat.)", r2)):
                    if sec:
                        reg_plot_rows.append({"Region": short_lbl, "Impulse Gain (kN·s)": float(sec["impulseDiffNs"]) / 1000.0, "Mean Isp Gain (s)": float(sec["ispDiffMeanS"])})
                if reg_plot_rows:
                    df_rp = pd.DataFrame(reg_plot_rows)
                    fig_reg = go.Figure()
                    fig_reg.add_trace(
                        go.Bar(
                            x=df_rp["Region"],
                            y=df_rp["Impulse Gain (kN·s)"],
                            name="Impulse Gain (kN·s)",
                            marker_color=["#2563EB", "#10B981"][: len(df_rp)],
                            text=[f"{v:+.2f} kN·s" for v in df_rp["Impulse Gain (kN·s)"]],
                            textposition="outside",
                        )
                    )
                    apply_dark_plotly_theme(fig_reg, height=230, margin=dict(l=35, r=15, t=28, b=30), showlegend=False, yaxis=dict(title="Impulse Gain (kN·s)", range=[0, max(df_rp["Impulse Gain (kN·s)"].max() * 1.25, 1.0)]))
                    st_plotly_chart(fig_reg, width="stretch", config={"displaylogo": False}, alt="Region 1 vs Region 2 Impulse Gain")

            fq = region_data.get("four_questions") or {}
            intvs = region_data.get("operating_intervals") or []
            if fq or intvs:
                st.markdown("##### Phase-15 Four Questions & Operating Intervals Timeline")
                q1 = fq.get("q1_nozzle_motion") or {}
                q2 = fq.get("q2_actuator_limits") or {}
                q3 = fq.get("q3_configured_max") or {}
                q4 = fq.get("q4_ideal_expansion") or {}
                fq_rows = [
                    ("Q1 Active Motion", q1.get("question", "Is nozzle moving?"), f"{float(q1.get('pct_burn_moving', 0.0)):.1f}% moving · {float(q1.get('pct_burn_stationary', 0.0)):.1f}% stationary"),
                    ("Q2 Actuator Limit", q2.get("question", "Is actuator limiting?"), f"{float(q2.get('pct_burn_actuator_limiting', 0.0)):.1f}% rate/lag limited (rate-sat {float(q2.get('pct_burn_rate_saturated', 0.0)):.1f}%)"),
                    ("Q3 ARmax Cap", q3.get("question", "At configured ARmax?"), f"{float(q3.get('pct_burn_at_configured_max', 0.0)):.1f}% held at ARmax = {float(q3.get('ar_max_configured', 75.0)):.1f}"),
                    ("Q4 Ideal Ceiling", q4.get("question", "Is ideal AR achievable?"), f"{float(q4.get('pct_burn_ideal_achievable', 0.0)):.1f}% achievable · phys cap {float(q4.get('physical_ARmax_limit', 75.0)):.1f}"),
                ]
                fqc1, fqc2 = st.columns([1.0, 1.25], gap="medium")
                with fqc1:
                    st_dataframe(pd.DataFrame(fq_rows, columns=["Phase-15 Check", "Behavioral Question", "Measured Telemetry"]), hide_index=True, width="stretch", alt="Phase 15 Four Questions")
                with fqc2:
                    if intvs:
                        iv_rows = [{
                            "Interval": iv.get("intervalIndex"),
                            "Regime Label": iv.get("regimeLabel"),
                            "Time (s)": f"{iv['timeRangeS'][0]:.2f} -> {iv['timeRangeS'][1]:.2f}",
                            "Burn %": f"{iv['pctOfBurn']:.1f}%",
                            "Impulse Gain (N·s)": round(float(iv["impulseDiffNs"]), 1),
                            "Limit Cause": (iv.get("fourQuestions") or {}).get("q2_limit_cause", "none"),
                        } for iv in intvs]
                        st_dataframe(pd.DataFrame(iv_rows), hide_index=True, width="stretch", alt="Operating Intervals")

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        with st.container(border=True, key="card_traj_thrust"):
            st.markdown("#### :blue[:material/bolt: Delivered total thrust (kN)]")
            fig_f = go.Figure()
            fig_f.add_trace(go.Scatter(x=burn_df["time"], y=burn_df["fixedTotalThrust"] / 1000.0, name="Fixed nozzle", line=dict(color="#64748B", width=2, dash="dash")))
            fig_f.add_trace(go.Scatter(x=burn_df["time"], y=burn_df["adaptiveTotalThrust"] / 1000.0, name="Adaptive nozzle", line=dict(color="#2563EB", width=2.8)))
            add_region_bands(fig_f, region_data, t_burn_end)
            apply_dark_plotly_theme(fig_f, height=350, margin=dict(l=55, r=20, t=68, b=40), xaxis_title="Burn time (s)", yaxis_title="Thrust (kN)", legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0.0, xanchor="left", font=dict(color="#CBD5E1"), bgcolor="rgba(0,0,0,0)"))
            st_plotly_chart(fig_f, width="stretch", config={"displaylogo": False}, alt="Delivered Total Thrust")

    with col2:
        with st.container(border=True, key="card_traj_alt"):
            st.markdown("#### :green[:material/altitude: Launch-to-apogee altitude curve]")
            fig_alt = go.Figure()
            if fx_fl is not None and ad_fl is not None and not fx_fl.empty and not ad_fl.empty:
                fig_alt.add_trace(go.Scatter(x=fx_fl["t"], y=fx_fl["altitude"] / 1000.0, name="Fixed trajectory", line=dict(color="#64748B", width=2, dash="dash")))
                fig_alt.add_trace(go.Scatter(x=ad_fl["t"], y=ad_fl["altitude"] / 1000.0, name="Adaptive trajectory", line=dict(color="#059669", width=2.8)))
            else:
                fig_alt.add_trace(go.Scatter(x=burn_df["time"], y=burn_df["fixedAltitudeBurn"] / 1000.0, name="Fixed burn altitude", line=dict(color="#64748B", width=2, dash="dash")))
                fig_alt.add_trace(go.Scatter(x=burn_df["time"], y=burn_df["adaptiveAltitudeBurn"] / 1000.0, name="Adaptive burn altitude", line=dict(color="#059669", width=2.8)))
            fig_alt.add_hline(y=1000.0, line_dash="dot", line_color="#E11D48", annotation_text="1,000 km USSA-76 limit")
            apply_dark_plotly_theme(fig_alt, height=350, margin=dict(l=55, r=20, t=68, b=40), xaxis_title="Flight time (s)", yaxis_title="Altitude (km)", legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0.0, xanchor="left", font=dict(color="#CBD5E1"), bgcolor="rgba(0,0,0,0)"))
            st_plotly_chart(fig_alt, width="stretch", config={"displaylogo": False}, alt="Launch to Apogee Altitude")

    col3, col4 = st.columns(2, gap="medium")
    with col3:
        with st.container(border=True, key="card_traj_isp"):
            st.markdown("#### :blue[:material/local_fire_department: Instantaneous delivered Isp]")
            fig_isp = go.Figure()
            fig_isp.add_trace(go.Scatter(x=burn_df["time"], y=burn_df["fixedInstantaneousIsp"], name="Fixed Isp (s)", line=dict(color="#64748B", dash="dash")))
            fig_isp.add_trace(go.Scatter(x=burn_df["time"], y=burn_df["adaptiveInstantaneousIsp"], name="Adaptive Isp (s)", line=dict(color="#0891B2", width=2.8)))
            add_region_bands(fig_isp, region_data, t_burn_end)
            apply_dark_plotly_theme(fig_isp, height=335, margin=dict(l=55, r=20, t=68, b=40), xaxis_title="Burn time (s)", yaxis_title="Delivered Isp (s)", legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0.0, xanchor="left", font=dict(color="#CBD5E1"), bgcolor="rgba(0,0,0,0)"))
            st_plotly_chart(fig_isp, width="stretch", config={"displaylogo": False}, alt="Instantaneous Delivered Isp")

    with col4:
        with st.container(border=True, key="card_traj_loss"):
            st.markdown("#### :red[:material/compress: Nozzle losses & aero drag relief]")
            rows = []
            if "adaptiveDivergenceFactor" in burn_df:
                rows.append({"Loss / aero mechanism": "Rao divergence factor", "Fixed AR0": f"{burn_df['fixedDivergenceFactor'].mean():.4f}", "Adaptive sliding-petal": f"{burn_df['adaptiveDivergenceFactor'].mean():.4f}"})
            if "adaptiveTwoPhaseEfficiencySeries" in burn_df:
                rows.append({"Loss / aero mechanism": "Mean two-phase Al2O3 eta", "Fixed AR0": f"{burn_df['fixedTwoPhaseEfficiencySeries'].mean():.4f}", "Adaptive sliding-petal": f"{burn_df['adaptiveTwoPhaseEfficiencySeries'].mean():.4f}"})
            if "adaptiveBoundaryLayerEtaBL" in burn_df:
                rows.append({"Loss / aero mechanism": "Mean boundary-layer eta_BL", "Fixed AR0": f"{burn_df['fixedBoundaryLayerEtaBL'].mean():.4f}", "Adaptive sliding-petal": f"{burn_df['adaptiveBoundaryLayerEtaBL'].mean():.4f}"})
            if "adaptiveSealEfficiency" in burn_df:
                rows.append({"Loss / aero mechanism": "Mean RL10 seal efficiency", "Fixed AR0": f"{burn_df['fixedSealEfficiency'].mean():.5f}", "Adaptive sliding-petal": f"{burn_df['adaptiveSealEfficiency'].mean():.5f}"})
            if "adaptiveBaseDragReliefFactor" in burn_df:
                rows.append({"Loss / aero mechanism": "Powered base-drag relief", "Fixed AR0": "1.0000 (none)", "Adaptive sliding-petal": f"{burn_df['adaptiveBaseDragReliefFactor'].mean():.4f}"})
            if "adaptiveFrictionLoss" in burn_df and len(burn_df) > 1:
                fx_fric = float(trapz(burn_df["fixedFrictionLoss"].to_numpy(dtype=float), burn_df["time"].to_numpy(dtype=float)))
                ad_fric = float(trapz(burn_df["adaptiveFrictionLoss"].to_numpy(dtype=float), burn_df["time"].to_numpy(dtype=float)))
                rows.append({"Loss / aero mechanism": "Integrated wall-friction loss", "Fixed AR0": f"{fx_fric:,.0f} N·s", "Adaptive sliding-petal": f"{ad_fric:,.0f} N·s"})
            if search_q:
                rows = filter_rows_by_query(rows, search_q)
            st_dataframe(pd.DataFrame(rows or [], columns=["Loss / aero mechanism", "Fixed AR0", "Adaptive sliding-petal"]), hide_index=True, alt="Nozzle Losses & Drag Relief")

    c_pe, c_cmp = st.columns([1.25, 1.0], gap="medium")
    with c_pe:
        with st.container(border=True, key="card_traj_pepa"):
            st.markdown("#### :violet[:material/compare_arrows: Altitude pressure matching Pe/Pa & Summerfield floor]")
            if "adaptivePePaRatio" in burn_df and "fixedPePaRatio" in burn_df:
                fig_pe = go.Figure()
                fig_pe.add_trace(go.Scatter(x=burn_df["time"], y=np.clip(burn_df["fixedPePaRatio"], 0.0, 25.0), name="Fixed AR0 Pe/Pa (clipped 25)", line=dict(color="#64748B", width=2, dash="dash")))
                fig_pe.add_trace(go.Scatter(x=burn_df["time"], y=np.clip(burn_df["adaptivePePaRatio"], 0.0, 25.0), name="Adaptive Pe/Pa (clipped 25)", line=dict(color="#7C3AED", width=2.8)))
                fig_pe.add_hline(y=1.0, line_dash="dot", line_color="#059669", annotation_text="Ideal expansion Pe = Pa", annotation_position="top left", annotation_font=dict(color="#6EE7B7", size=10), annotation_bgcolor="rgba(11, 17, 30, 0.82)")
                fig_pe.add_hline(y=0.40, line_dash="dot", line_color="#DC2626", annotation_text="Summerfield separation (0.40)", annotation_position="top right", annotation_font=dict(color="#FCA5A5", size=10), annotation_bgcolor="rgba(11, 17, 30, 0.82)")
                add_region_bands(fig_pe, region_data, t_burn_end)
                apply_dark_plotly_theme(fig_pe, height=325, margin=dict(l=55, r=20, t=68, b=40), xaxis_title="Burn time (s)", yaxis_title="Exit / Ambient Pressure (Pe/Pa)", legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0.0, xanchor="left", font=dict(color="#CBD5E1"), bgcolor="rgba(0,0,0,0)"))
                st_plotly_chart(fig_pe, width="stretch", config={"displaylogo": False}, alt="Pe over Pa Pressure Matching")
            else:
                st.info("Pe/Pa trace unavailable for this dataset.")

    with c_cmp:
        _render_run_comparator_section(active, params or AUTHORITATIVE_MISSION_PRESET, cache=cache)
