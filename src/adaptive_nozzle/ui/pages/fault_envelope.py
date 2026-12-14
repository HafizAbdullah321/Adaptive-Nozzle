"""Fault & Drivetrain (G1.4) and USSA-76 Envelope / Monte Carlo UQ views."""
from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from adaptive_nozzle.ui.theme_utils import (
    apply_dark_plotly_theme,
    filter_rows_by_query,
    st_dataframe,
    st_plotly_chart,
)
from adaptive_nozzle.ui.workbench_state import compute_break_even_mechanism_mass_kg


def render_fault_tab(cache: Dict[str, Any]) -> None:
    """Render 3-petal asymmetric torque & single-petal jam fault envelopes."""
    report = cache.get("fault_envelope") or {}
    asym = report.get("asymmetric_petal_loading") or {}
    stuck = report.get("stuck_petal_faults") or {}
    search_q = str(st.session_state.get("top_search_filter", "")).strip().lower()

    if not asym or not stuck:
        st.caption("Fault report JSON not found in outputs/reports/. Run CLI --mode fault-upgrade to regenerate.")
        return

    with st.container(horizontal=True, key="kpi_fault_row"):
        st.metric("Master torque safety factor", f"{asym.get('master_torque_safety_factor', 0.0):.2f}x", delta=f"Peak {asym.get('peak_master_torque_Nm', 0.0):.2f} N·m", border=True, height="stretch")
        st.metric("Kevlar belt tensile SF", f"{asym.get('belt_tensile_safety_factor', 0.0):.1f}x", delta=f"Tooth shear {asym.get('belt_tooth_shear_safety_factor', 0.0):.1f}x", border=True, height="stretch")
        st.metric("Max elastic petal skew", f"{asym.get('max_elastic_petal_skew_mm', 0.0):.4f} mm", delta=f"SF {asym.get('skew_safety_factor', 0.0):.0f}x", border=True, height="stretch")
        st.metric("Asymmetric TVC gimbal demand", f"{asym.get('peak_required_gimbal_deg', 0.0):.2f} deg", delta=f"SF {asym.get('gimbal_angle_safety_factor', 0.0):.2f}x vs 6.0 deg", border=True, height="stretch")

    c1, c2 = st.columns([1.0, 1.5], gap="medium")
    with c1:
        with st.container(border=True, key="card_fault_torque"):
            st.markdown("#### :orange[:material/settings: 3-petal asymmetric screw torques (G1.4)]")
            st.caption(
                f"Pressure skew: +/-{asym.get('pressure_skew_fraction', 0.2) * 100:.0f}% · "
                f"Rail friction mu: {asym.get('rail_friction_coefficients', [])}"
            )
            torques = asym.get("peak_per_petal_torque_Nm", [0.51, 0.51, 0.55])
            df_t = pd.DataFrame({"Petal": ["Petal 1 (0 deg)", "Petal 2 (120 deg)", "Petal 3 (240 deg)"], "Peak screw torque (N·m)": torques})
            fig_t = px.bar(df_t, x="Petal", y="Peak screw torque (N·m)", text_auto=".3f", color="Petal", color_discrete_sequence=["#2563EB", "#0891B2", "#D97706"])
            apply_dark_plotly_theme(fig_t, height=300, margin=dict(l=35, r=15, t=15, b=35), showlegend=False)
            st_plotly_chart(fig_t, width="stretch", config={"displaylogo": False}, alt="3-Petal Asymmetric Screw Torques")

    with c2:
        with st.container(border=True, key="card_fault_jam"):
            st.markdown("#### :red[:material/shield: Single-petal jam: belt freeze vs uncoupled]")
            cases = stuck.get("cases", [])
            rows = []
            for c in cases:
                sb = c["synchronized_belt_freeze"]
                uj = c["hypothetical_uncoupled_jam"]
                rows.append({
                    "Jam AR": c["jam_area_ratio"],
                    "Stroke (mm)": round(c["jam_stroke_mm"], 1),
                    "Belt-freeze apogee (km)": round(sb["calibrated_apogee_km"], 2),
                    "vs Fixed AR0 (km)": round(sb["vs_fixed_baseline_km"], 2),
                    "Belt-freeze gimbal (deg)": sb["peak_gimbal_deg"],
                    "Uncoupled side force (N)": round(uj["peak_equivalent_side_force_N"], 1),
                    "Uncoupled gimbal (deg)": round(uj["peak_required_gimbal_deg"], 2),
                    "Uncoupled <= 6 deg cap": uj["within_gimbal_limit"],
                })
            df_j = pd.DataFrame(rows)
            fig_j = go.Figure()
            fig_j.add_trace(go.Bar(x=[f"AR {r['Jam AR']:.1f}" for r in rows], y=[r["Belt-freeze gimbal (deg)"] for r in rows], name="RL10B-2 synchronized belt freeze (0 deg)", marker_color="#059669"))
            fig_j.add_trace(go.Bar(x=[f"AR {r['Jam AR']:.1f}" for r in rows], y=[r["Uncoupled gimbal (deg)"] for r in rows], name="Hypothetical uncoupled single-petal jam", marker_color="#E11D48"))
            fig_j.add_hline(y=6.0, line_dash="dot", line_color="#D97706", annotation_text="6.0 deg TVC gimbal limit")
            apply_dark_plotly_theme(fig_j, barmode="group", height=320, margin=dict(l=50, r=20, t=68, b=38), yaxis_title="Required TVC gimbal (deg)", legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0.0, xanchor="left", font=dict(color="#CBD5E1"), bgcolor="rgba(0,0,0,0)"))
            st_plotly_chart(fig_j, width="stretch", config={"displaylogo": False}, alt="Single-Petal Jam Gimbal Comparison")
            disp_rows = filter_rows_by_query(rows, search_q) if search_q else rows
            st_dataframe(pd.DataFrame(disp_rows or [], columns=list(df_j.columns) if not df_j.empty else None), hide_index=True, alt="Single-Petal Jam Fault Cases")


@st.fragment
def _render_mga_sensitivity_fragment(break_even_kg: float = 7.47, base_mech_kg: float = 4.32) -> None:
    mga_pct = st.slider("Mass Growth Allowance (MGA %)", min_value=0, max_value=85, value=25, step=5, key="sl_env_mga_pct")
    hw_mass = base_mech_kg * (1.0 + mga_pct / 100.0)
    headroom = break_even_kg - hw_mass
    st.caption(
        f"Catalog hardware = {base_mech_kg:.2f} kg · With +{mga_pct}% MGA -> {hw_mass:.2f} kg "
        f"({'+' if headroom >= 0 else ''}{headroom:.2f} kg margin below ~{break_even_kg:.2f} kg 6-DOF break-even)."
    )
    st.progress(min(max(hw_mass / max(break_even_kg, 1e-6), 0.0), 1.0))


def render_envelope_tab(cache: Dict[str, Any]) -> None:
    """Render LHS Monte Carlo UQ, USSA-76 ceiling tradeoffs, and MGA sensitivity."""
    cred = cache.get("credibility") or {}
    report = cache.get("fault_envelope") or {}
    uq = cred.get("monte_carlo_uq") or {}
    env = report.get("ussa76_ceiling_envelope") or {}

    if uq:
        with st.container(horizontal=True, key="kpi_env_row"):
            g_pct = uq.get("gain_pct", {})
            st.metric("Monte Carlo p50 gain (N=48)", f"+{uq.get('gain_km', {}).get('p50', 0):.2f} km", delta=f"+{g_pct.get('p50', 0):.2f}% (90% CI [{g_pct.get('p05', 0):.2f}%, {g_pct.get('p95', 0):.2f}%])", border=True, height="stretch")
            st.metric("P(Adaptive > Fixed)", f"{uq.get('prob_adaptive_outperforms_fixed', 0) * 100:.1f}%", delta="All 48 LHS samples outperform", border=True, height="stretch")
            st.metric("Uncapped P(Apogee <= 1,000 km)", f"{uq.get('prob_apogee_below_1000km', 0) * 100:.1f}%", delta="Boundary case right near ceiling", delta_color="off", border=True, height="stretch")

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True, key="card_env_var"):
            st.markdown("#### :violet[:material/donut_large: Variance contribution to net gain (LHS N=48)]")
            var_dict = uq.get("variance_contribution_gain_pct", {})
            df_v = pd.DataFrame(sorted(var_dict.items(), key=lambda kv: kv[1], reverse=False), columns=["Uncertain input parameter", "Share of gain variance (%)"])
            fig_v = px.bar(df_v, x="Share of gain variance (%)", y="Uncertain input parameter", orientation="h", text_auto=".1f", color="Share of gain variance (%)", color_continuous_scale=["#38BDF8", "#6366F1", "#7C3AED"])
            apply_dark_plotly_theme(fig_v, height=340, margin=dict(l=20, r=20, t=15, b=35), coloraxis_showscale=False)
            st_plotly_chart(fig_v, width="stretch", config={"displaylogo": False}, alt="Variance Contribution to Net Gain")

    with c2:
        with st.container(border=True, key="card_env_trade"):
            st.markdown("#### :green[:material/public: USSA-76 ceiling tradeoffs: ballast vs ARmax collar]")
            bal_df = pd.DataFrame(env.get("payload_ballast_sweep", []))
            ar_df = pd.DataFrame(env.get("armax_collar_sweep", []))
            if not bal_df.empty:
                fig_b = go.Figure()
                fig_b.add_trace(go.Scatter(x=bal_df["added_payload_ballast_kg"], y=bal_df["prob_below_1000km_calibrated"] * 100.0, name="Payload ballast P(<=1000 km) %", mode="lines+markers", line=dict(color="#059669", width=2.8)))
                fig_b.add_trace(go.Scatter(x=bal_df["added_payload_ballast_kg"], y=bal_df["uq_p50_gain_km"], name="p50 net gain (km)", yaxis="y2", mode="lines+markers", line=dict(color="#2563EB", width=2.5, dash="dash")))
                apply_dark_plotly_theme(fig_b, height=285, margin=dict(l=55, r=55, t=68, b=38), xaxis_title="Added payload ballast (kg)", yaxis=dict(title="P(Apogee <= 1,000 km) %"), yaxis2=dict(title="p50 gain (km)", overlaying="y", side="right", showgrid=False, tickfont=dict(color="#94A3B8")), legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0.0, xanchor="left", font=dict(color="#CBD5E1"), bgcolor="rgba(0,0,0,0)"))
                st_plotly_chart(fig_b, width="stretch", config={"displaylogo": False}, alt="USSA-76 Ceiling Tradeoffs")
            if not ar_df.empty:
                st_dataframe(
                    ar_df[["armax_cap", "nominal_calibrated_apogee_km", "uq_p50_gain_km", "prob_below_1000km_calibrated", "prob_outperforms_fixed"]],
                    column_config={
                        "armax_cap": st.column_config.NumberColumn("ARmax collar", format="%.0f"),
                        "nominal_calibrated_apogee_km": st.column_config.NumberColumn("Calibrated apogee (km)", format="%.2f"),
                        "uq_p50_gain_km": st.column_config.NumberColumn("p50 gain (km)", format="+%.2f"),
                        "prob_below_1000km_calibrated": st.column_config.NumberColumn("P(<=1,000 km)", format="%.3f"),
                        "prob_outperforms_fixed": st.column_config.NumberColumn("P(win)", format="%.2f"),
                    },
                    hide_index=True,
                    alt="ARmax Collar Sweep",
                )

    with st.container(border=True, key="card_env_mga"):
        st.markdown("#### :blue[:material/scale: 25% NASA MGA mass sensitivity check]")
        base_mech_kg = float((cred.get("configuration") or {}).get("mechanism_mass_kg", 4.32))
        be_kg = compute_break_even_mechanism_mass_kg(cache, base_mech_kg=base_mech_kg)
        _render_mga_sensitivity_fragment(break_even_kg=be_kg, base_mech_kg=base_mech_kg)
