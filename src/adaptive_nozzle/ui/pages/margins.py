"""Aeroelastic flutter, transient thermal, acoustic/buffet, and vehicle load margins page."""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from adaptive_nozzle.subsystems.hardware_and_presets import AUTHORITATIVE_MISSION_PRESET
from adaptive_nozzle.ui.theme_utils import (
    add_region_bands,
    apply_dark_plotly_theme,
    filter_rows_by_query,
    st_dataframe,
    st_plotly_chart,
)
from adaptive_nozzle.ui.workbench_state import compute_region_breakdown

_TOP_LEGEND = dict(
    orientation="h",
    yanchor="bottom",
    y=1.03,
    x=0.0,
    xanchor="left",
    font=dict(color="#CBD5E1", size=11),
    bgcolor="rgba(0,0,0,0)",
)


def _positive_axis_top(values: list[Any], floor: float = 1.0, pad: float = 1.24) -> float:
    peak = 0.0
    for seq in values:
        if seq is None:
            continue
        arr = pd.to_numeric(seq, errors="coerce").dropna()
        if not arr.empty:
            peak = max(peak, float(arr.max()))
    return max(peak * pad, floor)


def render_margins_tab(active: Dict[str, Any], params: dict | None = None) -> None:
    """Render coupled aeroelastic flutter, transient thermal, acoustic/buffet, venting & vehicle load time histories."""
    burn_df = active.get("burn_df")
    if burn_df is None or burn_df.empty or "time" not in burn_df:
        st.warning("No burn-phase telemetry available.")
        return

    search_q = str(st.session_state.get("top_search_filter", "")).strip().lower()
    region_data = compute_region_breakdown(active, params or AUTHORITATIVE_MISSION_PRESET)
    t_vals = burn_df["time"]
    t_end = float(t_vals.iloc[-1])

    def _col_stat(col: str, fn: str, default: float = 0.0) -> float:
        if col not in burn_df:
            return default
        s = pd.to_numeric(burn_df[col], errors="coerce").dropna()
        if s.empty:
            return default
        return float(getattr(s, fn)())

    min_flutter_sf = _col_stat("adaptiveFlutterMarginOfSafety", "min", 0.0)
    peak_wall_temp = _col_stat("adaptiveSkirtWallTemperatureK", "max", 0.0)
    min_acoustic_sf = _col_stat("adaptiveAcousticFatigueMargin", "min", 0.0)
    min_buffet_sf = _col_stat("adaptiveBuffetMarginOfSafety", "min", 0.0)
    peak_spl_db = _col_stat("adaptiveOverallSoundPressureLevelDb", "max", 0.0)
    peak_pogo_g = _col_stat("adaptivePogoDynamicG", "max", 0.0)
    peak_roll_rpm = _col_stat("adaptiveVehicleRollRateRpm", "max", 0.0)
    max_slag_kg = _col_stat("adaptiveRetainedSlagMassKg", "max", 0.0)

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        st.metric("Min flutter margin", f"{min_flutter_sf:.2f}x", delta="Target >= 1.50x across Max-Q", delta_color="normal" if min_flutter_sf >= 1.5 else "off", border=True, height="stretch")
    with k2:
        st.metric("Peak skirt wall temp", f"{peak_wall_temp:.0f} K", delta=f"Min thermal SF {_col_stat('adaptiveThermalMarginOfSafety', 'min', 0.0):.2f}x", delta_color="off", border=True, height="stretch")
    with k3:
        st.metric("Min acoustic / buffet SF", f"{min_acoustic_sf:.2f}x / {min_buffet_sf:.2f}x", delta=f"Peak OASPL {peak_spl_db:.1f} dB", border=True, height="stretch")
    with k4:
        st.metric("Peak Pogo / swirl roll", f"{peak_pogo_g:.3f} g", delta=f"Roll {peak_roll_rpm:.2f} rpm | Slag {max_slag_kg:.2f} kg", delta_color="off", border=True, height="stretch")

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True, key="card_m_flutter"):
            st.markdown("#### :blue[:material/air: Aeroelastic panel flutter, q_crit & skirt wave drag]")
            if "adaptiveFlutterQcritKPa" in burn_df and "adaptiveDynamicPressure" in burn_df:
                fig_fl = go.Figure()
                qcrit_s = burn_df["adaptiveFlutterQcritKPa"]
                qfree_s = burn_df["adaptiveDynamicPressure"] / 1000.0
                fig_fl.add_trace(go.Scatter(x=t_vals, y=qcrit_s, name="Flutter q_crit (kPa)", line=dict(color="#10B981", width=2.5)))
                fig_fl.add_trace(go.Scatter(x=t_vals, y=qfree_s, name="Freestream q (kPa)", line=dict(color="#F59E0B", width=2.4)))
                has_wave = "adaptiveSkirtFlareWaveDragCd" in burn_df and float(pd.to_numeric(burn_df["adaptiveSkirtFlareWaveDragCd"], errors="coerce").abs().max()) > 1e-9
                if has_wave:
                    wave_s = burn_df["adaptiveSkirtFlareWaveDragCd"]
                    fig_fl.add_trace(go.Scatter(x=t_vals, y=wave_s, name="Wave drag Cd", yaxis="y2", line=dict(color="#38BDF8", width=1.9, dash="dot")))
                add_region_bands(fig_fl, region_data, t_end)
                y1_top = _positive_axis_top([qcrit_s, qfree_s], floor=10.0)
                layout_fl: Dict[str, Any] = dict(
                    height=355,
                    margin=dict(l=58, r=58 if has_wave else 24, t=70, b=42),
                    xaxis_title="Burn time (s)",
                    yaxis=dict(title="Pressure (kPa)", range=[0, y1_top]),
                    legend=_TOP_LEGEND,
                )
                if has_wave:
                    layout_fl["yaxis2"] = dict(
                        title="Wave drag Cd",
                        overlaying="y",
                        side="right",
                        showgrid=False,
                        range=[0, _positive_axis_top([burn_df["adaptiveSkirtFlareWaveDragCd"]], floor=0.1)],
                        tickfont=dict(color="#94A3B8"),
                    )
                apply_dark_plotly_theme(fig_fl, **layout_fl)
                st_plotly_chart(fig_fl, width="stretch", config={"displaylogo": False}, alt="Aeroelastic Panel Flutter")
            else:
                st.info("Extended flutter & wave-drag arrays populate on RocketPy baseline runs.")

    with c2:
        with st.container(border=True, key="card_m_thermal"):
            st.markdown("#### :orange[:material/thermostat: Transient skirt wall temp, thermal margin & plume flux]")
            if "adaptiveSkirtWallTemperatureK" in burn_df:
                fig_th = go.Figure()
                t_ad_s = burn_df["adaptiveSkirtWallTemperatureK"]
                t_fx_s = burn_df.get("fixedSkirtWallTemperatureK")
                fig_th.add_trace(go.Scatter(x=t_vals, y=t_ad_s, name="Adaptive wall T (K)", line=dict(color="#F97316", width=2.6)))
                if t_fx_s is not None:
                    fig_th.add_trace(go.Scatter(x=t_vals, y=t_fx_s, name="Fixed bell T (K)", line=dict(color="#94A3B8", width=1.8, dash="dash")))
                has_flux = "plumeIncidentFluxKWm2" in burn_df and float(pd.to_numeric(burn_df["plumeIncidentFluxKWm2"], errors="coerce").abs().max()) > 1e-9
                if has_flux:
                    fig_th.add_trace(go.Scatter(x=t_vals, y=burn_df["plumeIncidentFluxKWm2"], name="Plume flux (kW/m2)", yaxis="y2", line=dict(color="#EF4444", width=2.0, dash="dot")))
                add_region_bands(fig_th, region_data, t_end)
                y_th_top = _positive_axis_top([t_ad_s, t_fx_s], floor=600.0, pad=1.18)
                layout_th: Dict[str, Any] = dict(
                    height=355,
                    margin=dict(l=62, r=58 if has_flux else 24, t=70, b=42),
                    xaxis_title="Burn time (s)",
                    yaxis=dict(title="Temperature (K)", range=[0, y_th_top]),
                    legend=_TOP_LEGEND,
                )
                if has_flux:
                    layout_th["yaxis2"] = dict(
                        title="Flux (kW/m2)",
                        overlaying="y",
                        side="right",
                        showgrid=False,
                        range=[0, _positive_axis_top([burn_df["plumeIncidentFluxKWm2"]], floor=10.0)],
                        tickfont=dict(color="#94A3B8"),
                    )
                apply_dark_plotly_theme(fig_th, **layout_th)
                st_plotly_chart(fig_th, width="stretch", config={"displaylogo": False}, alt="Transient Skirt Wall Temperature")
            else:
                st.info("Extended thermal wall temperature arrays populate on RocketPy baseline runs.")

    c3, c4 = st.columns(2, gap="medium")
    with c3:
        with st.container(border=True, key="card_m_acoustic"):
            st.markdown("#### :violet[:material/graphic_eq: Acoustic fatigue, pressure buffet & compartment venting]")
            if "adaptiveAcousticFatigueMargin" in burn_df and "adaptiveBuffetMarginOfSafety" in burn_df:
                fig_ac = go.Figure()
                ac_s = np.clip(burn_df["adaptiveAcousticFatigueMargin"], 0.0, 25.0)
                bf_s = np.clip(burn_df["adaptiveBuffetMarginOfSafety"], 0.0, 25.0)
                vt_s = np.clip(burn_df["adaptiveCompartmentVentingMargin"], 0.0, 25.0) if "adaptiveCompartmentVentingMargin" in burn_df else None
                fig_ac.add_trace(go.Scatter(x=t_vals, y=ac_s, name="Acoustic SF", line=dict(color="#8B5CF6", width=2.4)))
                fig_ac.add_trace(go.Scatter(x=t_vals, y=bf_s, name="Buffet SF", line=dict(color="#2563EB", width=2.4)))
                if vt_s is not None:
                    fig_ac.add_trace(go.Scatter(x=t_vals, y=vt_s, name="Venting SF", line=dict(color="#10B981", width=2.0, dash="dot")))
                fig_ac.add_hline(
                    y=1.5,
                    line_dash="dot",
                    line_color="#EF4444",
                    annotation_text="Min SF = 1.50",
                    annotation_position="bottom right",
                    annotation_font=dict(color="#FCA5A5", size=10),
                    annotation_bgcolor="rgba(11, 17, 30, 0.85)",
                )
                add_region_bands(fig_ac, region_data, t_end)
                y_ac_top = _positive_axis_top([ac_s, bf_s, vt_s], floor=5.0, pad=1.28)
                apply_dark_plotly_theme(
                    fig_ac,
                    height=345,
                    margin=dict(l=58, r=24, t=70, b=42),
                    xaxis_title="Burn time (s)",
                    yaxis=dict(title="Safety Factor (cap 25x)", range=[0, y_ac_top]),
                    legend=_TOP_LEGEND,
                )
                st_plotly_chart(fig_ac, width="stretch", config={"displaylogo": False}, alt="Acoustic Fatigue & Buffet Safety Factors")
            else:
                st.info("Acoustic & buffet telemetry arrays populate on RocketPy baseline runs.")

    with c4:
        with st.container(border=True, key="card_m_dynamics"):
            st.markdown("#### :green[:material/track_changes: Pogo, TVC gimbal, slag retention & throat erosion]")
            if "adaptiveGimbalAngleDeg" in burn_df:
                fig_dy = go.Figure()
                gimb_s = burn_df["adaptiveGimbalAngleDeg"]
                fig_dy.add_trace(go.Scatter(x=t_vals, y=gimb_s, name="TVC gimbal (deg)", line=dict(color="#06B6D4", width=2.4)))
                has_slag = "adaptiveRetainedSlagMassKg" in burn_df and float(pd.to_numeric(burn_df["adaptiveRetainedSlagMassKg"], errors="coerce").abs().max()) > 1e-9
                if has_slag:
                    fig_dy.add_trace(go.Scatter(x=t_vals, y=burn_df["adaptiveRetainedSlagMassKg"], name="Retained slag (kg)", yaxis="y2", line=dict(color="#F59E0B", width=2.2)))
                pogo_s = burn_df.get("adaptivePogoDynamicG")
                if pogo_s is not None:
                    fig_dy.add_trace(go.Scatter(x=t_vals, y=pogo_s, name="Pogo (g)", line=dict(color="#EC4899", width=1.8, dash="dot")))
                add_region_bands(fig_dy, region_data, t_end)
                y_dy_top = _positive_axis_top([gimb_s, pogo_s], floor=1.0, pad=1.30)
                layout_dy: Dict[str, Any] = dict(
                    height=295,
                    margin=dict(l=58, r=58 if has_slag else 24, t=70, b=38),
                    xaxis_title="Burn time (s)",
                    yaxis=dict(title="Gimbal (deg) / Pogo (g)", range=[0, y_dy_top]),
                    legend=_TOP_LEGEND,
                )
                if has_slag:
                    layout_dy["yaxis2"] = dict(
                        title="Retained slag (kg)",
                        overlaying="y",
                        side="right",
                        showgrid=False,
                        range=[0, _positive_axis_top([burn_df["adaptiveRetainedSlagMassKg"]], floor=0.2)],
                        tickfont=dict(color="#94A3B8"),
                    )
                apply_dark_plotly_theme(fig_dy, **layout_dy)
                st_plotly_chart(fig_dy, width="stretch", config={"displaylogo": False}, alt="Pogo, TVC Gimbal & Retained Slag")
                summary_rows = [
                    {"Coupled Channel": "Peak throat erosion rate", "Peak Value": f"{_col_stat('throatErosionRate', 'max', 0.0) * 1000.0:.4f} mm/s"},
                    {"Coupled Channel": "Peak TVC trim drag", "Peak Value": f"{_col_stat('adaptiveTrimDragN', 'max', 0.0):.2f} N"},
                    {"Coupled Channel": "Max swirl roll rate", "Peak Value": f"{peak_roll_rpm:.2f} rpm"},
                    {"Coupled Channel": "Peak internal radiation flux", "Peak Value": f"{_col_stat('adaptiveInternalRadiationFluxKWm2', 'max', 0.0):.1f} kW/m2"},
                ]
                if search_q:
                    summary_rows = filter_rows_by_query(summary_rows, search_q)
                st_dataframe(pd.DataFrame(summary_rows or [], columns=["Coupled Channel", "Peak Value"]), hide_index=True, width="stretch", alt="Coupled Dynamics Summary")
            else:
                st.info("Flight-load channels populate on RocketPy baseline runs.")
