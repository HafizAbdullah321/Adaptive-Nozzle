"""Shared navigation metadata, Plotly Midnight Navy styling helpers, and timeline utilities."""
from __future__ import annotations

import inspect
from typing import Any, Dict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

_DF_SUPPORTS_ALT = "alt" in inspect.signature(st.dataframe).parameters
_PLOTLY_SUPPORTS_ALT = "alt" in inspect.signature(st.plotly_chart).parameters


def st_dataframe(data: Any, **kwargs: Any) -> Any:
    """Render st.dataframe forwarding alt= cleanly only on Streamlit versions that support it."""
    if not _DF_SUPPORTS_ALT:
        kwargs.pop("alt", None)
    return st.dataframe(data, **kwargs)


def st_plotly_chart(fig: Any, **kwargs: Any) -> Any:
    """Render st.plotly_chart forwarding alt= cleanly only on Streamlit versions that support it."""
    if not _PLOTLY_SUPPORTS_ALT:
        kwargs.pop("alt", None)
    return st.plotly_chart(fig, **kwargs)

NAV_ITEMS = [
    ("Overview", ":material/dashboard:", "nav_overview", "overview"),
    ("3D CAD & Blueprint", ":material/view_in_ar:", "nav_cad", "cad"),
    ("Trajectory & Pe/Pa", ":material/trending_up:", "nav_traj", "traj"),
    ("Aeroelastic & Thermal", ":material/shield:", "nav_margins", "margins"),
    ("Motor & Systems", ":material/compare:", "nav_systems", "systems"),
    ("Trade Sweep & Sizing", ":material/tune:", "nav_sweep", "sweep"),
    ("BOM & Rigor", ":material/inventory_2:", "nav_bom", "bom"),
    ("Fault & Drivetrain", ":material/engineering:", "nav_fault", "fault"),
    ("Envelope & UQ", ":material/public:", "nav_env", "env"),
    ("V&V & Health", ":material/verified:", "nav_vv", "vv"),
]
NAV_SLUG_TO_ID = {slug: nav_id for nav_id, _, _, slug in NAV_ITEMS}
NAV_ID_TO_SLUG = {nav_id: slug for nav_id, _, _, slug in NAV_ITEMS}


def apply_dark_plotly_theme(fig: go.Figure, **layout_overrides: Any) -> go.Figure:
    """Apply consistent Midnight Navy SaaS chart surface and non-overlapping axes."""
    base = dict(
        paper_bgcolor="#141C2B",
        plot_bgcolor="#0F172A",
        font=dict(color="#CBD5E1", family="Inter, sans-serif", size=12),
        legend=dict(font=dict(color="#CBD5E1", size=11), bgcolor="rgba(0,0,0,0)"),
    )
    base.update(layout_overrides)
    fig.update_layout(**base)
    fig.update_xaxes(
        automargin=True,
        gridcolor="#1E293B",
        zerolinecolor="#334155",
        linecolor="#222F46",
        tickfont=dict(color="#94A3B8"),
    )
    fig.update_yaxes(
        automargin=True,
        gridcolor="#1E293B",
        zerolinecolor="#334155",
        linecolor="#222F46",
        tickfont=dict(color="#94A3B8"),
    )
    return fig


def add_region_bands(fig: go.Figure, region_data: dict | None, t_end: float) -> None:
    """Shade Region 1 (Active Expansion) and Region 2 (ARmax Saturated) with non-overlapping pills."""
    if not region_data or t_end <= 0.0:
        return
    ever_sat = bool(region_data.get("ever_saturated", False))
    t_star = region_data.get("transition_time_s")
    if ever_sat and t_star is not None and 0.0 < float(t_star) < t_end:
        t_split = float(t_star)
        fig.add_vrect(
            x0=0.0,
            x1=t_split,
            fillcolor="rgba(37, 99, 235, 0.08)",
            layer="below",
            line_width=0,
            annotation_text="R1: Active",
            annotation_position="top left",
            annotation_font=dict(color="#93C5FD", size=10),
            annotation_bgcolor="rgba(11, 17, 30, 0.82)",
            annotation_borderpad=3,
        )
        fig.add_vrect(
            x0=t_split,
            x1=t_end,
            fillcolor="rgba(16, 185, 129, 0.07)",
            layer="below",
            line_width=0,
            annotation_text="R2: ARmax Sat.",
            annotation_position="top right",
            annotation_font=dict(color="#6EE7B7", size=10),
            annotation_bgcolor="rgba(11, 17, 30, 0.82)",
            annotation_borderpad=3,
        )
        fig.add_vline(
            x=t_split,
            line_width=1.8,
            line_dash="dot",
            line_color="#F59E0B",
        )


def milestone_times(burn_df: pd.DataFrame) -> Dict[str, float]:
    """Compute representative burn timeline scrub bookmarks (stowed, transonic, ARmax entry, burnout)."""
    if burn_df is None or burn_df.empty or "time" not in burn_df or "adaptiveAreaRatio" not in burn_df:
        return {
            "Stowed launch (0 s)": 0.0,
            "Transonic ramp": 14.5,
            "ARmax entry": 20.5,
            "End of burn (ARmax)": 47.39,
        }
    t_arr = burn_df["time"].to_numpy(dtype=float)
    ar_arr = burn_df["adaptiveAreaRatio"].to_numpy(dtype=float)
    t_end = float(t_arr[-1]) if len(t_arr) else 47.39
    idx_entry = int(np.argmax(ar_arr >= 0.985 * float(np.max(ar_arr)))) if len(ar_arr) else len(t_arr) - 1
    t_entry = float(t_arr[idx_entry]) if len(t_arr) else 20.5
    t_trans = min(max(t_entry * 0.72, 10.0), t_end)
    return {
        "Stowed launch (0 s)": 0.0,
        "Transonic ramp": round(t_trans, 2),
        "ARmax entry": round(t_entry, 2),
        "End of burn (ARmax)": round(t_end, 2),
    }


def filter_rows_by_query(rows: list[dict], query: str, columns: tuple[str, ...] | None = None) -> list[dict]:
    """Filter tabular dict rows case-insensitively across selected keys when global search is set."""
    q = str(query or "").strip().lower()
    if not q or not rows:
        return rows
    out = []
    for row in rows:
        keys = columns if columns is not None else tuple(row.keys())
        haystack = " ".join(str(row.get(k, "")) for k in keys).lower()
        if q in haystack:
            out.append(row)
    return out
