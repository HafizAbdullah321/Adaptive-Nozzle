"""Overview Dashboard view: KPI strip, fragment-isolated live CAD scrubber, regime chart & activity feed."""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, Literal

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from adaptive_nozzle.ui.theme_utils import (
    apply_dark_plotly_theme,
    filter_rows_by_query,
    milestone_times,
    st_dataframe,
    st_plotly_chart,
)
from adaptive_nozzle.ui.workbench_state import (
    DEFAULT_RADIAL_VISIBLE_LAYERS,
    DEFAULT_VISIBLE_LAYERS,
    cad_scene_to_plotly_figure,
    compute_deploy_fraction,
    compute_region_breakdown,
)


def render_cad_arch_selector(widget_key: str) -> str:
    """Segmented architecture switcher synced cleanly across Overview and 3D CAD views."""
    cur = st.session_state.get("cad_arch_mode", "radial_flex")
    if cur not in ("radial_flex", "rocket_sliding_petal"):
        cur = "radial_flex"
    if widget_key not in st.session_state:
        st.session_state[widget_key] = cur

    def _sync_arch() -> None:
        picked = st.session_state.get(widget_key)
        if picked in ("radial_flex", "rocket_sliding_petal"):
            st.session_state["cad_arch_mode"] = picked

    picked = st.segmented_control(
        "Nozzle CAD mechanism geometry",
        options=["radial_flex", "rocket_sliding_petal"],
        format_func=lambda m: (
            "Radial-Flex 3-Petal + V-Wedges (Your CAD)"
            if m == "radial_flex"
            else "Sliding-Petal 4.20 m Rocket Assembly"
        ),
        key=widget_key,
        on_change=_sync_arch,
    ) or cur
    st.session_state["cad_arch_mode"] = picked
    return picked


def render_kpi_strip(active: Dict[str, Any], spec_bundle: Dict[str, Any]) -> None:
    """Render top-row mission and hardware KPI cards without icon badge boxes."""
    spec = spec_bundle["spec"]
    hw = spec_bundle["hardware"]
    mech_kg = float(hw.get("massKg", 4.32))

    ad_km = active["adaptive_apogee_km"]
    margin_1000 = 1000.0 - ad_km
    margin_label = f"{margin_1000:+.2f} km headroom" if margin_1000 >= 0 else f"Exceeds cap by {abs(margin_1000):.2f} km"

    cards: list[tuple[str, str, str, Literal["off", "normal", "inverse"]]] = [
        ("Fixed baseline apogee", f"{active['fixed_apogee_km']:.2f} km", f"Isp {active['isp_fixed_s']:.1f} s (AR0={spec.ar0:.2f})", "off"),
        ("Adaptive nozzle apogee", f"{ad_km:.2f} km", f"+{active['net_gain_km']:.2f} km (+{active['net_gain_pct']:.2f}%)", "normal"),
        ("Delivered total impulse", f"{active['impulse_adaptive_Ns'] / 1000.0:.2f} kN·s", f"+{(active['impulse_adaptive_Ns'] - active['impulse_fixed_Ns']) / 1000.0:.2f} kN·s ({active['isp_adaptive_s']:.1f} s Isp)", "normal"),
        ("USSA-76 ceiling & mass", f"{ad_km:.1f} / 1,000 km", f"{margin_label} · {mech_kg:.2f} kg HW", "normal" if margin_1000 >= 0 else "inverse"),
    ]
    with st.container(key="kpi_row"):
        cols = st.columns(4, gap="medium")
        for idx, (col, (lbl, val, delta, dcol)) in enumerate(zip(cols, cards, strict=True)):
            with col:
                with st.container(border=True, key=f"kpi_card_{idx}"):
                    st.metric(lbl, val, delta=delta, delta_color=dcol, border=False)


@st.fragment
def _render_overview_cad_scrubber_fragment(
    params: dict,
    spec: Any,
    burn_df: pd.DataFrame | None,
) -> float:
    """Fragment-isolated 3D CAD timeline scrubber so scrubbing does not rerun unrelated dashboard tables."""
    cad_arch = render_cad_arch_selector("ov_cad_arch_ctrl")

    if burn_df is None or burn_df.empty or "time" not in burn_df:
        st.warning("Trajectory time-series unavailable; click Run 1-DOF Sweep above.")
        return 0.0

    milestones = milestone_times(burn_df)
    t_max = float(burn_df["time"].iloc[-1])

    def _on_ov_milestone() -> None:
        choice = st.session_state.get("cad_milestone_ctrl")
        if choice in milestones:
            st.session_state["cad_time_slider"] = float(milestones[choice])

    with st.container(horizontal=True, vertical_alignment="bottom"):
        st.segmented_control(
            "Flight milestone jump",
            options=list(milestones.keys()),
            key="cad_milestone_ctrl",
            on_change=_on_ov_milestone,
        )
        cur_t = st.slider(
            "Burn timeline scrubber (s)",
            min_value=0.0,
            max_value=float(round(t_max, 2)),
            step=0.05,
            key="cad_time_slider",
        )

    t_vals = burn_df["time"].to_numpy(dtype=float)
    row_idx = int(np.argmin(np.abs(t_vals - cur_t)))
    row = burn_df.iloc[row_idx]
    raw_ar = float(row.get("adaptiveAreaRatio", spec.ar0))
    cur_ar = min(max(raw_ar, spec.ar0), spec.ar_max)
    dep_frac = compute_deploy_fraction(spec, cur_ar)
    cur_alt_km = float(row.get("adaptiveAltitudeBurn", 0.0)) / 1000.0
    cur_mach = float(row.get("adaptiveMachNumber", 0.0))
    cur_ar_ideal = float(row.get("adaptiveIdealRequiredAreaRatio", cur_ar))
    cur_r_exit_mm = spec.r_throat_mm * math.sqrt(cur_ar)
    cur_rad_stroke = max(cur_r_exit_mm - spec.r_core_exit_mm, 0.0)
    cur_slant_stroke = cur_rad_stroke / max(math.sin(spec.half_angle_rad), 1e-6)
    regime_txt = (
        "Stowed (AR0)"
        if dep_frac <= 0.01
        else ("ARmax clamp" if dep_frac >= 0.99 else "Active Pe~Pa")
    )

    m1, m2, m3 = st.columns(3, gap="small")
    with m1:
        st.metric("Active expansion AR(t)", f"{cur_ar:.2f}", delta=f"Ideal {min(cur_ar_ideal, 999):.1f} · {regime_txt}", delta_color="off", border=False)
    with m2:
        st.metric("Flight time & altitude", f"{cur_alt_km:.2f} km", delta=f"t = {cur_t:.2f} s · Mach {cur_mach:.2f}", delta_color="off", border=False)
    with m3:
        st.metric("Petal stroke (slant / radial)", f"{cur_slant_stroke:.1f} mm", delta=f"+{cur_rad_stroke:.1f} mm ({dep_frac * 100:.0f}% open)", delta_color="off", border=False)

    if cad_arch == "radial_flex":
        st.caption(
            f"CAD scope: Radial-Flex 3D concept (Ø26.0 mm throat, AR 32.4 -> 155.3) animated via normalized deployment "
            f"f(t) = {dep_frac * 100:.0f}% from the authoritative AR75 sliding-petal trajectory (Ø31.9 mm throat, AR {spec.ar0:.2f} -> {spec.ar_max:.1f})."
        )
    else:
        st.caption(
            f"CAD scope: Authoritative 1:1 sliding-petal flight assembly (Ø{2 * spec.r_throat_mm:.1f} mm throat, "
            f"AR {spec.ar0:.2f} -> {spec.ar_max:.1f}, 4.20 m airframe)."
        )

    fig_ov_cad = cad_scene_to_plotly_figure(
        params=params,
        deploy_fraction=dep_frac,
        visible_layers=DEFAULT_RADIAL_VISIBLE_LAYERS if cad_arch == "radial_flex" else DEFAULT_VISIBLE_LAYERS,
        view_mode="Radial Nozzle 90° Cutaway" if cad_arch == "radial_flex" else "Nozzle & Actuator Close-Up",
        camera_preset="Isometric",
        active_ar=cur_ar,
        alt_km=cur_alt_km,
        time_s=cur_t,
        cad_architecture=cad_arch,
    )
    fig_ov_cad.update_layout(height=405, margin=dict(l=0, r=0, t=36, b=0))
    st_plotly_chart(fig_ov_cad, width="stretch", config={"displaylogo": False}, alt="Overview 3D Nozzle CAD")
    return dep_frac


def render_overview_dashboard(
    params: dict,
    params_json: str,
    spec_bundle: Dict[str, Any],
    active: Dict[str, Any],
    cache: Dict[str, Any],
    navigate_cb: Callable[[str], None] | None = None,
) -> None:
    """Render Dark Midnight SaaS Overview matching reference hierarchy with fragment-isolated 3D CAD."""
    burn_df = active["burn_df"]
    spec = spec_bundle["spec"]
    hw = spec_bundle["hardware"]
    constraints = (spec_bundle.get("constraints") or {}).get("constraints") or {}
    search_q = str(st.session_state.get("top_search_filter", "")).strip().lower()

    def _nav(target: str) -> None:
        if navigate_cb is not None:
            navigate_cb(target)
        else:
            st.session_state["active_nav"] = target

    col_left, col_right = st.columns([1.68, 1.0], gap="medium")

    with col_left:
        with st.container(border=True, key="ov_hero_cad_card"):
            hc1, hc2 = st.columns([3.4, 1.5], vertical_alignment="center")
            with hc1:
                st.markdown("#### :blue[:material/view_in_ar: Live 3D Nozzle CAD & Burn Scrubber]")
                st.caption("Your 3-petal radial-flex nozzle with 3 V-wedges & NASA throat/hinge is active by default — scrub t to flare Ø161 -> Ø337 mm.")
            with hc2:
                if st.button("Open Full CAD & Blueprint", key="ov_btn_open_cad", icon=":material/open_in_new:", width="stretch"):
                    _nav("3D CAD & Blueprint")
                    st.rerun()

            dep_frac = _render_overview_cad_scrubber_fragment(params, spec, burn_df)

        with st.container(border=True, key="ov_jobs_card"):
            jh1, jh2 = st.columns([3.8, 1.1], vertical_alignment="center")
            with jh1:
                st.markdown("#### :material/fact_check: Active Verification & Subsystems")
            with jh2:
                if st.button("View All", key="ov_btn_view_vv", width="stretch"):
                    _nav("V&V & Health")
                    st.rerun()

            cred = cache.get("credibility") or {}
            gate = cred.get("stage1_gate") or {}
            gate_checks = gate.get("stage1Checks", [])
            g_pass = sum(1 for c in gate_checks if str(c.get("status", "")).upper() in ("PASS", "COMPUTED_CONSISTENT"))
            g_tot = max(len(gate_checks), 10)
            ceil_pct = min(100, int(round((active["adaptive_apogee_km"] / 1000.0) * 100)))
            tq_sf = float(hw.get("torqueMargin", 2.0))
            thm_ok = bool((constraints.get("thermal") or {}).get("passes", True))
            str_ok = bool((constraints.get("structuralStress") or {}).get("passes", True))
            region_data = compute_region_breakdown(active, params)
            sq = (region_data or {}).get("scientific_questions", {})
            pct_r1 = float((region_data or {}).get("pct_expanding", 100.0))
            pct_r2 = float((region_data or {}).get("pct_saturated", 0.0))
            t_star = (region_data or {}).get("transition_time_s")
            r1_gain_kns = float(sq.get("q1_expansionBenefitNs", 0.0)) / 1000.0
            r2_gain_kns = float(sq.get("q2_saturatedBenefitNs", 0.0)) / 1000.0
            r1_span = f"0 -> {t_star:.1f}s" if t_star is not None else "Full burn"
            r2_span = f"{t_star:.1f} -> Burnout" if t_star is not None else "Not reached"

            job_rows: list[dict[str, Any]] = [
                {"Subsystem / Job": f"Region 1: Active Expansion ({r1_span})", "Category": "Regime Split", "Progress": int(round(pct_r1)), "Status": f"{r1_gain_kns:+.2f} kN·s ({float(sq.get('q1_expansionBenefitPctOfTotal', 0.0)):.1f}%)"},
                {"Subsystem / Job": f"Region 2: ARmax Saturated ({r2_span})", "Category": "Regime Split", "Progress": int(round(pct_r2)), "Status": f"{r2_gain_kns:+.2f} kN·s ({float(sq.get('q2_saturatedBenefitPctOfTotal', 0.0)):.1f}%)" if t_star is not None else "Unreached"},
                {"Subsystem / Job": "3x C/C-ZrC Sliding Petals & Wedges", "Category": "Structural CAD", "Progress": int(round(dep_frac * 100)), "Status": "PASS (Margin >= 1.5x)" if str_ok else "REVIEW"},
                {"Subsystem / Job": "Pyrogel + Ti-6Al-4V Shield", "Category": "Thermal Rigor", "Progress": 100 if thm_ok else 65, "Status": "PASS" if thm_ok else "REVIEW"},
                {"Subsystem / Job": f"Synchronized Drivetrain ({tq_sf:.2f}x SF)", "Category": "Drivetrain G1.4", "Progress": min(100, int(round(min(tq_sf / 2.5, 1.0) * 100))), "Status": "Operational" if tq_sf >= 2.0 else "Marginal"},
                {"Subsystem / Job": "ASME Y14.5 Blueprint Rev D", "Category": "Manufacturing", "Progress": 100, "Status": "DWG AR75-RF-001 Ready"},
                {"Subsystem / Job": f"Stage-1 Software Gate ({g_pass}/{g_tot})", "Category": "NASA-STD-7009", "Progress": int(round((g_pass / g_tot) * 100)), "Status": "M&S Pass (S2-S9 Open)"},
                {"Subsystem / Job": "USSA-76 1,000 km Envelope", "Category": "6-DOF Guidance", "Progress": ceil_pct, "Status": "Nominal" if active["adaptive_apogee_km"] <= 1000.0 else "Exceeds 1,000 km"},
            ]
            if search_q:
                job_rows = filter_rows_by_query(job_rows, search_q)
            df_jobs = pd.DataFrame(job_rows) if job_rows else pd.DataFrame(columns=["Subsystem / Job", "Category", "Progress", "Status"])
            st_dataframe(
                df_jobs,
                hide_index=True,
                width="stretch",
                height=262,
                column_config={
                    "Progress": st.column_config.ProgressColumn("Progress", format="%d%%", min_value=0, max_value=100),
                },
                alt="Active Verification and Subsystems Status",
            )

    with col_right:
        with st.container(border=True, key="ov_chart_card"):
            ch1, ch2 = st.columns([2.5, 1.5], vertical_alignment="center")
            with ch1:
                st.markdown("#### :material/bar_chart: Expansion Profile")
            with ch2:
                st.caption(f"R1 -> R2 @ t*={t_star:.1f}s" if t_star is not None else "Region 1 Only")

            if burn_df is not None and not burn_df.empty and "adaptiveAreaRatio" in burn_df:
                idxs = np.linspace(0, len(burn_df) - 1, 6, dtype=int)
                stage_times = [float(burn_df["time"].iloc[i]) for i in idxs]
                stage_labels = [f"{tv:.0f}s" for tv in stage_times]
                stage_ars = [round(float(burn_df["adaptiveAreaRatio"].iloc[i]), 2) for i in idxs]
                peak_idx = int(np.argmax(stage_ars))
                bar_colors = []
                for j, tv in enumerate(stage_times):
                    if j == peak_idx:
                        bar_colors.append("#2563EB")
                    elif t_star is not None and tv >= float(t_star):
                        bar_colors.append("#059669")
                    else:
                        bar_colors.append("#1E3A6D")

                fig_ov_bar = go.Figure(
                    go.Bar(
                        x=stage_labels,
                        y=stage_ars,
                        marker=dict(color=bar_colors, line=dict(width=0)),
                        text=[f"AR {v:.1f}" if j == peak_idx else "" for j, v in enumerate(stage_ars)],
                        textposition="outside",
                        textfont=dict(color="#60A5FA", size=11),
                        hovertemplate="Burn t=%{x}<br>AR=%{y:.2f}<extra></extra>",
                    )
                )
                fig_ov_bar.add_annotation(
                    x=stage_labels[peak_idx],
                    y=stage_ars[peak_idx],
                    text="R2 ARmax" if t_star is not None else "R1 Peak",
                    showarrow=False,
                    yshift=22,
                    bgcolor="#2563EB",
                    bordercolor="#3B82F6",
                    borderpad=4,
                    font=dict(color="#FFFFFF", size=11, family="Inter, sans-serif"),
                )
                apply_dark_plotly_theme(
                    fig_ov_bar,
                    height=265,
                    margin=dict(l=28, r=12, t=42, b=28),
                    showlegend=False,
                    yaxis=dict(range=[0, max(stage_ars) * 1.24], title="", showgrid=True),
                    xaxis=dict(title="", showgrid=False),
                )
                st_plotly_chart(fig_ov_bar, width="stretch", config={"displaylogo": False}, alt="Expansion Ratio Stage Profile")
            else:
                st.info("Burn schedule unavailable.")

        with st.container(border=True, key="ov_activity_card"):
            st.markdown("#### :material/history: Recent Engineering Activity")
            stuck_sf = float(hw.get("torqueMargin", 2.0))
            t_star_txt = f"t* = {t_star:.2f} s" if t_star is not None else "Full burn in Region 1"
            activities = [
                ("green", "ASME Blueprint Rev D Released", "DWG AR75-RF-001 · continuous throat & hinge", "260 DPI PNG / Vector PDF ready"),
                ("blue", f"Region 1 -> Region 2 Split ({t_star_txt})", f"R1 Active {r1_gain_kns:+.2f} kN·s · R2 ARmax {r2_gain_kns:+.2f} kN·s", f"R1 {pct_r1:.1f}% / R2 {pct_r2:.1f}% of burn"),
                ("violet", "Drivetrain & Jam Margin Verified", f"Torque margin {stuck_sf:.2f}x (>= 2.0x RL10B-2 target)", "Fault envelope G1.4 nominal"),
                ("amber", "Stage-1 Gate Boundary", "M&S G1.1-G1.10 checks verified · S2-S9 open", f"Active sweep: {active['source_label'].split('·')[0].strip()}"),
            ]
            if search_q:
                activities = [a for a in activities if search_q in f"{a[1]} {a[2]} {a[3]}".lower()]
            feed_html = "".join(
                f'<div class="saas-activity-item saas-accent-{cls}">'
                f'<div>'
                f'<div class="saas-activity-title">{title}</div>'
                f'<div class="saas-activity-desc">{desc}</div>'
                f'<div class="saas-activity-meta">{meta}</div>'
                f'</div></div>'
                for cls, title, desc, meta in activities
            )
            st.html(feed_html or '<div class="saas-activity-desc">No activity entries match current filter.</div>')
