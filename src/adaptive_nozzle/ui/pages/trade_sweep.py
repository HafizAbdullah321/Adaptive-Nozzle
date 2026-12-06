"""Trade Sweep & Mission Altitude Sizing Calculator view (fragment-isolated controls)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from adaptive_nozzle.ui.theme_utils import (
    apply_dark_plotly_theme,
    filter_rows_by_query,
    st_dataframe,
    st_plotly_chart,
)
from adaptive_nozzle.ui.workbench_state import compute_mission_sizing_point, run_bounded_parametric_sweep


@st.fragment
def _render_sizing_calculator_fragment(params_json: str) -> None:
    alt_km = float(st.slider("Target sizing altitude h_design (km)", min_value=5.0, max_value=110.0, value=75.0, step=1.0, key="slider_dp_alt_km"))
    dp_res = compute_mission_sizing_point(params_json, alt_km)
    dp = dp_res["design_point"]
    mach = dp_res["ideal_mach"]
    req = dp_res["required_ar"]
    feas = dp_res["feasibility"]

    with st.container(horizontal=True, key="kpi_sweep_row"):
        st.metric("Ambient Pa(h)", f"{dp['designAmbientPressurePa']:.2f} Pa", delta=f"USSA-76 @ {alt_km:.0f} km", delta_color="off", border=True, height="stretch")
        st.metric("Ideal exit Mach", f"M {mach['idealExitMach']:.2f}", delta=f"gamma = {mach['gammaUsedForMachSolve']:.3f}", delta_color="off", border=True, height="stretch")
        st.metric("Unclamped AR_req", f"{req['requiredAreaRatio']:.1f}", delta=f"D_exit = {feas['requiredExitDiameterM'] * 1000:.1f} mm", delta_color="off", border=True, height="stretch")
        st.metric("Envelope verdict", feas["classification"], delta=f"Phys max {feas['physicalARmax']:.1f}", delta_color="off", border=True, height="stretch")

    st.caption(
        f"Pc_design = {dp['designChamberPressurePa'] / 1e5:.2f} bar · "
        f"Configured ARmax = {feas['configuredARmax']:.1f} · "
        f"Max airframe nozzle OD (0.95 D) = {feas['maxPhysicalExitDiameterM'] * 1000:.1f} mm."
    )
    st.info(feas["explanation"], icon=":material/info:")


@st.fragment
def _render_parametric_sweep_fragment(params_json: str) -> None:
    ar_opts = [35.0, 45.0, 55.0, 65.0, 75.0, 85.0, 95.0]
    tau_opts = [5.0, 20.0, 60.0]
    sel_ar = st.multiselect("ARmax candidates", options=ar_opts, default=[45.0, 55.0, 75.0, 85.0])
    sel_tau = st.multiselect("Actuator latency tau (ms)", options=tau_opts, default=[5.0, 20.0])

    if st.button("Run parametric trade sweep", key="btn_run_sweep", icon=":material/play_arrow:", width="stretch"):
        if sel_ar and sel_tau and len(sel_ar) * len(sel_tau) <= 16:
            with st.spinner("Running 1-DOF Picard grid sweep..."):
                st.session_state["sweep_result"] = (
                    params_json,
                    run_bounded_parametric_sweep(params_json, tuple(sorted(sel_ar)), tuple(sorted(sel_tau))),
                )
        else:
            st.warning("Select between 1 and 16 grid combinations.")

    search_q = str(st.session_state.get("top_search_filter", "")).strip().lower()
    stored = st.session_state.get("sweep_result")
    if stored and stored[0] == params_json:
        sw = stored[1]
        df_sw = pd.DataFrame(sw["rows"])
        ok_df = df_sw[df_sw["status"] == "ok"]
        if not ok_df.empty:
            fig_sw = px.line(
                ok_df,
                x="ARmax",
                y="gain_pct",
                color=ok_df["tau_ms"].astype(str) + " ms",
                markers=True,
                hover_data=["adaptive_km", "hw_limited_pct", "ideal_ar_max"],
                labels={"gain_pct": "Net Apogee Gain (%)", "ARmax": "Configured ARmax", "color": "Actuator tau"},
            )
            apply_dark_plotly_theme(fig_sw, height=280, margin=dict(l=40, r=15, t=20, b=35))
            st_plotly_chart(fig_sw, width="stretch", config={"displaylogo": False}, alt="Parametric Trade Sweep ARmax vs tau")
        best = sw.get("best")
        best_txt = f"Best valid point: ARmax={best['ARmax']:.1f}, tau={best['tau']*1000:.0f} ms -> +{best['gainPct']:.2f}%" if best else "No valid point"
        st.caption(
            f"{best_txt} · Valid {sw['n_valid']}, Geometry-infeasible {sw['n_infeasible']} "
            f"(phys ARmax = {sw['physical_armax']:.1f}) · Reproducible = {sw['reproducible']} · {sw['elapsed_s']:.2f} s"
        )
        disp_rows = df_sw[["ARmax", "tau_ms", "status", "gain_pct", "adaptive_km", "hw_limited_pct", "ideal_ar_max"]].to_dict("records")
        if search_q:
            disp_rows = filter_rows_by_query(disp_rows, search_q)
        st_dataframe(pd.DataFrame(disp_rows), hide_index=True, height=230, alt="Parametric Trade Sweep Table")
    else:
        st.caption("Click 'Run parametric trade sweep' to execute coupled 1-DOF Picard trajectories over your chosen ARmax x tau matrix.")


def render_trade_sweep_tab(params: dict, params_json: str) -> None:
    """Render interactive mission altitude calculator and bounded 1-DOF trade sweep."""
    _ = params
    c_dp, c_sw = st.columns([1.0, 1.35], gap="medium")
    with c_dp:
        with st.container(border=True, key="card_sweep_dp"):
            st.markdown("#### :green[:material/explore: Mission altitude design-point calculator]")
            _render_sizing_calculator_fragment(params_json)

    with c_sw:
        with st.container(border=True, key="card_sweep_grid"):
            st.markdown("#### :blue[:material/grid_view: Multi-point 1-DOF Picard design sweep (ARmax x tau)]")
            _render_parametric_sweep_fragment(params_json)
