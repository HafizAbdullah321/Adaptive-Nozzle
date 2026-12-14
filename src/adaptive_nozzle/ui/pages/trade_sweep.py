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
from adaptive_nozzle.ui.workbench_state import (
    compute_mission_sizing_point,
    get_cached_ml_surrogate,
    predict_ml_surrogate_point,
    run_bounded_parametric_sweep,
    verify_surrogate_point_exact,
)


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


def _render_ml_surrogate_fragment(params: dict) -> None:
    loaded = get_cached_ml_surrogate()
    if loaded is None:
        st.info(
            "Pre-trained 1-DOF conformal surrogate bundle not found yet. "
            "Run `python -c \"from adaptive_nozzle.ml import load_or_train_surrogate; load_or_train_surrogate()\"` "
            "or click below to generate the LHS dataset and calibrate the surrogate.",
            icon=":material/info:",
        )
        if st.button("Build & calibrate ML surrogate dataset (64 LHS 1-DOF runs)", key="btn_build_ml_surrogate", width="stretch"):
            from adaptive_nozzle.ml import load_or_train_surrogate

            with st.spinner("Sampling 1-DOF LHS trajectories, training DeepMLP/RandomForest/Ridge & calibrating 90% conformal bands..."):
                load_or_train_surrogate(n_samples=64)
            st.rerun()
        return

    report = loaded["report"]
    best_model = str(report["best_model"])
    model_names = [str(r["model"]) for r in report["model_comparison"] if str(r["model"]) != "NaiveMean"]
    model_opts = [f"Best CV ({best_model})"] + model_names

    st.caption(
        "Read-only exploration layer trained strictly on converged 1-DOF Picard runs. "
        "Does not alter authoritative 6-DOF/GCI/UQ results, hardware gates, or physics solvers."
    )

    p_at = min(max(float(round(float(params.get("At", 8.0e-4)) * 1e4, 2)), 5.5), 13.5)
    p_ar0 = min(max(float(round(float(params.get("AR0", 15.13)), 2)), 9.0), 22.0)
    p_armax = min(max(float(round(float(params.get("ARmax", 75.0)), 1)), 24.0), 105.0)
    raw_bal = params.get("payloadBallastKg")
    if raw_bal is None:
        raw_bal = max(float(params.get("dryMass", 60.0)) - 60.0, 0.0)
    p_bal = min(max(float(round(float(raw_bal), 2)), 0.0), 3.0)
    p_tau = min(max(float(round(float(params.get("tau", 0.005)) * 1000.0, 1)), 2.0), 100.0)

    def _sync_ml_inputs_from_sidebar() -> None:
        st.session_state["ml_at_cm2"] = p_at
        st.session_state["ml_ar0"] = p_ar0
        st.session_state["ml_armax"] = p_armax
        st.session_state["ml_ballast"] = p_bal
        st.session_state["ml_tau_ms"] = p_tau

    st.session_state.setdefault("ml_at_cm2", p_at)
    st.session_state.setdefault("ml_ar0", p_ar0)
    st.session_state.setdefault("ml_armax", p_armax)
    st.session_state.setdefault("ml_ballast", p_bal)
    st.session_state.setdefault("ml_tau_ms", p_tau)

    c_top1, c_top2 = st.columns([2.2, 1.0])
    with c_top1:
        sel_model_label = st.selectbox(
            "Surrogate model architecture",
            options=model_opts,
            index=0,
            key="ml_model_choice",
        ) or model_opts[0]
    with c_top2:
        st.write("")
        st.button(
            "Sync inputs from sidebar",
            key="btn_ml_sync_sidebar",
            icon=":material/sync:",
            width="stretch",
            on_click=_sync_ml_inputs_from_sidebar,
        )

    c_s1, c_s2, c_s3, c_s4, c_s5 = st.columns(5)
    with c_s1:
        s_at = float(st.slider("Throat At (cm2)", min_value=5.5, max_value=13.5, step=0.1, key="ml_at_cm2"))
    with c_s2:
        s_ar0 = float(st.slider("Core AR0", min_value=9.0, max_value=22.0, step=0.2, key="ml_ar0"))
    with c_s3:
        s_armax = float(st.slider("Adaptive ARmax", min_value=24.0, max_value=105.0, step=0.5, key="ml_armax"))
    with c_s4:
        s_bal = float(st.slider("Ballast (+kg)", min_value=0.0, max_value=3.0, step=0.1, key="ml_ballast"))
    with c_s5:
        s_tau = float(st.slider("Servo tau (ms)", min_value=2.0, max_value=100.0, step=1.0, key="ml_tau_ms"))

    chosen_model = None if sel_model_label.startswith("Best CV") else sel_model_label
    pred = predict_ml_surrogate_point(s_at, s_ar0, s_armax, s_bal, s_tau, model_name=chosen_model)
    if pred is None:
        return

    with st.container(horizontal=True, key="kpi_ml_surrogate_row"):
        st.metric("Pred. Fixed Apogee", f"{pred['fixed_apogee_km']:.2f} km", delta=f"{pred['model_used']}", delta_color="off", border=True, height="stretch")
        st.metric(
            "Pred. Adaptive Apogee",
            f"{pred['adaptive_apogee_km']:.2f} km",
            delta=f"90% CI [{pred['adaptive_lo_km']:.1f}, {pred['adaptive_hi_km']:.1f}] km",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Pred. Net Gain",
            f"{pred['gain_pct']:+.2f}%",
            delta=f"90% CI [{pred['gain_lo_pct']:+.2f}%, {pred['gain_hi_pct']:+.2f}%]",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "OOD Guard / Latency",
            f"{pred['ood_status']} ({pred['ood_symbol']})",
            delta=f"{pred['inference_ms']:.2f} ms · ARmax cap {pred['phys_armax']:.1f}",
            delta_color="off",
            border=True,
            height="stretch",
        )

    if pred["ood_status"] == "COVERED":
        st.success(pred["ood_message"])
    else:
        st.warning(pred["ood_message"], icon=":material/warning:")

    c_ver1, c_ver2 = st.columns([1.2, 2.0])
    with c_ver1:
        if st.button("Verify exact 1-DOF physics at this point", key="btn_ml_verify_physics", icon=":material/verified:", width="stretch"):
            with st.spinner("Running exact 1-DOF Picard solver to cross-check surrogate..."):
                exact = verify_surrogate_point_exact(s_at, s_ar0, s_armax, s_bal, s_tau)
                st.session_state["ml_last_exact_verify"] = {
                    "point": (s_at, s_ar0, s_armax, s_bal, s_tau),
                    "pred": pred,
                    "exact": exact,
                }
    with c_ver2:
        ex_rec = st.session_state.get("ml_last_exact_verify")
        if ex_rec and ex_rec.get("point") == (s_at, s_ar0, s_armax, s_bal, s_tau):
            ex = ex_rec["exact"]
            pr = ex_rec["pred"]
            err_km = pr["adaptive_apogee_km"] - ex["adaptive_apogee_km"]
            err_gain = pr["gain_pct"] - ex["gain_pct"]
            in_ci = pr["gain_lo_pct"] <= ex["gain_pct"] <= pr["gain_hi_pct"]
            st.info(
                f"Exact 1-DOF: Fixed `{ex['fixed_apogee_km']:.2f} km`, Adaptive `{ex['adaptive_apogee_km']:.2f} km`, "
                f"Gain `{ex['gain_pct']:+.2f}%` ({ex['elapsed_s']:.2f} s) · "
                f"Residual error: `{err_km:+.2f} km` / `{err_gain:+.2f} pp` · "
                f"Inside 90% conformal CI: `{'YES' if in_ci else 'NO'}`",
                icon=":material/check_circle:",
            )

    with st.expander("Surrogate model comparison, split-conformal calibration & slice errors", expanded=False):
        ds = report["dataset_summary"]
        conf = report["conformal_calibration"]
        st.caption(
            f"Dataset: {ds['n_total']} converged 1-DOF LHS samples "
            f"(Train {ds['n_train']} / Cal {ds['n_cal']} / Unseen Test {ds['n_test']}) · "
            f"Split-Conformal 90% half-width: gain ±{conf['q90_gain_pct']:.3f} pp, "
            f"adaptive apogee ±{conf['q90_adaptive_km']:.2f} km · "
            f"Measured unseen test coverage: gain {conf['test_empirical_coverage_gain']*100:.1f}%, "
            f"apogee {conf['test_empirical_coverage_adaptive']*100:.1f}% · "
            f"Single-point p50 latency: {report['single_point_infer_ms']:.2f} ms."
        )
        comp_df = pd.DataFrame(report["model_comparison"])
        st_dataframe(comp_df, hide_index=True, height=180, alt="ML Surrogate 5-Fold CV Model Comparison")
        slice_rows = report.get("slice_errors_test", [])
        if slice_rows:
            st_dataframe(pd.DataFrame(slice_rows), hide_index=True, height=160, alt="ML Surrogate Slice Error Breakdown")


def render_trade_sweep_tab(params: dict, params_json: str) -> None:
    """Render interactive mission altitude calculator, 1-DOF trade sweep, and conformal ML explorer."""
    c_dp, c_sw = st.columns([1.0, 1.35], gap="medium")
    with c_dp:
        with st.container(border=True, key="card_sweep_dp"):
            st.markdown("#### :green[:material/explore: Mission altitude design-point calculator]")
            _render_sizing_calculator_fragment(params_json)

    with c_sw:
        with st.container(border=True, key="card_sweep_grid"):
            st.markdown("#### :blue[:material/grid_view: Multi-point 1-DOF Picard design sweep (ARmax x tau)]")
            _render_parametric_sweep_fragment(params_json)

    with st.container(border=True, key="card_ml_surrogate"):
        st.markdown("#### :violet[:material/psychology: Instant Neural & Ensemble Surrogate Explorer (Non-Authoritative)]")
        _render_ml_surrogate_fragment(params)
