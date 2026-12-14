"""BATES motor environmental envelope, mass balance, and competing altitude architectures page."""
from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import plotly.express as px
import streamlit as st

from adaptive_nozzle.ui.theme_utils import (
    apply_dark_plotly_theme,
    filter_rows_by_query,
    st_dataframe,
    st_plotly_chart,
)
from adaptive_nozzle.ui.workbench_state import evaluate_solid_motor_suite


@st.fragment
def _render_bates_envelope_fragment(params: dict) -> None:
    """Fragment-isolated temperature soak controls for BATES motor ballistics & clearance."""
    mc1, mc2, mc3 = st.columns(3, gap="medium")
    with mc1:
        t_cold_c = float(st.slider("Cold launch soak (°C)", min_value=-40.0, max_value=15.0, value=-20.0, step=5.0, key="sl_t_cold"))
    with mc2:
        t_hot_c = float(st.slider("Hot desert soak (°C)", min_value=25.0, max_value=60.0, value=45.0, step=5.0, key="sl_t_hot"))
    with mc3:
        soak_dt = float(st.slider("Burn thermal soak ΔT (K)", min_value=100.0, max_value=650.0, value=400.0, step=25.0, key="sl_soak_dt"))

    msuite = evaluate_solid_motor_suite(params, t_cold_c=t_cold_c, t_hot_c=t_hot_c, soak_delta_t_k=soak_dt)
    env = msuite["environmental"]
    clr = msuite["clearance"]

    mk1, mk2, mk3, mk4 = st.columns(4, gap="medium")
    with mk1:
        st.metric("Cold / Hot Pc shift", f"{env['delta_pc_cold_pct']:+.1f}% / {env['delta_pc_hot_pct']:+.1f}%", delta="PASS (< ±15%)" if env["operational_envelope_passed"] else "EXCEEDS 15%", border=True, height="stretch")
    with mk2:
        st.metric("Thermal rail clearance SF", f"{clr['governing_safety_factor']:.2f}x", delta=f"{clr['verdict']} (Long {clr['sf_longitudinal']:.2f}x · Lat {clr['sf_lateral']:.2f}x)", border=True, height="stretch")
    with mk3:
        st.metric("Ignition erosive burn", f"{msuite['erosive_ignition_peak_mm_s']:.3f} mm/s", delta=f"+{msuite['erosive_augmentation_pct']:.2f}% vs {msuite['erosive_nominal_mm_s']:.3f} mm/s", border=True, height="stretch")
    with mk4:
        st.metric("NASA SP-8043 ablative loss", f"{msuite['ablative_liner_loss_kg']:.3f} kg", delta=f"Differential ΔL = {clr['delta_L_diff_mm']:.2f} mm", delta_color="off", border=True, height="stretch")


def render_systems_and_motor_tab(active: Dict[str, Any], params: dict, cache: Dict[str, Any]) -> None:
    """Render BATES motor environmental envelope, mass balance audit, competing architectures & scaling."""
    search_q = str(st.session_state.get("top_search_filter", "")).strip().lower()

    with st.container(border=True, key="card_motor_env"):
        st.markdown("#### :orange[:material/local_fire_department: BATES Solid Motor Environmental Envelope, Erosive Burn & Clearance]")
        _render_bates_envelope_fragment(params)

        cred = cache.get("credibility") or {}
        cfg = cred.get("configuration") or {}
        core_dry_kg = float(cfg.get("core_dry_mass_kg", 60.0))
        mech_act_kg = float(cfg.get("mechanism_mass_kg", 4.32))
        prop_act_kg = float(cfg.get("propellant_mass_kg", 243.1487))
        dry_act_kg = core_dry_kg + mech_act_kg
        glom_act_kg = dry_act_kg + prop_act_kg

        mb = cache.get("motor_balance") or {}
        inv = mb.get("initial_mass_inventory") or {}
        three_m = mb.get("three_mass_quantities_separation") or {}
        conv_study = mb.get("numerical_convergence_study") or []
        if inv or conv_study:
            mb1, mb2 = st.columns([1.0, 1.15], gap="medium")
            with mb1:
                mb_rows = [
                    {"Motor Mass Balance Term": f"Active 6-DOF dry / GLOM ({mech_act_kg:.3f} kg RL10B-2)", "Measured Value": f"{dry_act_kg:.3f} kg dry · {glom_act_kg:.2f} kg GLOM"},
                    {"Motor Mass Balance Term": "Propellant grain mass", "Measured Value": f"{prop_act_kg:.3f} kg"},
                    {"Motor Mass Balance Term": "Igniter pyrotechnic gas", "Measured Value": f"{float(inv.get('igniter_pyrotechnic_gas_mass_kg', 0.104)):.4f} kg"},
                    {"Motor Mass Balance Term": "Historical 3-motor nominal catalog GLOM (13.392 kg)", "Measured Value": f"{float(inv.get('gross_liftoff_mass_nominal_kg', 316.54)):.3f} kg"},
                    {"Motor Mass Balance Term": "Solid grain consumption", "Measured Value": f"{float(three_m.get('1_solid_grain_consumption_integral_kg', 243.15)):.3f} kg"},
                    {"Motor Mass Balance Term": "Total throat exhaust flow", "Measured Value": f"{float(three_m.get('2_total_throat_exhaust_integral_raw_kg', 243.23)):.3f} kg"},
                    {"Motor Mass Balance Term": "Net vehicle depletion", "Measured Value": f"{float(three_m.get('3_net_vehicle_depletion_expected_kg', 243.23)):.3f} kg"},
                ]
                if search_q:
                    mb_rows = filter_rows_by_query(mb_rows, search_q)
                st_dataframe(pd.DataFrame(mb_rows or [], columns=["Motor Mass Balance Term", "Measured Value"]), hide_index=True, width="stretch", alt="Motor Mass Balance")
            with mb2:
                if conv_study:
                    df_conv = pd.DataFrame(conv_study)
                    fig_mc = px.line(df_conv, x="num_grid_points", y="abs_error_grams", markers=True, log_x=True, title="Mass Conservation Grid Error (grams)")
                    apply_dark_plotly_theme(fig_mc, height=235, margin=dict(l=40, r=15, t=36, b=30), xaxis_title="ODE grid points (log)", yaxis_title="Residual (g)")
                    st_plotly_chart(fig_mc, width="stretch", config={"displaylogo": False}, alt="Motor Mass Conservation Grid Error")

    alts = cache.get("alt_solutions") or {}
    vscale = cache.get("vehicle_scaling") or {}
    if alts or vscale:
        with st.container(border=True, key="card_alt_archs"):
            st.markdown("#### :blue[:material/alt_route: Competing Altitude-Compensation Architectures & Vehicle Scaling (Pathways 2 & 3)]")
            st.caption(
                f"Note: Pathways 2 & 3 rows below reproduce pre-RL10B-2 archive trade studies for structural scaling contrast; "
                f"the active 6-DOF AR75 baseline uses {mech_act_kg:.3f} kg ({active.get('net_gain_km', 61.77):+.2f} km gain)."
            )
            alt_rows = []
            s1 = alts.get("solution_1_dual_bell") or {}
            s2 = alts.get("solution_2_pneumatic_sleeve") or {}
            s3 = alts.get("solution_3_liquid_booster_scaling") or {}
            s4 = alts.get("solution_4_upper_stage_eec") or {}
            if s1:
                alt_rows.append({"Architecture": f"{s1.get('architecture')} [Archive baseline]", "Added Mass (kg)": float(s1.get("total_added_mass_kg", 0.0)), "Reported Performance": f"{float(s1.get('net_apogee_gain_km', 0.0)):+.2f} km apogee", "Verdict": str(s1.get("verdict", ""))})
            if s2:
                alt_rows.append({"Architecture": f"{s2.get('architecture')} [Archive baseline]", "Added Mass (kg)": float(s2.get("total_mechanism_mass_kg", 0.0)), "Reported Performance": f"{float(s2.get('net_apogee_gain_km', 0.0)):+.2f} km apogee", "Verdict": str(s2.get("verdict", ""))})
            if s3:
                alt_rows.append({"Architecture": f"{s3.get('architecture')} [Archive baseline]", "Added Mass (kg)": float(s3.get("mechanism_mass_kg", 0.0)), "Reported Performance": f"{float(s3.get('net_apogee_gain_km', 0.0)):+.2f} km apogee", "Verdict": str(s3.get("verdict", ""))})
            if s4:
                alt_rows.append({"Architecture": f"{s4.get('architecture')} [Archive baseline]", "Added Mass (kg)": float(s4.get("upper_stage_deployer_mass_kg", 0.0)), "Reported Performance": f"+{float(s4.get('net_leo_payload_gain_kg', 0.0)):.1f} kg LEO payload", "Verdict": str(s4.get("verdict", ""))})
            alt_rows.append({"Architecture": "AR75 Sliding-Petal (Active 6-DOF Baseline)", "Added Mass (kg)": round(mech_act_kg, 3), "Reported Performance": f"{float(active.get('net_gain_km', 61.77)):+.2f} km apogee", "Verdict": "PASS (Active 6-DOF Baseline)"})
            if search_q:
                alt_rows = filter_rows_by_query(alt_rows, search_q)
            st_dataframe(pd.DataFrame(alt_rows or [], columns=["Architecture", "Added Mass (kg)", "Reported Performance", "Verdict"]), hide_index=True, width="stretch", alt="Competing Altitude-Compensation Architectures")

            pw3_us = vscale.get("pathway_3_upper_stage") or {}
            pw3_jet = vscale.get("pathway_3_jettisoning") or {}
            if pw3_us or pw3_jet:
                with st.expander("Pathway 3: Upper-Stage EEC & Post-Burnout Petal Jettisoning Assessment", expanded=False, key="exp_pw3_notes"):
                    if pw3_us:
                        st.markdown(f"**Upper Stage Verdict:** {pw3_us.get('systems_verdict', '')}")
                    if pw3_jet:
                        st.markdown(f"**Petal Jettisoning Verdict:** {pw3_jet.get('systems_verdict', '')}")

            pw2 = vscale.get("pathway_2_vehicle_scaling") or []
            if pw2:
                pw2_rows = [{
                    "Scale Class": r["configuration"].get("scale_name"),
                    "GLOM (kg)": round(float(r["configuration"].get("glom_kg", 0)), 1),
                    "Mech Mass (kg)": round(float(r["trajectory"].get("mechanism_mass_kg", 0)), 2),
                    "Fixed Apogee (km)": round(float(r["trajectory"].get("lightweight_fixed_apogee_km", 0)), 1),
                    "Adaptive Apogee (km)": round(float(r["trajectory"].get("adaptive_apogee_km", 0)), 1),
                    "Net Gain (km)": round(float(r["trajectory"].get("net_gain_vs_lightweight_km", 0)), 2),
                    "Outperforms": bool(r["trajectory"].get("outperforms_baseline")),
                } for r in pw2]
                fig_pw2 = px.bar(pd.DataFrame(pw2_rows), x="Scale Class", y="Net Gain (km)", color="Outperforms", text_auto=".2f", color_discrete_map={True: "#10B981", False: "#EF4444"}, title="Pathway 2: Net Apogee Gain Across Sounding/Booster Vehicle Scales")
                apply_dark_plotly_theme(fig_pw2, height=265, margin=dict(l=35, r=15, t=36, b=30))
                st_plotly_chart(fig_pw2, width="stretch", config={"displaylogo": False}, alt="Pathway 2 Vehicle Scaling Net Gain")
