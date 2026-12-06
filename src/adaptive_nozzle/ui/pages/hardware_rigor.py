"""13-category bottom-up hardware mass BOM, electromechanical rigor & 2D aerothermal sealing page."""
from __future__ import annotations

import math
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


def render_hardware_rigor_tab(spec_bundle: Dict[str, Any], cache: Dict[str, Any]) -> None:
    """Render live BOM breakdown, engineering constraints, gear/screw fatigue, and 2D/3D TPS rigor."""
    hw = spec_bundle["hardware"]
    c_info = spec_bundle.get("constraints") or {}
    c_dict = c_info.get("constraints") or {}
    search_q = str(st.session_state.get("top_search_filter", "")).strip().lower()

    with st.container(horizontal=True, key="kpi_bom_row"):
        st.metric("Mechanism tier mass", f"{float(hw.get('massKg', 4.32)):.3f} kg", delta=str(hw.get("mechanismMassTier", "optimized_composite")), delta_color="off", border=True, height="stretch")
        st.metric("Required screw torque", f"{float(hw.get('requiredTorqueNm', 0.0)):.2f} N·m", delta=f"Margin {float(hw.get('torqueMargin', 0.0)):.2f}x", border=True, height="stretch")
        st.metric("Required drive power", f"{float(hw.get('requiredPowerW', 0.0)):.1f} W", delta=f"Cap {float(hw.get('servoPowerW', 800.0)):.0f} W", border=True, height="stretch")
        st.metric("Adiabatic gas wall T_aw", f"{float(hw.get('adiabaticWallTempRootK', 0.0)):.0f} K", delta=f"Tip {float(hw.get('adiabaticWallTempTipK', 0.0)):.0f} K", delta_color="off", border=True, height="stretch")

    c_left, c_right = st.columns([1.05, 1.15], gap="medium")
    with c_left:
        with st.container(border=True, key="card_bom_live"):
            st.markdown("#### :blue[:material/inventory_2: 13-category bottom-up hardware mass BOM]")
            cats = hw.get("categories13Kg") or {}
            df_bom = pd.DataFrame(
                sorted(((k.replace("_", " ").title(), float(v)) for k, v in cats.items()), key=lambda x: x[1]),
                columns=["Subsystem Category", "Mass (kg)"],
            )
            fig_bom = px.bar(df_bom, x="Mass (kg)", y="Subsystem Category", orientation="h", text_auto=".3f", color="Mass (kg)", color_continuous_scale=["#38BDF8", "#2563EB", "#1E3A8A"])
            apply_dark_plotly_theme(fig_bom, height=360, margin=dict(l=10, r=20, t=10, b=25), coloraxis_showscale=False)
            st_plotly_chart(fig_bom, width="stretch", config={"displaylogo": False}, alt="13-Category Hardware Mass BOM")

            c_rows = []
            for key, item in c_dict.items():
                margin_val = item.get("margin")
                c_rows.append({
                    "Engineering Constraint": key,
                    "Status": "PASS" if item.get("passes") else "FAIL",
                    "Safety / Margin": round(float(margin_val), 3) if margin_val is not None and math.isfinite(float(margin_val)) else "N/A",
                    "Verification Basis": str(item.get("status", "")),
                })
            if search_q:
                c_rows = filter_rows_by_query(c_rows, search_q)
            if c_rows or search_q:
                st_dataframe(pd.DataFrame(c_rows or [], columns=["Engineering Constraint", "Status", "Safety / Margin", "Verification Basis"]), hide_index=True, alt="Hardware Constraints Verification")

    with c_right:
        mech = cache.get("mech_rigor") or {}
        therm = cache.get("thermal_rigor") or {}
        with st.container(border=True, key="card_mech_rigor"):
            st.markdown("#### :orange[:material/precision_manufacturing: Electromechanical, gear fatigue & 3D Ti stress tensor]")
            if mech:
                m_mot = mech.get("motor_thermal_vacuum_model", {})
                m_gear = mech.get("planetary_gearbox_fatigue_model", {})
                m_scr = mech.get("ball_screw_life_and_whirling_model", {})
                m_str = mech.get("combined_3d_stress_tensor_model", {})
                p_str = m_str.get("principal_stresses_MPa", {})
                m_rows = [
                    {"Structural / Drive Check": "Maxon EC-4pole 30 vacuum temp", "Demand / Limit": f"{m_mot.get('peak_winding_temp_C', 0):.1f} C / {m_mot.get('class_F_limit_C', 155):.0f} C", "Safety Factor": f"{m_mot.get('safety_factor_thermal', 0):.2f}x", "Verdict": m_mot.get("verdict", "")},
                    {"Structural / Drive Check": "AGMA 2001 gear tooth bending", "Demand / Limit": f"{m_gear.get('tooth_root_bending_stress_MPa', 0):.1f} / {m_gear.get('allowable_bending_stress_MPa', 460):.0f} MPa", "Safety Factor": f"{m_gear.get('safety_factor_tooth_bending', 0):.2f}x", "Verdict": m_gear.get("verdict", "")},
                    {"Structural / Drive Check": "ISO 6336 gear flank contact", "Demand / Limit": f"{m_gear.get('flank_contact_stress_MPa', 0):.1f} / {m_gear.get('allowable_contact_stress_MPa', 1500):.0f} MPa", "Safety Factor": f"{m_gear.get('safety_factor_flank_contact', 0):.2f}x", "Verdict": m_gear.get("verdict", "")},
                    {"Structural / Drive Check": "Ball screw whirling speed", "Demand / Limit": f"{m_scr.get('peak_flight_screw_speed_rpm', 0):.1f} / {m_scr.get('critical_whirling_speed_rpm', 0):,.0f} rpm", "Safety Factor": f"{m_scr.get('safety_factor_whirling', 0):.1f}x", "Verdict": m_scr.get("verdict", "")},
                    {"Structural / Drive Check": "Ti-6Al-4V 3D Von Mises (450 K)", "Demand / Limit": f"{m_str.get('von_mises_equivalent_stress_MPa', 0):.1f} / {m_str.get('derated_yield_strength_MPa', 740):.0f} MPa", "Safety Factor": f"{m_str.get('safety_factor_3d_multiaxial', 0):.2f}x", "Verdict": m_str.get("verdict", "")},
                ]
                if search_q:
                    m_rows = filter_rows_by_query(m_rows, search_q)
                st_dataframe(pd.DataFrame(m_rows or [], columns=["Structural / Drive Check", "Demand / Limit", "Safety Factor", "Verdict"]), hide_index=True, alt="Electromechanical & Stress Tensor Rigor")
                st.caption(
                    f"Principal stresses (sigma1/2/3): {p_str.get('sigma_1', 0):.1f} / {p_str.get('sigma_2', 0):.1f} / {p_str.get('sigma_3', 0):.1f} MPa · "
                    f"Ball screw L10 life: {m_scr.get('L10_travel_km', 0):,.0f} km"
                )

        with st.container(border=True, key="card_thermal_rigor"):
            st.markdown("#### :red[:material/local_fire_department: 2D aerothermal conduction & porous Al2O3 sealing rigor]")
            if therm:
                t_2d = therm.get("aerothermal_2d_seam_model", {})
                t_conj = therm.get("multilayer_conjugate_model", {})
                t_tran = t_conj.get("transpiration_cooling", {})
                t_seal = therm.get("analytical_seal_porous_media_model", {})
                t_dyn = therm.get("transient_seal_and_friction_model", {})
                t_rows = [
                    {"Aerothermal / Seal Model": "2D seam corner flux & recession", "Predicted / Limit": f"{t_2d.get('peak_corner_heat_flux_MW_m2', 0):.2f} MW/m2 ({t_2d.get('peak_corner_recession_mm', 0):.2f} mm)", "Safety Factor": f"{t_2d.get('SF_recession_step_reinforced', 0):.2f}x", "Verdict": t_2d.get("verdict", "")},
                    {"Aerothermal / Seal Model": "Epoxy bondline (step corner)", "Predicted / Limit": f"{t_2d.get('peak_bondline_temp_under_step_C', 0):.1f} / {t_2d.get('max_allowable_epoxy_temp_C', 276.8):.1f} C", "Safety Factor": f"{t_2d.get('safety_factor_bondline_temp', 0):.2f}x", "Verdict": t_2d.get("verdict", "")},
                    {"Aerothermal / Seal Model": "Transpiration blowing reduction", "Predicted / Limit": f"-{t_tran.get('percentage_convective_reduction_pct', 0):.1f}% flux (B={t_tran.get('blowing_parameter_B', 0):.3f})", "Safety Factor": f"{t_tran.get('safety_factor_recession', 0):.2f}x", "Verdict": t_tran.get("ablation_verdict", "")},
                    {"Aerothermal / Seal Model": "Porous carbon-silica + Al2O3 cake", "Predicted / Limit": f"{t_seal.get('leakage_fraction_of_motor_flow_pct', 0):.2e}% / {t_seal.get('allowable_leakage_pct', 0.5):.1f}%", "Safety Factor": f"{t_seal.get('safety_factor_leakage', 0):,.0f}x", "Verdict": t_seal.get("verdict", "")},
                    {"Aerothermal / Seal Model": "Dynamic seal sliding friction", "Predicted / Limit": f"{(t_dyn.get('dynamic_sliding_friction') or {}).get('total_sliding_friction_force_N', 0):.1f} N (compress {(t_dyn.get('compression_and_clearance_envelope') or {}).get('min_flight_compression_pct', 0):.1f}%)", "Safety Factor": f"{(t_dyn.get('dynamic_sliding_friction') or {}).get('safety_factor_sliding_friction', 0):.2f}x", "Verdict": (t_dyn.get("dynamic_sliding_friction") or {}).get("friction_verdict", "")},
                ]
                if search_q:
                    t_rows = filter_rows_by_query(t_rows, search_q)
                st_dataframe(pd.DataFrame(t_rows or [], columns=["Aerothermal / Seal Model", "Predicted / Limit", "Safety Factor", "Verdict"]), hide_index=True, alt="2D Aerothermal & Seal Rigor")
