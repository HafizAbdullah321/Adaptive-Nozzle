"""3D CAD & ASME Blueprint page module (fragment-isolated viewport & lazy exports)."""
from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from adaptive_nozzle.ui.pages.overview import render_cad_arch_selector
from adaptive_nozzle.ui.theme_utils import (
    add_region_bands,
    apply_dark_plotly_theme,
    milestone_times,
    st_dataframe,
    st_plotly_chart,
)
from adaptive_nozzle.ui.workbench_state import (
    build_radial_nozzle_cad_spec,
    cad_scene_to_plotly_figure,
    compute_break_even_mechanism_mass_kg,
    compute_deploy_fraction,
    compute_radial_flex_mechanics,
    compute_region_breakdown,
    export_cad_bytes,
    export_complete_engineering_pack_zip,
    export_radial_blueprint_bytes,
    export_radial_cad_bytes,
    save_cad_artifacts_to_disk,
)


@st.fragment
def render_hero_cad_fragment(
    params: dict,
    params_json: str,
    spec_bundle: Dict[str, Any],
    burn_df: pd.DataFrame,
    active: Dict[str, Any] | None = None,
) -> None:
    """Render full 3D CAD inspector, kinematics table, and lazy CAD/STEP/DXF/Blueprint exports."""
    if burn_df is None or burn_df.empty or "time" not in burn_df:
        st.warning("Trajectory time-series unavailable; run quick 1-DOF sweep from the sidebar.")
        return

    spec = spec_bundle["spec"]
    hw = spec_bundle["hardware"]
    milestones = milestone_times(burn_df)
    t_max = float(burn_df["time"].iloc[-1])

    def _on_milestone_change() -> None:
        choice = st.session_state.get("cad_milestone_ctrl")
        if choice in milestones:
            st.session_state["cad_time_slider"] = float(milestones[choice])

    with st.container(horizontal=True, vertical_alignment="bottom"):
        st.segmented_control(
            "Flight milestone jump",
            options=list(milestones.keys()),
            key="cad_milestone_ctrl",
            on_change=_on_milestone_change,
        )
        cur_t = st.slider(
            "Burn timeline scrubber (s)",
            min_value=0.0,
            max_value=float(round(t_max, 2)),
            step=0.05,
            key="cad_time_slider",
        )

    cad_arch = render_cad_arch_selector("cad_tab_arch_ctrl")

    t_vals = burn_df["time"].to_numpy(dtype=float)
    row_idx = int(np.argmin(np.abs(t_vals - cur_t)))
    row = burn_df.iloc[row_idx]

    raw_ar = float(row.get("adaptiveAreaRatio", spec.ar0))
    cur_ar = min(max(raw_ar, spec.ar0), spec.ar_max)
    dep_frac = compute_deploy_fraction(spec, cur_ar)
    cur_alt_km = float(row.get("adaptiveAltitudeBurn", 0.0)) / 1000.0
    cur_mach = float(row.get("adaptiveMachNumber", 0.0))
    cur_pa_kpa = float(row.get("atmosphericPressureBurn", 101325.0)) / 1000.0
    cur_thrust_kn = float(row.get("adaptiveTotalThrust", 0.0)) / 1000.0
    cur_pe_pa = float(row.get("adaptivePePaRatio", 0.0))
    cur_ar_ideal = float(row.get("adaptiveIdealRequiredAreaRatio", cur_ar))
    cur_r_exit_mm = spec.r_throat_mm * math.sqrt(cur_ar)
    cur_rad_stroke = max(cur_r_exit_mm - spec.r_core_exit_mm, 0.0)
    cur_slant_stroke = cur_rad_stroke / max(math.sin(spec.half_angle_rad), 1e-6)
    regime_txt = (
        "Stowed (AR0)"
        if dep_frac <= 0.01
        else ("ARmax hardware clamp" if dep_frac >= 0.99 else "Active expansion Pe~Pa")
    )

    with st.container(horizontal=True, key="cad_kpi_row"):
        st.metric("Flight time & altitude", f"{cur_alt_km:.2f} km", delta=f"t = {cur_t:.2f} s · Mach {cur_mach:.2f}", delta_color="off", border=True, height="stretch")
        st.metric("Active expansion AR(t)", f"{cur_ar:.2f}", delta=f"Ideal {min(cur_ar_ideal, 999):.1f} · {regime_txt}", delta_color="off", border=True, height="stretch")
        st.metric("Petal stroke (slant / radial)", f"{cur_slant_stroke:.1f} mm", delta=f"Radial +{cur_rad_stroke:.1f} mm ({dep_frac * 100:.0f}% open)", delta_color="off", border=True, height="stretch")
        st.metric("Thrust & ambient", f"{cur_thrust_kn:.2f} kN", delta=f"Pa = {cur_pa_kpa:.2f} kPa · Pe/Pa = {cur_pe_pa:.2f}", delta_color="off", border=True, height="stretch")

    if cad_arch == "radial_flex":
        rf_preview = compute_radial_flex_mechanics(burn_df, params, dep_frac)
        st.caption(
            f"Mechanism scope: Top trajectory KPIs above come from the authoritative AR75 flight baseline "
            f"(Ø{2 * spec.r_throat_mm:.1f} mm throat, AR {spec.ar0:.2f} -> {spec.ar_max:.1f}). "
            f"The 3D viewport below renders the subscale Radial-Flex demonstrator "
            f"(Ø{2 * rf_preview['r_throat_mm']:.1f} mm throat, AR {rf_preview['ar_stowed']:.1f} -> {rf_preview['ar_deployed']:.1f}) "
            f"driven at normalized deploy fraction f(t) = {dep_frac * 100:.0f}%."
        )

    col_cad, col_ctrl = st.columns([2.85, 1.15], gap="medium")

    with col_ctrl:
        with st.container(border=True, key="card_viewport_layers"):
            st.markdown("#### :green[:material/layers: Viewport & CAD layers]")
            if cad_arch == "radial_flex":
                view_mode = st.segmented_control(
                    "3D inspection focus",
                    options=["Radial Nozzle 90° Cutaway", "Radial Nozzle Full 360°"],
                    default="Radial Nozzle 90° Cutaway",
                    key="rf_ctrl_view_focus",
                ) or "Radial Nozzle 90° Cutaway"
                cam_preset = st.segmented_control(
                    "Camera angle",
                    options=["Isometric", "Side Profile", "Aft Nozzle End", "Cutaway Inside"],
                    default="Isometric",
                    key="rf_ctrl_cam_preset",
                ) or "Isometric"

                rf_cham = st.toggle("Hourglass chamber & throat core", value=True, key="rf_t_cham")
                rf_ins = st.toggle("NASA SP-8115 graphite throat sleeve", value=True, key="rf_t_ins")
                rf_flex = st.toggle("NASA CR-72889 flexseal + GRC rope shield", value=True, key="rf_t_flex")
                rf_pet = st.toggle("3x C/C-ZrC flaring petals (32/152/272 deg)", value=True, key="rf_t_pet")
                rf_wed = st.toggle("3x Tapered V-gap insertion wedges", value=True, key="rf_t_wed")
                rf_seal = st.toggle("6x Nextel / Inconel sliding seam seals", value=True, key="rf_t_seal")
                rf_arm = st.toggle("3x 120° external actuator trusses", value=True, key="rf_t_arm")
                rf_sto = st.toggle("Stowed Ø161 mm reference bell", value=False, key="rf_t_sto")

                visible_layers = {"ANNOTATIONS_DATUMS"}
                if rf_cham:
                    visible_layers.add("RF_CHAMBER_THROAT_CORE")
                if rf_ins:
                    visible_layers.add("RF_SP8115_GRAPHITE_INSERT")
                if rf_flex:
                    visible_layers |= {"RF_CR72889_FLEXSEAL", "RF_CARBON_ROPE_BARRIER"}
                if rf_pet:
                    visible_layers.add("RF_PETALS_DEPLOYED_BELL")
                if rf_wed:
                    visible_layers.add("RF_INSERTION_WEDGES_3X")
                if rf_seal:
                    visible_layers.add("RF_NEXTEL_INCONEL_SEALS")
                if rf_arm:
                    visible_layers.add("RF_ACTUATOR_TRUSS_120DEG")
                if rf_sto:
                    visible_layers.add("RF_STOWED_ENVELOPE_REF")
            else:
                view_mode = st.segmented_control(
                    "3D inspection focus",
                    options=["Nozzle & Actuator Close-Up", "Full 4.20 m Rocket Cutaway"],
                    default="Nozzle & Actuator Close-Up",
                    key="ctrl_view_focus",
                ) or "Nozzle & Actuator Close-Up"
                cam_preset = st.segmented_control(
                    "Camera angle",
                    options=["Isometric", "Side Profile", "Aft Nozzle End", "Cutaway Inside"],
                    default="Isometric",
                    key="ctrl_cam_preset",
                ) or "Isometric"

                show_airframe = st.toggle("Airframe & 3x fins", value=True)
                show_grains = st.toggle("BATES 6-grain cutaway", value=True)
                show_petals = st.toggle("C/C-ZrC petals & Pyrogel/Ti", value=True)
                show_stiffeners = st.toggle("12x hat stiffeners", value=True)
                show_drive = st.toggle("Guide rails, ball screws & RL10B-2 belt", value=True)
                show_seals = st.toggle("RL10 double-finger seals", value=True)
                show_ghost = st.toggle("Stowed AR0 ghost reference", value=False)

                visible_layers = {"CHAMBER_CONVERGENT_THROAT", "FIXED_RAO_CORE_BELL", "ANNOTATIONS_DATUMS"}
                if show_airframe:
                    visible_layers |= {"AIRFRAME_NOSE_OGIVE", "AIRFRAME_BODY_SHROUD", "AIRFRAME_FINS"}
                if show_grains:
                    visible_layers |= {"MOTOR_CASE_WALL", "BATES_PROPELLANT_GRAINS"}
                if show_petals:
                    visible_layers |= {"PETALS_DEPLOYED_CC_ZRC", "PETALS_PYROGEL_TI_SKIN"}
                if show_stiffeners:
                    visible_layers.add("PETAL_HAT_STIFFENERS")
                if show_drive:
                    visible_layers |= {"LINEAR_GUIDE_RAILS", "BALL_SCREWS_AND_DRIVE", "RL10B2_BELT_AND_ACTUATOR"}
                if show_seals:
                    visible_layers.add("RL10_DOUBLE_FINGER_SEALS")
                if show_ghost:
                    visible_layers.add("PETALS_STOWED_AR15")

        with st.container(border=True, key="card_geom_spec"):
            st.markdown("#### :orange[:material/straighten: Parametric geometry, kinematics & mass]")
            if cad_arch == "radial_flex":
                r_spec = build_radial_nozzle_cad_spec(dep_frac)
                rf_mech = compute_radial_flex_mechanics(burn_df, params, dep_frac)
                exit_od_mm = rf_mech["exit_od_mm"]
                geom_rows = [
                    ("CAD geometry scope", "Subscale concept demonstrator (vs Ø31.9 mm AR75 flight baseline)"),
                    ("Choked throat ID / OD", f"{2 * r_spec.r_throat_mm:.1f} / {rf_mech['throat_od_mm']:.1f} mm (SP-8115)"),
                    ("CR-72889 hinge plane", f"Z = -{r_spec.core_bell_length_mm:.1f} mm (Ø{2 * r_spec.r_core_exit_mm:.0f} mm ID)"),
                    ("Active bell exit OD", f"Ø{exit_od_mm:.1f} mm ({rf_mech['stowed_od_mm']:.0f} -> {rf_mech['deployed_od_mm']:.0f} mm)"),
                    ("Flared bell area ratio", f"AR = {rf_mech['bell_ar_now']:.1f}:1 ({rf_mech['ar_stowed']:.1f} -> {rf_mech['ar_deployed']:.1f})"),
                    ("Petal pivot / exit Mach", f"{rf_mech['pivot_angle_deg']:.2f}° · M = {rf_mech['exit_mach']:.2f} (γ={rf_mech['gamma_used']:.3f}, {rf_mech['gamma_source']})"),
                    ("Hinge moment / aero load", f"{rf_mech['petal_hinge_moment_nm']:.1f} N·m · {rf_mech['aero_load_per_petal_n']:+.0f} N/petal"),
                    ("120° actuator strut / SF", f"{rf_mech['actuator_strut_force_n']:.0f} N · Buckling SF {rf_mech['truss_buckling_sf']:.1f}x"),
                    ("CR-72889 flexseal shear / SF", f"{rf_mech['cr72889_flexseal_shear_mpa']:.2f} MPa · SF {rf_mech['cr72889_flexseal_sf']:.1f}x"),
                    ("V-wedge Nextel seal drag", f"{rf_mech['v_wedge_seal_drag_n']:.1f} N · Rope ΔT {rf_mech['steinetz_rope_temp_drop_k']:.0f} K"),
                ]
            else:
                geom_rows = [
                    ("Throat radius", f"{spec.r_throat_mm:.2f} mm"),
                    ("Core bell exit (AR0)", f"{spec.r_core_exit_mm:.2f} mm"),
                    ("Active petal exit", f"{cur_r_exit_mm:.2f} mm (max {spec.r_tip_exit_mm:.2f})"),
                    ("80% Rao bell / petal axial", f"{spec.core_bell_length_mm:.1f} / {spec.petal_axial_length_mm:.1f} mm"),
                    ("Camber sagitta", f"{spec.petal_camber_sagitta_mm:.2f} mm"),
                    (
                        "Catalog hardware mass",
                        f"{float(hw.get('massKg', 4.32)):.3f} kg (~{compute_break_even_mechanism_mass_kg(base_mech_kg=float(hw.get('massKg', 4.32))):.2f} kg 6-DOF break-even)",
                    ),
                ]
            geom_df = pd.DataFrame(geom_rows, columns=["Parameter", "Value"])
            st_dataframe(geom_df, hide_index=True, height="content", alt="Parametric CAD Geometry & Kinematics")

        with st.container(border=True, key="card_cad_export"):
            st.markdown("#### :violet[:material/download_for_offline: AutoCAD, STEP & 3D print export]")
            exp_dl = st.expander(
                "Prepare downloadable CAD bundle (.dxf / .stl / .step / .scr)",
                expanded=False,
                on_change="rerun",
                key="exp_cad_downloads",
            )
            if exp_dl.open:
                with exp_dl:
                    cad_bytes = export_cad_bytes(params_json, deploy_fraction=1.0)
                    c_dl1, c_dl2 = st.columns(2)
                    with c_dl1:
                        st.download_button("Full .dxf", data=cad_bytes["full_dxf"], file_name="ar75_adaptive_rocket_full_assembly.dxf", mime="application/dxf", key="dl_full_dxf", icon=":material/download:", width="stretch")
                        st.download_button("Full .stl", data=cad_bytes["full_stl"], file_name="ar75_adaptive_rocket_full_assembly.stl", mime="model/stl", key="dl_full_stl", icon=":material/view_in_ar:", width="stretch")
                    with c_dl2:
                        st.download_button("Nozzle .dxf", data=cad_bytes["nozzle_dxf"], file_name="ar75_nozzle_mechanism_cutaway.dxf", mime="application/dxf", key="dl_nozzle_dxf", icon=":material/download:", width="stretch")
                        st.download_button("3DSOLID .scr", data=cad_bytes["solid_scr"], file_name="ar75_adaptive_rocket_3dsolid.scr", mime="text/plain", key="dl_solid_scr", icon=":material/code:", width="stretch")
                    st.download_button("Nozzle Subassembly ISO .step", data=cad_bytes["nozzle_step"], file_name="ar75_nozzle_deployed_subassembly.step", mime="application/step", key="dl_nozzle_step", icon=":material/precision_manufacturing:", width="stretch")
            if st.button("Save CAD bundle to outputs/cad/", key="btn_save_cad_disk", icon=":material/save:", width="stretch"):
                try:
                    saved = save_cad_artifacts_to_disk(params)
                    st.toast(f"Saved {saved['triangle_counts']['full_assembly_active']:,} triangles to outputs/cad/")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"CAD export failed: {exc}", icon=":material/error:")

    with col_cad:
        with st.container(border=True, key="card_cad_canvas"):
            st.markdown("#### :blue[:material/view_in_ar: Interactive 3D CAD assembly viewport]")
            fig_cad = cad_scene_to_plotly_figure(
                params=params,
                deploy_fraction=dep_frac,
                visible_layers=visible_layers,
                view_mode=view_mode,
                camera_preset=cam_preset,
                active_ar=cur_ar,
                alt_km=cur_alt_km,
                time_s=cur_t,
                cad_architecture=cad_arch,
            )
            st_plotly_chart(fig_cad, width="stretch", config={"displaylogo": False}, alt="Interactive 3D CAD Nozzle Assembly")

    with st.container(border=True, key="card_strip"):
        st.markdown("#### :blue[:material/timeline: Nozzle expansion schedule (Region 1 Active -> Region 2 ARmax)]")
        reg_cad = compute_region_breakdown({"burn_df": burn_df}, params)
        fig_strip = go.Figure()
        fig_strip.add_trace(go.Scatter(x=burn_df["time"], y=burn_df["adaptiveAreaRatio"], name="Adaptive AR(t)", line=dict(color="#2563EB", width=2.8), fill="tozeroy", fillcolor="rgba(37, 99, 235, 0.12)"))
        fig_strip.add_trace(go.Scatter(x=burn_df["time"], y=burn_df["fixedAreaRatio"], name=f"Fixed AR0 ({spec.ar0:.2f})", line=dict(color="#64748B", width=2.0, dash="dash")))
        add_region_bands(fig_strip, reg_cad, float(burn_df["time"].iloc[-1]))
        fig_strip.add_vline(x=cur_t, line_width=2.2, line_dash="dot", line_color="#E11D48")
        fig_strip.add_trace(go.Scatter(x=[cur_t], y=[cur_ar], mode="markers", name="Selected frame", marker=dict(color="#E11D48", size=11, line=dict(color="#FFFFFF", width=2))))
        apply_dark_plotly_theme(fig_strip, height=255, margin=dict(l=55, r=22, t=64, b=38), xaxis_title="Burn time (s)", yaxis_title="Area ratio AR", legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0.0, xanchor="left", font=dict(color="#CBD5E1"), bgcolor="rgba(0,0,0,0)"))
        st_plotly_chart(fig_strip, width="stretch", config={"displaylogo": False}, alt="Nozzle Expansion Schedule")

    with st.container(border=True, key="card_blueprint"):
        st.markdown("#### :violet[:material/architecture: ASME Y14.5 Radial-Flex Mechanical Blueprint (DWG AR75-RF-001 · Rev D)]")
        exp_bp = st.expander("Render & download multi-view ASME Y14.5 blueprint (.png / .pdf)", expanded=False, on_change="rerun", key="exp_asme_blueprint")
        if exp_bp.open:
            with exp_bp:
                bp = export_radial_blueprint_bytes()
                st.image(bp["png"], width="stretch", caption="ASME Y14.5 Radial-Flex Nozzle Assembly (NASA SP-8115 Throat / CR-72889 Flexseal / Steinetz GRC Seals)")
                b1, b2 = st.columns(2)
                with b1:
                    st.download_button("Download Blueprint PNG (260 DPI)", data=bp["png"], file_name="adaptive_nozzle_mechanical_blueprint.png", mime="image/png", key="dl_bp_png", icon=":material/image:", width="stretch")
                with b2:
                    st.download_button("Download Blueprint Vector PDF", data=bp["pdf"], file_name="adaptive_nozzle_mechanical_blueprint.pdf", mime="application/pdf", key="dl_bp_pdf", icon=":material/picture_as_pdf:", width="stretch")

        exp_rcad = st.expander("Autodesk AutoCAD & ISO STEP 3D CAD package (Radial-Flex .dxf / 3DSOLID .scr / .stl / .step)", expanded=False, on_change="rerun", key="exp_radial_autocad_bundle")
        if exp_rcad.open:
            with exp_rcad:
                rcad = export_radial_cad_bytes(deploy_fraction=dep_frac)
                rf_stowed = build_radial_nozzle_cad_spec(0.0)
                st.image(
                    rcad["preview_png"],
                    width="stretch",
                    caption=(
                        f"Autodesk Metric WCS 3D CAD (Subscale Radial-Flex Demonstrator, Ø{2 * rf_stowed.r_throat_mm:.1f} mm throat): "
                        f"Full 360° Assembly, 90° Throat Cutaway, Stowed AR {rf_stowed.ar_max:.1f}:1 & Layer Alignment"
                    ),
                )
                r1, r2, r3, r4 = st.columns(4)
                with r1:
                    st.download_button("Deployed .dxf", data=rcad["deployed_dxf"], file_name="ar75_radial_flex_nozzle_deployed.dxf", mime="application/dxf", key="dl_rcad_dep_dxf", width="stretch")
                with r2:
                    st.download_button("Cutaway .dxf", data=rcad["cutaway_dxf"], file_name="ar75_radial_flex_nozzle_cutaway.dxf", mime="application/dxf", key="dl_rcad_cut_dxf", width="stretch")
                with r3:
                    st.download_button("3DSOLID .scr", data=rcad["solid_scr"], file_name="ar75_radial_flex_nozzle_3dsolid.scr", mime="text/plain", key="dl_rcad_scr", width="stretch")
                with r4:
                    st.download_button("Deployed .stl", data=rcad["deployed_stl"], file_name="ar75_radial_flex_nozzle_deployed.stl", mime="model/stl", key="dl_rcad_dep_stl", width="stretch")
                s1, s2, s3 = st.columns(3)
                with s1:
                    st.download_button("Stowed .stl", data=rcad["stowed_stl"], file_name="ar75_radial_flex_nozzle_stowed.stl", mime="model/stl", key="dl_rcad_sto_stl", width="stretch")
                with s2:
                    st.download_button("Deployed ISO .step", data=rcad["deployed_step"], file_name="ar75_radial_flex_nozzle_deployed.step", mime="application/step", key="dl_rcad_dep_step", width="stretch")
                with s3:
                    st.download_button("Stowed ISO .step", data=rcad["stowed_step"], file_name="ar75_radial_flex_nozzle_stowed.step", mime="application/step", key="dl_rcad_sto_step", width="stretch")

        exp_pack = st.expander("Complete engineering bundle (.zip: Blueprint PDF/PNG + Radial DXF/SCR/STL/STEP + Telemetry)", expanded=False, on_change="rerun", key="exp_complete_pack")
        if exp_pack.open:
            with exp_pack:
                pack_ctx = active if active is not None else {"burn_df": burn_df, "source_label": "Radial-Flex Snapshot"}
                zip_bytes = export_complete_engineering_pack_zip(pack_ctx, params, deploy_fraction=dep_frac)
                st.download_button("Download Complete AR75 Engineering Archive (.zip)", data=zip_bytes, file_name="ar75_complete_engineering_package.zip", mime="application/zip", key="dl_complete_zip", icon=":material/folder_zip:", width="stretch")
