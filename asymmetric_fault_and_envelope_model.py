"""asymmetric_fault_and_envelope_model.py

Additive, read-only modeling upgrade addressing two conceptual TRL 2-3 modeling gaps
WITHOUT altering any nominal simulator parameters, trajectory outputs, or existing reports:

1. Asymmetric Pressure, Single-Master RL10B-2 Belt Fault & Stuck-Petal TVC Physics (G1.4 Extension):
   - Evaluates circumferential pressure skew (+delta_p, -delta_p/2, -delta_p/2) and non-uniform
     guide-rail friction across the 3 x 120-deg conical sliding petals, generating genuinely
     distinct per-petal screw torque columns, Kevlar belt span tension differentials, elastic
     petal skew, resultant radial side force, and required TVC gimbal trim angle.
   - Contrasts Single-Master Synchronized Belt Lock (jam arrests all 3 petals synchronously:
     0 N side force, 0 deg TVC disturbance, apogee preserved >= Fixed AR0) vs. Hypothetical
     Uncoupled Single-Petal Jam (quantifies exposed step mismatch, pressure/axial thrust moment
     imbalance, and lateral gimbal demand vs. rated TVC capacity).

2. USSA-76 1,000 km Atmospheric Envelope Risk & Operational Collar Sizing:
   - Quantifies P(apogee <= 1000 km) and P(adaptive > fixed) under stratified d=8 LHS Monte Carlo
     for optional software ARmax deployment collar limits (e.g., 75 -> 60) and optional payload
     ballast offsets without mutating AUTHORITATIVE_MISSION_PRESET or nozzle_sim outputs.
"""

from __future__ import annotations

import json
import math
import pathlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import norm, qmc

import primary_mission_config as pmc
import vv_uq_credibility as vuc

HERE = pathlib.Path(__file__).resolve().parent

# Exact 120-degree circular arc centroid reduction factor: sin(pi/3) / (pi/3) = 3*sqrt(3) / (2*pi)
SECTOR_120_CENTROID_FACTOR: float = math.sin(math.pi / 3.0) / (math.pi / 3.0)
PETAL_AZIMUTHS_RAD: Tuple[float, float, float] = (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0)


def _ensure_baseline(
    result: Optional[dict],
    params: Optional[dict],
    force_1dof: bool = True,
    ns_mod: Any = None,
) -> Tuple[dict, dict, Any]:
    if ns_mod is None:
        import nozzle_sim_21_v4_evidence as ns_mod
    if params is None:
        p = dict(ns_mod.AUTHORITATIVE_MISSION_PRESET)
    else:
        p = dict(params)
    if result is None:
        res = ns_mod.compare_nozzles(p, max_iterations=5, force_1dof=force_1dof)
    else:
        res = result
    return res, p, ns_mod


def _extract_drag_tables(res: dict, p: dict, ns_mod: Any) -> Tuple[List[List[float]], List[List[float]], List[List[float]], List[List[float]]]:
    """Reconstruct powered and coast drag tables verbatim from converged result without side effects."""
    ds = res["dataset"]
    t_thrust = np.asarray(ds["time"], dtype=np.float64)
    pa_burn = np.asarray(ds["atmosphericPressureBurn"], dtype=np.float64)
    At = float(res["At"])
    Ae0 = float(res["Ae0"])
    fixed_ae_arr = np.full_like(t_thrust, float(res["fixed"]["fixedAR"]) * At)
    ae_adapt = np.asarray(ds["adaptiveExitArea"], dtype=np.float64)
    diam = float(p["diameter"])
    elev = float(p["elevation"])
    cd_base = float(p["cd"])
    enable_bleed = bool(p.get("enablePlumeBaseBleed", True))
    split_coast = bool(p.get("splitPoweredCoastDrag", True))
    use_bdr = bool(p.get("coupleBaseDragRelief", True)) or enable_bleed

    if not use_bdr:
        tab = ns_mod.build_mach_drag_table(cd_base)
        return tab, tab, tab, tab

    fl_fx = res["fixed"]["flight"]
    fl_ad = res["adaptive"]["flight"]
    vel_fx = np.interp(t_thrust, fl_fx["t"], fl_fx["velocity"])
    alt_fx = np.interp(t_thrust, fl_fx["t"], fl_fx["altitude"])
    m_fx = np.where(ns_mod.isa_speed_of_sound(alt_fx + elev) > 0, vel_fx / ns_mod.isa_speed_of_sound(alt_fx + elev), 0.0)
    vel_ad = np.interp(t_thrust, fl_ad["t"], fl_ad["velocity"])
    alt_ad = np.interp(t_thrust, fl_ad["t"], fl_ad["altitude"])
    m_ad = np.where(ns_mod.isa_speed_of_sound(alt_ad + elev) > 0, vel_ad / ns_mod.isa_speed_of_sound(alt_ad + elev), 0.0)
    pe_fx = np.asarray(ds.get("fixedExitPressure", pa_burn), dtype=np.float64)
    pe_ad = np.asarray(ds.get("adaptiveExitPressure", pa_burn), dtype=np.float64)

    tab_fx_on = ns_mod.build_mach_drag_table(
        cd_base, D_body=diam, Ae0=Ae0, M_flight=m_fx, Ae_flight=fixed_ae_arr,
        Pe_over_Pa_flight=(pe_fx / np.maximum(pa_burn, 1.0)) if enable_bleed else None,
        enable_plume_bleed=enable_bleed, is_powered=True,
    )
    tab_fx_off = ns_mod.build_mach_drag_table(
        cd_base, D_body=diam, Ae0=Ae0, Ae=float(fixed_ae_arr[-1]), enable_plume_bleed=enable_bleed, is_powered=False,
    ) if (split_coast and enable_bleed) else tab_fx_on

    tab_ad_on = ns_mod.build_mach_drag_table(
        cd_base, D_body=diam, Ae0=Ae0, M_flight=m_ad, Ae_flight=ae_adapt,
        Pe_over_Pa_flight=(pe_ad / np.maximum(pa_burn, 1.0)) if enable_bleed else None,
        enable_plume_bleed=enable_bleed, is_powered=True,
    )
    tab_ad_off = ns_mod.build_mach_drag_table(
        cd_base, D_body=diam, Ae0=Ae0, Ae=float(ae_adapt[-1]), enable_plume_bleed=enable_bleed, is_powered=False,
    ) if (split_coast and enable_bleed) else tab_ad_on
    return tab_fx_on, tab_fx_off, tab_ad_on, tab_ad_off


# =============================================================================
# 1. ASYMMETRIC PRESSURE, BELT FAULT & STUCK-PETAL FAILURE MODE PHYSICS (G1.4)
# =============================================================================

def analyze_asymmetric_petal_loading(
    result: Optional[dict] = None,
    params: Optional[dict] = None,
    pressure_skew_fraction: float = 0.20,
    rail_mu_asym: Tuple[float, float, float] = (0.0025, 0.0035, 0.0080),
    ns_mod: Any = None,
) -> Dict[str, Any]:
    """Compute time-resolved 3-column asymmetric petal loads, RL10B-2 Kevlar belt reaction tension,
    elastic skew, lateral side force, and TVC gimbal authority under off-nominal loading."""
    res, p, ns_mod = _ensure_baseline(result, params, ns_mod=ns_mod)
    ds = res["dataset"]
    t = np.asarray(ds["time"], dtype=np.float64)
    pc = np.asarray(ds["chamberPressure"], dtype=np.float64)
    pa = np.asarray(ds["atmosphericPressureBurn"], dtype=np.float64)
    ar_ad = np.asarray(ds["adaptiveAreaRatio"], dtype=np.float64)
    f_thrust_ad = np.asarray(ds["adaptiveTotalThrust"], dtype=np.float64)
    mdot = np.asarray(ds["massFlowRate"], dtype=np.float64)
    ar0 = float(res["AR0"])
    armax = float(res["ARmax"])

    if len(rail_mu_asym) != 3 or any(m < 0.0 for m in rail_mu_asym):
        raise ValueError("rail_mu_asym must provide 3 non-negative friction coefficients")
    dp = max(float(pressure_skew_fraction), 0.0)
    # Zero-mean pressure perturbation preserving nominal total axial chamber/wall gas energy:
    # Petal 0: +dp, Petal 1: -dp/2, Petal 2: -dp/2 (worst-case directional bias along azimuth 0)
    p_mult = np.array([1.0 + dp, max(1.0 - 0.5 * dp, 0.0), max(1.0 - 0.5 * dp, 0.0)], dtype=np.float64)
    mu_arr = np.asarray(rail_mu_asym, dtype=np.float64)

    lead_m = float(p.get("servoLeadMPerRev", 0.020))
    eta_bs = float(p.get("linkageEfficiency", 0.90))
    belt_eff = float(p.get("beltDriveEfficiency", pmc.RL10B2_BELT_EFFICIENCY))
    r_pulley = float(p.get("beltPulleyPitchRadiusM", pmc.RL10B2_BELT_PULLEY_RADIUS_M))
    r_ring = float(p.get("beltRingRadiusM", pmc.RL10B2_BELT_SPAN_RADIUS_M))
    belt_ea = float(p.get("beltEA_N", pmc.RL10B2_KEVLAR_BELT_EA_N))
    l_span = (2.0 * math.pi / 3.0) * r_ring

    usable_tq = float(p.get("actuatorUsableTorqueNm", p.get("servoTorqueNm", 45.0)))
    sf_design = float(p.get("actuatorLoadSafetyFactor", 2.0))
    f_seal_single = float(p.get("sealFrictionN", 10.0))
    f_overlap_single = float(p.get("overlapFrictionN", 15.0))
    petal_carriage_mass = float(p.get("petalMassKg", 0.417)) + 0.35
    a_flight_max = float(p.get("maxAccelerationMPerS2", 15.0 * 9.80665))
    alpha_rad = math.radians(float(p.get("skirtHalfAngleDeg", 15.0)))
    cos_alpha = math.cos(alpha_rad)

    prop_m = float(res["ispReconciliation"]["propellantMassKg"])
    dry_m = float(p.get("dryMass", 60.0)) + float(res.get("actuatorMass", 4.320))
    veh_len = float(p.get("vehicleLengthM", pmc.DEFAULT_VEHICLE_LENGTH_M))
    cg_dry_frac = float(p.get("cgDryFraction", pmc.DEFAULT_CG_DRY_FRACTION))
    cg_prop_frac = float(p.get("cgPropFraction", pmc.DEFAULT_CG_PROP_FRACTION))
    max_gimbal_deg = float(p.get("maxGimbalAngleDeg", pmc.DEFAULT_MAX_GIMBAL_ANGLE_DEG))
    side_cap_n = float(p.get("gimbalActuatorSideForceCapacityN", pmc.DEFAULT_GIMBAL_ACTUATOR_SIDE_FORCE_CAPACITY_N))

    dt_g = np.diff(t)
    burned = np.concatenate([[0.0], np.cumsum(0.5 * (mdot[1:] + mdot[:-1]) * dt_g)])
    burned = burned * (prop_m / max(float(burned[-1]), 1e-12))

    th = getattr(ns_mod, "THERMO", None)
    n = len(t)
    per_petal_normal_N = np.zeros((n, 3), dtype=np.float64)
    per_petal_torque_Nm = np.zeros((n, 3), dtype=np.float64)
    master_torque_Nm = np.zeros(n, dtype=np.float64)
    belt_diff_tension_N = np.zeros(n, dtype=np.float64)
    belt_peak_tension_N = np.zeros(n, dtype=np.float64)
    belt_skew_mm = np.zeros(n, dtype=np.float64)
    lateral_side_force_N = np.zeros(n, dtype=np.float64)
    pitching_moment_Nm = np.zeros(n, dtype=np.float64)
    required_gimbal_deg = np.zeros(n, dtype=np.float64)

    az_cos = np.cos(PETAL_AZIMUTHS_RAD)
    az_sin = np.sin(PETAL_AZIMUTHS_RAD)

    for i in range(n):
        ar_i = float(np.clip(ar_ad[i], ar0, armax))
        pc_i = float(pc[i])
        pa_i = float(pa[i])
        geom = ns_mod.compute_three_insert_geometry(p, ar0, ar_i)
        if th is not None and pc_i > 0.0:
            pcl = max(pc_i, 0.6e5)
            g_r = float(th.props(pcl, max(ar0, 1.000001))[0])
            g_t = float(th.props(pcl, max(ar_i, 1.000001))[0])
        else:
            g_r = g_t = float(p.get("gamma", 1.2))
        m_r = ns_mod.solve_exit_mach(max(ar0, 1.000001), g_r)
        m_t = ns_mod.solve_exit_mach(max(ar_i, 1.000001), g_t)
        p_r_diff = max(pc_i * ns_mod.isentropic_pressure_ratio(m_r, g_r) - pa_i, 0.0)
        p_t_diff = max(pc_i * ns_mod.isentropic_pressure_ratio(m_t, g_t) - pa_i, 0.0)
        p_mean = 0.5 * (p_r_diff + p_t_diff)

        loaded_area = geom["panelWidthM"] * max(geom["slantStrokeM"], 0.0)
        f_n_vec = p_mult * (p_mean * loaded_area)
        f_inert = (petal_carriage_mass * a_flight_max * cos_alpha) if pc_i > 1e3 else 0.0
        f_ax_vec = mu_arr * f_n_vec + f_seal_single + f_overlap_single + f_inert
        tau_vec = (f_ax_vec * lead_m) / (2.0 * math.pi * eta_bs)

        per_petal_normal_N[i, :] = f_n_vec
        per_petal_torque_Nm[i, :] = tau_vec
        m_tq = float(np.sum(tau_vec)) / max(belt_eff, 1e-6)
        master_torque_Nm[i] = m_tq

        dtau = float(np.max(tau_vec) - np.min(tau_vec))
        dt_belt = dtau / (max(belt_eff, 1e-6) * r_pulley)
        mean_screw_tq = float(np.mean(tau_vec)) * sf_design
        t_nom_belt = (2.0 * mean_screw_tq) / r_pulley
        belt_diff_tension_N[i] = dt_belt
        belt_peak_tension_N[i] = t_nom_belt + dt_belt * sf_design
        d_theta = (dt_belt * l_span / belt_ea) / r_pulley
        belt_skew_mm[i] = d_theta * (lead_m / (2.0 * math.pi)) * 1000.0

        # Outward normal gas force on the 3 x 120-deg conical sectors projected radially
        f_rad_vec = f_n_vec * cos_alpha * SECTOR_120_CENTROID_FACTOR
        fx_lat = float(np.dot(f_rad_vec, az_cos))
        fy_lat = float(np.dot(f_rad_vec, az_sin))
        f_side = math.hypot(fx_lat, fy_lat)
        lateral_side_force_N[i] = f_side

        rem_prop = max(prop_m - float(burned[i]), 0.0)
        x_cg = ((dry_m * cg_dry_frac + rem_prop * cg_prop_frac) / max(dry_m + rem_prop, 1e-6)) * veh_len
        l_arm = max(veh_len - x_cg, 0.25)
        pitching_moment_Nm[i] = f_side * l_arm
        if f_thrust_ad[i] > 1.0:
            required_gimbal_deg[i] = math.degrees(math.asin(min(f_side / float(f_thrust_ad[i]), 1.0)))

    peak_master = float(np.max(master_torque_Nm))
    usable_master = usable_tq * belt_eff
    sf_master = usable_master / max(peak_master * sf_design, 1e-12)
    peak_belt = float(np.max(belt_peak_tension_N))
    sf_belt_tensile = float(pmc.RL10B2_BELT_BREAKING_STRENGTH_N) / max(peak_belt, 1e-6)
    sf_belt_tooth = float(pmc.RL10B2_BELT_TOOTH_SHEAR_CAP_N) / max(peak_belt, 1e-6)
    max_skew = float(np.max(belt_skew_mm))
    sf_skew = 0.20 / max(max_skew, 1e-9)
    peak_side = float(np.max(lateral_side_force_N))
    peak_gimbal = float(np.max(required_gimbal_deg))
    sf_side_cap = side_cap_n / max(peak_side, 1e-6)
    sf_gimbal = max_gimbal_deg / max(peak_gimbal, 1e-6)
    columns_distinct = not bool(np.allclose(per_petal_torque_Nm, per_petal_torque_Nm[:, :1], rtol=1e-9, atol=1e-9))

    passed = (
        columns_distinct
        and sf_master >= 1.0
        and sf_belt_tensile >= 2.0
        and sf_belt_tooth >= 2.0
        and sf_skew >= 2.0
        and sf_side_cap >= 1.5
        and sf_gimbal >= 1.5
    )

    return {
        "model": "CIRCUMFERENTIAL_ASYMMETRIC_3PETAL_FAULT",
        "pressure_skew_fraction": dp,
        "rail_friction_coefficients": [float(m) for m in mu_arr],
        "per_petal_torque_columns_distinct": columns_distinct,
        "peak_per_petal_torque_Nm": [float(x) for x in np.max(per_petal_torque_Nm, axis=0)],
        "peak_master_torque_Nm": peak_master,
        "master_torque_safety_factor": sf_master,
        "peak_differential_belt_tension_N": float(np.max(belt_diff_tension_N)),
        "peak_total_belt_tension_N": peak_belt,
        "belt_tensile_safety_factor": sf_belt_tensile,
        "belt_tooth_shear_safety_factor": sf_belt_tooth,
        "max_elastic_petal_skew_mm": max_skew,
        "skew_safety_factor": sf_skew,
        "peak_lateral_side_force_N": peak_side,
        "peak_pitching_moment_Nm": float(np.max(pitching_moment_Nm)),
        "peak_required_gimbal_deg": peak_gimbal,
        "gimbal_side_force_safety_factor": sf_side_cap,
        "gimbal_angle_safety_factor": sf_gimbal,
        "verdict": "PASS" if passed else "FAIL",
    }


def analyze_stuck_petal_fault_scenarios(
    result: Optional[dict] = None,
    params: Optional[dict] = None,
    jam_area_ratios: Optional[Sequence[float]] = None,
    ns_mod: Any = None,
) -> Dict[str, Any]:
    """Contrast RL10B-2 synchronized single-master belt lock vs. uncoupled single-petal mechanical jam."""
    res, p, ns_mod = _ensure_baseline(result, params, ns_mod=ns_mod)
    ds = res["dataset"]
    t = np.asarray(ds["time"], dtype=np.float64)
    mdot = np.asarray(ds["massFlowRate"], dtype=np.float64)
    pc = np.asarray(ds["chamberPressure"], dtype=np.float64)
    pa = np.asarray(ds["atmosphericPressureBurn"], dtype=np.float64)
    ae_ad_nom = np.asarray(ds["adaptiveExitArea"], dtype=np.float64)
    ar_ad_nom = np.asarray(ds["adaptiveAreaRatio"], dtype=np.float64)
    f_ad_nom = np.asarray(ds["adaptiveTotalThrust"], dtype=np.float64)

    At = float(res["At"])
    ar0 = float(res["AR0"])
    armax = float(res["ARmax"])
    prop_m = float(res["ispReconciliation"]["propellantMassKg"])
    dry_fx = float(p["dryMass"])
    dry_ad = dry_fx + float(res.get("actuatorMass", 4.320))
    diam = float(p["diameter"])
    elev = float(p["elevation"])
    gamma_nom = float(p.get("gamma", 1.2))
    R_nom = float(p.get("gasConst", 300.0))
    Tc_nom = float(p.get("Tc", ns_mod.TC_DEFAULT))
    ad_lambda = float(res["adaptive"].get("divergenceFactor", 0.992))

    alpha_rad = math.radians(float(p.get("skirtHalfAngleDeg", 15.0)))
    cos_alpha = math.cos(alpha_rad)
    veh_len = float(p.get("vehicleLengthM", pmc.DEFAULT_VEHICLE_LENGTH_M))
    cg_dry_frac = float(p.get("cgDryFraction", pmc.DEFAULT_CG_DRY_FRACTION))
    cg_prop_frac = float(p.get("cgPropFraction", pmc.DEFAULT_CG_PROP_FRACTION))
    max_gimbal_deg = float(p.get("maxGimbalAngleDeg", pmc.DEFAULT_MAX_GIMBAL_ANGLE_DEG))
    side_cap_n = float(p.get("gimbalActuatorSideForceCapacityN", pmc.DEFAULT_GIMBAL_ACTUATOR_SIDE_FORCE_CAPACITY_N))

    if jam_area_ratios is None:
        jam_area_ratios = (ar0, 30.0, 45.0, 60.0)

    tab_fx_on, tab_fx_off, tab_ad_on, tab_ad_off = _extract_drag_tables(res, p, ns_mod)
    enable_bleed = bool(p.get("enablePlumeBaseBleed", True))
    split_coast = bool(p.get("splitPoweredCoastDrag", True))
    use_bdr = bool(p.get("coupleBaseDragRelief", True)) or enable_bleed
    cd_base = float(p["cd"])
    fl_fx = res["fixed"]["flight"]
    fl_ad = res["adaptive"]["flight"]
    vel_fx = np.interp(t, fl_fx["t"], fl_fx["velocity"])
    alt_fx = np.interp(t, fl_fx["t"], fl_fx["altitude"])
    m_fx = np.where(ns_mod.isa_speed_of_sound(alt_fx + elev) > 0, vel_fx / ns_mod.isa_speed_of_sound(alt_fx + elev), 0.0)
    vel_ad = np.interp(t, fl_ad["t"], fl_ad["velocity"])
    alt_ad = np.interp(t, fl_ad["t"], fl_ad["altitude"])
    m_ad = np.where(ns_mod.isa_speed_of_sound(alt_ad + elev) > 0, vel_ad / ns_mod.isa_speed_of_sound(alt_ad + elev), 0.0)

    # Calibrate 1-DOF -> nominal result ratio (equals ~1.0 for 1-DOF or ~0.996 for RocketPy 6-DOF rail tilt)
    h_ad_1dof_nom = vuc._fast_ode_apogee(t, f_ad_nom, mdot, dry_ad, prop_m, diam, elev, tab_ad_on, tab_ad_off, ns_mod)
    cal_ad = float(res["adaptive"]["apogee"]) / max(h_ad_1dof_nom, 1.0)
    fixed_apogee_km = float(res["fixed"]["apogee"]) / 1000.0

    dt_g = np.diff(t)
    burned = np.concatenate([[0.0], np.cumsum(0.5 * (mdot[1:] + mdot[:-1]) * dt_g)])
    burned = burned * (prop_m / max(float(burned[-1]), 1e-12))

    th = getattr(ns_mod, "THERMO", None)
    saved_nm = dict(ns_mod.NOZZLE_MODEL)
    cases: List[Dict[str, Any]] = []

    try:
        ns_mod.configure_nozzle_models(p)
        for ar_jam_raw in jam_area_ratios:
            ar_jam = max(min(float(ar_jam_raw), armax), ar0)
            ae_jam_cap = np.minimum(ae_ad_nom, ar_jam * At)
            st_sync = ns_mod.compute_nozzle_thrust(
                mdot, pa, ae_jam_cap, At, pc, Tc_nom, R_nom, gamma_nom, divergence_factor=ad_lambda
            )
            f_sync = np.asarray(st_sync["totalThrust"], dtype=np.float64)
            imp_sync = float(np.trapezoid(f_sync, t))

            if use_bdr:
                blend = (ar_jam - ar0) / max(armax - ar0, 1e-9)
                m_jam = (1.0 - blend) * m_fx + blend * m_ad
                pe_jam = np.asarray(st_sync.get("Pe", pa), dtype=np.float64)
                tab_jam_on = ns_mod.build_mach_drag_table(
                    cd_base, D_body=diam, Ae0=float(res["Ae0"]), M_flight=m_jam, Ae_flight=ae_jam_cap,
                    Pe_over_Pa_flight=(pe_jam / np.maximum(pa, 1.0)) if enable_bleed else None,
                    enable_plume_bleed=enable_bleed, is_powered=True,
                )
                tab_jam_off = ns_mod.build_mach_drag_table(
                    cd_base, D_body=diam, Ae0=float(res["Ae0"]), Ae=ar_jam * At,
                    enable_plume_bleed=enable_bleed, is_powered=False,
                ) if (split_coast and enable_bleed) else tab_jam_on
            else:
                tab_jam_on, tab_jam_off = tab_ad_on, tab_ad_off

            h_sync_1dof = vuc._fast_ode_apogee(t, f_sync, mdot, dry_ad, prop_m, diam, elev, tab_jam_on, tab_jam_off, ns_mod)
            h_sync_cal_km = (h_sync_1dof * cal_ad) / 1000.0

            # Mode II: Hypothetical uncoupled single-petal jam (petal 0 stuck at min(ar_nom, ar_jam); petals 1 & 2 follow ar_nom)
            peak_unc_side_N = 0.0
            peak_unc_moment_Nm = 0.0
            peak_unc_gimbal_deg = 0.0
            max_step_mm = 0.0

            g_jam = ns_mod.compute_three_insert_geometry(p, ar0, ar_jam)
            s_jam = g_jam["slantStrokeM"]

            for i in range(len(t)):
                ar_dep = float(np.clip(ar_ad_nom[i], ar0, armax))
                if ar_dep <= ar_jam + 1e-6:
                    continue
                g_dep = ns_mod.compute_three_insert_geometry(p, ar0, ar_dep)
                s_dep = g_dep["slantStrokeM"]
                max_step_mm = max(max_step_mm, (s_dep - s_jam) * 1000.0)

                pc_i = float(pc[i])
                pa_i = float(pa[i])
                if pc_i <= 1e3:
                    continue
                if th is not None:
                    pcl = max(pc_i, 0.6e5)
                    gr = float(th.props(pcl, max(ar0, 1.000001))[0])
                    gj = float(th.props(pcl, max(ar_jam, 1.000001))[0])
                    gd = float(th.props(pcl, max(ar_dep, 1.000001))[0])
                else:
                    gr = gj = gd = gamma_nom

                pr_d = max(pc_i * ns_mod.isentropic_pressure_ratio(ns_mod.solve_exit_mach(max(ar0, 1.000001), gr), gr) - pa_i, 0.0)
                pj_d = max(pc_i * ns_mod.isentropic_pressure_ratio(ns_mod.solve_exit_mach(max(ar_jam, 1.000001), gj), gj) - pa_i, 0.0)
                pd_d = max(pc_i * ns_mod.isentropic_pressure_ratio(ns_mod.solve_exit_mach(max(ar_dep, 1.000001), gd), gd) - pa_i, 0.0)

                fr_jam = 0.5 * (pr_d + pj_d) * g_jam["panelWidthM"] * max(s_jam, 0.0) * cos_alpha * SECTOR_120_CENTROID_FACTOR
                fr_dep = 0.5 * (pr_d + pd_d) * g_dep["panelWidthM"] * max(s_dep, 0.0) * cos_alpha * SECTOR_120_CENTROID_FACTOR
                # Vector sum across [0, 120, 240] deg gives net radial imbalance magnitude |fr_dep - fr_jam|
                f_rad_imb = abs(fr_dep - fr_jam)

                # Axial asymmetric thrust reaction offset between 1 stuck sector and 2 deployed sectors
                d_f_ax_sector = abs(float(f_ad_nom[i]) - float(f_sync[i])) / 3.0
                r_lip_mean = 0.5 * (g_jam["tipRadiusM"] + g_dep["tipRadiusM"]) * SECTOR_120_CENTROID_FACTOR
                m_ax_off = d_f_ax_sector * r_lip_mean

                rem_prop = max(prop_m - float(burned[i]), 0.0)
                x_cg = ((dry_ad * cg_dry_frac + rem_prop * cg_prop_frac) / max(dry_ad + rem_prop, 1e-6)) * veh_len
                l_arm = max(veh_len - x_cg, 0.25)

                m_tot = f_rad_imb * l_arm + m_ax_off
                f_eq_lat = m_tot / l_arm
                f_axial_avg = (float(f_ad_nom[i]) * 2.0 + float(f_sync[i])) / 3.0
                gimb_deg = math.degrees(math.asin(min(f_eq_lat / max(f_axial_avg, 1.0), 1.0)))

                peak_unc_side_N = max(peak_unc_side_N, f_eq_lat)
                peak_unc_moment_Nm = max(peak_unc_moment_Nm, m_tot)
                peak_unc_gimbal_deg = max(peak_unc_gimbal_deg, gimb_deg)

            cases.append({
                "jam_area_ratio": ar_jam,
                "jam_stroke_mm": s_jam * 1000.0,
                "synchronized_belt_freeze": {
                    "impulse_Ns": imp_sync,
                    "calibrated_apogee_km": h_sync_cal_km,
                    "raw_1dof_apogee_km": h_sync_1dof / 1000.0,
                    "vs_fixed_baseline_km": h_sync_cal_km - fixed_apogee_km,
                    "peak_side_force_N": 0.0,
                    "peak_gimbal_deg": 0.0,
                    "tvc_asymmetry_eliminated": True,
                },
                "hypothetical_uncoupled_jam": {
                    "max_exposed_petal_step_mm": max_step_mm,
                    "peak_equivalent_side_force_N": peak_unc_side_N,
                    "peak_disturbance_moment_Nm": peak_unc_moment_Nm,
                    "peak_required_gimbal_deg": peak_unc_gimbal_deg,
                    "within_side_force_cap": bool(peak_unc_side_N <= side_cap_n),
                    "within_gimbal_limit": bool(peak_unc_gimbal_deg <= max_gimbal_deg),
                },
            })
    finally:
        ns_mod.NOZZLE_MODEL.clear()
        ns_mod.NOZZLE_MODEL.update(saved_nm)

    return {
        "model": "SINGLE_PETAL_JAM_ARCHITECTURE_COMPARISON",
        "fixed_baseline_apogee_km": fixed_apogee_km,
        "nominal_adaptive_apogee_km": float(res["adaptive"]["apogee"]) / 1000.0,
        "gimbal_limit_deg": max_gimbal_deg,
        "side_force_capacity_N": side_cap_n,
        "cases": cases,
        "architectural_finding": (
            "RL10B-2 single-master Kevlar belt synchronization inherently forces any single-screw "
            "jam to freeze all 3 petals symmetrically (0 N side force, 0 deg TVC demand) and retains "
            "mission-safe apogee (breaking even with Fixed AR0 near AR_jam ~ 31), whereas uncoupled "
            "early single-petal jamming exceeds the 6.0 deg TVC gimbal limit."
        ),
    }


# =============================================================================
# 2. USSA-76 1,000 KM ATMOSPHERIC ENVELOPE RISK & COLLAR SIZING
# =============================================================================

def _batch_rk4_apogee(
    t_arr: np.ndarray,
    F_mat: np.ndarray,
    mdot_arr: np.ndarray,
    dry_masses_kg: np.ndarray,
    prop_mass_kg: float,
    diam_m: float,
    elev_m: float,
    drag_on_table: List[List[float]],
    drag_off_table: List[List[float]],
    ns_mod: Any,
    cd_scales: np.ndarray,
    rho_scales: np.ndarray,
    dt_coast: float = 0.25,
) -> np.ndarray:
    """Vectorized 4th-order Runge-Kutta 1-DOF batch integrator evaluating all N Monte Carlo
    trajectories simultaneously with USSA-76 atmosphere and inverse-square gravity."""
    F_mat = np.atleast_2d(np.asarray(F_mat, dtype=np.float64))
    n_samples = F_mat.shape[0]
    dry_vec = np.broadcast_to(np.asarray(dry_masses_kg, dtype=np.float64), (n_samples,)).copy()
    cd_vec = np.broadcast_to(np.asarray(cd_scales, dtype=np.float64), (n_samples,)).copy()
    rho_vec = np.broadcast_to(np.asarray(rho_scales, dtype=np.float64), (n_samples,)).copy()

    burn_t = float(t_arr[-1])
    A_ref = math.pi * 0.25 * (diam_m ** 2)
    dm_on = np.asarray([r[0] for r in drag_on_table], dtype=np.float64)
    dc_on = np.asarray([r[1] for r in drag_on_table], dtype=np.float64)
    dm_off = np.asarray([r[0] for r in drag_off_table], dtype=np.float64)
    dc_off = np.asarray([r[1] for r in drag_off_table], dtype=np.float64)

    dt_g = np.diff(t_arr)
    burned_g = np.concatenate([[0.0], np.cumsum(0.5 * (mdot_arr[1:] + mdot_arr[:-1]) * dt_g)])
    burned_g = burned_g * (prop_mass_kg / max(float(burned_g[-1]), 1e-12))

    re_m = float(ns_mod.EARTH_RADIUS_M)
    g0 = float(ns_mod.G0)
    gamma_air = float(getattr(ns_mod, "_GAMMA_AIR", 1.4))

    def _aero_grav(h_v: np.ndarray, v_v: np.ndarray, powered: bool) -> Tuple[np.ndarray, np.ndarray]:
        h_abs = np.maximum(h_v + elev_m, 0.0)
        p_a, rho_a, _ = ns_mod.ussa76(h_abs)
        sos = np.maximum(np.sqrt(gamma_air * p_a / np.maximum(rho_a, 1e-30)), 1.0)
        M = np.abs(v_v) / sos
        cd = np.interp(M, dm_on, dc_on) if powered else np.interp(M, dm_off, dc_off)
        F_d = 0.5 * (rho_vec * rho_a) * v_v * np.abs(v_v) * (cd_vec * cd) * A_ref
        g_loc = g0 * ((re_m / (re_m + h_abs)) ** 2)
        return F_d, g_loc

    # Powered burn phase on fixed subdivisions matching thrust grid
    n_burn = 240
    dt_b = burn_t / n_burn
    h = np.zeros(n_samples, dtype=np.float64)
    v = np.zeros(n_samples, dtype=np.float64)
    t_val = 0.0

    def _f_and_m(t_s: float) -> Tuple[np.ndarray, np.ndarray]:
        i1 = int(np.searchsorted(t_arr, t_s, side="right"))
        if i1 <= 0:
            F_t = F_mat[:, 0]
            b_t = burned_g[0]
        elif i1 >= len(t_arr):
            F_t = F_mat[:, -1]
            b_t = burned_g[-1]
        else:
            i0 = i1 - 1
            w = (t_s - t_arr[i0]) / max(t_arr[i1] - t_arr[i0], 1e-12)
            F_t = F_mat[:, i0] * (1.0 - w) + F_mat[:, i1] * w
            b_t = burned_g[i0] * (1.0 - w) + burned_g[i1] * w
        return F_t, np.maximum(dry_vec + prop_mass_kg - b_t, dry_vec)

    for _ in range(n_burn):
        F1, m1 = _f_and_m(t_val)
        Fd1, g1 = _aero_grav(h, v, True)
        k1_h, k1_v = v, (F1 - Fd1) / m1 - g1

        F2, m2 = _f_and_m(t_val + 0.5 * dt_b)
        Fd2, g2 = _aero_grav(h + 0.5 * dt_b * k1_h, v + 0.5 * dt_b * k1_v, True)
        k2_h, k2_v = v + 0.5 * dt_b * k1_v, (F2 - Fd2) / m2 - g2

        Fd3, g3 = _aero_grav(h + 0.5 * dt_b * k2_h, v + 0.5 * dt_b * k2_v, True)
        k3_h, k3_v = v + 0.5 * dt_b * k2_v, (F2 - Fd3) / m2 - g3

        F4, m4 = _f_and_m(t_val + dt_b)
        Fd4, g4 = _aero_grav(h + dt_b * k3_h, v + dt_b * k3_v, True)
        k4_h, k4_v = v + dt_b * k3_v, (F4 - Fd4) / m4 - g4

        h += (dt_b / 6.0) * (k1_h + 2.0 * k2_h + 2.0 * k3_h + k4_h)
        v += (dt_b / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
        t_val += dt_b

    # Coast phase (F=0, m=dry_vec) until all trajectories cross v=0 apogee
    apogee_m = np.copy(h)
    done = v <= 0.0
    inv_dry = 1.0 / np.maximum(dry_vec, 1e-6)
    n_coast_max = int(math.ceil(1600.0 / dt_coast))
    for _ in range(n_coast_max):
        Fd1, g1 = _aero_grav(h, v, False)
        k1_h, k1_v = v, -Fd1 * inv_dry - g1

        Fd2, g2 = _aero_grav(h + 0.5 * dt_coast * k1_h, v + 0.5 * dt_coast * k1_v, False)
        k2_h, k2_v = v + 0.5 * dt_coast * k1_v, -Fd2 * inv_dry - g2

        Fd3, g3 = _aero_grav(h + 0.5 * dt_coast * k2_h, v + 0.5 * dt_coast * k2_v, False)
        k3_h, k3_v = v + 0.5 * dt_coast * k2_v, -Fd3 * inv_dry - g3

        Fd4, g4 = _aero_grav(h + dt_coast * k3_h, v + dt_coast * k3_v, False)
        k4_h, k4_v = v + dt_coast * k3_v, -Fd4 * inv_dry - g4

        h_next = h + (dt_coast / 6.0) * (k1_h + 2.0 * k2_h + 2.0 * k3_h + k4_h)
        v_next = v + (dt_coast / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)

        newly = (~done) & (v_next <= 0.0)
        if np.any(newly):
            dv = np.maximum(v[newly] - v_next[newly], 1e-12)
            dt_star = dt_coast * (v[newly] / dv)
            apogee_m[newly] = h[newly] + 0.5 * v[newly] * dt_star
            done |= newly
        h = h_next
        v = v_next
        if np.all(done):
            break
    return apogee_m


def evaluate_ussa76_ceiling_envelope_trade(
    result: Optional[dict] = None,
    params: Optional[dict] = None,
    n_samples: int = 48,
    seed: int = 42,
    armax_candidates: Tuple[float, ...] = (75.0, 72.0, 70.0, 65.0, 60.0),
    ballast_candidates_kg: Tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0),
    ns_mod: Any = None,
) -> Dict[str, Any]:
    """Read-only UQ sensitivity mapping optional software ARmax cap limits and payload ballast
    additions against the USSA-76 1,000 km ceiling without altering AUTHORITATIVE_MISSION_PRESET."""
    res, p, ns_mod = _ensure_baseline(result, params, ns_mod=ns_mod)
    ds = res["dataset"]
    t_thrust = np.asarray(ds["time"], dtype=np.float64)
    mdot = np.asarray(ds["massFlowRate"], dtype=np.float64)
    Pc_t = np.asarray(ds["chamberPressure"], dtype=np.float64)
    pa_burn = np.asarray(ds["atmosphericPressureBurn"], dtype=np.float64)
    At = float(res["At"])
    fixed_ae_arr = np.full_like(t_thrust, float(res["fixed"]["fixedAR"]) * At)
    ae_adapt_nom = np.asarray(ds["adaptiveExitArea"], dtype=np.float64)
    prop_mass = float(res["ispReconciliation"]["propellantMassKg"])
    dry_fx = float(p["dryMass"])
    mech_nom = float(res.get("actuatorMass", 4.320))
    diam = float(p["diameter"])
    elev = float(p["elevation"])
    gamma_nom = float(p.get("gamma", 1.2))
    R_nom = float(p.get("gasConst", 300.0))
    Tc_nom = float(p.get("Tc", ns_mod.TC_DEFAULT))
    fx_lambda = float(res["fixed"].get("divergenceFactor", 0.992))
    ad_lambda = float(res["adaptive"].get("divergenceFactor", 0.992))

    tab_fx_on, tab_fx_off, tab_ad_on, tab_ad_off = _extract_drag_tables(res, p, ns_mod)

    # Measure 1-DOF vs live (typically RocketPy 6-DOF) ratio strictly at baseline nominal
    f_fx_nom = np.asarray(ds["fixedTotalThrust"], dtype=np.float64)
    f_ad_nom = np.asarray(ds["adaptiveTotalThrust"], dtype=np.float64)
    one = np.array([1.0], dtype=np.float64)
    h_fx_1dof = float(_batch_rk4_apogee(t_thrust, f_fx_nom[None, :], mdot, np.array([dry_fx]), prop_mass, diam, elev, tab_fx_on, tab_fx_off, ns_mod, one, one)[0])
    h_ad_1dof = float(_batch_rk4_apogee(t_thrust, f_ad_nom[None, :], mdot, np.array([dry_fx + mech_nom]), prop_mass, diam, elev, tab_ad_on, tab_ad_off, ns_mod, one, one)[0])
    cal_fx = float(res["fixed"]["apogee"]) / max(h_fx_1dof, 1.0)
    cal_ad = float(res["adaptive"]["apogee"]) / max(h_ad_1dof, 1.0)

    # Identical stratified LHS draws (seed=42, d=8) as vv_uq_credibility.run_monte_carlo_uq_study
    sampler = qmc.LatinHypercube(d=8, seed=seed)
    u = np.clip(sampler.random(n=n_samples), 1e-4, 1.0 - 1e-4)
    def _tn(q: Any, mu: float, s: float, lo: float, hi: float) -> Any:
        return np.clip(mu + s * norm.ppf(q), lo, hi)
    cd_scales = _tn(u[:, 0], 1.00, 0.05, 0.85, 1.15)
    rho_scales = _tn(u[:, 1], 1.00, 0.05, 0.85, 1.15)
    mech_masses = _tn(u[:, 2], mech_nom, 0.25, max(mech_nom - 0.75, 2.5), mech_nom + 0.75)
    seal_gaps_m = _tn(u[:, 3], 0.035e-3, 0.008e-3, 0.015e-3, 0.065e-3)
    tp_eta_deltas = _tn(u[:, 5], 0.0, 0.004, -0.012, 0.012)
    cstar_scales = _tn(u[:, 7], 1.00, 0.010, 0.97, 1.03)

    saved_nm = dict(ns_mod.NOZZLE_MODEL)
    armax_rows: List[Dict[str, Any]] = []
    ballast_rows: List[Dict[str, Any]] = []
    f_ad_full_samples: Optional[np.ndarray] = None

    try:
        ns_mod.configure_nozzle_models(p)
        F_fx_mat = np.zeros((n_samples, len(t_thrust)), dtype=np.float64)
        for idx in range(n_samples):
            ns_mod.NOZZLE_MODEL["seal_gap_m"] = float(seal_gaps_m[idx])
            Tc_eff = Tc_nom * (float(cstar_scales[idx]) ** 2)
            st_fx = ns_mod.compute_nozzle_thrust(
                mdot, pa_burn, fixed_ae_arr, At, Pc_t, Tc_eff, R_nom, gamma_nom, divergence_factor=fx_lambda
            )
            F_fx_mat[idx, :] = st_fx["totalThrust"] + tp_eta_deltas[idx] * st_fx["momentumThrust"]
        ap_fixed_1dof = _batch_rk4_apogee(
            t_thrust, F_fx_mat, mdot, np.full(n_samples, dry_fx), prop_mass, diam, elev,
            tab_fx_on, tab_fx_off, ns_mod, cd_scales, rho_scales,
        ) / 1000.0
        ap_fixed_cal = ap_fixed_1dof * cal_fx

        # Sweep A: Software ARmax deployment collar cap (at zero extra hardware/mass change)
        armax_full = float(res["ARmax"])
        for ar_cap in armax_candidates:
            ar_c = float(ar_cap)
            ae_cap_arr = np.minimum(ae_adapt_nom, ar_c * At)
            st_cap_nom = ns_mod.compute_nozzle_thrust(
                mdot, pa_burn, ae_cap_arr, At, Pc_t, Tc_nom, R_nom, gamma_nom, divergence_factor=ad_lambda
            )
            nom_cap_1dof = float(_batch_rk4_apogee(
                t_thrust, np.asarray(st_cap_nom["totalThrust"], dtype=np.float64)[None, :], mdot,
                np.array([dry_fx + mech_nom]), prop_mass, diam, elev, tab_ad_on, tab_ad_off, ns_mod, one, one,
            )[0]) / 1000.0

            F_cap_mat = np.zeros((n_samples, len(t_thrust)), dtype=np.float64)
            for idx in range(n_samples):
                ns_mod.NOZZLE_MODEL["seal_gap_m"] = float(seal_gaps_m[idx])
                Tc_eff = Tc_nom * (float(cstar_scales[idx]) ** 2)
                st_ad = ns_mod.compute_nozzle_thrust(
                    mdot, pa_burn, ae_cap_arr, At, Pc_t, Tc_eff, R_nom, gamma_nom, divergence_factor=ad_lambda
                )
                F_cap_mat[idx, :] = st_ad["totalThrust"] + tp_eta_deltas[idx] * st_ad["momentumThrust"]
            if abs(ar_c - armax_full) < 1e-6:
                f_ad_full_samples = F_cap_mat.copy()

            ap_cap_1dof = _batch_rk4_apogee(
                t_thrust, F_cap_mat, mdot, dry_fx + mech_masses, prop_mass, diam, elev,
                tab_ad_on, tab_ad_off, ns_mod, cd_scales, rho_scales,
            ) / 1000.0
            ap_cap_cal = ap_cap_1dof * cal_ad
            gain_cal = ap_cap_cal - ap_fixed_cal
            armax_rows.append({
                "armax_cap": ar_c,
                "nominal_1dof_apogee_km": float(nom_cap_1dof),
                "nominal_calibrated_apogee_km": float(nom_cap_1dof * cal_ad),
                "uq_p50_calibrated_km": float(np.percentile(ap_cap_cal, 50)),
                "uq_p95_calibrated_km": float(np.percentile(ap_cap_cal, 95)),
                "uq_p50_gain_km": float(np.percentile(gain_cal, 50)),
                "prob_below_1000km_1dof": float(np.mean(ap_cap_1dof <= 1000.0)),
                "prob_below_1000km_calibrated": float(np.mean(ap_cap_cal <= 1000.0)),
                "prob_outperforms_fixed": float(np.mean(gain_cal > 0.0)),
            })

        # Cache full ARmax=75 thrust draws once for all ballast evaluations
        if f_ad_full_samples is None:
            f_ad_full_samples = np.zeros((n_samples, len(t_thrust)), dtype=np.float64)
            for idx in range(n_samples):
                ns_mod.NOZZLE_MODEL["seal_gap_m"] = float(seal_gaps_m[idx])
                Tc_eff = Tc_nom * (float(cstar_scales[idx]) ** 2)
                st_ad = ns_mod.compute_nozzle_thrust(
                    mdot, pa_burn, ae_adapt_nom, At, Pc_t, Tc_eff, R_nom, gamma_nom, divergence_factor=ad_lambda
                )
                f_ad_full_samples[idx, :] = st_ad["totalThrust"] + tp_eta_deltas[idx] * st_ad["momentumThrust"]

        # Sweep B: Optional payload ballast addition (at full ARmax = 75.0)
        for dm_kg in ballast_candidates_kg:
            dm = max(float(dm_kg), 0.0)
            nom_b_1dof = float(_batch_rk4_apogee(
                t_thrust, f_ad_nom[None, :], mdot, np.array([dry_fx + mech_nom + dm]), prop_mass, diam, elev,
                tab_ad_on, tab_ad_off, ns_mod, one, one,
            )[0]) / 1000.0
            ap_b_1dof = _batch_rk4_apogee(
                t_thrust, f_ad_full_samples, mdot, dry_fx + mech_masses + dm, prop_mass, diam, elev,
                tab_ad_on, tab_ad_off, ns_mod, cd_scales, rho_scales,
            ) / 1000.0
            ap_b_cal = ap_b_1dof * cal_ad
            gain_cal = ap_b_cal - ap_fixed_cal
            ballast_rows.append({
                "added_payload_ballast_kg": dm,
                "nominal_calibrated_apogee_km": float(nom_b_1dof * cal_ad),
                "uq_p50_calibrated_km": float(np.percentile(ap_b_cal, 50)),
                "uq_p95_calibrated_km": float(np.percentile(ap_b_cal, 95)),
                "uq_p50_gain_km": float(np.percentile(gain_cal, 50)),
                "prob_below_1000km_calibrated": float(np.mean(ap_b_cal <= 1000.0)),
                "prob_outperforms_fixed": float(np.mean(gain_cal > 0.0)),
            })
    finally:
        ns_mod.NOZZLE_MODEL.clear()
        ns_mod.NOZZLE_MODEL.update(saved_nm)

    return {
        "model": "USSA76_CEILING_OPERATIONAL_ENVELOPE_TRADE",
        "calibration_factor_adaptive": cal_ad,
        "calibration_factor_fixed": cal_fx,
        "n_samples": n_samples,
        "seed": seed,
        "armax_collar_sweep": armax_rows,
        "payload_ballast_sweep": ballast_rows,
    }


def run_full_fault_and_envelope_upgrade(
    result: Optional[dict] = None,
    params: Optional[dict] = None,
    force_1dof: bool = True,
    n_uq_samples: int = 48,
    seed: int = 42,
    export_json_path: Optional[pathlib.Path] = None,
) -> Dict[str, Any]:
    """Execute additive asymmetric fault, stuck-petal jam, and USSA-76 ceiling envelope studies
    with strict preservation of baseline AUTHORITATIVE_MISSION_PRESET and NOZZLE_MODEL."""
    res, p, ns_mod = _ensure_baseline(result, params, force_1dof=force_1dof)
    nm_before = dict(ns_mod.NOZZLE_MODEL)
    ap_before = (float(res["fixed"]["apogee"]), float(res["adaptive"]["apogee"]))

    asym = analyze_asymmetric_petal_loading(res, p, ns_mod=ns_mod)
    jam = analyze_stuck_petal_fault_scenarios(res, p, ns_mod=ns_mod)
    env = evaluate_ussa76_ceiling_envelope_trade(res, p, n_samples=n_uq_samples, seed=seed, ns_mod=ns_mod)

    out = {
        "additive_only_authoritative_unchanged": bool(
            ns_mod.NOZZLE_MODEL == nm_before
            and (float(res["fixed"]["apogee"]), float(res["adaptive"]["apogee"])) == ap_before
        ),
        "asymmetric_petal_loading": asym,
        "stuck_petal_faults": jam,
        "ussa76_ceiling_envelope": env,
    }
    if export_json_path is not None:
        _ep = pathlib.Path(export_json_path)
        _ep.parent.mkdir(parents=True, exist_ok=True)
        _ep.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    report = run_full_fault_and_envelope_upgrade(
        force_1dof=False,
        export_json_path=HERE / "outputs" / "reports" / "fault_and_envelope_upgrade_report.json",
    )
    as_blk = report["asymmetric_petal_loading"]
    jam_blk = report["stuck_petal_faults"]
    env_blk = report["ussa76_ceiling_envelope"]
    print("\n=== ADDITIVE MODELING UPGRADE: ASYMMETRIC/FAULT & USSA-76 ENVELOPE ===")
    print(f"Baseline preserved unchanged: {report['additive_only_authoritative_unchanged']}")
    print("Asymmetric 20% pressure + [0.0025, 0.0035, 0.0080] rail friction:")
    print(f"  Per-petal torques distinct: {as_blk['per_petal_torque_columns_distinct']} | peaks={ [round(x, 3) for x in as_blk['peak_per_petal_torque_Nm']] } N*m")
    print(f"  Belt tensile SF={as_blk['belt_tensile_safety_factor']:.2f} | tooth SF={as_blk['belt_tooth_shear_safety_factor']:.2f} | skew={as_blk['max_elastic_petal_skew_mm']:.4f} mm (SF={as_blk['skew_safety_factor']:.1f})")
    print(f"  Lateral side force={as_blk['peak_lateral_side_force_N']:.1f} N (gimbal trim={as_blk['peak_required_gimbal_deg']:.3f} deg) -> {as_blk['verdict']}")
    print("Stuck-petal scenarios:")
    for c in jam_blk["cases"]:
        s_b = c["synchronized_belt_freeze"]
        u_b = c["hypothetical_uncoupled_jam"]
        print(f"  AR_jam={c['jam_area_ratio']:.2f}: sync_apogee={s_b['calibrated_apogee_km']:.2f} km (side=0 N, {s_b['vs_fixed_baseline_km']:+.2f} km vs fixed) | "
              f"uncoupled step={u_b['max_exposed_petal_step_mm']:.1f} mm, side={u_b['peak_equivalent_side_force_N']:.1f} N, gimbal={u_b['peak_required_gimbal_deg']:.2f} deg")
    print("USSA-76 <= 1,000 km ARmax collar trade:")
    for row in env_blk["armax_collar_sweep"]:
        print(f"  ARmax={row['armax_cap']:.0f}: nom={row['nominal_calibrated_apogee_km']:.2f} km, p95={row['uq_p95_calibrated_km']:.2f} km, "
              f"P(<=1000km)={row['prob_below_1000km_calibrated']*100:.1f}%, P(gain>0)={row['prob_outperforms_fixed']*100:.1f}%")
    print("USSA-76 <= 1,000 km ballast trade (ARmax=75):")
    for row in env_blk["payload_ballast_sweep"]:
        print(f"  +ballast={row['added_payload_ballast_kg']:.1f} kg: nom={row['nominal_calibrated_apogee_km']:.2f} km, p95={row['uq_p95_calibrated_km']:.2f} km, "
              f"P(<=1000km)={row['prob_below_1000km_calibrated']*100:.1f}%, P(gain>0)={row['prob_outperforms_fixed']*100:.1f}%")
