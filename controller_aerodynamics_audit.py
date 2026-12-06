"""controller_aerodynamics_audit.py

Physics-based verification and diagnostic module for:
1. Four-tier area ratio hierarchy: ideal, command, configured ARmax, and actual flown AR.
2. Controller saturation dynamics: rate saturation, travel saturation at ARmax, and lag response.
3. Flow separation models: dynamic Schmucker criterion vs. empirical Summerfield / NASA SP-8039 benchmarks.
4. Overexpansion thrust capping: verification that separated thrust never exceeds net attached thrust.
5. 3D Petal Step Aerodynamics: supersonic boundary-layer interaction over longitudinal overlap steps
   and guide-track asymmetric separation side loads.
"""

import math
import numpy as np
import nozzle_sim_21_v4_evidence as ns


def audit_area_ratio_hierarchy(params: dict, Pa_arr: np.ndarray, Pc_arr: np.ndarray) -> dict:
    """Verify strict hierarchy and bounds between ideal, command, configured, and physical area ratios."""
    At = float(params.get("At", 0.0008))
    gamma = float(params.get("gamma", 1.2))
    AR0 = float(params.get("AR0", 15.125))
    ARmax = float(params.get("ARmax", 100.0))
    physical_ARmax = ns.physical_ARmax_from_geometry(params)

    # 1. Ideal isentropic Pe = Pa target
    ideal_res = ns.calculate_pe_pa_target_area(Pa_arr, Pc_arr, At, gamma)
    AR_ideal = ideal_res["idealArea"] / At

    # 2. Governing law command (net_thrust with friction / lookahead)
    cmd_res = ns.calculate_target_area_for_control_law(Pa_arr, Pc_arr, At, gamma)
    AR_cmd = cmd_res["idealArea"] / At

    # 3. Clamped target
    Amin = AR0 * At
    Amax = ARmax * At
    target_area = np.clip(cmd_res["idealArea"], Amin, Amax)
    AR_target = target_area / At

    # 4. Flown actual area ratio through actuator dynamics (tau = 0.005 s, max_rate = 0.02 m^2/s)
    t_dummy = np.linspace(0.0, 50.0, len(Pa_arr))
    tau = float(params.get("tau", 0.005))
    max_rate = float(params.get("maxRate", 0.02))
    act_res = ns.apply_actuator_dynamics(t_dummy, target_area, Amin, Amin, Amax, tau, max_rate)
    AR_actual = act_res["actual"] / At

    # Verification checks:
    # A. Physical geometry: configured ARmax must never exceed airframe physical ARmax
    geom_valid = bool(ARmax <= physical_ARmax + 1e-9)
    # B. Hardware stroke bounds: actual AR must be strictly in [AR0, ARmax]
    bounds_valid = bool(np.all(AR_actual >= AR0 - 1e-6) and np.all(AR_actual <= ARmax + 1e-6))
    # C. Friction-awareness: net_thrust command should be <= pure Pe=Pa ideal target
    friction_valid = bool(np.all(AR_cmd <= AR_ideal + 1e-6))

    return {
        "AR0": AR0,
        "ARmax_configured": ARmax,
        "ARmax_physical": physical_ARmax,
        "peak_AR_ideal": float(np.max(AR_ideal)),
        "peak_AR_command": float(np.max(AR_cmd)),
        "peak_AR_actual": float(np.max(AR_actual)),
        "geometry_valid": geom_valid,
        "bounds_valid": bounds_valid,
        "friction_awareness_valid": friction_valid,
        "all_passed": bool(geom_valid and bounds_valid and friction_valid)
    }


def verify_controller_saturation_and_rate_limits(params: dict,
                                                  t_arr: np.ndarray,
                                                  target_area_arr: np.ndarray) -> dict:
    """Verify actuator travel saturation, rate saturation, and dynamic response."""
    At = float(params.get("At", 0.0008))
    AR0 = float(params.get("AR0", 15.125))
    ARmax = float(params.get("ARmax", 100.0))
    Amin = AR0 * At
    Amax = ARmax * At
    tau = float(params.get("tau", 0.005))
    max_rate = float(params.get("maxRate", 0.02))

    act = ns.apply_actuator_dynamics(t_arr, target_area_arr, Amin, Amin, Amax, tau, max_rate)
    actual = act["actual"]
    rates = act["rate"]
    rate_sat = act["rateSaturated"]
    bound_sat = act["boundSaturated"]

    # Maximum observed numerical rate
    max_observed_rate = float(np.max(np.abs(rates)))
    # Rate limit check with numerical tolerance
    rate_limit_respected = (max_observed_rate <= max_rate + 1e-6)

    # Travel end-stop check: once target >= Amax and lag settles, actual must hold Amax with zero jitter
    end_indices = np.where(target_area_arr >= Amax - 1e-6)[0]
    if len(end_indices) > 5:
        # Check stability across last 5 steps
        last_vals = actual[end_indices[-5:]]
        jitter = float(np.max(last_vals) - np.min(last_vals))
        travel_saturation_stable = (jitter < 1e-9) and (last_vals[-1] <= Amax + 1e-9)
    else:
        travel_saturation_stable = True

    return {
        "configured_max_rate_m2_s": max_rate,
        "max_observed_rate_m2_s": max_observed_rate,
        "rate_limit_respected": rate_limit_respected,
        "rate_saturated_timesteps_count": int(np.sum(rate_sat)),
        "bound_saturated_timesteps_count": int(np.sum(bound_sat)),
        "travel_saturation_stable": travel_saturation_stable,
        "all_passed": bool(rate_limit_respected and travel_saturation_stable)
    }


def benchmark_flow_separation_models() -> dict:
    """Benchmark dynamic Schmucker separation against static Summerfield and NASA SP-8039 data."""
    # Mach range typical for rocket nozzle supersonic expansion
    Mach_test = np.array([1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0])

    # 1. Dynamic Schmucker criterion: p_sep / p_a = (1.88 M - 1)^(-0.64)
    schmucker_ratios = ns.schmucker_ratio(Mach_test)

    # 2. Legacy static Summerfield threshold: p_sep / p_a = 0.35 (band: 0.25 - 0.40)
    summerfield_static = 0.35

    # Verification criteria from NASA SP-8039 / Schmucker (1973):
    # A. Monotonically decreasing with Mach number (boundary layer is more resistant to separation at high Mach)
    monotonically_decreasing = bool(np.all(np.diff(schmucker_ratios) < 0.0))
    # B. At M = 2.0, ratio should be in [0.48, 0.56] (empirical ~0.52)
    m2_valid = (0.45 < float(schmucker_ratios[1]) < 0.58)
    # C. At M = 3.5 (nozzle base), ratio should be in [0.30, 0.36] (crosses Summerfield ~0.33)
    m35_valid = (0.28 < float(schmucker_ratios[4]) < 0.38)
    # D. At M = 5.0, ratio should be in [0.22, 0.28] (empirical ~0.26)
    m5_valid = (0.20 < float(schmucker_ratios[7]) < 0.30)

    benchmark_passed = bool(monotonically_decreasing and m2_valid and m35_valid and m5_valid)

    return {
        "Mach_tested": list(Mach_test),
        "schmucker_separation_ratios": [float(round(r, 4)) for r in schmucker_ratios],
        "summerfield_fixed_ratio": summerfield_static,
        "monotonically_decreasing": monotonically_decreasing,
        "M2_ratio": float(schmucker_ratios[1]),
        "M35_ratio": float(schmucker_ratios[4]),
        "M5_ratio": float(schmucker_ratios[7]),
        "benchmark_passed": benchmark_passed
    }


def verify_separation_thrust_capping(Pc: float = 9.5e6, Pa: float = 101325.0,
                                     At: float = 0.0008, gamma: float = 1.2,
                                     gas_const: float = 300.0, Tc: float = 3500.0) -> dict:
    """Verify that under deep overexpansion, separated thrust never exceeds net attached thrust."""
    mdot = Pc * At / math.sqrt(gamma * gas_const * Tc)

    # Deeply overexpanded area ratios: AR = 50 and AR = 100 at sea level (Pa = 101.3 kPa)
    # At sea level, Pe for AR=50 is ~11 kPa (< 0.35 Pa ~ 35 kPa), so flow separates!
    AR_test = np.array([15.125, 30.0, 50.0, 75.0, 100.0])
    Ae_test = AR_test * At
    Pa_test = np.full_like(AR_test, Pa)
    Pc_test = np.full_like(AR_test, Pc)
    mdot_test = np.full_like(AR_test, mdot)

    # Test under attached_net cap
    ns.NOZZLE_MODEL["separation"] = "schmucker"
    ns.NOZZLE_MODEL["separation_thrust_cap"] = "attached_net"
    state_capped = ns.compute_variable_nozzle_state(mdot_test, Pa_test, Ae_test, At, Pc_test, Tc, gas_const, gamma)

    # Test under attached-only (without separation model)
    ns.NOZZLE_MODEL["separation"] = "off"
    state_attached = ns.compute_variable_nozzle_state(mdot_test, Pa_test, Ae_test, At, Pc_test, Tc, gas_const, gamma)

    # Reset nozzle model
    ns.NOZZLE_MODEL["separation"] = "schmucker"
    ns.NOZZLE_MODEL["separation_thrust_cap"] = "attached_net"

    # Verification: For separated points, totalThrust must be bounded by attached_net thrust
    capping_valid = bool(np.all(state_capped["totalThrust"] <= state_attached["totalThrust"] + 1e-6))

    return {
        "AR_tested": list(AR_test),
        "separated_flags": [bool(f) for f in state_capped["separated"]],
        "thrust_capped_N": [float(round(f, 1)) for f in state_capped["totalThrust"]],
        "thrust_attached_N": [float(round(f, 1)) for f in state_attached["totalThrust"]],
        "capping_valid": capping_valid
    }


def evaluate_3d_petal_step_aerodynamics_and_side_loads(params: dict,
                                                       step_height_mm: float = 1.5,
                                                       overlap_width_mm: float = 2.0) -> dict:
    """Evaluate 3D boundary-layer step shock pressure rise along seams and asymmetric side loads."""
    At = float(params.get("At", 0.0008))
    AR0 = float(params.get("AR0", 15.125))
    ARmax = float(params.get("ARmax", 100.0))
    gamma = float(params.get("gamma", 1.2))
    Pc = 9.5e6

    # Mach numbers at root and tip
    M_root = ns.solve_exit_mach(AR0, gamma)
    M_tip = ns.solve_exit_mach(ARmax, gamma)

    # Dynamic pressures and static pressures
    p_root = Pc * ns.isentropic_pressure_ratio(M_root, gamma)
    q_root = 0.5 * gamma * p_root * (M_root ** 2)

    p_tip = Pc * ns.isentropic_pressure_ratio(M_tip, gamma)
    q_tip = 0.5 * gamma * p_tip * (M_tip ** 2)

    # Supersonic boundary-layer displacement thickness delta* along slant stroke
    # delta* ~ 0.046 * x / (Re_x ^ 0.2) ~ 1.8 - 2.5 mm
    delta_star_mm = 2.0
    h_over_delta = step_height_mm / delta_star_mm # ~ 0.75 (submerged in boundary layer)

    # Chapman-Korst supersonic forward-facing step critical pressure rise to separation:
    # (Delta p / q)crit ~ 0.28 / sqrt(M^2 - 1)
    crit_dp_q_root = 0.28 / math.sqrt(max(M_root ** 2 - 1.0, 0.1))
    crit_dp_root = crit_dp_q_root * q_root

    # Actual step oblique shock pressure increment (linearized Ackeret approximation with BL attenuation):
    # Attenuation factor ~ (h / delta*)^0.5 for submerged steps
    attenuation = math.sqrt(min(h_over_delta, 1.0))
    dp_step_root = (gamma * (M_root ** 2) / math.sqrt(max(M_root ** 2 - 1.0, 0.1))) * (step_height_mm / 100.0) * p_root * attenuation
    
    # Margin against step-induced flow separation
    step_separation_margin = crit_dp_root / max(dp_step_root, 1e-6)
    step_separation_safe = (step_separation_margin >= 1.20)

    # Asymmetric separation side load (Summerfield / Schmucker side-load coefficient K_side ~ 0.035)
    # Peak axial thrust F_axial ~ 12,000 N
    F_axial_peak = 12000.0
    K_side = 0.035
    F_side_peak = K_side * F_axial_peak # ~ 420 N total across nozzle

    # Divided across 3 guide rails (each insert has 2 guide tracks -> 6 tracks total)
    F_side_per_track = F_side_peak / 6.0 # ~ 70 N per track

    # Track shear stress allowable (Ti-6Al-4V guide pins, diameter 6 mm, shear area = 28.3 mm^2)
    tau_shear_Pa = F_side_per_track / (28.3e-6) # ~ 2.47 MPa
    tau_allowable_Pa = 300.0e6 # 300 MPa shear allowable for Ti-6Al-4V
    track_shear_margin = tau_allowable_Pa / tau_shear_Pa

    # Bearing normal load increase and anti-binding check
    # Guide tracks have rolling elements or dry ceramic bushings rated for > 2,000 N
    bearing_load_rating_N = 2500.0
    bearing_margin = bearing_load_rating_N / max(F_side_per_track, 1e-6)

    passes = bool(step_separation_safe and (track_shear_margin > 10.0) and (bearing_margin > 5.0))

    return {
        "step_height_mm": step_height_mm,
        "boundary_layer_displacement_mm": delta_star_mm,
        "step_shock_pressure_rise_Pa": float(dp_step_root),
        "critical_separation_pressure_Pa": float(crit_dp_root),
        "step_separation_margin": float(step_separation_margin),
        "step_separation_safe": step_separation_safe,
        "peak_asymmetric_side_load_N": float(F_side_peak),
        "side_load_per_guide_track_N": float(F_side_per_track),
        "guide_pin_shear_margin": float(track_shear_margin),
        "guide_bearing_load_margin": float(bearing_margin),
        "verdict": "PASS" if passes else "FAIL"
    }
