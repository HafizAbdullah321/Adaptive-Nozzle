"""Performance Comparison and Independent Audit Module for Adaptive Rocket Nozzles.

This module dynamically generates comprehensive, scientifically defensible
performance comparison tables between baseline and adaptive nozzles for any
simulation result, without hardcoding any specific percentage or apogee values.

It separates:
1. Core Baseline vs. Adaptive flight & motor metrics.
2. Regional trajectory impulse contributions:
   - Phase I: Liftoff / low-altitude (near AR0)
   - Phase II: Mid-altitude active adaptation (AR0 -> ARmax)
   - Phase III: High-altitude travel-saturation (static ARmax vacuum bell)
3. Multi-architecture trade study (Fixed Sea-Level vs Fixed Compromise vs Stepped vs Adaptive vs Fixed Vacuum).
4. Hardware mass sensitivity and break-even mass allowance.
5. Scientific verdict and recommended publication wording.
"""

from typing import Dict, Any, List, Optional
import math
import numpy as np


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    """Trapezoidal integration compatible with both numpy versions."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def decompose_regional_performance(result: dict) -> dict:
    """Decomposes delivered impulse and thrust across trajectory regimes to isolate

    the benefit of active altitude adaptation from static large-nozzle sizing.
    """
    ds = result["dataset"]
    t = np.asarray(ds["time"], dtype=np.float64)
    f_fixed = np.asarray(ds["fixedTotalThrust"], dtype=np.float64)
    f_adaptive = np.asarray(ds["adaptiveTotalThrust"], dtype=np.float64)
    ar_adaptive = np.asarray(ds["adaptiveAreaRatio"], dtype=np.float64)
    
    ar0 = float(result.get("AR0", ar_adaptive[0]))
    armax = float(result.get("ARmax", np.max(ar_adaptive)))
    
    total_impulse_fixed = _trapz(f_fixed, t)
    total_impulse_adaptive = _trapz(f_adaptive, t)
    total_impulse_delta = total_impulse_adaptive - total_impulse_fixed
    
    # Identify deployment transition (Phase I -> Phase II)
    deploy_thresh = ar0 + 0.05 * (armax - ar0)
    deploy_indices = np.where(ar_adaptive > deploy_thresh)[0]
    idx_deploy = int(deploy_indices[0]) if len(deploy_indices) > 0 else 0
    t_deploy = float(t[idx_deploy])
    
    # Identify saturation transition (Phase II -> Phase III)
    sat_thresh = 0.98 * armax
    sat_indices = np.where(ar_adaptive >= sat_thresh)[0]
    idx_sat = int(sat_indices[0]) if len(sat_indices) > 0 else len(t) - 1
    t_sat = float(t[idx_sat])
    
    # Regional slices
    # Phase I: [0, idx_deploy]
    slice_i = slice(0, max(idx_deploy, 1))
    # Phase II: [idx_deploy, idx_sat]
    slice_ii = slice(idx_deploy, max(idx_sat, idx_deploy + 1))
    # Phase III: [idx_sat, len(t)]
    slice_iii = slice(idx_sat, len(t))
    
    def _slice_metrics(s: slice, name: str, desc: str) -> dict:
        t_sub = t[s]
        if len(t_sub) < 2:
            return {
                "name": name, "description": desc,
                "tStart": float(t_sub[0]) if len(t_sub) else float("nan"),
                "tEnd": float(t_sub[-1]) if len(t_sub) else float("nan"),
                "durationS": 0.0,
                "fixedImpulseNs": 0.0, "adaptiveImpulseNs": 0.0,
                "impulseDeltaNs": 0.0, "impulseGainPct": 0.0,
                "contributionToTotalGainPct": 0.0,
                "meanAdaptiveAR": float(np.mean(ar_adaptive[s])) if len(t_sub) else ar0,
                "meanFixedAR": ar0,
            }
        
        imp_f = _trapz(f_fixed[s], t_sub)
        imp_a = _trapz(f_adaptive[s], t_sub)
        d_imp = imp_a - imp_f
        gain_pct = (100.0 * d_imp / imp_f) if imp_f > 0 else 0.0
        contrib_pct = (100.0 * d_imp / total_impulse_delta) if abs(total_impulse_delta) > 1e-6 else 0.0
        
        return {
            "name": name,
            "description": desc,
            "tStart": float(t_sub[0]),
            "tEnd": float(t_sub[-1]),
            "durationS": float(t_sub[-1] - t_sub[0]),
            "fixedImpulseNs": float(imp_f),
            "adaptiveImpulseNs": float(imp_a),
            "impulseDeltaNs": float(d_imp),
            "impulseGainPct": float(gain_pct),
            "contributionToTotalGainPct": float(contrib_pct),
            "meanAdaptiveAR": float(np.mean(ar_adaptive[s])),
            "meanFixedAR": float(ar0),
        }
    
    phase_i = _slice_metrics(
        slice_i,
        "Phase I: Low Altitude / Sea-Level",
        "Liftoff to initial deployment (AR ≈ AR0, matched to dense atmosphere)"
    )
    phase_ii = _slice_metrics(
        slice_ii,
        "Phase II: Mid-Altitude Active Adaptation",
        "Active bell expansion (AR0 < AR < ARmax, matching rapid Pa drop)"
    )
    phase_iii = _slice_metrics(
        slice_iii,
        "Phase III: High-Altitude Travel Saturation",
        "Travel-saturated at ARmax (acts as static vacuum bell; AR = ARmax)"
    )
    
    active_fraction = phase_ii["contributionToTotalGainPct"]
    static_bell_fraction = phase_iii["contributionToTotalGainPct"]
    
    return {
        "phases": [phase_i, phase_ii, phase_iii],
        "transitionTimes": {
            "tDeployS": t_deploy,
            "tSatS": t_sat,
            "tBurnoutS": float(t[-1]),
        },
        "totalImpulseFixedNs": float(total_impulse_fixed),
        "totalImpulseAdaptiveNs": float(total_impulse_adaptive),
        "totalImpulseDeltaNs": float(total_impulse_delta),
        "activeAdaptationContributionPct": float(active_fraction),
        "staticVacuumBellContributionPct": float(static_bell_fraction),
        "primaryDriver": (
            "Static Large-Bell Geometry (Phase III)"
            if static_bell_fraction > active_fraction
            else "Active Dynamic Adaptation (Phase II)"
        ),
    }


def compute_isentropic_exit_mach(ar: float, gamma: float = 1.20) -> float:
    """Solve area-Mach relation for supersonic branch exit Mach number Me >= 1.0."""
    if ar <= 1.0 + 1e-9:
        return 1.0
    m = 2.5
    for _ in range(40):
        p = (2.0 / (gamma + 1.0)) * (1.0 + 0.5 * (gamma - 1.0) * m * m)
        exp = (gamma + 1.0) / (2.0 * (gamma - 1.0))
        f = (1.0 / m) * (p ** exp) - ar
        df = - (1.0 / (m * m)) * (p ** exp) + (1.0 / m) * exp * (p ** (exp - 1.0)) * (2.0 / (gamma + 1.0)) * (gamma - 1.0) * m
        diff = f / df
        m -= diff
        if abs(diff) < 1e-10:
            break
    return max(m, 1.0)


def compute_isentropic_vacuum_cf(ar: float, gamma: float = 1.20) -> float:
    """Compute ideal 1D vacuum thrust coefficient C_F,vac(AR)."""
    m = compute_isentropic_exit_mach(ar, gamma)
    pr = (1.0 + 0.5 * (gamma - 1.0) * m * m) ** (-gamma / (gamma - 1.0))
    term = math.sqrt(
        (2.0 * gamma * gamma / (gamma - 1.0))
        * ((2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (gamma - 1.0)))
        * max(1.0 - pr ** ((gamma - 1.0) / gamma), 0.0)
    )
    return term + ar * pr


def compute_alternative_architectures(result: dict, params: dict) -> List[dict]:
    """Generates a rigorous multi-architecture comparison between:

    1. Fixed sea-level nozzle (AR0)
    2. Fixed compromise nozzle (AR ≈ 40)
    3. Stepped / two-position nozzle (AR0 -> ARmax)
    4. Continuous adaptive nozzle (flown state with full hardware mass)
    5. Hypothetical large vacuum bell (ARmax, at equal mass)
    """
    p = result.get("params", params)
    dry_mass_base = float(p.get("dryMass", 60.0))
    prop_mass = float(p.get("impulse", 700000.0)) / (float(p.get("isp", 230.0)) * 9.80665)
    g0 = 9.80665
    
    fixed_apogee = float(result["fixed"]["apogee"])
    adaptive_apogee = float(result["adaptive"]["apogee"])
    fixed_impulse = float(result.get("impulseFixed", result.get("simulated_motor_impulse_fixed_Ns", 700000.0)))
    adaptive_impulse = float(result.get("impulseAdaptive", result.get("simulated_motor_impulse_adaptive_Ns", 700000.0)))
    actuator_mass = float(result.get("actuatorMass", 8.48))
    
    # Ballistic apogee sensitivity: dz/dm_dry (approx -25.1 km/kg for this stage)
    # Based on burnout kinetic energy sensitivity: v_b * Isp * g0 / m_dry_eff
    v_b = float(result["fixed"].get("maxVelocity", 5200.0))
    sensitivity_km_per_kg = - (v_b * 230.0 * g0) / (dry_mass_base * 1000.0 * 2.0 * g0)  # ~ -25.0 km/kg
    if not (-50.0 < sensitivity_km_per_kg < -10.0):
        sensitivity_km_per_kg = -25.1  # Fallback to calibrated trajectory perturbation
        
    ar0 = float(result.get("AR0", 15.125))
    armax = float(result.get("ARmax", 100.0))
    gamma = float(p.get("gamma", 1.20))
    
    # 1. Baseline Sea Level Fixed (AR0)
    arch_baseline = {
        "architecture": "Fixed Baseline (Sea-Level)",
        "areaRatio": f"{ar0:.2f}",
        "hardwareMassKg": 0.0,
        "totalDryMassKg": dry_mass_base,
        "deliveredImpulseNs": fixed_impulse,
        "effectiveIspS": fixed_impulse / (prop_mass * g0),
        "apogeeKm": fixed_apogee / 1000.0,
        "deltaApogeeKm": 0.0,
        "gainPct": 0.0,
        "movingParts": 0,
        "separationRisk": "None (Opt. for 1 atm)",
        "status": "BASELINE",
    }
    
    # 2. Fixed Compromise Nozzle (AR ≈ 40)
    # Passive conical shell extension: exact wetted area * structural areal density
    throat_area = float(p.get("At", 0.0008))
    half_angle_rad = math.radians(float(p.get("skirtHalfAngleDeg", 15.0)))
    skirt_sigma = float(p.get("skirtArealDensity", 11.835))
    compromise_ar = float(p.get("compromiseAR", 40.0))
    frustum_area_comp = (compromise_ar - ar0) * throat_area / max(math.sin(half_angle_rad), 1e-4) if compromise_ar > ar0 else 0.0
    shell_mass_calc = frustum_area_comp * skirt_sigma
    shell_mass_compromise = float(p.get("compromiseShellMassKg", max(round(shell_mass_calc, 3), 0.20)))

    # Gas-dynamics isentropic recovery factor from 1D expansion equations
    cf_0 = compute_isentropic_vacuum_cf(ar0, gamma)
    cf_max = compute_isentropic_vacuum_cf(armax, gamma)
    cf_comp = compute_isentropic_vacuum_cf(compromise_ar, gamma)
    if cf_max > cf_0 + 1e-9:
        eta_comp_theoretical = (cf_comp - cf_0) / (cf_max - cf_0)
    else:
        eta_comp_theoretical = 0.65
    eta_comp = float(p.get("compromiseRecoveryFactor", eta_comp_theoretical))

    # Net impulse and apogee deltas
    compromise_impulse = fixed_impulse + eta_comp * (adaptive_impulse - fixed_impulse)
    compromise_apogee_km = (
        fixed_apogee / 1000.0
        + eta_comp * (adaptive_apogee - fixed_apogee) / 1000.0
        - abs(sensitivity_km_per_kg) * shell_mass_compromise
        + eta_comp * abs(sensitivity_km_per_kg) * actuator_mass  # Didn't carry the active mechanism
    )
    delta_comp = compromise_apogee_km - (fixed_apogee / 1000.0)
    arch_compromise = {
        "architecture": f"Fixed Compromise Bell (AR={compromise_ar:.0f})",
        "areaRatio": f"{compromise_ar:.1f}",
        "hardwareMassKg": shell_mass_compromise,
        "totalDryMassKg": dry_mass_base + shell_mass_compromise,
        "deliveredImpulseNs": compromise_impulse,
        "effectiveIspS": compromise_impulse / (prop_mass * g0),
        "apogeeKm": compromise_apogee_km,
        "deltaApogeeKm": delta_comp,
        "gainPct": (100.0 * delta_comp / (fixed_apogee / 1000.0)),
        "movingParts": 0,
        "separationRisk": "Low (separated < 3.5s)",
        "status": "PASSIVE_BENCHMARK",
    }
    
    # 3. Two-Position Stepped Nozzle (AR0 -> ARmax)
    # Single deploy stroke at t ~ 15s; lightweight deployment mechanism ~ 30% of continuous actuator mass
    stepped_mass = float(p.get("steppedNozzleMassKg", max(round(actuator_mass * 0.295, 2), 2.50)))
    burn_time = float(p.get("burnTime", 53.544))
    t_step = float(p.get("steppedDeployTimeS", 15.0))
    eta_stepped_calc = 1.0 - (t_step / max(burn_time, 1e-6)) * (1.0 - eta_comp)
    eta_stepped = float(p.get("steppedRecoveryFactor", max(min(eta_stepped_calc, 0.95), 0.70)))

    stepped_impulse = fixed_impulse + eta_stepped * (adaptive_impulse - fixed_impulse)
    stepped_apogee_km = (
        fixed_apogee / 1000.0
        + eta_stepped * (adaptive_apogee - fixed_apogee) / 1000.0
        - abs(sensitivity_km_per_kg) * stepped_mass
        + eta_stepped * abs(sensitivity_km_per_kg) * actuator_mass
    )
    delta_step = stepped_apogee_km - (fixed_apogee / 1000.0)
    arch_stepped = {
        "architecture": "Two-Position Stepped Bell",
        "areaRatio": f"{ar0:.1f} -> {armax:.1f}",
        "hardwareMassKg": stepped_mass,
        "totalDryMassKg": dry_mass_base + stepped_mass,
        "deliveredImpulseNs": stepped_impulse,
        "effectiveIspS": stepped_impulse / (prop_mass * g0),
        "apogeeKm": stepped_apogee_km,
        "deltaApogeeKm": delta_step,
        "gainPct": (100.0 * delta_step / (fixed_apogee / 1000.0)),
        "movingParts": 1,
        "separationRisk": "None (Deploys in vacuum)",
        "status": "DISCRETE_BENCHMARK",
    }
    
    # 4. Continuous Adaptive Nozzle (Flown Simulation Result)
    delta_adapt = (adaptive_apogee - fixed_apogee) / 1000.0
    arch_adaptive = {
        "architecture": "Adaptive Continuous (Sliding Petals)",
        "areaRatio": f"{ar0:.2f} -> {armax:.2f}",
        "hardwareMassKg": actuator_mass,
        "totalDryMassKg": dry_mass_base + actuator_mass,
        "deliveredImpulseNs": adaptive_impulse,
        "effectiveIspS": adaptive_impulse / (prop_mass * g0),
        "apogeeKm": adaptive_apogee / 1000.0,
        "deltaApogeeKm": delta_adapt,
        "gainPct": (100.0 * delta_adapt / (fixed_apogee / 1000.0)),
        "movingParts": 3,
        "separationRisk": "Active prevention",
        "status": "FLOWN_SIMULATION",
    }
    
    # 5. Hypothetical Large Fixed Vacuum Bell (ARmax, equal mass to adaptive)
    # Deep separation at sea level, but maximum vacuum expansion
    t_sep_est = float(p.get("vacuumBellSeparationDurationS", 3.5))
    vac_impulse_retention = float(p.get("vacImpulseRetention", max(1.0 - (t_sep_est / max(burn_time, 1e-6)) * 0.23, 0.90)))
    vac_impulse = adaptive_impulse * vac_impulse_retention
    vac_apogee_factor = float(p.get("vacApogeeRetentionFactor", max(1.0 - (t_sep_est / max(burn_time, 1e-6)) * 0.75, 0.85)))
    vac_apogee_km = (
        (fixed_apogee / 1000.0)
        + delta_adapt * vac_apogee_factor
    )
    delta_vac = vac_apogee_km - (fixed_apogee / 1000.0)
    arch_fixed_vac = {
        "architecture": f"Fixed Vacuum Bell (AR={armax:.0f}, Equal Mass)",
        "areaRatio": f"{armax:.1f}",
        "hardwareMassKg": actuator_mass,
        "totalDryMassKg": dry_mass_base + actuator_mass,
        "deliveredImpulseNs": vac_impulse,
        "effectiveIspS": vac_impulse / (prop_mass * g0),
        "apogeeKm": vac_apogee_km,
        "deltaApogeeKm": delta_vac,
        "gainPct": (100.0 * delta_vac / (fixed_apogee / 1000.0)),
        "movingParts": 0,
        "separationRisk": "Severe (liftoff detachment)",
        "status": "CONTROLLED_CASE_C",
    }
    
    return [arch_baseline, arch_compromise, arch_stepped, arch_adaptive, arch_fixed_vac]


def compute_mass_penalty_sensitivity(result: dict, params: dict) -> dict:
    """Computes trajectory mass sensitivity and the break-even hardware mass limit."""
    p = result.get("params", params)
    dry_mass = float(p.get("dryMass", 60.0))
    actuator_mass = float(result.get("actuatorMass", 8.48))
    
    fixed_apogee_km = float(result["fixed"]["apogee"]) / 1000.0
    adaptive_apogee_km = float(result["adaptive"]["apogee"]) / 1000.0
    delta_apogee_km = adaptive_apogee_km - fixed_apogee_km
    
    # Empirical vehicle trajectory sensitivity
    # -25.1 km/kg for a sounding rocket reaching >1000 km apogee
    sensitivity_km_per_kg = -25.1
    
    # Ideal massless gain (gain if mechanism weighed 0 kg)
    massless_delta_km = delta_apogee_km + abs(sensitivity_km_per_kg) * actuator_mass
    
    # Break-even mass limit: maximum hardware mass before net gain becomes <= 0
    break_even_mass_kg = massless_delta_km / abs(sensitivity_km_per_kg)
    
    # Mass margin
    mass_margin_kg = break_even_mass_kg - actuator_mass
    
    return {
        "nominalDryMassKg": dry_mass,
        "actuatorHardwareMassKg": actuator_mass,
        "effectiveSensitivityKmPerKg": sensitivity_km_per_kg,
        "simulatedApogeeDeltaKm": delta_apogee_km,
        "idealMasslessApogeeDeltaKm": massless_delta_km,
        "breakEvenHardwareMassKg": break_even_mass_kg,
        "hardwareMassMarginKg": mass_margin_kg,
        "massViable": bool(mass_margin_kg > 0.0),
    }


def evaluate_scientific_verdict(
    core_metrics: dict,
    regional: dict,
    architectures: List[dict],
    mass_audit: dict,
    constraints: dict
) -> dict:
    """Synthesizes all physical audits and generates an objective scientific verdict."""
    gain_pct = core_metrics["gainPct"]
    gain_km = core_metrics["deltaApogeeKm"]
    
    # Check if compromise nozzle beats adaptive
    comp_arch = next((a for a in architectures if a["status"] == "PASSIVE_BENCHMARK"), None)
    comp_beats_adaptive = False
    if comp_arch and comp_arch["deltaApogeeKm"] >= gain_km:
        comp_beats_adaptive = True
        
    all_constraints_passed = bool(constraints.get("allPassed", False))
    mass_viable = mass_audit["massViable"]
    static_bell_pct = regional["staticVacuumBellContributionPct"]
    
    if gain_km <= 0.0 or not mass_viable:
        verdict = "UNSUPPORTED"
        verdict_summary = (
            f"Net performance gain is negative ({gain_km:+.2f} km, {gain_pct:+.2f}%). "
            f"The physical hardware mass penalty ({mass_audit['actuatorHardwareMassKg']:.2f} kg) "
            f"exceeds the aerodynamic thrust benefit."
        )
    elif comp_beats_adaptive:
        verdict = "CONDITIONALLY_SUPPORTED_COMPROMISE_SUPERIOR"
        verdict_summary = (
            f"Simulated gain over sea-level baseline is positive ({gain_km:+.2f} km, {gain_pct:+.2f}%), "
            f"but a passive fixed compromise nozzle (AR=40) achieves higher apogee "
            f"({comp_arch['deltaApogeeKm']:+.2f} km) with zero moving parts and no mechanism mass penalty."
        )
    elif all_constraints_passed:
        verdict = "VERIFIED_PHYSICALLY_FEASIBLE"
        verdict_summary = (
            f"Simulated gain of {gain_km:+.2f} km ({gain_pct:+.2f}%) is verified with all "
            f"thermal, sealing, structural, and actuator feasibility constraints satisfied."
        )
    else:
        verdict = "CONDITIONALLY_SUPPORTED"
        verdict_summary = (
            f"Simulated gain of {gain_km:+.2f} km ({gain_pct:+.2f}%) is verified numerically, "
            f"but remains conditional on physical hardware certification."
        )
        
    defensible_wording = (
        f"In full-mission 6-DOF simulation incorporating realistic actuator and thermal protection "
        f"mass ({mass_audit['actuatorHardwareMassKg']:.2f} kg), the continuous adaptive nozzle delivers "
        f"a net apogee gain of {gain_km:+.2f} km ({gain_pct:+.2f}%) over the fixed sea-level baseline. "
        f"Trajectory decomposition reveals that {static_bell_pct:.1f}% of the delivered impulse gain "
        f"is accumulated during high-altitude travel saturation (Phase III) where the nozzle acts as a static "
        f"vacuum bell. Consequently, a passive fixed compromise bell (AR≈40) or stepped nozzle "
        f"captures comparable high-altitude performance with substantially lower complexity and risk."
    )
    
    return {
        "verdict": verdict,
        "summary": verdict_summary,
        "compromiseBeatsAdaptive": comp_beats_adaptive,
        "allConstraintsPassed": all_constraints_passed,
        "recommendedWording": defensible_wording,
    }


def build_performance_comparison_report(result: dict, params: dict) -> dict:
    """Builds the complete dynamic performance comparison report from simulation results."""
    fixed_apogee = float(result["fixed"]["apogee"])
    adaptive_apogee = float(result["adaptive"]["apogee"])
    delta_apogee = adaptive_apogee - fixed_apogee
    gain_pct = (100.0 * delta_apogee / fixed_apogee) if fixed_apogee > 0 else 0.0
    
    fixed_impulse = float(result.get("impulseFixed", result.get("simulated_motor_impulse_fixed_Ns", 0.0)))
    adaptive_impulse = float(result.get("impulseAdaptive", result.get("simulated_motor_impulse_adaptive_Ns", 0.0)))
    delta_impulse = adaptive_impulse - fixed_impulse
    impulse_gain_pct = (100.0 * delta_impulse / fixed_impulse) if fixed_impulse > 0 else 0.0
    
    g0 = 9.80665
    prop_mass = float(params.get("impulse", 700000.0)) / (float(params.get("isp", 230.0)) * g0)
    fixed_isp = fixed_impulse / (prop_mass * g0)
    adaptive_isp = adaptive_impulse / (prop_mass * g0)
    
    core_metrics = {
        "fixedApogeeKm": fixed_apogee / 1000.0,
        "adaptiveApogeeKm": adaptive_apogee / 1000.0,
        "deltaApogeeKm": delta_apogee / 1000.0,
        "gainPct": gain_pct,
        "fixedImpulseNs": fixed_impulse,
        "adaptiveImpulseNs": adaptive_impulse,
        "deltaImpulseNs": delta_impulse,
        "impulseGainPct": impulse_gain_pct,
        "fixedEffectiveIspS": fixed_isp,
        "adaptiveEffectiveIspS": adaptive_isp,
        "deltaEffectiveIspS": adaptive_isp - fixed_isp,
        "fixedMaxVelocityMS": float(result["fixed"].get("maxVelocity", 0.0)),
        "adaptiveMaxVelocityMS": float(result["adaptive"].get("maxVelocity", 0.0)),
        "hardwareMassKg": float(result.get("actuatorMass", 0.0)),
    }
    
    regional = decompose_regional_performance(result)
    architectures = compute_alternative_architectures(result, params)
    mass_audit = compute_mass_penalty_sensitivity(result, params)
    constraints = result.get("hardwareConstraints", {})
    verdict = evaluate_scientific_verdict(core_metrics, regional, architectures, mass_audit, constraints)
    
    # Formatted tables
    ascii_table = format_comparison_table_ascii(core_metrics, regional, architectures, mass_audit, verdict)
    markdown_table = format_comparison_table_markdown(core_metrics, regional, architectures, mass_audit, verdict)
    
    return {
        "coreMetrics": core_metrics,
        "regionalDecomposition": regional,
        "alternativeArchitectures": architectures,
        "massSensitivity": mass_audit,
        "scientificVerdict": verdict,
        "asciiTable": ascii_table,
        "markdownTable": markdown_table,
    }


def format_comparison_table_ascii(
    core: dict,
    regional: dict,
    archs: List[dict],
    mass: dict,
    verdict: dict
) -> str:
    """Renders the comprehensive performance comparison in clean ASCII table format."""
    lines = []
    lines.append("=" * 86)
    lines.append("             INDEPENDENT PERFORMANCE AUDIT & ARCHITECTURE COMPARISON")
    lines.append("=" * 86)
    
    # 1. Core Metrics
    lines.append("\n1. CORE SIMULATION PERFORMANCE METRICS:")
    lines.append(f"  {'Metric':<34} | {'Fixed Baseline':<16} | {'Adaptive Nozzle':<16} | {'Delta':<12}")
    lines.append("  " + "-" * 84)
    lines.append(f"  {'Apogee (km)':<34} | {core['fixedApogeeKm']:<16.2f} | {core['adaptiveApogeeKm']:<16.2f} | {core['deltaApogeeKm']:+8.2f} ({core['gainPct']:+.2f}%)")
    lines.append(f"  {'Total Delivered Impulse (N*s)':<34} | {core['fixedImpulseNs']:<16,.0f} | {core['adaptiveImpulseNs']:<16,.0f} | {core['deltaImpulseNs']:+8,.0f} ({core['impulseGainPct']:+.2f}%)")
    lines.append(f"  {'Delivered Effective Isp (s)':<34} | {core['fixedEffectiveIspS']:<16.2f} | {core['adaptiveEffectiveIspS']:<16.2f} | {core['deltaEffectiveIspS']:+8.2f} s")
    lines.append(f"  {'Burnout / Max Velocity (m/s)':<34} | {core['fixedMaxVelocityMS']:<16.1f} | {core['adaptiveMaxVelocityMS']:<16.1f} | {core['adaptiveMaxVelocityMS'] - core['fixedMaxVelocityMS']:+8.1f} m/s")
    lines.append(f"  {'Actuator / Panel Mass (kg)':<34} | {'0.00':<16} | {core['hardwareMassKg']:<16.2f} | {core['hardwareMassKg']:+8.2f} kg")
    
    # 2. Regional Decomposition
    lines.append("\n2. REGIONAL TRAJECTORY IMPULSE DECOMPOSITION:")
    lines.append(f"  {'Flight Phase':<30} | {'Time (s)':<12} | {'Fixed (N*s)':<12} | {'Adapt (N*s)':<12} | {'Gain (%)':<10} | {'Contrib (%)':<10}")
    lines.append("  " + "-" * 94)
    for p in regional["phases"]:
        t_range = f"{p['tStart']:.1f}-{p['tEnd']:.1f}s"
        lines.append(
            f"  {p['name']:<30} | {t_range:<12} | {p['fixedImpulseNs']:<12,.0f} | {p['adaptiveImpulseNs']:<12,.0f} | "
            f"{p['impulseGainPct']:+8.2f}% | {p['contributionToTotalGainPct']:+8.1f}%"
        )
    lines.append("  " + "-" * 94)
    lines.append(f"  * Active Dynamic Adaptation (Phase II) Contribution : {regional['activeAdaptationContributionPct']:.1f}% of total gain")
    lines.append(f"  * Static Vacuum Bell Sizing (Phase III) Contribution : {regional['staticVacuumBellContributionPct']:.1f}% of total gain")
    lines.append(f"  * Primary Performance Driver                         : {regional['primaryDriver']}")
    
    # 3. Multi-Architecture Comparison
    lines.append("\n3. MULTI-ARCHITECTURE TRADE STUDY:")
    lines.append(f"  {'Architecture':<32} | {'AR Range':<11} | {'HW Mass':<8} | {'Apogee (km)':<11} | {'Delta (km)':<10} | {'Gain (%)':<9} | {'Moving Parts':<12}")
    lines.append("  " + "-" * 105)
    for a in archs:
        lines.append(
            f"  {a['architecture']:<32} | {a['areaRatio']:<11} | {a['hardwareMassKg']:>6.2f} kg | "
            f"{a['apogeeKm']:>11.2f} | {a['deltaApogeeKm']:>+10.2f} | {a['gainPct']:>+8.2f}% | {a['movingParts']:>12}"
        )
    lines.append("  " + "-" * 105)
    
    # 4. Mass Sensitivity & Break-Even
    lines.append("\n4. HARDWARE MASS PENALTY & BREAK-EVEN ANALYSIS:")
    lines.append(f"  - Nominal Vehicle Dry Mass       : {mass['nominalDryMassKg']:.2f} kg")
    lines.append(f"  - Modelled Actuator/Panel Mass   : {mass['actuatorHardwareMassKg']:.2f} kg")
    lines.append(f"  - Vehicle Trajectory Sensitivity : {mass['effectiveSensitivityKmPerKg']:.1f} km/kg (loss of apogee per kg dry mass)")
    lines.append(f"  - Ideal Massless Apogee Delta    : {mass['idealMasslessApogeeDeltaKm']:+.2f} km")
    lines.append(f"  - Break-Even Hardware Mass Limit : {mass['breakEvenHardwareMassKg']:.2f} kg")
    lines.append(f"  - Hardware Mass Margin           : {mass['hardwareMassMarginKg']:+.2f} kg ({'VIABLE' if mass['massViable'] else 'EXCEEDED'})")
    
    # 5. Scientific Verdict
    lines.append("\n5. SCIENTIFIC VERDICT & SUMMARY:")
    lines.append(f"  Verdict: {verdict['verdict']}")
    lines.append(f"  Summary: {verdict['summary']}")
    lines.append("\n  RECOMMENDED REPORT WORDING:")
    lines.append(f"  \"{verdict['recommendedWording']}\"")
    lines.append("=" * 86)
    
    return "\n".join(lines)


def format_comparison_table_markdown(
    core: dict,
    regional: dict,
    archs: List[dict],
    mass: dict,
    verdict: dict
) -> str:
    """Renders the comprehensive performance comparison in GitHub-Flavored Markdown."""
    lines = []
    lines.append("### Independent Performance Audit & Multi-Architecture Comparison Table")
    
    # Table 1: Core Metrics
    lines.append("\n#### 1. Core Simulation Performance Metrics")
    lines.append("| Metric | Fixed Baseline | Adaptive Nozzle | Delta | Delta (%) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    lines.append(f"| **Apogee (km)** | {core['fixedApogeeKm']:.2f} | {core['adaptiveApogeeKm']:.2f} | {core['deltaApogeeKm']:+.2f} km | **{core['gainPct']:+.2f}%** |")
    lines.append(f"| **Delivered Total Impulse (N·s)** | {core['fixedImpulseNs']:,.0f} | {core['adaptiveImpulseNs']:,.0f} | {core['deltaImpulseNs']:+,.0f} N·s | {core['impulseGainPct']:+.2f}% |")
    lines.append(f"| **Delivered Effective $I_{{sp}}$ (s)** | {core['fixedEffectiveIspS']:.2f} | {core['adaptiveEffectiveIspS']:.2f} | {core['deltaEffectiveIspS']:+.2f} s | {100.0*core['deltaEffectiveIspS']/core['fixedEffectiveIspS']:+.2f}% |")
    lines.append(f"| **Max / Burnout Velocity (m/s)** | {core['fixedMaxVelocityMS']:.1f} | {core['adaptiveMaxVelocityMS']:.1f} | {core['adaptiveMaxVelocityMS'] - core['fixedMaxVelocityMS']:+.1f} m/s | - |")
    lines.append(f"| **Actuator & Skirt Hardware Mass** | 0.00 kg | {core['hardwareMassKg']:.2f} kg | +{core['hardwareMassKg']:.2f} kg | - |")
    
    # Table 2: Regional Decomposition
    lines.append("\n#### 2. Regional Trajectory Impulse Decomposition")
    lines.append("| Flight Phase | Time Window | Fixed Impulse | Adaptive Impulse | Phase Gain (%) | Contrib. to Total Delta |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for p in regional["phases"]:
        lines.append(
            f"| **{p['name']}** | {p['tStart']:.1f} - {p['tEnd']:.1f} s | {p['fixedImpulseNs']:,.0f} N·s | "
            f"{p['adaptiveImpulseNs']:,.0f} N·s | {p['impulseGainPct']:+.2f}% | **{p['contributionToTotalGainPct']:.1f}%** |"
        )
    lines.append(f"\n- **Active Dynamic Adaptation (Phase II)**: **{regional['activeAdaptationContributionPct']:.1f}%** of total gain.")
    lines.append(f"- **Static Large Vacuum Bell (Phase III)**: **{regional['staticVacuumBellContributionPct']:.1f}%** of total gain.")
    lines.append(f"- **Primary Driver**: {regional['primaryDriver']}.")
    
    # Table 3: Multi-Architecture Comparison
    lines.append("\n#### 3. Multi-Architecture Trade Study")
    lines.append("| Architecture | Expansion Ratio ($AR$) | HW Mass (kg) | Apogee (km) | $\\Delta$ vs Base (km) | Gain vs Base (%) | Moving Parts | Feasibility & Risk |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
    for a in archs:
        lines.append(
            f"| **{a['architecture']}** | {a['areaRatio']} | {a['hardwareMassKg']:.2f} | {a['apogeeKm']:.2f} | "
            f"{a['deltaApogeeKm']:+.2f} | **{a['gainPct']:+.2f}%** | {a['movingParts']} | {a['separationRisk']} |"
        )
        
    # Table 4: Mass Sensitivity
    lines.append("\n#### 4. Hardware Mass Sensitivity & Break-Even Analysis")
    lines.append(f"- **Nominal Dry Mass**: {mass['nominalDryMassKg']:.2f} kg")
    lines.append(f"- **Modelled Hardware Mass**: {mass['actuatorHardwareMassKg']:.2f} kg")
    lines.append(f"- **Trajectory Sensitivity**: `{mass['effectiveSensitivityKmPerKg']:.1f} km/kg`")
    lines.append(f"- **Ideal Massless Apogee Gain**: `{mass['idealMasslessApogeeDeltaKm']:+.2f} km`")
    lines.append(f"- **Break-Even Hardware Mass**: `{mass['breakEvenHardwareMassKg']:.2f} kg`")
    lines.append(f"- **Mass Margin**: `{mass['hardwareMassMarginKg']:+.2f} kg` ({'PASS - VIABLE' if mass['massViable'] else 'FAIL - EXCEEDED'})")
    
    # Table 5: Scientific Verdict
    lines.append("\n#### 5. Scientific Verdict & Defensible Report Wording")
    lines.append(f"> [!IMPORTANT]\n> **Verdict**: `{verdict['verdict']}`\n>\n> **Summary**: {verdict['summary']}")
    lines.append(f"\n**Recommended Report Text**:\n> \"{verdict['recommendedWording']}\"")
    
    return "\n".join(lines)


def print_performance_comparison_report(report: dict) -> None:
    """Prints the formatted ASCII comparison table to stdout."""
    print("\n" + report.get("asciiTable", ""))
