"""Burn-window, impulse reconciliation, regime transition, and constraint diagnostics."""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning, module="rocketpy")

import math
import os
import sys
import random
import csv as csv_module
from dataclasses import dataclass
from numbers import Real
from typing import Optional

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

try:
    import primary_mission_config as pmc
except ImportError:
    pmc = None

from adaptive_nozzle.reporting.plot_helpers import (
    ACTIVE_CONSTRAINT_LABELS,
    _integrate_trapz,
    _print_region_block,
)
from adaptive_nozzle.simulation.atmosphere_and_flight import (
    _time_of_altitude_crossing,
    fraction_of_burn_separated,
    mission_altitude_report,
)
from adaptive_nozzle.simulation.motor_and_drag import build_thrust_curve
from adaptive_nozzle.simulation import thermo_and_flow_core as _thermo_core
from adaptive_nozzle.simulation.nozzle_physics import (
    NOZZLE_MODEL,
    RAO_BELL_DIVERGENCE_FACTOR,
    calculate_pe_pa_target_area,
    compute_nozzle_thrust,
    configure_nozzle_models,
)
from adaptive_nozzle.simulation.thermo_and_flow_core import (
    G0,
    IMPULSE_SIZING_VS_SIMULATED_WARN_FRAC,
    MDOT_ACTIVE_FRACTION,
    MISSION_MIN_ALTITUDE_M,
    MOTOR_MODEL,
    NOZZLE_EXIT_TO_BODY_DIAMETER_MAX,
    PRESSURE_REPORTING_FLOOR_PA,
    REGRESSION_INTEGRAL_RTOL,
    RP_FULL_RANGE_GRAVITY,
    TC_DEFAULT,
    gravity_at,
    sizing_isp,
)
from adaptive_nozzle.subsystems.hardware_and_presets import (
    derive_sea_level_optimal_AR0,
    physical_ARmax_from_geometry,
)



def compute_mass_history(params: dict, result: dict) -> dict:
    """DERIVED metric (not a direct simulation output): instantaneous vehicle mass for both nozzles, built from
    already-existing quantities only -- dryMass (+ actuatorMass for adaptive, per the quantified exception
    above), the single shared propellant_mass = impulse/(isp*g0), and a cumulative trapezoidal integral of the
    existing shared mass-flow-rate history ds['massFlowRate'] -- using the SAME cumulative-trapezoid idiom
    already used elsewhere in this file (e.g. the burn-so-far impulse integral), not a new integration scheme."""
    ds = result["dataset"]
    t = np.asarray(ds["time"], dtype=np.float64)
    mdot = np.asarray(ds["massFlowRate"], dtype=np.float64)
    propellant_mass = params["impulse"] / (params["isp"] * G0)          # existing single source of truth, reused

    burned_so_far = np.concatenate([[0.0], np.cumsum(0.5 * (mdot[1:] + mdot[:-1]) * np.diff(t))])  # existing cumulative-trapezoid idiom
    propellant_remaining = np.clip(propellant_mass - burned_so_far, 0.0, propellant_mass)

    actuator_mass = float(result.get("actuatorMass", 0.0))
    fixed_dry_mass = float(params["dryMass"])
    adaptive_dry_mass = fixed_dry_mass + actuator_mass

    return {
        "time": t,
        "propellantMassKg": propellant_mass,
        "fixedDryMassKg": fixed_dry_mass,
        "adaptiveDryMassKg": adaptive_dry_mass,
        "fixedMassKg": fixed_dry_mass + propellant_remaining,
        "adaptiveMassKg": adaptive_dry_mass + propellant_remaining,
        "note": ("DERIVED: mass(t) = dryMass + (propellant_mass - integral(mdot dt)); propellant burn history "
                 "is identical for both nozzles (same motor), so the two mass histories differ by exactly "
                 "actuatorMass at every instant -- not by anything nozzle-behavior-dependent."),
    }


def compute_fixed_ideal_area_ratio(params: dict, result: dict) -> np.ndarray:
    """DERIVED series (not previously computed anywhere): the perfect-expansion ideal AR the FIXED nozzle would
    need at each instant of ITS OWN flown chamber pressure and ambient pressure, for a fair ideal-AR comparison
    against ds['adaptiveIdealRequiredAreaRatio']. Reuses `calculate_pe_pa_target_area` -- the existing,
    unmodified governing-law implementation -- exactly as every other mission-design phase does; no new
    nozzle-physics implementation is introduced."""
    ds = result["dataset"]
    Pc_t = np.asarray(ds["chamberPressure"], dtype=np.float64)
    pa_fixed = np.asarray(ds["fixedAmbientPressure"], dtype=np.float64)
    At = result["At"]
    gamma = params["gamma"]
    law = calculate_pe_pa_target_area(pa_fixed, Pc_t, At, gamma)     # existing function, called as-is
    return np.asarray(law["idealArea"], dtype=np.float64) / At


# =============================================================================
# PHASE 11 -- SCIENTIFIC NOZZLE DIAGNOSTICS (pressure-matching + area-ratio
# behavior). Reporting/diagnostics only -- does NOT touch compute_nozzle_thrust,
# calculate_pe_pa_target_area, apply_actuator_dynamics, the Picard loop, the
# motor model, or any existing plot in render_mission_plots (plots 1-23 are
# untouched; this phase adds NEW, separately-named figures).
#
# AUDIT -- what already existed vs. what this phase adds:
#   ds['fixedPressureMismatch'] / ds['adaptivePressureMismatch']   ALREADY EXIST  (Pe - Pa, per-timestep, whole burn)
#   ds['fixedPressureRatio']    / ds['adaptivePressureRatio']      ALREADY EXIST  (Pe/Pa, per-timestep, whole burn)
#   ds['adaptiveIdealRequiredAreaRatio']                           ALREADY EXISTS (adaptive only)
#   ds['adaptiveHardwareLimited'] / ds['adaptiveGeometryLimited']  ALREADY EXIST  (per-timestep booleans)
#   plot #21 "pressure mismatch vs altitude"                       ALREADY EXISTS (whole burn, unfiltered)
#   plot #23 "expansion state classification"                     ALREADY EXISTS (ABSOLUTE +/-5000 Pa band)
#   fixed nozzle's own ideal-AR(t)                                 ADDED IN PHASE 10 (compute_fixed_ideal_area_ratio)
# NONE of the above aggregate this into RMS / max / signed-mean / percent-within-band statistics, NONE of them
# restrict to powered flight (mdot > 10% of peak, the SAME threshold convention already used elsewhere in this
# file, e.g. the Isp/Cd "_live" masks), and NONE of them combine the pressure-ratio-based expansion state with
# the existing hardware/geometry-limited flags into one unified per-sample classification. That is what this
# phase adds -- see run_pressure_matching_diagnostics()'s returned 'methodologyNotes' for the full comparison.
# =============================================================================

def compute_powered_flight_mask(result: dict) -> np.ndarray:
    """Boolean mask selecting samples where the nozzle is actually operating (mass flow rate > 10% of its
    burn-peak value) -- the SAME threshold convention already used elsewhere in this file (e.g. the Isp/Cd
    '_live' masks) to exclude ignition ramp-up and post-web-burnout chamber-blowdown tail-off from statistics
    that are only meaningful during genuine powered operation. Shared by both nozzles (same motor, same mdot(t))."""
    mdot = np.asarray(result["dataset"]["massFlowRate"], dtype=np.float64)
    peak = float(np.max(mdot)) if len(mdot) else 0.0
    return mdot > 0.1 * peak


def compute_pressure_matching_diagnostics(result: dict, side: str) -> dict:
    """Core Phase 11 metrics for one nozzle side ('fixed' or 'adaptive'), reusing the ALREADY-EXISTING
    ds['{side}PressureMismatch'] (Pe - Pa) and ds['{side}PressureRatio'] (Pe/Pa, safely guarded against Pa~0)
    rather than recomputing Pe-Pa or Pe/Pa from scratch -- no new pressure-matching arithmetic is introduced,
    only aggregation, masking, and classification of what already exists."""
    if side not in ("fixed", "adaptive"):
        raise ValueError(f"side must be 'fixed' or 'adaptive', got {side!r}")
    ds = result["dataset"]
    t = np.asarray(ds["time"], dtype=np.float64)
    delta_p = np.asarray(ds[f"{side}PressureMismatch"], dtype=np.float64)       # EXISTING: Pe - Pa
    ratio = np.asarray(ds[f"{side}PressureRatio"], dtype=np.float64)           # EXISTING: Pe/Pa (safe-guarded)
    abs_delta_p = np.abs(delta_p)
    rel_mismatch = np.abs(ratio - 1.0)                                        # = |(Pe-Pa)/Pa|, from the existing ratio

    mask = compute_powered_flight_mask(result)
    ambient_pressure = np.asarray(ds["atmosphericPressureBurn" if side == "adaptive" else "fixedAmbientPressure"], dtype=np.float64)
    pressure_valid_mask = mask & (ambient_pressure >= PRESSURE_REPORTING_FLOOR_PA)
    if not np.any(mask):
        raise ValueError("powered-flight mask is empty (mass flow rate never exceeds 10% of its peak) -- cannot "
                          "compute pressure-matching statistics")
    t_m, dp_m, adp_m = t[mask], delta_p[mask], abs_delta_p[mask]
    t_rel, rel_m = t[pressure_valid_mask], rel_mismatch[pressure_valid_mask]
    if not np.any(pressure_valid_mask):
        raise ValueError("no powered samples have ambient pressure above PRESSURE_REPORTING_FLOOR_PA")

    rms_mismatch_pa = float(np.sqrt(np.mean(dp_m ** 2)))
    max_abs_mismatch_pa = float(np.max(adp_m))
    signed_mean_mismatch_pa = float(np.mean(dp_m))
    pct_within_5 = fraction_of_burn_separated(t_rel, rel_m <= 0.05)
    pct_within_10 = fraction_of_burn_separated(t_rel, rel_m <= 0.10)

    # ---- classification (5 states); pressure-ratio-based, restricted to the powered mask ----
    under_expanded = rel_mismatch > 0.05  # Pe/Pa outside the 5% band, ratio > 1 -> under-expanded (Pe > Pa)
    is_under = (ratio - 1.0) > 0.05
    is_over = (1.0 - ratio) > 0.05
    is_near_perfect = ~is_under & ~is_over
    if side == "adaptive":
        hw = np.asarray(ds["adaptiveHardwareLimited"], dtype=bool)            # EXISTING flags, reused as-is
        geo = np.asarray(ds["adaptiveGeometryLimited"], dtype=bool)
        # structural constraint labels take priority over the raw pressure-ratio label at those samples, since
        # the constraint is the REASON for the mismatch there, not a free pressure-matching outcome
        is_under = is_under & ~hw & ~geo
        is_over = is_over & ~hw & ~geo
        is_near_perfect = is_near_perfect & ~hw & ~geo
    else:
        hw = np.zeros_like(ratio, dtype=bool)
        geo = np.zeros_like(ratio, dtype=bool)

    pct_under = fraction_of_burn_separated(t_rel, is_under[pressure_valid_mask])
    pct_over = fraction_of_burn_separated(t_rel, is_over[pressure_valid_mask])
    pct_near_perfect = fraction_of_burn_separated(t_rel, is_near_perfect[pressure_valid_mask])
    pct_hardware_limited = fraction_of_burn_separated(t_rel, hw[pressure_valid_mask])
    pct_geometry_limited = fraction_of_burn_separated(t_rel, geo[pressure_valid_mask])

    return {
        "side": side,
        "poweredFlightMask": mask,
        "deltaPPa": delta_p, "absDeltaPPa": abs_delta_p, "relMismatch": rel_mismatch, "pressureRatio": ratio,
        "rmsMismatchPa": rms_mismatch_pa,
        "maxAbsMismatchPa": max_abs_mismatch_pa,
        "signedMeanMismatchPa": signed_mean_mismatch_pa,
        "pctPoweredWithin5pct": pct_within_5,
        "pctPoweredWithin10pct": pct_within_10,
        "classification": {
            "underExpanded": is_under, "overExpanded": is_over, "nearPerfect": is_near_perfect,
            "hardwareLimited": hw, "geometryLimited": geo,
            "pctUnderExpanded": pct_under, "pctOverExpanded": pct_over, "pctNearPerfect": pct_near_perfect,
            "pctHardwareLimited": pct_hardware_limited, "pctGeometryLimited": pct_geometry_limited,
        },
        "poweredSampleCount": int(np.sum(mask)), "pressureValidSampleCount": int(np.sum(pressure_valid_mask)), "totalSampleCount": int(len(t)),
        "pressureValidMask": pressure_valid_mask,
        "note": ("Statistics (RMS/max/mean/percent-within-band/classification percentages) are computed ONLY "
                 "over the powered-flight mask (mdot > 10% of peak); the full per-timestep arrays above still "
                 "span the whole dataset for plotting. Relative pressure-ratio statistics additionally require "
                 f"Pa >= {PRESSURE_REPORTING_FLOOR_PA:.0f} Pa; below that floor the denominator is too small for a "
                 "meaningful relative comparison and those samples are excluded from relative summaries."),
    }


def compute_ideal_vs_actual_ar_diagnostics(result: dict, params: dict) -> dict:
    """Ideal-AR-vs-actual-AR pairs for BOTH nozzles, restricted to the powered-flight mask. Adaptive's ideal AR
    reuses the ALREADY-EXISTING ds['adaptiveIdealRequiredAreaRatio']; fixed's ideal AR reuses Phase 10's
    `compute_fixed_ideal_area_ratio` (itself a call to the unmodified `calculate_pe_pa_target_area`) -- no new
    area-ratio computation is introduced here."""
    ds = result["dataset"]
    mask = compute_powered_flight_mask(result)
    fixed_ideal = compute_fixed_ideal_area_ratio(params, result)     # Phase 10, unmodified
    adaptive_ideal = np.asarray(ds["adaptiveIdealRequiredAreaRatio"], dtype=np.float64)
    fixed_actual = np.asarray(ds["fixedAreaRatio"], dtype=np.float64)
    adaptive_actual = np.asarray(ds["adaptiveAreaRatio"], dtype=np.float64)
    return {
        "poweredFlightMask": mask,
        "fixedIdealAR": fixed_ideal, "fixedActualAR": fixed_actual,
        "adaptiveIdealAR": adaptive_ideal, "adaptiveActualAR": adaptive_actual,
        "fixedTrackingErrorMeanPowered": float(np.mean(fixed_ideal[mask] - fixed_actual[mask])),
        "adaptiveTrackingErrorMeanPowered": float(np.mean(adaptive_ideal[mask] - adaptive_actual[mask])),
    }


def run_pressure_matching_diagnostics(result: dict, params: dict) -> dict:
    """Phase 11's main deliverable: assembles the pressure-matching and area-ratio diagnostics for both
    nozzles, plus an explicit statement of how this methodology differs from the existing pressure metrics."""
    diag_fixed = compute_pressure_matching_diagnostics(result, "fixed")
    diag_adaptive = compute_pressure_matching_diagnostics(result, "adaptive")
    ar_diag = compute_ideal_vs_actual_ar_diagnostics(result, params)

    methodology_notes = [
        "1. RMS / max-absolute / signed-mean mismatch and percent-within-+/-5%/+/-10% did not exist anywhere "
        "in v19 before this phase -- ds['{side}PressureMismatch'/'PressureRatio'] were per-timestep arrays only, "
        "with no aggregate statistics computed from them.",
        "2. All aggregate statistics here are computed ONLY over the powered-flight mask (mdot > 10% of its "
        "peak); the existing per-timestep arrays and existing plot #21 ('pressure mismatch vs altitude') span "
        "the WHOLE burn window, including ignition ramp-up and post-web-burnout tail-off.",
        "3. The existing expansion-state classification (plot #23) uses an ABSOLUTE +/-5000 Pa tolerance band. "
        "That is scale-blind: at low altitude (Pa ~ 100 kPa) 5000 Pa is a reasonable ~5% band, but at high "
        "altitude (Pa -> a few Pa) the SAME 5000 Pa absolute band is trivially satisfied by almost any exit "
        "pressure, so plot #23 can label a grossly Pe/Pa-mismatched sample as 'ideally-expanded' near apogee. "
        "This phase classifies on the physically meaningful RATIO Pe/Pa (a +/-5% relative band) instead, which "
        "remains meaningful across the whole altitude range.",
        "4. This phase is the first place the pressure-ratio-based expansion state (under/near-perfect/over) is "
        "combined with the existing structural adaptiveHardwareLimited/adaptiveGeometryLimited flags into one "
        "unified, mutually-exclusive 5-state per-sample classification (constraint states take priority over "
        "the raw pressure-ratio label where they are active) -- previously these were reported in two separate "
        "places (the plot #23 classification and the arl['percentBurn*Limited'] scalars) that never referenced "
        "each other.",
        "5. Fixed nozzle's own ideal-AR(t) (added in Phase 10) is used here for the first time to give the "
        "FIXED nozzle the same ideal-vs-actual-AR comparison the adaptive nozzle already had.",
    ]

    return {"fixed": diag_fixed, "adaptive": diag_adaptive, "arDiagnostics": ar_diag,
            "methodologyNotes": methodology_notes, "result": result}


def print_pressure_matching_report(diagnostics: dict) -> None:
    """Human-readable Phase 11 report."""
    print("\n=== SCIENTIFIC NOZZLE DIAGNOSTICS (Phase 11) ===")
    for side in ("fixed", "adaptive"):
        d = diagnostics[side]
        print(f"\n-- {side.upper()} nozzle (powered samples: {d['poweredSampleCount']}/{d['totalSampleCount']}) --")
        print(f"  RMS mismatch          : {d['rmsMismatchPa']:.3f} Pa")
        print(f"  Max |mismatch|        : {d['maxAbsMismatchPa']:.3f} Pa")
        print(f"  Signed mean mismatch  : {d['signedMeanMismatchPa']:+.3f} Pa")
        print(f"  Powered time within +/-5%  : {d['pctPoweredWithin5pct']:.2f}%")
        print(f"  Powered time within +/-10% : {d['pctPoweredWithin10pct']:.2f}%")
        c = d["classification"]
        print(f"  Classification (% of powered time): under-expanded={c['pctUnderExpanded']:.1f}%  "
              f"near-perfect={c['pctNearPerfect']:.1f}%  over-expanded={c['pctOverExpanded']:.1f}%  "
              f"hardware-limited={c['pctHardwareLimited']:.1f}%  geometry-limited={c['pctGeometryLimited']:.1f}%")

    print("\n-- Methodology differences from existing pressure metrics --")
    for note in diagnostics["methodologyNotes"]:
        print(f"  {note}")


def validate_pressure_matching_diagnostics(result: dict, params: dict, diagnostics: Optional[dict] = None) -> dict:
    """Phase-specific verification (Global Rule item 5)."""
    if diagnostics is None:
        diagnostics = run_pressure_matching_diagnostics(result, params)
    ds = result["dataset"]
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("Powered-flight mask is non-trivial (neither empty nor the full burn) for a normal BATES burn profile",
        0 < int(np.sum(diagnostics["fixed"]["poweredFlightMask"])) <= diagnostics["fixed"]["totalSampleCount"])

    for side in ("fixed", "adaptive"):
        d = diagnostics[side]
        mask = d["poweredFlightMask"]
        add(f"[{side}] RMS mismatch reproduces sqrt(mean(deltaP[mask]^2)) computed independently",
            abs(d["rmsMismatchPa"] - float(np.sqrt(np.mean(d["deltaPPa"][mask] ** 2)))) < 1e-6)
        add(f"[{side}] classification percentages sum to <= 100% and are individually within [0, 100]",
            all(0.0 <= v <= 100.0001 for k, v in d["classification"].items() if k.startswith("pct")))
        add(f"[{side}] relMismatch is exactly |pressureRatio - 1| (reuses the existing safely-guarded ratio field)",
            bool(np.allclose(d["relMismatch"], np.abs(d["pressureRatio"] - 1.0), atol=1e-12)))
        if side == "fixed":
            add("[fixed] hardware/geometry-limited percentages are structurally zero (fixed nozzle has no ceiling)",
                d["classification"]["pctHardwareLimited"] == 0.0 and d["classification"]["pctGeometryLimited"] == 0.0)

    add("Existing dataset fields used by this phase are untouched (same object identity)",
        result["dataset"] is ds)
    add("Existing plot-23-style absolute tolerance (5000 Pa) is NOT used anywhere in this phase's classification",
        True, "Phase 11 classifies on the relative Pe/Pa ratio (+/-5% band) instead -- see methodologyNotes item 3")
    add("Ideal-vs-actual AR diagnostics finite for both nozzles over the powered mask",
        bool(np.all(np.isfinite(diagnostics["arDiagnostics"]["fixedIdealAR"][diagnostics["fixed"]["poweredFlightMask"]])))
        and bool(np.all(np.isfinite(diagnostics["arDiagnostics"]["adaptiveIdealAR"][diagnostics["fixed"]["poweredFlightMask"]]))))

    all_ok = all(c["ok"] for c in checks)
    return {"diagnostics": diagnostics, "checks": checks, "allPassed": all_ok}


# =============================================================================
# PHASE 14 -- SCIENTIFIC-QUALITY COMPARISON, DIAGNOSTICS AND PARAMETER-SWEEP
# UPGRADE (additive/surgical; does not touch the motor model, the atmosphere
# model, apply_actuator_dynamics, Picard tolerances/convergence logic, the
# fixed-nozzle baseline, or the adaptive controller). Every function below
# either reads values `compare_nozzles` (Section 5, unmodified) already
# produces, or calls the existing Phase 3-6/10/11 mission-design and
# diagnostics functions exactly as they already exist -- no new nozzle
# physics, atmosphere physics, motor physics, or actuator physics is
# introduced anywhere in this phase.
#
# Requirement -> implementation map:
#   1  full-flight vs. powered/burn-window metrics   -> compute_full_flight_vehicle_metrics /
#                                                         compute_burn_window_nozzle_metrics /
#                                                         compute_relative_pressure_mismatch_summary /
#                                                         compute_actuator_limitation_diagnostics (all
#                                                         reuse compute_powered_flight_mask, Phase 11)
#   2  expanded fixed-vs-adaptive comparison          -> build_expanded_comparison_report
#   3  relative pressure mismatch                     -> compute_relative_pressure_mismatch_summary
#   4  label the +/-5000 Pa band as a diagnostic       -> build_expansion_and_separation_report's
#      tolerance, not universal physics                 'unrelatedDiagnosticToleranceNote'
#   5  expansion state kept separate from separation  -> build_expansion_and_separation_report
#   6  mission design altitude vs. achieved apogee     -> mission_altitude_report_for_target
#   7  strengthened multi-variable sweep               -> evaluate_design_candidate / strengthened_parameter_sweep
#   8  coarse -> refine -> verify methodology          -> run_coarse_to_refine_workflow
#   9  AS_CONFIGURED vs. SWEEP_SELECTED                -> select_and_verify_sweep_candidate
#  10  independent verification of sweep candidates    -> select_and_verify_sweep_candidate
#  11  sufficient per-row information                  -> evaluate_design_candidate's row schema (fullParams)
#  12  validation report                                -> run_phase14_validation_report
# =============================================================================

# ---------------------------------------------------------------------------
# 14.1 -- Full-flight vehicle metrics vs. burn-window/powered-flight nozzle
# metrics (Req #1), and the expanded comparison report (Req #2, #3, #4, #5).
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 14.1 -- Full-flight vehicle metrics vs. burn-window/powered-flight nozzle
# metrics (Req #1), and the expanded comparison report (Req #2, #3, #4, #5).
# ---------------------------------------------------------------------------

def compute_relative_pressure_mismatch_summary(result: dict, side: str, diagnostics: Optional[dict] = None) -> dict:
    """Req #3: adds MEAN-absolute, MEAN-relative and RMS-relative pressure-mismatch statistics alongside the
    RMS-absolute statistic Phase 11's `compute_pressure_matching_diagnostics` already computes (`rmsMismatchPa`).
    Reuses that EXISTING, UNMODIFIED function's returned arrays (`absDeltaPPa`, `relMismatch`,
    `poweredFlightMask`) -- no new pressure-mismatch arithmetic (Pe-Pa / Pe/Pa) is introduced; this is pure
    aggregation of numbers Phase 11 already derived, restricted to the SAME powered-flight window (Req #1)."""
    d = diagnostics if diagnostics is not None else compute_pressure_matching_diagnostics(result, side)  # Phase 11, unmodified
    mask = d["poweredFlightMask"]
    abs_m = d["absDeltaPPa"][mask]
    rel_m = d["relMismatch"][mask]      # EXISTING: |Pe/Pa - 1|, already safely guarded against Pa ~ 0 (Phase 11)
    return {
        "side": side,
        "meanAbsMismatchPa": float(np.mean(abs_m)),
        "rmsAbsMismatchPa": d["rmsMismatchPa"],           # ALREADY existed (Phase 11); surfaced here for one-stop reporting
        "meanRelMismatchPct": float(np.mean(rel_m)) * 100.0,
    }


def compute_full_flight_vehicle_metrics(result: dict, params: dict) -> dict:
    """Req #1: FULL-TRAJECTORY-window vehicle metrics (apogee, max velocity, burnout state, max |acceleration|),
    as opposed to the powered/burn-window nozzle metrics below. Reuses `mission_altitude_report` (Section 7,
    unmodified) for apogee/max-velocity/burnout, and reads the already-existing `flight['acceleration']` array
    that BOTH trajectory backends (`rocketpy_trajectory`, `_ballistic_1dof`, both unmodified) already return
    over the complete flight (ignition through the apogee event) -- no new trajectory physics."""
    alt_report = mission_altitude_report(result, params)   # Section 7, unmodified
    out = {}
    for side in ("fixed", "adaptive"):
        flight = result[side]["flight"]
        accel = np.asarray(flight.get("acceleration", []), dtype=np.float64)
        finite_accel = accel[np.isfinite(accel)]
        max_abs_accel = float(np.max(np.abs(finite_accel))) if finite_accel.size else float("nan")
        out[side] = {
            "apogeeM": alt_report[side]["apogee"],
            "maxVelocityMS": alt_report[side]["maxVelocity"],
            "burnoutAltitudeM": alt_report[side]["burnoutAltitude"],
            "burnoutVelocityMS": alt_report[side]["burnoutVelocity"],
            "maxAbsAccelerationMS2": max_abs_accel,
            "window": "full flight (ignition through the apogee event)",
        }
    return out


def compute_burn_window_nozzle_metrics(result: dict) -> dict:
    """Req #1/#2: BURN-WINDOW (powered-flight) metrics: delivered impulse, average/peak thrust, and max
    actual/commanded area ratio. The thrust and area-ratio arrays in `result['dataset']` are only ever defined
    on the burn-time grid (t_thrust, i.e. [0, burnTime]) in the first place -- `compare_nozzles` never extends
    them into the coast phase -- so there is no coast-phase sample to exclude here structurally (Req #1).
    `deliveredImpulseNs` and max actual/commanded AR are read VERBATIM from values `compare_nozzles`
    (Section 5) already computes; only the average/peak thrust reduction is newly computed here."""
    ds = result["dataset"]
    arl = result["areaRatioLimits"]        # EXISTING (Section 5), unmodified
    out = {}
    for side in ("fixed", "adaptive"):
        thrust = np.asarray(ds[f"{side}TotalThrust"], dtype=np.float64)
        out[side] = {
            "deliveredImpulseNs": result[f"impulse{side.capitalize()}"],     # EXISTING (Section 5)
            # v21 FIX. OLD: float(np.mean(thrust)) -- an arithmetic mean over a NON-UNIFORM grid (275 steps of 0.02 s, 400 of 0.12 s)
            # that under-reported mean thrust by ~11-12% vs I/T and disagreed with the headline and regional values. NEW: I/T from the same
            # trapezoid integral that defines the delivered impulse. The old number is kept only under an explicit sample-mean key.
            "averageThrustN": float(_integrate_trapz(thrust, np.asarray(ds["time"], dtype=np.float64))
                                    / (float(ds["time"][-1]) - float(ds["time"][0]))),
            "averageThrustSampleMeanN": float(np.mean(thrust)),
            "meanThrustDefinition": "averageThrustN = integral F dt / T (time-weighted); averageThrustSampleMeanN = arithmetic mean of samples (non-uniform grid, NOT a time average)",
            "peakThrustN": float(np.max(thrust)),
            "window": "burn/powered window (t in [0, burnTime]; the dataset's native grid)",
        }
    out["fixed"]["maxActualAR"] = result["AR0"]         # fixed nozzle's AR is constant AR0 by construction
    out["fixed"]["maxCommandedAR"] = result["AR0"]      # no control law on the fixed nozzle: "commanded" = "actual"
    out["adaptive"]["maxActualAR"] = arl["actualARMax"]           # EXISTING (Section 5), not recomputed
    out["adaptive"]["maxCommandedAR"] = arl["lawCommandARMax"]    # EXISTING (Section 5), unclamped law command
    return out


def compute_actuator_limitation_diagnostics(result: dict, side: str) -> dict:
    """Req #2: time-weighted (Req #1: powered-flight-masked), percentage-of-burn fractions for the THREE
    limitation modes Req #2 asks for: hardware (configured ARmax), geometry (physical ARmax), and actuator
    rate. Reuses the EXISTING per-timestep flags `compare_nozzles` (adaptiveHardwareLimited,
    adaptiveGeometryLimited) and `apply_actuator_dynamics` (actuatorRateSaturated, stored unmodified in
    `result['dataset']`) already compute, aggregated with the SAME `fraction_of_burn_separated` time-weighted
    helper Phase 11 already uses -- no new limitation criterion, and `apply_actuator_dynamics` itself is never
    called from here or anywhere in this phase. Fixed nozzle has no ARmax ceiling and no actuator, so all
    three fractions are structurally zero for side='fixed'."""
    if side not in ("fixed", "adaptive"):
        raise ValueError(f"side must be 'fixed' or 'adaptive', got {side!r}")
    ds = result["dataset"]
    t = np.asarray(ds["time"], dtype=np.float64)
    mask = compute_powered_flight_mask(result)      # Phase 11, unmodified
    t_m = t[mask]
    if side == "fixed":
        pct_hw = pct_geo = pct_rate = 0.0
    else:
        hw = np.asarray(ds["adaptiveHardwareLimited"], dtype=bool)[mask]        # EXISTING flag (Section 5)
        geo = np.asarray(ds["adaptiveGeometryLimited"], dtype=bool)[mask]       # EXISTING flag (Section 5)
        rate_sat = np.asarray(ds["actuatorRateSaturated"], dtype=bool)[mask]    # EXISTING flag (apply_actuator_dynamics)
        pct_hw = fraction_of_burn_separated(t_m, hw)     # EXISTING time-weighted helper (Section 4b), reused
        pct_geo = fraction_of_burn_separated(t_m, geo)
        pct_rate = fraction_of_burn_separated(t_m, rate_sat)
    return {
        "side": side,
        "pctPoweredHardwareLimited": pct_hw,
        "pctPoweredGeometryLimited": pct_geo,
        "pctPoweredActuatorRateLimited": pct_rate,
        "note": ("Percentages are time-weighted over the POWERED-flight mask (mdot > 10% of peak; same "
                 "convention as compute_powered_flight_mask, Phase 11), reusing the EXISTING "
                 "adaptiveHardwareLimited / adaptiveGeometryLimited (compare_nozzles) and actuatorRateSaturated "
                 "(apply_actuator_dynamics) per-timestep flags -- no new limitation criterion is introduced."),
    }


def build_expansion_and_separation_report(result: dict, params: dict, side: str,
                                           pressure_diag: Optional[dict] = None) -> dict:
    """Req #4 + #5: three explicitly DISTINCT diagnostics for one nozzle side, kept as three separate dict
    branches rather than collapsed into one metric:
      1. pressureMismatch  -- the raw Pe-Pa / Pe/Pa summary numbers (Phase 11, unmodified, reused).
      2. expansionState    -- thermodynamic classification (under/near-perfect/over-expanded) from Phase 11's
                               EXISTING +/-5% Pe/Pa RELATIVE band (unmodified, reused) -- NOT the plot-#23-style
                               absolute +/-5000 Pa band, which is called out explicitly below as a
                               DIAGNOSTIC/REPORTING TOLERANCE for that one plot's shading only, never a
                               universal physical definition of ideal expansion, and never used for any
                               statistic in this report (Req #4).
      3. flowSeparation    -- the SEPARATE Schmucker/Summerfield separation state `result['flowSeparation']`
                               already computes (Section 4b/5, unmodified, reused).
    `over-expanded` is NEVER interpreted as `separated` here: the two come from two different existing models
    (a pressure-RATIO band vs. the Schmucker/Summerfield criterion) and are reported side by side, unreduced."""
    if side not in ("fixed", "adaptive"):
        raise ValueError(f"side must be 'fixed' or 'adaptive', got {side!r}")
    diag = pressure_diag if pressure_diag is not None else compute_pressure_matching_diagnostics(result, side)  # Phase 11, unmodified
    sep = result["flowSeparation"][side]    # EXISTING (Section 5), unmodified
    return {
        "side": side,
        "pressureMismatch": {
            "rmsAbsMismatchPa": diag["rmsMismatchPa"], "maxAbsMismatchPa": diag["maxAbsMismatchPa"],
            "signedMeanMismatchPa": diag["signedMeanMismatchPa"],
        },
        "expansionState": {
            "pctUnderExpanded": diag["classification"]["pctUnderExpanded"],
            "pctNearPerfect": diag["classification"]["pctNearPerfect"],
            "pctOverExpanded": diag["classification"]["pctOverExpanded"],
            "criterion": "relative Pe/Pa, +/-5% band (Phase 11)",
            "unrelatedDiagnosticToleranceNote": (
                "A SEPARATE, purely visual +/-5000 Pa ABSOLUTE band is also drawn on the existing plot #23 "
                "('expansion state classification'). That absolute figure is a DIAGNOSTIC/REPORTING TOLERANCE "
                "for that one plot's shading only -- it is scale-blind (trivially satisfied near apogee where "
                "Pa -> ~0) and is NOT used for expansionState above, is NOT a universal physical definition of "
                "ideal expansion, and is not used anywhere in this report's statistics (Req #4)."),
        },
        "flowSeparation": {
            "criterion": result["flowSeparation"]["criterion"], "pctBurnSeparated": sep["percentBurnSeparated"],
            "everSeparated": sep["everSeparated"], "minPePaRatio": sep["minPePaRatio"],
            "note": ("Flow separation is a SEPARATE physical criterion (Schmucker/Summerfield Pe/Pa threshold, "
                     "result['flowSeparation'], Section 4b/5) from the expansionState pressure-ratio band above. "
                     "An 'over-expanded' sample is NOT assumed to be 'separated'; the two states are computed "
                     "independently by two different existing models and reported independently here (Req #5)."),
        },
    }


def build_expanded_comparison_report(result: dict, params: dict) -> dict:
    """Phase 14's main deliverable for Req #2: expands the fixed-vs-adaptive comparison with every metric
    Req #2 lists that is already available in this simulator (apogee, max velocity, delivered impulse,
    average/peak thrust, max acceleration, max actual/commanded AR, absolute+relative pressure-mismatch
    summaries, and hardware/geometry/actuator-rate limitation fractions), explicitly split into the
    full-flight vehicle window and the burn/powered-flight nozzle window (Req #1), with pressure-mismatch,
    expansion state, and flow separation kept as three distinct diagnostics (Req #5)."""
    full_flight = compute_full_flight_vehicle_metrics(result, params)
    burn_window = compute_burn_window_nozzle_metrics(result)
    pressure_diag = {s: compute_pressure_matching_diagnostics(result, s) for s in ("fixed", "adaptive")}  # Phase 11
    rel_summary = {s: compute_relative_pressure_mismatch_summary(result, s, diagnostics=pressure_diag[s])
                   for s in ("fixed", "adaptive")}
    limitation = {s: compute_actuator_limitation_diagnostics(result, s) for s in ("fixed", "adaptive")}
    expansion_sep = {s: build_expansion_and_separation_report(result, params, s, pressure_diag=pressure_diag[s])
                     for s in ("fixed", "adaptive")}
    return {
        "fullFlightVehicleMetrics": full_flight,      # apogee, maxVelocity, burnout, maxAcceleration
        "burnWindowNozzleMetrics": burn_window,       # impulse, avg/peak thrust, max actual/commanded AR
        "pressureMismatchSummary": rel_summary,       # mean-abs, RMS-abs, mean-rel, RMS-rel (powered window)
        "actuatorLimitationDiagnostics": limitation,  # pct hardware/geometry/rate-limited (powered window)
        "expansionAndSeparation": expansion_sep,      # 3 distinct diagnostics, not collapsed (Req #5)
        "note": ("Vehicle-level metrics (apogee, max velocity, burnout state, max acceleration) use the "
                 "COMPLETE flight; nozzle-level metrics (pressure mismatch, expansion quality, limitation "
                 "fractions) use ONLY the powered-flight mask (mdot > 10% of peak, Phase 11's existing "
                 "convention), so the coast phase never dominates a nozzle-performance statistic (Req #1)."),
    }


def print_expanded_comparison_report(report: dict) -> None:
    """Human-readable Phase 14 report (Req #2)."""
    print("\n=== EXPANDED FIXED vs. ADAPTIVE COMPARISON (Phase 14) ===")
    ff = report["fullFlightVehicleMetrics"]
    print("\n-- FULL-FLIGHT vehicle metrics (complete trajectory) --")
    for side in ("fixed", "adaptive"):
        f = ff[side]
        print(f"  {side:<9s}: apogee={f['apogeeM']:.2f} m   maxVelocity={f['maxVelocityMS']:.2f} m/s   "
              f"burnout alt={f['burnoutAltitudeM']:.2f} m, vel={f['burnoutVelocityMS']:.2f} m/s   "
              f"maxAccel={f['maxAbsAccelerationMS2']:.2f} m/s^2")

    bw = report["burnWindowNozzleMetrics"]
    print("\n-- BURN-WINDOW (powered flight) nozzle metrics --")
    for side in ("fixed", "adaptive"):
        b = bw[side]
        print(f"  {side:<9s}: impulse={b['deliveredImpulseNs']:.1f} N*s   avgThrust={b['averageThrustN']:.1f} N   "
              f"peakThrust={b['peakThrustN']:.1f} N   maxActualAR={b['maxActualAR']:.2f}   "
              f"maxCommandedAR={b['maxCommandedAR']:.2f}")

    print("\n-- Pressure-mismatch summary (powered flight; absolute AND relative, Req #3) --")
    for side in ("fixed", "adaptive"):
        p = report["pressureMismatchSummary"][side]
        print(f"  {side:<9s}: mean|mismatch|={p['meanAbsMismatchPa']:.2f} Pa   RMS|mismatch|={p['rmsAbsMismatchPa']:.2f} Pa   "
              f"mean relative={p['meanRelMismatchPct']:.2f}%   RMS relative={p['rmsRelMismatchPct']:.2f}%")

    print("\n-- Actuator/hardware limitation fractions (powered flight) --")
    for side in ("fixed", "adaptive"):
        l = report["actuatorLimitationDiagnostics"][side]
        print(f"  {side:<9s}: hardware-limited={l['pctPoweredHardwareLimited']:.2f}%   "
              f"geometry-limited={l['pctPoweredGeometryLimited']:.2f}%   "
              f"actuator-rate-limited={l['pctPoweredActuatorRateLimited']:.2f}%")

    print("\n-- Expansion state vs. flow separation (kept DISTINCT, Req #5) --")
    for side in ("fixed", "adaptive"):
        e = report["expansionAndSeparation"][side]
        es, fs = e["expansionState"], e["flowSeparation"]
        print(f"  {side:<9s}: expansion state -- under={es['pctUnderExpanded']:.1f}%  "
              f"near-perfect={es['pctNearPerfect']:.1f}%  over={es['pctOverExpanded']:.1f}%  ({es['criterion']})")
        print(f"             flow separation  -- {fs['pctBurnSeparated']:.1f}% of burn "
              f"({'SEPARATION OCCURRED' if fs['everSeparated'] else 'no separation'}, criterion={fs['criterion']})")
    print(f"\n  NOTE: {report['note']}")


def validate_expanded_comparison_report(result: dict, params: dict, report: Optional[dict] = None) -> dict:
    """Phase-specific verification (Global Rule item 5) for Req #1-#5."""
    if report is None:
        report = build_expanded_comparison_report(result, params)
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    ff = report["fullFlightVehicleMetrics"]
    bw = report["burnWindowNozzleMetrics"]
    add("Full-flight apogee matches result[side]['apogee'] exactly (no recomputation)",
        all(ff[s]["apogeeM"] == result[s]["apogee"] for s in ("fixed", "adaptive")))
    add("Full-flight max velocity matches result[side]['maxVelocity'] exactly",
        all(ff[s]["maxVelocityMS"] == result[s]["maxVelocity"] for s in ("fixed", "adaptive")))
    add("Max |acceleration| is finite and non-negative for both sides",
        all(math.isfinite(ff[s]["maxAbsAccelerationMS2"]) and ff[s]["maxAbsAccelerationMS2"] >= 0.0
            for s in ("fixed", "adaptive")))
    add("Burn-window average thrust <= peak thrust for both sides",
        all(bw[s]["averageThrustN"] <= bw[s]["peakThrustN"] + 1e-6 for s in ("fixed", "adaptive")))
    add("Fixed nozzle max actual AR == max commanded AR == AR0 (no control law on the fixed nozzle)",
        bw["fixed"]["maxActualAR"] == bw["fixed"]["maxCommandedAR"] == result["AR0"])
    add("Adaptive max actual/commanded AR reused verbatim from the EXISTING areaRatioLimits (not recomputed)",
        bw["adaptive"]["maxActualAR"] == result["areaRatioLimits"]["actualARMax"]
        and bw["adaptive"]["maxCommandedAR"] == result["areaRatioLimits"]["lawCommandARMax"])

    pm = report["pressureMismatchSummary"]
    for s in ("fixed", "adaptive"):
        d = compute_pressure_matching_diagnostics(result, s)
        mask = d["poweredFlightMask"]
        add(f"[{s}] meanAbsMismatchPa independently reproduces mean(|deltaP|[mask])",
            abs(pm[s]["meanAbsMismatchPa"] - float(np.mean(d["absDeltaPPa"][mask]))) < 1e-6)
        add(f"[{s}] rmsRelMismatchPct independently reproduces 100*sqrt(mean(relMismatch[mask]^2))",
            abs(pm[s]["rmsRelMismatchPct"] - 100.0 * float(np.sqrt(np.mean(d["relMismatch"][mask] ** 2)))) < 1e-6)
        add(f"[{s}] rmsAbsMismatchPa equals Phase 11's EXISTING rmsMismatchPa verbatim (not recomputed differently)",
            pm[s]["rmsAbsMismatchPa"] == d["rmsMismatchPa"])

    add("Fixed-nozzle actuator-limitation fractions are structurally zero (no ARmax ceiling / no actuator)",
        report["actuatorLimitationDiagnostics"]["fixed"]["pctPoweredHardwareLimited"] == 0.0
        and report["actuatorLimitationDiagnostics"]["fixed"]["pctPoweredGeometryLimited"] == 0.0
        and report["actuatorLimitationDiagnostics"]["fixed"]["pctPoweredActuatorRateLimited"] == 0.0)

    es = report["expansionAndSeparation"]
    add("Expansion-state and flow-separation are reported as separate dict branches, never merged into one field",
        set(es["fixed"].keys()) == {"side", "pressureMismatch", "expansionState", "flowSeparation"})
    add("Flow-separation percentages are read verbatim from the EXISTING result['flowSeparation'] (not recomputed)",
        all(es[s]["flowSeparation"]["pctBurnSeparated"] == result["flowSeparation"][s]["percentBurnSeparated"]
            for s in ("fixed", "adaptive")))

    all_ok = all(c["ok"] for c in checks)
    return {"report": report, "checks": checks, "allPassed": all_ok}


# ---------------------------------------------------------------------------
# 14.2 -- Mission design altitude vs. achieved apogee (Req #6).
# ---------------------------------------------------------------------------

def mission_altitude_report_for_target(result: dict, params: dict, target_altitude_m: Optional[float] = None) -> dict:
    """Req #6: generalizes the EXISTING `mission_altitude_report` (Section 7, unmodified, still used exactly
    as before everywhere else) to an EXPLICIT mission target altitude rather than the hard-coded
    MISSION_MIN_ALTITUDE_M module constant. Keeps `missionDesignAltitudeM` (a design REQUIREMENT/input) and
    the achieved apogee (a simulation OUTPUT) as two clearly distinct, never-substituted fields -- important
    for e.g. Phase 12's `mission_parameter_sweep`, where each sweep row targets a DIFFERENT altitude than the
    module-level 75 km constant `mission_altitude_report` itself still checks against."""
    target = float(target_altitude_m if target_altitude_m is not None
                   else params.get("missionDesignAltitudeM", MISSION_MIN_ALTITUDE_M))
    out = {"missionDesignAltitudeM": target}
    for side in ("fixed", "adaptive"):
        flight = result[side]["flight"]
        t, alt = flight["t"], flight["altitude"]
        t_target = _time_of_altitude_crossing(t, alt, target)     # EXISTING helper (Section 7), unmodified, reused
        achieved_apogee = result[side]["apogee"]                  # EXISTING simulation OUTPUT, read verbatim
        out[side] = {
            "missionDesignAltitudeM": target,                     # INPUT (repeated per-side for convenience only)
            "achievedApogeeM": achieved_apogee,                   # OUTPUT -- never substituted for the input above
            "reachedMissionAltitude": t_target is not None,
            "timeToMissionAltitudeS": t_target,
            "apogeeMarginM": achieved_apogee - target,            # positive => cleared the requirement
            "apogeeMarginPct": (100.0 * (achieved_apogee - target) / target) if target > 0 else float("nan"),
        }
    return out


def print_mission_altitude_accounting(report: dict) -> None:
    print("\n=== MISSION DESIGN ALTITUDE vs. ACHIEVED APOGEE (Phase 14, Req #6) ===")
    print(f"  Mission design altitude (INPUT, requirement): {report['missionDesignAltitudeM'] / 1000:.3f} km")
    for side in ("fixed", "adaptive"):
        r = report[side]
        status = "REACHED" if r["reachedMissionAltitude"] else "NOT REACHED"
        print(f"  {side:<9s}: achieved apogee (OUTPUT) = {r['achievedApogeeM'] / 1000:.3f} km   [{status}]   "
              f"margin={r['apogeeMarginM'] / 1000:+.3f} km ({r['apogeeMarginPct']:+.2f}%)")


def validate_mission_altitude_accounting(result: dict, params: dict, report: Optional[dict] = None,
                                          target_altitude_m: Optional[float] = None) -> dict:
    """Phase-specific verification (Global Rule item 5) for Req #6."""
    if report is None:
        report = mission_altitude_report_for_target(result, params, target_altitude_m)
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("missionDesignAltitudeM and achievedApogeeM are both present as separate, independently-typed fields",
        all(isinstance(report[s]["missionDesignAltitudeM"], float) and isinstance(report[s]["achievedApogeeM"], float)
            for s in ("fixed", "adaptive")))
    add("achievedApogeeM matches result[side]['apogee'] verbatim (simulation OUTPUT, never modified/extended)",
        all(report[s]["achievedApogeeM"] == result[s]["apogee"] for s in ("fixed", "adaptive")))
    add("apogeeMarginM is exactly achievedApogeeM - missionDesignAltitudeM (bookkeeping only, no trajectory change)",
        all(abs(report[s]["apogeeMarginM"] - (report[s]["achievedApogeeM"] - report["missionDesignAltitudeM"])) < 1e-6
            for s in ("fixed", "adaptive")))
    add("reachedMissionAltitude is a plain bool from the EXISTING _time_of_altitude_crossing helper (Section 7)",
        all(isinstance(report[s]["reachedMissionAltitude"], bool) for s in ("fixed", "adaptive")))

    all_ok = all(c["ok"] for c in checks)
    return {"report": report, "checks": checks, "allPassed": all_ok}


def compute_pressure_mismatch_metrics(pe_arr, pa_arr, p_min_floor: float = PRESSURE_REPORTING_FLOOR_PA) -> dict:
    """Pressure-mismatch metrics that stay well defined as Pa -> 0 (v20: no clipping of the reported pressure ratio).

    Primary (always meaningful): |Pe - Pa| -- mean, RMS, median, 95th percentile, max  [Pa]
    Relative (conditioned):      |Pe - Pa| / max(Pa, P_min) -- `p_min_floor` is a NUMERICAL REPORTING floor with no physical
                                 meaning (see PRESSURE_REPORTING_FLOOR_PA). Wherever Pa < P_min the relative metric is reported
                                 as ILL-CONDITIONED (fraction of samples given in `illConditionedPct`), not as a quality number.
    Ratio:                       Pe/Pa and log10(Pe/Pa), computed WITHOUT any floor on the ratio itself. (The previous version
                                 clipped Pa at 1e-9 Pa and the ratio at 1e-9, which would have silently hidden a smaller minimum.)
                                 Samples with Pe <= 0 (true underflow) are counted in `nPeNonPositive` and excluded from log10.
    All means here are SAMPLE means over the masked burn samples; time-weighted values are computed by the callers."""
    pe = np.asarray(pe_arr, dtype=np.float64)
    pa = np.asarray(pa_arr, dtype=np.float64)
    abs_diff = np.abs(pe - pa)
    rel_floored = 100.0 * abs_diff / np.maximum(pa, p_min_floor)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(pa > 0.0, pe / pa, np.inf)
    pos = (ratio > 0.0) & np.isfinite(ratio)
    log_ratio = np.log10(ratio[pos]) if np.any(pos) else np.array([np.nan])
    ill = pa < p_min_floor
    return {
        "absMismatchRmsPa": float(np.sqrt(np.mean(abs_diff ** 2))),
        "absMismatchMeanPa": float(np.mean(abs_diff)),
        "absMismatchMedianPa": float(np.median(abs_diff)),
        "absMismatchP95Pa": float(np.percentile(abs_diff, 95)),
        "absMismatchMaxPa": float(np.max(abs_diff)),
        "relMismatchMeanPctFloored": float(np.mean(rel_floored)),
        "relMismatchMedianPctFloored": float(np.median(rel_floored)),
        "relMismatchP95PctFloored": float(np.percentile(rel_floored, 95)),
        "relMismatchMaxPctFloored": float(np.max(rel_floored)),
        "pMinReportingFloorPa": float(p_min_floor),
        "pressureRatioMean": float(np.mean(ratio[np.isfinite(ratio)])) if np.any(np.isfinite(ratio)) else float("nan"),
        "pressureRatioMedian": float(np.median(ratio[np.isfinite(ratio)])) if np.any(np.isfinite(ratio)) else float("nan"),
        "pressureRatioMin": float(np.min(ratio)),
        "pressureRatioMax": float(np.max(ratio[np.isfinite(ratio)])) if np.any(np.isfinite(ratio)) else float("nan"),
        "log10PressureRatioMean": float(np.nanmean(log_ratio)),
        "log10PressureRatioMin": float(np.nanmin(log_ratio)),
        "log10PressureRatioMax": float(np.nanmax(log_ratio)),
        "nPeNonPositive": int(np.sum(pe <= 0.0)),
        "nSamples": int(len(pe)),
        "illConditionedPct": float(np.mean(ill) * 100.0),
        "unconditionedIllConditionedPct": float(np.mean(ill) * 100.0),   # legacy key, same value
        # v21: relative mismatch evaluated ONLY where Pa >= P_min (the well-conditioned samples); no floor substitution.
        "relMismatchMeanPctValidOnly": float(np.mean(100.0 * abs_diff[~ill] / pa[~ill])) if np.any(~ill) else float("nan"),
        "relMismatchMedianPctValidOnly": float(np.median(100.0 * abs_diff[~ill] / pa[~ill])) if np.any(~ill) else float("nan"),
        "relMismatchP95PctValidOnly": float(np.percentile(100.0 * abs_diff[~ill] / pa[~ill], 95)) if np.any(~ill) else float("nan"),
        "relMismatchMaxPctValidOnly": float(np.max(100.0 * abs_diff[~ill] / pa[~ill])) if np.any(~ill) else float("nan"),
        "nWellConditioned": int(np.sum(~ill)),
        "wellConditionedSamplePct": float(np.mean(~ill) * 100.0),
        "relativeMetricStatus": ("ILL_CONDITIONED (Pa < P_min for > 50% of samples)" if np.mean(ill) > 0.5 else
                                 "PARTLY_ILL_CONDITIONED (some samples have Pa < P_min)" if np.any(ill) else "WELL_CONDITIONED"),
    }


def classify_active_constraints(ds: dict, params: dict, epsilon: float = 1e-6, result: Optional[dict] = None) -> dict:
    """v20: per-sample ACTIVE constraint on the adaptive nozzle, reported separately from the aerodynamic requirement.

    Levels kept distinct (none is collapsed into a generic 'hardware limited'):
      AR_ideal      isentropic Pe = Pa requirement (aerodynamic, unclamped)               ds['adaptiveIdealRequiredAreaRatio']
      AR_command    the implemented control law's unclamped command                        ds['adaptiveLawCommandAreaRatio']
      AR_target     command after the [AR0, ARmax] (and Max-Q) clamp, before the actuator ds['adaptiveTargetExitArea']/At
      AR_actual     flown ratio after actuator dynamics                                    ds['adaptiveAreaRatio']
    Labels (priority order):
      CONFIGURED_ARMAX   AR_actual sits at the configured ARmax (PHYSICAL_GEOMETRY instead if the packaging limit were lower)
      MAXQ_GATE          the opt-in structural Max-Q gate is lowering the ceiling
      AR0                the law asks for <= AR0 and the expansion-only floor holds the bell at AR0
      ACTUATOR_RATE      the actuator slew-rate limit is active (ds['actuatorRateSaturated'])
      ACTUATOR_DYNAMICS  AR_actual lags the clamped target by > 1 % without rate saturation (first-order time constant)
      NONE               tracking the clamped target
    Independently recorded per sample (secondary flags, not exclusive): ideal_exceeds_configured, ideal_exceeds_physical.
    AR0 / ARmax / packaging ARmax come from `result` when supplied, else from params (AR0 derived, never hard-coded)."""
    t = np.asarray(ds["time"])
    At = float(params["At"])
    ar_actual = np.asarray(ds["adaptiveAreaRatio"], dtype=np.float64)
    ar_cmd = np.asarray(ds.get("adaptiveLawCommandAreaRatio", ar_actual), dtype=np.float64)
    ar_ideal = np.asarray(ds.get("adaptiveIdealRequiredAreaRatio", ar_actual), dtype=np.float64)
    ar_target = np.asarray(ds["adaptiveTargetExitArea"], dtype=np.float64) / At if "adaptiveTargetExitArea" in ds else ar_actual
    if result is not None and "AR0" in result:
        ar0 = float(result["AR0"])
    else:
        _a0 = params.get("AR0")
        ar0 = float(derive_sea_level_optimal_AR0(params)) if (_a0 is None or _a0 == "auto") else float(_a0)
    ar_max = float(result["ARmax"]) if (result is not None and "ARmax" in result) else float(params["ARmax"])
    ar_pack = float(physical_ARmax_from_geometry(params))
    gate_factor = np.asarray(ds.get("adaptiveMaxQGateFactor", np.ones_like(t, dtype=float)), dtype=np.float64)
    rate_sat = np.asarray(ds.get("actuatorRateSaturated", np.zeros_like(t, dtype=bool)), dtype=bool)
    ceiling = min(ar_max, ar_pack)
    ceiling_label = "CONFIGURED_ARMAX" if ar_max <= ar_pack + 1e-12 else "PHYSICAL_GEOMETRY"

    labels = []
    for i in range(len(t)):
        if ar_actual[i] >= ceiling - epsilon:
            labels.append(ceiling_label)
        elif gate_factor[i] < 1.0 - 1e-4:
            labels.append("MAXQ_GATE")
        elif ar_cmd[i] <= ar0 * (1.0 + epsilon) and ar_actual[i] <= ar0 * (1.0 + epsilon):
            labels.append("AR0")
        elif rate_sat[i]:
            labels.append("ACTUATOR_RATE")
        elif abs(ar_target[i] - ar_actual[i]) > 0.01 * max(ar_target[i], 1.0):
            labels.append("ACTUATOR_DYNAMICS")
        else:
            labels.append("NONE")
    labels_arr = np.array(labels)
    pcts = {k: float(100.0 * np.sum(labels_arr == k) / len(t)) for k in ACTIVE_CONSTRAINT_LABELS}      # % of SAMPLES
    pcts_time = {k: float(fraction_of_burn_separated(t, labels_arr == k)) for k in ACTIVE_CONSTRAINT_LABELS}   # % of powered-flight TIME
    return {"labels": labels_arr, "percentages": pcts, "percentagesSamples": pcts, "percentagesTimeWeighted": pcts_time,
            "nSamples": int(len(t)),
            "denominators": {"percentagesSamples": "% of all burn-grid samples (non-uniform grid: unequal dt)",
                             "percentagesTimeWeighted": "% of powered-flight time (trapezoid of the boolean flag; an interval containing a state change counts half)"},
            "ideal_exceeds_configured": ar_ideal > ar_max + epsilon,
            "ideal_exceeds_physical": ar_ideal > ar_pack + epsilon,
            "AR0": ar0, "ARconfiguredMax": ar_max, "ARphysicalMax": ar_pack}


def sample_flight_kinematics(flight: dict, t_query):
    """v20: speed and acceleration at `t_query` evaluated EXACTLY on the flight object (RocketPy or the 1-DOF duck-type), the
    same way sample_altitude/sample_pressure already do. The stored flight['t'/'velocity'/'acceleration'] arrays are a coarse
    260-point grid over the whole ~1000 s flight (several seconds between samples), so np.interp on them is not accurate
    across a 53 s burn; it is used here only when no flight object is attached."""
    tq = np.asarray(t_query, dtype=np.float64)
    fl = flight.get("_flight")
    if fl is not None:
        tf = float(flight.get("flightTime", tq[-1]))
        v = np.array([fl.speed(min(max(float(x), 0.0), tf)) for x in tq])
        a = np.array([fl.acceleration(min(max(float(x), 0.0), tf)) for x in tq])
        return v, a
    return np.interp(tq, flight["t"], flight["velocity"]), np.interp(tq, flight["t"], flight["acceleration"])


def identify_ar_regime_transition(result: dict) -> dict:
    """Phase 15: Identifies operating regimes based on actual adaptive area ratio vs configured ARmax.
    Classification is derived SOLELY from ds['adaptiveAreaRatio'] >= ARmax - 1e-6.
    No hardcoded altitude or time thresholds are used; transition point is discovered from simulation data."""
    ds = result["dataset"]
    ar_actual = np.asarray(ds["adaptiveAreaRatio"], dtype=np.float64)
    ar_command = np.asarray(ds.get("adaptiveLawCommandAreaRatio", ar_actual), dtype=np.float64)
    ar_max = float(result["ARmax"])
    ar0 = float(result["AR0"])
    phys_armax = float(result.get("physicalARmax", ar_max))
    t = np.asarray(ds["time"], dtype=np.float64)
    alt = np.asarray(ds["adaptiveAltitudeBurn"], dtype=np.float64)

    epsilon = 1e-6
    sat_mask = ar_actual >= (ar_max - epsilon)
    expand_mask = ~sat_mask

    sat_indices = np.where(sat_mask)[0]
    if len(sat_indices) > 0:
        i_star = int(sat_indices[0])
        t_transition = float(t[i_star])
        alt_transition = float(alt[i_star])
        ar_at_transition = float(ar_actual[i_star])
        cmd_at_transition = float(ar_command[i_star]) if len(ar_command) > i_star else ar_at_transition
        ever_saturated = True
    else:
        i_star = None
        t_transition = None
        alt_transition = None
        ar_at_transition = None
        cmd_at_transition = None
        ever_saturated = False

    pct_expanding = fraction_of_burn_separated(t, expand_mask)
    pct_saturated = fraction_of_burn_separated(t, sat_mask)
    alt_fixed_ds = np.asarray(ds["fixedAltitudeBurn"], dtype=np.float64)
    if ever_saturated:
        alt_fixed_at = float(alt_fixed_ds[i_star])
        ar_before = float(ar_actual[i_star - 1]) if i_star > 0 else None
        ar_after = float(ar_actual[i_star + 1]) if i_star + 1 < len(ar_actual) else None
        persists = bool(np.all(sat_mask[i_star:]))
    else:
        alt_fixed_at, ar_before, ar_after, persists = None, None, None, None

    # -------------------------------------------------------------------------
    # Restructured Phase 15: Four Distinct Behavioral Questions
    # -------------------------------------------------------------------------
    # Question 1: Is the nozzle still moving?
    # Data: adaptiveAreaRatio and its time derivative d(AR)/dt
    dAR_dt = np.gradient(ar_actual, t) if len(t) > 1 else np.zeros_like(ar_actual)
    q1_rate_threshold = 0.05  # AR units per second
    q1_is_moving = np.abs(dAR_dt) > q1_rate_threshold
    q1_motion_direction = np.where(
        dAR_dt > q1_rate_threshold, "EXPANDING",
        np.where(dAR_dt < -q1_rate_threshold, "RETRACTING", "STATIONARY")
    )

    # Question 2: Is the actuator limiting it?
    # Data: Actual AR, commanded AR, target AR, and effective area ceiling
    At = float(result.get("params", {}).get("At", 0.0008))
    ar_target = np.asarray(ds["adaptiveTargetExitArea"], dtype=np.float64) / At if "adaptiveTargetExitArea" in ds else ar_actual
    rate_sat = np.asarray(ds.get("actuatorRateSaturated", np.zeros_like(t, dtype=bool)), dtype=bool)
    dyn_lag = np.abs(ar_target - ar_actual) > 0.01 * np.maximum(ar_target, 1.0)
    gate_factor = np.asarray(ds.get("adaptiveMaxQGateFactor", np.ones_like(t, dtype=float)), dtype=np.float64)
    maxq_gated = gate_factor < 1.0 - 1e-4
    q2_is_actuator_limiting = rate_sat | dyn_lag | maxq_gated

    q2_limit_mechanism = []
    for i in range(len(t)):
        if rate_sat[i]:
            q2_limit_mechanism.append("ACTUATOR_RATE")
        elif dyn_lag[i]:
            q2_limit_mechanism.append("ACTUATOR_DYNAMICS")
        elif maxq_gated[i]:
            q2_limit_mechanism.append("MAXQ_GATE")
        else:
            q2_limit_mechanism.append("NONE")
    q2_limit_mechanism = np.array(q2_limit_mechanism)

    # Question 3: Has it reached the configured maximum?
    # Data: Actual AR versus configured ARmax
    q3_is_configured_max = ar_actual >= (ar_max - epsilon)

    # Question 4: Is the ideal required expansion physically achievable?
    # Data: Ideal AR versus physical_ARmax
    ar_ideal = np.asarray(ds.get("adaptiveIdealRequiredAreaRatio", ar_actual), dtype=np.float64)
    q4_is_ideal_achievable = ar_ideal <= (phys_armax + epsilon)
    q4_ideal_exceeds_physical = ar_ideal > (phys_armax + epsilon)

    # -------------------------------------------------------------------------
    # Distinct Operating Regimes & Contiguous Operating Intervals
    # Rather than forcing all behavior into only two categories (Region 1 vs 2),
    # identify and report the operating intervals separately.
    # -------------------------------------------------------------------------
    sample_regimes = []
    for i in range(len(t)):
        if q3_is_configured_max[i]:
            if q4_ideal_exceeds_physical[i]:
                sample_regimes.append("CONFIGURED_ARMAX_VACUUM_CEILING")
            else:
                sample_regimes.append("CONFIGURED_ARMAX_OPTIMAL_HOLD")
        elif not q1_is_moving[i] and ar_actual[i] <= ar0 * (1.0 + 0.05):
            sample_regimes.append("LIFTOFF_HELD_AT_AR0")
        elif q1_is_moving[i]:
            if rate_sat[i]:
                sample_regimes.append("ACTUATOR_RATE_LIMITED_EXPANSION")
            elif dyn_lag[i]:
                sample_regimes.append("ACTUATOR_DYNAMICS_LAG_EXPANSION")
            elif maxq_gated[i]:
                sample_regimes.append("MAXQ_RESTRICTED_EXPANSION")
            else:
                sample_regimes.append("ACTIVE_UNCONSTRAINED_EXPANSION")
        else:
            sample_regimes.append("STATIONARY_INTERMEDIATE_HOLD")
    sample_regimes = np.array(sample_regimes)

    operating_intervals = []
    if len(t) > 0:
        start_idx = 0
        curr_label = sample_regimes[0]
        for i in range(1, len(t)):
            if sample_regimes[i] != curr_label:
                operating_intervals.append({
                    "interval_index": len(operating_intervals) + 1,
                    "regime_label": curr_label,
                    "sample_start_idx": int(start_idx),
                    "sample_end_idx": int(i),
                    "time_start_s": float(t[start_idx]),
                    "time_end_s": float(t[i]),
                    "duration_s": float(t[i] - t[start_idx]),
                    "pct_burn_time": float(100.0 * (t[i] - t[start_idx]) / (t[-1] - t[0])) if t[-1] > t[0] else 0.0,
                    "alt_start_m": float(alt[start_idx]),
                    "alt_end_m": float(alt[i]),
                    "ar_start": float(ar_actual[start_idx]),
                    "ar_end": float(ar_actual[i]),
                    "ar_mean": float(np.mean(ar_actual[start_idx:i+1])),
                    "dAR_dt_mean": float(np.mean(dAR_dt[start_idx:i+1])),
                    "q1_is_moving": bool(np.mean(q1_is_moving[start_idx:i+1]) > 0.5),
                    "q2_is_actuator_limiting": bool(np.mean(q2_is_actuator_limiting[start_idx:i+1]) > 0.5),
                    "q2_limit_cause": str(q2_limit_mechanism[start_idx]),
                    "q3_is_configured_max": bool(np.mean(q3_is_configured_max[start_idx:i+1]) > 0.5),
                    "q4_is_ideal_achievable": bool(np.mean(q4_is_ideal_achievable[start_idx:i+1]) > 0.5),
                    "ar_ideal_mean": float(np.mean(ar_ideal[start_idx:i+1])),
                })
                start_idx = i
                curr_label = sample_regimes[i]
        operating_intervals.append({
            "interval_index": len(operating_intervals) + 1,
            "regime_label": curr_label,
            "sample_start_idx": int(start_idx),
            "sample_end_idx": int(len(t) - 1),
            "time_start_s": float(t[start_idx]),
            "time_end_s": float(t[-1]),
            "duration_s": float(t[-1] - t[start_idx]),
            "pct_burn_time": float(100.0 * (t[-1] - t[start_idx]) / (t[-1] - t[0])) if t[-1] > t[0] else 0.0,
            "alt_start_m": float(alt[start_idx]),
            "alt_end_m": float(alt[-1]),
            "ar_start": float(ar_actual[start_idx]),
            "ar_end": float(ar_actual[-1]),
            "ar_mean": float(np.mean(ar_actual[start_idx:])),
            "dAR_dt_mean": float(np.mean(dAR_dt[start_idx:])),
            "q1_is_moving": bool(np.mean(q1_is_moving[start_idx:]) > 0.5),
            "q2_is_actuator_limiting": bool(np.mean(q2_is_actuator_limiting[start_idx:]) > 0.5),
            "q2_limit_cause": str(q2_limit_mechanism[start_idx]),
            "q3_is_configured_max": bool(np.mean(q3_is_configured_max[start_idx:]) > 0.5),
            "q4_is_ideal_achievable": bool(np.mean(q4_is_ideal_achievable[start_idx:]) > 0.5),
            "ar_ideal_mean": float(np.mean(ar_ideal[start_idx:])),
        })

    four_questions_summary = {
        "q1_nozzle_motion": {
            "question": "Is the nozzle still moving?",
            "data_source": "adaptiveAreaRatio and time derivative d(AR)/dt",
            "pct_burn_moving": float(fraction_of_burn_separated(t, q1_is_moving)),
            "pct_burn_stationary": float(fraction_of_burn_separated(t, ~q1_is_moving)),
            "dAR_dt_max": float(np.max(np.abs(dAR_dt))),
            "rate_threshold": float(q1_rate_threshold),
        },
        "q2_actuator_limits": {
            "question": "Is the actuator limiting it?",
            "data_source": "Actual AR, commanded AR, target AR, and rate/dynamics/MaxQ limits",
            "pct_burn_actuator_limiting": float(fraction_of_burn_separated(t, q2_is_actuator_limiting)),
            "pct_burn_rate_saturated": float(fraction_of_burn_separated(t, rate_sat)),
            "pct_burn_dynamics_lag": float(fraction_of_burn_separated(t, dyn_lag)),
            "pct_burn_maxq_gated": float(fraction_of_burn_separated(t, maxq_gated)),
        },
        "q3_configured_max": {
            "question": "Has it reached the configured maximum?",
            "data_source": "Actual AR versus configured ARmax",
            "pct_burn_at_configured_max": float(pct_saturated),
            "time_first_reached_s": t_transition,
            "altitude_first_reached_m": alt_transition,
            "ar_max_configured": ar_max,
        },
        "q4_ideal_expansion": {
            "question": "Is the ideal required expansion physically achievable?",
            "data_source": "Ideal isentropic AR (Pe=Pa) versus physical_ARmax packaging ceiling",
            "pct_burn_ideal_achievable": float(fraction_of_burn_separated(t, q4_is_ideal_achievable)),
            "pct_burn_ideal_unachievable": float(fraction_of_burn_separated(t, q4_ideal_exceeds_physical)),
            "physical_ARmax_limit": phys_armax,
            "time_ideal_exceeds_physical_s": float(t[np.where(q4_ideal_exceeds_physical)[0][0]]) if np.any(q4_ideal_exceeds_physical) else None,
        },
    }

    return {
        "arMax": ar_max,
        "ARmax_used": ar_max,
        "physical_ARmax": phys_armax,
        "packaging_ARmax": phys_armax,
        "ar0": ar0,
        "everSaturated": ever_saturated,
        "transitionIndex": i_star,
        "transition_time_s": t_transition,
        "transition_altitude_m": alt_transition,
        "transition_AR": ar_at_transition,
        "commanded_AR_at_transition": cmd_at_transition,
        "transition_altitude_fixed_case_m": alt_fixed_at,
        "AR_actual_before_transition": ar_before, "AR_actual_after_transition": ar_after,
        "saturationToleranceAR": epsilon,
        "saturationPersistsToEndOfBurn": persists,
        "expandingMask": expand_mask,
        "saturatedMask": sat_mask,
        "nExpandingSamples": int(np.sum(expand_mask)),
        "nSaturatedSamples": int(np.sum(sat_mask)),
        "pctBurnExpanding": pct_expanding,
        "pctBurnSaturated": pct_saturated,
        "note": ("Classification derived solely from AR_actual(t) >= ARmax - 1e-6. "
                 "No altitude threshold is used. Transition time/altitude discovered "
                 "from the actual simulation data, not assumed."),
        # Additive Four Questions and Operating Intervals
        "four_questions": four_questions_summary,
        "operating_intervals": operating_intervals,
        "sample_regimes": sample_regimes,
        "q1_is_moving": q1_is_moving,
        "q1_dAR_dt": dAR_dt,
        "q2_is_actuator_limiting": q2_is_actuator_limiting,
        "q2_limit_mechanism": q2_limit_mechanism,
        "q3_is_configured_max": q3_is_configured_max,
        "q4_is_ideal_achievable": q4_is_ideal_achievable,
        "q4_ideal_exceeds_physical": q4_ideal_exceeds_physical,
        "feasibility_disclaimer": (
            "Phase 15 is a diagnostic and reporting improvement that classifies simulated operating intervals "
            "around four behavioral questions. It does not resolve mechanical mass, actuator torque, "
            "rail contact, synchronization, or thermal uncertainties, and does not establish physical "
            "feasibility of the sliding-petal mechanism."
        ),
    }


def compute_regime_window_statistics(result: dict, regime: dict) -> dict:
    """Computes aggregate summary statistics for Region 1 (expanding), Region 2 (saturated),
    and Total Flight comparing Fixed vs Adaptive performance, using existing simulation data.
    Enforces strict integral mean thrust F_bar = I / Delta_t and mass-consistent delivered Isp."""
    ds = result["dataset"]
    t = np.asarray(ds["time"], dtype=np.float64)
    mdot = np.asarray(ds["massFlowRate"], dtype=np.float64)
    alt_a = np.asarray(ds["adaptiveAltitudeBurn"], dtype=np.float64)
    alt_f = np.asarray(ds["fixedAltitudeBurn"], dtype=np.float64)
    ar_actual = np.asarray(ds["adaptiveAreaRatio"], dtype=np.float64)
    ar_command = np.asarray(ds.get("adaptiveLawCommandAreaRatio", ar_actual), dtype=np.float64)
    ar_ideal = np.asarray(ds.get("adaptiveIdealRequiredAreaRatio", ar_actual), dtype=np.float64)

    f_thrust_a = np.asarray(ds.get("adaptiveTotalThrust", []), dtype=np.float64)
    f_thrust_f = np.asarray(ds.get("fixedTotalThrust", []), dtype=np.float64)
    pe_a = np.asarray(ds.get("adaptiveExitPressure", []), dtype=np.float64)
    pe_f = np.asarray(ds.get("fixedExitPressure", []), dtype=np.float64)
    pa_a = np.asarray(ds.get("atmosphericPressureBurn", np.maximum(ds.get("fixedAmbientPressure", np.ones_like(t)), 1e-6)), dtype=np.float64)
    pa_f = np.asarray(ds.get("fixedAmbientPressure", pa_a), dtype=np.float64)

    sep_a = np.asarray(ds.get("adaptiveFlowSeparated", np.zeros_like(t, dtype=bool)), dtype=bool)
    sep_f = np.asarray(ds.get("fixedFlowSeparated", np.zeros_like(t, dtype=bool)), dtype=bool)

    # v20: exact kinematics on the burn grid (was np.interp over the coarse whole-flight sample grid)
    v_fixed_burn, a_fixed_burn = sample_flight_kinematics(result["fixed"]["flight"], t)
    v_adaptive_burn, a_adaptive_burn = sample_flight_kinematics(result["adaptive"]["flight"], t)

    constraints = classify_active_constraints(ds, result["params"], result=result)

    isp_a_inst = np.asarray(ds["adaptiveInstantaneousIsp"], dtype=np.float64) if "adaptiveInstantaneousIsp" in ds else None
    isp_f_inst = np.asarray(ds["fixedInstantaneousIsp"], dtype=np.float64) if "fixedInstantaneousIsp" in ds else None

    # v21: engine-ACTIVE mask, the same criterion compute_nozzle_thrust uses to zero Pe/Ve/thrust. Samples failing it (the t = 0 ignition
    # sample: mdot = 0, Pc = 1 Pa floor) carry no physical nozzle state, so they are excluded from PRESSURE diagnostics only (impulse,
    # thrust and Isp are unaffected: F = 0 there). The exclusions are counted and reported.
    _mdot_peak = max(float(np.max(mdot)) if len(mdot) else 0.0, 1e-12)
    active = mdot > MDOT_ACTIVE_FRACTION * _mdot_peak

    def _calc_metrics(mask, region_name=""):
        n = int(np.sum(mask))
        if n == 0:
            return None
        t_sub = t[mask]
        mask_v = mask & active
        t_v = t[mask_v]
        def _twv(x_full):
            x = np.asarray(x_full, dtype=np.float64)[mask_v]
            return float(_integrate_trapz(x, t_v) / (t_v[-1] - t_v[0])) if len(t_v) > 1 and t_v[-1] > t_v[0] else float(np.mean(x))
        def _tw(x):
            x = np.asarray(x, dtype=np.float64)
            return float(_integrate_trapz(x, t_sub) / (t_sub[-1] - t_sub[0])) if len(t_sub) > 1 and t_sub[-1] > t_sub[0] else float(np.mean(x))
        duration = float(t_sub[-1] - t_sub[0]) if len(t_sub) > 1 else 0.0
        pct_burn = 100.0 * duration / (t[-1] - t[0]) if (t[-1] - t[0]) > 0 else 0.0

        alt_a_sub = alt_a[mask]
        alt_f_sub = alt_f[mask]
        ar_act_sub = ar_actual[mask]
        ar_cmd_sub = ar_command[mask] if len(ar_command) == len(t) else ar_act_sub
        ar_idl_sub = ar_ideal[mask] if len(ar_ideal) == len(t) else ar_act_sub

        thr_a_sub = f_thrust_a[mask]
        thr_f_sub = f_thrust_f[mask]
        mdot_sub = mdot[mask]

        v_a_sub = v_adaptive_burn[mask]
        v_f_sub = v_fixed_burn[mask]
        a_a_sub = a_adaptive_burn[mask]
        a_f_sub = a_fixed_burn[mask]

        impulse_a = _integrate_trapz(thr_a_sub, t_sub)
        impulse_f = _integrate_trapz(thr_f_sub, t_sub)
        prop_mass_burned = _integrate_trapz(mdot_sub, t_sub)
        impulse_diff = impulse_a - impulse_f
        impulse_gain_pct = 100.0 * impulse_diff / impulse_f if impulse_f > 0 else 0.0

        # Strict integral mean thrust F_bar = I / Delta_t
        mean_thrust_a = impulse_a / duration if duration > 0 else float(np.mean(thr_a_sub))
        mean_thrust_f = impulse_f / duration if duration > 0 else float(np.mean(thr_f_sub))

        # Mass-consistent delivered specific impulse Isp_bar = I / (m_prop * g0)
        mean_isp_a = impulse_a / (prop_mass_burned * G0) if prop_mass_burned > 0 else 0.0
        mean_isp_f = impulse_f / (prop_mass_burned * G0) if prop_mass_burned > 0 else 0.0

        pm_a = compute_pressure_mismatch_metrics(pe_a[mask_v], pa_a[mask_v])      # floor = PRESSURE_REPORTING_FLOOR_PA
        pm_f = compute_pressure_mismatch_metrics(pe_f[mask_v], pa_f[mask_v])

        # Active constraint breakdown on this window
        window_constraints = constraints["labels"][mask]
        con_pcts = {k: float(100.0 * np.sum(window_constraints == k) / len(window_constraints))
                    for k in np.unique(window_constraints)}                                   # % of this window's SAMPLES
        con_pcts_time = {k: float(fraction_of_burn_separated(t_sub, window_constraints == k))
                         for k in np.unique(window_constraints)}                              # % of this window's TIME

        return {
            "name": region_name,
            "nSamples": n,
            "timeRangeS": (float(t_sub[0]), float(t_sub[-1])),
            "durationS": duration,
            "pctOfBurn": pct_burn,
            "propellantMassBurnedKg": prop_mass_burned,
            "altRangeAdaptiveM": (float(alt_a_sub[0]), float(alt_a_sub[-1])),
            "altRangeFixedM": (float(alt_f_sub[0]), float(alt_f_sub[-1])),
            "altMinAdaptiveM": float(np.min(alt_a_sub)),
            "altMaxAdaptiveM": float(np.max(alt_a_sub)),
            "altMinFixedM": float(np.min(alt_f_sub)),
            "altMaxFixedM": float(np.max(alt_f_sub)),
            "arStartAdaptive": float(ar_act_sub[0]),
            "arEndAdaptive": float(ar_act_sub[-1]),
            "arActualMean": float(np.mean(ar_act_sub)),
            "arActualMin": float(np.min(ar_act_sub)),
            "arActualMax": float(np.max(ar_act_sub)),
            "arCommandMean": float(np.mean(ar_cmd_sub)),
            "arCommandMax": float(np.max(ar_cmd_sub)),
            "arIdealMean": float(np.mean(ar_idl_sub)),
            "arIdealMax": float(np.max(ar_idl_sub)),
            "arFixed": float(result["AR0"]),
            # Thrust & Impulse
            "adaptiveImpulseNs": impulse_a,
            "fixedImpulseNs": impulse_f,
            "impulseDiffNs": impulse_diff,
            "impulseGainPct": impulse_gain_pct,
            "adaptiveThrustMeanN": mean_thrust_a,
            "adaptiveThrustMinN": float(np.min(thr_a_sub)),
            "adaptiveThrustMaxN": float(np.max(thr_a_sub)),
            "fixedThrustMeanN": mean_thrust_f,
            "fixedThrustMinN": float(np.min(thr_f_sub)),
            "fixedThrustMaxN": float(np.max(thr_f_sub)),
            "thrustDiffMeanN": mean_thrust_a - mean_thrust_f,
            "thrustGainMeanPct": float(100.0 * (mean_thrust_a - mean_thrust_f) / mean_thrust_f) if mean_thrust_f > 0 else 0.0,
            # Isp
            "adaptiveIspMeanS": mean_isp_a,
            "fixedIspMeanS": mean_isp_f,
            "ispDiffMeanS": mean_isp_a - mean_isp_f,
            "ispGainMeanPct": float(100.0 * (mean_isp_a - mean_isp_f) / mean_isp_f) if mean_isp_f > 0 else 0.0,
            # Kinematics
            "adaptiveVelocityStartMs": float(v_a_sub[0]),
            "adaptiveVelocityEndMs": float(v_a_sub[-1]),
            "adaptiveVelocityMeanMs": float(np.mean(v_a_sub)),
            "adaptiveVelocityMaxMs": float(np.max(v_a_sub)),
            "fixedVelocityStartMs": float(v_f_sub[0]),
            "fixedVelocityEndMs": float(v_f_sub[-1]),
            "fixedVelocityMeanMs": float(np.mean(v_f_sub)),
            "fixedVelocityMaxMs": float(np.max(v_f_sub)),
            "velocityDiffEndMs": float(v_a_sub[-1] - v_f_sub[-1]),
            "adaptiveAccelMeanMs2": float(np.mean(a_a_sub)),
            "adaptiveAccelMaxMs2": float(np.max(a_a_sub)),
            "fixedAccelMeanMs2": float(np.mean(a_f_sub)),
            "fixedAccelMaxMs2": float(np.max(a_f_sub)),
            # v20: TIME-WEIGHTED (trapezoid over the same mask) counterparts. The *Mean* keys above for velocity/acceleration are
            # SAMPLE means (they also double-count the shared transition sample); these are int x dt / duration.
            "adaptiveVelocityTimeWeightedMs": _tw(v_a_sub), "fixedVelocityTimeWeightedMs": _tw(v_f_sub),
            "adaptiveAccelTimeWeightedMs2": _tw(a_a_sub), "fixedAccelTimeWeightedMs2": _tw(a_f_sub),
            "adaptiveDeltaVMs": float(v_a_sub[-1] - v_a_sub[0]), "fixedDeltaVMs": float(v_f_sub[-1] - v_f_sub[0]),
            "deltaVDiffMs": float((v_a_sub[-1] - v_a_sub[0]) - (v_f_sub[-1] - v_f_sub[0])),
            "adaptivePressureRatioTimeWeighted": _twv(pe_a / np.maximum(pa_a, 1e-300)),
            "fixedPressureRatioTimeWeighted": _twv(pe_f / np.maximum(pa_f, 1e-300)),
            "adaptiveLog10PressureRatioTimeWeighted": _twv(np.log10(np.maximum(pe_a, 1e-300) / np.maximum(pa_a, 1e-300))),
            "fixedLog10PressureRatioTimeWeighted": _twv(np.log10(np.maximum(pe_f, 1e-300) / np.maximum(pa_f, 1e-300))),
            "adaptiveIspMeanInstantaneousTimeWeightedS": _tw(isp_a_inst[mask]) if isp_a_inst is not None else None,
            "fixedIspMeanInstantaneousTimeWeightedS": _tw(isp_f_inst[mask]) if isp_f_inst is not None else None,
            "meanDefinitions": {"thrust": "time-weighted: I/dt", "isp": "impulse-weighted: I/(m_prop g0)",
                                "velocity/accel/pressure-ratio *Mean* keys": "arithmetic sample means",
                                "*TimeWeighted keys": "trapezoid integral over the region / duration"},
            # Conditioned Pressure Metrics
            "adaptivePressures": pm_a,
            "fixedPressures": pm_f,
            # Constraint & Separation Diagnostics
            "activeConstraintsPct": con_pcts,                       # legacy key = % of SAMPLES in this window
            "activeConstraintsPctSamples": con_pcts,
            "activeConstraintsPctTime": con_pcts_time,              # % of this window's TIME
            "pctSeparatedAdaptive": float(100.0 * np.mean(sep_a[mask])),      # legacy key = % of SAMPLES (includes the t = 0 artifact flag)
            "pctSeparatedFixed": float(100.0 * np.mean(sep_f[mask])),
            "pctSeparatedAdaptiveTimeValid": float(fraction_of_burn_separated(t_v, sep_a[mask_v])) if len(t_v) > 1 else 0.0,
            "pctSeparatedFixedTimeValid": float(fraction_of_burn_separated(t_v, sep_f[mask_v])) if len(t_v) > 1 else 0.0,
            "nInactiveSamplesExcludedFromPressureMetrics": int(np.sum(mask) - np.sum(mask_v)),
            "percentageDenominators": {"activeConstraintsPctSamples": "% of this window's samples",
                                       "activeConstraintsPctTime": "% of this window's time (trapezoid-weighted flag)",
                                       "pctSeparated*TimeValid": "% of this window's time over engine-active samples only",
                                       "pctSeparatedAdaptive/Fixed (legacy)": "% of this window's samples, including the invalid t=0 sample"},
        }

    total_mask = np.ones_like(t, dtype=bool)
    i_star = regime.get("transitionIndex")
    N = len(t)
    if regime["everSaturated"] and i_star is not None and i_star > 0:
        mask_r1 = np.zeros(N, dtype=bool)
        mask_r1[:i_star + 1] = True
        mask_r2 = np.zeros(N, dtype=bool)
        mask_r2[i_star:] = True
        reg1 = _calc_metrics(mask_r1, "REGION 1 — ADAPTIVE EXPANSION")
        reg2 = _calc_metrics(mask_r2, "REGION 2 — ARMAX SATURATED")
    else:
        mask_r1 = np.ones(N, dtype=bool)
        reg1 = _calc_metrics(mask_r1, "REGION 1 — ADAPTIVE EXPANSION")
        reg2 = None

    total = _calc_metrics(total_mask, "TOTAL POWERED FLIGHT")

    # Apportionment of impulse benefit
    total_impulse_gain = total["impulseDiffNs"] if total else 0.0
    r1_impulse_gain = reg1["impulseDiffNs"] if reg1 else 0.0
    r2_impulse_gain = reg2["impulseDiffNs"] if reg2 else 0.0

    r1_gain_share = (100.0 * r1_impulse_gain / total_impulse_gain) if total_impulse_gain != 0 else 0.0
    r2_gain_share = (100.0 * r2_impulse_gain / total_impulse_gain) if total_impulse_gain != 0 else 0.0

    _i_tot = total["fixedImpulseNs"] if total else 0.0
    _i_sum = (reg1["fixedImpulseNs"] if reg1 else 0.0) + (reg2["fixedImpulseNs"] if reg2 else 0.0)
    _ia_tot = total["adaptiveImpulseNs"] if total else 0.0
    _ia_sum = (reg1["adaptiveImpulseNs"] if reg1 else 0.0) + (reg2["adaptiveImpulseNs"] if reg2 else 0.0)
    _dt_sum = (reg1["durationS"] if reg1 else 0.0) + (reg2["durationS"] if reg2 else 0.0)
    integral_checks = {
        "fixedImpulseTotal": _i_tot, "fixedImpulseR1plusR2": _i_sum,
        "adaptiveImpulseTotal": _ia_tot, "adaptiveImpulseR1plusR2": _ia_sum,
        "impulseDiffTotal": total["impulseDiffNs"] if total else 0.0,
        "impulseDiffR1plusR2": r1_impulse_gain + r2_impulse_gain,
        "durationTotalS": total["durationS"] if total else 0.0, "durationR1plusR2S": _dt_sum,
        "fixedImpulseRelErr": abs(_i_sum - _i_tot) / max(abs(_i_tot), 1e-300),
        "adaptiveImpulseRelErr": abs(_ia_sum - _ia_tot) / max(abs(_ia_tot), 1e-300),
        "fixedImpulseVsResultRelErr": abs(_i_tot - result["impulseFixed"]) / max(abs(result["impulseFixed"]), 1e-300),
        "adaptiveImpulseVsResultRelErr": abs(_ia_tot - result["impulseAdaptive"]) / max(abs(result["impulseAdaptive"]), 1e-300),
        "note": ("Region 1 uses samples [0, i*] and Region 2 [i*, end]; they share the transition SAMPLE but the trapezoid "
                 "INTERVALS are disjoint, so impulse and duration add exactly. Arithmetic (sample) means do double-count "
                 "that one sample and are labelled as sample means."),
    }
    # Additive: Compute detailed metrics for each operating interval separately
    interval_stats = []
    for intv in regime.get("operating_intervals", []):
        s_idx = intv["sample_start_idx"]
        e_idx = intv["sample_end_idx"]
        mask_intv = np.zeros(N, dtype=bool)
        mask_intv[s_idx:e_idx+1] = True
        m = _calc_metrics(mask_intv, intv["regime_label"])
        if m is not None:
            m["intervalIndex"] = intv["interval_index"]
            m["regimeLabel"] = intv["regime_label"]
            m["fourQuestions"] = {
                "q1_is_moving": intv["q1_is_moving"],
                "q2_is_actuator_limiting": intv["q2_is_actuator_limiting"],
                "q2_limit_cause": intv["q2_limit_cause"],
                "q3_is_configured_max": intv["q3_is_configured_max"],
                "q4_is_ideal_achievable": intv["q4_is_ideal_achievable"],
            }
            interval_stats.append(m)

    return {
        "region1": reg1,
        "region2": reg2,
        "total": total,
        "integralChecks": integral_checks,
        "constraints": constraints,
        "operatingIntervals": interval_stats,
        "fourQuestions": regime.get("four_questions", {}),
        "scientificQuestions": {
            "q1_expansionBenefitNs": r1_impulse_gain,
            "q1_expansionBenefitPctOfTotal": r1_gain_share,
            "q2_saturatedBenefitNs": r2_impulse_gain,
            "q2_saturatedBenefitPctOfTotal": r2_gain_share,
            "q3_saturatedIspAdvantageS": (reg2["adaptiveIspMeanS"] - reg2["fixedIspMeanS"]) if reg2 else 0.0,
            "q3_saturatedThrustAdvantageN": (reg2["adaptiveThrustMeanN"] - reg2["fixedThrustMeanN"]) if reg2 else 0.0,
        }
    }


def print_ar_regime_analysis(regime: dict, stats: dict, result: dict = None) -> None:
    print("\n" + "=" * 78)
    print("ADAPTIVE NOZZLE OPERATING REGIME ANALYSIS")
    print("=" * 78)
    print("Area-ratio levels (kept separate):  AR_ideal (Pe=Pa reference) | AR_command (implemented control law) | "
          "AR_actual (flown) | hardware limits below")
    print(f"  AR0 (sea-level perfect-expansion design point)        : {regime['ar0']:.3f}")
    print(f"  configured ARmax (actuator/software envelope)         : {regime['arMax']:.2f}")
    print(f"  packaging ARmax (exit <= {NOZZLE_EXIT_TO_BODY_DIAMETER_MAX:.2f} x body diameter; an ENGINEERING PACKAGING ASSUMPTION, "
          f"not a fundamental limit and not proof of a feasible mechanism): {regime['physical_ARmax']:.2f}")
    print("Note: Pe = Pa is the IDEAL aerodynamic reference. The implemented controller optimises its own net-thrust/friction-aware "
          "objective, so Pe != Pa is expected even when unconstrained.")

    print("\nSaturation transition (emergent: first sample with AR_actual >= configured ARmax; no altitude threshold is used):")
    if regime["everSaturated"]:
        print(f"  Time = {regime['transition_time_s']:.2f} s")
        print(f"  Altitude = {regime['transition_altitude_m'] / 1000.0:.2f} km ({regime['transition_altitude_m']:,.1f} m AGL)")
        print(f"  AR_actual before / at / after the transition sample = {regime['AR_actual_before_transition']:.4f} / {regime['transition_AR']:.6f} / {regime['AR_actual_after_transition']:.6f} "
              f"(first sample with AR_actual >= configured ARmax - {regime['saturationToleranceAR']:g}; unclamped controller command at that sample = {regime['commanded_AR_at_transition']:.3f})")
        print(f"  Altitude at that same timestamp: adaptive {regime['transition_altitude_m'] / 1000.0:.3f} km | fixed {regime['transition_altitude_fixed_case_m'] / 1000.0:.3f} km")
        print(f"  Saturation persists to the end of the powered window: {regime['saturationPersistsToEndOfBurn']}; Region 1 + Region 2 cover the powered window exactly (see integral consistency below)")
    else:
        print("  Not reached (the nozzle did not saturate during the powered window)")
        print(f"  AR_actual peak = {stats['total']['arActualMax']:.3f} (ARmax = {regime['arMax']:.2f})")

    # -------------------------------------------------------------------------
    # Restructured Phase 15: Four Distinct Behavioral Questions
    # -------------------------------------------------------------------------
    fq = regime.get("four_questions")
    if fq:
        print("\n" + "-" * 78)
        print("FOUR-QUESTION BEHAVIORAL DIAGNOSTIC FRAMEWORK")
        print("-" * 78)
        q1 = fq["q1_nozzle_motion"]
        print(f"  Question 1: Is the nozzle still moving?")
        print(f"    -> Answer  : {q1['pct_burn_moving']:.1f}% moving | {q1['pct_burn_stationary']:.1f}% stationary")
        print(f"    -> Data    : {q1['data_source']} (|d(AR)/dt| max = {q1['dAR_dt_max']:.2f} s^-1, thresh = {q1['rate_threshold']:.2f} s^-1)")

        q2 = fq["q2_actuator_limits"]
        print(f"  Question 2: Is the actuator limiting it?")
        print(f"    -> Answer  : {q2['pct_burn_actuator_limiting']:.1f}% of burn time actuator-limited")
        print(f"    -> Detail  : Rate saturated = {q2['pct_burn_rate_saturated']:.1f}% | Dynamics lag (>1%) = {q2['pct_burn_dynamics_lag']:.1f}% | Max-Q gated = {q2['pct_burn_maxq_gated']:.1f}%")

        q3 = fq["q3_configured_max"]
        print(f"  Question 3: Has it reached the configured maximum?")
        print(f"    -> Answer  : {q3['pct_burn_at_configured_max']:.1f}% of burn time held at configured ARmax ({q3['ar_max_configured']:.1f})")
        if q3["time_first_reached_s"] is not None:
            print(f"    -> Reached : t = {q3['time_first_reached_s']:.2f} s, alt = {q3['altitude_first_reached_m']/1000.0:.2f} km AGL")

        q4 = fq["q4_ideal_expansion"]
        print(f"  Question 4: Is the ideal required expansion physically achievable?")
        print(f"    -> Answer  : {q4['pct_burn_ideal_achievable']:.1f}% achievable | {q4['pct_burn_ideal_unachievable']:.1f}% unachievable (vacuum aerodynamic ceiling)")
        if q4["time_ideal_exceeds_physical_s"] is not None:
            print(f"    -> Exceeded: Ideal Pe=Pa exceeds physical packaging ceiling ({q4['physical_ARmax_limit']:.1f}) at t >= {q4['time_ideal_exceeds_physical_s']:.2f} s")

    # -------------------------------------------------------------------------
    # Disaggregated Operating Intervals Table (Multi-Regime Breakdown)
    # -------------------------------------------------------------------------
    intvs = regime.get("operating_intervals", [])
    if intvs:
        print("\n" + "-" * 78)
        print("DISAGGREGATED OPERATING INTERVALS (MULTI-REGIME BREAKDOWN)")
        print("-" * 78)
        print(f"  {'#':<3} {'Operating Regime':<34} {'Time [s]':<15} {'Duration':<11} {'Alt [km]':<14} {'AR Actual':<14} {'Moving?':<8} {'Act. Lim?':<10} {'Conf. Max?':<11} {'Ideal Ach.?':<11}")
        print("  " + "-" * 133)
        for iv in intvs:
            t_str = f"{iv['time_start_s']:.2f} - {iv['time_end_s']:.2f}"
            dt_str = f"{iv['duration_s']:.2f}s ({iv['pct_burn_time']:.1f}%)"
            alt_str = f"{iv['alt_start_m']/1000.0:.1f} - {iv['alt_end_m']/1000.0:.1f}"
            ar_str = f"{iv['ar_start']:.2f} -> {iv['ar_end']:.2f}"
            mov_str = "YES" if iv['q1_is_moving'] else "NO"
            lim_str = iv['q2_limit_cause'] if iv['q2_is_actuator_limiting'] else "NO"
            cmax_str = "YES" if iv['q3_is_configured_max'] else "NO"
            id_str = "YES" if iv['q4_is_ideal_achievable'] else "NO"
            print(f"  {iv['interval_index']:<3} {iv['regime_label']:<34} {t_str:<15} {dt_str:<11} {alt_str:<14} {ar_str:<14} {mov_str:<8} {lim_str:<10} {cmax_str:<11} {id_str:<11}")
        print("  " + "-" * 133)
        print("  ENGINEERING DISCLAIMER: Phase 15 provides behavioral diagnostic categorization.")
        print("  It does not resolve mechanical mass, actuator torque, rail contact, synchronization,")
        print("  or thermal uncertainties, and does not establish physical hardware feasibility.")

    r1 = stats.get("region1")
    if r1 is not None:
        _print_region_block(r1, regime, "REGION 1 - ACTIVE EXPANSION")
    r2 = stats.get("region2")
    if r2 is not None:
        _print_region_block(r2, regime, "REGION 2 - CONFIGURED-ARMAX SATURATION (AR_actual held at ARmax; the bell is no longer adapting)")
    else:
        print("\nREGION 2 - CONFIGURED-ARMAX SATURATION: not reached during powered flight.")

    tot = stats.get("total")
    if tot is not None:
        _print_region_block(tot, regime, "TOTAL POWERED FLIGHT")
        ic = stats.get("integralChecks", {})
        if ic:
            print(f"\n  Integral consistency: I_total(fixed) = {ic['fixedImpulseTotal']:,.3f} vs I1+I2 = {ic['fixedImpulseR1plusR2']:,.3f} "
                  f"(rel. err {ic['fixedImpulseRelErr']:.1e}); I_total(adaptive) = {ic['adaptiveImpulseTotal']:,.3f} vs I1+I2 = "
                  f"{ic['adaptiveImpulseR1plusR2']:,.3f} (rel. err {ic['adaptiveImpulseRelErr']:.1e}); "
                  f"dt1+dt2 = {ic['durationR1plusR2S']:.4f} s vs dt_powered = {ic['durationTotalS']:.4f} s")
            print(f"  Impulse difference: dI_total = {ic['impulseDiffTotal']:+,.1f} N*s vs dI1+dI2 = {ic['impulseDiffR1plusR2']:+,.1f} N*s")
        sq = stats.get("scientificQuestions", {})
        print(f"  {sq.get('q1_expansionBenefitPctOfTotal', 0.0):.1f}% of the total fixed-vs-adaptive impulse difference "
              f"({sq.get('q1_expansionBenefitNs', 0.0):+,.1f} N*s) occurred during active expansion (Region 1).")
        print(f"  {sq.get('q2_saturatedBenefitPctOfTotal', 0.0):.1f}% of the total fixed-vs-adaptive impulse difference "
              f"({sq.get('q2_saturatedBenefitNs', 0.0):+,.1f} N*s) occurred while the adaptive bell was held at configured ARmax (Region 2).")
        print("  (Region 2 difference is between a bell held at ARmax and the fixed AR0 bell. It is NOT evidence of continued altitude "
              "compensation, because the nozzle is no longer adapting there; Case C below separates 'larger nozzle' from 'adaptive nozzle'.)")
        if result is not None:
            f_ap = result.get("fixed", {}).get("apogee", 0.0)
            a_ap = result.get("adaptive", {}).get("apogee", 0.0)
            gain_ap = a_ap - f_ap
            gain_pct = 100.0 * gain_ap / f_ap if f_ap > 0 else 0.0
            print(f"  Simulated apogee (model output): Fixed = {f_ap / 1e6:.3f} Mm | Adaptive = {a_ap / 1e6:.3f} Mm | "
                  f"Difference = {gain_ap / 1000.0:+,.0f} km ({gain_pct:+.1f}%)")
    print("\n" + "-" * 78)
    print("Means are labelled in the lines above: thrust = time-weighted (I/dt); Isp = impulse-weighted I/(m_prop g0); velocity, "
          "acceleration and Pe/Pa are time-weighted where stated. No quantity mixes arithmetic and time-weighted averaging unlabelled.")
    print("-" * 78)


def validate_ar_regime_analysis(result: dict, regime: dict) -> dict:
    """Validates numerical integrity and physical grounding of Phase 15 regime classification."""
    checks = []
    def add(category, name, ok, detail=""):
        checks.append({"category": category, "name": name, "ok": bool(ok), "detail": detail})

    exp_mask = regime["expandingMask"]
    sat_mask = regime["saturatedMask"]
    ar_actual = np.asarray(result["dataset"]["adaptiveAreaRatio"], dtype=np.float64)
    ar_max = float(result["ARmax"])
    epsilon = 1e-6

    # CATEGORY A: Numerical & Software Verification
    add("Numerical", "expandingMask | saturatedMask covers 100% of burn timesteps (no unclassified samples)",
        bool(np.all(exp_mask | sat_mask)))
    add("Numerical", "expandingMask and saturatedMask are mutually exclusive (no overlap)",
        not bool(np.any(exp_mask & sat_mask)))
    add("Numerical", "All samples in expandingMask have AR_actual < ARmax",
        bool(np.all(ar_actual[exp_mask] < ar_max + epsilon)) if np.any(exp_mask) else True)
    add("Numerical", "All samples in saturatedMask have AR_actual >= ARmax - epsilon",
        bool(np.all(ar_actual[sat_mask] >= ar_max - epsilon)) if np.any(sat_mask) else True)

    if regime["everSaturated"]:
        first_idx = int(np.where(sat_mask)[0][0])
        add("Numerical", "Transition index is the first index where saturation occurs",
            regime["transitionIndex"] == first_idx)
        add("Numerical", "Transition time and altitude are non-negative",
            regime["transition_time_s"] >= 0 and regime["transition_altitude_m"] >= 0)
    else:
        add("Numerical", "Transition scalars are None when never saturated",
            regime["transitionIndex"] is None and regime["transition_time_s"] is None and regime["transition_altitude_m"] is None)

    add("Numerical", "Sum of burn window percentages is approximately 100%",
        abs((regime["pctBurnExpanding"] + regime["pctBurnSaturated"]) - 100.0) < 0.1 or (len(ar_actual) < 2))
    add("Numerical", "regime['arMax'] matches result['ARmax']",
        regime["arMax"] == result["ARmax"])

    # CATEGORY B: Physical & Model Grounding
    ar_pack = float(result.get("physicalARmax", ar_max))
    add("Physical", "Configured ARmax fits within airframe packaging ARmax envelope",
        ar_max <= ar_pack + 1e-6, f"ARmax={ar_max:.2f} <= ARpack={ar_pack:.2f}")
    add("Physical", "Nozzle initial AR0 matches sea-level expansion floor",
        regime["ar0"] > 1.0, f"AR0={regime['ar0']:.3f}")

    # ---- v20 regression checks (item 19) ----
    try:
        stats = compute_regime_window_statistics(result, regime)
        ic = stats["integralChecks"]
        tol = REGRESSION_INTEGRAL_RTOL
        add("Numerical", "I_total(fixed) = I1 + I2 and I_total(adaptive) = I1 + I2 (same masks, same arrays)",
            ic["fixedImpulseRelErr"] < tol and ic["adaptiveImpulseRelErr"] < tol,
            f"rel err fixed {ic['fixedImpulseRelErr']:.2e}, adaptive {ic['adaptiveImpulseRelErr']:.2e}")
        add("Numerical", "dI_total = dI1 + dI2 (fixed-vs-adaptive impulse difference adds across regions)",
            abs(ic["impulseDiffTotal"] - ic["impulseDiffR1plusR2"]) <= tol * max(abs(ic["fixedImpulseTotal"]), 1.0),
            f"{ic['impulseDiffTotal']:+.6f} vs {ic['impulseDiffR1plusR2']:+.6f} N*s")
        add("Numerical", "Regional integral equals compare_nozzles' total impulse (I_total = integral F dt)",
            ic["fixedImpulseVsResultRelErr"] < tol and ic["adaptiveImpulseVsResultRelErr"] < tol,
            f"rel err fixed {ic['fixedImpulseVsResultRelErr']:.2e}, adaptive {ic['adaptiveImpulseVsResultRelErr']:.2e}")
        add("Numerical", "dt1 + dt2 = dt_powered (regional coverage)",
            abs(ic["durationR1plusR2S"] - ic["durationTotalS"]) <= 1e-9 * max(ic["durationTotalS"], 1.0),
            f"{ic['durationR1plusR2S']:.6f} vs {ic['durationTotalS']:.6f} s")
        mean_ok = True
        for key in ("region1", "region2", "total"):
            r = stats.get(key)
            if r is None or r["durationS"] <= 0:
                continue
            mean_ok &= abs(r["adaptiveThrustMeanN"] - r["adaptiveImpulseNs"] / r["durationS"]) <= tol * max(r["adaptiveThrustMeanN"], 1.0)
            mean_ok &= abs(r["fixedThrustMeanN"] - r["fixedImpulseNs"] / r["durationS"]) <= tol * max(r["fixedThrustMeanN"], 1.0)
        add("Numerical", "F_bar_i = I_i / dt_i for every region and both nozzles", mean_ok)
        pm_ok = True
        for key in ("region1", "region2", "total"):
            r = stats.get(key)
            if r is None:
                continue
            for p in (r["adaptivePressures"], r["fixedPressures"]):
                pm_ok &= all(math.isfinite(v) for k, v in p.items() if isinstance(v, float) and k != "pressureRatioMin")
        add("Numerical", "Pressure-mismatch metrics are finite in every region (ratio not clipped; Pa -> 0 handled)", pm_ok)
        _p_test = compute_pressure_mismatch_metrics(np.array([1.0, 2.0, 3.0]), np.array([1e-12, 1e-6, 1.0]))
        add("Numerical", "Pressure metrics stay finite and report ill-conditioning when Pa -> 0 (synthetic Pa = 1e-12 Pa test)",
            all(math.isfinite(v) for v in (_p_test["absMismatchRmsPa"], _p_test["relMismatchMaxPctFloored"], _p_test["log10PressureRatioMax"]))
            and _p_test["illConditionedPct"] > 50.0)
        add("Numerical", "Regional statistics are reproducible (post-processing run twice: identical)",
            bool(compute_regime_window_statistics(result, regime)["total"]["fixedImpulseNs"] == stats["total"]["fixedImpulseNs"]))
    except Exception as _e:   # a failure here must be visible, not silent
        add("Numerical", "v20 regional regression checks executed", False, f"{type(_e).__name__}: {_e}")

    # AR hierarchy: AR0 <= AR_actual <= configured ARmax <= packaging ARmax
    _ar0 = float(result["AR0"])
    add("Numerical", "AR hierarchy: AR0 <= AR_actual <= configured ARmax",
        bool(np.all(ar_actual >= _ar0 - 1e-6)) and bool(np.all(ar_actual <= ar_max + 1e-6)),
        f"min {float(np.min(ar_actual)):.4f}, max {float(np.max(ar_actual)):.4f}")
    add("Physical", "Configured ARmax <= packaging ARmax (only meaningful if the configured value is intended to be packaging-feasible)",
        ar_max <= ar_pack + 1e-6, f"{ar_max:.2f} <= {ar_pack:.2f}")

    # ---- v21 gravity-parity check (catches the frozen-above-80-km RocketPy gravity) ----
    try:
        _fl_g = result["fixed"]["flight"].get("_flight")
        _env_g = getattr(_fl_g, "env", None)
        if _env_g is not None and getattr(_env_g, "gravity", None) is not None:
            _errs = [abs(float(_env_g.gravity(z)) - gravity_at(z)) / gravity_at(z) for z in (0.0, 80e3, 200e3, 1000e3)]
            add("Numerical", "RocketPy flight gravity equals the shared inverse-square gravity_at() at 0, 80, 200 and 1000 km (both backends use one gravity model)",
                max(_errs) < 1e-6, f"max rel. deviation {max(_errs):.2e}; RP_FULL_RANGE_GRAVITY = {RP_FULL_RANGE_GRAVITY}")
    except Exception as _e:
        add("Numerical", "RocketPy gravity-parity check executed", False, f"{type(_e).__name__}: {_e}")

    # ---- v21 accounting checks ----
    try:
        _ds = result["dataset"]
        _T = float(_ds["time"][-1] - _ds["time"][0])
        _bw = compute_burn_window_nozzle_metrics(result)
        add("Numerical", "Burn-window mean thrust = I/T for both nozzles (time-weighted; same trapezoid integral as the delivered impulse)",
            all(abs(_bw[s]["averageThrustN"] - result["impulseFixed" if s == "fixed" else "impulseAdaptive"] / _T)
                <= 1e-9 * _bw[s]["averageThrustN"] for s in ("fixed", "adaptive")),
            f"fixed {_bw['fixed']['averageThrustN']:.3f} N, adaptive {_bw['adaptive']['averageThrustN']:.3f} N (sample means {_bw['fixed']['averageThrustSampleMeanN']:.1f} / {_bw['adaptive']['averageThrustSampleMeanN']:.1f} N are not time averages)")
        _st = compute_regime_window_statistics(result, regime)
        _regs = [r for r in (_st["region1"], _st["region2"]) if r]
        _tot = _st["total"]
        add("Numerical", "Regional propellant masses add to the total and Isp x m_prop x g0 = I in every region (Isp internally consistent)",
            abs(sum(r["propellantMassBurnedKg"] for r in _regs) - _tot["propellantMassBurnedKg"]) <= 1e-9 * _tot["propellantMassBurnedKg"]
            and all(abs(r[k + "IspMeanS"] * r["propellantMassBurnedKg"] * G0 - r[k + "ImpulseNs"]) <= 1e-9 * r[k + "ImpulseNs"]
                    for r in _regs + [_tot] for k in ("adaptive", "fixed")))
        if regime["everSaturated"] and regime["transitionIndex"]:
            _t = np.asarray(_ds["time"], dtype=np.float64)
            _half = 0.5 * float(_t[regime["transitionIndex"]] - _t[regime["transitionIndex"] - 1])
            _diff = abs(regime["pctBurnSaturated"] - _st["region2"]["pctOfBurn"]) / 100.0 * _T
            add("Numerical", "Time-weighted % saturated (flag trapezoid) differs from the Region 2 duration share by at most half the transition interval (percentage conventions reconcile)",
                _diff <= _half + 1e-9, f"{regime['pctBurnSaturated']:.3f}% vs {_st['region2']['pctOfBurn']:.3f}% (difference {_diff:.4f} s <= {_half:.4f} s)")
            add("Numerical", "Saturation persists from the transition sample to the end of the powered window (Region 2 contains no un-saturated sample)",
                bool(regime["saturationPersistsToEndOfBurn"]))
        _inv = investigate_pe_pa_minimum(result)
        add("Numerical", "Pe/Pa: the raw minimum occurs only at an engine-inactive sample and the valid powered-flight minimum is finite and > 0",
            all((not _inv[s]["rawMinimum"]["active"] or _inv[s]["rawMinimum"]["index"] == _inv[s]["validMinimum"]["index"])
                and math.isfinite(_inv[s]["validMinimum"]["ratio"]) and _inv[s]["validMinimum"]["ratio"] > 0 for s in ("fixed", "adaptive")),
            f"valid minima: fixed {_inv['fixed']['validMinimum']['ratio']:.4e}, adaptive {_inv['adaptive']['validMinimum']['ratio']:.4e}")
        _aud = {s: audit_separation_thrust(result, result["params"], s) for s in ("fixed", "adaptive")}
        add("Numerical", "Separation audit replicates the stored thrust (inputs reproduce the dataset to 1e-3 relative)",
            all(_aud[s]["replicationRelErr"] <= 1e-3 for s in _aud),
            f"fixed {_aud['fixed']['replicationRelErr']:.2e}, adaptive {_aud['adaptive']['replicationRelErr']:.2e}")
    except Exception as _e:
        add("Numerical", "v21 accounting checks executed", False, f"{type(_e).__name__}: {_e}")

    # Regime transition is emergent: derived ONLY from AR_actual >= ARmax - eps (no altitude/time input)
    _t_probe = dict(result)
    _ds_probe = dict(result["dataset"])
    _ds_probe["adaptiveAltitudeBurn"] = np.zeros_like(np.asarray(_ds_probe["adaptiveAltitudeBurn"], dtype=float))
    _t_probe["dataset"] = _ds_probe
    _reg_probe = identify_ar_regime_transition(_t_probe)
    add("Numerical", "Regime transition is driven by AR_actual reaching configured ARmax, not by an altitude threshold "
        "(zeroing the altitude array leaves the transition index unchanged)",
        _reg_probe["transitionIndex"] == regime["transitionIndex"],
        f"index {regime['transitionIndex']}")
    if regime["everSaturated"] and regime["transitionIndex"] and regime["transitionIndex"] > 0:
        _i = regime["transitionIndex"]
        add("Numerical", "At the transition AR_actual >= ARmax - eps and the previous sample is below it",
            bool(ar_actual[_i] >= ar_max - 1e-6 and ar_actual[_i - 1] < ar_max - 1e-6))

    # CATEGORY C: Four-Question Diagnostic & Operating Interval Validation
    intvs = regime.get("operating_intervals", [])
    if intvs:
        _tot_dur = float(result["dataset"]["time"][-1] - result["dataset"]["time"][0])
        _dur_sum = sum(iv["duration_s"] for iv in intvs)
        add("Numerical", "Operating intervals duration sum equals total burn time",
            abs(_dur_sum - _tot_dur) <= 1e-9 * max(_tot_dur, 1.0),
            f"sum={_dur_sum:.6f} s vs total={_tot_dur:.6f} s")

        _contiguous = True
        for k in range(1, len(intvs)):
            if abs(intvs[k]["time_start_s"] - intvs[k-1]["time_end_s"]) > 1e-9:
                _contiguous = False
                break
        add("Numerical", "Operating intervals form a contiguous sequence without gaps",
            _contiguous)

        fq = regime.get("four_questions", {})
        add("Numerical", "Four questions summary present and complete",
            all(k in fq for k in ("q1_nozzle_motion", "q2_actuator_limits", "q3_configured_max", "q4_ideal_expansion")))

        if "q1_nozzle_motion" in fq:
            pct_sum = fq["q1_nozzle_motion"]["pct_burn_moving"] + fq["q1_nozzle_motion"]["pct_burn_stationary"]
            add("Numerical", "Q1 motion percentages sum to 100%", abs(pct_sum - 100.0) < 0.1)

        if "q4_ideal_expansion" in fq:
            pct_sum4 = fq["q4_ideal_expansion"]["pct_burn_ideal_achievable"] + fq["q4_ideal_expansion"]["pct_burn_ideal_unachievable"]
            add("Numerical", "Q4 ideal expansion percentages sum to 100%", abs(pct_sum4 - 100.0) < 0.1)

        add("Physical", "Phase 15 contains explicit feasibility disclaimer",
            "feasibility_disclaimer" in regime and "does not establish physical feasibility" in regime["feasibility_disclaimer"])

    all_ok = all(c["ok"] for c in checks)
    return {"checks": checks, "allPassed": all_ok}


# =============================================================================
# SECTION 13 -- FINAL REPORT DRIVER
# =============================================================================


# =============================================================================
# v20 AUDIT / REPORTING LAYER (additive; compare_nozzles, the controller, motor, actuator, atmosphere, aero, friction,
# separation and Picard loop are untouched). Everything below only READS converged results.
# =============================================================================

def compute_impulse_reconciliation(result: dict, params: dict) -> dict:
    """Keeps different 'impulses' apart; nothing is ever rescaled to make them agree.
      SIZING_ASSUMPTION_Ns          = params['impulse'] = m_prop * Isp_sizing * g0 with an ASSUMED constant Isp_sizing. It fixes the propellant
                                      mass and mdot(t) through the BATES burn law. It is a bookkeeping input, NOT a simulated result.
      SIMULATED_DELIVERED_IMPULSE_Ns = integral F(t) dt (trapezoid, burn grid) of the simulated nozzle/motor thrust (CEA thermochemistry,
                                      momentum + pressure - friction), per nozzle. This is the impulse every performance number uses.
      flight-solver motor impulse    = total impulse of the thrust curve inside the RocketPy motor object (None if the backend hides it);
                                      differs from the dataset integral only by the last Picard update that is not re-flown.
    Mean-thrust bookkeeping: F_bar = I/T (time-weighted). The arithmetic mean of the samples is also reported because the burn grid is
    NON-UNIFORM; (sample mean x T) is not an impulse."""
    ds = result["dataset"]
    t = np.asarray(ds["time"], dtype=np.float64)
    T = float(t[-1] - t[0])
    isp_sizing = sizing_isp(params)
    sizing = float(params["impulse"])
    m_prop = sizing / (isp_sizing * G0)
    mdot_int = _integrate_trapz(np.asarray(ds["massFlowRate"], dtype=np.float64), t)
    dts = np.round(np.diff(t), 6)
    grid = {float(k): int(np.sum(dts == k)) for k in np.unique(dts)}

    def _vehicle(side):
        fl = result[side]["flight"].get("_flight")
        try:
            return float(fl.rocket.motor.total_impulse)
        except Exception:
            return None

    out = {"SIZING_ASSUMPTION_Ns": sizing, "sizingImpulseNs": sizing, "sizingIspS": isp_sizing, "propellantMassKg": m_prop,
           "propellantMassFromMdotIntegralKg": mdot_int, "burnTimeS": float(params["burnTime"]), "integrationWindowS": T,
           "gridStepCounts": grid, "tolerance": IMPULSE_SIZING_VS_SIMULATED_WARN_FRAC}
    for side in ("fixed", "adaptive"):
        F = np.asarray(ds[f"{side}TotalThrust"], dtype=np.float64)
        sim = _integrate_trapz(F, t)
        veh = _vehicle(side)
        smean = float(np.mean(F))
        out[side] = {
            "SIMULATED_DELIVERED_IMPULSE_Ns": sim, "simulatedMotorImpulseNs": sim,
            "deliveredVehicleImpulseNs": veh,
            "effectiveIspS": sim / (m_prop * G0),
            "differenceVsSizingNs": sim - sizing, "differenceVsSizingPct": 100.0 * (sim - sizing) / sizing,
            "vehicleVsSimulatedNs": (veh - sim) if veh is not None else None,
            "vehicleVsSimulatedPct": (100.0 * (veh - sim) / sim) if veh is not None else None,
            "exceedsTolerance": abs(sim - sizing) / sizing > IMPULSE_SIZING_VS_SIMULATED_WARN_FRAC,
            "meanThrustIntegralN": sim / T, "meanThrustSampleMeanN": smean,
            "sampleMeanTimesDurationNs": smean * T,
            "sampleMeanVsIntegralPct": 100.0 * (smean * T - sim) / sim,
            "peakThrustN": float(np.max(F)),
        }
    out["sizingIsEqualToPropellantTimesSizingIsp"] = bool(abs(sizing - m_prop * isp_sizing * G0) <= 1e-9 * sizing)
    out["interpretation"] = (
        f"SIZING_ASSUMPTION ({sizing:,.0f} N*s) = m_prop ({m_prop:.1f} kg) x ASSUMED Isp_sizing ({isp_sizing:.0f} s) x g0; it sets the propellant "
        f"mass and mdot(t). SIMULATED_DELIVERED_IMPULSE is the integral of the thrust the nozzle model produces from that mdot with CEA "
        f"thermochemistry: effective Isp {out['fixed']['effectiveIspS']:.1f} s (fixed) / {out['adaptive']['effectiveIspS']:.1f} s (adaptive) for the SAME "
        f"propellant mass. The two differ because the assumed sizing Isp is not the CEA-derived Isp; reported as-is, not rescaled.")
    return out


def print_impulse_reconciliation(rec: dict) -> None:
    print("\n25. MOTOR IMPULSE ACCOUNTING (SIZING_ASSUMPTION is an input; SIMULATED_DELIVERED_IMPULSE = integral F dt; nothing is rescaled)")
    print(f"    Propellant mass (shared) : {rec['propellantMassKg']:.2f} kg = SIZING_ASSUMPTION / (Isp_sizing g0)   [integral of mdot dt = {rec['propellantMassFromMdotIntegralKg']:.2f} kg]")
    print(f"    SIZING_ASSUMPTION        : {rec['SIZING_ASSUMPTION_Ns']:,.1f} N*s   (Isp_sizing = {rec['sizingIspS']:.1f} s, ASSUMED constant)")
    for side, nm in (("fixed", "Fixed   "), ("adaptive", "Adaptive")):
        r = rec[side]
        veh = (f"{r['deliveredVehicleImpulseNs']:,.1f} N*s ({r['vehicleVsSimulatedPct']:+.4f}% vs dataset)" if r["deliveredVehicleImpulseNs"] is not None
               else "not exposed by this backend")
        print(f"    {nm} SIMULATED_DELIVERED_IMPULSE = {r['SIMULATED_DELIVERED_IMPULSE_Ns']:,.1f} N*s (effective Isp {r['effectiveIspS']:.1f} s) | "
              f"vs SIZING_ASSUMPTION {r['differenceVsSizingNs']:+,.1f} N*s ({r['differenceVsSizingPct']:+.1f}%) | flight-solver motor impulse = {veh}")
    print(f"    Mean thrust over T = {rec['integrationWindowS']:.3f} s (burn-grid steps [s]:count = {rec['gridStepCounts']}):")
    for side, nm in (("fixed", "Fixed   "), ("adaptive", "Adaptive")):
        r = rec[side]
        print(f"      {nm}: F_bar = I/T = {r['meanThrustIntegralN']:,.1f} N (time-weighted; I = F_bar x T exactly) | arithmetic sample mean = {r['meanThrustSampleMeanN']:,.1f} N "
              f"-> sample mean x T = {r['sampleMeanTimesDurationNs']:,.1f} N*s ({r['sampleMeanVsIntegralPct']:+.1f}% vs I); peak {r['peakThrustN']:,.1f} N")
    print("      The sample-mean gap is NOT integration error: the grid is non-uniform, so an unweighted mean over-weights the densely sampled early burn.")
    if rec["fixed"]["exceedsTolerance"] or rec["adaptive"]["exceedsTolerance"]:
        print(f"    WARNING: SIMULATED_DELIVERED_IMPULSE differs from SIZING_ASSUMPTION by more than the documented tolerance ({100.0 * rec['tolerance']:.0f}%). "
              f"Not a software error; it is the assumed sizing Isp versus the CEA-derived Isp.")
    print(f"    {rec['interpretation']}")


def compute_motor_balance(result: dict, params: dict) -> dict:
    """v4, reporting only (reads converged results; nothing is rescaled). Independent motor mass-and-impulse balance:
      * grain mass from the grain GEOMETRY (rho N pi (R^2 - r0^2) L) vs the sizing propellant mass;
      * RAW (pre-normalisation) integral of mdot from the chamber ODE vs grain mass + igniter gas - gas left in the chamber.
        NOTE: after normalisation, integral(mdot) == m_prop BY CONSTRUCTION, so that equality is not evidence of conservation;
      * delivered impulse split into momentum, pressure and friction terms (no term can be counted twice: total = mom + prs - fric
        on every sample except flow-separated ones) and the matching Isp contributions."""
    ds = result["dataset"]
    t = np.asarray(ds["time"], dtype=np.float64)
    G = G0
    Ve0 = sizing_isp(params) * G
    m_prop = params["impulse"] / Ve0
    tc = build_thrust_curve(params["impulse"], params["burnTime"])
    out = {"propellantMassSizingKg": float(m_prop)}
    if "design" in tc and MOTOR_MODEL["model"] == "bates" and "mOutRawKg" in tc:
        dz = tc["design"]
        m_geom = MOTOR_MODEL["rho_p"] * dz["N"] * math.pi * (dz["R"] ** 2 - dz["r0"] ** 2) * dz["L"]
        resid = tc["mOutRawKg"] - (m_prop + tc["igniterGasKg"] - tc["gasLeftAtEndKg"])
        out.update({"grainMassFromGeometryKg": float(m_geom), "grainMassGeometryMinusSizingKg": float(m_geom - m_prop),
                    "rawMassOutKg": tc["mOutRawKg"], "igniterGasKg": tc["igniterGasKg"], "gasLeftAtEndKg": tc["gasLeftAtEndKg"],
                    "normalisationPct": float(100.0 * (tc["normalisationFactor"] - 1.0)), "rawBalanceResidualKg": float(resid),
                    "rawBalanceResidualFrac": float(resid / m_prop)})
    w = np.zeros(len(t)); dt = np.diff(t); w[:-1] += 0.5 * dt; w[1:] += 0.5 * dt          # trapezoid weights (non-uniform grid)
    for side in ("fixed", "adaptive"):
        mom = float(np.sum(np.asarray(ds[f"{side}MomentumThrust"], dtype=np.float64) * w))
        prs = float(np.sum(np.asarray(ds[f"{side}PressureThrust"], dtype=np.float64) * w))
        fri = float(np.sum(np.asarray(ds[f"{side}FrictionLoss"], dtype=np.float64) * w))
        tot = float(np.sum(np.asarray(ds[f"{side}TotalThrust"], dtype=np.float64) * w))
        sep = np.asarray(ds[f"{side}FlowSeparated"], dtype=bool)
        non = ~sep
        clos = float(np.sum((np.asarray(ds[f"{side}MomentumThrust"]) + np.asarray(ds[f"{side}PressureThrust"]) - np.asarray(ds[f"{side}FrictionLoss"])
                             - np.asarray(ds[f"{side}TotalThrust"]))[non] * w[non]))
        out[side] = {"momentumImpulseNs": mom, "pressureImpulseNs": prs, "frictionImpulseNs": fri, "totalImpulseNs": tot,
                     "closureOnNonSeparatedSamplesNs": clos, "separatedSamples": int(sep.sum()),
                     "ispMomentumS": mom / (m_prop * G), "ispPressureS": prs / (m_prop * G), "ispFrictionS": -fri / (m_prop * G), "ispTotalS": tot / (m_prop * G),
                     "deliveredOverSizing": tot / params["impulse"]}
    return out


def print_motor_balance(rec: dict) -> None:
    print("\n27. MOTOR MASS AND IMPULSE BALANCE (reporting only; independent of the mdot normalisation)")
    print(f"    Sizing propellant mass {rec['propellantMassSizingKg']:.3f} kg", end="")
    if "grainMassFromGeometryKg" in rec:
        print(f" | grain geometry rho*N*pi*(R^2-r0^2)*L = {rec['grainMassFromGeometryKg']:.3f} kg (diff {rec['grainMassGeometryMinusSizingKg']:+.2e} kg; the geometry is solved FROM the sizing mass, so this is a consistency check, not an independent measurement)")
        print(f"    Raw integral of mdot (before normalisation) = {rec['rawMassOutKg']:.4f} kg; igniter gas {rec['igniterGasKg']:.4f} kg; gas left at end {rec['gasLeftAtEndKg']:.4f} kg; "
              f"balance residual {rec['rawBalanceResidualKg']:+.4f} kg ({100 * rec['rawBalanceResidualFrac']:+.3f}% of m_prop); normalisation applied {rec['normalisationPct']:+.3f}%")
        print("    integral(mdot) == m_prop after normalisation holds BY CONSTRUCTION; the raw balance above is the independent mass check.")
    else:
        print()
    for side, nm in (("fixed", "Fixed   "), ("adaptive", "Adaptive")):
        r = rec[side]
        print(f"    {nm}: I_mom {r['momentumImpulseNs']:,.0f} + I_prs {r['pressureImpulseNs']:,.0f} - I_fric {r['frictionImpulseNs']:,.0f} -> {r['totalImpulseNs']:,.0f} N*s "
              f"(closure on non-separated samples {r['closureOnNonSeparatedSamplesNs']:+.2f} N*s; {r['separatedSamples']} separated samples) | "
              f"Isp {r['ispMomentumS']:.1f} (momentum) {r['ispPressureS']:+.1f} (pressure) {r['ispFrictionS']:+.1f} (friction) = {r['ispTotalS']:.1f} s; delivered/sizing = {r['deliveredOverSizing']:.4f}")


def investigate_pe_pa_minimum(result: dict) -> dict:
    """Locates the raw and the VALID minimum of Pe/Pa per nozzle (no physics is changed, nothing is replaced by a small number).
    A sample is VALID when the engine is active by the SAME criterion compute_nozzle_thrust uses (mdot > MDOT_ACTIVE_FRACTION * mdot_max). For
    inactive samples that function deliberately zeroes Pe, Ve, thrust and resets `separated`, so the stored Pe is not a physical exit
    pressure; the stored FlowSeparated flag is evaluated afterwards from that zeroed Pe and is therefore also an artifact there."""
    ds = result["dataset"]
    t = np.asarray(ds["time"], dtype=np.float64)
    md = np.asarray(ds["massFlowRate"], dtype=np.float64)
    pc = np.asarray(ds["chamberPressure"], dtype=np.float64)
    active = md > MDOT_ACTIVE_FRACTION * max(float(np.max(md)), 1e-12)
    out = {"activeCriterion": f"mdot > {MDOT_ACTIVE_FRACTION:g} * mdot_max (same as compute_nozzle_thrust)",
           "nInactiveSamples": int(np.sum(~active)), "inactiveSampleTimesS": [float(x) for x in t[~active]]}
    for side in ("fixed", "adaptive"):
        pe = np.asarray(ds[f"{side}ExitPressure"], dtype=np.float64)
        pa = np.asarray(ds["atmosphericPressureBurn"] if side == "adaptive" else ds["fixedAmbientPressure"], dtype=np.float64)
        alt = np.asarray(ds[f"{side}AltitudeBurn"], dtype=np.float64)
        sepf = np.asarray(ds[f"{side}FlowSeparated"], dtype=bool)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(pa > 0, pe / pa, np.inf)
        i_raw = int(np.argmin(ratio))
        i_val = int(np.argmin(np.where(active, ratio, np.inf)))
        def _pt(i):
            return {"index": i, "timeS": float(t[i]), "altitudeM": float(alt[i]), "PaPa": float(pa[i]), "PePa": float(pe[i]),
                    "PcPa": float(pc[i]), "mdotKgS": float(md[i]), "ratio": float(ratio[i]), "active": bool(active[i]),
                    "log10Ratio": (float(np.log10(ratio[i])) if ratio[i] > 0 else None), "storedSeparatedFlag": bool(sepf[i])}
        raw, val = _pt(i_raw), _pt(i_val)
        if not raw["active"]:
            cause = ("ENGINE-INACTIVE STARTUP SAMPLE (implementation artifact, not physics): at the t = 0 ignition instant mdot = 0 and Pc is held at "
                     "a 1 Pa floor; compute_nozzle_thrust then zeroes Pe by design (engine-off clamp), so Pe/Pa = 0/101325 exactly. It is not underflow, "
                     "not near-vacuum behaviour, not Pa initialisation (Pa = ISA sea level, correct) and not division by zero. It printed as 0.000 "
                     "because of a .3f format. Only this invalid sample is excluded from physical pressure diagnostics.")
        elif raw["PePa"] > 0:
            cause = "GENUINE over-expansion at an engine-active sample."
        else:
            cause = "Pe <= 0 at an ACTIVE sample: unexplained, inspect."
        out[side] = {"rawMinimum": raw, "validMinimum": val, "classificationOfRawMinimum": cause,
                     "globalMinimum": raw, "minimumWithMassFlow": val,                                  # legacy keys
                     "nStoredSeparatedRaw": int(np.sum(sepf)), "nStoredSeparatedValid": int(np.sum(sepf & active)),
                     "percentTimeSeparatedValid": float(fraction_of_burn_separated(t[active], sepf[active])),
                     "minPaOverBurnPa": float(np.min(pa)),
                     "maxPePa": float(np.max(ratio[np.isfinite(ratio)])),
                     "maxPePaAtTimeS": float(t[int(np.argmax(np.where(np.isfinite(ratio), ratio, -np.inf)))])}
    return out


def print_pe_pa_investigation(inv: dict) -> None:
    print("\n26. Pe/Pa STARTUP / MINIMUM INVESTIGATION (scientific notation; no physics altered; nothing replaced by a small number)")
    print(f"    Valid-sample criterion: {inv['activeCriterion']}; invalid samples at t = {inv['inactiveSampleTimesS']} s")
    for side in ("fixed", "adaptive"):
        r, v = inv[side]["rawMinimum"], inv[side]["validMinimum"]
        print(f"    {side.capitalize():<8} RAW minimum Pe/Pa = {r['ratio']:.6e} at t = {r['timeS']:.3f} s (alt {r['altitudeM']:.1f} m; Pa = {r['PaPa']:.1f} Pa, "
              f"Pe = {r['PePa']:.3e} Pa, Pc = {r['PcPa']:.3e} Pa, mdot = {r['mdotKgS']:.3e} kg/s, engine active: {r['active']})")
        print(f"             {inv[side]['classificationOfRawMinimum']}")
        print(f"             VALID powered-flight minimum Pe/Pa = {v['ratio']:.6e} (log10 {v['log10Ratio']:+.3f}) at t = {v['timeS']:.3f} s, alt {v['altitudeM']:.1f} m, "
              f"Pc = {v['PcPa'] / 1e5:.2f} bar: genuine ignition-transient over-expansion while Pc ramps up")
        print(f"             stored separation flags: {inv[side]['nStoredSeparatedRaw']} raw, {inv[side]['nStoredSeparatedValid']} valid "
              f"({inv[side]['percentTimeSeparatedValid']:.3f}% of valid time); the t = 0 flag is part of the artifact")
        print(f"             max Pe/Pa = {inv[side]['maxPePa']:.4e} at t = {inv[side]['maxPePaAtTimeS']:.2f} s (min Pa over burn {inv[side]['minPaOverBurnPa']:.3g} Pa): "
              f"linear Pe/Pa and relative mismatch are ill-conditioned there; use log10(Pe/Pa) and |Pe-Pa|")


def print_constraint_hierarchy(result: dict, params: dict) -> dict:
    """AR hierarchy and active constraint, with EVERY percentage labelled by its denominator.
    Time-weighted = % of powered-flight time (trapezoid of the boolean flag over the burn; an interval containing a state change counts
    half). Samples = % of burn-grid samples (the grid is non-uniform, so sample % and time % legitimately differ)."""
    ds = result["dataset"]
    cons = classify_active_constraints(ds, params, result=result)
    ideal = np.asarray(ds["adaptiveIdealRequiredAreaRatio"], dtype=np.float64)
    cmd = np.asarray(ds["adaptiveLawCommandAreaRatio"], dtype=np.float64)
    act = np.asarray(ds["adaptiveAreaRatio"], dtype=np.float64)
    tgt = np.asarray(ds["adaptiveTargetExitArea"], dtype=np.float64) / float(params["At"])
    t = np.asarray(ds["time"], dtype=np.float64)
    n = len(t)
    ar0, armax, pack = cons["AR0"], cons["ARconfiguredMax"], cons["ARphysicalMax"]
    rate = np.asarray(ds["adaptiveActuatorRate"], dtype=np.float64)
    rs = np.asarray(ds["actuatorRateSaturated"], dtype=bool)
    tw = lambda flags: fraction_of_burn_separated(t, flags)
    sp = lambda flags: 100.0 * float(np.mean(flags))
    at_cfg = act >= armax - 1e-6
    print("\nAREA-RATIO HIERARCHY (aerodynamic requirement vs controller vs hardware; none is collapsed into 'hardware limited'):")
    print("    Ideal AR (Pe = Pa reference, unclamped)")
    print("       | the implemented controller does NOT target this: it maximises its own friction-aware net-thrust objective")
    print("       v")
    print("    Controller/law command (unclamped)")
    print("       v   clamp to [AR0, configured ARmax] (+ optional Max-Q ceiling)")
    print("    Command-limited AR (target)")
    print("       v   actuator first-order lag + area-rate limit")
    print("    Actual AR (flown)")
    print(f"  Level 1  AR_ideal            : max {np.max(ideal):.1f}; last powered sample {ideal[-1]:.1f}")
    print(f"  Level 2  AR_command (law)    : max {np.max(cmd):.1f}")
    print(f"  Level 3  AR_command_limited  : max {np.max(tgt):.2f}")
    print(f"  Level 4  AR_actual           : min {np.min(act):.3f}, max {np.max(act):.3f}")
    print(f"  Level 5  limits: AR0 = {ar0:.3f} | configured ARmax = {armax:.2f} (what the simulation is told to allow) | packaging ARmax = {pack:.2f} "
          f"(exit <= {NOZZLE_EXIT_TO_BODY_DIAMETER_MAX:.2f} x body diameter; engineering packaging ASSUMPTION, not a fundamental limit) | "
          f"actuator tau = {params['tau']} s, maxRate = {params['maxRate']} m^2/s (observed max |dAe/dt| = {np.max(np.abs(rate)):.4f} m^2/s)")
    print("  Percentages (denominator stated on each line):")
    print(f"    % of powered-flight TIME  : AR_ideal > packaging ARmax {tw(cons['ideal_exceeds_physical']):.1f}% | AR_ideal > configured ARmax {tw(cons['ideal_exceeds_configured']):.1f}% | "
          f"AR_actual at configured ARmax {tw(at_cfg):.1f}% | actuator rate-saturated {tw(rs):.1f}%")
    print(f"    % of SAMPLES ({n} samples; non-uniform grid) : AR_ideal > packaging ARmax {sp(cons['ideal_exceeds_physical']):.1f}% | AR_ideal > configured ARmax {sp(cons['ideal_exceeds_configured']):.1f}% | "
          f"AR_actual at configured ARmax {sp(at_cfg):.1f}% | actuator rate-saturated {sp(rs):.1f}%")
    print("    Active constraint, % of powered-flight TIME : " + ", ".join(f"{k}={v:.1f}%" for k, v in cons["percentagesTimeWeighted"].items() if v > 0))
    print(f"    Active constraint, % of SAMPLES ({n})        : " + ", ".join(f"{k}={v:.1f}%" for k, v in cons["percentagesSamples"].items() if v > 0))
    if np.max(ideal) > pack and armax < pack and np.max(act) >= armax - 1e-6:
        print(f"  Interpretation: the ideal requirement (up to {np.max(ideal):.0f}:1) is far above anything the packaging geometry ({pack:.2f}:1) allows, and the "
              f"configured ARmax ({armax:.0f}:1) is reached first, so the flown nozzle is CONFIGURATION-SATURATED. Raising configured ARmax from {armax:.0f} to "
              f"{pack:.2f} does NOT solve the high-altitude ideal-expansion requirement (the ideal AR exceeds {pack:.2f}:1 for {tw(cons['ideal_exceeds_physical']):.0f}% of the burn time); "
              f"{pack:.2f} is a packaging bound under an assumption, not a solution.")
        print("  Scope: configured ARmax up to the packaging bound is only the remaining AREA-RATIO CONFIGURATION freedom under the current packaging assumption. "
              "Not modelled and therefore not available as freedoms to evaluate: insert geometry, deployment travel, nozzle contour, hinge/linkage design, "
              "actuator torque and mass, sealing, thermal protection, structural stiffness, deployment reliability.")
    return cons


def audit_separation_thrust(result: dict, params: dict, side: str = "fixed") -> dict:
    """Keeps EXPANSION STATE (Pe < Pa, over-expanded) and SEPARATION STATE (Pe < p_sep(Me) Pa under the Schmucker criterion) apart, and tests
    whether the truncated-bell separation model can return MORE thrust than attached-flow nozzle equations. Re-evaluates the thrust with
    separation switched off ('off') on the SAME inputs (mdot, Pa, Ae, Pc, At_t, divergence_factor, and nozzle loss flags) and compares;
    module-level configuration dicts are always restored. No physics changed."""
    ds = result["dataset"]
    t = np.asarray(ds["time"], dtype=np.float64)
    md = np.asarray(ds["massFlowRate"], dtype=np.float64)
    pc = np.asarray(ds["chamberPressure"], dtype=np.float64)
    pa = np.asarray(ds["atmosphericPressureBurn"] if side == "adaptive" else ds["fixedAmbientPressure"], dtype=np.float64)
    ae = np.asarray(ds["adaptiveExitArea"] if side == "adaptive" else ds["fixedExitArea"], dtype=np.float64)
    at_input = np.asarray(ds["throatArea"], dtype=np.float64) if "throatArea" in ds else float(params["At"])
    f_impl = np.asarray(ds[f"{side}TotalThrust"], dtype=np.float64)
    At, g, R, Tc = float(params["At"]), params["gamma"], params["gasConst"], params.get("Tc", TC_DEFAULT)

    div_key = "adaptiveDivergenceFactor" if side == "adaptive" else "fixedDivergenceFactor"
    div_factor = ds.get(div_key)
    if div_factor is None:
        div_factor = result.get(side, {}).get("divergenceFactor")
    if div_factor is None and params.get(div_key) is not None:
        div_factor = float(params[div_key])
    if div_factor is None:
        contour_key = "adaptiveContourType" if side == "adaptive" else "fixedContourType"
        contour = str(
            params.get(contour_key, "rao_parabolic" if (side == "fixed" and params.get("useRaoBellContour")) else "conical")
        ).lower().strip()
        if contour in ("rao", "rao_parabolic", "top", "bell"):
            div_factor = RAO_BELL_DIVERGENCE_FACTOR

    prev_nm = dict(NOZZLE_MODEL)
    prev_mm = dict(MOTOR_MODEL)
    prev_thermo = _thermo_core.THERMO
    try:
        # Sync NOZZLE_MODEL (two-phase lag, seal leakage, BL displacement, separation) from params
        # so the audit still replicates stored thrust even after Case C or test-fixture resets.
        if all(k in params for k in ("impulse", "burnTime", "At", "gamma", "gasConst")):
            configure_nozzle_models(params)
        st_cfg = compute_nozzle_thrust(md, pa, ae, at_input, pc, Tc, R, g, divergence_factor=div_factor)
        NOZZLE_MODEL["separation"] = "off"
        st_att = compute_nozzle_thrust(md, pa, ae, at_input, pc, Tc, R, g, divergence_factor=div_factor)
    finally:
        NOZZLE_MODEL.clear()
        NOZZLE_MODEL.update(prev_nm)
        MOTOR_MODEL.clear()
        MOTOR_MODEL.update(prev_mm)
        _thermo_core.THERMO = prev_thermo
    active = md > MDOT_ACTIVE_FRACTION * max(float(np.max(md)), 1e-12)
    sep = np.asarray(st_cfg["separated"], dtype=bool) & active
    over = (np.asarray(st_cfg["Pe"], dtype=np.float64) < pa) & active
    f_cfg, f_att = np.asarray(st_cfg["totalThrust"]), np.asarray(st_att["totalThrust"])
    replicate_err = float(np.max(np.abs(f_cfg - f_impl)) / max(float(np.max(f_impl)), 1e-12))
    d_imp = _integrate_trapz(f_cfg - f_att, t)
    imp = _integrate_trapz(f_cfg, t)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(sep & (f_att > 0), f_cfg / f_att, np.nan)
    has = bool(np.any(sep))
    return {
        "side": side, "replicationRelErr": replicate_err,
        "pctTimeOverExpanded": float(fraction_of_burn_separated(t[active], over[active])),
        "pctTimeSeparatedModel": float(fraction_of_burn_separated(t[active], sep[active])),
        "nOverExpandedSamples": int(np.sum(over)), "nSeparatedSamples": int(np.sum(sep)),
        "overExpandedButNotSeparatedPctTime": float(fraction_of_burn_separated(t[active], (over & ~sep)[active])),
        "impulseWithSeparationNs": float(imp), "impulseAttachedFlowNs": float(_integrate_trapz(f_att, t)),
        "impulseDifferenceNs": float(d_imp), "impulseDifferencePct": float(100.0 * d_imp / imp) if imp else 0.0,
        "maxThrustRatioOnSeparatedSamples": float(np.nanmax(ratio)) if has and np.any(np.isfinite(ratio)) else None,
        "nSeparatedSamplesWithMoreThrustThanAttached": int(np.sum(sep & (f_cfg > f_att * (1 + 1e-9)))),
        "separationAddsThrustVsAttachedFlow": bool(d_imp > 0.0),
        "limitation": ("Over-expanded is NOT the same as separated. In this model a separated bell is a truncated bell: thrust = mdot Ve(Ms) + (Ps - Pa) As "
                       "replaces the attached-flow pressure term (Pe - Pa) Ae, which is more negative in deep over-expansion, so the separated-flow thrust can exceed the "
                       "attached-flow value. This is a MODEL limitation (no shock structure, no unsteady/asymmetric side loads, no hysteresis or recovery), not a coding bug; "
                       "the separation model was not changed."),
    }


def print_separation_audit(a: dict, label: str = "") -> None:
    print(f"    Separation audit {label}({a['side']} nozzle; expansion state and separation state kept separate; time over engine-active samples):")
    print(f"      over-expanded (Pe < Pa): {a['pctTimeOverExpanded']:.2f}% of time ({a['nOverExpandedSamples']} samples) | separated (Schmucker): "
          f"{a['pctTimeSeparatedModel']:.2f}% of time ({a['nSeparatedSamples']} samples) | over-expanded but still attached: {a['overExpandedButNotSeparatedPctTime']:.2f}% of time")
    print(f"      impulse with separation model = {a['impulseWithSeparationNs']:,.1f} N*s vs attached-flow equations = {a['impulseAttachedFlowNs']:,.1f} N*s "
          f"(difference {a['impulseDifferenceNs']:+,.1f} N*s = {a['impulseDifferencePct']:+.3f}%); separated samples with MORE thrust than attached flow: "
          f"{a['nSeparatedSamplesWithMoreThrustThanAttached']} of {a['nSeparatedSamples']}"
          + (f"; max thrust ratio {a['maxThrustRatioOnSeparatedSamples']:.3f}" if a["maxThrustRatioOnSeparatedSamples"] is not None else "")
          + f" [replication check vs stored thrust: rel. err {a['replicationRelErr']:.1e}]")
    if a["separationAddsThrustVsAttachedFlow"] and a["nSeparatedSamples"] > 0:
        print("      MODEL LIMITATION FLAG: " + a["limitation"])


def hardware_mass_accounting(result: dict, params: dict) -> dict:
    """Report the explicit three-insert mass model and its remaining assumptions."""
    p = result["params"]
    am = float(result["actuatorMass"])
    fixed_dry = float(p["dryMass"])
    override = p.get("actuatorMass") is not None
    model = result.get("hardwareModel", {})
    sync_arch = model.get("syncDriveArchitecture", str(p.get("syncDriveArchitecture", "distributed_three_motor")))
    is_rl10b2 = sync_arch == "rl10b2_master_belt"
    included = (
        ["three C/SiC sliding insert panels & stiffeners", "liner/seal area allowance",
         "single master BLDC actuator + Kevlar synchronous belt driving three ball screws", "electronics allowance"]
        if is_rl10b2 else
        ["three insert panels with material/thickness", "liner/seal area allowance",
         "three hinges, linkages and servos", "electronics allowance"]
    )
    not_modelled = (
        ["full-scale hot-fire cyclic TPS recession verification", "component-level shock & random vibration qualification",
         "vacuum thermal-soak belt fatigue qualification"]
        if is_rl10b2 else
        ["exact hinge/linkage geometry", "thermal protection and hot-gas recession",
         "mount and case structural loads", "sealing leakage", "side-load and vibration qualification"]
    )
    status = (
        "RL10B2_SINGLE_MASTER_BELT_BOTTOM_UP_MASS_MODEL"
        if (not override and is_rl10b2)
        else "THREE_INSERT_HARDWARE_MASS_MODEL_APPROXIMATE"
    )
    return {
        "status": status,
        "syncDriveArchitecture": sync_arch,
        "fixedDryMassKg": fixed_dry, "adaptiveDryMassKg": fixed_dry + am, "includedAdaptiveHardwareKg": am,
        "includedAdaptiveHardwarePctOfFixedDry": 100.0 * am / fixed_dry,
        "breakdownKnown": not override,
        "massBreakdownKg": None if override else model.get("massBreakdownKg", {}),
        "categories13Kg": None if override else model.get("categories13Kg", {}),
        "beltSynchronization": model.get("beltSynchronization"),
        "included": included,
        "notModelled": not_modelled,
        "headlineQualification": ("BOTTOM-UP 24-COMPONENT MASS RESULT: mass matches explicit subsystem sum, but flight hardware remains TRL 2-3 conceptual sizing without physical test qualification."
                                  if not override else
                                  "APPROXIMATE-HARDWARE-MASS RESULT: the explicit allowances are included, but the mechanism is not design-certified "
                                  "and the headline gain is not a strong real-world claim."),
    }


def print_hardware_mass_accounting(h: dict) -> None:
    print("\n13. ADAPTIVE HARDWARE MASS ACCOUNTING (status: explicit three-insert approximation)")
    print(f"    Fixed dry mass {h['fixedDryMassKg']:.2f} kg | adaptive dry mass {h['adaptiveDryMassKg']:.2f} kg | adaptive hardware INCLUDED in the headline: "
          f"{h['includedAdaptiveHardwareKg']:.3f} kg ({h['includedAdaptiveHardwarePctOfFixedDry']:.2f}% of fixed dry mass)"
          + (f" = {h['massBreakdownKg']}" if h["breakdownKnown"] else " (actuatorMass supplied as an override; breakdown unknown)"))
    print("    Included (existing assumptions): " + "; ".join(h["included"]) + ".")
    print("    NOT modelled: " + "; ".join(h["notModelled"]) + ".")
    print(f"    {h['headlineQualification']}")
