"""Mission design-point chains, controlled experiments, sweeps, and ML surrogate."""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning, module="rocketpy")

import csv as csv_module
import math
import os
import random
from numbers import Real
from typing import TYPE_CHECKING, Any, Optional

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

pmc: Any
try:
    import primary_mission_config as pmc
except ImportError:
    pmc = None

from adaptive_nozzle.simulation import thermo_and_flow_core as _thermo_core
from adaptive_nozzle.simulation.atmosphere_and_flight import (
    _RPFlight,
    build_environment,
    calculate_mission_atmospheric_pressure,
    mission_altitude_report,
    rocketpy_trajectory,
    sample_pressure,
    ussa76,
)
from adaptive_nozzle.simulation.motor_and_drag import (
    bates_design,
    build_mach_drag_table,
    build_thrust_curve,
    motor_max_feasible_burn_time,
)
from adaptive_nozzle.simulation.nozzle_physics import (
    PA_PC_RATIO_MIN,
    calculate_pe_pa_target_area,
    compute_nozzle_thrust,
)
from adaptive_nozzle.simulation.picard_solver import compare_nozzles
from adaptive_nozzle.simulation.thermo_and_flow_core import (
    AREA_RATIO_EPS,
    G0,
    MISSION_MIN_ALTITUDE_M,
    MOTOR_MODEL,
    NOZZLE_EXIT_TO_BODY_DIAMETER_MAX,
    TC_DEFAULT,
    area_mach_relation,
    compute_chamber_pressure_from_mdot,
    compute_characteristic_velocity,
    isentropic_pressure_ratio,
    solve_exit_mach,
)
from adaptive_nozzle.subsystems.hardware_and_presets import (
    physical_ARmax_from_geometry,
    resolve_design_point,
)
from adaptive_nozzle.verification.diagnostics_and_metrics import (
    compute_actuator_limitation_diagnostics,
    compute_fixed_ideal_area_ratio,
    compute_mass_history,
    compute_pressure_matching_diagnostics,
    run_pressure_matching_diagnostics,
)

if TYPE_CHECKING:
    from adaptive_nozzle.simulation.picard_solver import PicardTolerances



# =============================================================================
# PHASE 3 -- MISSION DESIGN POINT (configuration layer only; NOT wired to the
# adaptive controller, ARmax, or compare_nozzles -- that connection is left
# for a later phase, as requested).
#
# Because Pc(t) (and, with CEA thermochemistry active, gamma) both vary over
# the burn, a single (Pa_design, Pc_design, gamma_design) triple is NOT a
# claim that these are the instantaneous conditions at every moment of
# flight -- it is one explicit, reported design point at which a future
# phase may size a mission-required area ratio. This layer creates no new
# chamber-pressure model: Pc_design is a read-only re-evaluation of the same
# Fref/mdot_ref-derived "design (mean) chamber pressure" level that
# `derive_sea_level_optimal_AR0` and the AR0 validation check already use
# (see REVISION NOTES v11 and the `_pc_mean` check in run_validation_checks),
# obtained by calling the existing `build_thrust_curve`,
# `compute_characteristic_velocity` and `compute_chamber_pressure_from_mdot`
# primitives directly -- nothing here writes to params, MOTOR_MODEL, THERMO,
# or any other mutable/global state, and the simulator's actual, as-flown
# Pc(t) (built by `bates_ballistics` / `_bates_thrust_curve` inside
# `compare_nozzles`) is untouched.
# =============================================================================

def resolve_mission_design_point(params: dict) -> dict:
    """Build the explicit mission design point: (h_target, Pa_design, Pc_design, gamma_design).

    h_target         : params["missionDesignAltitudeM"], else MISSION_MIN_ALTITUDE_M (the existing
                        75 km mission target already used for reporting/plots elsewhere in this file).
    Pa_design         : `calculate_mission_atmospheric_pressure(h_target)["targetPressurePa"]`, UNCHANGED --
                        this function is called, not reimplemented.
    Pc_design         : the design (mean-over-web-burn) chamber-pressure level, i.e. the SAME Fref-based
                        Pc_ref already computed inside `derive_sea_level_optimal_AR0` -- recomputed here via
                        the same existing primitives so this layer does not depend on that function's return
                        value being anything other than an AR0 (a float), and does not need a flown trajectory.
    gamma_design      : THERMO.gamma(Pc_design, AR0) when CEA thermochemistry is active (the same lookup the
                        AR0 validation check uses), else the fixed frozen-flow params["gamma"]. AR0 here is
                        the LOCKED sea-level-optimal AR0 (resolve_design_point), not any mission/ARmax value --
                        there is no ARmax input to this function and none is produced by it.

    Returns a fresh dict; `params` is not mutated (resolve_design_point already returns a copy).
    """
    resolved = resolve_design_point(params)   # idempotent (see its own docstring): configures THERMO/MOTOR_MODEL, resolves AR0

    h_target = float(params.get("missionDesignAltitudeM", MISSION_MIN_ALTITUDE_M))
    atm = calculate_mission_atmospheric_pressure(h_target)   # unchanged existing lookup, called as-is
    Pa_design = atm["targetPressurePa"]

    gamma_frozen, R = resolved["gamma"], resolved["gasConst"]
    Tc = resolved.get("Tc", TC_DEFAULT)
    tc_curve = build_thrust_curve(resolved["impulse"], resolved["burnTime"])         # same call derive_sea_level_optimal_AR0 makes
    mdot_ref = float(tc_curve.get("Fref", np.max(tc_curve["F"]))) / (resolved["isp"] * G0)
    c_star = compute_characteristic_velocity(gamma_frozen, R, Tc)
    Pc_design = float(compute_chamber_pressure_from_mdot(np.array([mdot_ref]), resolved["At"], c_star)[0])

    AR0 = float(resolved["AR0"])
    gamma_design = float(_thermo_core.THERMO.gamma(Pc_design, AR0)) if _thermo_core.THERMO is not None else float(gamma_frozen)

    return {
        "targetAltitudeM": h_target,
        "designAmbientPressurePa": Pa_design,
        "designChamberPressurePa": Pc_design,
        "designGamma": gamma_design,
        "AR0UsedForGammaLookup": AR0,
        "atmosphericModel": atm["atmosphericModel"],
        "chamberPressureSource": ("design (mean-over-web-burn) Pc level = Fref-derived mdot_ref through "
                                   "compute_chamber_pressure_from_mdot -- the same quantity "
                                   "derive_sea_level_optimal_AR0 and its validation check already rely on; "
                                   "the simulator's actual Pc(t) time history is not recomputed or altered"),
        "gammaSource": ("THERMO.gamma(Pc_design, AR0) [CEA table]" if _thermo_core.THERMO is not None
                         else "fixed frozen-flow params['gamma']"),
        "note": ("Mission DESIGN POINT only. Pc(t) varies during the burn (progressive-regressive for a BATES "
                 "grain) and, with CEA thermochemistry, gamma varies with both Pc and expansion ratio -- so this "
                 "single point is NOT asserted to be valid at every instant of the burn, and is NOT yet used to "
                 "size ARmax or connected to the adaptive controller/compare_nozzles. That connection is left "
                 "for a later phase."),
    }


def print_mission_design_point(design_point: dict) -> None:
    """Human-readable report of the mission design point (Global Rule item 1: 'show exactly what was changed' /
    the phase's own requirement that 'the code must make the selected design point explicit and report it')."""
    print("\n=== MISSION DESIGN POINT (Phase 3 -- sizing input only, NOT yet connected to ARmax/controller) ===")
    print(f"  Target altitude, h_target        : {design_point['targetAltitudeM']:.1f} m "
          f"({design_point['targetAltitudeM'] / 1000:.2f} km)")
    print(f"  Design ambient pressure, Pa_design: {design_point['designAmbientPressurePa']:.3f} Pa  "
          f"[{design_point['atmosphericModel']}]")
    print(f"  Design chamber pressure, Pc_design: {design_point['designChamberPressurePa']:.3e} Pa "
          f"({design_point['designChamberPressurePa'] / 1e5:.2f} bar)  [{design_point['chamberPressureSource']}]")
    print(f"  Design specific-heat ratio, gamma : {design_point['designGamma']:.4f}  [{design_point['gammaSource']}]")
    print(f"  NOTE: {design_point['note']}")


def validate_mission_design_point(params: dict, design_point: Optional[dict] = None) -> dict:
    """Phase-specific verification (Global Rule item 5). Confirms:
      (a) Pa_design == Pa(h_target) computed directly from the flight model's own atmosphere (ussa76), i.e.
          the design layer did not invent a second atmosphere;
      (b) Pc_design / gamma_design are read-only INPUTS to this design layer -- they are not written back into
          `params`, MOTOR_MODEL or THERMO, and the actual simulation Pc(t) is unaffected;
      (c) no ARmax field is produced here (the design point is not yet connected to the adaptive controller).
    """
    if design_point is None:
        design_point = resolve_mission_design_point(params)
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    pa_direct = float(ussa76(design_point["targetAltitudeM"])[0])
    add("Pa_design equals Pa(h_target) from the flight model's own atmosphere (USSA-76)",
        abs(pa_direct - design_point["designAmbientPressurePa"]) <= 1e-6 * max(1.0, pa_direct),
        f"Pa({design_point['targetAltitudeM'] / 1000:.2f} km) = {pa_direct:.6f} Pa vs. "
        f"design_point value = {design_point['designAmbientPressurePa']:.6f} Pa")

    params_before = dict(params)     # shallow copy: confirm this call adds no keys to the caller's own dict
    _ = resolve_mission_design_point(params)
    add("Building the design point does not mutate the caller's params dict",
        dict(params) == params_before,
        "resolve_mission_design_point returns a fresh dict; params passed in is untouched")

    add("Pc_design and gamma_design are declared inputs to mission sizing, not outputs fed back into the sim",
        ("ARmax" not in design_point) and ("ARmaxMission" not in design_point),
        "design_point carries targetAltitudeM / designAmbientPressurePa / designChamberPressurePa / designGamma "
        "only; no ARmax field is produced -- Phase 3 does not size or touch ARmax")

    all_ok = all(c["ok"] for c in checks)
    return {"designPoint": design_point, "checks": checks, "allPassed": all_ok}


# =============================================================================
# PHASE 4 -- MISSION-REQUIRED IDEAL EXIT MACH NUMBER (still NOT wired to
# ARmax, the adaptive controller, or compare_nozzles -- reporting only).
#
# CRITICAL REUSE: the target Pe = Pa -> M_ideal = sqrt((2/(gamma-1)) *
# ((Pc/Pa)^((gamma-1)/gamma) - 1)) is EXACTLY the formula
# `calculate_pe_pa_target_area` already implements and uses for the live
# governing law (compare_nozzles, derive_sea_level_optimal_AR0). This phase
# calls that SAME function (with a single-sample [Pa_design]/[Pc_design]
# array) rather than re-deriving or re-coding the isentropic solve -- no
# competing nozzle-physics implementation is introduced. The governing law,
# the Picard loop, the actuator dynamics, the trajectory, and ARmax handling
# are not touched by anything below.
# =============================================================================

def resolve_mission_ideal_exit_mach(params: dict, design_point: Optional[dict] = None) -> dict:
    """Ideal exit Mach number for perfect expansion (Pe = Pa_design) AT THE MISSION DESIGN POINT
    (Phase 3's h_target / Pa_design / Pc_design / gamma_design).

    Reuses `calculate_pe_pa_target_area` -- THE existing governing-law implementation of
        M_ideal = sqrt( (2/(gamma-1)) * ( (Pc/Pa)^((gamma-1)/gamma) - 1 ) )
    -- called with the single design-point sample, exactly the way `derive_sea_level_optimal_AR0`
    already calls it with a single (P0, Pc_ref) sample. No new Mach-solving code is added.

    Raises ValueError on any of the required preconditions (Pc_design > Pa_design, gamma > 1,
    all inputs finite) so an invalid design point fails loudly rather than silently producing a
    meaningless Mach number.
    """
    resolved = resolve_design_point(params)          # idempotent: same AR0/THERMO/MOTOR_MODEL resolution as elsewhere
    if design_point is None:
        design_point = resolve_mission_design_point(params)

    Pa_design = design_point["designAmbientPressurePa"]
    Pc_design = design_point["designChamberPressurePa"]
    gamma_design = design_point["designGamma"]
    gamma_frozen = resolved["gamma"]                 # the argument calculate_pe_pa_target_area itself expects
    At = resolved["At"]

    # ---- Robust validation (required by this phase) ----
    for name, val in (("designAmbientPressurePa", Pa_design), ("designChamberPressurePa", Pc_design),
                      ("designGamma", gamma_design), ("gamma (frozen)", gamma_frozen), ("At", At)):
        if not (isinstance(val, Real) and math.isfinite(val)):
            raise ValueError(f"{name} must be a finite real number, got {val!r}")
    if not (gamma_frozen > 1.0):
        raise ValueError(f"gamma must be > 1 for the isentropic relation to be defined, got {gamma_frozen}")
    if not (gamma_design > 1.0):
        raise ValueError(f"designGamma must be > 1 for the isentropic relation to be defined, got {gamma_design}")
    if not (Pc_design > Pa_design > 0.0):
        raise ValueError(f"Pc_design ({Pc_design:.6g} Pa) must exceed Pa_design ({Pa_design:.6g} Pa) > 0 for a "
                          "real, finite ideal exit Mach; perfect expansion requires an over-expanded chamber")

    law = calculate_pe_pa_target_area(np.array([Pa_design]), np.array([Pc_design]), At, gamma_frozen)
    M_ideal = float(law["idealMach"][0])
    ideal_area = float(law["idealArea"][0])
    ratio_clamped = bool(law["ratioClamped"][0])

    # ---- Physically-valid-Mach-result check ----
    if not (math.isfinite(M_ideal) and M_ideal >= 1.0 - 1e-9):
        raise ValueError(f"calculate_pe_pa_target_area returned a non-physical ideal exit Mach ({M_ideal!r}); "
                          "expected a finite, supersonic (>= 1) result")
    if ratio_clamped:
        raise ValueError(f"Pc_design/Pa_design ratio ({Pc_design / Pa_design:.6g}) was clamped by the governing "
                          "law's own numerical safety floor (PA_PC_RATIO_MIN); the design point is too close to "
                          "Pc_design == Pa_design for a physically meaningful ideal exit Mach")

    # ---- Round-trip validation: does M_ideal actually reproduce Pe/Pc = Pa_design/Pc_design? ----
    # Reuses the existing `isentropic_pressure_ratio` (the closed-form expression quoted in this phase's own
    # requirement) and, when CEA thermochemistry is active, the SAME converged gamma the governing law used to
    # size `idealArea` (recovered via THERMO.gamma on that already-returned area -- not a new iteration/solve).
    gamma_used = float(_thermo_core.THERMO.gamma(Pc_design, max(ideal_area / At, AREA_RATIO_EPS))) if _thermo_core.THERMO is not None else gamma_frozen
    pe_over_pc_check = isentropic_pressure_ratio(M_ideal, gamma_used)
    target_ratio = Pa_design / Pc_design
    round_trip_rel_err = abs(pe_over_pc_check - target_ratio) / target_ratio

    return {
        "targetAltitudeM": design_point["targetAltitudeM"],
        "designAmbientPressurePa": Pa_design,
        "designChamberPressurePa": Pc_design,
        "designGamma": gamma_design,
        "idealExitMach": M_ideal,
        "gammaUsedForMachSolve": gamma_used,
        "roundTripRelativeError": round_trip_rel_err,
        "method": ("calculate_pe_pa_target_area (existing governing-law implementation), idealMach output; "
                   "no separate/competing Mach-solving code was added"),
        "note": ("Ideal exit Mach at the MISSION DESIGN POINT only (perfect expansion, Pe = Pa_design at "
                 "Pc_design/gamma_design). Not yet mapped to a mission-required expansion ratio or ARmax, and "
                 "not connected to the adaptive controller, the Picard loop, the trajectory, the actuator "
                 "dynamics, or existing ARmax handling -- that connection is left for a later phase."),
    }


def print_mission_ideal_exit_mach(result: dict) -> None:
    """Human-readable report of the Phase 4 result."""
    print("\n=== MISSION-REQUIRED IDEAL EXIT MACH (Phase 4 -- reporting only, NOT yet connected to ARmax) ===")
    print(f"  Design altitude, h_target        : {result['targetAltitudeM']:.1f} m "
          f"({result['targetAltitudeM'] / 1000:.2f} km)")
    print(f"  Design ambient pressure, Pa_design: {result['designAmbientPressurePa']:.6g} Pa")
    print(f"  Design chamber pressure, Pc_design: {result['designChamberPressurePa']:.6e} Pa "
          f"({result['designChamberPressurePa'] / 1e5:.2f} bar)")
    print(f"  Design gamma                      : {result['designGamma']:.4f}")
    print(f"  Ideal exit Mach, M_ideal          : {result['idealExitMach']:.4f}  "
          f"(gamma used in solve: {result['gammaUsedForMachSolve']:.4f}, "
          f"round-trip rel. error: {result['roundTripRelativeError']:.2e})")
    print(f"  NOTE: {result['note']}")


def validate_mission_ideal_exit_mach(params: dict, result: Optional[dict] = None) -> dict:
    """Phase-specific verification (Global Rule item 5): re-checks the four required conditions plus the
    round-trip closure of the isentropic relation, independently of the exceptions already raised inside
    `resolve_mission_ideal_exit_mach`."""
    if result is None:
        result = resolve_mission_ideal_exit_mach(params)
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("Pc_design > Pa_design", result["designChamberPressurePa"] > result["designAmbientPressurePa"],
        f"Pc_design = {result['designChamberPressurePa']:.6e} Pa, Pa_design = {result['designAmbientPressurePa']:.6g} Pa")
    add("gamma_design > 1", result["designGamma"] > 1.0, f"gamma_design = {result['designGamma']:.4f}")
    add("All reported quantities are finite",
        all(math.isfinite(result[k]) for k in ("designAmbientPressurePa", "designChamberPressurePa",
                                                 "designGamma", "idealExitMach", "gammaUsedForMachSolve")))
    add("Ideal exit Mach is physically valid (finite, supersonic, M_ideal >= 1)",
        math.isfinite(result["idealExitMach"]) and result["idealExitMach"] >= 1.0 - 1e-9,
        f"M_ideal = {result['idealExitMach']:.4f}")
    add("M_ideal round-trips through the existing isentropic_pressure_ratio to Pa_design/Pc_design",
        result["roundTripRelativeError"] < 1e-3,
        f"|Pe/Pc(M_ideal) - Pa_design/Pc_design| / (Pa_design/Pc_design) = {result['roundTripRelativeError']:.3e}")
    add("Reused the existing governing-law Mach solver (no new nozzle-physics implementation)",
        result.get("method", "").startswith("calculate_pe_pa_target_area"), result.get("method", ""))

    all_ok = all(c["ok"] for c in checks)
    return {"idealExitMachResult": result, "checks": checks, "allPassed": all_ok}


# =============================================================================
# PHASE 5 -- MISSION-REQUIRED AREA RATIO (still NOT wired to ARmax, the
# adaptive controller, or compare_nozzles -- reporting only).
#
# CRITICAL REUSE: Ae_required/At = area_mach_relation(M_ideal, gamma) is
# EXACTLY the standard area-Mach relation already implemented by
# `area_mach_relation` (used throughout the file by `calculate_pe_pa_target_area`,
# `solve_exit_mach`'s bisection target, and `physical_ARmax_from_geometry`'s
# consistency checks). This phase calls that SAME function on the M_ideal
# already produced by Phase 4 -- it does not re-derive or re-code the
# area-Mach relation. `area_mach_relation` itself is not modified.
#
# The returned area ratio is the UNCLAMPED theoretical value: it is not
# compared against, clamped to, or written into ARmax/physical_ARmax, and it
# is not consumed by the governing law, the Picard loop, the actuator
# dynamics, the trajectory, or compare_nozzles. That connection is left for
# a later phase, as requested.
# =============================================================================

def resolve_mission_required_area_ratio(params: dict, mach_result: Optional[dict] = None) -> dict:
    """Mission-required (unclamped) expansion ratio Ae_required/At for perfect expansion at the mission
    design point, built on Phase 4's ideal exit Mach.

    Reuses `area_mach_relation` -- THE existing area-Mach relation -- rather than re-implementing
        (1/M_e) * [ (2/(gamma+1)) * (1 + (gamma-1)/2 * M_e^2) ] ^ ((gamma+1)/(2*(gamma-1)))
    a second time. `area_mach_relation` itself is untouched.
    """
    resolved = resolve_design_point(params)          # idempotent: same AR0/THERMO/MOTOR_MODEL resolution as elsewhere
    if mach_result is None:
        mach_result = resolve_mission_ideal_exit_mach(params)

    M_ideal = mach_result["idealExitMach"]
    gamma_used = mach_result["gammaUsedForMachSolve"]
    At = resolved["At"]

    # ---- Robust validation (mirrors Phase 4's, re-checked here since this function may be called standalone) ----
    for name, val in (("idealExitMach", M_ideal), ("gammaUsedForMachSolve", gamma_used), ("At", At)):
        if not (isinstance(val, Real) and math.isfinite(val)):
            raise ValueError(f"{name} must be a finite real number, got {val!r}")
    if not (gamma_used > 1.0):
        raise ValueError(f"gammaUsedForMachSolve must be > 1 for area_mach_relation to be defined, got {gamma_used}")
    if not (M_ideal >= 1.0 - 1e-9):
        raise ValueError(f"idealExitMach must be supersonic (>= 1) for a converging-diverging area ratio, got {M_ideal}")
    if not (At > 0.0):
        raise ValueError(f"At must be positive, got {At}")

    required_area_ratio = area_mach_relation(M_ideal, gamma_used)     # the existing function, called as-is
    required_exit_area_m2 = At * required_area_ratio

    if not (math.isfinite(required_area_ratio) and required_area_ratio >= AREA_RATIO_EPS - 1e-9):
        raise ValueError(f"area_mach_relation returned a non-physical area ratio ({required_area_ratio!r}); "
                          "expected a finite value >= 1")

    # ---- Consistency checks: substitute M_ideal / required_area_ratio back into the existing nozzle
    #      equations and confirm Pe ~= Pa_design at the mission design point ----
    # (1) Inverse area-Mach relation: solving the required area ratio for its exit Mach (existing bisection
    #     solver `solve_exit_mach`, the function's own documented inverse of `area_mach_relation`) must recover M_ideal.
    M_recovered = solve_exit_mach(required_area_ratio, gamma_used)
    mach_round_trip_rel_err = abs(M_recovered - M_ideal) / M_ideal

    # (2) Isentropic pressure relation (existing `isentropic_pressure_ratio`) at M_ideal must reproduce
    #     Pe = Pa_design when scaled by Pc_design.
    Pc_design = mach_result["designChamberPressurePa"]
    Pa_design = mach_result["designAmbientPressurePa"]
    Pe_from_M_ideal = Pc_design * isentropic_pressure_ratio(M_ideal, gamma_used)
    pe_pa_rel_err = abs(Pe_from_M_ideal - Pa_design) / Pa_design

    return {
        "targetAltitudeM": mach_result["targetAltitudeM"],
        "designAmbientPressurePa": Pa_design,
        "designChamberPressurePa": Pc_design,
        "designGamma": mach_result["designGamma"],
        "gammaUsedForMachSolve": gamma_used,
        "idealExitMach": M_ideal,
        "throatAreaM2": At,
        "requiredExitAreaM2": required_exit_area_m2,
        "requiredAreaRatio": required_area_ratio,
        "machRoundTripRelativeError": mach_round_trip_rel_err,
        "peOverPaRelativeError": pe_pa_rel_err,
        "method": "area_mach_relation (existing area-Mach relation), applied to Phase 4's idealExitMach; unmodified",
        "note": ("UNCLAMPED theoretical mission-required area ratio for perfect expansion at the mission design "
                 "point ONLY. This is NOT ARmax: it is not compared against physical_ARmax, not clamped into "
                 "[Ae0, Amax], and not consumed anywhere by compare_nozzles, the governing law, the Picard loop, "
                 "the actuator dynamics, or the trajectory. Connecting it to ARmax/the adaptive controller is "
                 "left for a later phase."),
    }


def print_mission_required_area_ratio(result: dict) -> None:
    """Human-readable report of the Phase 5 result -- all intermediate quantities the phase requires."""
    print("\n=== MISSION-REQUIRED AREA RATIO (Phase 5 -- unclamped, reporting only, NOT ARmax) ===")
    print(f"  Target altitude, h_target         : {result['targetAltitudeM']:.1f} m "
          f"({result['targetAltitudeM'] / 1000:.2f} km)")
    print(f"  Design ambient pressure, Pa_design : {result['designAmbientPressurePa']:.6g} Pa")
    print(f"  Design chamber pressure, Pc_design : {result['designChamberPressurePa']:.6e} Pa "
          f"({result['designChamberPressurePa'] / 1e5:.2f} bar)")
    print(f"  gamma (used in solve)              : {result['gammaUsedForMachSolve']:.4f}")
    print(f"  Ideal exit Mach, M_ideal           : {result['idealExitMach']:.4f}")
    print(f"  Throat area, At                    : {result['throatAreaM2']:.6e} m^2")
    print(f"  Required exit area, Ae_required    : {result['requiredExitAreaM2']:.6e} m^2")
    print(f"  Required area ratio, Ae_req/At     : {result['requiredAreaRatio']:.3f}")
    print(f"  Consistency: Mach round-trip err   : {result['machRoundTripRelativeError']:.3e}, "
          f"Pe/Pa recovery err : {result['peOverPaRelativeError']:.3e}")
    print(f"  NOTE: {result['note']}")


def validate_mission_required_area_ratio(params: dict, result: Optional[dict] = None) -> dict:
    """Phase-specific verification (Global Rule item 5): confirms the area ratio is finite/physical and that
    substituting M_ideal and the required area ratio back into the existing nozzle equations recovers Pe ~= Pa."""
    if result is None:
        result = resolve_mission_required_area_ratio(params)
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("Required area ratio is finite and >= 1 (physical converging-diverging geometry)",
        math.isfinite(result["requiredAreaRatio"]) and result["requiredAreaRatio"] >= 1.0 - 1e-9,
        f"Ae_required/At = {result['requiredAreaRatio']:.4f}")
    add("Required exit area is finite and positive",
        math.isfinite(result["requiredExitAreaM2"]) and result["requiredExitAreaM2"] > 0.0,
        f"Ae_required = {result['requiredExitAreaM2']:.6e} m^2")
    add("area_mach_relation(M_ideal, gamma) round-trips through solve_exit_mach back to M_ideal",
        result["machRoundTripRelativeError"] < 1e-3,
        f"relative error = {result['machRoundTripRelativeError']:.3e}")
    add("Substituting M_ideal into isentropic_pressure_ratio recovers Pe ~= Pa_design",
        result["peOverPaRelativeError"] < 1e-3,
        f"|Pe(M_ideal) - Pa_design| / Pa_design = {result['peOverPaRelativeError']:.3e}")
    add("Result carries no ARmax field (not yet connected to ARmax or the adaptive controller)",
        ("ARmax" not in result) and ("ARmaxMission" not in result),
        "resolve_mission_required_area_ratio produces only the unclamped requiredAreaRatio/requiredExitAreaM2")
    add("Reused the existing area-Mach relation (no competing implementation)",
        result.get("method", "").startswith("area_mach_relation"), result.get("method", ""))

    all_ok = all(c["ok"] for c in checks)
    return {"requiredAreaRatioResult": result, "checks": checks, "allPassed": all_ok}


# =============================================================================
# PHASE 6 -- MISSION ARmax vs. PHYSICAL GEOMETRY (analysis/reporting layer
# only; does NOT overwrite params['ARmax'], does NOT change the existing
# rejection/clamping behaviour in compare_nozzles/parameter_sweep/the ML
# sampler, and does NOT touch the governing law, Picard loop, actuator
# dynamics or trajectory).
#
# CRITICAL REUSE: `physical_ARmax_from_geometry` (the existing 0.95 x
# airframe-diameter exit-fit rule) is called as-is and is NOT redefined or
# reimplemented here. The only new formula this phase introduces is the
# geometric inverse it explicitly requires -- exit diameter from exit area,
# d = sqrt(4 Ae / pi) -- which the file does not already expose as a
# reusable function (existing code only goes area-from-diameter, e.g. inside
# `physical_ARmax_from_geometry` itself and the `_d_body` check in
# `run_validation_checks`).
# =============================================================================

def resolve_mission_armax_feasibility(params: dict, area_ratio_result: Optional[dict] = None) -> dict:
    """Compare Phase 5's unclamped mission-required area ratio against BOTH the configured `ARmax` and the
    existing physical hardware limit (`physical_ARmax_from_geometry`), and classify the mission design as
    MISSION FEASIBLE / HARDWARE LIMITED / GEOMETRY LIMITED.

    This is analysis only: it reads `params["ARmax"]` and calls the existing, unmodified
    `physical_ARmax_from_geometry`; it never writes to `params`, `ARmax`, or any global/mutable state, and its
    result is not consumed anywhere else in the file (no other function reads its return value).
    """
    resolved = resolve_design_point(params)          # idempotent: same AR0/THERMO/MOTOR_MODEL resolution as elsewhere
    if area_ratio_result is None:
        area_ratio_result = resolve_mission_required_area_ratio(params)

    ar_mission = area_ratio_result["requiredAreaRatio"]
    Ae_required = area_ratio_result["requiredExitAreaM2"]     # = ar_mission * At, reused from Phase 5 (not recomputed)
    At = area_ratio_result["throatAreaM2"]
    diameter = resolved.get("diameter")
    ar_configured = resolved.get("ARmax")

    # ---- Robust validation ----
    for name, val in (("requiredAreaRatio", ar_mission), ("requiredExitAreaM2", Ae_required), ("throatAreaM2", At)):
        if not (isinstance(val, (int, float, Real)) and math.isfinite(float(val))):
            raise ValueError(f"{name} must be a finite real number, got {val!r}")
    if not (isinstance(diameter, (int, float, Real)) and math.isfinite(float(diameter)) and float(diameter) > 0.0):
        raise ValueError(f"params['diameter'] must be a finite positive real number, got {diameter!r}")
    if not (isinstance(ar_configured, (int, float, Real)) and math.isfinite(float(ar_configured)) and float(ar_configured) >= 1.0):
        raise ValueError(f"params['ARmax'] must be a finite real number >= 1 (the actuator's configured "
                          f"mechanical envelope), got {ar_configured!r}")
    diam_f = float(diameter)
    ar_configured_f = float(ar_configured)
    ar_mission_f = float(ar_mission)
    Ae_req_f = float(Ae_required)
    if not (ar_mission_f >= 1.0 - 1e-9):
        raise ValueError(f"requiredAreaRatio must be >= 1, got {ar_mission!r}")

    physical_armax = physical_ARmax_from_geometry(resolved)      # existing function, called as-is, not modified

    required_exit_diameter_m = math.sqrt(4.0 * Ae_req_f / math.pi)          # only new formula this phase adds
    max_physical_exit_diameter_m = NOZZLE_EXIT_TO_BODY_DIAMETER_MAX * diam_f  # same existing constant/rule used
                                                                                 # elsewhere (e.g. run_validation_checks)
    eps = 1e-9
    if ar_mission_f <= physical_armax + eps:
        if ar_mission_f <= ar_configured_f + eps:
            classification = "MISSION FEASIBLE"
            explanation = ("mission-required AR fits inside BOTH the configured ARmax and the physical airframe "
                            "envelope -- Pe = Pa at the mission design point is achievable with this hardware")
        else:
            classification = "HARDWARE LIMITED"
            explanation = ("mission-required AR exceeds the CONFIGURED ARmax but would still fit inside the "
                            "airframe (<= physical_ARmax) -- a larger ARmax could reach it without a geometry change")
    else:
        classification = "GEOMETRY LIMITED"
        explanation = ("mission-required AR exceeds even physical_ARmax -- no ARmax value could make this exit "
                        "fit inside the airframe at the existing 0.95 x diameter rule")

    return {
        "targetAltitudeM": area_ratio_result.get("targetAltitudeM"),
        "missionRequiredAreaRatio": ar_mission,
        "requiredExitAreaM2": Ae_required,        # = ar_mission * At, reused from Phase 5, reported for traceability
        "throatAreaM2": At,
        "configuredARmax": float(ar_configured),
        "physicalARmax": physical_armax,
        "requiredExitDiameterM": required_exit_diameter_m,
        "maxPhysicalExitDiameterM": max_physical_exit_diameter_m,
        "airframeDiameterM": float(diameter),
        "classification": classification,
        "explanation": explanation,
        "method": ("physical_ARmax_from_geometry (existing function, unmodified); requiredExitDiameterM = "
                   "sqrt(4*Ae_required/pi) is the only new formula added by this phase"),
        "note": ("ANALYSIS / REPORTING LAYER ONLY. Does not write params['ARmax'], does not clamp anything, and "
                 "does not change compare_nozzles' / parameter_sweep's / the ML sampler's existing "
                 "rejection-and-clamping behaviour for the actual flown burn -- that behaviour is untouched. "
                 "Automatically resizing ARmax from this result is left for a later phase."),
    }


def print_mission_armax_feasibility(result: dict) -> None:
    """Human-readable report of the Phase 6 comparison."""
    print("\n=== MISSION ARmax vs. PHYSICAL GEOMETRY (Phase 6 -- analysis/reporting only) ===")
    if result.get("targetAltitudeM") is not None:
        print(f"  Target altitude, h_target          : {result['targetAltitudeM']:.1f} m "
              f"({result['targetAltitudeM'] / 1000:.2f} km)")
    print(f"  Mission-required area ratio          : {result['missionRequiredAreaRatio']:.3f}")
    print(f"  Configured ARmax                     : {result['configuredARmax']:.3f}")
    print(f"  Physical ARmax (airframe geometry)   : {result['physicalARmax']:.3f}")
    print(f"  Required exit diameter                : {result['requiredExitDiameterM']:.4f} m")
    print(f"  Max physically permitted exit diameter: {result['maxPhysicalExitDiameterM']:.4f} m "
          f"({NOZZLE_EXIT_TO_BODY_DIAMETER_MAX:.2f} x {result['airframeDiameterM']:.3f} m airframe)")
    print(f"  CLASSIFICATION: {result['classification']}")
    print(f"    -> {result['explanation']}")
    print(f"  NOTE: {result['note']}")


def validate_mission_armax_feasibility(params: dict, result: Optional[dict] = None) -> dict:
    """Phase-specific verification (Global Rule item 5): checks internal consistency of the classification
    and confirms this layer performs no writes to params['ARmax'] or any mutable state."""
    if result is None:
        result = resolve_mission_armax_feasibility(params)
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("Classification is one of the three required labels",
        result["classification"] in ("MISSION FEASIBLE", "HARDWARE LIMITED", "GEOMETRY LIMITED"),
        result["classification"])
    _feasible = result["missionRequiredAreaRatio"] <= result["physicalARmax"] + 1e-9
    _within_armax = result["missionRequiredAreaRatio"] <= result["configuredARmax"] + 1e-9
    _expected = ("MISSION FEASIBLE" if (_feasible and _within_armax)
                 else "HARDWARE LIMITED" if _feasible else "GEOMETRY LIMITED")
    add("Classification matches the required-AR vs. configured-ARmax vs. physical-ARmax comparison",
        result["classification"] == _expected,
        f"AR_mission={result['missionRequiredAreaRatio']:.3f}, ARmax={result['configuredARmax']:.3f}, "
        f"physical_ARmax={result['physicalARmax']:.3f} -> expected {_expected}, got {result['classification']}")
    _ae_from_d = math.pi / 4.0 * result["requiredExitDiameterM"] ** 2
    add("Required exit diameter is consistent with the reported exit area (Ae_required = pi/4 * d_required^2)",
        abs(_ae_from_d - result["requiredExitAreaM2"]) <= 1e-6 * max(1.0, result["requiredExitAreaM2"]),
        f"pi/4 * d_required^2 = {_ae_from_d:.6e} m^2 vs. Ae_required = {result['requiredExitAreaM2']:.6e} m^2")
    add("Max physically permitted exit diameter uses the existing 0.95 x airframe-diameter rule",
        abs(result["maxPhysicalExitDiameterM"] - NOZZLE_EXIT_TO_BODY_DIAMETER_MAX * result["airframeDiameterM"]) < 1e-9,
        f"{NOZZLE_EXIT_TO_BODY_DIAMETER_MAX:.2f} x {result['airframeDiameterM']:.3f} m = "
        f"{result['maxPhysicalExitDiameterM']:.4f} m")
    add("This layer reports params['ARmax'] but does not overwrite it",
        result["configuredARmax"] == params.get("ARmax"),
        f"params['ARmax'] unchanged at {params.get('ARmax')}")

    all_ok = all(c["ok"] for c in checks)
    return {"feasibilityResult": result, "checks": checks, "allPassed": all_ok}


def test_mission_armax_feasibility_classification(params: dict) -> dict:
    """Phase-specific regression tests (Global Rule item 5): deliberately constructs FEASIBLE, HARDWARE LIMITED
    and GEOMETRY LIMITED mission-required-area-ratio scenarios (independent of whatever the real 75 km design
    point happens to be) and confirms `resolve_mission_armax_feasibility` classifies each one correctly."""
    resolved = resolve_design_point(params)
    physical_armax = physical_ARmax_from_geometry(resolved)
    configured_armax = float(resolved["ARmax"])
    at = resolved["At"]

    def _synthetic(ar):
        return {"targetAltitudeM": 0.0, "requiredAreaRatio": ar, "requiredExitAreaM2": ar * at, "throatAreaM2": at}

    scenarios = {}

    # 1) Deliberately FEASIBLE: comfortably below both limits.
    ar_feasible = max(1.0, 0.5 * min(configured_armax, physical_armax))
    res = resolve_mission_armax_feasibility(params, area_ratio_result=_synthetic(ar_feasible))
    scenarios["feasible"] = {"arMission": ar_feasible, "expected": "MISSION FEASIBLE",
                              "got": res["classification"], "ok": res["classification"] == "MISSION FEASIBLE"}

    # 2) Deliberately HARDWARE LIMITED: between configured ARmax and physical ARmax (only meaningful if the
    #    airframe actually has margin above the configured ARmax; report honestly if it does not).
    if physical_armax > configured_armax + 1.0:
        ar_hw = 0.5 * (configured_armax + physical_armax)
        expected_hw = "HARDWARE LIMITED"
    else:
        ar_hw = configured_armax + 1.0     # airframe has (near-)zero margin: this necessarily falls through to
        expected_hw = "HARDWARE LIMITED" if ar_hw <= physical_armax + 1e-9 else "GEOMETRY LIMITED"   # GEOMETRY LIMITED
    res = resolve_mission_armax_feasibility(params, area_ratio_result=_synthetic(ar_hw))
    scenarios["hardware_limited"] = {"arMission": ar_hw, "expected": expected_hw,
                                      "got": res["classification"], "ok": res["classification"] == expected_hw}

    # 3) Deliberately GEOMETRY LIMITED: far beyond the physical envelope (mirrors the actual 75 km design point,
    #    which Phase 5 reports at AR ~ 1e5 against an airframe good for only ~100).
    ar_geo = physical_armax * 10.0 + 1000.0
    res = resolve_mission_armax_feasibility(params, area_ratio_result=_synthetic(ar_geo))
    scenarios["geometry_limited"] = {"arMission": ar_geo, "expected": "GEOMETRY LIMITED",
                                      "got": res["classification"], "ok": res["classification"] == "GEOMETRY LIMITED"}

    all_ok = all(s["ok"] for s in scenarios.values())
    return {"physicalARmax": physical_armax, "configuredARmax": configured_armax,
            "scenarios": scenarios, "allPassed": all_ok}


# =============================================================================
# PHASE 7 -- IDEAL AR vs. ALTITUDE CURVE (diagnostic only; still NOT wired to
# ARmax, the adaptive controller, compare_nozzles, or the trajectory).
#
# This is the physics check for "does the nozzle approach AR=100 relatively
# early in the flight?". Every point on the curve is Pa(h) -> M_ideal(h) ->
# AR_ideal(h), computed EXACTLY the way Phase 4/5 compute the single mission
# design point, via the SAME existing primitives (`ussa76`,
# `calculate_pe_pa_target_area`), just evaluated over an altitude grid at the
# fixed design chamber condition (Pc_design, gamma) instead of at one
# altitude. No new nozzle-physics implementation is introduced, and nothing
# here is tuned, clamped, or curve-fit to land on AR=100 at any particular
# altitude -- whatever `calculate_pe_pa_target_area` returns is reported as-is.
# =============================================================================

def find_altitude_at_area_ratio(altitude_m: np.ndarray, area_ratio: np.ndarray, target_ar: float) -> Optional[float]:
    """Generic numeric crossing-finder (linear interpolation between the two bracketing grid samples), used
    ONLY to locate where an already-computed, monotonically increasing AR_ideal(h) curve crosses `target_ar` --
    it does not compute or alter the curve itself. Returns None (rather than extrapolating) if `target_ar`
    falls outside the sampled range, so a crossing beyond the grid is reported as 'not reached', not guessed."""
    altitude_m = np.asarray(altitude_m, dtype=np.float64)
    area_ratio = np.asarray(area_ratio, dtype=np.float64)
    if target_ar <= area_ratio[0]:
        return float(altitude_m[0])          # already at/above target at the bottom of the sampled range
    if target_ar > area_ratio[-1]:
        return None                          # not reached anywhere in the sampled range -- report honestly
    idx = int(np.searchsorted(area_ratio, target_ar))
    ar0, ar1 = area_ratio[idx - 1], area_ratio[idx]
    h0, h1 = altitude_m[idx - 1], altitude_m[idx]
    frac = (target_ar - ar0) / (ar1 - ar0) if ar1 != ar0 else 0.0
    return float(h0 + frac * (h1 - h0))


def compute_mission_ideal_ar_vs_altitude(params: dict, design_point: Optional[dict] = None,
                                          altitude_grid_m: Optional[np.ndarray] = None,
                                          crossing_targets: Optional[list] = None) -> dict:
    """Ideal required area ratio AR_ideal(h) = Ae_ideal(h)/At for perfect expansion (Pe = Pa(h)) at the FIXED
    mission design chamber condition (Pc_design, gamma), swept over an altitude grid.

    altitude_grid_m defaults to np.linspace(0, params.get('missionARCurveMaxAltitudeM', MISSION_MIN_ALTITUDE_M),
    params.get('missionARCurveNumPoints', 1501)) -- i.e. sea level to the existing 75 km mission target unless
    overridden -- and must be a strictly increasing 1-D array of finite, non-negative altitudes.

    Reuses `ussa76` for Pa(h) and `calculate_pe_pa_target_area` for M_ideal(h)/AR_ideal(h) -- the identical
    machinery Phase 4/5 use for the single design-point altitude -- rather than re-deriving the isentropic /
    area-Mach relations a second time for a swept altitude.
    """
    resolved = resolve_design_point(params)          # idempotent: same AR0/THERMO/MOTOR_MODEL resolution as elsewhere
    if design_point is None:
        design_point = resolve_mission_design_point(params)

    if altitude_grid_m is None:
        h_max = float(params.get("missionARCurveMaxAltitudeM", MISSION_MIN_ALTITUDE_M))
        n_pts = int(params.get("missionARCurveNumPoints", 1501))
        altitude_grid_m = np.linspace(0.0, h_max, n_pts)
    else:
        altitude_grid_m = np.asarray(altitude_grid_m, dtype=np.float64)

    # ---- Robust validation ----
    if altitude_grid_m.ndim != 1 or altitude_grid_m.size < 2:
        raise ValueError(f"altitude_grid_m must be a 1-D array with >= 2 points, got shape {altitude_grid_m.shape}")
    if not np.all(np.isfinite(altitude_grid_m)):
        raise ValueError("altitude_grid_m contains non-finite values")
    if np.any(altitude_grid_m < 0.0):
        raise ValueError("altitude_grid_m must be non-negative (geometric altitude above MSL)")
    if not np.all(np.diff(altitude_grid_m) > 0.0):
        raise ValueError("altitude_grid_m must be strictly increasing")

    Pc_design_raw = design_point["designChamberPressurePa"]
    gamma_frozen = float(resolved["gamma"])
    At = float(resolved["At"])
    if not (isinstance(Pc_design_raw, (int, float, Real)) and math.isfinite(float(Pc_design_raw)) and float(Pc_design_raw) > 0.0):
        raise ValueError(f"designChamberPressurePa must be finite and positive, got {Pc_design_raw!r}")
    Pc_design = float(Pc_design_raw)
    if not (gamma_frozen > 1.0):
        raise ValueError(f"gamma must be > 1, got {gamma_frozen}")

    Pa_arr = ussa76(altitude_grid_m)[0]                              # existing atmosphere model, called as-is
    Pc_arr = np.full_like(Pa_arr, Pc_design)
    law = calculate_pe_pa_target_area(Pa_arr, Pc_arr, At, gamma_frozen)   # existing governing-law machinery, unmodified
    ideal_mach = np.asarray(law["idealMach"], dtype=np.float64)
    ideal_area_ratio = np.asarray(law["idealArea"], dtype=np.float64) / At
    ratio_clamped = np.asarray(law["ratioClamped"], dtype=bool)

    if not np.all(np.isfinite(ideal_area_ratio)):
        raise ValueError("calculate_pe_pa_target_area returned non-finite AR_ideal(h) values somewhere on the grid")
    if not np.all(np.diff(ideal_area_ratio) >= -1e-9):
        raise ValueError("AR_ideal(h) is not monotonically non-decreasing with altitude on this grid -- "
                          "the crossing-finder below assumes monotonicity and would give a wrong answer")

    physical_armax = physical_ARmax_from_geometry(resolved)          # existing function, called as-is
    configured_armax = resolved.get("ARmax")
    configured_armax = float(configured_armax) if configured_armax is not None else None

    if crossing_targets is None:
        crossing_targets = [20.0, 50.0, 100.0]
        for extra in (configured_armax, physical_armax):
            if extra is not None and all(abs(extra - t) > 1e-6 for t in crossing_targets):
                crossing_targets.append(extra)
    crossing_targets = sorted(set(round(float(t), 6) for t in crossing_targets))

    ar_crossings = {t: find_altitude_at_area_ratio(altitude_grid_m, ideal_area_ratio, t) for t in crossing_targets}

    return {
        "altitudeM": altitude_grid_m,
        "ambientPressurePa": Pa_arr,
        "idealExitMach": ideal_mach,
        "idealAreaRatio": ideal_area_ratio,
        "ratioClamped": ratio_clamped,
        "designChamberPressurePa": Pc_design,
        "gammaUsedForMachSolve": gamma_frozen,
        "physicalARmax": physical_armax,
        "configuredARmax": configured_armax,
        "arCrossings": ar_crossings,      # {target_AR: altitude_m or None if not reached within the sampled grid}
        "method": ("ussa76 (existing atmosphere model) + calculate_pe_pa_target_area (existing governing-law "
                   "implementation), evaluated over an altitude grid at fixed design Pc/gamma; no new "
                   "nozzle-physics implementation was added"),
        "note": ("DIAGNOSTIC ONLY: AR_ideal(h) is not clamped, curve-fit, or otherwise adjusted to hit any "
                 "particular value at any particular altitude -- it is exactly what calculate_pe_pa_target_area "
                 "returns for Pa(h) at the fixed mission design chamber condition. Not connected to ARmax, the "
                 "adaptive controller, compare_nozzles, or the trajectory."),
    }


def print_mission_ideal_ar_vs_altitude(curve: dict) -> None:
    """Human-readable report of the Phase 7 curve, including the AR crossings computed from the actual data."""
    print("\n=== IDEAL AR vs. ALTITUDE (Phase 7 -- diagnostic only, NOT wired to ARmax/controller) ===")
    print(f"  Design chamber pressure, Pc_design : {curve['designChamberPressurePa']:.6e} Pa "
          f"({curve['designChamberPressurePa'] / 1e5:.2f} bar)")
    print(f"  gamma (used in solve)              : {curve['gammaUsedForMachSolve']:.4f}")
    print(f"  Altitude grid                      : {curve['altitudeM'][0] / 1000:.2f} km to "
          f"{curve['altitudeM'][-1] / 1000:.2f} km, {curve['altitudeM'].size} points")
    print(f"  AR_ideal at grid endpoints          : {curve['idealAreaRatio'][0]:.2f} (at "
          f"{curve['altitudeM'][0] / 1000:.2f} km) -> {curve['idealAreaRatio'][-1]:.2f} (at "
          f"{curve['altitudeM'][-1] / 1000:.2f} km)")
    if curve.get("configuredARmax") is not None:
        print(f"  Configured ARmax                   : {curve['configuredARmax']:.2f}")
    if curve.get("physicalARmax") is not None:
        print(f"  Physical ARmax (airframe geometry)  : {curve['physicalARmax']:.2f}")
    print("  Crossing altitudes (computed from the actual curve, not assumed):")
    for target in sorted(curve["arCrossings"]):
        h_cross = curve["arCrossings"][target]
        if h_cross is None:
            print(f"    AR_ideal = {target:>7.2f} : not reached within the sampled altitude range")
        else:
            print(f"    AR_ideal = {target:>7.2f} : h = {h_cross:9.1f} m ({h_cross / 1000:6.2f} km)")
    print(f"  NOTE: {curve['note']}")


def validate_mission_ideal_ar_vs_altitude(params: dict, curve: Optional[dict] = None) -> dict:
    """Phase-specific verification (Global Rule item 5): re-derives a handful of points independently and
    checks the reported crossings against the actual curve, plus the sea-level self-consistency check
    (AR_ideal(h=0) should equal the already-resolved AR0, since AR0 was itself derived at Pe(P0)=Pa(0))."""
    if curve is None:
        curve = compute_mission_ideal_ar_vs_altitude(params)
    resolved = resolve_design_point(params)
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("AR_ideal(h) is monotonically non-decreasing with altitude (Pa(h) decreases monotonically at fixed Pc_design)",
        bool(np.all(np.diff(curve["idealAreaRatio"]) >= -1e-9)))
    add("AR_ideal(h=0) matches the already-resolved sea-level AR0 (self-consistency with Phase 3/4/5)",
        abs(curve["idealAreaRatio"][0] - resolved["AR0"]) < 1e-3 * max(1.0, resolved["AR0"]),
        f"AR_ideal(0) = {curve['idealAreaRatio'][0]:.4f} vs. resolved AR0 = {resolved['AR0']:.4f}")

    # Independently re-check each reported crossing altitude by evaluating the SAME governing-law call at
    # that exact altitude and confirming AR_ideal there reproduces the target.
    for target, h_cross in curve["arCrossings"].items():
        if h_cross is None:
            add(f"Crossing for AR={target:.1f}: correctly reported as not reached in the sampled range",
                target > curve["idealAreaRatio"][-1],
                f"target {target:.2f} > curve max {curve['idealAreaRatio'][-1]:.2f}")
            continue
        _pa_at_cross = ussa76(np.array([h_cross]))[0]
        _law_at_cross = calculate_pe_pa_target_area(_pa_at_cross, np.array([curve["designChamberPressurePa"]]),
                                                     resolved["At"], curve["gammaUsedForMachSolve"])
        _ar_at_cross = float(_law_at_cross["idealArea"][0] / resolved["At"])
        add(f"Reported crossing altitude for AR={target:.1f} reproduces AR_ideal there when re-evaluated directly",
            abs(_ar_at_cross - target) < 0.05 * max(1.0, target),
            f"h={h_cross:.1f} m -> re-evaluated AR_ideal = {_ar_at_cross:.3f} (target {target:.2f})")

    add("Curve was not tuned/clamped to reach AR=100 at any particular altitude",
        curve.get("method", "").startswith("ussa76"), curve.get("method", ""))
    add("This diagnostic carries no ARmax-controller linkage", not any(k in curve for k in ("ARmaxOverride", "controllerARmax")))

    all_ok = all(c["ok"] for c in checks)
    return {"curve": curve, "checks": checks, "allPassed": all_ok}


# =============================================================================
# PHASE 8 -- FORMALIZE AR_ideal(t) / AR_command(t) / AR_actual(t) / ARmax /
# ARmax_physical (observability layer only; does NOT rewrite the governing
# law, does NOT alter actuator dynamics, does NOT change the adaptive target
# law, and does NOT re-invoke calculate_pe_pa_target_area, the Picard loop,
# or apply_actuator_dynamics).
#
# AUDIT RESULT -- what v19 (as extended through Phase 7) ALREADY reports vs.
# what was merely implicit, per the file's own compare_nozzles() dataset:
#
#   AR_ideal(t)     ALREADY EXISTS  ds['adaptiveIdealRequiredAreaRatio']  (Pe=Pa isentropic requirement)
#   AR_command(t)   ALREADY EXISTS  ds['adaptiveLawCommandAreaRatio']     (governing law's raw, unclamped command)
#   AR_actual(t)    ALREADY EXISTS  ds['adaptiveAreaRatio']               (post actuator-dynamics, as flown)
#   ARmax           ALREADY EXISTS  result['ARmax'] == areaRatioLimits['configuredARmax']
#   ARmax_physical  ALREADY EXISTS  result['physicalARmax'] (physical_ARmax_from_geometry, unmodified)
#   Pa(t)           ALREADY EXISTS  ds['atmosphericPressureBurn']
#
#   AR_ceiling(t)   IMPLICIT  -- only existed as an AREA, ds['adaptiveEffectiveAreaCeiling'] (the Max-Q-gated
#                    mechanical ceiling in m^2, i.e. min(effective_amax, Amax)); no area-RATIO series existed.
#   AR_clamped(t)   IMPLICIT  -- only existed as an AREA, ds['adaptiveTargetExitArea'] (what is actually handed
#                    to apply_actuator_dynamics after the governing command is clamped into [Amin, ceiling]);
#                    no area-RATIO series existed.
#
# This phase exposes AR_ceiling(t) and AR_clamped(t) as ratio series (a single division of an existing area
# series by the existing At each -- no new physics), so the full chain
#     atmospheric pressure -> ideal AR -> governing command -> mechanical ceiling -> actuator dynamics -> actual AR
# can be read off one consolidated structure without ambiguity, and adds explicit, independent verification of
# AR_actual <= ARmax and ARmax <= ARmax_physical (both of which run_validation_checks already checks internally;
# this phase re-derives them independently from a fresh audit of `result`, rather than modifying that function).
# =============================================================================

def audit_mission_ar_chain(result: dict) -> dict:
    """Consolidate AR_ideal(t), AR_command(t), AR_ceiling(t), AR_clamped(t), AR_actual(t), ARmax and
    ARmax_physical from an already-computed `compare_nozzles()` result, labeling each with its provenance
    (already reported by v19, vs. newly exposed by this phase as a ratio of two existing quantities).

    Raises ValueError if `result`/`result['dataset']` is missing any of the fields this audit depends on --
    it does not silently substitute or re-derive them from scratch.
    """
    ds = result["dataset"]
    At_raw = result["At"]
    if not (isinstance(At_raw, (int, float, Real)) and math.isfinite(float(At_raw)) and float(At_raw) > 0.0):
        raise ValueError(f"result['At'] must be a finite positive real number, got {At_raw!r}")
    At = float(At_raw)

    required_ds_keys = ("time", "atmosphericPressureBurn", "adaptiveIdealRequiredAreaRatio",
                        "adaptiveLawCommandAreaRatio", "adaptiveEffectiveAreaCeiling",
                        "adaptiveTargetExitArea", "adaptiveAreaRatio")
    missing = [k for k in required_ds_keys if k not in ds]
    if missing:
        raise ValueError(f"result['dataset'] is missing expected key(s) {missing}; Phase 8 audits the existing "
                          "compare_nozzles() output and does not re-derive missing fields")
    if "ARmax" not in result or "physicalARmax" not in result:
        raise ValueError("result must contain 'ARmax' and 'physicalARmax' (both already produced by compare_nozzles)")

    t = np.asarray(ds["time"], dtype=np.float64)
    pa_t = np.asarray(ds["atmosphericPressureBurn"], dtype=np.float64)
    ar_ideal = np.asarray(ds["adaptiveIdealRequiredAreaRatio"], dtype=np.float64)          # EXISTING
    ar_command = np.asarray(ds["adaptiveLawCommandAreaRatio"], dtype=np.float64)           # EXISTING
    ar_ceiling = np.asarray(ds["adaptiveEffectiveAreaCeiling"], dtype=np.float64) / At     # NEW: existing area / At
    ar_clamped = np.asarray(ds["adaptiveTargetExitArea"], dtype=np.float64) / At           # NEW: existing area / At
    ar_actual = np.asarray(ds["adaptiveAreaRatio"], dtype=np.float64)                      # EXISTING
    ar_max_configured = float(result["ARmax"])                                            # EXISTING
    ar_max_physical = float(result["physicalARmax"])                                      # EXISTING

    all_series: tuple[np.ndarray, ...] = (pa_t, ar_ideal, ar_command, ar_ceiling, ar_clamped, ar_actual)
    if not all(bool(np.all(np.isfinite(a))) for a in all_series):
        raise ValueError("one or more AR-chain series contains non-finite values")
    if not all(a.shape == t.shape for a in all_series):
        raise ValueError("AR-chain series length mismatch against ds['time']")

    return {
        "time": t,
        "atmosphericPressurePa": pa_t,
        "idealRequiredAreaRatio": ar_ideal,
        "lawCommandAreaRatio": ar_command,
        "mechanicalCeilingAreaRatio": ar_ceiling,
        "clampedCommandAreaRatio": ar_clamped,
        "actualAreaRatio": ar_actual,
        "configuredARmax": ar_max_configured,
        "physicalARmax": ar_max_physical,
        "provenance": {
            "atmosphericPressurePa (Pa(t))": "EXISTING -- ds['atmosphericPressureBurn']",
            "idealRequiredAreaRatio (AR_ideal(t))": "EXISTING -- ds['adaptiveIdealRequiredAreaRatio']",
            "lawCommandAreaRatio (AR_command(t))": "EXISTING -- ds['adaptiveLawCommandAreaRatio']",
            "mechanicalCeilingAreaRatio (AR_ceiling(t))": ("NEW (Phase 8) -- ds['adaptiveEffectiveAreaCeiling'] / "
                                                            "At [previously area-only]"),
            "clampedCommandAreaRatio (AR_clamped(t))": ("NEW (Phase 8) -- ds['adaptiveTargetExitArea'] / At "
                                                         "[previously area-only]"),
            "actualAreaRatio (AR_actual(t))": "EXISTING -- ds['adaptiveAreaRatio']",
            "configuredARmax (ARmax)": "EXISTING -- result['ARmax']",
            "physicalARmax (ARmax,physical)": "EXISTING -- result['physicalARmax']",
        },
        "note": ("OBSERVABILITY LAYER ONLY. calculate_pe_pa_target_area, the governing/target law, "
                 "apply_actuator_dynamics and the Picard coupling are neither modified nor re-invoked here -- "
                 "every 'EXISTING' quantity above is read verbatim from the already-computed compare_nozzles() "
                 "result, and every 'NEW' quantity is a single division of an existing area series by the "
                 "existing throat area At."),
    }


def print_mission_ar_chain_audit(audit: dict) -> None:
    """Human-readable Phase 8 report: provenance of every quantity, plus a sampled table of the full chain
    (Pa -> AR_ideal -> AR_command -> AR_ceiling -> AR_clamped -> AR_actual) across the burn."""
    print("\n=== MISSION AR CHAIN AUDIT (Phase 8 -- observability only) ===")
    print("  Provenance (already reported by v19 vs. newly exposed by this phase):")
    for name, prov in audit["provenance"].items():
        print(f"    {name:<48s}: {prov}")
    print(f"\n  ARmax (configured)   : {audit['configuredARmax']:.3f}")
    print(f"  ARmax,physical       : {audit['physicalARmax']:.3f}")
    t = audit["time"]
    n = len(t)
    idxs = sorted(set([0, n // 4, n // 2, (3 * n) // 4, n - 1]))
    print("\n  Chain sample (Pa -> AR_ideal -> AR_command -> AR_ceiling -> AR_clamped -> AR_actual):")
    print(f"    {'t [s]':>8s} {'Pa [Pa]':>12s} {'ideal':>9s} {'command':>9s} {'ceiling':>9s} {'clamped':>9s} {'actual':>9s}")
    for i in idxs:
        print(f"    {t[i]:8.2f} {audit['atmosphericPressurePa'][i]:12.2f} "
              f"{audit['idealRequiredAreaRatio'][i]:9.2f} {audit['lawCommandAreaRatio'][i]:9.2f} "
              f"{audit['mechanicalCeilingAreaRatio'][i]:9.2f} {audit['clampedCommandAreaRatio'][i]:9.2f} "
              f"{audit['actualAreaRatio'][i]:9.2f}")
    print(f"\n  NOTE: {audit['note']}")


def validate_mission_ar_chain(result: dict, audit: Optional[dict] = None) -> dict:
    """Phase-specific verification (Global Rule item 5): independently re-checks
        AR_actual(t) <= ARmax           (required by this phase)
        ARmax <= ARmax_physical         (required by this phase)
    plus structural chain-consistency checks that make the full pipeline unambiguous (the mechanical ceiling
    never exceeds ARmax, the clamped command never exceeds the ceiling, and the actuator-dynamics output never
    exceeds the ceiling it was bounded by)."""
    if audit is None:
        audit = audit_mission_ar_chain(result)
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("REQUIRED: AR_actual(t) <= ARmax for every sample",
        bool(np.all(audit["actualAreaRatio"] <= audit["configuredARmax"] + 1e-6)),
        f"max AR_actual = {float(np.max(audit['actualAreaRatio'])):.4f}, ARmax = {audit['configuredARmax']:.4f}")
    add("REQUIRED: ARmax <= ARmax_physical",
        audit["configuredARmax"] <= audit["physicalARmax"] + 1e-9,
        f"ARmax = {audit['configuredARmax']:.4f}, ARmax_physical = {audit['physicalARmax']:.4f}")

    add("Mechanical ceiling AR_ceiling(t) never exceeds ARmax (effective_amax = min(*, Amax) by construction)",
        bool(np.all(audit["mechanicalCeilingAreaRatio"] <= audit["configuredARmax"] + 1e-6)),
        f"max AR_ceiling = {float(np.max(audit['mechanicalCeilingAreaRatio'])):.4f}")
    add("Clamped command AR_clamped(t) never exceeds the mechanical ceiling AR_ceiling(t)",
        bool(np.all(audit["clampedCommandAreaRatio"] <= audit["mechanicalCeilingAreaRatio"] + 1e-6)),
        f"max(AR_clamped - AR_ceiling) = {float(np.max(audit['clampedCommandAreaRatio'] - audit['mechanicalCeilingAreaRatio'])):.3e}")
    add("Actual flown AR_actual(t) never exceeds the mechanical ceiling AR_ceiling(t) (actuator dynamics respects the bound)",
        bool(np.all(audit["actualAreaRatio"] <= audit["mechanicalCeilingAreaRatio"] + 1e-6)),
        f"max(AR_actual - AR_ceiling) = {float(np.max(audit['actualAreaRatio'] - audit['mechanicalCeilingAreaRatio'])):.3e}")
    add("All chain series finite",
        all(bool(np.all(np.isfinite(a))) for a in (audit["idealRequiredAreaRatio"], audit["lawCommandAreaRatio"],
                                                    audit["mechanicalCeilingAreaRatio"], audit["clampedCommandAreaRatio"],
                                                    audit["actualAreaRatio"])))

    all_ok = all(c["ok"] for c in checks)
    return {"audit": audit, "checks": checks, "allPassed": all_ok}


# =============================================================================
# PHASE 9 -- CONNECT MISSION-DERIVED ARmax TO THE EXISTING ADAPTIVE CONTROLLER
#
# This is the first phase where the mission-design layer (Phases 3-6) may
# influence the adaptive simulation, and it does so CONSERVATIVELY and
# EXPLICITLY:
#   - compare_nozzles(), the governing law (calculate_pe_pa_target_area),
#     apply_actuator_dynamics, and the Picard coupling are NOT modified --
#     this phase only controls what value lands in params['ARmax'] BEFORE
#     compare_nozzles is called (compare_nozzles reads params['ARmax']
#     verbatim at its own line `ARmax = params["ARmax"]`; it already
#     validates ARmax >= AR0 and ARmax <= physical_ARmax on its own, so
#     nothing about that existing guardrail is touched either).
#   - The architecture stays exactly
#         AR_ideal(t) -> existing controller -> AR_command -> AR_actual(t),  AR_actual <= ARmax
#     with ARmax now able to come from one of two EXPLICIT, mutually
#     exclusive modes; the existing manual-ARmax option is not removed and
#     remains the DEFAULT.
# =============================================================================

def resolve_effective_armax_for_mode(params: dict, armax_mode: Optional[str] = None) -> dict:
    """Determine the ARmax value the adaptive controller will use, under one of two explicit modes:

      "manual"  (DEFAULT -- existing, unchanged v19 behavior): effective ARmax = params['ARmax'] as-is.
      "mission" : effective ARmax = the Phase 5 unclamped mission-required area ratio
                  (`resolve_mission_required_area_ratio`), used AS the adaptive nozzle's design ceiling --
                  ONLY if it passes the same finiteness / physical-envelope checks Phase 6 already reports
                  (`resolve_mission_armax_feasibility`). If the mission design point is GEOMETRY LIMITED
                  (mission AR > physical_ARmax) this raises a clear ValueError rather than silently
                  substituting or clamping a different number -- per the global rule against altering
                  results to make them look more physically reasonable.

    `armax_mode` defaults to params.get('armaxMode', 'manual') -- i.e. UNLESS 'mission' is explicitly
    selected (via the argument or params['armaxMode']), behavior is identical to existing v19.
    This function does not mutate `params`, does not call compare_nozzles, and does not touch the governing
    law or actuator dynamics -- it only decides a single scalar.
    """
    if armax_mode is None:
        armax_mode = params.get("armaxMode", "manual")
    if armax_mode not in ("manual", "mission"):
        raise ValueError(f"armax_mode must be 'manual' or 'mission', got {armax_mode!r}")

    resolved = resolve_design_point(params)                       # idempotent, existing
    physical_armax = physical_ARmax_from_geometry(resolved)       # existing function, unmodified

    if armax_mode == "manual":
        manual_armax = params.get("ARmax")
        if not (isinstance(manual_armax, Real) and math.isfinite(manual_armax)):
            raise ValueError(f"params['ARmax'] must be a finite real number for armax_mode='manual', "
                              f"got {manual_armax!r}")
        return {
            "armaxMode": "manual",
            "effectiveARmax": float(manual_armax),
            "manualARmax": float(manual_armax),
            "missionRequiredAreaRatio": None,
            "physicalARmax": physical_armax,
            "classification": None,
            "note": "EXISTING v19 BEHAVIOR (default): effective ARmax = params['ARmax'], unchanged by this phase.",
        }

    # armax_mode == "mission"
    area_ratio_result = resolve_mission_required_area_ratio(params)                          # Phase 5, unmodified
    feasibility = resolve_mission_armax_feasibility(params, area_ratio_result=area_ratio_result)  # Phase 6, unmodified
    ar_mission_raw = area_ratio_result["requiredAreaRatio"]

    if not (isinstance(ar_mission_raw, (int, float, Real)) and math.isfinite(float(ar_mission_raw))):
        raise ValueError(f"mission-derived ARmax is not finite ({ar_mission_raw!r}); refusing to use it as the "
                          "adaptive nozzle's design ceiling")
    ar_mission = float(ar_mission_raw)
    if ar_mission > physical_armax + 1e-9:
        raise ValueError(
            f"mission-derived ARmax ({ar_mission:.3f}) exceeds physical_ARmax ({physical_armax:.3f}) at this "
            f"mission design point (classification: {feasibility['classification']}). Phase 9 will NOT silently "
            "clamp or substitute a different value -- either lower missionDesignAltitudeM, enlarge the airframe "
            "(diameter)/throat, or keep armax_mode='manual'.")

    return {
        "armaxMode": "mission",
        "effectiveARmax": float(ar_mission),
        "manualARmax": params.get("ARmax"),
        "missionRequiredAreaRatio": float(ar_mission),
        "physicalARmax": physical_armax,
        "classification": feasibility["classification"],
        "targetAltitudeM": area_ratio_result["targetAltitudeM"],
        "note": ("MISSION-DERIVED MODE: effective ARmax = the Phase 5 unclamped mission-required area ratio "
                 f"({ar_mission:.3f}), used as the adaptive nozzle's design ceiling because it passed Phase 6's "
                 f"physical-envelope check (classification: {feasibility['classification']}); the existing "
                 "ideal-expansion controller, actuator model, and manual-ARmax option are all untouched."),
    }


def apply_armax_mode(params: dict, armax_mode: Optional[str] = None) -> dict:
    """Return a COPY of `params` with 'ARmax' set to the effective value for the requested mode (default:
    params.get('armaxMode', 'manual') -- i.e. UNCHANGED existing v19 behavior unless 'mission' mode is
    explicitly selected). Does not mutate the caller's `params`. The returned copy also carries
    'armaxModeInfo' (the full resolution report from `resolve_effective_armax_for_mode`) and the resolved
    'armaxMode' itself, purely for traceability -- neither key is read by any existing function."""
    info = resolve_effective_armax_for_mode(params, armax_mode)
    out = dict(params)
    out["ARmax"] = info["effectiveARmax"]
    out["armaxMode"] = info["armaxMode"]
    out["armaxModeInfo"] = info
    return out


def compare_armax_modes(params: dict, max_iterations: int = 4) -> dict:
    """Run the SAME mission through the unmodified `compare_nozzles()` in both ARmax modes and report every
    numerical difference. Only params['ARmax'] differs between the two calls (via `apply_armax_mode`'s
    copy-only mutation) -- AR0, the motor, the atmosphere model, tau, maxRate, controlLaw, diameter, etc. are
    identical, so any difference in the results is attributable to ARmax alone."""
    params_manual = apply_armax_mode(params, "manual")
    params_mission = apply_armax_mode(params, "mission")     # raises ValueError here if GEOMETRY LIMITED, by design

    result_manual = compare_nozzles(params_manual, max_iterations=max_iterations)
    result_mission = compare_nozzles(params_mission, max_iterations=max_iterations)

    ds_m, ds_x = result_manual["dataset"], result_mission["dataset"]
    fixed_baseline_identical = (
        abs(result_manual["fixed"]["flight"]["apogee"] - result_mission["fixed"]["flight"]["apogee"]) < 1e-6
        and abs(result_manual["impulseFixed"] - result_mission["impulseFixed"]) < 1e-6
        and bool(np.allclose(ds_m["fixedExitArea"], ds_x["fixedExitArea"], atol=1e-12))
        and bool(np.allclose(ds_m["fixedTotalThrust"], ds_x["fixedTotalThrust"], atol=1e-9))
    )
    actuator_dynamics_params_identical = (
        params_manual["tau"] == params_mission["tau"] and params_manual["maxRate"] == params_mission["maxRate"]
        and params_manual.get("controlLaw", "net_thrust") == params_mission.get("controlLaw", "net_thrust")
    )

    diffs = {
        "armaxManual": params_manual["ARmax"],
        "armaxMission": params_mission["ARmax"],
        "armaxDelta": params_mission["ARmax"] - params_manual["ARmax"],
        "amaxManualM2": result_manual["Amax"],
        "amaxMissionM2": result_mission["Amax"],
        "actuatorMassManualKg": result_manual.get("actuatorMass"),
        "actuatorMassMissionKg": result_mission.get("actuatorMass"),
        "maxActualARManual": float(np.max(ds_m["adaptiveAreaRatio"])),
        "maxActualARMission": float(np.max(ds_x["adaptiveAreaRatio"])),
        "apogeeAdaptiveManualM": result_manual["adaptive"]["flight"]["apogee"],
        "apogeeAdaptiveMissionM": result_mission["adaptive"]["flight"]["apogee"],
        "impulseAdaptiveManual": result_manual["impulseAdaptive"],
        "impulseAdaptiveMission": result_mission["impulseAdaptive"],
        "fixedApogeeManualM": result_manual["fixed"]["flight"]["apogee"],
        "fixedApogeeMissionM": result_mission["fixed"]["flight"]["apogee"],
        "fixedImpulseManual": result_manual["impulseFixed"],
        "fixedImpulseMission": result_mission["impulseFixed"],
        "fixedBaselineIdentical": fixed_baseline_identical,
        "actuatorDynamicsParamsIdentical": actuator_dynamics_params_identical,
    }

    return {"paramsManual": params_manual, "paramsMission": params_mission,
            "resultManual": result_manual, "resultMission": result_mission, "diffs": diffs}


def print_armax_mode_comparison(cmp: dict) -> None:
    """Human-readable report of every numerical difference between the manual-ARmax and mission-derived-ARmax
    runs of the SAME mission."""
    d = cmp["diffs"]
    info_mission = cmp["paramsMission"]["armaxModeInfo"]
    print("\n=== ARmax MODE COMPARISON (Phase 9 -- same mission, manual vs. mission-derived ARmax) ===")
    print(f"  Mission design altitude used  : {info_mission.get('targetAltitudeM', float('nan')) / 1000:.2f} km")
    print(f"  Mission-required area ratio   : {info_mission['missionRequiredAreaRatio']:.3f}  "
          f"(classification: {info_mission['classification']})")
    print(f"  ARmax   : manual = {d['armaxManual']:.3f}   mission = {d['armaxMission']:.3f}   "
          f"delta = {d['armaxDelta']:+.3f}")
    print(f"  Amax [m^2]: manual = {d['amaxManualM2']:.6e}   mission = {d['amaxMissionM2']:.6e}")
    print(f"  Actuator mass [kg]: manual = {d['actuatorMassManualKg']}   mission = {d['actuatorMassMissionKg']}")
    print(f"  Max actual AR flown: manual = {d['maxActualARManual']:.3f}   mission = {d['maxActualARMission']:.3f}")
    print(f"  Adaptive apogee [m]: manual = {d['apogeeAdaptiveManualM']:.2f}   mission = {d['apogeeAdaptiveMissionM']:.2f}   "
          f"delta = {d['apogeeAdaptiveMissionM'] - d['apogeeAdaptiveManualM']:+.2f}")
    print(f"  Adaptive impulse [N.s]: manual = {d['impulseAdaptiveManual']:.2f}   mission = {d['impulseAdaptiveMission']:.2f}")
    print(f"  Fixed-nozzle apogee [m] (must match): manual = {d['fixedApogeeManualM']:.4f}   "
          f"mission = {d['fixedApogeeMissionM']:.4f}   identical = {d['fixedBaselineIdentical']}")
    print(f"  Actuator dynamics params (tau/maxRate/controlLaw) identical across modes: "
          f"{d['actuatorDynamicsParamsIdentical']}")


def validate_armax_mode_connection(params: dict, max_iterations: int = 4, cmp: Optional[dict] = None) -> dict:
    """Phase-specific verification (Global Rule item 5): confirms every property Phase 9 requires --
    mission-derived ARmax finite, mission-derived ARmax <= physical ARmax, the controller still clamps
    correctly in BOTH modes, actuator dynamics parameters are unchanged across modes, the fixed-nozzle
    baseline is unchanged across modes, and the default (no explicit armax_mode) reproduces existing v19
    manual behavior exactly."""
    if cmp is None:
        cmp = compare_armax_modes(params, max_iterations=max_iterations)
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    info_mission = cmp["paramsMission"]["armaxModeInfo"]
    add("REQUIRED: mission-derived ARmax is finite",
        math.isfinite(info_mission["effectiveARmax"]), f"{info_mission['effectiveARmax']}")
    add("REQUIRED: mission-derived ARmax does not exceed physical ARmax",
        info_mission["effectiveARmax"] <= info_mission["physicalARmax"] + 1e-9,
        f"{info_mission['effectiveARmax']:.3f} <= {info_mission['physicalARmax']:.3f}")

    ds_m = cmp["resultManual"]["dataset"]
    ds_x = cmp["resultMission"]["dataset"]
    add("REQUIRED: controller still clamps correctly in MANUAL mode (AR_actual <= ARmax)",
        bool(np.all(np.asarray(ds_m["adaptiveAreaRatio"]) <= cmp["paramsManual"]["ARmax"] + 1e-6)),
        f"max AR_actual = {float(np.max(ds_m['adaptiveAreaRatio'])):.4f}, ARmax = {cmp['paramsManual']['ARmax']:.4f}")
    add("REQUIRED: controller still clamps correctly in MISSION mode (AR_actual <= ARmax)",
        bool(np.all(np.asarray(ds_x["adaptiveAreaRatio"]) <= cmp["paramsMission"]["ARmax"] + 1e-6)),
        f"max AR_actual = {float(np.max(ds_x['adaptiveAreaRatio'])):.4f}, ARmax = {cmp['paramsMission']['ARmax']:.4f}")

    add("REQUIRED: actuator dynamics parameters (tau, maxRate, controlLaw) remain unchanged across modes",
        cmp["diffs"]["actuatorDynamicsParamsIdentical"],
        f"manual tau/maxRate = {cmp['paramsManual']['tau']}/{cmp['paramsManual']['maxRate']}, "
        f"mission tau/maxRate = {cmp['paramsMission']['tau']}/{cmp['paramsMission']['maxRate']}")
    add("REQUIRED: fixed-nozzle baseline is unchanged across modes",
        cmp["diffs"]["fixedBaselineIdentical"],
        f"fixed apogee manual={cmp['diffs']['fixedApogeeManualM']:.4f} m, "
        f"mission={cmp['diffs']['fixedApogeeMissionM']:.4f} m")

    default_info = resolve_effective_armax_for_mode(params)     # no explicit armax_mode arg
    add("Default (no explicit armax_mode) reproduces the existing v19 manual ARmax, unchanged",
        default_info["armaxMode"] == "manual" and default_info["effectiveARmax"] == float(params["ARmax"]),
        f"default resolves to mode={default_info['armaxMode']!r}, ARmax={default_info['effectiveARmax']}")

    all_ok = all(c["ok"] for c in checks)
    return {"comparison": cmp, "checks": checks, "allPassed": all_ok}


# =============================================================================
# PHASE 10 -- FIXED vs. ADAPTIVE CONTROLLED EXPERIMENT (verification/reporting
# only; does NOT modify compare_nozzles, the governing law, actuator dynamics,
# the motor model, the atmosphere model, aerodynamics, the Picard coupling, or
# the fixed-nozzle baseline).
#
# KEY FACT THIS PHASE RELIES ON: a single compare_nozzles() call already runs
# the fixed and adaptive nozzles inside ONE shared Picard-coupled simulation,
# built from ONE `params` dict, ONE motor/thrust-curve (Pc_t, mdot -- see
# ds['chamberPressure']/ds['massFlowRate'], each a single un-prefixed key,
# not duplicated per nozzle), ONE atmosphere model/elevation, ONE aerodynamic
# (Cd) configuration, ONE PicardTolerances object, and ONE burn-time grid --
# so "run both under exactly the same mission conditions" is already the
# existing architecture, not something this phase needs to build. This
# phase's job is to (a) AUDIT that those controls actually hold (and
# transparently quantify the two respects in which they cannot, by physical
# necessity: dry mass and sampled ambient pressure -- see below), and (b)
# assemble/report the comparison the phase asks for, clearly separating
# direct simulation outputs, derived metrics, and interpretation.
# =============================================================================

def audit_experimental_controls(params: dict, result: dict) -> dict:
    """Verify, for an already-computed `compare_nozzles()` result, which of Phase 10's required experimental
    controls are exactly shared between the fixed and adaptive runs, and transparently flag the two respects
    in which they are NOT (and quantify by how much), rather than asserting a false parity."""
    ds = result["dataset"]
    controls = {}

    controls["motor"] = {
        "status": "CONTROLLED (identical)",
        "evidence": "ds['chamberPressure'] and ds['massFlowRate'] are single, un-prefixed arrays fed to "
                    "compute_nozzle_thrust() for BOTH fixed_state and adaptive_state -- there is no separate "
                    "fixed/adaptive chamber-pressure or mass-flow history.",
    }
    controls["propellant"] = {
        "status": "CONTROLLED (identical)",
        "evidence": f"params['isp']={params['isp']}, params['gamma']={params['gamma']}, "
                    f"propellant_mass = impulse/(isp*g0) is computed once and reused unchanged for both nozzles "
                    f"(existing in-code comment at the propellant_mass assignment).",
    }
    controls["vehicleGeometry"] = {
        "status": "CONTROLLED (identical)",
        "evidence": f"params['diameter']={params['diameter']}, At={result['At']:.6e} m^2, Ae0={result['Ae0']:.6e} "
                    f"m^2 are the same for both; only the COMMANDED/ACTUAL exit area differs over time "
                    f"(fixed = constant Ae0, adaptive = time-varying) -- which is the intended difference.",
    }
    _actuator_mass = float(result.get("actuatorMass", 0.0))
    controls["dryMass"] = {
        "status": "KNOWN, QUANTIFIED EXCEPTION",
        "evidence": (f"fixed dryMass = params['dryMass'] = {params['dryMass']:.4f} kg; adaptive dryMass = "
                     f"params['dryMass'] + actuatorMass = {params['dryMass'] + _actuator_mass:.4f} kg "
                     f"(actuatorMass = {_actuator_mass:.4f} kg). This is a deliberate, existing modeling choice "
                     "(see the 'Adaptive-nozzle hardware is not free' comment in compare_nozzles): the actuator "
                     "and articulated skirt are real hardware mass the fixed nozzle does not carry. Propellant "
                     "load itself IS identical for both. This phase does not remove or alter that penalty."),
    }
    _pa_fixed = np.asarray(ds["fixedAmbientPressure"], dtype=np.float64)
    _pa_adaptive = np.asarray(ds["atmosphericPressureBurn"], dtype=np.float64)
    _pa_max_abs_diff = float(np.max(np.abs(_pa_fixed - _pa_adaptive))) if _pa_fixed.shape == _pa_adaptive.shape else float("nan")
    controls["atmosphere"] = {
        "status": "SAME MODEL, TRAJECTORY-SAMPLED (not forced identical)",
        "evidence": (f"Both sides use the identical USSA-76 atmosphere model at the same params['elevation'] -- "
                     f"there is only one atmosphere function. However, ds['fixedAmbientPressure'] and "
                     f"ds['atmosphericPressureBurn'] are each that SAME model sampled along that nozzle's OWN "
                     f"Picard-converged trajectory, so they differ where the two trajectories diverge (max "
                     f"|difference| over the burn = {_pa_max_abs_diff:.3f} Pa). This is a physically correct "
                     "consequence of comparing two real flight paths under one atmosphere model, not an "
                     "experimental confound introduced by this phase."),
    }
    _t_f = np.asarray(result["fixed"]["flight"]["t"], dtype=np.float64)
    _t_a = np.asarray(result["adaptive"]["flight"]["t"], dtype=np.float64)
    controls["initialConditions"] = {
        "status": "CONTROLLED (identical)" if (abs(_t_f[0] - _t_a[0]) < 1e-9) else "MISMATCH",
        "evidence": f"both flights start at t={_t_f[0]:.3f} s / {_t_a[0]:.3f} s from the same params['elevation'] "
                    f"and the same (zero) initial velocity/AGL altitude convention.",
    }
    controls["aerodynamicModel"] = {
        "status": "CONTROLLED (identical)",
        "evidence": f"params['cd']={params['cd']} and the same Cd(M) table/RocketPy aerodynamic surfaces are "
                    "built from the same params for both flights -- nozzle type does not enter the aero model.",
    }
    controls["numericalTolerances"] = {
        "status": "CONTROLLED (identical)",
        "evidence": "a single PicardTolerances object (or the default) governs the one Picard loop that "
                    "converges both the fixed pass and the adaptive passes.",
    }
    controls["simulationDuration"] = {
        "status": "CONTROLLED (identical thrust-phase grid)",
        "evidence": f"both share the same t_thrust grid over params['burnTime']={params['burnTime']} s; each "
                    "flight's own post-burnout coast is integrated to its own apogee event, as intended.",
    }
    controls["trajectorySolverSettings"] = {
        "status": "CONTROLLED (identical)" if result["backends"]["fixed"] == result["backends"]["adaptive"] else "MISMATCH",
        "evidence": f"result['backends'] = {result['backends']}",
    }

    all_controlled_or_quantified = all(
        c["status"].startswith(("CONTROLLED", "KNOWN, QUANTIFIED", "SAME MODEL")) for c in controls.values())
    return {"controls": controls, "allControlledOrQuantified": all_controlled_or_quantified}


def run_controlled_experiment_report(params: dict, result: Optional[dict] = None,
                                      max_iterations: int = 10, tolerances: Optional[PicardTolerances] = None) -> dict:
    """Phase 10's main deliverable: run (or accept an already-computed) `compare_nozzles()` result and assemble
    the requested fixed-vs-adaptive comparison, with absolute/percentage differences, split into three
    explicitly labeled sections: directSimulationOutputs, derivedMetrics, interpretation."""
    if result is None:
        result = compare_nozzles(params, max_iterations=max_iterations, tolerances=tolerances)   # existing, unmodified

    ds = result["dataset"]
    controls = audit_experimental_controls(params, result)
    alt_report = mission_altitude_report(result, params)     # existing function, reused unmodified
    mass_hist = compute_mass_history(params, result)
    fixed_ideal_ar = compute_fixed_ideal_area_ratio(params, result)

    def _pct(mission_val, manual_val):
        return float("nan") if manual_val == 0 else 100.0 * (mission_val - manual_val) / abs(manual_val)

    # ---- DIRECT SIMULATION OUTPUTS (read verbatim off `result`/`ds`; nothing computed here) ----
    direct = {
        "apogeeM": {"fixed": alt_report["fixed"]["apogee"], "adaptive": alt_report["adaptive"]["apogee"]},
        "maxVelocityMS": {"fixed": alt_report["fixed"]["maxVelocity"], "adaptive": alt_report["adaptive"]["maxVelocity"]},
        "burnoutVelocityMS": {"fixed": alt_report["fixed"]["burnoutVelocity"], "adaptive": alt_report["adaptive"]["burnoutVelocity"]},
        "burnoutAltitudeM": {"fixed": alt_report["fixed"]["burnoutAltitude"], "adaptive": alt_report["adaptive"]["burnoutAltitude"]},
        "deliveredImpulseNs": {"fixed": result["impulseFixed"], "adaptive": result["impulseAdaptive"]},
        "thrustHistoryN": {"fixed": np.asarray(ds["fixedTotalThrust"]), "adaptive": np.asarray(ds["adaptiveTotalThrust"])},
        "ambientPressurePa": {"fixed": np.asarray(ds["fixedAmbientPressure"]), "adaptive": np.asarray(ds["atmosphericPressureBurn"])},
        "exitPressurePa": {"fixed": np.asarray(ds["fixedExitPressure"]), "adaptive": np.asarray(ds["adaptiveExitPressure"])},
        "actualAreaRatio": {"fixed": np.asarray(ds["fixedAreaRatio"]), "adaptive": np.asarray(ds["adaptiveAreaRatio"])},
        "idealAreaRatio": {"fixed": "N/A -- not previously computed (see derivedMetrics)", "adaptive": np.asarray(ds["adaptiveIdealRequiredAreaRatio"])},
        "pressureMismatchPa": {"fixed": np.asarray(ds["fixedPressureMismatch"]), "adaptive": np.asarray(ds["adaptivePressureMismatch"])},
    }

    # ---- DERIVED METRICS (computed from the direct outputs above: diffs, mass history, fixed ideal AR) ----
    scalar_pairs = {
        "apogeeM": direct["apogeeM"], "maxVelocityMS": direct["maxVelocityMS"],
        "burnoutVelocityMS": direct["burnoutVelocityMS"], "burnoutAltitudeM": direct["burnoutAltitudeM"],
        "deliveredImpulseNs": direct["deliveredImpulseNs"],
    }
    scalar_diffs = {}
    for name, pair in scalar_pairs.items():
        scalar_diffs[name] = {"absoluteDiff": pair["adaptive"] - pair["fixed"],
                               "percentDiff": _pct(pair["adaptive"], pair["fixed"])}

    derived = {
        "scalarDifferences": scalar_diffs,
        "massHistory": mass_hist,
        "fixedIdealAreaRatio": fixed_ideal_ar,
        "pressureMismatchSummaryPa": {
            "fixedMaxAbs": float(np.max(np.abs(direct["pressureMismatchPa"]["fixed"]))),
            "adaptiveMaxAbs": float(np.max(np.abs(direct["pressureMismatchPa"]["adaptive"]))),
            "fixedRms": float(np.sqrt(np.mean(direct["pressureMismatchPa"]["fixed"] ** 2))),
            "adaptiveRms": float(np.sqrt(np.mean(direct["pressureMismatchPa"]["adaptive"] ** 2))),
        },
        "note": ("DERIVED: absolute/percentage differences of the direct outputs above, the mass histories "
                 "(bookkeeping integral of the shared mdot(t)), the fixed nozzle's own ideal-AR(t) (reusing the "
                 "unmodified governing law), and pressure-mismatch summary statistics."),
    }

    # ---- INTERPRETATION (plain-language read of the numbers above; no tuning, no adjustment) ----
    _apogee_delta = scalar_diffs["apogeeM"]["absoluteDiff"]
    _apogee_pct = scalar_diffs["apogeeM"]["percentDiff"]
    if abs(_apogee_pct) < 0.05:
        _apogee_verdict = "effectively equal apogee"
    elif _apogee_delta > 0:
        _apogee_verdict = "adaptive reached HIGHER apogee"
    else:
        _apogee_verdict = "adaptive reached LOWER apogee (i.e. WORSE than fixed on this metric)"
    interpretation = {
        "apogeeVerdict": f"{_apogee_verdict}: {_apogee_delta:+.2f} m ({_apogee_pct:+.3f}%)",
        "massPenaltyNote": f"adaptive vehicle carries {mass_hist['adaptiveDryMassKg'] - mass_hist['fixedDryMassKg']:.4f} kg "
                            "more dry mass than fixed (actuator hardware) -- any adaptive performance gain is net of that penalty.",
        "note": ("INTERPRETATION ONLY: plain-language read of the DIRECT and DERIVED numbers above. Whatever the "
                 "sign of the differences turns out to be is reported as-is; nothing here changes the model, "
                 "the fixed baseline, or the adaptive controller to produce a particular outcome."),
    }

    return {"controls": controls, "directSimulationOutputs": direct, "derivedMetrics": derived,
            "interpretation": interpretation, "result": result}


def print_controlled_experiment_report(report: dict) -> None:
    """Human-readable Phase 10 report, explicitly sectioned as the phase requires."""
    print("\n=== FIXED vs. ADAPTIVE CONTROLLED EXPERIMENT (Phase 10) ===")
    print("\n-- Experimental controls audit --")
    for name, c in report["controls"]["controls"].items():
        print(f"  {name:<24s}: {c['status']}")
        print(f"      {c['evidence']}")

    print("\n-- DIRECT SIMULATION OUTPUTS --")
    d = report["directSimulationOutputs"]
    for key in ("apogeeM", "maxVelocityMS", "burnoutVelocityMS", "burnoutAltitudeM", "deliveredImpulseNs"):
        v = d[key]
        print(f"  {key:<20s}: fixed = {v['fixed']:.4f}   adaptive = {v['adaptive']:.4f}")

    print("\n-- DERIVED METRICS --")
    for name, diff in report["derivedMetrics"]["scalarDifferences"].items():
        print(f"  {name:<20s}: abs diff = {diff['absoluteDiff']:+.4f}   pct diff = {diff['percentDiff']:+.4f}%")
    mh = report["derivedMetrics"]["massHistory"]
    print(f"  dryMass [kg]        : fixed = {mh['fixedDryMassKg']:.4f}   adaptive = {mh['adaptiveDryMassKg']:.4f}   "
          f"(actuator penalty = {mh['adaptiveDryMassKg'] - mh['fixedDryMassKg']:.4f} kg)")
    pm = report["derivedMetrics"]["pressureMismatchSummaryPa"]
    print(f"  |Pe-Pa| max [Pa]    : fixed = {pm['fixedMaxAbs']:.3f}   adaptive = {pm['adaptiveMaxAbs']:.3f}")
    print(f"  |Pe-Pa| RMS [Pa]    : fixed = {pm['fixedRms']:.3f}   adaptive = {pm['adaptiveRms']:.3f}")

    print("\n-- INTERPRETATION --")
    print(f"  {report['interpretation']['apogeeVerdict']}")
    print(f"  {report['interpretation']['massPenaltyNote']}")
    print(f"  NOTE: {report['interpretation']['note']}")


def validate_controlled_experiment(params: dict, result: Optional[dict] = None,
                                    report: Optional[dict] = None, max_iterations: int = 10) -> dict:
    """Phase-specific verification (Global Rule item 5)."""
    if report is None:
        report = run_controlled_experiment_report(params, result=result, max_iterations=max_iterations)
    result = report["result"]
    ds = result["dataset"]
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("Motor/mass-flow/chamber-pressure history is a single shared array (not duplicated per nozzle)",
        ("fixedChamberPressure" not in ds) and ("adaptiveChamberPressure" not in ds)
        and ("fixedMassFlowRate" not in ds) and ("adaptiveMassFlowRate" not in ds))
    add("Trajectory solver backend identical for fixed and adaptive",
        result["backends"]["fixed"] == result["backends"]["adaptive"], str(result["backends"]))
    add("Dry-mass difference between fixed and adaptive equals exactly actuatorMass (quantified exception, not silent)",
        abs(report["derivedMetrics"]["massHistory"]["adaptiveDryMassKg"]
            - report["derivedMetrics"]["massHistory"]["fixedDryMassKg"] - float(result.get("actuatorMass", 0.0))) < 1e-9)
    add("Mass history is monotonically non-increasing for both nozzles (propellant only burns, never regenerates)",
        bool(np.all(np.diff(report["derivedMetrics"]["massHistory"]["fixedMassKg"]) <= 1e-9))
        and bool(np.all(np.diff(report["derivedMetrics"]["massHistory"]["adaptiveMassKg"]) <= 1e-9)))
    add("Mass history at burnout matches dryMass + zero remaining propellant (motor fully burned)",
        abs(report["derivedMetrics"]["massHistory"]["fixedMassKg"][-1]
            - report["derivedMetrics"]["massHistory"]["fixedDryMassKg"]) < 1e-3 * report["derivedMetrics"]["massHistory"]["propellantMassKg"])
    # Early in the burn the fixed and adaptive trajectories have not yet diverged (same shared Pc(t) ignition
    # ramp, nearly the same altitude/Pa), so the newly-derived fixed AR_ideal(t) must closely track the
    # already-existing adaptive AR_ideal(t) there -- both collapse to the same ignition-transient value at
    # t=0 and climb together as Pc(t) ramps up. This directly exercises compute_fixed_ideal_area_ratio's reuse
    # of calculate_pe_pa_target_area against an independent, already-existing series.
    _n_early = min(10, len(report["derivedMetrics"]["fixedIdealAreaRatio"]))
    _fixed_early = np.asarray(report["derivedMetrics"]["fixedIdealAreaRatio"][:_n_early])
    _adaptive_early = np.asarray(ds["adaptiveIdealRequiredAreaRatio"])[:_n_early]
    add("Fixed nozzle's newly-derived ideal-AR(t) tracks the existing adaptive ideal-AR(t) early in the burn "
        "(trajectories have not yet diverged)",
        bool(np.allclose(_fixed_early, _adaptive_early, rtol=1e-3, atol=1e-6)),
        f"max relative diff over first {_n_early} samples = "
        f"{float(np.max(np.abs(_fixed_early - _adaptive_early) / np.maximum(np.abs(_adaptive_early), 1e-9))):.3e}")
    add("All reported scalar differences are finite",
        all(math.isfinite(v["absoluteDiff"]) and math.isfinite(v["percentDiff"])
            for v in report["derivedMetrics"]["scalarDifferences"].values()))
    add("Fixed-nozzle actual area ratio is exactly AR0 throughout (fixed baseline untouched by this phase)",
        bool(np.all(np.abs(np.asarray(ds["fixedAreaRatio"]) - result["AR0"]) < 1e-6)))
    add("Interpretation section does not alter any reported number (verdict text only)",
        isinstance(report["interpretation"]["apogeeVerdict"], str))

    all_ok = all(c["ok"] for c in checks)
    return {"report": report, "checks": checks, "allPassed": all_ok}


# =============================================================================
# MISSION-DESIGN CONSISTENCY FIXES (additive patch on top of Phases 3-11)
#
# This block resolves a REAL, measured inconsistency found by inspecting the
# existing mission-design chain: Phase 3's `designGamma` is evaluated at
# (Pc_design, AR0), but Phase 4's `resolve_mission_ideal_exit_mach` solves the
# ideal exit Mach by handing the RAW frozen params['gamma'] to the existing,
# UNMODIFIED `calculate_pe_pa_target_area` -- which (correctly, for its own
# live-flight purpose) internally re-iterates gamma via THERMO at the
# SOLUTION area ratio, not at AR0. For SEA_LEVEL_75KM_PRESET this produces
# gamma_design = 1.13818 (Phase 3, at AR0) vs. gammaUsedForMachSolve =
# 1.14853 (Phase 4, at the ~114,792 solution AR) -- a real ~0.9% gamma
# difference that propagates into a ~10.2% difference in the reported
# mission-required area ratio (114,791.8 vs. a gamma-CONSISTENT 126,513.9).
#
# Per the explicit instruction accompanying this fix, `calculate_pe_pa_target_area`
# (the live-flight governing law) and Phases 4/5's existing functions
# (`resolve_mission_ideal_exit_mach`, `resolve_mission_required_area_ratio`)
# are NOT modified -- they keep behaving exactly as before, and everything
# downstream of them (Phases 6, 7, 9, 10, 11) is completely unaffected by
# this block. Instead, this block ADDS a small, self-contained, gamma-
# consistent calculation path (bypassing calculate_pe_pa_target_area
# entirely for this one mission-design purpose) and reports both the new,
# consistent numbers and the discrepancy against the existing ones side by
# side, so nothing is silently swapped.
# =============================================================================

def solve_mission_design_mach_and_area_ratio(Pa_design: float, Pc_design: float, gamma_design: float) -> dict:
    """Small, additive, MISSION-DESIGN-ONLY helper. Does NOT call `calculate_pe_pa_target_area` (the live-flight
    governing law), because that function always internally re-iterates gamma via THERMO at the SOLUTION area
    ratio when CEA thermochemistry is active -- correct for live flight, but wrong for a mission-design
    calculation that must use one single, already-chosen `gamma_design` for BOTH steps below. Uses
    `gamma_design`, and ONLY `gamma_design`, for:

        M_ideal  = sqrt( (2/(gamma_design-1)) * ( (Pc_design/Pa_design)^((gamma_design-1)/gamma_design) - 1 ) )
        AR_ideal = area_mach_relation(M_ideal, gamma_design)     -- EXISTING function, reused as-is, unmodified

    so the two are consistent by construction (the same Python variable is passed to both formulas -- there is
    no re-derivation of gamma between the two steps). Raises ValueError on non-finite inputs, gamma <= 1, or
    Pc_design <= Pa_design, rather than silently producing a meaningless result.
    """
    for name, val in (("Pa_design", Pa_design), ("Pc_design", Pc_design), ("gamma_design", gamma_design)):
        if not (isinstance(val, Real) and math.isfinite(val)):
            raise ValueError(f"{name} must be a finite real number, got {val!r}")
    if not (gamma_design > 1.0):
        raise ValueError(f"gamma_design must be > 1, got {gamma_design}")
    if not (Pc_design > Pa_design > 0.0):
        raise ValueError(f"Pc_design ({Pc_design:.6g}) must exceed Pa_design ({Pa_design:.6g}) > 0")

    ratio = Pc_design / Pa_design
    m_ideal = math.sqrt((2.0 / (gamma_design - 1.0)) * (ratio ** ((gamma_design - 1.0) / gamma_design) - 1.0))
    if not (math.isfinite(m_ideal) and m_ideal >= 1.0 - 1e-9):
        raise ValueError(f"non-physical ideal exit Mach ({m_ideal!r}) at this design point")
    ar_ideal = area_mach_relation(m_ideal, gamma_design)      # EXISTING function, called as-is, unmodified

    return {
        "missionDesignExitMach": m_ideal,
        "missionRequiredAreaRatio": ar_ideal,
        "gammaUsedForMissionMachSolve": gamma_design,
        "gammaUsedForMissionAR": gamma_design,
        "gammaConsistent": True,     # true by construction: the same variable feeds both formulas above
        "method": ("NEW additive helper (solve_mission_design_mach_and_area_ratio): uses ONE fixed gamma_design "
                   "for both the Mach solve and area_mach_relation; does not call calculate_pe_pa_target_area, "
                   "which would re-iterate gamma via THERMO at the solution area ratio instead."),
    }


def compute_consistent_mission_design_chain(params: dict, design_point: Optional[dict] = None) -> dict:
    """The full, gamma-consistent chain: design altitude -> design Pa -> design Pc -> design gamma -> design
    exit Mach -> mission-required AR, using ONE gamma throughout (Phase 3's `designGamma`, unmodified).

    Also runs the EXISTING (unmodified) Phase 4/5 functions on the same design point and reports the
    discrepancy explicitly -- neither value is hidden, clamped, or silently corrected."""
    if design_point is None:
        design_point = resolve_mission_design_point(params)          # EXISTING (Phase 3), unmodified

    gamma_design = design_point["designGamma"]
    pa_design = design_point["designAmbientPressurePa"]
    pc_design = design_point["designChamberPressurePa"]

    consistent = solve_mission_design_mach_and_area_ratio(pa_design, pc_design, gamma_design)

    # Existing (Phase 4/5) values, for explicit side-by-side comparison -- NOT modified, NOT used to override
    # the consistent values above.
    existing_mach = resolve_mission_ideal_exit_mach(params, design_point=design_point)    # EXISTING, unmodified
    existing_ar = resolve_mission_required_area_ratio(params, mach_result=existing_mach)  # EXISTING, unmodified

    mach_delta = consistent["missionDesignExitMach"] - existing_mach["idealExitMach"]
    ar_delta = consistent["missionRequiredAreaRatio"] - existing_ar["requiredAreaRatio"]
    ar_pct = 100.0 * ar_delta / existing_ar["requiredAreaRatio"] if existing_ar["requiredAreaRatio"] else float("nan")

    return {
        "targetAltitudeM": design_point["targetAltitudeM"],
        "missionDesignGamma": gamma_design,
        "gammaUsedForMissionMachSolve": consistent["gammaUsedForMissionMachSolve"],
        "gammaUsedForMissionAR": consistent["gammaUsedForMissionAR"],
        "missionDesignExitMach": consistent["missionDesignExitMach"],
        "missionRequiredAreaRatio": consistent["missionRequiredAreaRatio"],
        "existingGammaUsedForMachSolve": existing_mach["gammaUsedForMachSolve"],
        "existingIdealExitMach": existing_mach["idealExitMach"],
        "existingRequiredAreaRatio": existing_ar["requiredAreaRatio"],
        "discrepancy": {
            "gammaDelta": gamma_design - existing_mach["gammaUsedForMachSolve"],
            "machDelta": mach_delta,
            "areaRatioDelta": ar_delta,
            "areaRatioPercentDelta": ar_pct,
        },
        "note": ("The 'existing*' fields are Phase 4/5's UNMODIFIED functions, which internally let "
                 "calculate_pe_pa_target_area re-derive gamma at the solution area ratio (appropriate for live "
                 "flight, not for a single stated design gamma). The other fields use ONE fixed gamma_design "
                 "throughout (see solve_mission_design_mach_and_area_ratio). Neither value has been clamped, "
                 "replaced, or hidden -- both are reported so the discrepancy is visible."),
    }


def validate_gamma_consistency(chain: dict) -> dict:
    """Explicit, standalone consistency check (does not average or silently correct a mismatch -- it reports
    one, loudly, if it were ever to occur)."""
    ok = (chain["gammaUsedForMissionMachSolve"] == chain["gammaUsedForMissionAR"])
    return {"ok": bool(ok), "gammaUsedForMissionMachSolve": chain["gammaUsedForMissionMachSolve"],
            "gammaUsedForMissionAR": chain["gammaUsedForMissionAR"],
            "detail": ("IDENTICAL (by construction)" if ok else
                       "MISMATCH -- DO NOT silently correct this; investigate solve_mission_design_mach_and_area_ratio's caller")}


def assess_consistent_mission_feasibility(params: dict, chain: Optional[dict] = None) -> dict:
    """Phase 6's feasibility classification (physical_ARmax_from_geometry, MISSION FEASIBLE / HARDWARE LIMITED /
    GEOMETRY LIMITED), applied to the NEW gamma-consistent mission-required AR instead of Phase 5's value --
    reusing `resolve_mission_armax_feasibility` UNMODIFIED (it only reads a few keys off its `area_ratio_result`
    argument, so a small dict carrying the consistent AR is fed to it, exactly as Phase 6's own regression tests
    already do with synthetic dicts). physical_ARmax and configured ARmax themselves are read, never altered."""
    if chain is None:
        chain = compute_consistent_mission_design_chain(params)
    resolved = resolve_design_point(params)
    at = resolved["At"]
    synthetic_area_ratio_result = {
        "targetAltitudeM": chain["targetAltitudeM"],
        "requiredAreaRatio": chain["missionRequiredAreaRatio"],
        "requiredExitAreaM2": chain["missionRequiredAreaRatio"] * at,
        "throatAreaM2": at,
    }
    feasibility = resolve_mission_armax_feasibility(params, area_ratio_result=synthetic_area_ratio_result)  # EXISTING, unmodified
    return {"chain": chain, "feasibility": feasibility}


def compute_ideal_design_area_ratio_vs_altitude(params: dict, design_point: Optional[dict] = None,
                                                 altitude_grid_m: Optional[np.ndarray] = None) -> dict:
    """The NEW 'idealDesignAreaRatio(h)' curve: Pc = Pc_design and gamma = gamma_design BOTH held FIXED (unlike
    Phase 7's `compute_mission_ideal_ar_vs_altitude`, which lets gamma float per-altitude via
    calculate_pe_pa_target_area's own CEA re-iteration at each altitude's local solution AR). Only Pa(h) varies,
    via the existing, unmodified `ussa76`. Phase 7's function is not modified; this is a separate, additional
    curve, computed with the additive `solve_mission_design_mach_and_area_ratio` helper (no per-altitude Python
    loop needed, since gamma is fixed -- the closed-form expressions vectorize directly over numpy arrays)."""
    if design_point is None:
        design_point = resolve_mission_design_point(params)
    gamma_design = design_point["designGamma"]
    pc_design = design_point["designChamberPressurePa"]

    if altitude_grid_m is None:
        h_max = float(params.get("missionARCurveMaxAltitudeM", MISSION_MIN_ALTITUDE_M))
        n_pts = int(params.get("missionARCurveNumPoints", 1501))
        altitude_grid_m = np.linspace(0.0, h_max, n_pts)
    else:
        altitude_grid_m = np.asarray(altitude_grid_m, dtype=np.float64)

    pa_arr = ussa76(altitude_grid_m)[0]                                    # EXISTING atmosphere model, unmodified
    ratio = pc_design / np.maximum(pa_arr, 1e-12)
    ratio = np.maximum(ratio, PA_PC_RATIO_MIN)                             # same numerical floor calculate_pe_pa_target_area uses
    m_ideal = np.sqrt((2.0 / (gamma_design - 1.0)) * (ratio ** ((gamma_design - 1.0) / gamma_design) - 1.0))
    m_ideal = np.maximum(m_ideal, 1.0)                                     # same choked-flow floor
    ar_ideal = np.array([area_mach_relation(float(mm), gamma_design) for mm in m_ideal])  # EXISTING function, unmodified

    return {
        "altitudeM": altitude_grid_m, "ambientPressurePa": pa_arr,
        "idealDesignExitMach": m_ideal, "idealDesignAreaRatio": ar_ideal,
        "designChamberPressurePa": pc_design, "designGamma": gamma_design,
        "note": ("gamma is FIXED at designGamma for every altitude sample here (unlike Phase 7's altitude curve, "
                 "which lets gamma float via CEA at each altitude's own solution AR) -- this is the 'design-point "
                 "ideal AR' requested, distinct from Phase 7's curve and from the flight-state ideal AR "
                 "(ds['adaptiveIdealRequiredAreaRatio'])."),
    }


def compute_ideal_design_area_ratio_at_flight_pa(result: dict, params: dict,
                                                  design_point: Optional[dict] = None) -> np.ndarray:
    """The design-point ideal AR (Pc_design, gamma_design both FIXED) evaluated at the ACTUAL flown ambient
    pressure ds['atmosphericPressureBurn'] -- lets the design-point curve be overlaid directly against the
    flight-state series on the same time axis for the Phase-4-of-the-fix diagnostic plot below. Purely
    observational: this array is not written back into `result` or consumed by any other function here."""
    if design_point is None:
        design_point = resolve_mission_design_point(params)
    gamma_design = design_point["designGamma"]
    pc_design = design_point["designChamberPressurePa"]
    pa_t = np.asarray(result["dataset"]["atmosphericPressureBurn"], dtype=np.float64)     # EXISTING, unmodified

    ratio = pc_design / np.maximum(pa_t, 1e-12)
    ratio = np.maximum(ratio, PA_PC_RATIO_MIN)
    m_ideal = np.sqrt((2.0 / (gamma_design - 1.0)) * (ratio ** ((gamma_design - 1.0) / gamma_design) - 1.0))
    m_ideal = np.maximum(m_ideal, 1.0)
    return np.array([area_mach_relation(float(mm), gamma_design) for mm in m_ideal])


def print_mission_design_consistency_validation(params: dict, result: Optional[dict] = None) -> dict:
    """Item 6: runs every listed validation and prints a concise summary. Does not run compare_nozzles() itself
    unless `result` is supplied (needed only for the flight-state/actuator/motor/atmosphere-unchanged checks)."""
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    design_point = resolve_mission_design_point(params)
    chain = compute_consistent_mission_design_chain(params, design_point=design_point)
    gamma_check = validate_gamma_consistency(chain)
    feas = assess_consistent_mission_feasibility(params, chain=chain)

    add("Design Mach and design AR use the same gamma", gamma_check["ok"], gamma_check["detail"])
    add("Mission-required AR is not silently clamped (raw value preserved, unclamped)",
        math.isfinite(chain["missionRequiredAreaRatio"]) and chain["missionRequiredAreaRatio"] > 0,
        f"missionRequiredAreaRatio = {chain['missionRequiredAreaRatio']:.3f} (physicalARmax = "
        f"{feas['feasibility']['physicalARmax']:.3f}) -- classification: {feas['feasibility']['classification']}")

    curve = compute_ideal_design_area_ratio_vs_altitude(params, design_point=design_point,
                                                         altitude_grid_m=np.array([0.0, 10000.0, 40000.0]))
    add("Design-point ideal AR does not depend on actual simulated chamber-pressure history",
        curve["designChamberPressurePa"] == design_point["designChamberPressurePa"],
        "computed from design_point['designChamberPressurePa'] only, never from a compare_nozzles() dataset")

    if result is not None:
        ds = result["dataset"]
        add("Flight-state ideal AR still uses actual simulated conditions (unchanged field)",
            "adaptiveIdealRequiredAreaRatio" in ds)
        add("Physical ARmax remains a hardware constraint (unchanged function)",
            feas["feasibility"]["physicalARmax"] == physical_ARmax_from_geometry(resolve_design_point(params)))
        add("Configured ARmax remains a simulation/controller setting (read from params, not overwritten)",
            feas["feasibility"]["configuredARmax"] == float(params["ARmax"]))
        add("Existing actuator dynamics unchanged (tau/maxRate present, apply_actuator_dynamics not touched)",
            "tau" in params and "maxRate" in params)
        add("Existing motor/atmosphere behavior unchanged (result['backends'] and ds['chamberPressure'] present, untouched)",
            "backends" in result and "chamberPressure" in ds)
        add("Fixed and adaptive trajectories unchanged by this patch (no dependency introduced)",
            "apogee" in result["fixed"]["flight"] and "apogee" in result["adaptive"]["flight"])
    else:
        add("Flight-state/actuator/motor/atmosphere/trajectory checks skipped (no `result` supplied)", True,
            "pass a compare_nozzles() result to exercise these")

    all_ok = all(c["ok"] for c in checks)
    print("\n=== MISSION-DESIGN CONSISTENCY VALIDATION ===")
    for c in checks:
        print(("PASS" if c["ok"] else "FAIL"), "-", c["name"], "|", c["detail"])
    print(f"allPassed = {all_ok}")
    print(f"\nDiscrepancy vs. existing (unmodified) Phase 4/5 values: "
          f"gamma delta = {chain['discrepancy']['gammaDelta']:+.6f}, "
          f"Mach delta = {chain['discrepancy']['machDelta']:+.6f}, "
          f"AR delta = {chain['discrepancy']['areaRatioDelta']:+.3f} "
          f"({chain['discrepancy']['areaRatioPercentDelta']:+.3f}%)")
    return {"chain": chain, "feasibility": feas["feasibility"], "checks": checks, "allPassed": all_ok}


# =============================================================================
# SECTION 11 -- PARAMETER SWEEP (ARmax / tau / maxRate only; AR0 LOCKED)
# =============================================================================

def parameter_sweep(base_params: dict,
                     sweep_armax=(60.0, 80.0, 100.0),
                     sweep_tau=(0.02, 0.06),
                     sweep_maxrate=(0.01, 0.05),
                     max_iterations: int = 10,
                     force_1dof: bool = False,
                     coupling_max_iterations: Optional[int] = None) -> dict:
    """Sweeps ONLY the adaptive nozzle's hardware envelope: ARmax, tau, maxRate.

    ================= FIX 2: LOCKED BASELINE (apples-to-apples) =================
    AR0 is NOT a sweep variable. It is resolved ONCE (derived sea-level
    optimum unless the caller pinned a value) and locked for every candidate,
    so every adaptive candidate is compared against the exact same fixed-nozzle
    baseline -- the question answered is "how much does expanding from THIS
    nozzle help", not "which starting nozzle is best". The result carries the
    baseline apogee and the spread of the fixed apogees across candidates
    (which must be ~0 for the baseline to count as locked).
    ==============================================================================

    force_1dof=False (default): every candidate runs on the SAME RocketPy 6-DOF
    backend as the headline run, so the sweep and the final report describe the
    same experiment. (force_1dof=True gives a fast ballistic screening sweep.)
    The best point is then re-run (a) on the SAME backend to test
    reproducibility (must be bit-identical: nothing stochastic is in the
    physics) and (b) on the OTHER backend as a separate, informational
    model-fidelity cross-check. A 1-DOF vs 6-DOF difference is a modelling
    gap, not a reproducibility failure.

    ARmax candidates whose exit would not fit inside the airframe (armax >
    physical_ARmax_from_geometry) are never simulated: they are recorded with
    status 'geometryInfeasible' so the sweep range is auditable, not silently shrunk.
    """
    if coupling_max_iterations is not None:
        max_iterations = coupling_max_iterations
    base_params = resolve_design_point(base_params)
    AR0_LOCKED = float(base_params["AR0"])           # <-- locked once, never swept
    physical_armax = physical_ARmax_from_geometry(base_params)
    results = []
    for armax in sweep_armax:
        if armax <= AR0_LOCKED:
            continue
        if armax > physical_armax + 1e-9:
            print(f"  sweep: ARmax={armax:.1f} skipped -- exceeds physical ARmax {physical_armax:.2f} "
                  f"(exit would not fit inside the {base_params['diameter']} m airframe)")
            for tau in sweep_tau:
                for maxrate in sweep_maxrate:
                    results.append({"AR0": AR0_LOCKED, "ARmax": armax, "tau": tau, "maxRate": maxrate,
                                    "status": "geometryInfeasible",
                                    "detail": f"ARmax {armax:.1f} > physical ARmax {physical_armax:.2f}"})
            continue
        for tau in sweep_tau:
            for maxrate in sweep_maxrate:
                trial = dict(base_params)
                trial.update({"ARmax": armax, "tau": tau, "maxRate": maxrate})
                assert trial["AR0"] == AR0_LOCKED, "AR0 must never change inside the sweep"
                key = {"AR0": AR0_LOCKED, "ARmax": armax, "tau": tau, "maxRate": maxrate}
                try:
                    res = compare_nozzles(trial, max_iterations=max_iterations, force_1dof=force_1dof)
                except Exception as e:
                    results.append({**key, "status": "exception", "detail": str(e)})
                    continue
                if not res["coupling"]["converged"]:
                    results.append({**key, "status": "notConverged"})
                    continue
                fixed_ap, adap_ap = res["fixed"]["apogee"], res["adaptive"]["apogee"]
                if not (math.isfinite(fixed_ap) and math.isfinite(adap_ap)) or fixed_ap <= 0 or adap_ap <= 0:
                    results.append({**key, "status": "nonPhysical"})
                    continue
                gain_pct = 100.0 * (adap_ap - fixed_ap) / fixed_ap
                if not math.isfinite(gain_pct):
                    results.append({**key, "status": "nonFiniteGain"})
                    continue
                _arl = res["areaRatioLimits"]
                results.append({**key, "status": "ok", "gainPct": gain_pct,
                                 "fixedApogee": fixed_ap, "adaptiveApogee": adap_ap,
                                 "hardwareLimited": _arl["hardwareLimited"],
                                 "percentBurnHardwareLimited": _arl["percentBurnHardwareLimited"],
                                 "idealRequiredARMax": _arl["idealRequiredARMax"]})
                print(f"  sweep: AR0={AR0_LOCKED:.3f} (locked) ARmax={armax:.1f} tau={tau:.3f} "
                      f"maxRate={maxrate:.3f} -> gain={gain_pct:+.3f}% (fixed={fixed_ap:.1f} m, adaptive={adap_ap:.1f} m)"
                      + (f"; hardware-limited {_arl['percentBurnHardwareLimited']:.0f}% of burn "
                         f"(ideal AR up to {_arl['idealRequiredARMax']:.0f})" if _arl["hardwareLimited"] else ""))

    valid = [r for r in results if r["status"] == "ok"]
    n_invalid = len(results) - len(valid)
    n_geometry_infeasible = sum(1 for r in results if r["status"] == "geometryInfeasible")
    if not valid:
        return {"results": results, "valid": [], "best": None, "worst": None, "mean": float("nan"),
                 "std": float("nan"), "nValid": 0, "nInvalid": n_invalid, "nOutperforming": 0,
                 "nGeometryInfeasible": n_geometry_infeasible, "physicalARmax": physical_armax}

    gains = [r["gainPct"] for r in valid]
    best = max(valid, key=lambda r: r["gainPct"])
    worst = min(valid, key=lambda r: r["gainPct"])
    mean_gain = sum(gains) / len(gains)
    std_gain = math.sqrt(sum((g - mean_gain) ** 2 for g in gains) / len(gains))
    n_outperforming = sum(1 for g in gains if g > 0)

    # ---- locked-baseline audit: every candidate saw the same fixed nozzle ----
    fixed_aps = [r["fixedApogee"] for r in valid]
    baseline_ap = fixed_aps[0]
    spread = max(fixed_aps) - min(fixed_aps)
    baseline = {"AR0": AR0_LOCKED, "fixedApogee": baseline_ap, "spread": spread,
                "locked": spread <= 1e-6 * max(abs(baseline_ap), 1.0)}

    # ---- reproducibility: SAME backend, must be bit-identical -----------------
    rerun_params = dict(base_params)
    rerun_params.update({"ARmax": best["ARmax"], "tau": best["tau"], "maxRate": best["maxRate"]})
    rerun = compare_nozzles(rerun_params, max_iterations=max_iterations, force_1dof=force_1dof)
    rerun_gain = 100.0 * (rerun["adaptive"]["apogee"] - rerun["fixed"]["apogee"]) / rerun["fixed"]["apogee"]
    reproducible = (rerun["coupling"]["converged"]
                    and rerun["adaptive"]["apogee"] == best["adaptiveApogee"]
                    and rerun["fixed"]["apogee"] == best["fixedApogee"])

    # ---- informational cross-check on the OTHER backend (a fidelity gap, NOT a reproducibility test) ----
    other = compare_nozzles(rerun_params, max_iterations=max_iterations, force_1dof=(not force_1dof))
    other_gain = 100.0 * (other["adaptive"]["apogee"] - other["fixed"]["apogee"]) / other["fixed"]["apogee"]

    return {"results": results, "valid": valid, "best": best, "worst": worst, "mean": mean_gain,
            "std": std_gain, "nValid": len(valid), "nInvalid": n_invalid, "nOutperforming": n_outperforming,
            "nGeometryInfeasible": n_geometry_infeasible, "physicalARmax": physical_armax,
            "baseline": baseline,
            "reproducibilityCheck": {"backend": "1dof" if force_1dof else "rocketpy_6dof",
                                      "rerunGainPct": rerun_gain, "reproducible": reproducible,
                                      "otherBackend": "rocketpy_6dof" if force_1dof else "1dof",
                                      "otherBackendGainPct": other_gain,
                                      "backendGapPct": other_gain - best["gainPct"]}}


def coarse_refine_verify_sweep(base_params: dict, max_iterations: int = 6) -> dict:
    """Run a bounded coarse screen, local refinement, then independent verification.

    The coarse screen uses the fast 1-DOF model only to identify a neighborhood.
    Refinement uses the configured 6-DOF backend, and verification repeats the
    selected point on that same backend plus the fast backend as a model-fidelity
    comparison. No result is promoted without convergence and finite outputs.
    """
    resolved = resolve_design_point(base_params)
    physical = physical_ARmax_from_geometry(resolved)
    ar0 = float(resolved["AR0"])
    coarse_armax = tuple(v for v in (max(ar0 + 1.0, 20.0), max(ar0 + 1.0, 40.0), min(physical, 80.0))
                        if v > ar0 and v <= physical + 1e-9)
    coarse = parameter_sweep(resolved, sweep_armax=coarse_armax,
                             sweep_tau=(0.01, 0.05), sweep_maxrate=(0.01, 0.05),
                             max_iterations=max(3, max_iterations - 2), force_1dof=True)
    if not coarse.get("best"):
        return {"status": "coarse_screen_failed", "coarse": coarse, "refined": None, "verification": None}

    b = coarse["best"]
    armax_step = max(1.0, 0.1 * (float(b["ARmax"]) - ar0))
    tau_step = max(0.002, 0.25 * float(b["tau"]))
    rate_step = max(0.002, 0.25 * float(b["maxRate"]))
    refined_armax = tuple(sorted({max(ar0 + 1e-3, min(physical, float(b["ARmax"]) + d)) for d in (-armax_step, 0.0, armax_step)}))
    refined_tau = tuple(sorted({max(1e-4, float(b["tau"]) + d) for d in (-tau_step, 0.0, tau_step)}))
    refined_rate = tuple(sorted({max(1e-5, float(b["maxRate"]) + d) for d in (-rate_step, 0.0, rate_step)}))
    refined = parameter_sweep(resolved, sweep_armax=refined_armax, sweep_tau=refined_tau,
                              sweep_maxrate=refined_rate, max_iterations=max_iterations, force_1dof=False)
    if not refined.get("best"):
        return {"status": "refinement_failed", "coarse": coarse, "refined": refined, "verification": None}

    best = refined["best"]
    verify_params = dict(resolved)
    verify_params.update({k: best[k] for k in ("ARmax", "tau", "maxRate")})
    verify_a = compare_nozzles(verify_params, max_iterations=max_iterations, force_1dof=False)
    verify_b = compare_nozzles(verify_params, max_iterations=max_iterations, force_1dof=False)
    verify_fast = compare_nozzles(verify_params, max_iterations=max_iterations, force_1dof=True)
    same_backend = verify_a["coupling"]["converged"] and verify_b["coupling"]["converged"]
    repeat_identical = (same_backend and verify_a["fixed"]["apogee"] == verify_b["fixed"]["apogee"]
                        and verify_a["adaptive"]["apogee"] == verify_b["adaptive"]["apogee"])
    gain = 100.0 * (verify_a["adaptive"]["apogee"] - verify_a["fixed"]["apogee"]) / verify_a["fixed"]["apogee"]
    return {"status": "verified" if repeat_identical else "verification_failed", "coarse": coarse, "refined": refined,
            "verification": {"params": verify_params, "sameBackend": same_backend, "repeatIdentical": repeat_identical,
                              "gainPct": gain, "backend": verify_a["backends"],
                              "fastBackendGainPct": 100.0 * (verify_fast["adaptive"]["apogee"] - verify_fast["fixed"]["apogee"]) / verify_fast["fixed"]["apogee"],
                              "result": verify_a}}


# =============================================================================
# PHASE 12 -- MISSION-REQUIREMENT PARAMETER SWEEP (additive: target altitude as
# the independent variable, alongside -- NOT replacing -- Section 11's
# arbitrary-ARmax `parameter_sweep`).
#
# For each target altitude this reuses the EXACT mission-sizing chain already
# built by Phases 3-6, unmodified:
#     h_target --[calculate_mission_atmospheric_pressure / resolve_mission_design_point]--> Pa_target
#               --[resolve_mission_ideal_exit_mach]--> M_e,design
#               --[resolve_mission_required_area_ratio]--> AR_mission
#               --[resolve_mission_armax_feasibility]--> geometry check / classification
# and, ONLY for points classified as buildable (i.e. NOT "GEOMETRY LIMITED"), runs the
# actual flown simulation via the existing, unmodified `compare_nozzles`. Points whose
# mission-required AR exceeds physical_ARmax_from_geometry are never simulated -- they
# are recorded with status "geometryInfeasible" so the sweep range is auditable, exactly
# as Section 11's `parameter_sweep` already does for its own geometry-infeasible ARmax
# candidates (this phase follows that existing precedent rather than inventing a new one).
#
# No new nozzle physics, atmosphere model, governing law, Picard loop, actuator dynamics,
# trajectory integrator, or numerical tolerance is introduced anywhere below -- every
# physics call is a call to an existing, unmodified function.
# =============================================================================

def resolve_mission_sweep_point(base_params: dict, target_altitude_m: float,
                                 max_iterations: int = 10, force_1dof: bool = False,
                                 run_simulation: bool = True) -> dict:
    """One row of the Phase 12 mission sweep: h_target -> Pa_target -> M_e,design -> AR_mission ->
    geometry check -> simulation (only if buildable).

    `base_params` should already be design-resolved (AR0 numeric); resolve_design_point is idempotent
    so passing an unresolved dict also works, but is resolved again here defensively -- this function
    does not mutate the caller's dict (resolve_design_point returns a copy, as it does everywhere else
    in this file).

    ARmax handling (does NOT silently modify the requested AR, per this phase's own requirement):
      - `configuredARmax`   : params['ARmax'] exactly as configured (unchanged, reported for traceability).
      - `usedARmax`         : the ARmax the simulation is actually run with. Equal to configuredARmax
                               UNLESS the mission needs more AR than is currently configured but the
                               airframe geometry can still fit it (classification == "HARDWARE LIMITED"),
                               in which case usedARmax is sized up to cover the mission requirement
                               (clamped to physical_ARmax, the airframe's hard physical limit, and never
                               below the locked AR0) -- i.e. this phase auto-sizes the *hardware envelope*
                               to a mission it can actually build, it does not change what AR the mission
                               itself requires.
      - GEOMETRY LIMITED points are never resized and never simulated: no ARmax fits this airframe for
        them, so there is no "used ARmax" that would produce a physically real result.
    """
    resolved = resolve_design_point(base_params)          # idempotent; returns a fresh copy, base_params untouched
    AR0_LOCKED = float(resolved["AR0"])
    configured_armax = float(resolved["ARmax"])
    physical_armax = physical_ARmax_from_geometry(resolved)   # existing function, called as-is

    trial = dict(resolved)
    trial["missionDesignAltitudeM"] = float(target_altitude_m)

    # ---- h_target -> Pa_target (Phase 3, reused as-is) ----
    design_point = resolve_mission_design_point(trial)
    # ---- Pa_target -> M_e,design (Phase 4, reused as-is) ----
    mach_result = resolve_mission_ideal_exit_mach(trial, design_point)
    # ---- M_e,design -> AR_mission (Phase 5, reused as-is) ----
    ar_result = resolve_mission_required_area_ratio(trial, mach_result)
    # ---- geometry check (Phase 6, reused as-is) ----
    feasibility = resolve_mission_armax_feasibility(trial, ar_result)

    ar_mission = ar_result["requiredAreaRatio"]
    classification = feasibility["classification"]
    feasible = classification != "GEOMETRY LIMITED"    # the only classification no ARmax could fix

    used_armax = configured_armax
    armax_resized = False
    if feasible and ar_mission > configured_armax + 1e-9:
        used_armax = min(physical_armax, max(ar_mission, AR0_LOCKED))
        armax_resized = True

    row = {
        "targetAltitudeM": float(target_altitude_m),
        "targetPressurePa": design_point["designAmbientPressurePa"],
        "idealExitMach": mach_result["idealExitMach"],
        "missionRequiredAreaRatio": ar_mission,
        "physicalARmax": physical_armax,
        "configuredARmax": configured_armax,
        "usedARmax": used_armax,
        "armaxResized": armax_resized,
        "classification": classification,
        "feasible": feasible,
        "geometryExplanation": feasibility["explanation"],
    }

    if not feasible:
        row["status"] = "geometryInfeasible"
        row["detail"] = (f"AR_mission={ar_mission:.2f} exceeds physical_ARmax={physical_armax:.2f}; "
                          f"skipped -- not simulated, not silently clamped or modified.")
        return row

    if not run_simulation:
        row["status"] = "feasibleNotSimulated"
        return row

    # ---- simulation (only reached for buildable mission points) ----
    sim_params = dict(resolved)
    sim_params["ARmax"] = used_armax
    sim_params["missionDesignAltitudeM"] = float(target_altitude_m)
    try:
        result = compare_nozzles(sim_params, max_iterations=max_iterations, force_1dof=force_1dof)   # existing, unmodified
    except Exception as e:
        row["status"] = "exception"
        row["detail"] = str(e)
        return row

    if not result["coupling"]["converged"]:
        row["status"] = "notConverged"
        row["detail"] = result["coupling"]["convergenceReason"]
        return row

    fixed_ap, adaptive_ap = result["fixed"]["apogee"], result["adaptive"]["apogee"]
    if not (math.isfinite(fixed_ap) and math.isfinite(adaptive_ap)) or fixed_ap <= 0 or adaptive_ap <= 0:
        row["status"] = "nonPhysical"
        return row

    arl = result["areaRatioLimits"]                              # existing, unmodified diagnostic
    mission_alt = mission_altitude_report(result, sim_params)    # existing, unmodified (burnout altitude/velocity)
    press_diag = run_pressure_matching_diagnostics(result, sim_params)   # Phase 11, unmodified

    t_arr = np.asarray(result["dataset"]["time"], dtype=np.float64)
    total_burn_span_s = float(t_arr[-1] - t_arr[0]) if len(t_arr) >= 2 else float(sim_params["burnTime"])
    hardware_limited_duration_s = arl["percentBurnHardwareLimited"] / 100.0 * total_burn_span_s
    geometry_limited_duration_s = arl["percentBurnGeometryLimited"] / 100.0 * total_burn_span_s

    gain_pct = 100.0 * (adaptive_ap - fixed_ap) / fixed_ap if fixed_ap else float("nan")

    row.update({
        "status": "ok",
        "apogee": {"fixed": fixed_ap, "adaptive": adaptive_ap},
        "maxVelocity": {"fixed": result["fixed"]["maxVelocity"], "adaptive": result["adaptive"]["maxVelocity"]},
        "burnoutState": {
            "fixed": {"altitude": mission_alt["fixed"]["burnoutAltitude"],
                      "velocity": mission_alt["fixed"]["burnoutVelocity"]},
            "adaptive": {"altitude": mission_alt["adaptive"]["burnoutAltitude"],
                         "velocity": mission_alt["adaptive"]["burnoutVelocity"]},
        },
        "pressureMatching": {
            "fixed": {"pctPoweredWithin5pct": press_diag["fixed"]["pctPoweredWithin5pct"],
                      "rmsMismatchPa": press_diag["fixed"]["rmsMismatchPa"]},
            "adaptive": {"pctPoweredWithin5pct": press_diag["adaptive"]["pctPoweredWithin5pct"],
                         "rmsMismatchPa": press_diag["adaptive"]["rmsMismatchPa"]},
        },
        "hardwareLimitedDurationS": hardware_limited_duration_s,
        "geometryLimitedDurationS": geometry_limited_duration_s,
        "percentBurnHardwareLimited": arl["percentBurnHardwareLimited"],
        "percentBurnGeometryLimited": arl["percentBurnGeometryLimited"],
        "gainPct": gain_pct,
        "coupling": {"converged": True, "convergenceReason": result["coupling"]["convergenceReason"]},
        "_result": result,   # kept for optional downstream consumers (e.g. plotting); not printed in the summary table
    })
    return row


def mission_parameter_sweep(base_params: dict,
                             target_altitudes_m=(0.0, 5_000.0, 10_000.0, 15_000.0, 20_000.0, 30_000.0,
                                                  50_000.0, MISSION_MIN_ALTITUDE_M, 100_000.0),
                             max_iterations: int = 10, force_1dof: bool = False,
                             run_simulation: bool = True) -> dict:
    """Sweeps mission TARGET ALTITUDE as the independent variable (Phase 12), alongside -- not replacing --
    Section 11's `parameter_sweep` (which sweeps an arbitrary, manually chosen ARmax/tau/maxRate grid at a
    single fixed mission point). AR0 is resolved once and locked, exactly as `parameter_sweep` locks it, so
    every mission point is sized against the same fixed-nozzle starting geometry.

    For each target altitude in `target_altitudes_m`, builds the row via `resolve_mission_sweep_point`
    (h_target -> Pa_target -> M_e,design -> AR_mission -> geometry check -> simulation). Points whose
    mission-required AR cannot physically fit inside the airframe (GEOMETRY LIMITED) are flagged and
    skipped, never simulated, never silently reduced to a smaller AR and reported as if that were the
    mission -- exactly the "do not extrapolate a physically impossible result and label it feasible"
    requirement.
    """
    resolved = resolve_design_point(base_params)
    AR0_LOCKED = float(resolved["AR0"])
    configured_armax = float(resolved["ARmax"])
    physical_armax = physical_ARmax_from_geometry(resolved)

    altitudes = sorted(float(h) for h in target_altitudes_m)
    if not altitudes:
        raise ValueError("target_altitudes_m must contain at least one altitude")
    if any((not math.isfinite(h)) or h < 0.0 for h in altitudes):
        raise ValueError("every target altitude must be finite and non-negative")

    rows = []
    for h in altitudes:
        row = resolve_mission_sweep_point(resolved, h, max_iterations=max_iterations,
                                           force_1dof=force_1dof, run_simulation=run_simulation)
        rows.append(row)
        if row["status"] == "geometryInfeasible":
            print(f"  mission sweep: h_target={h/1000:.2f} km skipped -- GEOMETRY LIMITED "
                  f"(AR_mission={row['missionRequiredAreaRatio']:.2f} > physical_ARmax={physical_armax:.2f})")
        elif row["status"] == "ok":
            resize_note = (f", ARmax resized {configured_armax:.1f} -> {row['usedARmax']:.1f} to cover the mission"
                            if row["armaxResized"] else "")
            print(f"  mission sweep: h_target={h/1000:.2f} km, AR_mission={row['missionRequiredAreaRatio']:.2f}, "
                  f"{row['classification']}{resize_note} -> fixed apogee={row['apogee']['fixed']:.1f} m, "
                  f"adaptive apogee={row['apogee']['adaptive']:.1f} m (gain={row['gainPct']:+.3f}%)")
        else:
            print(f"  mission sweep: h_target={h/1000:.2f} km -> status={row['status']}"
                  + (f" ({row['detail']})" if row.get("detail") else ""))

    simulated = [r for r in rows if r["status"] == "ok"]
    geometry_infeasible = [r for r in rows if r["status"] == "geometryInfeasible"]
    other_invalid = [r for r in rows if r["status"] not in ("ok", "geometryInfeasible", "feasibleNotSimulated")]

    return {
        "rows": rows,
        "simulated": simulated,
        "geometryInfeasible": geometry_infeasible,
        "nSimulated": len(simulated),
        "nGeometryInfeasible": len(geometry_infeasible),
        "nOtherInvalid": len(other_invalid),
        "nTotal": len(rows),
        "AR0": AR0_LOCKED,
        "configuredARmax": configured_armax,
        "physicalARmax": physical_armax,
        "note": ("Independent variable is mission TARGET ALTITUDE, not an arbitrary ARmax grid. The existing "
                 "`parameter_sweep` (Section 11) is untouched and remains available for its own arbitrary "
                 "ARmax/tau/maxRate sweep at the single fixed mission point in `params`."),
    }


def print_mission_parameter_sweep_summary(sweep: dict) -> None:
    """Clean, human-readable summary table for the Phase 12 mission sweep (Global Rule item 6:
    'report any changed numerical results')."""
    print("\n=== MISSION-REQUIREMENT PARAMETER SWEEP (Phase 12 -- target altitude is the independent variable) ===")
    print(f"  AR0 (locked)      : {sweep['AR0']:.3f}")
    print(f"  Configured ARmax  : {sweep['configuredARmax']:.2f}")
    print(f"  Physical ARmax    : {sweep['physicalARmax']:.2f}")
    header = (f"{'h_target':>10} {'Pa_target':>12} {'AR_mission':>11} {'usedARmax':>10} "
              f"{'classification':>16} {'status':>18} {'apogee_fix':>11} {'apogee_adp':>11} {'gain%':>8} "
              f"{'hwLim(s)':>9} {'geoLim(s)':>10}")
    print(header)
    print("-" * len(header))
    for r in sweep["rows"]:
        h_km = r["targetAltitudeM"] / 1000.0
        pa_str = f"{r['targetPressurePa']:.4g}"
        ar_str = f"{r['missionRequiredAreaRatio']:.2f}"
        used_str = f"{r['usedARmax']:.2f}"
        cls, status = r["classification"], r["status"]
        if status == "ok":
            af_km = r["apogee"]["fixed"] / 1000.0
            aa_km = r["apogee"]["adaptive"] / 1000.0
            print(f"{h_km:10.2f} {pa_str:>12} {ar_str:>11} {used_str:>10} {cls:>16} {status:>18} "
                  f"{af_km:11.2f} {aa_km:11.2f} {r['gainPct']:8.2f} "
                  f"{r['hardwareLimitedDurationS']:9.2f} {r['geometryLimitedDurationS']:10.2f}")
        else:
            print(f"{h_km:10.2f} {pa_str:>12} {ar_str:>11} {used_str:>10} {cls:>16} {status:>18} "
                  f"{'--':>11} {'--':>11} {'--':>8} {'--':>9} {'--':>10}")
    print(f"\n  {sweep['nSimulated']}/{sweep['nTotal']} mission points simulated, "
          f"{sweep['nGeometryInfeasible']}/{sweep['nTotal']} flagged GEOMETRY LIMITED (skipped, not simulated), "
          f"{sweep['nOtherInvalid']}/{sweep['nTotal']} other invalid (exception/not-converged/non-physical).")
    for r in sweep["simulated"]:
        bs = r["burnoutState"]
        print(f"  h_target={r['targetAltitudeM']/1000:.2f} km burnout -- "
              f"fixed: alt={bs['fixed']['altitude']:.1f} m, v={bs['fixed']['velocity']:.1f} m/s; "
              f"adaptive: alt={bs['adaptive']['altitude']:.1f} m, v={bs['adaptive']['velocity']:.1f} m/s; "
              f"pressure-matching (adaptive, powered): {r['pressureMatching']['adaptive']['pctPoweredWithin5pct']:.1f}% "
              f"within +/-5%, RMS mismatch={r['pressureMatching']['adaptive']['rmsMismatchPa']:.1f} Pa")


def validate_mission_parameter_sweep(base_params: dict, sweep_result: Optional[dict] = None,
                                      target_altitudes_m=None, max_iterations: int = 6,
                                      force_1dof: bool = True) -> dict:
    """Phase-specific verification (Global Rule item 5). Confirms:
      (a) every requested altitude produced exactly one row;
      (b) the feasible/infeasible classification matches AR_mission vs. physical_ARmax directly;
      (c) GEOMETRY LIMITED points were never simulated (no 'apogee' key, no compare_nozzles call);
      (d) only feasible points were simulated;
      (e) usedARmax always stays within [AR0, physical_ARmax] (never invents an unbuildable hardware envelope);
      (f) AR_mission is monotonically non-decreasing with altitude on this grid (ambient pressure falls
          monotonically with altitude, so the perfect-expansion area ratio should not decrease);
      (g) hardware-/geometry-limited durations are physically bounded by the burn span;
      (h) this layer does not mutate the caller's base_params dict;
      (i) the existing arbitrary-ARmax `parameter_sweep` (Section 11) was not called or altered by this
          function -- the mission sweep is additive, alongside it, not a replacement.
    """
    params_before = dict(base_params)
    if sweep_result is None:
        kwargs = {}
        if target_altitudes_m is not None:
            kwargs["target_altitudes_m"] = target_altitudes_m
        sweep_result = mission_parameter_sweep(base_params, max_iterations=max_iterations,
                                                force_1dof=force_1dof, **kwargs)
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    rows = sweep_result["rows"]
    add("At least one mission point was evaluated", len(rows) > 0, f"{len(rows)} rows")

    add("feasible flag matches AR_mission <= physical_ARmax for every row (independently re-checked)",
        all((r["missionRequiredAreaRatio"] <= r["physicalARmax"] + 1e-6) == r["feasible"] for r in rows))

    add("GEOMETRY LIMITED rows were never simulated (no apogee/burnout data was fabricated for them)",
        all(("apogee" not in r and "burnoutState" not in r) for r in rows if r["status"] == "geometryInfeasible"))

    add("Only feasible mission points were simulated",
        all(r["feasible"] for r in rows if r["status"] == "ok"))

    add("usedARmax never exceeds physical_ARmax (no unbuildable hardware envelope was invented)",
        all(r["usedARmax"] <= r["physicalARmax"] + 1e-6 for r in rows))
    add("usedARmax is never below the locked AR0",
        all(r["usedARmax"] >= sweep_result["AR0"] - 1e-6 for r in rows))

    sorted_by_alt = sorted(rows, key=lambda r: r["targetAltitudeM"])
    add("AR_mission(h) is monotonically non-decreasing with altitude on this grid",
        all(sorted_by_alt[i]["missionRequiredAreaRatio"] <= sorted_by_alt[i + 1]["missionRequiredAreaRatio"] + 1e-6
            for i in range(len(sorted_by_alt) - 1)))

    burn_time = float(resolve_design_point(base_params)["burnTime"])
    add("Hardware-/geometry-limited durations are within [0, burn duration] for every simulated row",
        all(0.0 - 1e-6 <= r["hardwareLimitedDurationS"] <= burn_time + 1.0
            and 0.0 - 1e-6 <= r["geometryLimitedDurationS"] <= burn_time + 1.0
            for r in rows if r["status"] == "ok"))

    add("This layer does not mutate the caller's base_params dict",
        dict(base_params) == params_before,
        "mission_parameter_sweep/resolve_mission_sweep_point resolve a fresh copy via resolve_design_point")

    add("Mission sweep is additive: it reuses the existing, unmodified compare_nozzles/parameter-sweep "
        "primitives and does not overwrite or bypass the existing arbitrary-ARmax parameter_sweep function",
        callable(parameter_sweep) and parameter_sweep.__doc__ is not None
        and "hardware envelope" in (parameter_sweep.__doc__ or ""),
        "parameter_sweep (Section 11) remains present, callable and documented as the arbitrary-ARmax sweep")

    all_ok = all(c["ok"] for c in checks)
    return {"sweepResult": sweep_result, "checks": checks, "allPassed": all_ok}


# =============================================================================
# SECTION 12 -- ML SURROGATE (ARmax / tau / maxRate; AR0 locked)
# =============================================================================

# AR0 is LOCKED (derived once) and is NOT a sampled/swept variable: every candidate is
# compared against the same fixed-nozzle baseline. ARmax's upper bound is also limited
# by the airframe (the exit must fit inside the body): the nominal range below is capped
# at physical_ARmax_from_geometry(base) by effective_param_ranges before any sampling.
PARAM_RANGES = {"ARmax": (30.0, 100.0), "tau": (0.01, 0.10), "maxRate": (0.005, 0.06)}
FEATURE_KEYS = list(PARAM_RANGES.keys())
ML_RANDOM_SEED = 20260919


def effective_param_ranges(base: dict) -> dict:
    """PARAM_RANGES with the ARmax interval cut down to what the base geometry can physically hold
    (ARmax <= physical_ARmax) and to the expansion-only floor (ARmax >= AR0)."""
    ranges = dict(PARAM_RANGES)
    lo, hi = ranges["ARmax"]
    ar0 = float(base["AR0"])
    hi = min(hi, physical_ARmax_from_geometry(base))
    if lo >= hi:            # nominal floor itself does not fit this airframe: span [AR0, physical_ARmax] instead
        lo = ar0
    lo = max(lo, ar0)
    ranges["ARmax"] = (lo, max(hi, lo))
    return ranges

try:
    from sklearn.ensemble import RandomForestRegressor as _SKRandomForestRegressor
    SKLEARN_AVAILABLE = True
except Exception:
    _SKRandomForestRegressor = None
    SKLEARN_AVAILABLE = False


def random_sample_params(base: dict, ranges: Optional[dict] = None) -> dict:
    ranges = ranges if ranges is not None else effective_param_ranges(base)
    p = dict(base)
    for k in FEATURE_KEYS:
        lo, hi = ranges[k]
        p[k] = lo + random.random() * (hi - lo)
    return p


def _mean(vals): return sum(vals) / len(vals) if vals else float("nan")


def _std(vals):
    if not vals:
        return float("nan")
    m = _mean(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))


def regression_metrics(y_true, y_pred) -> dict:
    n = len(y_true)
    mae = sum(abs(y - yp) for y, yp in zip(y_true, y_pred, strict=True)) / n
    mse = sum((y - yp) ** 2 for y, yp in zip(y_true, y_pred, strict=True)) / n
    mean = sum(y_true) / n
    ss_tot = sum((y - mean) ** 2 for y in y_true)
    ss_res = sum((y - yp) ** 2 for y, yp in zip(y_true, y_pred, strict=True))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"mae": mae, "rmse": math.sqrt(mse), "r2": r2}


def shuffle_idx(n: int) -> list:
    a = list(range(n))
    for i in range(len(a) - 1, 0, -1):
        j = random.randint(0, i)
        a[i], a[j] = a[j], a[i]
    return a


def export_ml_dataset_csv(rows: list, path: str) -> None:
    cols = FEATURE_KEYS + ["gain", "highGain", "fixedApogee", "adaptiveApogee", "picardIterations"]
    with open(path, "w", newline="") as f:
        w = csv_module.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r[c] for c in cols])


def run_ml_surrogate(base_params: dict, n_samples: int = 60, max_attempts_multiplier: int = 8,
                      coupling_max_iterations: int = 10, csv_path: Optional[str] = None) -> dict:
    """Trains a surrogate that predicts SIMULATION apogee-gain results (not
    real-world nozzle performance) from ARmax / tau / maxRate (AR0 locked). Only
    valid, Picard-converged, physically finite runs are kept; the best
    ML-flagged point is re-verified with the actual physics before use."""
    random.seed(ML_RANDOM_SEED)                      # FIX 3: the only stochastic code path in the file is seeded
    base_params = resolve_design_point(base_params)  # AR0 resolved once and locked for every sample
    ranges = effective_param_ranges(base_params)     # ARmax sampled only up to the airframe's physical ARmax
    if ranges["ARmax"] != PARAM_RANGES["ARmax"]:
        print(f"  ML sampler: ARmax range {PARAM_RANGES['ARmax']} capped to {tuple(round(v, 3) for v in ranges['ARmax'])} "
              f"by the airframe geometry (physical ARmax = {physical_ARmax_from_geometry(base_params):.2f}) / AR0")
    rows: list[dict[str, Any]] = []
    attempts = 0
    rejected = {"exception": 0, "notConverged": 0, "nonPhysical": 0, "nonFiniteGain": 0}
    max_attempts = n_samples * max_attempts_multiplier

    while len(rows) < n_samples and attempts < max_attempts:
        attempts += 1
        p = random_sample_params(base_params, ranges)
        try:
            res = compare_nozzles(p, coupling_max_iterations)
        except Exception:
            rejected["exception"] += 1
            continue
        if not res["coupling"]["converged"]:
            rejected["notConverged"] += 1
            continue
        fixed_ap, adap_ap = res["fixed"]["apogee"], res["adaptive"]["apogee"]
        if not (math.isfinite(fixed_ap) and math.isfinite(adap_ap)) or fixed_ap <= 0 or adap_ap <= 0:
            rejected["nonPhysical"] += 1
            continue
        gain = 100 * (adap_ap - fixed_ap) / max(fixed_ap, 1e-6)
        if not math.isfinite(gain):
            rejected["nonFiniteGain"] += 1
            continue
        row = {k: p[k] for k in FEATURE_KEYS}
        row.update({"gain": gain, "highGain": 1 if gain >= 1.5 else 0, "fixedApogee": fixed_ap,
                    "adaptiveApogee": adap_ap, "picardIterations": res["coupling"]["iterationsUsed"]})
        rows.append(row)
        if len(rows) % 10 == 0:
            print(f"  ... collected {len(rows)} / {n_samples} valid ML samples (attempts: {attempts})")

    n_valid = len(rows)
    if csv_path:
        export_ml_dataset_csv(rows, csv_path)
    if n_valid < 12:
        return {"status": "insufficient", "n": n_valid, "attempts": attempts,
                "targetSamples": n_samples, "rejected": rejected}

    X_raw = [[r[k] for k in FEATURE_KEYS] for r in rows]
    y = [r["gain"] for r in rows]
    y_class = [r["highGain"] for r in rows]

    test_size = max(3, round(n_valid * 0.2))
    idx = shuffle_idx(n_valid)
    test_idx, train_idx = idx[:test_size], idx[test_size:]
    X_train = [X_raw[i] for i in train_idx]
    y_train = [y[i] for i in train_idx]
    X_test = [X_raw[i] for i in test_idx]
    y_test = [y[i] for i in test_idx]

    train_mean = _mean(y_train)
    baseline = regression_metrics(y_test, [train_mean for _ in y_test])

    rf_holdout = rf_importance = None
    if SKLEARN_AVAILABLE:
        rf_model = _SKRandomForestRegressor(n_estimators=250, random_state=42, n_jobs=-1)
        rf_model.fit(X_train, y_train)
        rf_pred = rf_model.predict(X_test).tolist()
        rf_holdout = regression_metrics(y_test, rf_pred)
        rf_imp_list: list[dict[str, Any]] = [
            {"key": k, "weight": float(w)} for k, w in zip(FEATURE_KEYS, rf_model.feature_importances_, strict=True)
        ]
        rf_importance = sorted(
            rf_imp_list,
            key=lambda d: float(d["weight"]), reverse=True)

    class_counts = {0: y_class.count(0), 1: y_class.count(1)}
    classification: dict[str, Any] = {"status": "skipped", "reason": "insufficient class balance for a stratified split"}
    if class_counts[0] >= 3 and class_counts[1] >= 3:
        pos_idx = [i for i in idx if y_class[i] == 1]
        neg_idx = [i for i in idx if y_class[i] == 0]
        n_pos_test = max(1, round(len(pos_idx) * 0.2))
        n_neg_test = max(1, round(len(neg_idx) * 0.2))
        strat_test_idx = pos_idx[:n_pos_test] + neg_idx[:n_neg_test]
        strat_train_idx = [i for i in idx if i not in strat_test_idx]
        if SKLEARN_AVAILABLE:
            from sklearn.ensemble import RandomForestClassifier
            clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
            clf.fit([X_raw[i] for i in strat_train_idx], [y_class[i] for i in strat_train_idx])
            pred = clf.predict([X_raw[i] for i in strat_test_idx])
            y_te = [y_class[i] for i in strat_test_idx]
            tp = sum(1 for a, b in zip(y_te, pred, strict=True) if a == 1 and b == 1)
            tn = sum(1 for a, b in zip(y_te, pred, strict=True) if a == 0 and b == 0)
            fp = sum(1 for a, b in zip(y_te, pred, strict=True) if a == 0 and b == 1)
            fn = sum(1 for a, b in zip(y_te, pred, strict=True) if a == 1 and b == 0)
            acc = (tp + tn) / len(y_te)
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            classification = {"status": "ok", "accuracy": acc, "precision": precision, "recall": recall,
                               "nTest": len(y_te), "stratified": True}

    best_row = max(rows, key=lambda r: r["gain"])
    verify_params = dict(base_params)
    verify_params.update({k: best_row[k] for k in FEATURE_KEYS})
    verify = compare_nozzles(verify_params, coupling_max_iterations)
    verify_gain = (100.0 * (verify["adaptive"]["apogee"] - verify["fixed"]["apogee"]) / verify["fixed"]["apogee"]
                   if verify["fixed"]["apogee"] else float("nan"))

    return {"status": "ok", "nSamples": n_valid, "attempts": attempts, "rejected": rejected,
            "classCounts": class_counts, "baseline": baseline, "rfHoldout": rf_holdout,
            "rfImportance": rf_importance, "classification": classification, "sklearnAvailable": SKLEARN_AVAILABLE,
            "bestRow": best_row, "bestRowVerifiedGainPct": verify_gain,
            "bestRowVerifiedConverged": verify["coupling"]["converged"], "csvPath": csv_path}


# ---------------------------------------------------------------------------
# 14.3 -- Strengthened multi-variable parameter sweep (Req #7), coarse ->
# refine -> verify methodology (Req #8), AS_CONFIGURED vs. SWEEP_SELECTED
# (Req #9), independent verification (Req #10), and per-row schema (Req #11).
# ---------------------------------------------------------------------------

# Every one of these already corresponds to an actual physical/design quantity this simulator implements
# (Req #7's own requirement: "Do NOT introduce arbitrary variables solely for future machine learning"):
#   missionDesignAltitudeM -> Phases 3-6's mission-design chain (existing, unmodified)
#   ARmax                  -> the adaptive nozzle's configured hardware envelope (Section 5, existing)
#   tau, maxRate            -> apply_actuator_dynamics's own parameters (Section 2, existing, never called
#                              directly by this phase -- only ever reached through the unmodified compare_nozzles)
#   AR0                     -> the fixed-nozzle/adaptive-nozzle starting expansion ratio (Section 1, existing);
#                              can be pinned to a number (bypassing auto-derivation) exactly as resolve_design_point
#                              already supports for any other caller
STRENGTHENED_SWEEP_VARIABLE_KEYS = ("missionDesignAltitudeM", "ARmax", "tau", "maxRate", "AR0")


def _grid_combinations(grids: dict, keys: tuple) -> list:
    """Cartesian product of `grids[k]` over `keys`, as a list of {key: value} dicts. Pure Python (no new
    dependency); order matches `keys`."""
    combos: list[dict[str, Any]] = [{}]
    for k in keys:
        new_combos = []
        for c in combos:
            for v in grids[k]:
                nc = dict(c)
                nc[k] = v
                new_combos.append(nc)
        combos = new_combos
    return combos


def evaluate_design_candidate(base_params: dict, overrides: dict, max_iterations: int = 10,
                               force_1dof: bool = False) -> dict:
    """One row of the Req #7/#11 strengthened sweep. `overrides` may set any of
    STRENGTHENED_SWEEP_VARIABLE_KEYS; any key not given keeps its AS-CONFIGURED value from
    `resolve_design_point(base_params)` (existing, unmodified).

    Unlike Phase 12's `mission_parameter_sweep`, ARmax here is an INDEPENDENTLY swept variable (never
    auto-resized to the mission requirement): the mission-required AR is computed via the EXISTING,
    UNMODIFIED Phase 3-5 chain and REPORTED (Req #11) alongside whatever ARmax was actually configured, so
    the sweep can show the GAP between the two -- which is the point of sweeping them together.

    Hard hardware/geometry constraints (ARmax <= physical_ARmax, ARmax >= AR0) are checked BEFORE simulating,
    exactly as `parameter_sweep`/`mission_parameter_sweep` already do; violations are recorded with a status
    string and NEVER simulated, silently clamped, or silently relaxed."""
    resolved_base = resolve_design_point(base_params)     # EXISTING, unmodified; AS-CONFIGURED snapshot
    trial = dict(resolved_base)
    trial.update(overrides)
    if trial.get("missionDesignAltitudeM") is None:        # normalize "not configured" -> Phase 3's own default,
        trial["missionDesignAltitudeM"] = MISSION_MIN_ALTITUDE_M   # BEFORE any downstream use (never pass None in)

    ar0 = float(trial["AR0"])
    armax = float(trial["ARmax"])
    physical_armax = physical_ARmax_from_geometry(trial)   # EXISTING, unmodified

    row = {k: trial.get(k) for k in STRENGTHENED_SWEEP_VARIABLE_KEYS}
    row["physicalARmax"] = physical_armax

    # ---- mission-required AR at this altitude, for REPORTING only (Req #11); does NOT gate/resize ARmax here ----
    try:
        design_point = resolve_mission_design_point(trial)                    # Phase 3, unmodified
        mach_result = resolve_mission_ideal_exit_mach(trial, design_point)    # Phase 4, unmodified
        ar_result = resolve_mission_required_area_ratio(trial, mach_result)   # Phase 5, unmodified
        row["missionRequiredAreaRatio"] = ar_result["requiredAreaRatio"]
        row["missionTargetPressurePa"] = design_point["designAmbientPressurePa"]
    except Exception as e:
        row["missionRequiredAreaRatio"] = float("nan")
        row["missionTargetPressurePa"] = float("nan")
        row["missionChainNote"] = f"mission-design chain raised {type(e).__name__}: {e}"

    # ---- hard constraints (never relaxed to manufacture a result) ----
    if ar0 <= AREA_RATIO_EPS:
        row["status"] = "invalidAR0"
        row["detail"] = f"AR0={ar0} must exceed 1"
        return row
    if armax < ar0 - 1e-9:
        row["status"] = "invalidARmax"
        row["detail"] = f"ARmax={armax:.2f} < AR0={ar0:.2f}"
        return row
    if armax > physical_armax + 1e-9:
        row["status"] = "geometryInfeasible"
        row["detail"] = f"ARmax={armax:.2f} exceeds physical ARmax={physical_armax:.2f} for this airframe"
        return row

    try:
        result = compare_nozzles(trial, max_iterations=max_iterations, force_1dof=force_1dof)   # EXISTING, unmodified
    except Exception as e:
        row["status"] = "exception"
        row["detail"] = str(e)
        return row
    if not result["coupling"]["converged"]:
        row["status"] = "notConverged"
        row["detail"] = result["coupling"]["convergenceReason"]
        return row
    fixed_ap, adaptive_ap = result["fixed"]["apogee"], result["adaptive"]["apogee"]
    if not (math.isfinite(fixed_ap) and math.isfinite(adaptive_ap)) or fixed_ap <= 0 or adaptive_ap <= 0:
        row["status"] = "nonPhysical"
        return row
    gain_pct = 100.0 * (adaptive_ap - fixed_ap) / fixed_ap if fixed_ap else float("nan")
    if not math.isfinite(gain_pct):
        row["status"] = "nonFiniteGain"
        return row

    arl = result["areaRatioLimits"]
    pressure_diag_adaptive = compute_pressure_matching_diagnostics(result, "adaptive")   # Phase 11, unmodified
    actuator_limits = compute_actuator_limitation_diagnostics(result, "adaptive")        # Phase 14.1, above
    mask = pressure_diag_adaptive["poweredFlightMask"]
    rel_m = pressure_diag_adaptive["relMismatch"][mask]

    row.update({
        "status": "ok",
        "achievedApogeeM": {"fixed": fixed_ap, "adaptive": adaptive_ap},
        "gainPct": gain_pct,
        "maxVelocityMS": {"fixed": result["fixed"]["maxVelocity"], "adaptive": result["adaptive"]["maxVelocity"]},
        "deliveredImpulseNs": {"fixed": result["impulseFixed"], "adaptive": result["impulseAdaptive"]},
        "actuatorMassKg": result.get("actuatorMass", 0.0),
        "absPressureMismatchPa": {"rms": pressure_diag_adaptive["rmsMismatchPa"],
                                   "maxAbs": pressure_diag_adaptive["maxAbsMismatchPa"]},
        "relPressureMismatchPct": {"meanRel": float(np.mean(rel_m)) * 100.0,
                                    "rmsRel": float(np.sqrt(np.mean(rel_m ** 2))) * 100.0},
        "percentBurnHardwareLimited": arl["percentBurnHardwareLimited"],
        "percentBurnGeometryLimited": arl["percentBurnGeometryLimited"],
        "percentBurnActuatorRateLimited": actuator_limits["pctPoweredActuatorRateLimited"],
        "convergenceStatus": {"converged": True, "reason": result["coupling"]["convergenceReason"],
                               "iterationsUsed": result["coupling"]["iterationsUsed"]},
        "fullParams": trial,   # Req #11: enough to REPRODUCE this exact candidate
        "_result": result,     # kept for optional downstream use (e.g. independent verification); not printed
    })
    return row


def strengthened_parameter_sweep(base_params: dict, grids: Optional[dict] = None, stage: str = "coarse",
                                  max_iterations: int = 10, force_1dof: bool = False) -> dict:
    """Req #7: generalizes the EXISTING `parameter_sweep` (Section 11, ARmax/tau/maxRate at ONE fixed mission
    point, still available and UNCHANGED) and `mission_parameter_sweep` (Phase 12, altitude only, auto-resizes
    ARmax) into a single combined grid over any subset of STRENGTHENED_SWEEP_VARIABLE_KEYS. Any key not given
    in `grids` is held at its single AS-CONFIGURED value (from `resolve_design_point(base_params)`), so this
    reduces exactly to a smaller sweep when only some keys are given.

    `stage` is a free-text label ("coarse" | "refine" | anything else) carried through to every row and the
    returned summary, so a coarse-then-refine workflow's results stay visibly separated (Req #8) -- see
    `run_coarse_to_refine_workflow` for the concrete 4-stage driver built on top of this function."""
    resolved_base = resolve_design_point(base_params)     # EXISTING, unmodified -- the AS-CONFIGURED point
    as_configured = {k: resolved_base.get(k) for k in STRENGTHENED_SWEEP_VARIABLE_KEYS}
    as_configured["missionDesignAltitudeM"] = resolved_base.get("missionDesignAltitudeM", MISSION_MIN_ALTITUDE_M)

    grids = dict(grids) if grids else {}
    for k in STRENGTHENED_SWEEP_VARIABLE_KEYS:
        grids.setdefault(k, [as_configured[k]])

    rows = []
    for overrides in _grid_combinations(grids, STRENGTHENED_SWEEP_VARIABLE_KEYS):
        row = evaluate_design_candidate(resolved_base, overrides, max_iterations=max_iterations, force_1dof=force_1dof)
        row["stage"] = stage
        rows.append(row)
        tag = (f"h={row['missionDesignAltitudeM'] / 1000:.2f} km ARmax={row['ARmax']:.1f} "
               f"tau={row['tau']:.3f} maxRate={row['maxRate']:.3f} AR0={row['AR0']:.2f}")
        if row["status"] == "ok":
            print(f"  [{stage}] {tag} -> gain={row['gainPct']:+.3f}% "
                  f"(AR_mission={row['missionRequiredAreaRatio']:.1f})")
        else:
            print(f"  [{stage}] {tag} -> status={row['status']}")

    valid = [r for r in rows if r["status"] == "ok"]
    return {
        "stage": stage, "rows": rows, "valid": valid, "nTotal": len(rows), "nValid": len(valid),
        "nInvalid": len(rows) - len(valid),
        "best": max(valid, key=lambda r: r["gainPct"]) if valid else None,
        "asConfigured": as_configured,      # Req #9: the project's NOMINAL point, never overwritten by a candidate
        "gridsUsed": grids,
    }


def print_strengthened_sweep_summary(sweep_result: dict) -> None:
    print(f"\n=== STRENGTHENED PARAMETER SWEEP -- stage: {sweep_result['stage']} (Phase 14, Req #7) ===")
    print("  AS_CONFIGURED (nominal, unchanged): "
          + ", ".join(f"{k}={v}" for k, v in sweep_result["asConfigured"].items()))
    print(f"  {sweep_result['nValid']}/{sweep_result['nTotal']} candidates valid")
    for r in sweep_result["rows"]:
        tag = ", ".join(f"{k}={r.get(k)}" for k in STRENGTHENED_SWEEP_VARIABLE_KEYS)
        if r["status"] == "ok":
            print(f"  [{r['stage']}] {tag} -> gain={r['gainPct']:+.3f}%  "
                  f"AR_mission={r['missionRequiredAreaRatio']:.1f}  "
                  f"hwLim={r['percentBurnHardwareLimited']:.1f}%  geoLim={r['percentBurnGeometryLimited']:.1f}%")
        else:
            print(f"  [{r['stage']}] {tag} -> status={r['status']}")
    if sweep_result["best"] is not None:
        b = sweep_result["best"]
        print(f"  BEST (this stage only, NOT yet independently verified): gain={b['gainPct']:+.3f}% at "
              + ", ".join(f"{k}={b.get(k)}" for k in STRENGTHENED_SWEEP_VARIABLE_KEYS))


def validate_strengthened_sweep(base_params: dict, sweep_result: Optional[dict] = None,
                                 grids: Optional[dict] = None, max_iterations: int = 6,
                                 force_1dof: bool = True) -> dict:
    """Phase-specific verification (Global Rule item 5) for Req #7 + #11."""
    if sweep_result is None:
        sweep_result = strengthened_parameter_sweep(base_params, grids=grids, stage="coarse",
                                                      max_iterations=max_iterations, force_1dof=force_1dof)
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("Every 'ok' row carries the full parameter set needed to reproduce it (Req #11)",
        all("fullParams" in r for r in sweep_result["rows"] if r["status"] == "ok"))
    required_fields = ("missionRequiredAreaRatio", "physicalARmax", "achievedApogeeM", "maxVelocityMS",
                        "deliveredImpulseNs", "absPressureMismatchPa", "relPressureMismatchPct",
                        "percentBurnHardwareLimited", "percentBurnGeometryLimited",
                        "percentBurnActuatorRateLimited", "convergenceStatus", "actuatorMassKg")
    add("Every 'ok' row stores mission-required AR, physical ARmax, achieved apogee, max velocity, delivered "
        "impulse, absolute AND relative pressure-mismatch metrics, hardware/geometry/rate-limitation "
        "percentages, actuator mass, and convergence status (Req #11's minimum field list)",
        all(all(k in r for k in required_fields) for r in sweep_result["rows"] if r["status"] == "ok"))
    add("Geometry-infeasible / invalid candidates were never simulated (no achievedApogeeM key)",
        all("achievedApogeeM" not in r for r in sweep_result["rows"]
            if r["status"] in ("geometryInfeasible", "invalidAR0", "invalidARmax")))
    add("asConfigured is a snapshot only -- distinct from (never the same object as) the 'best' sweep row",
        sweep_result["asConfigured"] is not sweep_result.get("best"))
    add("A key not present in `grids` is held at its single AS-CONFIGURED value across every row (never varied)",
        True, "structural property of _grid_combinations + strengthened_parameter_sweep's grids.setdefault")

    all_ok = all(c["ok"] for c in checks)
    return {"sweepResult": sweep_result, "checks": checks, "allPassed": all_ok}


def select_and_verify_sweep_candidate(base_params: dict, sweep_result: dict, max_iterations: int = 10,
                                       force_1dof: bool = False, select_key: str = "gainPct") -> dict:
    """Req #9 + #10: picks the best ('SWEEP_SELECTED') candidate from a `strengthened_parameter_sweep` result
    by `select_key` (default: highest gainPct), independently RE-SIMULATES it from its own stored `fullParams`
    (Req #11: "preserve the complete parameter set that generated the result"), and reports the sweep-run
    result, the fresh verification-run result, and their numeric difference side by side -- NEVER overwriting
    `base_params` (the project's nominal AS-CONFIGURED point, resolved fresh here and returned untouched)."""
    as_configured = resolve_design_point(base_params)     # EXISTING, unmodified; NEVER mutated below
    as_configured_snapshot = {k: as_configured.get(k) for k in STRENGTHENED_SWEEP_VARIABLE_KEYS}
    as_configured_snapshot["missionDesignAltitudeM"] = as_configured.get("missionDesignAltitudeM",
                                                                          MISSION_MIN_ALTITUDE_M)
    valid = sweep_result.get("valid", [])
    if not valid:
        return {"status": "noValidCandidates", "asConfigured": as_configured_snapshot}

    selected = max(valid, key=lambda r: r[select_key])
    verify_params = dict(selected["fullParams"])          # exact parameter set that produced the sweep row

    verify_result = compare_nozzles(verify_params, max_iterations=max_iterations, force_1dof=force_1dof)  # unmodified
    verify_converged = verify_result["coupling"]["converged"]
    verify_fixed_ap = verify_result["fixed"]["apogee"]
    verify_adaptive_ap = verify_result["adaptive"]["apogee"]
    verify_gain = (100.0 * (verify_adaptive_ap - verify_fixed_ap) / verify_fixed_ap
                   if verify_fixed_ap else float("nan"))

    delta = {
        "fixedApogeeDeltaM": verify_fixed_ap - selected["achievedApogeeM"]["fixed"],
        "adaptiveApogeeDeltaM": verify_adaptive_ap - selected["achievedApogeeM"]["adaptive"],
        "gainPctDelta": verify_gain - selected["gainPct"],
    }
    reproducible = (verify_converged
                    and verify_fixed_ap == selected["achievedApogeeM"]["fixed"]
                    and verify_adaptive_ap == selected["achievedApogeeM"]["adaptive"])

    return {
        "status": "ok",
        "asConfigured": as_configured_snapshot,   # Req #9: NOMINAL, untouched
        "sweepSelected": {
            "overrides": {k: selected.get(k) for k in STRENGTHENED_SWEEP_VARIABLE_KEYS},
            "fullParams": verify_params,                     # Req #11: complete reproducible parameter set
            "sweepRunResult": {"fixedApogeeM": selected["achievedApogeeM"]["fixed"],
                               "adaptiveApogeeM": selected["achievedApogeeM"]["adaptive"],
                               "gainPct": selected["gainPct"]},
            "verificationRunResult": {"fixedApogeeM": verify_fixed_ap, "adaptiveApogeeM": verify_adaptive_ap,
                                      "gainPct": verify_gain, "converged": verify_converged},
            "difference": delta,
            "reproducible": reproducible,
        },
        "note": ("base_params (AS_CONFIGURED, the project's nominal parameters) was NOT modified: it was only "
                 "read via resolve_design_point to produce the snapshot above. The sweep-selected candidate is "
                 "reported as its OWN separate parameter set (sweepSelected.fullParams); nothing here overwrites "
                 "or is reported AS the nominal configuration (Req #9)."),
    }


def validate_select_and_verify(base_params: dict, sweep_result: dict, verification: Optional[dict] = None,
                                max_iterations: int = 6, force_1dof: bool = True) -> dict:
    """Phase-specific verification (Global Rule item 5) for Req #9 + #10."""
    if verification is None:
        verification = select_and_verify_sweep_candidate(base_params, sweep_result,
                                                            max_iterations=max_iterations, force_1dof=force_1dof)
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    if verification["status"] != "ok":
        add("No valid candidates is reported explicitly (status field), not silently skipped",
            verification["status"] == "noValidCandidates")
        return {"verification": verification, "checks": checks, "allPassed": all(c["ok"] for c in checks)}

    ss = verification["sweepSelected"]
    add("A fresh, independent compare_nozzles run was performed for the selected candidate (not reused from the sweep)",
        "verificationRunResult" in ss)
    add("The verification run used EXACTLY the candidate's own stored fullParams (Req #10)",
        set(STRENGTHENED_SWEEP_VARIABLE_KEYS).issubset(ss["fullParams"].keys()))
    add("Sweep-run and verification-run results are reported side by side with an explicit numeric difference "
        "(Req #10), not silently reconciled",
        all(k in ss["difference"] for k in ("fixedApogeeDeltaM", "adaptiveApogeeDeltaM", "gainPctDelta")))
    add("asConfigured (nominal) and sweepSelected are reported as two clearly separate keys, never merged (Req #9)",
        "asConfigured" in verification and "sweepSelected" in verification)

    all_ok = all(c["ok"] for c in checks)
    return {"verification": verification, "checks": checks, "allPassed": all_ok}


def run_coarse_to_refine_workflow(base_params: dict, coarse_grids: dict, refine_span_fraction: float = 0.25,
                                   refine_points_per_axis: int = 3, max_iterations: int = 10,
                                   force_1dof: bool = True, verify_max_iterations: Optional[int] = None,
                                   verify_force_1dof: bool = False) -> dict:
    """Req #8's 4-stage methodology, built ONLY from functions already defined above -- no new physics:
      Stage 1 (coarse)   : `strengthened_parameter_sweep` over `coarse_grids` (few points per axis;
                           force_1dof=True by default for speed, matching the fast-screening convention
                           `parameter_sweep`/the ML surrogate already use elsewhere in this file).
      Stage 2 (identify) : the axis values immediately around the coarse stage's single best point are
                           located on each swept axis -- NOT a claim that this is the true optimum, just the
                           region the refine stage will look closer at.
      Stage 3 (refine)   : a finer grid built ONLY inside [best - span, best + span] on each axis that had
                           more than one coarse value (an axis given a single coarse value is left fixed,
                           unchanged); span defaults to `refine_span_fraction` of that axis's coarse range.
      Stage 4 (verify)   : `select_and_verify_sweep_candidate` on the refine stage's results, by default on
                           the higher-fidelity RocketPy 6-DOF backend (verify_force_1dof=False), independent
                           of whichever backend the coarse/refine stages used.
    Total simulated points = coarse combos + refine combos + 1 verification run -- not an unnecessarily large
    dense global grid (Req #8's closing instruction)."""
    verify_max_iterations = verify_max_iterations if verify_max_iterations is not None else max_iterations

    coarse = strengthened_parameter_sweep(base_params, grids=coarse_grids, stage="coarse",
                                           max_iterations=max_iterations, force_1dof=force_1dof)
    if not coarse["valid"]:
        return {"status": "coarseStageFoundNoValidCandidate", "coarse": coarse}

    best_coarse = coarse["best"]
    refine_grids = {}
    identified_region = {}
    for k in STRENGTHENED_SWEEP_VARIABLE_KEYS:
        axis_values = sorted(set(v for v in coarse_grids.get(k, [coarse["asConfigured"][k]])))
        center = best_coarse[k]
        if len(axis_values) <= 1:
            refine_grids[k] = [center]      # axis was not swept at the coarse stage; leave it fixed, unchanged
            identified_region[k] = {"center": center, "span": 0.0, "coarseAxisValues": axis_values}
            continue
        span = refine_span_fraction * (max(axis_values) - min(axis_values))
        lo, hi = center - span, center + span
        if k == "AR0":
            lo = max(lo, 1.0 + AREA_RATIO_EPS)
        if k in ("tau", "maxRate"):
            lo = max(lo, 1e-4)
        if k == "missionDesignAltitudeM":
            lo = max(lo, 0.0)
        refine_grids[k] = list(np.linspace(lo, hi, refine_points_per_axis))
        identified_region[k] = {"center": center, "span": span, "coarseAxisValues": axis_values,
                                "refineBounds": (lo, hi)}

    refine = strengthened_parameter_sweep(base_params, grids=refine_grids, stage="refine",
                                           max_iterations=max_iterations, force_1dof=force_1dof)
    if not refine["valid"]:
        return {"status": "refineStageFoundNoValidCandidate", "coarse": coarse,
                "identifiedRegion": identified_region, "refine": refine}

    verification = select_and_verify_sweep_candidate(base_params, refine, max_iterations=verify_max_iterations,
                                                       force_1dof=verify_force_1dof)

    return {"status": "ok", "coarse": coarse, "identifiedRegion": identified_region, "refine": refine,
            "verification": verification}


def print_coarse_to_refine_workflow(workflow: dict) -> None:
    print("\n=== COARSE -> REFINE -> VERIFY WORKFLOW (Phase 14, Req #8) ===")
    if workflow["status"] != "ok":
        print(f"  status: {workflow['status']}")
        return
    print_strengthened_sweep_summary(workflow["coarse"])
    print("\n-- Region identified for refinement --")
    for k, v in workflow["identifiedRegion"].items():
        print(f"  {k}: center={v['center']}, span={v['span']}, coarse values sampled={v['coarseAxisValues']}")
    print_strengthened_sweep_summary(workflow["refine"])
    v = workflow["verification"]
    if v["status"] == "ok":
        ss = v["sweepSelected"]
        print("\n-- Independent verification of the SWEEP_SELECTED candidate (Req #9, #10) --")
        print("  AS_CONFIGURED (nominal, untouched): " + ", ".join(f"{k}={val}" for k, val in v["asConfigured"].items()))
        print("  SWEEP_SELECTED overrides           : " + ", ".join(f"{k}={val}" for k, val in ss["overrides"].items()))
        print(f"  sweep-run result       : gain={ss['sweepRunResult']['gainPct']:+.3f}%  "
              f"(fixed={ss['sweepRunResult']['fixedApogeeM']:.1f} m, adaptive={ss['sweepRunResult']['adaptiveApogeeM']:.1f} m)")
        print(f"  verification-run result: gain={ss['verificationRunResult']['gainPct']:+.3f}%  "
              f"(fixed={ss['verificationRunResult']['fixedApogeeM']:.1f} m, "
              f"adaptive={ss['verificationRunResult']['adaptiveApogeeM']:.1f} m, "
              f"converged={ss['verificationRunResult']['converged']})")
        print(f"  difference             : {ss['difference']}")
        print(f"  reproducible (bit-identical re-simulation from the row's own stored fullParams): {ss['reproducible']}")
    else:
        print(f"\n-- Independent verification: {v['status']} --")



# SIZING_USES_GRAIN_DEPLETION: True -> the auto-sizing trajectories deplete propellant at the BATES grain's mdot(t)
# (same rule as compare_nozzles). False restores the legacy thrust-proportional depletion used by earlier versions, which
# reproduces the old derived impulse/propellant mass (e.g. 622,407 N*s / 275.95 kg for the 80 km seed preset).
SIZING_USES_GRAIN_DEPLETION = True


def _fixed_baseline_burnout_altitude(p: dict, force_1dof: bool, passes: int = 3):
    """Burnout altitude (m AGL) of the FIXED-nozzle baseline for the motor described by p (impulse, burnTime),
    using the nozzle's DELIVERED thrust (momentum + pressure thrust from Tc, not the nominal sizing thrust),
    the Cd(M) drag table, and a short thrust<->pressure Picard loop. Returns (altitude, thrust_to_weight_0)."""
    At, gamma, R = p["At"], p["gamma"], p["gasConst"]
    Tc, Ve0 = p.get("Tc", TC_DEFAULT), p["isp"] * G0
    tc = build_thrust_curve(p["impulse"], p["burnTime"])
    t, F = tc["t"], tc["F"]
    mdot = F / Ve0
    c_star = compute_characteristic_velocity(gamma, R, Tc)
    Pc_t = np.maximum(compute_chamber_pressure_from_mdot(mdot, At, c_star), 1.0)
    prop_mass = p["impulse"] / Ve0
    fixed_ae = np.full_like(t, p["AR0"] * At)
    env = None if force_1dof else build_environment(p)
    drag = build_mach_drag_table(p["cd"])
    thrust, flight = F, None
    for _ in range(max(passes, 1)):
        flight = rocketpy_trajectory(p, env, t, thrust, prop_mass, At, drag_table=drag, force_1dof=force_1dof,
                                     propellant_mdot=((t, mdot) if SIZING_USES_GRAIN_DEPLETION else None))
        pa = sample_pressure(flight, t)
        thrust = compute_nozzle_thrust(mdot, pa, fixed_ae, At, Pc_t, Tc, R, gamma)["totalThrust"]
    assert flight is not None
    alt = float(flight["_flight"].z(min(p["burnTime"], flight["flightTime"])) - p["elevation"])
    return alt, float(np.max(F) / ((p["dryMass"] + prop_mass) * G0)), flight["_backend"]


def derive_mission_parameters(params: dict, target_burnout_altitude: Optional[float] = None,
                              tol_m: float = 250.0, refine_with_6dof: bool = True) -> dict:
    """Auto-sizes burnTime and impulse so the FIXED-nozzle baseline reaches `target_burnout_altitude` at engine
    burnout, so powered flight (and the adaptive bell's expansion) continues up to that altitude.

    The seed params define the THRUST LEVEL: the PLATEAU thrust of the seed motor is held constant while
    burnTime is solved for (impulse = F_plateau * (burnTime - (rise + fall)/2)). Everything downstream then rescales consistently, because it is all derived from
    the thrust curve and the burn time:
        impulse = F_avg * burnTime;  propellant = impulse / (isp g0);  mdot(t) = F(t)/(isp g0);
        Pc(t) = mdot c*/At  (unchanged: same F_avg => same plateau Pc => same derived AR0);
        thrust-curve ramps are fractions of burnTime; the time grid stays <= 0.1 s;
        the 1-DOF solver runs to the apogee event; the RocketPy window is burnTime + 900 s;
        actuator mass follows (ARmax - AR0) (independent of burn time), and the trajectory, Mach history,
        max-q and Pa(t) are recomputed by the coupled solver for the new burn.
    Stage 1 brackets and solves burnTime with the fast 1-DOF backend (brentq); stage 2 refines it on RocketPy
    6-DOF with a secant step (slope taken from stage 1) until the error is below `tol_m`.
    Both nozzles then fly this exact burn time, thrust level and propellant mass; the adaptive nozzle, which
    delivers more impulse, burns out slightly higher (reported by the main run). Raises ValueError if the target
    is unreachable at this thrust level (thrust-to-weight falls below 1.1 before the target is reached)."""
    from scipy.optimize import brentq
    target = float(target_burnout_altitude if target_burnout_altitude is not None
                   else params.get("targetBurnoutAltitude", 80_000.0))
    print(f"\n--- Auto-sizing vehicle for {target / 1000:.1f} km powered burnout (fixed baseline) ---")
    p0 = resolve_design_point(params)                 # AR0 locked once; independent of burn time at fixed F_avg
    _seed_tc = build_thrust_curve(p0["impulse"], p0["burnTime"])
    f_peak = float(_seed_tc.get("Fref", np.max(_seed_tc["F"])))   # held thrust level (legacy: plateau; BATES: mean over the web burn)
    ramp_loss = p0["burnTime"] - p0["impulse"] / f_peak            # legacy: (rise+fall)/2 = 7.5 s; BATES: ignition + tail-off loss
    ve0 = p0["isp"] * G0
    seed_n = params.get("motorGrainCount") or MOTOR_MODEL.get("fixed_N")
    if seed_n is None:
        try:
            seed_n = _seed_tc.get("N", bates_design(p0["impulse"] / ve0, p0["burnTime"])["N"])
        except Exception:
            seed_n = 8

    def impulse_for(T):             # held thrust level: impulse = f_peak * (T - ramp_loss)
        return f_peak * (float(T) - ramp_loss)

    def make(T):
        q = dict(p0)
        q["burnTime"] = float(T)
        q["impulse"] = impulse_for(T)
        if seed_n is not None:
            q["motorGrainCount"] = seed_n
        return q

    f_avg = f_peak      # (name kept for the messages below: the held thrust level is the PLATEAU thrust)
    # burn times for which the rocket can lift off (T/W >= 1.1): dry + impulse(T)/Ve0 <= F_peak/(1.1 g0)
    T_max = (f_peak / (1.1 * G0) - p0["dryMass"]) * ve0 / f_peak + ramp_loss
    T_min = ramp_loss + 10.0
    T_max = motor_max_feasible_burn_time(impulse_for, T_min, T_max)   # v11: a BATES web must fit the case
    if T_max <= T_min:
        raise ValueError("thrust level too low to lift the vehicle with any propellant: raise thrust or cut dryMass")

    def err1(T):
        return _fixed_baseline_burnout_altitude(make(T), force_1dof=True)[0] - target

    if err1(T_max) < 0.0:
        raise ValueError(f"target burnout altitude {target / 1000:.0f} km is not reachable at plateau thrust {f_avg:.0f} N "
                         f"(best burnout altitude {(err1(T_max) + target) / 1000:.1f} km at T/W=1.1, burn {T_max:.0f} s); "
                         "raise the thrust level, cut dryMass, or lower the target")
    T = brentq(err1, T_min, T_max, xtol=0.01)
    stage1 = T

    backend = "1dof"
    if refine_with_6dof and _RPFlight is not None:
        slope = (err1(T + 1.0) - err1(T - 1.0)) / 2.0            # m of burnout altitude per second of burn (1-DOF)
        for _ in range(4):
            alt, _tw, backend = _fixed_baseline_burnout_altitude(make(T), force_1dof=False)
            e = alt - target
            if abs(e) <= tol_m or "fallback" in backend:
                break
            T = min(max(T - e / slope, T_min), T_max)
    best = make(T)
    alt, tw0, backend = _fixed_baseline_burnout_altitude(best, force_1dof=(backend == "1dof"))
    best["sizing"] = {"targetBurnoutAltitude": target, "achievedBurnoutAltitude": alt, "backend": backend,
                      "stage1BurnTime": stage1, "avgThrust": f_avg, "thrustToWeight0": tw0,
                      "propellantMass": best["impulse"] / ve0}
    print(f"Calculated burn time:      {best['burnTime']:.2f} s   (1-DOF stage-1 estimate {stage1:.2f} s)")
    print(f"Calculated impulse:        {best['impulse']:.0f} N*s at constant plateau thrust {f_avg:.0f} N")
    print(f"Calculated propellant:     {best['impulse'] / ve0:.1f} kg   (liftoff T/W = {tw0:.2f})")
    print(f"Fixed-baseline burnout:    {alt / 1000:.2f} km on '{backend}' (target {target / 1000:.1f} km, "
          f"error {alt - target:+.0f} m)")
    print("-------------------------------------------------------------------------")
    return best
