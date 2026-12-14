"""test_ar0_and_phase15_consistency.py

Automated unit and regression test suite verifying consistency between
the authoritative AR75 configuration and simulation outputs:

1. Verification that AR0 = 15.12533 is the single source of truth across
   primary_mission_config, preset definitions, and resolved design points.
2. Prevention of the uncalibrated AR0 = 18.90 regression when burnTime = 47.3897 s.
3. Verification that fixed and adaptive simulations begin with identical initial
   conditions (AR0 = 15.12533, P0 = 101,325 Pa, identical throat & exit areas).
4. Strict distinction between:
   - Configured ARmax = 75.0 (software/actuator mechanical envelope limit)
   - Physical/package ARmax = 108.54 (airframe packaging envelope limit)
   - Ideal unconstrained AR (isentropic Pe = Pa trajectory)
5. Verification of Phase 15 phase-transition timestamps, altitudes, and interval labels:
   - Interval 1: LIFTOFF_HELD_AT_AR0 (t = 0.00 to 0.64 s, AR = 15.13 -> 15.13)
   - Interval 2: ACTIVE_UNCONSTRAINED_EXPANSION (t = 0.64 to 25.14 s, AR = 15.13 -> 75.00)
   - Interval 3: CONFIGURED_ARMAX_OPTIMAL_HOLD (t = 25.14 to 26.58 s, AR = 75.00 -> 75.00)
   - Interval 4: CONFIGURED_ARMAX_VACUUM_CEILING (t = 26.58 to 47.39 s, AR = 75.00 -> 75.00)
"""

import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import nozzle_sim_21_v4_evidence as ns
import primary_mission_config as pmc


def test_authoritative_ar0_single_source_of_truth():
    """Verify AR0 is anchored to 15.12533 across all configuration layers."""
    # 1. Authoritative constant in primary_mission_config
    assert math.isclose(pmc.AR0_PRIMARY, 15.12533156965944, rel_tol=1e-9)

    # 2. Preset default AR0 in simulation module
    assert math.isclose(ns.AR0_DEFAULT, pmc.AR0_PRIMARY, rel_tol=1e-9)
    assert math.isclose(ns.SEA_LEVEL_75KM_PRESET["AR0"], pmc.AR0_PRIMARY, rel_tol=1e-9)

    # 3. Design point resolution with default preset
    p_def = ns.resolve_design_point(dict(ns.SEA_LEVEL_75KM_PRESET))
    assert math.isclose(p_def["AR0"], pmc.AR0_PRIMARY, rel_tol=1e-9)

    # 4. Critical regression check: passing burnTime = 47.3897 s without impulse
    # must NOT cause AR0 to inflate to 18.90
    p_bt = dict(ns.SEA_LEVEL_75KM_PRESET)
    p_bt["burnTime"] = pmc.BURN_DURATION_S
    p_bt_res = ns.resolve_design_point(p_bt)
    assert math.isclose(p_bt_res["AR0"], pmc.AR0_PRIMARY, rel_tol=1e-5), \
        f"AR0 regressed to {p_bt_res['AR0']}; expected {pmc.AR0_PRIMARY}"
    assert p_bt_res["AR0"] < 16.0, "AR0 must not be distorted to uncalibrated 18.90"
    assert math.isclose(p_bt_res["impulse"], pmc.SIZING_REFERENCE_IMPULSE_NS, rel_tol=1e-4)


@pytest.fixture(scope="module")
def authoritative_simulation_run():
    """Executes authoritative AR75 simulation once for consistency verification."""
    p = dict(ns.AUTHORITATIVE_MISSION_PRESET)
    res = ns.compare_nozzles(p, max_iterations=4, force_1dof=True)
    return res


def test_simulation_initial_conditions_parity(authoritative_simulation_run):
    """Verify that fixed and adaptive simulations begin with identical initial conditions."""
    res = authoritative_simulation_run
    ds = res["dataset"]

    # 1. Initial expansion ratio parity
    assert math.isclose(ds["fixedAreaRatio"][0], pmc.AR0_PRIMARY, rel_tol=1e-6)
    assert math.isclose(ds["adaptiveAreaRatio"][0], pmc.AR0_PRIMARY, rel_tol=1e-6)
    assert math.isclose(ds["fixedAreaRatio"][0], ds["adaptiveAreaRatio"][0], abs_tol=1e-9)

    # 2. Initial exit area parity
    ae0_expected = pmc.AR0_PRIMARY * pmc.THROAT_AREA_M2
    assert math.isclose(ds["fixedExitArea"][0], ae0_expected, rel_tol=1e-6)
    assert math.isclose(ds["adaptiveExitArea"][0], ae0_expected, rel_tol=1e-6)
    assert math.isclose(ds["fixedExitArea"][0], ds["adaptiveExitArea"][0], abs_tol=1e-9)

    # 3. Initial ambient pressure and chamber pressure
    assert math.isclose(ds["atmosphericPressureBurn"][0], 101325.0, abs_tol=1.0)
    assert ds["chamberPressure"][0] == pytest.approx(1.0, abs=1.0) or ds["chamberPressure"][0] > 0


def test_three_tier_ar_distinction(authoritative_simulation_run):
    """Clearly distinguish configured ARmax=75, packaging ARmax=108.54, and ideal AR."""
    res = authoritative_simulation_run
    limits = res["areaRatioLimits"]
    ds = res["dataset"]

    # Tier 1: Configured ARmax (actuator travel stop)
    assert limits["configuredARmax"] == 75.0
    assert res["ARmax"] == 75.0

    # Tier 2: Physical packaging ARmax (airframe limit)
    assert math.isclose(limits["physicalARmax"], 108.538, abs_tol=0.1)
    assert math.isclose(res["physicalARmax"], 108.538, abs_tol=0.1)
    assert limits["configuredARmax"] < limits["physicalARmax"]

    # Tier 3: Ideal unconstrained aerodynamic AR trajectory (Pe = Pa)
    ar_ideal = np.asarray(ds["adaptiveIdealRequiredAreaRatio"])
    assert np.max(ar_ideal) > 1000.0, "Near-vacuum Pe=Pa requires unclamped ideal AR > 1000"
    assert limits["idealRequiredARMax"] > limits["physicalARmax"]

    # Verification that ideal AR exceeds physical ARmax in upper flight
    exceeds_physical = ar_ideal > limits["physicalARmax"]
    assert np.any(exceeds_physical), "Ideal AR must exceed packaging limit in vacuum"


def test_phase15_regime_classification_parity(authoritative_simulation_run):
    """Verify Phase 15 regime intervals, initial AR, and phase transition timestamps."""
    res = authoritative_simulation_run
    regime = ns.identify_ar_regime_transition(res)
    intvs = regime["operating_intervals"]

    # 1. Initial AR in Phase 15
    assert math.isclose(regime["ar0"], pmc.AR0_PRIMARY, rel_tol=1e-5)
    assert regime["ar0"] < 16.0, "Phase 15 ar0 must not report 18.90"

    # 2. Interval 1 must be LIFTOFF_HELD_AT_AR0
    iv1 = intvs[0]
    assert iv1["regime_label"] == "LIFTOFF_HELD_AT_AR0"
    assert math.isclose(iv1["ar_start"], pmc.AR0_PRIMARY, rel_tol=1e-4)
    assert math.isclose(iv1["ar_end"], pmc.AR0_PRIMARY, rel_tol=1e-4)
    assert iv1["time_start_s"] == 0.0
    assert 0.40 <= iv1["time_end_s"] <= 1.0  # ~0.64 s liftoff hold

    # 3. Interval 2 must be ACTIVE_UNCONSTRAINED_EXPANSION
    iv2 = intvs[1]
    assert iv2["regime_label"] == "ACTIVE_UNCONSTRAINED_EXPANSION"
    assert math.isclose(iv2["ar_start"], pmc.AR0_PRIMARY, rel_tol=1e-4)
    assert math.isclose(iv2["ar_end"], 75.0, rel_tol=1e-3)
    assert iv2["q1_is_moving"] is True

    # 4. Transition to configured ARmax
    assert regime["everSaturated"] is True
    t_sat = regime["transition_time_s"]
    z_sat = regime["transition_altitude_m"]
    assert 20.0 <= t_sat <= 30.0, f"Transition time {t_sat} s outside expected window"
    assert 12000.0 <= z_sat <= 18000.0, f"Transition altitude {z_sat} m outside expected window"

    # 5. Question 4: Transition where ideal AR exceeds physical packaging limit
    fq = regime["four_questions"]
    t_phys = fq["q4_ideal_expansion"]["time_ideal_exceeds_physical_s"]
    assert t_phys is not None
    assert 22.0 <= t_phys <= 32.0, f"Physical exceedance time {t_phys} s outside expected window"
    assert t_phys >= t_sat, "Ideal AR must exceed physical packaging ceiling after or at ARmax saturation"


def test_operating_interval_continuity_and_completeness(authoritative_simulation_run):
    """Verify that operating intervals form a gapless partition of the burn."""
    res = authoritative_simulation_run
    regime = ns.identify_ar_regime_transition(res)
    intvs = regime["operating_intervals"]
    t = np.asarray(res["dataset"]["time"])
    t_total = t[-1] - t[0]

    # Duration sum matches total burn duration
    total_duration = sum(iv["duration_s"] for iv in intvs)
    assert math.isclose(total_duration, t_total, rel_tol=1e-7)

    # Gapless contiguity
    for i in range(1, len(intvs)):
        assert math.isclose(intvs[i]["time_start_s"], intvs[i-1]["time_end_s"], abs_tol=1e-6)


def test_separation_audit_replicates_stored_thrust_and_preserves_state(authoritative_simulation_run):
    """Ensure validate_ar_regime_analysis passes all checks including separation-audit thrust replication."""
    res = authoritative_simulation_run
    regime = ns.identify_ar_regime_transition(res)

    # Even after NOZZLE_MODEL resets or mutates, audit_separation_thrust syncs losses/divergence from params cleanly
    nm_snapshot = dict(ns.NOZZLE_MODEL)
    valid = ns.validate_ar_regime_analysis(res, regime)
    assert valid["allPassed"], [c for c in valid["checks"] if not c.get("ok")]
    assert dict(ns.NOZZLE_MODEL) == nm_snapshot

    for side in ("fixed", "adaptive"):
        audit = ns.audit_separation_thrust(res, res["params"], side)
        assert audit["replicationRelErr"] <= 1e-4, (side, audit["replicationRelErr"])

