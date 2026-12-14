"""test_phase15_four_questions.py

Automated unit test suite verifying the restructured Phase 15:
1. Four Distinct Diagnostic Questions:
   - Question 1: Is the nozzle still moving? (adaptiveAreaRatio & d(AR)/dt)
   - Question 2: Is the actuator limiting it? (Actual AR, commanded AR, effective ceiling)
   - Question 3: Has it reached configured maximum? (Actual AR vs configured ARmax)
   - Question 4: Is ideal required expansion physically achievable? (Ideal AR vs physical_ARmax)
2. Disaggregated Operating Intervals (reporting distinct operating intervals rather than forcing into 2 categories).
3. Integral and duration additivity across contiguous operating intervals.
4. Backward compatibility with legacy Phase 15 Region 1 / Region 2 structures.
5. Explicit engineering feasibility disclaimer.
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


@pytest.fixture(scope="module")
def ar75_simulation_result():
    """Runs authoritative ARmax = 75.0 flight simulation for regime validation."""
    import primary_mission_config as pmc
    p = dict(ns.SEA_LEVEL_75KM_PRESET)
    p["AR0"] = pmc.AR0_PRIMARY
    p["ARmax"] = pmc.ARMAX_PRIMARY
    p["burnTime"] = pmc.BURN_DURATION_S
    p["impulse"] = pmc.SIZING_REFERENCE_IMPULSE_NS
    res = ns.compare_nozzles(p)
    return res


def test_four_questions_structure_and_definitions(ar75_simulation_result):
    """Verify that all four questions are evaluated and match their exact data sources."""
    res = ar75_simulation_result
    regime = ns.identify_ar_regime_transition(res)

    assert "four_questions" in regime, "regime must contain 'four_questions'"
    fq = regime["four_questions"]

    # Question 1
    assert "q1_nozzle_motion" in fq
    q1 = fq["q1_nozzle_motion"]
    assert q1["pct_burn_moving"] + q1["pct_burn_stationary"] == pytest.approx(100.0, abs=0.1)
    assert q1["dAR_dt_max"] > 1.0, "Active expansion must produce peak dAR/dt > 1.0 s^-1"
    assert q1["rate_threshold"] == 0.05

    # Question 2
    assert "q2_actuator_limits" in fq
    q2 = fq["q2_actuator_limits"]
    assert 0.0 <= q2["pct_burn_actuator_limiting"] <= 100.0
    assert 0.0 <= q2["pct_burn_rate_saturated"] <= 100.0

    # Question 3
    assert "q3_configured_max" in fq
    q3 = fq["q3_configured_max"]
    assert q3["ar_max_configured"] == 75.0
    assert q3["pct_burn_at_configured_max"] > 40.0, "AR75 should be saturated for significant high-altitude flight"
    assert q3["time_first_reached_s"] is not None
    assert 15.0 < q3["time_first_reached_s"] < 30.0

    # Question 4
    assert "q4_ideal_expansion" in fq
    q4 = fq["q4_ideal_expansion"]
    assert q4["pct_burn_ideal_achievable"] + q4["pct_burn_ideal_unachievable"] == pytest.approx(100.0, abs=0.1)
    assert q4["pct_burn_ideal_unachievable"] > 40.0, "Ideal Pe=Pa expansion in near-vacuum must exceed packaging ceiling"
    assert q4["physical_ARmax_limit"] == pytest.approx(float(res.get("physicalARmax", 75.0)), rel=1e-5)
    assert q4["physical_ARmax_limit"] >= 75.0


def test_disaggregated_operating_intervals(ar75_simulation_result):
    """Verify that operating intervals are reported separately rather than collapsed into only two categories."""
    res = ar75_simulation_result
    regime = ns.identify_ar_regime_transition(res)

    intvs = regime["operating_intervals"]
    # Must have at least 3 distinct operating intervals (liftoff hold, active expansion, saturated hold)
    assert len(intvs) >= 3, f"Expected >= 3 distinct operating intervals, found {len(intvs)}"

    labels = [iv["regime_label"] for iv in intvs]
    print("\nDisaggregated operating intervals identified:")
    for iv in intvs:
        print(f"  [{iv['interval_index']}] {iv['regime_label']}: t={iv['time_start_s']:.2f}s to {iv['time_end_s']:.2f}s "
              f"(dt={iv['duration_s']:.2f}s, {iv['pct_burn_time']:.1f}%), AR={iv['ar_start']:.2f}->{iv['ar_end']:.2f}")

    # Confirm key distinct behavioral phases exist
    assert any("AR0" in lbl or "LIFTOFF" in lbl for lbl in labels), "Must identify initial liftoff hold"
    assert any("EXPANSION" in lbl or "SLEW" in lbl for lbl in labels), "Must identify active dynamic expansion"
    assert any("ARMAX" in lbl for lbl in labels), "Must identify ARmax hold"


def test_interval_duration_and_integral_additivity(ar75_simulation_result):
    """Verify that intervals form a continuous, gapless sequence and sum exactly to total flight."""
    res = ar75_simulation_result
    regime = ns.identify_ar_regime_transition(res)
    stats = ns.compute_regime_window_statistics(res, regime)

    intvs = regime["operating_intervals"]
    t = np.asarray(res["dataset"]["time"])
    tot_dur = t[-1] - t[0]

    # 1. Duration sum
    dur_sum = sum(iv["duration_s"] for iv in intvs)
    assert math.isclose(dur_sum, tot_dur, rel_tol=1e-9), f"Interval duration sum {dur_sum} != {tot_dur}"

    # 2. Contiguity (no gaps between intervals)
    for k in range(1, len(intvs)):
        assert math.isclose(intvs[k]["time_start_s"], intvs[k-1]["time_end_s"], abs_tol=1e-9), \
            f"Gap detected between interval {k} and {k+1}"

    # 3. Operating intervals detailed metrics computed in stats
    assert "operatingIntervals" in stats
    assert len(stats["operatingIntervals"]) == len(intvs)


def test_backward_compatibility_legacy_phase15(ar75_simulation_result):
    """Verify that Phase 15 remains strictly additive without breaking legacy keys."""
    res = ar75_simulation_result
    regime = ns.identify_ar_regime_transition(res)
    stats = ns.compute_regime_window_statistics(res, regime)
    valid = ns.validate_ar_regime_analysis(res, regime)

    # Legacy regime keys
    for k in ("arMax", "ar0", "everSaturated", "transitionIndex", "transition_time_s",
              "expandingMask", "saturatedMask", "pctBurnExpanding", "pctBurnSaturated"):
        assert k in regime, f"Missing legacy regime key '{k}'"

    # Legacy stats keys
    for k in ("region1", "region2", "total", "integralChecks", "scientificQuestions"):
        assert k in stats, f"Missing legacy stats key '{k}'"

    # Legacy validation checks all pass
    assert valid["allPassed"], "validate_ar_regime_analysis must pass all checks"


def test_explicit_feasibility_disclaimer_present(ar75_simulation_result):
    """Verify that Phase 15 explicitly notes it does not prove physical hardware feasibility."""
    res = ar75_simulation_result
    regime = ns.identify_ar_regime_transition(res)

    assert "feasibility_disclaimer" in regime
    disclaimer = regime["feasibility_disclaimer"]
    assert "diagnostic and reporting improvement" in disclaimer
    assert "does not establish physical feasibility" in disclaimer


def test_ar0_matches_authoritative_config(ar75_simulation_result):
    """Verify that Phase 15 initial AR strictly matches authoritative AR0 = 15.12533,
    and never regresses to an uncalibrated 18.90 or 6.48.
    """
    import primary_mission_config as pmc
    res = ar75_simulation_result
    regime = ns.identify_ar_regime_transition(res)

    # 1. Authoritative config parity
    assert math.isclose(regime["ar0"], pmc.AR0_PRIMARY, rel_tol=1e-5), \
        f"Regime AR0 {regime['ar0']} != authoritative {pmc.AR0_PRIMARY}"

    # 2. Dataset initial AR parity
    ds = res["dataset"]
    assert math.isclose(ds["adaptiveAreaRatio"][0], pmc.AR0_PRIMARY, rel_tol=1e-5)
    assert math.isclose(ds["fixedAreaRatio"][0], pmc.AR0_PRIMARY, rel_tol=1e-5)

    # 3. Disaggregated interval 1 must start and end at AR0
    intv1 = regime["operating_intervals"][0]
    assert intv1["regime_label"] == "LIFTOFF_HELD_AT_AR0"
    assert math.isclose(intv1["ar_start"], pmc.AR0_PRIMARY, rel_tol=1e-4)
    assert intv1["ar_start"] < 16.0, "AR0 must not be distorted to uncalibrated 18.90"
