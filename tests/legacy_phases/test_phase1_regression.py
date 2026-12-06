"""Regression tests for Phase 1 motor-model corrections:
1. Removal of _BATES_LOCK hidden mutable state.
2. Order-independence of motor evaluations (seed-first vs derived-first, reversed order).
3. Preservation of fixed grain count during burn-time root finding.
4. Numerical fidelity against pre-Phase 1 baseline.
"""
import json
import math
import os
import sys
import numpy as np

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import nozzle_sim_21_v4_evidence as ns


def test_order_independence_seed_and_derived():
    """Verify that evaluating Motor A then Motor B gives identical results to Motor B then Motor A."""
    # Motor A: Primary derived design (impulse=622406.8, burn_time=53.544)
    # Motor B: Seed design (impulse=700000.0, burn_time=60.0)
    p = ns.resolve_design_point(dict(ns.SEA_LEVEL_75KM_PRESET))
    ns.configure_motor_model(p)

    # Sequence 1: A then B
    dA_1 = ns.bates_design(622406.8 / (230.0 * ns.G0), 53.544)
    tcA_1 = ns.build_thrust_curve(622406.8, 53.544)

    dB_1 = ns.bates_design(700000.0 / (230.0 * ns.G0), 60.0)
    tcB_1 = ns.build_thrust_curve(700000.0, 60.0)

    # Sequence 2: B then A
    dB_2 = ns.bates_design(700000.0 / (230.0 * ns.G0), 60.0)
    tcB_2 = ns.build_thrust_curve(700000.0, 60.0)

    dA_2 = ns.bates_design(622406.8 / (230.0 * ns.G0), 53.544)
    tcA_2 = ns.build_thrust_curve(622406.8, 53.544)

    # Verification: Motor A must be identical
    assert dA_1["N"] == dA_2["N"] == 7, f"Motor A grain count changed: {dA_1['N']} vs {dA_2['N']}"
    assert math.isclose(dA_1["L"], dA_2["L"], rel_tol=1e-12)
    assert math.isclose(dA_1["r0"], dA_2["r0"], rel_tol=1e-12)
    assert math.isclose(dA_1["web"], dA_2["web"], rel_tol=1e-12)
    assert math.isclose(tcA_1["Fref"], tcA_2["Fref"], rel_tol=1e-12)
    assert math.isclose(tcA_1["mOutRawKg"], tcA_2["mOutRawKg"], rel_tol=1e-12)

    # Verification: Motor B must be identical
    assert dB_1["N"] == dB_2["N"] == 8, f"Motor B grain count changed: {dB_1['N']} vs {dB_2['N']}"
    assert math.isclose(dB_1["L"], dB_2["L"], rel_tol=1e-12)
    assert math.isclose(dB_1["r0"], dB_2["r0"], rel_tol=1e-12)
    assert math.isclose(dB_1["web"], dB_2["web"], rel_tol=1e-12)
    assert math.isclose(tcB_1["Fref"], tcB_2["Fref"], rel_tol=1e-12)
    assert math.isclose(tcB_1["mOutRawKg"], tcB_2["mOutRawKg"], rel_tol=1e-12)
    print("PASS: test_order_independence_seed_and_derived (Motor A always N=7, Motor B always N=8)")


def test_explicit_parameterization():
    """Verify that motorGrainCount parameter directly pins the grain count without side effects."""
    p = ns.resolve_design_point(dict(ns.SEA_LEVEL_75KM_PRESET))
    
    # Test pinning N=5
    p5 = dict(p); p5["motorGrainCount"] = 5
    ns.configure_motor_model(p5)
    d5 = ns.bates_design(616749.44 / (230.0 * ns.G0), 53.0738)
    assert d5["N"] == 5, f"Expected 5 grains, got {d5['N']}"

    # Test pinning N=7
    p7 = dict(p); p7["motorGrainCount"] = 7
    ns.configure_motor_model(p7)
    d7 = ns.bates_design(622406.8 / (230.0 * ns.G0), 53.544)
    assert d7["N"] == 7, f"Expected 7 grains, got {d7['N']}"

    # Test direct argument to bates_design
    d_direct_6 = ns.bates_design(622406.8 / (230.0 * ns.G0), 53.544, grain_count=6)
    assert d_direct_6["N"] == 6, f"Expected 6 grains, got {d_direct_6['N']}"
    print("PASS: test_explicit_parameterization (N=5, N=7, and direct grain_count=6 all verified)")


def test_root_finding_grain_count_preservation():
    """Verify that derive_mission_parameters fixes grain count during root finding."""
    p = ns.resolve_design_point(dict(ns.SEA_LEVEL_75KM_PRESET))
    p["targetBurnoutAltitude"] = 80_000.0
    ns.configure_nozzle_models(p)

    # Derive mission parameters
    derived = ns.derive_mission_parameters(p, target_burnout_altitude=80_000.0, tol_m=500.0, refine_with_6dof=False)
    assert "motorGrainCount" in derived, "motorGrainCount was not preserved in derived params"
    assert derived["motorGrainCount"] == 8, f"Expected seed grain count 8, got {derived['motorGrainCount']}"
    print(f"PASS: test_root_finding_grain_count_preservation (seed grain count pinned to {derived['motorGrainCount']})")


def test_comparison_with_pre_phase1_baseline():
    """Verify that motor metrics exactly reproduce the pre-Phase 1 baseline."""
    base_file = next((p for p in (os.path.join(HERE, "motor_baseline_pre_phase1.json"), os.path.join(HERE, "outputs", "reports", "motor_baseline_pre_phase1.json"), os.path.join(HERE, "outputs", "data", "motor_baseline_pre_phase1.json")) if os.path.exists(p)), os.path.join(HERE, "outputs", "reports", "motor_baseline_pre_phase1.json"))
    if not os.path.exists(base_file):
        print("SKIP: motor_baseline_pre_phase1.json not found")
        return
    with open(base_file, "r") as f:
        base = json.load(f)

    p = ns.resolve_design_point(dict(ns.SEA_LEVEL_75KM_PRESET))
    ns.configure_motor_model(p)

    # Check unpinned seed
    d_unpinned = ns.bates_design(p["impulse"] / (p["isp"] * ns.G0), p["burnTime"])
    tc_unpinned = ns.build_thrust_curve(p["impulse"], p["burnTime"])
    b_unpinned = base["unpinned_seed"]
    assert d_unpinned["N"] == b_unpinned["N"]
    assert math.isclose(d_unpinned["L"], b_unpinned["L"], rel_tol=1e-12)
    assert math.isclose(d_unpinned["r0"], b_unpinned["r0"], rel_tol=1e-12)
    assert math.isclose(d_unpinned["web"], b_unpinned["web"], rel_tol=1e-12)
    assert math.isclose(tc_unpinned["Fref"], b_unpinned["Fref"], rel_tol=1e-12)
    assert math.isclose(tc_unpinned["mOutRawKg"], b_unpinned["mOutRawKg"], rel_tol=1e-12)

    # Check pinned 7
    p7 = dict(p); p7["motorGrainCount"] = 7
    ns.configure_motor_model(p7)
    d7 = ns.bates_design(622406.8 / (230.0 * ns.G0), 53.544)
    tc7 = ns.build_thrust_curve(622406.8, 53.544)
    b7 = base["pinned_7"]
    assert d7["N"] == b7["N"]
    assert math.isclose(d7["L"], b7["L"], rel_tol=1e-12)
    assert math.isclose(d7["r0"], b7["r0"], rel_tol=1e-12)
    assert math.isclose(d7["web"], b7["web"], rel_tol=1e-12)
    assert math.isclose(tc7["Fref"], b7["Fref"], rel_tol=1e-12)
    assert math.isclose(tc7["mOutRawKg"], b7["mOutRawKg"], rel_tol=1e-12)

    # Check pinned 5
    p5 = dict(p); p5["motorGrainCount"] = 5
    ns.configure_motor_model(p5)
    d5 = ns.bates_design(616749.44 / (230.0 * ns.G0), 53.0738)
    tc5 = ns.build_thrust_curve(616749.44, 53.0738)
    b5 = base["pinned_5"]
    assert d5["N"] == b5["N"]
    assert math.isclose(d5["L"], b5["L"], rel_tol=1e-12)
    assert math.isclose(d5["r0"], b5["r0"], rel_tol=1e-12)
    assert math.isclose(d5["web"], b5["web"], rel_tol=1e-12)
    assert math.isclose(tc5["Fref"], b5["Fref"], rel_tol=1e-12)
    assert math.isclose(tc5["mOutRawKg"], b5["mOutRawKg"], rel_tol=1e-12)

    print("PASS: test_comparison_with_pre_phase1_baseline (exact 1e-12 match across all motor metrics)")


if __name__ == "__main__":
    print("=== Running Phase 1 Regression Tests ===")
    test_order_independence_seed_and_derived()
    test_explicit_parameterization()
    test_root_finding_grain_count_preservation()
    test_comparison_with_pre_phase1_baseline()
    print("=== All Phase 1 Regression Tests Passed ===")
