"""test_controller_aerodynamics.py

Unit and regression tests for expansion controller saturation behavior,
area ratio hierarchy, dynamic Schmucker separation, and 3D petal step aerodynamics.
"""

import numpy as np
import pytest
import nozzle_sim_21_v4_evidence as ns
import controller_aerodynamics_audit as caa


def test_area_ratio_hierarchy_and_bounds():
    """Verify strict hierarchy between ideal, command, configured ARmax, and actual flown AR."""
    p = ns.resolve_design_point(dict(ns.SEA_LEVEL_75KM_PRESET))
    Pa_test = np.geomspace(101325.0, 100.0, 50)
    Pc_test = np.full_like(Pa_test, 9.5e6)

    res = caa.audit_area_ratio_hierarchy(p, Pa_test, Pc_test)

    assert res["all_passed"]
    assert res["geometry_valid"]
    assert res["bounds_valid"]
    assert res["friction_awareness_valid"]
    assert res["peak_AR_actual"] <= res["ARmax_configured"] + 1e-6
    assert res["ARmax_configured"] <= res["ARmax_physical"] + 1e-6


def test_controller_travel_and_rate_saturation():
    """Verify rate limits are strictly enforced and travel saturation at ARmax is jitter-free."""
    p = ns.resolve_design_point(dict(ns.SEA_LEVEL_75KM_PRESET))
    t_test = np.linspace(0.0, 50.0, 100)
    A_tgt = np.geomspace(p["AR0"] * p["At"], p["ARmax"] * p["At"], 100)

    res = caa.verify_controller_saturation_and_rate_limits(p, t_test, A_tgt)

    assert res["all_passed"] is True
    assert res["rate_limit_respected"] is True
    assert res["travel_saturation_stable"] is True
    assert res["max_observed_rate_m2_s"] <= res["configured_max_rate_m2_s"] + 1e-6


def test_schmucker_separation_against_nasa_benchmarks():
    """Verify Schmucker separation criterion matches empirical Mach-dependent data."""
    res = caa.benchmark_flow_separation_models()

    assert res["benchmark_passed"] is True
    assert res["monotonically_decreasing"] is True
    # At M=2: Schmucker predicts ~0.52
    assert 0.48 < res["M2_ratio"] < 0.56
    # At M=3.5: Schmucker predicts ~0.33
    assert 0.30 < res["M35_ratio"] < 0.36
    # At M=5.0: Schmucker predicts ~0.26
    assert 0.22 < res["M5_ratio"] < 0.28


def test_separation_thrust_capping_in_deep_overexpansion():
    """Verify that separated thrust never exceeds net attached thrust."""
    res = caa.verify_separation_thrust_capping()

    assert res["capping_valid"] is True
    assert any(res["separated_flags"]) is True


def test_3d_petal_step_shock_and_side_loads():
    """Verify supersonic boundary-layer step shock margins and guide-rail bearing loads."""
    p = ns.resolve_design_point(dict(ns.SEA_LEVEL_75KM_PRESET))
    res = caa.evaluate_3d_petal_step_aerodynamics_and_side_loads(p, step_height_mm=1.5)

    assert res["verdict"] == "PASS"
    assert res["step_separation_safe"] is True
    assert res["step_separation_margin"] > 2.0
    assert res["guide_pin_shear_margin"] > 10.0
    assert res["guide_bearing_load_margin"] > 5.0
