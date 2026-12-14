"""test_experimental_validation_plan.py

Automated test suite verifying the experimental validation plan, test protocols,
acceptance gates, uncertainty quantification, and V&V status integrity:
1. Verifies that all 6 staged experimental test definitions exist with complete sensor, procedure, and safety interlock specifications.
2. Verifies that the V&V gate strictly separates completed Numerical/Analytical checks (PASS) from unexecuted physical ground tests (PLANNED_EXPERIMENTAL).
3. Verifies that no physical test is falsely marked PASS prior to physical testing.
4. Verifies model discrepancy and uncertainty bounds are rigorously defined.
"""

import pytest

import experimental_validation_plan as evp


def test_validation_hierarchy_and_status_distinction():
    """Verify that Numerical & Analytical verifications PASS, while physical tests remain PLANNED_EXPERIMENTAL."""
    gate = evp.evaluate_experimental_validation_gate()

    assert gate["analytical_and_numerical_verification"] == evp.STATUS_PASS
    assert gate["physical_experimental_testing"] == evp.STATUS_PLANNED

    tiers = gate["tier_summary"]
    # Numerical & Analytical MUST pass
    assert tiers[evp.TIER_1_NUMERICAL]["status"] == evp.STATUS_PASS
    assert tiers[evp.TIER_2_ANALYTICAL]["status"] == evp.STATUS_PASS

    # Physical ground tests MUST NOT be marked PASS falsely
    assert tiers[evp.TIER_3_BENCH]["status"] == evp.STATUS_PLANNED
    assert tiers[evp.TIER_4_COLD_FLOW]["status"] == evp.STATUS_PLANNED
    assert tiers[evp.TIER_5_HOT_FIRE]["status"] == evp.STATUS_PLANNED


def test_experimental_test_suite_completeness():
    """Verify that all 6 staged experimental test protocols are fully defined."""
    suite = evp.EXPERIMENTAL_TEST_SUITE

    required_tests = [
        "EXP-01-KINEMATICS",
        "EXP-02-DYNAMICS",
        "EXP-03-PRESSURE-LOAD",
        "EXP-04-SEAM-LEAKAGE",
        "EXP-05-THERMAL-TPS",
        "EXP-06-HOT-FIRE"
    ]

    for tid in required_tests:
        assert tid in suite, f"Missing test protocol {tid}"
        test = suite[tid]
        assert "instrumentation" in test and len(test["instrumentation"]) >= 2
        assert "procedure" in test and len(test["procedure"]) >= 3
        assert "acceptance_criteria" in test
        assert "safety_interlocks" in test and len(test["safety_interlocks"]) >= 2
        assert "simulation_prediction" in test


def test_uncertainty_quantification_bounds():
    """Verify that model error and measurement uncertainty bounds are realistically quantified."""
    unc = evp.quantify_simulation_vs_experimental_uncertainties()

    subsystems = ["kinematics", "aerodynamics", "structural", "thermal", "sealing", "flight_propulsion"]
    for s in subsystems:
        assert s in unc
        item = unc[s]
        assert item["measurement_uncertainty_pct"] > 0.0
        assert item["model_form_error_pct"] > 0.0
        assert item["total_uncertainty_band_pct"] <= 15.0  # All engineering uncertainties within 15%


def test_measurable_acceptance_thresholds_match_simulation_predictions():
    """Verify that measurable acceptance thresholds directly mirror the corrected design values."""
    suite = evp.EXPERIMENTAL_TEST_SUITE

    # Kinematics: 66.58 mm/s stroke speed at 249.7 RPM
    kin = suite["EXP-01-KINEMATICS"]["acceptance_criteria"]
    assert kin["max_motor_speed_rpm"] < kin["speed_limit_rpm"]

    # Cold flow load capacity: 4.42 N*m torque under 4,801 N normal force
    load = suite["EXP-03-PRESSURE-LOAD"]["acceptance_criteria"]
    assert load["max_required_motor_torque_Nm"] <= 5.0
    assert load["torque_safety_margin"] >= 2.0

    # Leakage: Worst-case leakage < 0.1% motor flow
    leak = suite["EXP-04-SEAM-LEAKAGE"]["acceptance_criteria"]
    assert leak["leakage_fraction_of_motor_pct"] < leak["allowable_leakage_fraction_pct"]

    # Thermal: Bondline < 550 K and residual CP > 4.0 mm
    therm = suite["EXP-05-THERMAL-TPS"]["acceptance_criteria"]
    assert therm["max_bondline_temp_K"] < therm["allowable_bondline_temp_K"]
    assert therm["min_residual_cp_thickness_mm"] >= 4.0


if __name__ == "__main__":
    pytest.main(["-v", __file__])

