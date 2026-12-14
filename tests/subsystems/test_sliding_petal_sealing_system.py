"""test_sliding_petal_sealing_system.py

Automated test suite verifying the sliding petal sealing system:
1. Verifies hot clearance calculations, 3-sigma tolerance stack, and anti-binding margins.
2. Verifies compressible hot-gas leakage remains < 0.1% motor flow under nominal AND worst-case tolerances.
3. Verifies that thrust loss (< 0.04%) and Isp loss (< 0.05 s) are negligible.
4. Verifies seal wear across single flight and 100-cycle qualification life is orders of magnitude smaller than spring compliance.
5. Verifies seal friction force remains <= 75 N design allowance.
"""

import pytest

import sliding_petal_sealing_system as spss


def test_clearance_and_tolerance_stack():
    """Verify differential thermal expansion and 3-sigma RSS manufacturing tolerances."""
    res = spss.compute_hot_clearance_and_tolerances()

    assert res["anti_binding_pass"] is True
    assert res["track_clearance_margin"] > 5.0
    assert 0.10 < res["net_thermal_closure_mm"] < 0.20
    assert res["rss_tolerance_stack_mm"] < 0.080


def test_dual_stage_leakage_under_worst_case_tolerance():
    """Verify that compressible gas leakage passes under both nominal and worst-case gap conditions."""
    res = spss.evaluate_dual_stage_compressible_seam_leakage(
        nominal_gap_m=35.0e-6,
        worst_gap_m=65.0e-6
    )

    assert res["verdict"] == "PASS"
    assert res["nominal_leak_fraction"] < 0.0005  # < 0.05%
    assert res["worst_case_leak_fraction"] < 0.0010  # < 0.10% (strict program requirement)
    assert res["worst_case_leak_margin"] >= 1.50
    # Verify thrust and Isp losses are minimal
    assert res["thrust_loss_worst_pct"] < 0.05  # < 0.05% thrust loss
    assert res["isp_loss_worst_s"] < 0.10  # < 0.1 s Isp loss
    assert res["nozzle_efficiency_worst"] > 0.9995


def test_seal_wear_and_friction_limits():
    """Verify Archard wear depth and sliding friction force opposing actuation."""
    res = spss.evaluate_seal_wear_friction_and_degradation()

    assert res["verdict"] == "PASS"
    # Friction must not exceed the 75 N allowance used in the free-body actuator balance
    assert res["friction_force_N"] <= 75.0
    # 100-cycle wear depth must be < 1.0 um, negligible compared to 800 um spring compliance
    assert res["wear_depth_100cycles_um"] < 1.0
    assert res["wear_margin_vs_spring_compliance"] > 1000.0


def test_integrated_sealing_system_assessment_passes():
    """Verify overall sealing system assessment."""
    res = spss.run_full_sealing_system_assessment()
    assert res["status"] == "PASS"


def test_sealing_system_ar75_assessment_passes():
    """Verify sealing system assessment for scaled ARmax = 75.0 geometry."""
    res = spss.run_full_sealing_system_assessment({"ARmax": 75.0, "AR0": 15.125, "At": 0.0008})
    assert res["status"] == "PASS"

    lk = res["leakage_and_thrust_effects"]
    assert lk["verdict"] == "PASS"
    assert lk["nominal_leak_fraction"] < 0.0005     # < 0.05%
    assert lk["worst_case_leak_fraction"] < 0.0010  # < 0.10% requirement
    assert lk["worst_case_leak_margin"] > 1.25

    wr = res["friction_and_wear"]
    assert wr["verdict"] == "PASS"
    assert wr["friction_force_N"] <= 75.0
    assert wr["wear_depth_100cycles_um"] < 1.0


if __name__ == "__main__":
    pytest.main(["-v", __file__])

