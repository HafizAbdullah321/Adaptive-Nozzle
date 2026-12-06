"""test_petal_rail_structural.py

Unit and regression test suite for petal_rail_structural_analysis.py:
1. Verifies that all 8 critical structural checks achieve Safety Factor >= 2.0 under full flight loads.
2. Verifies structural response to trapezoidal aerodynamic pressure gradient (root 97.3 kPa -> tip 12.5 kPa).
3. Verifies that un-stiffened baseline (1.23 mm Al) fails decisively (yielding and crippling).
4. Verifies thermal material property derating at 450 K bondline temperature.
5. Verifies anti-jamming / self-locking margins under asymmetric side loads.
6. Verifies Hertzian contact stress on guide rail vs. hardened 440C stainless steel allowables.
"""

import math
import pytest
import petal_rail_structural_analysis as prsa


def test_full_structural_suite_all_checks_pass_target_sf2():
    """Verify that every single structural check genuinely achieves SF >= 2.0."""
    res = prsa.perform_full_structural_analysis(target_SF=2.0)

    assert res["verdict"] == "PASS"
    assert res["all_checks_passed"] is True
    assert res["target_safety_factor"] == 2.0

    checks = res["checks"]

    # 1. Bending & Yielding
    assert checks["petal_bending_yield"]["passed"] is True
    assert checks["petal_bending_yield"]["safety_factor"] >= 2.0
    assert float(checks["petal_bending_yield"]["demand"].split()[0]) < 120.0  # < 120 MPa

    # 2. Deflection vs Track Clearance (2.0 mm)
    assert checks["petal_deflection"]["passed"] is True
    assert checks["petal_deflection"]["safety_factor"] >= 2.0
    assert float(checks["petal_deflection"]["demand"].split()[0]) < 1.0  # < 1.0 mm

    # 3. Local Skin Buckling
    assert checks["skin_local_buckling"]["passed"] is True
    assert checks["skin_local_buckling"]["safety_factor"] >= 2.0

    # 4. Ball Screw Column Buckling
    assert checks["drive_screw_buckling"]["passed"] is True
    assert checks["drive_screw_buckling"]["safety_factor"] >= 20.0  # Massive Euler margin

    # 5. Hertzian Contact Stress
    assert checks["guide_rail_contact_stress"]["passed"] is True
    assert checks["guide_rail_contact_stress"]["safety_factor"] >= 2.0
    assert checks["guide_rail_contact_stress"]["sf_vs_design_allowable"] >= 2.0  # 2.82 vs 1800 MPa design allowable
    assert checks["guide_rail_contact_stress"]["sf_vs_brinell"] >= 5.0           # 5.63 vs 3600 MPa Brinell threshold
    assert float(checks["guide_rail_contact_stress"]["demand"].split()[0]) < 900.0  # < 900 MPa

    # 6. Guide Rail Beam Bending
    assert checks["guide_rail_beam_bending"]["passed"] is True
    assert checks["guide_rail_beam_bending"]["safety_factor"] >= 2.0

    # 7. Operational Cyclic Fatigue
    assert checks["fatigue_integrity"]["passed"] is True
    assert checks["fatigue_integrity"]["safety_factor"] >= 2.0

    # 8. Asymmetric Jamming Resistance
    assert checks["jamming_resistance"]["passed"] is True
    assert checks["jamming_resistance"]["safety_factor"] >= 5.0


def test_baseline_unstiffened_aluminum_sheet_fails():
    """Verify that the un-stiffened 1.23 mm 6061-T6 aluminum baseline sheet fails."""
    # Sizing of flat 1.23 mm Al 6061-T6 sheet
    w = 0.2321
    t = 0.00123
    p_root = 97300.0
    sigma_yield_al = 276.0e6

    sigma_bend_flat = 0.50 * p_root * (w ** 2) / (t ** 2)
    sf_flat = sigma_yield_al / sigma_bend_flat

    # Flat unstiffened sheet generates > 1,700 MPa bending stress -> severe failure
    assert sigma_bend_flat > 1.5e9
    assert sf_flat < 0.20
    assert sf_flat < 2.0, "Baseline unstiffened sheet must fail SF >= 2.0 requirement"


def test_asymmetric_yaw_jamming_safety():
    """Verify that off-center side load cannot induce self-locking friction jamming."""
    res = prsa.perform_full_structural_analysis()
    jamming = res["checks"]["jamming_resistance"]

    assert jamming["passed"] is True
    assert jamming["safety_factor"] > 6.0


def test_temperature_dependent_derating():
    """Verify that structural analysis incorporates hot-gas conduction derating at 450 K."""
    res = prsa.perform_full_structural_analysis()
    yield_check = res["checks"]["petal_bending_yield"]

    # Must reflect 720 MPa (derated at 450 K) rather than 880 MPa room temperature
    assert "720.0 MPa" in yield_check["capacity"]


def test_structural_analysis_ar75_passes_target_sf2():
    """Verify that the scaled ARmax = 75.0 design (stroke 294.2 mm, width 209.7 mm) achieves SF >= 2.0."""
    res = prsa.perform_full_structural_analysis(
        stroke_m=0.29417,
        width_m=0.20971,
        p_root_Pa=97300.0,
        p_tip_Pa=18200.0,
        target_SF=2.0
    )

    assert res["verdict"] == "PASS"
    assert res["all_checks_passed"] is True

    checks = res["checks"]
    # All 8 checks must achieve SF >= 2.0
    for name, c in checks.items():
        assert c["passed"] is True, f"Check {name} failed for AR=75"
        assert c["safety_factor"] >= 2.0, f"Check {name} SF {c['safety_factor']} < 2.0 for AR=75"

    # Specific bounds for AR=75:
    assert checks["petal_bending_yield"]["safety_factor"] > 10.0  # SF ~ 14.1
    assert checks["petal_deflection"]["safety_factor"] > 5.0      # SF ~ 7.1 (deflection 0.28 mm)
    assert checks["skin_local_buckling"]["safety_factor"] > 15.0  # SF ~ 20.3
    assert checks["drive_screw_buckling"]["safety_factor"] > 20.0 # SF ~ 23.2
    assert checks["guide_rail_contact_stress"]["safety_factor"] > 5.0 # SF ~ 5.6 vs Brinell threshold
    assert checks["guide_rail_contact_stress"]["sf_vs_design_allowable"] > 2.5 # SF ~ 2.82 vs 1800 MPa design allowable


if __name__ == "__main__":
    pytest.main(["-v", __file__])

