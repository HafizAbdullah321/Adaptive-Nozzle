"""test_p5_petal_rail_thermal_clearance.py

Verification and regression test suite for Priority 5 (P5):
Petal Rail Differential Thermal Clearance and Compliance Architecture.

Confirms that:
1. Differential thermal expansion between Titanium Grade 5 petals (8.6e-6 1/K)
   and Carbon-Carbon / carbon-phenolic core (2.5e-6 1/K) over Delta T = 400 K soak
   is exactly Delta_alpha = 6.1e-6 1/K, yielding Delta L = 1.22 mm over 0.50 m
   and Delta L = 0.718 mm over 0.294 m stroke.
2. Slotted guide bushing axial slip travel (3.0 mm) achieves Safety Factor >= 2.0
   (SF = 2.46 bounding, SF = 4.18 nominal).
3. Lateral tangential floating spring compliance (1.5 mm) achieves Safety Factor >= 2.0
   (SF = 2.93 nominal).
4. petal_rail_structural_analysis.perform_full_structural_analysis includes and passes
   the thermal_expansion_compliance check under Target SF >= 2.0.
5. thermal_seal_feasibility.evaluate_thermomechanical_clearance verifies anti-jamming
   clearances under full soak conditions.
6. nozzle_sim_21_v4_evidence hardware constraints and in-engine validation checks
   pass cleanly with zero binding risk.
"""

import math
import pytest
import numpy as np

import primary_mission_config as pmc
import petal_rail_structural_analysis as prsa
import thermal_seal_feasibility as tsf
import nozzle_sim_21_v4_evidence as sim


def test_differential_thermal_expansion_physics_and_derivation():
    """Verify differential CTE and expansion growth across maximum and nominal strokes."""
    alpha_ti = pmc.PETAL_TITANIUM_CTE_1_K
    alpha_core = pmc.CORE_CARBON_CARBON_CTE_1_K
    delta_alpha = alpha_ti - alpha_core

    assert math.isclose(delta_alpha, 6.1e-6, rel_tol=1e-6)

    # 1. Bounding full stroke (0.500 m) over Delta T = 400 K soak
    L_bounding = 0.500
    delta_T = 400.0
    delta_L_bounding = pmc.compute_differential_thermal_expansion(L_bounding, delta_T)
    delta_L_bounding_mm = delta_L_bounding * 1000.0

    # Exactly 1.220 mm
    assert math.isclose(delta_L_bounding_mm, 1.220, abs_tol=1e-3)

    # 2. Nominal AR75 slant stroke (0.29417 m)
    L_nominal = pmc.SLANT_STROKE_M
    delta_L_nominal = pmc.compute_differential_thermal_expansion(L_nominal, delta_T)
    delta_L_nominal_mm = delta_L_nominal * 1000.0

    assert math.isclose(delta_L_nominal_mm, 0.71777, rel_tol=1e-4)

    # 3. Nominal panel width (0.20971 m)
    w_nominal = pmc.PETAL_WIDTH_MID_M
    delta_w_nominal = pmc.compute_differential_thermal_expansion(w_nominal, delta_T)
    delta_w_nominal_mm = delta_w_nominal * 1000.0

    assert math.isclose(delta_w_nominal_mm, 0.51169, rel_tol=1e-4)


def test_slotted_bushing_and_spring_compliance_margins():
    """Verify safety factors for slotted bushing axial slip and tangential spring compliance."""
    eval_res = pmc.evaluate_petal_rail_thermal_clearance_compliance(
        stroke_m=pmc.SLANT_STROKE_M,
        width_m=pmc.PETAL_WIDTH_MID_M,
        delta_T_K=400.0,
        slotted_travel_mm=3.0,
        spring_compliance_mm=1.5,
        target_sf=2.0,
    )

    assert eval_res["verdict"] == "PASS"
    assert eval_res["sf_longitudinal"] >= 2.0
    assert eval_res["sf_lateral"] >= 2.0
    assert eval_res["governing_safety_factor"] >= 2.0

    # Nominal longitudinal SF is 3.0 / 0.718 ~ 4.18
    assert eval_res["sf_longitudinal"] > 4.0

    # Nominal lateral SF is 1.5 / 0.512 ~ 2.93
    assert eval_res["sf_lateral"] > 2.8

    # Verify bounding stroke (0.500 m) still meets SF >= 2.0
    eval_bounding = pmc.evaluate_petal_rail_thermal_clearance_compliance(
        stroke_m=0.500,
        width_m=pmc.PETAL_WIDTH_MID_M,
        delta_T_K=400.0,
        slotted_travel_mm=3.0,
        spring_compliance_mm=1.5,
        target_sf=2.0,
    )
    assert eval_bounding["verdict"] == "PASS"
    assert eval_bounding["sf_longitudinal"] >= 2.45  # 3.0 / 1.22 = 2.459 >= 2.0


def test_petal_rail_structural_analysis_integration():
    """Verify perform_full_structural_analysis includes and passes thermal_expansion_compliance."""
    res = prsa.perform_full_structural_analysis(target_SF=2.0)

    assert res["verdict"] == "PASS"
    assert res["all_checks_passed"] is True
    checks = res["checks"]

    assert "thermal_expansion_compliance" in checks
    th_chk = checks["thermal_expansion_compliance"]
    assert th_chk["passed"] is True
    assert th_chk["safety_factor"] >= 2.0
    assert th_chk["sf_longitudinal"] >= 2.0
    assert th_chk["sf_lateral"] >= 2.0
    assert th_chk["slotted_travel_allowable_mm"] == 3.0
    assert th_chk["spring_compliance_allowable_mm"] == 1.5


def test_thermal_seal_feasibility_anti_jamming_evaluation():
    """Verify evaluate_thermomechanical_clearance integrates differential growth."""
    res = tsf.evaluate_thermomechanical_clearance(
        petal_width_m=pmc.PETAL_WIDTH_MID_M,
        stroke_m=pmc.SLANT_STROKE_M,
        delta_T_K=250.0,
        full_soak_delta_T_K=400.0,
    )

    assert res["anti_jamming_verdict"] == "PASS"
    assert res["lateral_clearance_margin"] >= 1.5
    assert res["radial_clearance_margin"] >= 1.5
    assert res["sf_slotted_bushing"] >= 2.0
    assert res["sf_tangential_spring"] >= 2.0


def test_nozzle_sim_hardware_constraints_and_validation():
    """Verify evaluate_adaptive_hardware_constraints and run_validation_checks pass P5."""
    params = sim.resolve_design_point(dict(sim.SEA_LEVEL_75KM_PRESET))
    constraints = sim.evaluate_adaptive_hardware_constraints(params, params["AR0"], params["ARmax"])

    assert constraints["allPassed"] is True
    c_dict = constraints["constraints"]

    assert "guideTrackClearance" in c_dict
    assert c_dict["guideTrackClearance"]["passes"] is True

    assert "thermalExpansionCompliance" in c_dict
    assert c_dict["thermalExpansionCompliance"]["passes"] is True
    assert c_dict["thermalExpansionCompliance"]["margin"] >= 2.0

    # In-engine validation checks
    res = sim.compare_nozzles(params, max_iterations=1)
    val = sim.run_validation_checks(res, params)

    th_checks = [c for c in val["checks"] if "differential thermal expansion" in c["name"]]
    assert len(th_checks) == 1, f"Expected 1 thermal expansion check, found {len(th_checks)}"
    assert th_checks[0]["passed"] is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
