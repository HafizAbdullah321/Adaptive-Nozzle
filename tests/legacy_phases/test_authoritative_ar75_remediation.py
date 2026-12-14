"""test_authoritative_ar75_remediation.py

Comprehensive regression test suite for the Final Engineering Remediation:
1. Detection and rejection of legacy / stale AR50 and AR100 parameters.
2. Authoritative conical geometry and sliding stroke (s = 294.17 mm).
3. Anti-racking tie-ring mechanical synchronization under differential friction.
4. Realistic flight-actuator torque sizing (8.0 N*m, SF >= 2.0).
5. Power-off electromagnetic brake holding capacity against 14.3 g acceleration.
6. Structural integrity with corrected Hertz contact presentation (SF = 2.82 vs allowable, 5.63 vs Brinell).
7. Full-burn thermal protection with localized step-heating screening.
8. Sealing system compressible leakage (< 0.100%) and wear over 1.765 m seams.
9. Bottom-up 21-component mass model across Optimistic, Nominal, and Conservative tiers.
10. Propulsion model reconciliation and mass conservation.
11. Flight performance mass-sensitivity break-even analysis.
"""

import math

import pytest

import actuator_model_rework as amr
import flight_performance_reconciliation as fpr
import full_burn_thermal_protection as fbtp
import petal_rail_structural_analysis as prsa
import primary_mission_config as pmc
import sliding_petal_sealing_system as spss


# -----------------------------------------------------------------------------
# 1. Authoritative Configuration & Legacy Detection
# -----------------------------------------------------------------------------
def test_authoritative_config_constants():
    """Verify primary mission configuration constants."""
    assert pmc.ARMAX_PRIMARY == 75.0
    assert math.isclose(pmc.AR0_PRIMARY, 15.12533, rel_tol=1e-4)
    assert pmc.ARCHITECTURE == "three_axially_sliding_petals"
    assert math.isclose(pmc.SLANT_STROKE_M, 0.29417, rel_tol=1e-4)
    assert math.isclose(pmc.TOTAL_SEAM_LENGTH_M, 1.76503, rel_tol=1e-4)


def test_legacy_configuration_detection():
    """Verify that passing stale AR100 or AR50 values triggers a ValueError."""
    # Stale ARmax = 100 without explicit comparison flag must be rejected
    with pytest.raises(ValueError, match="STALE CONFIGURATION DETECTED"):
        pmc.validate_configuration({"ARmax": 100.0}, caller_module="test_harness")

    # Stale ARmax = 50 without comparison flag must be rejected
    with pytest.raises(ValueError, match="STALE CONFIGURATION DETECTED"):
        pmc.validate_configuration({"ARmax": 50.0}, caller_module="test_harness")

    # Stale AR100 stroke (0.3768 m) must be rejected
    with pytest.raises(ValueError, match="STALE STROKE DETECTED"):
        pmc.validate_configuration({"ARmax": 75.0, "stroke_m": 0.3768}, caller_module="test_harness")

    # Valid AR75 configuration must pass without exception
    pmc.validate_configuration({"ARmax": 75.0, "stroke_m": 0.29417}, caller_module="test_harness")


# -----------------------------------------------------------------------------
# 2. Kinematics & Sliding-Petal Geometry
# -----------------------------------------------------------------------------
def test_sliding_petal_geometry_exact_derivation():
    """Verify conical expansion ratio to stroke transformation."""
    At = pmc.THROAT_AREA_M2
    r_t, r_root, r_tip = pmc.compute_conical_radii(At, pmc.AR0_PRIMARY, pmc.ARMAX_PRIMARY)
    alpha_rad = pmc.NOZZLE_HALF_ANGLE_RAD

    # Expected stroke
    slant_stroke = (r_tip - r_root) / math.sin(alpha_rad)
    axial_stroke = (r_tip - r_root) / math.tan(alpha_rad)

    assert math.isclose(slant_stroke, 0.29417, rel_tol=1e-4)
    assert math.isclose(axial_stroke, 0.28415, rel_tol=1e-4)
    assert math.isclose(pmc.BALL_SCREW_SPEED_RPM, 276.36, rel_tol=1e-3)
    assert pmc.SPEED_MARGIN >= 1.0


# -----------------------------------------------------------------------------
# 3. Mechanical Synchronization & Anti-Racking
# -----------------------------------------------------------------------------
def test_anti_racking_synchronization_ring():
    """Verify that mechanical tie-ring prevents jamming under 3x differential friction."""
    sync = prsa.evaluate_petal_synchronization_and_anti_racking(delta_friction_coeff=0.15)

    assert sync["verdict"] == "PASS"
    assert sync["tie_ring_deflection_mm"] < 0.05  # < 50 um deflection
    assert sync["SF_synchronization"] >= 2.0      # Safety factor vs 0.20 mm allowable skew
    assert sync["SF_ring_stress"] >= 2.0         # Ring bending stress safety factor


# -----------------------------------------------------------------------------
# 4. Actuator, Transmission & Holding Brake
# -----------------------------------------------------------------------------
def test_flight_actuator_torque_and_power():
    """Verify actuator loads against realistic flight-weight motor rating (8.0 N*m)."""
    res = amr.compute_sliding_petal_feasibility({}, AR0=15.125, ARmax=75.0)

    bushing = res["drive_sliding"]["bushing"]
    assert bushing["torque_required_corr_Nm"] < 4.0  # ~ 3.75 N*m
    assert bushing["torque_margin_flight_motor"] >= 2.0  # SF >= 2.0 against 8.0 N*m flight gearmotor
    assert bushing["torque_verdict_flight"] == "PASS"

    pwr = res["power_electrical"]
    assert pwr["electrical_power_peak_W"] < 130.0    # Factored electric power draw << 2880 W
    assert pwr["current_peak_A"] < 3.0              # Factored bus current << 60 A


def test_power_off_electromagnetic_brake_holding():
    """Verify that the holding brake prevents ball screw back-driving under 14.3 g."""
    res = amr.compute_sliding_petal_feasibility({}, AR0=15.125, ARmax=75.0)
    brk = res["drive_sliding"]["holding_brake"]

    assert brk["verdict"] == "PASS"
    assert brk["back_driving_torque_Nm"] < 0.50     # ~ 0.395 N*m
    assert brk["brake_holding_torque_rated_Nm"] >= 1.50
    assert brk["holding_safety_factor"] >= 2.0     # SF = 3.80 >= 2.0


# -----------------------------------------------------------------------------
# 5. Structural Mechanics & Hertz Contact
# -----------------------------------------------------------------------------
def test_structural_mechanics_and_hertz_contact():
    """Verify structural checks and corrected Hertz contact presentation."""
    res = prsa.perform_full_structural_analysis(target_SF=2.0)
    assert res["verdict"] == "PASS"

    checks = res["checks"]
    # Check 1: Bending yield
    assert checks["petal_bending_yield"]["safety_factor"] >= 2.0
    # Check 2: Deflection
    assert checks["petal_deflection"]["safety_factor"] >= 2.0
    # Check 3: Skin local buckling
    assert checks["skin_local_buckling"]["safety_factor"] >= 2.0
    # Check 4: Ball screw Euler column buckling
    assert checks["drive_screw_buckling"]["safety_factor"] >= 20.0
    # Check 5: Hertz contact stress (corrected presentation)
    assert checks["guide_rail_contact_stress"]["passed"] is True
    assert checks["guide_rail_contact_stress"]["sf_vs_design_allowable"] >= 1.0  # 2.82 vs 1800 MPa
    assert checks["guide_rail_contact_stress"]["safety_factor"] >= 2.0          # 5.63 vs 3600 MPa Brinell
    # Check 6: Goodman fatigue
    assert checks["fatigue_integrity"]["safety_factor"] >= 2.0
    # Check 7: Jamming resistance
    assert checks["jamming_resistance"]["safety_factor"] >= 2.0


# -----------------------------------------------------------------------------
# 6. Thermal Protection & 3D Step Screening
# -----------------------------------------------------------------------------
def test_full_burn_thermal_and_step_screening():
    """Verify 47.39 s full burn thermal protection with 3D step aerothermal screening."""
    res = fbtp.run_full_thermal_protection_redesign()
    assert res["status"] == "PASS"

    # Planar dual-layer TPS stations
    tps = res["redesign_dual_layer_tps"]
    assert tps["root_station"]["residual_cp_mm"] >= 4.0
    assert tps["root_station"]["final_bondline_K"] <= 400.0  # Well below 550 K
    assert tps["tip_station"]["final_bondline_K"] <= 500.0

    # 3D step aerothermodynamics and fastener conduction screening
    step = res["step_and_fasteners"]
    assert step["step_burnthrough_prevention"] == "PASS"
    assert step["residual_step_liner_mm"] >= 1.50
    assert step["fastener_verdict"] == "PASS"
    assert step["guide_rail_temp_with_fasteners_K"] < 450.0  # Well below 700 K limit


# -----------------------------------------------------------------------------
# 7. Sealing & Compressible Leakage
# -----------------------------------------------------------------------------
def test_sealing_system_ar75():
    """Verify sealing system hot clearances, leakage, and wear under AR75 defaults."""
    res = spss.run_full_sealing_system_assessment()
    assert res["status"] == "PASS"

    lk = res["leakage_and_thrust_effects"]
    assert lk["worst_case_leak_fraction"] < 0.0010  # < 0.100% allowable
    assert lk["thrust_loss_worst_pct"] < 0.05       # < 0.05% thrust loss

    wr = res["friction_and_wear"]
    assert wr["friction_force_N"] <= 75.0
    assert wr["wear_depth_100cycles_um"] < 1.0     # << 800 um spring travel


# -----------------------------------------------------------------------------
# 8. Rebuilt Hardware Mass Model (21 Components)
# -----------------------------------------------------------------------------
def test_bottom_up_hardware_mass_model():
    """Verify the 24-component bottom-up mass model across all three design variants."""
    m_opt = pmc.compute_detailed_bottom_up_mass("optimistic")
    m_nom = pmc.compute_detailed_bottom_up_mass("nominal")
    m_con = pmc.compute_detailed_bottom_up_mass("conservative")

    # Confirm all 24 items are present in breakdown
    assert len(m_nom["components"]) == 24

    # Verify exact masses
    assert abs(m_opt["total_mechanism_mass_kg"] - 9.983) < 1e-3
    assert abs(m_nom["total_mechanism_mass_kg"] - 13.392) < 1e-3
    assert abs(m_con["total_mechanism_mass_kg"] - 18.799) < 1e-3

    # Ensure optimistic mass is within flight break-even boundary (< 12.8 kg)
    assert m_opt["total_mechanism_mass_kg"] < 12.8
    assert m_nom["total_mechanism_mass_kg"] < 15.0


# -----------------------------------------------------------------------------
# 9. Propulsion Model Reconciliation
# -----------------------------------------------------------------------------
def test_propulsion_mass_and_impulse_closure():
    """Verify exact propellant mass conservation and altitude impulse recovery."""
    res = fpr.run_three_way_flight_reconciliation(ar_max=75.0)

    assert res["propellant_mass_kg"] == 243.15
    assert res["burn_duration_s"] == 47.3897

    # Ballistics closure: delivered/sizing impulse matches delivered/sizing Isp
    cases = res["cases"]
    c_a = cases["case_a_fixed_15"]
    c_b75 = cases["case_b_adaptive_75"]

    ratio_imp_a = c_a["delivered_impulse_Ns"] / pmc.SIZING_REFERENCE_IMPULSE_NS
    ratio_isp_a = c_a["delivered_isp_s"] / pmc.SIZING_ISP_S
    assert math.isclose(ratio_imp_a, ratio_isp_a, rel_tol=1e-5)

    ratio_imp_b = c_b75["delivered_impulse_Ns"] / pmc.SIZING_REFERENCE_IMPULSE_NS
    ratio_isp_b = c_b75["delivered_isp_s"] / pmc.SIZING_ISP_S
    assert math.isclose(ratio_imp_b, ratio_isp_b, rel_tol=1e-5)


if __name__ == "__main__":
    pytest.main(["-v", __file__])

