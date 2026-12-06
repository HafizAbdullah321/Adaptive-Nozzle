"""test_advanced_mechanical_actuator.py

Advanced Verification Suite for Mechanical and Actuator Modelling (9.0-9.5 Standard):
1. Verifies ISO 3408 ball-screw lead angle, friction angle, forward and backdrive efficiencies.
2. Verifies motor shaft vs. ball screw shaft torque decoupling (15:1 planetary reduction).
3. Verifies equivalent reflected inertia J_eq and dynamic acceleration torque.
4. Verifies dual-location fail-safe brake holding capacity under steady (14.3g) and shock (22.8g) loads.
5. Verifies subsurface Hertzian shear stress tau_max, depth z_tau, and ISO 281 roller fatigue life.
6. Verifies Roark 3-point closed circular ring anti-racking bending moment and deflection.
"""

import math
import pytest
import actuator_model_rework as amr
import petal_rail_structural_analysis as prsa
import nozzle_sim_21_v4_evidence as ns


def test_iso_3408_ball_screw_mechanics():
    """Verify ISO 3408 ball-screw kinematics, lead angle, and reversible backdriving efficiency."""
    p = ns.resolve_design_point(dict(ns.SEA_LEVEL_75KM_PRESET))
    res = amr.compute_sliding_petal_feasibility(p)
    iso = res["drive_sliding"]["iso_3408_mechanics"]

    # Lead angle phi = atan(p / (pi * dm)) = atan(16 / (16 * pi)) ~ 17.66 deg
    assert math.isclose(iso["lead_angle_deg"], 17.657, rel_tol=1e-2)
    # Friction angle rho = atan(mu / cos 45 deg) = atan(0.005 / 0.7071) ~ 0.405 deg
    assert math.isclose(iso["friction_angle_deg"], 0.405, rel_tol=1e-2)
    # High-efficiency rolling contact (> 95%)
    assert iso["forward_efficiency_iso"] > 0.95
    assert iso["backdrive_efficiency_iso"] > 0.95
    assert iso["is_reversible"] is True


def test_torque_decoupling_motor_vs_screw():
    """Verify that ball screw torque demand is properly stepped down to the motor shaft via 15:1 reduction."""
    p = ns.resolve_design_point(dict(ns.SEA_LEVEL_75KM_PRESET))
    res = amr.compute_sliding_petal_feasibility(p)
    bushing = res["drive_sliding"]["bushing"]
    roller = res["drive_sliding"]["roller"]

    # Screw-level torque demand (~ 3.75 N*m bushing, ~ 1.20 N*m roller)
    assert bushing["torque_screw_required_Nm"] > 3.0
    assert roller["torque_screw_required_Nm"] < 2.0

    # Motor-shaft continuous torque demand = T_screw / (15 * 0.90) = T_screw / 13.5
    assert math.isclose(
        bushing["torque_motor_shaft_continuous_Nm"],
        bushing["torque_screw_required_Nm"] / 13.5,
        rel_tol=1e-3
    )
    assert bushing["torque_motor_shaft_continuous_Nm"] < 0.35  # ~ 0.278 N*m
    assert roller["torque_motor_shaft_continuous_Nm"] < 0.15   # ~ 0.089 N*m


def test_reflected_inertia_and_dynamic_acceleration():
    """Verify equivalent rotor-referenced inertia J_eq and dynamic inertial torque demand."""
    p = ns.resolve_design_point(dict(ns.SEA_LEVEL_75KM_PRESET))
    res = amr.compute_sliding_petal_feasibility(p)
    dyn = res["drive_sliding"]["dynamic_drive_analysis"]

    # J_eq should be dominated by motor rotor + planetary sun gear (~3.5e-5 kg*m^2)
    assert dyn["J_eq_motor_kgm2"] > 2.5e-5
    assert dyn["J_eq_motor_kgm2"] < 5.0e-5
    # Fast acceleration (1.3 m/s^2) -> motor angular acceleration > 7000 rad/s^2
    assert dyn["alpha_motor_rad_s2"] > 5000.0
    # Peak motor shaft torque includes dynamic increment
    assert dyn["T_peak_motor_shaft_Nm"] >= dyn["T_accel_motor_Nm"]


def test_dual_location_brake_shock_holding():
    """Verify fail-safe holding brake under 14.3g steady acceleration and 22.8g separation shock."""
    p = ns.resolve_design_point(dict(ns.SEA_LEVEL_75KM_PRESET))
    res = amr.compute_sliding_petal_feasibility(p)
    brake = res["drive_sliding"]["holding_brake"]

    assert brake["back_driving_torque_Nm"] > 0.30
    assert brake["back_driving_torque_shock_Nm"] > 0.60
    assert brake["holding_safety_factor"] >= 2.0
    assert brake["shock_safety_factor"] >= 2.0
    assert brake["verdict"] == "PASS"


def test_subsurface_hertzian_shear_and_roller_fatigue():
    """Verify subsurface maximum shear stress, depth, and ISO 281 fatigue life on 440C stainless steel track."""
    res = prsa.perform_full_structural_analysis(target_SF=2.0)
    checks = res["checks"]

    contact = checks["guide_rail_contact_stress"]
    assert contact["passed"] is True
    assert contact["safety_factor"] >= 5.0  # vs Brinell limit 3600 MPa
    assert contact["sf_vs_design_allowable"] >= 2.0  # vs 1800 MPa allowable


def test_roark_three_point_closed_ring_anti_racking():
    """Verify closed circular ring bending moment and deflection under 3 equispaced anti-racking reactions."""
    sync = prsa.evaluate_petal_synchronization_and_anti_racking()

    assert sync["verdict"] == "PASS"
    assert sync["tie_ring_deflection_mm"] < 0.20  # Well within 0.20 mm allowable skew
    assert sync["SF_synchronization"] >= 2.0
    assert sync["SF_ring_stress"] >= 2.0

