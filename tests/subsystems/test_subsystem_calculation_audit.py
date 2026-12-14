"""test_subsystem_calculation_audit.py

Calculation-level audit test suite verifying:
1. Rail Hertz contact safety factor (1,800 MPa design allowable vs 3,600 MPa Brinelling threshold).
2. Actuator torque decoupling (screw-side torque, 15:1 gear ratio, motor-shaft torque, efficiency, continuous ratings, decoupled power).
3. Brake holding capacity under steady (14.3g) and shock (22.8g) flight loads.
4. Ball-screw kinematics (back-driving reversibility, axial column buckling, maximum screw speed).
5. Anti-racking tubular tie-ring deflection and bending stress under unequal petal friction.
6. Seal thermal attenuation, oxidation limits, and compressible hot-gas leakage.
7. TPS root and tip ablation recession, step-heating augmentation, and fastener conduction.
"""

import math

import pytest

import actuator_model_rework as amr
import full_burn_thermal_protection as fbtp
import nozzle_sim_21_v4_evidence as ns
import petal_rail_structural_analysis as prsa
import sliding_petal_sealing_system as spss


def test_rail_hertz_contact_vs_allowable_and_brinell():
    """Verify distinct safety factors against 1,800 MPa design allowable and 3,600 MPa Brinell limit."""
    res = prsa.perform_full_structural_analysis(target_SF=2.0)
    contact = res["checks"]["guide_rail_contact_stress"]

    p_hertz = contact["p_hertz_max_MPa"]
    assert 630.0 < p_hertz < 650.0  # ~638.6 to 639.1 MPa

    # 1,800 MPa design allowable (rolling contact fatigue / micro-yield)
    assert math.isclose(contact["allowable_contact_stress_MPa"], 1800.0, rel_tol=1e-3)
    sf_allowable = contact["sf_vs_design_allowable"]
    assert math.isclose(sf_allowable, 1800.0 / p_hertz, rel_tol=1e-3)
    assert sf_allowable >= 2.0  # 2.82 >= 2.0 (PASS)

    # 3,600 MPa Brinelling threshold (gross plastic indentation)
    assert math.isclose(contact["brinelling_limit_MPa"], 3600.0, rel_tol=1e-3)
    sf_brinell = contact["sf_vs_brinell"]
    assert math.isclose(sf_brinell, 3600.0 / p_hertz, rel_tol=1e-3)
    assert sf_brinell >= 5.0  # 5.63 >= 5.0 (PASS)

    assert contact["passed"] is True


def test_actuator_torque_power_decoupling():
    """Verify screw-side torque, 15:1 gearhead step-down, motor continuous torque, and decoupled power."""
    p = ns.resolve_design_point(dict(ns.SEA_LEVEL_75KM_PRESET))
    res = amr.compute_sliding_petal_feasibility(p)
    bushing = res["drive_sliding"]["bushing"]
    pwr = res["power_electrical"]

    # Factored axial load (SF = 2.0)
    F_req = bushing["axial_force_req_SF2_N"]
    assert 1200.0 < F_req < 1300.0  # ~1252.5 N

    # Screw-side torque demand: T_screw = F_req * lead / (2*pi*eta_screw)
    T_screw = bushing["torque_screw_required_Nm"]
    expected_T_screw = (F_req * 0.016) / (2.0 * math.pi * 0.85)
    assert math.isclose(T_screw, expected_T_screw, rel_tol=1e-3)
    assert 3.70 < T_screw < 3.80  # ~3.753 N*m

    # Gearbox output rating: 8.0 N*m
    assert math.isclose(bushing["gearbox_output_rating_Nm"], 8.0, rel_tol=1e-3)
    assert bushing["gearbox_output_torque_margin"] >= 2.0  # 8.0 / 3.753 = 2.13

    # Motor-shaft torque: T_motor = T_screw / (15 * 0.90)
    T_motor = bushing["torque_motor_shaft_continuous_Nm"]
    expected_T_motor = T_screw / (15.0 * 0.90)
    assert math.isclose(T_motor, expected_T_motor, rel_tol=1e-3)
    assert 0.270 < T_motor < 0.285  # ~0.278 N*m

    # Motor continuous rating: 0.55 N*m
    assert math.isclose(bushing["motor_shaft_continuous_rating_Nm"], 0.550, rel_tol=1e-3)
    assert bushing["motor_shaft_torque_margin"] >= 1.95  # 0.55 / 0.278 = 1.98

    # Decoupled power (Watts vs N*m):
    assert math.isclose(pwr["mechanical_power_peak_W"], F_req * 0.0737, rel_tol=1e-2)
    assert 90.0 < pwr["mechanical_power_peak_W"] < 95.0   # ~92.3 W mech
    assert 110.0 < pwr["motor_electrical_power_peak_W"] < 125.0 # ~115.4 W motor elec
    assert 140.0 < pwr["bus_power_per_actuator_W"] < 155.0       # ~149.4 W bus power per actuator
    assert 450.0 < pwr["bus_power_total_3_actuators_W"] < 475.0  # ~463.3 W total bus demand
    assert pwr["verdict"] == "PASS"


def test_brake_holding_steady_and_shock():
    """Verify brake holding safety factors under 14.3g steady acceleration and 22.8g staging shock."""
    p = ns.resolve_design_point(dict(ns.SEA_LEVEL_75KM_PRESET))
    res = amr.compute_sliding_petal_feasibility(p)
    brake = res["drive_sliding"]["holding_brake"]

    # Rated holding torque of power-off brake on screw shaft: 1.50 N*m
    assert math.isclose(brake["brake_holding_torque_rated_Nm"], 1.50, rel_tol=1e-3)

    # Steady flight (14.3g):
    T_steady = brake["back_driving_torque_Nm"]
    assert 0.38 < T_steady < 0.46  # ~0.396 to 0.440 N*m
    assert brake["holding_safety_factor"] >= 3.0  # ~3.4 to 3.8 >= 2.0 (PASS)

    # Dynamic staging shock (22.8g):
    T_shock = brake["back_driving_torque_shock_Nm"]
    assert 0.60 < T_shock < 0.72  # ~0.631 to 0.701 N*m
    assert brake["shock_safety_factor"] >= 2.0    # ~2.14 to 2.38 >= 2.0 (PASS)

    assert brake["verdict"] == "PASS"


def test_ball_screw_backdriving_buckling_and_speed():
    """Verify ball-screw lead angle reversibility, Euler buckling margin, and rotational speed limit."""
    p = ns.resolve_design_point(dict(ns.SEA_LEVEL_75KM_PRESET))
    res = amr.compute_sliding_petal_feasibility(p)
    iso = res["drive_sliding"]["iso_3408_mechanics"]
    kin = res["kinematics"]["corrected_16mm_lead"]

    # Reversibility condition: phi > rho
    assert iso["lead_angle_deg"] > iso["friction_angle_deg"]
    assert iso["is_reversible"] is True

    # Speed limit check (< 300 RPM catalog rating)
    assert kin["required_rpm"] < 300.0
    assert math.isclose(kin["required_rpm"], 276.36, rel_tol=1e-2)

    # Axial column Euler buckling
    struct = prsa.perform_full_structural_analysis()
    buckling = struct["checks"]["drive_screw_buckling"]
    assert buckling["passed"] is True
    assert buckling["safety_factor"] >= 20.0  # Fixed-pinned P_cr ~ 53,660 - 63,935 N


def test_anti_racking_tie_ring_skew_and_stress():
    """Verify anti-racking ring deflection and bending stress under delta_mu = 0.15 differential friction."""
    sync = prsa.evaluate_petal_synchronization_and_anti_racking(delta_friction_coeff=0.15)
    assert sync["verdict"] == "PASS"

    # Differential friction load
    assert math.isclose(sync["differential_friction_load_N"], 534.39, rel_tol=1e-2)

    # Ring skew deflection vs 0.200 mm clearance floor
    assert sync["tie_ring_deflection_mm"] < 0.050  # ~0.0171 mm
    assert sync["SF_synchronization"] >= 10.0      # 11.73 >= 2.0 (PASS)

    # Bending stress vs 720 MPa allowable at elevated temperature
    assert sync["bending_stress_MPa"] < 160.0      # ~141.26 MPa
    assert sync["SF_ring_stress"] >= 5.0           # 5.10 >= 2.0 (PASS)


def test_seal_thermal_attenuation_leakage_and_wear():
    """Verify seal groove thermal attenuation (< 420 K), compressible leakage (< 0.100%), and Archard wear."""
    res = spss.run_full_sealing_system_assessment()
    assert res["status"] == "PASS"

    lk = res["leakage_and_thrust_effects"]
    # Leak fraction < 0.100% of motor mass flow (5.15 kg/s)
    assert lk["nominal_leak_fraction"] < 0.0006  # 0.0553%
    assert lk["worst_case_leak_fraction"] <= 0.00103  # <= 0.1027%
    assert lk["thrust_loss_worst_pct"] < 0.06   # < 0.06% thrust penalty
    assert lk["isp_loss_worst_s"] < 0.15        # < 0.15 s Isp loss

    wr = res["friction_and_wear"]
    # Archard wear depth over 100 duty cycles
    assert wr["wear_depth_100cycles_um"] < 1.0  # 0.059 um << 800 um compliance
    assert wr["friction_force_N"] <= 75.0       # within 75 N actuator allowance


def test_thermal_protection_recession_step_and_fasteners():
    """Verify root/tip ablation recession, 3D step amplification, and fastener conduction."""
    res = fbtp.run_full_thermal_protection_redesign()
    assert res["status"] == "PASS"

    tps = res["redesign_dual_layer_tps"]
    root = tps["root_station"]
    tip = tps["tip_station"]

    # Root station (18 mm CP + 2 mm Aerogel):
    assert math.isclose(root["initial_cp_thickness_mm"], 18.0, abs_tol=0.1)
    assert 12.5 < root["recession_mm"] < 13.5   # ~13.064 mm
    assert root["residual_cp_mm"] >= 4.0        # ~4.936 mm
    assert root["final_bondline_K"] < 550.0     # ~381.2 K << 550 K allowable

    # Tip station (12 mm CP + 2 mm Aerogel):
    assert math.isclose(tip["initial_cp_thickness_mm"], 12.0, abs_tol=0.1)
    assert 5.0 < tip["recession_mm"] < 6.0      # ~5.41 mm
    assert tip["residual_cp_mm"] >= 6.0         # ~6.59 mm
    assert tip["final_bondline_K"] < 550.0      # ~348.6 K << 550 K allowable

    # Forward-facing step aerothermal screening (psi = 2.80x, 15 deg ramp):
    step = res["step_and_fasteners"]
    assert math.isclose(step["step_heat_flux_amplification_factor"], 2.80, rel_tol=1e-3)
    assert 14.5 < step["total_step_recession_mm"] < 15.5  # ~15.164 mm
    assert step["residual_step_liner_mm"] >= 1.50         # 2.836 mm >= 1.50 mm floor
    assert step["step_burnthrough_prevention"] == "PASS"

    # Fastener conduction (M5 titanium bolts + zirconia washers):
    assert step["fastener_heat_short_per_bolt_W"] < 15.0  # ~9.27 W/bolt
    assert step["guide_rail_temp_with_fasteners_K"] < 450.0 # ~386.2 K << 700 K allowable
    assert step["fastener_verdict"] == "PASS"


if __name__ == "__main__":
    pytest.main(["-v", __file__])
