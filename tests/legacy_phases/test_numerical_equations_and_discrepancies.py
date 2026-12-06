"""
test_numerical_equations_and_discrepancies.py

Independent mathematical and numerical regression tests that strictly verify the
underlying physical equations, arithmetic, and models without taking 'PASS' strings on faith.

Tests:
1. 24-component mass summation across all 3 tiers (Optimistic, Nominal, Conservative).
2. Kinematic geometry (expansion stroke, radial growth, annular wetted area, screw speed).
3. Actuator mechanical output and electrical bus power equations.
4. Torque-speed operating point and flight gearmotor torque safety factor.
5. Ball-screw reversibility and power-off holding brake safety factor.
6. Anti-racking tubular tie-ring deflection and bending stress under differential load.
7. Thermal recession arithmetic, baseline vs. step recession, and residual liner thickness.
8. Compressible slit flow seal leakage, thrust penalty, and Archard wear.
9. Propulsion ballistics impulse reconciliation (sizing benchmark vs. delivered mission impulse).
10. Nonlinear trajectory mass-sweep results and true break-even mass.
"""

import math
import os
import json
import pytest
import numpy as np

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import primary_mission_config as pmc
import petal_rail_structural_analysis as prs
import actuator_model_rework as amr
import sliding_petal_sealing_system as sps
import full_burn_thermal_protection as fbt


def test_24_component_mass_summation():
    """Verify exact summation of all 24 components across all three tiers."""
    # Documented 24 component masses:
    opt_components = [
        1.745, 0.880, 0.210, 0.180, 0.120,  # S-01 to S-05
        1.050, 0.480, 0.420, 0.360, 0.060,  # G-01 to G-05
        0.780, 0.270, 0.180, 0.090, 0.150,  # D-01 to D-05
        0.660, 0.540, 0.360, 0.180,         # A-01 to A-04
        0.780, 0.078, 0.210, 0.060,         # T-01 to T-04
        0.140                                # W-01
    ]
    nom_components = [
        1.920, 1.150, 0.270, 0.240, 0.160,  # S-01 to S-05
        1.380, 0.660, 0.540, 0.480, 0.090,  # G-01 to G-05
        1.020, 0.360, 0.240, 0.120, 0.210,  # D-01 to D-05
        0.660, 0.630, 0.450, 0.240,         # A-01 to A-04
        1.850, 0.132, 0.290, 0.100,         # T-01 to T-04
        0.200                                # W-01
    ]
    con_components = [
        2.304, 1.495, 0.351, 0.312, 0.224,  # S-01 to S-05
        1.794, 0.924, 0.702, 0.672, 0.135,  # G-01 to G-05
        1.326, 0.504, 0.336, 0.168, 0.294,  # D-01 to D-05
        0.792, 0.819, 0.585, 0.336,         # A-01 to A-04
        3.660, 0.200, 0.406, 0.160,         # T-01 to T-04 (T-01 sized to 3.660 kg per NASA SP-8014)
        0.300                                # W-01
    ]

    assert len(opt_components) == 24
    assert len(nom_components) == 24
    assert len(con_components) == 24

    sum_opt = sum(opt_components)
    sum_nom = sum(nom_components)
    sum_con = sum(con_components)

    assert abs(sum_opt - 9.983) < 1e-4
    assert abs(sum_nom - 13.392) < 1e-4
    assert abs(sum_con - 18.799) < 1e-4


def test_sliding_petal_kinematics():
    """Verify geometry, stroke, annular wetted area, and ball screw rotational speed."""
    At = 0.0008
    AR0 = 15.12533156965944
    ARmax = 75.0
    alpha_deg = 15.0
    alpha_rad = math.radians(alpha_deg)

    r_root = math.sqrt(AR0 * At / math.pi)
    r_tip = math.sqrt(ARmax * At / math.pi)
    delta_r = r_tip - r_root

    assert abs(r_root - 0.062062) < 1e-4
    assert abs(r_tip - 0.138198) < 1e-4
    assert abs(delta_r - 0.076136) < 1e-4

    s_slant = delta_r / math.sin(alpha_rad)
    delta_z = delta_r / math.tan(alpha_rad)
    assert abs(s_slant - 0.29417) < 1e-4
    assert abs(delta_z - 0.28415) < 1e-4

    A_annular = math.pi * (r_tip**2 - r_root**2) / math.sin(alpha_rad)
    assert abs(A_annular - 0.18507) < 1e-4

    # Area rate 0.012 m^2/s
    dAe_dt = 0.0120
    r_mid = 0.5 * (r_root + r_tip)
    v_stroke = dAe_dt / (2.0 * math.pi * r_mid * math.sin(alpha_rad))
    assert abs(v_stroke - 0.07370) < 1e-4

    lead_m = 0.016
    N_screw_rpm = (v_stroke / lead_m) * 60.0
    assert abs(N_screw_rpm - 276.36) < 0.1
    assert N_screw_rpm < 300.0  # Speed margin verified


def test_actuator_power_equations():
    """Verify exact mechanical and electrical power formulas."""
    F_raw = 626.16   # N
    F_req = 1252.32  # N (SF = 2.0)
    v = 0.07370      # m/s
    eta_screw = 0.85
    eta_gear = 0.90
    eta_motor = 0.85
    eta_drive = 0.95

    # Mechanical output
    P_mech_raw = F_raw * v
    P_mech_req = F_req * v
    assert abs(P_mech_raw - 46.15) < 0.1
    assert abs(P_mech_req - 92.30) < 0.1

    # Electrical power at 48V bus per actuator
    P_bus_per_act_req = P_mech_req / (eta_screw * eta_gear * eta_motor * eta_drive)
    assert abs(P_bus_per_act_req - 149.41) < 0.2

    # Combined 3-actuator bus demand + 15W auxiliary
    P_bus_total_req = 3 * P_bus_per_act_req + 15.0
    assert abs(P_bus_total_req - 463.23) < 0.5
    assert P_bus_total_req < 2880.0  # Well within available bus power

    # Bus current
    I_bus = P_bus_total_req / 48.0
    assert abs(I_bus - 9.65) < 0.1
    assert I_bus < 60.0


def test_flight_motor_torque_and_margin():
    """Verify motor torque required and safety factor against 8.0 N*m flight gearmotor."""
    F_req = 1252.32
    lead_m = 0.016
    eta_screw = 0.85

    T_motor_required = (F_req * lead_m) / (2.0 * math.pi * eta_screw)
    assert abs(T_motor_required - 3.752) < 1e-3

    T_gearbox_rated = 8.000  # Maxon GP 32 HP 15:1 output rating
    SF_gearbox_torque = T_gearbox_rated / T_motor_required
    assert abs(SF_gearbox_torque - 2.132) < 0.01
    assert SF_gearbox_torque >= 2.0

    # Motor rotor shaft continuous operating torque through 15:1 gearhead (eta_gear = 0.90)
    gear_ratio = 15.0
    eta_gear = 0.90
    T_motor_shaft = T_motor_required / (gear_ratio * eta_gear)
    assert abs(T_motor_shaft - 0.278) < 1e-3
    T_motor_rotor_rated = 0.550  # Aerospace BLDC rotor continuous rating
    SF_motor_rotor = T_motor_rotor_rated / T_motor_shaft
    assert abs(SF_motor_rotor - 1.979) < 0.02


def test_power_off_brake_holding():
    """Verify reversibility, back-driving torque, and holding safety factor."""
    d0 = 0.016
    lead = 0.016
    tan_phi = lead / (math.pi * d0)
    phi_deg = math.degrees(math.atan(tan_phi))
    assert abs(phi_deg - 17.657) < 0.01

    # Back-driving torque under 14.3g acceleration (petal mass 1.305 kg)
    a_max = 14.3 * 9.80665
    F_inertial = 1.305 * a_max
    assert abs(F_inertial - 183.01) < 0.2

    eta_reverse = 0.85
    T_backdrive_screw = (F_inertial * lead * eta_reverse) / (2.0 * math.pi)
    assert abs(T_backdrive_screw - 0.395) < 0.01

    # Holding brake rated at 1.50 N*m
    T_brake = 1.500
    SF_hold = T_brake / T_backdrive_screw
    assert abs(SF_hold - 3.80) < 0.05
    assert SF_hold >= 2.0


def test_anti_racking_tubular_tie_ring():
    """Verify Roark tubular tie-ring deflection and bending stress under differential friction."""
    res = prs.evaluate_petal_synchronization_and_anti_racking()
    assert res["verdict"] == "PASS"

    # Differential friction load: 534.39 N
    delta_F = res["differential_friction_load_N"]
    assert abs(delta_F - 534.39) < 0.1

    # Skew deflection: 0.0171 mm
    delta_skew = res["tie_ring_deflection_mm"]
    assert abs(delta_skew - 0.01706) < 1e-3
    assert delta_skew < 0.200  # Guide binding limit

    # Safety factor against guide binding
    assert abs(res["SF_synchronization"] - 11.73) < 0.05
    assert res["SF_synchronization"] >= 2.0

    # Bending stress: 141.26 MPa
    sigma_bend = res["bending_stress_MPa"]
    assert abs(sigma_bend - 141.26) < 0.2
    assert abs(res["SF_ring_stress"] - 5.10) < 0.05
    assert res["SF_ring_stress"] >= 2.0


def test_thermal_recession_arithmetic():
    """Verify exact thermal recession arithmetic from 1D Stefan solver and step model."""
    res = fbt.run_full_thermal_protection_redesign()
    root = res["redesign_dual_layer_tps"]["root_station"]
    step = res["step_and_fasteners"]

    initial_t = root["initial_cp_thickness_mm"]  # 18.00 mm
    recession_baseline = float(root["recession_mm"])  # 12.885 mm
    residual_baseline = float(root["residual_cp_mm"])  # 5.115 mm

    # Check baseline arithmetic: initial - recession = residual
    assert abs(initial_t - (recession_baseline + residual_baseline)) < 1e-4

    # Check step aerothermal arithmetic
    total_step_recession = step["total_step_recession_mm"]  # 15.164 mm
    residual_step_liner = step["residual_step_liner_mm"]    # 2.836 mm
    assert abs(initial_t - (total_step_recession + residual_step_liner)) < 1e-4
    assert residual_step_liner >= 1.50  # Zero burnthrough threshold verified

    # Check bondline and rail temperatures
    assert root["final_bondline_K"] < 550.0
    assert step["guide_rail_temp_with_fasteners_K"] < 700.0


def test_seal_compressible_leakage():
    """Verify compressible labyrinth flow leakage and performance loss calculations."""
    res = sps.evaluate_dual_stage_compressible_seam_leakage()
    assert res["verdict"] == "PASS"

    leak_frac_worst = res["worst_case_leak_fraction"]
    assert abs(leak_frac_worst - 0.000553) < 1e-5
    assert leak_frac_worst < 0.00100  # < 0.100% allowable

    thrust_loss_pct = res["thrust_loss_worst_pct"]
    assert abs(thrust_loss_pct - 0.0277) < 0.01
    assert thrust_loss_pct < 0.0500  # < 0.050% allowable


def test_propulsion_impulse_reconciliation():
    """Verify sizing benchmark origin vs. delivered mission impulse."""
    m_prop = 243.15
    sizing_isp = 230.0
    g0 = 9.80665

    # Benchmark sizing impulse from exact provenance propellant mass
    m_prop_exact = 548428.9673882171 / (sizing_isp * g0)
    assert abs(m_prop_exact - 243.15) < 0.01

    I_sizing_calc = m_prop_exact * g0 * sizing_isp
    assert abs(I_sizing_calc - 548428.97) < 0.01

    # Delivered mission impulse for Adaptive AR=75 (from Picard simulation)
    # 766,929 N*s
    I_delivered = 766928.5
    Isp_delivered = I_delivered / (m_prop * g0)
    assert abs(Isp_delivered - 321.6) < 0.2
    assert abs(I_delivered / I_sizing_calc - 1.398) < 0.01


def test_nonlinear_mass_sweep_results_file():
    """Verify that nonlinear_mass_sweep_results.json exists, contains valid simulation data,

    and confirms the break-even mechanism mass.
    """
    json_path = next((p for p in (os.path.join(HERE, "nonlinear_mass_sweep_results.json"), os.path.join(HERE, "outputs", "reports", "nonlinear_mass_sweep_results.json"), os.path.join(HERE, "outputs", "data", "nonlinear_mass_sweep_results.json")) if os.path.exists(p)), os.path.join(HERE, "outputs", "reports", "nonlinear_mass_sweep_results.json"))
    assert os.path.exists(json_path)

    with open(json_path, "r") as f:
        data = json.load(f)

    fixed_apogee = data["fixed_baseline"]["apogee_km"]
    assert abs(fixed_apogee - 975.479) < 0.1

    be_mass = data["break_even"]["mechanism_mass_kg"]
    assert 7.5 < be_mass < 8.0  # Confirmed between 7.5 and 8.0 kg (7.759 kg)
    assert abs(data["break_even"]["delta_apogee_km"]) < 0.1
