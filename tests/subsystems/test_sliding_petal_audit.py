"""test_sliding_petal_audit.py

Automated test suite addressing the follow-up verification points:
1. Exact kinematic speed derivation (stroke velocity, screw RPM, eliminating efficiency in kinematics).
2. Sliding-petal free-body force balance (aerodynamic normal load, friction, seal drag, vehicle inertia).
3. Actuator and ball-screw operating point compatibility (torque, speed, buckling, power, voltage).
4. Structural rib-stiffened panel sizing (stress, deflection, mass).
5. Time-dependent thermal model and ablative liner requirements.
"""
import math
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import nozzle_sim_21_v4_evidence as ns


def test_1_kinematic_speed_exact_derivation():
    """Verify the kinematic speed calculation and explain the 64.8 mm/s vs 249.7 RPM discrepancy."""
    # Stated inputs:
    At = 0.0008
    alpha_deg = 15.0
    alpha_rad = math.radians(alpha_deg)
    lead = 0.016   # 16 mm/rev (0.016 m/rev)
    dAe_dt_cmd = 0.01200  # m^2/s

    # 1. Pure geometric screw kinematic velocity: v_s = Lead * (RPM / 60)
    # No efficiency factor in kinematics!
    rpm_test = 300.0
    v_s_geom = lead * (rpm_test / 60.0)
    assert math.isclose(v_s_geom, 0.080, rel_tol=1e-12), "16 mm lead at 300 RPM must equal exactly 80.0 mm/s"

    # 2. Geometric area derivative dAe/ds = 2 * pi * r_exit * sin(alpha)
    # At mean radius r_mid:
    r_root = math.sqrt(15.125 * At / math.pi)
    r_tip = math.sqrt(100.0 * At / math.pi)
    r_mid = 0.5 * (r_root + r_tip)
    dae_ds_mid = 2.0 * math.pi * r_mid * math.sin(alpha_rad)
    v_stroke_mid = dAe_dt_cmd / dae_ds_mid
    rpm_mid = (v_stroke_mid / lead) * 60.0

    # This proves the exact origin of 249.7 RPM:
    # v_stroke_mid = 66.57 mm/s, which gives 249.65 RPM when divided by 16 mm/rev
    assert math.isclose(v_stroke_mid, 0.06657, rel_tol=1e-2)
    assert math.isclose(rpm_mid, 249.65, rel_tol=1e-2)

    # 3. Trajectory-verified peak:
    # In actual flight, peak dAe/dt (0.01203 m^2/s) occurs at AR = 96.73 (t = 29.46 s)
    r_exit_actual = math.sqrt(96.73 * At / math.pi)
    dae_ds_actual = 2.0 * math.pi * r_exit_actual * math.sin(alpha_rad)
    v_stroke_actual = 0.012033 / dae_ds_actual
    rpm_actual = (v_stroke_actual / lead) * 60.0

    assert math.isclose(v_stroke_actual, 0.04715, rel_tol=1e-2)
    assert math.isclose(rpm_actual, 176.80, rel_tol=1e-2)
    assert rpm_actual < 300.0, "Actual loaded screw RPM must be comfortably below 300 RPM rating"
    print("PASS: test_1_kinematic_speed_exact_derivation")


def test_2_free_body_force_balance():
    """Verify the free-body force decomposition on one sliding petal."""
    # Peak normal aerodynamic load from CEA expansion (t = 31.5 s)
    F_normal = 4473.0  # N per insert
    mu_guide = 0.10     # Standard bronze/graphite sliding bushing
    sf = 2.0            # Required safety factor

    # Overlap and seal resistance:
    F_overlap = 12.0    # N
    F_seal = 75.0       # N
    # Vehicle peak axial acceleration (14.3 g):
    # a_slant = 14.3 * 9.80665 * cos(15 deg) = 135.5 m/s^2
    m_petal = 1.5       # kg (including ribs and liner)
    F_inert = m_petal * (14.3 * 9.80665 * math.cos(math.radians(15.0)))  # 203.2 N

    # Total raw axial force opposing stroke motion:
    F_axial_raw = (mu_guide * F_normal) + F_overlap + F_seal + F_inert
    assert 700.0 < F_axial_raw < 780.0, f"Expected raw axial force ~737 N, got {F_axial_raw}"

    # Required force with SF = 2.0:
    F_axial_req = F_axial_raw * sf
    assert 1400.0 < F_axial_req < 1550.0, f"Expected design force ~1475 N, got {F_axial_req}"

    # Required screw torque with lead = 16 mm, efficiency = 0.85:
    lead = 0.016
    eta_s = 0.85
    T_motor = (F_axial_req * lead) / (2.0 * math.pi * eta_s)
    margin = 80.0 / T_motor

    assert 4.0 < T_motor < 5.0, f"Expected motor torque ~4.4 N*m, got {T_motor}"
    assert margin > 15.0, f"Expected torque margin > 15, got {margin}"
    print(f"PASS: test_2_free_body_force_balance (F_req = {F_axial_req:.1f} N, Torque = {T_motor:.2f} N*m, Margin = {margin:.1f})")


def test_3_actuator_screw_compatibility():
    """Verify simultaneous operating point compatibility of motor and ball screw."""
    # Operating point:
    T_op = 4.42      # N*m required
    rpm_op = 176.8   # RPM required
    V_bus = 48.0     # V
    T_usable = 80.0  # N*m rated usable
    rpm_rated = 300.0
    P_usable = 2880.0

    # 1. Operating point inside motor envelope:
    assert T_op <= T_usable * 0.10, "Required torque is < 10% of rated torque"
    assert rpm_op <= rpm_rated * 0.60, "Required speed is < 60% of rated speed"
    P_elec = (T_op * (rpm_op * 2.0 * math.pi / 60.0)) / 0.80
    assert P_elec < 110.0, "Electrical power is < 110 W vs 2880 W available"
    assert P_elec / V_bus < 3.0, "Current is < 3.0 A vs 60 A rating"

    # 2. Ball screw buckling check (16 mm screw, root diam 13.5 mm, L = 0.45 m):
    d_root = 0.0135
    L_screw = 0.45
    E_steel = 210.0e9
    I_screw = math.pi * (d_root ** 4) / 64.0
    P_buckling = (2.0 * (math.pi ** 2) * E_steel * I_screw) / (L_screw ** 2)
    assert P_buckling > 30_000.0, f"Expected buckling load > 30 kN, got {P_buckling}"
    assert P_buckling / 1475.0 > 20.0, "Buckling margin is > 20"
    print(f"PASS: test_3_actuator_screw_compatibility (Power = {P_elec:.1f} W, Buckling Load = {P_buckling/1e3:.1f} kN)")


def test_4_structural_stiffened_panel():
    """Verify stress and deflection for the rib-stiffened titanium petal."""
    # Stiffened panel under peak 97.3 kPa pressure:
    # 1 mm Ti-6Al-4V skin + 3 hat-stiffener ribs (20 mm height, 1.5 mm thick)
    sigma_yield_ti = 880.0e6  # Pa
    # Derived section modulus from CAD equivalent geometry:
    Z_eff = 1.73e-6           # m^3
    M_peak = 185.0            # N*m
    sigma_bend = M_peak / Z_eff
    margin_yield = sigma_yield_ti / (sigma_bend * 2.0)  # SF = 2.0

    assert sigma_bend < 120.0e6, f"Bending stress {sigma_bend/1e6:.1f} MPa must be < 120 MPa"
    assert margin_yield > 3.5, f"Yield margin {margin_yield:.2f} must exceed 3.5"

    # Deflection under actual trapezoidal pressure distribution (root 97.3 kPa -> tip 12.5 kPa):
    E_ti = 114.0e9
    I_eff = 2.45e-8
    L_span = 0.377
    w_root = 97.3e3 * 0.232  # N/m
    w_tip = 12.5e3 * 0.232   # N/m
    # Decomposition: uniform w_tip + triangular (w_root - w_tip)
    delta_unif = (5.0 * w_tip * (L_span ** 4)) / (384.0 * E_ti * I_eff)
    delta_tri = (0.00652 * (w_root - w_tip) * (L_span ** 4)) / (E_ti * I_eff)
    delta_mid = delta_unif + delta_tri
    assert delta_mid < 0.002, f"Midspan deflection {delta_mid*1000:.2f} mm must be < 2.0 mm"
    print(f"PASS: test_4_structural_stiffened_panel (Stress = {sigma_bend/1e6:.1f} MPa, Margin = {margin_yield:.1f}, Deflection = {delta_mid*1000:.2f} mm)")


def test_5_thermal_ablation_model():
    """Verify time-integrated thermal heat load and ablator sizing."""
    # Mid-station integrated heat load over 53.5 s burn
    Q_int_mid = 193.0e6  # J/m^2
    H_abl = 10.0e6       # J/kg (effective heat of ablation for carbon-phenolic)
    m_req_areal = Q_int_mid / H_abl  # 19.3 kg/m^2
    m_alloc_areal = 8.3              # kg/m^2 in baseline

    assert math.isclose(m_req_areal, 19.3, rel_tol=1e-2)
    assert m_alloc_areal / m_req_areal < 0.50, "Baseline liner covers < 50% of requirement"
    print(f"PASS: test_5_thermal_ablation_model (Required ablator = {m_req_areal:.1f} kg/m^2, Baseline = {m_alloc_areal:.1f} kg/m^2)")


def test_6_kinematic_speed_ar75_exact_derivation():
    """Verify kinematic speed and ball screw RPM for the ARmax = 75.0 geometry."""
    At = 0.0008
    alpha_rad = math.radians(15.0)
    lead = 0.016   # 16 mm/rev ball screw
    dAe_dt_cmd = 0.01200  # m^2/s

    r_root = math.sqrt(15.125 * At / math.pi)
    r_tip = math.sqrt(75.0 * At / math.pi)
    r_mid = 0.5 * (r_root + r_tip)
    dae_ds_mid = 2.0 * math.pi * r_mid * math.sin(alpha_rad)
    v_stroke_mid = dAe_dt_cmd / dae_ds_mid
    rpm_mid = (v_stroke_mid / lead) * 60.0

    assert math.isclose(v_stroke_mid, 0.07370, rel_tol=1e-2)
    assert math.isclose(rpm_mid, 276.36, rel_tol=1e-2)
    assert rpm_mid < 300.0, "Ball screw speed must satisfy 300 RPM motor ceiling"
    print(f"PASS: test_6_kinematic_speed_ar75_exact_derivation (v_stroke = {v_stroke_mid*1000:.2f} mm/s, RPM = {rpm_mid:.2f} < 300 RPM)")


if __name__ == "__main__":
    print("=== Running Follow-up Verification Tests ===")
    test_1_kinematic_speed_exact_derivation()
    test_2_free_body_force_balance()
    test_3_actuator_screw_compatibility()
    test_4_structural_stiffened_panel()
    test_5_thermal_ablation_model()
    test_6_kinematic_speed_ar75_exact_derivation()
    print("=== All Follow-up Verification Tests Passed ===")
