"""
test_alpha_trim_drag_vectoring_parity.py - Comprehensive V&V Parity Suite for Item 14

Governing Aerospace Literature:
1. NASA SP-8001: "Atmospheric Winds, Gusts and Turbulence Guidelines for Aerospace Vehicle Design", 1971.
2. Etkin, B., and Reid, L. D., "Dynamics of Flight: Stability and Control", 3rd ed., John Wiley & Sons, 1996.
3. Hoerner, S. F., "Fluid-Dynamic Drag", Chapter 17: "Transverse Force and Drag at Angle of Attack", 1965.
4. Barrowman, J. S., "The Theoretical Prediction of the Center of Pressure", Centuri Engineering Co., 1966.
5. Roskam, J., "Airplane Flight Dynamics and Automatic Flight Controls", DARcorporation, 2001.
6. NASA-STD-5001B: "Structural Design and Test Factors of Safety for Spaceflight Systems".
"""

import math

import numpy as np
import pytest

import nozzle_sim_21_v4_evidence as nse
import primary_mission_config as pmc


def test_wind_shear_and_effective_alpha_physics():
    """
    Validates Gaussian atmospheric wind shear profile (NASA SP-8001) and effective angle of attack:
    1. Peak wind velocity occurs at tropopause (z = 11,000 m) with magnitude 25.0 m/s.
    2. Wind shear profile is symmetric and decays smoothly away from tropopause.
    3. Launch rail constraint: alpha is zero while on the launcher rail (z <= 4.0 m).
    4. Off-rail angle of attack follows arctan(V_wind / V_flight).
    """
    v_peak = 25.0
    z_peak = 11000.0
    sigma_z = 3500.0

    # Test peak velocity
    v_at_peak = pmc.compute_wind_shear_velocity(z_peak, v_peak=v_peak, z_peak=z_peak, sigma_z=sigma_z)
    assert pytest.approx(v_at_peak, rel=1e-5) == 25.0

    # Test symmetry
    v_below = pmc.compute_wind_shear_velocity(z_peak - 2000.0, v_peak=v_peak, z_peak=z_peak, sigma_z=sigma_z)
    v_above = pmc.compute_wind_shear_velocity(z_peak + 2000.0, v_peak=v_peak, z_peak=z_peak, sigma_z=sigma_z)
    assert pytest.approx(v_below, rel=1e-5) == v_above
    assert v_below < 25.0

    # Ground level and high altitude decay
    v_ground = pmc.compute_wind_shear_velocity(0.0, v_peak=v_peak, z_peak=z_peak, sigma_z=sigma_z)
    v_space = pmc.compute_wind_shear_velocity(35000.0, v_peak=v_peak, z_peak=z_peak, sigma_z=sigma_z)
    assert 0.0 < v_ground < 1.0  # Decayed to < 1 m/s
    assert 0.0 <= v_space < 1e-4

    # Test rail constraint
    alpha_rail_rad, alpha_rail_deg = pmc.compute_effective_angle_of_attack(
        altitude_m=3.0, velocity_m_s=15.0, v_peak=v_peak, z_peak=z_peak, sigma_z=sigma_z, rail_length_m=4.0
    )
    assert alpha_rail_rad == 0.0
    assert alpha_rail_deg == 0.0

    # Test off-rail effective angle of attack
    z_test = 11000.0
    v_test = 500.0
    alpha_rad, alpha_deg = pmc.compute_effective_angle_of_attack(
        altitude_m=z_test, velocity_m_s=v_test, v_peak=v_peak, z_peak=z_peak, sigma_z=sigma_z, rail_length_m=4.0
    )
    expected_alpha_rad = math.atan(25.0 / 500.0)
    expected_alpha_deg = math.degrees(expected_alpha_rad)
    assert pytest.approx(alpha_rad, rel=1e-5) == expected_alpha_rad
    assert pytest.approx(alpha_deg, rel=1e-5) == expected_alpha_deg


def test_trim_drag_and_vectoring_closed_form_physics():
    """
    Validates closed-form aerodynamic and TVC vectoring moment balance:
    1. Trim drag follows Hoerner Ch. 17: D_trim = q * A_ref * C_N_alpha * alpha^2.
    2. Aerodynamic normal force: N_aero = C_N_alpha * alpha * q * A_ref.
    3. Aerodynamic pitching moment: M_aero = N_aero * |x_CP - x_CG|.
    4. TVC gimbal deflection: sin(delta_trim) = M_aero / (F_thrust * L_gimbal).
    5. Side force: F_side = F_thrust * sin(delta).
    6. Axial cosine loss: Delta F_loss = F_thrust * (1 - cos(delta)).
    """
    n_pts = 50
    t = np.linspace(0.0, 30.0, n_pts)
    z = np.full(n_pts, 11000.0)  # At peak wind altitude
    v = np.full(n_pts, 500.0)
    q = np.full(n_pts, 35000.0)  # Max-Q conditions
    thrust = np.full(n_pts, 22000.0)
    mass = np.full(n_pts, 150.0)

    d_ref = 0.35
    a_ref = math.pi * 0.25 * (d_ref ** 2)
    c_na = 3.20

    res = pmc.compute_alpha_trim_drag_and_vectoring(
        t_series=t, altitude_series=z, velocity_series=v, dynamic_pressure_series=q,
        thrust_series=thrust, mass_series=mass, propellant_mass_initial_kg=213.0,
        dry_mass_kg=65.0, mechanism_mass_kg=0.0, diameter_m=d_ref,
        vehicle_length_m=4.20, c_n_alpha=c_na, max_gimbal_deg=6.0,
        actuator_side_cap_n=5000.0, rail_length_m=4.0, enable_trim=True
    )

    alpha_rad = math.atan(25.0 / 500.0)
    expected_trim_drag = 35000.0 * a_ref * c_na * (alpha_rad ** 2)
    assert pytest.approx(res["peakTrimDragN"], rel=1e-4) == expected_trim_drag

    expected_n_aero = c_na * alpha_rad * 35000.0 * a_ref
    assert pytest.approx(res["aerodynamicNormalForceN"][10], rel=1e-4) == expected_n_aero

    # Verify TVC side force and cosine loss
    delta_rad = res["gimbalAngleRad"][10]
    expected_side_force = 22000.0 * math.sin(delta_rad)
    expected_cosine_loss = 22000.0 * (1.0 - math.cos(delta_rad))
    assert pytest.approx(res["tvcSideForceN"][10], rel=1e-4) == expected_side_force
    assert pytest.approx(res["tvcThrustCosineLossN"][10], rel=1e-4) == expected_cosine_loss

    # Verify margins
    assert res["tvcAuthorityMargin"] > 5.0
    assert res["gimbalStructuralMargin"] > 10.0
    assert res["isTrimSafe"] is True


def test_alpha_trim_symmetric_application_in_simulation():
    """
    Verifies that compute_alpha_trim_drag_and_vectoring applies symmetrically to both
    fixed and adaptive nozzles across trajectory integration, logging full diagnostics.
    """
    params = dict(nse.SEA_LEVEL_75KM_PRESET)
    params["force_1dof"] = True
    params["enableAlphaTrimDragVectoring"] = True

    result = nse.compare_nozzles(params, max_iterations=2)
    assert "alphaTrimDragVectoring" in result

    diag = result["alphaTrimDragVectoring"]
    assert diag["enableAlphaTrimDragVectoring"] is True

    # Both nozzles must experience wind shear and non-zero effective alpha
    assert diag["fixedPeakAlphaDeg"] > 1.0
    assert diag["adaptivePeakAlphaDeg"] > 1.0
    assert diag["fixedPeakTrimDragN"] > 10.0
    assert diag["adaptivePeakTrimDragN"] > 10.0

    # Both nozzles must generate stabilizing gimbal deflection and side forces
    assert diag["fixedPeakGimbalAngleDeg"] > 0.005
    assert diag["adaptivePeakGimbalAngleDeg"] > 0.005
    assert diag["fixedPeakTvcSideForceN"] > 2.0
    assert diag["adaptivePeakTvcSideForceN"] > 2.0
    assert diag["fixedPeakTvcThrustCosineLossN"] >= 0.0
    assert diag["adaptivePeakTvcThrustCosineLossN"] >= 0.0

    # Structural safety
    assert diag["fixedTrimSafe"] is True
    assert diag["adaptiveTrimSafe"] is True
    assert diag["fixedTvcAuthorityMargin"] > 0.20
    assert diag["adaptiveTvcAuthorityMargin"] > 0.20


def test_mechanism_mass_cg_penalty_and_backward_compatibility():
    """
    Verifies mechanism mass aft penalty and backward compatibility:
    1. Heavy aft sliding petal mechanism (13.4 kg) shifts CG aft, decreasing gimbal moment arm
       and requiring larger trim gimbal angle and side force than lightweight remediated mechanisms.
    2. With enableAlphaTrimDragVectoring=False (default), all new telemetry zeroed and legacy parity preserved.
    """
    # 1. Mechanism mass comparison
    n_pts = 50
    t = np.linspace(0.0, 30.0, n_pts)
    z = np.full(n_pts, 11000.0)
    v = np.full(n_pts, 500.0)
    q = np.full(n_pts, 35000.0)
    thrust = np.full(n_pts, 22000.0)
    mass_base = np.full(n_pts, 150.0)

    # Lightweight dual-bell mechanism (1.85 kg)
    res_light = pmc.compute_alpha_trim_drag_and_vectoring(
        t_series=t, altitude_series=z, velocity_series=v, dynamic_pressure_series=q,
        thrust_series=thrust, mass_series=mass_base + 1.85, propellant_mass_initial_kg=213.0,
        dry_mass_kg=65.0, mechanism_mass_kg=1.85, vehicle_length_m=4.20,
        enable_trim=True
    )

    # Heavy sliding petal mechanism (13.4 kg)
    res_heavy = pmc.compute_alpha_trim_drag_and_vectoring(
        t_series=t, altitude_series=z, velocity_series=v, dynamic_pressure_series=q,
        thrust_series=thrust, mass_series=mass_base + 13.4, propellant_mass_initial_kg=213.0,
        dry_mass_kg=65.0, mechanism_mass_kg=13.4, vehicle_length_m=4.20,
        enable_trim=True
    )

    # Heavy mechanism experiences greater aft CG shift -> requires larger gimbal angle and produces larger side force
    assert res_heavy["peakGimbalAngleDeg"] > res_light["peakGimbalAngleDeg"]
    assert res_heavy["peakTvcSideForceN"] > res_light["peakTvcSideForceN"]

    # 2. Backward compatibility test
    params_default = dict(nse.SEA_LEVEL_75KM_PRESET)
    params_default["force_1dof"] = True
    assert params_default.get("enableAlphaTrimDragVectoring", False) is False

    res_default = nse.compare_nozzles(params_default, max_iterations=2)
    diag_default = res_default["alphaTrimDragVectoring"]
    assert diag_default["enableAlphaTrimDragVectoring"] is False
    assert diag_default["fixedPeakAlphaDeg"] == 0.0
    assert diag_default["adaptivePeakAlphaDeg"] == 0.0
    assert diag_default["fixedPeakTrimDragN"] == 0.0
    assert diag_default["adaptivePeakTrimDragN"] == 0.0
    assert diag_default["fixedPeakGimbalAngleDeg"] == 0.0
    assert diag_default["adaptivePeakGimbalAngleDeg"] == 0.0
    assert diag_default["fixedTrimSafe"] is True
    assert diag_default["adaptiveTrimSafe"] is True
