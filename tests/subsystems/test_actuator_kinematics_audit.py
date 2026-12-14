"""test_actuator_kinematics_audit.py

Automated regression and verification test suite for the AR75 adaptive rocket nozzle
actuator kinematics, geometry, conversion chain, controller bounds, and 3-petal synchronization.
"""

import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import actuator_kinematics_model as akm
import primary_mission_config as pmc


@pytest.fixture
def geom():
    return akm.SlidingNozzleGeometry(
        At=pmc.THROAT_AREA_M2,
        AR0=pmc.AR0_PRIMARY,
        ARmax=pmc.ARMAX_PRIMARY,
        half_angle_deg=pmc.NOZZLE_HALF_ANGLE_DEG,
        lead_m=pmc.BALL_SCREW_LEAD_M,
        gearbox_ratio=pmc.PLANETARY_GEAR_RATIO,
        max_screw_rpm=pmc.BALL_SCREW_SPEED_LIMIT_RPM,
        max_stroke_accel_m_s2=1.30,
    )


def test_analytical_geometry_and_displacement_chain(geom):
    """Verify exact analytical geometry, boundary radii, and stroke trigonometry."""
    # Throat
    r_t_expected = math.sqrt(0.000800 / math.pi)
    assert math.isclose(geom.r_t, r_t_expected, rel_tol=1e-12)

    # Root and tip exit radii
    r_e0_expected = math.sqrt(pmc.AR0_PRIMARY * 0.000800 / math.pi)
    r_emax_expected = math.sqrt(pmc.ARMAX_PRIMARY * 0.000800 / math.pi)
    assert math.isclose(geom.r_e0, r_e0_expected, rel_tol=1e-12)
    assert math.isclose(geom.r_emax, r_emax_expected, rel_tol=1e-12)

    # Radial growth and strokes
    delta_r = r_emax_expected - r_e0_expected
    slant_expected = delta_r / math.sin(math.radians(15.0))
    axial_expected = delta_r / math.tan(math.radians(15.0))

    assert math.isclose(geom.delta_r_max, delta_r, rel_tol=1e-12)
    assert math.isclose(geom.slant_stroke_max, slant_expected, rel_tol=1e-12)
    assert math.isclose(geom.axial_stroke_max, axial_expected, rel_tol=1e-12)

    # Exact trigonometry: z = s * cos(alpha), delta_r = s * sin(alpha) = z * tan(alpha)
    assert math.isclose(geom.axial_stroke_max, geom.slant_stroke_max * math.cos(math.radians(15.0)), rel_tol=1e-12)
    assert math.isclose(geom.delta_r_max, geom.slant_stroke_max * math.sin(math.radians(15.0)), rel_tol=1e-12)
    assert math.isclose(geom.delta_r_max, geom.axial_stroke_max * math.tan(math.radians(15.0)), rel_tol=1e-12)


def test_area_to_stroke_conversion_derivatives(geom):
    """Verify dAe/ds and dAe/dz against finite differences and expose legacy formula error."""
    eps = 1e-6
    for s_val in np.linspace(0.01, geom.slant_stroke_max - 0.01, 10):
        Ae_val, AR_val, r_e_val = geom.slant_stroke_to_area(s_val)

        # Exact derived analytical derivatives
        dae_ds_anal = geom.dae_ds(Ae_val)
        dae_dz_anal = geom.dae_dz(Ae_val)

        # Expected analytical formulas
        assert math.isclose(dae_ds_anal, 2.0 * math.pi * r_e_val * math.sin(geom.alpha_rad), rel_tol=1e-12)
        assert math.isclose(dae_dz_anal, 2.0 * math.pi * r_e_val * math.tan(geom.alpha_rad), rel_tol=1e-12)

        # Numerical central difference
        Ae_plus, _, _ = geom.slant_stroke_to_area(s_val + eps)
        Ae_minus, _, _ = geom.slant_stroke_to_area(s_val - eps)
        dae_ds_num = (Ae_plus - Ae_minus) / (2.0 * eps)
        assert math.isclose(dae_ds_anal, dae_ds_num, rel_tol=1e-5)

        z_val = s_val * geom.cos_alpha
        Ae_z_plus, _, _ = geom.axial_stroke_to_area(z_val + eps)
        Ae_z_minus, _, _ = geom.axial_stroke_to_area(z_val - eps)
        dae_dz_num = (Ae_z_plus - Ae_z_minus) / (2.0 * eps)
        assert math.isclose(dae_dz_anal, dae_dz_num, rel_tol=1e-5)

    # Legacy formula check: totalPanelArea / stroke was 0.629 m^2/m
    legacy_factor = pmc.TOTAL_ANNULAR_WETTED_AREA_M2 / geom.slant_stroke_max
    assert legacy_factor > 2.5 * geom.dae_ds(geom.Aemax)
    assert legacy_factor > 6.0 * geom.dae_ds(geom.Ae0)


def test_ball_screw_kinematic_transmission_no_slip(geom):
    """Verify purely kinematic screw transmission (v = lead * RPM / 60) without spurious efficiency terms."""
    v_test = 0.050  # 50 mm/s
    lead = geom.lead_m  # 0.016 m/rev

    # Screw RPM = (v / lead) * 60
    rpm_screw = (v_test / lead) * 60.0
    assert math.isclose(rpm_screw, 187.5, rel_tol=1e-6)

    # Screw angular speed omega = 2*pi*v / lead
    omega_screw = (2.0 * math.pi * v_test) / lead
    assert math.isclose(omega_screw, 19.634954, rel_tol=1e-5)

    # Motor rotor speed across 15:1 gearhead
    rpm_motor = geom.gearbox_ratio * rpm_screw
    omega_motor = geom.gearbox_ratio * omega_screw
    assert math.isclose(rpm_motor, 2812.5, rel_tol=1e-6)
    assert math.isclose(omega_motor, 15.0 * 19.634954, rel_tol=1e-5)

    # Speed limit: 300 RPM screw ceiling => 80 mm/s linear speed
    v_max = lead * (300.0 / 60.0)
    assert math.isclose(geom.max_linear_speed_m_s, 0.08000, rel_tol=1e-6)
    assert math.isclose(geom.max_linear_speed_m_s, v_max, rel_tol=1e-6)


def test_acceleration_and_inertial_limits(geom):
    """Verify maximum linear and motor angular acceleration limits."""
    a_max = geom.max_stroke_accel  # 1.30 m/s^2
    lead = geom.lead_m

    # Screw angular acceleration: 2*pi*a / lead
    alpha_screw = (2.0 * math.pi * a_max) / lead
    assert math.isclose(alpha_screw, 510.5088, rel_tol=1e-4)

    # Motor angular acceleration: 15 * alpha_screw
    alpha_motor = geom.gearbox_ratio * alpha_screw
    assert math.isclose(alpha_motor, 7657.632, rel_tol=1e-4)
    assert math.isclose(geom.max_motor_alpha_rad_s2, alpha_motor, rel_tol=1e-4)


def test_controller_instantaneous_step_command_rejection(geom):
    """Verify that the controller cannot command an instantaneous jump in nozzle area."""
    n = 200
    t = np.linspace(0.0, 2.0, n)
    # Instantaneous step command: target area jumps from Ae0 to Aemax at t = 0+
    target = np.full(n, geom.Aemax)

    sim = akm.simulate_bounded_sliding_actuator(t, target, geom, tau_s=0.050)

    # Initial area must strictly equal Ae0 (zero step jump)
    assert math.isclose(sim["actual_area_m2"][0], geom.Ae0, rel_tol=1e-12)
    assert math.isclose(sim["actual_AR"][0], geom.AR0, rel_tol=1e-12)
    assert sim["slant_stroke_s_m"][0] == 0.0
    assert sim["velocity_s_m_s"][0] == 0.0

    # Over the first timestep dt = 0.0101s, stroke growth is bounded by acceleration
    dt = t[1] - t[0]
    max_first_step_v = geom.max_stroke_accel * dt
    assert sim["velocity_s_m_s"][1] <= max_first_step_v + 1e-9

    # Velocity and acceleration stay bounded throughout response
    assert np.all(np.abs(sim["velocity_s_m_s"]) <= geom.max_linear_speed_m_s + 1e-9)
    assert np.all(np.abs(sim["acceleration_s_m_s2"]) <= geom.max_stroke_accel + 1e-9)


def test_mechanical_endstops_and_displacement_bounds(geom):
    """Verify that displacement is clamped strictly within [0, s_max] and [Ae0, Aemax]."""
    n = 200
    t = np.linspace(0.0, 5.0, n)

    # Command extreme out-of-bounds target (Ae = 0.5 * Ae0 and Ae = 2.0 * Aemax)
    target = np.full(n, 2.0 * geom.Aemax)
    sim = akm.simulate_bounded_sliding_actuator(t, target, geom, tau_s=0.050)

    assert np.all(sim["slant_stroke_s_m"] >= 0.0)
    assert np.all(sim["slant_stroke_s_m"] <= geom.slant_stroke_max + 1e-9)
    assert np.all(sim["axial_stroke_z_m"] >= 0.0)
    assert np.all(sim["axial_stroke_z_m"] <= geom.axial_stroke_max + 1e-9)
    assert np.all(sim["actual_AR"] >= geom.AR0 - 1e-9)
    assert np.all(sim["actual_AR"] <= geom.ARmax + 1e-9)


def test_three_petal_synchronization_and_symmetry(geom):
    """Verify three-petal synchronization skew and nozzle geometric symmetry."""
    n = 500
    t = np.linspace(0.0, pmc.BURN_DURATION_S, n)
    target = np.linspace(geom.Ae0, geom.Aemax, n)

    sim = akm.simulate_bounded_sliding_actuator(t, target, geom, tau_s=0.050)
    sync = akm.simulate_three_petal_synchronization(
        t_arr=t,
        s_nom=sim["slant_stroke_s_m"],
        vs_nom=sim["velocity_s_m_s"],
        geom=geom,
        tie_ring_EI=875.0,
        tie_ring_radius_R=0.155,
        delta_mu_friction=0.05,
        normal_force_per_petal_N=pmc.INTEGRATED_NORMAL_FORCE_PER_PETAL_N,
        servo_timing_jitter_s=0.001,
    )

    # Synchronization skew must stay well below 0.200 mm rail binding limit
    assert sync["max_sync_error_mm"] < 0.100  # Expected ~ 0.025 mm
    assert sync["sync_safety_factor"] >= 2.0  # SF ~ 7.98
    assert sync["verdict"] == "PASS"

    # Radial exit asymmetry must be under 0.030 mm
    assert sync["radial_asymmetry_max_mm"] < 0.030

    # Symmetry percentage must exceed 99.9%
    assert sync["min_symmetry_percent"] >= 99.90


def test_initial_area_consistency_and_zero_jump(geom):
    """Verify that initial actual area matches authoritative AR0 with zero initial jump."""
    chain = akm.trace_kinematic_chain(
        Ae=geom.Ae0,
        dAe_dt=0.0,
        d2Ae_dt2=0.0,
        geom=geom,
    )
    assert math.isclose(chain["AR"], pmc.AR0_PRIMARY, rel_tol=1e-12)
    assert chain["slant_stroke_s_m"] == 0.0
    assert chain["axial_stroke_z_m"] == 0.0
    assert chain["radial_growth_m"] == 0.0
    assert chain["v_slant_m_s"] == 0.0
    assert chain["a_slant_m_s2"] == 0.0
    assert chain["screw_speed_rpm"] == 0.0
    assert chain["motor_speed_rpm"] == 0.0

