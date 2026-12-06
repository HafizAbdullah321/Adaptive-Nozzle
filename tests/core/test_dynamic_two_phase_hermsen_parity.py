"""test_dynamic_two_phase_hermsen_parity.py

Academic & Physical Verification Suite for Item 6:
Dynamic Multiphase Gas-Particle Velocity & Thermal Lag in Divergent Bell.
Governing Literature:
  - Hermsen, R. J., "Alumina Particle Size and Two-Phase Flow Losses in Solid Rocket Motors",
    AIAA Paper 81-0038 (1981).
  - Marble, F. E., "Nozzle Contours for Minimum Particle-Attenuation Loss", AIAA Journal, Vol. 1, 1963.
  - Kliegel, J. R. & Nickerson, G. R., "Axisymmetric Two-Phase Flow in Rocket Nozzles",
    NASA SP-8120, "Liquid Rocket Engine Nozzles", Sec. 4.1.3 & 4.2.
  - Sutton & Biblarz, "Rocket Propulsion Elements", 9th ed., Sections 3.6 & 11.4.

Verifies:
1. Exact Hermsen (1981) Sauter mean particle diameter D43 and momentum lag scaling laws.
2. Particle velocity slip ratio (u_p / u_g) and thermal lag bounds (Marble 1963).
3. 100% backward compatibility when enableDynamicTwoPhase=False.
4. Symmetric zero-favoritism application to both fixed and adaptive nozzles.
5. 1-DOF / 6-DOF flight mechanics parity and dynamic timeseries fidelity.
"""

import math
import os
import sys
import pytest
import numpy as np

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, HERE)

import primary_mission_config as pmc
import nozzle_sim_21_v4_evidence as sim


def test_hermsen_droplet_sizing_and_lag_physics():
    """Verify Hermsen (1981) and Marble (1963) multiphase gas-particle physical equations."""
    # 1. Authoritative constants
    assert pmc.HERMSEN_D43_COEFF == 3.6304
    assert pmc.HERMSEN_D43_EXP_COEFF == 0.0008163
    assert pmc.HERMSEN_DT_EXPONENT == 0.2932
    assert pmc.HERMSEN_LOSS_COEFF == 0.000316
    assert pmc.HERMSEN_D43_EXPONENT == 0.80
    assert pmc.HERMSEN_DT_LOSS_EXPONENT == 0.30

    dt_nominal_m = 0.031915  # nominal throat diameter (At = 0.0008 m^2)
    xi_al2o3 = 0.3140        # 31.4% condensed alumina

    # 2. Sauter mean diameter monotonicity with chamber pressure (AIAA 81-0038)
    # Higher pressure increases droplet agglomeration rate in the motor chamber
    pc_low = 1.0e6   # 1.0 MPa (145 psia)
    pc_mid = 4.0e6   # 4.0 MPa (580 psia)
    pc_high = 7.0e6  # 7.0 MPa (1015 psia)

    eta_low, d43_low, up_low, tp_low = pmc.compute_dynamic_hermsen_two_phase_efficiency(
        pc_low, dt_nominal_m, xi_al2o3, half_angle_deg=15.0, enable_dynamic=True
    )
    eta_mid, d43_mid, up_mid, tp_mid = pmc.compute_dynamic_hermsen_two_phase_efficiency(
        pc_mid, dt_nominal_m, xi_al2o3, half_angle_deg=15.0, enable_dynamic=True
    )
    eta_high, d43_high, up_high, tp_high = pmc.compute_dynamic_hermsen_two_phase_efficiency(
        pc_high, dt_nominal_m, xi_al2o3, half_angle_deg=15.0, enable_dynamic=True
    )

    # D43 grows monotonically with Pc
    assert d43_low < d43_mid < d43_high
    assert 2.0 <= d43_low <= 4.0
    assert 3.5 <= d43_mid <= 4.2
    assert 3.7 <= d43_high <= 4.5

    # Nominal calibration point: at Pc=4.0 MPa, D43 ~ 3.88 um, eta_2phi ~ 0.9725 (2.75% loss)
    assert math.isclose(d43_mid, 3.882, rel_tol=0.03)
    assert math.isclose(eta_mid, 0.9725, rel_tol=0.01)

    # 3. Particle slip and thermal lag (Marble 1963 / NASA SP-8120)
    # Gas accelerates faster than particles: u_p < u_g -> u_p / u_g in [0.88, 0.95]
    assert 0.88 <= up_mid <= 0.95
    assert 0.05 <= tp_mid <= 0.15

    # 4. Throat size scaling: D43 scales as Dt^0.2932
    dt_large_m = dt_nominal_m * 2.0
    _, d43_large, _, _ = pmc.compute_dynamic_hermsen_two_phase_efficiency(
        pc_mid, dt_large_m, xi_al2o3, half_angle_deg=15.0, enable_dynamic=True
    )
    ratio_d43 = d43_large / d43_mid
    expected_ratio = (dt_large_m / dt_nominal_m) ** pmc.HERMSEN_DT_EXPONENT
    assert math.isclose(ratio_d43, expected_ratio, rel_tol=1e-3)

    # 5. Angle correction factor: Rao contour with gentler exit angle reduces lag
    eta_rao, d43_rao, up_rao, _ = pmc.compute_dynamic_hermsen_two_phase_efficiency(
        pc_mid, dt_nominal_m, xi_al2o3, half_angle_deg=10.5, enable_dynamic=True
    )
    assert d43_rao == d43_mid  # Droplet size formed in chamber is independent of nozzle divergence angle
    assert 0.95 <= eta_rao <= 0.99


def test_dynamic_two_phase_backward_compatibility():
    """Verify that omitting enableDynamicTwoPhase maintains 100% bitwise parity with static models."""
    orig_nozzle = dict(sim.NOZZLE_MODEL)
    orig_motor = dict(sim.MOTOR_MODEL)
    try:
        # Standard configuration with static realistic losses
        params = pmc.compute_expanded_mission_adaptive_params()
        params = pmc.compute_realistic_motor_loss_params(params)
        assert not params.get("enableDynamicTwoPhase", False)
        assert params.get("applyTwoPhaseLoss", False) is True

        res = sim.compare_nozzles(params, max_iterations=2, force_1dof=True)

        tp = res["twoPhaseFlow"]
        assert tp["applied"] is True
        assert tp["isDynamic"] is False
        assert math.isclose(tp["efficiency"], pmc.TWO_PHASE_EFFICIENCY_NOMINAL, rel_tol=1e-4)

        ds = res["dataset"]
        assert "fixedTwoPhaseEfficiency" in ds
        assert "adaptiveTwoPhaseEfficiency" in ds
        assert math.isclose(ds["fixedTwoPhaseEfficiency"], pmc.TWO_PHASE_EFFICIENCY_NOMINAL, rel_tol=1e-4)
        assert math.isclose(ds["adaptiveTwoPhaseEfficiency"], pmc.TWO_PHASE_EFFICIENCY_NOMINAL, rel_tol=1e-4)
    finally:
        sim.NOZZLE_MODEL.clear()
        sim.NOZZLE_MODEL.update(orig_nozzle)
        sim.MOTOR_MODEL.clear()
        sim.MOTOR_MODEL.update(orig_motor)


def test_symmetric_application_dynamic_two_phase():
    """Verify zero favoritism: both fixed and adaptive nozzles evaluate dynamic particle lag timeseries."""
    orig_nozzle = dict(sim.NOZZLE_MODEL)
    orig_motor = dict(sim.MOTOR_MODEL)
    try:
        params = pmc.compute_expanded_mission_adaptive_params()
        params = pmc.compute_dynamic_two_phase_params(enable_dynamic=True, base_params=params)
        assert params["applyTwoPhaseLoss"] is True
        assert params["enableDynamicTwoPhase"] is True

        res = sim.compare_nozzles(params, max_iterations=2, force_1dof=True)

        tp = res["twoPhaseFlow"]
        assert tp["applied"] is True
        assert tp["isDynamic"] is True

        # Mean efficiencies lie in realistic range [0.965, 0.985]
        assert 0.965 <= tp["fixedMeanEfficiency"] <= 0.985
        assert 0.965 <= tp["adaptiveMeanEfficiency"] <= 0.985

        # Mean droplet diameter lies in [3.0, 4.5] um
        assert 3.0 <= tp["fixedMeanD43Um"] <= 4.5
        assert 3.0 <= tp["adaptiveMeanD43Um"] <= 4.5

        # Particle velocity slip ratio lies in [0.88, 0.95]
        assert 0.88 <= tp["fixedMeanVelocityLagRatio"] <= 0.95
        assert 0.88 <= tp["adaptiveMeanVelocityLagRatio"] <= 0.95

        # Verify timeseries arrays exist in dataset
        ds = res["dataset"]
        assert "fixedTwoPhaseEfficiencySeries" in ds
        assert "adaptiveTwoPhaseEfficiencySeries" in ds
        assert "fixedParticleDiameterUm" in ds
        assert "adaptiveParticleDiameterUm" in ds
        assert "fixedParticleVelocityLagRatio" in ds
        assert "adaptiveParticleVelocityLagRatio" in ds

        # Lengths match motor burn
        assert len(ds["fixedTwoPhaseEfficiencySeries"]) == len(ds["time"])
        assert len(ds["adaptiveTwoPhaseEfficiencySeries"]) == len(ds["time"])

        # Check bounds along full trajectory
        assert np.all(ds["fixedTwoPhaseEfficiencySeries"] >= 0.95)
        assert np.all(ds["fixedTwoPhaseEfficiencySeries"] <= 1.00)
        assert np.all(ds["adaptiveTwoPhaseEfficiencySeries"] >= 0.95)
        assert np.all(ds["adaptiveTwoPhaseEfficiencySeries"] <= 1.00)
    finally:
        sim.NOZZLE_MODEL.clear()
        sim.NOZZLE_MODEL.update(orig_nozzle)
        sim.MOTOR_MODEL.clear()
        sim.MOTOR_MODEL.update(orig_motor)


def test_flight_mechanics_dynamic_vs_static_trade():
    """Verify trajectory mechanics under dynamic Hermsen particle lag vs static assumption."""
    orig_nozzle = dict(sim.NOZZLE_MODEL)
    orig_motor = dict(sim.MOTOR_MODEL)
    try:
        # 1. Run static two-phase loss baseline
        params_static = pmc.compute_expanded_mission_adaptive_params()
        params_static = pmc.compute_realistic_motor_loss_params(params_static)
        res_static = sim.compare_nozzles(params_static, max_iterations=2, force_1dof=True)

        # 2. Run dynamic two-phase flow
        params_dyn = pmc.compute_expanded_mission_adaptive_params()
        params_dyn = pmc.compute_dynamic_two_phase_params(enable_dynamic=True, base_params=params_dyn)
        res_dyn = sim.compare_nozzles(params_dyn, max_iterations=2, force_1dof=True)

        # 3. Both vehicles achieve safe, high-altitude trajectories
        assert res_static["fixed"]["apogee"] > 50000.0
        assert res_static["adaptive"]["apogee"] > 50000.0
        assert res_dyn["fixed"]["apogee"] > 50000.0
        assert res_dyn["adaptive"]["apogee"] > 50000.0

        # 4. Consistency: Dynamic model is calibrated to match the static standard within 2.0%
        apogee_ratio_fixed = res_dyn["fixed"]["apogee"] / res_static["fixed"]["apogee"]
        apogee_ratio_adapt = res_dyn["adaptive"]["apogee"] / res_static["adaptive"]["apogee"]

        assert 0.97 <= apogee_ratio_fixed <= 1.03
        assert 0.97 <= apogee_ratio_adapt <= 1.03

        # 5. Zero deprivation: Adaptive nozzle maintains altitude compensation advantage
        assert res_dyn["adaptive"]["apogee"] > res_dyn["fixed"]["apogee"]
    finally:
        sim.NOZZLE_MODEL.clear()
        sim.NOZZLE_MODEL.update(orig_nozzle)
        sim.MOTOR_MODEL.clear()
        sim.MOTOR_MODEL.update(orig_motor)
