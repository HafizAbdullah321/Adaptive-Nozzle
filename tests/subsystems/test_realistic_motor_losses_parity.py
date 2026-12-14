"""test_realistic_motor_losses_parity.py

Academic & Physical Verification Suite for Fix 5:
Solid Motor Multiphase Particle Lag & Divergence Realism Standard.

Verifies:
1. Exact theoretical calculation of conical divergence factor lambda = 0.5 * (1 + cos(alpha)) = 0.982963.
2. Exact Hermsen (1981) correlation for 18% aluminized propellant (eta_2phi = 0.97250).
3. Combined momentum efficiency eta_mom = lambda * eta_2phi = 0.955931.
4. Symmetric application to both fixed and adaptive nozzles with zero favoritism or discrimination.
5. Absolute mathematical parity (0.000% difference) at ARmax = AR0 under realistic losses.
6. Decoupling of momentum thrust losses from pressure thrust and strict propellant mass conservation.
"""

import math
import os
import sys

import numpy as np

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, HERE)

from test_phase1_remediation import get_base_params

import nozzle_sim_21_v4_evidence as sim
import primary_mission_config as pmc


def _trapz_compat(y, x):
    """Trapezoidal integration using NumPy."""
    return float(np.trapezoid(y, x))


def test_realistic_motor_loss_configuration_constants():
    """Verify authoritative constants and configuration helper in primary_mission_config.py."""
    assert hasattr(pmc, "REALISTIC_ALUMINA_MASS_FRACTION")
    assert math.isclose(pmc.REALISTIC_ALUMINA_MASS_FRACTION, 0.3140, rel_tol=1e-6)

    assert hasattr(pmc, "REALISTIC_CONICAL_HALF_ANGLE_DEG")
    assert math.isclose(pmc.REALISTIC_CONICAL_HALF_ANGLE_DEG, 15.0, rel_tol=1e-6)

    assert hasattr(pmc, "REALISTIC_CONICAL_DIVERGENCE_FACTOR")
    expected_lambda = 0.5 * (1.0 + math.cos(math.radians(15.0)))
    assert math.isclose(pmc.REALISTIC_CONICAL_DIVERGENCE_FACTOR, expected_lambda, rel_tol=1e-9)

    cfg = pmc.REALISTIC_MULTIPHASE_DIVERGENCE_CONFIG
    assert cfg["applyConicalDivergence"] is True
    assert math.isclose(cfg["skirtHalfAngleDeg"], 15.0, rel_tol=1e-6)
    assert math.isclose(cfg["nozzleDivergenceLoss"], expected_lambda, rel_tol=1e-6)
    assert cfg["applyTwoPhaseLoss"] is True
    assert math.isclose(cfg["condensedMassFraction"], 0.3140, rel_tol=1e-6)
    assert math.isclose(cfg["twoPhaseFlowLoss"], 0.97250, rel_tol=1e-6)

    p_realistic = pmc.compute_realistic_motor_loss_params({"test_key": 42})
    assert p_realistic["test_key"] == 42
    assert p_realistic["applyConicalDivergence"] is True
    assert p_realistic["applyTwoPhaseLoss"] is True


def test_realistic_losses_symmetric_dataset_reporting():
    """Verify that both fixed and adaptive nozzles report symmetric divergence and two-phase factors."""
    p = get_base_params()
    p["dryMass"] = 60.0
    p["actuatorMass"] = 0.0
    p["fixedContourType"] = "conical"
    p["adaptiveContourType"] = "conical"
    p["enableDynamicTwoPhase"] = False
    p = pmc.compute_realistic_motor_loss_params(p)

    res = sim.compare_nozzles(p, max_iterations=2, force_1dof=True)
    ds = res["dataset"]

    # Verify fixed nozzle divergence and two-phase metrics in dataset
    assert "fixedDivergenceFactor" in ds
    assert "fixedTwoPhaseEfficiency" in ds
    assert math.isclose(ds["fixedDivergenceFactor"], pmc.REALISTIC_CONICAL_DIVERGENCE_FACTOR, rel_tol=1e-4)
    assert math.isclose(ds["fixedTwoPhaseEfficiency"], pmc.TWO_PHASE_EFFICIENCY_NOMINAL, rel_tol=1e-4)

    # Verify adaptive nozzle symmetric reporting in dataset
    assert "adaptiveDivergenceFactor" in ds
    assert "adaptiveTwoPhaseEfficiency" in ds
    assert math.isclose(ds["adaptiveDivergenceFactor"], pmc.REALISTIC_CONICAL_DIVERGENCE_FACTOR, rel_tol=1e-4)
    assert math.isclose(ds["adaptiveTwoPhaseEfficiency"], pmc.TWO_PHASE_EFFICIENCY_NOMINAL, rel_tol=1e-4)

    # Verify summary dictionaries
    assert res["twoPhaseFlow"]["applied"] is True
    assert math.isclose(res["twoPhaseFlow"]["efficiency"], pmc.TWO_PHASE_EFFICIENCY_NOMINAL, rel_tol=1e-4)
    assert "conicalDivergence" in res
    assert res["conicalDivergence"]["applied"] is True
    assert math.isclose(res["conicalDivergence"]["factor"], pmc.REALISTIC_CONICAL_DIVERGENCE_FACTOR, rel_tol=1e-4)


def test_realistic_losses_exact_parity_at_armax_equals_ar0():
    """Verify exact mathematical parity (0.000% difference) at ARmax = AR0 under realistic losses."""
    p = get_base_params()
    p["dryMass"] = 60.0
    p["actuatorMass"] = 0.0
    p["ARmax"] = float(p["AR0"])
    p = pmc.compute_realistic_motor_loss_params(p)

    res = sim.compare_nozzles(p, max_iterations=2, force_1dof=True)

    # Verify identical delivered performance when adaptive envelope equals fixed geometry
    imp_f = res["impulseFixed"]
    imp_a = res["impulseAdaptive"]
    assert math.isclose(imp_f, imp_a, rel_tol=1e-7)

    apogee_f = res["fixed"]["apogee"]
    apogee_a = res["adaptive"]["apogee"]
    assert math.isclose(apogee_f, apogee_a, rel_tol=1e-7)

    vel_f = res["fixed"]["maxVelocity"]
    vel_a = res["adaptive"]["maxVelocity"]
    assert math.isclose(vel_f, vel_a, rel_tol=1e-7)


def test_momentum_derating_vs_pressure_thrust_decoupling():
    """Verify that conical divergence and two-phase flow loss scale momentum thrust while leaving pressure thrust intact."""
    mdot = np.full(10, 24.0)
    pa = np.full(10, 101325.0)
    ae = np.full(10, 0.0008 * 15.125)
    at = 0.0008
    pc = np.full(10, 4.0e6)
    tc = 2860.0
    r = 300.0
    gamma = 1.2

    orig_config = dict(sim.NOZZLE_MODEL)
    try:
        # 1. Ideal flow
        p_ideal = get_base_params()
        p_ideal["applyConicalDivergence"] = False
        p_ideal["divergenceMode"] = "ideal_1d"
        p_ideal["applyTwoPhaseLoss"] = False
        p_ideal["enableDynamicTwoPhase"] = False
        sim.configure_nozzle_models(p_ideal)
        res_ideal = sim.compute_variable_nozzle_state(mdot, pa, ae, at, pc, tc, r, gamma)

        # 2. Realistic flow
        p_realistic = get_base_params()
        p_realistic["fixedContourType"] = "conical"
        p_realistic["adaptiveContourType"] = "conical"
        p_realistic["enableDynamicTwoPhase"] = False
        p_realistic = pmc.compute_realistic_motor_loss_params(p_realistic)
        sim.configure_nozzle_models(p_realistic)
        res_realistic = sim.compute_variable_nozzle_state(mdot, pa, ae, at, pc, tc, r, gamma)

        # Pressure thrust must be IDENTICAL (pure static pressure area integration)
        np.testing.assert_allclose(res_realistic["pressureThrust"], res_ideal["pressureThrust"], rtol=1e-9)

        # Momentum thrust must scale exactly by eta_mom = lambda * eta_2phi
        eta_mom = pmc.REALISTIC_CONICAL_DIVERGENCE_FACTOR * pmc.TWO_PHASE_EFFICIENCY_NOMINAL
        np.testing.assert_allclose(res_realistic["momentumThrust"], res_ideal["momentumThrust"] * eta_mom, rtol=1e-6)

        # Exit velocity must scale by eta_mom
        np.testing.assert_allclose(res_realistic["Ve"], res_ideal["Ve"] * eta_mom, rtol=1e-6)
    finally:
        sim.NOZZLE_MODEL.clear()
        sim.NOZZLE_MODEL.update(orig_config)


def test_propellant_mass_conservation_under_realistic_losses():
    """Verify that motor mass flow rate mdot(t) integration conserves total propellant mass under realistic losses."""
    orig_nozzle = dict(sim.NOZZLE_MODEL)
    orig_motor = dict(sim.MOTOR_MODEL)
    try:
        p_realistic = get_base_params()
        p_realistic = pmc.compute_realistic_motor_loss_params(p_realistic)
        sim.configure_nozzle_models(p_realistic)
        sim.configure_motor_model(p_realistic)

        tc = sim.build_thrust_curve(p_realistic["impulse"], p_realistic["burnTime"])
        ve0 = sim.sizing_isp(p_realistic) * sim.G0
        mdot = tc.get("mdot", tc["F"] / ve0)
        m_burned = _trapz_compat(mdot, tc["t"])
        m_prescribed = float(p_realistic["impulse"] / ve0)

        # Burned propellant mass must match prescribed mass within 1e-9 relative tolerance
        assert math.isclose(m_burned, m_prescribed, rel_tol=1e-9)
    finally:
        sim.NOZZLE_MODEL.clear()
        sim.NOZZLE_MODEL.update(orig_nozzle)
        sim.MOTOR_MODEL.clear()
        sim.MOTOR_MODEL.update(orig_motor)
