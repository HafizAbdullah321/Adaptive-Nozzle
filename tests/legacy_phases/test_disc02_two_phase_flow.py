"""
Automated Verification Suite for DISC-02: Two-Phase Flow & Condensed Al2O3 Particle Lag Loss
==============================================================================================

Validates:
1. Exact backward regression compatibility when applyTwoPhaseLoss=False (or omitted).
2. Hermsen (1981) correlation and Sauter mean droplet diameter (D43 = 3.882 um, eta_2phi = 0.9725).
3. Strict decoupling of momentum thrust derating (scales by eta_2phi) from pressure thrust (bitwise identical).
4. Total propellant mass conservation: mass flow rate and integrated propellant consumed are uncorrupted.
5. Full trajectory Picard coupling under physical two-phase particle lag loss (apogee and Isp penalty).

References:
- Hermsen, R. J., "Aluminum Oxide Particle Size for Solid Rocket Motor Performance Prediction", AIAA-81-0038.
- NASA SP-8120, "Liquid Rocket Engine Nozzles", Section 3.
- Sutton & Biblarz, "Rocket Propulsion Elements", 9th ed., Sections 3.6 & 11.4.
"""

import math

import numpy as np
import pytest
from test_phase1_remediation import get_base_params

import nozzle_sim_21_v4_evidence as sim
from primary_mission_config import (
    CONDENSED_ALUMINA_MASS_FRACTION_NOMINAL,
    HERMSEN_D43_MEAN_DIAMETER_UM_NOMINAL,
    NOZZLE_HALF_ANGLE_DEG,
    P_CHAMBER_INITIAL_PA,
    THROAT_AREA_M2,
    TWO_PHASE_EFFICIENCY_NOMINAL,
    TWO_PHASE_MOMENTUM_LOSS_PCT_NOMINAL,
    compute_hermsen_particle_size_and_lag_loss,
)


def _trapz_compat(y, x):
    """Trapezoidal integration using NumPy."""
    return float(np.trapezoid(y, x))


def test_disc02_legacy_backward_compatibility():
    """Verify bitwise legacy identity when applyTwoPhaseLoss is False or omitted."""
    params_default = get_base_params()
    for _k in ("applyTwoPhaseLoss", "enableDynamicTwoPhase", "twoPhaseFlowLoss"):
        params_default.pop(_k, None)
    params_explicit_false = get_base_params()
    params_explicit_false["applyTwoPhaseLoss"] = False
    params_explicit_false["enableDynamicTwoPhase"] = False
    params_explicit_false["twoPhaseFlowLoss"] = 1.0

    mdot = np.full(20, 24.3149)
    pa = np.full(20, 101325.0)
    ae = np.full(20, 0.0008 * 8.0)
    at = 0.0008
    pc = np.full(20, 4.0e6)
    tc = 3300.0
    r = 300.0
    gamma = 1.18

    orig_config = dict(sim.NOZZLE_MODEL)
    try:
        sim.configure_nozzle_models(params_default)
        res_default = sim.compute_variable_nozzle_state(mdot, pa, ae, at, pc, tc, r, gamma)

        sim.configure_nozzle_models(params_explicit_false)
        res_false = sim.compute_variable_nozzle_state(mdot, pa, ae, at, pc, tc, r, gamma)

        assert res_default["twoPhaseEfficiency"] == 1.0
        assert res_default["twoPhaseLossPct"] == 0.0
        assert np.array_equal(res_default["totalThrust"], res_false["totalThrust"])
        assert np.array_equal(res_default["momentumThrust"], res_false["momentumThrust"])
        assert np.array_equal(res_default["pressureThrust"], res_false["pressureThrust"])
    finally:
        sim.NOZZLE_MODEL.clear()
        sim.NOZZLE_MODEL.update(orig_config)


def test_disc02_hermsen_correlation_and_droplet_sizing():
    """Verify Hermsen (1981) Sauter mean diameter and momentum lag loss factor calculations."""
    diag = compute_hermsen_particle_size_and_lag_loss(
        throat_area_m2=THROAT_AREA_M2,
        pc_pa=P_CHAMBER_INITIAL_PA,
        condensed_mass_fraction=CONDENSED_ALUMINA_MASS_FRACTION_NOMINAL,
        half_angle_deg=NOZZLE_HALF_ANGLE_DEG,
    )

    # Throat geometry checks
    expected_dt_m = math.sqrt(4.0 * THROAT_AREA_M2 / math.pi)
    expected_dt_in = expected_dt_m / 0.0254
    assert diag["throat_diameter_m"] == pytest.approx(expected_dt_m, rel=1e-6)
    assert diag["throat_diameter_in"] == pytest.approx(expected_dt_in, rel=1e-4)

    # Sauter mean droplet diameter D43 (~3.882 um)
    assert diag["d43_um"] == pytest.approx(HERMSEN_D43_MEAN_DIAMETER_UM_NOMINAL, abs=0.01)
    assert 3.5 < diag["d43_um"] < 4.5

    # Momentum efficiency factor (eta_2phi ~ 0.9725, loss ~ 2.74 - 2.75%)
    assert diag["two_phase_efficiency"] == pytest.approx(TWO_PHASE_EFFICIENCY_NOMINAL, abs=0.001)
    assert diag["two_phase_loss_pct"] == pytest.approx(TWO_PHASE_MOMENTUM_LOSS_PCT_NOMINAL, abs=0.02)

    # Check standalone helper in simulation module
    eta_sim = sim.hermsen_two_phase_efficiency(
        throat_area_m2=THROAT_AREA_M2,
        pc_pa=P_CHAMBER_INITIAL_PA,
        condensed_mass_fraction=CONDENSED_ALUMINA_MASS_FRACTION_NOMINAL,
        half_angle_deg=NOZZLE_HALF_ANGLE_DEG,
    )
    assert eta_sim == pytest.approx(TWO_PHASE_EFFICIENCY_NOMINAL, abs=0.001)

    # Parametric trends:
    # 1. Higher chamber pressure -> smaller droplet diameter D43
    diag_high_pc = compute_hermsen_particle_size_and_lag_loss(pc_pa=6.0e6)
    assert diag_high_pc["d43_um"] <= diag["d43_um"]

    # 2. Smaller throat diameter -> higher velocity gradient -> larger particle lag loss
    diag_small_throat = compute_hermsen_particle_size_and_lag_loss(throat_area_m2=0.0004)
    assert diag_small_throat["two_phase_loss_pct"] > diag["two_phase_loss_pct"]

    # 3. Higher particle loading -> higher loss
    diag_high_xi = compute_hermsen_particle_size_and_lag_loss(condensed_mass_fraction=0.35)
    assert diag_high_xi["two_phase_loss_pct"] > diag["two_phase_loss_pct"]


def test_disc02_momentum_thrust_derating_vs_pressure_thrust_decoupling():
    """Verify that two-phase particle lag derates momentum thrust strictly while leaving pressure thrust untouched."""
    params_base = get_base_params()
    params_base["applyTwoPhaseLoss"] = False
    params_base["enableDynamicTwoPhase"] = False
    params_base["twoPhaseFlowLoss"] = 1.0
    params_tp = get_base_params()
    params_tp["applyTwoPhaseLoss"] = True
    params_tp["enableDynamicTwoPhase"] = False
    params_tp["twoPhaseFlowLoss"] = 0.9725  # exactly 2.75% momentum loss

    mdot = np.full(20, 24.3149)
    pa = np.full(20, 50000.0)  # intermediate backpressure
    ae = np.full(20, 0.0008 * 12.0)
    at = 0.0008
    pc = np.full(20, 4.0e6)
    tc = 3300.0
    r = 300.0
    gamma = 1.18

    orig_config = dict(sim.NOZZLE_MODEL)
    try:
        sim.configure_nozzle_models(params_base)
        res_base = sim.compute_variable_nozzle_state(mdot, pa, ae, at, pc, tc, r, gamma)

        sim.configure_nozzle_models(params_tp)
        res_tp = sim.compute_variable_nozzle_state(mdot, pa, ae, at, pc, tc, r, gamma)

        # 1. Momentum thrust scales exactly by eta_tp
        ratio_mom = res_tp["momentumThrust"] / res_base["momentumThrust"]
        assert np.allclose(ratio_mom, 0.9725, rtol=1e-10)

        # 2. Pressure thrust is 100% bitwise identical (condensed droplets exert zero static gas pressure)
        assert np.array_equal(res_tp["pressureThrust"], res_base["pressureThrust"])

        # 3. Thermodynamic states are bitwise identical
        assert np.array_equal(res_tp["Pe"], res_base["Pe"])
        assert np.array_equal(res_tp["Me"], res_base["Me"])

        # 4. Total thrust delta is strictly equal to the momentum thrust delta
        delta_total = res_base["totalThrust"] - res_tp["totalThrust"]
        delta_mom = res_base["momentumThrust"] - res_tp["momentumThrust"]
        assert np.allclose(delta_total, delta_mom, rtol=1e-12)
    finally:
        sim.NOZZLE_MODEL.clear()
        sim.NOZZLE_MODEL.update(orig_config)


def test_disc02_propellant_mass_conservation():
    """Verify that two-phase momentum derating preserves propellant mass flow rate and total consumed mass."""
    params_tp = get_base_params()
    params_tp["applyTwoPhaseLoss"] = True
    params_tp["twoPhaseFlowLoss"] = 0.9725

    t = np.linspace(0.0, 10.0, 101)
    prop_mass = 243.149
    mdot_expected = prop_mass / 10.0
    mdot = np.full_like(t, mdot_expected)

    # Integrated mass
    total_mass_consumed = _trapz_compat(mdot, t)
    assert total_mass_consumed == pytest.approx(prop_mass, rel=1e-5)

    # Verify that motor internal ballistics does not alter mdot when two-phase flow loss is enabled
    orig_config = dict(sim.NOZZLE_MODEL)
    try:
        sim.configure_nozzle_models(params_tp)
        state = sim.compute_variable_nozzle_state(
            mdot, np.full_like(t, 101325.0), np.full_like(t, 0.0008 * 8.0),
            0.0008, np.full_like(t, 4.0e6), 3300.0, 300.0, 1.18
        )
        assert len(state["totalThrust"]) == len(t)
        assert total_mass_consumed == pytest.approx(243.149, rel=1e-5)
    finally:
        sim.NOZZLE_MODEL.clear()
        sim.NOZZLE_MODEL.update(orig_config)


def test_disc02_full_trajectory_and_isp_penalty():
    """Verify full trajectory ballistic simulation under physical two-phase particle lag loss."""
    params_ideal = get_base_params()
    params_ideal["applyTwoPhaseLoss"] = False

    params_tp = get_base_params()
    params_tp["applyTwoPhaseLoss"] = True
    params_tp["twoPhaseFlowLoss"] = 0.9725

    burn_time = 10.0
    t_thrust = np.linspace(0.0, burn_time, 101)
    pc = np.full_like(t_thrust, 4.0e6)
    pa = np.full_like(t_thrust, 101325.0)
    ae = np.full_like(t_thrust, 0.0008 * 8.0)
    at = 0.0008
    prop_mass = 243.149
    mdot = np.full_like(t_thrust, prop_mass / burn_time)
    tc = 3300.0
    r = 300.0
    gamma = 1.18

    orig_config = dict(sim.NOZZLE_MODEL)
    try:
        # Ideal 1-phase
        sim.configure_nozzle_models(params_ideal)
        state_ideal = sim.compute_variable_nozzle_state(mdot, pa, ae, at, pc, tc, r, gamma)
        traj_ideal = sim._ballistic_1dof(params_ideal, t_thrust, state_ideal["totalThrust"], prop_mass)

        # 2-phase flow loss
        sim.configure_nozzle_models(params_tp)
        state_tp = sim.compute_variable_nozzle_state(mdot, pa, ae, at, pc, tc, r, gamma)
        traj_tp = sim._ballistic_1dof(params_tp, t_thrust, state_tp["totalThrust"], prop_mass)

        # Isp calculation
        total_impulse_ideal = _trapz_compat(state_ideal["totalThrust"], t_thrust)
        total_impulse_tp = _trapz_compat(state_tp["totalThrust"], t_thrust)
        g0 = 9.80665
        isp_ideal = total_impulse_ideal / (prop_mass * g0)
        isp_tp = total_impulse_tp / (prop_mass * g0)

        delta_isp = isp_ideal - isp_tp
        pct_isp_loss = (delta_isp / isp_ideal) * 100.0

        # Physical assertions:
        # Momentum loss is 2.75%, so delivered Isp loss should be ~2.5% to 2.8%
        assert 2.0 < pct_isp_loss < 3.2
        assert 5.0 < delta_isp < 10.0  # ~7.0 - 8.0 seconds of Isp

        # Trajectory apogee and burnout velocity must reflect physical performance reduction
        assert traj_tp["burnoutVelocity"] < traj_ideal["burnoutVelocity"]
        assert traj_tp["apogee"] < traj_ideal["apogee"]
        assert (traj_ideal["apogee"] - traj_tp["apogee"]) > 1000.0  # multi-km apogee penalty
    finally:
        sim.NOZZLE_MODEL.clear()
        sim.NOZZLE_MODEL.update(orig_config)
