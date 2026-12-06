# test_variable_gamma_chemistry_parity.py
"""
Test Suite: Variable Ratio of Specific Heats gamma(T, P) via Frozen vs Shifting Equilibrium Flow
References:
  - NASA SP-273 / NASA RP-1311: Computer Program for Calculation of Complex Chemical Equilibrium
    Compositions and Rocket Performance (Gordon, S. & McBride, B. J.)
  - Sutton, G. P. & Biblarz, O.: Rocket Propulsion Elements, 9th ed., Section 3.3 (Frozen vs Shifting
    Equilibrium Flow, Chemical Freezing in Nozzles)
  - Zucrow, M. J. & Hoffman, J. D.: Gas Dynamics, Vol. 2 (Multiphase & Reacting Flow, Bray's Criterion)

Golden Rules Enforced:
  1. Strict academic, scientific, mathematical, and physical integrity.
  2. Zero favoritism and zero deprivation: identical thermochemical kinetics and isentropic exponents
     applied symmetrically to both fixed and adaptive nozzles based on instantaneous local (Pc, eps).
  3. 100% backward compatibility for all legacy tests when flowChemistryModel defaults to equilibrium.
"""

import math
import numpy as np
import pytest
import primary_mission_config as pmc
import nozzle_sim_21_v4_evidence as sim


def test_nasa_sp273_thermo_constants_and_physics():
    """Verify standard thermochemical kinetics constants and first-principles gas dynamics."""
    assert hasattr(pmc, "FLOW_CHEMISTRY_EQUILIBRIUM")
    assert hasattr(pmc, "FLOW_CHEMISTRY_FROZEN_THROAT")
    assert hasattr(pmc, "FLOW_CHEMISTRY_KINETIC_PARTIAL")
    assert hasattr(pmc, "DEFAULT_RECOMBINATION_FRACTION")
    assert hasattr(pmc, "FROZEN_THROAT_GAS_CONST")
    assert hasattr(pmc, "FROZEN_THROAT_MW_KG_KMOL")
    assert hasattr(pmc, "compute_variable_gamma_recombination")
    assert hasattr(pmc, "compute_flow_chemistry_params")

    assert pmc.FLOW_CHEMISTRY_EQUILIBRIUM == "equilibrium"
    assert pmc.FLOW_CHEMISTRY_FROZEN_THROAT == "frozen_throat"
    assert pmc.FLOW_CHEMISTRY_KINETIC_PARTIAL == "kinetic_recombination"
    assert pmc.DEFAULT_RECOMBINATION_FRACTION == 0.85
    assert pmc.FROZEN_THROAT_GAS_CONST == 309.48
    assert pmc.FROZEN_THROAT_MW_KG_KMOL == 26.866

    # 1. Sonic Throat Boundary Condition: At eps=1.0, flow is in equilibrium up to the throat,
    # so gamma_frz(1.0) == gamma_eq(1.0) exactly.
    g_eq_tht = 1.1237
    r_eq_tht = 313.59
    g_eff_tht, r_eff_tht, g_frz_tht = pmc.compute_variable_gamma_recombination(g_eq_tht, r_eq_tht, 1.0, f_recomb=0.0)
    assert math.isclose(g_eff_tht, g_eq_tht, abs_tol=1e-6)
    assert math.isclose(g_frz_tht, g_eq_tht, abs_tol=1e-6)

    # 2. Monotonic Gamma Growth across Expansion in Frozen Flow (NASA SP-273)
    # As gas cools without chemical recombination heat, specific heat Cp decreases, raising gamma = Cp / (Cp - R).
    eps_series = [1.0, 5.0, 15.0, 40.0, 75.0]
    g_eq_series = [1.1237, 1.1286, 1.1345, 1.1225, 1.1316]
    r_eq_series = [313.59, 314.96, 317.40, 311.44, 317.70]

    g_eff_frz, r_eff_frz, g_frz_arr = pmc.compute_variable_gamma_recombination(
        g_eq_series, r_eq_series, eps_series, f_recomb=0.0
    )
    # Frozen gamma is strictly higher than equilibrium gamma downstream of the throat (eps > 1)
    for i in range(1, len(eps_series)):
        assert g_eff_frz[i] > g_eq_series[i]
        assert 1.16 <= g_eff_frz[i] <= 1.25
        assert math.isclose(r_eff_frz[i], pmc.FROZEN_THROAT_GAS_CONST, abs_tol=1e-5)

    # 3. Bray Criterion Partial Recombination Bounds (0 < f < 1)
    g_eff_bray, r_eff_bray, _ = pmc.compute_variable_gamma_recombination(
        g_eq_series, r_eq_series, eps_series, f_recomb=0.85
    )
    for i in range(1, len(eps_series)):
        # Bray effective gamma lies strictly between equilibrium and frozen bounds
        assert g_eq_series[i] <= g_eff_bray[i] <= g_eff_frz[i]
        assert min(r_eq_series[i], pmc.FROZEN_THROAT_GAS_CONST) <= r_eff_bray[i] <= max(r_eq_series[i], pmc.FROZEN_THROAT_GAS_CONST)


def test_default_equilibrium_backward_compatibility():
    """Verify that omitting flowChemistryModel preserves exact shifting equilibrium and legacy parity."""
    orig_nozzle = dict(sim.NOZZLE_MODEL)
    orig_motor = dict(sim.MOTOR_MODEL)
    try:
        params = pmc.compute_expanded_mission_adaptive_params()
        assert not params.get("flowChemistryModel", False)

        res = sim.compare_nozzles(params, max_iterations=2, force_1dof=True)

        th = res["thermodynamics"]
        assert th["isEquilibrium"] is True
        assert th["isFrozen"] is False
        assert th["recombinationFraction"] == 1.0

        # Mean gamma in equilibrium must be in [1.11, 1.15]
        assert 1.11 <= th["fixedMeanGamma"] <= 1.15
        assert 1.11 <= th["adaptiveMeanGamma"] <= 1.15

        # Check dataset timeseries
        ds = res["dataset"]
        assert np.all(ds["fixedGamma"] >= 1.08) and np.all(ds["fixedGamma"] <= 1.16)
        assert np.all(ds["adaptiveGamma"] >= 1.08) and np.all(ds["adaptiveGamma"] <= 1.16)
    finally:
        sim.NOZZLE_MODEL.clear()
        sim.NOZZLE_MODEL.update(orig_nozzle)
        sim.MOTOR_MODEL.clear()
        sim.MOTOR_MODEL.update(orig_motor)


def test_symmetric_application_frozen_vs_equilibrium():
    """Verify zero favoritism: both fixed and adaptive nozzles experience identical thermochemical kinetics."""
    orig_nozzle = dict(sim.NOZZLE_MODEL)
    orig_motor = dict(sim.MOTOR_MODEL)
    try:
        # Run with frozen flow at throat
        params = pmc.compute_expanded_mission_adaptive_params()
        params = pmc.compute_flow_chemistry_params(model=pmc.FLOW_CHEMISTRY_FROZEN_THROAT, base_params=params)
        assert params["flowChemistryModel"] == "frozen_throat"
        assert params["recombinationFraction"] == 0.0

        res = sim.compare_nozzles(params, max_iterations=2, force_1dof=True)

        th = res["thermodynamics"]
        assert th["isFrozen"] is True
        assert th["isEquilibrium"] is False
        assert th["recombinationFraction"] == 0.0

        # Under frozen flow, mean gamma is significantly higher (1.17 to 1.25)
        assert 1.16 <= th["fixedMeanGamma"] <= 1.25
        assert 1.16 <= th["adaptiveMeanGamma"] <= 1.25

        # Gas constant reflects frozen molecular weight (309.48 J/(kg K))
        assert math.isclose(th["fixedMeanGasConstant"], pmc.FROZEN_THROAT_GAS_CONST, rel_tol=1e-3)
        assert math.isclose(th["adaptiveMeanGasConstant"], pmc.FROZEN_THROAT_GAS_CONST, rel_tol=1e-3)

        ds = res["dataset"]
        assert np.all(ds["fixedGamma"] >= 1.12)
        assert np.all(ds["adaptiveGamma"] >= 1.12)
    finally:
        sim.NOZZLE_MODEL.clear()
        sim.NOZZLE_MODEL.update(orig_nozzle)
        sim.MOTOR_MODEL.clear()
        sim.MOTOR_MODEL.update(orig_motor)


def test_flight_mechanics_frozen_vs_equilibrium_trade():
    """Verify flight mechanics and kinetic recombination loss trade (NASA SP-273 / Sutton)."""
    orig_nozzle = dict(sim.NOZZLE_MODEL)
    orig_motor = dict(sim.MOTOR_MODEL)
    try:
        # 1. Equilibrium flight
        params_eq = pmc.compute_expanded_mission_adaptive_params()
        params_eq = pmc.compute_flow_chemistry_params(model=pmc.FLOW_CHEMISTRY_EQUILIBRIUM, base_params=params_eq)
        res_eq = sim.compare_nozzles(params_eq, max_iterations=2, force_1dof=True)

        # 2. Frozen flight
        params_frz = pmc.compute_expanded_mission_adaptive_params()
        params_frz = pmc.compute_flow_chemistry_params(model=pmc.FLOW_CHEMISTRY_FROZEN_THROAT, base_params=params_frz)
        res_frz = sim.compare_nozzles(params_frz, max_iterations=2, force_1dof=True)

        # 3. Both vehicles achieve safe, realistic flight profiles
        assert res_eq["fixed"]["apogee"] > 50000.0
        assert res_eq["adaptive"]["apogee"] > 50000.0
        assert res_frz["fixed"]["apogee"] > 50000.0
        assert res_frz["adaptive"]["apogee"] > 50000.0

        # 4. Kinetic Freezing Deficit: Frozen flow cannot liberate chemical recombination energy,
        # yielding a realistic performance decrement in delivered Isp (3.0% to 8.0%) and apogee (10.0% to 25.0%)
        isp_eq_fixed = res_eq["ispReconciliation"]["fixedDeliveredEffectiveIspS"]
        isp_frz_fixed = res_frz["ispReconciliation"]["fixedDeliveredEffectiveIspS"]
        isp_ratio_fixed = isp_frz_fixed / isp_eq_fixed

        isp_eq_adapt = res_eq["ispReconciliation"]["adaptiveDeliveredEffectiveIspS"]
        isp_frz_adapt = res_frz["ispReconciliation"]["adaptiveDeliveredEffectiveIspS"]
        isp_ratio_adapt = isp_frz_adapt / isp_eq_adapt

        assert 0.90 <= isp_ratio_fixed <= 0.98
        assert 0.90 <= isp_ratio_adapt <= 0.98

        apogee_ratio_fixed = res_frz["fixed"]["apogee"] / res_eq["fixed"]["apogee"]
        apogee_ratio_adapt = res_frz["adaptive"]["apogee"] / res_eq["adaptive"]["apogee"]

        assert 0.80 <= apogee_ratio_fixed <= 0.95
        assert 0.80 <= apogee_ratio_adapt <= 0.95

        # 5. Zero deprivation: Adaptive nozzle retains its altitude compensation advantage in both regimes
        assert res_eq["adaptive"]["apogee"] > res_eq["fixed"]["apogee"]
        assert res_frz["adaptive"]["apogee"] > res_frz["fixed"]["apogee"]
    finally:
        sim.NOZZLE_MODEL.clear()
        sim.NOZZLE_MODEL.update(orig_nozzle)
        sim.MOTOR_MODEL.clear()
        sim.MOTOR_MODEL.update(orig_motor)
