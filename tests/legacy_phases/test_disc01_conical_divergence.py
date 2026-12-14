"""test_disc01_conical_divergence.py

Academic & Mathematical Verification Suite for DISC-01:
Conical Divergence Momentum Loss Omission (lambda = 0.98296).

Verifies:
1. Exact Malina / Sutton / Huzel & Huang formula lambda = 0.5 * (1 + cos(alpha)).
2. Momentum thrust scales strictly with lambda while pressure thrust remains untouched.
3. Propellant mass conservation in mdot(t) integral is uncorrupted by divergence derating.
4. Full trajectory Picard coupling under physical conical divergence loss (Isp deficit ~5.2s, apogee penalty ~44.7 km).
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


def test_conical_divergence_formula_against_malina_sutton():
    """Verify conical divergence factor against analytical values from

    Sutton & Biblarz (9th ed., Eq 3-33) and Huzel & Huang (NASA SP-125, Sec 4.1).
    """
    # 0 deg: ideal parallel flow
    assert math.isclose(sim.conical_divergence_factor(0.0), 1.0, rel_tol=1e-15)

    # 15.0 deg: AR75 authoritative semi-divergence angle
    alpha_deg = pmc.NOZZLE_HALF_ANGLE_DEG
    lam_15 = sim.conical_divergence_factor(alpha_deg)
    expected_15 = 0.5 * (1.0 + math.cos(math.radians(15.0)))  # 0.9829629131445341
    assert math.isclose(lam_15, expected_15, rel_tol=1e-15)
    assert math.isclose(lam_15, pmc.CONICAL_DIVERGENCE_FACTOR_PRIMARY, rel_tol=1e-15)

    # 30 deg
    expected_30 = 0.5 * (1.0 + math.cos(math.radians(30.0)))
    assert math.isclose(sim.conical_divergence_factor(30.0), expected_30, rel_tol=1e-15)

    # 90 deg: flat perpendicular exit plane
    assert math.isclose(sim.conical_divergence_factor(90.0), 0.5, rel_tol=1e-15)


def test_divergence_factor_applied_strictly_to_momentum_thrust():
    """Verify that conical divergence efficiency scales momentum thrust strictly by lambda

    while leaving the pressure thrust integral untouched.
    """
    args = ([2.0, 2.0], [101325.0, 3.0e4], [0.2, 0.9], 0.01, [8.0e6, 9.0e6], 2900.0, 300.0, 1.2)
    saved = dict(sim.NOZZLE_MODEL)
    try:
        sim.NOZZLE_MODEL.update({"separation": "off", "apply_conical_divergence": False, "ve_eff": 1.0})
        base = sim.compute_variable_nozzle_state(*args)

        # Apply 15 deg conical divergence
        lam = sim.conical_divergence_factor(15.0)
        sim.NOZZLE_MODEL.update({"apply_conical_divergence": True, "divergence_mode": "conical", "half_angle_deg": 15.0})
        sim.NOZZLE_MODEL["ve_eff"] = lam
        conical = sim.compute_variable_nozzle_state(*args)
    finally:
        sim.NOZZLE_MODEL.clear()
        sim.NOZZLE_MODEL.update(saved)

    # Momentum thrust must scale exactly by lambda
    assert np.allclose(conical["momentumThrust"], lam * base["momentumThrust"], rtol=1e-14)
    # Pressure thrust must be 100% bitwise identical (normal to projected exit area)
    assert np.array_equal(conical["pressureThrust"], base["pressureThrust"])
    # Exposed diagnostic fields
    assert math.isclose(conical["divergenceFactor"], lam, rel_tol=1e-14)
    assert math.isclose(conical["divergenceLossPct"], (1.0 - lam) * 100.0, rel_tol=1e-14)


def test_mdot_mass_conservation_uncorrupted_by_divergence():
    """Verify that mass flow rate mdot(t) integrated over burn time strictly conserves

    propellant mass regardless of whether divergence derating is applied.
    """
    params = get_base_params()
    params["dryMass"] = 60.0
    params["actuatorMass"] = 0.0

    # 1. Without divergence
    sim.configure_nozzle_models(params)
    sim.configure_motor_model(params)
    tc_ideal = sim.build_thrust_curve(params["impulse"], params["burnTime"])
    mdot_ideal = tc_ideal.get("mdot", tc_ideal["F"] / (sim.sizing_isp(params) * sim.G0))
    m_burned_ideal = float(sim.trapz(mdot_ideal, tc_ideal["t"]))

    # 2. With divergence
    params_div = dict(params)
    params_div["applyConicalDivergence"] = True
    params_div["nozzleDivergenceLoss"] = pmc.CONICAL_DIVERGENCE_FACTOR_PRIMARY
    sim.configure_nozzle_models(params_div)
    sim.configure_motor_model(params_div)
    tc_div = sim.build_thrust_curve(params_div["impulse"], params_div["burnTime"])
    mdot_div = tc_div.get("mdot", tc_div["F"] / (sim.sizing_isp(params_div) * sim.G0))
    m_burned_div = float(sim.trapz(mdot_div, tc_div["t"]))

    # Both must match the prescribed propellant mass within 1e-9 relative tolerance
    m_prescribed = float(params["impulse"] / (sim.sizing_isp(params) * sim.G0))
    assert math.isclose(m_burned_ideal, m_prescribed, rel_tol=1e-9)
    assert math.isclose(m_burned_div, m_prescribed, rel_tol=1e-9)
    assert math.isclose(m_burned_ideal, m_burned_div, rel_tol=1e-12)


def test_compare_nozzles_conical_divergence_impact():
    """Verify full trajectory Picard coupling under physical conical divergence loss.

    Delivered impulse must scale by ~0.9830 (-1.68%), Isp deficit ~5.2s, apogee penalty ~44.7 km.
    """
    saved_model = dict(sim.NOZZLE_MODEL)
    try:
        p_ideal = get_base_params()
        p_ideal["dryMass"] = 60.0
        p_ideal["actuatorMass"] = 0.0
        p_ideal["fixedContourType"] = "conical"
        p_ideal["adaptiveContourType"] = "conical"
        p_ideal["applyConicalDivergence"] = False
        p_ideal["divergenceMode"] = "ideal_1d"
        res_ideal = sim.compare_nozzles(p_ideal, max_iterations=2, force_1dof=True)

        p_conical = get_base_params()
        p_conical["dryMass"] = 60.0
        p_conical["actuatorMass"] = 0.0
        p_conical["fixedContourType"] = "conical"
        p_conical["adaptiveContourType"] = "conical"
        p_conical["applyConicalDivergence"] = True
        p_conical["divergenceMode"] = "conical"
        res_conical = sim.compare_nozzles(p_conical, max_iterations=2, force_1dof=True)

        h_ideal = res_ideal["fixed"]["apogee"] / 1000.0
        h_conical = res_conical["fixed"]["apogee"] / 1000.0
        delta_h = h_conical - h_ideal

        imp_ideal = res_ideal["impulseFixed"]
        imp_conical = res_conical["impulseFixed"]
        imp_ratio = imp_conical / imp_ideal

        isp_ideal = res_ideal["ispReconciliation"]["fixedDeliveredEffectiveIspS"]
        isp_conical = res_conical["ispReconciliation"]["fixedDeliveredEffectiveIspS"]

        # Geometric momentum loss is 1.704%; total impulse scales by ~1.68% due to unscaled pressure thrust
        lam = pmc.CONICAL_DIVERGENCE_FACTOR_PRIMARY
        assert math.isclose(imp_ratio, lam, abs_tol=0.005)
        # Apogee penalty is ~44.7 km (~4.6%)
        assert -50.0 < delta_h < -40.0
        # Isp deficit is ~5.2 s
        assert -6.0 < (isp_conical - isp_ideal) < -4.5
    finally:
        sim.NOZZLE_MODEL.clear()
        sim.NOZZLE_MODEL.update(saved_model)

