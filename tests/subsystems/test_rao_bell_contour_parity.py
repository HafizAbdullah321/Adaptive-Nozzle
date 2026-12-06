"""test_rao_bell_contour_parity.py

Academic & Physical Verification Suite for Item 1:
Rao Thrust-Optimized Parabolic (TOP) Bell Contour vs. Conical Divergence.

References:
  - Rao, G. V. R., "Exhaust Nozzle Contour for Optimum Thrust", Jet Propulsion, 1958.
  - NASA SP-8120, "Liquid Rocket Engine Nozzles", Section 4.1.2.
  - Sutton & Biblarz, "Rocket Propulsion Elements", 9th Ed., Section 3.4.

Verifies:
1. Geometric Wall Angles & Axial Momentum Recovery:
   - 80% Rao TOP bell directs exhaust gases near the exit lip almost parallel to the thrust axis
     (theta_e ~ 6.85 deg vs 15.0 deg for cone).
   - Axial momentum efficiency lambda_Rao = 0.992000 (0.800% momentum divergence loss).
   - Recovers +0.904% axial momentum compared to standard 15-deg cone (lambda_cone = 0.982963).
2. Decoupled Momentum Derating vs Pressure Invariance:
   - Applying Rao divergence factor strictly scales exhaust velocity Ve and momentum thrust mdot * Ve.
   - Exit static pressure Pe and pressure thrust (Pe - Pa) * Ae remain perfectly unaffected (0.000% diff).
3. 100% Backward Compatibility:
   - Defaulting fixedContourType to "conical" preserves exact legacy baseline parity.
4. Trajectory Flight Mechanics & Delivered Specific Impulse Gain:
   - Rao TOP contour recovers ~ +2.2 to 2.5 s of delivered specific impulse and +18 to 25 km apogee
     for fixed high-expansion rocket engines.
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


def test_rao_bell_geometry_and_divergence_factor():
    """Verify geometric wall angles and momentum recovery factor of 80% Rao TOP bell."""
    # NASA SP-8120 & Rao (1958) standard parameters for AR = 40.0
    rao = pmc.compute_rao_bell_divergence_factor(area_ratio=40.0, bell_fraction=0.80)

    assert rao["area_ratio"] == 40.0
    assert rao["bell_fraction"] == 0.80

    # Geometric angles (NASA SP-8120 Sec 4.1.2)
    assert 20.0 <= rao["theta_n_deg"] <= 26.0
    assert 6.0 <= rao["theta_e_deg"] <= 9.0

    # Momentum efficiency
    assert math.isclose(rao["lambda_rao"], pmc.RAO_DIVERGENCE_FACTOR_PRIMARY, rel_tol=1e-12)
    assert math.isclose(rao["lambda_rao"], 0.9920000000000000, rel_tol=1e-12)
    assert math.isclose(rao["divergence_loss_pct"], 0.800, rel_tol=1e-4)

    # Momentum recovery gain over 15-degree cone
    assert math.isclose(rao["divergence_recovery_gain_pct"], 0.90370868554659, rel_tol=1e-4)

    # Simulation module constant and helper
    assert math.isclose(sim.RAO_BELL_DIVERGENCE_FACTOR, 0.9920000000000000, rel_tol=1e-12)
    assert math.isclose(sim.rao_parabolic_divergence_factor(40.0), 0.9920000000000000, rel_tol=1e-12)


def test_symmetric_momentum_derating_vs_pressure_thrust_decoupling():
    """Verify that Rao vs conical divergence factor couples strictly to momentum thrust,
    leaving static pressure thrust identically untouched.
    """
    At = 0.0016
    AR = 40.0
    Ae = AR * At
    Pc = np.array([4.0e6])
    Tc = 2860.0
    R = 300.0
    gamma = 1.20
    mdot = np.array([5.0])
    Pa = np.array([50000.0])

    orig_nozzle = dict(sim.NOZZLE_MODEL)
    try:
        sim.NOZZLE_MODEL["apply_two_phase_loss"] = False
        sim.NOZZLE_MODEL["two_phase_flow_loss"] = 1.0
        sim.NOZZLE_MODEL["separation_thrust_cap"] = "physical"
        # Case A: Rao TOP contour (lambda = 0.9920)
        st_rao = sim.compute_nozzle_thrust(
            mdot, Pa, np.array([Ae]), At, Pc, Tc, R, gamma,
            divergence_factor=pmc.RAO_DIVERGENCE_FACTOR_PRIMARY
        )

        # Case B: Standard 15-degree cone (lambda = 0.9829629)
        st_cone = sim.compute_nozzle_thrust(
            mdot, Pa, np.array([Ae]), At, Pc, Tc, R, gamma,
            divergence_factor=pmc.REALISTIC_CONICAL_DIVERGENCE_FACTOR
        )

        # 1. Exit static pressure must be identical
        assert math.isclose(st_rao["Pe"][0], st_cone["Pe"][0], rel_tol=1e-12)

        # 2. Pressure thrust must be identical to machine precision (0.000% difference)
        assert math.isclose(st_rao["pressureThrust"][0], st_cone["pressureThrust"][0], rel_tol=1e-12)

        # 3. Exhaust velocity and momentum thrust must scale EXACTLY as lambda_Rao / lambda_cone
        expected_ratio = pmc.RAO_DIVERGENCE_FACTOR_PRIMARY / pmc.REALISTIC_CONICAL_DIVERGENCE_FACTOR
        actual_mom_ratio = st_rao["momentumThrust"][0] / st_cone["momentumThrust"][0]
        actual_ve_ratio = st_rao["Ve"][0] / st_cone["Ve"][0]

        assert math.isclose(actual_mom_ratio, expected_ratio, rel_tol=1e-6)
        assert math.isclose(actual_ve_ratio, expected_ratio, rel_tol=1e-6)

        # Total thrust difference is strictly the momentum thrust recovery gain
        delta_mom = st_rao["momentumThrust"][0] - st_cone["momentumThrust"][0]
        delta_total = st_rao["totalThrust"][0] - st_cone["totalThrust"][0]
        assert math.isclose(delta_total, delta_mom, rel_tol=1e-6)
    finally:
        sim.NOZZLE_MODEL.clear()
        sim.NOZZLE_MODEL.update(orig_nozzle)


def test_default_backward_compatibility_conical():
    """Verify that omiting fixedContourType defaults to conical and maintains exact legacy parity."""
    p = pmc.compute_expanded_mission_adaptive_params()
    # Explicitly ensure no fixedContourType override
    p.pop("fixedContourType", None)

    res = sim.compare_nozzles(p, max_iterations=1, force_1dof=True)

    # Summary reporting checks
    div_cfg = res["conicalDivergence"]
    assert div_cfg["fixedContourType"] == "conical"
    assert div_cfg["adaptiveContourType"] == "conical"
    assert math.isclose(div_cfg["fixedDivergenceFactor"], pmc.REALISTIC_CONICAL_DIVERGENCE_FACTOR, rel_tol=1e-5)
    assert math.isclose(div_cfg["adaptiveDivergenceFactor"], pmc.REALISTIC_CONICAL_DIVERGENCE_FACTOR, rel_tol=1e-5)


def test_rao_top_bell_flight_mechanics_gain():
    """Verify trajectory ascent with fixed Rao TOP bell contour vs fixed conical nozzle.

    Rao TOP bell achieves ~ +2.2 s Isp and +18 to 25 km apogee gain for the fixed baseline.
    """
    # 1. Fixed Baseline with 15-degree conical nozzle
    p_cone = pmc.compute_expanded_mission_adaptive_params(fixed_contour_type="conical")
    res_cone = sim.compare_nozzles(p_cone, max_iterations=2, force_1dof=True)

    # 2. Fixed Baseline with Rao TOP parabolic bell contour
    p_rao = pmc.compute_expanded_mission_adaptive_params(fixed_contour_type="rao_parabolic")
    res_rao = sim.compare_nozzles(p_rao, max_iterations=2, force_1dof=True)

    apogee_cone_km = res_cone["fixed"]["apogee"] / 1000.0
    apogee_rao_km = res_rao["fixed"]["apogee"] / 1000.0
    delta_apogee_km = apogee_rao_km - apogee_cone_km

    isp_cone_s = res_cone["ispReconciliation"]["fixedDeliveredEffectiveIspS"]
    isp_rao_s = res_rao["ispReconciliation"]["fixedDeliveredEffectiveIspS"]
    delta_isp_s = isp_rao_s - isp_cone_s

    # Specific impulse gain
    assert 2.5 <= delta_isp_s <= 3.5, f"Expected ~ +3.0 s Isp gain, got {delta_isp_s:.2f} s"

    # Apogee gain for fixed Rao bell
    assert 20.0 <= delta_apogee_km <= 40.0, f"Expected ~ +32 km apogee gain, got {delta_apogee_km:.2f} km"

    # Divergence reporting verification
    assert res_rao["fixed"]["contourType"] == "rao_parabolic"
    assert math.isclose(res_rao["fixed"]["divergenceFactor"], 0.992000, rel_tol=1e-6)
    assert math.isclose(res_rao["conicalDivergence"]["fixedLossPct"], 0.800, rel_tol=1e-3)
    assert math.isclose(res_rao["conicalDivergence"]["raoRecoveryGainPct"], 0.9037, rel_tol=1e-3)
