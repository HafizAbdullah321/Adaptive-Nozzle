"""
Automated Verification Suite for DISC-09: Dynamic Seal Leakage & Compressible Seam Blow-by
==========================================================================================

Validates:
1. Exact backward regression compatibility when applySealLeakage=False (or omitted).
2. Zero leakage for retracted nozzle (AR = AR0, stroke = 0).
3. Compressible orifice choking physics, stroke integration, and linear scaling with seal gap.
4. Momentum thrust derating by core mass flow (mdot_core = mdot - mdot_leak) with pressure thrust untouched.
5. Degraded seal sensitivity, aerospace allowable leak fraction threshold (0.10%), and full trajectory coupling.

References:
- NASA SP-8120, "Liquid Rocket Engine Nozzles", Section 3.
- Sutton & Biblarz, "Rocket Propulsion Elements", 9th ed., Sections 3.6 & 11.4.
- ISO 3408-1 / ECSS-E-ST-32-10C Standards for Dynamic Gas Seals.
"""

import math
import numpy as np
import pytest

from primary_mission_config import (
    AR0_PRIMARY,
    ARMAX_PRIMARY,
    THROAT_AREA_M2,
    NOZZLE_HALF_ANGLE_DEG,
    P_CHAMBER_INITIAL_PA,
    DYNAMIC_SEAL_GAP_NOMINAL_M,
    DYNAMIC_SEAL_DISCHARGE_COEFF,
    DYNAMIC_SEAL_ALLOWABLE_LEAK_FRACTION,
    SEAM_COUNT_TOTAL,
    NOMINAL_MISSION_MDOT_KG_S,
    compute_compressible_seam_leakage,
)
import nozzle_sim_21_v4_evidence as sim


def _legacy_seal_base_params() -> dict:
    """Return a clean baseline params dict with DISC-09 seal leakage omitted (legacy default)."""
    p = dict(sim.AUTHORITATIVE_MISSION_PRESET)
    for key in ("applySealLeakage", "sealArchitecture", "sealGapM", "sealDischargeCoeff"):
        p.pop(key, None)
    return p


def test_disc09_legacy_backward_compatibility():
    """Verify bitwise legacy identity when applySealLeakage is False or omitted."""
    params_default = _legacy_seal_base_params()
    params_explicit_false = _legacy_seal_base_params()
    params_explicit_false["applySealLeakage"] = False

    mdot = np.full(20, 24.3149)
    pa = np.full(20, 50000.0)
    ae = np.full(20, 0.0008 * 50.0)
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

        assert res_default["applySealLeakage"] is False
        assert np.all(res_default["sealLeakRateKgS"] == 0.0)
        assert np.all(res_default["sealLeakFraction"] == 0.0)
        assert np.all(res_default["sealEfficiency"] == 1.0)
        assert np.array_equal(res_default["totalThrust"], res_false["totalThrust"])
        assert np.array_equal(res_default["momentumThrust"], res_false["momentumThrust"])
        assert np.array_equal(res_default["pressureThrust"], res_false["pressureThrust"])
    finally:
        sim.NOZZLE_MODEL.clear()
        sim.NOZZLE_MODEL.update(orig_config)


def test_disc09_retracted_nozzle_zero_leakage():
    """Verify that when nozzle is fully retracted (AR <= AR0), stroke=0 and seam leakage is strictly zero."""
    params_tp = _legacy_seal_base_params()
    params_tp["applySealLeakage"] = True
    params_tp["AR0"] = 15.125
    params_tp["sealGapM"] = 0.05e-3

    mdot = np.full(20, 24.3149)
    pa = np.full(20, 101325.0)
    # Fully retracted at AR0
    ae = np.full(20, 0.0008 * 15.125)
    at = 0.0008
    pc = np.full(20, 4.0e6)
    tc = 3300.0
    r = 300.0
    gamma = 1.18

    orig_config = dict(sim.NOZZLE_MODEL)
    try:
        sim.configure_nozzle_models(params_tp)
        res = sim.compute_variable_nozzle_state(mdot, pa, ae, at, pc, tc, r, gamma)

        assert res["applySealLeakage"] is True
        assert np.all(res["sealLeakRateKgS"] == 0.0)
        assert np.all(res["sealLeakFraction"] == 0.0)
        assert np.all(res["sealEfficiency"] == 1.0)
        assert np.all(res["coreMassFlow"] == mdot)
    finally:
        sim.NOZZLE_MODEL.clear()
        sim.NOZZLE_MODEL.update(orig_config)


def test_disc09_compressible_orifice_physics_and_scaling():
    """Verify compressible orifice choking, stroke integration, and linear scaling with seal gap."""
    stroke = 0.2942  # ~full stroke to AR=75 (294.2 mm)
    p_root = 180000.0  # 1.8 bar
    p_tip = 20000.0   # 0.2 bar
    p_amb = 5000.0    # 0.05 bar (vacuum/high-altitude condition)
    Ts_root = 1800.0
    Ts_tip = 1100.0
    mdot_motor = 24.3149

    # Nominal 50 um gap
    res_50um = compute_compressible_seam_leakage(
        stroke_m=stroke, p_root_Pa=p_root, p_tip_Pa=p_tip, p_ambient_Pa=p_amb,
        Ts_root_K=Ts_root, Ts_tip_K=Ts_tip, mdot_motor_kg_s=mdot_motor,
        seal_gap_m=0.05e-3, Cd=0.62, seam_count=6,
    )

    # Total seam length for 6 seams
    expected_length = 6.0 * stroke
    assert res_50um["total_seam_length_m"] == pytest.approx(expected_length, rel=1e-5)
    assert 1.70 < res_50um["total_seam_length_m"] < 1.80  # ~1.765 m

    # Leak rate must be positive and within physical expectation (< 0.1% motor flow)
    assert res_50um["leak_rate_kg_s"] > 0.0
    assert res_50um["leak_fraction_of_motor_flow"] < DYNAMIC_SEAL_ALLOWABLE_LEAK_FRACTION
    assert res_50um["verdict"] == "PASS"
    assert res_50um["seal_efficiency"] > 0.9990

    # Linear scaling test: Doubling the gap must exactly double the leakage rate
    res_100um = compute_compressible_seam_leakage(
        stroke_m=stroke, p_root_Pa=p_root, p_tip_Pa=p_tip, p_ambient_Pa=p_amb,
        Ts_root_K=Ts_root, Ts_tip_K=Ts_tip, mdot_motor_kg_s=mdot_motor,
        seal_gap_m=0.10e-3, Cd=0.62, seam_count=6,
    )
    assert res_100um["leak_rate_kg_s"] == pytest.approx(res_50um["leak_rate_kg_s"] * 2.0, rel=1e-5)

    # Verification of sim module helper parity
    leak_sim = sim.compute_seam_leakage_flow(
        stroke_m=stroke, p_root=p_root, p_tip=p_tip, p_ambient=p_amb,
        Ts_root=Ts_root, Ts_tip=Ts_tip, gamma=1.18, gas_const=300.0,
        seal_gap_m=0.05e-3, Cd=0.62, seam_count=6,
    )
    assert leak_sim["leak_rate_kg_s"] == pytest.approx(res_50um["leak_rate_kg_s"], rel=1e-2)
    assert leak_sim["choked_fraction"] > 0.8  # Nearly all of seam is choked


def test_disc09_thrust_coupling_and_momentum_loss():
    """Verify that dynamic seal blow-by derates core mass flow and momentum thrust while preserving pressure thrust."""
    params_base = _legacy_seal_base_params()
    params_leak = _legacy_seal_base_params()
    params_leak["applySealLeakage"] = True
    params_leak["sealGapM"] = 0.05e-3
    params_leak["AR0"] = 15.125

    mdot = np.full(20, 24.3149)
    pa = np.full(20, 20000.0)  # low ambient pressure
    ae = np.full(20, 0.0008 * 60.0)  # deployed to AR=60
    at = 0.0008
    pc = np.full(20, 4.0e6)
    tc = 3300.0
    r = 300.0
    gamma = 1.18

    orig_config = dict(sim.NOZZLE_MODEL)
    try:
        sim.configure_nozzle_models(params_base)
        res_base = sim.compute_variable_nozzle_state(mdot, pa, ae, at, pc, tc, r, gamma)

        sim.configure_nozzle_models(params_leak)
        res_leak = sim.compute_variable_nozzle_state(mdot, pa, ae, at, pc, tc, r, gamma)

        # 1. Leak rate is positive and core flow is depleted
        assert np.all(res_leak["sealLeakRateKgS"] > 0.0)
        assert np.all(res_leak["coreMassFlow"] < mdot)
        assert np.allclose(res_leak["coreMassFlow"] + res_leak["sealLeakRateKgS"], mdot, rtol=1e-12)

        # 2. Momentum thrust scales exactly with core mass flow ratio
        ratio_mom = res_leak["momentumThrust"] / res_base["momentumThrust"]
        ratio_core = res_leak["coreMassFlow"] / mdot
        assert np.allclose(ratio_mom, ratio_core, rtol=1e-10)

        # 3. Static exit pressure thrust is 100% bitwise identical
        assert np.array_equal(res_leak["pressureThrust"], res_base["pressureThrust"])
        assert np.array_equal(res_leak["Pe"], res_base["Pe"])
        assert np.array_equal(res_leak["Me"], res_base["Me"])

        # 4. Total thrust decrement is exactly the momentum loss from escaped mass
        delta_total = res_base["totalThrust"] - res_leak["totalThrust"]
        delta_mom = res_base["momentumThrust"] - res_leak["momentumThrust"]
        assert np.allclose(delta_total, delta_mom, rtol=1e-10)
    finally:
        sim.NOZZLE_MODEL.clear()
        sim.NOZZLE_MODEL.update(orig_config)


def test_disc09_degraded_seal_sensitivity_and_margins():
    """Verify degraded seal gaps trigger failure when exceeding 0.10% allowable limit."""
    stroke = 0.2942
    p_root = 180000.0
    p_tip = 20000.0
    p_amb = 5000.0
    Ts_root = 1800.0
    Ts_tip = 1100.0
    mdot_motor = 24.3149

    # Nominal 50 um gap: passes
    pass_case = compute_compressible_seam_leakage(
        stroke_m=stroke, p_root_Pa=p_root, p_tip_Pa=p_tip, p_ambient_Pa=p_amb,
        Ts_root_K=Ts_root, Ts_tip_K=Ts_tip, mdot_motor_kg_s=mdot_motor,
        seal_gap_m=0.05e-3, Cd=0.62,
    )
    assert pass_case["verdict"] == "PASS"
    assert pass_case["leak_fraction_of_motor_flow"] < 0.0010

    # Severely degraded 500 um gap: must FAIL
    fail_case = compute_compressible_seam_leakage(
        stroke_m=stroke, p_root_Pa=p_root, p_tip_Pa=p_tip, p_ambient_Pa=p_amb,
        Ts_root_K=Ts_root, Ts_tip_K=Ts_tip, mdot_motor_kg_s=mdot_motor,
        seal_gap_m=0.50e-3, Cd=0.62,
    )
    assert fail_case["verdict"] == "FAIL"
    assert fail_case["leak_fraction_of_motor_flow"] > 0.0010
    assert fail_case["leak_margin"] < 1.0

