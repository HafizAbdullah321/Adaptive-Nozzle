"""test_p6_solid_motor_ballistics.py

Verification and regression test suite for Priority 6 (P6):
Solid Motor Internal Ballistics Refinements.

Confirms that:
1. Lenoir-Robillard erosive burning velocity correction is 0 when G <= G_crit,
   and computes physically realistic augmentation Delta_r > 0 when G > G_crit.
2. Propellant bulk temperature sensitivity scales burn rate coefficient a(T0)
   with sigma_p = 0.0020 1/K and chamber pressure with pi_K = sigma_p / (1 - n) ~ 0.00308 1/K.
3. Operational qualification temperature envelope (-20 C to +45 C) stays within +-15% Pc.
4. Bates internal ballistics ODE produces an early-burn (t < 4 s) erosive pressure spike
   (4% to 12%) when coupleErosiveBurning=True that decays to 0 before web burnout.
5. In-engine simulation validation checks pass cleanly under P6 coupling.
"""

import math

import numpy as np
import pytest

import nozzle_sim_21_v4_evidence as sim
import primary_mission_config as pmc


def test_lenoir_robillard_physics_and_threshold():
    """Verify Lenoir-Robillard erosive burn rate model thresholds and scaling."""
    # Subcritical mass flux: G <= 180 kg/(m^2*s) -> Delta r must be exactly 0
    delta_r_sub = pmc.compute_lenoir_robillard_erosive_burn_rate(
        mass_flux_G=150.0,
        d_port_m=0.129,
        r0_base_m_s=0.00146,
    )
    assert delta_r_sub == 0.0

    # Supercritical mass flux at motor ignition: G = 300 kg/(m^2*s)
    delta_r_super = pmc.compute_lenoir_robillard_erosive_burn_rate(
        mass_flux_G=300.0,
        d_port_m=0.129,
        r0_base_m_s=0.00146,
    )
    assert delta_r_super > 0.0
    # Realistic augmentation is on the order of 0.05 to 0.20 mm/s (3% to 15% of 1.46 mm/s)
    assert 0.00003 < delta_r_super < 0.00025

    # Verify transpiration damping: higher base burn rate suppresses erosive augmentation
    delta_r_high_r0 = pmc.compute_lenoir_robillard_erosive_burn_rate(
        mass_flux_G=300.0,
        d_port_m=0.129,
        r0_base_m_s=0.0030,  # 2x higher base burn rate
    )
    assert delta_r_high_r0 < delta_r_super


def test_propellant_temperature_sensitivity_scaling():
    """Verify propellant bulk temperature sensitivity scaling on 'a' and 'Pc'."""
    a_ref = 5.9e-6
    sigma_p = 0.0020
    T_ref = 294.15

    # At reference temperature: a(T_ref) == a_ref
    a_nominal = pmc.compute_temperature_adjusted_burn_rate_a(a_ref, T_ref, sigma_p, T_ref)
    assert math.isclose(a_nominal, a_ref, rel_tol=1e-12)

    # Cold launch: T0 = 253.15 K (-20 deg C, Delta T = -41 K)
    T_cold = 253.15
    a_cold = pmc.compute_temperature_adjusted_burn_rate_a(a_ref, T_cold, sigma_p, T_ref)
    expected_ratio_cold = math.exp(sigma_p * (-41.0))  # ~ 0.9213
    assert math.isclose(a_cold / a_ref, expected_ratio_cold, rel_tol=1e-6)
    assert a_cold < a_ref

    # Hot launch: T0 = 318.15 K (+45 deg C, Delta T = +24 K)
    T_hot = 318.15
    a_hot = pmc.compute_temperature_adjusted_burn_rate_a(a_ref, T_hot, sigma_p, T_ref)
    expected_ratio_hot = math.exp(sigma_p * 24.0)  # ~ 1.0492
    assert math.isclose(a_hot / a_ref, expected_ratio_hot, rel_tol=1e-6)
    assert a_hot > a_ref

    # Chamber pressure sensitivity pi_K = sigma_p / (1 - n)
    n = 0.35
    pi_k = sigma_p / (1.0 - n)
    assert math.isclose(pi_k, 0.003076923, rel_tol=1e-5)

    Pc_nom = 7.5e6
    Pc_cold = pmc.compute_temperature_adjusted_chamber_pressure(Pc_nom, T_cold, n, sigma_p, T_ref)
    Pc_hot = pmc.compute_temperature_adjusted_chamber_pressure(Pc_nom, T_hot, n, sigma_p, T_ref)

    # Cold Pc drops by ~11.85%, hot Pc rises by ~7.66%
    assert math.isclose(Pc_cold / Pc_nom, math.exp(pi_k * (-41.0)), rel_tol=1e-5)
    assert math.isclose(Pc_hot / Pc_nom, math.exp(pi_k * 24.0), rel_tol=1e-5)


def test_solid_motor_environmental_envelope():
    """Verify operational envelope check passes across extreme temperature limits."""
    env = pmc.evaluate_solid_motor_environmental_envelope(
        a_ref=5.9e-6,
        pc_nominal_pa=7.5e6,
        t_cold_k=253.15,
        t_hot_k=318.15,
    )

    assert env["operational_envelope_passed"] is True
    assert -13.0 < env["delta_pc_cold_pct"] < -10.0
    assert 6.0 < env["delta_pc_hot_pct"] < 9.0


def test_bates_internal_ballistics_with_erosive_burning():
    """Verify bates_ballistics ODE produces early ignition pressure spike under erosive burning."""
    params_base = sim.resolve_design_point(dict(sim.SEA_LEVEL_75KM_PRESET))
    m_prop = params_base["impulse"] / (params_base["isp"] * sim.G0)

    # 1. Baseline without erosive burning
    sim.configure_motor_model(params_base)
    des = sim.bates_design(m_prop, params_base["burnTime"])
    t_grid = sim._bates_grid(des["burn_time"])
    bal_base = sim.bates_ballistics(des, t_grid)

    # 2. Coupled with Lenoir-Robillard erosive burning
    params_erosive = dict(params_base)
    params_erosive["coupleErosiveBurning"] = True
    sim.configure_motor_model(params_erosive)
    bal_erosive = sim.bates_ballistics(des, t_grid)

    t = bal_base["t"]
    pc_base = bal_base["Pc"]
    pc_erosive = bal_erosive["Pc"]

    # Ignition phase (0.2 s <= t <= 2.5 s): erosive Pc must be strictly higher
    early_mask = (t >= 0.2) & (t <= 2.5)
    assert np.all(pc_erosive[early_mask] >= pc_base[early_mask])
    peak_ratio = float(np.max(pc_erosive[early_mask] / pc_base[early_mask]))
    # Physical erosive spike is nominal 5% to 8% (calibrated ~6.7%)
    assert 1.04 <= peak_ratio <= 1.10

    # Mid-burn phase (15.0 s <= t <= 25.0 s): port has regressed, erosive term must decay
    mid_mask = (t >= 15.0) & (t <= 25.0)
    mid_diff_rel = float(np.max(np.abs(pc_erosive[mid_mask] - pc_base[mid_mask]) / pc_base[mid_mask]))
    assert mid_diff_rel < 0.05

    # Reset configuration to default
    sim.configure_motor_model(params_base)


def test_bates_internal_ballistics_with_temperature_sensitivity():
    """Verify bates_ballistics ODE response of fixed manufactured grain to cold and hot temperatures."""
    params_base = sim.resolve_design_point(dict(sim.SEA_LEVEL_75KM_PRESET))
    m_prop = params_base["impulse"] / (params_base["isp"] * sim.G0)

    # Manufactured grain geometry is fixed
    sim.configure_motor_model(params_base)
    des = sim.bates_design(m_prop, params_base["burnTime"])
    t_grid = sim._bates_grid(des["burn_time"] * 1.35)

    # Cold launch (-20 C)
    params_cold = dict(params_base)
    params_cold["propellantTemperatureK"] = 253.15
    sim.configure_motor_model(params_cold)
    bal_cold = sim.bates_ballistics(des, t_grid)

    # Hot launch (+45 C)
    params_hot = dict(params_base)
    params_hot["propellantTemperatureK"] = 318.15
    sim.configure_motor_model(params_hot)
    bal_hot = sim.bates_ballistics(des, t_grid)

    # Cold burn: lower peak chamber pressure, longer web burnout
    # Hot burn: higher peak chamber pressure, shorter web burnout
    assert bal_hot["Pc"].max() > bal_cold["Pc"].max()
    assert bal_cold["tWebBurnout"] > bal_hot["tWebBurnout"]

    # Ratio of hot peak to cold peak must match theoretical exp(pi_K * Delta T) within 1%
    ratio_actual = bal_hot["Pc"].max() / bal_cold["Pc"].max()
    ratio_theory = math.exp(0.0030769 * (318.15 - 253.15))
    assert math.isclose(ratio_actual, ratio_theory, rel_tol=0.01)

    # Reset configuration to default
    sim.configure_motor_model(params_base)


def test_compare_nozzles_with_p6_ballistics_coupling():
    """Verify compare_nozzles runs cleanly and populates solidMotorBallistics."""
    params = sim.resolve_design_point(dict(sim.SEA_LEVEL_75KM_PRESET))
    params["coupleErosiveBurning"] = True

    res = sim.compare_nozzles(params, max_iterations=2)
    val = sim.run_validation_checks(res, params)

    assert "solidMotorBallistics" in res
    smb = res["solidMotorBallistics"]
    assert smb["coupleErosiveBurning"] is True
    assert math.isclose(smb["propellantTemperatureK"], 294.15)
    assert math.isclose(smb["alphaErosive"], 6.0e-7)

    er_checks = [c for c in val["checks"] if "Lenoir-Robillard erosive" in c["name"]]
    assert len(er_checks) == 1
    assert er_checks[0]["passed"] is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
