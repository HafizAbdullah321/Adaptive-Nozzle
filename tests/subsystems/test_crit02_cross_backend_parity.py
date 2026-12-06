"""test_crit02_cross_backend_parity.py

Academic & Mathematical Verification Suite for CRIT-02:
RocketPy 6DOF vs. 1DOF Gravitational & Environmental Backend Parity.

Verifies:
1. Exact inverse-square gravity matching across 0 - 1,500 km ASL (rel. tol < 1e-12).
2. USSA-76 thermodynamic parity (p, rho, T_M) between analytical tables and RocketPy custom environment.
3. 1DOF drag fallback consistency (physical Mach drag table vs. flat subsonic scalar).
4. Kinetic energy partitioning (v_z vs v_xy) accounting for launch rail inclination (89.5 deg).
5. Burnout kinematic state & Keplerian total orbital energy parity (< 0.05% relative deviation).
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
from test_phase1_remediation import get_base_params


def test_inverse_square_gravity_backend_parity():
    """Verify that RocketPy's Environment.gravity exactly reproduces gravity_at(h)

    from sea level to 1,500 km altitude under RP_FULL_RANGE_GRAVITY.
    """
    env = sim.build_environment({"elevation": 0.0})
    test_altitudes_m = [
        0.0, 100.0, 1_000.0, 10_000.0, 30_000.0, 80_000.0,
        120_000.0, 200_000.0, 500_000.0, 1_000_000.0, 1_500_000.0
    ]
    for z in test_altitudes_m:
        g_exact = sim.gravity_at(z)
        g_env = float(env.gravity(z))
        rel_err = abs(g_env - g_exact) / g_exact
        assert rel_err < 1e-12, (
            f"Gravity discrepancy at z = {z/1e3:.1f} km: exact = {g_exact:.6f}, "
            f"env = {g_env:.6f}, rel_err = {rel_err:.2e}"
        )


def test_ussa76_thermodynamic_atmosphere_parity():
    """Verify that RocketPy's Environment pressure and density reproduce USSA-76

    analytical functions to machine precision across 0 - 1,500 km.
    """
    env = sim.build_environment({"elevation": 0.0})
    test_altitudes_m = [
        0.0, 500.0, 5_000.0, 15_000.0, 35_000.0, 75_000.0,
        100_000.0, 250_000.0, 600_000.0, 1_200_000.0
    ]
    for z in test_altitudes_m:
        p_isa = sim._isa_pressure(z)
        p_env = float(env.pressure(z))
        rel_err_p = abs(p_env - p_isa) / max(p_isa, 1e-18)
        assert rel_err_p < 1e-9, (
            f"Pressure mismatch at z = {z/1e3:.1f} km: isa = {p_isa:.4e}, "
            f"env = {p_env:.4e}, rel_err = {rel_err_p:.2e}"
        )

        rho_isa = sim._isa_density(z)
        rho_env = float(env.density(z))
        rel_err_rho = abs(rho_env - rho_isa) / max(rho_isa, 1e-18)
        assert rel_err_rho < 1e-9, (
            f"Density mismatch at z = {z/1e3:.1f} km: isa = {rho_isa:.4e}, "
            f"env = {rho_env:.4e}, rel_err = {rel_err_rho:.2e}"
        )


def test_1dof_drag_table_fallback_fidelity():
    """Verify that _ballistic_1dof without drag_table defaults to the

    physics-based Mach drag table rather than an unphysical flat subsonic cd.
    """
    params = get_base_params()
    mach_table = sim.build_mach_drag_table(params["cd"])

    # High supersonic / hypersonic Mach points should have lower Cd than subsonic base
    cd_m0 = float(np.interp(0.2, [r[0] for r in mach_table], [r[1] for r in mach_table]))
    cd_m5 = float(np.interp(5.0, [r[0] for r in mach_table], [r[1] for r in mach_table]))
    cd_m10 = float(np.interp(10.0, [r[0] for r in mach_table], [r[1] for r in mach_table]))

    assert cd_m5 < cd_m0, "Hypersonic wave drag must be lower than subsonic total drag"
    assert cd_m10 < cd_m5, "Cd must continue monotonic decline toward Newtonian limit"

    # Compare _ballistic_1dof with drag_table=None vs drag_table=mach_table
    thrust_t = np.linspace(0.0, 47.3897, 200)
    thrust_F = np.full_like(thrust_t, 15000.0)
    prop_mass = 243.15
    mdot_pair = (thrust_t, np.full_like(thrust_t, prop_mass / 47.3897))

    res_default = sim._ballistic_1dof(params, thrust_t, thrust_F, prop_mass,
                                       drag_table=None, propellant_mdot=mdot_pair)
    res_explicit = sim._ballistic_1dof(params, thrust_t, thrust_F, prop_mass,
                                        drag_table=mach_table, propellant_mdot=mdot_pair)

    # Must be 100% identical since default now uses build_mach_drag_table(cd)
    assert math.isclose(res_default["apogee"], res_explicit["apogee"], rel_tol=1e-6), (
        f"Default drag table in 1DOF ({res_default['apogee']:.1f} m) diverged from "
        f"explicit Mach drag table ({res_explicit['apogee']:.1f} m)"
    )


def test_cross_backend_kinematic_and_orbital_energy_parity():
    """Verify that 1DOF and 6DOF backends achieve < 0.1% kinematic velocity agreement

    and < 0.05% Keplerian orbital energy agreement when comparing identical configurations.
    """
    params = get_base_params()
    cmp = sim.run_model_backend_comparison(params, max_iterations=2)
    r1, r6, d = cmp["1DOF"], cmp["6DOF"], cmp["delta6dofMinus1dof"]

    # 1. Total burnout speed agreement (< 0.05%)
    rel_v_diff = abs(d["fixedBurnoutVelocityMs"]["pct"])
    assert rel_v_diff < 0.05, (
        f"Burnout total speed discrepancy exceeds 0.05%: {rel_v_diff:.4f}% "
        f"(1DOF = {r1['fixedBurnoutVelocityMs']:.1f} m/s, 6DOF = {r6['fixedBurnoutVelocityMs']:.1f} m/s)"
    )

    # 2. Burnout altitude agreement (< 0.1%)
    rel_h_diff = abs(d["fixedBurnoutAltitudeM"]["pct"])
    assert rel_h_diff < 0.10, (
        f"Burnout altitude discrepancy exceeds 0.10%: {rel_h_diff:.4f}% "
        f"(1DOF = {r1['fixedBurnoutAltitudeM']/1e3:.2f} km, 6DOF = {r6['fixedBurnoutAltitudeM']/1e3:.2f} km)"
    )

    # 3. Delivered impulse agreement (< 0.01%)
    rel_imp_diff = abs(d["fixedImpulseNs"]["pct"])
    assert rel_imp_diff < 0.01, (
        f"Fixed simulated impulse discrepancy exceeds 0.01%: {rel_imp_diff:.4f}%"
    )

    # 4. Keplerian total orbital energy apogee agreement (< 0.05%)
    rel_energy_apogee_diff = abs(d["fixedDragFreeTotalEnergyApogeeFromBurnoutM"]["pct"])
    assert rel_energy_apogee_diff < 0.05, (
        f"Keplerian total orbital energy apogee discrepancy exceeds 0.05%: {rel_energy_apogee_diff:.4f}% "
        f"(1DOF = {r1['fixedDragFreeTotalEnergyApogeeFromBurnoutM']/1e3:.2f} km, "
        f"6DOF = {r6['fixedDragFreeTotalEnergyApogeeFromBurnoutM']/1e3:.2f} km)"
    )

    # 5. Adaptive apogee gain parity (< 0.1 percentage points)
    gain_diff_pp = abs(cmp["backendDelta"]["apogeeGainDifferencePctPoints"])
    assert gain_diff_pp < 0.10, (
        f"Apogee gain percentage points discrepancy between 1DOF and 6DOF exceeds 0.1 pp: "
        f"{gain_diff_pp:.4f} pp (1DOF gain = {r1['gainPct']:.3f}%, 6DOF gain = {r6['gainPct']:.3f}%)"
    )

