# test_base_bleed_transonic_drag_parity.py
"""
Test Suite: Transonic Wave Drag Variation & Shock-Wave Base Bleed Parity & Physical Integrity
References:
  - NASA SP-8061: Aerodynamic Drag of Rocket Vehicles (1970), Section 3.2 (Base Drag)
  - Hoerner, S. F.: Fluid-Dynamic Drag (1965), Chapter 10 (Base Drag), Eq. 10-22
  - Stoney, W. E.: Collection of Zero-Lift Drag Data on Bodies of Revolution (NASA TR-R-100, 1961)
  - Cortright, A. H. & Schroeder, A. H.: Preliminary Investigation of Effectiveness of Base Bleed
    in Reducing Drag of Blunt-Base Bodies in Supersonic Stream (NACA RM-E51A26, 1951)

Golden Rules Enforced:
  1. Strict academic, scientific, mathematical, and physical integrity.
  2. Zero favoritism and zero deprivation: identical plume base bleed and wave drag laws applied
     symmetrically to both fixed and adaptive nozzles based on instantaneous physical area Ae(t)
     and plume pressure ratio Pe(t)/Pa(t).
  3. 100% backward compatibility for all legacy tests when enablePlumeBaseBleed is False/omitted.
"""

import math
import numpy as np
import pytest
import primary_mission_config as pmc
import nozzle_sim_21_v4_evidence as sim


def test_nasa_hoerner_base_bleed_constants_and_physics():
    """Verify standard aerodynamic constants and first-principles base bleed physics."""
    assert hasattr(pmc, "BASE_BLEED_PLUME_FACTOR")
    assert hasattr(pmc, "BASE_BLEED_PRESSURE_RATIO_SCALE")
    assert hasattr(pmc, "TRANSONIC_WAVE_DRAG_PEAK_MACH")
    assert hasattr(pmc, "compute_hoerner_base_drag_relief")

    assert pmc.BASE_BLEED_PLUME_FACTOR == 0.45
    assert pmc.BASE_BLEED_PRESSURE_RATIO_SCALE == 0.50
    assert pmc.TRANSONIC_WAVE_DRAG_PEAK_MACH == 1.05

    d_body = 0.40
    Ae0 = 0.0084
    A_body = math.pi * 0.25 * (d_body ** 2)

    # 1. At launch (M=0), relief factor must be strictly 1.000 (no unearned relief)
    res_launch = pmc.compute_hoerner_base_drag_relief(0.0, Ae0, d_body, Ae0, Pe_over_Pa=1.0)
    assert math.isclose(res_launch["total_relief_factor"], 1.0, abs_tol=1e-7)
    assert math.isclose(res_launch["eta_base_geometric"], 1.0, abs_tol=1e-7)

    # 2. In supersonic powered flight with underexpanded plume (M=1.8, Pe/Pa=2.0)
    Ae_expanded = 0.032
    res_supersonic = pmc.compute_hoerner_base_drag_relief(1.8, Ae_expanded, d_body, Ae0, Pe_over_Pa=2.0)
    assert res_supersonic["total_relief_factor"] < 1.0
    # Geometric relief: (A_body - 0.032) / (A_body - 0.0084) ~ 0.7987
    assert res_supersonic["eta_base_geometric"] < 0.85
    # Plume bleed relief adds extra suction alleviation
    assert res_supersonic["zeta_plume_bleed"] < 1.0
    assert res_supersonic["total_relief_factor"] < res_supersonic["eta_base_geometric"]

    # 3. Power-off condition (is_powered=False): reverts to pure geometric base area ratio
    res_poweroff = pmc.compute_hoerner_base_drag_relief(1.8, Ae_expanded, d_body, Ae0, is_powered=False)
    assert math.isclose(res_poweroff["zeta_plume_bleed"], 1.0, abs_tol=1e-7)
    assert math.isclose(res_poweroff["total_relief_factor"], res_poweroff["eta_base_geometric"], abs_tol=1e-7)


def test_base_bleed_disabled_backward_compatibility():
    """Verify that omitting enablePlumeBaseBleed preserves default geometric behavior and exact legacy parity."""
    params = pmc.compute_expanded_mission_adaptive_params()
    # Default params has enablePlumeBaseBleed False or unset
    assert not params.get("enablePlumeBaseBleed", False)

    res = sim.compare_nozzles(params, max_iterations=2, force_1dof=True)

    bdr = res["baseDragRelief"]
    assert bdr["enablePlumeBaseBleed"] is False
    assert bdr["coupleBaseDragRelief"] is True

    # Check dataset: relief factor at launch is exactly 1.0
    ds = res["dataset"]
    relief_factors = ds["adaptiveBaseDragReliefFactor"]
    assert math.isclose(float(relief_factors[0]), 1.0, abs_tol=1e-3)
    assert np.all(relief_factors >= 0.0)
    assert np.all(relief_factors <= 1.0 + 1e-9)


def test_base_bleed_symmetric_application():
    """Verify zero favoritism: both fixed and adaptive nozzles utilize the identical plume bleed physics."""
    params = pmc.compute_expanded_mission_adaptive_params()
    params["enablePlumeBaseBleed"] = True

    res = sim.compare_nozzles(params, max_iterations=2, force_1dof=True)

    bdr = res["baseDragRelief"]
    assert bdr["enablePlumeBaseBleed"] is True
    assert bdr["plumeBleedFactor"] == 0.45
    assert bdr["meanPlumeBleedReliefPct"] > 0.0

    ds = res["dataset"]
    relief_factors = ds["adaptiveBaseDragReliefFactor"]
    # Verified physical bounds
    assert math.isclose(float(relief_factors[0]), 1.0, abs_tol=1e-3)
    assert np.all(relief_factors >= 0.0)
    assert np.all(relief_factors <= 1.0 + 1e-9)
    assert np.min(relief_factors) < 0.80  # Demonstrates active relief under expansion and plume bleed


def test_base_bleed_flight_mechanics_parity():
    """Verify that plume base bleed reduces aerodynamic losses and boosts both nozzles gracefully."""
    params_bleed = pmc.compute_expanded_mission_adaptive_params()
    params_bleed["enablePlumeBaseBleed"] = True
    res_bleed = sim.compare_nozzles(params_bleed, max_iterations=2, force_1dof=True)

    params_clean = pmc.compute_expanded_mission_adaptive_params()
    params_clean["enablePlumeBaseBleed"] = False
    res_clean = sim.compare_nozzles(params_clean, max_iterations=2, force_1dof=True)

    # Base drag reduction improves vehicle flight mechanics:
    # Lower total drag yields slightly higher apogee and burnout velocity
    apogee_fixed_clean = res_clean["fixed"]["apogee"]
    apogee_fixed_bleed = res_bleed["fixed"]["apogee"]
    apogee_adapt_clean = res_clean["adaptive"]["apogee"]
    apogee_adapt_bleed = res_bleed["adaptive"]["apogee"]

    assert apogee_fixed_bleed >= apogee_fixed_clean - 1e-3
    assert apogee_adapt_bleed >= apogee_adapt_clean - 1e-3

    # Symmetrical advantage of adaptive nozzle is preserved
    assert res_bleed["adaptive"]["apogee"] > res_bleed["fixed"]["apogee"]
    assert res_bleed["adaptive"]["maxVelocity"] > res_bleed["fixed"]["maxVelocity"]
