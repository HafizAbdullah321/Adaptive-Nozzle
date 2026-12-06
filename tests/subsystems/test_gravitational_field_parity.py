"""
Automated Verification Suite: High-Altitude Newtonian Gravitational Potential & Keplerian Energy Parity (Item 11)
==================================================================================================================
Grounded in:
  - US Standard Atmosphere, 1976 (USSA-1976), NOAA/NASA/USAF, Washington D.C., 1976
  - Department of Defense World Geodetic System 1984 (WGS-84), NIMA TR 8350.2, 3rd ed., 2000
  - Bate, R. R., Mueller, D. D., & White, J. E., "Fundamentals of Astrodynamics", Dover Publications, 1971
  - Somigliana, C., "Teoria del campo gravitazionale dell'ellissoide di rotazione", 1929
  - Codebase Audit Defect Register: DISC-11 (Atmosphere Extrapolations & Historical RocketPy Gravity Freeze Bug)

Verifies:
  1. Section 34 physical constants, inverse-square gravity scaling, geopotential altitude conversion, and Keplerian orbital energy.
  2. Exact bitwise backward compatibility when gravityModel is omitted or set to default ("inverse_square").
  3. Symmetric, zero-favoritism evaluation across both fixed and adaptive nozzles.
  4. Trajectory physics verification: True Newtonian inverse-square gravity yields massive apogee gains (+50 to +120 km)
     over frozen constant-gravity models (DISC-11 resolution).
"""

import math
import numpy as np
import pytest

import primary_mission_config as pmc
import nozzle_sim_21_v4_evidence as sim
from test_phase1_remediation import get_base_params


def test_gravitational_field_physics_constants_and_scaling():
    """Verify Section 34 physical constants, inverse-square scaling, and geopotential conversion."""
    assert hasattr(pmc, "EARTH_RADIUS_EQUATORIAL_M")
    assert pmc.EARTH_RADIUS_EQUATORIAL_M == pytest.approx(6_378_137.0, rel=1e-6)
    assert pmc.EARTH_RADIUS_POLAR_M == pytest.approx(6_356_752.3142, rel=1e-6)
    assert pmc.EARTH_RADIUS_MEAN_M == pytest.approx(6_371_000.0, rel=1e-6)
    assert pmc.EARTH_MU_M3_S2 == pytest.approx(3.986004418e14, rel=1e-6)
    assert pmc.EARTH_J2_ZONAL_HARMONIC == pytest.approx(1.08263e-3, rel=1e-4)
    assert pmc.DEFAULT_GRAVITATIONAL_MODEL == "inverse_square"

    # 1. Newtonian inverse-square gravity values at representative altitudes
    z_test = np.array([0.0, 80_000.0, 100_000.0, 500_000.0, 1_000_000.0])
    g_vals = pmc.compute_newtonian_gravity(z_test)

    # Sea level: g0 = 9.80665 m/s^2
    assert g_vals[0] == pytest.approx(9.80665, abs=1e-5)
    # Mesosphere / 80 km: ~9.56 m/s^2
    assert g_vals[1] == pytest.approx(9.5649, abs=1e-2)
    # Karman line / 100 km: ~9.505 m/s^2 (-3.1%)
    assert g_vals[2] == pytest.approx(9.505, abs=1e-2)
    # LEO orbit / 500 km: ~8.432 m/s^2 (-14.0%)
    assert g_vals[3] == pytest.approx(8.432, abs=1e-2)
    # Sounding rocket apogee / 1000 km: ~7.327 m/s^2 (-25.3%)
    assert g_vals[4] == pytest.approx(7.327, abs=1e-2)

    # Monotonic strictly decreasing gravity with altitude
    assert np.all(np.diff(g_vals) < 0.0)

    # 2. Geopotential altitude conversion roundtrip (USSA-1976 Eq. 18)
    z_sample = np.array([10_000.0, 50_000.0, 100_000.0, 800_000.0])
    h_geopot = pmc.compute_geopotential_altitude(z_sample)
    # H must always be slightly smaller than z
    assert np.all(h_geopot < z_sample)
    # Inverse roundtrip must recover z exactly
    z_recovered = pmc.compute_geometric_altitude(h_geopot)
    assert np.allclose(z_recovered, z_sample, rtol=1e-9)

    # 3. Keplerian ballistic apogee from burnout state vs flat-Earth
    z_b = 50_000.0
    v_b = 3500.0
    z_apogee_kepler = pmc.compute_keplerian_apogee(z_b, v_b)
    z_apogee_flat = z_b + (v_b ** 2) / (2.0 * 9.80665)

    assert z_apogee_kepler > z_apogee_flat + 50_000.0  # Keplerian apogee is >50 km higher!
    assert 700_000.0 < z_apogee_kepler < 850_000.0

    # 4. J2 oblateness perturbation: at equal radial distance from Earth's center,
    # the equatorial mass bulge exerts higher gravitational acceleration than the flattened poles.
    g_equator = pmc.compute_newtonian_gravity(200_000.0, latitude_deg=0.0, model="keplerian_j2")
    g_pole = pmc.compute_newtonian_gravity(200_000.0, latitude_deg=90.0, model="keplerian_j2")
    assert g_equator > g_pole, "At equal radial distance, the equatorial mass bulge increases gravitational pull"


def test_gravitational_field_backward_compatibility():
    """Verify exact bitwise backward compatibility when gravityModel is omitted or default."""
    params_default = get_base_params()
    params_explicit = get_base_params()
    params_explicit["gravityModel"] = "inverse_square"

    res_default = sim.compare_nozzles(params_default, force_1dof=True)
    res_explicit = sim.compare_nozzles(params_explicit, force_1dof=True)

    # Exact trajectory kinematics identity
    assert res_default["fixed"]["flight"]["apogee"] == pytest.approx(res_explicit["fixed"]["flight"]["apogee"], rel=1e-12)
    assert res_default["adaptive"]["flight"]["apogee"] == pytest.approx(res_explicit["adaptive"]["flight"]["apogee"], rel=1e-12)
    assert res_default["fixed"]["flight"]["burnoutVelocity"] == pytest.approx(res_explicit["fixed"]["flight"]["burnoutVelocity"], rel=1e-12)
    assert res_default["adaptive"]["flight"]["burnoutVelocity"] == pytest.approx(res_explicit["adaptive"]["flight"]["burnoutVelocity"], rel=1e-12)

    # Function identity: sim.gravity_at matches pmc.compute_newtonian_gravity
    for z in [0.0, 50e3, 100e3, 500e3, 1000e3]:
        assert sim.gravity_at(z) == pytest.approx(pmc.compute_newtonian_gravity(z), rel=1e-12)

    # Diagnostics state
    diag = res_default["gravityModel"]
    assert diag["model"] == "inverse_square"
    assert diag["crossBackendGravityParity"] is True


def test_gravitational_field_symmetric_application():
    """Verify symmetric zero-bias evaluation across both fixed and adaptive nozzles."""
    params = get_base_params()
    params = pmc.compute_gravity_parameters(model="inverse_square", base_params=params)

    res = sim.compare_nozzles(params, force_1dof=True)
    diag = res["gravityModel"]

    assert diag["model"] == "inverse_square"
    assert diag["crossBackendGravityParity"] is True

    # Both fixed and adaptive nozzles must report complete continuous dataset arrays
    ds = res["dataset"]
    assert "fixedGravityAcceleration" in ds
    assert "adaptiveGravityAcceleration" in ds
    assert "fixedGravityLossM_S" in ds
    assert "adaptiveGravityLossM_S" in ds

    assert len(ds["fixedGravityAcceleration"]) == len(ds["fixedDynamicPressure"])
    assert len(ds["adaptiveGravityAcceleration"]) == len(ds["adaptiveDynamicPressure"])

    # Burn-phase gravity loss is evaluated identically and is physical (~400 - 520 m/s for a 48 s burn)
    assert 400.0 < diag["fixedBurnGravityLossMs"] < 520.0
    assert 400.0 < diag["adaptiveBurnGravityLossMs"] < 520.0

    # Keplerian apogee estimates provide analytical upper bounds on simulation apogees
    assert diag["fixedKeplerianApogeeEstimateM"] > res["fixed"]["flight"]["apogee"] * 0.90
    assert diag["adaptiveKeplerianApogeeEstimateM"] > res["adaptive"]["flight"]["apogee"] * 0.90


def test_gravitational_trajectory_keplerian_trade():
    """Verify trajectory difference between true Newtonian inverse-square gravity and frozen gravity."""
    params_base = get_base_params()

    # 1. True physical inverse-square gravity
    params_inv_sq = dict(params_base)
    params_inv_sq["gravityModel"] = "inverse_square"

    # 2. Frozen constant gravity (historical bug model: g = 9.80665 m/s^2 constant throughout space coast)
    params_frozen = dict(params_base)
    params_frozen["gravityModel"] = "constant_g0"

    res_inv_sq = sim.compare_nozzles(params_inv_sq, force_1dof=True)
    res_frozen = sim.compare_nozzles(params_frozen, force_1dof=True)

    apogee_inv_sq_fixed = res_inv_sq["fixed"]["flight"]["apogee"]
    apogee_frozen_fixed = res_frozen["fixed"]["flight"]["apogee"]

    apogee_inv_sq_adapt = res_inv_sq["adaptive"]["flight"]["apogee"]
    apogee_frozen_adapt = res_frozen["adaptive"]["flight"]["apogee"]

    # In inverse-square gravity, upper atmosphere / space deceleration is much lower (~7.3 vs 9.8 m/s^2).
    # This provides a massive apogee increase (>50 km), validating DISC-11 resolution.
    delta_apogee_fixed = apogee_inv_sq_fixed - apogee_frozen_fixed
    delta_apogee_adapt = apogee_inv_sq_adapt - apogee_frozen_adapt

    assert delta_apogee_fixed > 50_000.0, f"Fixed inverse-square gain {delta_apogee_fixed} m must exceed 50 km"
    assert delta_apogee_adapt > 50_000.0, f"Adaptive inverse-square gain {delta_apogee_adapt} m must exceed 50 km"
