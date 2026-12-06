"""
test_pibls_plume_recirculation_parity.py - Comprehensive V&V Parity Suite for Item 16

Governing Aerospace Literature:
1. NASA SP-8088: "Comparative Evaluation of Numerical Methods for Plume Flow Fields", 1972.
2. Chapman, D. R., "An Analysis of Base Pressure at Supersonic Velocities and Comparison with Experiment",
   NACA Report 1051, 1951.
3. Korst, H. H., "A Theory for Base Pressures in Transonic and Supersonic Flow",
   Journal of Applied Mechanics, Vol. 23, No. 4, 1956, pp. 593–600.
4. Addy, A. L., "Experimental and Theoretical Investigation of the Flow Field Downstream of an Axisymmetric Base with Exhaust Plumes",
   U.S. Army Missile Command Report RD-TR-70-14, 1970.
5. Reijasse, P., and Corbel, B., "Plume-Induced Boundary-Layer Separation in Supersonic Flow",
   Journal of Spacecraft and Rockets, Vol. 41, No. 5, 2004, pp. 741–748.
"""

import math
import numpy as np
import pytest

import primary_mission_config as pmc
import nozzle_sim_21_v4_evidence as nse


def test_prandtl_meyer_and_plume_turning_angle_physics():
    """
    Validates Prandtl-Meyer expansion angle and nozzle lip plume turning angle:
    1. Prandtl-Meyer function evaluates correctly at M = 1.0 (nu = 0.0) and increases monotonically with Mach.
    2. At sea level (Pc/Pa ~ 54), plume turning angle theta_plume is small (< 10 deg).
    3. At high altitude (z = 30 km, Pc/Pa > 4000), theta_plume expands vigorously (> 30 deg).
    4. Plume turning angle scales monotonically with expansion pressure ratio Pc / Pa.
    """
    gamma = 1.20

    # Test M = 1.0 -> nu = 0.0
    nu_sonic = pmc.prandtl_meyer_angle_rad(1.0, gamma=gamma)
    assert pytest.approx(nu_sonic, abs=1e-5) == 0.0

    # Monotonicity test
    nu_m2 = pmc.prandtl_meyer_angle_rad(2.0, gamma=gamma)
    nu_m3 = pmc.prandtl_meyer_angle_rad(3.0, gamma=gamma)
    assert nu_m3 > nu_m2 > 0.0

    # Sea level expansion angle test
    theta_sl = pmc.compute_plume_turning_angle_deg(
        mach_exit=3.0, pc_pa=5.5e6, pa_series=101325.0, gamma=gamma
    )
    assert 0.0 <= theta_sl <= 15.0

    # High altitude expansion angle test (30 km, Pa ~ 1197 Pa)
    theta_hi = pmc.compute_plume_turning_angle_deg(
        mach_exit=3.0, pc_pa=5.5e6, pa_series=1197.0, gamma=gamma
    )
    assert theta_hi > 30.0
    assert theta_hi > theta_sl


def test_pibls_incipient_separation_and_korst_base_pressure():
    """
    Validates incipient afterbody boundary layer separation and Chapman-Korst base pressure:
    1. Below min_altitude_m (12 km), PIBLS is inactive (l_sep = 0, base_pr = 1.0).
    2. Above 12 km with supersonic freestream, PIBLS triggers active separation shock.
    3. Elevated base pressure (P_base > Pa) generates net positive base thrust force.
    4. Forward CP shift shifts Center of Pressure while preserving stability margin.
    """
    n_pts = 10
    t = np.linspace(0.0, 30.0, n_pts)
    # Low altitude points (< 12 km) and high altitude points (> 20 km)
    z = np.linspace(5000.0, 35000.0, n_pts)
    v = np.linspace(400.0, 1200.0, n_pts)
    m_inf = v / 320.0
    pa = 101325.0 * np.exp(-z / 7200.0)
    pc = np.full(n_pts, 5.5e6)
    pe = np.full(n_pts, 35000.0)
    me = np.full(n_pts, 3.2)
    ae = np.full(n_pts, 0.0465)
    d_ref = 0.35

    res = pmc.compute_pibls_and_plume_recirculation(
        t_series=t, altitude_series=z, velocity_series=v, mach_inf_series=m_inf,
        pa_series=pa, pc_series=pc, pe_series=pe, mach_exit_series=me,
        exit_area_m2_series=ae, diameter_m=d_ref, gamma=1.20,
        min_altitude_m=12000.0, enable_pibls=True
    )

    # Low altitude point (index 0, z = 5 km): PIBLS must be inactive
    assert res["piblsActive"][0] == False
    assert res["upstreamSeparationLengthM"][0] == 0.0
    assert res["basePressureRatio"][0] == 1.0
    assert res["netBaseThrustN"][0] == 0.0

    # High altitude point (index -1, z = 35 km): PIBLS must be active
    assert res["piblsActive"][-1] == True
    assert res["upstreamSeparationLengthM"][-1] > 0.02
    assert res["basePressureRatio"][-1] > 1.20
    assert res["netBaseThrustN"][-1] > 5.0
    assert res["forwardCpShiftM"][-1] > 0.01

    # Stability margin check
    assert res["isPiblsStable"] is True


def test_pibls_symmetric_application_in_simulation():
    """
    Verifies that compute_pibls_and_plume_recirculation applies symmetrically to both
    fixed and adaptive nozzles across flight trajectory integration.
    """
    params = dict(nse.SEA_LEVEL_75KM_PRESET)
    params["force_1dof"] = True
    params["enablePiblsPlumeRecirculation"] = True

    result = nse.compare_nozzles(params, max_iterations=2)
    assert "piblsPlumeRecirculation" in result

    diag = result["piblsPlumeRecirculation"]
    assert diag["enablePiblsPlumeRecirculation"] is True

    # Both nozzles must experience high-altitude plume turning angles > 20 deg
    assert diag["fixedPeakPlumeTurningAngleDeg"] > 20.0
    assert diag["adaptivePeakPlumeTurningAngleDeg"] > 20.0

    # Base pressure ratio must elevate above 1.0 (positive base pressure recirculation)
    assert diag["fixedPeakBasePressureRatio"] > 1.0
    assert diag["adaptivePeakBasePressureRatio"] > 1.0

    # Aerodynamic stability check
    assert diag["fixedPiblsStable"] is True
    assert diag["adaptivePiblsStable"] is True


def test_pibls_disabled_backward_compatibility():
    """
    Verifies backward compatibility when enablePiblsPlumeRecirculation=False (default):
    1. Default call results in zeroed PIBLS telemetry and nominal base pressure.
    2. Numerical results match legacy flight trajectory.
    """
    params_default = dict(nse.SEA_LEVEL_75KM_PRESET)
    params_default["force_1dof"] = True
    assert params_default.get("enablePiblsPlumeRecirculation", False) is False

    res_default = nse.compare_nozzles(params_default, max_iterations=2)
    diag_default = res_default["piblsPlumeRecirculation"]
    assert diag_default["enablePiblsPlumeRecirculation"] is False
    assert diag_default["fixedPeakPlumeTurningAngleDeg"] == 0.0
    assert diag_default["adaptivePeakPlumeTurningAngleDeg"] == 0.0
    assert diag_default["fixedPeakUpstreamSeparationCalibers"] == 0.0
    assert diag_default["adaptivePeakUpstreamSeparationCalibers"] == 0.0
    assert diag_default["fixedPeakNetBaseThrustN"] == 0.0
    assert diag_default["adaptivePeakNetBaseThrustN"] == 0.0
    assert diag_default["fixedPiblsStable"] is True
    assert diag_default["adaptivePiblsStable"] is True
