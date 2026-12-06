"""
test_boundary_layer_relaminarization_parity.py - Comprehensive V&V Parity Suite for Item 15

Governing Aerospace Literature:
1. NASA SP-8120: "Liquid Rocket Engine Nozzles", NASA Space Vehicle Design Criteria, 1976.
2. Green, J. E., "Prediction of Boundary Layer Relaminarization Under Strong Favorable Pressure Gradients",
   Aeronautical Research Council R&M No. 3705, 1973.
3. Bradshaw, P., "Compressible Turbulent Shear Layers", Annual Review of Fluid Mechanics, Vol. 9, 1977.
4. Schmucker, R. H., "Flow Separation in Overexpanded Rocket Nozzles", NASA TM X-64790, 1973.
5. Summerfield, M., Foster, C. R., and Swan, W. C., "Flow Separation in Overexpanded Supersonic Exhaust Nozzles",
   Jet Propulsion, Vol. 24, No. 5, 1954, pp. 319–321.
6. Kays, W. M., and Crawford, M. E., "Convective Heat and Mass Transfer", McGraw-Hill, 1993.
"""

import math
import numpy as np
import pytest

import primary_mission_config as pmc
import nozzle_sim_21_v4_evidence as nse


def test_acceleration_parameter_and_relaminarization_physics():
    """
    Validates boundary layer acceleration parameter K and relaminarization fraction:
    1. At nominal chamber pressure (5.5 MPa), K << 2.0e-6 -> chi_relam = 0.0 (fully turbulent).
    2. At low chamber pressure tail-off (0.2 MPa), density drops -> K > 3.0e-6 -> chi_relam = 1.0 (fully relaminarized).
    3. K scales inversely with chamber pressure and directly with dynamic viscosity.
    """
    tc = 2600.0
    rg = 300.0
    gamma = 1.20
    mach_e = 3.5
    ve = 2300.0
    l_nozzle = 0.40
    mu = 5.0e-5

    # Nominal chamber pressure (full burn)
    k_nominal = pmc.compute_boundary_layer_acceleration_parameter(
        pc_pa=5.5e6, tc_k=tc, mach_exit=mach_e, ve_m_s=ve,
        l_nozzle_m=l_nozzle, gas_constant_r=rg, gamma=gamma, mu_pa_s=mu
    )
    assert k_nominal < 1.0e-6
    chi_nominal = pmc.compute_relaminarization_fraction(k_nominal)
    assert chi_nominal == 0.0

    # Tail-off low chamber pressure
    k_tailoff = pmc.compute_boundary_layer_acceleration_parameter(
        pc_pa=0.2e6, tc_k=tc, mach_exit=mach_e, ve_m_s=ve,
        l_nozzle_m=l_nozzle, gas_constant_r=rg, gamma=gamma, mu_pa_s=mu
    )
    assert k_tailoff > 3.0e-6
    chi_tailoff = pmc.compute_relaminarization_fraction(k_tailoff)
    assert chi_tailoff == 1.0

    # Intermediate K test (onset zone: 2.0e-6 < K < 4.0e-6)
    k_mid = 3.0e-6
    chi_mid = pmc.compute_relaminarization_fraction(k_mid)
    assert pytest.approx(chi_mid, rel=1e-5) == 0.50

    # Viscosity scaling check
    k_double_mu = pmc.compute_boundary_layer_acceleration_parameter(
        pc_pa=5.5e6, tc_k=tc, mach_exit=mach_e, ve_m_s=ve,
        l_nozzle_m=l_nozzle, gas_constant_r=rg, gamma=gamma, mu_pa_s=2.0 * mu
    )
    assert pytest.approx(k_double_mu, rel=1e-5) == 2.0 * k_nominal


def test_relaminarization_separation_pressure_boost_and_side_force():
    """
    Validates the separation pressure ratio boost and asymmetric wall side loads:
    1. Under turbulent boundary layer (chi=0), effective ratio equals standard Schmucker ratio.
    2. Under relaminarized boundary layer (chi=1), effective ratio increases by boost_factor (+35%).
    3. Asymmetric side force F_side = chi_relam * eta_asym * |Pa - Pe| * Ae matches closed-form.
    """
    mach_e = 3.0
    boost_factor = 0.35
    schmucker_base = (1.88 * mach_e - 1.0) ** (-0.64)

    ratio_turb = pmc.compute_effective_separation_pressure_ratio(
        mach_exit=mach_e, chi_relam=0.0, boost_factor=boost_factor
    )
    assert pytest.approx(ratio_turb, rel=1e-5) == schmucker_base

    ratio_relam = pmc.compute_effective_separation_pressure_ratio(
        mach_exit=mach_e, chi_relam=1.0, boost_factor=boost_factor
    )
    assert pytest.approx(ratio_relam, rel=1e-5) == schmucker_base * 1.35

    # Side force calculation check
    n_pts = 10
    t = np.linspace(0.0, 5.0, n_pts)
    pc = np.full(n_pts, 0.1e6)  # Relaminarized state (Pc = 0.1 MPa -> K ~ 6.5e-6 > 4e-6 -> chi_relam = 1.0)
    pa = np.full(n_pts, 101325.0)  # Sea level ambient
    pe = np.full(n_pts, 30000.0)   # Overexpanded exit pressure
    ve = np.full(n_pts, 2000.0)
    me = np.full(n_pts, 3.0)
    ae = np.full(n_pts, 0.07)      # Exit area 0.07 m^2
    eta_asym = 0.06

    res = pmc.compute_boundary_layer_relaminarization_and_separation(
        t_series=t, pc_series=pc, pa_series=pa, pe_series=pe,
        ve_series=ve, mach_exit_series=me, exit_area_m2_series=ae,
        asymmetry_factor=eta_asym, boost_factor=boost_factor,
        side_force_cap_n=5000.0, enable_relam=True
    )

    # For chi_relam = 1.0: F_side = 1.0 * 0.06 * (101325 - 30000) * 0.07
    expected_f_side = 1.0 * eta_asym * (101325.0 - 30000.0) * 0.07
    assert pytest.approx(res["peakAsymmetricRelamSideForceN"], rel=1e-4) == expected_f_side
    assert res["isRelamSafe"] is True
    assert res["relamSideLoadMarginOfSafety"] > 5.0


def test_relaminarization_symmetric_application_in_simulation():
    """
    Verifies that compute_boundary_layer_relaminarization_and_separation applies symmetrically
    to both fixed and adaptive nozzles across flight trajectory integration.
    """
    params = dict(nse.SEA_LEVEL_75KM_PRESET)
    params["force_1dof"] = True
    params["enableBoundaryLayerRelaminarization"] = True

    result = nse.compare_nozzles(params, max_iterations=2)
    assert "boundaryLayerRelaminarization" in result

    diag = result["boundaryLayerRelaminarization"]
    assert diag["enableBoundaryLayerRelaminarization"] is True

    # Both nozzles must evaluate acceleration parameter K
    assert diag["fixedPeakAccelerationParameterK"] > 0.0
    assert diag["adaptivePeakAccelerationParameterK"] > 0.0

    # Effective separation ratio must be within physical supersonic bounds [0.20, 0.45]
    assert 0.20 <= diag["fixedPeakEffectiveSeparationRatio"] <= 0.45
    assert 0.20 <= diag["adaptivePeakEffectiveSeparationRatio"] <= 0.45

    # Structural safety verification under nominal side load capacity
    assert diag["fixedRelamSafe"] is True
    assert diag["adaptiveRelamSafe"] is True
    assert diag["fixedRelamSideLoadMarginOfSafety"] >= 0.50
    assert diag["adaptiveRelamSideLoadMarginOfSafety"] >= 0.50


def test_relaminarization_disabled_backward_compatibility_and_violation():
    """
    Verifies backward compatibility when disabled and proper violation triggering under extreme loads:
    1. Default enableBoundaryLayerRelaminarization=False produces zeroed outputs and safe margin.
    2. Undersized side-load holding capacity (1.0 N) triggers structural safety violation.
    """
    # 1. Backward compatibility check
    params_default = dict(nse.SEA_LEVEL_75KM_PRESET)
    params_default["force_1dof"] = True
    assert params_default.get("enableBoundaryLayerRelaminarization", False) is False

    res_default = nse.compare_nozzles(params_default, max_iterations=2)
    diag_default = res_default["boundaryLayerRelaminarization"]
    assert diag_default["enableBoundaryLayerRelaminarization"] is False
    assert diag_default["fixedPeakAccelerationParameterK"] == 0.0
    assert diag_default["adaptivePeakAccelerationParameterK"] == 0.0
    assert diag_default["fixedPeakRelaminarizationFraction"] == 0.0
    assert diag_default["adaptivePeakRelaminarizationFraction"] == 0.0
    assert diag_default["fixedPeakAsymmetricRelamSideForceN"] == 0.0
    assert diag_default["adaptivePeakAsymmetricRelamSideForceN"] == 0.0
    assert diag_default["fixedRelamSafe"] is True
    assert diag_default["adaptiveRelamSafe"] is True

    # 2. Structural violation check under weak side load capacity
    n_pts = 10
    t = np.linspace(0.0, 5.0, n_pts)
    pc = np.full(n_pts, 0.2e6)
    pa = np.full(n_pts, 101325.0)
    pe = np.full(n_pts, 30000.0)
    ve = np.full(n_pts, 2000.0)
    me = np.full(n_pts, 3.0)
    ae = np.full(n_pts, 0.07)

    res_violation = pmc.compute_boundary_layer_relaminarization_and_separation(
        t_series=t, pc_series=pc, pa_series=pa, pe_series=pe,
        ve_series=ve, mach_exit_series=me, exit_area_m2_series=ae,
        side_force_cap_n=1.0,  # Weak 1 N latch
        enable_relam=True
    )
    assert res_violation["isRelamSafe"] is False
    assert res_violation["relamSideLoadMarginOfSafety"] < 0.0
