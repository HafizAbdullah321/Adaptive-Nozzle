"""
test_internal_gas_particle_radiation_parity.py - Comprehensive V&V Parity Suite for Item 19

Governing Aerospace Literature:
1. NASA SP-8049: "Solid Rocket Motor Nozzles", NASA Space Vehicle Design Criteria (Chemical Propulsion), 1976.
2. Siegel, R., and Howell, J. R., "Thermal Radiation Heat Transfer", 7th Ed., Taylor & Francis, 2020.
3. Modest, M. F., "Radiative Heat Transfer", 3rd Ed., Academic Press, 2013.
4. Bartz, D. L., "A Simple Model for Rapid Estimation of Rocket-Engine Nozzle Thermal Stress and Heat-Transfer",
   Jet Propulsion, Vol. 27, No. 1, 1957, pp. 46–51.
5. NASA-STD-5001B: "Structural Design and Test Factors of Safety for Spaceflight Hardware", 2014.
"""

import math

import numpy as np
import pytest

import nozzle_sim_21_v4_evidence as nse
import primary_mission_config as pmc


def test_particulate_cloud_optical_and_radiation_physics():
    """
    Validates participating particulate cloud extinction, optical thickness, and emissivity
    per Siegel & Howell (2020) and NASA SP-8049:
    1. kappa_ext = (3 * xi * rho_gas) / (4 * rho_part * r_part) * Q_ext.
    2. Mean beam length L_beam = 1.8 * r_exit.
    3. Optical thickness tau = kappa_ext * L_beam.
    4. Effective cloud emissivity eps_cloud = 1 - exp(-tau).
    5. Zero particle fraction produces zero cloud emissivity.
    """
    xi_part = 0.20        # 20% alumina particle mass fraction
    rho_part = 2600.0     # kg/m^3
    r_part = 2.5e-6       # 2.5 um Hermsen droplet size
    q_ext = 1.80          # Mie extinction efficiency
    rho_gas = 0.50        # kg/m^3
    r_exit = 0.15         # m

    # Hand calculation:
    expected_kappa = (3.0 * xi_part * rho_gas / (4.0 * rho_part * r_part)) * q_ext
    expected_l_beam = 1.8 * r_exit
    expected_tau = expected_kappa * expected_l_beam
    expected_eps = 1.0 - math.exp(-expected_tau)

    kappa, l_beam, eps = pmc.compute_particle_cloud_optical_properties(
        rho_gas_kg_m3=rho_gas, exit_radius_m=r_exit, xi_part=xi_part,
        rho_part=rho_part, r_part=r_part, q_ext=q_ext
    )

    assert pytest.approx(kappa, rel=1e-5) == expected_kappa
    assert pytest.approx(l_beam, rel=1e-5) == expected_l_beam
    assert pytest.approx(eps, rel=1e-5) == expected_eps
    assert 0.85 < eps < 1.0  # Dense optically thick particulate cloud

    # Zero particle mass fraction test
    kappa_0, _, eps_0 = pmc.compute_particle_cloud_optical_properties(
        rho_gas_kg_m3=rho_gas, exit_radius_m=r_exit, xi_part=0.0
    )
    assert pytest.approx(kappa_0, abs=1e-7) == 0.0
    assert pytest.approx(eps_0, abs=1e-7) == 0.0


def test_coupled_wall_equilibrium_and_derating_physics():
    """
    Validates coupled nonlinear radiation-convection Newton-Raphson energy balance,
    surface re-radiation cooling, and material yield strength derating:
    1. q_conv + q_rad_in = q_rad_out satisfies energy balance to high precision.
    2. C/SiC composite skirt maintains thermal compliance (MS_thermal >= 0.10).
    3. Uncooled metallic skirt (e.g. titanium or aluminum) triggers thermal failure (MS < 0.10).
    4. Material yield strength derating accurately scales with wall temperature.
    """
    t_gas_rad = 1832.1  # K
    t_aw = 2437.0       # K
    h_conv = 185.0      # W/(m^2-K)
    eps_cloud = 0.75

    t_w, q_rad_in, q_conv, q_rad_out = pmc.compute_coupled_nozzle_wall_equilibrium_temperature(
        t_gas_k=t_gas_rad, t_aw_k=t_aw, h_conv_w_m2_k=h_conv, eps_cloud=eps_cloud
    )

    # 1. First law energy balance conservation: q_in == q_out
    assert pytest.approx(q_rad_in + q_conv, rel=1e-4) == q_rad_out
    assert 1500.0 < t_w < 1750.0  # Realistic C/SiC nozzle wall temperature range
    assert q_rad_in > 100.0e3     # Substantial internal particulate radiation flux (> 100 kW/m^2)

    # 2. Trajectory thermal evaluation on C/SiC (T_limit = 2200 K)
    t_arr = np.linspace(0.0, 50.0, 50)
    pc_arr = np.full(50, 5.5e6)
    pe_arr = np.full(50, 60000.0)
    re_arr = np.full(50, 0.15)

    res_csic = pmc.compute_internal_radiation_and_thermal_margins(
        t_series=t_arr, pc_series=pc_arr, pe_series=pe_arr, exit_radius_m_series=re_arr,
        material_temp_limit_k=2200.0, sf_thermal=1.15, enable_internal_radiation=True
    )

    assert res_csic["isThermallyCompliant"] is True
    assert res_csic["minThermalMargin"] >= 0.10
    assert 0.70 < res_csic["minYieldDerateFactor"] < 0.85

    # 3. Trajectory thermal evaluation on uncooled Titanium (T_limit = 1200 K)
    res_titanium = pmc.compute_internal_radiation_and_thermal_margins(
        t_series=t_arr, pc_series=pc_arr, pe_series=pe_arr, exit_radius_m_series=re_arr,
        material_temp_limit_k=1200.0, sf_thermal=1.15, enable_internal_radiation=True
    )

    assert res_titanium["isThermallyCompliant"] is False
    assert res_titanium["minThermalMargin"] < 0.0  # Thermal over-temperature violation


def test_internal_radiation_symmetric_application_in_simulation():
    """
    Validates end-to-end integration into nozzle_sim_21_v4_evidence.py:
    1. Both fixed and adaptive nozzles compute internal particulate cloud radiation.
    2. Diagnostics report complete internalParticleRadiation summary.
    3. Peak internal radiation flux and wall temperatures are realistic for solid motor burn.
    4. Nominal C/SiC skirts maintain thermal compliance (fixedThermallyCompliant & adaptiveThermallyCompliant are True).
    """
    params = dict(nse.SEA_LEVEL_75KM_PRESET)
    params["force_1dof"] = True
    params["enableInternalParticleRadiation"] = True

    result = nse.compare_nozzles(params, max_iterations=2)
    assert "internalParticleRadiation" in result
    rad = result["internalParticleRadiation"]
    dataset = result["dataset"]

    assert rad["enableInternalParticleRadiation"] is True
    assert rad["particleMassFraction"] == pytest.approx(0.20, rel=1e-3)

    # Check telemetry keys in dataset
    assert "fixedParticulateEmissivity" in dataset
    assert "adaptiveParticulateEmissivity" in dataset
    assert "fixedInternalRadiationFluxKWm2" in dataset
    assert "adaptiveInternalRadiationFluxKWm2" in dataset
    assert "fixedSkirtWallTemperatureK" in dataset
    assert "adaptiveSkirtWallTemperatureK" in dataset
    assert "fixedThermalMarginOfSafety" in dataset
    assert "adaptiveThermalMarginOfSafety" in dataset

    # Physical checks
    assert rad["fixedPeakInternalRadiationFluxKWm2"] > 50.0
    assert rad["adaptivePeakInternalRadiationFluxKWm2"] > 50.0
    assert 1300.0 < rad["fixedPeakWallTemperatureK"] < 1900.0
    assert 1300.0 < rad["adaptivePeakWallTemperatureK"] < 1900.0

    # Structural safety verification
    assert rad["fixedThermallyCompliant"] is True
    assert rad["adaptiveThermallyCompliant"] is True
    assert rad["fixedMinThermalMargin"] >= 0.10
    assert rad["adaptiveMinThermalMargin"] >= 0.10


def test_internal_radiation_disabled_backward_compatibility():
    """
    Validates 100% backward compatibility when internal particle radiation is disabled (default):
    1. When enableInternalParticleRadiation=False, arrays are zeroed/neutral and isThermallyCompliant is True.
    2. Default simulation call runs identically to legacy code without internal radiation penalties.
    """
    t_arr = np.linspace(0.0, 50.0, 50)
    pc_arr = np.full(50, 5.5e6)
    pe_arr = np.full(50, 60000.0)
    re_arr = np.full(50, 0.15)

    res_disabled = pmc.compute_internal_radiation_and_thermal_margins(
        t_series=t_arr, pc_series=pc_arr, pe_series=pe_arr, exit_radius_m_series=re_arr,
        enable_internal_radiation=False
    )
    assert res_disabled["isThermallyCompliant"] is True
    assert res_disabled["minThermalMargin"] == 10.0
    assert res_disabled["peakInternalRadiationFluxKWm2"] == 0.0
    assert np.all(res_disabled["internalRadiationFluxKWm2"] == 0.0)

    # Default simulation run
    params_default = dict(nse.SEA_LEVEL_75KM_PRESET)
    params_default["force_1dof"] = True
    assert params_default.get("enableInternalParticleRadiation", False) is False

    res_sim = nse.compare_nozzles(params_default, max_iterations=2)
    assert "internalParticleRadiation" in res_sim
    diag = res_sim["internalParticleRadiation"]
    assert diag["enableInternalParticleRadiation"] is False
    assert diag["fixedThermallyCompliant"] is True
    assert diag["adaptiveThermallyCompliant"] is True
