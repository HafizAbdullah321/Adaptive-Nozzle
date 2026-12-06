"""
Automated Verification Suite: Aft Plume Radiative Heat Transfer & External Skirt Thermal Radiation Cooling (Item 12)
=======================================================================================================================
Grounded in:
  - NASA SP-8049: "Solid Rocket Motor Base-Heating", NASA Space Vehicle Design Criteria (Chemical Propulsion), 1971
  - Hottel, H. C., & Sarofim, A. F., "Radiative Transfer", McGraw-Hill, New York, 1967
  - Siegel, R., & Howell, J. R., "Thermal Radiation Heat Transfer", 7th ed., CRC Press, 2020
  - Edwards, D. K., & Babikian, D. S., "Radiation from a Solid Rocket Plume with Alumina Particles", 1990

Verifies:
  1. Section 35 physical constants, Stefan-Boltzmann T^4 radiative scaling, view factors, and equilibrium temperature.
  2. Exact bitwise backward compatibility when enablePlumeRadiation is False or omitted.
  3. Symmetric, zero-favoritism evaluation across both fixed and adaptive nozzles.
  4. Thermal safety margins under nominal plume heating vs. violation under extreme uncooled plume (T_plume = 3200 K).
"""

import math
import numpy as np
import pytest

import primary_mission_config as pmc
import nozzle_sim_21_v4_evidence as sim
from test_phase1_remediation import get_base_params


def test_plume_radiation_physics_constants_and_scaling():
    """Verify Section 35 physical constants, Stefan-Boltzmann T^4 scaling, and radiative equilibrium."""
    assert hasattr(pmc, "DEFAULT_ENABLE_PLUME_RADIATION")
    assert pmc.DEFAULT_ENABLE_PLUME_RADIATION is False
    assert pmc.STEFAN_BOLTZMANN_CONSTANT == pytest.approx(5.670374419e-8, rel=1e-6)
    assert pmc.DEFAULT_PLUME_CORE_TEMPERATURE_K == pytest.approx(2450.0, abs=1.0)
    assert pmc.DEFAULT_PLUME_EMISSIVITY == pytest.approx(0.82, abs=1e-3)
    assert pmc.DEFAULT_SKIRT_EXTERNAL_EMISSIVITY == pytest.approx(0.85, abs=1e-3)
    assert pmc.DEFAULT_PLUME_TO_SKIRT_VIEW_FACTOR == pytest.approx(0.20, abs=1e-3)
    assert pmc.DEFAULT_SKIRT_MAX_ALLOWABLE_TEMP_K == pytest.approx(1923.15, abs=1e-2)

    # 1. Stefan-Boltzmann T^4 scaling: q_rad_in = F * sigma * eps * T^4
    q_in_nom = pmc.compute_plume_incident_radiation(2450.0, 0.20, 0.82)
    expected_q_in = 0.20 * 5.670374419e-8 * 0.82 * (2450.0 ** 4)
    assert q_in_nom == pytest.approx(expected_q_in, rel=1e-6)
    assert 300_000.0 < q_in_nom < 360_000.0  # ~335.0 kW/m^2 (matches NASA SP-8049 Table 1)

    # Exact T^4 scaling: doubling plume temperature increases radiant heat flux by 16x
    q_in_double = pmc.compute_plume_incident_radiation(4900.0, 0.20, 0.82)
    assert q_in_double / q_in_nom == pytest.approx(16.0, rel=1e-5)

    # 2. Skirt external reradiation into space (q_rad_out = eps * sigma * (T_s^4 - T_space^4))
    q_out_1500 = pmc.compute_skirt_reradiation(1500.0, ambient_temperature_k=2.7, skirt_emissivity=0.85)
    expected_q_out = 0.85 * 5.670374419e-8 * (1500.0 ** 4 - 2.7 ** 4)
    assert q_out_1500 == pytest.approx(expected_q_out, rel=1e-6)
    assert 200_000.0 < q_out_1500 < 300_000.0  # ~244.0 kW/m^2

    # 3. Radiative equilibrium temperature
    res_eq = pmc.compute_skirt_thermal_equilibrium(
        plume_temperature_k=2450.0,
        internal_core_heat_flux_w_m2=200_000.0,
        view_factor=0.20,
        plume_emissivity=0.82,
        skirt_emissivity=0.85,
    )
    t_eq = res_eq["skirtEquilibriumTempK"]
    assert 1800.0 < t_eq < 1850.0  # ~1825 K
    assert res_eq["isThermallySafe"] is True
    assert res_eq["thermalMarginK"] > 0.0

    # Low emissivity (0.20) impairs radiative cooling, drastically elevating temperature
    res_low_eps = pmc.compute_skirt_thermal_equilibrium(
        plume_temperature_k=2450.0,
        internal_core_heat_flux_w_m2=200_000.0,
        view_factor=0.20,
        skirt_emissivity=0.20,
    )
    assert res_low_eps["skirtEquilibriumTempK"] > res_eq["skirtEquilibriumTempK"] + 600.0
    assert res_low_eps["isThermallySafe"] is False


def test_plume_radiation_backward_compatibility():
    """Verify exact bitwise backward compatibility when enablePlumeRadiation is False or omitted."""
    params_default = get_base_params()
    params_explicit_false = get_base_params()
    params_explicit_false["enablePlumeRadiation"] = False

    res_default = sim.compare_nozzles(params_default, force_1dof=True)
    res_false = sim.compare_nozzles(params_explicit_false, force_1dof=True)

    # Exact trajectory kinematics identity
    assert res_default["fixed"]["flight"]["apogee"] == pytest.approx(res_false["fixed"]["flight"]["apogee"], rel=1e-12)
    assert res_default["adaptive"]["flight"]["apogee"] == pytest.approx(res_false["adaptive"]["flight"]["apogee"], rel=1e-12)
    assert res_default["fixed"]["flight"]["burnoutVelocity"] == pytest.approx(res_false["fixed"]["flight"]["burnoutVelocity"], rel=1e-12)
    assert res_default["adaptive"]["flight"]["burnoutVelocity"] == pytest.approx(res_false["adaptive"]["flight"]["burnoutVelocity"], rel=1e-12)

    # Diagnostics state
    diag = res_default["plumeRadiation"]
    assert diag["enablePlumeRadiation"] is False
    assert diag["fixedThermallySafe"] is True
    assert diag["adaptiveThermallySafe"] is True


def test_plume_radiation_symmetric_application():
    """Verify symmetric zero-bias evaluation across both fixed and adaptive nozzles."""
    params = get_base_params()
    params = pmc.compute_plume_radiation_params(enable_plume_radiation=True, base_params=params)

    res = sim.compare_nozzles(params, force_1dof=True)
    diag = res["plumeRadiation"]

    assert diag["enablePlumeRadiation"] is True
    assert diag["plumeTemperatureK"] == pytest.approx(2450.0, abs=1.0)
    assert diag["skirtEmissivity"] == pytest.approx(0.85, abs=1e-3)

    # Both fixed and adaptive nozzles must report complete continuous dataset arrays
    ds = res["dataset"]
    assert "plumeIncidentFluxKWm2" in ds
    assert len(ds["plumeIncidentFluxKWm2"]) == len(ds["fixedDynamicPressure"])
    assert np.all(ds["plumeIncidentFluxKWm2"] > 300.0)

    # Both nozzles must be confirmed thermally safe under nominal C/SiC design
    assert diag["fixedThermallySafe"] is True
    assert diag["adaptiveThermallySafe"] is True
    assert 1800.0 < diag["fixedSkirtEquilibriumTempK"] < 1850.0
    assert 1650.0 < diag["adaptiveSkirtEquilibriumTempK"] < 1720.0
    assert diag["fixedThermalMarginOfSafety"] > 0.0
    assert diag["adaptiveThermalMarginOfSafety"] > 0.0


def test_plume_radiation_thermal_limits_and_violation():
    """Verify thermal safety boundaries and sensitivity to extreme uncooled plume temperatures."""
    params_nominal = get_base_params()
    params_nominal["enablePlumeRadiation"] = True
    params_nominal["plumeTemperatureK"] = 2450.0  # Nominal aluminized solid plume

    # Extreme uncooled plume: 3200 K (flux > 1000 kW/m^2!)
    params_hot = get_base_params()
    params_hot["enablePlumeRadiation"] = True
    params_hot["plumeTemperatureK"] = 3200.0  # Overheated plume

    res_nom = sim.compare_nozzles(params_nominal, force_1dof=True)
    res_hot = sim.compare_nozzles(params_hot, force_1dof=True)

    diag_nom = res_nom["plumeRadiation"]
    diag_hot = res_hot["plumeRadiation"]

    # Nominal plume operates safely below C/SiC allowable limit (1923.15 K)
    assert diag_nom["fixedThermallySafe"] is True
    assert diag_nom["adaptiveThermallySafe"] is True
    assert diag_nom["fixedSkirtEquilibriumTempK"] < 1923.15

    # Overheated plume exceeds material allowable limits, accurately triggering thermal violation
    assert diag_hot["fixedSkirtEquilibriumTempK"] > 2200.0
    assert diag_hot["adaptiveSkirtEquilibriumTempK"] > 2140.0
    assert diag_hot["fixedThermallySafe"] is False
    assert diag_hot["adaptiveThermallySafe"] is False
    assert diag_hot["fixedThermalMarginOfSafety"] < 0.0
    assert diag_hot["adaptiveThermalMarginOfSafety"] < 0.0
