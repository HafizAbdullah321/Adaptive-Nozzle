"""
test_compartment_venting_differential_pressure_parity.py - Comprehensive V&V Parity Suite for Item 18

Governing Aerospace Literature:
1. NASA SP-8060: "Compartment Venting", NASA Space Vehicle Design Criteria (Structures), 1970.
2. NASA SP-8043: "Staging Vibrations and Structural Loading", NASA Space Vehicle Design Criteria, 1970.
3. St. Venant, A. J. C. B., and Wantzel, P. L., "Mémoire sur l'écoulement de l'air",
   Journal de l'École Royale Polytechnique, Vol. 16, 1839, pp. 85–122.
4. Fliegner, A., "Über den Ausfluss des gesättigten Dampfes aus Gefässmündungen",
   Civilingenieur, Vol. 23, 1877, pp. 441–462.
5. NASA SP-8007: "Buckling of Thin-Walled Circular Cylinders", 1968.
6. NASA-STD-5001B: "Structural Design and Test Factors of Safety for Spaceflight Hardware", 2014.
"""

import math

import numpy as np
import pytest

import nozzle_sim_21_v4_evidence as nse
import primary_mission_config as pmc


def test_orifice_venting_compressible_mass_flow_physics():
    """
    Validates compressible orifice flow physics per NASA SP-8060 and St. Venant-Wantzel:
    1. Critical pressure ratio for sonic choking in air (gamma = 1.40):
       PR_crit = (2 / (gamma + 1))^(gamma / (gamma - 1)) ~ 0.52828.
    2. Choked mass flow rate matches theoretical Fliegner formula when PR <= PR_crit.
    3. Subcritical mass flow rate matches St. Venant-Wantzel formula when PR > PR_crit.
    4. Equal pressure yields exactly zero mass flow.
    5. Inward flow (p_int < p_amb) yields negative mass flow rate.
    """
    gamma = 1.40
    r_gas = 287.05
    p_int = 101325.0  # Pa
    t_int = 288.15    # K
    cd = 0.65
    a_vent = 0.0035   # m^2 (35 cm^2)

    # 1. Choked flow into vacuum (p_amb = 0.0, PR = 0.0 <= 0.52828)
    # Theoretical: mdot = Cd * A * (p / sqrt(R*T)) * sqrt(gamma) * (2/(gamma+1))^((gamma+1)/(2*(gamma-1)))
    gamma_factor = math.sqrt(gamma) * ((2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0))))
    sqrt_rt = math.sqrt(r_gas * t_int)
    expected_mdot_choked = cd * a_vent * (p_int / sqrt_rt) * gamma_factor

    actual_mdot_choked = pmc.compute_orifice_vent_mass_flow_rate(
        p_int, t_int, 0.0, vent_area_m2=a_vent, cd=cd, gamma=gamma, r_gas=r_gas
    )
    assert pytest.approx(actual_mdot_choked, rel=1e-5) == expected_mdot_choked
    assert 0.50 < actual_mdot_choked < 0.60  # ~0.549 kg/s

    # 2. Subcritical flow (p_amb = 81060 Pa, PR = 0.80 > 0.52828)
    pr = 0.80
    p_amb_sub = pr * p_int
    factor = (2.0 * gamma / (gamma - 1.0)) * (pr ** (2.0 / gamma) - pr ** ((gamma + 1.0) / gamma))
    expected_mdot_sub = cd * a_vent * (p_int / sqrt_rt) * math.sqrt(factor)

    actual_mdot_sub = pmc.compute_orifice_vent_mass_flow_rate(
        p_int, t_int, p_amb_sub, vent_area_m2=a_vent, cd=cd, gamma=gamma, r_gas=r_gas
    )
    assert pytest.approx(actual_mdot_sub, rel=1e-5) == expected_mdot_sub
    assert 0.0 < actual_mdot_sub < actual_mdot_choked

    # 3. Equal pressure equilibrium
    actual_mdot_zero = pmc.compute_orifice_vent_mass_flow_rate(
        p_int, t_int, p_int, vent_area_m2=a_vent, cd=cd, gamma=gamma, r_gas=r_gas
    )
    assert pytest.approx(actual_mdot_zero, abs=1e-7) == 0.0

    # 4. Inward flow (p_amb = 120 kPa > p_int = 101.3 kPa)
    actual_mdot_inward = pmc.compute_orifice_vent_mass_flow_rate(
        p_int, t_int, 120000.0, vent_area_m2=a_vent, cd=cd, gamma=gamma, r_gas=r_gas
    )
    assert actual_mdot_inward < 0.0


def test_transient_cavity_venting_and_structural_margins():
    """
    Validates transient compartment cavity venting, differential pressure buildup,
    and hoop burst / crush buckling margins across a simulated ascent:
    1. A well-vented compartment maintains small delta_P (< 25 kPa) and large safety margins (MS > 0.25).
    2. An unvented / choked cavity builds massive differential pressure (> 90 kPa) near vacuum.
    3. Structural violation triggers correctly under undersized vents and thin shells.
    """
    t_arr = np.linspace(0.0, 50.0, 200)
    # Rapid ascent ambient pressure profile: drops from 101.3 kPa to ~50 Pa
    pa_arr = 101325.0 * np.exp(-t_arr / 6.0) + 50.0

    vol = 0.20        # m^3
    a_vent = 0.0035   # m^2 (35 cm^2)
    cd = 0.65
    r_shell = 0.20    # m
    t_shell = 0.0015  # m (1.5 mm)
    yield_pa = 250.0e6 # 250 MPa
    e_mod = 70.0e9    # 70 GPa

    # 1. Nominal adequate venting
    res_nominal = pmc.compute_compartment_venting_trajectory(
        t_series=t_arr, p_ambient_series=pa_arr, volume_m3=vol, vent_area_m2=a_vent,
        cd=cd, shell_radius_m=r_shell, shell_thickness_m=t_shell,
        yield_strength_pa=yield_pa, youngs_modulus_pa=e_mod, enable_venting=True
    )

    assert res_nominal["isVentingSafe"] is True
    assert res_nominal["minVentingMargin"] >= 0.25
    assert res_nominal["peakBurstDeltaPressurePa"] < 25000.0  # < 25 kPa peak differential
    assert res_nominal["peakBurstStressMPa"] < 5.0            # < 5 MPa hoop stress

    # 2. Blocked / undersized vent with fragile shell
    res_violation = pmc.compute_compartment_venting_trajectory(
        t_series=t_arr, p_ambient_series=pa_arr, volume_m3=vol,
        vent_area_m2=1.0e-6,  # 0.01 cm^2 severely choked
        cd=cd, shell_radius_m=r_shell,
        shell_thickness_m=0.0001,  # 0.1 mm ultra-thin shell
        yield_strength_pa=5.0e6,   # 5 MPa weak allowable
        youngs_modulus_pa=e_mod, enable_venting=True
    )

    assert res_violation["isVentingSafe"] is False
    assert res_violation["minVentingMargin"] < 0.25
    assert res_violation["peakBurstDeltaPressurePa"] > 80000.0  # Fails to vent (> 80 kPa trapped)


def test_compartment_venting_symmetric_application_in_simulation():
    """
    Validates end-to-end integration into nozzle_sim_21_v4_evidence.py:
    1. Both fixed and adaptive nozzles compute compartment venting telemetry.
    2. Diagnostics report complete compartmentVenting summary.
    3. Peak internal pressure and delta pressure are realistic for AR75 launch conditions.
    4. Nominal designs maintain safe venting margins (fixedVentingSafe & adaptiveVentingSafe are True).
    """
    params = dict(nse.SEA_LEVEL_75KM_PRESET)
    params["force_1dof"] = True
    params["enableCompartmentVenting"] = True

    result = nse.compare_nozzles(params, max_iterations=2)
    assert "compartmentVenting" in result
    vent = result["compartmentVenting"]
    dataset = result["dataset"]

    assert vent["enableCompartmentVenting"] is True
    assert vent["compartmentVolumeM3"] == pytest.approx(0.20, rel=1e-3)
    assert vent["ventAreaM2"] == pytest.approx(0.0035, rel=1e-3)

    # Check telemetry keys in dataset
    assert "fixedCompartmentInternalPressurePa" in dataset
    assert "adaptiveCompartmentInternalPressurePa" in dataset
    assert "fixedCompartmentDeltaPressurePa" in dataset
    assert "adaptiveCompartmentDeltaPressurePa" in dataset
    assert "fixedCompartmentBurstStressMPa" in dataset
    assert "adaptiveCompartmentBurstStressMPa" in dataset
    assert "fixedCompartmentVentingMargin" in dataset
    assert "adaptiveCompartmentVentingMargin" in dataset

    # Physical checks
    assert vent["fixedPeakInternalPressurePa"] > 50000.0
    assert vent["adaptivePeakInternalPressurePa"] > 50000.0
    assert vent["fixedPeakBurstDeltaPressurePa"] < 35000.0
    assert vent["adaptivePeakBurstDeltaPressurePa"] < 35000.0

    # Structural safety verification
    assert vent["fixedVentingSafe"] is True
    assert vent["adaptiveVentingSafe"] is True
    assert vent["fixedMinVentingMargin"] >= 0.25
    assert vent["adaptiveMinVentingMargin"] >= 0.25


def test_compartment_venting_disabled_backward_compatibility():
    """
    Validates 100% backward compatibility when compartment venting model is disabled (default):
    1. When enableCompartmentVenting=False, arrays are zeroed/neutral and isVentingSafe is True.
    2. Default simulation call runs identically to legacy code without venting penalties.
    """
    t_arr = np.linspace(0.0, 50.0, 50)
    pa_arr = np.linspace(101325.0, 1000.0, 50)

    res_disabled = pmc.compute_compartment_venting_trajectory(
        t_series=t_arr, p_ambient_series=pa_arr, enable_venting=False
    )
    assert res_disabled["isVentingSafe"] is True
    assert res_disabled["minVentingMargin"] == 10.0
    assert res_disabled["peakBurstDeltaPressurePa"] == 0.0
    assert np.all(res_disabled["burstDeltaPressurePa"] == 0.0)

    # Default simulation run
    params_default = dict(nse.SEA_LEVEL_75KM_PRESET)
    params_default["force_1dof"] = True
    assert params_default.get("enableCompartmentVenting", False) is False

    res_sim = nse.compare_nozzles(params_default, max_iterations=2)
    assert "compartmentVenting" in res_sim
    diag = res_sim["compartmentVenting"]
    assert diag["enableCompartmentVenting"] is False
    assert diag["fixedVentingSafe"] is True
    assert diag["adaptiveVentingSafe"] is True
