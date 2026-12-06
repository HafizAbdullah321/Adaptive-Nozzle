"""test_thermal_seal_feasibility.py

Unit and regression tests for aerothermal heat flux, ablative liner sizing,
transient conduction, seam leakage, and thermomechanical clearances.
"""

import math
import pytest
import numpy as np
import nozzle_sim_21_v4_evidence as ns
import thermal_seal_feasibility as tsf


def test_aerothermal_gas_state_and_heat_flux():
    """Verify isentropic supersonic expansion, recovery temperature, and heat flux."""
    Pc = 9.5e6
    Tc = 3500.0
    gamma = 1.2
    gas_const = 300.0
    AR_mid = 45.0
    At = 0.0008

    res = tsf.compute_aerothermal_heat_flux(Pc, Tc, gamma, gas_const, AR_mid, At)

    assert res["Mach"] > 3.0
    assert res["static_temp_K"] < 2000.0
    assert res["static_pressure_Pa"] < 100000.0
    # Recovery temperature is between static and stagnation
    assert res["static_temp_K"] < res["adiabatic_wall_temp_K"] < Tc
    # Convective heat transfer coefficient is reasonable for rocket nozzles (500 - 3000 W/m^2*K)
    assert 400.0 < res["h_conv_W_m2K"] < 4000.0
    # Cold-wall heat flux at mid-station is > 1.0 MW/m^2
    assert res["q_cold_wall_W_m2"] > 1.0e6

    # Verify peak heat flux at insert root (AR0 = 15.125) exceeds 3 MW/m^2
    res_root = tsf.compute_aerothermal_heat_flux(Pc, Tc, gamma, gas_const, 15.125, At)
    assert res_root["q_cold_wall_W_m2"] > 3.0e6


def test_uncooled_metal_fails_rapidly():
    """Verify that uncooled thin metal or inadequate liner fails thermal survival."""
    # Under-sized liner (8.5 kg/m^2 from old baseline covering only 43% of heat load)
    res_under = tsf.evaluate_thermal_protection(Q_integrated_MJ_m2=193.41,
                                                skirtArealDensity_kg_m2=8.5,
                                                burn_time_s=53.5)
    assert res_under["verdict"] == "FAIL"
    assert res_under["ablator_mass_margin"] < 0.50
    assert res_under["residual_thickness_mm"] == 0.0


def test_upgraded_carbon_phenolic_liner_passes():
    """Verify that 20.5 kg/m^2 carbon-phenolic liner survives with bondline < 550 K."""
    res = tsf.evaluate_thermal_protection(Q_integrated_MJ_m2=193.41,
                                          skirtArealDensity_kg_m2=20.5,
                                          burn_time_s=53.5)
    assert res["verdict"] == "PASS"
    assert res["ablator_mass_margin"] >= 1.05
    assert res["final_bondline_temp_K"] < 550.0
    assert res["residual_thickness_mm"] > 0.5


def test_seam_leakage_within_acceptance_limit():
    """Verify that 50 um dynamic spring-energized seal maintains leakage < 0.1% motor flow."""
    stroke = 0.3768
    p_root = 69200.0
    p_tip = 6250.0
    p_amb = 15000.0
    Ts_root = 1540.0
    Ts_tip = 1030.0
    motor_mdot = 5.15

    res = tsf.evaluate_seal_leakage_and_ingestion(stroke, p_root, p_tip, p_amb,
                                                 Ts_root, Ts_tip,
                                                 seal_gap_m=0.05e-3,
                                                 motor_mdot_kg_s=motor_mdot)
    assert res["verdict"] == "PASS"
    assert res["leak_fraction_of_motor_flow"] < 0.001
    assert res["leak_margin"] > 1.5


def test_thermomechanical_clearance_anti_jamming():
    """Verify differential thermal expansion leaves adequate anti-jamming guide clearance."""
    petal_width = 0.150
    stroke = 0.3768

    res = tsf.evaluate_thermomechanical_clearance(petal_width, stroke, delta_T_K=250.0)
    assert res["anti_jamming_verdict"] == "PASS"
    assert res["lateral_clearance_margin"] > 1.5
    assert res["radial_clearance_margin"] > 1.5


def test_integrated_hardware_constraints_all_pass():
    """Verify evaluate_adaptive_hardware_constraints returns allPassed=True under corrected design."""
    p = ns.resolve_design_point(dict(ns.SEA_LEVEL_75KM_PRESET))
    c = ns.evaluate_adaptive_hardware_constraints(p, p["AR0"], p["ARmax"])
    assert c["allPassed"] is True
    assert "PHYSICALLY_FEASIBLE" in c["modelStatus"]
    assert c["constraints"]["structuralStress"]["passes"] is True
    assert c["constraints"]["actuatorTorque"]["passes"] is True
    assert c["constraints"]["actuatorPower"]["passes"] is True
    assert c["constraints"]["thermal"]["passes"] is True
    assert c["constraints"]["sealsAndLeakage"]["passes"] is True
    assert c["constraints"]["guideTrackClearance"]["passes"] is True
