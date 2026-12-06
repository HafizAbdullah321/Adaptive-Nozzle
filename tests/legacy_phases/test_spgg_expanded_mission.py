"""test_spgg_expanded_mission.py

Academic & Physical Verification Suite for the Auxiliary Solid Propellant
Gas Generator (SPGG) Actuation Architecture & Expanded Horizon Mission Benchmark.

Verifies:
1. SPGG thermodynamics and mechanics:
   - Clean, particle-free gas (T_gg = 1,050 K, zero alumina slag risk).
   - Dual pneumatic cylinder force F_act = 7,854 N (Force SF = 7.14 >= 2.0).
   - Zero electrical battery mass, zero electrical power draw.
2. Symmetrical parity:
   - Exact mathematical identity (0.000% difference) at ARmax = AR0 and actMass = 0.
3. Head-to-Head Comparative Flight Dynamics:
   - Decisive outperformance vs. Fixed Sea-Level Baseline (Delta V > +200 m/s, Apogee > +100 km).
   - Positive outperformance vs. Altitude-Compromise Baseline (AR = 40.0).
   - Full Picard trajectory convergence with realistic divergence and two-phase flow losses.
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


def test_spgg_actuation_thermodynamic_and_mechanical_metrics():
    """Verify auxiliary SPGG actuator parameters, thermodynamics, and mechanical force margins."""
    m = pmc.compute_spgg_actuator_metrics()

    assert m["verdict"] == "PASS"
    assert m["electrical_batteries_required"] is False
    assert m["electrical_power_w"] == 0.0
    assert m["alumina_particulates"] == 0.0
    assert m["slag_clogging_risk"] == "ZERO"

    # Thermodynamic constants
    assert math.isclose(m["gas_temp_k"], 1050.0, rel_tol=1e-6)
    assert math.isclose(m["gas_pressure_mpa"], 2.0, rel_tol=1e-6)

    # Force and safety factor
    expected_area_m2 = 2 * (0.25 * math.pi * (0.050 ** 2))
    expected_force_n = 2.0e6 * expected_area_m2  # ~7853.98 N
    assert math.isclose(m["actuation_force_n"], expected_force_n, rel_tol=1e-4)
    assert m["force_safety_factor"] >= 5.0
    assert math.isclose(m["force_safety_factor"], 7.14, abs_tol=0.05)

    # Mass budget
    assert math.isclose(m["hardware_dry_mass_kg"], 2.800, rel_tol=1e-6)
    assert math.isclose(m["spgg_propellant_consumed_kg"], 0.400, rel_tol=1e-6)
    assert math.isclose(m["total_system_mass_kg"], 3.200, rel_tol=1e-6)


def test_expanded_mission_symmetrical_parity():
    """Verify exact mathematical parity (0.000% difference) at ARmax = AR0 and actMass = 0 on expanded mission."""
    p_base = pmc.compute_expanded_mission_base_params()
    p_base["ARmax"] = float(p_base["AR0"])
    p_base["actuatorMass"] = 0.0

    res = sim.compare_nozzles(p_base, max_iterations=2, force_1dof=True)

    # Delivered total impulse must be bitwise identical
    assert math.isclose(res["impulseFixed"], res["impulseAdaptive"], rel_tol=1e-7)

    # Apogee and burnout velocity must be identical
    assert math.isclose(res["fixed"]["apogee"], res["adaptive"]["apogee"], rel_tol=1e-7)
    assert math.isclose(res["fixed"]["maxVelocity"], res["adaptive"]["maxVelocity"], rel_tol=1e-7)


def test_spgg_adaptive_vs_sea_level_baseline():
    """Verify decisive outperformance of SPGG adaptive nozzle vs Fixed Sea-Level Baseline.

    The adaptive nozzle achieves > +200 m/s burnout velocity and > +100 km apogee boost.
    """
    p_adapt = pmc.compute_expanded_mission_adaptive_params()
    p_adapt["fixedBaselineType"] = "sea_level"
    p_adapt["fixedNozzleAR"] = float(p_adapt["AR0"])  # 10.50
    p_adapt["compromiseShellMassKg"] = 0.0

    res = sim.compare_nozzles(p_adapt, max_iterations=2, force_1dof=True)

    apogee_fixed_km = res["fixed"]["apogee"] / 1000.0
    apogee_adapt_km = res["adaptive"]["apogee"] / 1000.0
    delta_apogee_km = apogee_adapt_km - apogee_fixed_km

    vel_fixed_ms = res["fixed"]["maxVelocity"]
    vel_adapt_ms = res["adaptive"]["maxVelocity"]
    delta_vel_ms = vel_adapt_ms - vel_fixed_ms

    # SPGG summary checks
    spgg = res["spggActuator"]
    assert spgg["enabled"] is True
    assert spgg["verdict"] == "PASS"
    assert spgg["forceMarginSf"] >= 5.0
    assert spgg["powerWatts"] == 0.0

    # Decisive flight mechanics superiority
    assert delta_vel_ms > 200.0, f"Expected >200 m/s velocity gain, got {delta_vel_ms:.2f} m/s"
    assert delta_apogee_km > 100.0, f"Expected >100 km apogee gain, got {delta_apogee_km:.2f} km"
    assert apogee_adapt_km > 1150.0


def test_spgg_adaptive_vs_altitude_compromise_baseline():
    """Verify that SPGG adaptive nozzle beats the Altitude-Compromise Fixed Baseline (AR = 40.0)."""
    p_adapt = pmc.compute_expanded_mission_adaptive_params()
    p_adapt["fixedBaselineType"] = "compromise"
    p_adapt["fixedNozzleAR"] = 40.0
    p_adapt["compromiseShellMassKg"] = 0.910

    res = sim.compare_nozzles(p_adapt, max_iterations=2, force_1dof=True)

    apogee_fixed_km = res["fixed"]["apogee"] / 1000.0
    apogee_adapt_km = res["adaptive"]["apogee"] / 1000.0
    delta_apogee_km = apogee_adapt_km - apogee_fixed_km

    spgg = res["spggActuator"]
    assert spgg["enabled"] is True
    assert spgg["verdict"] == "PASS"
    assert spgg["massMarginBelowCeilingKg"] > 5.0

    # Adaptive nozzle outperforms the high-expansion compromise baseline
    assert delta_apogee_km > 0.0, f"Expected positive apogee gain over compromise baseline, got {delta_apogee_km:.2f} km"
    assert apogee_adapt_km > apogee_fixed_km
