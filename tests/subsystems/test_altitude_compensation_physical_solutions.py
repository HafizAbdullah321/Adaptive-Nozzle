"""
test_altitude_compensation_physical_solutions.py
Pytest suite verifying the 4 physically grounded altitude compensation solutions.
"""

import math
import pytest
import altitude_compensation_physical_solutions as acps

def test_dual_bell_solution_outperforms_fixed_baseline():
    """Verify that the Dual-Bell nozzle achieves positive net apogee gain with zero moving parts."""
    res = acps.evaluate_dual_bell_solution()
    assert res["moving_parts"] == 0
    assert res["static_skirt_mass_kg"] == 1.850
    assert res["static_skirt_mass_kg"] < res["break_even_ceiling_kg"]
    assert res["net_apogee_gain_km"] > 0.0
    assert "PASS" in res["verdict"]

def test_pneumatic_sleeve_mass_under_break_even():
    """Verify that the pneumatic chamber-bleed sleeve achieves mechanism mass below 7.148 kg."""
    res = acps.evaluate_pneumatic_sleeve_solution()
    assert res["total_mechanism_mass_kg"] == 5.100
    assert res["total_mechanism_mass_kg"] < res["break_even_ceiling_kg"]
    assert res["mass_margin_below_ceiling_kg"] > 2.0  # At least 2.0 kg structural margin
    assert "PASS" in res["verdict"]

def test_liquid_booster_positive_scaling_economics():
    """Verify that long-burn liquid boosters achieve positive net altitude and orbital payload."""
    res = acps.evaluate_liquid_booster_scaling_solution()
    assert res["glom_kg"] == 15000.0
    assert res["burn_duration_s"] >= 120.0
    assert res["propellant_mass_fraction_pct"] > 85.0
    assert res["net_apogee_gain_km"] > 100.0
    assert res["net_burnout_velocity_gain_m_s"] > 100.0
    assert res["estimated_leo_payload_gain_kg"] > 150.0
    assert "PASS" in res["verdict"]

def test_upper_stage_eec_packaging_advantage():
    """Verify that the single-stroke EEC delivers net dry mass savings and LEO payload gain."""
    res = acps.evaluate_upper_stage_eec_solution()
    assert res["booster_interstage_mass_eliminated_kg"] == 72.0
    assert res["upper_stage_deployer_mass_kg"] == 18.0
    assert res["net_inert_dry_mass_saved_kg"] == 54.0
    assert res["net_leo_payload_gain_kg"] == 24.5
    assert res["flight_proven_reliability"] >= 0.98
    assert "PASS" in res["verdict"]

