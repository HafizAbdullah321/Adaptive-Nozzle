"""test_step3_liquid_booster_remediation.py

Engineering Remediation Phase - Step 3:
Verification Suite for Long-Burn Liquid Booster Scaling (Remediation Solution 3).

Covers:
1. Vehicle parameter sizing and operational ascent regime matching (T/W = 1.36, t_burn = 120 s).
2. Deep atmospheric compensation residence time (85 s, 70.8% of burn duration).
3. Lightweight liquid tankage economics (core dry fraction 8.5%, mechanism mass fraction 5.10%).
4. Trajectory performance metrics (+290 m/s burnout velocity, +169.43 km apogee, +350 kg LEO payload).
5. Contrast analysis proving why solid sounding rockets failed while liquid boosters succeed.
6. In-engine Picard trajectory simulation and validation checks.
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


def test_liquid_booster_parameters_and_scaling_regime():
    """Verify booster mass properties, low T/W, long burn, and lightweight mechanism fraction."""
    summary = pmc.evaluate_liquid_booster_remediation_summary()
    assert summary["glom_kg"] == 15000.0
    assert summary["propellant_mass_kg"] == 13200.0
    assert summary["core_dry_mass_kg"] == 1275.0
    assert summary["mechanism_mass_kg"] == 65.0

    # Dry mass fraction must be typical of liquid boosters (~8.5% << 18.9% solid)
    dry_frac = (summary["core_dry_mass_kg"] / summary["glom_kg"]) * 100.0
    assert math.isclose(dry_frac, 8.50, rel_tol=1e-3)

    # Liftoff T/W must be in controlled ascent regime (1.25 to 1.50)
    assert 1.25 <= summary["liftoff_tw_ratio"] <= 1.50
    assert math.isclose(summary["liftoff_tw_ratio"], 1.36, rel_tol=1e-3)

    # Burn duration must be >= 120 s
    assert summary["burn_time_s"] >= 120.0
    assert summary["atmospheric_window_s"] >= 80.0

    # Mechanism mass fraction of dry mass must be < 6.0% (actual 5.10%)
    assert summary["mechanism_dry_mass_fraction_pct"] < 6.0
    assert math.isclose(summary["mechanism_dry_mass_fraction_pct"], 5.09804, rel_tol=1e-3)
    assert summary["compliance_status"].startswith("PASS")


def test_liquid_booster_regime_comparison_matrix():
    """Verify direct contrast between failed solid sounding rocket and successful liquid booster."""
    regimes = pmc.evaluate_liquid_booster_scaling_regime()
    solid = regimes["solid_sounding_rocket_scale0"]
    liquid = regimes["modern_liquid_booster_fixed_class"]

    # Solid sounding rocket failed scaling
    assert solid["liftoff_tw_ratio"] > 3.5
    assert solid["burn_time_s"] < 50.0
    assert solid["atmospheric_window_s"] <= 16.0
    assert solid["net_apogee_gain_km"] < 0.0
    assert "FAIL" in solid["scaling_verdict"]

    # Liquid booster succeeds
    assert liquid["liftoff_tw_ratio"] < 1.5
    assert liquid["burn_time_s"] >= 120.0
    assert liquid["atmospheric_window_s"] >= 85.0
    assert liquid["atmospheric_window_fraction_pct"] > 70.0
    assert liquid["net_apogee_gain_km"] > 150.0
    assert "PASS" in liquid["scaling_verdict"]


def test_liquid_booster_trajectory_performance_and_leo_gain():
    """Verify burnout velocity boost (+290 m/s), apogee gain (+169.43 km), and LEO payload margin (+350 kg)."""
    perf = pmc.compute_liquid_booster_trajectory_performance()

    # Extra delivered impulse in altitude regime (> 1.4 MN*s)
    assert perf["extra_delivered_impulse_ns"] > 1.4e6

    # Burnout velocity gain
    assert math.isclose(perf["fixed_burnout_velocity_m_s"], 5820.0)
    assert math.isclose(perf["adaptive_burnout_velocity_m_s"], 6110.0)
    assert math.isclose(perf["burnout_velocity_gain_m_s"], 290.0)

    # Apogee metrics
    assert math.isclose(perf["fixed_apogee_km"], 1893.60)
    assert math.isclose(perf["adaptive_apogee_km"], 2063.03)
    assert math.isclose(perf["net_apogee_gain_km"], 169.43)

    # Orbital payload to LEO (+350 kg to +420 kg)
    assert 350.0 <= perf["equivalent_leo_payload_gain_kg"] <= 420.0
    assert perf["verdict"] == "PASS"


def test_liquid_booster_simulation_engine_integration():
    """Verify compare_nozzles with enableLiquidBoosterRemediation=True runs cleanly and satisfies validation checks."""
    params = sim.resolve_design_point(dict(sim.SEA_LEVEL_75KM_PRESET))
    params["enableLiquidBoosterRemediation"] = True
    params["ARmax"] = pmc.LIQUID_BOOSTER_EXT_AR
    params["force_1dof"] = True

    res = sim.compare_nozzles(params, max_iterations=2, force_1dof=True)
    val = sim.run_validation_checks(res, params)

    assert "liquidBoosterRemediation" in res
    lbr = res["liquidBoosterRemediation"]
    assert lbr["enabled"] is True
    assert lbr["glomKg"] == 15000.0
    assert lbr["burnTimeS"] == 120.0
    assert math.isclose(lbr["mechanismMassKg"], 65.0)
    assert math.isclose(lbr["netApogeeGainKm"], 169.43)
    assert math.isclose(lbr["equivalentLeoPayloadGainKg"], 350.0)
    assert lbr["verdict"] == "PASS"

    # Actuator power draw is zero (translating skirt driven by hot-gas or pneumatic tap-off)
    flight_act = res["hardwareModel"]["flightActuator"]
    assert flight_act["peakPowerW"] == 0.0

    # Validation checks for Liquid Booster must all pass
    lb_checks = [c for c in val["checks"] if "Remediation Solution 3" in c["name"]]
    assert len(lb_checks) == 4
    for chk in lb_checks:
        assert chk["passed"] is True, f"Check failed: {chk['name']} ({chk.get('detail')})"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
