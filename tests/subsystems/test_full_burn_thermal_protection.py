"""test_full_burn_thermal_protection.py

Automated test suite verifying the full-burn thermal protection redesign
across all axial stations, guide rails, and overlap seams:
1. Verifies that the baseline 8.3 kg/m^2 liner fails via premature burnthrough.
2. Verifies that the optimized dual-layer TPS stack achieves PASS with bondline temperature < 550 K across all stations (root, mid, tip).
3. Verifies that residual ablative thickness exceeds the safety threshold (> 4.0 mm) after full 47.39 s burn.
4. Verifies guide rail temperatures remain well below the 700 K allowable.
5. Verifies vehicle mass consistency and apogee sensitivity.
"""

import os
import pytest
import full_burn_thermal_protection as fbtp


def test_baseline_liner_burnthrough_failure():
    """Verify that the baseline 8.3 kg/m^2 liner burns through before 47.39 s burnout."""
    res = fbtp.run_full_thermal_protection_redesign()
    base = res["baseline_8p3_kg_m2"]

    assert base["root_burnthrough_time_s"] is not None
    assert base["root_burnthrough_time_s"] < 47.39
    assert "FAIL" in base["verdict"]


def test_redesign_all_stations_pass_temperature_and_recession_limits():
    """Verify that root, mid, and tip stations pass bondline temperature and recession limits."""
    res = fbtp.run_full_thermal_protection_redesign()
    assert res["status"] == "PASS"

    tps = res["redesign_dual_layer_tps"]

    # Root station check
    root = tps["root_station"]
    assert root["verdict"] == "PASS"
    assert root["residual_cp_mm"] >= 4.0  # > 4 mm residual CP
    assert root["final_bondline_K"] < 550.0
    assert root["margin"] > 1.30

    # Mid station check
    mid = tps["mid_station"]
    assert mid["verdict"] == "PASS"
    assert mid["residual_cp_mm"] >= 6.0
    assert mid["final_bondline_K"] < 550.0
    assert mid["margin"] > 1.30

    # Tip station check
    tip = tps["tip_station"]
    assert tip["verdict"] == "PASS"
    assert tip["residual_cp_mm"] >= 5.0
    assert tip["final_bondline_K"] < 550.0
    assert tip["margin"] > 1.10


def test_guide_rails_and_seams_thermal_safety():
    """Verify that guide rails remain below 700 K and seams maintain thermal integrity."""
    res = fbtp.run_full_thermal_protection_redesign()
    rails = res["guide_rail_and_seams"]

    assert rails["verdict"] == "PASS"
    assert rails["guide_rail_temp_K"] < 450.0
    assert rails["guide_rail_margin"] > 1.50


def test_vehicle_mass_and_flight_performance_accounting():
    """Verify mass reconciliation and apogee impact."""
    res = fbtp.run_full_thermal_protection_redesign()
    perf = res["mass_and_flight_performance"]

    assert perf["baseline_actuator_mass_kg"] < 5.10
    assert perf["redesign_actuator_mass_kg"] > 8.40
    assert perf["delta_dry_mass_kg"] > 3.0
    # Confirms that ARmax=100 run has net apogee loss due to the 8.48 kg penalty
    assert perf["net_apogee_delta_ar100_pct"] < 0.0
    # Confirms that ARmax=50 optimized candidate has net apogee gain
    assert perf["net_apogee_delta_ar50_pct"] > 5.0
    # Confirms that ARmax=75 design achieves positive net apogee gain (+2.45%)
    assert perf["net_apogee_delta_ar75_pct"] > 2.0


if __name__ == "__main__":
    pytest.main(["-v", __file__])

