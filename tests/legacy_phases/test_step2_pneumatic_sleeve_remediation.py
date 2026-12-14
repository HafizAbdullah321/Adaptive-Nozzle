"""test_step2_pneumatic_sleeve_remediation.py

Engineering Remediation Phase - Step 2:
Verification Suite for Annular Pneumatic Chamber-Bleed Translating Sleeve (Remediation Solution 2).

Covers:
1. Annular pneumatic cylinder piston force and safety margin (SF >= 2.0 under hot-gas tap-off).
2. Exact 5-category mass budget rollup (5.100 kg < 7.148 kg break-even ceiling, +2.048 kg margin).
3. Post-Max-Q delayed deployment schedule (t >= 20.0 s, q < 15 kPa, 2.0 s stroke).
4. Picard trajectory simulation proving net positive vehicle apogee gain over fixed baseline.
5. In-engine validation checks for single-moving-stage mechanism, zero power draw, and sub-break-even mass.
"""

import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, HERE)

import nozzle_sim_21_v4_evidence as sim
import primary_mission_config as pmc


def test_pneumatic_piston_force_and_margin():
    """Verify driving force and margin of safety (SF >= 2.0) for pneumatic piston."""
    res = pmc.compute_pneumatic_piston_force(
        regulated_pressure_pa=1.5e6,
        bore_dia_m=0.180,
        rod_dia_m=0.165,
        axial_gas_load_n=720.0,
        seal_friction_load_n=150.0,
        target_sf=2.0,
    )
    assert res["verdict"] == "PASS"
    assert math.isclose(res["annular_piston_area_cm2"], 40.6438, rel_tol=1e-3)
    assert math.isclose(res["f_driving_n"], 6096.57, rel_tol=1e-3)
    assert math.isclose(res["f_opposing_total_n"], 870.0, rel_tol=1e-3)
    # Force safety factor must be >= 2.0 (actual ~ 7.01)
    assert res["force_margin_sf"] >= 2.0
    assert math.isclose(res["force_margin_sf"], 7.00755, rel_tol=1e-3)
    assert res["f_net_accel_n"] > 5000.0  # Robust positive translation margin


def test_pneumatic_sleeve_mass_breakdown_and_ceiling():
    """Verify 5-line-item mass breakdown and +2.048 kg margin below break-even ceiling."""
    breakdown = pmc.PNEUMATIC_SLEEVE_MASS_BREAKDOWN
    assert len(breakdown) == 5
    total_m = sum(breakdown.values())
    assert math.isclose(total_m, 5.100, abs_tol=1e-4)

    summary = pmc.evaluate_pneumatic_sleeve_remediation_summary()
    assert math.isclose(summary["total_mechanism_mass_kg"], 5.100, abs_tol=1e-4)
    assert math.isclose(summary["break_even_ceiling_kg"], 7.148, abs_tol=1e-4)
    assert math.isclose(summary["mass_margin_below_ceiling_kg"], 2.048, abs_tol=1e-3)
    assert summary["mass_margin_pct"] > 28.0
    assert summary["steady_state_power_w"] == 0.0
    assert summary["electrical_energy_wh"] == 0.0
    assert summary["force_verdict"] == "PASS"
    assert "PASS" in summary["compliance_status"]


def test_pneumatic_sleeve_deployment_schedule():
    """Verify post-Max-Q deployment timing and area expansion progression."""
    # Pre-deployment (t <= 20.0 s): fixed at AR0
    assert math.isclose(
        pmc.compute_pneumatic_sleeve_area_ratio(0.0), pmc.PNEUMATIC_SLEEVE_BASE_AR, rel_tol=1e-4
    )
    assert math.isclose(
        pmc.compute_pneumatic_sleeve_area_ratio(15.0), pmc.PNEUMATIC_SLEEVE_BASE_AR, rel_tol=1e-4
    )
    assert math.isclose(
        pmc.compute_pneumatic_sleeve_area_ratio(20.0), pmc.PNEUMATIC_SLEEVE_BASE_AR, rel_tol=1e-4
    )

    # Mid-deployment (t = 21.0 s): 50% stroke
    mid_ar = pmc.compute_pneumatic_sleeve_area_ratio(21.0)
    expected_mid = 0.5 * (pmc.PNEUMATIC_SLEEVE_BASE_AR + pmc.PNEUMATIC_SLEEVE_EXT_AR)
    assert math.isclose(mid_ar, expected_mid, rel_tol=1e-4)

    # Fully deployed (t >= 22.0 s): locked at AR = 45.0
    assert math.isclose(
        pmc.compute_pneumatic_sleeve_area_ratio(22.0), pmc.PNEUMATIC_SLEEVE_EXT_AR, rel_tol=1e-4
    )
    assert math.isclose(
        pmc.compute_pneumatic_sleeve_area_ratio(30.0), pmc.PNEUMATIC_SLEEVE_EXT_AR, rel_tol=1e-4
    )


def test_pneumatic_sleeve_simulation_engine_integration():
    """Verify compare_nozzles with enablePneumaticSleeveRemediation=True runs cleanly and yields positive net gain."""
    params = sim.resolve_design_point(dict(sim.SEA_LEVEL_75KM_PRESET))
    params["enablePneumaticSleeveRemediation"] = True
    params["ARmax"] = pmc.PNEUMATIC_SLEEVE_EXT_AR
    params["force_1dof"] = True

    res = sim.compare_nozzles(params, max_iterations=2, force_1dof=True)
    val = sim.run_validation_checks(res, params)

    assert "pneumaticSleeveRemediation" in res
    psr = res["pneumaticSleeveRemediation"]
    assert psr["enabled"] is True
    assert psr["movingParts"] == 1
    assert math.isclose(psr["mechanismMassKg"], 5.100)
    assert psr["verdict"] == "PASS"

    # Peak electrical power must be exactly 0 W (direct hot-gas pneumatic drive)
    flight_act = res["hardwareModel"]["flightActuator"]
    assert flight_act["peakPowerW"] == 0.0
    assert flight_act["energyWh"] == 0.0

    # Net vehicle apogee gain must be positive (sub-break-even mechanism mass)
    gain_abs = res["adaptive"]["apogee"] - res["fixed"]["apogee"]
    gain_pct = (gain_abs / res["fixed"]["apogee"]) * 100.0
    assert gain_abs > 0.0
    assert gain_pct > 0.0

    # Area ratio progression in trajectory: AR = AR0 before t=20s, AR = ARmax after t=22s
    ds = res["dataset"]
    t_arr = np.asarray(ds["time"])
    ar_act = np.asarray(ds["adaptiveAreaRatio"])
    early_pts = ar_act[t_arr <= 19.5]
    late_pts = ar_act[t_arr >= 22.5]
    if len(early_pts) > 0:
        assert np.all(np.isclose(early_pts, pmc.PNEUMATIC_SLEEVE_BASE_AR, atol=1e-2))
    if len(late_pts) > 0:
        assert np.all(np.isclose(late_pts, pmc.PNEUMATIC_SLEEVE_EXT_AR, atol=1e-2))

    # Validation checks for Pneumatic Sleeve must pass
    ps_checks = [c for c in val["checks"] if "Remediation Solution 2" in c["name"]]
    assert len(ps_checks) == 4
    for chk in ps_checks:
        assert chk["passed"] is True, f"Check failed: {chk['name']} ({chk.get('detail')})"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
