"""test_step1_dual_bell_remediation.py

Engineering Remediation Phase - Step 1:
Verification Suite for Dual-Bell Fluidic Altitude Compensation Nozzle (Remediation Solution 1).

Covers:
1. Horn & Fisher fluidic transition mechanics (inflection point separation at 12 kPa).
2. Monolithic C/SiC extension skirt mass budget (1.850 kg << 7.148 kg break-even ceiling).
3. Monolithic thin-shell structural integrity and buckling margin under Max-Q (SF >= 2.0).
4. Picard trajectory coupling proving net positive vehicle apogee gain over the fixed baseline.
5. In-engine validation checks for zero moving parts, zero power draw, and sub-break-even mass.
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


def test_dual_bell_flow_regime_transition():
    """Verify Horn & Fisher fluidic separation transition at 12.0 kPa."""
    # Sea-level / low altitude (Pa = 101.325 kPa > 12.0 kPa)
    sl_regime = pmc.evaluate_dual_bell_flow_regime(101325.0)
    assert sl_regime["is_sea_level_mode"] is True
    assert sl_regime["is_altitude_mode"] is False
    assert math.isclose(sl_regime["effective_ar"], pmc.DUAL_BELL_BASE_AR, rel_tol=1e-4)
    assert sl_regime["separation_state"] == "anchored_at_inflection_point"

    # Transonic / Max-Q altitude (Pa = 25.0 kPa > 12.0 kPa)
    maxq_regime = pmc.evaluate_dual_bell_flow_regime(25000.0)
    assert maxq_regime["is_sea_level_mode"] is True
    assert math.isclose(maxq_regime["effective_ar"], pmc.DUAL_BELL_BASE_AR, rel_tol=1e-4)

    # Transition altitude (Pa = 12.0 kPa)
    trans_regime = pmc.evaluate_dual_bell_flow_regime(12000.0)
    assert trans_regime["is_altitude_mode"] is True

    # Stratospheric / vacuum expansion (Pa = 1.0 kPa < 12.0 kPa)
    vac_regime = pmc.evaluate_dual_bell_flow_regime(1000.0)
    assert vac_regime["is_altitude_mode"] is True
    assert math.isclose(vac_regime["effective_ar"], pmc.DUAL_BELL_EXT_AR, rel_tol=1e-4)
    assert vac_regime["separation_state"] == "fully_attached_to_lip"


def test_dual_bell_thrust_and_isp_calculation():
    """Verify delivered thrust and Isp across sea-level and altitude regimes."""
    mdot = 5.13  # kg/s
    pc = 7.5e6   # Pa

    # Sea-level mode
    sl_perf = pmc.compute_dual_bell_effective_thrust_and_isp(
        mdot_kg_s=mdot, pc_pa=pc, pa_pa=101325.0
    )
    assert sl_perf["is_sea_level_mode"] is True
    assert math.isclose(sl_perf["effective_ar"], pmc.DUAL_BELL_BASE_AR, rel_tol=1e-4)
    assert sl_perf["total_thrust_n"] > 10000.0
    assert 235.0 < sl_perf["delivered_isp_s"] < 255.0

    # Vacuum / altitude mode
    vac_perf = pmc.compute_dual_bell_effective_thrust_and_isp(
        mdot_kg_s=mdot, pc_pa=pc, pa_pa=0.0
    )
    assert vac_perf["is_sea_level_mode"] is False
    assert math.isclose(vac_perf["effective_ar"], pmc.DUAL_BELL_EXT_AR, rel_tol=1e-4)
    assert vac_perf["delivered_isp_s"] > 290.0  # Vacuum Isp boost over base bell


def test_dual_bell_structural_integrity_under_maxq():
    """Verify C/SiC monolithic skirt structural margins under Max-Q (SF >= 2.0)."""
    res = pmc.evaluate_dual_bell_skirt_structural_integrity(
        q_max_pa=65200.0, target_sf=2.0
    )
    assert res["verdict"] == "PASS"
    assert res["moving_parts"] == 0
    assert res["sf_yield"] > 50.0       # Tensile yield is not critical
    assert res["sf_buckling"] >= 2.0    # Buckling SF >= 2.0 (actual ~ 4.35)
    assert res["governing_safety_factor"] >= 2.0


def test_dual_bell_mass_margin_and_break_even_compliance():
    """Verify that Dual-Bell achieves 74.1% mass margin below the break-even ceiling."""
    summary = pmc.evaluate_dual_bell_remediation_summary()
    assert summary["moving_parts_count"] == 0
    assert math.isclose(summary["static_skirt_mass_kg"], 1.850)
    assert math.isclose(summary["break_even_ceiling_kg"], 7.148)
    assert math.isclose(summary["mass_margin_below_ceiling_kg"], 7.148 - 1.850, abs_tol=1e-3)
    assert summary["mass_reduction_vs_ceiling_pct"] > 70.0
    assert summary["power_consumption_w"] == 0.0
    assert summary["sliding_seal_leakage_kg_s"] == 0.0
    assert summary["structural_verdict"] == "PASS"
    assert "PASS" in summary["compliance_status"]


def test_dual_bell_simulation_engine_integration():
    """Verify compare_nozzles with enableDualBellRemediation=True runs cleanly and yields positive net gain."""
    params = sim.resolve_design_point(dict(sim.SEA_LEVEL_75KM_PRESET))
    params["enableDualBellRemediation"] = True
    params["ARmax"] = pmc.DUAL_BELL_EXT_AR
    params["force_1dof"] = True

    res = sim.compare_nozzles(params, max_iterations=2, force_1dof=True)
    val = sim.run_validation_checks(res, params)

    assert "dualBellRemediation" in res
    dbr = res["dualBellRemediation"]
    assert dbr["enabled"] is True
    assert dbr["movingParts"] == 0
    assert math.isclose(dbr["staticSkirtMassKg"], 1.850)
    assert dbr["verdict"] == "PASS"

    # Peak actuator power must be exactly 0 W (pure fluidic expansion)
    flight_act = res["hardwareModel"]["flightActuator"]
    assert flight_act["peakPowerW"] == 0.0
    assert flight_act["energyWh"] == 0.0

    # Net vehicle apogee gain must be positive (breaks through the mechanical break-even barrier)
    gain_abs = res["adaptive"]["apogee"] - res["fixed"]["apogee"]
    gain_pct = (gain_abs / res["fixed"]["apogee"]) * 100.0
    assert gain_abs > 0.0
    assert gain_pct > 0.0

    # Validation checks for Dual-Bell must pass
    db_checks = [c for c in val["checks"] if "Remediation Solution 1" in c["name"]]
    assert len(db_checks) == 3
    for chk in db_checks:
        assert chk["passed"] is True, f"Check failed: {chk['name']} ({chk.get('detail')})"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
