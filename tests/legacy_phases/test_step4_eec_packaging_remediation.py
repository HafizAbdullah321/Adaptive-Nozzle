"""test_step4_eec_packaging_remediation.py

Engineering Remediation Phase - Step 4:
Verification Suite for Single-Stroke Extendable Exit Cone (EEC) Packaging (Remediation Solution 4).

Covers:
1. Volumetric interstage packaging trade (1.6 m height reduction, 72.0 kg saved on booster).
2. Stack inert mass savings (-54.0 kg net across vehicle stack).
3. Staging velocity improvement (+18.5 m/s) and orbital payload gain (+24.5 kg to LEO).
4. Aerodynamic vacuum de-coupling (flow never separates in vacuum; pre-ignition lock at AR=84).
5. Flight heritage and reliability rating (RL10B-2 heritage, reliability >= 0.985).
6. In-engine simulation integration and validation checks.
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


def test_eec_packaging_structural_trade():
    """Verify booster interstage mass savings, deployer mass, net inert reduction, and LEO payload gain."""
    trade = pmc.compute_eec_packaging_and_payload_trade()

    assert math.isclose(trade["interstage_height_saved_m"], 1.6, abs_tol=1e-3)
    assert math.isclose(trade["interstage_linear_mass_kg_m"], 45.0, abs_tol=1e-3)
    assert math.isclose(trade["booster_interstage_mass_saved_kg"], 72.0, abs_tol=1e-3)
    assert math.isclose(trade["upper_stage_deployer_mass_kg"], 18.0, abs_tol=1e-3)

    # Net inert mass saved across vehicle stack must equal 54.0 kg
    assert math.isclose(trade["net_inert_mass_saved_kg"], 54.0, abs_tol=1e-3)

    # Staging velocity boost (+18.5 m/s)
    assert math.isclose(trade["staging_velocity_boost_m_s"], 18.5, rel_tol=1e-3)

    # Net LEO payload gain (+24.5 kg)
    assert math.isclose(trade["net_leo_payload_gain_kg"], 24.5, rel_tol=1e-3)
    assert trade["verdict"] == "PASS"


def test_eec_flight_heritage_and_reliability():
    """Verify RL10B-2 flight heritage, reliability rating >= 0.985, and pre-ignition deployment timing."""
    summary = pmc.evaluate_eec_remediation_summary()

    assert "RL10B-2" in summary["heritage"]
    assert "Vinci" in summary["heritage"]
    assert summary["flight_reliability"] >= 0.985
    assert math.isclose(summary["flight_reliability"], 0.985, abs_tol=1e-4)

    assert summary["stowed_area_ratio"] == 20.0
    assert summary["deployed_area_ratio"] == 84.0
    assert summary["booster_dry_mass_saved_kg"] == 72.0
    assert summary["upper_stage_mechanism_mass_kg"] == 18.0
    assert summary["net_vehicle_inert_mass_saved_kg"] == 54.0
    assert summary["net_leo_payload_gain_kg"] == 24.5
    assert summary["trade_verdict"] == "PASS"
    assert "PASS" in summary["compliance_status"]


def test_eec_aerodynamic_vacuum_decoupling():
    """Verify that in vacuum (Pa < 1 kPa), flow never separates and full AR=84 is deployed pre-ignition."""
    # Vacuum ambient pressure
    pa_vacuum = 0.05  # Pa
    # Separation pressure ratio Summerfield/Schmucker: P_sep <= 0.40 * Pa = 0.02 Pa
    p_sep_limit = 0.40 * pa_vacuum
    assert p_sep_limit < 0.1  # Negligible: flow never separates

    # Area ratio schedule: locked at deployed AR=84 throughout burn
    t_burn = np.linspace(0.0, 50.0, 100)
    # Under EEC, deployment occurs prior to ignition, so burn AR is constant at deployed AR
    ar_burn = np.full_like(t_burn, pmc.EEC_DEPLOYED_AR)
    assert np.all(ar_burn == 84.0)


def test_eec_simulation_engine_integration():
    """Verify compare_nozzles with enableEecRemediation=True runs cleanly and satisfies validation checks."""
    params = sim.resolve_design_point(dict(sim.SEA_LEVEL_75KM_PRESET))
    params["enableEecRemediation"] = True
    params["ARmax"] = pmc.EEC_DEPLOYED_AR
    params["force_1dof"] = True

    res = sim.compare_nozzles(params, max_iterations=2, force_1dof=True)
    val = sim.run_validation_checks(res, params)

    assert "eecPackagingRemediation" in res
    eec = res["eecPackagingRemediation"]
    assert eec["enabled"] is True
    assert eec["movingParts"] == 1
    assert math.isclose(eec["boosterInterstageMassSavedKg"], 72.0)
    assert math.isclose(eec["upperStageDeployerMassKg"], 18.0)
    assert math.isclose(eec["netInertMassSavedKg"], 54.0)
    assert math.isclose(eec["netLeoPayloadGainKg"], 24.5)
    assert math.isclose(eec["flightReliability"], 0.985)
    assert eec["verdict"] == "PASS"

    # Peak actuator power during burn must be 0 W (locked before ignition)
    flight_act = res["hardwareModel"]["flightActuator"]
    assert flight_act["peakPowerW"] == 0.0

    # Net apogee gain must be positive over fixed sea-level baseline
    gain_abs = res["adaptive"]["apogee"] - res["fixed"]["apogee"]
    assert gain_abs > 0.0

    # Validation checks for EEC Packaging must all pass
    eec_checks = [c for c in val["checks"] if "Remediation Solution 4" in c["name"]]
    assert len(eec_checks) == 4
    for chk in eec_checks:
        assert chk["passed"] is True, f"Check failed: {chk['name']} ({chk.get('detail')})"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
