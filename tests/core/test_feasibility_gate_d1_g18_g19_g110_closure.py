"""test_feasibility_gate_d1_g18_g19_g110_closure.py

Verification tests for Improvement #3:
Remediation of D1/G1.8 (exact geometric dAe/ds), G1.9 (live CEA variable gamma(Pc, AR)),
and G1.10 (zero-hinge sliding ball-screw / non-zero peak pressure load sizing) in
actuator_feasibility_corrected.py, adaptive_feasibility_gate.py, primary_mission_config.py,
and nozzle_sim_21_v4_evidence.py.
"""

import math
import os
import sys
import numpy as np
import pytest

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import primary_mission_config as pmc
import nozzle_sim_21_v4_evidence as ns
import actuator_feasibility_corrected as afc
import adaptive_feasibility_gate as gate


def _status_map(rep: dict) -> dict:
    return {c["id"]: c["status"] for c in rep["stage1Checks"]}


def test_authoritative_preset_clears_d1_g18_g19_g110_and_gate_passes_stage1():
    """Verify AUTHORITATIVE_MISSION_PRESET clears D1 and Stage-1 checks G1.1..G1.10 (OVERALL = NOT_DEMONSTRATED)."""
    preset = dict(ns.AUTHORITATIVE_MISSION_PRESET)
    assert preset["useCorrectedActuatorDynamics"] is True
    assert preset["linkageReductionRatio"] == pytest.approx(1.0)

    res = ns.compare_nozzles(preset, force_1dof=True)
    assert res["coupling"]["converged"] is True

    # 1. Dimensional consistency audit D1
    d1_rows = ns.audit_actuator_dimensional_consistency(preset, ns.AR0_DEFAULT, ns.ARMAX_DEFAULT)
    assert d1_rows[0]["id"] == "D1"
    assert bool(d1_rows[0]["passed"]) is True
    assert "CORRECTED MODE" in d1_rows[0]["detail"]
    assert "1.0000" in d1_rows[0]["detail"]

    # 2. Staged mechanical feasibility gate
    rep = gate.evaluate_feasibility_gate(res, preset, ns)
    assert rep["overall"] == gate.NOT_DEMONSTRATED
    st = _status_map(rep)

    for gid in ("G1.1", "G1.2", "G1.3", "G1.5", "G1.6", "G1.7", "G1.8", "G1.9", "G1.10"):
        assert st[gid] == gate.OK_COMPUTED, f"{gid} expected COMPUTED_CONSISTENT, got {st[gid]}: {rep['stage1Checks']}"
    # G1.4 remains FINDING (honest disclosure that 3 inserts share equal loads by symmetry until test/FEA)
    assert st["G1.4"] == gate.FINDING


def test_sliding_ball_screw_flight_actuator_vs_static_model_parity():
    """Verify static and flight actuator models use the same sliding ball-screw RL10B-2 physics and ratings."""
    preset = dict(ns.AUTHORITATIVE_MISSION_PRESET)
    res = ns.compare_nozzles(preset, force_1dof=True)

    hm = res["hardwareModel"]
    fa = hm["flightActuator"]

    assert hm["ballScrewRpm"] <= 300.0
    assert hm["requiredPowerW"] <= hm["servoPowerW"]
    assert hm["torqueMargin"] >= 1.0

    assert fa["mechanismLayout"] == "linear_ball_screw_sliding_petals"
    assert fa["syncDriveArchitecture"] == "rl10b2_master_belt"
    assert fa["daeDsModel"] == "exact_conical_derivative"
    assert fa["gasGammaModel"] == "cea_variable"
    assert 1.05 <= fa["gasGammaRange"][0] <= fa["gasGammaRange"][1] <= 1.25
    assert fa["selectedHingeOffsetM"] is None
    assert fa["selectedHingeOptimization"]["hingePresent"] is False
    assert fa["selectedHingeOptimization"]["forcePerInsertN"] > 1000.0

    assert fa["torqueValidation"] is True
    assert fa["powerValidation"] is True
    assert fa["currentValidation"] is True


def test_hinged_mode_g110_uses_nonzero_peak_load_not_t0_zero():
    """Verify even legacy hinged mode evaluates G1.10 at peak pressure (not unignited t=0 0 N)."""
    p = ns.resolve_design_point(dict(ns.SEA_LEVEL_75KM_PRESET))
    p["motorGrainCount"] = 5
    p.update(burnTime=53.0737768837782, impulse=616749.4404538547)
    ns.configure_nozzle_models(p)

    n = 120
    t = np.linspace(0.0, 40.0, n)
    at, ar0, armax = p["At"], p["AR0"], p["ARmax"]
    target = ar0 * at + (armax - ar0) * at * np.clip(t / 30.0, 0.0, 1.0)
    pc = np.full(n, 95e5)
    pc[0] = 0.0  # Unignited motor at t=0
    amb = np.full(n, 0.3e5)

    fa = afc.apply_actuator_dynamics_with_mechanism(
        ns, p, t, target, ar0 * at, ar0 * at, armax * at,
        p["tau"], 0.02, amb, pc, ar0, armax
    )
    assert fa["daeDsModel"] == "exact_conical_derivative"
    assert fa["gasGammaModel"] == "cea_variable"
    assert fa["mechanismLayout"] == "hinged_linkage"
    assert fa["selectedHingeOptimization"]["forcePerInsertN"] > 0.0

    res = {
        "hardwareModel": {
            "flightActuator": fa,
            "torqueMargin": 0.5,
            "geometry": {"slantStrokeM": ns.compute_three_insert_geometry(p, ar0, armax)["slantStrokeM"]},
        },
        "dataset": {"adaptiveActuatorRate": fa["rate"], "adaptiveAreaRatio": fa["actual"] / at},
    }
    p_chk = dict(p)
    p_chk["useCorrectedActuatorDynamics"] = True
    rep = gate.evaluate_feasibility_gate(res, p_chk, ns)
    st = _status_map(rep)
    assert st["G1.8"] == gate.OK_COMPUTED
    assert st["G1.9"] == gate.OK_COMPUTED
    assert st["G1.10"] == gate.OK_COMPUTED


def test_legacy_gate_findings_preserved_explicitly():
    """Verify legacy synthetic runs still flag G1.8 FAIL, G1.9 FINDING, G1.10 FINDING without relaxation."""
    n = 60
    p = ns.resolve_design_point(dict(ns.SEA_LEVEL_75KM_PRESET))
    ns.configure_nozzle_models(p)
    geom = ns.compute_three_insert_geometry(p, p["AR0"], p["ARmax"])
    T = np.column_stack([np.linspace(5.0, 30.0, n)] * 3)
    fa = {
        "insertTorqueNm": T,
        "availableTorqueNm": np.full(n, 80.0),
        "requiredPowerW": np.full(n, 100.0),
        "requiredCurrentA": np.full(n, 2.0),
        "safetyFactor": 2.0,
        "selectedHingeOptimization": {"forcePerInsertN": 0.0},
        "selectedHingeOffsetM": 0.0,
    }
    res = {
        "hardwareModel": {"flightActuator": fa, "torqueMargin": 1.5, "geometry": {"slantStrokeM": geom["slantStrokeM"]}},
        "dataset": {"adaptiveActuatorRate": np.linspace(0.0, 0.01, n), "adaptiveAreaRatio": np.linspace(p["AR0"], p["ARmax"], n)},
    }
    rep = gate.evaluate_feasibility_gate(res, p, ns)
    st = _status_map(rep)
    assert rep["overall"] == gate.FAIL
    assert st["G1.8"] == gate.FAIL
    assert st["G1.9"] == gate.FINDING
    assert st["G1.10"] == gate.FINDING
