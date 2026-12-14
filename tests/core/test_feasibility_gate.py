"""Tests for adaptive_feasibility_gate.py. The synthetic tests need nothing else; the simulator tests need RocketCEA and the captured run
(mech_capture.json / mech_capture.npz written by capture_mech.py). Run: python -m pytest test_feasibility_gate.py -q"""
import importlib.util
import json
import os
import sys

import numpy as np
import pytest

import adaptive_feasibility_gate as g

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def synthetic(margin_scale=1.0, static_margin=1.9):
    n = 60
    ramp = np.linspace(5.0, 30.0, n) * margin_scale
    T = np.column_stack([ramp, ramp, ramp])
    fa = {"insertTorqueNm": T, "availableTorqueNm": np.full(n, 80.0), "requiredPowerW": np.full(n, 100.0), "requiredCurrentA": np.full(n, 2.0),
          "safetyFactor": 2.0, "selectedHingeOptimization": {"forcePerInsertN": 5000.0}, "selectedHingeOffsetM": 0.0}
    res = {"hardwareModel": {"flightActuator": fa, "torqueMargin": static_margin, "geometry": {"slantStrokeM": 0.37}},
           "dataset": {"adaptiveActuatorRate": np.linspace(0.0, 0.01, n), "adaptiveAreaRatio": np.linspace(15.125, 100.0, n)}}
    return res, {"AR0": 15.125, "ARmax": 100.0, "At": 0.0008}


def status(rep, cid):
    return [c["status"] for c in rep["stage1Checks"] if c["id"] == cid][0]


def test_best_case_is_not_demonstrated_never_feasible():
    res, p = synthetic()                                  # margin 80/(30*2)=1.33, static agrees
    rep = g.evaluate_feasibility_gate(res, p)
    assert rep["overall"] == g.NOT_DEMONSTRATED
    assert all(s["status"] == g.NOT_ASSESSED for s in rep["stages"].values())
    assert "feasible" not in rep["overall"].lower() or "not" in rep["overall"].lower()


@pytest.mark.parametrize("mutate", ["nan", "missing_available", "empty_rate"])
def test_nonfinite_or_missing_data_is_unverified(mutate):
    res, p = synthetic()
    fa = res["hardwareModel"]["flightActuator"]
    if mutate == "nan":
        fa["insertTorqueNm"][3, 1] = np.nan
    elif mutate == "missing_available":
        del fa["availableTorqueNm"]
    else:
        res["dataset"]["adaptiveActuatorRate"] = np.array([])
    rep = g.evaluate_feasibility_gate(res, p)
    assert rep["overall"] == g.UNVERIFIED and status(rep, "G1.1") == g.UNVERIFIED


def test_zero_load_cannot_pass():
    res, p = synthetic(margin_scale=0.0)
    rep = g.evaluate_feasibility_gate(res, p)
    assert status(rep, "G1.2") == g.UNVERIFIED and rep["overall"] == g.UNVERIFIED
    assert status(rep, "G1.6") == g.UNVERIFIED            # margin undefined, not a vacuous PASS


def test_failed_margin_is_fail_and_conflicting_static_result_is_flagged_not_preferred():
    res, p = synthetic(margin_scale=2.0, static_margin=1.9)     # flight margin 80/(60*2)=0.67, static says PASS
    rep = g.evaluate_feasibility_gate(res, p)
    assert status(rep, "G1.6") == g.FAIL and status(rep, "G1.7") == g.INCONSISTENT
    assert rep["overall"] == g.FAIL                             # the unfavourable result is kept
    res, p = synthetic(margin_scale=1.0, static_margin=0.5)     # flight passes, static fails: also inconsistent
    assert status(g.evaluate_feasibility_gate(res, p), "G1.7") == g.INCONSISTENT


def test_simultaneity_is_reported_as_by_construction_and_unequal_columns_fail():
    res, p = synthetic()
    assert status(g.evaluate_feasibility_gate(res, p), "G1.4") == g.FINDING
    res["hardwareModel"]["flightActuator"]["insertTorqueNm"][:, 2] *= 1.2
    assert status(g.evaluate_feasibility_gate(res, p), "G1.4") == g.FAIL


def test_travel_outside_envelope_fails():
    res, p = synthetic()
    res["dataset"]["adaptiveAreaRatio"][-1] = 120.0
    assert status(g.evaluate_feasibility_gate(res, p), "G1.3") == g.FAIL


def test_hinge_tie_break_is_flagged():
    res, p = synthetic()
    res["hardwareModel"]["flightActuator"]["selectedHingeOptimization"]["forcePerInsertN"] = 0.0
    assert status(g.evaluate_feasibility_gate(res, p), "G1.10") == g.FINDING


def test_supplied_inputs_need_a_source_and_never_make_the_code_declare_feasibility():
    res, p = synthetic()
    full = {r: {"value": "x", "source": "CAD rev A"} for s in g.STAGES.values() for r in s[4]}
    rep = g.evaluate_feasibility_gate(res, p, mechanical_inputs=full)
    assert all(s["status"] == "INPUTS_PROVIDED_ANALYSIS_NOT_RUN" for s in rep["stages"].values())
    assert rep["overall"] == g.NOT_DEMONSTRATED
    nosrc = {r: {"value": "x", "source": ""} for s in g.STAGES.values() for r in s[4]}
    assert all(s["status"] == g.NOT_ASSESSED for s in g.evaluate_feasibility_gate(res, p, mechanical_inputs=nosrc)["stages"].values())


def test_print_does_not_raise(capsys):
    res, p = synthetic()
    g.print_feasibility_gate(g.evaluate_feasibility_gate(res, p))
    assert "OVERALL" in capsys.readouterr().out


try:
    import rocketcea  # noqa: F401
    HAVE = os.path.exists(next((p for p in (os.path.join(HERE, "mech_capture.json"), os.path.join(HERE, "outputs", "reports", "mech_capture.json"), os.path.join(HERE, "outputs", "data", "mech_capture.json")) if os.path.exists(p)), os.path.join(HERE, "outputs", "reports", "mech_capture.json"))) and os.path.exists(os.path.join(HERE, "nozzle_sim_21_v4_evidence.py"))
except Exception:
    HAVE = False


@pytest.mark.skipif(not HAVE, reason="NOT VERIFIED: External benchmark trace (mech_capture.json / mech_capture.npz) not in repository")
def test_real_run_reproduces_the_traced_findings():
    spec = importlib.util.spec_from_file_location("ns", os.path.join(HERE, "nozzle_sim_21_v4_evidence.py"))
    assert spec is not None and spec.loader is not None
    ns = importlib.util.module_from_spec(spec)
    sys.modules["ns"] = ns
    spec.loader.exec_module(ns)
    p = ns.resolve_design_point(dict(ns.SEA_LEVEL_75KM_PRESET))
    p["motorGrainCount"] = 5
    p.update(burnTime=53.0737768837782, impulse=616749.4404538547)
    ns.configure_nozzle_models(p)
    z = np.load(next((p for p in (os.path.join(HERE, "mech_capture.npz"), os.path.join(HERE, "outputs", "reports", "mech_capture.npz"), os.path.join(HERE, "outputs", "data", "mech_capture.npz")) if os.path.exists(p)), os.path.join(HERE, "outputs", "reports", "mech_capture.npz")))
    with open(next((p for p in (os.path.join(HERE, "mech_capture.json"), os.path.join(HERE, "outputs", "reports", "mech_capture.json"), os.path.join(HERE, "outputs", "data", "mech_capture.json")) if os.path.exists(p)), os.path.join(HERE, "outputs", "reports", "mech_capture.json"))) as _fj:
        j = json.load(_fj)
    fa = {k: v for k, v in j["flightActuator"].items() if not (isinstance(v, dict) and "shape" in v)}
    fa.update(insertTorqueNm=z["torque"], availableTorqueNm=z["avail"], requiredPowerW=z["power"], requiredCurrentA=z["current"])
    hm = dict(j["hardwareModel"])
    hm["flightActuator"] = fa
    res = {"hardwareModel": hm, "dataset": {"adaptiveActuatorRate": z["rate"], "adaptiveAreaRatio": z["ar"]}}
    rep = g.evaluate_feasibility_gate(res, p, ns)
    assert rep["overall"] == g.FAIL
    assert status(rep, "G1.6") == g.FAIL and status(rep, "G1.7") == g.INCONSISTENT and status(rep, "G1.8") == g.FAIL
    assert status(rep, "G1.9") == g.FINDING and status(rep, "G1.10") == g.FINDING
    det = [c["detail"] for c in rep["stage1Checks"] if c["id"] == "G1.8"][0]
    assert "2.75 to 4.06" in det
