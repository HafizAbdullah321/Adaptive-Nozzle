"""Tests for the CORRECTED actuator mode (actuator_feasibility_corrected.py). Needs the evidence file, RocketCEA, and the unmodified
actuator_feasibility.py next to this file. The stored-result tests read corrected_comparison.json (regenerate with corrected_comparison.py, about 2 minutes)."""
import importlib.util
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, HERE)
try:
    import rocketcea  # noqa: F401
except Exception:
    pytest.skip("needs RocketCEA", allow_module_level=True)
import actuator_feasibility as legacy
import actuator_feasibility_corrected as corr

_spec = importlib.util.spec_from_file_location("ns", os.path.join(HERE, "nozzle_sim_21_v4_evidence.py"))
assert _spec is not None and _spec.loader is not None
ns = importlib.util.module_from_spec(_spec)
sys.modules["ns"] = ns
_spec.loader.exec_module(ns)


@pytest.fixture(scope="module")
def p():
    q = ns.resolve_design_point(dict(ns.SEA_LEVEL_75KM_PRESET))
    q["motorGrainCount"] = 5
    q.update(burnTime=53.0737768837782, impulse=616749.4404538547)
    ns.configure_nozzle_models(q)
    return q


class NoThermoSim:
    """The real simulation module with the CEA table hidden, so both actuator modules use the same fixed-gamma gas state."""
    def __getattr__(self, name):
        return None if name == "THERMO" else getattr(ns, name)


def _run(mod, params, sim, rpm=None, fixed_lever=True):
    q = dict(params)
    if rpm is not None:
        q["actuatorMaxSpeedRpm"] = rpm
    if fixed_lever:      # the static model's convention: half the FULL stroke, a mechanism dimension
        q["insertLeverArmM"] = ns.compute_three_insert_geometry(params, params["AR0"], params["ARmax"])["slantStrokeM"] / 2.0
    n = 400
    t = np.linspace(0.0, 40.0, n)
    at, ar0, armax = q["At"], q["AR0"], q["ARmax"]
    target = ar0 * at + (armax - ar0) * at * np.clip(t / 30.0, 0.0, 1.0)
    pc = np.full(n, 100e5)
    pc[0] = 0.0
    amb = np.full(n, 0.3e5)
    return mod.apply_actuator_dynamics_with_mechanism(sim, q, t, target, ar0 * at, ar0 * at, armax * at, q["tau"], 0.02, amb, pc, ar0, armax)


def test_corrected_conversion_equals_the_derivative_of_the_models_own_stroke_map(p):
    for ar in (20.0, 40.0, 60.0, 80.0, 100.0):
        h = 1e-4 * ar
        def s(a):
            return ns.compute_three_insert_geometry(p, p["AR0"], a)["slantStrokeM"]
        numeric = p["At"] * 2 * h / (s(ar + h) - s(ar - h))
        g = ns.compute_three_insert_geometry(p, p["AR0"], ar)
        assert corr._dae_ds(g, ar) == pytest.approx(numeric, rel=2e-3)
        assert g["totalPanelAreaM2"] / g["slantStrokeM"] > 2.5 * corr._dae_ds(g, ar)       # the uploaded factor


def test_with_the_same_gas_state_only_rate_and_power_change(p):
    sim = NoThermoSim()
    a, b = _run(legacy, p, sim), _run(corr, p, sim)
    assert np.allclose(a["insertTorqueNm"], b["insertTorqueNm"], rtol=1e-12)               # torque path untouched by the conversion fixes
    ratio = float(np.max(b["requiredPowerW"]) / np.max(a["requiredPowerW"]))
    assert 2.5 < ratio < 4.2                                                                 # power scales with the corrected stroke rate


def test_corrected_rate_limit_responds_to_shaft_speed_and_legacy_does_not(p):
    sim = NoThermoSim()
    slow_legacy = _run(legacy, p, sim, rpm=1.0)
    slow_corr = _run(corr, p, sim, rpm=1.0)
    assert not np.any(slow_legacy["hardwareRateSaturated"])          # rad/s x (m^2 per m) never binds, even at 1 rpm
    assert np.any(slow_corr["hardwareRateSaturated"])                # stroke rate = shaft rate x lever / reduction does


def test_default_instantaneous_lever_makes_the_corrected_rate_limit_bind_spuriously_at_small_stroke(p):
    """The code's default lever arm is half the CURRENT stroke, which tends to zero as the insert starts to deploy; in the corrected rate limit
    (shaft speed x lever / reduction) that makes the limit vanish early. A fixed lever (a mechanism dimension) removes the artifact."""
    sim = NoThermoSim()
    assert np.mean(_run(corr, p, sim, fixed_lever=False)["rateSaturated"]) > 0.05
    assert np.mean(_run(corr, p, sim, fixed_lever=True)["rateSaturated"]) == 0.0


def test_thrust_model_gas_state_raises_the_load_when_thermo_is_available(p):
    a, b = _run(corr, p, NoThermoSim()), _run(corr, p, ns)
    assert np.max(b["insertTorqueNm"]) > 1.1 * np.max(a["insertTorqueNm"])


RES = next((p for p in (os.path.join(HERE, "corrected_comparison.json"), os.path.join(HERE, "outputs", "reports", "corrected_comparison.json"), os.path.join(HERE, "outputs", "data", "corrected_comparison.json")) if os.path.exists(p)), os.path.join(HERE, "outputs", "reports", "corrected_comparison.json"))


@pytest.mark.skipif(not os.path.exists(RES), reason="corrected_comparison.json not present")
def test_stored_results_legacy_unchanged_and_corrected_worse_but_gain_similar():
    with open(RES) as _fr:
        d = json.load(_fr)
    L, C = d["legacy"], d["corrected"]
    assert L["impulseFixed"] == pytest.approx(826960.4604809567, rel=1e-12) and L["impulseAdaptive"] == pytest.approx(866645.6315973137, rel=1e-12)
    assert L["apogeeFixedKm"] == pytest.approx(1184.9652717, rel=1e-9)
    assert C["torqueMargin"] < L["torqueMargin"] < 1.0 and C["peakPowerW"] > 3.0 * L["peakPowerW"]
    F = d["corrected_fixed_lever"]
    assert L["areaRateSatFrac"] == 0.0 and C["areaRateSatFrac"] > 0.05 and F["areaRateSatFrac"] == 0.0       # the 9% is the lever artifact
    assert abs(C["gainPct"] - L["gainPct"]) < 0.1 and abs(F["gainPct"] - L["gainPct"]) < 0.1
    assert C["gateOverall"] == F["gateOverall"] == "FAIL" and F["staticMargin"] == L["staticMargin"]            # static model still contradicts the flight model
