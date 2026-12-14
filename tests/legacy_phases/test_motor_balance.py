"""Reproducible checks on the independent motor mass-and-impulse balance (motor_balance.py).
The data tests read motor_balance_base.json (written by: python capture_run.py base; python motor_balance.py base) and need no simulation.
The pin test (needs RocketCEA) re-runs the motor DESIGN only, in fresh processes, via lock_probe.py. Run: python -m pytest test_motor_balance.py -q"""
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DATA = next((p for p in (os.path.join(HERE, "motor_balance_base.json"), os.path.join(HERE, "outputs", "reports", "motor_balance_base.json"), os.path.join(HERE, "outputs", "data", "motor_balance_base.json")) if os.path.exists(p)), os.path.join(HERE, "outputs", "reports", "motor_balance_base.json"))
pytestmark = pytest.mark.skipif(not os.path.exists(DATA), reason="motor_balance_base.json not present")


@pytest.fixture(scope="module")
def mb():
    return json.load(open(DATA))


def test_propellant_mass_balance_closes(mb):
    m = mb["mass"]
    assert abs(m["raw_balance_residual_kg"]) / m["sizing_kg"] < 1e-4                      # raw balance, before normalisation
    assert abs(m["independent_vs_code_raw_rel"]) < 5e-4                                    # own ODE vs simulator's raw integral
    assert abs(m["integral_mdot_code_trapezoid_kg"] / m["sizing_kg"] - 1.0) < 1e-6        # normalised mdot integrates to the grain mass
    assert abs(m["integral_mdot_code_simpson_kg"] / m["sizing_kg"] - 1.0) < 1e-5
    assert abs(m["grain_geometry_kg"] / m["sizing_kg"] - 1.0) < 1e-9


def test_independent_ballistics_reproduces_pressure_and_burn_time(mb):
    m = mb["mass"]
    assert m["pc_max_rel_dev_web_burn"] < 1e-4
    assert abs(m["web_burnout_s_independent"] - m["web_burnout_s_code"]) < 1e-3


def test_independent_cea_thrust_closes_impulse(mb):
    for side in ("fixed", "adaptive"):
        r = mb["impulse"][side]
        assert abs(r["closure_rel"]) < 1e-4, (side, r["closure_rel"])
        assert r["max_sample_rel_dev"] < 1e-3
        assert r["n_samples_compared"] > 600


def test_delivered_over_sizing_is_an_identity_of_the_two_isp_values(mb):
    for side in ("fixed", "adaptive"):
        r = mb["impulse"][side]
        assert r["delivered_over_sizing"] == pytest.approx(r["identity_Isp_eff_over_sizing_isp"], rel=1e-12)
        assert r["delivered_over_sizing"] > 1.2        # documents the size of the gap, not a pass/fail target


def test_effective_isp_definition_and_mean_thrust_pitfall(mb):
    f = mb["impulse"]["fixed"]
    assert f["effective_isp_s"] == pytest.approx(f["impulse_code_Ns"] / (mb["mass"]["sizing_kg"] * 9.80665), rel=1e-12)
    # the non-uniform time grid makes the plain sample mean of thrust a wrong 'mean thrust'
    assert abs(f["mean_thrust_sample_mean_N"] / f["mean_thrust_time_weighted_N"] - 1.0) > 0.05


def test_delivered_isp_is_below_ideal_vacuum_and_matches_the_report_after_rescaling(mb):
    ref, rep = mb["reference_ideal"], mb["comparison_with_report"]
    assert mb["impulse"]["fixed"]["effective_isp_s"] < ref["isp_vac_ideal_s"]
    assert mb["impulse"]["fixed"]["effective_isp_s"] < mb["impulse"]["fixed"]["ideal_vacuum_isp_s"]
    assert abs(rep["this_run_isp_fixed_s"] - rep["reported_isp_fixed_s"]) < 0.1
    assert abs(rep["this_run_isp_adaptive_s"] - rep["reported_isp_adaptive_s"]) < 0.2
    assert abs(rep["report_impulse_rescaled_to_this_run_propellant_fixed_Ns"] / mb["impulse"]["fixed"]["impulse_code_Ns"] - 1.0) < 1e-3
    assert abs(rep["report_impulse_rescaled_to_this_run_propellant_adaptive_Ns"] / mb["impulse"]["adaptive"]["impulse_code_Ns"] - 1.0) < 1e-3


try:
    import rocketcea  # noqa: F401
    HAVE_CEA = True
except Exception:
    HAVE_CEA = False


@pytest.mark.skipif(not HAVE_CEA or not os.path.exists(os.path.join(HERE, "nozzle_sim_21_v4_evidence.py")), reason="needs RocketCEA and the evidence file")
@pytest.mark.parametrize("mode", ["seed_first", "derived_first"])
def test_pinned_grain_count_is_independent_of_call_order(mode):
    out = subprocess.run([sys.executable, os.path.join(HERE, "lock_probe.py"), os.path.join(HERE, "nozzle_sim_21_v4_evidence.py"), mode, "5"],
                         capture_output=True, text=True, timeout=240).stdout
    rec = json.loads([line for line in out.splitlines() if line.startswith("{")][-1])
    assert rec["N"] == 5


def test_reported_impulses_reproduce_with_five_grains_and_not_with_seven():
    """Stored result of repro_report.py (needs a simulation run to regenerate): the report's impulses match N=5 to 0.01%; N=7 is the earlier audit's 0.29% off case."""
    path = next((p for p in (os.path.join(HERE, "report_reproduction.json"), os.path.join(HERE, "outputs", "reports", "report_reproduction.json"), os.path.join(HERE, "outputs", "data", "report_reproduction.json")) if os.path.exists(p)), os.path.join(HERE, "outputs", "reports", "report_reproduction.json"))
    if not os.path.exists(path):
        pytest.skip("report_reproduction.json not present")
    with open(path) as _fp:
        d = json.load(_fp)
    rep = d["report"]
    n5 = [r for r in d["runs"] if r["N"] == 5][0]
    n7 = [r for r in d["runs"] if r["N"] == 7][0]
    assert abs(n5["impulseFixed"] / rep["impulseFixedNs"] - 1.0) < 2e-4 and abs(n5["impulseAdaptive"] / rep["impulseAdaptiveNs"] - 1.0) < 2e-4
    assert abs(n7["impulseFixed"] / rep["impulseFixedNs"] - 1.0) > 2e-3
    assert n7["burnoutAltKm"] > 90.0 > n5["burnoutAltKm"] > 79.0     # grain count alone moves powered burnout from about 81 km to about 92 km
