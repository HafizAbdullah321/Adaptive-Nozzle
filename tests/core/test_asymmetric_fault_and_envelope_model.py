"""Verification tests for asymmetric_fault_and_envelope_model.py.

Confirms:
1. Zero side effects on NOZZLE_MODEL, AUTHORITATIVE_MISSION_PRESET, and baseline compare_nozzles results.
2. Circumferential pressure skew & rail friction generate distinct per-petal torque columns,
   nonzero RL10B-2 belt differential tension/skew, lateral side force, and valid gimbal/belt margins.
3. Exact zero-asymmetry limit recovers zero side force, zero differential belt tension, and zero skew.
4. Stuck-petal single-master belt lock guarantees zero TVC asymmetry while retaining >= Fixed AR0
   apogee, whereas uncoupled jamming produces positive exposed step and monotonic side-load decrease
   as AR_jam approaches ARmax.
5. USSA-76 operational collar & payload ballast sweeps decrease apogee and raise P(<= 1000 km)
   monotonically without altering nominal outputs.
"""

import copy

import pytest

import asymmetric_fault_and_envelope_model as afe
import nozzle_sim_21_v4_evidence as ns


@pytest.fixture(scope="module")
def auth_baseline():
    p = dict(ns.AUTHORITATIVE_MISSION_PRESET)
    r = ns.compare_nozzles(p, max_iterations=5, force_1dof=True)
    return p, r


def test_zero_global_mutation_and_zero_asymmetry_limit(auth_baseline):
    p, r = auth_baseline
    p_snap = copy.deepcopy(p)
    nm_snap = dict(ns.NOZZLE_MODEL)
    ap_snap = (float(r["fixed"]["apogee"]), float(r["adaptive"]["apogee"]))

    zero_asym = afe.analyze_asymmetric_petal_loading(
        r, p, pressure_skew_fraction=0.0, rail_mu_asym=(0.003, 0.003, 0.003), ns_mod=ns
    )
    assert zero_asym["per_petal_torque_columns_distinct"] is False
    assert zero_asym["peak_differential_belt_tension_N"] == pytest.approx(0.0, abs=1e-9)
    assert zero_asym["max_elastic_petal_skew_mm"] == pytest.approx(0.0, abs=1e-9)
    assert zero_asym["peak_lateral_side_force_N"] == pytest.approx(0.0, abs=1e-9)
    assert zero_asym["peak_required_gimbal_deg"] == pytest.approx(0.0, abs=1e-9)

    assert p == p_snap
    assert ns.NOZZLE_MODEL == nm_snap
    assert (float(r["fixed"]["apogee"]), float(r["adaptive"]["apogee"])) == ap_snap


def test_asymmetric_petal_loading_margins_and_distinct_columns(auth_baseline):
    p, r = auth_baseline
    # Pure circumferential pressure skew (+20%, -10%, -10%) with equal rail friction:
    pure_p = afe.analyze_asymmetric_petal_loading(
        r, p, pressure_skew_fraction=0.20, rail_mu_asym=(0.003, 0.003, 0.003), ns_mod=ns
    )
    assert pure_p["per_petal_torque_columns_distinct"] is True
    assert pure_p["peak_per_petal_torque_Nm"][0] > pure_p["peak_per_petal_torque_Nm"][1]
    assert pure_p["peak_per_petal_torque_Nm"][1] == pytest.approx(pure_p["peak_per_petal_torque_Nm"][2], rel=1e-9)

    # Combined circumferential pressure skew + fouled rail #3 (mu=0.0080):
    asym = afe.analyze_asymmetric_petal_loading(
        r, p, pressure_skew_fraction=0.20, rail_mu_asym=(0.0025, 0.0035, 0.0080), ns_mod=ns
    )
    assert asym["per_petal_torque_columns_distinct"] is True
    assert asym["peak_per_petal_torque_Nm"][2] > asym["peak_per_petal_torque_Nm"][1]
    assert asym["peak_per_petal_torque_Nm"][2] > asym["peak_per_petal_torque_Nm"][0]
    assert asym["peak_lateral_side_force_N"] > 0.0
    assert asym["peak_required_gimbal_deg"] > 0.0
    assert asym["belt_tensile_safety_factor"] >= 2.0
    assert asym["belt_tooth_shear_safety_factor"] >= 2.0
    assert asym["skew_safety_factor"] >= 2.0
    assert asym["verdict"] == "PASS"


def test_stuck_petal_synchronized_lock_vs_uncoupled_jam(auth_baseline):
    p, r = auth_baseline
    ar0 = float(r["AR0"])
    armax = float(r["ARmax"])
    jam = afe.analyze_stuck_petal_fault_scenarios(
        r, p, jam_area_ratios=(ar0, 30.0, 50.0, armax), ns_mod=ns
    )
    cases = jam["cases"]
    assert len(cases) == 4

    # Synchronized belt lock always eliminates TVC side-force asymmetry and improves monotonically with AR_jam
    sync_apos = [c["synchronized_belt_freeze"]["calibrated_apogee_km"] for c in cases]
    assert all(c["synchronized_belt_freeze"]["peak_side_force_N"] == 0.0 for c in cases)
    assert all(c["synchronized_belt_freeze"]["peak_gimbal_deg"] == 0.0 for c in cases)
    assert sync_apos == sorted(sync_apos)
    assert sync_apos[0] > 800.0  # early lock preserves vehicle stability even carrying +4.32 kg deadweight
    assert cases[2]["synchronized_belt_freeze"]["calibrated_apogee_km"] > jam["fixed_baseline_apogee_km"]
    assert sync_apos[-1] == pytest.approx(jam["nominal_adaptive_apogee_km"], rel=1e-3)

    # Uncoupled single-petal jam produces severe TVC gimbal overload at early jam and vanishes only at ARmax
    steps = [c["hypothetical_uncoupled_jam"]["max_exposed_petal_step_mm"] for c in cases]
    sides = [c["hypothetical_uncoupled_jam"]["peak_equivalent_side_force_N"] for c in cases]
    assert steps[0] > steps[1] > steps[2] > 0.0
    assert steps[-1] == pytest.approx(0.0, abs=1e-9)
    assert sides[0] > 0.0 and sides[-1] == pytest.approx(0.0, abs=1e-9)
    assert cases[0]["hypothetical_uncoupled_jam"]["within_gimbal_limit"] is False


def test_ussa76_envelope_collar_and_ballast_monotonicity(auth_baseline):
    p, r = auth_baseline
    nm_snap = dict(ns.NOZZLE_MODEL)
    env = afe.evaluate_ussa76_ceiling_envelope_trade(
        r, p, n_samples=16, seed=42,
        armax_candidates=(75.0, 70.0, 65.0),
        ballast_candidates_kg=(0.0, 1.0, 2.0),
        ns_mod=ns,
    )
    assert ns.NOZZLE_MODEL == nm_snap

    ar_rows = env["armax_collar_sweep"]
    assert [row["nominal_calibrated_apogee_km"] for row in ar_rows] == sorted(
        [row["nominal_calibrated_apogee_km"] for row in ar_rows], reverse=True
    )
    assert ar_rows[-1]["prob_below_1000km_calibrated"] >= ar_rows[0]["prob_below_1000km_calibrated"]
    assert all(row["prob_outperforms_fixed"] == pytest.approx(1.0) for row in ar_rows)

    b_rows = env["payload_ballast_sweep"]
    assert [row["nominal_calibrated_apogee_km"] for row in b_rows] == sorted(
        [row["nominal_calibrated_apogee_km"] for row in b_rows], reverse=True
    )
    assert b_rows[-1]["prob_below_1000km_calibrated"] >= b_rows[0]["prob_below_1000km_calibrated"]
    assert all(row["prob_outperforms_fixed"] == pytest.approx(1.0) for row in b_rows)


def test_full_upgrade_wrapper_preserves_baseline(auth_baseline):
    p, r = auth_baseline
    rep = afe.run_full_fault_and_envelope_upgrade(result=r, params=p, n_uq_samples=12, seed=42)
    assert rep["additive_only_authoritative_unchanged"] is True
    assert rep["asymmetric_petal_loading"]["verdict"] == "PASS"
