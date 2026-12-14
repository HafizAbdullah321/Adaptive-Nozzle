"""Improvement #5 verification tests:
- ASME V&V 20-2009 3-grid trajectory Richardson Extrapolation & GCI on live thrusts
- NASA-STD-7009 stratified Latin Hypercube Sampling (LHS) Monte Carlo UQ
- Live-load coupled multi-disciplinary thermal/structural rigor integration
- Dynamic evidence audit synchronization (D1 consistency without false hardware validation)
- Single-source credibility JSON ledger and synchronized README.md generation
"""

import json

import pytest

import nozzle_sim_21_v4_evidence as ns
import vv_uq_credibility as vuc


@pytest.fixture(scope="module")
def auth_1dof_run():
    p = dict(ns.AUTHORITATIVE_MISSION_PRESET)
    r = ns.compare_nozzles(p, max_iterations=5, force_1dof=True)
    return p, r


def test_asme_vv20_live_trajectory_gci(auth_1dof_run):
    p, r = auth_1dof_run
    gci = vuc.run_live_trajectory_gci_study(r, p, ns_mod=ns)
    assert gci["standard"] == "ASME V&V 20-2009"
    assert gci["verdict"] == "PASS"

    for key in ("fixed", "adaptive"):
        blk = gci[key]
        assert blk["gci_fine_pct"] < 0.20
        assert blk["rel_error_fine_med_pct"] < 0.10
        assert 0.5 <= blk["apparent_order_p"] <= 4.0
        assert abs(blk["richardson_extrapolated_m"] - blk["fine_m"]) / blk["fine_m"] < 0.002

    assert gci["net_apogee_gain"]["gci_fine_pct"] < 0.25


def test_nasa_7009_latin_hypercube_uq_and_determinism(auth_1dof_run):
    p, r = auth_1dof_run
    snap_before = dict(ns.NOZZLE_MODEL)
    uq1 = vuc.run_monte_carlo_uq_study(p, baseline_result=r, n_samples=24, seed=42, ns_mod=ns)
    uq2 = vuc.run_monte_carlo_uq_study(p, baseline_result=r, n_samples=24, seed=42, ns_mod=ns)
    assert ns.NOZZLE_MODEL == snap_before  # Zero global state leak

    # Exact reproducibility across fixed LHS seed
    assert uq1["fixed_apogee_km"] == pytest.approx(uq2["fixed_apogee_km"])
    assert uq1["adaptive_apogee_km"] == pytest.approx(uq2["adaptive_apogee_km"])
    assert uq1["gain_pct"] == pytest.approx(uq2["gain_pct"])

    assert uq1["verdict"] == "PASS"
    assert uq1["prob_adaptive_outperforms_fixed"] == pytest.approx(1.0)
    assert uq1["fixed_apogee_km"]["p05"] < uq1["fixed_apogee_km"]["p50"] < uq1["fixed_apogee_km"]["p95"]
    assert uq1["adaptive_apogee_km"]["p05"] < uq1["adaptive_apogee_km"]["p50"] < uq1["adaptive_apogee_km"]["p95"]
    assert uq1["gain_pct"]["p05"] > 5.0

    hw = uq1["hardware_uq_bounds"]
    assert hw["p95_seal_leak_below_allowable"] is True
    assert hw["p05_torque_margin_above_1"] is True
    assert hw["p95_rail_temp_below_550K"] is True
    assert hw["seal_leak_mean_pct"]["p95"] < 0.10

    var_shares = uq1["variance_contribution_gain_pct"]
    assert len(var_shares) == 8
    assert sum(var_shares.values()) == pytest.approx(100.0, abs=1e-6)


def test_coupled_thermal_structural_rigor_live_loads(auth_1dof_run):
    p, r = auth_1dof_run
    rigor = vuc.evaluate_coupled_thermal_structural_rigor(r, p)
    assert rigor["coupled_source"] == "live_mission_flight_loads"
    assert rigor["overall_verdict"] == "PASS"
    assert rigor["motor_vacuum_thermal"]["verdict"] == "PASS"
    assert rigor["planetary_gearbox_fatigue"]["verdict"] == "PASS"
    assert rigor["ball_screw_life_whirling"]["verdict"] == "PASS"
    assert rigor["combined_3d_stress_tensor"]["verdict"] == "PASS"
    assert rigor["rl10b2_belt_mechanics"]["verdict"] == "PASS"
    assert rigor["physical_seal_ergun"]["verdict"] == "PASS"
    assert rigor["thermal_seal_assessment"]["seal_leakage"]["seal_architecture"] == "rl10_double_finger"
    assert rigor["thermal_spatial_gci"]["convergence_verdict"] == "PASS"


def test_nasa_std_7009_credibility_matrix_and_dynamic_evidence_audit(auth_1dof_run):
    p, r = auth_1dof_run
    cred = vuc.evaluate_full_vv_uq_credibility(r, p, n_uq_samples=16, seed=7, ns_mod=ns)
    mat = cred["nasa_std_7009_matrix"]
    assert len(mat["factors"]) == 8
    # Honest physical validation guard: never claim > Level 1 without test data
    assert mat["physical_validation_level"] == 1
    assert mat["validation_honesty_enforced"] is True
    assert mat["verification_and_rigor_mean_level"] >= 3.0

    # Verify build_evidence_audit dynamically reflects D1 passing vs failing without ever claiming VALIDATED
    val = ns.run_validation_checks(r, p)
    reg = ns.validate_ar_regime_analysis(r, ns.identify_ar_regime_transition(r))
    phys = ns.run_physics_model_audit(r, p)
    ind_ok = (
        ns.run_independent_analytic_checks(r)
        + ns.run_extended_independent_checks(r, p)
        + ns.run_stage1_verification_checks(r, p)
        + ns.audit_actuator_dimensional_consistency(p, r["AR0"], r["ARmax"])
    )
    ea_pass = ns.build_evidence_audit(val, reg, phys, ind_ok)
    act_status = dict(ea_pass["components"])["Adaptive actuator and mechanism"]
    assert act_status.startswith("INTERNALLY CONSISTENT")
    assert not any(st.startswith("VALIDATED") for _, st in ea_pass["components"])
    assert any("below 1,000 km" in c for c in ea_pass["claimsToQualify"])
    assert any("both PASS" in c for c in ea_pass["claimsToQualify"])

    # Verify legacy D1 failing cleanly flips component back to UNVALIDATED
    ind_bad = [c if not c["id"].startswith("D1") else dict(c, passed=False) for c in ind_ok]
    ea_fail = ns.build_evidence_audit(val, reg, phys, ind_bad)
    assert dict(ea_fail["components"])["Adaptive actuator and mechanism (unit-conversion finding D1 flagged)"] == "UNVALIDATED"


def test_single_source_readme_and_ledger_sync(auth_1dof_run, tmp_path):
    p, r = auth_1dof_run
    cred = vuc.evaluate_full_vv_uq_credibility(r, p, n_uq_samples=16, seed=11, ns_mod=ns)
    j_out = tmp_path / "vv_uq_credibility_report.json"
    m_out = tmp_path / "README.md"
    vuc.write_credibility_report_and_sync_readme(r, p, cred, json_path=j_out, readme_path=m_out)

    data = json.loads(j_out.read_text(encoding="utf-8"))
    assert len(data["source_sha256"]) >= 6
    assert data["configuration"]["contour"] == "rao_parabolic"
    assert data["configuration"]["sync_drive"] == "rl10b2_master_belt"
    assert data["configuration"]["seal_architecture"] == "rl10_double_finger"
    assert data["gci_convergence"]["verdict"] == "PASS"
    assert data["stage1_gate"]["overall"] == "NOT_DEMONSTRATED"

    readme_txt = m_out.read_text(encoding="utf-8")
    assert "80% Rao TOP parabolic" in readme_txt
    assert "4.320 kg" in readme_txt
    assert "rl10_double_finger" in readme_txt or "double finger seals" in readme_txt
    assert "Stage-1 Gate = NOT_DEMONSTRATED" in readme_txt
