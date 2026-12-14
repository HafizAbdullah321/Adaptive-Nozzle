"""Phase 2 regression tests: configurable divergence, two-phase-flow, and combustion-efficiency parameters.

Design requirements:
  1. All three factors default to 1.0 → baseline is NUMERICALLY UNCHANGED (1e-12).
  2. Each factor is applied EXACTLY ONCE (no double-counting).
  3. Physical meaning documented; factors are independent and multiplicative.
  4. configure_motor_model() accepts the public parameter names; MOTOR_MODEL stores the internal names.
"""
import json
import math
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, _ROOT)
import nozzle_sim_21_v4_evidence as ns

PASS = True

def check(name, cond, detail=""):
    global PASS
    s = "PASS" if cond else "FAIL"
    if not cond:
        PASS = False
    print("  [" + s + "] " + name + (": " + str(detail) if detail else ""))
    assert cond, f"{name}: {detail}"


def test_phase2_motor_losses():
    global PASS
    PASS = True
    print("=== Phase 2 Regression Tests ===")
    print("Physical definitions:")
    print("  eta_div  : nozzle divergence-angle correction  = (1+cos theta)/2 for a conical nozzle")
    print("  eta_tp   : two-phase-flow momentum loss from condensed alumina particles")
    print("  eta_c    : combustion efficiency = actual c* / theoretical c*")
    print()

    # --- Setup ---
    p = ns.resolve_design_point(dict(ns.SEA_LEVEL_75KM_PRESET))
    ns.configure_motor_model(p)

    # Load baseline from pre-Phase1 file (stored before any loss factor existed)
    base_path = next((p for p in (os.path.join(_ROOT, "motor_baseline_pre_phase1.json"), os.path.join(_ROOT, "outputs", "reports", "motor_baseline_pre_phase1.json")) if os.path.exists(p)), os.path.join(_ROOT, "outputs", "reports", "motor_baseline_pre_phase1.json"))
    base_seed = json.load(open(base_path))["unpinned_seed"]


    # ─── T1: Default factors = 1.0, baseline unchanged ───────────────────────────
    print("T1: Defaults = 1.0, baseline numerically unchanged (rel_tol=1e-12)")
    ns.configure_motor_model(p)
    tc = ns.build_thrust_curve(p["impulse"], p["burnTime"])

    check("MOTOR_MODEL divergence_loss default = 1.0", ns.MOTOR_MODEL.get("divergence_loss") == 1.0,
          ns.MOTOR_MODEL.get("divergence_loss"))
    check("MOTOR_MODEL two_phase_flow_loss default = 1.0", ns.MOTOR_MODEL.get("two_phase_flow_loss") == 1.0,
          ns.MOTOR_MODEL.get("two_phase_flow_loss"))
    check("MOTOR_MODEL combustion_efficiency default = 1.0", ns.MOTOR_MODEL.get("combustion_efficiency") == 1.0,
          ns.MOTOR_MODEL.get("combustion_efficiency"))
    check("eta_combined = 1.0", tc["eta_combined"] == 1.0, tc["eta_combined"])
    check("Ve_sizing == Ve_eff (all defaults)", math.isclose(tc["Ve_sizing_ms"], tc["Ve_eff_ms"], rel_tol=1e-15))
    check("Fref matches pre-phase1 baseline (1e-12)",
          math.isclose(tc["Fref"], base_seed["Fref"], rel_tol=1e-12),
          str(tc["Fref"]) + " vs " + str(base_seed["Fref"]))
    check("mOutRawKg matches pre-phase1 baseline (1e-12)",
          math.isclose(tc["mOutRawKg"], base_seed["mOutRawKg"], rel_tol=1e-12),
          str(tc["mOutRawKg"]) + " vs " + str(base_seed["mOutRawKg"]))

    F_ref_default = tc["Fref"]


    # ─── T2: Divergence loss applied exactly once ────────────────────────────────
    print("\nT2: nozzleDivergenceLoss applied exactly once")
    for eta in (1.0, 0.98, 0.95, 0.90):
        p2 = dict(p)
        p2["nozzleDivergenceLoss"] = eta
        ns.configure_motor_model(p2)
        tc2 = ns.build_thrust_curve(p["impulse"], p["burnTime"])
        ratio = tc2["Fref"] / F_ref_default
        # The ratio must equal eta exactly (applied once → linear scaling of F)
        check("nozzleDivergenceLoss=" + str(eta) + " Fref scales by " + str(eta),
              math.isclose(ratio, eta, rel_tol=1e-10),
              "actual ratio " + str(ratio))
        check("eta_divergence field = " + str(eta), tc2["eta_divergence"] == eta)
        check("eta_combined field = " + str(eta) + " (tp=1, c=1)",
              math.isclose(tc2["eta_combined"], eta, rel_tol=1e-15))


    # ─── T3: Two-phase-flow loss applied exactly once ────────────────────────────
    print("\nT3: twoPhaseFlowLoss applied exactly once")
    ns.configure_motor_model(p)          # reset
    for eta in (1.0, 0.97, 0.93):
        p3 = dict(p)
        p3["twoPhaseFlowLoss"] = eta
        ns.configure_motor_model(p3)
        tc3 = ns.build_thrust_curve(p["impulse"], p["burnTime"])
        ratio = tc3["Fref"] / F_ref_default
        check("twoPhaseFlowLoss=" + str(eta) + " Fref scales by " + str(eta),
              math.isclose(ratio, eta, rel_tol=1e-10), "actual ratio " + str(ratio))
        check("eta_two_phase field = " + str(eta), tc3["eta_two_phase"] == eta)


    # ─── T4: Combustion efficiency applied exactly once ──────────────────────────
    print("\nT4: combustionEfficiency applied exactly once")
    ns.configure_motor_model(p)          # reset
    for eta in (1.0, 0.96, 0.90):
        p4 = dict(p)
        p4["combustionEfficiency"] = eta
        ns.configure_motor_model(p4)
        tc4 = ns.build_thrust_curve(p["impulse"], p["burnTime"])
        ratio = tc4["Fref"] / F_ref_default
        check("combustionEfficiency=" + str(eta) + " Fref scales by " + str(eta),
              math.isclose(ratio, eta, rel_tol=1e-10), "actual ratio " + str(ratio))
        check("eta_combustion field = " + str(eta), tc4["eta_combustion"] == eta)


    # ─── T5: Combined (multiplicative, independent) ──────────────────────────────
    print("\nT5: All three factors combined are multiplicative and independent")
    combos = [
        (0.98, 0.97, 0.96),   # realistic rough estimate
        (1.0, 1.0, 1.0),      # identity (redundant but confirms multiplicativity formula)
        (0.95, 0.93, 0.90),   # aggressive derating
    ]
    for eta_d, eta_tp, eta_c in combos:
        p5 = dict(p)
        p5["nozzleDivergenceLoss"] = eta_d
        p5["twoPhaseFlowLoss"] = eta_tp
        p5["combustionEfficiency"] = eta_c
        ns.configure_motor_model(p5)
        tc5 = ns.build_thrust_curve(p["impulse"], p["burnTime"])
        expected_combined = eta_d * eta_tp * eta_c
        ratio = tc5["Fref"] / F_ref_default
        check("eta_div=" + str(eta_d) + " eta_tp=" + str(eta_tp) + " eta_c=" + str(eta_c) +
              " combined=" + str(round(expected_combined, 6)),
              math.isclose(ratio, expected_combined, rel_tol=1e-10),
              "ratio " + str(ratio) + " vs expected " + str(expected_combined))
        check("  eta_combined field equals product",
              math.isclose(tc5["eta_combined"], expected_combined, rel_tol=1e-15))


    # ─── T6: Propellant mass is NOT affected by eta factors ──────────────────────
    print("\nT6: Propellant mass is unchanged by loss factors (sizing budget unaffected)")
    ns.configure_motor_model(p)
    tc_base = ns.build_thrust_curve(p["impulse"], p["burnTime"])
    m_base = tc_base["mOutRawKg"]

    p6 = dict(p)
    p6["nozzleDivergenceLoss"] = 0.90
    p6["twoPhaseFlowLoss"] = 0.93
    p6["combustionEfficiency"] = 0.95
    ns.configure_motor_model(p6)
    tc6 = ns.build_thrust_curve(p["impulse"], p["burnTime"])
    check("mOutRawKg unchanged by loss factors (1e-12)",
          math.isclose(tc6["mOutRawKg"], m_base, rel_tol=1e-12),
          str(tc6["mOutRawKg"]) + " vs " + str(m_base))
    check("Ve_sizing unchanged by loss factors",
          math.isclose(tc6["Ve_sizing_ms"], tc_base["Ve_sizing_ms"], rel_tol=1e-15))


    # ─── T7: Phase 1 order-independence still holds ──────────────────────────────
    print("\nT7: Phase 1 order-independence preserved after Phase 2 changes")
    ns.configure_motor_model(p)
    dA_1 = ns.bates_design(622406.8 / (230.0 * ns.G0), 53.544)
    dB_1 = ns.bates_design(700000.0 / (230.0 * ns.G0), 60.0)
    dB_2 = ns.bates_design(700000.0 / (230.0 * ns.G0), 60.0)
    dA_2 = ns.bates_design(622406.8 / (230.0 * ns.G0), 53.544)
    check("Motor A N=7 regardless of evaluation order",
          dA_1["N"] == dA_2["N"] == 7, str(dA_1["N"]) + " vs " + str(dA_2["N"]))
    check("Motor B N=8 regardless of evaluation order",
          dB_1["N"] == dB_2["N"] == 8, str(dB_1["N"]) + " vs " + str(dB_2["N"]))

    # Reset motor model to defaults
    ns.configure_motor_model(p)

    print()
    if PASS:
        print("=== ALL Phase 2 Tests PASSED ===")
    else:
        print("=== SOME Phase 2 Tests FAILED ===")
        raise AssertionError("Some Phase 2 tests failed")

if __name__ == "__main__":
    test_phase2_motor_losses()

