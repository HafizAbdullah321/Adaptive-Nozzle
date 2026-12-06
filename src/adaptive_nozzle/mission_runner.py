"""Top-level mission orchestrator (run_full_mission)."""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning, module="rocketpy")

import math
import os
import sys
import random
import csv as csv_module
from dataclasses import dataclass
from numbers import Real
from typing import Optional

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

try:
    import primary_mission_config as pmc
except ImportError:
    pmc = None

from adaptive_nozzle.reporting.plots import (
    render_all_plots,
    render_ar_regime_plots,
)
from adaptive_nozzle.simulation.atmosphere_and_flight import (
    mission_altitude_report,
    print_mission_altitude_checkpoint,
)
from adaptive_nozzle.simulation.motor_and_drag import configure_motor_model
from adaptive_nozzle.simulation.nozzle_physics import (
    NOZZLE_MODEL,
    configure_nozzle_models,
)
from adaptive_nozzle.simulation.picard_solver import compare_nozzles
from adaptive_nozzle.simulation.thermo_and_flow_core import (
    _facade_module,
    configure_thermo,
)
from adaptive_nozzle.subsystems.hardware_and_presets import (
    SEA_LEVEL_75KM_PRESET,
    resolve_design_point,
)
from adaptive_nozzle.verification.design_chains_and_sweeps import (
    parameter_sweep,
    run_ml_surrogate,
)
from adaptive_nozzle.verification.diagnostics_and_metrics import (
    audit_separation_thrust,
    compute_impulse_reconciliation,
    compute_motor_balance,
    compute_regime_window_statistics,
    hardware_mass_accounting,
    identify_ar_regime_transition,
    investigate_pe_pa_minimum,
    print_ar_regime_analysis,
    print_constraint_hierarchy,
    print_hardware_mass_accounting,
    print_impulse_reconciliation,
    print_motor_balance,
    print_pe_pa_investigation,
    print_separation_audit,
    run_pressure_matching_diagnostics,
    validate_ar_regime_analysis,
)
from adaptive_nozzle.verification.validation_and_audits import (
    audit_actuator_dimensional_consistency,
    build_evidence_audit,
    print_controlled_experiment,
    print_evidence_audit,
    print_model_backend_comparison,
    print_motor_provenance,
    print_validation_summary,
    run_extended_independent_checks,
    run_fixed_armax_controlled_experiment,
    run_independent_analytic_checks,
    run_model_backend_comparison,
    run_physics_model_audit,
    run_reproducibility_check,
    run_stage1_verification_checks,
    run_validation_checks,
    write_provenance_manifest,
)



def run_full_mission(params: Optional[dict] = None, out_prefix: str = "stage_sep_mission",
                      max_iterations: int = 10, do_sweep: bool = True, do_ml: bool = True,
                      ml_n_samples: int = 60) -> dict:
    params = resolve_design_point(params or SEA_LEVEL_75KM_PRESET)
    configure_nozzle_models(params)
    configure_motor_model(params)
    configure_thermo(params)

    print("=========================================================================")
    print("AR75 MISSION: ADAPTIVE NOZZLE TRAJECTORY SIMULATION")
    print("=========================================================================")
    print(f"Dry mass:                  {params['dryMass']:.1f} kg")
    print(f"Impulse (sea-level sizing):{params['impulse']:.0f} N*s")
    print(f"Burn time:                 {params['burnTime']:.2f} s")
    print(f"Throat area:               {params['At'] * 1e4:.2f} cm^2")
    print(f"AR0 (liftoff, derived):    {params['AR0']:.2f}")
    print(f"ARmax (vacuum limit):      {params['ARmax']:.2f}")
    print(f"Skirt half-angle:          {params['skirtHalfAngleDeg']:.1f} deg")
    print(f"Actuator response (tau):   {params['tau'] * 1000:.1f} ms")
    print(f"Max expansion rate:        {params['maxRate']:.1f} /s")
    _tgt_alt = params.get("targetBurnoutAltitude")
    _tgt_str = f"{_tgt_alt / 1000:.1f} km" if _tgt_alt is not None else "fixed duration (no auto-sizing)"
    print(f"Target mission altitude:   {_tgt_str}")
    print(f"Picard max iterations:     {max_iterations}")
    print("-------------------------------------------------------------------------")

    # 1. Picard-coupled comparison
    result = compare_nozzles(params, max_iterations=max_iterations)
    fixed_apogee = result['fixed']['apogee']
    adaptive_apogee = result['adaptive']['apogee']
    gain_abs = adaptive_apogee - fixed_apogee
    gain_pct = 100.0 * gain_abs / fixed_apogee if fixed_apogee else float('nan')
    outperformed = gain_abs > 0.0
    as_configured_kpis = dict(result.get('kpis', {}))

    # 2. Validation checks
    validation = run_validation_checks(result, params)

    # 3. Mission altitude report
    mission = mission_altitude_report(result, params)
    print_mission_altitude_checkpoint(mission)

    # 4. Pressure matching diagnostics
    pressures = run_pressure_matching_diagnostics(result, params)

    # 5. Plotting
    plot_paths = render_all_plots(result, params, out_prefix=out_prefix)

    # 6. Parameter sweep
    sweep_result = None
    sweep_optimized_kpis = None
    if do_sweep:
        sweep_result = parameter_sweep(params, coupling_max_iterations=max_iterations)
        if sweep_result and sweep_result.get('bestCandidate'):
            sweep_optimized_kpis = sweep_result['bestCandidate']

    # 7. Machine learning surrogate
    ml_result = None
    if do_ml:
        ml_result = run_ml_surrogate(params, n_samples=ml_n_samples, coupling_max_iterations=max_iterations)

    # 8. Hardware mass accounting
    hw_mass = hardware_mass_accounting(result, params)
    print_hardware_mass_accounting(hw_mass)

    # 9. Area ratio limits
    arl = {'AR0': float(params['AR0']), 'ARmax': float(params['ARmax']), 'ratio': float(params['ARmax'] / params['AR0'])}

    # 10. Lookahead penalty check
    if NOZZLE_MODEL.get('controlLookahead', True):
        try:
            p_nl = dict(params)
            p_nl['controlLookahead'] = False
            res_nl = compare_nozzles(p_nl, max_iterations=max_iterations)
            _gain_nl = res_nl['adaptive']['apogee'] - res_nl['fixed']['apogee']
            _gain_nl_pct = 100.0 * _gain_nl / res_nl['fixed']['apogee'] if res_nl['fixed']['apogee'] else float('nan')
            print(f"    Instantaneous-rule gain (controlLookahead=False) = {_gain_nl_pct:+.3f}% "
                  f"vs. lookahead-penalized gain (as configured) = {gain_pct:+.3f}% "
                  f"-- the lookahead penalty costs {gain_pct - _gain_nl_pct:+.3f} percentage points of apogee gain "
                  f"here, in exchange for retracting the bell (less carried dead weight risk) late in the burn.")
        except Exception as _e:
            print(f"    Instantaneous-rule re-run skipped (error: {_e}).")

    # ---------- Phase 15: Adaptive Nozzle Operating-Regime Analysis ----------
    regime = identify_ar_regime_transition(result)
    regime_stats = compute_regime_window_statistics(result, regime)
    regime_valid = validate_ar_regime_analysis(result, regime)
    regime_plots = []
    try:
        regime_plots = render_ar_regime_plots(result, regime, regime_stats, out_prefix=f"{out_prefix}_phase15")
        plot_paths.extend(regime_plots)
    except Exception as _e:
        print(f"[Phase 15 plots skipped: {_e}]")
    print_ar_regime_analysis(regime, regime_stats, result=result)

    # ---- v20 audit reporting (read-only on the converged result) ----
    print_constraint_hierarchy(result, params)
    impulse_rec = compute_impulse_reconciliation(result, params)
    physics_audit = run_physics_model_audit(result, params, impulse_rec)
    print_validation_summary(validation, regime_valid, physics_audit, params, result)

    # v4-evidence: classify every check by evidence type and run the NEW independent checks (separate from the suite above)
    independent_checks = []
    for _fn, _args in ((run_independent_analytic_checks, (result,)), (run_extended_independent_checks, (result, params)),
                       (run_stage1_verification_checks, (result, params)),
                       (audit_actuator_dimensional_consistency, (params, result["AR0"], result["ARmax"]))):
        try:
            independent_checks.extend(_fn(*_args))
        except Exception as _e:   # a failure here must be visible, never silent
            independent_checks.append({"id": _fn.__name__, "name": f"{_fn.__name__} executed", "passed": False,
                                       "detail": f"{type(_e).__name__}: {_e}", "class": "ANA", "origin": "NEW_INDEPENDENT"})
    evidence_audit = build_evidence_audit(validation, regime_valid, physics_audit, independent_checks)
    print_evidence_audit(evidence_audit)
    print_motor_provenance(params)
    try:   # mechanical feasibility gate (separate module; reporting only; can never return 'feasible')
        from adaptive_feasibility_gate import evaluate_feasibility_gate, print_feasibility_gate
        _gate = evaluate_feasibility_gate(result, params, _facade_module(), params.get("mechanicalInputs"))
        print_feasibility_gate(_gate)
        evidence_audit["feasibilityGate"] = _gate
    except ImportError:
        print("    [14d feasibility gate not run: adaptive_feasibility_gate.py not found next to the simulation]")
    except Exception as _e:
        print(f"    [14d feasibility gate FAILED visibly: {type(_e).__name__}: {_e}]")
    try:
        write_provenance_manifest(params, f"{out_prefix}_provenance.json")
    except Exception as _e:
        print(f"    [provenance manifest write FAILED: {type(_e).__name__}: {_e}]")

    # 23. Controlled experiment (separate from the primary results; same backend and mass accounting)
    ctrl_exp = run_fixed_armax_controlled_experiment(params, max_iterations=max_iterations, nominal_result=result)
    print_controlled_experiment(ctrl_exp)

    # 24. backend comparison (reuses the nominal RocketPy result)
    backend_comp = run_model_backend_comparison(params, max_iterations=max_iterations, nominal_result=result)
    print_model_backend_comparison(backend_comp)

    # 25. impulse reconciliation
    print_impulse_reconciliation(impulse_rec)
    print_motor_balance(compute_motor_balance(result, params))

    # 26. Pe/Pa minimum
    pe_pa_inv = investigate_pe_pa_minimum(result)
    print_pe_pa_investigation(pe_pa_inv)

    # 27. reproducibility
    repro = run_reproducibility_check(params, max_iterations=max_iterations)
    _dev_str = f"{repro['maxDev']:.2e}" if not repro['bitwiseIdentical'] else ""
    print(f"\n27. REPRODUCIBILITY: same configuration run twice on the '{repro['backend']}' backend "
          f"{'bitwise identical' if repro['bitwiseIdentical'] else 'NOT identical, max |dev| = ' + _dev_str} "
          f"({repro['nArraysCompared']} arrays compared)")

    print("\n28. SEPARATION MODEL AUDIT (nominal result; Case C audit is under item 23)")
    sep_audit = {s: audit_separation_thrust(result, result["params"], s) for s in ("fixed", "adaptive")}
    for s in ("fixed", "adaptive"):
        print_separation_audit(sep_audit[s])

    vv_uq_cred = None
    try:
        import vv_uq_credibility as vuc
        vv_uq_cred = vuc.evaluate_full_vv_uq_credibility(
            result, params, evidence_audit=evidence_audit,
            gate=evidence_audit.get("feasibilityGate"), n_uq_samples=32, ns_mod=_facade_module()
        )
        vuc.print_vv_uq_credibility_summary(vv_uq_cred)
    except Exception as _e:
        print(f"\n29. NASA-STD-7009 CREDIBILITY & UQ: [FAILED VISIBLY: {type(_e).__name__}: {_e}]")

    print("\n" + "="*78, flush=True)
    print("SIMULATION COMPLETE.", flush=True)
    print("="*78, flush=True)

    return {
        "params": params, "result": result, "validation": validation, "mission": mission,
        "pressures": pressures, "plots": plot_paths, "sweep": sweep_result, "ml": ml_result,
        "regime": regime, "regimeStats": regime_stats, "regimeValidation": regime_valid,
        "impulseReconciliation": impulse_rec, "physicsAudit": physics_audit, "peMinInvestigation": pe_pa_inv,
        "backendComparison": backend_comp, "controlledExperiment": ctrl_exp, "reproducibility": repro,
        "hardwareMass": hw_mass, "separationAudit": sep_audit,
        "evidenceAudit": evidence_audit,
        "vvUqCredibility": vv_uq_cred,
        "kpis": {"fixedApogee": fixed_apogee, "adaptiveApogee": adaptive_apogee, "gainAbs": gain_abs,
                 "gainPct": gain_pct, "outperformed": outperformed,
                 "asConfigured": as_configured_kpis, "sweepOptimized": sweep_optimized_kpis,
                 "areaRatioLimits": arl},
    }
