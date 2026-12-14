"""Staged mechanical-feasibility gate for the adaptive nozzle (additive; reads a result dict, changes nothing in the simulation).

The gate separates (a) what the existing code can verify from (b) what needs CAD, structural/thermal/CFD analysis, component data or
physical test. It can never return a 'feasible' verdict: the best it can return is NOT_DEMONSTRATED. Missing, non-finite or vacuous
(zero-load) data gives UNVERIFIED. No dimension, material property or actuator capability is invented: stage 2-9 inputs must be supplied
with a value and a source, otherwise they are reported MISSING.

Verdict precedence: UNVERIFIED > FAIL > INCONSISTENT > NOT_DEMONSTRATED.
"""
import math
from typing import Optional

import numpy as np

UNVERIFIED, FAIL, INCONSISTENT, NOT_DEMONSTRATED = "UNVERIFIED", "FAIL", "INCONSISTENT", "NOT_DEMONSTRATED"
OK_COMPUTED, FINDING, NOT_ASSESSED = "COMPUTED_CONSISTENT", "FINDING", "NOT_ASSESSED"

# stage id -> (name, who/what resolves it, can the existing code verify it?, acceptance criterion, required inputs)
STAGES = {
    "S2": ("Mechanism geometry and kinematics", "CAD / kinematic layout", False,
           "Closed kinematic chain with measured pivot and link dimensions reproduces the commanded exit-area schedule over the full stroke with no singularity, interference or lost motion; stroke per insert and transmission ratio computed from the geometry, not assumed",
           ["mechanism_type", "pivot_coordinates", "link_lengths", "insert_planform", "insert_thickness", "clearances_and_backlash", "drivetrain_lead_or_gear_ratio"]),
    "S3": ("Load cases", "CFD or cold-flow / hot-fire pressure data; load definition", False,
           "Pressure distribution on the insert (measured or CFD) for steady, ignition, transient, asymmetric and stuck-insert cases; every load case has a source; side force and its arm to the centre of gravity defined",
           ["insert_pressure_distribution_source", "ignition_transient_load", "asymmetric_and_stuck_insert_cases", "side_force_arm_to_cg", "required_safety_factors"]),
    "S4": ("Structure", "FEA / hand stress analysis with material data", False,
           "Peak stress and deflection under every S3 load case, with temperature-dependent allowables, are below the allowables at the program's required safety factors; fatigue and buckling checked",
           ["insert_material", "allowables_at_temperature", "insert_stiffening_design", "mount_and_case_load_path", "fatigue_spectrum"]),
    "S5": ("Thermal protection", "Aerothermal analysis with material data; thermal test", False,
           "Surface and back-face temperatures over the full exposure history stay below the material limits (or ablation/recession stays within the allowance and its area-ratio drift is modelled), with the heat-transfer method itself checked against data",
           ["wall_heat_flux_method", "thermal_protection_design", "material_thermal_properties", "temperature_limits", "recession_model"]),
    "S6": ("Seals and leakage", "Seal design, tolerance stack, leak test", False,
           "Leak path area over the stroke, temperature and tolerance range gives mass-flow loss below the stated limit, with hot-gas ingestion heating assessed",
           ["gap_tolerance_and_thermal_growth", "seal_material_and_design", "leakage_acceptance_limit", "hot_gas_ingestion_assessment"]),
    "S7": ("Actuator and drivetrain", "Component datasheet; bench test", False,
           "Datasheet torque-speed-temperature envelope at duty cycle covers the S3 loads (with the S2 transmission) and the required stroke rate, including back-driving, stall and single-failure behaviour",
           ["actuator_datasheet_torque_speed_curve", "duty_cycle_and_thermal_derating", "backdrive_and_holding_load", "failure_mode_behaviour"]),
    "S8": ("Dynamics and vibration", "Modal analysis; vibration and combustion-instability data", False,
           "Insert, mount and drivetrain modes are separated from the excitation spectrum, and the control loop is stable with the real actuator response",
           ["structural_modes", "excitation_spectrum", "actuator_structure_interaction", "closed_loop_stability_analysis"]),
    "S9": ("Test evidence", "Physical test", False,
           "Cold-flow then hot-fire (sub-scale first) tests with measured loads, temperatures, leakage and actuation response agree with S3-S8 predictions within stated bounds; lifecycle and failure tests passed",
           ["cold_flow_results", "hot_fire_results", "thermal_cycle_results", "lifecycle_and_failure_test_results"]),
}


def _finite_array(x):
    try:
        a = np.asarray(x, dtype=float)
    except Exception:
        return None
    return a if a.size and np.all(np.isfinite(a)) else None


def _check(cid, name, status, detail, verifier="existing code"):
    return {"id": cid, "name": name, "status": status, "detail": detail, "verifiedBy": verifier}


def evaluate_feasibility_gate(result: dict, params: dict, simulator=None, mechanical_inputs: Optional[dict] = None) -> dict:
    """Stage 1 (code-verifiable) checks plus an inventory of stage 2-9 inputs. `simulator` is the simulation module (for geometry and
    thermochemistry lookups); without it the checks that need it are NOT_ASSESSED, never passed."""
    checks = []
    hm = result.get("hardwareModel", {}) or {}
    fa = hm.get("flightActuator", {}) or {}
    ds = result.get("dataset", {}) or {}
    ar0, armax = float(params.get("AR0", float("nan"))), float(params.get("ARmax", float("nan")))

    # G1.1 presence and finiteness
    need = {"insertTorqueNm": fa.get("insertTorqueNm"), "availableTorqueNm": fa.get("availableTorqueNm"), "requiredPowerW": fa.get("requiredPowerW"),
            "requiredCurrentA": fa.get("requiredCurrentA"), "adaptiveActuatorRate": ds.get("adaptiveActuatorRate"), "adaptiveAreaRatio": ds.get("adaptiveAreaRatio")}
    arrs = {k: _finite_array(v) for k, v in need.items()}
    bad = sorted(k for k, a in arrs.items() if a is None)
    checks.append(_check("G1.1", "Actuator data present and finite", UNVERIFIED if bad else OK_COMPUTED,
                         f"missing or non-finite: {bad}" if bad else "all required arrays present and finite"))
    if bad or not math.isfinite(ar0) or not math.isfinite(armax):
        return _finish(checks, mechanical_inputs, forced=UNVERIFIED)
    T, A, P, I_req, rate, ar = (arrs[k] for k in ("insertTorqueNm", "availableTorqueNm", "requiredPowerW", "requiredCurrentA", "adaptiveActuatorRate", "adaptiveAreaRatio"))
    sf = float(fa.get("safetyFactor", params.get("actuatorLoadSafetyFactor", float("nan"))))

    # G1.2 non-vacuous load
    peak = float(np.max(T))
    checks.append(_check("G1.2", "Load is non-vacuous (a zero load cannot pass)", UNVERIFIED if not peak > 0.0 else OK_COMPUTED,
                         f"peak raw insert torque {peak:.3f} N*m" + ("" if peak > 0.0 else "; zero or negative load, margin undefined")))
    # G1.3 travel
    tol = 1e-6 * max(armax, 1.0)
    inside = bool(np.all(ar >= ar0 - tol) and np.all(ar <= armax + tol))
    stroke = hm.get("geometry", {}).get("slantStrokeM")
    checks.append(_check("G1.3", "Schedule stays inside the travel envelope", OK_COMPUTED if inside else FAIL,
                         f"AR in [{ar.min():.3f}, {ar.max():.3f}] vs [{ar0:.3f}, {armax:.3f}]; slant stroke at ARmax {stroke if stroke is None else round(float(stroke), 4)} m; "
                         f"{100.0 * float(np.mean(ar >= armax * 0.9999)):.1f}% of samples at ARmax (hardware limit then governs, not the law)"))
    # G1.4 simultaneity
    same = bool(np.allclose(T, T[:, :1], rtol=1e-12, atol=0.0)) if T.ndim == 2 and T.shape[1] == 3 else False
    checks.append(_check("G1.4", "Three inserts follow one schedule simultaneously", FINDING if same else FAIL,
                         ("the three torque columns are identical: simultaneity and equal loading hold BY CONSTRUCTION (one schedule, one load, identical panels). "
                          "Mismatch, backlash, unequal loads and a stuck insert are not modelled") if same else "per-insert torque columns differ or shape is not (n, 3)"))
    # G1.5 stroke-rate requirement from the model's own geometry
    peak_area_rate = float(np.max(np.abs(rate)))
    if simulator is not None:
        ars = np.linspace(ar0 * 1.0001, armax, 300)
        s = np.array([simulator.compute_three_insert_geometry(params, ar0, a)["slantStrokeM"] for a in ars])
        at = float(params["At"])
        d_true = np.gradient(ars * at, s)
        f_true = np.interp(np.clip(ar, ars[0], ars[-1]), ars, d_true)
        stroke_rate = np.abs(rate) / f_true
        i = int(np.argmax(stroke_rate))
        req = float(stroke_rate[i])
        checks.append(_check("G1.5", "Required per-insert stroke rate (requirement, from the model's own geometry)", OK_COMPUTED,
                             f"peak {1e3 * req:.1f} mm/s at AR {ar[i]:.1f} for an exit-area rate of {peak_area_rate:.5f} m^2/s; drivetrain capability is NOT assessed unless supplied (S2/S7)"))
        # G1.8 conversion check (honors whether flight actuator used exact dAe/ds or legacy totalPanelArea/stroke)
        uses_exact_dae = (fa.get("daeDsModel") == "exact_conical_derivative") or bool(params.get("useCorrectedActuatorDynamics", False))
        if uses_exact_dae:
            code_f = np.array([(lambda g: 2.0 * math.pi * float(g["throatRadiusM"]) * math.sqrt(max(float(a), 1.0)) * math.sin(math.radians(float(g["halfAngleDeg"]))))(simulator.compute_three_insert_geometry(params, ar0, float(max(ar0 * 1.0001, min(armax, a))))) for a in ar])
        else:
            code_f = np.array([(lambda g: g["totalPanelAreaM2"] / max(g["slantStrokeM"], 1e-9))(simulator.compute_three_insert_geometry(params, ar0, float(max(ar0 * 1.0001, min(armax, a))))) for a in ar])
        deployed = ar >= 1.3 * ar0          # near AR0 the stroke is ~0 and the coded factor diverges while the rate is ~0: not meaningful
        ratios = code_f[deployed] / f_true[deployed] if np.any(deployed) else np.array([1.0])
        lo, hi = float(np.min(ratios)), float(np.max(ratios))
        if uses_exact_dae:
            checks.append(_check("G1.8", "Flight-actuator area-rate to stroke-rate conversion matches the geometry", OK_COMPUTED if max(hi, 1.0 / max(lo, 1e-9)) < 1.05 else FAIL,
                                 f"the flight actuator uses exact conical derivative dAe/ds = 2*pi*r_exit*sin(alpha); over deployed samples (AR >= 1.3 AR0) ratio to geometry dAe/ds is {lo:.4f} to {hi:.4f}"))
        else:
            checks.append(_check("G1.8", "Flight-actuator area-rate to stroke-rate conversion matches the geometry", OK_COMPUTED if hi < 1.05 else FAIL,
                                 f"the flight actuator divides by totalPanelArea/stroke; over the deployed samples (AR >= 1.3 AR0) the model's own dAe/ds is smaller by a factor {lo:.2f} to {hi:.2f}, "
                                 f"so coded stroke rate, shaft speed and power are too small by that factor. Verified defect (not applied to the flight model here)"))
    else:
        checks.append(_check("G1.5", "Required per-insert stroke rate", NOT_ASSESSED, "needs the simulation module for the geometry map"))
        checks.append(_check("G1.8", "Area-rate to stroke-rate conversion", NOT_ASSESSED, "needs the simulation module for the geometry map"))
    # G1.6 torque margin against the rating in the code (a nominal input, not a datasheet)
    margin = float(np.min(A)) / (peak * sf) if (peak > 0.0 and math.isfinite(sf) and sf > 0.0) else float("nan")
    if not math.isfinite(margin):
        st, det = UNVERIFIED, "margin undefined"
    elif margin < 1.0:
        st, det = FAIL, f"margin {margin:.3f} < 1 (usable {float(np.min(A)):.1f} N*m vs peak raw {peak:.2f} N*m x SF {sf:g})"
    else:
        st, det = OK_COMPUTED, f"margin {margin:.3f} >= 1 against the code's NOMINAL rating (an input, not a datasheet) and an assumed load model; not a feasibility finding"
    checks.append(_check("G1.6", "Flight-model torque margin", st, det))
    # G1.7 static vs flight consistency
    sm = hm.get("torqueMargin")
    if sm is not None and math.isfinite(float(sm)) and math.isfinite(margin):
        sv, fv = float(sm) >= 1.0, margin >= 1.0
        checks.append(_check("G1.7", "Static screening and flight models agree", OK_COMPUTED if sv == fv else INCONSISTENT,
                             f"static margin {float(sm):.3f} ({'PASS' if sv else 'FAIL'}) vs flight margin {margin:.3f} ({'PASS' if fv else 'FAIL'}); they use different load cases (uniform design pressure vs time-resolved gas load), "
                             f"linkage formulas and capacities; neither is a measured mechanism. The unfavourable result is not overridden"))
    else:
        checks.append(_check("G1.7", "Static screening and flight models agree", UNVERIFIED, "static or flight margin missing or non-finite"))
    # G1.9 gas model used for the insert load
    th = getattr(simulator, "THERMO", None) if simulator is not None else None
    if th is not None and "gamma" in params:
        g_cea = [float(th.props(pc, eps)[0]) for pc, eps in ((100e5, ar0), (100e5, 0.5 * (ar0 + armax)), (100e5, armax))]
        if fa.get("gasGammaModel") == "cea_variable" and (fa.get("gasGamma100BarRange") or fa.get("gasGammaRange")):
            _ref_rng = fa.get("gasGamma100BarRange") or fa.get("gasGammaRange")
            assert _ref_rng is not None
            g_lo, g_hi = (float(_ref_rng[0]), float(_ref_rng[1]))
            _traj_rng = fa.get("gasGammaRange") or _ref_rng
            assert _traj_rng is not None
            d = max(abs(g_lo - min(g_cea)) / min(g_cea), abs(g_hi - max(g_cea)) / max(g_cea))
            checks.append(_check("G1.9", "Insert load uses the same gas state as the thrust model", OK_COMPUTED if d < 0.02 else FINDING,
                                 f"flight actuator queries live CEA effective gamma (100 bar ref {g_lo:.3f}-{g_hi:.3f}, flight trajectory {float(_traj_rng[0]):.3f}-{float(_traj_rng[1]):.3f}) matching thrust model CEA {min(g_cea):.3f}-{max(g_cea):.3f} ({100 * d:.2f}% delta)"))
        else:
            g_act = float(params.get("gamma", 1.2))
            d = max(abs(g_act - g) / g for g in g_cea)
            checks.append(_check("G1.9", "Insert load uses the same gas state as the thrust model", OK_COMPUTED if d < 0.02 else FINDING,
                                 f"actuator load model uses a fixed gamma {g_act:.3f}; the thrust model's CEA-derived effective gamma is {min(g_cea):.3f}-{max(g_cea):.3f} ({100 * d:.1f}% apart). A lower gamma raises insert pressure, so the coded loads are low"))
    else:
        checks.append(_check("G1.9", "Insert load uses the same gas state as the thrust model", NOT_ASSESSED, "needs the simulation module"))
    # G1.10 hinge selection / zero-hinge sliding-petal verification
    sel = fa.get("selectedHingeOptimization", {}) or {}
    if sel.get("hingePresent") is False:
        f_pk = float(sel.get("forcePerInsertN", 0.0) or 0.0)
        if f_pk > 0.0:
            checks.append(_check("G1.10", "Sliding-petal linear drivetrain sized at non-zero peak load", OK_COMPUTED,
                                 f"zero-hinge linear ball-screw sliding-petal layout ({sel.get('syncDriveArchitecture', 'linear_ball_screw')}) evaluated at non-zero peak CEA gas load ({f_pk:.1f} N normal per petal); no hinge tie-break artifact"))
        else:
            checks.append(_check("G1.10", "Sliding-petal linear drivetrain sizing", FINDING, "sliding-petal drivetrain audit evaluated at zero gas load"))
    elif float(sel.get("forcePerInsertN", 1.0) or 0.0) == 0.0:
        checks.append(_check("G1.10", "Hinge position is an optimum", FINDING,
                             f"the stored optimisation was evaluated at zero load (force per insert 0 N), so 'selected hinge position {fa.get('selectedHingeOffsetM')} m' is a tie-break, not an optimum, and no physical hinge location was specified"))
    elif "forcePerInsertN" in sel:
        f_pk = float(sel.get("forcePerInsertN", 0.0) or 0.0)
        checks.append(_check("G1.10", "Hinge position is an optimum", OK_COMPUTED,
                             f"hinge linkage position {fa.get('selectedHingeOffsetM')} m selected at non-zero peak gas load ({f_pk:.1f} N per insert)"))
    return _finish(checks, mechanical_inputs)


def _finish(checks, mechanical_inputs, forced=None) -> dict:
    inputs = mechanical_inputs or {}
    stages = {}
    for sid, (name, how, code_ok, accept, req) in STAGES.items():
        have: list[str] = []
        missing: list[str] = []
        for r in req:
            e = inputs.get(r)
            ok = isinstance(e, dict) and e.get("value") not in (None, "") and bool(str(e.get("source", "")).strip())
            (have if ok else missing).append(r)
        stages[sid] = {"name": name, "resolvedBy": how, "codeCanVerify": code_ok, "acceptance": accept, "inputsProvidedWithSource": have, "inputsMissing": missing,
                       "status": NOT_ASSESSED if missing else "INPUTS_PROVIDED_ANALYSIS_NOT_RUN"}
    statuses = [c["status"] for c in checks]
    if forced == UNVERIFIED or UNVERIFIED in statuses:
        overall = UNVERIFIED
    elif FAIL in statuses:
        overall = FAIL
    elif INCONSISTENT in statuses:
        overall = INCONSISTENT
    else:
        overall = NOT_DEMONSTRATED
    return {"overall": overall, "stage1Checks": checks, "stages": stages,
            "statement": "The code can show internal computational consistency only. It cannot show mechanical feasibility: stages S2-S9 need CAD, analysis, component data or test and none is performed here."}


def print_feasibility_gate(rep: dict) -> None:
    print("14d. ADAPTIVE-NOZZLE MECHANICAL FEASIBILITY GATE (added in v4-evidence; reporting only; the code can never return 'feasible')")
    print(f"    OVERALL: {rep['overall']}")
    for c in rep["stage1Checks"]:
        print(f"      [{c['status']}] {c['id']} {c['name']}: {c['detail']}")
    print("    Stages that need evidence the code does not have:")
    for sid, s in rep["stages"].items():
        print(f"      {sid} {s['name']} -> {s['status']}; resolved by: {s['resolvedBy']}; missing inputs: {', '.join(s['inputsMissing']) if s['inputsMissing'] else 'none'}")
    print(f"    {rep['statement']}")
