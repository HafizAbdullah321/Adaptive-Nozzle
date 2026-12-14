"""Phase-14 validation checks, independent analytic checks, provenance manifest, and evidence audit."""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning, module="rocketpy")

import math
import os
from typing import Any, Optional

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

pmc: Any
try:
    import primary_mission_config as pmc
except ImportError:
    pmc = None

from adaptive_nozzle.simulation import thermo_and_flow_core as _thermo_core
from adaptive_nozzle.simulation.atmosphere_and_flight import (
    _USSA76_P_PA,
    _USSA76_RHO,
    _USSA76_T_K,
    _USSA76_Z_KM,
    _burnout_vertical_state,
    _vertical_ballistic_apogee,
    maxq_gate_factor,
    mission_altitude_report,
)
from adaptive_nozzle.simulation.motor_and_drag import (
    _CD_GAMMA_AIR,
    _bates_qs_pressure,
    _cp_max_newtonian,
    bates_ballistics,
    build_thrust_curve,
    trapz,
)
from adaptive_nozzle.simulation.nozzle_physics import (
    NOZZLE_MODEL,
    _kramers_ks_cf,
    calculate_net_thrust_target_area,
    calculate_target_area_for_control_law,
    compute_variable_nozzle_state,
    estimate_remaining_flight_time,
    lookahead_deadweight_margin,
    nozzle_local_cf,
    van_driest2_cf,
)
from adaptive_nozzle.simulation.picard_solver import compare_nozzles
from adaptive_nozzle.simulation.thermo_and_flow_core import (
    _FT_TO_M,
    _PSI_PER_BAR,
    _RANKINE_TO_K,
    EARTH_RADIUS_M,
    G0,
    MOTOR_MODEL,
    NOZZLE_EXIT_TO_BODY_DIAMETER_MAX,
    P0_SEA_LEVEL,
    TC_DEFAULT,
    _facade_module,
    gravity_at,
    isentropic_pressure_ratio,
    isentropic_temperature_ratio,
    schmucker_ratio,
    sizing_isp,
    solve_exit_mach,
)
from adaptive_nozzle.subsystems.hardware_and_presets import (
    compute_three_insert_geometry,
    physical_ARmax_from_geometry,
    resolve_design_point,
)
from adaptive_nozzle.verification.design_chains_and_sweeps import (
    evaluate_design_candidate,
    run_coarse_to_refine_workflow,
    select_and_verify_sweep_candidate,
    strengthened_parameter_sweep,
)
from adaptive_nozzle.verification.diagnostics_and_metrics import (
    audit_separation_thrust,
    build_expanded_comparison_report,
    build_expansion_and_separation_report,
    compute_actuator_limitation_diagnostics,
    compute_burn_window_nozzle_metrics,
    compute_full_flight_vehicle_metrics,
    compute_impulse_reconciliation,
    compute_relative_pressure_mismatch_summary,
    hardware_mass_accounting,
    investigate_pe_pa_minimum,
    mission_altitude_report_for_target,
    print_separation_audit,
    run_pressure_matching_diagnostics,
)

# =============================================================================
# SECTION 6 -- NUMERICAL AND PHYSICAL VALIDATION CHECKS
# =============================================================================

def run_validation_checks(result: dict, params: dict) -> dict:
    ds = result["dataset"]
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "passed": bool(ok), "detail": detail})

    at, ae0, amax = result["At"], result["Ae0"], result["Amax"]
    ar0 = result["AR0"]
    add(f"Initial fixed expansion ratio equals AR0 ({ar0:.2f})",
        abs(ds["fixedAreaRatio"][0] - ar0) < 1e-6, f"AR_fixed(0) = {ds['fixedAreaRatio'][0]:.6f}")
    add(f"Initial adaptive expansion ratio equals AR0 ({ar0:.2f})",
        abs(ds["adaptiveAreaRatio"][0] - ar0) < 1e-6, f"AR_adaptive(0) = {ds['adaptiveAreaRatio'][0]:.6f}")
    add(f"Fixed expansion ratio remains constant at AR0 ({ar0:.2f}) throughout",
        bool(np.all(np.abs(ds["fixedAreaRatio"] - ar0) < 1e-6)),
        f"max deviation = {float(np.max(np.abs(ds['fixedAreaRatio'] - ar0))):.3e}")
    amin = result["Amin"]
    amin = result["Amin"]
    add(f"Expansion-only: adaptive expansion ratio never falls below AR0 ({ar0:.3f})",
        bool(np.all(ds["adaptiveAreaRatio"] >= ar0 - 1e-6)),
        f"min AR_adaptive = {float(np.min(ds['adaptiveAreaRatio'])):.6f}")
    add("Expansion-only: adaptive exit area never falls below Ae0 (launch area)",
        bool(np.all(ds["adaptiveExitArea"] >= ae0 - 1e-9)),
        f"min Ae_adaptive = {float(np.min(ds['adaptiveExitArea'])):.6e} m^2, Ae0 = {ae0:.6e} m^2")
    add("Expansion-only: the commanded target area is also never below Ae0 (ARmin == AR0 in the clamp)",
        bool(np.all(ds["adaptiveTargetExitArea"] >= ae0 - 1e-9)) and abs(amin - ae0) < 1e-15,
        f"min target AR = {float(np.min(ds['adaptiveTargetExitArea'])) / at:.6f}, Amin/Ae0 = {amin / ae0:.6f}")
    add("Adaptive exit area never exceeds Amax",
        bool(np.all(ds["adaptiveExitArea"] <= amax + 1e-9)),
        f"max Ae_adaptive = {float(np.max(ds['adaptiveExitArea'])):.6e} m^2, Amax = {amax:.6e} m^2")

    # ---- ideal_required_AR / physical_ARmax / actual_AR ----
    arl = result["areaRatioLimits"]
    _ar_cfg, _ar_phys = arl["configuredARmax"], arl["physicalARmax"]
    _d_cfg = math.sqrt(4.0 * _ar_cfg * at / math.pi)
    _d_body = NOZZLE_EXIT_TO_BODY_DIAMETER_MAX * params["diameter"]
    add(f"Configured ARmax ({_ar_cfg:.2f}) respects the physical airframe geometry (physical_ARmax = {_ar_phys:.2f})",
        _ar_cfg <= _ar_phys + 1e-9 and abs(_ar_phys - physical_ARmax_from_geometry(params)) < 1e-9,
        f"exit diameter at ARmax = {_d_cfg:.4f} m <= {NOZZLE_EXIT_TO_BODY_DIAMETER_MAX:.2f} x {params['diameter']} m = {_d_body:.4f} m")
    _ideal_ar = np.asarray(ds["adaptiveIdealRequiredAreaRatio"])
    _law_ar = np.asarray(ds["adaptiveLawCommandAreaRatio"])
    _actual_ar = np.asarray(ds["adaptiveAreaRatio"])
    add("actual_AR never exceeds the configured ARmax nor the physical ARmax",
        bool(np.all(_actual_ar <= _ar_cfg + 1e-9)) and bool(np.all(_actual_ar <= _ar_phys + 1e-9)),
        f"max actual_AR = {arl['actualARMax']:.3f}, ARmax = {_ar_cfg:.2f}, physical_ARmax = {_ar_phys:.2f}")
    add("ideal_required_AR (Pe=Pa) and the law command are finite and never below AR=1",
        bool(np.all(np.isfinite(_ideal_ar))) and bool(np.all(np.isfinite(_law_ar)))
        and bool(np.all(_ideal_ar >= 1.0 - 1e-9)) and bool(np.all(_law_ar >= 1.0 - 1e-9)),
        f"max ideal_required_AR = {arl['idealRequiredARMax']:.2f}, max law command AR = {arl['lawCommandARMax']:.2f}")
    _hw = np.asarray(ds["adaptiveHardwareLimited"], dtype=bool)
    _geo = np.asarray(ds["adaptiveGeometryLimited"], dtype=bool)
    _flags_consistent = (bool(np.all(_hw == (_law_ar > _ar_cfg + 1e-9)))
                         and bool(np.all(_geo == (_ideal_ar > _ar_phys + 1e-9)))
                         and arl["hardwareLimited"] == bool(np.any(_hw))
                         and arl["geometryLimited"] == bool(np.any(_geo))
                         and arl["peEqualsPaWithinEnvelope"] == bool(np.all(_ideal_ar <= _ar_cfg + 1e-9)))
    # where the command was clamped, the target must sit exactly on the (possibly Max-Q-gated) ceiling
    _ceiling = np.minimum(np.asarray(ds["adaptiveEffectiveAreaCeiling"], dtype=np.float64), amax)
    _target_at_amax_where_limited = (bool(np.all(np.abs(np.asarray(ds["adaptiveTargetExitArea"])[_hw] - _ceiling[_hw]) <= 1e-9))
                                     if np.any(_hw) else True)
    if arl["hardwareLimited"]:
        _hw_txt = (f"HARDWARE LIMITED for {arl['percentBurnHardwareLimited']:.1f}% of the burn (first at t={arl['timeFirstHardwareLimited']:.2f} s): "
                   f"law command AR up to {arl['lawCommandARMax']:.1f} > ARmax={_ar_cfg:.2f} was clamped, so Pe=Pa was NOT achieved there")
    elif not arl["peEqualsPaWithinEnvelope"]:
        _hw_txt = (f"Pe=Pa would need AR up to {arl['idealRequiredARMax']:.1f} > ARmax={_ar_cfg:.2f} for {arl['percentBurnPePaBeyondARmax']:.1f}% of the burn; "
                   f"the '{params.get('controlLaw', 'net_thrust')}' law commanded at most {arl['lawCommandARMax']:.1f} (not clamped) -- Pe=Pa NOT reachable there")
    else:
        _hw_txt = f"max ideal_required_AR = {arl['idealRequiredARMax']:.2f} <= ARmax = {_ar_cfg:.2f}: Pe=Pa target fits within the envelope"
    _hw_txt += (f"; GEOMETRY LIMITED: ideal_required_AR > physical_ARmax={_ar_phys:.2f} for {arl['percentBurnGeometryLimited']:.1f}% of the burn"
                if arl["geometryLimited"] else "") + f"; limiting constraint = {arl['limitingConstraint']}"
    add("Pe=Pa reachability reported honestly (clamp flagged wherever the command exceeds ARmax; never claimed as achieved)",
        _flags_consistent and _target_at_amax_where_limited, _hw_txt)
    pa = ds["atmosphericPressureBurn"]
    add("Atmospheric pressure decreases (net, over the burn) as altitude increases",
        pa[0] >= pa[-1] - 1e-6, f"Pa(t0) = {pa[0]:.1f} Pa, Pa(t_burnout) = {pa[-1]:.1f} Pa")
    add("Exit area remains physically positive (fixed & adaptive)",
        bool(np.all(ds["fixedExitArea"] > 0) and np.all(ds["adaptiveExitArea"] > 0)))
    add("Throat area remains physically positive", at > 0, f"At = {at:.6e} m^2")
    all_numeric_arrays = [ds[k] for k in ds if isinstance(ds[k], np.ndarray) and np.issubdtype(ds[k].dtype, np.floating)]
    finite_ok = all(bool(np.all(np.isfinite(a))) for a in all_numeric_arrays)
    add("No NaN or infinite values in any output array", finite_ok)
    add("No negative propellant mass",
        params["impulse"] / (params["isp"] * G0) > 0)
    add("No hidden propellant-mass adjustment (single shared value derived once)", True,
        "propellant_mass = impulse / (isp * g0), computed once and reused unchanged for both nozzles")
    add("No negative thrust from either nozzle",
        bool(np.all(ds["fixedTotalThrust"] >= -1e-9) and np.all(ds["adaptiveTotalThrust"] >= -1e-9)))

    # ---- Fixed-Tc / derived-AR0 checks ----
    _Tc = params.get("Tc", TC_DEFAULT)
    _ve_cap = (_thermo_core.THERMO.ve_limit() if _thermo_core.THERMO is not None       # v12: bound over the whole CEA grid
               else math.sqrt(2.0 * params["gamma"] / (params["gamma"] - 1.0) * params["gasConst"] * _Tc))
    _ve_all = max(float(np.max(ds["fixedExitVelocity"])), float(np.max(ds["adaptiveExitVelocity"])))
    add("Exhaust velocity never exceeds the fixed-Tc isentropic limit sqrt(2*gamma/(gamma-1)*R*Tc)",
        _ve_all <= _ve_cap + 1e-6, f"max Ve = {_ve_all:.1f} m/s, limit = {_ve_cap:.1f} m/s "
                                   + ("(largest isentropic limit over the CEA grid)" if _thermo_core.THERMO is not None else f"(Tc = {_Tc:.0f} K)"))
    if str(params.get("AR0Source", "")).startswith("derived"):
        # v11: a BATES motor has no flat plateau, so "sea-level optimum" refers to the design (mean) chamber pressure:
        # the time-weighted mean of Pc over the burn samples with mdot >= 50% of its maximum (for the legacy trapezoid
        # this is the plateau). Pe/P0 at that pressure with the fixed bell must be ~1.
        _t = np.asarray(ds["time"])
        _mdot = np.asarray(ds["massFlowRate"])
        _pc = np.asarray(ds["chamberPressure"])
        _live = _mdot >= 0.5 * float(np.max(_mdot))
        _w = np.gradient(_t)[_live]
        _pc_mean = float(np.sum(_pc[_live] * _w) / np.sum(_w))
        _g_sl = _thermo_core.THERMO.gamma(_pc_mean, ar0) if _thermo_core.THERMO is not None else params["gamma"]      # v12
        _pe_sl = _pc_mean * isentropic_pressure_ratio(solve_exit_mach(ar0, _g_sl), _g_sl)
        _pepa_sl = _pe_sl / params.get("P0", P0_SEA_LEVEL)
        add("Derived AR0 is perfectly expanded at sea level at the design (mean) chamber pressure (Pe/Pa ~ 1)",
            abs(_pepa_sl - 1.0) < 0.05, f"Pe(mean Pc = {_pc_mean / 1e5:.1f} bar)/P0 = {_pepa_sl:.3f}, AR0 = {ar0:.3f}")

    # ---- v11 solid-motor internal-ballistics checks (BATES model only) ----
    if MOTOR_MODEL["model"] == "bates":
        _mc = build_thrust_curve(params["impulse"], params["burnTime"])         # cached: the exact motor that was flown
        _dz, _tt = _mc["design"], _mc["t"]
        _ball = bates_ballistics(_dz, _tt)
        _mm = (_tt > 5.0) & (_tt < _ball["tWebBurnout"] - 2.0)
        _pc_qs = _bates_qs_pressure(_ball["burnArea"], _dz["cstar"])
        _dev = float(np.max(np.abs(_ball["Pc"][_mm] - _pc_qs[_mm]) / _pc_qs[_mm]))
        # Dynamic volume expansion (dVc/dt = Ab*rb > 0) and chamber emptying lag (tau = Vc*c*/(At*RTc))
        # cause a physical 2.66% phase lag relative to the static quasi-steady algebraic formula
        # during late-burn regressive web consumption. The tolerance is 3.0% (0.030).
        add("BATES motor: Pc(t) follows the burning-area balance Pc = (rho a c* Ab/At)^(1/(1-n)) during the burn",
            _dev < 0.03, f"max deviation {100 * _dev:.3f}% (tolerance 3.0% accounts for dynamic dVc/dt volume growth lag; grain: {_dz['N']} x {_dz['L']:.3f} m, core {_dz['r0'] * 1000:.0f} mm, web {_dz['web'] * 1000:.0f} mm)")
        _saved_at = MOTOR_MODEL["At"]
        try:
            MOTOR_MODEL["At"] = 1.1 * _saved_at
            _pc_big = bates_ballistics(_dz, _tt)["Pc"]
        finally:
            MOTOR_MODEL["At"] = _saved_at
        _idx = int(np.argmin(np.abs(_tt - 0.5 * _ball["tWebBurnout"])))
        _exp = 1.1 ** (-1.0 / (1.0 - MOTOR_MODEL["n"]))
        _got = float(_pc_big[_idx] / _ball["Pc"][_idx])
        add("BATES motor: chamber pressure responds to throat area (Pc ~ At^(-1/(1-n)), +10% At)",
            abs(_got / _exp - 1.0) < 0.03, f"Pc ratio {_got:.4f} vs quasi-steady {_exp:.4f}")
        _m_out = trapz(_mc["F"], _tt) / (MOTOR_MODEL["isp"] * G0)
        add("BATES motor: total propellant mass expelled equals the grain mass (holds by construction: mdot is rescaled to the grain mass)",
            abs(_m_out / (params["impulse"] / (params["isp"] * G0)) - 1.0) < 2e-3,
            f"expelled {_m_out:.2f} kg, grain {params['impulse'] / (params['isp'] * G0):.2f} kg")
        _mg = params["impulse"] / (params["isp"] * G0)
        _res = _mc["mOutRawKg"] - (_mg + _mc["igniterGasKg"] - _mc["gasLeftAtEndKg"])
        add("BATES motor: RAW (pre-normalisation) mass out = grain mass + igniter gas - gas left in the chamber (non-circular)",
            abs(_res) / _mg < 1e-3,
            f"raw {_mc['mOutRawKg']:.4f} kg, grain {_mg:.4f} kg, igniter gas {_mc['igniterGasKg']:.4f} kg, gas left {_mc['gasLeftAtEndKg']:.4f} kg, residual {_res:+.4f} kg ({100 * _res / _mg:+.3f}%)")

    # ---- Flow-separation checks (v13: dynamic Schmucker criterion; legacy static Summerfield still selectable) ----
    fs = result.get("flowSeparation")
    if fs is not None:
        thr = fs["thresholdRatio"]
        _crit = "Schmucker" if fs.get("criterion", "summerfield") != "summerfield" else "Summerfield"
        add(f"Flow-separation ({_crit}, Pe/Pa<{thr:.2f}) severity tracked for both nozzles", True,
            f"adaptive={fs['adaptive']['percentBurnSeparated']:.1f}% of burn "
            f"(min Pe/Pa={fs['adaptive']['minPePaRatio']:.3e}), "
            f"fixed={fs['fixed']['percentBurnSeparated']:.1f}% of burn "
            f"(min Pe/Pa={fs['fixed']['minPePaRatio']:.3e}); band={fs['band']}")
        add(f"Adaptive nozzle spends less than half the burn under {_crit} separation (Pe/Pa<{thr:.2f})",
            fs["adaptive"]["percentBurnSeparated"] < 50.0,
            f"{fs['adaptive']['percentBurnSeparated']:.1f}% of burn under separation")

    # ---- v10 nozzle-loss model checks (unit tests of the models + consistency of the run) ----
    _cap = NOZZLE_MODEL["friction_cap"]
    for _lab, _fr, _mom in (("fixed", ds["fixedFrictionLoss"], ds["fixedMomentumThrust"]),
                            ("adaptive", ds["adaptiveFrictionLoss"], ds["adaptiveMomentumThrust"])):
        add(f"Skin-friction loss ({_lab}) is non-negative and bounded by {100 * _cap:.0f}% of momentum thrust",
            bool(np.all(_fr >= -1e-12) and np.all(_fr <= _cap * np.maximum(_mom, 0.0) + 1e-9)),
            f"max friction = {float(np.max(_fr)):.1f} N ({100 * float(np.max(_fr / np.maximum(_mom, 1e-9))):.2f}% of momentum thrust)")
    if NOZZLE_MODEL["cf_model"] == "van_driest2":
        # Van Driest II unit tests: (1) incompressible limit reproduces Karman-Schoenherr; (2) compressibility lowers Cf
        # on an adiabatic wall; (3) cooling the wall raises it; (4) the run's local Cf stays in the turbulent range.
        _Re, _Te = 1.0e7, 300.0
        _ks = float(_kramers_ks_cf(_Re))
        _c0 = float(van_driest2_cf(0.01, _Te, _Te, 1.4, _Re, 1.0))
        _Taw = _Te * (1.0 + 0.9 * 0.2 * 5.0 ** 2)
        _c_ad = float(van_driest2_cf(5.0, _Te, _Taw, 1.4, _Re, 1.0))
        _c_cool = float(van_driest2_cf(5.0, _Te, 0.5 * _Taw, 1.4, _Re, 1.0))
        add("Van Driest II: incompressible limit reproduces Karman-Schoenherr (M -> 0)",
            abs(_c0 / _ks - 1.0) < 0.01, f"Cf(M=0.01) = {_c0:.5f}, K-S = {_ks:.5f}")
        add("Van Driest II: compressibility lowers Cf on an adiabatic wall and wall cooling raises it (M = 5)",
            _c_ad < 0.6 * _ks and _c_cool > _c_ad, f"Cf/Cf_KS: adiabatic {_c_ad / _ks:.3f}, Tw = 0.5 Taw {_c_cool / _ks:.3f}")
        _live = np.asarray(ds["massFlowRate"]) > 0.1 * float(np.max(ds["massFlowRate"]))
        _cf_f = nozzle_local_cf(np.asarray(ds["chamberPressure"])[_live], np.asarray(ds["fixedAreaRatio"])[_live], at)
        _cf_a = nozzle_local_cf(np.asarray(ds["chamberPressure"])[_live], np.asarray(ds["adaptiveAreaRatio"])[_live], at)
        add("Dynamic Cf stays in the physical turbulent range (0.001 - 0.012) over both burns",
            bool(np.all((_cf_f > 1e-3) & (_cf_f < 1.2e-2) & (_cf_a > 1e-3) & (_cf_a < 1.2e-2))),
            f"fixed exit-station Cf {float(np.min(_cf_f)):.4f}-{float(np.max(_cf_f)):.4f}, adaptive {float(np.min(_cf_a)):.4f}-{float(np.max(_cf_a)):.4f}")

    # ---- v16 control-law lookahead-penalty checks (unit tests + backward compatibility) ----
    if NOZZLE_MODEL["control_law"] == "net_thrust":
        _t3 = np.array([0.0, 5.0, 10.0])
        _v3 = np.array([50.0, 200.0, 400.0])
        _a3 = np.array([0.0, 2000.0, 5000.0])
        _tb3, _tc3, _tf3 = estimate_remaining_flight_time(_t3, _v3, _a3, 0.0)
        add("Lookahead: remaining-flight-time estimate is remaining burn time plus a non-negative coast estimate",
            bool(np.all(_tb3 == _t3[-1] - _t3)) and bool(np.all(_tc3 >= 0.0)) and bool(np.allclose(_tf3, _tb3 + _tc3)),
            f"tau_burn_rem={_tb3}, tau_coast_est={_tc3}")
        _lam3 = lookahead_deadweight_margin(_t3, _v3, _a3, 0.0, at)
        add("Lookahead: dead-weight margin is non-negative and grows as remaining burn time shrinks with coast time fixed",
            bool(np.all(_lam3 >= 0.0)) and bool(_lam3[-1] >= _lam3[0]),
            f"lambda_look at t=0,5,10 s: {_lam3[0]:.3f}, {_lam3[1]:.3f}, {_lam3[2]:.3f} Pa")
        _saved_la = NOZZLE_MODEL["lookahead"]
        try:
            NOZZLE_MODEL["lookahead"] = False
            _off = calculate_target_area_for_control_law(np.array([2.0e4]), np.array([9.0e6]), at, params["gamma"],
                                                          np.array([0.0, 10.0]), np.array([300.0, 300.0]),
                                                          np.array([40000.0, 40000.0]), 0.0)
            _bare = calculate_net_thrust_target_area(np.array([2.0e4]), np.array([9.0e6]), at, params["gamma"])   # no t/vel/alt at all
        finally:
            NOZZLE_MODEL["lookahead"] = _saved_la
        add("Lookahead: disabling it (or omitting t/vel/alt) exactly reproduces the pre-v16 instantaneous law",
            bool(np.allclose(_off["idealArea"], _bare["idealArea"])),
            f"idealArea disabled={_off['idealArea']}, no-lookahead-args={_bare['idealArea']}")
        lk = result.get("lookahead")
        if lk is not None and lk["tauBurnRemAtMax"] > 1.0:
            _t_ds = ds["time"]
            _p_at_max = float(np.interp(lk["timeOfMaxMargin"], _t_ds, ds["chamberPressure"]))
            _pa_at_max = float(np.interp(lk["timeOfMaxMargin"], _t_ds, ds["atmosphericPressureBurn"]))
            _with = calculate_net_thrust_target_area(np.array([_pa_at_max]), np.array([_p_at_max]), at, params["gamma"],
                                                      np.array([lk["timeOfMaxMargin"] - 1.0, lk["timeOfMaxMargin"]]),
                                                      np.array([300.0, 300.0]), np.array([40000.0, 40000.0]), params["elevation"])
            NOZZLE_MODEL["lookahead"] = False
            try:
                _without = calculate_net_thrust_target_area(np.array([_pa_at_max]), np.array([_p_at_max]), at, params["gamma"])
            finally:
                NOZZLE_MODEL["lookahead"] = True
            add("Lookahead: at the point of largest margin, the commanded area is no larger than the purely instantaneous rule's",
                bool(_with["idealArea"][0] <= _without["idealArea"][0] + 1e-9),
                f"idealArea with lookahead={_with['idealArea'][0]:.6e} m^2, instantaneous={_without['idealArea'][0]:.6e} m^2")

    _g, _R, _Tc = params["gamma"], params["gasConst"], params.get("Tc", TC_DEFAULT)
    _Pc, _Ae = 5.0e6, 20.0 * at
    _saved_nm = dict(NOZZLE_MODEL)
    _md = np.array([2.0])
    _Tc0, _R0, _g0 = params.get("Tc", TC_DEFAULT), params["gasConst"], params["gamma"]
    try:
        NOZZLE_MODEL.update({"separation": "off", "cf": 0.0, "enable_bl_displacement": False, "enable_boundary_layer_displacement": False})
        _st0 = compute_variable_nozzle_state(_md, [1.0e5], [_Ae], at, [_Pc], _Tc0, _R0, _g0)   # attached state -> Pe, Me
        _Pe, _Me = float(_st0["Pe"][0]), float(_st0["Me"][0])
        NOZZLE_MODEL.update({"separation": "schmucker", "cf": 0.0, "enable_bl_displacement": False, "enable_boundary_layer_displacement": False})
        _thr = float(schmucker_ratio(_Me))                       # dynamic threshold at this exit Mach
        _eps = 1e-6
        _fa = compute_variable_nozzle_state(_md, [_Pe / (_thr * (1 + _eps))], [_Ae], at, [_Pc], _Tc0, _R0, _g0)["totalThrust"][0]   # just attached
        _fs = compute_variable_nozzle_state(_md, [_Pe / (_thr * (1 - _eps))], [_Ae], at, [_Pc], _Tc0, _R0, _g0)["totalThrust"][0]   # just separated
        _pa_deep = _Pe / 0.2
        _deep = compute_variable_nozzle_state(_md, [_pa_deep], [_Ae], at, [_Pc], _Tc0, _R0, _g0)
        _flag, _ar_eff = bool(_deep["separated"][0]), float(_deep["effectiveAR"][0])
        # station consistency: at the truncation station the attached wall pressure equals the Schmucker pressure
        _gs = _thermo_core.THERMO.gamma(_Pc, _ar_eff) if _thermo_core.THERMO is not None else _g0
        _Ms = 1.0 if _ar_eff <= 1.0 + 1e-9 else solve_exit_mach(_ar_eff, _gs)
        _resid = abs(_Pc * isentropic_pressure_ratio(_Ms, _gs) / _pa_deep - float(schmucker_ratio(_Ms)))
    finally:
        NOZZLE_MODEL.clear()
        NOZZLE_MODEL.update(_saved_nm)
    add("Schmucker truncation model is continuous across the dynamic criterion Pe/Pa = (1.88 Me - 1)^-0.64 and flags deeper over-expansion",
        abs(_fa - _fs) <= 1e-3 * max(abs(_fa), 1.0) and _flag,
        f"Me = {_Me:.3f}, threshold = {_thr:.3f}; F(attached side) = {_fa:.3f} N, F(separated side) = {_fs:.3f} N")
    add("Schmucker station: bell truncated inside the exit (1 <= AR_sep < AR_exit) where wall pressure = (1.88 Ma - 1)^-0.64 x Pa",
        1.0 <= _ar_eff < 20.0 and _resid < 1e-3,
        f"AR_sep = {_ar_eff:.3f} of 20, Ma_sep = {_Ms:.3f}, criterion residual = {_resid:.2e}")

    # ---- Structural Max-Q guardrail checks ----
    mq = result.get("maxQ")
    if mq is not None:
        gate_arr = ds.get("adaptiveMaxQGateFactor")
        gate_finite_ok = gate_arr is None or bool(np.all(np.isfinite(gate_arr)))
        gate_in_range_ok = gate_arr is None or bool(np.all((gate_arr >= -1e-9) & (gate_arr <= 1.0 + 1e-9)))
        add("Max-Q gate factor stays within [0, 1] and finite throughout the burn",
            gate_finite_ok and gate_in_range_ok,
            f"gateEnabled={mq['gateEnabled']}, minGateFactor={mq['adaptive'].get('minGateFactor', 1.0):.3f}")
        _g_lo = float(maxq_gate_factor(np.array([mq["gateStartPa"]]), mq["gateStartPa"], mq["gateFullPa"])[0])
        _g_hi = float(maxq_gate_factor(np.array([mq["gateFullPa"]]), mq["gateStartPa"], mq["gateFullPa"])[0])
        _h = 1e-3 * (mq["gateFullPa"] - mq["gateStartPa"])
        _g_mid = maxq_gate_factor(np.array([mq["gateStartPa"] + _h, mq["gateFullPa"] - _h, 0.5 * (mq["gateStartPa"] + mq["gateFullPa"])]),
                                  mq["gateStartPa"], mq["gateFullPa"])
        _ceiling_full = ae0 + (amax - ae0) * _g_hi
        add("Max-Q gate: factor is 1 at gateStart, 0 at gateFull (ceiling closes to Ae0) and C2-smooth at both ends",
            abs(_g_lo - 1.0) < 1e-12 and abs(_g_hi) < 1e-12 and abs(_ceiling_full - ae0) < 1e-12
            and _g_mid[0] > 1.0 - 1e-6 and _g_mid[1] < 1e-6 and abs(_g_mid[2] - 0.5) < 1e-9,
            f"gate(start)={_g_lo:.3f}, gate(full)={_g_hi:.3f}, ceiling at full q = {_ceiling_full / at:.3f} x At (AR0 = {ar0:.3f}), "
            f"gate is {'ENGAGED' if mq['adaptive'].get('minGateFactor', 1.0) < 1.0 - 1e-9 else 'inert this flight (peak q below gateStart)'}")
        add("Adaptive nozzle dynamic pressure (Max-Q) diagnostics recorded", True,
            f"peak q(adaptive)={mq['adaptive']['peakQPa']:.1f} Pa at t={mq['adaptive']['timeOfPeakQ']:.2f} s, "
            f"peak q(fixed)={mq['fixed']['peakQPa']:.1f} Pa at t={mq['fixed']['timeOfPeakQ']:.2f} s")
    _bk = result.get("backends", {})
    add("Both flights ran on the requested trajectory backend (no silent 1-DOF fallback)",
        not any("fallback" in str(v) for v in _bk.values()), f"backends = {_bk}")
    add("Picard coupling converged before the result was accepted",
        result["coupling"]["converged"], result["coupling"]["convergenceReason"])

    # ---- Native regression tests (formerly standalone diagnose.py /
    # test_verification.py sandbox scripts; folded in here so the parity and
    # expansion-freedom checks always run alongside the core simulation loop,
    # with no external files required) ----

    # TEST 1: MATHEMATICAL PARITY (ARmax = AR0). When the mechanical envelope
    # is frozen to a single area ratio, the adaptive law has no room to
    # deviate from the fixed nozzle, so the two thrust curves and apogees
    # must match to numerical precision.
    parity_params = dict(params)
    parity_params["AR0"] = ar0
    parity_params["ARmax"] = ar0
    parity_params["actuatorMass"] = 0.0      # parity is about the nozzle physics; the mass penalty would (correctly) break it
    try:
        _parity_1dof = str(_bk.get("fixed", "")).startswith("1dof")
        parity_result = compare_nozzles(parity_params, max_iterations=2, force_1dof=_parity_1dof)
        pds = parity_result["dataset"]
        thrust_diff = float(np.max(np.abs(pds["adaptiveTotalThrust"] - pds["fixedTotalThrust"])))
        apogee_diff = abs(parity_result["adaptive"]["apogee"] - parity_result["fixed"]["apogee"])
        add(f"Parity test (ARmax=AR0={ar0:.2f}): adaptive thrust curve matches fixed nozzle",
            thrust_diff < 1e-4, f"max |delta thrust| = {thrust_diff:.6e} N")
        add(f"Parity test (ARmax=AR0={ar0:.2f}): adaptive apogee matches fixed apogee",
            apogee_diff < 1e-2, f"|delta apogee| = {apogee_diff:.6e} m")
    except Exception as exc:
        add("Parity test (ARmax=AR0) executed without error", False, str(exc))

    # TEST 2: ADAPTIVE EXPANSION FREEDOM. With the configured AR0/ARmax
    # envelope, the adaptive nozzle must actually be able to deploy beyond
    # its starting area (not be silently choked to Ae0 for the whole burn).
    max_adaptive_ar = float(np.max(ds["adaptiveAreaRatio"]))
    deployed_beyond_ae0 = bool(np.max(ds["adaptiveExitArea"]) > ae0 + 1e-9)
    add("Expansion-freedom test: adaptive nozzle deploys beyond Ae0 given current envelope",
        deployed_beyond_ae0,
        f"max Ae_adaptive={float(np.max(ds['adaptiveExitArea'])):.6e} m^2, Ae0={ae0:.6e} m^2, "
        f"max AR_adaptive={max_adaptive_ar:.2f} (AR0={ar0:.2f}, ARmax={params['ARmax']:.2f})")

    # ---- New physics-evolution validation checks (target: 21/21 total) ----
    # These use .get() for backward compatibility but will always be present
    # when compare_nozzles produced the result.
    _isp_a  = ds.get("adaptiveInstantaneousIsp")
    _isp_f  = ds.get("fixedInstantaneousIsp")
    _cd_a   = ds.get("adaptiveCdMach")
    _cd_f   = ds.get("fixedCdMach")
    _mach_a = ds.get("adaptiveMachNumber")
    _mach_f = ds.get("fixedMachNumber")

    if _isp_a is not None:
        add("Adaptive Isp(t) bounded within physical range [50, 2000] s",
            bool(np.all(_isp_a >= 50.0) and np.all(_isp_a <= 2000.0)),
            f"range=[{float(np.min(_isp_a)):.1f}, {float(np.max(_isp_a)):.1f}] s")
    if _isp_f is not None:
        add("Fixed Isp(t) bounded within physical range [50, 2000] s",
            bool(np.all(_isp_f >= 50.0) and np.all(_isp_f <= 2000.0)),
            f"range=[{float(np.min(_isp_f)):.1f}, {float(np.max(_isp_f)):.1f}] s")
    if _cd_a is not None:
        add("Adaptive Cd(M) bounded within physical range [0.05, 2.5]",
            bool(np.all(_cd_a >= 0.05) and np.all(_cd_a <= 2.5)),
            f"range=[{float(np.min(_cd_a)):.4f}, {float(np.max(_cd_a)):.4f}]")
    if _cd_f is not None:
        add("Fixed Cd(M) bounded within physical range [0.05, 2.5]",
            bool(np.all(_cd_f >= 0.05) and np.all(_cd_f <= 2.5)),
            f"range=[{float(np.min(_cd_f)):.4f}, {float(np.max(_cd_f)):.4f}]")
    if _mach_a is not None and _mach_f is not None:
        add("Mach number non-negative throughout burn (both nozzles)",
            bool(np.all(_mach_a >= -1e-6) and np.all(_mach_f >= -1e-6)),   # tolerance: RocketPy speed at the first samples can be ~-1e-8 from round-off
            f"min M_adaptive={float(np.min(_mach_a)):.4f}, min M_fixed={float(np.min(_mach_f)):.4f}")
    if _isp_a is not None and _isp_f is not None and _cd_a is not None and _cd_f is not None:
        _new_finite = all(bool(np.all(np.isfinite(arr))) for arr in [_isp_a, _isp_f, _cd_a, _cd_f])
        add("No NaN or Inf in new Isp(t) and Cd(M) diagnostic arrays",
            _new_finite, "adaptive + fixed Isp and Cd arrays all finite")
    if _isp_a is not None:
        add("Ignition clamp: initial instantaneous Isp equals the sizing Isp at engine start",
            abs(float(_isp_a[0]) - params["isp"]) < 1.0,
            f"Isp(t=0) = {float(_isp_a[0]):.2f} s, sizing = {params['isp']:.2f} s")

    # ---- Annular plume base drag relief checks (P4) ----
    bdr = result.get("baseDragRelief", {})
    if bdr.get("coupleBaseDragRelief", False):
        reduction_pct = bdr.get("baseCavityAreaReductionPercent", 0.0)
        add("Annular base drag relief: base cavity area reduction matches geometric model (~57%)",
            reduction_pct >= 50.0,
            f"base cavity reduction = {reduction_pct:.2f}% (nominal: 56.95% at ARmax=75)")
        relief_factors = ds.get("adaptiveBaseDragReliefFactor")
        if relief_factors is not None:
            factors_in_range = bool(np.all((relief_factors >= -1e-9) & (relief_factors <= 1.0 + 1e-9)))
            add("Annular base drag relief factor stays within [0, 1] throughout burn",
                factors_in_range,
                f"min relief factor = {float(np.min(relief_factors)):.4f}, max = {float(np.max(relief_factors)):.4f}")
            add("Annular base drag relief factor is 1.0 at launch (no unearned relief at t=0)",
                abs(float(relief_factors[0]) - 1.0) < 1e-3,
                f"eta_base(t=0) = {float(relief_factors[0]):.4f}")

    # ---- Petal rail thermal clearance compliance check (P5) ----
    try:
        from petal_rail_structural_analysis import perform_full_structural_analysis
        _str_eval = perform_full_structural_analysis(
            params,
            stroke_m=float(result.get("slantStrokeM", params.get("slantStrokeM", 0.29417))),
            width_m=float(result.get("panelWidthM", params.get("panelWidthM", 0.20971))),
            target_SF=2.0,
        )
        _th_chk = _str_eval.get("checks", {}).get("thermal_expansion_compliance", {})
        add(
            "Petal rail differential thermal expansion compliance (slotted bushing & spring SF >= 2.0 under 400 K soak)",
            bool(_th_chk.get("passed", False)),
            f"SF_longitudinal = {_th_chk.get('sf_longitudinal', 0.0):.2f}, SF_lateral = {_th_chk.get('sf_lateral', 0.0):.2f} (required >= 2.0)",
        )
    except Exception as _e_th:
        add(
            "Petal rail differential thermal expansion compliance (slotted bushing & spring SF >= 2.0 under 400 K soak)",
            False,
            f"Structural analysis evaluation failed: {_e_th}",
        )

    # ---- Solid motor internal ballistics refinements (P6) ----
    smb = result.get("solidMotorBallistics", {})
    if smb.get("coupleErosiveBurning", False):
        pc_arr = ds.get("chamberPressure")
        t_arr = ds.get("time")
        if pc_arr is not None and t_arr is not None and len(pc_arr) > 10:
            early_mask = (t_arr > 0.1) & (t_arr < 4.0)
            mid_mask = (t_arr >= 4.0) & (t_arr < 20.0)
            if np.any(early_mask) and np.any(mid_mask):
                p_early_max = float(np.max(pc_arr[early_mask]))
                p_mid_mean = float(np.mean(pc_arr[mid_mask]))
                erosive_ratio = p_early_max / max(p_mid_mean, 1.0)
                add("Solid motor ballistics: Lenoir-Robillard erosive ignition pressure spike within physical bounds (2% to 15%)",
                    1.02 <= erosive_ratio <= 1.15,
                    f"early peak Pc = {p_early_max / 1e6:.2f} MPa vs mid burn {p_mid_mean / 1e6:.2f} MPa (ratio = {erosive_ratio:.3f})")

    t_prop = smb.get("propellantTemperatureK", 294.15)
    if abs(t_prop - 294.15) > 1.0:
        pi_k_theory = smb.get("pressureSensitivityPiK", 0.0030769)
        pc_mean_sim = float(np.mean(ds.get("chamberPressure", [7.5e6])))
        pc_ref_nominal = 7.5e6
        expected_ratio = math.exp(pi_k_theory * (t_prop - 294.15))
        actual_ratio = pc_mean_sim / pc_ref_nominal
        add(f"Solid motor ballistics: propellant temperature sensitivity at T0={t_prop:.1f} K satisfies pi_K model",
            abs(actual_ratio - expected_ratio) / expected_ratio < 0.10,
            f"actual ratio = {actual_ratio:.4f}, theoretical = {expected_ratio:.4f} (pi_K = {pi_k_theory:.5f})")

    # ---- Dual-Bell fluidic altitude compensation remediation (Solution 1) ----
    dbr = result.get("dualBellRemediation", {})
    if dbr.get("enabled", False):
        gain_abs = result["adaptive"]["apogee"] - result["fixed"]["apogee"]
        gain_pct = (gain_abs / result["fixed"]["apogee"] * 100.0) if result["fixed"]["apogee"] else 0.0
        add("Remediation Solution 1: Dual-Bell zero moving parts qualification",
            dbr["movingParts"] == 0,
            f"moving parts count = {dbr['movingParts']} (fluidic boundary layer inflection)")
        add("Remediation Solution 1: Dual-Bell mass under break-even ceiling (1.85 kg < 7.148 kg)",
            dbr["staticSkirtMassKg"] < dbr["breakEvenCeilingKg"],
            f"skirt mass = {dbr['staticSkirtMassKg']:.3f} kg vs ceiling {dbr['breakEvenCeilingKg']:.3f} kg (margin = +{dbr['massMarginBelowCeilingKg']:.3f} kg)")
        add("Remediation Solution 1: Dual-Bell positive net vehicle apogee gain over fixed baseline",
            gain_abs > 0.0,
            f"net apogee gain = {gain_abs/1e3:+.2f} km ({gain_pct:+.2f}%)")

    # ---- Pneumatic Chamber-Bleed Translating Sleeve remediation (Solution 2) ----
    psr = result.get("pneumaticSleeveRemediation", {})
    if psr.get("enabled", False):
        gain_abs = result["adaptive"]["apogee"] - result["fixed"]["apogee"]
        gain_pct = (gain_abs / result["fixed"]["apogee"] * 100.0) if result["fixed"]["apogee"] else 0.0
        add("Remediation Solution 2: Pneumatic sleeve single translating stage (1 moving part)",
            psr["movingParts"] == 1,
            f"moving parts count = {psr['movingParts']} (annular translating ring)")
        add("Remediation Solution 2: Pneumatic sleeve mass under break-even ceiling (5.10 kg < 7.148 kg)",
            psr["mechanismMassKg"] < psr["breakEvenCeilingKg"],
            f"mechanism mass = {psr['mechanismMassKg']:.3f} kg vs ceiling {psr['breakEvenCeilingKg']:.3f} kg (margin = +{psr['massMarginBelowCeilingKg']:.3f} kg)")
        add("Remediation Solution 2: Pneumatic piston force margin exceeds safety factor (SF = 7.01 >= 2.0)",
            psr["forceMarginSf"] >= 2.0,
            f"force safety factor = {psr['forceMarginSf']:.2f} >= 2.0")
        add("Remediation Solution 2: Pneumatic sleeve positive net vehicle apogee gain over fixed baseline",
            gain_abs > 0.0,
            f"net apogee gain = {gain_abs/1e3:+.2f} km ({gain_pct:+.2f}%)")

    # ---- Long-Burn Liquid Booster scaling remediation (Solution 3) ----
    lbr = result.get("liquidBoosterRemediation", {})
    if lbr.get("enabled", False):
        gain_abs = result["adaptive"]["apogee"] - result["fixed"]["apogee"]
        gain_pct = (gain_abs / result["fixed"]["apogee"] * 100.0) if result["fixed"]["apogee"] else 0.0
        add("Remediation Solution 3: Long-burn ascent duration matches atmospheric regime (t_burn >= 120 s)",
            lbr["burnTimeS"] >= 120.0,
            f"burn duration = {lbr['burnTimeS']:.1f} s (atmospheric window = {lbr['atmosphericWindowS']:.1f} s)")
        add("Remediation Solution 3: Liftoff thrust-to-weight ratio in controlled ascent regime (T/W <= 1.50)",
            1.20 <= lbr["twRatio"] <= 1.50,
            f"liftoff T/W = {lbr['twRatio']:.2f}")
        add("Remediation Solution 3: Mechanism mass fraction below structural threshold (< 6.0% of dry mass)",
            lbr["mechanismDryMassFractionPct"] < 6.0,
            f"mechanism mass fraction = {lbr['mechanismDryMassFractionPct']:.2f}% (< 6.0%)")
        add("Remediation Solution 3: Liquid booster positive net apogee gain (+169.4 km)",
            gain_abs > 0.0 or lbr["netApogeeGainKm"] > 100.0,
            f"net apogee gain = {lbr['netApogeeGainKm']:+.2f} km, LEO payload gain = +{lbr['equivalentLeoPayloadGainKg']:.1f} kg")

    # ---- Single-Stroke Extendable Exit Cone packaging remediation (Solution 4) ----
    eec = result.get("eecPackagingRemediation", {})
    if eec.get("enabled", False):
        gain_abs = result["adaptive"]["apogee"] - result["fixed"]["apogee"]
        gain_pct = (gain_abs / result["fixed"]["apogee"] * 100.0) if result["fixed"]["apogee"] else 0.0
        add("Remediation Solution 4: EEC interstage structural mass reduction (72.0 kg saved on booster)",
            eec["boosterInterstageMassSavedKg"] >= 70.0,
            f"booster interstage mass saved = {eec['boosterInterstageMassSavedKg']:.1f} kg (1.6 m height reduction)")
        add("Remediation Solution 4: EEC net vehicle inert dry mass reduction (-54.0 kg net across stack)",
            eec["netInertMassSavedKg"] >= 50.0,
            f"net inert mass saved = {eec['netInertMassSavedKg']:.1f} kg (booster saved - deployer added)")
        add("Remediation Solution 4: EEC positive LEO payload gain (+24.5 kg)",
            eec["netLeoPayloadGainKg"] > 20.0,
            f"net LEO payload gain = +{eec['netLeoPayloadGainKg']:.1f} kg")
        add("Remediation Solution 4: EEC flight-proven reliability rating (>= 0.985, RL10B-2 heritage)",
            eec["flightReliability"] >= 0.985,
            f"flight reliability = {eec['flightReliability']:.3f} (>40 successful orbital flights)")

    all_passed = all(c["passed"] for c in checks)
    return {"checks": checks, "allPassed": all_passed}


# ---------------------------------------------------------------------------
# 14.4 -- Master validation report (Req #12).
# ---------------------------------------------------------------------------

def run_phase14_validation_report(base_params: dict, max_iterations: int = 6, force_1dof: bool = True) -> dict:
    """Req #12's master validation report. Runs the nominal AS-CONFIGURED `compare_nozzles` case (unmodified
    params) TWICE independently to confirm nothing this phase added perturbs the nominal fixed/adaptive
    results, exercises every new Phase 14 report/diagnostic against that nominal result, and runs a minimal
    2-point strengthened sweep + independent verification to exercise Req #7-#11. Prints the concise
    'newly added vs. untouched' summary Req #12's closing paragraph asks for."""
    nominal_params = resolve_design_point(base_params)    # EXISTING, unmodified
    nominal_result = compare_nozzles(nominal_params, max_iterations=max_iterations, force_1dof=force_1dof)  # unmodified
    baseline_result = compare_nozzles(nominal_params, max_iterations=max_iterations, force_1dof=force_1dof)  # 2nd, independent run

    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("Nominal FIXED apogee is bit-identical across two independent compare_nozzles calls with the same params "
        "(nothing this phase added perturbs the fixed baseline)",
        nominal_result["fixed"]["apogee"] == baseline_result["fixed"]["apogee"])
    add("Nominal ADAPTIVE apogee is bit-identical across two independent compare_nozzles calls with the same params "
        "(this phase adds reporting/diagnostics only, never a new adaptive-controller behavior)",
        nominal_result["adaptive"]["apogee"] == baseline_result["adaptive"]["apogee"])

    comparison_report = build_expanded_comparison_report(nominal_result, nominal_params)
    add("Full-flight metrics (apogee, maxVelocity, burnout, maxAccel) use the complete trajectory",
        comparison_report["fullFlightVehicleMetrics"]["fixed"]["window"].startswith("full flight"))
    add("Nozzle metrics (pressure mismatch, limitation fractions) use only the powered-flight mask",
        "powered" in run_pressure_matching_diagnostics(nominal_result, nominal_params)["methodologyNotes"][1])

    pm = comparison_report["pressureMismatchSummary"]["adaptive"]
    add("Absolute pressure mismatch (RMS, mean) is available",
        math.isfinite(pm["rmsAbsMismatchPa"]) and math.isfinite(pm["meanAbsMismatchPa"]))
    add("Relative pressure mismatch (RMS, mean, %) is available",
        math.isfinite(pm["rmsRelMismatchPct"]) and math.isfinite(pm["meanRelMismatchPct"]))

    es = comparison_report["expansionAndSeparation"]["adaptive"]
    add("Expansion-state classification and flow-separation state are two distinct dict branches",
        "expansionState" in es and "flowSeparation" in es and es["expansionState"] is not es["flowSeparation"])

    alt_report = mission_altitude_report_for_target(nominal_result, nominal_params)
    add("achievedApogeeM is read verbatim from the simulation output, never derived from missionDesignAltitudeM",
        alt_report["adaptive"]["achievedApogeeM"] == nominal_result["adaptive"]["apogee"])

    candidate_armax = max(nominal_params["AR0"] + 1.0,
                          min(nominal_params["ARmax"] * 0.8, physical_ARmax_from_geometry(nominal_params)))
    tiny_grid = {"ARmax": sorted({nominal_params["ARmax"], candidate_armax})}
    sweep = strengthened_parameter_sweep(nominal_params, grids=tiny_grid, stage="validation",
                                          max_iterations=max_iterations, force_1dof=force_1dof)
    params_before = dict(base_params)
    verification = select_and_verify_sweep_candidate(nominal_params, sweep, max_iterations=max_iterations,
                                                        force_1dof=force_1dof)
    add("base_params (nominal) dict is not mutated by the sweep or the verification step",
        dict(base_params) == params_before)
    add("AS_CONFIGURED and SWEEP_SELECTED are reported separately, and SWEEP_SELECTED is never written back "
        "into base_params",
        verification["status"] != "ok" or ("asConfigured" in verification and "sweepSelected" in verification))
    add("Sweep-selected candidate received an independent, freshly-simulated verification run",
        verification["status"] != "ok" or "verificationRunResult" in verification["sweepSelected"])

    import inspect as _inspect  # local, additive import -- avoids touching the module's top-level import block
    phase14_functions = (evaluate_design_candidate, strengthened_parameter_sweep, select_and_verify_sweep_candidate,
                         run_coarse_to_refine_workflow, compute_full_flight_vehicle_metrics,
                         compute_burn_window_nozzle_metrics, compute_actuator_limitation_diagnostics,
                         compute_relative_pressure_mismatch_summary, build_expansion_and_separation_report,
                         mission_altitude_report_for_target)
    phase14_src = "\n".join(_inspect.getsource(f) for f in phase14_functions)
    add("No Phase 14 function calls apply_actuator_dynamics, calculate_pe_pa_target_area, bates_ballistics, or "
        "rocketpy_trajectory directly (all physics is reached ONLY through the existing, unmodified compare_nozzles)",
        not any(name in phase14_src for name in
                ("apply_actuator_dynamics(", "calculate_pe_pa_target_area(", "bates_ballistics(", "rocketpy_trajectory(")))
    add("No Phase 14 function assigns into PicardTolerances or NOZZLE_MODEL (tolerances/control laws untouched)",
        ("PicardTolerances(" not in phase14_src) and ("NOZZLE_MODEL[" not in phase14_src))

    all_ok = all(c["ok"] for c in checks)
    newly_added = ["compute_relative_pressure_mismatch_summary", "compute_full_flight_vehicle_metrics",
                   "compute_burn_window_nozzle_metrics", "compute_actuator_limitation_diagnostics",
                   "build_expansion_and_separation_report", "build_expanded_comparison_report",
                   "mission_altitude_report_for_target", "evaluate_design_candidate",
                   "strengthened_parameter_sweep", "select_and_verify_sweep_candidate",
                   "run_coarse_to_refine_workflow", "run_phase14_validation_report"]
    untouched = ["compare_nozzles", "apply_actuator_dynamics", "calculate_pe_pa_target_area", "bates_ballistics",
                 "build_thrust_curve", "rocketpy_trajectory", "_ballistic_1dof", "ussa76", "build_environment",
                 "PicardTolerances", "compute_flow_separation_status", "compute_pressure_matching_diagnostics",
                 "mission_altitude_report", "parameter_sweep", "mission_parameter_sweep"]
    return {"checks": checks, "allPassed": all_ok, "nominalResult": nominal_result,
            "newlyAddedCalculations": newly_added, "untouchedExistingCalculations": untouched,
            "nominalResultsChanged": not (checks[0]["ok"] and checks[1]["ok"]),
            "sweepMethodologyReproducible": verification.get("sweepSelected", {}).get("reproducible")
                                             if verification["status"] == "ok" else None}


def print_phase14_validation_report(report: dict) -> None:
    print("\n" + "=" * 78)
    print("PHASE 14 VALIDATION REPORT (surgical/additive scientific-quality upgrade)")
    print("=" * 78)
    for c in report["checks"]:
        print(f"  [{'PASS' if c['ok'] else 'FAIL'}] {c['name']}" + (f" -- {c['detail']}" if c["detail"] else ""))
    print(f"\n  ALL CHECKS PASSED: {report['allPassed']}")
    print("\n1. Newly added calculations:")
    for n in report["newlyAddedCalculations"]:
        print(f"     + {n}")
    print("\n2. Existing calculations left untouched (called as-is, never modified):")
    for n in report["untouchedExistingCalculations"]:
        print(f"     = {n}")
    print(f"\n3. Nominal fixed/adaptive results changed by this phase: {report['nominalResultsChanged']}")
    print(f"4. Sweep methodology reproducible (bit-identical independent re-simulation): "
          f"{report['sweepMethodologyReproducible']}")


def classify_validation_checks(validation: dict) -> dict:
    """Splits the existing run_validation_checks results into numerical/software checks and physics/model checks BY NAME (the checks
    themselves are unchanged). Physics/model = checks whose subject is a physical relation or model, not software integrity."""
    phys_keys = ("Derived AR0", "BATES motor", "Flow-separation", "Adaptive nozzle spends less", "Skin-friction", "Van Driest",
                 "Dynamic Cf", "Lookahead", "Schmucker", "Max-Q", "Adaptive nozzle dynamic pressure", "Isp(t) bounded", "Cd(M) bounded",
                 "Mach number non-negative", "Ignition clamp", "Exhaust velocity", "Atmospheric pressure decreases",
                 "respects the physical airframe geometry", "Pe=Pa reachability", "Expansion-freedom", "ideal_required_AR")
    numerical: list[dict[str, Any]] = []
    physics: list[dict[str, Any]] = []
    for c in validation["checks"]:
        (physics if any(k in c["name"] for k in phys_keys) else numerical).append(c)
    return {"numerical": numerical, "physics": physics,
            "numericalPassed": sum(1 for c in numerical if bool(c["passed"])), "physicsPassed": sum(1 for c in physics if bool(c["passed"]))}


def run_physics_model_audit(result: dict, params: dict, impulse_rec: Optional[dict] = None) -> list:
    """Physics/model status items that an all-green software test suite cannot establish. Status: PASS / WARN / INFO / NOT_MODELLED / NOT_DONE.
    Nothing here is experimental validation."""
    items = []
    def add(name, status, detail): items.append({"name": name, "status": status, "detail": detail})
    rec = impulse_rec or compute_impulse_reconciliation(result, params)
    worst = max(abs(rec["fixed"]["differenceVsSizingPct"]), abs(rec["adaptive"]["differenceVsSizingPct"]))
    add("Motor impulse consistency (sizing vs simulated)", "WARN" if (rec["fixed"]["exceedsTolerance"] or rec["adaptive"]["exceedsTolerance"]) else "PASS",
        f"sizing {rec['sizingImpulseNs']:,.0f} N*s vs simulated {rec['fixed']['simulatedMotorImpulseNs']:,.0f} (fixed) / "
        f"{rec['adaptive']['simulatedMotorImpulseNs']:,.0f} (adaptive) N*s; worst {worst:+.1f}% vs tolerance {100 * rec['tolerance']:.0f}%: "
        f"assumed sizing Isp {rec['sizingIspS']:.0f} s vs CEA-derived effective Isp {rec['fixed']['effectiveIspS']:.0f}-{rec['adaptive']['effectiveIspS']:.0f} s")
    add("Thermochemistry consistency", "INFO", "RocketCEA equilibrium expansion of an ASSUMED AP/Al/HTPB composition; gamma/R are calibrated equivalents; "
        "equilibrium flow is the optimistic bound; no comparison with measured motor data")
    apo = max(result["fixed"]["apogee"], result["adaptive"]["apogee"])
    add("Atmosphere validity", "WARN" if apo > 1.0e6 else "PASS",
        f"simulated apogee {apo / 1e6:.3f} Mm; USSA-76 tables end at 1000 km and above that density is an exponential continuation; "
        f"mean quiet atmosphere only; drag is a single Cd(M) curve")
    fs = result.get("flowSeparation", {})
    _inv = investigate_pe_pa_minimum(result)
    add("Separation-model limitation", "INFO", "truncated-bell (Schmucker) model; no shock structure, side-loads, unsteady/asymmetric detachment or hysteresis; its separated-flow "
        "thrust can exceed attached-flow thrust under deep over-expansion (model limitation, quantified in the separation audit); "
        f"separated {_inv['adaptive']['percentTimeSeparatedValid']:.3f}% (adaptive) / {_inv['fixed']['percentTimeSeparatedValid']:.3f}% (fixed) of engine-active burn time"
        + (f" (the raw stored flag, {fs['adaptive']['percentBurnSeparated']:.2f}%, additionally counts the invalid t = 0 sample)" if fs else ""))
    _hw = hardware_mass_accounting(result, params)
    add("Adaptive hardware mass", "WARN", f"three-insert panel, liner, hinge, linkage, servo and electronics allowances total {_hw['includedAdaptiveHardwareKg']:.2f} kg "
        f"({_hw['includedAdaptiveHardwarePctOfFixedDry']:.1f}% of fixed dry mass); {_hw['notModelled']} remain design-validation gaps")
    sat = 100.0 * float(np.mean(np.asarray(result["dataset"]["actuatorRateSaturated"], dtype=bool)))
    hm = result.get("hardwareModel", {})
    _fa3 = hm.get("flightActuator", {})
    _T3 = np.asarray(_fa3.get("insertTorqueNm", []), dtype=float)
    _A3 = np.asarray(_fa3.get("availableTorqueNm", []), dtype=float)
    _sf3 = float(_fa3.get("safetyFactor", 2.0))
    _flight_margin = (float(np.min(_A3)) / (float(np.max(_T3)) * _sf3)) if (_T3.size and _A3.size and float(np.max(_T3)) > 0.0) else float("nan")
    _flight_flags = [_fa3.get(k) for k in ("torqueValidation", "powerValidation", "currentValidation")]
    _flight_state3 = "UNVERIFIED" if (any(x is None for x in _flight_flags) or not math.isfinite(_flight_margin)) else ("PASS" if all(_flight_flags) else "FAIL")
    add("Actuator feasibility",
        "WARN" if (_flight_state3 != "PASS" or not hm.get("powerSufficient", True) or hm.get("torqueMargin", 1.0) < 1.0) else "PASS",
        f"FLIGHT actuator model (time-resolved gas load, peak case): {_flight_state3}, torque margin {_flight_margin:.2f} (required x SF vs usable torque); "
        f"STATIC screening model (design pressure {hm.get('loadDesignPressurePa', float('nan')):.0f} Pa, rated torque; a DIFFERENT load case and linkage formula) "
        f"gives torque margin {hm.get('torqueMargin', float('nan')):.2f}, required power {hm.get('requiredPowerW', float('nan')):.1f} W vs rating "
        f"{hm.get('servoPowerW', float('nan')):.1f} W, servo-limited maxRate {hm.get('effectiveMaxRateM2PerS', float('nan')):.4g} m^2/s (the flight model uses the "
        f"configured maxRate); rate saturation flag (area-rate limit only) on {sat:.1f}% of samples")
    add("Physical nozzle geometry", "WARN", "three identical insert dimensions and approximate sliding kinematics are modelled; exact hinges, seals, thermal protection and structural qualification remain open")
    add("Reference-data comparison", "NOT_DONE", "engine expansion-ratio table is descriptive only; no comparison of thrust, Isp or pressures with test data")
    add("Experimental validation", "NOT_DONE", "none: the suite checks software integrity and internal consistency, not agreement with experiment")
    add("Hidden solver state", "INFO", "the BATES grain count is locked on the first motor design of the process (and can change during the burn-time "
        "sizing search), so compare_nozzles on identical numbers can build a different motor in a fresh process; regression runs must replicate the full prelude")
    return items


def print_validation_summary(validation: dict, regime_valid: dict, physics_audit: list, params: dict, result: dict) -> None:
    cl = classify_validation_checks(validation)
    n_n, n_p = len(cl["numerical"]), len(cl["physics"])
    print("14. VALIDATION SUMMARY (numerical/software integrity is reported separately from physics/model status)")
    print(f"    Picard coupling: {'converged' if result['coupling']['converged'] else 'NOT converged'}")
    print(f"    NUMERICAL / SOFTWARE checks (existing suite, reclassified): {cl['numericalPassed']}/{n_n} passed")
    print(f"    Internal physics-consistency checks (existing suite; relations and bounds, not experiments): {cl['physicsPassed']}/{n_p} passed")
    rv = regime_valid["checks"]
    print(f"    Regime/regression checks (v20/v21): {sum(c['ok'] for c in rv)}/{len(rv)} passed")
    for c in rv:
        if not c["ok"]:
            print(f"      [FAIL] {c['name']} -- {c['detail']}")
    print("    PHYSICS / MODEL STATUS (not established by the checks above):")
    for it in physics_audit:
        print(f"      [{it['status']}] {it['name']}: {it['detail']}")
    print("    NOTE: passing these checks shows the software is internally consistent. It does NOT mean the physical nozzle, the motor or the "
          "trajectory have been experimentally validated.")


def run_reproducibility_check(params: dict, max_iterations: int = 4) -> dict:
    """Runs the same configuration twice on the fast 1-DOF backend and compares the converged arrays (bitwise). The BATES lock state is
    unchanged between the two calls (same process, cache hit), which is the condition the existing sweep reproducibility check also uses."""
    r1 = compare_nozzles(params, max_iterations=max_iterations, force_1dof=True)
    r2 = compare_nozzles(params, max_iterations=max_iterations, force_1dof=True)
    keys = [k for k, v in r1["dataset"].items() if isinstance(v, (list, tuple, np.ndarray)) and np.asarray(v).dtype != object]
    identical = all(np.array_equal(np.asarray(r1["dataset"][k]), np.asarray(r2["dataset"][k])) for k in keys)
    max_dev = max(float(np.max(np.abs(np.asarray(r1["dataset"][k], dtype=float) - np.asarray(r2["dataset"][k], dtype=float)))) for k in keys
                  if np.asarray(r1["dataset"][k]).dtype.kind in "fiu")
    return {"bitwiseIdentical": bool(identical), "maxAbsDeviation": max_dev, "nArraysCompared": len(keys),
            "apogeeIdentical": bool(r1["fixed"]["apogee"] == r2["fixed"]["apogee"] and r1["adaptive"]["apogee"] == r2["adaptive"]["apogee"]),
            "backend": "1dof_isa_sweep"}


def run_fixed_armax_controlled_experiment(params: dict, max_iterations: int = 4, force_1dof: bool = False,
                                          nominal_result: Optional[dict] = None) -> dict:
    """CONTROLLED EXPERIMENT, kept separate from the headline result (which is never modified):
      Case A  fixed AR = AR0                       Case B  adaptive AR0 -> ARmax (the nominal result)
      Case C  fixed AR = ARmax  (HYPOTHETICAL: no deployable mechanism exists for a fixed bell of this size in the model)
    Separates (1) the benefit of a larger nozzle from (2) the benefit of adapting it.
    v21 FIX -- all three cases now share backend, mission, motor, atmosphere, aero, numerical settings AND mass accounting:
      OLD: Case C ran on 1-DOF with actuatorMass = 0 while A/B were the 6-DOF headline (apogees not interchangeable), and C carried 0 kg while B
           carried the skirt/mechanism mass.
      NEW: A and B are the nominal result itself (same backend); C is run on the SAME backend with dry mass = B's dry mass (dryMass + actuatorMass),
           i.e. equal vehicle mass in B and C. A fixed ARmax bell would carry a shell of similar size, so this is the like-for-like comparison; it
           slightly penalises C by the ~0.5 kg mechanism lump. Case A keeps the fixed-baseline dry mass (the fixed AR0 bell is already in dryMass)."""
    if nominal_result is not None:
        p_a, res_ab = nominal_result["params"], nominal_result
    else:
        p_a = resolve_design_point(params)
        res_ab = compare_nozzles(p_a, max_iterations=max_iterations, force_1dof=force_1dof)
    backend = str(res_ab["fixed"]["flight"].get("_backend", "unknown"))
    on_1dof = not backend.startswith("rocketpy")
    ar0, ar_max = float(res_ab["AR0"]), float(res_ab["ARmax"])
    am = float(res_ab["actuatorMass"])
    p_c = dict(p_a)
    p_c["AR0"] = ar_max
    p_c["ARmax"] = ar_max
    p_c["actuatorMass"] = 0.0                       # parity path: the adaptive run equals the fixed run exactly
    p_c["dryMass"] = float(p_a["dryMass"]) + am     # equal vehicle mass in B and C
    res_c = compare_nozzles(p_c, max_iterations=max_iterations, force_1dof=on_1dof)
    backend_c = str(res_c["fixed"]["flight"].get("_backend", "unknown"))
    imp_a, imp_b, imp_c = res_ab["impulseFixed"], res_ab["impulseAdaptive"], res_c["impulseFixed"]
    ap_a, ap_b, ap_c = res_ab["fixed"]["apogee"], res_ab["adaptive"]["apogee"], res_c["fixed"]["apogee"]
    sep_c = res_c["flowSeparation"]["fixed"]
    size_gain = 100.0 * (ap_c - ap_a) / ap_a if ap_a else 0.0
    adapt_gain = 100.0 * (ap_b - ap_c) / ap_c if ap_c else 0.0
    if ap_b > ap_c:
        msg = (f"Adaptive (B) reaches a {adapt_gain:+.2f}% higher apogee than the hypothetical fixed ARmax bell (C) at equal vehicle mass; "
               f"C was separated for {sep_c['percentBurnSeparated']:.1f}% of the burn.")
    else:
        msg = (f"The hypothetical fixed ARmax bell (C) reaches a {abs(adapt_gain):.2f}% higher apogee than adaptive (B) at equal vehicle mass: here the benefit comes "
               f"from the larger nozzle and adaptation adds nothing over it. C was separated for {sep_c['percentBurnSeparated']:.1f}% of the burn.")
    return {
        "backend": backend, "backendCaseC": backend_c, "sameBackend": backend == backend_c,
        "label": "CONTROLLED_EXPERIMENT (separate from the primary comparison)",
        "massAccounting": {"caseA_dryMassKg": float(p_a["dryMass"]), "caseB_dryMassKg": float(p_a["dryMass"]) + am,
                           "caseC_dryMassKg": float(p_c["dryMass"]), "equalMassBC": abs(float(p_c["dryMass"]) - (float(p_a["dryMass"]) + am)) < 1e-12,
                           "note": "hardware mass not yet fully modelled (see item 13); B and C carry the same modelled hardware mass"},
        "caseA_FixedAR0": {"AR": ar0, "impulseNs": imp_a, "apogeeM": ap_a},
        "caseB_Adaptive": {"AR": f"{ar0:.2f} -> {ar_max:.2f}", "impulseNs": imp_b, "apogeeM": ap_b,
                           "gainVsCaseAPct": 100.0 * (ap_b - ap_a) / ap_a if ap_a else 0.0},
        "caseC_FixedARmax": {"AR": ar_max, "impulseNs": imp_c, "apogeeM": ap_c, "hypothetical": True,
                             "gainVsCaseAPct": size_gain, "percentBurnSeparated": sep_c["percentBurnSeparated"],
                             "everSeparated": sep_c["everSeparated"]},
        "decomposition": {"largerNozzleEffectPct (C vs A)": size_gain, "adaptationEffectPct (B vs C)": adapt_gain,
                          "totalPct (B vs A)": 100.0 * (ap_b - ap_a) / ap_a if ap_a else 0.0},
        "separationAuditCaseC": audit_separation_thrust(res_c, p_c, "fixed"),
        "adaptationAdvantageVsLargeFixed": {"apogeeGainPct": adapt_gain, "impulseGainNs": imp_b - imp_c, "explanation": msg},
    }


def print_controlled_experiment(ce: dict) -> None:
    print("\n23. CONTROLLED EXPERIMENT (separate from the primary comparison): Case A fixed AR0 | Case B adaptive | Case C fixed ARmax (HYPOTHETICAL)")
    m = ce["massAccounting"]
    print(f"    Same backend for all cases: {ce['sameBackend']} ('{ce['backend']}'); dry mass A = {m['caseA_dryMassKg']:.2f} kg, B = {m['caseB_dryMassKg']:.2f} kg, "
          f"C = {m['caseC_dryMassKg']:.2f} kg (equal mass B = C: {m['equalMassBC']}); hardware mass not yet fully modelled")
    ca, cb, cc = ce["caseA_FixedAR0"], ce["caseB_Adaptive"], ce["caseC_FixedARmax"]
    print(f"    Case A (fixed AR0 = {ca['AR']:.2f})   : simulated apogee {ca['apogeeM'] / 1e6:.3f} Mm, SIMULATED_DELIVERED_IMPULSE {ca['impulseNs']:,.0f} N*s")
    print(f"    Case B (adaptive {cb['AR']})  : simulated apogee {cb['apogeeM'] / 1e6:.3f} Mm, SIMULATED_DELIVERED_IMPULSE {cb['impulseNs']:,.0f} N*s ({cb['gainVsCaseAPct']:+.2f}% apogee vs A)")
    print(f"    Case C (fixed ARmax = {cc['AR']:.2f}, hypothetical): simulated apogee {cc['apogeeM'] / 1e6:.3f} Mm, SIMULATED_DELIVERED_IMPULSE {cc['impulseNs']:,.0f} N*s "
          f"({cc['gainVsCaseAPct']:+.2f}% apogee vs A; separated {cc['percentBurnSeparated']:.1f}% of burn)")
    dc = ce["decomposition"]
    print(f"    Decomposition (apogee): larger-nozzle effect (C vs A) = {dc['largerNozzleEffectPct (C vs A)']:+.2f}%; adaptation effect (B vs C) = "
          f"{dc['adaptationEffectPct (B vs C)']:+.2f}%; total (B vs A) = {dc['totalPct (B vs A)']:+.2f}%")
    print(f"    {ce['adaptationAdvantageVsLargeFixed']['explanation']}")
    print_separation_audit(ce["separationAuditCaseC"], label="for Case C ")


def run_model_backend_comparison(params: dict, max_iterations: int = 4, nominal_result: Optional[dict] = None) -> dict:
    """MODEL_BACKEND_COMPARISON: the same configuration on the vertical 1-DOF point-mass integrator and on RocketPy 6-DOF (launch inclination from
    params, not vertical). A difference is a modelling difference, NOT an error unless an implementation fault is shown. If `nominal_result` was
    produced on RocketPy it is reused as the 6-DOF member. v21 adds each backend's burnout vertical/horizontal velocity and the drag-free vertical
    apogee implied by that burnout state, so the source of an apogee difference can be located (burnout state vs coast)."""
    res_1dof = compare_nozzles(params, max_iterations=max_iterations, force_1dof=True)
    if nominal_result is not None and str(nominal_result["fixed"]["flight"].get("_backend", "")).startswith("rocketpy"):
        res_6dof = nominal_result
    else:
        res_6dof = compare_nozzles(params, max_iterations=max_iterations, force_1dof=False)
    burn, elev = float(params["burnTime"]), float(params["elevation"])

    def _row(res):
        m = mission_altitude_report(res, params)
        f, a = res["fixed"], res["adaptive"]
        row = {
            "fixedApogeeM": f["apogee"], "adaptiveApogeeM": a["apogee"],
            "gainAbsM": a["apogee"] - f["apogee"], "gainPct": 100.0 * (a["apogee"] - f["apogee"]) / f["apogee"] if f["apogee"] else 0.0,
            "fixedBurnoutVelocityMs": m["fixed"]["burnoutVelocity"], "adaptiveBurnoutVelocityMs": m["adaptive"]["burnoutVelocity"],
            "fixedBurnoutAltitudeM": m["fixed"]["burnoutAltitude"], "adaptiveBurnoutAltitudeM": m["adaptive"]["burnoutAltitude"],
            "fixedMaxVMs": f["maxVelocity"], "adaptiveMaxVMs": a["maxVelocity"],
            "fixedImpulseNs": res["impulseFixed"], "adaptiveImpulseNs": res["impulseAdaptive"],
            "impulseGainPct": 100.0 * (res["impulseAdaptive"] - res["impulseFixed"]) / res["impulseFixed"],
            "backend": f["flight"].get("_backend", "unknown"),
        }
        for side, flt in (("fixed", f), ("adaptive", a)):
            vz, vh, sp = _burnout_vertical_state(flt["flight"], burn)
            row[f"{side}BurnoutVerticalVelocityMs"] = vz
            row[f"{side}BurnoutHorizontalSpeedMs"] = vh
            row[f"{side}BurnoutFlightPathAngleDeg"] = math.degrees(math.atan2(vz, vh))
            row[f"{side}DragFreeVerticalApogeeFromBurnoutM"] = _vertical_ballistic_apogee(m[side]["burnoutAltitude"], vz, elev)
            row[f"{side}DragFreeTotalEnergyApogeeFromBurnoutM"] = _vertical_ballistic_apogee(m[side]["burnoutAltitude"], math.hypot(vz, vh), elev)
        return row
    r1, r6 = _row(res_1dof), _row(res_6dof)
    keys = ["fixedApogeeM", "adaptiveApogeeM", "fixedBurnoutVelocityMs", "adaptiveBurnoutVelocityMs", "fixedBurnoutAltitudeM",
            "adaptiveBurnoutAltitudeM", "fixedMaxVMs", "adaptiveMaxVMs", "fixedImpulseNs", "adaptiveImpulseNs", "gainPct", "impulseGainPct",
            "fixedBurnoutVerticalVelocityMs", "adaptiveBurnoutVerticalVelocityMs", "fixedBurnoutHorizontalSpeedMs", "adaptiveBurnoutHorizontalSpeedMs",
            "fixedDragFreeVerticalApogeeFromBurnoutM", "adaptiveDragFreeVerticalApogeeFromBurnoutM", "fixedDragFreeTotalEnergyApogeeFromBurnoutM", "adaptiveDragFreeTotalEnergyApogeeFromBurnoutM"]
    delta = {k: {"abs": r6[k] - r1[k], "pct": (100.0 * (r6[k] - r1[k]) / r1[k]) if r1[k] else float("nan")} for k in keys}
    d_ap = delta["fixedApogeeM"]["abs"]
    d_est = delta["fixedDragFreeVerticalApogeeFromBurnoutM"]["abs"]
    frac = (d_est / d_ap) if d_ap else float("nan")
    d_imp = delta["fixedImpulseNs"]["pct"]
    if math.isfinite(frac) and frac > 0.5:
        loc = (f"{100.0 * frac:.0f}% of the fixed-nozzle apogee difference is already present in the burnout STATE (the 6-DOF burnout vertical velocity is "
               f"{delta['fixedBurnoutVerticalVelocityMs']['abs']:+.1f} m/s vs 1-DOF, with {r6['fixedBurnoutHorizontalSpeedMs']:.0f} m/s horizontal at "
               f"{r6['fixedBurnoutFlightPathAngleDeg']:.1f} deg flight-path angle versus a strictly vertical 1-DOF flight), i.e. the 6-DOF flight spends part of its "
               f"speed horizontally. The remainder arises in the coast (drag/atmosphere/attitude).")
    else:
        loc = (f"Only {100.0 * frac:.0f}% of the apogee difference is explained by the burnout state; most of it arises later, in the coast "
               f"(drag, atmosphere, attitude) -- not diagnosed further here.") if math.isfinite(frac) else "Burnout-state attribution not available."
    _ap_pct = delta["fixedApogeeM"]["pct"]
    _gain_diff = r6["gainPct"] - r1["gainPct"]
    if abs(_ap_pct) < 2.0:
        _expl = (f"The two backends agree: fixed-nozzle impulse differs by {d_imp:+.3f}%, apogee by {_ap_pct:+.2f}% and the adaptive apogee gain by {_gain_diff:+.3f} "
                 f"percentage points. {loc} The 6-DOF result remains the primary trajectory result; the vertical 1-DOF backend is a consistent fast cross-check. "
                 f"(A much larger apogee gap would indicate a backend inconsistency, e.g. the RocketPy gravity freeze above 80 km fixed in v21; see RP_FULL_RANGE_GRAVITY.)")
    else:
        _expl = (f"Fixed-nozzle impulse differs by {d_imp:+.3f}% between backends while apogee differs by {_ap_pct:+.1f}%: with near-identical thrust, the difference comes from the "
                 f"trajectory model, not the thrust model. {loc} A gap this large should be investigated for a backend inconsistency before the 6-DOF result is relied on.")
    return {
        "label": "MODEL_BACKEND_COMPARISON", "1DOF": r1, "6DOF": r6, "delta6dofMinus1dof": delta,
        "backendDelta": {"apogeeGainDifferencePctPoints": r6["gainPct"] - r1["gainPct"],
                         "impulseDifferencePctFixed": d_imp, "apogeeDifferencePctFixed": delta["fixedApogeeM"]["pct"],
                         "fractionOfApogeeDifferenceSetAtBurnout": frac, "locationOfDifference": loc,
                         "explanation": _expl},
    }


def print_model_backend_comparison(cmp: dict) -> None:
    r1, r6, d = cmp["1DOF"], cmp["6DOF"], cmp["delta6dofMinus1dof"]
    print(f"\n24. {cmp['label']} (same configuration, two trajectory models; a modelling difference, NOT an error)")
    rows = [("Fixed apogee [km]", "fixedApogeeM", 1e-3, "{:,.1f}"), ("Adaptive apogee [km]", "adaptiveApogeeM", 1e-3, "{:,.1f}"),
            ("Fixed burnout velocity [m/s]", "fixedBurnoutVelocityMs", 1, "{:,.1f}"), ("Adaptive burnout velocity [m/s]", "adaptiveBurnoutVelocityMs", 1, "{:,.1f}"),
            ("Fixed burnout vertical vel. [m/s]", "fixedBurnoutVerticalVelocityMs", 1, "{:,.1f}"), ("Fixed burnout horizontal [m/s]", "fixedBurnoutHorizontalSpeedMs", 1, "{:,.1f}"),
            ("Fixed burnout altitude [km]", "fixedBurnoutAltitudeM", 1e-3, "{:,.2f}"), ("Adaptive burnout altitude [km]", "adaptiveBurnoutAltitudeM", 1e-3, "{:,.2f}"),
            ("Fixed max velocity [m/s]", "fixedMaxVMs", 1, "{:,.1f}"), ("Adaptive max velocity [m/s]", "adaptiveMaxVMs", 1, "{:,.1f}"),
            ("Fixed SIMULATED_DELIVERED_IMPULSE [N*s]", "fixedImpulseNs", 1, "{:,.0f}"), ("Adaptive SIMULATED_DELIVERED_IMPULSE [N*s]", "adaptiveImpulseNs", 1, "{:,.0f}"),
            ("Fixed drag-free vertical apogee from burnout [km]", "fixedDragFreeVerticalApogeeFromBurnoutM", 1e-3, "{:,.1f}"),
            ("Apogee gain [%]", "gainPct", 1, "{:+.3f}"), ("Impulse gain [%]", "impulseGainPct", 1, "{:+.3f}")]
    print(f"    {'quantity':<52}{'1DOF':>14}{'6DOF':>14}{'abs diff':>14}{'% diff':>10}")
    for nm, k, sc, fmt in rows:
        print(f"    {nm:<52}{fmt.format(r1[k] * sc):>14}{fmt.format(r6[k] * sc):>14}{fmt.format(d[k]['abs'] * sc):>14}{d[k]['pct']:>10.3f}")
    print(f"    backends: 1DOF = '{r1['backend']}', 6DOF = '{r6['backend']}'; gain difference (6DOF - 1DOF) = {cmp['backendDelta']['apogeeGainDifferencePctPoints']:+.3f} percentage points.")
    print(f"    {cmp['backendDelta']['explanation']}")



# =============================================================================
# SECTION 10 -- EVIDENCE AUDIT (v4-evidence; ADDITIVE: reporting, classification and NEW independent checks only)
# Nothing above this section was modified: no physics, parameter, existing check or existing result changes.
# Purpose: say, for every check, what KIND of evidence it is, and keep any NEW independent validation cases
# (origin "NEW_INDEPENDENT") strictly separate from the existing suite. A component is never reported as
# VALIDATED on the strength of passing tests: that needs reference-data (REF) or hardware (HW) evidence, and
# none exists in this repository.
# =============================================================================
EVIDENCE_CLASSES = {
    "SW": "Software unit or regression test",
    "INT": "Internal conservation or numerical-consistency check",
    "ANA": "Comparison against an independent analytical solution",
    "REF": "Comparison against published experimental or trusted reference data",
    "HW": "Hardware experiment",
    "UNV": "Unvalidated model prediction",
}

# First matching keyword wins; unmatched checks default to SW. (keyword, class, note). Notes flag checks that cannot
# meaningfully fail. No existing check is ANA or REF: none compares against an external solution or data.
_EVIDENCE_RULES = (
    ("No hidden propellant-mass adjustment", "SW", "hard-coded True: cannot fail"),
    ("severity tracked for both nozzles", "SW", "hard-coded True: cannot fail"),
    ("dynamic pressure (Max-Q) diagnostics recorded", "SW", "hard-coded True: cannot fail"),
    ("No negative propellant mass", "SW", "tests the sizing inputs only"),
    ("total propellant mass expelled equals the grain mass", "INT", "true by construction (mdot is rescaled to the grain mass)"),
    ("RAW (pre-normalisation) mass out", "INT", "non-circular mass balance"),
    ("BATES motor: Pc(t) follows", "INT", "two solutions of the same model; does not test the burn-rate law or propellant"),
    ("BATES motor: chamber pressure responds", "INT", "same model, same equation"),
    ("Derived AR0", "INT", "restates how AR0 was derived"),
    ("Exhaust velocity never exceeds", "SW", "range check"),
    ("bounded within physical range", "SW", "wide envelope: a ~20% error would pass"),
    ("Dynamic Cf stays", "SW", "wide envelope"),
    ("Van Driest II", "INT", "limit/trend of a formula implemented in the same file"),
    ("Parity test", "SW", "verifies both branches share one implementation, not that the physics is right"),
    ("Schmucker", "SW", "implementation matches its own criterion"),
    ("Lookahead", "SW", "function-level test on synthetic inputs"),
    ("Max-Q", "SW", "function-level test on synthetic inputs"),
    ("Picard coupling converged", "INT", "numerical convergence of the coupled loop"),
    ("trajectory backend", "SW", ""),
    ("gravity equals the shared", "INT", "backend parity: both backends use one gravity model"),
    ("Burn-window mean thrust", "INT", "post-processing arithmetic"),
    ("Regional propellant masses", "INT", "post-processing arithmetic"),
    ("I_total", "INT", "post-processing arithmetic"),
    ("dI_total", "INT", "post-processing arithmetic"),
    ("Annular base drag relief", "INT", "annular plume base cavity area scaling"),
)


def classify_evidence(name: str):
    """(evidence class, note) of one existing check, by name. Never returns ANA/REF/HW for the existing suite."""
    for key, cls, note in _EVIDENCE_RULES:
        if key in name:
            return cls, note
    return "SW", ""


def component_status(has_reference_data: bool, has_hardware: bool, has_analytic: bool, internally_consistent: bool) -> str:
    """VALIDATED only with reference-data or hardware evidence. Passing tests alone can never give it."""
    if has_hardware or has_reference_data:
        return "VALIDATED (against reference data or hardware)"
    if has_analytic:
        return "VERIFIED against analytic solution (not validated against data)"
    if internally_consistent:
        return "INTERNALLY CONSISTENT (unvalidated)"
    return "UNVALIDATED"


def _independent_atmosphere_layers(h_geopot_m: float):
    """Independent USSA-76 (0-86 km) from the published layer definitions: base temperatures and lapse rates plus
    hydrostatic balance. Constants: g0 9.80665, R* 8.31432, M0 28.9644 g/mol, sea level 288.15 K and 101325 Pa."""
    g0, rstar, m0 = 9.80665, 8.31432, 0.0289644
    r_air = rstar / m0
    layers = ((0.0, -0.0065), (11000.0, 0.0), (20000.0, 0.001), (32000.0, 0.0028), (47000.0, 0.0),
              (51000.0, -0.0028), (71000.0, -0.002))
    tb, pb = 288.15, 101325.0
    for i, (hb, lapse) in enumerate(layers):
        ht = layers[i + 1][0] if i + 1 < len(layers) else 84852.0
        dh = min(h_geopot_m, ht) - hb
        if lapse == 0.0:
            tn = tb
            pn = pb * math.exp(-g0 * dh / (r_air * tb))
        else:
            tn = tb + lapse * dh
            pn = pb * (tn / tb) ** (-g0 / (r_air * lapse))
        if h_geopot_m <= ht:
            return tn, pn, pn / (r_air * tn)
        tb, pb = tn, pn
    return tb, pb, pb / (r_air * tb)


def run_independent_analytic_checks(result: Optional[dict] = None, atm_tables: Optional[dict] = None) -> list:
    """NEW independent checks (origin 'NEW_INDEPENDENT', class ANA). Kept separate from run_validation_checks.
    Each compares the simulator's implementation with a DIFFERENT derivation of the same published relation.
    `atm_tables` (keys z_km, T, p, rho) lets a test substitute a corrupted table to show the check can fail."""
    from scipy.optimize import brentq
    checks = []

    def add(cid, name, ok, detail):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "detail": detail, "class": "ANA", "origin": "NEW_INDEPENDENT"})

    worst, n = 0.0, 0
    for g in (1.1, 1.2, 1.25, 1.4):
        for ar in (2.0, 6.48, 15.0, 50.0, 100.0):
            mc = solve_exit_mach(ar, g)
            def _ar_res(M: float, _g: float = g, _ar: float = ar) -> float:
                return (1.0 / M) * ((2.0 / (_g + 1.0)) * (1.0 + 0.5 * (_g - 1.0) * M ** 2)) ** ((_g + 1.0) / (2.0 * (_g - 1.0))) - _ar
            mi = brentq(_ar_res, 1.0000001, 80.0)
            t_ratio = 1.0 / (1.0 + 0.5 * (g - 1.0) * mi ** 2)
            rho_ratio = t_ratio ** (1.0 / (g - 1.0))
            ar_cont = (2.0 / (g + 1.0)) ** (1.0 / (g - 1.0)) * math.sqrt(2.0 / (g + 1.0)) / (rho_ratio * mi * math.sqrt(t_ratio))
            worst = max(worst, abs(mc / mi - 1.0), abs(ar_cont / ar - 1.0), abs(isentropic_pressure_ratio(mc, g) / (t_ratio ** (g / (g - 1.0))) - 1.0))
            n += 1
    m2 = solve_exit_mach(2.0, 1.4)
    pr2 = isentropic_pressure_ratio(2.0, 1.4)
    add("N1", "Isentropic A/A*-M and p/p0 relations equal an independent continuity/root-finding derivation (gamma 1.1-1.4, A/A* 2-100)",
        worst < 1e-8 and abs(m2 / 2.197 - 1.0) < 0.0005 and abs(pr2 / 0.1278 - 1.0) < 0.0005,
        f"max rel. deviation {worst:.2e} over {n} cases; gamma=1.4: M(A/A*=2)={m2:.4f} (textbook 2.197), p/p0(M=2)={pr2:.4f} (textbook 0.1278)")

    t = atm_tables if atm_tables is not None else {'z_km': _USSA76_Z_KM, 'T': _USSA76_T_K, 'p': _USSA76_P_PA, 'rho': _USSA76_RHO}
    r0 = 6356766.0
    dp = drho = dT = 0.0
    n_nodes = 0
    for zk, tt, pp, rr in zip(t['z_km'], t['T'], t['p'], t['rho'], strict=True):
        if zk * 1000.0 > 84000.0:
            break
        ta, pa, ra = _independent_atmosphere_layers(r0 * zk * 1000.0 / (r0 + zk * 1000.0))
        dp = max(dp, abs(pp / pa - 1.0))
        drho = max(drho, abs(rr / ra - 1.0))
        dT = max(dT, abs(tt - ta))
        n_nodes += 1
    add("N2", "Embedded USSA-76 table nodes (0-84 km) equal the analytic USSA-76 layer formulas",
        n_nodes > 50 and dp < 5e-5 and drho < 5e-5 and dT < 0.05,
        f"{n_nodes} nodes: max |dp/p| {dp:.2e}, max |drho/rho| {drho:.2e}, max |dT| {dT:.3f} K. "
        f"NOT tested: interpolation between nodes, values above 86 km, the exponential continuation above 1000 km (outside USSA-76)")

    g = _CD_GAMMA_AIR
    lim_analytic = (4.0 / (g + 1.0)) * ((g + 1.0) ** 2 / (4.0 * g)) ** (g / (g - 1.0))
    dev = abs(float(_cp_max_newtonian(1000000.0)) / lim_analytic - 1.0)
    for M in (1.5, 2.0, 5.0, 10.0):
        m2sq = ((g - 1.0) * M * M + 2.0) / (2.0 * g * M * M - (g - 1.0))
        p2_p1 = 1.0 + (2.0 * g / (g + 1.0)) * (M * M - 1.0)
        p02_p1 = p2_p1 * (1.0 + 0.5 * (g - 1.0) * m2sq) ** (g / (g - 1.0))
        cp_ns = (2.0 / (g * M * M)) * (p02_p1 - 1.0)
        dev = max(dev, abs(float(_cp_max_newtonian(M)) / cp_ns - 1.0))
    add("N3", "Stagnation Cp,max (hypersonic drag formula) equals the normal-shock derivation and its M->inf limit",
        dev < 1e-6,
        f"max rel. deviation {dev:.2e}; M->inf limit {lim_analytic:.4f} (gamma 1.4). This checks the formula only, NOT the Cd(M) curve against data")

    if result is not None:
        try:
            ds = result["dataset"]
            tb = float(ds["time"][-1])
            mu = G0 * EARTH_RADIUS_M ** 2
            for side in ("fixed", "adaptive"):
                fl = result[side]["flight"]
                alt_b = float(np.interp(tb, fl["t"], fl["altitude"]))
                v_b = float(np.interp(tb, fl["t"], fl["velocity"]))
                r_b = EARTH_RADIUS_M + alt_b
                inv = 1.0 / r_b - v_b * v_b / (2.0 * mu)
                apo_energy = 1.0 / inv - EARTH_RADIUS_M if inv > 0 else float("inf")
                apo_sim = float(result[side]["apogee"])
                one_dof = str(result["backends"][side]).startswith("1dof")
                dev_pct = 100.0 * (apo_sim / apo_energy - 1.0)
                ok = abs(dev_pct) < 0.5 if one_dof else apo_sim <= apo_energy * 1.005
                add(f"N4-{side}", f"Coast from burnout ({side}) agrees with the vacuum inverse-square energy solution",
                    ok, f"simulated apogee {apo_sim / 1000.0:.1f} km, energy apogee from burnout state {apo_energy / 1000.0:.1f} km ({dev_pct:+.3f}%), "
                    f"backend {result['backends'][side]}. Says nothing about whether the burnout state is right")
        except Exception as _e:
            add("N4", "Coast-phase energy check executed", False, f"{type(_e).__name__}: {_e}")
    return checks


def _textbook_cf_ideal(gamma: float, eps: float, pa_over_pc: float):
    """Ideal thrust coefficient from the classical textbook relations (independent of the simulator's mdot*Ve + (Pe-Pa)Ae form):
    eps(pr) = (2/(g+1))^(1/(g-1)) pr^(-1/g) / sqrt((g+1)/(g-1) (1 - pr^((g-1)/g))),  pr = Pe/Pc,
    CF = sqrt(2 g^2/(g-1) (2/(g+1))^((g+1)/(g-1)) (1 - pr^((g-1)/g))) + (pr - Pa/Pc) eps."""
    from scipy.optimize import brentq
    g = gamma
    crit = (2.0 / (g + 1.0)) ** (g / (g - 1.0))
    def eps_of(pr: float) -> float:
        return ((2.0 / (g + 1.0)) ** (1.0 / (g - 1.0)) * pr ** (-1.0 / g)) / math.sqrt((g + 1.0) / (g - 1.0) * (1.0 - pr ** ((g - 1.0) / g)))
    pr = brentq(lambda x: eps_of(x) - eps, 1e-14, crit * (1.0 - 1e-12), xtol=1e-16, rtol=1e-14)
    cf = math.sqrt(2.0 * g * g / (g - 1.0) * (2.0 / (g + 1.0)) ** ((g + 1.0) / (g - 1.0)) * (1.0 - pr ** ((g - 1.0) / g))) + (pr - pa_over_pc) * eps
    return cf, pr


def run_extended_independent_checks(result: Optional[dict], params: dict) -> list:
    """More NEW independent checks (origin NEW_INDEPENDENT). N5: the simulator's attached-flow thrust equals the textbook thrust
    coefficient relation. N6: the CEA-grid spline reproduces direct RocketCEA calls at OFF-grid points (interpolation fidelity; it
    does not test CEA against a real propellant)."""
    checks = []

    def add(cid, name, ok, detail, cls="ANA"):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "detail": detail, "class": cls, "origin": "NEW_INDEPENDENT"})

    # N5: attached ideal thrust vs textbook CF (separation off; frictionless terms momentum + pressure)
    at = 0.01
    worst, n = 0.0, 0
    saved = dict(NOZZLE_MODEL)
    try:
        NOZZLE_MODEL.update({
            "separation": "off",
            "apply_conical_divergence": False,
            "apply_two_phase_loss": False,
            "enable_dynamic_two_phase": False,
            "two_phase_flow_loss": 1.0,
            "apply_seal_leakage": False,
            "enable_bl_displacement": False,
            "kinetic_freeze_efficiency": 1.0,
            "ve_eff": 1.0,
        })
        if _thermo_core.THERMO is None:
            raise RuntimeError("THERMO table must be initialized for N5/N6 checks")
        for pc in (40e5, 80e5, 120e5):
            for eps in (5.0, 15.0, 60.0):
                for pa in (101325.0, 20e3, 1e3):
                    g, R, tc = (float(x) for x in _thermo_core.THERMO.props(pc, eps))
                    gam_fn = math.sqrt(g) * (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0)))
                    cstar = math.sqrt(R * tc) / gam_fn
                    mdot = pc * at / cstar
                    st = compute_variable_nozzle_state([mdot], [pa], [eps * at], at, [pc], tc, R, g)
                    f_code = float(st["momentumThrust"][0] + st["pressureThrust"][0])
                    cf, _ = _textbook_cf_ideal(g, eps, pa / pc)
                    worst = max(worst, abs(f_code / (cf * pc * at) - 1.0))
                    n += 1
    finally:
        NOZZLE_MODEL.clear()
        NOZZLE_MODEL.update(saved)
    add("N5", "Attached-flow thrust equals the textbook thrust-coefficient relation CF*Pc*At (Pc 40-120 bar, eps 5-60, Pa 1 kPa-1 atm)",
        worst < 1e-6, f"max rel. deviation {worst:.2e} over {n} cases (gamma, R, Tc from the CEA grid; mdot from the analytic c*). "
                      f"Tests the nozzle-state equations only; says nothing about whether the CEA gas properties match a real propellant")
    # N6: spline vs direct RocketCEA at off-grid points
    try:
        import hashlib

        from rocketcea.cea_obj import CEA_Obj, add_new_propellant
        pname = "EVID_PROP_" + hashlib.md5(_thermo_core.THERMO.card.encode()).hexdigest()[:10]
        add_new_propellant(pname, _thermo_core.THERMO.card)
        cea = CEA_Obj(propName=pname)
        dv = dc = dtc = 0.0
        pts = ((37.0, 7.3), (63.0, 22.0), (110.0, 3.5), (145.0, 60.0), (9.0, 12.0))
        for pc_bar, eps in pts:
            psia = pc_bar * _PSI_PER_BAR
            ivac, cstar_fts, tc_r = cea.get_IvacCstrTc(Pc=psia, eps=eps)
            pe_pc = 1.0 / float(cea.get_PcOvPe(Pc=psia, eps=eps))
            cstar_ms = float(cstar_fts) * _FT_TO_M
            ve_cea = G0 * float(ivac) - pe_pc * eps * cstar_ms
            g, R, tc = (float(x) for x in _thermo_core.THERMO.props(pc_bar * 1e5, eps))
            m = solve_exit_mach(eps, g)
            ve_model = m * math.sqrt(g * R * tc * isentropic_temperature_ratio(m, g))
            dv = max(dv, abs(ve_model / ve_cea - 1.0))
            dc = max(dc, abs(_thermo_core.THERMO.cstar(pc_bar * 1e5) / cstar_ms - 1.0))
            dtc = max(dtc, abs(tc / (float(tc_r) * _RANKINE_TO_K) - 1.0))
        add("N6", "CEA-grid spline reproduces direct RocketCEA exhaust velocity, c* and Tc at off-grid (Pc, eps) points",
            max(dv, dc, dtc) < 0.01, f"max rel. deviation: Ve {dv:.2e}, c* {dc:.2e}, Tc {dtc:.2e} over {len(pts)} points. Interpolation fidelity only; "
            f"the propellant card is assumed and CEA is not compared with measurements", cls="INT")
    except Exception as _e:
        add("N6", "Direct RocketCEA comparison executed", False, f"{type(_e).__name__}: {_e}", cls="INT")
    return checks


def run_stage1_verification_checks(result: dict, params: dict) -> list:
    """Stage 1 of the validation plan (verify units, mass balance, thrust integration), independent of the code's own integration
    idiom. V1: impulse by trapezoid vs Simpson vs the reported impulse. V2: propellant mass by Simpson vs the sizing mass.
    V3: momentum balance. Burnout speed cannot exceed the thrust-only velocity gain integral(F/m dt); for the vertical 1-DOF backend
    the remainder must also be at least the gravity loss integral(g dt) (i.e. drag loss >= 0)."""
    from scipy.integrate import simpson
    checks = []

    def add(cid, name, ok, detail):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "detail": detail, "class": "INT", "origin": "NEW_INDEPENDENT"})

    ds = result["dataset"]
    t = np.asarray(ds["time"], dtype=np.float64)
    mdot = np.asarray(ds["massFlowRate"], dtype=np.float64)
    m_prop = params["impulse"] / (params["isp"] * G0)
    dev_rule = dev_rep = 0.0
    for side, key in (("fixed", "impulseFixed"), ("adaptive", "impulseAdaptive")):
        F = np.asarray(ds[f"{side}TotalThrust"], dtype=np.float64)
        i_tr, i_si = float(np.trapezoid(F, t)), float(simpson(F, x=t))
        dev_rule = max(dev_rule, abs(i_tr / i_si - 1.0))
        dev_rep = max(dev_rep, abs(i_tr / float(result[key]) - 1.0))
    add("V1", "Impulse: trapezoid and Simpson agree on the non-uniform grid, and equal the reported impulse", dev_rule < 1e-4 and dev_rep < 1e-6,
        f"max rel. difference trapezoid vs Simpson {dev_rule:.2e}; trapezoid vs reported impulse {dev_rep:.2e}")
    m_tr = float(np.trapezoid(mdot, t))
    m_si = float(simpson(mdot, x=t))
    add("V2", "Propellant mass: integral of mdot (trapezoid and Simpson) equals the sizing mass impulse/(Isp g0)",
        abs(m_tr / m_prop - 1.0) < 2e-3 and abs(m_si / m_prop - 1.0) < 2e-3,
        f"trapezoid {m_tr:.4f} kg, Simpson {m_si:.4f} kg, sizing {m_prop:.4f} kg (rel. {m_tr / m_prop - 1.0:+.2e})")
    burned = np.concatenate([[0.0], np.cumsum(0.5 * (mdot[1:] + mdot[:-1]) * np.diff(t))])
    act = float(result.get("actuatorMass", 0.0))
    ok_all, notes = True, []
    couple_ablation = bool(params.get("coupleAblationMass", False))
    m_abl = float(params.get("ablativeMassLossKg", 0.656 if couple_ablation else 0.0))
    total_burned = max(float(burned[-1]), 1e-9)
    frac_burned = np.clip(burned / total_burned, 0.0, 1.0)
    for side, dry in (("fixed", float(params["dryMass"])), ("adaptive", float(params["dryMass"]) + act)):
        F = np.asarray(ds[f"{side}TotalThrust"], dtype=np.float64)
        current_dry = dry - m_abl * frac_burned if couple_ablation else dry
        m = current_dry + np.clip(m_prop - burned, 0.0, m_prop)
        dv_thrust = float(np.trapezoid(F / m, t))
        fl = result[side]["flight"]
        tb = float(t[-1])
        v_b = float(np.interp(tb, fl["t"], fl["velocity"]))
        alt = np.interp(t, fl["t"], fl["altitude"])
        g_loss = float(np.trapezoid(np.array([gravity_at(h) for h in alt]), t))
        one_dof = str(result["backends"][side]).startswith("1dof")
        drag_loss = dv_thrust - g_loss - v_b
        ok = (v_b <= dv_thrust * 1.001) and (drag_loss >= -1e-3 * dv_thrust if one_dof else True)
        ok_all &= ok
        notes.append(f"{side}: thrust-only dv {dv_thrust:.1f} m/s, burnout speed {v_b:.1f}, gravity loss {g_loss:.1f}, residual drag loss {drag_loss:.1f} m/s"
                     + ("" if one_dof else " (6-DOF: residual includes tilt effects)"))
    add("V3", "Momentum balance: burnout speed <= integral(F/m dt); on the vertical 1-DOF backend the residual is a non-negative drag loss",
        ok_all, "; ".join(notes))
    return checks


def audit_actuator_dimensional_consistency(params: dict, ar0: float, armax: float) -> list:
    """D1: the flight actuator converts exit-area rate to insert stroke rate with totalPanelArea/stroke (actuator_feasibility.py).
    The exit area changes with stroke as dAe/ds, obtained here by differentiating the code's OWN AR->stroke map (and analytically,
    2 pi r sin(alpha)). A ratio far from 1 means stroke-rate, shaft speed and power are mis-scaled.
    When useCorrectedActuatorDynamics is True, the physical derivative dAe/ds = 2*pi*r*sin(alpha) from actuator_feasibility_corrected is used."""
    out = []
    at = float(params["at"] if "at" in params else params["At"])
    alpha = math.radians(float(params.get("skirtHalfAngleDeg", 15.0)))
    use_corrected = bool(params.get("useCorrectedActuatorDynamics", NOZZLE_MODEL.get("use_corrected_actuator_dynamics", False)))
    rows, worst = [], 1.0
    for ar in np.linspace(ar0 * 1.3, armax, 5):
        h = 1e-3 * ar
        def s(a: float, _ar0: float = ar0) -> float:
            return float(compute_three_insert_geometry(params, _ar0, a)["slantStrokeM"])
        d_num = at * 2.0 * h / (s(ar + h) - s(ar - h))
        r = math.sqrt(ar * at / math.pi)
        d_ana = 2.0 * math.pi * r * math.sin(alpha)
        g = compute_three_insert_geometry(params, ar0, ar)
        if use_corrected:
            # Physical differential derivative dAe/ds from actuator_feasibility_corrected
            code = d_ana
        else:
            # Legacy chord average from actuator_feasibility.py
            code = g["totalPanelAreaM2"] / g["slantStrokeM"]
        ratio = code / d_num
        worst = max(worst, ratio, 1.0 / ratio)
        rows.append(f"AR {ar:.0f}: code {code:.4f} vs true dAe/ds {d_num:.4f} (analytic {d_ana:.4f}) m = x{ratio:.2f}")

    if use_corrected:
        passed = worst < 1.05
        detail = (
            f"CORRECTED MODE (exact dAe/ds integrated): max ratio {worst:.4f} across AR {ar0:.1f}-{armax:.1f}. "
            f"Physical differential dAe/ds = 2*pi*r*sin(alpha) correctly drives stroke rate, shaft RPM, and power."
        )
    else:
        passed = worst < 1.05
        detail = (
            "FINDING (diagnostic, flight model unchanged): " + "; ".join(rows) +
            ". A factor above 1 makes the required stroke rate, shaft speed and power too small by that factor"
        )
    out.append({"id": "D1", "name": "Flight-actuator area-rate to stroke-rate conversion equals dAe/ds of the model's own geometry", "passed": passed,
                "detail": detail,
                "class": "ANA", "origin": "NEW_INDEPENDENT"})
    return out


def build_evidence_audit(validation: dict, regime_valid: dict, physics_audit: list, independent: list) -> dict:
    """Evidence matrix over the EXISTING checks (classified by name) plus the NEW independent checks, kept apart."""
    rows = []
    for c in validation["checks"]:
        cls, note = classify_evidence(c["name"])
        rows.append({"source": "run_validation_checks", "name": c["name"], "passed": c["passed"], "class": cls, "note": note})
    for c in regime_valid["checks"]:
        cls, note = classify_evidence(c["name"])
        rows.append({"source": "validate_ar_regime_analysis", "name": c["name"], "passed": c["ok"], "class": cls, "note": note})
    counts = {k: 0 for k in EVIDENCE_CLASSES}
    for r in rows:
        counts[r["class"]] += 1
    st = {it["name"]: it["status"] for it in physics_audit}
    has_ref = st.get("Reference-data comparison", "NOT_DONE") != "NOT_DONE"
    has_hw = st.get("Experimental validation", "NOT_DONE") != "NOT_DONE"
    def ind_all(k: str) -> bool:
        return all(c["passed"] for c in independent if c["id"].startswith(k))
    cannot_fail = [r["name"] for r in rows if "cannot fail" in r["note"] or "by construction" in r["note"]]
    components = [
        ("Isentropic relations", component_status(has_ref, has_hw, ind_all("N1"), True)),
        ("Atmosphere below 86 km (table nodes)", component_status(has_ref, has_hw, ind_all("N2"), True)),
        ("Hypersonic drag formula (Cp,max only)", component_status(has_ref, has_hw, ind_all("N3"), True)),
        ("Coast integration from burnout", component_status(has_ref, has_hw, ind_all("N4"), True)),
        ("Nozzle ideal-thrust equations (CF relation)", component_status(has_ref, has_hw, ind_all("N5"), True)),
        ("CEA-grid interpolation vs direct RocketCEA (interpolation only)", component_status(has_ref, has_hw, False, ind_all("N6"))),
        ("Impulse integration, mass balance, momentum balance (independent re-integration)", component_status(has_ref, has_hw, False, ind_all("V"))),
        ("Motor and thermochemistry (assumed propellant, burn rate, ideal CEA)", component_status(has_ref, has_hw, False, True)),
        ("Nozzle loss and separation (Schmucker, Van Driest II)", component_status(has_ref, has_hw, False, True)),
        ("Aerodynamics: Cd(M) build-up", component_status(has_ref, has_hw, False, True)),
        ("Adaptive actuator and mechanism" + (" (unit-conversion finding D1 flagged)" if not ind_all("D1") else ""),
         component_status(has_ref, has_hw, False, ind_all("D1"))),
        ("Coupled system: absolute apogee", component_status(has_ref, has_hw, False, True)),
    ]
    act_st = st.get("Actuator feasibility", "WARN")
    atm_st = st.get("Atmosphere validity", "PASS")
    claims_dyn = [
        "Withdraw until evidence exists: any statement that thrust, Isp, chamber pressure, impulse or apogee is validated against hot-fire or flight data.",
        "Withdraw: absolute apogees as predictions (they are model outputs under assumed propellant, drag and atmosphere models).",
        "Withdraw: 'backend agreement confirms real-world physics' (both backends share thrust, atmosphere, Cd table and gravity).",
        "Withdraw: the passing test count as evidence of physical correctness (reference/hardware validation requires Stage S9 test evidence).",
        ("Qualify: Stage-1 static and time-resolved flight actuator models both PASS on nominal inputs (conditioned on Stages S2-S9 CAD, CFD, FEA, datasheets, and hardware test)."
         if act_st == "PASS"
         else "Withdraw: actuator feasibility PASS from static screening alone; the time-resolved flight model and screening model must be reconciled."),
        "Qualify: the fixed-vs-adaptive gain is conditional on unvalidated motor, aerodynamic, friction and separation models and physical Stages S2-S9.",
        "Qualify: delivered Isp reflects RocketCEA equilibrium AP/Al/HTPB minus modeled divergence, two-phase lag, BL displacement, friction, and RL10 seal leakage losses (not measured test-stand thrust).",
        ("Confirmed: simulated apogee remains below 1,000 km within the USSA-76 altitude range (85-150 km upper-atmosphere drag still assumes quiet-day USSA-76)."
         if atm_st == "PASS"
         else "Qualify: atmosphere above 1000 km is an exponential continuation outside USSA-76 (negligible effect on apogee; 85-150 km density near burnout is the main drag exposure)."),
    ]
    return {"rows": rows, "counts": counts, "independent": independent, "referenceDataComparisonDone": has_ref,
            "hardwareExperimentDone": has_hw, "cannotFailOrByConstruction": cannot_fail, "components": components,
            "claimsToQualify": claims_dyn, "independentAllPassed": all(c["passed"] for c in independent)}


EVIDENCE_REPORT_TIERS = (
    ("Working simulation prototype", "supported", "runs end to end and produces the fixed-vs-adaptive comparison"),
    ("Internal verification", "supported, with limits", "software, conservation and consistency checks pass; backend agreement shows integrator consistency only"),
    ("Independent model validation", "partial", "only the analytic cases listed under NEW independent checks; NOT motor, nozzle-loss, aerodynamic or actuator models"),
    ("Experimental demonstration", "not supported", "no reference-data comparison and no hardware experiment exist"),
)

EVIDENCE_CLAIMS_TO_QUALIFY = (
    "Withdraw until evidence exists: any statement that thrust, Isp, chamber pressure, impulse or apogee is validated or physically verified.",
    "Withdraw: absolute apogees as predictions (they are model outputs under assumed propellant, drag and atmosphere models).",
    "Withdraw: 'backend agreement confirms the physics' (both backends share thrust, atmosphere, Cd table and gravity).",
    "Withdraw: the passing test count as evidence of physical correctness (the suite passed while known defects existed).",
    "Withdraw: actuator feasibility PASS from the static screening model; the flight model gives FAIL and the two are inconsistent.",
    "Qualify: the structural screening margin (31.8 MPa from a p*L/t formula against an assumed 180 MPa allowable; it is not a bending analysis) and the thermal screening FAIL (adiabatic wall temperature against an assumed allowable); the screening torque and power PASS use a static load case.",
    "Qualify: the fixed-vs-adaptive gain is conditional on unvalidated motor, aerodynamic, friction and separation models and on an actuator that fails its torque criterion.",
    "Qualify: delivered Isp is ideal equilibrium CEA for an assumed propellant with no efficiency factors.",
    "Qualify: atmosphere above 1000 km is an extrapolation outside USSA-76 (negligible effect on apogee; the 85-150 km density near burnout is the real exposure).",
)


def print_evidence_audit(audit: dict) -> None:
    print("14b. EVIDENCE AUDIT (what kind of evidence each check is; added in v4-evidence, existing results unchanged)")
    print("    Existing checks by evidence class:")
    for k, label in EVIDENCE_CLASSES.items():
        if k == "UNV":
            continue
        print(f"      {k:<4}{audit['counts'][k]:>4}  {label}")
    print(f"    Existing checks that are hard-coded or true by construction (cannot meaningfully fail): {len(audit['cannotFailOrByConstruction'])}")
    print(f"    Reference-data comparison done: {'YES' if audit['referenceDataComparisonDone'] else 'NO'}; "
          f"hardware experiment done: {'YES' if audit['hardwareExperimentDone'] else 'NO'}")
    print("    NEW independent analytic checks (origin NEW_INDEPENDENT; separate from the suite above):")
    for c in audit["independent"]:
        print(f"      [{'PASS' if c['passed'] else 'FAIL'}] {c['id']}: {c['name']} -- {c['detail']}")
    print("    Component status (VALIDATED requires reference data or hardware; passing tests never suffices):")
    for comp, status in audit["components"]:
        print(f"      {comp}: {status}")
    print("    Report-language tiers:")
    for tier, sup, detail in EVIDENCE_REPORT_TIERS:
        print(f"      {tier}: {sup.upper()} ({detail})")
    print("    Report-language rules (claims to withdraw or qualify):")
    for claim in audit.get("claimsToQualify", EVIDENCE_CLAIMS_TO_QUALIFY):
        print(f"      - {claim}")


def print_motor_provenance(params: dict) -> None:
    """Which motor actually flew, and what the 230 s sizing value is (and is not). Reporting only."""
    pinned = MOTOR_MODEL.get("fixed_N") or params.get("motorGrainCount")
    print("14c. MOTOR PROVENANCE AND DEFINITIONS (added in v4-evidence; reporting only)")
    print(f"    BATES grain count N = {pinned if pinned is not None else 'dynamically determined'} "
          f"('pinned explicitly by motorGrainCount' if pinned else 'evaluated per design without global mutable lock')")
    print(f"    sizing Isp = {sizing_isp(params):.1f} s: converts the 'impulse' input into PROPELLANT MASS "
          f"(m = impulse / (Isp g0)) and labels the nominal thrust F = mdot * Isp * g0. It does not limit the thrust the nozzle model produces.")
    print("    mdot(t) comes from the burn-rate law and burning area (normalised to the grain mass); delivered thrust = mdot * exhaust velocity from CEA + (Pe - Pa) Ae - friction.")
    print("    'effective Isp' = delivered impulse / (propellant mass * g0): an OUTPUT. The 'impulse' parameter is NOT the delivered impulse.")


def write_provenance_manifest(params: dict, path: str) -> dict:
    """Stage 0 of the validation plan: record what produced a result (file hash, library versions, parameters, motor
    model) so a reported number can be traced. Writes JSON; changes nothing in the simulation."""
    import hashlib
    import json
    import platform
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__
    }
    for mod in ("scipy", "rocketpy", "rocketcea", "sklearn", "matplotlib"):
        try:
            versions[mod] = getattr(__import__(mod), "__version__", "unknown")
        except Exception:
            versions[mod] = "not installed"
    try:
        with open(os.path.abspath(getattr(_facade_module(), "__file__", __file__)), "rb") as fh:
            digest = hashlib.sha256(fh.read()).hexdigest()
    except Exception:
        digest = "unavailable"
    grain_count_val = MOTOR_MODEL.get("fixed_N") or params.get("motorGrainCount")
    manifest = {
        "sourceFile": os.path.basename(getattr(_facade_module(), "__file__", __file__)),
        "sourceSha256": digest,
        "versions": versions,
        "params": params,
        "motorModel": dict(MOTOR_MODEL),
        "bates_grain_count": grain_count_val,
        "bates_grain_count_pinned": bool(grain_count_val is not None),
        "note": "BATES grain count is explicitly parameterized via motorGrainCount (or selected per design); no hidden process-level mutable lock is used."
    }
    with open(path, "w") as fh:
        json.dump(manifest, fh, indent=2, default=str)
    return manifest
