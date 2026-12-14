"""UI-to-simulation, cache, parametric trade-sweep, V&V, and solid motor suite adapters."""
from __future__ import annotations

import json
import logging
import math
import time
from typing import Any, Dict, List, Optional, Tuple, cast

import numpy as np
import pandas as pd
import streamlit as st

from adaptive_nozzle.cad.radial_nozzle_cad_exporter import build_radial_nozzle_cad_spec
from adaptive_nozzle.cad.rocket_cad_exporter import extract_authoritative_cad_spec
from adaptive_nozzle.subsystems.hardware_and_presets import (
    AUTHORITATIVE_MISSION_PRESET,
    compute_adaptive_hardware_model,
    evaluate_adaptive_hardware_constraints,
    physical_ARmax_from_geometry,
    resolve_design_point,
)
from adaptive_nozzle.ui.solver_guard import (
    CACHE_TTL,
    PRESET_DICTS,
    ROOT_DIR,
    solver_session_guard,
    validate_ui_params,
)

_LOGGER = logging.getLogger("adaptive_nozzle.ui")


@st.cache_data(max_entries=4, ttl=CACHE_TTL, show_spinner=False)
def load_authoritative_cache() -> Dict[str, Any]:
    """Load precomputed RocketPy 6-DOF telemetry and credibility reports with resilient error handling."""
    t_start = time.perf_counter()
    warnings: List[str] = []
    file_status: Dict[str, str] = {}

    def _read_json(rel_path: str) -> Optional[dict]:
        p = ROOT_DIR / rel_path
        if not p.exists():
            file_status[rel_path] = "missing"
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            file_status[rel_path] = "ok"
            return data
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            _LOGGER.warning("Failed reading JSON artifact %s: %s", rel_path, exc)
            warnings.append(f"{rel_path}: {exc}")
            file_status[rel_path] = "corrupt"
            return None

    def _read_csv(rel_path: str) -> Optional[pd.DataFrame]:
        p = ROOT_DIR / rel_path
        if not p.exists():
            file_status[rel_path] = "missing"
            return None
        try:
            df = pd.read_csv(p)
            file_status[rel_path] = f"ok ({len(df)} rows)"
            return df
        except (OSError, UnicodeDecodeError, ValueError, pd.errors.ParserError) as exc:
            _LOGGER.warning("Failed reading CSV telemetry %s: %s", rel_path, exc)
            warnings.append(f"{rel_path}: {exc}")
            file_status[rel_path] = "corrupt"
            return None

    out = {
        "credibility": _read_json("vv_uq_credibility_report.json"),
        "fault_envelope": _read_json("outputs/reports/fault_and_envelope_upgrade_report.json"),
        "vv_audit": _read_json("outputs/reports/comprehensive_vv_audit_results.json"),
        "mech_rigor": _read_json("outputs/reports/mechanical_rigor_results.json"),
        "thermal_rigor": _read_json("outputs/reports/thermal_sealing_rigor_results.json"),
        "alt_solutions": _read_json("outputs/reports/altitude_compensation_physical_solutions_results.json"),
        "vehicle_scaling": _read_json("outputs/reports/vehicle_scaling_and_architectural_results.json"),
        "motor_balance": _read_json("outputs/reports/motor_mass_balance_audit_results.json"),
        "mass_sweep_nl": _read_json("outputs/reports/nonlinear_mass_sweep_results.json"),
        "burn_df": _read_csv("outputs/data/stage_sep_mission_burn_phase_timeseries.csv"),
        "adaptive_flight_df": _read_csv("outputs/data/stage_sep_mission_adaptive_full_flight.csv"),
        "fixed_flight_df": _read_csv("outputs/data/stage_sep_mission_fixed_full_flight.csv"),
    }
    out["warnings"] = warnings
    out["file_status"] = file_status
    out["load_ms"] = round((time.perf_counter() - t_start) * 1000.0, 2)
    return out


def build_custom_params(
    preset_key: str = "authoritative",
    throat_area_cm2: float = 8.0,
    ar0: float = float(cast(float, AUTHORITATIVE_MISSION_PRESET["AR0"])),
    ar_max: float = float(cast(float, AUTHORITATIVE_MISSION_PRESET["ARmax"])),
    payload_ballast_kg: float = 0.0,
    contour_type: str = "rao_parabolic",
    enable_two_phase: bool = True,
    enable_bl_disp: bool = True,
    enable_seals: bool = True,
    enable_base_relief: bool = True,
    tau_ms: Optional[float] = None,
    max_rate_m2_s: Optional[float] = None,
    mass_tier: Optional[str] = None,
    sync_arch: Optional[str] = None,
    control_law: Optional[str] = None,
    enable_maxq_gate: Optional[bool] = None,
) -> dict:
    """Validate inputs and return a fresh resolved parameter dict without mutating presets."""
    base = dict(PRESET_DICTS[preset_key]) if preset_key in PRESET_DICTS else {}
    tau_val = float(tau_ms) if tau_ms is not None else float(base.get("tau", 0.005)) * 1000.0
    rate_val = float(max_rate_m2_s) if max_rate_m2_s is not None else float(base.get("maxRate", 0.020))
    tier_val = str(mass_tier) if mass_tier is not None else str(base.get("mechanismMassTier", "optimized_composite"))
    sync_val = str(sync_arch) if sync_arch is not None else str(base.get("syncDriveArchitecture", "rl10b2_master_belt"))
    law_val = str(control_law) if control_law is not None else str(base.get("controlLaw", "net_thrust"))

    validate_ui_params(
        preset_key=preset_key,
        throat_area_cm2=throat_area_cm2,
        ar0=ar0,
        ar_max=ar_max,
        payload_ballast_kg=payload_ballast_kg,
        contour_type=contour_type,
        tau_ms=tau_val,
        max_rate_m2_s=rate_val,
        mass_tier=tier_val,
        sync_arch=sync_val,
        control_law=law_val,
    )
    base["At"] = float(throat_area_cm2) * 1e-4
    base["AR0"] = float(ar0)
    base["ARmax"] = float(max(ar_max, ar0 + 0.5))
    base["dryMass"] = float(base["dryMass"]) + float(payload_ballast_kg)
    base["payloadBallastKg"] = float(payload_ballast_kg)
    base["fixedContourType"] = contour_type
    base["adaptiveContourType"] = contour_type
    base["applyTwoPhaseLoss"] = bool(enable_two_phase)
    base["enableDynamicTwoPhase"] = bool(enable_two_phase)
    base["enableBoundaryLayerDisplacement"] = bool(enable_bl_disp)
    base["applySealLeakage"] = bool(enable_seals)
    base["coupleBaseDragRelief"] = bool(enable_base_relief)
    base["enablePlumeBaseBleed"] = bool(enable_base_relief)
    if tau_ms is not None:
        base["tau"] = tau_val / 1000.0
        base["servoResponseTimeS"] = tau_val / 1000.0
    if max_rate_m2_s is not None:
        base["maxRate"] = rate_val
    if mass_tier is not None:
        base["mechanismMassTier"] = tier_val
        base["actuatorMass"] = None
    if sync_arch is not None:
        base["syncDriveArchitecture"] = sync_val
        base["actuatorMass"] = None
    if control_law is not None:
        base["controlLaw"] = law_val
    if enable_maxq_gate is not None:
        base["enableMaxQGate"] = bool(enable_maxq_gate)

    with solver_session_guard():
        return resolve_design_point(base)


def compute_live_cad_spec_and_metrics(params_json: str) -> Dict[str, Any]:
    """Thread-safely compute parametric CAD spec, BOM hardware model, and engineering constraints."""
    params = json.loads(params_json)
    with solver_session_guard():
        spec = extract_authoritative_cad_spec(params)
        hw = compute_adaptive_hardware_model(params, spec.ar0, spec.ar_max)
        constraints = evaluate_adaptive_hardware_constraints(params, spec.ar0, spec.ar_max)
        return {"spec": spec, "hardware": hw, "constraints": constraints}


@st.cache_data(max_entries=16, ttl=CACHE_TTL, show_spinner=False)
def compute_live_cad_spec_cached(params_json: str) -> Dict[str, Any]:
    return compute_live_cad_spec_and_metrics(params_json)


def run_simulation_uncached(params_json: str, force_1dof: bool = True, max_iterations: int = 5) -> Dict[str, Any]:
    """Thread-safe uncached Picard-coupled simulation runner safe for background worker threads."""
    import nozzle_sim_21_v4_evidence as ns

    t_start = time.perf_counter()
    params = resolve_design_point(json.loads(params_json))
    with solver_session_guard():
        res = ns.compare_nozzles(params, max_iterations=max_iterations, force_1dof=force_1dof)
        reg = ns.identify_ar_regime_transition(res)
        sep_fx = ns.audit_separation_thrust(res, params, side="fixed")
        sep_ad = ns.audit_separation_thrust(res, params, side="adaptive")

        ds = res["dataset"]
        burn_cols = {}
        for k, v in ds.items():
            arr = np.asarray(v)
            if arr.ndim == 1 and arr.shape[0] == len(ds["time"]):
                burn_cols[k] = arr
        burn_df = pd.DataFrame(burn_cols)

        fx_fl = res["fixed"]["flight"]
        ad_fl = res["adaptive"]["flight"]
        fx_t = np.asarray(fx_fl["t"], dtype=float)
        ad_t = np.asarray(ad_fl["t"], dtype=float)
        fx_vel = np.asarray(fx_fl["velocity"], dtype=float)
        ad_vel = np.asarray(ad_fl["velocity"], dtype=float)
        fx_acc = np.asarray(fx_fl["acceleration"], dtype=float) if "acceleration" in fx_fl else (np.gradient(fx_vel, fx_t) if len(fx_t) > 1 else np.zeros_like(fx_t))
        ad_acc = np.asarray(ad_fl["acceleration"], dtype=float) if "acceleration" in ad_fl else (np.gradient(ad_vel, ad_t) if len(ad_t) > 1 else np.zeros_like(ad_t))
        fixed_flight_df = pd.DataFrame({
            "t": fx_t,
            "altitude": np.asarray(fx_fl["altitude"], dtype=float),
            "velocity": fx_vel,
            "acceleration": fx_acc,
            "pressure": np.asarray(fx_fl["pressure"], dtype=float),
        })
        adaptive_flight_df = pd.DataFrame({
            "t": ad_t,
            "altitude": np.asarray(ad_fl["altitude"], dtype=float),
            "velocity": ad_vel,
            "acceleration": ad_acc,
            "pressure": np.asarray(ad_fl["pressure"], dtype=float),
        })

        fx_km = float(res["fixed"]["apogee"]) / 1000.0
        ad_km = float(res["adaptive"]["apogee"]) / 1000.0
        elapsed_s = round(time.perf_counter() - t_start, 2)
        _LOGGER.info("Simulation complete (%s) in %.2fs: adaptive=%.2f km", "1-DOF" if force_1dof else "6-DOF", elapsed_s, ad_km)
        return {
            "source_mode": "Live 1-DOF ISA Sweep" if force_1dof else "Live RocketPy 6-DOF",
            "elapsed_s": elapsed_s,
            "backends": res["backends"],
            "fixed_apogee_km": fx_km,
            "adaptive_apogee_km": ad_km,
            "net_gain_km": ad_km - fx_km,
            "net_gain_pct": 100.0 * (ad_km - fx_km) / max(fx_km, 1e-9),
            "impulse_fixed_Ns": float(res["impulseFixed"]),
            "impulse_adaptive_Ns": float(res["impulseAdaptive"]),
            "isp_fixed_s": float(res["ispReconciliation"]["fixedDeliveredEffectiveIspS"]),
            "isp_adaptive_s": float(res["ispReconciliation"]["adaptiveDeliveredEffectiveIspS"]),
            "ar0": float(res["AR0"]),
            "ar_max": float(res["ARmax"]),
            "physical_armax": float(res["physicalARmax"]),
            "actuator_mass_kg": float(res["actuatorMass"]),
            "flow_sep": res["flowSeparation"],
            "area_ratio_limits": res["areaRatioLimits"],
            "base_drag_relief": res["baseDragRelief"],
            "two_phase": res["twoPhaseFlow"],
            "bl_disp": res["boundaryLayerDisplacement"],
            "seal_leak": res["dynamicSealLeakage"],
            "regime": reg,
            "sep_audit": {"fixed": sep_fx, "adaptive": sep_ad},
            "burn_df": burn_df,
            "fixed_flight_df": fixed_flight_df,
            "adaptive_flight_df": adaptive_flight_df,
        }


@st.cache_data(max_entries=6, ttl=CACHE_TTL, show_spinner=False)
def run_cached_simulation(params_json: str, force_1dof: bool = True, max_iterations: int = 5) -> Dict[str, Any]:
    """Run thread-safe Picard-coupled simulation sequentially and return clean serializable results."""
    return run_simulation_uncached(params_json=params_json, force_1dof=force_1dof, max_iterations=max_iterations)


@st.cache_data(max_entries=16, ttl=CACHE_TTL, show_spinner=False)
def compute_mission_sizing_point(params_json: str, target_altitude_km: float) -> Dict[str, Any]:
    """Evaluate mission design pressure/Mach/area-ratio and hardware envelope feasibility at target_altitude_km."""
    if not isinstance(target_altitude_km, (int, float)) or not math.isfinite(float(target_altitude_km)):
        raise ValueError(f"target_altitude_km must be finite, got {target_altitude_km!r}")
    if not (0.0 <= float(target_altitude_km) <= 150.0):
        raise ValueError(f"target_altitude_km must lie in [0.0, 150.0] km, got {target_altitude_km}")

    from adaptive_nozzle.verification.design_chains_and_sweeps import (
        resolve_mission_armax_feasibility,
        resolve_mission_design_point,
        resolve_mission_ideal_exit_mach,
        resolve_mission_required_area_ratio,
    )

    params = json.loads(params_json)
    params["missionDesignAltitudeM"] = float(target_altitude_km) * 1000.0
    with solver_session_guard():
        dp = resolve_mission_design_point(params)
        mach = resolve_mission_ideal_exit_mach(params, design_point=dp)
        ar_req = resolve_mission_required_area_ratio(params, mach_result=mach)
        feas = resolve_mission_armax_feasibility(params, area_ratio_result=ar_req)
        return {
            "design_point": dp,
            "ideal_mach": mach,
            "required_ar": ar_req,
            "feasibility": feas,
        }


@st.cache_data(max_entries=8, ttl=CACHE_TTL, show_spinner=False)
def run_bounded_parametric_sweep(
    params_json: str,
    ar_values: Tuple[float, ...],
    tau_ms_values: Tuple[float, ...],
    max_iterations: int = 4,
) -> Dict[str, Any]:
    """Execute a bounded 1-DOF Picard design sweep over ARmax and actuator latency tau."""
    if not ar_values or not tau_ms_values:
        raise ValueError("ar_values and tau_ms_values must be non-empty")
    if len(ar_values) * len(tau_ms_values) > 16:
        raise ValueError("Design sweep grid is capped at 16 evaluations per run")
    for val in tuple(ar_values) + tuple(tau_ms_values):
        if not math.isfinite(float(val)) or float(val) <= 0.0:
            raise ValueError(f"Sweep coordinates must be positive finite values, got {val!r}")

    from adaptive_nozzle.simulation.picard_solver import compare_nozzles

    t_start = time.perf_counter()
    params = resolve_design_point(json.loads(params_json))
    ar0_locked = float(params["AR0"])
    physical_armax = float(physical_ARmax_from_geometry(params))
    rows: List[Dict[str, Any]] = []
    valid_raw: List[Dict[str, Any]] = []
    n_infeasible = 0

    with solver_session_guard():
        for armax in (float(v) for v in ar_values):
            if armax <= ar0_locked:
                continue
            if armax > physical_armax + 1e-9:
                n_infeasible += len(tau_ms_values)
                for tau_ms in tau_ms_values:
                    rows.append({
                        "AR0": round(ar0_locked, 2),
                        "ARmax": round(armax, 1),
                        "tau_ms": round(float(tau_ms), 1),
                        "status": "geometryInfeasible",
                        "gain_pct": None,
                        "fixed_km": None,
                        "adaptive_km": None,
                        "hw_limited_pct": None,
                        "ideal_ar_max": None,
                        "detail": f"ARmax {armax:.1f} > physical ARmax {physical_armax:.2f}",
                    })
                continue

            for tau_ms in (float(v) for v in tau_ms_values):
                trial = dict(params)
                trial["ARmax"] = armax
                trial["tau"] = tau_ms / 1000.0
                trial["servoResponseTimeS"] = trial["tau"]
                res = compare_nozzles(trial, max_iterations=max_iterations, force_1dof=True)
                fx_ap = float(res["fixed"]["apogee"])
                ad_ap = float(res["adaptive"]["apogee"])
                arl = res["areaRatioLimits"]
                converged = bool(res["coupling"]["converged"])
                status = "ok" if (converged and math.isfinite(fx_ap) and math.isfinite(ad_ap) and fx_ap > 0 and ad_ap > 0) else "notConverged"
                gain_pct = 100.0 * (ad_ap - fx_ap) / fx_ap if status == "ok" else None
                row_entry = {
                    "AR0": round(ar0_locked, 2),
                    "ARmax": round(armax, 1),
                    "tau_ms": round(tau_ms, 1),
                    "status": status,
                    "gain_pct": round(gain_pct, 3) if gain_pct is not None else None,
                    "fixed_km": round(fx_ap / 1000.0, 2) if status == "ok" else None,
                    "adaptive_km": round(ad_ap / 1000.0, 2) if status == "ok" else None,
                    "hw_limited_pct": round(float(arl.get("percentBurnHardwareLimited", 0.0)), 1) if status == "ok" else None,
                    "ideal_ar_max": round(float(arl.get("idealRequiredARMax", 0.0)), 1) if status == "ok" else None,
                    "detail": "",
                }
                rows.append(row_entry)
                if status == "ok" and gain_pct is not None:
                    valid_raw.append({
                        "ARmax": armax,
                        "tau": tau_ms / 1000.0,
                        "gainPct": gain_pct,
                        "fixedApogee": fx_ap,
                        "adaptiveApogee": ad_ap,
                    })

        best = max(valid_raw, key=lambda r: r["gainPct"]) if valid_raw else None
        worst = min(valid_raw, key=lambda r: r["gainPct"]) if valid_raw else None
        reproducible = False
        if best is not None:
            rerun_p = dict(params)
            rerun_p["ARmax"] = best["ARmax"]
            rerun_p["tau"] = best["tau"]
            rerun_p["servoResponseTimeS"] = best["tau"]
            rerun = compare_nozzles(rerun_p, max_iterations=max_iterations, force_1dof=True)
            reproducible = (
                bool(rerun["coupling"]["converged"])
                and float(rerun["adaptive"]["apogee"]) == best["adaptiveApogee"]
                and float(rerun["fixed"]["apogee"]) == best["fixedApogee"]
            )

        return {
            "rows": rows,
            "best": best,
            "worst": worst,
            "n_valid": len(valid_raw),
            "n_infeasible": n_infeasible,
            "physical_armax": physical_armax,
            "reproducible": reproducible,
            "elapsed_s": round(time.perf_counter() - t_start, 2),
        }


@st.cache_data(max_entries=6, ttl=CACHE_TTL, show_spinner=False)
def run_live_vv_audit(params_json: str, force_1dof: bool = True) -> Dict[str, Any]:
    """Run live analytical, conservation, dimensional, and Stage-1 V&V verification checks."""
    import nozzle_sim_21_v4_evidence as ns
    from adaptive_nozzle.verification.diagnostics_and_metrics import (
        compute_impulse_reconciliation,
        identify_ar_regime_transition,
    )
    from adaptive_nozzle.verification.validation_and_audits import (
        audit_actuator_dimensional_consistency,
        run_extended_independent_checks,
        run_independent_analytic_checks,
        run_stage1_verification_checks,
        run_validation_checks,
    )

    t_start = time.perf_counter()
    params = resolve_design_point(json.loads(params_json))
    with solver_session_guard():
        res = ns.compare_nozzles(params, max_iterations=4, force_1dof=force_1dof)
        val = run_validation_checks(res, params)
        stage1 = run_stage1_verification_checks(res, params)
        ind_atm = run_independent_analytic_checks(res)
        ind_ext = run_extended_independent_checks(res, params)
        dim_chk = audit_actuator_dimensional_consistency(params, res["AR0"], res["ARmax"])
        imp_rec = compute_impulse_reconciliation(res, params)
        regime = identify_ar_regime_transition(res)

        check_rows = []
        for item in val.get("checks", []):
            check_rows.append({
                "Suite": "Simulation Validation",
                "Check": item.get("name", ""),
                "Status": "PASS" if item.get("passed") else "FAIL",
                "Detail": item.get("detail", ""),
            })
        for suite_lbl, grp in (
            ("Stage-1 Integration", stage1),
            ("Analytic Atmosphere", ind_atm),
            ("Isentropic & Separation", ind_ext),
            ("Actuator Kinematics", dim_chk),
        ):
            for item in grp:
                check_rows.append({
                    "Suite": suite_lbl,
                    "Check": f"{item.get('id', '')} {item.get('name', '')}".strip(),
                    "Status": "PASS" if item.get("passed") else "FAIL",
                    "Detail": item.get("detail", ""),
                })

        n_pass = sum(1 for r in check_rows if r["Status"] == "PASS")
        return {
            "checks": check_rows,
            "n_passed": n_pass,
            "n_total": len(check_rows),
            "impulse_reconciliation": imp_rec,
            "regime": regime,
            "elapsed_s": round(time.perf_counter() - t_start, 2),
        }


def compute_region_breakdown(active: Dict[str, Any], params: Optional[dict] = None) -> Optional[Dict[str, Any]]:
    """Compute exact Phase 15 Region 1 (Active Expansion) and Region 2 (ARmax Saturated) stats."""
    burn_df = active.get("burn_df")
    if burn_df is None or burn_df.empty or "time" not in burn_df or "adaptiveAreaRatio" not in burn_df:
        return None

    from adaptive_nozzle.simulation.motor_and_drag import trapz
    from adaptive_nozzle.verification.diagnostics_and_metrics import (
        compute_regime_window_statistics,
        identify_ar_regime_transition,
    )

    p_eff = resolve_design_point(dict(params or AUTHORITATIVE_MISSION_PRESET))
    t_arr = burn_df["time"].to_numpy(dtype=float)

    def _flight_dict(fl_df: Optional[pd.DataFrame], alt_col: str) -> Dict[str, np.ndarray]:
        if fl_df is not None and not fl_df.empty and "t" in fl_df and "velocity" in fl_df:
            ft = fl_df["t"].to_numpy(dtype=float)
            fv = fl_df["velocity"].to_numpy(dtype=float)
            fa = (
                fl_df["acceleration"].to_numpy(dtype=float)
                if "acceleration" in fl_df
                else (np.gradient(fv, ft) if len(ft) > 1 else np.zeros_like(ft))
            )
            return {"t": ft, "velocity": fv, "acceleration": fa}
        alt_b = burn_df[alt_col].to_numpy(dtype=float) if alt_col in burn_df else np.zeros_like(t_arr)
        vel_b = np.gradient(alt_b, t_arr) if len(t_arr) > 1 else np.zeros_like(t_arr)
        acc_b = np.gradient(vel_b, t_arr) if len(t_arr) > 1 else np.zeros_like(t_arr)
        return {"t": t_arr, "velocity": vel_b, "acceleration": acc_b}

    synth = {
        "dataset": {c: burn_df[c].to_numpy() for c in burn_df.columns},
        "AR0": float(p_eff["AR0"]),
        "ARmax": float(p_eff["ARmax"]),
        "physicalARmax": float(physical_ARmax_from_geometry(p_eff)),
        "params": p_eff,
        "impulseFixed": float(
            active.get("impulse_fixed_Ns")
            or (trapz(burn_df["fixedTotalThrust"].to_numpy(dtype=float), t_arr) if "fixedTotalThrust" in burn_df else 0.0)
        ),
        "impulseAdaptive": float(
            active.get("impulse_adaptive_Ns")
            or (trapz(burn_df["adaptiveTotalThrust"].to_numpy(dtype=float), t_arr) if "adaptiveTotalThrust" in burn_df else 0.0)
        ),
        "fixed": {"flight": _flight_dict(active.get("fixed_flight_df"), "fixedAltitudeBurn")},
        "adaptive": {"flight": _flight_dict(active.get("adaptive_flight_df"), "adaptiveAltitudeBurn")},
    }
    regime = identify_ar_regime_transition(synth)
    stats = compute_regime_window_statistics(synth, regime)
    return {
        "ar0": float(regime["ar0"]),
        "ar_max": float(regime["arMax"]),
        "ever_saturated": bool(regime["everSaturated"]),
        "transition_time_s": regime.get("transition_time_s"),
        "transition_altitude_km": (float(regime["transition_altitude_m"]) / 1000.0)
        if regime.get("transition_altitude_m") is not None
        else None,
        "transition_ar": regime.get("transition_AR"),
        "pct_expanding": float(regime["pctBurnExpanding"]),
        "pct_saturated": float(regime["pctBurnSaturated"]),
        "region1": stats.get("region1"),
        "region2": stats.get("region2"),
        "total": stats.get("total"),
        "scientific_questions": stats.get("scientificQuestions", {}),
        "operating_intervals": stats.get("operatingIntervals", []),
        "four_questions": regime.get("four_questions", {}),
    }


def _resolve_radial_flex_gammas(
    resolved: dict,
    pc_now: float,
    ar_now: float,
    ar_hinge: float,
) -> Tuple[float, float, str]:
    """Resolve effective exit & hinge specific-heat ratios via CEA thermo or params fallback."""
    from adaptive_nozzle.simulation import thermo_and_flow_core as thermo_core

    thermo_mode = str(resolved.get("thermoModel", "cea")).lower().strip()
    if thermo_mode != "frozen" or "flowChemistryModel" in resolved:
        with solver_session_guard():
            if thermo_core.THERMO is None:
                thermo_core.configure_thermo(resolved)
            table = thermo_core.THERMO
            if table is not None:
                return (
                    float(table.gamma(pc_now, ar_now)),
                    float(table.gamma(pc_now, ar_hinge)),
                    f"CEA ({table.flow_model})",
                )
    g_frozen = float(cast(float, resolved.get("gamma", 1.19)))
    return g_frozen, g_frozen, "Frozen params['gamma']"


def compute_radial_flex_mechanics(
    burn_df: Optional[pd.DataFrame],
    params: Optional[dict] = None,
    deploy_fraction: float = 1.0,
) -> Dict[str, Any]:
    """Compute hinged 3-petal + 3-V-wedge radial-flex kinematics, hinge moments, seal drag, and flexseal margins."""
    from adaptive_nozzle.cad.radial_blueprint_plotter import _THROAT_OR_MM
    from adaptive_nozzle.simulation.thermo_and_flow_core import isentropic_pressure_ratio, solve_exit_mach

    f = min(max(float(deploy_fraction), 0.0), 1.0)
    stowed_spec = build_radial_nozzle_cad_spec(0.0)
    deployed_spec = build_radial_nozzle_cad_spec(1.0)
    rf_spec = build_radial_nozzle_cad_spec(f)

    r_throat_m = rf_spec.r_throat_mm / 1000.0
    r_stowed_m = stowed_spec.r_tip_exit_mm / 1000.0
    r_deployed_m = deployed_spec.r_tip_exit_mm / 1000.0
    r_hinge_m = rf_spec.r_core_exit_mm / 1000.0
    l_petal_m = rf_spec.petal_axial_length_mm / 1000.0
    pivot_radius_m = rf_spec.belt_span_radius_mm / 1000.0

    resolved = dict(params or AUTHORITATIVE_MISSION_PRESET)
    pc_nom = float(cast(float, resolved.get("Pc", 4.0e6)))
    pa_local = 101325.0
    if burn_df is not None and not burn_df.empty and "chamberPressure" in burn_df and "atmosphericPressureBurn" in burn_df:
        idx = min(max(int(round(f * (len(burn_df) - 1))), 0), len(burn_df) - 1)
        pc_now = max(float(burn_df["chamberPressure"].iloc[idx]), 1.0e5)
        pa_local = max(float(burn_df["atmosphericPressureBurn"].iloc[idx]), 1.0)
    else:
        pc_now = pc_nom * (1.0 - 0.15 * f)
        pa_local = 101325.0 * math.exp(-7.0 * f)

    r_exit_m = rf_spec.r_tip_exit_mm / 1000.0
    ar_now = float(rf_spec.ar_max)
    ar_hinge = (r_hinge_m / r_throat_m) ** 2
    gamma_exit, gamma_hinge, gamma_source = _resolve_radial_flex_gammas(resolved, pc_now, ar_now, ar_hinge)

    m_exit = float(solve_exit_mach(ar_now, gamma_exit))
    pe_now = float(pc_now * isentropic_pressure_ratio(m_exit, gamma_exit))
    p_wall_hinge = pc_now * isentropic_pressure_ratio(float(solve_exit_mach(ar_hinge, gamma_hinge)), gamma_hinge)
    p_wall_avg = 0.25 * (p_wall_hinge + pe_now)

    s_frust = math.hypot(l_petal_m, max(r_exit_m - r_hinge_m, 0.0))
    petal_area_one = (math.pi * (r_hinge_m + r_exit_m) * s_frust) / 3.0
    arm_centroid_m = 0.58 * s_frust
    f_aero_petal_n = (p_wall_avg - pa_local) * petal_area_one

    pivot_angle_rad = math.atan2(r_exit_m - r_hinge_m, l_petal_m) - math.atan2(r_stowed_m - r_hinge_m, l_petal_m)
    hinge_torque_flexseal_nm = 180.0 * max(pivot_angle_rad, 0.0)
    v_wedge_seal_drag_n = 2.0 * 0.28 * abs(f_aero_petal_n) * 0.12
    total_petal_hinge_moment_nm = abs(f_aero_petal_n) * arm_centroid_m + hinge_torque_flexseal_nm + v_wedge_seal_drag_n * (0.5 * s_frust)

    strut_lever_m = 0.118
    actuator_strut_force_n = total_petal_hinge_moment_nm / strut_lever_m
    strut_buckling_cap_n = 18500.0
    truss_sf = strut_buckling_cap_n / max(actuator_strut_force_n, 1.0)
    flexseal_shear_mpa = (hinge_torque_flexseal_nm / 0.00018) / 1e6 + abs(f_aero_petal_n) / 0.0014 / 1e6
    flexseal_sf = 18.0 / max(flexseal_shear_mpa, 0.01)

    stowed_od_mm = 2.0 * (stowed_spec.r_tip_exit_mm + stowed_spec.cc_shell_thick_mm)
    deployed_od_mm = 2.0 * (deployed_spec.r_tip_exit_mm + deployed_spec.cc_shell_thick_mm)
    ar_stowed = (r_stowed_m / r_throat_m) ** 2
    ar_deployed = (r_deployed_m / r_throat_m) ** 2

    return {
        "deploy_fraction": f,
        "bell_ar_now": ar_now,
        "ar_stowed": round(ar_stowed, 2),
        "ar_deployed": round(ar_deployed, 2),
        "r_throat_mm": round(rf_spec.r_throat_mm, 2),
        "throat_od_mm": round(2.0 * _THROAT_OR_MM, 1),
        "stowed_od_mm": round(stowed_od_mm, 1),
        "deployed_od_mm": round(deployed_od_mm, 1),
        "exit_od_mm": round(2.0 * (rf_spec.r_tip_exit_mm + rf_spec.cc_shell_thick_mm), 1),
        "pivot_angle_deg": round(math.degrees(max(pivot_angle_rad, 0.0)), 2),
        "exit_mach": round(m_exit, 3),
        "gamma_used": round(gamma_exit, 4),
        "gamma_source": gamma_source,
        "exit_pressure_kpa": round(pe_now / 1000.0, 2),
        "ambient_pressure_kpa": round(pa_local / 1000.0, 3),
        "aero_load_per_petal_n": round(f_aero_petal_n, 1),
        "v_wedge_seal_drag_n": round(v_wedge_seal_drag_n, 1),
        "petal_hinge_moment_nm": round(total_petal_hinge_moment_nm, 1),
        "actuator_strut_force_n": round(actuator_strut_force_n, 1),
        "truss_buckling_sf": round(truss_sf, 2),
        "cr72889_flexseal_shear_mpa": round(flexseal_shear_mpa, 2),
        "cr72889_flexseal_sf": round(flexseal_sf, 2),
        "steinetz_rope_temp_drop_k": 820.0,
        "pitch_circle_mm": round(2.0 * pivot_radius_m * 1000.0, 1),
        "architecture_scope": "Subscale CAD concept demonstrator (Ø26.0 mm throat, AR 32.4->155.3); flight AR75 baseline uses Ø31.9 mm / AR 15.13->75.0",
    }


def evaluate_solid_motor_suite(
    params: dict,
    t_cold_c: float = -20.0,
    t_hot_c: float = 45.0,
    soak_delta_t_k: float = 400.0,
) -> Dict[str, Any]:
    """Run live BATES cold/hot ballistics envelope, Lenoir-Robillard erosive burn, and thermal expansion compliance."""
    from adaptive_nozzle.physics.propulsion_and_thermal import (
        compute_ablative_mass_depletion,
        compute_lenoir_robillard_erosive_burn_rate,
        evaluate_petal_rail_thermal_clearance_compliance,
        evaluate_solid_motor_environmental_envelope,
    )

    pc_nom = float(params.get("Pc", 4.0e6))
    env = evaluate_solid_motor_environmental_envelope(
        pc_nominal_pa=pc_nom,
        t_cold_k=float(t_cold_c) + 273.15,
        t_hot_k=float(t_hot_c) + 273.15,
    )
    clr = evaluate_petal_rail_thermal_clearance_compliance(delta_T_K=float(soak_delta_t_k))
    r0_base = 0.005
    delta_r_lo = float(compute_lenoir_robillard_erosive_burn_rate(mass_flux_G=220.0, d_port_m=0.056, r0_base_m_s=r0_base))
    delta_r_hi = float(compute_lenoir_robillard_erosive_burn_rate(mass_flux_G=580.0, d_port_m=0.056, r0_base_m_s=r0_base))
    t_burn_tot = float(params.get("burnTime", 47.39))
    abl_res = compute_ablative_mass_depletion(t_burn_tot, t_burn_tot)
    abl_loss = float(abl_res["ablative_mass_expelled_kg"])
    return {
        "environmental": env,
        "clearance": clr,
        "erosive_nominal_mm_s": (r0_base + delta_r_lo) * 1000.0,
        "erosive_ignition_peak_mm_s": (r0_base + delta_r_hi) * 1000.0,
        "erosive_augmentation_pct": (delta_r_hi / r0_base) * 100.0,
        "ablative_liner_loss_kg": abl_loss,
    }


@st.cache_resource(show_spinner=False)
def _load_surrogate_bundle_cached(mtime_ns: int):
    """Load or train conformal surrogate bundle keyed by bundle/dataset mtime."""
    _ = mtime_ns
    from adaptive_nozzle.ml import load_or_train_surrogate

    return load_or_train_surrogate()


def get_cached_ml_surrogate() -> Optional[Dict[str, Any]]:
    """Return loaded surrogate bundle metadata & object if prebuilt CSV/bundle exists."""
    from adaptive_nozzle.ml import DEFAULT_BUNDLE_PATH, DEFAULT_DATASET_PATH

    if not DEFAULT_BUNDLE_PATH.exists() and not DEFAULT_DATASET_PATH.exists():
        return None
    stamp = max(
        DEFAULT_BUNDLE_PATH.stat().st_mtime_ns if DEFAULT_BUNDLE_PATH.exists() else 0,
        DEFAULT_DATASET_PATH.stat().st_mtime_ns if DEFAULT_DATASET_PATH.exists() else 0,
    )
    bundle = _load_surrogate_bundle_cached(stamp)
    return {"bundle": bundle, "report": bundle.eval_report}


def predict_ml_surrogate_point(
    at_cm2: float,
    ar0: float,
    ar_max: float,
    ballast_kg: float,
    tau_ms: float,
    model_name: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Run sub-millisecond surrogate inference with convex-hull OOD guard & 90% conformal CI."""
    loaded = get_cached_ml_surrogate()
    if loaded is None:
        return None
    from adaptive_nozzle.ml import predict_with_conformal_guard

    pred = predict_with_conformal_guard(
        loaded["bundle"],
        at_cm2=float(at_cm2),
        ar0=float(ar0),
        ar_max=float(ar_max),
        ballast_kg=float(ballast_kg),
        tau_ms=float(tau_ms),
        model_name=model_name,
    )
    return {
        "fixed_apogee_km": pred.fixed_apogee_km,
        "adaptive_apogee_km": pred.adaptive_apogee_km,
        "gain_pct": pred.gain_pct,
        "gain_lo_pct": pred.gain_lo_pct,
        "gain_hi_pct": pred.gain_hi_pct,
        "adaptive_lo_km": pred.adaptive_lo_km,
        "adaptive_hi_km": pred.adaptive_hi_km,
        "hw_limited_pct": pred.hw_limited_pct,
        "phys_armax": pred.phys_armax,
        "ood_status": pred.ood_status,
        "ood_symbol": pred.ood_symbol,
        "ood_message": pred.ood_message,
        "model_used": pred.model_used,
        "inference_ms": pred.inference_ms,
        "report": loaded["report"],
    }


def verify_surrogate_point_exact(
    at_cm2: float,
    ar0: float,
    ar_max: float,
    ballast_kg: float,
    tau_ms: float,
) -> Dict[str, Any]:
    """Cross-check any ML surrogate candidate using the untouched 1-DOF Picard solver."""
    from adaptive_nozzle.ml import evaluate_design_point_with_physics

    return evaluate_design_point_with_physics(
        at_cm2=float(at_cm2),
        ar0=float(ar0),
        ar_max=float(ar_max),
        ballast_kg=float(ballast_kg),
        tau_ms=float(tau_ms),
        lock_ctx=solver_session_guard,
    )


def compute_break_even_mechanism_mass_kg(
    cache: Optional[Dict[str, Any]] = None,
    base_mech_kg: float = 4.320,
) -> float:
    """Estimate calibrated 6-DOF break-even mechanism mass from payload-ballast sweep data."""
    report = (cache or {}).get("fault_envelope")
    if not isinstance(report, dict) or not report:
        fault_path = ROOT_DIR / "outputs" / "reports" / "fault_and_envelope_upgrade_report.json"
        if fault_path.exists():
            try:
                report = json.loads(fault_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                report = {}
        else:
            report = {}

    fixed_km = float((report.get("stuck_petal_faults") or {}).get("fixed_baseline_apogee_km", 0.0) or 0.0)
    sweep = (report.get("ussa76_ceiling_envelope") or {}).get("payload_ballast_sweep") or []
    if fixed_km > 0.0 and len(sweep) >= 2:
        p0, p1 = sweep[0], sweep[-1]
        b0 = float(p0.get("added_payload_ballast_kg", 0.0))
        b1 = float(p1.get("added_payload_ballast_kg", 0.0))
        g0 = float(p0.get("nominal_calibrated_apogee_km", 0.0)) - fixed_km
        g1 = float(p1.get("nominal_calibrated_apogee_km", 0.0)) - fixed_km
        if b1 > b0 and g0 > g1:
            slope = (g0 - g1) / (b1 - b0)
            return round(float(base_mech_kg) + b0 + g0 / slope, 2)

    nl_sweep = (cache or {}).get("mass_sweep_nl")
    if isinstance(nl_sweep, dict):
        be = (nl_sweep.get("provenance") or {}).get("break_even_mass_kg")
        if be is not None and float(be) > 0.0:
            return round(float(be), 2)
    return 7.47
