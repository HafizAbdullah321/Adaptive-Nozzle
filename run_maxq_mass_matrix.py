"""Execute complete 3x3 Max-Q protection and Mechanism-Mass scenario matrix.

Matrix Dimensions:
- Mechanism Mass Tiers (3):
  1. Optimistic:   m_mech = 9.983 kg  (m_dry = 69.983 kg)
  2. Nominal:      m_mech = 13.392 kg (m_dry = 73.392 kg)
  3. Conservative: m_mech = 18.739 kg (m_dry = 78.739 kg)

- Max-Q Protection Controller Scenarios (3):
  1. Disabled:     Unconstrained expansion (baseline ideal law)
  2. Nominal:      q_thresh = 180.0 kPa, 10% hysteresis (recovery = 162.0 kPa)
  3. Conservative: q_thresh = 160.0 kPa, 15% hysteresis (recovery = 136.0 kPa)

Also evaluates Equal-Mass Fixed AR0 (15.125) and Equal-Mass Fixed AR75 (75.0)
for every mass tier to strictly separate the aerodynamic benefit from the mass penalty.
"""

import os
import sys
import json
import math
import numpy as np

import nozzle_sim_21_v4_evidence as ns
from maxq_protection_controller import (
    MaxQControllerConfig,
    MaxQProtectionController,
    get_predefined_maxq_scenarios
)

import primary_mission_config as pmc

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_JSON = os.path.join(HERE, "maxq_mass_matrix_results.json")

TIERS = {
    "Optimistic": pmc.MASS_MODEL_OPTIMISTIC["total_mechanism_mass_kg"],
    "Nominal": pmc.MASS_MODEL_NOMINAL["total_mechanism_mass_kg"],
    "Conservative": pmc.MASS_MODEL_CONSERVATIVE["total_mechanism_mass_kg"],
}


def run_matrix():
    print("=" * 80)
    print("RUNNING COMPLETE 3x3 MAX-Q AND MASS-TIER MATRIX")
    print("=" * 80)

    with open((os.path.join(HERE, "stage_sep_mission_provenance.json") if os.path.exists(os.path.join(HERE, "stage_sep_mission_provenance.json")) else os.path.join(HERE, "outputs", "reports", "stage_sep_mission_provenance.json"))) as f:
        prov = json.load(f)
    base_params = dict(prov["params"])
    base_params["AR0"] = 15.12533156965944
    base_params["ARmax"] = 75.00000000000000

    scenarios = get_predefined_maxq_scenarios()
    matrix_results = {}

    for tier_name, m_mech in TIERS.items():
        m_dry_tier = 60.000 + m_mech
        print(f"\n================================================================================")
        print(f"  TIER: {tier_name.upper()} | Mechanism Mass = {m_mech:.3f} kg | Vehicle Dry Mass = {m_dry_tier:.3f} kg")
        print(f"================================================================================")

        tier_dict = {
            "tier_name": tier_name,
            "mechanism_mass_kg": m_mech,
            "vehicle_dry_mass_kg": m_dry_tier,
            "liftoff_mass_kg": m_dry_tier + 243.1487,
            "maxq_scenarios": {},
            "equal_mass_baselines": {}
        }

        # 1. Run Equal-Mass Baselines
        # Case A: Fixed AR0 at this dry mass
        p_fixed_ar0 = dict(base_params)
        p_fixed_ar0["dryMass"] = m_dry_tier
        p_fixed_ar0["actuatorMass"] = 0.0
        p_fixed_ar0["AR0"] = 15.12533156965944
        p_fixed_ar0["ARmax"] = 15.12533156965944
        res_fixed_ar0 = ns.compare_nozzles(p_fixed_ar0, max_iterations=2, force_1dof=True)
        apogee_fixed_ar0 = float(res_fixed_ar0["fixed"]["apogee"])
        imp_fixed_ar0 = float(res_fixed_ar0["impulseFixed"])

        # Case C: Fixed AR75 at this dry mass
        p_fixed_ar75 = dict(base_params)
        p_fixed_ar75["dryMass"] = m_dry_tier
        p_fixed_ar75["actuatorMass"] = 0.0
        p_fixed_ar75["AR0"] = 75.0
        p_fixed_ar75["ARmax"] = 75.0
        res_fixed_ar75 = ns.compare_nozzles(p_fixed_ar75, max_iterations=2, force_1dof=True)
        apogee_fixed_ar75 = float(res_fixed_ar75["fixed"]["apogee"])
        imp_fixed_ar75 = float(res_fixed_ar75["impulseFixed"])
        sep_fixed_ar75_pct = float(res_fixed_ar75["flowSeparation"]["fixed"]["percentBurnSeparated"])

        tier_dict["equal_mass_baselines"] = {
            "fixed_ar0": {
                "AR": 15.125,
                "apogee_km": apogee_fixed_ar0 / 1000.0,
                "total_impulse_Ns": imp_fixed_ar0,
                "effective_isp_s": imp_fixed_ar0 / (243.1487 * 9.80665)
            },
            "fixed_ar75": {
                "AR": 75.0,
                "apogee_km": apogee_fixed_ar75 / 1000.0,
                "total_impulse_Ns": imp_fixed_ar75,
                "effective_isp_s": imp_fixed_ar75 / (243.1487 * 9.80665),
                "separation_pct": sep_fixed_ar75_pct
            }
        }

        # 2. Run Max-Q Scenarios
        for s_name, s_cfg in scenarios.items():
            p = dict(base_params)
            p["dryMass"] = 60.000
            p["actuatorMass"] = m_mech
            p["useMaxQProtectionController"] = True
            p["maxQControllerConfig"] = s_cfg
            p["enableMaxQGate"] = False

            sim_res = ns.compare_nozzles(p, max_iterations=2, force_1dof=True)
            flight = sim_res["adaptive"]["flight"]
            ds = sim_res["dataset"]
            t_arr = np.array(ds["time"])
            q_arr = np.array(ds["adaptiveDynamicPressure"])
            t_burn = float(t_arr[-1])

            idx_bo = int(np.argmin(np.abs(np.array(flight["t"]) - t_burn)))
            v_bo = float(flight["velocity"][idx_bo])
            z_bo = float(flight["altitude"][idx_bo])
            apogee_m = float(sim_res["adaptive"]["apogee"])
            impulse_Ns = float(sim_res["impulseAdaptive"])
            isp_s = impulse_Ns / (243.1487 * 9.80665)

            # Evaluate controller state tracking
            At = float(p["At"])
            ctrl = MaxQProtectionController(s_cfg)
            ctrl_eval = ctrl.evaluate_profile(t_arr, q_arr, np.array(ds["adaptiveLawCommandExitArea"]),
                                              float(p["AR0"]) * At, float(p["ARmax"]) * At)

            q_max = float(np.max(q_arr))
            t_eng = ctrl_eval["t_engage"]
            t_rec = ctrl_eval["t_recover"]
            dur = (t_rec - t_eng) if (t_eng is not None and t_rec is not None) else 0.0
            ar_hold = (ctrl_eval["area_at_engage"] / At) if ctrl_eval["area_at_engage"] is not None else None

            tier_dict["maxq_scenarios"][s_name] = {
                "name": s_name,
                "apogee_km": apogee_m / 1000.0,
                "burnout_velocity_m_s": v_bo,
                "burnout_altitude_km": z_bo / 1000.0,
                "total_impulse_Ns": impulse_Ns,
                "effective_isp_s": isp_s,
                "peak_dynamic_pressure_kpa": q_max / 1000.0,
                "t_engage_s": t_eng,
                "t_recover_s": t_rec,
                "protection_duration_s": dur,
                "ar_at_hold": ar_hold,
                "speed_saturated_pct": ctrl_eval["speed_saturated_pct"],
                "accel_saturated_pct": ctrl_eval["accel_saturated_pct"]
            }

            print(f"    [{s_name:12s}] Apogee = {apogee_m / 1000.0:.2f} km | V_bo = {v_bo:.1f} m/s | Isp = {isp_s:.2f} s | Hold = {dur:.2f} s (AR = {ar_hold if ar_hold else 'N/A'})")

        matrix_results[tier_name] = tier_dict

    with open(OUTPUT_JSON, "w") as f:
        json.dump(matrix_results, f, indent=2)
    print(f"\nSaved complete 3x3 matrix to {OUTPUT_JSON}")
    return matrix_results


if __name__ == "__main__":
    run_matrix()

