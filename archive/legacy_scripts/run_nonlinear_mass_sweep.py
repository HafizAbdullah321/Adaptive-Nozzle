"""run_nonlinear_mass_sweep.py

Executes actual nonlinear flight trajectory simulations across multiple mechanism masses
using the authoritative simulation engine nozzle_sim_21_v4_evidence.py anchored directly
to primary_mission_config.py:
- 6.548 kg (Historical Reference)
- 9.983 kg (Authoritative Optimistic Tier)
- 11.500 kg
- 12.000 kg
- 12.500 kg
- 12.800 kg
- 13.000 kg
- 13.392 kg (Authoritative Nominal Tier)
- 16.000 kg
- 18.799 kg (Authoritative Conservative Tier with 19mm TPS liner)

Determines the exact break-even mass where Adaptive Apogee == Fixed 15 Baseline Apogee (975.479 km)
using root-finding / interpolation, and confirms it with an actual trajectory run.
"""

import json
import math
import os
import numpy as np
import primary_mission_config as pmc
import nozzle_sim_21_v4_evidence as ns

HERE = os.path.dirname(os.path.abspath(__file__))

def main():
    # Verify authoritative config connection
    assert ns.pmc is not None, "nozzle_sim_21_v4_evidence must import primary_mission_config"
    assert math.isclose(ns.AR0_DEFAULT, pmc.AR0_PRIMARY, rel_tol=1e-12)
    assert math.isclose(ns.ARMAX_DEFAULT, pmc.ARMAX_PRIMARY, rel_tol=1e-12)

    with open(os.path.join(HERE, "stage_sep_mission_provenance.json")) as f:
        prov = json.load(f)
    params = dict(prov["params"])

    # Synchronize mission parameters directly with primary_mission_config
    params["AR0"] = pmc.AR0_PRIMARY
    params["ARmax"] = pmc.ARMAX_PRIMARY
    params["At"] = pmc.THROAT_AREA_M2
    params["burnTime"] = pmc.BURN_DURATION_S
    params["impulse"] = pmc.SIZING_REFERENCE_IMPULSE_NS

    # 1. Baseline Fixed AR=15.125 run
    p_fixed = dict(params)
    p_fixed["AR0"] = pmc.AR0_PRIMARY
    p_fixed["ARmax"] = pmc.AR0_PRIMARY
    p_fixed["dryMass"] = 60.0
    p_fixed["actuatorMass"] = 0.0
    res_fixed = ns.compare_nozzles(p_fixed, max_iterations=2, force_1dof=True)
    h_fixed_m = float(res_fixed["fixed"]["apogee"])
    h_fixed_km = h_fixed_m / 1000.0
    I_fixed_Ns = float(res_fixed["impulseFixed"])

    m_opt = pmc.compute_detailed_bottom_up_mass("optimistic")["total_mechanism_mass_kg"]      # 9.983 kg
    m_nom = pmc.compute_detailed_bottom_up_mass("nominal")["total_mechanism_mass_kg"]         # 13.392 kg
    m_con = pmc.compute_detailed_bottom_up_mass("conservative")["total_mechanism_mass_kg"]    # 18.799 kg

    masses_to_sweep = [6.548, m_opt, 11.500, 12.000, 12.500, 12.800, 13.000, m_nom, 16.000, m_con]
    sweep_results = []

    print(f"=== NONLINEAR MASS SWEEP SIMULATION ===")
    print(f"Fixed Baseline AR=15.125: Dry Mass = 60.000 kg | Apogee = {h_fixed_km:.3f} km | Impulse = {I_fixed_Ns:.1f} N*s")
    print("-" * 95)
    print(f"{'Case Name':<28} | {'Mech Mass (kg)':<14} | {'Dry Mass (kg)':<13} | {'Apogee (km)':<12} | {'Delta Fixed (km)':<16} | {'Gain (%)':<8}")
    print("-" * 95)

    for m_mech in masses_to_sweep:
        p_adapt = dict(params)
        p_adapt["AR0"] = pmc.AR0_PRIMARY
        p_adapt["ARmax"] = pmc.ARMAX_PRIMARY
        p_adapt["dryMass"] = 60.0
        p_adapt["actuatorMass"] = m_mech
        res = ns.compare_nozzles(p_adapt, max_iterations=2, force_1dof=True)
        h_adapt_m = float(res["adaptive"]["apogee"])
        h_adapt_km = h_adapt_m / 1000.0
        I_adapt_Ns = float(res["impulseAdaptive"])
        delta_km = h_adapt_km - h_fixed_km
        pct_gain = 100.0 * delta_km / h_fixed_km

        label = f"Sweep m_mech={m_mech:.3f}kg"
        if abs(m_mech - 6.548) < 1e-3:
            label = "Historical Reference"
        elif abs(m_mech - m_opt) < 1e-3:
            label = "Authoritative Optimistic Tier"
        elif abs(m_mech - m_nom) < 1e-3:
            label = "Authoritative Nominal Tier"
        elif abs(m_mech - m_con) < 1e-3:
            label = "Authoritative Conservative Tier"

        print(f"{label:<28} | {m_mech:<14.3f} | {60.0 + m_mech:<13.3f} | {h_adapt_km:<12.3f} | {delta_km:<+16.3f} | {pct_gain:<+8.2f}%")

        sweep_results.append({
            "label": label,
            "mechanism_mass_kg": m_mech,
            "vehicle_dry_mass_kg": 60.0 + m_mech,
            "apogee_m": h_adapt_m,
            "apogee_km": h_adapt_km,
            "delta_apogee_km": delta_km,
            "pct_gain_vs_fixed": pct_gain,
            "impulse_Ns": I_adapt_Ns
        })

    # Find exact break-even mass by cubic/linear interpolation
    m_arr = np.array([r["mechanism_mass_kg"] for r in sweep_results])
    h_arr = np.array([r["apogee_km"] for r in sweep_results])
    # Root finding where h_arr - h_fixed_km = 0
    idx = np.where(np.diff(np.sign(h_arr - h_fixed_km)))[0][0]
    m0, m1 = m_arr[idx], m_arr[idx+1]
    h0, h1 = h_arr[idx], h_arr[idx+1]
    m_breakeven_est = float(m0 + (h_fixed_km - h0) * (m1 - m0) / (h1 - h0))

    # Confirmation run at exact estimated break-even mass
    p_be = dict(params)
    p_be["AR0"] = pmc.AR0_PRIMARY
    p_be["ARmax"] = pmc.ARMAX_PRIMARY
    p_be["dryMass"] = 60.0
    p_be["actuatorMass"] = m_breakeven_est
    res_be = ns.compare_nozzles(p_be, max_iterations=2, force_1dof=True)
    h_be_km = float(res_be["adaptive"]["apogee"]) / 1000.0
    delta_be_km = h_be_km - h_fixed_km

    # If small residual, refine one step:
    dh_dm = (h1 - h0) / (m1 - m0)
    m_breakeven_exact = float(m_breakeven_est - delta_be_km / dh_dm)

    p_be_final = dict(params)
    p_be_final["AR0"] = pmc.AR0_PRIMARY
    p_be_final["ARmax"] = pmc.ARMAX_PRIMARY
    p_be_final["dryMass"] = 60.0
    p_be_final["actuatorMass"] = m_breakeven_exact
    res_be_final = ns.compare_nozzles(p_be_final, max_iterations=2, force_1dof=True)
    h_be_final_km = float(res_be_final["adaptive"]["apogee"]) / 1000.0
    delta_be_final_km = h_be_final_km - h_fixed_km

    print("-" * 95)
    print(f"CONFIRMED BREAK-EVEN MECHANISM MASS: {m_breakeven_exact:.3f} kg")
    print(f"Vehicle Dry Mass at Break-Even:     {60.0 + m_breakeven_exact:.3f} kg")
    print(f"Adaptive Apogee at Break-Even:       {h_be_final_km:.3f} km (Fixed Baseline: {h_fixed_km:.3f} km)")
    print(f"Apogee Difference at Break-Even:     {delta_be_final_km:+.4f} km ({100.0*delta_be_final_km/h_fixed_km:+.4f}%)")
    print("=" * 95)

    out_data = {
        "provenance": {
            "simulation_engine": "nozzle_sim_21_v4_evidence.py",
            "authoritative_config": "primary_mission_config.py",
            "AR0": pmc.AR0_PRIMARY,
            "ARmax": pmc.ARMAX_PRIMARY,
            "break_even_mass_kg": m_breakeven_exact
        },
        "fixed_baseline": {
            "ar0": pmc.AR0_PRIMARY,
            "dry_mass_kg": 60.0,
            "propellant_mass_kg": 243.15,
            "apogee_km": h_fixed_km,
            "impulse_Ns": I_fixed_Ns
        },
        "sweep": sweep_results,
        "break_even": {
            "mechanism_mass_kg": m_breakeven_exact,
            "vehicle_dry_mass_kg": 60.0 + m_breakeven_exact,
            "apogee_km": h_be_final_km,
            "delta_apogee_km": delta_be_final_km,
            "fixed_apogee_km": h_fixed_km
        }
    }

    with open(os.path.join(HERE, "nonlinear_mass_sweep_results.json"), "w") as f:
        json.dump(out_data, f, indent=2)

    print(f"Results written to: {os.path.join(HERE, 'nonlinear_mass_sweep_results.json')}")

if __name__ == "__main__":
    main()

