"""Improvement #4 verification tests:
- NASA RL10-heritage dual-stage staggered finger seals (Cd=0.42, 35 um hot gap)
- Powered plume base-bleed vs unpowered coast geometric annular base-drag split
- Full internal propulsive physics closure (BL displacement, Hermsen dynamic 2-phase,
  Schmucker separation side loads, inverse-square gravity) in AUTHORITATIVE_MISSION_PRESET
- High-solids AP70/Al18/HTPB12 & lightweight composite core trade-space helpers (§49)
"""

import math
import pytest

import primary_mission_config as pmc
import thermal_seal_feasibility as tsf
import nozzle_sim_21_v4_evidence as ns


def test_section49_rl10_double_finger_seal_model():
    assert pmc.RL10_DOUBLE_FINGER_SEAL_ARCHITECTURE == "rl10_double_finger"
    assert pmc.RL10_DOUBLE_FINGER_SEAL_GAP_M == pytest.approx(0.035e-3, rel=1e-6)
    assert pmc.RL10_DOUBLE_FINGER_DISCHARGE_COEFF == pytest.approx(0.42, rel=1e-6)

    seal = pmc.compute_rl10_double_finger_seal_leakage()
    assert seal["seal_architecture"] == "rl10_double_finger"
    assert seal["discharge_coeff"] == pytest.approx(0.42, rel=1e-6)
    assert seal["throttling_reduction_factor"] == pytest.approx(
        0.42 / float(pmc.DYNAMIC_SEAL_DISCHARGE_COEFF), rel=1e-6
    )
    assert 0.0 < seal["leak_rate_kg_s"] < 0.01
    assert 0.0 < seal["leak_fraction_of_motor_flow"] < pmc.RL10_DOUBLE_FINGER_ALLOWABLE_LEAK_FRACTION
    assert seal["verdict"] == "PASS"


def test_section49_propulsive_aero_trade_space_and_upgrade_params():
    trades = pmc.evaluate_propulsive_aero_trade_space()
    assert trades["baseline_core_dry_kg"] == pytest.approx(pmc.CORE_VEHICLE_DRY_MASS_KG)
    assert trades["lightweight_core_dry_kg"] == pytest.approx(pmc.LIGHTWEIGHT_COMPOSITE_CORE_DRY_MASS_KG)
    assert trades["delta_v_gain_baseline_m_s"] > 0.0
    assert trades["lightweight_core_adaptive_bonus_m_s"] > 0.0
    assert trades["delta_v_gain_lightweight_m_s"] > 0.0
    assert trades["delta_v_lightweight_adaptive_m_s"] > trades["delta_v_baseline_adaptive_m_s"]

    p_std = pmc.get_propulsive_aero_upgrade_params()
    assert p_std["coupleBaseDragRelief"] is True
    assert p_std["enablePlumeBaseBleed"] is True
    assert p_std["splitPoweredCoastDrag"] is True
    assert p_std["applySealLeakage"] is True
    assert p_std["sealArchitecture"] == "rl10_double_finger"
    assert p_std["sealGapM"] == pytest.approx(0.035e-3)
    assert p_std["sealDischargeCoeff"] == pytest.approx(0.42)
    assert p_std["enableBoundaryLayerDisplacement"] is True
    assert p_std["applyTwoPhaseLoss"] is True
    assert p_std["enableDynamicTwoPhase"] is True
    assert p_std["enableSeparationSideLoads"] is True
    assert p_std["gravityModel"] == "inverse_square"

    p_opt = pmc.get_propulsive_aero_upgrade_params(
        use_high_solids_propellant=True,
        core_dry_mass_kg=pmc.LIGHTWEIGHT_COMPOSITE_CORE_DRY_MASS_KG,
    )
    assert "NH4CLO4(I)   wt%=70.0" in p_opt["thermoPropellantCard"]
    assert p_opt["dryMass"] == pytest.approx(pmc.LIGHTWEIGHT_COMPOSITE_CORE_DRY_MASS_KG)


def test_thermal_seal_and_constraints_rl10_double_finger_integration():
    preset = dict(ns.AUTHORITATIVE_MISSION_PRESET)
    res_rl10 = tsf.run_comprehensive_thermal_seal_assessment(preset, preset["AR0"], preset["ARmax"])
    assert res_rl10["all_passed"] is True
    assert res_rl10["seal_leakage"]["seal_architecture"] == "rl10_double_finger"
    assert res_rl10["seal_leakage"]["discharge_coeff"] == pytest.approx(0.42)
    assert res_rl10["seal_leakage"]["seal_gap_mm"] == pytest.approx(0.035)
    assert res_rl10["seal_leakage"]["verdict"] == "PASS"

    legacy_preset = dict(preset)
    legacy_preset.pop("sealArchitecture", None)
    legacy_preset.pop("sealGapM", None)
    legacy_preset.pop("sealDischargeCoeff", None)
    res_legacy = tsf.run_comprehensive_thermal_seal_assessment(legacy_preset, legacy_preset["AR0"], legacy_preset["ARmax"])
    assert res_legacy["seal_leakage"]["seal_architecture"] == "single_labyrinth_slot"
    assert res_legacy["seal_leakage"]["discharge_coeff"] == pytest.approx(0.60)
    assert res_legacy["seal_leakage"]["leak_rate_kg_s"] > res_rl10["seal_leakage"]["leak_rate_kg_s"]

    hw = ns.evaluate_adaptive_hardware_constraints(preset, preset["AR0"], preset["ARmax"])
    assert hw["allPassed"] is True
    seal_c = hw["constraints"]["sealsAndLeakage"]
    assert seal_c["sealArchitecture"] == "rl10_double_finger"
    assert seal_c["dischargeCoeff"] == pytest.approx(0.42)

    ns.configure_nozzle_models(preset)
    assert ns.NOZZLE_MODEL["seal_architecture"] == "rl10_double_finger"
    assert ns.NOZZLE_MODEL["seal_gap_m"] == pytest.approx(0.035e-3)
    assert ns.NOZZLE_MODEL["seal_discharge_coeff"] == pytest.approx(0.42)


def test_powered_vs_coast_base_drag_separation():
    p = dict(ns.AUTHORITATIVE_MISSION_PRESET)
    At = float(p["At"])
    Ae0 = At * float(p["AR0"])
    Ae_dep = At * float(p["ARmax"])

    m_grid = [0.2, 0.8, 1.2, 2.5, 5.0]
    ae_grid = [Ae0, Ae0, Ae_dep, Ae_dep, Ae_dep]
    pe_pa_grid = [0.8, 0.9, 1.2, 1.4, 2.0]

    tab_on = ns.build_mach_drag_table(
        p["cd"],
        D_body=p["diameter"],
        Ae0=Ae0,
        M_flight=m_grid,
        Ae_flight=ae_grid,
        Pe_over_Pa_flight=pe_pa_grid,
        is_powered=True,
        enable_plume_bleed=True,
    )
    tab_off = ns.build_mach_drag_table(
        p["cd"],
        D_body=p["diameter"],
        Ae0=Ae0,
        Ae=Ae_dep,
        is_powered=False,
        enable_plume_bleed=True,
    )

    cd_on_dict = {round(row[0], 4): row[1] for row in tab_on}
    cd_off_dict = {round(row[0], 4): row[1] for row in tab_off}
    # At transonic/low-supersonic M=1.2 with deployed geometry vs powered plume bleed,
    # distinct power-on vs power-off Cd values exist, and with identical Ae=Ae0, plume bleed lowers powered Cd.
    tab_on_const = ns.build_mach_drag_table(
        p["cd"], D_body=p["diameter"], Ae0=Ae0, M_flight=[0.5, 1.2, 3.0],
        Ae_flight=[Ae0, Ae0, Ae0], Pe_over_Pa_flight=[1.0, 1.5, 2.0],
        is_powered=True, enable_plume_bleed=True,
    )
    tab_off_const = ns.build_mach_drag_table(
        p["cd"], D_body=p["diameter"], Ae0=Ae0, Ae=Ae0,
        is_powered=False, enable_plume_bleed=True,
    )
    cd_on_m12 = dict((round(r[0], 4), r[1]) for r in tab_on_const)[1.2]
    cd_off_m12 = dict((round(r[0], 4), r[1]) for r in tab_off_const)[1.2]
    assert cd_on_m12 < cd_off_m12
    assert len(cd_on_dict) == len(cd_off_dict)

    # Verify build_rocketpy_rocket maps separate power_on_drag vs power_off_drag when provided
    import numpy as np
    burn_t = float(p["burnTime"])
    prop_m = float(pmc.PROPELLANT_MASS_KG)
    t_thrust = np.linspace(0.0, burn_t, 60)
    mdot_raw = np.where(t_thrust < 0.95 * burn_t, 1.0, np.maximum(0.0, (burn_t - t_thrust) / (0.05 * burn_t)))
    area_u = np.trapezoid(mdot_raw, t_thrust) if hasattr(np, "trapezoid") else np.trapz(mdot_raw, t_thrust)
    mdot_arr = mdot_raw * (prop_m / area_u)
    F_thrust = mdot_arr * float(p["isp"]) * pmc.G0
    rocket = ns.build_rocketpy_rocket(
        p, t_thrust, F_thrust, prop_m, At,
        drag_table=tab_on_const, power_off_drag_table=tab_off_const,
        propellant_mdot=(t_thrust, mdot_arr),
    )
    assert float(rocket.power_on_drag(1.2)) == pytest.approx(cd_on_m12, rel=1e-4)
    assert float(rocket.power_off_drag(1.2)) == pytest.approx(cd_off_m12, rel=1e-4)

    # Verify _ballistic_1dof uses power_off_drag_table strictly after burn cutoff
    traj_same = ns._ballistic_1dof(
        p, t_thrust, F_thrust, prop_m, drag_table=tab_on_const,
        propellant_mdot=(t_thrust, mdot_arr), power_off_drag_table=None,
    )
    traj_split = ns._ballistic_1dof(
        p, t_thrust, F_thrust, prop_m, drag_table=tab_on_const,
        propellant_mdot=(t_thrust, mdot_arr), power_off_drag_table=tab_off_const,
    )
    assert traj_split["apogee"] < traj_same["apogee"]


def test_authoritative_preset_full_fidelity_propulsive_aero_closure():
    preset = dict(ns.AUTHORITATIVE_MISSION_PRESET)
    res = ns.compare_nozzles(preset, max_iterations=5, force_1dof=True)

    assert res["coupling"]["converged"] is True
    apogee_fix = float(res["fixed"]["apogee"])
    apogee_ad = float(res["adaptive"]["apogee"])
    gain_pct = (apogee_ad - apogee_fix) / apogee_fix * 100.0

    # Clears USSA-76 1,000 km atmosphere validity ceiling while retaining >6.5% adaptive advantage
    assert 900_000.0 < apogee_fix < apogee_ad < 1_000_000.0
    assert gain_pct > 6.5

    # Powered vs coast base drag split active
    assert res["baseDragRelief"]["powerOnOffDragSplitApplied"] is True
    assert 0.0 < res["baseDragRelief"]["coastMeanReliefFactor"] < 1.0
    assert res["baseDragRelief"]["meanPlumeBleedReliefPct"] > 0.0

    # NASA RL10 double-finger sealing active and compliant
    seal = res["dynamicSealLeakage"]
    assert seal["applied"] is True
    assert seal["sealArchitecture"] == "rl10_double_finger"
    assert seal["sealGapM"] == pytest.approx(0.035e-3)
    assert seal["dischargeCoeff"] == pytest.approx(0.42)
    assert 0.0 < seal["meanLeakFractionPct"] < 0.1

    # Symmetrical internal gasdynamics and orbital gravity closure active
    assert res["boundaryLayerDisplacement"]["enabled"] is True
    assert res["twoPhaseFlow"]["applied"] is True
    assert res["twoPhaseFlow"]["isDynamic"] is True
    assert res["separationSideLoads"]["enabled"] is True
    assert res["gravityModel"]["model"] == "inverse_square"
    assert res["hardwareConstraints"]["allPassed"] is True
    assert res["hardwareModel"]["massKg"] == pytest.approx(4.320, abs=1e-4)
