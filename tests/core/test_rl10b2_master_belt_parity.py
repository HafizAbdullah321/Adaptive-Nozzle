"""test_rl10b2_master_belt_parity.py

Verification tests for Improvement #1:
RL10B-2 Single-Master Actuator + Kevlar Synchronous Cogged Belt Drive
integrated across primary_mission_config, sliding_petal_mass_model,
actuator_kinematics_model, petal_rail_structural_analysis,
actuator_model_rework, actuator_performance_scenarios,
mechanical_supplier_and_structural_rigor, and nozzle_sim_21_v4_evidence.
"""

import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import actuator_kinematics_model as akm
import actuator_model_rework as amr
import actuator_performance_scenarios as aps
import mechanical_supplier_and_structural_rigor as msr
import nozzle_sim_21_v4_evidence as ns
import petal_rail_structural_analysis as prsa
import primary_mission_config as pmc
import sliding_petal_mass_model as spmm


def test_rl10b2_24_component_catalog_and_mass_savings():
    """Verify 24-component catalog masses for both distributed and RL10B-2 architectures."""
    expected_legacy = {
        "optimized_composite": 4.580,
        "optimistic": 9.983,
        "nominal": 13.392,
        "conservative": 18.799,
    }
    expected_rl10b2 = {
        "optimized_composite": 4.320,
        "optimistic": 8.773,
        "nominal": 11.902,
        "conservative": 16.885,
    }
    for tier, m_leg in expected_legacy.items():
        bu_leg = pmc.compute_detailed_bottom_up_mass(mode=tier)
        assert bu_leg["sync_drive_architecture"] == "distributed_three_motor"
        assert bu_leg["num_components"] == 24
        assert bu_leg["total_mechanism_mass_kg"] == pytest.approx(m_leg, abs=1e-4)

        bu_belt = pmc.compute_detailed_bottom_up_mass(
            mode=tier, sync_drive_architecture=pmc.SYNC_DRIVE_RL10B2
        )
        assert bu_belt["sync_drive_architecture"] == "rl10b2_master_belt"
        assert bu_belt["num_components"] == 24
        assert bu_belt["total_mechanism_mass_kg"] == pytest.approx(expected_rl10b2[tier], abs=1e-4)
        assert bu_belt["total_mechanism_mass_kg"] < bu_leg["total_mechanism_mass_kg"]

        # Verify exact cross-module parity with sliding_petal_mass_model
        cat_belt = spmm.compute_13_category_mass_breakdown(
            tier=tier, sync_drive_architecture=pmc.SYNC_DRIVE_RL10B2
        )
        assert cat_belt["total_mechanism_mass_kg"] == pytest.approx(
            bu_belt["total_mechanism_mass_kg"], abs=1e-4
        )
        assert sum(cat_belt["category_totals_kg"].values()) == pytest.approx(
            cat_belt["total_mechanism_mass_kg"], abs=1e-4
        )


def test_rl10b2_synchronous_belt_first_principles_mechanics():
    """Independently check RL10B-2 Kevlar belt stretch skew, tensions, and master brake."""
    res = pmc.evaluate_rl10b2_synchronous_belt_mechanics()
    assert res["architecture"] == "rl10b2_master_belt"
    assert res["master_motor_count"] == 1
    assert res["driven_ball_screw_count"] == 3
    assert res["electronic_timing_jitter_skew_m"] == 0.0

    # Independent analytical verification
    delta_f = 0.15 * pmc.INTEGRATED_NORMAL_FORCE_PER_PETAL_N
    delta_tau = (delta_f * pmc.BALL_SCREW_LEAD_M) / (2.0 * math.pi * pmc.BALL_SCREW_EFFICIENCY)
    delta_t_belt = delta_tau / (pmc.RL10B2_BELT_EFFICIENCY * pmc.RL10B2_BELT_PULLEY_RADIUS_M)
    l_span = (2.0 * math.pi / 3.0) * pmc.RL10B2_BELT_SPAN_RADIUS_M
    delta_l = (delta_t_belt * l_span) / pmc.RL10B2_KEVLAR_BELT_EA_N
    expected_skew_mm = (delta_l / pmc.RL10B2_BELT_PULLEY_RADIUS_M) * (
        pmc.BALL_SCREW_LEAD_M / (2.0 * math.pi)
    ) * 1000.0

    assert res["petal_skew_mm"] == pytest.approx(expected_skew_mm, rel=1e-6)
    assert res["petal_skew_mm"] < res["allowable_skew_mm"]
    assert res["SF_synchronization"] >= 2.0
    assert res["belt_tensile_safety_factor"] >= 2.0
    assert res["belt_tooth_shear_safety_factor"] >= 2.0
    assert res["brake_steady_safety_factor"] >= 2.0
    assert res["brake_shock_safety_factor"] >= 2.0
    assert res["verdict"] == "PASS"


def test_cross_module_rl10b2_synchronization():
    """Verify RL10B-2 integration across kinematics, structural, rework, scenarios, and rigor modules."""
    # 1. Kinematics synchronization check (RL10B-2 + legacy default preserved)
    geom = akm.SlidingNozzleGeometry(
        At=pmc.THROAT_AREA_M2,
        AR0=pmc.AR0_PRIMARY,
        ARmax=pmc.ARMAX_PRIMARY,
        half_angle_deg=pmc.NOZZLE_HALF_ANGLE_DEG,
        lead_m=pmc.BALL_SCREW_LEAD_M,
        gearbox_ratio=pmc.PLANETARY_GEAR_RATIO,
        max_screw_rpm=pmc.BALL_SCREW_SPEED_LIMIT_RPM,
        max_stroke_accel_m_s2=1.30,
    )
    t_kin = np.linspace(0.0, float(pmc.BURN_DURATION_S), 300)
    target_ae_kin = np.linspace(geom.Ae0, geom.Aemax, 300)
    sim_kin = akm.simulate_bounded_sliding_actuator(t_kin, target_ae_kin, geom, tau_s=0.050)

    kin_leg = akm.simulate_three_petal_synchronization(
        t_arr=t_kin,
        s_nom=sim_kin["slant_stroke_s_m"],
        vs_nom=sim_kin["velocity_s_m_s"],
        geom=geom,
    )
    assert kin_leg["sync_error_electronic_jitter_max_mm"] > 0.0

    kin_belt = akm.simulate_three_petal_synchronization(
        t_arr=t_kin,
        s_nom=sim_kin["slant_stroke_s_m"],
        vs_nom=sim_kin["velocity_s_m_s"],
        geom=geom,
        sync_drive_architecture=pmc.SYNC_DRIVE_RL10B2,
    )
    assert kin_belt["sync_drive_architecture"] == "rl10b2_master_belt"
    assert kin_belt["sync_error_electronic_jitter_max_mm"] == 0.0
    assert kin_belt["sync_safety_factor"] >= 2.0
    assert kin_belt["verdict"] == "PASS"

    # 2. Structural anti-racking check (RL10B-2 + legacy 0.0171 mm preserved)
    arch_leg = prsa.evaluate_petal_synchronization_and_anti_racking(
        delta_friction_coeff=0.15
    )
    assert math.isclose(arch_leg["tie_ring_deflection_mm"], 0.0171, abs_tol=0.001)
    arch_belt = prsa.evaluate_petal_synchronization_and_anti_racking(
        delta_friction_coeff=0.15,
        sync_drive_architecture=pmc.SYNC_DRIVE_RL10B2,
    )
    assert arch_belt["verdict"] == "PASS"
    assert arch_belt["SF_synchronization"] >= 2.0
    assert arch_belt["tie_ring_deflection_mm"] < arch_belt["allowable_skew_mm"]

    # 3. Actuator rework feasibility check
    p_belt = pmc.get_rl10b2_master_belt_params(dict(ns.AUTHORITATIVE_MISSION_PRESET))
    rework = amr.compute_sliding_petal_feasibility(p_belt, ns.AR0_DEFAULT, ns.ARMAX_DEFAULT)
    assert rework["sync_drive_architecture"] == "rl10b2_master_belt"
    assert rework["master_motor_count"] == 1
    assert rework["driven_screws_per_motor"] == 3
    assert rework["rl10b2_belt_mechanics"]["verdict"] == "PASS"
    assert rework["drive_sliding"]["bushing"]["torque_verdict_flight"] == "PASS"
    assert rework["drive_sliding"]["holding_brake"]["verdict"] == "PASS"
    assert rework["power_electrical"]["verdict"] == "PASS"

    # 4. Performance scenarios check (legacy 3-scenario dict unchanged + RL10B-2 scenario passes)
    predef = aps.get_predefined_scenarios()
    assert set(predef.keys()) == {"Conservative", "Nominal", "Optimistic"}

    cfg_belt = aps.get_rl10b2_scenario("optimized_composite")
    t_arr = np.linspace(0.0, float(pmc.BURN_DURATION_S), 400)
    target_ar = np.linspace(pmc.AR0_PRIMARY, pmc.ARMAX_PRIMARY, 400)
    res_scen = aps.simulate_scenario_performance(
        cfg=cfg_belt,
        t_arr=t_arr,
        target_area_arr=target_ar * pmc.THROAT_AREA_M2,
        vehicle_accel_arr=np.linspace(35.0, 140.0, 400),
        gas_normal_force_per_petal_arr=np.linspace(3560.0, 1200.0, 400),
        At=pmc.THROAT_AREA_M2,
        AR0=pmc.AR0_PRIMARY,
        ARmax=pmc.ARMAX_PRIMARY,
        half_angle_deg=pmc.NOZZLE_HALF_ANGLE_DEG,
    )
    assert res_scen["summary"]["verdict"] == "PASS"
    assert np.allclose(
        res_scen["P_elec_total_bus_W"][1:],
        res_scen["P_elec_per_act_W"][1:] + cfg_belt.avionics_power_baseline_W,
        rtol=1e-6,
    )

    # 5. Mechanical supplier rigor audit check
    belt_audit = msr.analyze_rl10b2_synchronous_belt_heritage()
    assert belt_audit["verdict"] == "PASS"
    assert belt_audit["belt_heritage"]["reference_system"].startswith("Pratt & Whitney")


def test_nozzle_sim_authoritative_preset_uses_rl10b2_bottom_up_mass():
    """Verify AUTHORITATIVE_MISSION_PRESET removes actuatorMass override via 4.320 kg bottom-up RL10B-2 mass."""
    preset = dict(ns.AUTHORITATIVE_MISSION_PRESET)
    assert preset["syncDriveArchitecture"] == "rl10b2_master_belt"
    assert preset["actuatorMass"] is None

    hw_model = ns.compute_adaptive_hardware_model(preset, ns.AR0_DEFAULT, ns.ARMAX_DEFAULT)
    assert hw_model["syncDriveArchitecture"] == "rl10b2_master_belt"
    assert hw_model["masterMotorCount"] == 1
    assert hw_model["drivenBallScrewCount"] == 3
    assert hw_model["massKg"] == pytest.approx(4.320, abs=1e-4)
    assert hw_model["beltSynchronization"]["verdict"] == "PASS"
    assert hw_model["torqueMargin"] >= 1.0
    assert hw_model["powerSufficient"] is True

    # Full 1-DOF coupled comparison run to verify trajectory, Section 13 mass breakdown, and superiority
    res = ns.compare_nozzles(preset, force_1dof=True)
    assert res["coupling"]["converged"] is True
    assert res["actuatorMass"] == pytest.approx(4.320, abs=1e-4)

    hw_acct = ns.hardware_mass_accounting(res, preset)
    assert hw_acct["breakdownKnown"] is True
    assert hw_acct["includedAdaptiveHardwareKg"] == pytest.approx(4.320, abs=1e-4)
    assert sum(hw_acct["massBreakdownKg"].values()) == pytest.approx(4.320, abs=1e-4)

    # Adaptive nozzle strictly outperforms fixed baseline
    assert res["adaptive"]["apogee"] > res["fixed"]["apogee"]
    assert res["impulseAdaptive"] > res["impulseFixed"]
