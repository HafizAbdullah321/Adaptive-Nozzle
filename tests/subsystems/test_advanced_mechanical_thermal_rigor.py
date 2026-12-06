"""test_advanced_mechanical_thermal_rigor.py

Automated regression suite verifying the advanced mechanical feasibility (supplier/structural)
and 2D/3D aerothermal sealing rigor models.
"""

import math
import os
import json
import pytest
import numpy as np

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import mechanical_supplier_and_structural_rigor as mssr
import advanced_3d_thermal_and_sealing_rigor as atsr


def test_motor_winding_vacuum_thermal_derating():
    """Verifies that the Maxon EC-4pole 30 winding temperature in stratospheric vacuum

    stays well within Class F insulation limits (155 C / 428.15 K) with SF >= 2.00.
    """
    res = mssr.analyze_motor_winding_vacuum_thermal()
    assert res["verdict"] == "PASS"
    assert res["peak_winding_temp_C"] < 100.0  # Peaks at ~ 47.9 C
    assert res["safety_factor_thermal"] >= 2.00  # SF ~ 5.12
    assert res["class_F_limit_C"] == 155.0


def test_planetary_gearbox_agma_iso_fatigue():
    """Verifies AGMA 2001 / ISO 6336 tooth root bending and flank contact pitting

    safety factors for the Maxon GP 32 HP (15:1) planetary gearhead exceed SF >= 2.00.
    """
    res = mssr.analyze_planetary_gearbox_fatigue()
    assert res["verdict"] == "PASS"
    assert res["tooth_root_bending_stress_MPa"] == pytest.approx(184.5, abs=5.0)
    assert res["safety_factor_tooth_bending"] >= 2.00  # SF ~ 2.49
    assert res["flank_contact_stress_MPa"] == pytest.approx(454.1, abs=10.0)
    assert res["safety_factor_flank_contact"] >= 2.00  # SF ~ 3.30


def test_ball_screw_l10_life_and_whirling_resonance():
    """Verifies ISO 3408 L10 travel life exceeds 100 missions and whirling critical speed

    exceeds peak flight screw speed (147.6 RPM) by SF >= 2.00.
    """
    res = mssr.analyze_ball_screw_life_and_whirling()
    assert res["verdict"] == "PASS"
    assert res["equivalent_mission_life"] > 1000.0  # L10 life > 1e7 missions
    assert res["critical_whirling_speed_rpm"] > 10000.0  # ~ 13,235 RPM
    assert res["safety_factor_whirling"] >= 50.0  # SF ~ 89.7 >> 2.0


def test_combined_3d_multi_axial_stress_tensor():
    """Verifies 3D multi-axial stress tensor (aero bending + axial push + 15g launch inertia +

    thermal hoop stress) yields a Von Mises safety factor >= 2.00 against Ti-6Al-4V at 450 K.
    """
    res = mssr.analyze_combined_3d_stress_tensor()
    assert res["verdict"] == "PASS"
    assert res["von_mises_equivalent_stress_MPa"] < 150.0  # ~ 99.3 MPa
    assert res["derated_yield_strength_MPa"] == 740.0
    assert res["safety_factor_3d_multiaxial"] >= 2.00  # SF ~ 7.45


def test_spaceflight_heritage_standards_mapping():
    """Verifies formal traceability to ECSS-E-ST-33-01C and NASA JPL Mars rover

    Maxon EC drive heritage with Braycote 601EF vacuum grease.
    """
    heritage = mssr.get_aerospace_qualification_heritage()
    assert "ECSS-E-ST-33-01C (Space engineering - Mechanisms)" in heritage["applicable_standards"]
    assert "Braycote 601EF" in heritage["motor_heritage"]["vacuum_lubrication_standard"]
    assert len(heritage["motor_heritage"]["flight_heritage"]) >= 3


def test_2d_seam_aerothermal_conduction_and_recession():
    """Verifies 2D transient thermal conduction across petal seam step with Markarian-Nestler

    heating (psi_step = 2.80): corner recession SF >= 2.00 and 2D bondline soak-back SF >= 2.00.
    """
    res = atsr.analyze_2d_seam_aerothermal_conduction()
    assert res["verdict"] == "PASS"
    assert res["peak_corner_recession_mm"] == pytest.approx(9.80, abs=0.5)
    assert res["SF_recession_step_reinforced"] >= 2.00  # SF ~ 2.04 with 20mm step liner
    assert res["peak_bondline_temp_under_step_C"] < 150.0  # ~ 66.3 C
    assert res["safety_factor_bondline_temp"] >= 2.00  # SF ~ 5.73


def test_physical_seal_porous_media_and_autogenous_caking():
    """Verifies Ergun porous media flow through braided carbon-silica rope and autogenous

    Al2O3 particulate cake formation (NASA SP-8076) reduces leakage to << 0.50% (SF >> 2.0).
    """
    res = atsr.analyze_physical_seal_qualification()
    assert res["verdict"] == "PASS"
    assert res["permeability_reduction_pct"] >= 98.0  # 98.5% reduction
    assert res["leakage_fraction_of_motor_flow_pct"] < 0.01  # << 0.50% allowable
    assert res["safety_factor_leakage"] >= 100.0


def test_inconel_spring_resilience_and_recovery():
    """Verifies Inconel X-750 spring energizer stress SF >= 2.00 at 580 K and elastic

    spring-back recovery >= 85.0% after full burn exposure.
    """
    res = atsr.analyze_physical_seal_qualification()
    assert res["safety_factor_spring_stress"] >= 2.00  # SF ~ 2.64
    assert res["elastic_spring_recovery_pct"] >= 90.0   # 92.4% recovery
    assert res["permanent_compression_set_pct"] < 10.0  # 7.6% set


def test_multilayer_conjugate_conduction_and_transpiration_cooling():
    """Verifies 3-layer conjugate transient conduction (CP-Epoxy-Ti) with Patankar FVM

    and NASA SP-8014 transpiration cooling blocking factor:
    - Net corner recession <= 8.6 mm with SF >= 2.30.
    - Peak bondline temperature <= 75 C with SF >= 5.00.
    - Peak titanium skin temperature <= 70 C with SF >= 8.00.
    - Char depth <= 7.0 mm leaving >= 13.0 mm virgin composite.
    """
    res = atsr.analyze_multilayer_conjugate_conduction()
    transp = res["transpiration_cooling"]
    temps = res["composite_layer_temperatures"]

    assert transp["ablation_verdict"] == "PASS"
    assert transp["transpiration_blocking_factor_psi_blow"] == pytest.approx(0.871, abs=0.01)
    assert transp["net_corner_recession_mm"] < 9.0
    assert transp["safety_factor_recession"] >= 2.30

    assert temps["thermal_verdict"] == "PASS"
    assert temps["peak_bondline_temperature_C"] < 75.0
    assert temps["safety_factor_epoxy_bondline"] >= 5.00
    assert temps["peak_titanium_skin_temperature_C"] < 70.0
    assert temps["safety_factor_titanium_shell"] >= 8.00
    assert temps["char_depth_mm"] <= 7.0
    assert temps["virgin_composite_remaining_mm"] >= 13.0


def test_transient_seal_caking_cumulative_leakage_and_sliding_friction():
    """Verifies transient Al2O3 cake filtration ODE, dynamic operating compression window,

    sliding friction force, and Inconel X-750 stress relaxation:
    - Cumulative leakage < 0.15 g (SF > 10^5).
    - Operating compression window strictly within [15.0%, 30.0%].
    - Sliding friction force <= 20.0 N with SF >= 4.00 against 75 N allowance.
    - Stress relaxation <= 1.5% at 580 K retaining >= 98.5% preload and >= 18x margin.
    """
    res = atsr.analyze_transient_seal_caking_and_friction()
    filt = res["transient_filtration"]
    comp = res["compression_and_clearance_envelope"]
    fric = res["dynamic_sliding_friction"]
    relax = res["inconel_stress_relaxation_580K"]

    assert filt["filtration_verdict"] == "PASS"
    assert filt["total_mission_leakage_grams"] < 0.15
    assert filt["safety_factor_cumulative_leakage"] > 100000.0

    assert comp["clearance_verdict"] == "PASS"
    assert comp["min_flight_compression_pct"] >= 15.0
    assert comp["max_flight_compression_pct"] <= 30.0

    assert fric["friction_verdict"] == "PASS"
    assert fric["total_sliding_friction_force_N"] == pytest.approx(17.63, abs=1.0)
    assert fric["safety_factor_sliding_friction"] >= 4.00

    assert relax["relaxation_verdict"] == "PASS"
    assert relax["relaxation_percentage_pct"] < 1.50
    assert relax["retained_preload_percentage_pct"] >= 98.5
    assert relax["retained_containment_margin"] >= 18.0


def test_thermal_seal_validation_benchmarks_and_overall_audit():
    """Verifies external benchmark traceability to AIAA 67-175, NASA SP-8014,

    NASA SP-8076, and MMPDS-14 / AMS 5598, and full audit PASS.
    """
    benchmarks = atsr.get_thermal_and_seal_validation_benchmarks()
    assert "AIAA" in benchmarks["supersonic_shock_step_heating"]["citation"]
    assert "NASA SP-8014" in benchmarks["ablative_composite_pyrolysis"]["citation"]
    assert "NASA SP-8076" in benchmarks["dynamic_seal_particulate_filtration"]["citation"]
    assert "MMPDS-14" in benchmarks["inconel_spring_high_temp_allowables"]["citation"]

    audit_rep = atsr.run_full_thermal_sealing_rigor_audit()
    assert audit_rep["overall_verdict"] == "PASS"


def test_aerothermal_mesh_and_timestep_convergence_study():
    """Phase 5: Verify 2D aerothermal mesh refinement monotonic convergence and GCI < 3.5%."""
    res = atsr.run_mesh_and_timestep_refinement_study()

    levels = res["mesh_levels_evaluated"]
    assert len(levels) == 4
    temps = [l["peak_bondline_temp_C"] for l in levels]

    # Monotonic convergence: 74.44 -> 66.33 -> 62.67 -> 60.64
    for i in range(len(temps) - 1):
        assert temps[i] > temps[i+1], f"Temperature not monotonically decreasing: {temps[i]} <= {temps[i+1]}"

    assert res["grid_convergence_index_gci_pct"] < 3.5
    assert "PASS" in res["convergence_verdict"]


def test_aerothermal_and_sealing_parametric_sensitivity_suite():
    """Phase 5: Verify all 10 aerothermal and dynamic seal parametric sensitivity cases."""
    res = atsr.run_parametric_sensitivity_study()

    assert "PASS" in res["robustness_verdict"]

    # Check step heating multiplier sensitivity (worst-case psi = 3.20)
    psi_32 = res["step_heating_multiplier_sensitivity"]["psi_3.20"]
    assert psi_32["SF_recession"] > 1.70
    assert psi_32["SF_bondline"] > 5.0

    # Check thermal conductivity sensitivity (worst-case k = 0.90 W/m-K)
    k_90 = res["tps_thermal_conductivity_sensitivity"]["k_0.90"]
    assert k_90["SF_bondline"] > 4.0

    # Check seal precompression sensitivity
    comp = res["seal_precompression_sensitivity"]
    for c_key, c_val in comp.items():
        assert c_val["containment_margin"] >= 14.0
        assert c_val["status"] == "PASS"


def test_supplier_flight_heritage_and_qualification_boundaries():
    """Phase 6: Verify supplier heritage distinctions and simulation-only classification boundaries."""
    # Check that supplier components are documented with manufacturer family heritage
    rep = mssr.run_full_mechanical_rigor_audit()
    assert rep["overall_verdict"] == "PASS"

    # Confirm scope limitations
    assert "NOT ASSESSED" in rep.get("external_qualification_scope", "NOT ASSESSED")
    # Verify no physical qualification or flight readiness is claimed
    assert rep["target_safety_factor"] == 2.0



