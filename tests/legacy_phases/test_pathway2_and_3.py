"""test_pathway2_and_3.py

Automated verification test suite for:
- Pathway 2: Vehicle Scaling Economics (Scales 0, 1, 2, 3)
- Pathway 3: Architectural Changes (Upper-Stage Vacuum Applications & Jettisoning Dynamics)
"""

import json
import math
import os
import pytest
import numpy as np

import vehicle_scaling_and_architectural_study as vsa

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RESULTS_FILE = next((p for p in (os.path.join(HERE, "vehicle_scaling_and_architectural_results.json"), os.path.join(HERE, "outputs", "reports", "vehicle_scaling_and_architectural_results.json"), os.path.join(HERE, "outputs", "data", "vehicle_scaling_and_architectural_results.json")) if os.path.exists(p)), os.path.join(HERE, "outputs", "reports", "vehicle_scaling_and_architectural_results.json"))


@pytest.fixture(scope="module")
def results():
    with open(RESULTS_FILE, "r") as f:
        return json.load(f)


# =============================================================================
# 1. PATHWAY 2: SUBSYSTEM SIZING & SCALING LAWS
# =============================================================================

def test_throat_area_scales_linearly_with_thrust():
    """Verify that throat area At scales linearly with thrust across all scales."""
    scales = [
        (316.644, 12000.0),
        (3000.0, 115000.0),
        (15000.0, 575000.0),
        (60000.0, 2300000.0),
    ]
    for glom, thrust in scales:
        cfg = vsa.size_vehicle_scale_configuration("test", glom, thrust)
        ratio = thrust / cfg["throat_area_m2"]
        assert math.isclose(ratio, 1.5024e7, rel_tol=1e-3)


def test_linear_dimensions_scale_with_square_root_of_thrust():
    """Verify that throat radius, exit radii, and stroke scale with sqrt(Thrust)."""
    cfg0 = vsa.size_vehicle_scale_configuration("Scale 0", 316.644389, 12000.0)
    cfg1 = vsa.size_vehicle_scale_configuration("Scale 1", 3000.0, 115000.0)

    thrust_ratio = 115000.0 / 12000.0
    expected_linear_ratio = math.sqrt(thrust_ratio)

    actual_r_ratio = cfg1["throat_radius_mm"] / cfg0["throat_radius_mm"]
    actual_stroke_ratio = cfg1["slant_stroke_mm"] / cfg0["slant_stroke_mm"]

    assert math.isclose(actual_r_ratio, expected_linear_ratio, rel_tol=1e-3)
    assert math.isclose(actual_stroke_ratio, expected_linear_ratio, rel_tol=1e-3)


def test_mechanism_mass_scales_super_linearly():
    """Verify that structural mechanism mass scales super-linearly (> 1.0) with GLOM
    due to pressure hoop/bending thickness and cantilever gust loading.
    """
    cfg0 = vsa.size_vehicle_scale_configuration("Scale 0", 316.644389, 12000.0)
    cfg1 = vsa.size_vehicle_scale_configuration("Scale 1", 3000.0, 115000.0)
    cfg2 = vsa.size_vehicle_scale_configuration("Scale 2", 15000.0, 575000.0)
    cfg3 = vsa.size_vehicle_scale_configuration("Scale 3", 60000.0, 2300000.0)

    # Mechanism mass fraction (% of dry mass) increases as scale increases
    frac0 = cfg0["mechanism_dry_mass_fraction_pct"]
    frac1 = cfg1["mechanism_dry_mass_fraction_pct"]
    frac2 = cfg2["mechanism_dry_mass_fraction_pct"]
    frac3 = cfg3["mechanism_dry_mass_fraction_pct"]

    assert frac0 < frac1 < frac2 < frac3, (
        f"Mechanism mass fraction must grow with scale: {frac0:.1f}% -> {frac1:.1f}% -> {frac2:.1f}% -> {frac3:.1f}%"
    )
    assert frac0 < 20.0
    assert frac3 > 45.0  # consumes nearly half of dry mass at orbital scale


# =============================================================================
# 2. PATHWAY 2: TRAJECTORY PERFORMANCE ACROSS SCALES
# =============================================================================

def test_adaptive_nozzle_underperforms_fixed_baseline_at_all_scales(results):
    """Verify that the adaptive nozzle fails to outperform the fixed baseline
    across all 4 vehicle classes (316 kg to 60,000 kg).
    """
    scaling = results["pathway_2_vehicle_scaling"]
    for s in scaling:
        name = s["configuration"]["scale_name"]
        traj = s["trajectory"]
        delta_h = traj["net_gain_vs_lightweight_km"]
        outperforms = traj["outperforms_baseline"]

        assert not outperforms, f"{name} must not outperform fixed baseline"
        assert delta_h < 0.0, f"{name} delta apogee must be negative, got {delta_h:+.2f} km"


def test_deficit_widens_with_vehicle_scale(results):
    """Verify that the performance deficit widens from -105 km at 316 kg to -591 km at 60 t."""
    scaling = results["pathway_2_vehicle_scaling"]
    deltas = [s["trajectory"]["net_gain_vs_lightweight_km"] for s in scaling]

    # Check strictly monotonic widening of deficit
    for i in range(len(deltas) - 1):
        assert deltas[i] > deltas[i+1], f"Deficit must widen: {deltas[i]:.1f} km vs {deltas[i+1]:.1f} km"

    assert deltas[0] < -100.0
    assert deltas[-1] < -550.0


def test_break_even_mass_fraction_collapses_with_scale(results):
    """Verify that the break-even mechanism mass fraction ceiling collapses from 10.9% to 1.5%."""
    scaling = results["pathway_2_vehicle_scaling"]
    be_fractions = [s["trajectory"]["break_even_mass_fraction_pct"] for s in scaling]

    for i in range(len(be_fractions) - 1):
        assert be_fractions[i] > be_fractions[i+1], (
            f"Break-even fraction must decrease with scale: {be_fractions[i]:.2f}% vs {be_fractions[i+1]:.2f}%"
        )

    assert be_fractions[0] > 10.0
    assert be_fractions[-1] < 2.0


# =============================================================================
# 3. PATHWAY 3: ARCHITECTURAL CHANGES (UPPER STAGES)
# =============================================================================

def test_upper_stage_continuous_adaptation_thermodynamically_useless(results):
    """Verify that in near-vacuum (P_a < 1.0 kPa), continuous altitude compensation
    provides zero aerodynamic benefit and is inferior to fixed vacuum bells.
    """
    us = results["pathway_3_upper_stage"]
    assert "ZERO" in us["flow_separation_risk"]
    assert "ZERO" in us["continuous_altitude_compensation_benefit"]

    comp = us["configurations_comparison"]
    fixed_bell = comp["Fixed Vacuum Bell (AR=80)"]
    adaptive = comp["Adaptive Sliding Petal (AR=15->80)"]

    assert fixed_bell["vacuum_isp_s"] > adaptive["vacuum_isp_s"]
    assert fixed_bell["mass_kg"] < adaptive["mass_kg"]
    assert "SUPERIOR" in fixed_bell["verdict"]
    assert "FAIL" in adaptive["verdict"]


# =============================================================================
# 4. PATHWAY 3: ARCHITECTURAL CHANGES (JETTISONING DYNAMICS)
# =============================================================================

def test_post_burnout_jettisoning_vacuum_physics(results):
    """Verify that post-burnout jettisoning yields zero coast velocity gain in vacuum,
    and carrying separation hardware reduces apogee by ~ -41.7 km.
    """
    jett = results["pathway_3_jettisoning"]
    post_bo = jett["scenarios"]["Post_Burnout_Jettisoning"]

    assert post_bo["apogee_change_from_coast_mass_reduction_km"] == 0.00
    assert post_bo["apogee_penalty_from_separation_hardware_km"] < -40.0
    assert "FAIL" in post_bo["verdict"]


def test_mid_flight_jettisoning_isp_destruction(results):
    """Verify that mid-flight petal jettisoning destroys vacuum Isp, resulting in net deficit."""
    jett = results["pathway_3_jettisoning"]
    mid_fl = jett["scenarios"]["Mid_Flight_Post_Expansion_Jettisoning"]

    assert mid_fl["isp_penalty_remaining_burn_s"] < -10.0
    assert mid_fl["net_apogee_impact_km"] < -30.0
    assert "FAIL" in mid_fl["verdict"]
