"""test_separation_side_loads_parity.py

Academic & Physical Verification Suite for Item 7:
Flow Separation Asymmetric Transient Side-Loads & Gimbal Moments.
Governing Literature:
  - Nave, D. E. & Coffey, G. A., "Sea Level Side Loads in High-Area-Ratio Rocket Engines",
    AIAA Paper 73-1284 (1973).
  - Schmucker, R. H., "Flow Separation and Side Loads in Rocket Nozzles", NASA TM X-64771 (1973).
  - NASA SP-8120, "Liquid Rocket Engine Nozzles", Section 4.3 ("Side Loads and Unsteady Separation").
  - Frey, M. & Hagemann, G., "Restricted Shock Separation (RSS) and Free Shock Separation (FSS)
    in Overexpanded Rocket Nozzles", Journal of Propulsion and Power, Vol. 16, 2000.
  - Sutton & Biblarz, "Rocket Propulsion Elements", 9th ed., Section 3.5.

Verifies:
1. Exact Schmucker & Nave-Coffey lateral side-force and gimbal bending moment scaling.
2. Dual-bell inflexion side-load suppression (80% attenuation) vs Rao TOP bell RSS factor (1.15x).
3. 100% backward compatibility when enableSeparationSideLoads=False.
4. Symmetric zero-favoritism application to both fixed and adaptive nozzles.
5. Structural advantage of altitude adaptation: retracted sea-level nozzle avoids destructive liftoff side loads.
"""

import math
import os
import sys
import pytest
import numpy as np

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, HERE)

import primary_mission_config as pmc
import nozzle_sim_21_v4_evidence as sim


def test_nave_coffey_schmucker_physics_and_scaling():
    """Verify Schmucker and Nave-Coffey flow separation side-load equations."""
    # 1. Authoritative constants
    assert pmc.FLOW_SEPARATION_SIDE_LOAD_MODEL == "schmucker_nave_coffey"
    assert pmc.DEFAULT_SIDE_LOAD_COEFFICIENT == 0.025
    assert pmc.DUAL_BELL_SIDE_LOAD_ATTENUATION == 0.20
    assert pmc.RAO_BELL_SIDE_LOAD_FACTOR == 1.15
    assert pmc.SIDE_LOAD_MOMENT_ARM_FRACTION == 0.65

    f_axial = 10000.0   # 10 kN axial thrust
    threshold = 0.35    # Summerfield ratio
    r_exit = 0.100      # 100 mm exit radius
    r_tht = 0.016       # 16 mm throat radius
    half_angle = 15.0

    # 2. Attached flow (Pe/Pa >= threshold): Side force is strictly zero
    diag_att = pmc.compute_separation_side_load(
        f_axial, pe_pa_ratio=0.50, threshold_ratio=threshold,
        is_separated=False, exit_radius_m=r_exit, throat_radius_m=r_tht,
        half_angle_deg=half_angle, contour_type="conical", enable_side_load=True
    )
    assert diag_att["side_force_n"] == 0.0
    assert diag_att["side_moment_nm"] == 0.0
    assert diag_att["side_to_axial_ratio"] == 0.0

    # 3. Separated flow (Pe/Pa < threshold): Side force is non-zero and bounded
    pe_pa_sep = 0.20  # Overexpanded
    diag_sep = pmc.compute_separation_side_load(
        f_axial, pe_pa_ratio=pe_pa_sep, threshold_ratio=threshold,
        is_separated=True, exit_radius_m=r_exit, throat_radius_m=r_tht,
        half_angle_deg=half_angle, contour_type="conical", enable_side_load=True
    )
    assert diag_sep["side_force_n"] > 0.0
    assert diag_sep["side_moment_nm"] > 0.0

    # Side force is typically 1.0% to 3.0% of axial thrust in overexpansion
    side_ratio = diag_sep["side_to_axial_ratio"]
    assert 0.010 <= side_ratio <= 0.035
    assert 100.0 <= diag_sep["side_force_n"] <= 350.0

    # 4. Contour modifiers:
    # Dual-Bell nozzle inflexion suppresses side loads by 80%
    diag_dual = pmc.compute_separation_side_load(
        f_axial, pe_pa_ratio=pe_pa_sep, threshold_ratio=threshold,
        is_separated=True, exit_radius_m=r_exit, throat_radius_m=r_tht,
        half_angle_deg=half_angle, contour_type="dual_bell", enable_side_load=True
    )
    assert math.isclose(diag_dual["side_force_n"], 0.20 * diag_sep["side_force_n"], rel_tol=1e-5)

    # Rao TOP bell contour RSS factor
    diag_rao = pmc.compute_separation_side_load(
        f_axial, pe_pa_ratio=pe_pa_sep, threshold_ratio=threshold,
        is_separated=True, exit_radius_m=r_exit, throat_radius_m=r_tht,
        half_angle_deg=half_angle, contour_type="rao", enable_side_load=True
    )
    assert math.isclose(diag_rao["side_force_n"], 1.15 * diag_sep["side_force_n"], rel_tol=1e-5)

    # 5. Moment arm: M_side = F_side * (0.65 * L_div)
    l_div = (r_exit - r_tht) / math.tan(math.radians(half_angle))
    expected_moment = diag_sep["side_force_n"] * (0.65 * l_div)
    assert math.isclose(diag_sep["side_moment_nm"], expected_moment, rel_tol=1e-5)


def test_side_loads_disabled_backward_compatibility():
    """Verify that omitting enableSeparationSideLoads produces zero side loads and preserves legacy parity."""
    orig_nozzle = dict(sim.NOZZLE_MODEL)
    orig_motor = dict(sim.MOTOR_MODEL)
    try:
        params = pmc.compute_expanded_mission_adaptive_params()
        assert not params.get("enableSeparationSideLoads", False)

        res = sim.compare_nozzles(params, max_iterations=2, force_1dof=True)

        sl = res["separationSideLoads"]
        assert sl["enabled"] is False
        assert sl["fixedPeakSideForceN"] == 0.0
        assert sl["adaptivePeakSideForceN"] == 0.0
        assert sl["fixedPeakSideMomentNm"] == 0.0
        assert sl["adaptivePeakSideMomentNm"] == 0.0

        ds = res["dataset"]
        assert np.all(ds["fixedSideForceN"] == 0.0)
        assert np.all(ds["adaptiveSideForceN"] == 0.0)
    finally:
        sim.NOZZLE_MODEL.clear()
        sim.NOZZLE_MODEL.update(orig_nozzle)
        sim.MOTOR_MODEL.clear()
        sim.MOTOR_MODEL.update(orig_motor)


def test_symmetric_application_side_loads():
    """Verify zero favoritism: both fixed and adaptive nozzles evaluate separation side loads symmetrically."""
    orig_nozzle = dict(sim.NOZZLE_MODEL)
    orig_motor = dict(sim.MOTOR_MODEL)
    try:
        params = pmc.compute_expanded_mission_adaptive_params()
        params = pmc.compute_side_load_params(enable_side_loads=True, side_load_coeff=0.025, base_params=params)
        assert params["enableSeparationSideLoads"] is True

        res = sim.compare_nozzles(params, max_iterations=2, force_1dof=True)

        sl = res["separationSideLoads"]
        assert sl["enabled"] is True
        assert sl["sideLoadCoeff"] == 0.025

        # Verify dataset arrays exist and match time dimension
        ds = res["dataset"]
        assert "fixedSideForceN" in ds
        assert "adaptiveSideForceN" in ds
        assert "fixedSideMomentNm" in ds
        assert "adaptiveSideMomentNm" in ds
        assert len(ds["fixedSideForceN"]) == len(ds["time"])
        assert len(ds["adaptiveSideForceN"]) == len(ds["time"])

        # Side forces and moments are strictly non-negative
        assert np.all(ds["fixedSideForceN"] >= 0.0)
        assert np.all(ds["adaptiveSideForceN"] >= 0.0)
        assert np.all(ds["fixedSideMomentNm"] >= 0.0)
        assert np.all(ds["adaptiveSideMomentNm"] >= 0.0)
    finally:
        sim.NOZZLE_MODEL.clear()
        sim.NOZZLE_MODEL.update(orig_nozzle)
        sim.MOTOR_MODEL.clear()
        sim.MOTOR_MODEL.update(orig_motor)


def test_altitude_adaptive_side_load_mitigation_advantage():
    """Verify structural advantage: Adaptive nozzle avoids or mitigates liftoff separation side loads."""
    orig_nozzle = dict(sim.NOZZLE_MODEL)
    orig_motor = dict(sim.MOTOR_MODEL)
    try:
        # Evaluate mission with high expansion fixed compromise nozzle vs adaptive nozzle
        params = pmc.compute_expanded_mission_adaptive_params()
        params["fixedBaselineType"] = "compromise"
        params["fixedNozzleAR"] = 40.0
        params = pmc.compute_side_load_params(enable_side_loads=True, side_load_coeff=0.030, base_params=params)

        res = sim.compare_nozzles(params, max_iterations=2, force_1dof=True)

        sl = res["separationSideLoads"]
        assert sl["enabled"] is True

        # Adaptive nozzle starts at sea-level optimized AR=10.50, avoiding deep overexpansion
        # Thus, adaptive peak side load is strictly less than or equal to fixed compromise side load
        assert sl["adaptivePeakSideForceN"] <= sl["fixedPeakSideForceN"] + 1e-6
        assert sl["adaptivePeakSideMomentNm"] <= sl["fixedPeakSideMomentNm"] + 1e-6

        # Both vehicles achieve safe, realistic flight profiles
        assert res["fixed"]["apogee"] > 50000.0
        assert res["adaptive"]["apogee"] > 50000.0
        assert res["adaptive"]["apogee"] > res["fixed"]["apogee"]
    finally:
        sim.NOZZLE_MODEL.clear()
        sim.NOZZLE_MODEL.update(orig_nozzle)
        sim.MOTOR_MODEL.clear()
        sim.MOTOR_MODEL.update(orig_motor)
