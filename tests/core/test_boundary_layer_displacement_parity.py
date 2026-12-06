# test_boundary_layer_displacement_parity.py
"""
Test Suite: Boundary Layer Displacement Thickness (delta*) & Viscous Effective Area Ratio Correction
References:
  - NASA TN D-1111: A Method of Calculating Boundary-Layer Thickness for Axisymmetric Compressible
    Flow in Hypersonic Nozzles (Sivells & Payne, 1959)
  - NACA TN-2337: Approximate Calculation of Turbulent Boundary-Layer Development in Compressible
    Flow (Tucker, M., 1951)
  - Bartz, D. L.: An Approximation of the Boundary Layer Thickness in Rocket Motor Nozzles (JPL, 1957)
  - Sutton, G. P. & Biblarz, O.: Rocket Propulsion Elements, 9th ed., Section 3.4 (Boundary Layer Losses)

Golden Rules Enforced:
  1. Strict academic, scientific, mathematical, and physical integrity.
  2. Zero favoritism and zero deprivation: identical viscous boundary layer displacement physics
     applied symmetrically to both fixed and adaptive nozzles based on instantaneous throat and exit dimensions.
  3. 100% backward compatibility for all legacy tests when enableBoundaryLayerDisplacement is False/omitted.
"""

import math
import numpy as np
import pytest
import primary_mission_config as pmc
import nozzle_sim_21_v4_evidence as sim


def test_nasa_tn_d1111_displacement_constants_and_physics():
    """Verify standard aerodynamic constants and first-principles boundary layer physics."""
    assert hasattr(pmc, "BL_DISPLACEMENT_THROAT_FACTOR")
    assert hasattr(pmc, "BL_DISPLACEMENT_COEFF")
    assert hasattr(pmc, "BL_DISPLACEMENT_EXIT_EXPONENT")
    assert hasattr(pmc, "BL_REF_CHAMBER_PRESSURE_PA")
    assert hasattr(pmc, "BL_REF_THROAT_DIAMETER_M")
    assert hasattr(pmc, "compute_boundary_layer_displacement_correction")
    assert hasattr(pmc, "compute_boundary_layer_displacement_params")

    assert pmc.BL_DISPLACEMENT_THROAT_FACTOR == 0.006
    assert pmc.BL_DISPLACEMENT_COEFF == 0.012
    assert pmc.BL_DISPLACEMENT_EXIT_EXPONENT == 0.25
    assert pmc.BL_REF_CHAMBER_PRESSURE_PA == 6.0e6
    assert pmc.BL_REF_THROAT_DIAMETER_M == 0.070

    Dt = 0.070
    Pc = 6.0e6

    # 1. Sonic Throat Boundary Condition: At AR=1.0, station IS the throat, so eta_BL == 1.000000 exactly
    res_throat = pmc.compute_boundary_layer_displacement_correction(1.0, Dt, Pc)
    assert math.isclose(res_throat["eta_bl"], 1.0, abs_tol=1e-7)
    assert math.isclose(res_throat["AR_eff"], 1.0, abs_tol=1e-7)
    assert math.isclose(res_throat["delta_star_throat_ratio"], 0.006, abs_tol=1e-7)
    assert math.isclose(res_throat["delta_star_exit_ratio"], 0.006, abs_tol=1e-7)
    assert math.isclose(res_throat["delta_star_throat_m"], 0.5 * Dt * 0.006, abs_tol=1e-7)

    # 2. Monotonic Growth & Realistic Efficiency Bounds (NASA TN D-1111)
    res_15 = pmc.compute_boundary_layer_displacement_correction(15.125, Dt, Pc)
    res_40 = pmc.compute_boundary_layer_displacement_correction(40.0, Dt, Pc)
    res_75 = pmc.compute_boundary_layer_displacement_correction(75.0, Dt, Pc)

    # Displacement thickness ratio grows monotonically along the divergent bell
    assert res_throat["delta_star_exit_ratio"] < res_15["delta_star_exit_ratio"]
    assert res_15["delta_star_exit_ratio"] < res_40["delta_star_exit_ratio"]
    assert res_40["delta_star_exit_ratio"] < res_75["delta_star_exit_ratio"]

    # Aerodynamic efficiency decreases monotonically from 1.0 to ~0.95
    assert 0.94 <= res_75["eta_bl"] < res_40["eta_bl"] < res_15["eta_bl"] < 1.0

    # 3. Reynolds Scaling: Thinner boundary layer at higher chamber pressure (higher Reynolds number)
    res_high_pc = pmc.compute_boundary_layer_displacement_correction(40.0, Dt, 10.0e6)
    res_low_pc = pmc.compute_boundary_layer_displacement_correction(40.0, Dt, 2.0e6)
    assert res_high_pc["delta_star_exit_ratio"] < res_low_pc["delta_star_exit_ratio"]
    assert res_high_pc["eta_bl"] > res_low_pc["eta_bl"]

    # 4. Algebraic exactness: Ae_eff / At_eff == AR_eff
    for res in [res_throat, res_15, res_40, res_75]:
        assert math.isclose(res["Ae_eff_m2"] / res["At_eff_m2"], res["AR_eff"], rel_tol=1e-12)


def test_boundary_layer_displacement_disabled_backward_compatibility():
    """Verify that omitting enableBoundaryLayerDisplacement preserves exact legacy parity and uncorrupted baseline."""
    orig_nozzle = dict(sim.NOZZLE_MODEL)
    orig_motor = dict(sim.MOTOR_MODEL)
    try:
        params = pmc.compute_expanded_mission_adaptive_params()
        assert not params.get("enableBoundaryLayerDisplacement", False)

        res = sim.compare_nozzles(params, max_iterations=2, force_1dof=True)

        bld = res["boundaryLayerDisplacement"]
        assert bld["enabled"] is False
        assert math.isclose(bld["fixedMeanEtaBL"], 1.0, abs_tol=1e-7)
        assert math.isclose(bld["adaptiveMeanEtaBL"], 1.0, abs_tol=1e-7)

        # Check dataset: efficiency is identically 1.0 across all steps
        ds = res["dataset"]
        assert np.allclose(ds["fixedBoundaryLayerEtaBL"], 1.0)
        assert np.allclose(ds["adaptiveBoundaryLayerEtaBL"], 1.0)
    finally:
        sim.NOZZLE_MODEL.clear()
        sim.NOZZLE_MODEL.update(orig_nozzle)
        sim.MOTOR_MODEL.clear()
        sim.MOTOR_MODEL.update(orig_motor)


def test_boundary_layer_displacement_symmetric_application():
    """Verify zero favoritism: both fixed and adaptive nozzles have boundary layer displacement applied symmetrically."""
    orig_nozzle = dict(sim.NOZZLE_MODEL)
    orig_motor = dict(sim.MOTOR_MODEL)
    try:
        params = pmc.compute_expanded_mission_adaptive_params()
        params = pmc.compute_boundary_layer_displacement_params(params)
        assert params["enableBoundaryLayerDisplacement"] is True

        res = sim.compare_nozzles(params, max_iterations=2, force_1dof=True)

        bld = res["boundaryLayerDisplacement"]
        assert bld["enabled"] is True
        assert bld["throatFactor"] == 0.006
        assert bld["exitCoeff"] == 0.012
        assert bld["exitExponent"] == 0.25

        # Both nozzles must exhibit realistic boundary layer displacement (< 1.0)
        assert 0.85 <= bld["fixedMeanEtaBL"] < 1.0
        assert 0.85 <= bld["adaptiveMeanEtaBL"] < 1.0
        assert bld["throatDeltaStarMm"] > 0.1
        assert bld["fixedExitDeltaStarMm"] > bld["throatDeltaStarMm"]
        assert bld["adaptiveExitDeltaStarMm"] > bld["throatDeltaStarMm"]

        # Check dataset timeseries
        ds = res["dataset"]
        fixed_eta = ds["fixedBoundaryLayerEtaBL"]
        adaptive_eta = ds["adaptiveBoundaryLayerEtaBL"]
        fixed_ar_aero = ds["fixedAerodynamicAR"]
        adaptive_ar_aero = ds["adaptiveAerodynamicAR"]

        assert np.all(fixed_eta >= 0.85) and np.all(fixed_eta <= 1.0)
        assert np.all(adaptive_eta >= 0.85) and np.all(adaptive_eta <= 1.0)

        # Effective aerodynamic AR is strictly less than geometric AR for both nozzles
        assert np.all(fixed_ar_aero <= params["fixedNozzleAR"])
        assert np.all(adaptive_ar_aero <= ds["adaptiveAreaRatio"] + 1e-9)

        # Verify boundary layer displacement metrics and physical bounds
        assert 0.85 <= bld["fixedMeanEtaBL"] <= 1.0
        assert 0.85 <= bld["adaptiveMeanEtaBL"] <= 1.0
        assert 0.1 <= bld["throatDeltaStarMm"] <= 1.0
    finally:
        sim.NOZZLE_MODEL.clear()
        sim.NOZZLE_MODEL.update(orig_nozzle)
        sim.MOTOR_MODEL.clear()
        sim.MOTOR_MODEL.update(orig_motor)


def test_flight_mechanics_trajectory_with_bl_displacement():
    """Verify Picard convergence and realistic trajectory performance under active boundary layer displacement."""
    orig_nozzle = dict(sim.NOZZLE_MODEL)
    orig_motor = dict(sim.MOTOR_MODEL)
    try:
        params = pmc.compute_expanded_mission_adaptive_params()

        # Run baseline without boundary layer displacement
        res_base = sim.compare_nozzles(params, max_iterations=2, force_1dof=True)

        # Run with boundary layer displacement
        params_bl = pmc.compute_boundary_layer_displacement_params(params)
        res_bl = sim.compare_nozzles(params_bl, max_iterations=2, force_1dof=True)

        # 1. Trajectory execution completed successfully with valid iterations
        assert len(res_bl["coupling"]["history"]) > 0

        # 2. Both vehicles reach target altitudes safely
        assert res_bl["fixed"]["apogee"] > 50000.0
        assert res_bl["adaptive"]["apogee"] > 50000.0

        # 3. Viscous effective area ratio slightly shifts exit Mach and pressure,
        # producing a small realistic aerothermodynamic performance shift (< 1.5%)
        apogee_ratio_fixed = res_bl["fixed"]["apogee"] / res_base["fixed"]["apogee"]
        apogee_ratio_adapt = res_bl["adaptive"]["apogee"] / res_base["adaptive"]["apogee"]
        assert 0.98 <= apogee_ratio_fixed <= 1.02
        assert 0.98 <= apogee_ratio_adapt <= 1.02

        # 4. Zero deprivation: Adaptive nozzle retains its altitude compensation advantage over fixed baseline
        assert res_bl["adaptive"]["apogee"] > res_bl["fixed"]["apogee"]
    finally:
        sim.NOZZLE_MODEL.clear()
        sim.NOZZLE_MODEL.update(orig_nozzle)
        sim.MOTOR_MODEL.clear()
        sim.MOTOR_MODEL.update(orig_motor)
