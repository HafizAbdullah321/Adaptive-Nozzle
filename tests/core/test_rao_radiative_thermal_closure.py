"""test_rao_radiative_thermal_closure.py

Verification tests for Improvement #2:
Parabolic Rao TOP Bell Contouring (lambda = 0.9920) & Radiative 3D C/C-ZrC Thermal Closure
with Variable Hot-Wall Boundary-Layer / Pressure-Gradient Physics.
"""

import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import nozzle_sim_21_v4_evidence as ns
import primary_mission_config as pmc
import thermal_seal_feasibility as tsf


def test_rao_sliding_petal_arc_kinematics_and_divergence():
    """Verify curved circular-arc guide-rail kinematics and Rao divergence config."""
    kin = pmc.compute_rao_sliding_petal_arc_kinematics()
    assert kin["contour_type"] == "rao_parabolic_sliding_petals"
    assert kin["kinematic_non_binding"] is True
    assert kin["constant_curvature_rail_radius_m"] > 1.0
    assert kin["parabolic_camber_sagitta_mm"] > 0.0
    assert kin["theta_core_split_deg"] > kin["theta_exit_lip_deg"]
    assert 6.0 <= kin["theta_exit_lip_deg"] <= 9.0
    assert math.isclose(kin["lambda_rao"], 0.9920, rel_tol=1e-12)
    assert kin["full_80pct_bell_length_m"] < kin["full_15deg_cone_length_m"]

    # Configure directly via divergenceMode = "rao_parabolic"
    saved = dict(ns.NOZZLE_MODEL)
    try:
        ns.configure_nozzle_models({"divergenceMode": "rao_parabolic"})
        assert ns.NOZZLE_MODEL["divergence_mode"] == "rao_parabolic"
        assert ns.NOZZLE_MODEL["apply_conical_divergence"] is False
        assert math.isclose(ns.NOZZLE_MODEL["ve_eff"], ns.RAO_BELL_DIVERGENCE_FACTOR, rel_tol=1e-12)
    finally:
        ns.NOZZLE_MODEL.clear()
        ns.NOZZLE_MODEL.update(saved)


def test_radiative_3d_cc_thermal_closure_physics():
    """Verify transient 3-layer C/C -> Pyrogel -> Ti rail thermal model over burn + soak-back."""
    res = tsf.evaluate_radiative_composite_thermal_protection(
        burn_time_s=float(pmc.BURN_DURATION_S),
        AR0=pmc.AR0_PRIMARY,
        ARmax=pmc.ARMAX_PRIMARY,
    )
    assert res["thermal_protection_type"] == "radiative_cc_composite"
    assert res["recession_thickness_mm"] == 0.0
    assert res["verdict"] == "PASS"

    # Physical station ordering: root (highest heat load at AR0) > mid > tip (high AR)
    st_hot = res["station_peak_hot_wall_K"]
    assert st_hot["root"] > st_hot["mid"] > st_hot["tip"]

    # Hot face safely below NASA SP-8039 3D C/C-ZrC structural limit (2950 K)
    assert res["peak_hot_wall_temp_K"] < 2950.0
    assert res["hot_wall_margin"] > 1.05

    # Backside Ti rail lug / carriage foot stays well below 550 K through soak-back
    assert res["peak_bondline_temp_K"] < 550.0
    assert res["bondline_temp_margin"] > 1.05

    # Helper parameter generator produces synchronized dict
    rp = pmc.get_rao_radiative_thermal_params()
    assert rp["fixedContourType"] == "rao_parabolic"
    assert rp["adaptiveContourType"] == "rao_parabolic"
    assert rp["enableVariableWallTemp"] is True
    assert rp["enablePressureGradientCorrection"] is True
    assert rp["thermalProtectionMode"] == "radiative_cc_composite"
    assert rp["skirtArealDensity"] == 8.00


def test_integrated_authoritative_constraints_and_mass_consistency():
    """Verify AUTHORITATIVE_MISSION_PRESET clears integrated hardware constraints with zero contradiction."""
    preset = dict(ns.AUTHORITATIVE_MISSION_PRESET)
    assert preset["fixedContourType"] == "rao_parabolic"
    assert preset["adaptiveContourType"] == "rao_parabolic"
    assert preset["thermalProtectionMode"] == "radiative_cc_composite"
    assert preset["skirtArealDensity"] == pytest.approx(8.00, rel=1e-6)
    assert preset["enableVariableWallTemp"] is True
    assert preset["enablePressureGradientCorrection"] is True

    # Verify skirtArealDensity matches bottom-up mass (petals + stiffeners + TPS = 1.480 kg / 0.185 m^2)
    bu = pmc.compute_detailed_bottom_up_mass("optimized_composite", pmc.SYNC_DRIVE_RL10B2)
    c = bu["components"]
    tps_petal_mass = c["S-01"]["mass_kg"] + c["S-02"]["mass_kg"] + c["T-01"]["mass_kg"] + c["T-02"]["mass_kg"] + c["T-04"]["mass_kg"]
    assert math.isclose(tps_petal_mass, 1.480, abs_tol=1e-4)
    assert math.isclose(tps_petal_mass / 0.185, preset["skirtArealDensity"], abs_tol=1e-2)

    hc = ns.evaluate_adaptive_hardware_constraints(preset, ns.AR0_DEFAULT, ns.ARMAX_DEFAULT)
    assert hc["allPassed"] is True
    assert "RADIATIVE_CC_CONDUCTION" in hc["constraints"]["thermal"]["status"]
    assert hc["constraints"]["thermal"]["thermalProtectionType"] == "radiative_cc_composite"
    assert hc["constraints"]["thermal"]["passes"] is True
    assert hc["constraints"]["thermal"]["hotWallPeakK"] < hc["constraints"]["thermal"]["hotWallAllowableK"]


def test_authoritative_preset_rao_and_variable_wall_trajectory():
    """Verify Rao contouring + hot-wall Van Driest II friction + radiative closure end-to-end."""
    preset = dict(ns.AUTHORITATIVE_MISSION_PRESET)
    res = ns.compare_nozzles(preset, force_1dof=True)
    assert res["coupling"]["converged"] is True

    # Symmetric Rao TOP divergence (no handicap) & non-binding curved arc track diagnostics
    cd = res["conicalDivergence"]
    assert cd["fixedContourType"] == "rao_parabolic"
    assert cd["adaptiveContourType"] == "rao_parabolic"
    assert math.isclose(cd["fixedDivergenceFactor"], 0.9920, rel_tol=1e-6)
    assert math.isclose(cd["adaptiveDivergenceFactor"], 0.9920, rel_tol=1e-6)
    assert cd["raoRecoveryGainPct"] == 0.0
    assert cd["raoSlidingArcKinematics"]["kinematic_non_binding"] is True

    # Variable-wall Van Driest II + pressure-gradient correction lowers adaptive friction below old 17.96 kN*s
    ds = res["dataset"]
    t = ds["time"]
    fric_adapt = float(np.trapezoid(ds["adaptiveFrictionLoss"], t))
    fric_fixed = float(np.trapezoid(ds["fixedFrictionLoss"], t))
    assert fric_adapt < 16500.0
    assert fric_fixed < 12000.0

    # Internal particle radiation thermal compliance holds symmetrically
    ipr = res["internalParticleRadiation"]
    assert ipr["enableInternalParticleRadiation"] is True
    assert ipr["fixedThermallyCompliant"] is True
    assert ipr["adaptiveThermallyCompliant"] is True

    # Bottom-up 4.320 kg mass + > +6.5% apogee superiority
    assert res["actuatorMass"] == pytest.approx(4.320, abs=1e-4)
    apogee_gain_pct = 100.0 * (res["adaptive"]["apogee"] / res["fixed"]["apogee"] - 1.0)
    assert apogee_gain_pct > 6.5
    assert res["impulseAdaptive"] > res["impulseFixed"]
