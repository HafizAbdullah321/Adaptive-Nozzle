"""
Automated Verification Suite: Supersonic Conical Skirt Flare Wave Drag for Protruding Skirts (Item 9)
======================================================================================================
Grounded in:
  - Hoerner, S. F., "Fluid-Dynamic Drag", 1965, Chapter 16 ("Drag of Streamlined and Ring-Shaped Bodies - Conical Flares and Boattails")
  - NASA SP-8061: "Aerodynamic and Rocket-Exhaust-Plume Interaction" (1972)
  - Stoney, W. E. Jr., "Collection of Zero-Lift Drag Data on Bodies of Revolution from Free-Flight Tests", NASA TR R-100 (1961)
  - ESDU 76015 / 80021: "Transonic and Supersonic Wave Drag of Conical Flares on Axisymmetric Bodies"

Verifies:
  1. Physical constants, Section 32 functions in primary_mission_config, geometric thresholds, and transonic/supersonic scaling.
  2. Exact bitwise backward compatibility when enableSkirtFlareWaveDrag is False or omitted.
  3. Symmetric, zero-favoritism application across both fixed and adaptive nozzles.
  4. Flight mechanics parity: Accurate wave drag penalty on protruding skirts (Ae > A_body), preventing unphysical drag-free lateral expansion.
"""

import math
import numpy as np
import pytest

import primary_mission_config as pmc
import nozzle_sim_21_v4_evidence as sim
from test_phase1_remediation import get_base_params


def test_skirt_flare_physics_constants_and_geometry():
    """Verify Section 32 physical constants, geometric boundaries, and aerodynamic drag scaling."""
    assert hasattr(pmc, "DEFAULT_ENABLE_SKIRT_FLARE_WAVE_DRAG")
    assert pmc.DEFAULT_ENABLE_SKIRT_FLARE_WAVE_DRAG is False
    assert pmc.DEFAULT_SKIRT_FLARE_HALF_ANGLE_DEG == pytest.approx(15.0, abs=1e-4)
    assert pmc.DEFAULT_SKIRT_FLARE_VISC_FACTOR == pytest.approx(1.12, abs=1e-4)
    assert pmc.SKIRT_FLARE_TRANSONIC_M_LOWER == pytest.approx(0.85, abs=1e-4)
    assert pmc.SKIRT_FLARE_TRANSONIC_M_UPPER == pytest.approx(1.20, abs=1e-4)

    # 1. Recessed exit area (Ae <= A_body)
    D_body = 0.35  # A_body = pi * 0.25 * 0.35^2 = 0.096211 m^2
    A_body = math.pi * 0.25 * (D_body ** 2)
    Ae_recessed = 0.060  # Ae < A_body

    M_arr = np.array([0.5, 0.85, 1.0, 1.2, 1.5, 2.5, 5.0, 10.0])
    cd_flare_recessed = pmc.compute_skirt_flare_wave_drag(
        M_arr, Ae_recessed, D_body, enable_flare=True
    )
    assert np.all(cd_flare_recessed == 0.0), "Recessed nozzle skirt must incur zero flare wave drag"

    # 2. Protruding exit area (Ae > A_body)
    Ae_protruding = 0.120  # Delta_A = 0.120 - 0.096211 = 0.023789 m^2
    cd_flare_prot = pmc.compute_skirt_flare_wave_drag(
        M_arr, Ae_protruding, D_body, enable_flare=True
    )

    # Subsonic regime (M <= 0.85) -> zero wave drag
    assert cd_flare_prot[0] == pytest.approx(0.0, abs=1e-9)
    assert cd_flare_prot[1] == pytest.approx(0.0, abs=1e-9)

    # Transonic regime (0.85 < M < 1.20) -> smooth ramp up
    assert 0.0 < cd_flare_prot[2] < cd_flare_prot[3]

    # Supersonic regime (M >= 1.20) -> positive wave drag scaling with Hoerner formula
    assert np.all(cd_flare_prot[3:] > 0.03)
    assert np.all(cd_flare_prot[3:] < 0.10)

    # 3. Flare half-angle sensitivity
    cd_10deg = pmc.compute_skirt_flare_wave_drag(2.0, Ae_protruding, D_body, flare_half_angle_deg=10.0, enable_flare=True)
    cd_15deg = pmc.compute_skirt_flare_wave_drag(2.0, Ae_protruding, D_body, flare_half_angle_deg=15.0, enable_flare=True)
    cd_20deg = pmc.compute_skirt_flare_wave_drag(2.0, Ae_protruding, D_body, flare_half_angle_deg=20.0, enable_flare=True)
    assert cd_10deg < cd_15deg < cd_20deg, "Flare drag must increase monotonically with flare half-angle"


def test_skirt_flare_backward_compatibility():
    """Verify exact bitwise backward compatibility when enableSkirtFlareWaveDrag is False or omitted."""
    params_default = get_base_params()
    params_explicit_false = get_base_params()
    params_explicit_false["enableSkirtFlareWaveDrag"] = False

    res_default = sim.compare_nozzles(params_default, force_1dof=True)
    res_false = sim.compare_nozzles(params_explicit_false, force_1dof=True)

    # Kinematics identity
    assert res_default["fixed"]["flight"]["apogee"] == pytest.approx(res_false["fixed"]["flight"]["apogee"], rel=1e-12)
    assert res_default["adaptive"]["flight"]["apogee"] == pytest.approx(res_false["adaptive"]["flight"]["apogee"], rel=1e-12)
    assert res_default["fixed"]["flight"]["burnoutVelocity"] == pytest.approx(res_false["fixed"]["flight"]["burnoutVelocity"], rel=1e-12)
    assert res_default["adaptive"]["flight"]["burnoutVelocity"] == pytest.approx(res_false["adaptive"]["flight"]["burnoutVelocity"], rel=1e-12)

    # Drag table identity
    dt_default = sim.build_mach_drag_table(params_default["cd"])
    dt_false = sim.build_mach_drag_table(params_default["cd"], enable_skirt_flare=False)
    assert np.allclose([r[1] for r in dt_default], [r[1] for r in dt_false], rtol=1e-12)

    # Diagnostics verification
    assert res_default["skirtFlareWaveDrag"]["enableSkirtFlareWaveDrag"] is False
    assert np.all(res_default["dataset"]["fixedSkirtFlareWaveDragCd"] == 0.0)
    assert np.all(res_default["dataset"]["adaptiveSkirtFlareWaveDragCd"] == 0.0)


def test_skirt_flare_symmetric_application():
    """Verify symmetric zero-bias application between fixed and adaptive nozzles."""
    params = get_base_params()
    params = pmc.compute_skirt_flare_params(enable_flare=True, flare_half_angle_deg=15.0, base_params=params)

    # 1. Standard airframe: D = 0.35m -> A_body = 0.0962 m^2.
    # Fixed Ae = AR0*At = 15.13*0.0008 = 0.0121 m^2 <= A_body.
    # Adaptive Amax = 75.0*0.0008 = 0.0600 m^2 <= A_body.
    # Both nozzles are fully recessed inside the airframe!
    res = sim.compare_nozzles(params, force_1dof=True)
    diag = res["skirtFlareWaveDrag"]

    assert diag["enableSkirtFlareWaveDrag"] is True
    assert diag["fixedMaxProtrudingAreaM2"] == pytest.approx(0.0, abs=1e-9)
    assert diag["adaptiveMaxProtrudingAreaM2"] == pytest.approx(0.0, abs=1e-9)
    assert diag["fixedPeakFlareCd"] == pytest.approx(0.0, abs=1e-9)
    assert diag["adaptivePeakFlareCd"] == pytest.approx(0.0, abs=1e-9)

    # 2. Both nozzles share identical Cd arrays on the standard airframe
    ds = res["dataset"]
    assert np.all(ds["fixedSkirtFlareWaveDragCd"] == 0.0)
    assert np.all(ds["adaptiveSkirtFlareWaveDragCd"] == 0.0)


def test_skirt_flare_flight_mechanics_drag_penalty():
    """Verify that a protruding skirt incur physical wave drag in supersonic flight."""
    # Sizing a narrow-body upper stage where high-AR nozzle protrudes outside airframe:
    # D_body = 0.22 m -> A_body = pi * 0.25 * 0.22^2 = 0.03801 m^2.
    # Fixed compromise AR = 55.0 -> Ae = 55.0 * 0.0008 = 0.0440 m^2 > A_body (protruding!)
    # Adaptive Amax = 75.0 * 0.0008 = 0.0600 m^2 > A_body (protruding!)
    params_base = get_base_params()
    params_base["diameter"] = 0.22
    params_base["fixedNozzleAR"] = 55.0
    params_base["allowProtrudingNozzle"] = True
    params_base["coupleBaseDragRelief"] = True

    params_clean = dict(params_base)
    params_clean["enableSkirtFlareWaveDrag"] = False

    params_flared = dict(params_base)
    params_flared["enableSkirtFlareWaveDrag"] = True
    params_flared["skirtFlareHalfAngleDeg"] = 15.0

    res_clean = sim.compare_nozzles(params_clean, force_1dof=True)
    res_flared = sim.compare_nozzles(params_flared, force_1dof=True)

    diag_f = res_flared["skirtFlareWaveDrag"]
    assert diag_f["enableSkirtFlareWaveDrag"] is True
    assert diag_f["fixedMaxProtrudingAreaM2"] > 0.004  # ~0.006 m^2 protruding
    assert diag_f["adaptiveMaxProtrudingAreaM2"] > 0.015  # ~0.022 m^2 protruding

    assert diag_f["fixedPeakFlareCd"] > 0.01
    assert diag_f["adaptivePeakFlareCd"] > 0.02

    # Physical trajectory effect: Higher aerodynamic wave drag on protruding skirt lowers apogee
    apogee_clean_adapt = res_clean["adaptive"]["flight"]["apogee"]
    apogee_flared_adapt = res_flared["adaptive"]["flight"]["apogee"]
    assert apogee_flared_adapt < apogee_clean_adapt, "Protruding skirt flare wave drag must reduce apogee"

    apogee_clean_fixed = res_clean["fixed"]["flight"]["apogee"]
    apogee_flared_fixed = res_flared["fixed"]["flight"]["apogee"]
    assert apogee_flared_fixed < apogee_clean_fixed, "Fixed protruding nozzle must also experience wave drag reduction"
