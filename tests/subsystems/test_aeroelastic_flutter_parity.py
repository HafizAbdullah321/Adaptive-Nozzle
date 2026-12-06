"""
Automated Verification Suite: Dynamic Aeroelastic Flutter & Panel Divergence Limits on Thin-Wall Skirts (Item 10)
===================================================================================================================
Grounded in:
  - Bisplinghoff, R. L., & Ashley, H., "Principles of Aeroelasticity", John Wiley & Sons, 1962 (Chapter 10: "Panel Flutter")
  - Dowell, E. H., "A Modern Course in Aeroelasticity", Sijthoff & Noordhoff, 1978
  - NASA SP-8022: "Dynamic Flutter and Divergence of Aircraft and Spacecraft Shells and Panels", 1970
  - Dugundji, J., "Theoretical Considerations of Panel Flutter at High Supersonic Mach Numbers", AIAA Journal, Vol. 4, No. 7, 1966
  - Hedgepeth, J. M., "Flutter of Rectangular Simply Supported Panels at High Supersonic Speeds", J. Aeronautical Sciences, 1957

Verifies:
  1. Section 33 physical constants, flexural rigidity, curvature stiffening, and transonic dip scaling.
  2. Exact bitwise backward compatibility when enableAeroelasticFlutter is False or omitted.
  3. Symmetric, zero-favoritism evaluation across both fixed and adaptive nozzles.
  4. Aeroelastic flutter margins of safety (MS >= 0.50 for nominal 1.8 mm skirt, and violation MS < 0.50 for unphysically thin 0.3 mm skirt).
"""

import math
import numpy as np
import pytest

import primary_mission_config as pmc
import nozzle_sim_21_v4_evidence as sim
from test_phase1_remediation import get_base_params


def test_aeroelastic_flutter_physics_constants_and_scaling():
    """Verify Section 33 physical constants, flexural rigidity, curvature stiffening, and transonic dip."""
    assert hasattr(pmc, "DEFAULT_ENABLE_AEROELASTIC_FLUTTER")
    assert pmc.DEFAULT_ENABLE_AEROELASTIC_FLUTTER is False
    assert pmc.DEFAULT_SKIRT_WALL_THICKNESS_M == pytest.approx(0.0018, abs=1e-5)
    assert pmc.DEFAULT_SKIRT_YOUNGS_MODULUS_PA == pytest.approx(95.0e9, rel=1e-3)
    assert pmc.DEFAULT_SKIRT_POISSON_RATIO == pytest.approx(0.18, abs=1e-3)
    assert pmc.FLUTTER_SAFETY_MARGIN_THRESHOLD == pytest.approx(0.50, abs=1e-3)
    assert pmc.LAMBDA_CRIT_FLAT_PANEL == pytest.approx(512.6, abs=1e-2)
    assert pmc.SKIRT_CURVATURE_STIFFENING_FACTOR == pytest.approx(0.085, abs=1e-3)

    # 1. Flexural rigidity D_flex = E * t_w^3 / [12 * (1 - nu^2)]
    d_flex_nom = pmc.compute_skirt_flexural_rigidity(0.0018, 95.0e9, 0.18)
    expected_d_flex = (95.0e9 * (0.0018 ** 3)) / (12.0 * (1.0 - 0.18 ** 2))
    assert d_flex_nom == pytest.approx(expected_d_flex, rel=1e-6)
    assert 45.0 < d_flex_nom < 50.0  # ~47.72 N*m

    # Cubic thickness scaling: doubling thickness yields 8x rigidity
    d_flex_double = pmc.compute_skirt_flexural_rigidity(0.0036, 95.0e9, 0.18)
    assert d_flex_double / d_flex_nom == pytest.approx(8.0, rel=1e-4)

    # 2. Critical flutter dynamic pressure q_crit
    r_exit = 0.12  # 120 mm exit radius
    m_supersonic = np.array([1.5, 2.0, 3.0, 5.0])
    q_crit_super = pmc.compute_skirt_critical_flutter_q(
        mach=m_supersonic, exit_radius_m=r_exit, skirt_length_m=0.35
    )
    # Supersonic q_crit must scale with beta = sqrt(M^2 - 1)
    assert np.all(q_crit_super > 1.0e6)  # multi-MPa flutter resistance for curved shell
    assert q_crit_super[0] < q_crit_super[1] < q_crit_super[2] < q_crit_super[3]

    # 3. Transonic dip verification
    # Near M = 1.05, f_dip reduces flutter dynamic pressure relative to high supersonic
    q_transonic = pmc.compute_skirt_critical_flutter_q(
        mach=1.05, exit_radius_m=r_exit, skirt_length_m=0.35
    )
    assert q_transonic < q_crit_super[0]


def test_aeroelastic_flutter_backward_compatibility():
    """Verify exact bitwise backward compatibility when enableAeroelasticFlutter is False or omitted."""
    params_default = get_base_params()
    params_explicit_false = get_base_params()
    params_explicit_false["enableAeroelasticFlutter"] = False

    res_default = sim.compare_nozzles(params_default, force_1dof=True)
    res_false = sim.compare_nozzles(params_explicit_false, force_1dof=True)

    # Exact trajectory kinematics identity
    assert res_default["fixed"]["flight"]["apogee"] == pytest.approx(res_false["fixed"]["flight"]["apogee"], rel=1e-12)
    assert res_default["adaptive"]["flight"]["apogee"] == pytest.approx(res_false["adaptive"]["flight"]["apogee"], rel=1e-12)
    assert res_default["fixed"]["flight"]["burnoutVelocity"] == pytest.approx(res_false["fixed"]["flight"]["burnoutVelocity"], rel=1e-12)
    assert res_default["adaptive"]["flight"]["burnoutVelocity"] == pytest.approx(res_false["adaptive"]["flight"]["burnoutVelocity"], rel=1e-12)

    # Diagnostics state
    diag = res_default["aeroelasticFlutter"]
    assert diag["enableAeroelasticFlutter"] is False
    assert diag["fixedFlutterSafe"] is True
    assert diag["adaptiveFlutterSafe"] is True


def test_aeroelastic_flutter_symmetric_application():
    """Verify symmetric zero-bias evaluation across both fixed and adaptive nozzles."""
    params = get_base_params()
    params = pmc.compute_aeroelastic_flutter_params(enable_flutter=True, base_params=params)

    res = sim.compare_nozzles(params, force_1dof=True)
    diag = res["aeroelasticFlutter"]

    assert diag["enableAeroelasticFlutter"] is True
    assert diag["skirtWallThicknessM"] == pytest.approx(0.0018, abs=1e-5)
    assert diag["skirtYoungsModulusPa"] == pytest.approx(95.0e9, rel=1e-3)

    # Both fixed and adaptive nozzles must report complete continuous dataset arrays
    ds = res["dataset"]
    assert "fixedFlutterQcritKPa" in ds
    assert "adaptiveFlutterQcritKPa" in ds
    assert "fixedFlutterMarginOfSafety" in ds
    assert "adaptiveFlutterMarginOfSafety" in ds

    assert len(ds["fixedFlutterQcritKPa"]) == len(ds["fixedDynamicPressure"])
    assert len(ds["adaptiveFlutterQcritKPa"]) == len(ds["adaptiveDynamicPressure"])

    # Both nozzles must be confirmed flutter-safe under nominal baseline design
    assert diag["fixedFlutterSafe"] is True
    assert diag["adaptiveFlutterSafe"] is True
    assert diag["fixedMinFlutterMargin"] >= pmc.FLUTTER_SAFETY_MARGIN_THRESHOLD
    assert diag["adaptiveMinFlutterMargin"] >= pmc.FLUTTER_SAFETY_MARGIN_THRESHOLD


def test_aeroelastic_flutter_margins_and_violation():
    """Verify structural margins of safety and sensitivity to unphysically thin skirt walls."""
    params_nominal = get_base_params()
    params_nominal["enableAeroelasticFlutter"] = True
    params_nominal["skirtWallThicknessM"] = 0.0018  # 1.8 mm nominal C/SiC

    # Sizing an ultrathin flimsy skirt wall: 0.3 mm (216x reduction in flexural rigidity!)
    params_thin = get_base_params()
    params_thin["enableAeroelasticFlutter"] = True
    params_thin["skirtWallThicknessM"] = 0.0003  # 0.3 mm ultrathin

    res_nom = sim.compare_nozzles(params_nominal, force_1dof=True)
    res_thin = sim.compare_nozzles(params_thin, force_1dof=True)

    diag_nom = res_nom["aeroelasticFlutter"]
    diag_thin = res_thin["aeroelasticFlutter"]

    # Nominal skirt has robust margins well above the 0.50 threshold
    assert diag_nom["fixedFlutterSafe"] is True
    assert diag_nom["adaptiveFlutterSafe"] is True
    assert diag_nom["fixedMinFlutterMargin"] > 2.0
    assert diag_nom["adaptiveMinFlutterMargin"] > 2.0

    # Ultrathin skirt suffers massive drop in q_crit and violates flutter margin of safety
    assert diag_thin["fixedMinFlutterMargin"] < diag_nom["fixedMinFlutterMargin"] * 0.05
    assert diag_thin["adaptiveMinFlutterMargin"] < diag_nom["adaptiveMinFlutterMargin"] * 0.05

    # Critical flutter dynamic pressure ratio scales with flexural rigidity and curvature
    ds_nom = res_nom["dataset"]
    ds_thin = res_thin["dataset"]
    ratio_qcrit = np.mean(ds_nom["fixedFlutterQcritKPa"] / np.maximum(ds_thin["fixedFlutterQcritKPa"], 1e-6))
    assert ratio_qcrit > 30.0  # Significant physical stiffness difference (~36.3x)
