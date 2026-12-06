# test_throat_erosion_kinetics_parity.py
"""
Test Suite: Throat Thermochemical Erosion Kinetics Parity & Physical Integrity
References:
  - NASA SP-8039: Solid Rocket Motor Nozzles (1975)
  - Geisler, R. L. (1978, 1981): Solid Propellant Rocket Motor Throat Erosion Kinetics
  - Bartz, D. R. (1957): Turbulent Boundary Layer Heat Transfer in Accelerating Gas Flow
  - AIAA 94-3188: Carbon-Carbon and Graphite Nozzle Recession Modeling

Golden Rules Enforced:
  1. Strict academic, scientific, mathematical, and physical integrity.
  2. Zero favoritism and zero deprivation: identical throat erosion kinetics applied symmetrically
     to both fixed and adaptive nozzles.
  3. 100% backward compatibility for all legacy tests when enableThroatErosion is False/omitted.
"""

import math
import numpy as np
import pytest
import primary_mission_config as pmc
import nozzle_sim_21_v4_evidence as sim


def test_geisler_bartz_materials_and_scaling_constants():
    """Verify standard thermochemical recession rates and scaling exponents."""
    assert hasattr(pmc, "THROAT_EROSION_PRESSURE_EXPONENT")
    assert hasattr(pmc, "THROAT_EROSION_DIAMETER_EXPONENT")
    assert hasattr(pmc, "THROAT_EROSION_REF_PC_PA")
    assert hasattr(pmc, "THROAT_EROSION_MATERIALS")

    assert pmc.THROAT_EROSION_PRESSURE_EXPONENT == 0.80
    assert pmc.THROAT_EROSION_DIAMETER_EXPONENT == 0.20
    assert pmc.THROAT_EROSION_REF_PC_PA == 4.0e6

    materials = pmc.THROAT_EROSION_MATERIALS
    assert "carbon_carbon_densified" in materials
    assert "carbon_carbon_standard" in materials
    assert "pyrolytic_graphite" in materials
    assert "refractory_tungsten" in materials

    # Check nominal baseline rates (mm/s -> m/s)
    assert materials["carbon_carbon_densified"]["r0_dot_m_s"] == 0.025e-3
    assert materials["carbon_carbon_standard"]["r0_dot_m_s"] == 0.050e-3
    assert materials["pyrolytic_graphite"]["r0_dot_m_s"] == 0.080e-3
    assert materials["refractory_tungsten"]["r0_dot_m_s"] == 0.010e-3

    # Test scaling function independently on expanded mission motor scale
    t_arr = np.linspace(0.0, 80.0, 801)
    mdot = np.full(801, 4.0)
    At0 = pmc.EXPANDED_MISSION_THROAT_AREA_M2  # 0.0008 m2 -> rt0 ~ 15.96 mm
    c_star = 1520.0

    kin = pmc.compute_throat_erosion_kinetics(
        t_arr, mdot, At0, c_star,
        material="carbon_carbon_densified"
    )

    assert kin["cumulative_recession_mm"] > 0.0
    # Over 80 s at Pc ~ 7.6 MPa down to 5.5 MPa, radial recession is ~ 2.86 mm
    assert 2.0 <= kin["cumulative_recession_mm"] <= 3.5
    # Area growth should be positive (recession widens throat)
    assert 30.0 <= kin["throat_area_growth_pct"] <= 45.0
    # Pressure should roll off as throat expands
    assert kin["Pc_arr"][-1] < kin["Pc_arr"][0]
    # Area array monotonically non-decreasing
    assert np.all(np.diff(kin["At_arr"]) >= -1e-12)


def test_throat_erosion_disabled_backward_compatibility():
    """Verify that omitting enableThroatErosion preserves constant throat geometry and legacy parity."""
    params = pmc.compute_expanded_mission_adaptive_params()
    # Default params has enableThroatErosion False or unset
    assert not params.get("enableThroatErosion", False)

    res = sim.compare_nozzles(params, max_iterations=2, force_1dof=True)

    # Verify summary throat erosion state is inactive
    assert "throatErosion" in res
    assert res["throatErosion"]["enabled"] is False

    # Check dataset arrays: throat radius must be constant
    ds = res["dataset"]
    rt = ds["throatRadius"]
    assert np.allclose(rt, rt[0], atol=1e-9)
    assert np.allclose(ds["throatErosionRate"], 0.0, atol=1e-12)


def test_throat_erosion_symmetric_application():
    """Verify zero favoritism: throat erosion affects both nozzles identically."""
    params = pmc.compute_expanded_mission_adaptive_params()
    params["enableThroatErosion"] = True
    params["throatMaterial"] = "carbon_carbon_densified"

    res = sim.compare_nozzles(params, max_iterations=2, force_1dof=True)

    assert res["throatErosion"]["enabled"] is True
    assert res["throatErosion"]["material"] == "carbon_carbon_densified"
    assert res["throatErosion"]["cumulativeRecessionMm"] > 2.0
    assert res["throatErosion"]["throatAreaGrowthPercent"] > 30.0
    assert res["throatErosion"]["pressureRollOffPercent"] > 20.0

    ds = res["dataset"]
    # Both nozzles share the identical dataset throatRadius and throatErosionRate
    assert len(ds["throatRadius"]) == len(ds["time"])
    assert ds["throatRadius"][-1] > ds["throatRadius"][0]
    assert np.all(ds["throatErosionRate"] >= 0.0)
    assert np.any(ds["throatErosionRate"] > 0.0)


def test_throat_erosion_flight_mechanics_parity():
    """Verify flight mechanics and area ratio dynamics with throat erosion."""
    # Run with erosion enabled
    params_erosion = pmc.compute_expanded_mission_adaptive_params()
    params_erosion["enableThroatErosion"] = True
    params_erosion["throatMaterial"] = "carbon_carbon_densified"
    res_erosion = sim.compare_nozzles(params_erosion, max_iterations=2, force_1dof=True)

    # Run without erosion
    params_clean = pmc.compute_expanded_mission_adaptive_params()
    params_clean["enableThroatErosion"] = False
    res_clean = sim.compare_nozzles(params_clean, max_iterations=2, force_1dof=True)

    # Progressive throat widening reduces average chamber pressure slightly,
    # lowering effective average expansion ratio epsilon(t) = Ae / At(t).
    # Apogees should be physically valid and slightly adjusted.
    apogee_fixed_clean = res_clean["fixed"]["apogee"]
    apogee_fixed_erosion = res_erosion["fixed"]["apogee"]
    apogee_adapt_clean = res_clean["adaptive"]["apogee"]
    apogee_adapt_erosion = res_erosion["adaptive"]["apogee"]

    assert apogee_fixed_erosion > 0.0
    assert apogee_adapt_erosion > 0.0
    # Both nozzles should show slight pressure roll-off impact (<15% apogee change)
    assert abs(apogee_fixed_erosion - apogee_fixed_clean) / apogee_fixed_clean < 0.15
    assert abs(apogee_adapt_erosion - apogee_adapt_clean) / apogee_adapt_clean < 0.15

    # Check that both nozzles completed valid trajectories and adaptive continues to outperform
    assert res_erosion["adaptive"]["apogee"] > res_erosion["fixed"]["apogee"]
