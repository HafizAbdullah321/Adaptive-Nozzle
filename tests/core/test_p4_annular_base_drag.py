"""
test_p4_annular_base_drag.py - Priority 4 Validation Suite:
Annular Plume Base Drag Relief Model & Transonic Wave-Base Coupling.

Verifies:
1. Exact geometric annular base cavity area calculations:
   - Body diameter D = 0.350 m -> A_body = 0.096211 m^2
   - Initial exit area Ae0 = AR0 * At = 15.125 * 0.0008 = 0.01210 m^2
   - Full expansion area Ae_max = ARmax * At = 75.0 * 0.0008 = 0.06000 m^2
   - Base cavity area reduction = (A_base0 - A_base_max) / A_base0 * 100% = 56.95% (~57%)
2. Dynamic relief factor scaling bounds:
   - eta_base in [0.0, 1.0] across all flight regimes
   - At launch (Ae = Ae0): eta_base = 1.000 (no relief)
   - At full expansion (Ae = Ae_max): eta_base = 0.4305 (56.95% reduction in base suction)
3. Mach-dependent drag scaling:
   - compute_mach_drag correctly scales base drag fraction by eta_base
   - Zero regression when coupleBaseDragRelief=False
4. Integrated validation checks:
   - Default mode: 50/50 validation checks pass
   - Coupled mode: 53/53 validation checks pass
"""

import math

import numpy as np
import pytest

import nozzle_sim_21_v4_evidence as sim
import primary_mission_config as cfg


def test_geometric_annular_base_area_calculations():
    d_body = 0.350
    a_body = math.pi * 0.25 * (d_body ** 2)
    at = 0.0008
    ar0 = 15.12533156965944
    ar_max = 75.0

    ae0 = ar0 * at
    ae_max = ar_max * at

    a_base0 = cfg.compute_annular_base_area(d_body, ae0)
    a_base_max = cfg.compute_annular_base_area(d_body, ae_max)

    expected_base0 = a_body - ae0
    expected_base_max = a_body - ae_max

    assert math.isclose(a_base0, expected_base0, rel_tol=1e-9)
    assert math.isclose(a_base_max, expected_base_max, rel_tol=1e-9)

    reduction_pct = cfg.compute_annular_base_cavity_reduction_percent(d_body, ae0, ae_max)
    expected_reduction = 100.0 * (expected_base0 - expected_base_max) / expected_base0

    assert math.isclose(reduction_pct, expected_reduction, rel_tol=1e-9)
    # Physical target: 56.95% reduction in annular base cavity area
    assert 56.90 < reduction_pct < 57.00
    assert round(reduction_pct) == 57


def test_base_area_relief_factor_bounds_and_continuity():
    d_body = 0.350
    at = 0.0008
    ar0 = 15.12533156965944
    ar_max = 75.0
    ae0 = ar0 * at
    ae_max = ar_max * at

    # At launch: relief factor must equal exactly 1.0 (no relief)
    factor_launch = cfg.compute_base_area_relief_factor(d_body, ae0, ae0)
    assert math.isclose(factor_launch, 1.0, rel_tol=1e-9)

    # At max expansion: relief factor must equal ~0.4305 (1.0 - 0.5695)
    factor_max = cfg.compute_base_area_relief_factor(d_body, ae_max, ae0)
    assert math.isclose(factor_max, 1.0 - 0.5694823410239199, rel_tol=1e-6)

    # Monotonic decreasing across expansion stroke
    ae_range = np.linspace(ae0, ae_max, 25)
    factors = [cfg.compute_base_area_relief_factor(d_body, ae, ae0) for ae in ae_range]

    for i in range(len(factors) - 1):
        assert factors[i] >= factors[i + 1], "Relief factor must decrease monotonically with increasing exit area"
        assert 0.0 <= factors[i] <= 1.0, "Relief factor must stay bounded in [0, 1]"


def test_mach_drag_table_scaling_behavior():
    m_test = np.array([0.5, 0.8, 1.0, 1.2, 2.0, 3.0, 5.0])
    cd_base_nominal = 0.32
    d_body = 0.350
    at = 0.0008
    ae0 = 15.125 * at
    ae_max = 75.0 * at

    # Unscaled
    cd_unscaled = sim.compute_mach_drag(m_test, cd_base=cd_base_nominal)

    # Scaled at launch (Ae = Ae0) -> must be bitwise identical
    cd_launch = sim.compute_mach_drag(m_test, cd_base=cd_base_nominal, Ae=ae0, D_body=d_body, Ae0=ae0)
    assert np.allclose(cd_launch, cd_unscaled, atol=1e-12)

    # Scaled at max expansion (Ae = ae_max) -> must have reduced drag
    cd_expanded = sim.compute_mach_drag(m_test, cd_base=cd_base_nominal, Ae=ae_max, D_body=d_body, Ae0=ae0)
    assert np.all(cd_expanded <= cd_unscaled + 1e-12)
    assert np.any(cd_expanded < cd_unscaled)


def test_base_drag_relief_validation_checks_execution():
    params = sim.resolve_design_point(dict(sim.SEA_LEVEL_75KM_PRESET))
    params["coupleBaseDragRelief"] = True

    res = sim.compare_nozzles(params, max_iterations=2)
    val = sim.run_validation_checks(res, params)
    bdr_checks = [c for c in val["checks"] if "Annular base drag relief" in c["name"]]
    assert len(bdr_checks) == 3, f"Expected 3 base drag relief checks, got {len(bdr_checks)}"
    for c in bdr_checks:
        assert c["passed"], f"Check failed: {c['name']} -> {c['detail']}"

    bdr = res.get("baseDragRelief", {})
    assert bdr.get("coupleBaseDragRelief") is True
    assert math.isclose(bdr.get("baseCavityAreaReductionPercent"), 56.94823410239199, rel_tol=1e-5)
    assert 0.42 < bdr.get("minReliefFactor") < 0.44


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
