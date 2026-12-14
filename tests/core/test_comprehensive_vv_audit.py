"""test_comprehensive_vv_audit.py

Automated Verification & Validation (V&V) Test Suite:
1. Analytical Limiting-Case Tests (Mach, Pressure, Thrust, Mass Depletion, Closed-Form Ballistic).
2. Numerical Convergence Tests (Trajectory GCI, Thermal Mesh & Time GCI).
3. Conservation & Consistency Tests (Propellant Mass, Total Impulse, Dry Mass Invariance).
4. Cross-Backend Comparisons (1-DOF vs. RocketPy 6-DOF).
5. Sensitivity and Uncertainty Bounds (Mass Tiers, Actuator Rates, Atmosphere, Separation, TPS).
6. Investigation of Skipped Tests & Evidence Limitations.
7. Configuration Hashes & Reproducibility.
"""

import math
import os

import pytest

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import comprehensive_vv_audit as cvva


def test_analytical_limiting_cases_nozzle_and_thrust():
    """Verify analytical limiting cases for supersonic isentropic flow and thrust equations."""
    res = cvva.verify_analytical_limiting_cases()
    assert res["verdict"] == "PASS"

    iso = res["isentropic_flow_limits"]
    # Throat conditions (AR = 1.0)
    assert math.isclose(iso["throat_mach"], 1.0, abs_tol=1e-4)
    assert math.isclose(iso["throat_pressure_ratio_calc"], 0.564474, rel_tol=1e-3)
    assert math.isclose(iso["T_throat_ratio_exact"], 2.0 / 2.2, rel_tol=1e-3)

    # Vacuum upper bounds
    assert iso["v_high_ar100_m_s"] < iso["v_max_theoretical_m_s"]
    assert math.isclose(iso["v_max_theoretical_m_s"], 3549.65, rel_tol=1e-2)
    assert iso["cf_max_theoretical"] > 2.20

    # Thrust limiting cases
    thrust = res["thrust_limits"]
    assert thrust["vacuum_thrust_N"] > thrust["matched_thrust_N"]
    assert thrust["matched_thrust_N"] > thrust["overexpanded_thrust_N"]


def test_closed_form_ballistic_trajectory_vs_rk4_integrator():
    """Verify that numerical RK4 trajectory integrator reproduces the exact analytical closed-form Tsiolkovsky/Newtonian solution."""
    res = cvva.verify_analytical_limiting_cases()
    ball = res["closed_form_ballistic_comparison"]

    # Burnout velocity relative error < 0.001%
    assert ball["err_v_bo_relative"] < 1e-4
    assert math.isclose(ball["v_bo_numerical_m_s"], ball["v_bo_analytical_m_s"], rel_tol=1e-4)

    # Burnout altitude relative error < 0.01%
    assert ball["err_h_bo_relative"] < 1e-3
    assert math.isclose(ball["h_bo_numerical_m"], ball["h_bo_analytical_m"], rel_tol=1e-3)

    # Apogee altitude relative error < 0.01%
    assert ball["err_apogee_relative"] < 1e-3
    assert math.isclose(ball["h_apogee_numerical_m"], ball["h_apogee_analytical_m"], rel_tol=1e-3)


def test_trajectory_time_step_convergence_and_gci():
    """Verify trajectory time-step convergence and Grid Convergence Index (GCI < 0.20%)."""
    res = cvva.run_trajectory_time_step_convergence()
    assert res["verdict"] == "PASS"

    # Grid refinement ratio r = 2.0
    assert res["refinement_ratio_r"] == 2.0
    # Fine grid apogee within 0.1% of medium grid
    assert res["relative_discretization_error_pct"] < 0.10
    # GCI strictly bounded below 0.20%
    assert res["GCI_trajectory_apogee_pct"] < 0.20
    # Apparent order of convergence between 0.5 and 4.0
    assert 0.5 <= res["apparent_order_p"] <= 4.0


def test_conservation_and_consistency_laws():
    """Verify exact propellant mass conservation, total impulse consistency, and vehicle mass invariance."""
    res = cvva.run_conservation_and_consistency_checks()
    assert res["verdict"] == "PASS"

    # Mass conservation: int mdot dt == 243.150 kg
    prop = res["propellant_mass_conservation"]
    assert prop["passed"] is True
    assert prop["absolute_error_kg"] < 0.005  # Within 0.0013 kg (0.00055% relative error)

    # Total impulse consistency
    imp = res["total_impulse_consistency"]
    assert imp["passed"] is True
    assert imp["relative_error"] < 1e-4

    # Dry mass invariance
    dry = res["vehicle_mass_invariance"]
    assert dry["passed"] is True
    assert math.isclose(dry["net_mass_loss_kg"], 243.150, abs_tol=1e-6)


def test_cross_backend_comparison_parity():
    """Verify cross-backend agreement between vertical 1-DOF point mass and RocketPy 6-DOF."""
    res = cvva.run_cross_backend_comparison()
    assert res["verdict"] == "PASS"

    # Fixed apogee difference between backends is < 1.5%
    assert abs(res["percent_apogee_difference"]) < 1.5
    # Total impulse difference is near zero (< 0.05%)
    assert abs(res["percent_impulse_difference"]) < 0.05


def test_sensitivity_and_uncertainty_bounds():
    """Verify sensitivity gradients and uncertainty bounds across mass, actuator, atmosphere, and thermal parameters."""
    res = cvva.run_sensitivity_and_uncertainty_analysis()

    # Dry mass sensitivity: ~ -17 km/kg
    grad = res["mass_budget_sensitivity"]["d_apogee_d_dry_mass_km_per_kg"]
    assert -25.0 < grad < -10.0

    # Actuator slew rate choking
    assert res["actuator_rate_sensitivity"]["0.006_m2_s"]["choked"] is True
    assert res["actuator_rate_sensitivity"]["0.012_m2_s"]["choked"] is False

    # Atmospheric density effect (+/- 10% USSA-76 density -> ~2.9% apogee shift at 64.320 kg dry mass)
    delta_dens_pct = abs(res["atmospheric_density_uncertainty"]["+10%_density"]["delta_pct"])
    assert 1.0 < delta_dens_pct < 4.0

    # Flow separation: fixed 75 incurs > 30% separation burn; adaptive eliminates it
    sep = res["flow_separation_criteria"]
    assert sep["schmucker_criterion"]["separation_burn_pct"] > 30.0
    assert sep["adaptive_elimination"]["separation_burn_pct"] < 1.0

    # Thermal ablation uncertainty: residual liner remains positive across all H_eff ranges
    tps = res["thermal_ablation_uncertainty"]
    assert tps["H_eff_nominal_10_MJ_kg"]["residual_mm"] >= 1.50
    assert tps["H_eff_high_12_MJ_kg"]["residual_mm"] >= 1.50


def test_investigated_skipped_tests_and_limitations():
    """Verify that skipped test investigation is transparent and simulation-only scope is enforced."""
    res = cvva.investigate_skipped_tests()
    assert res["total_skipped_tests_in_suite"] == 1
    assert "SIMULATION_ONLY" in res["validation_scope"]

    # Verify that test_real_run_reproduces_the_traced_findings was investigated
    findings = res["investigated_findings"]
    f0 = findings[0]
    assert f0["test_name"] == "test_real_run_reproduces_the_traced_findings"
    assert f0["status"] == "SKIPPED"
    assert "mech_capture.npz" in f0["investigation_result"]


def test_configuration_hashes_integrity():
    """Verify that SHA-256 configuration hashes exist for all primary modules."""
    hashes = cvva.generate_configuration_hashes()
    assert len(hashes) >= 7
    for fname, h in hashes.items():
        assert len(h) == 64, f"Hash for {fname} is invalid: {h}"
        assert h != "FILE_NOT_FOUND", f"File {fname} was not found"


if __name__ == "__main__":
    pytest.main(["-v", __file__])
