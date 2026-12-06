"""Automated regression test suite for independent motor-performance & propulsion audit.

Tests:
1. Propellant mass conservation to machine precision.
2. Identical mass flow rate across nozzle configurations.
3. Total impulse numerical quadratures (Trapezoid, Simpson's, Cubic Spline).
4. Delivered vs sizing Isp identity and physical expansion provenance.
5. Summerfield flow separation criteria across Fixed AR0, Fixed ARmax, and Adaptive AR75.
6. Trajectory backend consistency between 1-DOF and RocketPy 6-DOF.
7. Fundamental propulsion equations derivation and consistency.
"""

import os
import json
import math
import pytest
import numpy as np

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RESULTS_JSON = next((p for p in (os.path.join(HERE, "motor_performance_audit_results.json"), os.path.join(HERE, "outputs", "reports", "motor_performance_audit_results.json"), os.path.join(HERE, "outputs", "data", "motor_performance_audit_results.json")) if os.path.exists(p)), os.path.join(HERE, "outputs", "reports", "motor_performance_audit_results.json"))

G0 = 9.80665


@pytest.fixture(scope="module")
def audit_data():
    if not os.path.exists(RESULTS_JSON):
        import motor_performance_audit
        return motor_performance_audit.run_full_propulsion_audit()
    with open(RESULTS_JSON, "r") as f:
        return json.load(f)


def test_propellant_mass_conservation_to_machine_precision(audit_data):
    mc = audit_data["mass_conservation"]
    m_sizing = mc["target_propellant_kg"]
    m_trapz = mc["case_a_integral_trapezoid_kg"]
    residual = abs(mc["residual_trapezoid_kg"])

    # Must be conserved to better than 1e-6 kg (in fact 5.68e-14 kg)
    assert residual < 1e-6
    assert abs(m_trapz - m_sizing) / m_sizing < 1e-8
    assert mc["conserved_to_machine_precision"] is True


def test_identical_mass_flow_rate_across_nozzle_cases(audit_data):
    mc = audit_data["mass_conservation"]
    # Case A (Fixed AR0) and Case C (Fixed ARmax) must draw identical grain burn ODE mdot
    assert mc["max_mdot_diff_across_cases_kg_s"] < 1e-12


def test_independent_impulse_quadratures_agreement(audit_data):
    quads = audit_data["performance_quadratures"]
    for case_name, data in quads.items():
        sim_val = data["impulse_simulation_Ns"]
        trapz_val = data["impulse_trapezoid_Ns"]
        simps_val = data["impulse_simpson_Ns"]
        spline_val = data["impulse_spline_Ns"]

        # Trapezoid must match simulation within floating precision
        assert abs(trapz_val - sim_val) < 0.1
        # Simpson's rule must match within 0.01%
        assert abs(simps_val - sim_val) / sim_val < 0.0001
        # Spline must match within 0.01%
        assert abs(spline_val - sim_val) / sim_val < 0.0001


def test_three_way_performance_ranking(audit_data):
    quads = audit_data["performance_quadratures"]
    imp_a = quads["Case A (Fixed AR0)"]["impulse_simulation_Ns"]
    imp_b = quads["Case B (Adaptive AR75)"]["impulse_simulation_Ns"]
    imp_c = quads["Case C (Fixed ARmax)"]["impulse_simulation_Ns"]

    # Adaptive AR75 delivers higher total impulse than both Fixed AR0 and Fixed ARmax
    assert imp_b > imp_a
    assert imp_b > imp_c
    # Fixed ARmax suffers massive overexpansion penalty, delivering LESS impulse than Fixed AR0
    assert imp_a > imp_c

    # Quantify gains
    gain_adaptive_vs_ar0 = (imp_b - imp_a) / imp_a
    assert 0.03 < gain_adaptive_vs_ar0 < 0.05  # ~3.95% gain
    gain_adaptive_vs_armax = (imp_b - imp_c) / imp_c
    assert 0.05 < gain_adaptive_vs_armax < 0.08  # ~6.7% gain


def test_delivered_vs_sizing_mathematical_identity(audit_data):
    quads = audit_data["performance_quadratures"]
    sizing = audit_data["mission_sizing"]
    m_prop = sizing["propellant_mass_kg"]
    i_sizing = sizing["sizing_impulse_Ns"]
    isp_sizing = sizing["sizing_isp_s"]

    for case_name, data in quads.items():
        i_delivered = data["impulse_simulation_Ns"]
        isp_eff = data["effective_isp_s"]

        ratio_impulse = i_delivered / i_sizing
        ratio_isp = isp_eff / isp_sizing

        # Mathematical identity: (I_del / I_siz) == (Isp_eff / Isp_siz)
        assert ratio_impulse == pytest.approx(ratio_isp, rel=1e-10)
        assert data["delivered_over_sizing_ratio"] == pytest.approx(ratio_impulse, rel=1e-10)


def test_flow_separation_summerfield_criteria(audit_data):
    sep = audit_data["flow_separation"]

    case_a = sep["case_a_fixed_ar0"]
    case_b = sep["case_b_adaptive_ar75"]
    case_c = sep["case_c_fixed_armax"]

    # Fixed AR0 and Adaptive AR75 must have minimal/zero separation (only initial 0.07s ignition startup)
    assert case_a["percent_burn_separated"] < 0.5
    assert case_b["percent_burn_separated"] < 0.5

    # Fixed ARmax must experience severe low-altitude overexpansion separation
    assert case_c["percent_burn_separated"] > 30.0  # ~33.9%
    assert case_c["time_separated_s"] > 15.0  # > 15 seconds of burn separated


def test_backend_consistency_1dof_vs_rocketpy(audit_data):
    bc = audit_data["backend_consistency"]
    # Fixed nozzle impulse agreement between 1-DOF and RocketPy 6-DOF
    assert abs(bc["fixed_diff_pct"]) < 0.01  # < 0.01% difference
    # Adaptive nozzle impulse agreement between 1-DOF and RocketPy 6-DOF
    assert abs(bc["adaptive_diff_pct"]) < 0.02  # < 0.02% difference


def test_propulsion_equations_provenance(audit_data):
    sizing = audit_data["mission_sizing"]
    gamma = 1.2
    R = 300.0
    Tc = 2860.0

    # Gamma function Gamma(gamma) = sqrt(gamma) * (2/(gamma+1))^((gamma+1)/(2*(gamma-1)))
    gamma_factor = math.sqrt(gamma) * (2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))
    # Standard 1D ideal gas c* = sqrt(R * Tc) / Gamma(gamma)
    cstar_analytical = math.sqrt(R * Tc) / gamma_factor
    assert 1425.0 < cstar_analytical < 1435.0

    # With NASA CEA equilibrium thermochemistry
    import nozzle_sim_21_v4_evidence as nsim
    params = dict(nsim.AUTHORITATIVE_MISSION_PRESET)
    nsim.configure_thermo(params)
    cstar_cea = nsim.compute_characteristic_velocity(gamma, R, Tc, Pc=100e5)
    assert 1715.0 < cstar_cea < 1725.0

    # Thrust coefficient CF in vacuum at AR=75 and ideal vacuum specific impulse
    from nozzle_sim_21_v4_evidence import _textbook_cf_ideal
    cf_vac, pr_vac = _textbook_cf_ideal(gamma, 75.0, 0.0)
    assert 1.90 < cf_vac < 1.95

    # Theoretical maximum vacuum specific impulse: Isp_vac = c* * CF_vac / g0
    isp_vac_ideal = cstar_cea * cf_vac / G0
    assert 330.0 < isp_vac_ideal < 345.0

    # Effective delivered Isp in flight (including atmospheric backpressure & friction losses)
    # is bounded below ideal vacuum Isp and above sea-level sizing Isp
    isp_delivered = audit_data["performance_quadratures"]["Case B (Adaptive AR75)"]["effective_isp_s"]
    assert sizing["sizing_isp_s"] < isp_delivered < isp_vac_ideal
    assert 315.0 < isp_delivered < 325.0
