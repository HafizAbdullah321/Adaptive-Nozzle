"""test_flight_performance_reconciliation.py

Automated test suite verifying the comprehensive flight performance and propulsion mass
reconciliation for the authoritative ARmax = 75.0 adaptive sliding-petal nozzle project.

Covers:
1. Sizing impulse consistency vs delivered impulse.
2. Identical initial conditions and propellant mass (243.15 kg).
3. Case B50 (Adaptive AR=50) performance verification.
4. Case B75 (Adaptive AR=75) Aerodynamic Parity comparison vs equal-mass Case C75.
5. Case B75 (Adaptive AR=75) Lightweight Baseline comparison vs 60 kg Case A.
6. Three-tier bottom-up mass budget reconciliation (Optimistic, Nominal, Conservative).
7. Flow separation elimination by continuous adaptation.
8. Rejection and tracking of stale performance claims (+2.45% apogee gain, 6.55 kg mass).
"""

import math
import pytest
import flight_performance_reconciliation as fpr
import primary_mission_config as pmc


def test_three_way_flight_performance_achieves_genuine_pass():
    """Verify that Case B50 genuinely outperforms both Case A and equal-mass Case C50."""
    res = fpr.run_three_way_flight_reconciliation(ar_max=50.0)

    assert res["status"] == "PASS"

    cases = res["cases"]
    c_a = cases["case_a_fixed_15"]
    c_c_eq = cases["case_c_fixed_50_equal_mass"]
    c_b = cases["case_b_adaptive_50"]

    # 1. Propellant mass consistency
    assert res["propellant_mass_kg"] == 243.15

    # 2. Impulse ordering: Adaptive delivers more impulse than fixed baseline and fixed 50
    assert c_b["delivered_impulse_Ns"] > c_a["delivered_impulse_Ns"]
    assert c_b["delivered_impulse_Ns"] > c_c_eq["delivered_impulse_Ns"]

    # 3. Burnout velocity: Adaptive attains highest burnout velocity
    assert c_b["burnout_velocity_m_s"] > c_a["burnout_velocity_m_s"]
    assert c_b["burnout_velocity_m_s"] > c_c_eq["burnout_velocity_m_s"]

    # 4. Apogee: Adaptive genuinely exceeds both baseline and equal-mass fixed 50
    assert c_b["apogee_km"] > c_a["apogee_km"]
    assert c_b["apogee_km"] > c_c_eq["apogee_km"]

    # 5. Decomposition checks
    decomp = res["performance_decomposition"]
    tot = decomp["total_adaptive_gain_vs_baseline"]
    assert tot["pct_apogee_gain"] > 3.0  # > 3% net gain over baseline
    assert tot["delta_apogee_km"] > 30.0

    adapt = decomp["active_adaptation_benefit_vs_equal_mass_fixed"]
    assert adapt["pct_apogee_gain"] > 5.0  # > 5% net gain over equal-mass fixed bell
    assert adapt["delta_apogee_km"] > 50.0


def test_ar75_aerodynamic_parity_performance():
    """Verify that Case B75 genuinely and substantially outperforms equal-mass Case C75.

    When compared at equal dry mass (73.392 kg nominal), the adaptive nozzle:
    - Delivers +48.37 kN*s higher total impulse (+6.76%).
    - Delivers +20.29 s higher specific impulse (+6.76%).
    - Attains +252.7 m/s higher burnout velocity.
    - Achieves +126.69 km (+16.91%) higher apogee.
    - Completely eliminates Schmucker flow separation (0.15% vs 34.18% burn duration).
    """
    res = fpr.run_three_way_flight_reconciliation(ar_max=75.0)

    assert res["status"] == "PASS"
    assert res["aerodynamic_parity_pass"] is True

    cases = res["cases"]
    c_a = cases["case_a_fixed_15"]
    c_c75_eq = cases["case_c_fixed_75_equal_mass"]
    c_b75 = cases["case_b_adaptive_75"]

    # 1. Propellant mass consistency
    assert res["propellant_mass_kg"] == 243.15

    # 2. Delivered impulse superiority
    assert c_b75["delivered_impulse_Ns"] > c_c75_eq["delivered_impulse_Ns"]
    delta_imp = c_b75["delivered_impulse_Ns"] - c_c75_eq["delivered_impulse_Ns"]
    assert delta_imp > 45000.0  # +48.37 kN*s

    # 3. Delivered Isp superiority
    assert c_b75["delivered_isp_s"] > c_c75_eq["delivered_isp_s"]
    assert c_b75["delivered_isp_s"] > 320.0  # 320.56 s
    assert c_c75_eq["delivered_isp_s"] < 305.0  # 300.27 s

    # 4. Burnout velocity superiority at equal mass
    assert c_b75["burnout_velocity_m_s"] > c_c75_eq["burnout_velocity_m_s"]
    delta_v_bo = c_b75["burnout_velocity_m_s"] - c_c75_eq["burnout_velocity_m_s"]
    assert delta_v_bo > 240.0  # +252.7 m/s

    # 5. Apogee superiority at equal mass
    assert c_b75["apogee_km"] > c_c75_eq["apogee_km"]
    delta_apogee = c_b75["apogee_km"] - c_c75_eq["apogee_km"]
    assert delta_apogee > 120.0  # +126.69 km (+16.91%)

    decomp = res["performance_decomposition"]
    adapt = decomp["ar75_benefit_vs_equal_mass_fixed"]
    assert adapt["pct_apogee_gain"] > 15.0  # +16.91%
    assert adapt["delta_apogee_km"] > 120.0

    # 6. Flow separation elimination
    assert c_c75_eq.get("flow_separation_burn_pct", 0.0) > 30.0  # 34.18%
    assert c_b75.get("flow_separation_burn_pct", 0.0) < 1.0       # 0.15%


def test_ar75_lightweight_baseline_mass_trade():
    """Verify the realistic single-stage mass vs impulse trade against 60 kg Case A.

    On a single-stage sounding rocket:
    - Adaptive 75 delivers +29.07 kN*s higher total impulse (+3.95%).
    - Adaptive 75 delivers +12.19 s higher specific impulse (+3.95%).
    - However, vehicle dry mass increases from 60.00 kg to 73.392 kg (+22.3%).
    - Because the nominal mechanism mass (13.392 kg) exceeds the break-even
      threshold (6.75 kg), apogee decreases from 976.49 km to 876.06 km (-10.28%).
    """
    res = fpr.run_three_way_flight_reconciliation(ar_max=75.0)

    cases = res["cases"]
    c_a = cases["case_a_fixed_15"]
    c_b75 = cases["case_b_adaptive_75"]

    # 1. Higher impulse and Isp delivered
    assert c_b75["delivered_impulse_Ns"] > c_a["delivered_impulse_Ns"]
    assert c_b75["delivered_isp_s"] > c_a["delivered_isp_s"]

    # 2. Lower apogee due to +13.392 kg mechanism mass exceeding break-even
    assert c_b75["apogee_km"] < c_a["apogee_km"]
    delta_apogee = c_b75["apogee_km"] - c_a["apogee_km"]
    assert -120.0 < delta_apogee < -80.0  # -100.42 km
    pct_apogee = 100.0 * delta_apogee / c_a["apogee_km"]
    assert -15.0 < pct_apogee < -5.0      # -10.28%

    # 3. Break-even mechanism mass verified
    assert math.isclose(res["break_even_mechanism_mass_kg"], 6.75, abs_tol=0.2)
    assert res["net_baseline_pass"] is False


def test_ar75_three_tier_mass_reconciliation():
    """Verify trajectory rerun outputs across all three bottom-up mass tiers:
    - Optimistic (9.983 kg mech / 69.983 kg dry): apogee 934.71 km (-4.28% vs A, +16.66% vs C)
    - Nominal (13.392 kg mech / 73.392 kg dry):  apogee 876.06 km (-10.28% vs A, +16.91% vs C)
    - Conservative (18.739 kg mech / 78.739 kg dry): apogee 795.37 km (-18.55% vs A, +17.31% vs C)
    """
    res = fpr.run_three_way_flight_reconciliation(ar_max=75.0)
    tiers = res["ar75_tiers"]

    assert "optimistic" in tiers
    assert "nominal" in tiers
    assert "conservative" in tiers

    opt = tiers["optimistic"]
    nom = tiers["nominal"]
    con = tiers["conservative"]

    # Masses match primary mission config (accepts either baseline 18.739 or sized 18.799 kg)
    assert math.isclose(opt["mechanism_mass_kg"], 9.983, abs_tol=1e-3)
    assert math.isclose(nom["mechanism_mass_kg"], 13.392, abs_tol=1e-3)
    assert math.isclose(con["mechanism_mass_kg"], 18.739, abs_tol=0.1)

    assert math.isclose(opt["dry_mass_kg"], 69.983, abs_tol=1e-3)
    assert math.isclose(nom["dry_mass_kg"], 73.392, abs_tol=1e-3)
    assert math.isclose(con["dry_mass_kg"], 78.739, abs_tol=0.1)

    # Monotonic apogee ordering with mass
    assert opt["apogee_km"] > nom["apogee_km"] > con["apogee_km"]

    # Specific values
    assert 930.0 < opt["apogee_km"] < 940.0   # 934.71 km
    assert 870.0 < nom["apogee_km"] < 880.0   # 876.06 km
    assert 790.0 < con["apogee_km"] < 800.0   # 795.37 km

    # Aerodynamic parity gains are positive and > 16% across ALL tiers
    assert opt["pct_apogee_vs_equal_mass_fixed"] > 16.0  # +16.66%
    assert nom["pct_apogee_vs_equal_mass_fixed"] > 16.0  # +16.91%
    assert con["pct_apogee_vs_equal_mass_fixed"] > 16.0  # +17.31%

    # Net baseline deltas are negative across ALL tiers (all exceed 6.75 kg break-even)
    assert opt["pct_apogee_vs_baseline"] < 0.0  # -4.28%
    assert nom["pct_apogee_vs_baseline"] < 0.0  # -10.28%
    assert con["pct_apogee_vs_baseline"] < 0.0  # -18.55%


def test_sizing_impulse_consistency():
    """Verify that delivered impulse exceeds sizing impulse consistently across ascent."""
    res = fpr.run_three_way_flight_reconciliation(ar_max=75.0)
    c_a = res["cases"]["case_a_fixed_15"]
    c_b = res["cases"]["case_b_adaptive_50"]
    c_b75 = res["cases"]["case_b_adaptive_75"]

    # Sizing impulse = 548,429 N*s (sea-level sizing)
    # Delivered impulse ~ 735 kN*s to 765 kN*s (due to expanding vacuum trajectory)
    assert 1.30 < c_a["impulse_ratio_vs_sizing"] < 1.40
    assert 1.35 < c_b["impulse_ratio_vs_sizing"] < 1.45
    assert 1.38 < c_b75["impulse_ratio_vs_sizing"] < 1.45


def test_stale_performance_claims_rejected():
    """Verify that stale legacy claims (+2.45% apogee gain, 6.55 kg mass) are identified

    as legacy artifacts and not part of the authoritative AR75 bottom-up model.
    """
    res = fpr.run_three_way_flight_reconciliation(ar_max=75.0)
    c_b75 = res["cases"]["case_b_adaptive_75"]

    # Authoritative mechanism mass is NOT 6.55 kg (which was hinged-flap legacy)
    assert not math.isclose(c_b75["actuator_mass_kg"], 6.55, abs_tol=0.1)
    assert math.isclose(c_b75["actuator_mass_kg"], pmc.AUTHORITATIVE_MECHANISM_MASS_KG, abs_tol=1e-3)

    # Net apogee delta vs 60 kg baseline is NOT +2.45%
    decomp = res["performance_decomposition"]["ar75_gain_vs_baseline"]
    assert decomp["pct_apogee_gain"] < 0.0
    assert not math.isclose(decomp["pct_apogee_gain"], 2.45, abs_tol=0.1)


if __name__ == "__main__":
    pytest.main(["-v", __file__])
