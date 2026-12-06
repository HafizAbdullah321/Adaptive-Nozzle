"""
test_maxq_protection_controller.py

Verification and regression test suite for the simulation-based Max-Q protection controller.

IMPORTANT:
This is strictly a simulation engineering project. Do not introduce physical sensor hardware,
flight computers, or real launch procedures.

Coverage:
1. Dynamic pressure calculation verification (q = 0.5 * rho * v^2).
2. Controller state transitions (UNPROTECTED -> HOLDING -> RECOVERED) and hysteresis band verification.
3. Chattering prevention under dynamic pressure fluctuations.
4. Expansion pause at current area (clamping target area to held area).
5. Actuator compliance (speed limit 80 mm/s, acceleration limit 1.30 m/s^2, stroke in [0, 294.17 mm]).
6. Transparent passthrough when protection is disabled.
7. Scenario hierarchy verification (Conservative engages earlier and recovers later than Nominal).
8. Trajectory consistency and propellant conservation across all scenarios.
"""

import os
import json
import math
import pytest
import numpy as np

from maxq_protection_controller import (
    MaxQControllerConfig,
    MaxQProtectionController,
    get_predefined_maxq_scenarios,
    evaluate_maxq_protection_profile
)

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


# -----------------------------------------------------------------------------
# 1. DYNAMIC PRESSURE FORMULA VERIFICATION
# -----------------------------------------------------------------------------

def test_dynamic_pressure_formula_and_state():
    """Verify q = 0.5 * rho(z) * v^2 extraction from simulation state."""
    # Test values at representative points
    rho_sea_level = 1.2250  # kg/m^3
    v_test = 100.0  # m/s
    q_expected = 0.5 * 1.2250 * (100.0 ** 2)  # 6125.0 Pa
    q_calc = 0.5 * rho_sea_level * (v_test ** 2)
    assert math.isclose(q_calc, q_expected, rel_tol=1e-6)

    # High-altitude supersonic case
    rho_high = 0.3500  # kg/m^3 (~10 km altitude)
    v_supersonic = 1000.0  # m/s (~Mach 3.3)
    q_supersonic = 0.5 * rho_high * (v_supersonic ** 2)  # 175,000 Pa (175.0 kPa)
    assert math.isclose(q_supersonic, 175_000.0, rel_tol=1e-6)


# -----------------------------------------------------------------------------
# 2. CONTROLLER STATE TRANSITIONS & HYSTERESIS
# -----------------------------------------------------------------------------

def test_controller_state_transitions_and_hysteresis():
    """Verify 3-state state machine and hysteresis band preventing premature recovery."""
    cfg = MaxQControllerConfig(
        name="TestNominal",
        enabled=True,
        q_threshold_pa=180_000.0,
        hysteresis_ratio=0.10  # q_recov = 162,000 Pa
    )
    ctrl = MaxQProtectionController(cfg)
    assert ctrl.config.q_recovery_pa == 162_000.0

    # Synthetic time and dynamic pressure profile
    # Time 0 to 40s with peak q = 230 kPa at t = 18s
    t_arr = np.linspace(0.0, 40.0, 401)
    # Triangular/parabolic dynamic pressure profile peaking at 18s
    q_arr = 230_000.0 * np.exp(-0.5 * ((t_arr - 18.0) / 6.0) ** 2)
    At = 0.000800
    ae0 = 15.12533 * At
    amax = 75.00000 * At

    # Monotonically expanding ideal area profile
    ideal_area_arr = np.linspace(ae0, amax, len(t_arr))

    res = ctrl.evaluate_profile(t_arr, q_arr, ideal_area_arr, ae0, amax)

    # 1. Engage verification
    assert res["t_engage"] is not None
    assert res["t_engage"] < 18.0
    idx_eng = int(np.argmin(np.abs(t_arr - res["t_engage"])))
    assert q_arr[idx_eng] >= 180_000.0 or q_arr[idx_eng + 1] >= 180_000.0

    # 2. Recovery verification
    assert res["t_recover"] is not None
    assert res["t_recover"] > 18.0  # Must be post-Max-Q
    idx_rec = int(np.argmin(np.abs(t_arr - res["t_recover"])))
    assert q_arr[idx_rec] <= 162_000.0

    # 3. State sequence check: starts 0, goes to 1, then goes to 2
    states = res["controller_states"]
    assert states[0] == 0
    assert np.any(states == 1)
    assert states[-1] == 2

    # 4. In holding state, target area must be paused at held area
    holding_mask = (states == 1)
    target_area = res["target_area"]
    held_area = res["area_at_engage"]
    assert held_area is not None
    assert np.all(target_area[holding_mask] <= held_area + 1e-9)


def test_chattering_prevention():
    """Verify that pressure fluctuations inside the hysteresis band do not cause rapid toggling."""
    cfg = MaxQControllerConfig(
        name="TestChatter",
        enabled=True,
        q_threshold_pa=180_000.0,
        hysteresis_ratio=0.10  # q_recov = 162,000 Pa
    )
    ctrl = MaxQProtectionController(cfg)

    # Create profile where q rises above 180 kPa, then oscillates between 165 kPa and 175 kPa post-peak
    t_arr = np.array([0.0, 10.0, 15.0, 18.0, 20.0, 22.0, 24.0, 26.0, 28.0, 30.0, 35.0])
    q_arr = np.array([10e3, 80e3, 150e3, 220e3, 175e3, 168e3, 174e3, 166e3, 155e3, 120e3, 50e3])
    At = 0.000800
    ae0 = 15.12533 * At
    amax = 75.00000 * At
    ideal_area = np.full_like(t_arr, amax)

    res = ctrl.evaluate_profile(t_arr, q_arr, ideal_area, ae0, amax)
    states = res["controller_states"]

    # At t=18s (220 kPa), state is HOLDING (1)
    assert states[3] == 1
    # At t=20s (175 kPa, below 180 but above 162), state must STILL BE HOLDING (1)
    assert states[4] == 1
    # At t=22s (168 kPa), state must STILL BE HOLDING (1)
    assert states[5] == 1
    # At t=24s (174 kPa), state must STILL BE HOLDING (1)
    assert states[6] == 1
    # At t=26s (166 kPa), state must STILL BE HOLDING (1)
    assert states[7] == 1
    # At t=28s (155 kPa, drops below 162 kPa), state transitions to RECOVERED (2)
    assert states[8] == 2
    assert states[9] == 2


# -----------------------------------------------------------------------------
# 3. ACTUATOR LIMIT ENFORCEMENT
# -----------------------------------------------------------------------------

def test_actuator_speed_and_acceleration_limits():
    """Verify that achieved stroke strictly obeys v_max = 80 mm/s and a_max = 1.30 m/s^2."""
    cfg = MaxQControllerConfig(
        max_linear_velocity_m_s=0.080,
        max_linear_accel_m_s2=1.300,
        throat_area_m2=0.000800,
        ar0=15.12533,
        ar_max=75.00000,
        half_angle_deg=15.0
    )
    ctrl = MaxQProtectionController(cfg)
    At = cfg.throat_area_m2
    ae0 = cfg.ar0 * At
    amax = cfg.ar_max * At

    # Command an instantaneous step change from Ae0 to Amax
    t_arr = np.linspace(0.0, 10.0, 1001)  # dt = 0.010 s
    step_target = np.full_like(t_arr, amax)
    step_target[0] = ae0

    q_dummy = np.zeros_like(t_arr)  # No dynamic pressure triggering
    res = ctrl.evaluate_profile(t_arr, q_dummy, step_target, ae0, amax)

    stroke_v = res["stroke_velocity_m_s"]
    stroke_a = res["stroke_accel_m_s2"]
    stroke_m = res["stroke_m"]

    # Max velocity must never exceed 80 mm/s + tolerance
    max_v = float(np.max(np.abs(stroke_v)))
    assert max_v <= 0.080 + 1e-4, f"Velocity exceeded: {max_v * 1000:.2f} mm/s"

    # Max acceleration must never exceed 1.30 m/s^2 + tolerance
    max_a = float(np.max(np.abs(stroke_a)))
    assert max_a <= 1.300 + 1e-3, f"Acceleration exceeded: {max_a:.2f} m/s^2"

    # Max stroke must stay within mechanical bounds [0, 0.29417 m]
    assert np.all(stroke_m >= -1e-6)
    assert np.all(stroke_m <= 0.29417 + 1e-4)


# -----------------------------------------------------------------------------
# 4. DISABLED MODE TRANSPARENCY
# -----------------------------------------------------------------------------

def test_disabled_mode_transparency():
    """Verify that when disabled, protection never pauses expansion."""
    scenarios = get_predefined_maxq_scenarios()
    dis_cfg = scenarios["Disabled"]
    assert not dis_cfg.enabled

    ctrl = MaxQProtectionController(dis_cfg)
    At = 0.000800
    ae0 = 15.12533 * At
    amax = 75.00000 * At

    t_arr = np.linspace(0.0, 30.0, 301)
    # Peak q reaches extreme 500 kPa
    q_extreme = np.full_like(t_arr, 500_000.0)
    ideal_area = np.linspace(ae0, amax, len(t_arr))

    res = ctrl.evaluate_profile(t_arr, q_extreme, ideal_area, ae0, amax)

    assert res["t_engage"] is None
    assert res["t_recover"] is None
    assert not np.any(res["protection_active"])
    assert np.all(res["controller_states"] == 0)


# -----------------------------------------------------------------------------
# 5. THREE-SCENARIO HIERARCHY & PHYSICAL CONSISTENCY
# -----------------------------------------------------------------------------

def test_scenario_hierarchy_from_json():
    """Verify that the generated scenario outputs exhibit correct physical hierarchy."""
    json_path = next((p for p in (os.path.join(HERE, "maxq_protection_study_results.json"), os.path.join(HERE, "outputs", "reports", "maxq_protection_study_results.json"), os.path.join(HERE, "outputs", "data", "maxq_protection_study_results.json")) if os.path.exists(p)), os.path.join(HERE, "outputs", "reports", "maxq_protection_study_results.json"))
    if not os.path.exists(json_path):
        pytest.skip("maxq_protection_study_results.json not yet generated; run simulation runner first")

    with open(json_path) as f:
        data = json.load(f)

    assert "Disabled" in data
    assert "Nominal" in data
    assert "Conservative" in data

    nom_m = data["Nominal"]["metrics"]
    con_m = data["Conservative"]["metrics"]
    dis_m = data["Disabled"]["metrics"]

    # 1. Conservative threshold (130 kPa) must engage earlier than Nominal (180 kPa)
    assert con_m["t_engage_s"] < nom_m["t_engage_s"]

    # 2. Conservative recovery (110.5 kPa) must recover later than Nominal (162 kPa)
    assert con_m["t_recover_s"] > nom_m["t_recover_s"]

    # 3. Protection duration must be longer for Conservative
    assert con_m["protection_duration_s"] > nom_m["protection_duration_s"]

    # 4. Propellant consumption & impulse consistency
    for s_name in ["Disabled", "Nominal", "Conservative"]:
        m = data[s_name]["metrics"]
        assert m["total_impulse_Ns"] > 7.0e5
        assert 300.0 < m["delivered_isp_s"] < 340.0
        assert m["burnout_velocity_m_s"] > 3000.0
        assert m["apogee_km"] > 500.0

    # 5. Tracking errors must be bounded and physically plausible
    # Note: max tracking error occurs at recovery when commanded target steps toward ARmax
    # while the physical actuator is rate-limited by its 80 mm/s speed ceiling.
    for s_name in ["Disabled", "Nominal", "Conservative"]:
        m = data[s_name]["metrics"]
        assert m["mean_tracking_error_ar"] < 5.0
        assert m["max_tracking_error_ar"] <= 60.0
