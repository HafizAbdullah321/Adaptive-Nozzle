"""test_actuator_performance_scenarios.py

Automated test suite verifying the actuator performance model, explicit scenario
separation, torque decoupling, power/energy integration, and saturation dynamics.
"""

import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import actuator_performance_scenarios as aps
import primary_mission_config as pmc


@pytest.fixture
def scenario_runs():
    scenarios = aps.get_predefined_scenarios()
    t_burn = float(pmc.BURN_DURATION_S)
    n_pts = 1000
    t_arr = np.linspace(0.0, t_burn, n_pts)

    # Commanded area profile
    target_AR = np.zeros(n_pts)
    for idx, t in enumerate(t_arr):
        if t <= 3.5:
            target_AR[idx] = pmc.AR0_PRIMARY
        elif t <= 26.5:
            xi = (t - 3.5) / (26.5 - 3.5)
            target_AR[idx] = pmc.AR0_PRIMARY + (pmc.ARMAX_PRIMARY - pmc.AR0_PRIMARY) * (3.0 * xi**2 - 2.0 * xi**3)
        else:
            target_AR[idx] = pmc.ARMAX_PRIMARY

    target_area = target_AR * pmc.THROAT_AREA_M2
    a_veh_arr = 9.80665 * (3.5 + (14.3 - 3.5) * (t_arr / t_burn) ** 1.5)

    F_normal_arr = np.zeros(n_pts)
    for idx, t in enumerate(t_arr):
        frac = t / t_burn
        p_diff = 97300.0 * (1.0 - frac) + 18200.0 * frac
        F_normal_arr[idx] = p_diff * pmc.WETTED_AREA_PER_PETAL_M2

    runs = {}
    for name, cfg in scenarios.items():
        runs[name] = aps.simulate_scenario_performance(
            cfg=cfg,
            t_arr=t_arr,
            target_area_arr=target_area,
            vehicle_accel_arr=a_veh_arr,
            gas_normal_force_per_petal_arr=F_normal_arr,
            At=pmc.THROAT_AREA_M2,
            AR0=pmc.AR0_PRIMARY,
            ARmax=pmc.ARMAX_PRIMARY,
            half_angle_deg=pmc.NOZZLE_HALF_ANGLE_DEG,
        )
    return runs


def test_torque_decoupling_and_gearbox_scaling(scenario_runs):
    """Verify that motor torque and screw torque are rigorously decoupled by gearbox ratio and efficiency."""
    for _name, res in scenario_runs.items():
        cfg = res["config"]
        ratio = cfg["gearbox_ratio"]
        eta_gear = cfg["gearbox_efficiency"]

        # Quasi-static torque check across all operating points
        T_screw_static = res["T_screw_static_Nm"]
        T_motor_static = res["T_motor_static_Nm"]

        expected_motor_T = T_screw_static / (ratio * eta_gear)
        assert np.allclose(T_motor_static, expected_motor_T, rtol=1e-6)

        # Static screw torque is strictly larger than static motor torque by i_gear * eta_gear (> 12x)
        scaling_factor = ratio * eta_gear
        assert scaling_factor > 12.0
        assert np.max(np.abs(T_screw_static)) > 12.0 * np.max(np.abs(T_motor_static))


def test_power_and_efficiency_chain(scenario_runs):
    """Verify electromechanical power conversion and efficiency chain: P_elec = P_mech / eta_total."""
    for _name, res in scenario_runs.items():
        cfg = res["config"]
        eta_screw = cfg["ball_screw_efficiency"]
        eta_gear = cfg["gearbox_efficiency"]
        eta_motor = cfg["motor_electrical_efficiency"]
        eta_inv = cfg["drive_inverter_efficiency"]
        eta_total = eta_screw * eta_gear * eta_motor * eta_inv

        P_mech_screw = res["P_mech_screw_per_act_W"]
        P_mech_motor = res["P_mech_motor_per_act_W"]
        P_elec_act = res["P_elec_per_act_W"]

        # Check P_mech_motor = P_mech_screw / (eta_screw * eta_gear)
        expected_P_motor = P_mech_screw / (eta_screw * eta_gear)
        assert np.allclose(P_mech_motor, expected_P_motor, rtol=1e-6)

        # Check P_elec_act = P_mech_screw / eta_total
        expected_P_elec = P_mech_screw / eta_total
        assert np.allclose(P_elec_act, expected_P_elec, rtol=1e-6)


def test_electrical_energy_integration(scenario_runs):
    """Verify that cumulative energy matches the numerical trapezoidal integral of bus power."""
    for _name, res in scenario_runs.items():
        t = res["time_s"]
        P_bus = res["P_elec_total_bus_W"]
        E_cum = res["E_elec_cumulative_J"]

        trapezoid_integral = np.trapezoid(P_bus, t)
        final_energy = E_cum[-1]
        assert math.isclose(final_energy, trapezoid_integral, rel_tol=1e-3)


def test_scenario_sensitivity_hierarchy(scenario_runs):
    """Verify physical sensitivity ordering: Conservative requires higher static torque and higher energy than Optimistic."""
    c = scenario_runs["Conservative"]["summary"]
    n = scenario_runs["Nominal"]["summary"]
    o = scenario_runs["Optimistic"]["summary"]

    # Friction & Static Load Torque: Conservative > Nominal > Optimistic
    assert c["peak_screw_static_torque_Nm"] > n["peak_screw_static_torque_Nm"] > o["peak_screw_static_torque_Nm"]
    assert c["peak_motor_static_torque_Nm"] > n["peak_motor_static_torque_Nm"] > o["peak_motor_static_torque_Nm"]

    # Total Electrical Energy: Conservative > Nominal > Optimistic
    # (High friction + lower efficiency dictates higher total flight energy)
    assert c["total_energy_kJ"] > n["total_energy_kJ"] > o["total_energy_kJ"]
    assert c["total_energy_Wh"] > n["total_energy_Wh"] > o["total_energy_Wh"]


def test_speed_saturation_and_limit_enforcement():
    """Verify that commanding an excessive area rate triggers speed saturation and clamps velocity."""
    cfg = aps.get_predefined_scenarios()["Nominal"]
    t = np.linspace(0.0, 1.0, 100)

    # Command extreme slew rate: 0.100 m^2/s (far above physical 80 mm/s screw ceiling)
    target = pmc.AR0_PRIMARY * pmc.THROAT_AREA_M2 + 0.100 * t
    a_veh = np.full(100, 50.0)
    F_norm = np.full(100, 2000.0)

    res = aps.simulate_scenario_performance(
        cfg=cfg,
        t_arr=t,
        target_area_arr=target,
        vehicle_accel_arr=a_veh,
        gas_normal_force_per_petal_arr=F_norm,
    )

    # Speed saturation must trigger
    assert res["summary"]["speed_saturation_pct"] > 0.0

    # Linear velocity must be strictly clamped to cfg.max_linear_speed_m_s (0.080 m/s)
    assert np.all(res["velocity_s_m_s"] <= cfg.max_linear_speed_m_s + 1e-9)
    assert np.all(res["screw_rpm"] <= cfg.max_screw_speed_rpm + 1e-6)


def test_torque_saturation_under_excessive_acceleration():
    """Verify that commanding an unachievable acceleration triggers torque saturation."""
    cfg = aps.get_predefined_scenarios()["Conservative"]
    t = np.linspace(0.0, 0.5, 100)

    # Command sharp step target requiring infinite acceleration
    target = np.full(100, pmc.ARMAX_PRIMARY * pmc.THROAT_AREA_M2)
    a_veh = np.full(100, 140.0)  # 14g
    F_norm = np.full(100, 3500.0)

    res = aps.simulate_scenario_performance(
        cfg=cfg,
        t_arr=t,
        target_area_arr=target,
        vehicle_accel_arr=a_veh,
        gas_normal_force_per_petal_arr=F_norm,
    )

    # Torque saturation must be detected
    assert res["summary"]["torque_saturation_pct"] > 0.0

    # Acceleration must be clamped to cfg.max_linear_accel_m_s2
    assert np.all(np.abs(res["acceleration_s_m_s2"]) <= cfg.max_linear_accel_m_s2 + 1e-9)


def test_tracking_error_and_burnout_convergence(scenario_runs):
    """Verify that all scenarios reach ARmax before burnout and hold with low tracking error."""
    for _name, res in scenario_runs.items():
        sm = res["summary"]
        # All scenarios reach ARmax around t ~ 26s (well before 47.39s burnout)
        assert 24.0 < sm["time_to_reach_armax_s"] < 28.0
        # Mean tracking error over flight is small (< 0.50 AR units out of 75.0, < 0.7%)
        assert sm["mean_tracking_error_AR"] < 0.50
        # All scenarios achieve simulation PASS
        assert sm["verdict"] == "PASS"
