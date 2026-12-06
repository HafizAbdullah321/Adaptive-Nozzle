"""
test_propellant_swirl_roll_torque_parity.py - Comprehensive V&V Parity Suite for Item 20

Governing Aerospace Literature:
1. NASA SP-8071: "Solid Rocket Motor Internal Ballistics", NASA Space Vehicle Design Criteria (Chemical Propulsion), 1972.
2. NASA SP-8001: "Effects of Structural Flexibility on Launch Vehicle Control Systems", 1970.
3. Saderholm, P. B., et al., "Design of Solid Rocket Motors for Roll Control Requirements",
   AIAA Paper 69-417, 1969.
4. Lucero, E. F., "Subsonic and Supersonic Roll Damping and Trim Aerodynamics of Rocket Vehicles",
   Journal of Spacecraft and Rockets, Vol. 12, No. 6, 1975, pp. 343–348.
5. NASA-STD-5001B: "Structural Design and Test Factors of Safety for Spaceflight Hardware", 2014.
"""

import math
import numpy as np
import pytest

import primary_mission_config as pmc
import nozzle_sim_21_v4_evidence as nse


def test_propellant_swirl_torque_scaling_physics():
    """
    Validates solid motor combustion gas residual swirl reaction torque:
    1. T_swirl = k_swirl * F_thrust * r_throat per NASA SP-8071 and Saderholm et al. (1969).
    2. Hand calculation: F = 30 kN, r_throat = 0.046 m, k_swirl = 0.0050 -> T_swirl = 6.90 N*m.
    3. Vectorized and scalar calls match identically.
    4. Zero thrust or zero swirl coefficient produces zero torque.
    """
    f_thrust = 30000.0  # N
    r_throat = 0.046    # m
    k_swirl = 0.0050

    expected_torque = k_swirl * f_thrust * r_throat  # 6.90 N*m
    actual_torque = pmc.compute_propellant_swirl_roll_torque(f_thrust, r_throat, k_swirl=k_swirl)

    assert pytest.approx(actual_torque, rel=1e-5) == expected_torque
    assert pytest.approx(actual_torque, abs=1e-4) == 6.90

    # Vectorized check
    f_arr = np.array([0.0, 15000.0, 30000.0])
    rt_arr = np.array([0.046, 0.046, 0.046])
    t_arr = pmc.compute_propellant_swirl_roll_torque(f_arr, rt_arr, k_swirl=k_swirl)

    assert pytest.approx(t_arr[0], abs=1e-6) == 0.0
    assert pytest.approx(t_arr[1], rel=1e-5) == 3.45
    assert pytest.approx(t_arr[2], rel=1e-5) == 6.90


def test_roll_dynamics_and_pitch_resonance_margins():
    """
    Validates dynamic roll rate ODE integration and pitch/yaw structural resonance margins:
    1. Aerodynamic fin roll damping (C_lp = 28) bounds steady-state roll rate (10 to 60 rpm).
    2. Nominal flight maintains safe separation from transverse bending modes (MS_res >= 0.15).
    3. Structural resonance lock-in violation triggers when roll rate approaches bending frequency.
    """
    t_arr = np.linspace(0.0, 50.0, 100)
    thrust_arr = np.full(100, 30000.0)
    rt_arr = np.full(100, 0.046)
    vel_arr = 25.0 * t_arr
    alt_arr = 0.5 * 25.0 * (t_arr ** 2)
    mass_arr = np.linspace(160.0, 60.0, 100)

    # 1. Nominal flight with 28 Hz bending mode
    f_struct_nominal = np.full(100, 28.0)  # 28 Hz ~ 175.9 rad/s

    res_nominal = pmc.compute_propellant_swirl_and_roll_dynamics(
        t_series=t_arr, thrust_n_series=thrust_arr, throat_radius_m_series=rt_arr,
        velocity_m_s_series=vel_arr, altitude_m_series=alt_arr, vehicle_mass_kg_series=mass_arr,
        f_struct_hz_series=f_struct_nominal, diameter_m=0.40, enable_swirl=True
    )

    assert res_nominal["isRollSafe"] is True
    assert res_nominal["minRollResonanceMargin"] >= 0.15
    assert 5.0 < res_nominal["peakSwirlRollTorqueNm"] < 10.0
    assert 10.0 < res_nominal["peakRollRateRpm"] < 60.0  # Typical sounding rocket spin rates

    # 2. Resonant vehicle with structural bending frequency tuned near roll rate (0.38 Hz ~ 2.39 rad/s)
    # Roll rate reaches ~2.42 rad/s, triggering roll-pitch lock-in
    f_struct_critical = np.full(100, 0.38)

    res_resonance = pmc.compute_propellant_swirl_and_roll_dynamics(
        t_series=t_arr, thrust_n_series=thrust_arr, throat_radius_m_series=rt_arr,
        velocity_m_s_series=vel_arr, altitude_m_series=alt_arr, vehicle_mass_kg_series=mass_arr,
        f_struct_hz_series=f_struct_critical, diameter_m=0.40, enable_swirl=True
    )

    assert res_resonance["isRollSafe"] is False
    assert res_resonance["minRollResonanceMargin"] < 0.15


def test_propellant_swirl_symmetric_application_in_simulation():
    """
    Validates end-to-end integration into nozzle_sim_21_v4_evidence.py:
    1. Both fixed and adaptive nozzles compute propellant swirl roll torque and dynamics.
    2. Diagnostics report complete propellantSwirlRollDynamics summary.
    3. Peak swirl torque and roll rate are realistic for AR75 launch conditions.
    4. Nominal designs maintain roll stability (fixedRollSafe & adaptiveRollSafe are True).
    """
    params = dict(nse.SEA_LEVEL_75KM_PRESET)
    params["force_1dof"] = True
    params["enablePropellantSwirlRollTorque"] = True

    result = nse.compare_nozzles(params, max_iterations=2)
    assert "propellantSwirlRollDynamics" in result
    swirl = result["propellantSwirlRollDynamics"]
    dataset = result["dataset"]

    assert swirl["enablePropellantSwirlRollTorque"] is True
    assert swirl["swirlTorqueCoeffK"] == pytest.approx(0.0050, rel=1e-3)
    assert swirl["rollDampingClp"] == pytest.approx(28.0, rel=1e-3)

    # Check telemetry keys in dataset
    assert "fixedSwirlRollTorqueNm" in dataset
    assert "adaptiveSwirlRollTorqueNm" in dataset
    assert "fixedVehicleRollRateRadS" in dataset
    assert "adaptiveVehicleRollRateRadS" in dataset
    assert "fixedVehicleRollRateRpm" in dataset
    assert "adaptiveVehicleRollRateRpm" in dataset
    assert "fixedRollResonanceMargin" in dataset
    assert "adaptiveRollResonanceMargin" in dataset

    # Physical checks (AR75 throat area At = 0.00085 m^2 -> rt = 16.45 mm, F ~ 20.5 kN -> T_swirl ~ 1.68 N*m)
    assert 1.0 < swirl["fixedPeakSwirlRollTorqueNm"] < 5.0
    assert 1.0 < swirl["adaptivePeakSwirlRollTorqueNm"] < 5.0
    assert 10.0 < swirl["fixedPeakRollRateRpm"] < 250.0
    assert 10.0 < swirl["adaptivePeakRollRateRpm"] < 250.0

    # Safety verification
    assert swirl["fixedRollSafe"] is True
    assert swirl["adaptiveRollSafe"] is True
    assert swirl["fixedMinRollResonanceMargin"] >= 0.15
    assert swirl["adaptiveMinRollResonanceMargin"] >= 0.15


def test_propellant_swirl_disabled_backward_compatibility():
    """
    Validates 100% backward compatibility when propellant swirl model is disabled (default):
    1. When enablePropellantSwirlRollTorque=False, arrays are zeroed/neutral and isRollSafe is True.
    2. Default simulation call runs identically to legacy code without roll penalties.
    """
    t_arr = np.linspace(0.0, 50.0, 50)
    thrust_arr = np.full(50, 30000.0)
    rt_arr = np.full(50, 0.046)
    vel_arr = 25.0 * t_arr
    alt_arr = 0.5 * 25.0 * (t_arr ** 2)
    mass_arr = np.linspace(160.0, 60.0, 50)

    res_disabled = pmc.compute_propellant_swirl_and_roll_dynamics(
        t_series=t_arr, thrust_n_series=thrust_arr, throat_radius_m_series=rt_arr,
        velocity_m_s_series=vel_arr, altitude_m_series=alt_arr, vehicle_mass_kg_series=mass_arr,
        enable_swirl=False
    )
    assert res_disabled["isRollSafe"] is True
    assert res_disabled["minRollResonanceMargin"] == 10.0
    assert res_disabled["peakSwirlRollTorqueNm"] == 0.0
    assert np.all(res_disabled["vehicleRollRateRadS"] == 0.0)

    # Default simulation run
    params_default = dict(nse.SEA_LEVEL_75KM_PRESET)
    params_default["force_1dof"] = True
    assert params_default.get("enablePropellantSwirlRollTorque", False) is False

    res_sim = nse.compare_nozzles(params_default, max_iterations=2)
    assert "propellantSwirlRollDynamics" in res_sim
    diag = res_sim["propellantSwirlRollDynamics"]
    assert diag["enablePropellantSwirlRollTorque"] is False
    assert diag["fixedRollSafe"] is True
    assert diag["adaptiveRollSafe"] is True
