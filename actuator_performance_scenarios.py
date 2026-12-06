"""actuator_performance_scenarios.py

Authoritative, physically separated actuator performance model for the AR75
adaptive rocket nozzle simulation.

This module explicitly separates and quantifies:
1. Available Torque vs. Required Torque (strictly distinguishing screw-side vs. motor-side).
2. Rotational Speed (RPM and rad/s) across 16 mm lead ball screw and 15:1 planetary gearhead.
3. Mechanical Output Power vs. Electrical Input Power via an explicit efficiency chain.
4. Total Cumulative Electrical Energy (kJ and W*h) over the 47.39 s burn duration.
5. Dynamic Saturation (speed limit, torque/acceleration limit, and mechanical end-stops).
6. Three Configurable Illustrative Performance Scenarios:
   - CONSERVATIVE: High friction (mu=0.15), seal drag (120 N), derated motor (0.40 N*m),
     250 RPM screw limit, 0.80 m/s^2 accel limit, tau=0.100 s.
   - NOMINAL: Baseline friction (mu=0.05), seal drag (75 N), standard motor (0.55 N*m),
     300 RPM screw limit, 1.30 m/s^2 accel limit, tau=0.050 s.
   - OPTIMISTIC: Rolling friction (mu=0.01), seal drag (45 N), high-flux motor (0.70 N*m),
     360 RPM screw limit, 2.00 m/s^2 accel limit, tau=0.025 s.

Scope: SIMULATION-ONLY performance modeling. All hardware parameters are explicitly
classified as ASSUMED or CONFIGURABLE. No physical qualification is claimed.
"""

from __future__ import annotations
import math
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Tuple
import numpy as np


@dataclass
class ActuatorScenarioConfig:
    """Configurable parameter set for an actuator performance scenario."""
    name: str
    description: str

    # Mechanical friction & drag loads
    rail_friction_coeff: float      # mu_rail
    seal_friction_force_N: float    # F_seal
    overlap_seam_drag_N: float      # F_overlap
    petal_mass_kg: float            # m_petal (stiffened Ti-6Al-4V panel + liner)

    # Ball screw specifications (16 mm lead)
    ball_screw_lead_m: float        # p_b (m/rev)
    ball_screw_efficiency: float    # eta_screw
    max_screw_speed_rpm: float      # N_screw_max (catalog rating ceiling)

    # Planetary gearbox specifications (15:1 ratio)
    gearbox_ratio: float            # i_gear
    gearbox_efficiency: float       # eta_gear
    gearbox_continuous_torque_rating_Nm: float  # Output torque catalog ceiling

    # Servomotor specifications (Brushless DC)
    motor_continuous_torque_Nm: float   # T_motor_cont (at rotor shaft)
    motor_peak_torque_Nm: float         # T_motor_peak (at rotor shaft)
    motor_electrical_efficiency: float  # eta_motor
    drive_inverter_efficiency: float    # eta_inverter

    # Dynamics & control
    servo_lag_tau_s: float          # First-order time constant tau
    max_linear_accel_m_s2: float    # a_s_max (dictated by motor peak torque margin)
    avionics_power_baseline_W: float# Baseline sensor/avionics load
    bus_voltage_V: float            # Avionics/actuator DC bus voltage

    # Drive synchronization architecture (legacy distributed 3-motor vs RL10B-2 single-master belt)
    sync_drive_architecture: str = "distributed_three_motor"
    belt_efficiency: float = 1.0
    master_motor_count: int = 3
    screws_per_motor: int = 1

    @property
    def total_electromechanical_efficiency(self) -> float:
        """Full drivetrain efficiency from electrical bus to mechanical stroke."""
        return (
            self.ball_screw_efficiency
            * self.belt_efficiency
            * self.gearbox_efficiency
            * self.motor_electrical_efficiency
            * self.drive_inverter_efficiency
        )

    @property
    def max_linear_speed_m_s(self) -> float:
        """Maximum achievable linear stroke speed from ball-screw RPM ceiling."""
        return self.ball_screw_lead_m * (self.max_screw_speed_rpm / 60.0)

    @property
    def max_motor_speed_rpm(self) -> float:
        """Maximum motor rotor speed through gearhead."""
        return self.gearbox_ratio * self.max_screw_speed_rpm

    @property
    def max_motor_alpha_rad_s2(self) -> float:
        """Maximum motor rotor angular acceleration from linear acceleration ceiling."""
        return self.gearbox_ratio * (2.0 * math.pi * self.max_linear_accel_m_s2 / self.ball_screw_lead_m)


def get_predefined_scenarios() -> Dict[str, ActuatorScenarioConfig]:
    """Define the three authoritative illustrative performance scenarios."""
    return {
        "Conservative": ActuatorScenarioConfig(
            name="Conservative",
            description="Elevated guide rail friction, high seal preload, thermal-derated motor torque, tighter speed/accel limits, slower lag.",
            rail_friction_coeff=0.150,
            seal_friction_force_N=120.0,
            overlap_seam_drag_N=25.0,
            petal_mass_kg=1.500,
            ball_screw_lead_m=0.016,
            ball_screw_efficiency=0.800,
            max_screw_speed_rpm=250.0,
            gearbox_ratio=15.0,
            gearbox_efficiency=0.850,
            gearbox_continuous_torque_rating_Nm=5.500,
            motor_continuous_torque_Nm=0.400,
            motor_peak_torque_Nm=0.900,
            motor_electrical_efficiency=0.800,
            drive_inverter_efficiency=0.920,
            servo_lag_tau_s=0.100,
            max_linear_accel_m_s2=0.800,
            avionics_power_baseline_W=15.0,
            bus_voltage_V=48.0,
        ),
        "Nominal": ActuatorScenarioConfig(
            name="Nominal",
            description="Authoritative baseline flight hardware sizing: standard lubrication, baseline seal compression, Maxon catalog ratings.",
            rail_friction_coeff=0.050,
            seal_friction_force_N=75.0,
            overlap_seam_drag_N=12.0,
            petal_mass_kg=1.305,
            ball_screw_lead_m=0.016,
            ball_screw_efficiency=0.850,
            max_screw_speed_rpm=300.0,
            gearbox_ratio=15.0,
            gearbox_efficiency=0.900,
            gearbox_continuous_torque_rating_Nm=8.000,
            motor_continuous_torque_Nm=0.550,
            motor_peak_torque_Nm=1.200,
            motor_electrical_efficiency=0.850,
            drive_inverter_efficiency=0.950,
            servo_lag_tau_s=0.050,
            max_linear_accel_m_s2=1.300,
            avionics_power_baseline_W=15.0,
            bus_voltage_V=48.0,
        ),
        "Optimistic": ActuatorScenarioConfig(
            name="Optimistic",
            description="Precision recirculating ball rails, low-friction polymer seal lips, high-flux brushless servo, low lag.",
            rail_friction_coeff=0.010,
            seal_friction_force_N=45.0,
            overlap_seam_drag_N=5.0,
            petal_mass_kg=1.150,
            ball_screw_lead_m=0.016,
            ball_screw_efficiency=0.920,
            max_screw_speed_rpm=360.0,
            gearbox_ratio=15.0,
            gearbox_efficiency=0.930,
            gearbox_continuous_torque_rating_Nm=10.000,
            motor_continuous_torque_Nm=0.700,
            motor_peak_torque_Nm=1.500,
            motor_electrical_efficiency=0.880,
            drive_inverter_efficiency=0.960,
            servo_lag_tau_s=0.025,
            max_linear_accel_m_s2=2.000,
            avionics_power_baseline_W=15.0,
            bus_voltage_V=48.0,
        ),
    }


def get_rl10b2_scenario(mass_tier: str = "optimized_composite") -> ActuatorScenarioConfig:
    """Return the RL10B-2 single-master Kevlar synchronous belt actuator scenario config."""
    is_opt = str(mass_tier).strip().lower() in ("optimized_composite", "optimized_csic", "optimized")
    return ActuatorScenarioConfig(
        name="RL10B2_Master_Belt",
        description=(
            "RL10B-2 heritage single-master BLDC actuator driving 3 ball screws via "
            "a Kevlar HTD synchronous cogged belt (eta_belt=0.985, zero timing jitter)."
        ),
        rail_friction_coeff=0.003 if is_opt else 0.050,
        seal_friction_force_N=10.0 if is_opt else 75.0,
        overlap_seam_drag_N=15.0 if is_opt else 12.0,
        petal_mass_kg=0.417 if is_opt else 1.305,
        ball_screw_lead_m=0.020 if is_opt else 0.016,
        ball_screw_efficiency=0.900 if is_opt else 0.850,
        max_screw_speed_rpm=360.0 if is_opt else 300.0,
        gearbox_ratio=15.0,
        gearbox_efficiency=0.900,
        gearbox_continuous_torque_rating_Nm=18.0,
        motor_continuous_torque_Nm=1.350,
        motor_peak_torque_Nm=2.500,
        motor_electrical_efficiency=0.880 if is_opt else 0.850,
        drive_inverter_efficiency=0.960 if is_opt else 0.950,
        servo_lag_tau_s=0.020,
        max_linear_accel_m_s2=2.000,
        avionics_power_baseline_W=15.0,
        bus_voltage_V=48.0,
        sync_drive_architecture="rl10b2_master_belt",
        belt_efficiency=0.985,
        master_motor_count=1,
        screws_per_motor=3,
    )


def simulate_scenario_performance(
    cfg: ActuatorScenarioConfig,
    t_arr: np.ndarray,
    target_area_arr: np.ndarray,
    vehicle_accel_arr: np.ndarray,
    gas_normal_force_per_petal_arr: np.ndarray,
    At: float = 0.000800,
    AR0: float = 15.12533156965944,
    ARmax: float = 75.00000000000000,
    half_angle_deg: float = 15.000000,
) -> Dict[str, Any]:
    """Execute time-stepping simulation of actuator performance under an explicit scenario.

    Tracks:
    - Commanded vs. achieved Area Ratio AR(t).
    - Tracking error delta_AR(t).
    - Stroke s(t), velocity v_s(t), and acceleration a_s(t).
    - Screw-side torque: required vs available.
    - Motor-side torque: required vs available.
    - Rotational speed (screw RPM and motor RPM).
    - Mechanical power and electrical input power.
    - Cumulative electrical energy (kJ and W*h).
    - Saturation flags (speed, acceleration/torque, and stroke limits).
    """
    alpha_rad = math.radians(half_angle_deg)
    sin_alpha = math.sin(alpha_rad)
    cos_alpha = math.cos(alpha_rad)

    r_t = math.sqrt(At / math.pi)
    Ae0 = AR0 * At
    Aemax = ARmax * At
    r_e0 = math.sqrt(Ae0 / math.pi)
    r_emax = math.sqrt(Aemax / math.pi)
    delta_r_max = r_emax - r_e0
    s_max = delta_r_max / sin_alpha

    n = len(t_arr)
    t = np.asarray(t_arr, dtype=np.float64)
    target = np.asarray(target_area_arr, dtype=np.float64)
    a_veh = np.asarray(vehicle_accel_arr, dtype=np.float64)
    F_normal = np.asarray(gas_normal_force_per_petal_arr, dtype=np.float64)

    # State arrays
    actual_Ae = np.zeros(n, dtype=np.float64)
    actual_AR = np.zeros(n, dtype=np.float64)
    tracking_error_AR = np.zeros(n, dtype=np.float64)
    actual_s = np.zeros(n, dtype=np.float64)
    actual_z = np.zeros(n, dtype=np.float64)
    actual_vs = np.zeros(n, dtype=np.float64)
    actual_as = np.zeros(n, dtype=np.float64)

    # Drivetrain states
    screw_rpm = np.zeros(n, dtype=np.float64)
    motor_rpm = np.zeros(n, dtype=np.float64)
    motor_alpha = np.zeros(n, dtype=np.float64)

    # Torques (N*m)
    F_axial_req = np.zeros(n, dtype=np.float64)
    T_screw_static_arr = np.zeros(n, dtype=np.float64)
    T_screw_req = np.zeros(n, dtype=np.float64)
    T_screw_avail = np.zeros(n, dtype=np.float64)
    T_motor_static_arr = np.zeros(n, dtype=np.float64)
    T_motor_dyn_arr = np.zeros(n, dtype=np.float64)
    T_motor_req = np.zeros(n, dtype=np.float64)
    T_motor_avail = np.zeros(n, dtype=np.float64)

    # Power (W) and Energy (J)
    P_mech_screw_per_act = np.zeros(n, dtype=np.float64)
    P_mech_motor_per_act = np.zeros(n, dtype=np.float64)
    P_elec_per_act = np.zeros(n, dtype=np.float64)
    P_elec_total_bus = np.zeros(n, dtype=np.float64)
    I_bus_A = np.zeros(n, dtype=np.float64)
    E_elec_cumulative_J = np.zeros(n, dtype=np.float64)

    # Saturation flags
    speed_saturated = np.zeros(n, dtype=bool)
    torque_saturated = np.zeros(n, dtype=bool)
    endstop_saturated = np.zeros(n, dtype=bool)

    # Available torque ceilings
    sync_arch = str(getattr(cfg, "sync_drive_architecture", "distributed_three_motor")).strip().lower()
    is_rl10b2 = sync_arch in ("rl10b2_master_belt", "rl10b2_synchronous_belt", "master_belt")
    n_motors = max(int(getattr(cfg, "master_motor_count", 1 if is_rl10b2 else 3)), 1)
    n_screws = max(int(getattr(cfg, "screws_per_motor", 3 if is_rl10b2 else 1)), 1)
    belt_eff = float(getattr(cfg, "belt_efficiency", 0.985 if is_rl10b2 else 1.0))

    T_motor_cont = cfg.motor_continuous_torque_Nm
    T_motor_peak = cfg.motor_peak_torque_Nm
    # Available torque per screw stepped up through gearhead (and belt efficiency if coupled)
    T_screw_cont_avail = (T_motor_cont * cfg.gearbox_ratio * cfg.gearbox_efficiency * belt_eff) / float(n_screws)
    T_screw_peak_avail = (T_motor_peak * cfg.gearbox_ratio * cfg.gearbox_efficiency * belt_eff) / float(n_screws)

    # Initial condition
    actual_Ae[0] = Ae0
    actual_AR[0] = AR0
    actual_s[0] = 0.0
    actual_z[0] = 0.0
    actual_vs[0] = 0.0
    actual_as[0] = 0.0
    tracking_error_AR[0] = abs(target[0] / At - AR0)

    curr_s = 0.0
    curr_v = 0.0
    cum_energy = 0.0

    # Effective reflected rotor inertia (kg*m^2)
    J_rotor = 2.5e-5
    J_gear = 1.0e-5
    m_eff = cfg.petal_mass_kg + 0.35  # petal + carriage
    J_belt_pulleys = (4.0 * 1.2e-5) if is_rl10b2 else 0.0
    J_reflected_screw_total = (float(n_screws) * m_eff * (cfg.ball_screw_lead_m / (2.0 * math.pi)) ** 2) + J_belt_pulleys
    J_reflected_screw = J_reflected_screw_total / float(n_screws)
    J_eq_motor = J_rotor + J_gear + J_reflected_screw_total / ((cfg.gearbox_ratio ** 2) * cfg.gearbox_efficiency * max(belt_eff, 1e-6))

    time_to_reach_armax = None

    for i in range(1, n):
        dt = max(t[i] - t[i - 1], 1e-6)

        # 1. Target stroke
        target_Ae = min(max(target[i], Ae0), Aemax)
        r_target = math.sqrt(target_Ae / math.pi)
        target_s = (r_target - r_e0) / sin_alpha

        error_s = target_s - curr_s

        # 2. Desired velocity through lag filter
        if cfg.servo_lag_tau_s > 0.0:
            v_desired = error_s / cfg.servo_lag_tau_s
        else:
            v_desired = error_s / dt

        # 3. Speed saturation check
        v_clamped = min(max(v_desired, -cfg.max_linear_speed_m_s), cfg.max_linear_speed_m_s)
        if abs(v_desired) > cfg.max_linear_speed_m_s + 1e-9:
            speed_saturated[i] = True

        # 4. Desired acceleration
        desired_a = (v_clamped - curr_v) / dt

        # 5. Dynamic torque limit check
        # Compute axial load opposing motion:
        # F_axial = mu * F_normal + F_seal + F_overlap + m_petal * a_vehicle * cos(alpha)
        F_fric = cfg.rail_friction_coeff * F_normal[i]
        F_inert = cfg.petal_mass_kg * a_veh[i] * cos_alpha
        F_ax = F_fric + cfg.seal_friction_force_N + cfg.overlap_seam_drag_N + F_inert
        F_axial_req[i] = F_ax

        # Required quasi-static torque per screw: T_screw = F_ax * lead / (2*pi*eta_screw)
        T_screw_static = (F_ax * cfg.ball_screw_lead_m) / (2.0 * math.pi * cfg.ball_screw_efficiency)

        # Static motor shaft torque (n_screws combined through gearbox and belt efficiency)
        T_motor_static = (float(n_screws) * T_screw_static) / (cfg.gearbox_ratio * cfg.gearbox_efficiency * max(belt_eff, 1e-6))

        # Dynamic acceleration torque at motor rotor:
        # alpha_motor = i_gear * (2*pi*a / lead)
        alpha_m = cfg.gearbox_ratio * (2.0 * math.pi * desired_a / cfg.ball_screw_lead_m)
        T_motor_dyn = J_eq_motor * alpha_m

        T_motor_total = T_motor_static + T_motor_dyn

        # Clamp acceleration if total motor torque exceeds peak available torque
        if abs(T_motor_total) > T_motor_peak:
            torque_saturated[i] = True
            # Max allowable alpha from remaining torque margin
            avail_T_for_accel = T_motor_peak - T_motor_static
            max_alpha = avail_T_for_accel / max(J_eq_motor, 1e-9)
            max_a_from_torque = max_alpha * cfg.ball_screw_lead_m / (2.0 * math.pi * cfg.gearbox_ratio)
            allowed_a = max(min(desired_a, max_a_from_torque), -max_a_from_torque)
        else:
            allowed_a = desired_a

        # Enforce maximum linear acceleration limit
        a_clamped = min(max(allowed_a, -cfg.max_linear_accel_m_s2), cfg.max_linear_accel_m_s2)
        if abs(allowed_a) > cfg.max_linear_accel_m_s2 + 1e-9:
            torque_saturated[i] = True

        # 6. Integrated velocity and position
        new_v = curr_v + a_clamped * dt
        new_v = min(max(new_v, -cfg.max_linear_speed_m_s), cfg.max_linear_speed_m_s)
        new_s = curr_s + new_v * dt

        # 7. Mechanical end-stop clamping
        if new_s < 0.0:
            new_s = 0.0
            new_v = 0.0
            a_clamped = 0.0
            endstop_saturated[i] = True
        elif new_s > s_max:
            new_s = s_max
            new_v = 0.0
            a_clamped = 0.0
            endstop_saturated[i] = True

        curr_s = new_s
        curr_v = new_v

        actual_s[i] = curr_s
        actual_z[i] = curr_s * cos_alpha
        actual_vs[i] = curr_v
        actual_as[i] = a_clamped

        r_now = r_e0 + curr_s * sin_alpha
        Ae_now = math.pi * (r_now ** 2)
        actual_Ae[i] = Ae_now
        actual_AR[i] = Ae_now / At
        tracking_error_AR[i] = abs(target[i] / At - actual_AR[i])

        if time_to_reach_armax is None and actual_AR[i] >= (ARmax - 0.1):
            time_to_reach_armax = float(t[i])

        # 8. Drivetrain rotational speeds
        s_rpm = (curr_v / cfg.ball_screw_lead_m) * 60.0
        m_rpm = cfg.gearbox_ratio * s_rpm
        m_alpha = cfg.gearbox_ratio * (2.0 * math.pi * a_clamped / cfg.ball_screw_lead_m)

        screw_rpm[i] = s_rpm
        motor_rpm[i] = m_rpm
        motor_alpha[i] = m_alpha

        # 9. Torques
        T_screw_dyn = J_reflected_screw * (2.0 * math.pi * a_clamped / cfg.ball_screw_lead_m)
        T_screw_static_arr[i] = T_screw_static
        T_screw_req[i] = T_screw_static + T_screw_dyn
        T_screw_avail[i] = T_screw_peak_avail

        T_motor_dyn = J_eq_motor * m_alpha
        T_motor_static_arr[i] = T_motor_static
        T_motor_dyn_arr[i] = T_motor_dyn
        T_motor_req[i] = T_motor_static + T_motor_dyn
        T_motor_avail[i] = T_motor_peak

        # 10. Power and Electrical Energy
        # Mechanical power per driven screw: P_screw = F_axial * v
        P_mech_screw = F_ax * abs(curr_v)
        P_mech_screw_per_act[i] = P_mech_screw

        # Mechanical power at each motor shaft (n_screws coupled through belt & gearbox):
        P_mech_motor = (float(n_screws) * P_mech_screw) / (cfg.ball_screw_efficiency * max(belt_eff, 1e-6) * cfg.gearbox_efficiency)
        P_mech_motor_per_act[i] = P_mech_motor

        # Electrical power per actuator:
        P_elec_act = P_mech_motor / (cfg.motor_electrical_efficiency * cfg.drive_inverter_efficiency)
        P_elec_per_act[i] = P_elec_act

        # n_motors Actuators (3 distributed or 1 RL10B-2 master) + avionics on the DC bus:
        P_bus = float(n_motors) * P_elec_act + cfg.avionics_power_baseline_W
        P_elec_total_bus[i] = P_bus
        I_bus_A[i] = P_bus / cfg.bus_voltage_V

        # Cumulative electrical energy: int P dt
        cum_energy += P_bus * dt
        E_elec_cumulative_J[i] = cum_energy

    # Summary metrics
    peak_screw_torque = float(np.max(np.abs(T_screw_req)))
    peak_screw_static = float(np.max(np.abs(T_screw_static_arr)))
    peak_motor_torque = float(np.max(np.abs(T_motor_req)))
    peak_motor_static = float(np.max(np.abs(T_motor_static_arr)))
    peak_screw_speed_rpm = float(np.max(np.abs(screw_rpm)))
    peak_motor_speed_rpm = float(np.max(np.abs(motor_rpm)))
    peak_mech_power_W = float(np.max(P_mech_screw_per_act))
    peak_bus_power_W = float(np.max(P_elec_total_bus))
    peak_bus_current_A = float(np.max(I_bus_A))
    total_energy_kJ = float(cum_energy / 1000.0)
    total_energy_Wh = float(cum_energy / 3600.0)
    mean_tracking_error_AR = float(np.mean(tracking_error_AR))
    max_tracking_error_AR = float(np.max(tracking_error_AR))

    screw_torque_margin = T_screw_peak_avail / max(peak_screw_torque, 1e-6)
    motor_torque_margin = T_motor_peak / max(peak_motor_torque, 1e-6)
    screw_speed_margin = cfg.max_screw_speed_rpm / max(peak_screw_speed_rpm, 1e-6)

    return {
        "scenario_name": cfg.name,
        "config": asdict(cfg),
        "time_s": t,
        "target_AR": target / At,
        "actual_AR": actual_AR,
        "tracking_error_AR": tracking_error_AR,
        "mean_tracking_error_AR": mean_tracking_error_AR,
        "max_tracking_error_AR": max_tracking_error_AR,
        "time_to_reach_armax_s": time_to_reach_armax if time_to_reach_armax else float("nan"),
        "slant_stroke_s_m": actual_s,
        "axial_stroke_z_m": actual_z,
        "velocity_s_m_s": actual_vs,
        "acceleration_s_m_s2": actual_as,
        "screw_rpm": screw_rpm,
        "motor_rpm": motor_rpm,
        "motor_alpha_rad_s2": motor_alpha,
        "F_axial_req_N": F_axial_req,
        "T_screw_static_Nm": T_screw_static_arr,
        "T_screw_req_Nm": T_screw_req,
        "T_screw_avail_Nm": T_screw_avail,
        "T_motor_static_Nm": T_motor_static_arr,
        "T_motor_req_Nm": T_motor_req,
        "T_motor_avail_Nm": T_motor_avail,
        "P_mech_screw_per_act_W": P_mech_screw_per_act,
        "P_mech_motor_per_act_W": P_mech_motor_per_act,
        "P_elec_per_act_W": P_elec_per_act,
        "P_elec_total_bus_W": P_elec_total_bus,
        "I_bus_A": I_bus_A,
        "E_elec_cumulative_J": E_elec_cumulative_J,
        "summary": {
            "peak_screw_torque_req_Nm": peak_screw_torque,
            "peak_screw_static_torque_Nm": peak_screw_static,
            "peak_motor_torque_req_Nm": peak_motor_torque,
            "peak_motor_static_torque_Nm": peak_motor_static,
            "screw_torque_margin": screw_torque_margin,
            "motor_torque_margin": motor_torque_margin,
            "peak_screw_speed_rpm": peak_screw_speed_rpm,
            "peak_motor_speed_rpm": peak_motor_speed_rpm,
            "screw_speed_margin": screw_speed_margin,
            "peak_mech_power_W": peak_mech_power_W,
            "peak_bus_power_W": peak_bus_power_W,
            "peak_bus_current_A": peak_bus_current_A,
            "total_energy_kJ": total_energy_kJ,
            "total_energy_Wh": total_energy_Wh,
            "time_to_reach_armax_s": time_to_reach_armax,
            "mean_tracking_error_AR": mean_tracking_error_AR,
            "max_tracking_error_AR": max_tracking_error_AR,
            "speed_saturation_pct": float(np.mean(speed_saturated) * 100.0),
            "torque_saturation_pct": float(np.mean(torque_saturated) * 100.0),
            "verdict": "PASS" if screw_torque_margin >= 1.0 and screw_speed_margin >= 1.0 else "FAIL",
        }
    }
