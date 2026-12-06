"""
maxq_protection_controller.py

Simulation-based Max-Q protection controller for the AR75 sliding-petal adaptive rocket nozzle.

IMPORTANT:
This is strictly a simulation engineering project. Do not introduce physical sensor hardware,
flight computers, or real launch procedures.

Tasks & Architecture:
1. Dynamic Pressure: q(t) = 0.5 * rho(z(t)) * v(t)^2, with atmospheric density rho(z) derived
   from the USSA-1976 atmospheric table and local ambient pressure.
2. Configurable Max-Q threshold with hysteresis (q_threshold and q_recovery = (1 - h) * q_threshold).
3. Discrete 3-state controller:
   - State 0 (UNPROTECTED_EXPANDING): Normal optimal pressure matching expansion.
   - State 1 (MAXQ_EXPANSION_PAUSED): Dynamic pressure q >= q_threshold; expansion is paused at the current area.
   - State 2 (POST_MAXQ_RECOVERED): Dynamic pressure drops below q_recovery; expansion resumes towards ARmax=75.
4. Hysteresis prevents chatter and rapid switching during turbulence or pressure fluctuations.
5. Actuator compliance: Commanded target is processed through the simulated ball-screw actuator limits
   (max speed 80 mm/s, max acceleration 1.30 m/s^2, stroke in [0, 294.17 mm]).
6. Evaluates three scenarios:
   - Max-Q Protection Disabled.
   - Max-Q Protection Enabled (Nominal: 180.0 kPa threshold, 162.0 kPa recovery).
   - Max-Q Protection Enabled (Conservative: 130.0 kPa threshold, 110.5 kPa recovery).
7. Outputs full trajectory metrics: peak dynamic pressure, time spent near Max-Q, activation/recovery timestamps,
   nozzle expansion schedule, impulse, burnout state, and apogee.
"""

from __future__ import annotations
import math
import os
import json
from dataclasses import dataclass, field
from typing import Dict, Any, List, Tuple, Optional
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# -----------------------------------------------------------------------------
# 1. CONTROLLER CONFIGURATION DATACLASS
# -----------------------------------------------------------------------------

@dataclass
class MaxQControllerConfig:
    """Configuration parameters for the Max-Q protection controller."""
    name: str = "Nominal Max-Q Protection"
    enabled: bool = True
    q_threshold_pa: float = 180_000.0       # Upper activation threshold (Pa)
    hysteresis_ratio: float = 0.10          # Hysteresis band fraction (10%)
    classification: str = "ASSUMED SIMULATION CONSTRAINT (ILLUSTRATIVE)"
    notes: str = "Illustrative simulation threshold to protect sliding petals from peak aerothermal loads."
    max_linear_velocity_m_s: float = 0.080  # 80 mm/s actuator linear stroke ceiling (300 RPM)
    max_linear_accel_m_s2: float = 1.300    # 1.30 m/s^2 maximum actuator acceleration
    servo_lag_tau_s: float = 0.050          # 50 ms first-order closed-loop lag
    throat_area_m2: float = 0.000800        # 20 mm throat radius
    ar0: float = 15.12533156965944          # Initial expansion ratio
    ar_max: float = 75.00000000000000       # Maximum expansion ratio
    half_angle_deg: float = 15.0000         # Petal conical half-angle

    @property
    def q_recovery_pa(self) -> float:
        """Lower recovery threshold incorporating hysteresis."""
        return self.q_threshold_pa * (1.0 - self.hysteresis_ratio)


def get_predefined_maxq_scenarios() -> Dict[str, MaxQControllerConfig]:
    """Define the three authoritative test scenarios."""
    return {
        "Disabled": MaxQControllerConfig(
            name="Disabled",
            enabled=False,
            q_threshold_pa=float("inf"),
            hysteresis_ratio=0.0,
            notes="Max-Q protection disabled. Nozzle expands unconstrained by dynamic pressure."
        ),
        "Nominal": MaxQControllerConfig(
            name="Nominal",
            enabled=True,
            q_threshold_pa=180_000.0,
            hysteresis_ratio=0.10,
            notes="Nominal protection: engages at 180 kPa (~78% peak q), recovers at 162 kPa."
        ),
        "Conservative": MaxQControllerConfig(
            name="Conservative",
            enabled=True,
            q_threshold_pa=130_000.0,
            hysteresis_ratio=0.15,
            notes="Conservative protection: engages early at 130 kPa (~56% peak q), recovers at 110.5 kPa."
        )
    }

# -----------------------------------------------------------------------------
# 2. CONTROLLER CORE IMPLEMENTATION WITH HYSTERESIS
# -----------------------------------------------------------------------------

class MaxQProtectionController:
    """Discrete state Max-Q protection controller with hysteresis and actuator limits."""

    STATE_UNPROTECTED = 0   # Normal optimal expansion
    STATE_HOLDING = 1       # Expansion paused at current area
    STATE_RECOVERED = 2     # Expansion resumed post-Max-Q

    def __init__(self, config: MaxQControllerConfig):
        self.config = config
        self.reset()

    def reset(self):
        self.state = self.STATE_UNPROTECTED
        self.t_engage: Optional[float] = None
        self.t_recover: Optional[float] = None
        self.q_at_engage: Optional[float] = None
        self.area_at_engage: Optional[float] = None
        self.max_q_observed = 0.0
        self.t_max_q_observed = 0.0

    def evaluate_profile(
        self,
        t_arr: np.ndarray,
        q_arr: np.ndarray,
        ideal_area_arr: np.ndarray,
        ae0: float,
        amax: float
    ) -> Dict[str, Any]:
        """Process time-history arrays through the controller logic with hysteresis

        and enforce actuator speed/acceleration limits.
        """
        self.reset()
        n = len(t_arr)
        target_area = np.zeros(n, dtype=np.float64)
        controller_states = np.zeros(n, dtype=np.int32)
        protection_active_flags = np.zeros(n, dtype=bool)

        # 1. Identify global peak dynamic pressure to distinguish ascending vs descending flight
        self.max_q_observed = float(np.max(q_arr))
        idx_peak = int(np.argmax(q_arr))
        self.t_max_q_observed = float(t_arr[idx_peak])

        if not self.config.enabled:
            # Protection disabled: pass ideal area directly clamped to physical envelope
            target_area = np.clip(ideal_area_arr, ae0, amax)
            # Evaluate actuator dynamics
            act_res = self._apply_actuator_limits(t_arr, target_area, ae0, amax)
            return {
                "config": self.config,
                "target_area": target_area,
                "achieved_area": act_res["achieved_area"],
                "stroke_m": act_res["stroke_m"],
                "stroke_velocity_m_s": act_res["stroke_velocity_m_s"],
                "stroke_accel_m_s2": act_res["stroke_accel_m_s2"],
                "area_rate_m2_s": act_res["area_rate_m2_s"],
                "controller_states": controller_states,
                "protection_active": protection_active_flags,
                "t_engage": None,
                "t_recover": None,
                "q_at_engage": None,
                "area_at_engage": None,
                "max_q_pa": self.max_q_observed,
                "t_max_q_s": self.t_max_q_observed,
                "speed_saturated_pct": act_res["speed_saturated_pct"],
                "accel_saturated_pct": act_res["accel_saturated_pct"]
            }

        q_thresh = self.config.q_threshold_pa
        q_recov = self.config.q_recovery_pa
        held_area = ae0
        a_clamped = np.clip(ideal_area_arr, ae0, amax)

        for i in range(n):
            t_curr = float(t_arr[i])
            q_curr = float(q_arr[i])
            a_ideal = float(a_clamped[i])

            if self.state == self.STATE_UNPROTECTED:
                if q_curr >= q_thresh:
                    # Trip into protection holding state!
                    self.state = self.STATE_HOLDING
                    self.t_engage = t_curr
                    self.q_at_engage = q_curr
                    # Hold at the area reached immediately prior to entering protection
                    held_area = float(target_area[i - 1]) if i > 0 else ae0
                    held_area = max(held_area, ae0)
                    self.area_at_engage = held_area
                    target_area[i] = min(a_ideal, held_area)
                    protection_active_flags[i] = True
                else:
                    # Normal unconstrained expansion
                    target_area[i] = a_ideal
                    protection_active_flags[i] = False

            elif self.state == self.STATE_HOLDING:
                # Check recovery condition with hysteresis:
                # Must drop below q_recov AND must be on the descending side (post Max-Q)
                if q_curr <= q_recov and t_curr >= self.t_max_q_observed:
                    self.state = self.STATE_RECOVERED
                    self.t_recover = t_curr
                    target_area[i] = a_ideal
                    protection_active_flags[i] = False
                else:
                    # Expansion is paused: area cannot exceed held_area (contraction is safe)
                    target_area[i] = min(a_ideal, held_area)
                    protection_active_flags[i] = True

            elif self.state == self.STATE_RECOVERED:
                # Post-Max-Q recovery: expansion resumes toward ARmax
                target_area[i] = a_ideal
                protection_active_flags[i] = False

            controller_states[i] = self.state

        # Clamp target area to physical nozzle envelope [Ae0, Amax]
        target_area = np.clip(target_area, ae0, amax)

        # 2. Enforce actuator speed and acceleration limits
        act_res = self._apply_actuator_limits(t_arr, target_area, ae0, amax)

        return {
            "config": self.config,
            "target_area": target_area,
            "achieved_area": act_res["achieved_area"],
            "stroke_m": act_res["stroke_m"],
            "stroke_velocity_m_s": act_res["stroke_velocity_m_s"],
            "stroke_accel_m_s2": act_res["stroke_accel_m_s2"],
            "area_rate_m2_s": act_res["area_rate_m2_s"],
            "controller_states": controller_states,
            "protection_active": protection_active_flags,
            "t_engage": self.t_engage,
            "t_recover": self.t_recover,
            "q_at_engage": self.q_at_engage,
            "area_at_engage": self.area_at_engage,
            "max_q_pa": self.max_q_observed,
            "t_max_q_s": self.t_max_q_observed,
            "speed_saturated_pct": act_res["speed_saturated_pct"],
            "accel_saturated_pct": act_res["accel_saturated_pct"]
        }

    def _apply_actuator_limits(
        self,
        t_arr: np.ndarray,
        target_area_arr: np.ndarray,
        ae0: float,
        amax: float
    ) -> Dict[str, Any]:
        """Convert target area to petal stroke, apply first-order servo lag,

        clamp to max velocity (80 mm/s) and max acceleration (1.30 m/s^2),
        and enforce mechanical end stops [0, 294.17 mm].
        """
        n = len(t_arr)
        alpha = math.radians(self.config.half_angle_deg)
        At = self.config.throat_area_m2
        sin_alpha = math.sin(alpha)

        # Analytical stroke conversion: r_e(A) = sqrt(A / pi), s(A) = (r_e - r_e0) / sin(alpha)
        r_e0 = math.sqrt(ae0 / math.pi)
        r_emax = math.sqrt(amax / math.pi)
        max_stroke_m = (r_emax - r_e0) / sin_alpha

        def area_to_stroke(a_val: float) -> float:
            r = math.sqrt(max(a_val, 1e-9) / math.pi)
            return max(0.0, min(max_stroke_m, (r - r_e0) / sin_alpha))

        def stroke_to_area(s_val: float) -> float:
            r = r_e0 + s_val * sin_alpha
            return math.pi * r * r

        target_stroke = np.array([area_to_stroke(a) for a in target_area_arr])

        achieved_stroke = np.zeros(n, dtype=np.float64)
        stroke_velocity = np.zeros(n, dtype=np.float64)
        stroke_accel = np.zeros(n, dtype=np.float64)

        achieved_stroke[0] = target_stroke[0]
        stroke_velocity[0] = 0.0
        stroke_accel[0] = 0.0

        v_max = self.config.max_linear_velocity_m_s
        a_max = self.config.max_linear_accel_m_s2
        tau = max(self.config.servo_lag_tau_s, 1e-4)

        speed_sat_count = 0
        accel_sat_count = 0

        for i in range(1, n):
            dt = max(t_arr[i] - t_arr[i - 1], 1e-6)
            s_cmd = target_stroke[i]
            s_prev = achieved_stroke[i - 1]
            v_prev = stroke_velocity[i - 1]

            # Desired velocity to reach target stroke over lag tau
            v_desired = (s_cmd - s_prev) / tau

            # Desired acceleration
            a_desired = (v_desired - v_prev) / dt

            # Clamp acceleration
            if abs(a_desired) > a_max:
                accel_sat_count += 1
                a_actual = math.copysign(a_max, a_desired)
            else:
                a_actual = a_desired

            # Integrate velocity
            v_new = v_prev + a_actual * dt

            # Clamp velocity
            if abs(v_new) > v_max:
                speed_sat_count += 1
                v_actual = math.copysign(v_max, v_new)
            else:
                v_actual = v_new

            # Integrate stroke
            s_new = s_prev + v_actual * dt

            # Clamp to physical stops [0, max_stroke]
            s_new = max(0.0, min(max_stroke_m, s_new))

            achieved_stroke[i] = s_new
            stroke_velocity[i] = (s_new - s_prev) / dt
            stroke_accel[i] = (stroke_velocity[i] - v_prev) / dt

        achieved_area = np.array([stroke_to_area(s) for s in achieved_stroke])
        area_rate = np.gradient(achieved_area, t_arr)

        return {
            "achieved_area": achieved_area,
            "stroke_m": achieved_stroke,
            "stroke_velocity_m_s": stroke_velocity,
            "stroke_accel_m_s2": stroke_accel,
            "area_rate_m2_s": area_rate,
            "speed_saturated_pct": 100.0 * speed_sat_count / max(n - 1, 1),
            "accel_saturated_pct": 100.0 * accel_sat_count / max(n - 1, 1)
        }

# -----------------------------------------------------------------------------
# 3. TRAJECTORY SIMULATION INTEGRATION FUNCTION
# -----------------------------------------------------------------------------

def evaluate_maxq_protection_profile(
    t_thrust: np.ndarray,
    q_guess: np.ndarray,
    ideal_area: np.ndarray,
    ae0: float,
    amax: float,
    params: dict
) -> Dict[str, Any]:
    """Interface function called during Picard convergence loop when

    params['useMaxQProtectionController'] is True.
    """
    config_dict = params.get("maxQControllerConfig", None)
    if hasattr(config_dict, "q_threshold_pa") and hasattr(config_dict, "enabled"):
        cfg = config_dict
    elif isinstance(config_dict, dict):
        cfg = MaxQControllerConfig(**config_dict)
    else:
        # Default nominal protection
        cfg = MaxQControllerConfig()

    controller = MaxQProtectionController(cfg)
    return controller.evaluate_profile(t_thrust, q_guess, ideal_area, ae0, amax)

# Alias for simulator interface
maxq_protection_interface = evaluate_maxq_protection_profile

# -----------------------------------------------------------------------------
# 4. THREE-SCENARIO SIMULATION RUNNER & COMPARISON
# -----------------------------------------------------------------------------

def run_maxq_protection_scenarios(force_1dof: bool = True) -> Dict[str, Any]:
    """Execute full flight simulations for the three scenarios:

    1. Disabled: Max-Q protection disabled (baseline unconstrained expansion).
    2. Nominal: Max-Q protection active at 180.0 kPa threshold (10% hysteresis).
    3. Conservative: Max-Q protection active at 130.0 kPa threshold (15% hysteresis).
    """
    import nozzle_sim_21_v4_evidence as ns

    with open((os.path.join(HERE, "stage_sep_mission_provenance.json") if os.path.exists(os.path.join(HERE, "stage_sep_mission_provenance.json")) else os.path.join(HERE, "outputs", "reports", "stage_sep_mission_provenance.json"))) as f:
        prov = json.load(f)
    base_params = dict(prov["params"])
    base_params["dryMass"] = 60.000
    base_params["actuatorMass"] = 13.392   # Reconciled nominal mechanism mass
    base_params["AR0"] = 15.12533156965944
    base_params["ARmax"] = 75.00000000000000

    scenarios = get_predefined_maxq_scenarios()
    scenario_outputs = {}

    for s_name, s_cfg in scenarios.items():
        print(f"\n==================================================")
        print(f"  RUNNING SCENARIO: {s_name.upper()} (Threshold: {s_cfg.q_threshold_pa / 1e3:.1f} kPa)")
        print(f"==================================================")

        p = dict(base_params)
        p["useMaxQProtectionController"] = True
        p["maxQControllerConfig"] = s_cfg
        p["enableMaxQGate"] = False   # Disable old smootherstep gate to use the new protection controller

        # Run full mission simulation
        sim_res = ns.compare_nozzles(p, max_iterations=2, force_1dof=force_1dof)

        # Extract flight and burn datasets
        flight = sim_res["adaptive"]["flight"]
        ds = sim_res["dataset"]
        t_arr = np.array(ds["time"])
        q_arr = np.array(ds["adaptiveDynamicPressure"])
        p_arr = np.array(ds["atmosphericPressureBurn"])
        t_burn = float(t_arr[-1])

        # Burnout state from flight trajectory at t_burn
        idx_bo = int(np.argmin(np.abs(np.array(flight["t"]) - t_burn)))
        v_bo = float(flight["velocity"][idx_bo])
        z_bo = float(flight["altitude"][idx_bo])
        apogee_m = float(sim_res["adaptive"]["apogee"])
        impulse_Ns = float(sim_res["impulseAdaptive"])
        propellant_mass_kg = 243.1487
        isp_s = impulse_Ns / (propellant_mass_kg * 9.80665)

        # Run standalone controller on this converged profile to extract detailed state tracking
        At = float(p["At"])
        Ae0 = float(p["AR0"]) * At
        Amax = float(p["ARmax"]) * At
        gamma = float(p.get("gamma", 1.2))
        ideal_area_arr = np.array(ds["adaptiveLawCommandExitArea"])

        ctrl = MaxQProtectionController(s_cfg)
        ctrl_eval = ctrl.evaluate_profile(t_arr, q_arr, ideal_area_arr, Ae0, Amax)

        # Compute area ratio arrays directly from flight dataset
        target_ar = np.array(ds["adaptiveTargetExitArea"]) / At
        achieved_ar = np.array(ds["adaptiveAreaRatio"])
        ideal_ar = np.array(ds["adaptiveLawCommandAreaRatio"])
        tracking_error_ar = np.abs(target_ar - achieved_ar)
        mean_tracking_error = float(np.mean(tracking_error_ar))
        max_tracking_error = float(np.max(tracking_error_ar))

        # Peak dynamic pressure and time near max-Q
        q_max = float(np.max(q_arr))
        idx_qmax = int(np.argmax(q_arr))
        t_qmax = float(t_arr[idx_qmax])
        # Time spent within 90% of max-Q
        near_maxq_mask = q_arr >= (0.90 * q_max)
        t_near_maxq = float(np.sum(near_maxq_mask) * (t_arr[1] - t_arr[0]))

        # Protection interval
        t_eng = ctrl_eval["t_engage"]
        t_rec = ctrl_eval["t_recover"]
        protect_duration = (t_rec - t_eng) if (t_eng is not None and t_rec is not None) else 0.0
        ar_at_hold = (ctrl_eval["area_at_engage"] / At) if ctrl_eval["area_at_engage"] is not None else None

        scenario_outputs[s_name] = {
            "name": s_name,
            "config": {
                "enabled": s_cfg.enabled,
                "q_threshold_pa": s_cfg.q_threshold_pa,
                "q_recovery_pa": s_cfg.q_recovery_pa,
                "hysteresis_ratio": s_cfg.hysteresis_ratio,
                "classification": s_cfg.classification,
                "notes": s_cfg.notes
            },
            "metrics": {
                "peak_dynamic_pressure_pa": q_max,
                "peak_dynamic_pressure_kpa": q_max / 1000.0,
                "time_at_peak_q_s": t_qmax,
                "time_spent_near_maxq_s": t_near_maxq,
                "t_engage_s": t_eng,
                "t_recover_s": t_rec,
                "protection_duration_s": protect_duration,
                "ar_at_hold": ar_at_hold,
                "burnout_velocity_m_s": v_bo,
                "burnout_altitude_km": z_bo / 1000.0,
                "apogee_km": apogee_m / 1000.0,
                "total_impulse_Ns": impulse_Ns,
                "delivered_isp_s": isp_s,
                "mean_tracking_error_ar": mean_tracking_error,
                "max_tracking_error_ar": max_tracking_error,
                "speed_saturated_pct": ctrl_eval["speed_saturated_pct"],
                "accel_saturated_pct": ctrl_eval["accel_saturated_pct"]
            },
            "time_history": {
                "t_s": t_arr.tolist(),
                "q_kpa": (q_arr / 1000.0).tolist(),
                "ideal_ar": ideal_ar.tolist(),
                "target_ar": target_ar.tolist(),
                "achieved_ar": achieved_ar.tolist(),
                "tracking_error_ar": tracking_error_ar.tolist(),
                "stroke_velocity_mm_s": (ctrl_eval["stroke_velocity_m_s"] * 1000.0).tolist(),
                "stroke_accel_m_s2": ctrl_eval["stroke_accel_m_s2"].tolist(),
                "protection_active": ctrl_eval["protection_active"].tolist()
            }
        }

    return scenario_outputs

# -----------------------------------------------------------------------------
# 5. PUBLICATION-GRADE PLOTTING (300 DPI)
# -----------------------------------------------------------------------------

def generate_maxq_protection_plots(results: Dict[str, Any], output_path: str = None) -> str:
    """Generate publication-quality 300 DPI multi-panel visualization."""
    import matplotlib.pyplot as plt

    if output_path is None:
        output_path = os.path.join(HERE, "maxq_protection_controller_plots.png")

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12), dpi=300)

    colors = {"Disabled": "#1f77b4", "Nominal": "#2ca02c", "Conservative": "#d62728"}
    t_burn = float(results["Disabled"]["time_history"]["t_s"][-1])

    # --- PANEL 1: DYNAMIC PRESSURE Q(T) WITH THRESHOLDS & HYSTERESIS ---
    for s_name, s_data in results.items():
        th = s_data["time_history"]
        ax1.plot(th["t_s"], th["q_kpa"], label=f"{s_name} Trajectory", color=colors[s_name], linewidth=2.0)

    # Threshold horizontal lines
    ax1.axhline(180.0, color="#2ca02c", linestyle="--", linewidth=1.5, label="Nominal Threshold (180.0 kPa)")
    ax1.axhline(162.0, color="#2ca02c", linestyle=":", linewidth=1.2, label="Nominal Recovery (162.0 kPa)")
    ax1.axhline(130.0, color="#d62728", linestyle="--", linewidth=1.5, label="Conservative Threshold (130.0 kPa)")
    ax1.axhline(110.5, color="#d62728", linestyle=":", linewidth=1.2, label="Conservative Recovery (110.5 kPa)")

    # Shaded protection regions for conservative
    con_m = results["Conservative"]["metrics"]
    if con_m["t_engage_s"] is not None and con_m["t_recover_s"] is not None:
        ax1.axvspan(con_m["t_engage_s"], con_m["t_recover_s"], color="#d62728", alpha=0.12, label=f"Conservative Protected ({con_m['protection_duration_s']:.1f}s)")

    nom_m = results["Nominal"]["metrics"]
    if nom_m["t_engage_s"] is not None and nom_m["t_recover_s"] is not None:
        ax1.axvspan(nom_m["t_engage_s"], nom_m["t_recover_s"], color="#2ca02c", alpha=0.12, label=f"Nominal Protected ({nom_m['protection_duration_s']:.1f}s)")

    ax1.set_title("Dynamic Pressure $q(t)$ vs. Time & Max-Q Protection Gates", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Time (s)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Dynamic Pressure $q$ (kPa)", fontsize=10, fontweight="bold")
    ax1.set_xlim(0, t_burn)
    ax1.set_ylim(0, 260)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8.0, framealpha=0.9)

    # --- PANEL 2: NOZZLE AREA RATIO AR(T) SCHEDULE (COMMANDED VS ACHIEVED) ---
    for s_name, s_data in results.items():
        th = s_data["time_history"]
        ax2.plot(th["t_s"], th["achieved_ar"], label=f"{s_name} Achieved $AR(t)$", color=colors[s_name], linewidth=2.0)
        ax2.plot(th["t_s"], th["target_ar"], linestyle="--", color=colors[s_name], alpha=0.5, linewidth=1.2)

    ax2.set_title("Nozzle Area Ratio Schedule $AR(t)$ (Pause & Resumption)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Time (s)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Expansion Area Ratio ($A_e / A_t$)", fontsize=10, fontweight="bold")
    ax2.set_xlim(0, t_burn)
    ax2.set_ylim(10, 80)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=8.5, framealpha=0.9)

    # --- PANEL 3: DYNAMIC TRACKING ERROR DELTA AR(T) ---
    for s_name, s_data in results.items():
        th = s_data["time_history"]
        ax3.plot(th["t_s"], th["tracking_error_ar"], label=f"{s_name} Error (Mean={s_data['metrics']['mean_tracking_error_ar']:.3f})", color=colors[s_name], linewidth=1.8)

    ax3.set_title(r"Dynamic Tracking Error $\Delta AR(t) = |AR_{\mathrm{target}} - AR_{\mathrm{actual}}|$", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Time (s)", fontsize=10, fontweight="bold")
    ax3.set_ylabel(r"Tracking Error ($\Delta AR$)", fontsize=10, fontweight="bold")
    ax3.set_xlim(0, t_burn)
    ax3.set_ylim(0, 0.25)
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

    # --- PANEL 4: ACTUATOR STROKE VELOCITY & SATURATION CEILINGS ---
    for s_name, s_data in results.items():
        th = s_data["time_history"]
        ax4.plot(th["t_s"], th["stroke_velocity_mm_s"], label=f"{s_name} Velocity", color=colors[s_name], linewidth=1.8)

    ax4.axhline(80.0, color="black", linestyle="--", linewidth=1.5, label="Actuator Speed Ceiling (+80 mm/s)")
    ax4.axhline(-80.0, color="black", linestyle="--", linewidth=1.5, label="Actuator Speed Ceiling (-80 mm/s)")

    ax4.set_title("Actuator Linear Stroke Velocity $v_s(t)$ & Speed Ceilings", fontsize=11, fontweight="bold")
    ax4.set_xlabel("Time (s)", fontsize=10, fontweight="bold")
    ax4.set_ylabel("Stroke Velocity $v_s$ (mm/s)", fontsize=10, fontweight="bold")
    ax4.set_xlim(0, t_burn)
    ax4.set_ylim(-10, 95)
    ax4.grid(True, linestyle=":", alpha=0.6)
    ax4.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    return output_path

# -----------------------------------------------------------------------------
# 6. MAIN RUNNER
# -----------------------------------------------------------------------------

def main():
    print("================================================================================")
    print("   AR75 ADAPTIVE NOZZLE: SIMULATION-BASED MAX-Q CONTROLLER AUDIT & SCENARIOS   ")
    print("================================================================================")
    print("Executing full 1-DOF Picard flight simulations across all three Max-Q scenarios...")
    results = run_maxq_protection_scenarios(force_1dof=True)

    print("\n--- 1. SCENARIO ACTIVATION & RECOVERY TIMESTAMPS ---")
    print(f"{'Scenario Name':<16} | {'Threshold':<11} | {'Recovery':<11} | {'t_engage (s)':<13} | {'t_recover (s)':<13} | {'Duration (s)':<13} | {'AR at Hold':<10}")
    print("-" * 95)
    for s_name, s_data in results.items():
        m = s_data["metrics"]
        t_eng = f"{m['t_engage_s']:.2f}" if m['t_engage_s'] is not None else "None"
        t_rec = f"{m['t_recover_s']:.2f}" if m['t_recover_s'] is not None else "None"
        dur = f"{m['protection_duration_s']:.2f}" if m['protection_duration_s'] > 0 else "0.00"
        ar_h = f"{m['ar_at_hold']:.2f}" if m['ar_at_hold'] is not None else "N/A"
        th_val = f"{s_data['config']['q_threshold_pa']/1e3:.1f} kPa" if s_data['config']['enabled'] else "Disabled"
        rec_val = f"{s_data['config']['q_recovery_pa']/1e3:.1f} kPa" if s_data['config']['enabled'] else "Disabled"
        print(f"{s_name:<16} | {th_val:<11} | {rec_val:<11} | {t_eng:<13} | {t_rec:<13} | {dur:<13} | {ar_h:<10}")

    print("\n--- 2. FLIGHT PERFORMANCE & TRAJECTORY QUANTIFICATION ---")
    print(f"{'Scenario Name':<16} | {'Peak q (kPa)':<13} | {'Near Max-Q (s)':<14} | {'Burnout V (m/s)':<15} | {'Apogee (km)':<11} | {'Isp (s)':<8} | {'Delta Apo (km)':<14}")
    print("-" * 95)
    base_apo = results["Disabled"]["metrics"]["apogee_km"]
    for s_name, s_data in results.items():
        m = s_data["metrics"]
        delta_apo = m["apogee_km"] - base_apo
        print(f"{s_name:<16} | {m['peak_dynamic_pressure_kpa']:<13.1f} | {m['time_spent_near_maxq_s']:<14.2f} | {m['burnout_velocity_m_s']:<15.1f} | {m['apogee_km']:<11.1f} | {m['delivered_isp_s']:<8.1f} | {delta_apo:<+14.2f}")

    # Save JSON results
    out_json = os.path.join(HERE, "maxq_protection_study_results.json")
    # Clean json export (strip large history if needed or keep full)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nMachine-readable results written to: {out_json}")

    # Generate plots
    plot_file = generate_maxq_protection_plots(results)
    print(f"Visualization plots saved to: {plot_file}")

    # Copy plot to brain artifact directory
    artifact_dir = r"C:\Users\dell\.gemini\antigravity\brain\b48d9791-8574-4821-86ea-1953667c6b83"
    if os.path.isdir(artifact_dir):
        import shutil
        dest = os.path.join(artifact_dir, "maxq_protection_controller_plots.png")
        shutil.copyfile(plot_file, dest)
        print(f"Artifact plot copied to: {dest}")

if __name__ == "__main__":
    main()
