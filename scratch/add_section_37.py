import os
import sys

def main():
    with open('primary_mission_config.py', 'r', encoding='utf-8') as f:
        content = f.read().rstrip()

    section_37 = '''


# ===========================================================================
# Section 37: Dynamic High-Angle Aerodynamic Alpha Pitch-Yaw Trim Drag & Nozzle Vectoring Side-Force Moment Coupling Model
# Grounded in:
#   1. NASA SP-8001: "Atmospheric Winds, Gusts and Turbulence Guidelines for Aerospace Vehicle Design", 1971.
#   2. Etkin, B., and Reid, L. D., "Dynamics of Flight: Stability and Control", 3rd ed., John Wiley & Sons, 1996.
#   3. Hoerner, S. F., "Fluid-Dynamic Drag", Chapter 17: "Transverse Force and Drag at Angle of Attack", 1965.
#   4. Barrowman, J. S., "The Theoretical Prediction of the Center of Pressure", Centuri Engineering Co., 1966.
#   5. Roskam, J., "Airplane Flight Dynamics and Automatic Flight Controls", DARcorporation, 2001.
# ===========================================================================

DEFAULT_ENABLE_ALPHA_TRIM_DRAG_VECTORING: bool = False
DEFAULT_WIND_SHEAR_PEAK_VELOCITY_M_S: float = 25.0       # 95% design wind gust in tropopause jet stream (NASA SP-8001)
DEFAULT_WIND_SHEAR_PEAK_ALTITUDE_M: float = 11000.0      # Altitude of peak jet stream wind shear (m)
DEFAULT_WIND_SHEAR_LAYER_WIDTH_M: float = 3500.0         # Jet stream Gaussian thickness parameter sigma_z (m)
DEFAULT_NORMAL_FORCE_COEFFICIENT_SLOPE: float = 3.20     # C_N_alpha per radian (Barrowman / NASA SP-8007 slender body)
DEFAULT_MAX_GIMBAL_ANGLE_DEG: float = 6.0                # TVC maximum mechanical gimbal limit (deg)
DEFAULT_GIMBAL_ACTUATOR_SIDE_FORCE_CAPACITY_N: float = 5000.0 # Transverse load holding rating for TVC actuator (N)
DEFAULT_VEHICLE_LENGTH_M: float = 4.20                   # Nominal airframe overall length (m)
DEFAULT_CP_LOCATION_FRACTION: float = 0.60               # Center of Pressure location from nose (x_CP / L)
DEFAULT_CG_DRY_FRACTION: float = 0.65                    # Dry mass Center of Gravity location from nose (x_CG,dry / L)
DEFAULT_CG_PROP_FRACTION: float = 0.55                   # Propellant grain Center of Gravity location from nose (x_CG,prop / L)
DEFAULT_TVC_AUTHORITY_MARGIN_THRESHOLD: float = 0.20     # Minimum TVC gimbal reserve authority margin (20%)
DEFAULT_GIMBAL_STRUCTURAL_MARGIN_THRESHOLD: float = 0.50 # NASA-STD-5001 MS >= 0.50 requirement


def compute_wind_shear_velocity(
    altitude_m: Union[float, np.ndarray],
    v_peak: float = DEFAULT_WIND_SHEAR_PEAK_VELOCITY_M_S,
    z_peak: float = DEFAULT_WIND_SHEAR_PEAK_ALTITUDE_M,
    sigma_z: float = DEFAULT_WIND_SHEAR_LAYER_WIDTH_M,
) -> Union[float, np.ndarray]:
    """
    Computes crosswind velocity (m/s) as a function of altitude z using the standard NASA SP-8001
    atmospheric jet-stream wind shear Gaussian profile:
    V_wind(z) = V_peak * exp( - (z - z_peak)^2 / (2 * sigma_z^2) )
    """
    is_scalar = np.isscalar(altitude_m)
    z = np.atleast_1d(np.asarray(altitude_m, dtype=np.float64))
    v_p = max(float(v_peak), 0.0)
    z_p = float(z_peak)
    s_z = max(float(sigma_z), 100.0)

    arg = -((z - z_p) ** 2) / (2.0 * (s_z ** 2))
    v_wind = v_p * np.exp(np.clip(arg, -50.0, 0.0))
    return float(v_wind[0]) if is_scalar else v_wind


def compute_effective_angle_of_attack(
    altitude_m: Union[float, np.ndarray],
    velocity_m_s: Union[float, np.ndarray],
    v_peak: float = DEFAULT_WIND_SHEAR_PEAK_VELOCITY_M_S,
    z_peak: float = DEFAULT_WIND_SHEAR_PEAK_ALTITUDE_M,
    sigma_z: float = DEFAULT_WIND_SHEAR_LAYER_WIDTH_M,
    rail_length_m: float = 4.0,
    trajectory_alpha_rad: Union[float, np.ndarray] = 0.0,
) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray]]:
    """
    Computes effective angle of attack (rad and deg) combining atmospheric crosswind shear
    and trajectory pitch-over steering angles per NASA SP-8001 and Etkin & Reid.
    Constrained to 0 on launch rail (z <= rail_length_m).
    """
    is_scalar = np.isscalar(altitude_m) and np.isscalar(velocity_m_s)
    z = np.atleast_1d(np.asarray(altitude_m, dtype=np.float64))
    v = np.atleast_1d(np.asarray(velocity_m_s, dtype=np.float64))
    alpha_traj = np.atleast_1d(np.asarray(trajectory_alpha_rad, dtype=np.float64))
    if len(alpha_traj) == 1 and len(z) > 1:
        alpha_traj = np.full_like(z, alpha_traj[0])

    v_wind = compute_wind_shear_velocity(z, v_peak, z_peak, sigma_z)
    v_clamped = np.maximum(v, 1.0)
    alpha_wind = np.arctan(v_wind / v_clamped)

    alpha_total = np.sqrt(alpha_wind ** 2 + alpha_traj ** 2)
    # Rail constraint: while rocket is on the launcher rail, aerodynamic yaw/pitch rotation is constrained
    alpha_total = np.where(z <= float(rail_length_m), 0.0, alpha_total)
    alpha_deg = np.rad2deg(alpha_total)

    if is_scalar:
        return float(alpha_total[0]), float(alpha_deg[0])
    return alpha_total, alpha_deg


def compute_alpha_trim_drag_and_vectoring(
    t_series: np.ndarray,
    altitude_series: np.ndarray,
    velocity_series: np.ndarray,
    dynamic_pressure_series: np.ndarray,
    thrust_series: np.ndarray,
    mass_series: np.ndarray,
    propellant_mass_initial_kg: float = 213.0,
    dry_mass_kg: float = 65.0,
    mechanism_mass_kg: float = 0.0,
    diameter_m: float = 0.35,
    vehicle_length_m: float = DEFAULT_VEHICLE_LENGTH_M,
    c_n_alpha: float = DEFAULT_NORMAL_FORCE_COEFFICIENT_SLOPE,
    max_gimbal_deg: float = DEFAULT_MAX_GIMBAL_ANGLE_DEG,
    actuator_side_cap_n: float = DEFAULT_GIMBAL_ACTUATOR_SIDE_FORCE_CAPACITY_N,
    v_peak: float = DEFAULT_WIND_SHEAR_PEAK_VELOCITY_M_S,
    z_peak: float = DEFAULT_WIND_SHEAR_PEAK_ALTITUDE_M,
    sigma_z: float = DEFAULT_WIND_SHEAR_LAYER_WIDTH_M,
    rail_length_m: float = 4.0,
    cp_frac: float = DEFAULT_CP_LOCATION_FRACTION,
    cg_dry_frac: float = DEFAULT_CG_DRY_FRACTION,
    cg_prop_frac: float = DEFAULT_CG_PROP_FRACTION,
    enable_trim: bool = DEFAULT_ENABLE_ALPHA_TRIM_DRAG_VECTORING,
) -> Dict[str, Any]:
    """
    Computes dynamic angle-of-attack, trim-induced drag, aerodynamic pitching moment,
    required nozzle gimbal deflection angle, transverse side-force, and thrust cosine losses
    per NASA SP-8001, Etkin & Reid, and Hoerner Ch. 17.
    """
    t = np.asarray(t_series, dtype=np.float64)
    n_pts = len(t)
    zero_arr = np.zeros(n_pts, dtype=np.float64)

    if not enable_trim or n_pts == 0:
        return {
            "effectiveAlphaRad": zero_arr,
            "effectiveAlphaDeg": zero_arr,
            "trimDragN": zero_arr,
            "aerodynamicNormalForceN": zero_arr,
            "aerodynamicPitchingMomentNm": zero_arr,
            "gimbalAngleRad": zero_arr,
            "gimbalAngleDeg": zero_arr,
            "tvcSideForceN": zero_arr,
            "tvcThrustCosineLossN": zero_arr,
            "peakAlphaDeg": 0.0,
            "peakTrimDragN": 0.0,
            "peakGimbalAngleDeg": 0.0,
            "peakTvcSideForceN": 0.0,
            "peakTvcThrustCosineLossN": 0.0,
            "tvcAuthorityMargin": 10.0,
            "gimbalStructuralMargin": 10.0,
            "isTrimSafe": True,
        }

    z = np.asarray(altitude_series, dtype=np.float64)
    v = np.asarray(velocity_series, dtype=np.float64)
    q = np.asarray(dynamic_pressure_series, dtype=np.float64)
    thrust = np.asarray(thrust_series, dtype=np.float64)
    total_mass = np.asarray(mass_series, dtype=np.float64)

    # Reference area
    d = max(float(diameter_m), 0.01)
    a_ref = math.pi * 0.25 * (d ** 2)
    l_veh = max(float(vehicle_length_m), 0.5)

    # Effective angle of attack
    alpha_rad, alpha_deg = compute_effective_angle_of_attack(
        z, v, v_peak=v_peak, z_peak=z_peak, sigma_z=sigma_z, rail_length_m=rail_length_m
    )

    # Aerodynamic Normal force N_aero = C_N_alpha * alpha * q * A_ref (Etkin & Reid)
    c_na = max(float(c_n_alpha), 0.1)
    n_aero = c_na * alpha_rad * q * a_ref

    # Hoerner Ch. 17: Induced trim drag Delta C_D_alpha = C_N_alpha * alpha^2
    # Trim drag force D_trim = q * A_ref * C_N_alpha * alpha^2
    trim_drag = q * a_ref * c_na * (alpha_rad ** 2)

    # Center of Pressure location from nose
    x_cp = cp_frac * l_veh

    # Center of Gravity location x_cg(t) from nose
    m_dry_base = max(float(dry_mass_kg), 1.0)
    m_mech = max(float(mechanism_mass_kg), 0.0)
    m_prop = np.maximum(total_mass - m_dry_base - m_mech, 0.0)

    # Weighted CG: dry structure at cg_dry_frac, prop at cg_prop_frac, mechanism at nozzle (l_veh)
    x_cg = (
        (m_dry_base * (cg_dry_frac * l_veh)) +
        (m_prop * (cg_prop_frac * l_veh)) +
        (m_mech * l_veh)
    ) / np.maximum(total_mass, 1.0)

    # Moment arm from CG to nozzle gimbal pivot (located at nozzle station x_gimbal = l_veh)
    l_gimbal = np.maximum(l_veh - x_cg, 0.1)

    # Aerodynamic moment arm about CG
    l_aero = np.abs(x_cp - x_cg)

    # Aerodynamic pitching moment M_aero(t)
    m_aero = n_aero * l_aero

    # Gimbal trim deflection angle delta_trim(t)
    # M_control = F_thrust * sin(delta) * L_gimbal = M_aero
    # Zeroed while on the rail (z <= rail_length_m)
    denom = np.maximum(thrust * l_gimbal, 1.0)
    sin_delta = np.where(z > float(rail_length_m), np.clip(m_aero / denom, -1.0, 1.0), 0.0)
    delta_rad = np.arcsin(sin_delta)
    delta_deg = np.rad2deg(delta_rad)

    # Maximum gimbal angle authority clamp
    delta_max_deg = max(float(max_gimbal_deg), 0.5)
    delta_max_rad = math.radians(delta_max_deg)
    delta_clamped_rad = np.clip(delta_rad, -delta_max_rad, delta_max_rad)
    delta_clamped_deg = np.rad2deg(delta_clamped_rad)

    # Transverse side force exerted on TVC gimbal actuator: F_side = F_thrust * sin(delta)
    f_side = np.abs(thrust * np.sin(delta_clamped_rad))

    # Thrust vectoring axial cosine loss: Delta F_cosine = F_thrust * (1 - cos(delta))
    f_cosine_loss = thrust * (1.0 - np.cos(delta_clamped_rad))

    # Peak metrics
    peak_alpha_deg = float(np.max(alpha_deg)) if n_pts > 0 else 0.0
    peak_trim_drag = float(np.max(trim_drag)) if n_pts > 0 else 0.0
    peak_gimbal_deg = float(np.max(np.abs(delta_clamped_deg))) if n_pts > 0 else 0.0
    peak_side_force = float(np.max(f_side)) if n_pts > 0 else 0.0
    peak_cosine_loss = float(np.max(f_cosine_loss)) if n_pts > 0 else 0.0

    # Safety Margins
    tvc_margin = (delta_max_deg / max(peak_gimbal_deg, 1e-6)) - 1.0 if peak_gimbal_deg > 0.0 else 10.0
    side_cap = max(float(actuator_side_cap_n), 100.0)
    struct_margin = (side_cap / max(peak_side_force, 1e-6)) - 1.0 if peak_side_force > 0.0 else 10.0

    is_safe = bool(
        tvc_margin >= DEFAULT_TVC_AUTHORITY_MARGIN_THRESHOLD and
        struct_margin >= DEFAULT_GIMBAL_STRUCTURAL_MARGIN_THRESHOLD
    )

    return {
        "effectiveAlphaRad": alpha_rad,
        "effectiveAlphaDeg": alpha_deg,
        "trimDragN": trim_drag,
        "aerodynamicNormalForceN": n_aero,
        "aerodynamicPitchingMomentNm": m_aero,
        "gimbalAngleRad": delta_clamped_rad,
        "gimbalAngleDeg": delta_clamped_deg,
        "tvcSideForceN": f_side,
        "tvcThrustCosineLossN": f_cosine_loss,
        "peakAlphaDeg": peak_alpha_deg,
        "peakTrimDragN": peak_trim_drag,
        "peakGimbalAngleDeg": peak_gimbal_deg,
        "peakTvcSideForceN": peak_side_force,
        "peakTvcThrustCosineLossN": peak_cosine_loss,
        "tvcAuthorityMargin": tvc_margin,
        "gimbalStructuralMargin": struct_margin,
        "isTrimSafe": is_safe,
    }


def compute_alpha_trim_drag_vectoring_params(
    enable_alpha_trim_drag_vectoring: bool = True,
    v_peak: float = DEFAULT_WIND_SHEAR_PEAK_VELOCITY_M_S,
    z_peak: float = DEFAULT_WIND_SHEAR_PEAK_ALTITUDE_M,
    sigma_z: float = DEFAULT_WIND_SHEAR_LAYER_WIDTH_M,
    c_n_alpha: float = DEFAULT_NORMAL_FORCE_COEFFICIENT_SLOPE,
    max_gimbal_deg: float = DEFAULT_MAX_GIMBAL_ANGLE_DEG,
    actuator_side_cap_n: float = DEFAULT_GIMBAL_ACTUATOR_SIDE_FORCE_CAPACITY_N,
    base_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate parameters dictionary configured with dynamic alpha trim drag and vectoring enabled."""
    p = dict(base_params) if base_params is not None else {}
    p["enableAlphaTrimDragVectoring"] = bool(enable_alpha_trim_drag_vectoring)
    p["windShearPeakVelocityMS"] = float(v_peak)
    p["windShearPeakAltitudeM"] = float(z_peak)
    p["windShearLayerWidthM"] = float(sigma_z)
    p["normalForceCoefficientSlope"] = float(c_n_alpha)
    p["maxGimbalAngleDeg"] = float(max_gimbal_deg)
    p["gimbalActuatorSideForceCapacityN"] = float(actuator_side_cap_n)
    return p
'''

    with open('primary_mission_config.py', 'w', encoding='utf-8') as f:
        f.write(content + section_37 + '\n')

    print("Section 37 appended cleanly.")

if __name__ == '__main__':
    main()
