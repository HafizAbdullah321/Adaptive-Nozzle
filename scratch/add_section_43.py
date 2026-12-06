import sys

def main():
    with open('primary_mission_config.py', 'r', encoding='utf-8') as f:
        content = f.read()

    section_43_code = '''

# =============================================================================
# SECTION 43: Solid Propellant Combustion Residual Swirl & Dynamic Roll Torque Disturbance Coupling
# Governing Literature:
#   - NASA SP-8071, "Solid Rocket Motor Internal Ballistics", NASA Space Vehicle Design Criteria (Chemical Propulsion), 1972.
#   - NASA SP-8001, "Effects of Structural Flexibility on Launch Vehicle Control Systems", 1970.
#   - Saderholm, P. B., et al., "Design of Solid Rocket Motors for Roll Control Requirements", AIAA Paper 69-417, 1969.
#   - Lucero, E. F., "Subsonic and Supersonic Roll Damping and Trim Aerodynamics of Rocket Vehicles", Journal of Spacecraft and Rockets, 1975.
#   - NASA-STD-5001B, "Structural Design and Test Factors of Safety for Spaceflight Hardware", 2014.
# =============================================================================

DEFAULT_ENABLE_PROPELLANT_SWIRL_ROLL_TORQUE: bool = False
DEFAULT_SWIRL_TORQUE_COEFFICIENT_K: float = 0.0050    # Empirical swirl torque coefficient (NASA SP-8071 / Saderholm)
DEFAULT_ROLL_DAMPING_DERIVATIVE_CLP: float = 28.0      # Aerodynamic fin roll damping derivative C_lp (Lucero 1975)
DEFAULT_ROLL_INERTIA_FACTOR: float = 0.65              # Effective roll gyration factor for solid motor casing/core
DEFAULT_ROLL_RESONANCE_CRITICAL_GAP: float = 0.20      # Minimum required fractional gap between roll rate & pitch frequency
DEFAULT_ROLL_SAFETY_MARGIN_THRESHOLD: float = 0.15     # MS >= +0.15 requirement


def compute_propellant_swirl_roll_torque(
    thrust_n: Union[float, np.ndarray],
    throat_radius_m: Union[float, np.ndarray],
    k_swirl: float = DEFAULT_SWIRL_TORQUE_COEFFICIENT_K,
) -> Union[float, np.ndarray]:
    """
    Computes solid propellant combustion gas residual swirl roll reaction torque T_swirl (N*m)
    per NASA SP-8071 and Saderholm et al. (1969):
      T_swirl = k_swirl * F_thrust * r_throat
    """
    is_scalar = np.isscalar(thrust_n) and np.isscalar(throat_radius_m)
    f = np.atleast_1d(np.asarray(thrust_n, dtype=np.float64))
    rt = np.atleast_1d(np.asarray(throat_radius_m, dtype=np.float64))
    k = max(float(k_swirl), 0.0)

    t_swirl = k * np.maximum(f, 0.0) * np.maximum(rt, 0.001)

    if is_scalar:
        return float(t_swirl[0])
    return t_swirl


def compute_propellant_swirl_and_roll_dynamics(
    t_series: np.ndarray,
    thrust_n_series: np.ndarray,
    throat_radius_m_series: np.ndarray,
    velocity_m_s_series: np.ndarray,
    altitude_m_series: np.ndarray,
    vehicle_mass_kg_series: np.ndarray,
    f_struct_hz_series: Optional[np.ndarray] = None,
    diameter_m: float = 0.40,
    k_swirl: float = DEFAULT_SWIRL_TORQUE_COEFFICIENT_K,
    c_lp: float = DEFAULT_ROLL_DAMPING_DERIVATIVE_CLP,
    phi_ixx: float = DEFAULT_ROLL_INERTIA_FACTOR,
    delta_crit: float = DEFAULT_ROLL_RESONANCE_CRITICAL_GAP,
    enable_swirl: bool = DEFAULT_ENABLE_PROPELLANT_SWIRL_ROLL_TORQUE,
) -> Dict[str, Any]:
    """
    Integrates dynamic vehicle roll rate under solid propellant swirl disturbance torque,
    aerodynamic fin roll damping, and verifies roll-pitch resonance structural margins.
    """
    t = np.asarray(t_series, dtype=np.float64)
    n_pts = len(t)
    zero_arr = np.zeros(n_pts, dtype=np.float64)

    if not enable_swirl or n_pts == 0:
        return {
            "swirlRollTorqueNm": zero_arr,
            "aerodynamicRollDampingNm": zero_arr,
            "vehicleRollRateRadS": zero_arr,
            "vehicleRollRateRpm": zero_arr,
            "rollResonanceMarginOfSafety": np.full(n_pts, 10.0, dtype=np.float64),
            "peakSwirlRollTorqueNm": 0.0,
            "peakRollRateRadS": 0.0,
            "peakRollRateRpm": 0.0,
            "minRollResonanceMargin": 10.0,
            "isRollSafe": True,
        }

    thrust = np.asarray(thrust_n_series, dtype=np.float64)
    rt = np.asarray(throat_radius_m_series, dtype=np.float64)
    vel = np.asarray(velocity_m_s_series, dtype=np.float64)
    alt = np.asarray(altitude_m_series, dtype=np.float64)
    mass = np.asarray(vehicle_mass_kg_series, dtype=np.float64)

    d_ref = max(float(diameter_m), 0.05)
    r_casing = d_ref / 2.0
    s_ref = math.pi * 0.25 * (d_ref ** 2)
    clp = max(float(c_lp), 0.1)
    k_sw = max(float(k_swirl), 0.0)
    phi_i = max(float(phi_ixx), 0.1)
    d_crit = max(float(delta_crit), 0.01)

    # Ambient atmospheric density profile (USSA-1976 exponential approximation)
    rho_inf = 1.225 * np.exp(-np.maximum(alt, 0.0) / 7200.0)

    # Transverse structural pitch frequency (rad/s)
    if f_struct_hz_series is not None and len(f_struct_hz_series) == n_pts:
        omega_struct = np.maximum(np.asarray(f_struct_hz_series, dtype=np.float64) * (2.0 * math.pi), 5.0)
    else:
        # Default AR75 first bending mode ~ 28 Hz = 175.9 rad/s
        omega_struct = np.full(n_pts, 28.0 * (2.0 * math.pi), dtype=np.float64)

    t_swirl_arr = compute_propellant_swirl_roll_torque(thrust, rt, k_swirl=k_sw)
    t_damp_arr = np.zeros(n_pts, dtype=np.float64)
    p_arr = np.zeros(n_pts, dtype=np.float64)
    ms_res_arr = np.zeros(n_pts, dtype=np.float64)

    curr_p = 0.0

    for i in range(n_pts):
        if i == 0:
            dt = t[1] - t[0] if n_pts > 1 else 0.05
        else:
            dt = t[i] - t[i - 1]
        dt = max(float(dt), 1.0e-4)

        v_eff = max(float(vel[i]), 1.0)
        rho_curr = float(rho_inf[i])
        m_curr = max(float(mass[i]), 1.0)
        ixx = max(0.5 * m_curr * (r_casing ** 2) * phi_i, 0.01)

        # Aerodynamic roll damping coefficient:
        # beta = 0.25 * C_lp * rho * V * S_ref * D_ref^2
        beta = 0.25 * clp * rho_curr * v_eff * s_ref * (d_ref ** 2)
        t_sw = float(t_swirl_arr[i])

        # Analytical exponential update:
        # dp/dt + (beta / I_xx) * p = T_swirl / I_xx
        if beta > 1.0e-6:
            p_ss = t_sw / beta
            tau = ixx / beta
            decay = math.exp(-min(dt / tau, 50.0))
            curr_p = p_ss + (curr_p - p_ss) * decay
        else:
            curr_p += (t_sw / ixx) * dt

        p_arr[i] = curr_p
        t_damp_arr[i] = - beta * curr_p

        # Roll-pitch structural resonance proximity:
        # Delta_tune = |omega_struct - |p|| / omega_struct
        omega_s = float(omega_struct[i])
        delta_tune = abs(omega_s - abs(curr_p)) / omega_s
        ms_res = (delta_tune / d_crit) - 1.0
        ms_res_arr[i] = ms_res

    p_rpm = p_arr * (60.0 / (2.0 * math.pi))
    peak_t_sw = float(np.max(t_swirl_arr)) if n_pts > 0 else 0.0
    peak_p = float(np.max(np.abs(p_arr))) if n_pts > 0 else 0.0
    peak_p_rpm = float(np.max(np.abs(p_rpm))) if n_pts > 0 else 0.0
    min_ms = float(np.min(ms_res_arr)) if n_pts > 0 else 10.0
    is_safe = bool(min_ms >= DEFAULT_ROLL_SAFETY_MARGIN_THRESHOLD)

    return {
        "swirlRollTorqueNm": t_swirl_arr,
        "aerodynamicRollDampingNm": t_damp_arr,
        "vehicleRollRateRadS": p_arr,
        "vehicleRollRateRpm": p_rpm,
        "rollResonanceMarginOfSafety": ms_res_arr,
        "peakSwirlRollTorqueNm": peak_t_sw,
        "peakRollRateRadS": peak_p,
        "peakRollRateRpm": peak_p_rpm,
        "minRollResonanceMargin": min_ms,
        "isRollSafe": is_safe,
    }


def compute_propellant_swirl_params(
    enable_swirl: bool = True,
    k_swirl: float = DEFAULT_SWIRL_TORQUE_COEFFICIENT_K,
    c_lp: float = DEFAULT_ROLL_DAMPING_DERIVATIVE_CLP,
    phi_ixx: float = DEFAULT_ROLL_INERTIA_FACTOR,
    base_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate parameters dictionary configured with propellant swirl roll torque enabled."""
    p = dict(base_params) if base_params is not None else {}
    p["enablePropellantSwirlRollTorque"] = bool(enable_swirl)
    p["swirlTorqueCoeffK"] = float(k_swirl)
    p["rollDampingClp"] = float(c_lp)
    p["rollInertiaFactor"] = float(phi_ixx)
    return p
'''

    content += section_43_code

    with open('primary_mission_config.py', 'w', encoding='utf-8') as f:
        f.write(content)

    print("Section 43 added successfully to primary_mission_config.py.")

if __name__ == '__main__':
    main()
