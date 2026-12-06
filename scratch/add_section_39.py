import os
import sys

def main():
    with open('primary_mission_config.py', 'r', encoding='utf-8') as f:
        content = f.read().rstrip()

    section_39 = '''


# ===========================================================================
# Section 39: Atmospheric Plume Recirculation Base Pressure & External Aerodynamic Aft-Body Separation (PIBLS) Model
# Grounded in:
#   1. NASA SP-8088: "Comparative Evaluation of Numerical Methods for Plume Flow Fields", 1972.
#   2. Chapman, D. R., "An Analysis of Base Pressure at Supersonic Velocities and Comparison with Experiment",
#      NACA Report 1051, 1951.
#   3. Korst, H. H., "A Theory for Base Pressures in Transonic and Supersonic Flow",
#      Journal of Applied Mechanics, Vol. 23, No. 4, 1956, pp. 593–600.
#   4. Addy, A. L., "Experimental and Theoretical Investigation of the Flow Field Downstream of an Axisymmetric Base with Exhaust Plumes",
#      U.S. Army Missile Command Report RD-TR-70-14, 1970.
#   5. Reijasse, P., and Corbel, B., "Plume-Induced Boundary-Layer Separation in Supersonic Flow",
#      Journal of Spacecraft and Rockets, Vol. 41, No. 5, 2004, pp. 741–748.
# ===========================================================================

DEFAULT_ENABLE_PIBLS_PLUME_RECIRCULATION: bool = False
DEFAULT_PIBLS_MIN_ALTITUDE_M: float = 12000.0                   # Onset altitude for high-altitude plume turning (m)
DEFAULT_PIBLS_INCIPIENT_SEPARATION_FACTOR: float = 0.60         # Incipient turning angle fraction: C_sep * arcsin(1/M)
DEFAULT_PIBLS_SEPARATION_LENGTH_COEFF: float = 2.50             # Empirical upstream separation shock distance coefficient K_sep
DEFAULT_PIBLS_MAX_SEPARATION_LENGTH_CALIBERS: float = 2.50      # Maximum upstream boundary layer separation distance (calibers)
DEFAULT_KORST_BASE_PRESSURE_COEFF: float = 0.40                 # Chapman-Korst base cavity pressure multiplier Delta_korst
DEFAULT_KORST_PRESSURE_EXPONENT: float = 0.20                   # Pressure ratio power-law exponent beta_korst
DEFAULT_PIBLS_CP_SHIFT_FRACTION: float = 0.50                   # Forward CP shift fraction c_pibls * L_sep
DEFAULT_MIN_STATIC_MARGIN_CALIBERS: float = -0.50               # Minimum acceptable static stability margin (calibers)


def prandtl_meyer_angle_rad(
    mach: Union[float, np.ndarray],
    gamma: float = 1.20,
) -> Union[float, np.ndarray]:
    """
    Computes the Prandtl-Meyer angle nu(M) in radians for supersonic flow per NACA Report 1135:
    nu(M) = sqrt((gamma+1)/(gamma-1)) * arctan(sqrt((gamma-1)/(gamma+1) * (M^2 - 1))) - arctan(sqrt(M^2 - 1))
    """
    is_scalar = np.isscalar(mach)
    m = np.atleast_1d(np.asarray(mach, dtype=np.float64))
    m_clamped = np.maximum(m, 1.0001)
    g = max(float(gamma), 1.05)

    g_term = (g + 1.0) / (g - 1.0)
    inv_g_term = (g - 1.0) / (g + 1.0)
    radicand = np.maximum(inv_g_term * (m_clamped ** 2 - 1.0), 0.0)
    term1 = np.sqrt(g_term) * np.arctan(np.sqrt(radicand))
    term2 = np.arctan(np.sqrt(np.maximum(m_clamped ** 2 - 1.0, 0.0)))
    nu = term1 - term2

    return float(nu[0]) if is_scalar else nu


def compute_plume_turning_angle_deg(
    mach_exit: Union[float, np.ndarray],
    pc_pa: Union[float, np.ndarray],
    pa_series: Union[float, np.ndarray],
    gamma: float = 1.20,
) -> Union[float, np.ndarray]:
    """
    Computes the Prandtl-Meyer plume expansion turn angle theta_plume (degrees) at the nozzle lip:
    theta_plume = nu(M_jet_boundary) - nu(M_exit)
    per NASA SP-8088.
    """
    is_scalar = np.isscalar(mach_exit) and np.isscalar(pc_pa) and np.isscalar(pa_series)
    me = np.atleast_1d(np.asarray(mach_exit, dtype=np.float64))
    pc = np.atleast_1d(np.asarray(pc_pa, dtype=np.float64))
    pa = np.atleast_1d(np.asarray(pa_series, dtype=np.float64))
    g = max(float(gamma), 1.05)

    # Pressure ratio from chamber to ambient
    pr = np.maximum(pc / np.maximum(pa, 1.0), 1.0)
    # Jet boundary Mach number from isentropic expansion
    m_jet_sq = (2.0 / (g - 1.0)) * (pr ** ((g - 1.0) / g) - 1.0)
    m_jet = np.sqrt(np.maximum(m_jet_sq, 1.0001))

    nu_jet = prandtl_meyer_angle_rad(m_jet, gamma=g)
    nu_exit = prandtl_meyer_angle_rad(me, gamma=g)

    theta_plume_rad = np.maximum(nu_jet - nu_exit, 0.0)
    theta_plume_deg = np.rad2deg(theta_plume_rad)

    return float(theta_plume_deg[0]) if is_scalar else theta_plume_deg


def compute_pibls_and_plume_recirculation(
    t_series: np.ndarray,
    altitude_series: np.ndarray,
    velocity_series: np.ndarray,
    mach_inf_series: np.ndarray,
    pa_series: np.ndarray,
    pc_series: np.ndarray,
    pe_series: np.ndarray,
    mach_exit_series: np.ndarray,
    exit_area_m2_series: np.ndarray,
    diameter_m: float = 0.35,
    gamma: float = 1.20,
    vehicle_length_m: float = 4.20,
    cp_baseline_fraction: float = 0.60,
    cg_series: Optional[np.ndarray] = None,
    min_altitude_m: float = DEFAULT_PIBLS_MIN_ALTITUDE_M,
    incipient_factor: float = DEFAULT_PIBLS_INCIPIENT_SEPARATION_FACTOR,
    sep_length_coeff: float = DEFAULT_PIBLS_SEPARATION_LENGTH_COEFF,
    max_sep_calibers: float = DEFAULT_PIBLS_MAX_SEPARATION_LENGTH_CALIBERS,
    korst_coeff: float = DEFAULT_KORST_BASE_PRESSURE_COEFF,
    korst_exp: float = DEFAULT_KORST_PRESSURE_EXPONENT,
    cp_shift_fraction: float = DEFAULT_PIBLS_CP_SHIFT_FRACTION,
    min_sm_calibers: float = DEFAULT_MIN_STATIC_MARGIN_CALIBERS,
    enable_pibls: bool = DEFAULT_ENABLE_PIBLS_PLUME_RECIRCULATION,
) -> Dict[str, Any]:
    """
    Evaluates high-altitude plume-induced boundary layer separation (PIBLS),
    Chapman-Korst base cavity pressure recirculation, net base thrust,
    and forward aerodynamic Center of Pressure shift per NASA SP-8088 and Korst.
    """
    t = np.asarray(t_series, dtype=np.float64)
    n_pts = len(t)
    zero_arr = np.zeros(n_pts, dtype=np.float64)

    if not enable_pibls or n_pts == 0:
        return {
            "plumeTurningAngleDeg": zero_arr,
            "incipientSeparationAngleDeg": zero_arr,
            "piblsActive": np.zeros(n_pts, dtype=bool),
            "upstreamSeparationLengthM": zero_arr,
            "upstreamSeparationCalibers": zero_arr,
            "basePressurePa": np.asarray(pa_series, dtype=np.float64) if n_pts > 0 else zero_arr,
            "basePressureRatio": np.ones(n_pts, dtype=np.float64),
            "netBaseThrustN": zero_arr,
            "forwardCpShiftM": zero_arr,
            "staticMarginCalibers": np.full(n_pts, 2.0, dtype=np.float64),
            "peakPlumeTurningAngleDeg": 0.0,
            "peakUpstreamSeparationCalibers": 0.0,
            "peakBasePressureRatio": 1.0,
            "peakNetBaseThrustN": 0.0,
            "minStaticMarginCalibers": 2.0,
            "isPiblsStable": True,
        }

    z = np.asarray(altitude_series, dtype=np.float64)
    v = np.asarray(velocity_series, dtype=np.float64)
    m_inf = np.asarray(mach_inf_series, dtype=np.float64)
    pa = np.asarray(pa_series, dtype=np.float64)
    pc = np.asarray(pc_series, dtype=np.float64)
    pe = np.asarray(pe_series, dtype=np.float64)
    me = np.asarray(mach_exit_series, dtype=np.float64)
    ae = np.asarray(exit_area_m2_series, dtype=np.float64)

    d_ref = max(float(diameter_m), 0.05)
    a_ref = math.pi * 0.25 * (d_ref ** 2)
    l_veh = max(float(vehicle_length_m), 0.5)

    # 1. Prandtl-Meyer Plume Turning Angle theta_plume
    theta_plume_deg = compute_plume_turning_angle_deg(me, pc, pa, gamma=gamma)
    theta_plume_rad = np.deg2rad(theta_plume_deg)

    # 2. Incipient Boundary Layer Separation Angle: theta_sep = C_sep * arcsin(1 / M_inf)
    m_inf_clamped = np.maximum(m_inf, 1.001)
    mach_angle_rad = np.arcsin(1.0 / m_inf_clamped)
    theta_sep_rad = float(incipient_factor) * mach_angle_rad
    theta_sep_deg = np.rad2deg(theta_sep_rad)

    # PIBLS active condition: above minimum altitude, supersonic freestream, and theta_plume > theta_sep
    alt_active = z >= float(min_altitude_m)
    supersonic = m_inf >= 1.2
    turning_exceeds = theta_plume_deg > theta_sep_deg
    pibls_active = alt_active & supersonic & turning_exceeds

    # 3. Upstream Separation Distance L_sep ahead of base plane
    delta_theta_rad = np.maximum(theta_plume_rad - theta_sep_rad, 0.0)
    l_sep_raw = d_ref * float(sep_length_coeff) * (delta_theta_rad / m_inf_clamped)
    l_sep_max = float(max_sep_calibers) * d_ref
    l_sep = np.where(pibls_active, np.clip(l_sep_raw, 0.0, l_sep_max), 0.0)
    l_sep_calibers = l_sep / d_ref

    # 4. Chapman-Korst Base Cavity Pressure Recirculation:
    pr_exit = np.maximum(pe / np.maximum(pa, 1.0), 1.0)
    korst_factor = float(korst_coeff) * (pr_exit ** float(korst_exp)) * np.clip(ae / a_ref, 0.1, 1.5)
    base_pr = np.where(pibls_active, 1.0 + korst_factor, 1.0)
    p_base = base_pr * pa

    # 5. Net Annular Base Thrust Force:
    a_base = np.maximum(a_ref - ae, 0.0)
    net_base_thrust = (p_base - pa) * a_base

    # 6. Forward Aerodynamic Center of Pressure Shift and Static Stability Margin:
    cp_shift = float(cp_shift_fraction) * l_sep
    x_cp_base = float(cp_baseline_fraction) * l_veh
    x_cp_effective = x_cp_base - cp_shift

    if cg_series is not None:
        x_cg = np.asarray(cg_series, dtype=np.float64)
    else:
        x_cg = np.full(n_pts, 0.62 * l_veh, dtype=np.float64)

    static_margin = (x_cp_effective - x_cg) / d_ref

    peak_plume_angle = float(np.max(theta_plume_deg)) if n_pts > 0 else 0.0
    peak_l_sep_cal = float(np.max(l_sep_calibers)) if n_pts > 0 else 0.0
    peak_base_pr = float(np.max(base_pr)) if n_pts > 0 else 1.0
    peak_base_thrust = float(np.max(net_base_thrust)) if n_pts > 0 else 0.0
    min_sm = float(np.min(static_margin)) if n_pts > 0 else 2.0
    is_stable = bool(min_sm >= float(min_sm_calibers))

    return {
        "plumeTurningAngleDeg": theta_plume_deg,
        "incipientSeparationAngleDeg": theta_sep_deg,
        "piblsActive": pibls_active,
        "upstreamSeparationLengthM": l_sep,
        "upstreamSeparationCalibers": l_sep_calibers,
        "basePressurePa": p_base,
        "basePressureRatio": base_pr,
        "netBaseThrustN": net_base_thrust,
        "forwardCpShiftM": cp_shift,
        "staticMarginCalibers": static_margin,
        "peakPlumeTurningAngleDeg": peak_plume_angle,
        "peakUpstreamSeparationCalibers": peak_l_sep_cal,
        "peakBasePressureRatio": peak_base_pr,
        "peakNetBaseThrustN": peak_base_thrust,
        "minStaticMarginCalibers": min_sm,
        "isPiblsStable": is_stable,
    }


def compute_pibls_plume_recirculation_params(
    enable_pibls: bool = True,
    min_altitude_m: float = DEFAULT_PIBLS_MIN_ALTITUDE_M,
    incipient_factor: float = DEFAULT_PIBLS_INCIPIENT_SEPARATION_FACTOR,
    sep_length_coeff: float = DEFAULT_PIBLS_SEPARATION_LENGTH_COEFF,
    max_sep_calibers: float = DEFAULT_PIBLS_MAX_SEPARATION_LENGTH_CALIBERS,
    korst_coeff: float = DEFAULT_KORST_BASE_PRESSURE_COEFF,
    korst_exp: float = DEFAULT_KORST_PRESSURE_EXPONENT,
    cp_shift_fraction: float = DEFAULT_PIBLS_CP_SHIFT_FRACTION,
    base_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate parameters dictionary configured with PIBLS plume recirculation enabled."""
    p = dict(base_params) if base_params is not None else {}
    p["enablePiblsPlumeRecirculation"] = bool(enable_pibls)
    p["piblsMinAltitudeM"] = float(min_altitude_m)
    p["piblsIncipientSeparationFactor"] = float(incipient_factor)
    p["piblsSeparationLengthCoeff"] = float(sep_length_coeff)
    p["piblsMaxSeparationLengthCalibers"] = float(max_sep_calibers)
    p["korstBasePressureCoeff"] = float(korst_coeff)
    p["korstPressureExponent"] = float(korst_exp)
    p["piblsCpShiftFraction"] = float(cp_shift_fraction)
    return p
'''

    with open('primary_mission_config.py', 'w', encoding='utf-8') as f:
        f.write(content + section_39 + '\n')

    print("Section 39 appended cleanly.")

if __name__ == '__main__':
    main()
