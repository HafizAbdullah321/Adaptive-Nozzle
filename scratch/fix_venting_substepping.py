import re

def main():
    with open('primary_mission_config.py', 'r', encoding='utf-8') as f:
        content = f.read()

    # Find compute_compartment_venting_trajectory function
    idx_start = content.find('def compute_compartment_venting_trajectory(')
    idx_end = content.find('def compute_compartment_venting_params(')

    if idx_start == -1 or idx_end == -1:
        raise ValueError("Function anchors not found!")

    new_func = '''def compute_compartment_venting_trajectory(
    t_series: np.ndarray,
    p_ambient_series: np.ndarray,
    volume_m3: float = DEFAULT_COMPARTMENT_VOLUME_M3,
    vent_area_m2: float = DEFAULT_VENT_AREA_M2,
    cd: float = DEFAULT_VENT_DISCHARGE_COEFF,
    shell_radius_m: float = DEFAULT_COMPARTMENT_SHELL_RADIUS_M,
    shell_thickness_m: float = DEFAULT_COMPARTMENT_SHELL_THICKNESS_M,
    yield_strength_pa: float = DEFAULT_SHELL_TENSILE_YIELD_PA,
    youngs_modulus_pa: float = DEFAULT_SHELL_YOUNGS_MODULUS_PA,
    poisson_ratio: float = DEFAULT_SHELL_POISSON_RATIO,
    sf_burst: float = DEFAULT_VENTING_BURST_SAFETY_FACTOR,
    sf_crush: float = DEFAULT_VENTING_CRUSH_SAFETY_FACTOR,
    enable_venting: bool = DEFAULT_ENABLE_COMPARTMENT_VENTING,
) -> Dict[str, Any]:
    """
    Simulates transient compartment internal pressure, compressible venting flow,
    differential burst/crush pressures, hoop stresses, and margins of safety across trajectory.
    Uses sub-cycling integration to maintain numerical stability across macroscopic flight timesteps.
    """
    t = np.asarray(t_series, dtype=np.float64)
    n_pts = len(t)
    pa = np.asarray(p_ambient_series, dtype=np.float64)

    if not enable_venting or n_pts == 0:
        return {
            "internalPressurePa": pa.copy() if n_pts > 0 else np.array([]),
            "deltaPressurePa": np.zeros(n_pts, dtype=np.float64),
            "burstDeltaPressurePa": np.zeros(n_pts, dtype=np.float64),
            "crushDeltaPressurePa": np.zeros(n_pts, dtype=np.float64),
            "burstHoopStressMPa": np.zeros(n_pts, dtype=np.float64),
            "ventingMarginOfSafety": np.full(n_pts, 10.0, dtype=np.float64),
            "peakInternalPressurePa": float(pa[0]) if n_pts > 0 else 0.0,
            "peakBurstDeltaPressurePa": 0.0,
            "peakCrushDeltaPressurePa": 0.0,
            "peakBurstStressMPa": 0.0,
            "minVentingMargin": 10.0,
            "isVentingSafe": True,
        }

    vol = max(float(volume_m3), 1.0e-5)
    r_shell = max(float(shell_radius_m), 0.01)
    t_shell = max(float(shell_thickness_m), 0.0001)
    sigma_y = max(float(yield_strength_pa), 1.0e6)
    e_mod = max(float(youngs_modulus_pa), 1.0e7)
    nu = max(min(float(poisson_ratio), 0.49), 0.01)
    sf_b = max(float(sf_burst), 1.0)
    sf_c = max(float(sf_crush), 1.0)

    # Initial state at liftoff (pad conditions)
    p_init = float(pa[0]) if n_pts > 0 else 101325.0
    t_init = 288.15
    r_air = 287.05
    gamma_air = 1.40

    m_init = (p_init * vol) / (r_air * t_init)
    curr_mass = m_init

    p_int_arr = np.zeros(n_pts, dtype=np.float64)
    delta_p_arr = np.zeros(n_pts, dtype=np.float64)
    burst_p_arr = np.zeros(n_pts, dtype=np.float64)
    crush_p_arr = np.zeros(n_pts, dtype=np.float64)
    burst_stress_arr = np.zeros(n_pts, dtype=np.float64)
    ms_arr = np.zeros(n_pts, dtype=np.float64)

    # Critical external buckling pressure for thin circular cylindrical shell (NASA SP-8007)
    p_crush_crit = (e_mod / (4.0 * (1.0 - nu ** 2))) * ((t_shell / r_shell) ** 3)

    for i in range(n_pts):
        if i == 0:
            dt = t[1] - t[0] if n_pts > 1 else 0.05
        else:
            dt = t[i] - t[i - 1]
        dt = max(float(dt), 1.0e-4)
        p_amb = float(pa[i])

        # Sub-cycling across macroscopic step to prevent numerical stiffness/oscillation
        # Maximum sub-step dt_sub <= 0.005 s
        n_sub = max(1, int(math.ceil(dt / 0.005)))
        dt_sub = dt / float(n_sub)

        for _ in range(n_sub):
            mass_ratio = max(curr_mass / m_init, 1.0e-6)
            t_sub = t_init * (mass_ratio ** (gamma_air - 1.0))
            t_sub = max(min(t_sub, 400.0), 100.0)
            p_sub = (curr_mass * r_air * t_sub) / vol

            mdot_vent = compute_orifice_vent_mass_flow_rate(
                p_sub, t_sub, p_amb, vent_area_m2=vent_area_m2, cd=cd, gamma=gamma_air, r_gas=r_air
            )
            curr_mass = max(curr_mass - mdot_vent * dt_sub, 1.0e-9)

        # Record state at flight timestep i
        mass_ratio = max(curr_mass / m_init, 1.0e-6)
        t_curr = t_init * (mass_ratio ** (gamma_air - 1.0))
        t_curr = max(min(t_curr, 400.0), 100.0)
        p_curr = (curr_mass * r_air * t_curr) / vol
        p_int_arr[i] = p_curr

        dp = p_curr - p_amb
        delta_p_arr[i] = dp

        dp_burst = max(dp, 0.0)
        dp_crush = max(-dp, 0.0)
        burst_p_arr[i] = dp_burst
        crush_p_arr[i] = dp_crush

        # Burst hoop stress on cylinder shell
        sigma_burst = (dp_burst * r_shell) / t_shell
        burst_stress_arr[i] = sigma_burst / 1.0e6

        # Margins of safety
        ms_burst = (sigma_y / (sf_b * max(sigma_burst, 1.0))) - 1.0
        ms_crush = (p_crush_crit / (sf_c * max(dp_crush, 1.0))) - 1.0
        ms_arr[i] = min(ms_burst, ms_crush)

    peak_p_int = float(np.max(p_int_arr)) if n_pts > 0 else 0.0
    peak_burst_dp = float(np.max(burst_p_arr)) if n_pts > 0 else 0.0
    peak_crush_dp = float(np.max(crush_p_arr)) if n_pts > 0 else 0.0
    peak_burst_stress = float(np.max(burst_stress_arr)) if n_pts > 0 else 0.0
    min_ms = float(np.min(ms_arr)) if n_pts > 0 else 10.0
    is_safe = bool(min_ms >= DEFAULT_VENTING_SAFETY_MARGIN_THRESHOLD)

    return {
        "internalPressurePa": p_int_arr,
        "deltaPressurePa": delta_p_arr,
        "burstDeltaPressurePa": burst_p_arr,
        "crushDeltaPressurePa": crush_p_arr,
        "burstHoopStressMPa": burst_stress_arr,
        "ventingMarginOfSafety": ms_arr,
        "peakInternalPressurePa": peak_p_int,
        "peakBurstDeltaPressurePa": peak_burst_dp,
        "peakCrushDeltaPressurePa": peak_crush_dp,
        "peakBurstStressMPa": peak_burst_stress,
        "minVentingMargin": min_ms,
        "isVentingSafe": is_safe,
    }


'''

    content = content[:idx_start] + new_func + content[idx_end:]

    with open('primary_mission_config.py', 'w', encoding='utf-8') as f:
        f.write(content)

    print("Sub-stepping applied successfully to compute_compartment_venting_trajectory.")

if __name__ == '__main__':
    main()
