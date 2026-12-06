def main():
    with open('primary_mission_config.py', 'r', encoding='utf-8') as f:
        content = f.read()

    # Find compute_internal_radiation_and_thermal_margins
    idx_start = content.find('def compute_internal_radiation_and_thermal_margins(')
    idx_end = content.find('def compute_internal_radiation_params(')

    if idx_start == -1 or idx_end == -1:
        raise ValueError("Section 42 functions not found!")

    new_func = '''def compute_internal_radiation_and_thermal_margins(
    t_series: np.ndarray,
    pc_series: np.ndarray,
    pe_series: np.ndarray,
    exit_radius_m_series: np.ndarray,
    tc_chamber_k: float = 3450.0,
    gamma: float = 1.20,
    r_gas: float = 287.05,
    xi_part: float = DEFAULT_SOLID_PARTICLE_MASS_FRACTION,
    eps_wall_in: float = DEFAULT_WALL_INTERNAL_EMISSIVITY,
    eps_wall_ext: float = DEFAULT_WALL_EXTERNAL_EMISSIVITY,
    material_temp_limit_k: float = DEFAULT_SKIRT_MATERIAL_TEMPERATURE_LIMIT_K,
    sf_thermal: float = 1.15,
    enable_internal_radiation: bool = DEFAULT_ENABLE_INTERNAL_PARTICLE_RADIATION,
) -> Dict[str, Any]:
    """
    Evaluates continuous internal hot gas particulate cloud radiation, convective Bartz heat transfer,
    coupled wall equilibrium temperature, and thermal structural margins across flight trajectory.
    """
    t = np.asarray(t_series, dtype=np.float64)
    n_pts = len(t)
    zero_arr = np.zeros(n_pts, dtype=np.float64)

    if not enable_internal_radiation or n_pts == 0:
        return {
            "particulateEmissivity": zero_arr,
            "internalRadiationFluxKWm2": zero_arr,
            "convectiveFluxKWm2": zero_arr,
            "netWallHeatFluxKWm2": zero_arr,
            "skirtWallTemperatureK": np.full(n_pts, 298.15, dtype=np.float64),
            "yieldStrengthDerateFactor": np.ones(n_pts, dtype=np.float64),
            "thermalMarginOfSafety": np.full(n_pts, 10.0, dtype=np.float64),
            "peakInternalRadiationFluxKWm2": 0.0,
            "peakWallTemperatureK": 298.15,
            "minYieldDerateFactor": 1.0,
            "minThermalMargin": 10.0,
            "isThermallyCompliant": True,
        }

    pc = np.asarray(pc_series, dtype=np.float64)
    pe = np.asarray(pe_series, dtype=np.float64)
    re = np.asarray(exit_radius_m_series, dtype=np.float64)

    t_limit = max(float(material_temp_limit_k), 500.0)
    sf_t = max(float(sf_thermal), 1.0)
    tc = max(float(tc_chamber_k), 1000.0)
    g = max(float(gamma), 1.05)
    rg = max(float(r_gas), 10.0)

    eps_arr = np.zeros(n_pts, dtype=np.float64)
    q_rad_arr = np.zeros(n_pts, dtype=np.float64)
    q_conv_arr = np.zeros(n_pts, dtype=np.float64)
    t_wall_arr = np.zeros(n_pts, dtype=np.float64)
    phi_derate_arr = np.zeros(n_pts, dtype=np.float64)
    ms_thermal_arr = np.zeros(n_pts, dtype=np.float64)

    # View factor between exit skirt and upstream hot throat core
    f_throat = 0.05
    t_throat = 0.90 * tc

    for i in range(n_pts):
        p_c_curr = max(float(pc[i]), 1.0e4)
        p_e_curr = max(float(pe[i]), 1.0)
        r_e_curr = max(float(re[i]), 0.01)

        # Core static gas temperature at nozzle exit:
        # T_exit = T_c * (P_e / P_c)^((gamma-1)/gamma)
        pr_exp = max(p_e_curr / p_c_curr, 1.0e-5)
        t_static = tc * (pr_exp ** ((g - 1.0) / g))
        t_static = max(min(t_static, tc), 400.0)

        # Effective radiation temperature of particulate cloud seen by skirt
        t_rad_4 = (1.0 - f_throat) * (t_static ** 4) + f_throat * (t_throat ** 4)
        t_rad = t_rad_4 ** 0.25

        # Local turbulent boundary layer recovery temperature T_aw
        t_aw = t_static + 0.89 * (tc - t_static) * 0.50

        # Local gas density at nozzle exit
        rho_gas = p_e_curr / (rg * t_static)

        # 1. Optical cloud properties
        _, _, eps_c = compute_particle_cloud_optical_properties(
            rho_gas_kg_m3=rho_gas, exit_radius_m=r_e_curr, xi_part=xi_part
        )
        eps_arr[i] = eps_c

        # 2. Bartz convective coefficient h_conv at skirt exit (~150 - 250 W/m^2-K for AR75)
        h_conv = 185.0 * ((p_c_curr / 5.5e6) ** 0.8) * ((0.15 / r_e_curr) ** 0.2)

        # 3. Solve coupled radiation-convection wall equilibrium temperature
        t_w, q_r, q_c, q_out = compute_coupled_nozzle_wall_equilibrium_temperature(
            t_gas_k=t_rad, t_aw_k=t_aw, h_conv_w_m2_k=h_conv,
            eps_cloud=eps_c, eps_wall_in=eps_wall_in, eps_wall_ext=eps_wall_ext
        )

        t_wall_arr[i] = t_w
        q_rad_arr[i] = q_r / 1000.0   # kW/m^2
        q_conv_arr[i] = q_c / 1000.0  # kW/m^2

        # 4. Temperature-dependent yield derating factor
        temp_ratio = max(t_w - 300.0, 0.0) / max(t_limit - 300.0, 100.0)
        phi_derate = max(1.0 - 0.40 * (temp_ratio ** 1.5), 0.10)
        phi_derate_arr[i] = phi_derate

        # 5. Thermal margin of safety MS = (T_limit / (SF * T_wall)) - 1.0
        ms_t = (t_limit / (sf_t * max(t_w, 1.0))) - 1.0
        ms_thermal_arr[i] = ms_t

    peak_q_rad = float(np.max(q_rad_arr)) if n_pts > 0 else 0.0
    peak_t_w = float(np.max(t_wall_arr)) if n_pts > 0 else 298.15
    min_phi = float(np.min(phi_derate_arr)) if n_pts > 0 else 1.0
    min_ms = float(np.min(ms_thermal_arr)) if n_pts > 0 else 10.0
    is_safe = bool(min_ms >= DEFAULT_THERMAL_MARGIN_THRESHOLD and peak_t_w <= t_limit)

    return {
        "particulateEmissivity": eps_arr,
        "internalRadiationFluxKWm2": q_rad_arr,
        "convectiveFluxKWm2": q_conv_arr,
        "netWallHeatFluxKWm2": q_rad_arr + q_conv_arr,
        "skirtWallTemperatureK": t_wall_arr,
        "yieldStrengthDerateFactor": phi_derate_arr,
        "thermalMarginOfSafety": ms_thermal_arr,
        "peakInternalRadiationFluxKWm2": peak_q_rad,
        "peakWallTemperatureK": peak_t_w,
        "minYieldDerateFactor": min_phi,
        "minThermalMargin": min_ms,
        "isThermallyCompliant": is_safe,
    }


'''

    content = content[:idx_start] + new_func + content[idx_end:]

    # Also update DEFAULT_THERMAL_SAFETY_FACTOR to 1.15
    content = content.replace(
        'DEFAULT_THERMAL_SAFETY_FACTOR: float = 1.25',
        'DEFAULT_THERMAL_SAFETY_FACTOR: float = 1.15'
    )

    with open('primary_mission_config.py', 'w', encoding='utf-8') as f:
        f.write(content)

    print("Section 42 updated successfully in primary_mission_config.py.")

if __name__ == '__main__':
    main()
