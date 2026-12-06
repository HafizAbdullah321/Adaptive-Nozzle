import sys

def main():
    with open('primary_mission_config.py', 'r', encoding='utf-8') as f:
        content = f.read()

    section_42_code = '''

# =============================================================================
# SECTION 42: Internal Hot Gas Particulate Cloud Thermal Radiation & Coupled Nozzle Wall Equilibrium Temperature
# Governing Literature:
#   - NASA SP-8049, "Solid Rocket Motor Nozzles", NASA Space Vehicle Design Criteria (Chemical Propulsion), 1976.
#   - Siegel, R., & Howell, J. R., "Thermal Radiation Heat Transfer", 7th Ed., Taylor & Francis, 2020.
#   - Modest, M. F., "Radiative Heat Transfer", 3rd Ed., Academic Press, 2013.
#   - Bartz, D. L., "A Simple Model for Rapid Estimation of Rocket-Engine Nozzle Thermal Stress and Heat-Transfer", Jet Propulsion, 1957.
#   - NASA-STD-5001B, "Structural Design and Test Factors of Safety for Spaceflight Hardware", 2014.
# =============================================================================

DEFAULT_ENABLE_INTERNAL_PARTICLE_RADIATION: bool = False
DEFAULT_SOLID_PARTICLE_MASS_FRACTION: float = 0.20          # Condensed Al2O3 particle mass fraction (18-20% aluminized propellant)
DEFAULT_ALUMINA_PARTICLE_DENSITY_KG_M3: float = 2600.0       # Liquid/solid Al2O3 density (kg/m^3)
DEFAULT_PARTICLE_MEAN_RADIUS_M: float = 2.5e-6              # Mean Hermsen particulate droplet radius (m, 2.5 um)
DEFAULT_PARTICLE_EXTINCTION_EFFICIENCY: float = 1.80        # Mie extinction efficiency Q_ext (dimensionless)
DEFAULT_WALL_INTERNAL_EMISSIVITY: float = 0.85              # High-temperature inner wall surface emissivity
DEFAULT_WALL_EXTERNAL_EMISSIVITY: float = 0.85              # Outer nozzle skirt re-radiation emissivity
DEFAULT_SKIRT_MATERIAL_TEMPERATURE_LIMIT_K: float = 2200.0  # C/SiC structural temperature service limit (K)
DEFAULT_THERMAL_SAFETY_FACTOR: float = 1.25                 # NASA-STD-5001B thermal safety factor
DEFAULT_THERMAL_MARGIN_THRESHOLD: float = 0.10              # MS >= +0.10 thermal margin requirement


def compute_particle_cloud_optical_properties(
    rho_gas_kg_m3: Union[float, np.ndarray],
    exit_radius_m: Union[float, np.ndarray],
    xi_part: float = DEFAULT_SOLID_PARTICLE_MASS_FRACTION,
    rho_part: float = DEFAULT_ALUMINA_PARTICLE_DENSITY_KG_M3,
    r_part: float = DEFAULT_PARTICLE_MEAN_RADIUS_M,
    q_ext: float = DEFAULT_PARTICLE_EXTINCTION_EFFICIENCY,
) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray], Union[float, np.ndarray]]:
    """
    Computes participating particulate cloud extinction coefficient kappa_ext (1/m),
    mean beam length L_beam (m), and effective cloud emissivity eps_cloud per Siegel & Howell (2020).
    """
    is_scalar = np.isscalar(rho_gas_kg_m3) and np.isscalar(exit_radius_m)
    rho_g = np.atleast_1d(np.asarray(rho_gas_kg_m3, dtype=np.float64))
    r_e = np.atleast_1d(np.asarray(exit_radius_m, dtype=np.float64))

    xi = max(float(xi_part), 0.0)
    rho_p = max(float(rho_part), 100.0)
    rp = max(float(r_part), 1.0e-7)
    q = max(float(q_ext), 0.1)

    # Particle extinction coefficient kappa_ext = (3 * xi * rho_gas) / (4 * rho_part * r_part) * Q_ext
    kappa_ext = (3.0 * xi * np.maximum(rho_g, 0.0) / (4.0 * rho_p * rp)) * q

    # Mean beam length for axisymmetric nozzle section L_beam = 1.8 * r_exit
    l_beam = 1.8 * np.maximum(r_e, 0.01)

    # Optical depth tau = kappa_ext * l_beam
    tau = np.maximum(kappa_ext * l_beam, 0.0)

    # Cloud emissivity eps_cloud = 1.0 - exp(-tau)
    eps_cloud = 1.0 - np.exp(-tau)
    eps_cloud = np.clip(eps_cloud, 0.0, 0.999)

    if is_scalar:
        return float(kappa_ext[0]), float(l_beam[0]), float(eps_cloud[0])
    return kappa_ext, l_beam, eps_cloud


def compute_coupled_nozzle_wall_equilibrium_temperature(
    t_gas_k: float,
    t_aw_k: float,
    h_conv_w_m2_k: float,
    eps_cloud: float,
    eps_wall_in: float = DEFAULT_WALL_INTERNAL_EMISSIVITY,
    eps_wall_ext: float = DEFAULT_WALL_EXTERNAL_EMISSIVITY,
    t_ambient_k: float = 288.15,
) -> Tuple[float, float, float, float]:
    """
    Solves the coupled nonlinear radiation-convection wall energy balance via Newton-Raphson:
      q_conv(T_wall) + q_rad_in(T_wall) = q_rad_out(T_wall)
    Returns:
      (t_wall_k, q_rad_in_w_m2, q_conv_w_m2, q_rad_out_w_m2)
    """
    sigma = 5.670374e-8
    tg = max(float(t_gas_k), 100.0)
    taw = max(float(t_aw_k), 100.0)
    hc = max(float(h_conv_w_m2_k), 0.0)
    ec = max(min(float(eps_cloud), 0.999), 0.001)
    ew_in = max(min(float(eps_wall_in), 0.999), 0.01)
    ew_ext = max(min(float(eps_wall_ext), 0.999), 0.01)
    t_inf = max(float(t_ambient_k), 2.7)

    # Enclosure radiation factor F_in = 1 / (1/eps_cloud + 1/eps_wall_in - 1)
    f_in = 1.0 / (1.0 / ec + 1.0 / ew_in - 1.0)

    q_rad_in_const = sigma * f_in * (tg ** 4)
    q_rad_out_const = ew_ext * sigma * (t_inf ** 4)

    a_term = sigma * (f_in + ew_ext)
    b_term = hc
    c_term = hc * taw + q_rad_in_const + q_rad_out_const

    # Initial guess: average of gas and ambient
    t = (tg + taw) / 2.0
    for _ in range(30):
        t3 = t ** 3
        t4 = t * t3
        f = a_term * t4 + b_term * t - c_term
        df = 4.0 * a_term * t3 + b_term
        if abs(df) < 1.0e-12:
            break
        dt = f / df
        t = max(t - dt, 50.0)
        if abs(dt) < 1.0e-4:
            break

    q_rad_in = sigma * f_in * (tg ** 4 - t ** 4)
    q_conv = hc * (taw - t)
    q_rad_out = ew_ext * sigma * (t ** 4 - t_inf ** 4)

    return float(t), float(q_rad_in), float(q_conv), float(q_rad_out)


def compute_internal_radiation_and_thermal_margins(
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
    sf_thermal: float = DEFAULT_THERMAL_SAFETY_FACTOR,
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

    for i in range(n_pts):
        p_c_curr = max(float(pc[i]), 1.0e4)
        p_e_curr = max(float(pe[i]), 1.0)
        r_e_curr = max(float(re[i]), 0.01)

        # Core static and recovery gas temperature at nozzle exit:
        # T_exit = T_c * (P_e / P_c)^((gamma-1)/gamma)
        pr_exp = max(p_e_curr / p_c_curr, 1.0e-5)
        t_static = tc * (pr_exp ** ((g - 1.0) / g))
        t_static = max(min(t_static, tc), 400.0)

        # Turbulent adiabatic wall recovery temperature T_aw ~ 0.90 * T_c
        t_aw = 0.90 * tc

        # Local gas density at nozzle exit
        rho_gas = p_e_curr / (rg * t_static)

        # 1. Optical cloud properties
        _, _, eps_c = compute_particle_cloud_optical_properties(
            rho_gas_kg_m3=rho_gas, exit_radius_m=r_e_curr, xi_part=xi_part
        )
        eps_arr[i] = eps_c

        # 2. Bartz convective coefficient h_conv at skirt exit (~300 - 500 W/m^2-K for AR75)
        # Scaled by (P_c / P_c,nom)^0.8
        h_conv = 380.0 * ((p_c_curr / 5.5e6) ** 0.8)

        # 3. Solve coupled radiation-convection wall equilibrium temperature
        t_w, q_r, q_c, q_out = compute_coupled_nozzle_wall_equilibrium_temperature(
            t_gas_k=t_static, t_aw_k=t_aw, h_conv_w_m2_k=h_conv,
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


def compute_internal_radiation_params(
    enable_internal_radiation: bool = True,
    particle_mass_fraction: float = DEFAULT_SOLID_PARTICLE_MASS_FRACTION,
    wall_internal_emissivity: float = DEFAULT_WALL_INTERNAL_EMISSIVITY,
    wall_external_emissivity: float = DEFAULT_WALL_EXTERNAL_EMISSIVITY,
    material_temp_limit_k: float = DEFAULT_SKIRT_MATERIAL_TEMPERATURE_LIMIT_K,
    sf_thermal: float = DEFAULT_THERMAL_SAFETY_FACTOR,
    base_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate parameters dictionary configured with internal gas particle radiation enabled."""
    p = dict(base_params) if base_params is not None else {}
    p["enableInternalParticleRadiation"] = bool(enable_internal_radiation)
    p["particleMassFraction"] = float(particle_mass_fraction)
    p["wallInternalEmissivity"] = float(wall_internal_emissivity)
    p["wallExternalEmissivity"] = float(wall_external_emissivity)
    p["skirtMaterialTemperatureLimitK"] = float(material_temp_limit_k)
    p["thermalSafetyFactor"] = float(sf_thermal)
    return p
'''

    content += section_42_code

    with open('primary_mission_config.py', 'w', encoding='utf-8') as f:
        f.write(content)

    print("Section 42 added successfully to primary_mission_config.py.")

if __name__ == '__main__':
    main()
