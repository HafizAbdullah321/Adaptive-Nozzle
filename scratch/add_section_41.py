import sys

def main():
    with open('primary_mission_config.py', 'r', encoding='utf-8') as f:
        content = f.read()

    section_41_code = '''

# =============================================================================
# SECTION 41: Transient Interstage Compartment Aerodynamic Venting & Differential Burst/Crush Pressure Dynamics
# Governing Literature:
#   - NASA SP-8060, "Compartment Venting", NASA Space Vehicle Design Criteria (Structures), 1970.
#   - NASA SP-8043, "Staging Vibrations and Structural Loading", 1970.
#   - St. Venant & Wantzel (1839) / Fliegner's Formula: Compressible orifice flow dynamics.
#   - NASA SP-8007, "Buckling of Thin-Walled Circular Cylinders", 1968.
#   - NASA-STD-5001B, "Structural Design and Test Factors of Safety for Spaceflight Hardware", 2014.
# =============================================================================

DEFAULT_ENABLE_COMPARTMENT_VENTING: bool = False
DEFAULT_COMPARTMENT_VOLUME_M3: float = 0.20           # AR75 interstage / aft compartment volume (m^3)
DEFAULT_VENT_AREA_M2: float = 0.0035                  # Total vent orifice cross-sectional area (m^2, ~35 cm^2)
DEFAULT_VENT_DISCHARGE_COEFF: float = 0.65            # Sharp-edged orifice discharge coefficient Cd (NASA SP-8060)
DEFAULT_COMPARTMENT_SHELL_RADIUS_M: float = 0.20      # Interstage shell radius (m, 0.40 m diameter)
DEFAULT_COMPARTMENT_SHELL_THICKNESS_M: float = 0.0015 # Shell wall thickness (m, 1.5 mm)
DEFAULT_SHELL_TENSILE_YIELD_PA: float = 250.0e6       # Material tensile yield allowable (Pa, 250 MPa)
DEFAULT_SHELL_YOUNGS_MODULUS_PA: float = 70.0e9       # Young's modulus (Pa, 70 GPa)
DEFAULT_SHELL_POISSON_RATIO: float = 0.30             # Poisson's ratio
DEFAULT_VENTING_BURST_SAFETY_FACTOR: float = 1.40     # NASA-STD-5001B burst design safety factor
DEFAULT_VENTING_CRUSH_SAFETY_FACTOR: float = 1.65     # NASA-STD-5001B buckling/crush safety factor
DEFAULT_VENTING_SAFETY_MARGIN_THRESHOLD: float = 0.25 # MS >= +0.25 requirement


def compute_orifice_vent_mass_flow_rate(
    p_internal_pa: float,
    t_internal_k: float,
    p_ambient_pa: float,
    vent_area_m2: float = DEFAULT_VENT_AREA_M2,
    cd: float = DEFAULT_VENT_DISCHARGE_COEFF,
    gamma: float = 1.40,
    r_gas: float = 287.05,
) -> float:
    """
    Computes instantaneous compressible vent mass flow rate (kg/s) through a thin sharp-edged orifice
    per NASA SP-8060 and St. Venant-Wantzel / Fliegner formulation.
    Positive mass flow rate denotes net venting outward (p_internal > p_ambient).
    Negative mass flow rate denotes net ingestion inward (p_internal < p_ambient).
    """
    a_vent = max(float(vent_area_m2), 1.0e-8)
    coeff_d = max(float(cd), 0.01)
    g = max(float(gamma), 1.01)
    rg = max(float(r_gas), 10.0)

    p_in = max(float(p_internal_pa), 1.0)
    t_in = max(float(t_internal_k), 50.0)
    p_am = max(float(p_ambient_pa), 0.0)

    # Critical pressure ratio for sonic choking
    pr_crit = (2.0 / (g + 1.0)) ** (g / (g - 1.0))

    if p_in >= p_am:
        # Outward flow: upstream = internal, downstream = ambient
        pr = p_am / p_in
        p_up = p_in
        t_up = t_in
        sign = 1.0
    else:
        # Inward flow: upstream = ambient, downstream = internal
        pr = p_in / p_am
        p_up = p_am
        t_up = 288.15  # standard atmospheric ambient inlet temperature
        sign = -1.0

    sqrt_rt = math.sqrt(rg * t_up)

    if pr <= pr_crit:
        # Choked (sonic) orifice flow
        gamma_factor = math.sqrt(g) * ((2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0))))
        mdot = coeff_d * a_vent * (p_up / sqrt_rt) * gamma_factor
    else:
        # Subcritical (subsonic) orifice flow
        factor = (2.0 * g / (g - 1.0)) * (pr ** (2.0 / g) - pr ** ((g + 1.0) / g))
        sub_factor = math.sqrt(max(factor, 0.0))
        mdot = coeff_d * a_vent * (p_up / sqrt_rt) * sub_factor

    return float(sign * mdot)


def compute_compartment_venting_trajectory(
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

        # Polytropic/isentropic internal temperature
        mass_ratio = max(curr_mass / m_init, 1.0e-6)
        t_curr = t_init * (mass_ratio ** (gamma_air - 1.0))
        t_curr = max(min(t_curr, 400.0), 100.0)

        # Ideal gas law for internal pressure
        p_curr = (curr_mass * r_air * t_curr) / vol
        p_int_arr[i] = p_curr

        p_amb = float(pa[i])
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

        # Advance mass flow for next timestep
        mdot_vent = compute_orifice_vent_mass_flow_rate(
            p_curr, t_curr, p_amb, vent_area_m2=vent_area_m2, cd=cd, gamma=gamma_air, r_gas=r_air
        )
        curr_mass = max(curr_mass - mdot_vent * dt, 1.0e-9)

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


def compute_compartment_venting_params(
    enable_compartment_venting: bool = True,
    compartment_volume_m3: float = DEFAULT_COMPARTMENT_VOLUME_M3,
    vent_area_m2: float = DEFAULT_VENT_AREA_M2,
    vent_discharge_coeff: float = DEFAULT_VENT_DISCHARGE_COEFF,
    shell_radius_m: float = DEFAULT_COMPARTMENT_SHELL_RADIUS_M,
    shell_thickness_m: float = DEFAULT_COMPARTMENT_SHELL_THICKNESS_M,
    yield_strength_pa: float = DEFAULT_SHELL_TENSILE_YIELD_PA,
    youngs_modulus_pa: float = DEFAULT_SHELL_YOUNGS_MODULUS_PA,
    base_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate parameters dictionary configured with compartment venting enabled."""
    p = dict(base_params) if base_params is not None else {}
    p["enableCompartmentVenting"] = bool(enable_compartment_venting)
    p["compartmentVolumeM3"] = float(compartment_volume_m3)
    p["ventAreaM2"] = float(vent_area_m2)
    p["ventDischargeCoeff"] = float(vent_discharge_coeff)
    p["compartmentShellRadiusM"] = float(shell_radius_m)
    p["compartmentShellThicknessM"] = float(shell_thickness_m)
    p["shellTensileYieldPa"] = float(yield_strength_pa)
    p["shellYoungsModulusPa"] = float(youngs_modulus_pa)
    return p
'''

    content += section_41_code

    with open('primary_mission_config.py', 'w', encoding='utf-8') as f:
        f.write(content)

    print("Section 41 added successfully to primary_mission_config.py.")

if __name__ == '__main__':
    main()
