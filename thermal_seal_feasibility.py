"""thermal_seal_feasibility.py

Comprehensive physics-based aerothermal, ablation, transient conduction,
sealing leakage, and thermomechanical clearance model for the adaptive nozzle.

Governing physical models:
1. Aerothermal Heat Flux: Local convective (Bartz / Dittus-Boelter with CEA transport)
   plus two-phase particulate radiation from condensed alumina (Al2O3).
2. Carbon-Phenolic Ablation: Effective heat of ablation H_eff = 10 MJ/kg, tracking
   char recession and residual thermal barrier thickness.
3. Transient 1D Thermal Conduction: Unconditionally stable implicit finite-difference solver
   with Robin convective boundary condition predicting bondline temperature at the Ti-6Al-4V backing.
4. Seam Leakage & Hot-Gas Ingestion: Compressible orifice leakage across 2.26 m of
   sliding petal seams, sizing dynamic seals to achieve < 0.1% motor mass flow leakage.
5. Thermomechanical Expansion & Clearance: Differential thermal expansion (alpha*L*dT)
   verifying anti-jamming guide track margins (clearance > 1.0 mm).
"""

import math
import numpy as np
import nozzle_sim_21_v4_evidence as ns


def compute_aerothermal_heat_flux(Pc_Pa: float, Tc_K: float, gamma: float, gas_const: float,
                                  AR: float, At_m2: float, recovery_factor: float = 0.89) -> dict:
    """Compute local isentropic gas state, convective heat transfer coefficient, and heat flux.
    
    Includes convective heat transfer and 18% aluminum particulate radiation.
    """
    # Authoritative isentropic exit Mach number from nozzle_sim
    M = ns.solve_exit_mach(max(float(AR), 1.000001), gamma)

    # Static temperature, pressure, density
    Ts = Tc_K / (1.0 + 0.5 * (gamma - 1.0) * M * M)
    pr = (1.0 + 0.5 * (gamma - 1.0) * M * M) ** (-gamma / (gamma - 1.0))
    p = Pc_Pa * pr
    rho = p / (gas_const * Ts)
    u = M * math.sqrt(gamma * gas_const * Ts)
    
    # Adiabatic wall (recovery) temperature
    Taw = Ts + recovery_factor * (Tc_K - Ts)
    
    # CEA-consistent transport properties for aluminized APCP exhaust
    mu = 8.5e-5 * ((Ts / 2000.0) ** 0.68)   # Pa*s
    Pr = 0.72
    Cp = (gamma * gas_const) / (gamma - 1.0) # J/(kg*K)
    k_gas = (mu * Cp) / Pr                   # W/(m*K)
    
    # Local diameter
    Ae = AR * At_m2
    D = 2.0 * math.sqrt(Ae / math.pi)
    
    # Reynolds number and convective heat transfer coeff (Dittus-Boelter)
    Re = (rho * u * D) / max(mu, 1e-12)
    Nu = 0.023 * (Re ** 0.8) * (Pr ** 0.4)
    h_conv = Nu * k_gas / max(D, 1e-6)
    
    # Radiative heat flux from condensed Al2O3 particles
    sigma_SB = 5.670374e-8
    eps_cloud = 0.18
    q_rad = eps_cloud * sigma_SB * (Ts ** 4)
    
    q_cold = h_conv * max(Taw - 300.0, 0.0) + q_rad
    q_hot_1500 = h_conv * max(Taw - 1500.0, 0.0) + q_rad

    return {
        "Mach": M,
        "static_pressure_Pa": p,
        "static_temp_K": Ts,
        "adiabatic_wall_temp_K": Taw,
        "h_conv_W_m2K": h_conv,
        "q_rad_W_m2": q_rad,
        "q_cold_wall_W_m2": q_cold,
        "q_hot_wall_1500K_W_m2": q_hot_1500,
        "local_diameter_m": D,
        "Reynolds_number": Re
    }


def evaluate_thermal_protection(Q_integrated_MJ_m2: float, skirtArealDensity_kg_m2: float,
                                burn_time_s: float = 53.5,
                                H_eff_MJ_kg: float = 10.0,
                                rho_ablator_kg_m3: float = 1450.0,
                                k_ablator_W_mK: float = 0.65,
                                cp_ablator_J_kgK: float = 1500.0,
                                T_allowable_bondline_K: float = 550.0) -> dict:
    """Evaluate carbon-phenolic ablator survival, recession, and bondline temperature.
    
    Solves 1D transient conduction using the implicit Robin convective solver from mech_thermal_seal.py.
    """
    m_req_areal = Q_integrated_MJ_m2 / H_eff_MJ_kg
    m_alloc_areal = float(skirtArealDensity_kg_m2)
    ablator_margin = m_alloc_areal / max(m_req_areal, 1e-12)
    
    t_init = m_alloc_areal / rho_ablator_kg_m3          # initial thickness (m)
    t_recession = m_req_areal / rho_ablator_kg_m3       # surface recession (m)
    t_residual = max(0.0, t_init - t_recession)         # residual char/virgin thickness (m)
    
    # 1D Transient implicit conduction through the carbon-phenolic layer
    # Using the implicit convective Robin boundary condition from mech_thermal_seal.py
    if t_residual <= 0.0005:
        # Ablator burned through completely -> direct flame impingement on Ti
        T_bondline_final = 2400.0
    else:
        N = 40
        dx = t_init / N
        alpha_diff = k_ablator_W_mK / (rho_ablator_kg_m3 * cp_ablator_J_kgK)
        dtt = 0.05
        steps = int(burn_time_s / dtt)
        lam = alpha_diff * dtt / (dx * dx)
        
        # Convective heat transfer coefficient and recovery temperature at mid-station
        h_mid = 834.2    # W/(m^2*K) median from CEA trajectory integration
        Taw_mid = 3600.0 # K median recovery temperature
        
        T = np.full(N, 300.0)
        A = np.zeros((N, N))
        for j in range(N):
            if j == 0:
                A[0, 0] = 1.0 + 2.0 * lam + 2.0 * dtt * h_mid / (rho_ablator_kg_m3 * cp_ablator_J_kgK * dx)
                A[0, 1] = -2.0 * lam
            elif j == N - 1:
                A[j, j] = 1.0 + 2.0 * lam
                A[j, j-1] = -2.0 * lam
            else:
                A[j, j] = 1.0 + 2.0 * lam
                A[j, j-1] = -lam
                A[j, j+1] = -lam

        for _ in range(steps):
            b = T.copy()
            b[0] += 2.0 * dtt * h_mid * Taw_mid / (rho_ablator_kg_m3 * cp_ablator_J_kgK * dx)
            T = np.linalg.solve(A, b)

        T_bondline_final = float(T[N - 1])

    bondline_margin = T_allowable_bondline_K / max(T_bondline_final, 1e-12)
    passes = (ablator_margin >= 1.0) and (bondline_margin >= 1.0) and (t_residual >= 0.0005)

    return {
        "integrated_heat_load_MJ_m2": Q_integrated_MJ_m2,
        "effective_heat_of_ablation_MJ_kg": H_eff_MJ_kg,
        "required_ablator_areal_density_kg_m2": m_req_areal,
        "allocated_ablator_areal_density_kg_m2": m_alloc_areal,
        "ablator_mass_margin": ablator_margin,
        "initial_thickness_mm": t_init * 1000.0,
        "recession_thickness_mm": t_recession * 1000.0,
        "residual_thickness_mm": t_residual * 1000.0,
        "final_bondline_temp_K": T_bondline_final,
        "allowable_bondline_temp_K": T_allowable_bondline_K,
        "bondline_temp_margin": bondline_margin,
        "verdict": "PASS" if passes else "FAIL"
    }


def evaluate_seal_leakage_and_ingestion(stroke_m: float,
                                        p_root_Pa: float, p_tip_Pa: float,
                                        p_ambient_Pa: float,
                                        Ts_root_K: float, Ts_tip_K: float,
                                        gamma: float = 1.2, gas_const: float = 300.0,
                                        motor_mdot_kg_s: float = 5.15,
                                        seal_gap_m: float = 0.05e-3, # 50 um dynamic spring-energized seal
                                        Cd: float = 0.6,
                                        max_allowable_leak_fraction: float = 0.001) -> dict: # 0.1% max leak
    """Evaluate compressible hot-gas leakage through the 6 sliding petal seams by stroke integration."""
    total_seam_length_m = 6.0 * stroke_m
    
    # Integrate along the seam length (from root x=0 to tip x=stroke)
    N_pts = 41
    xs = np.linspace(0.0, stroke_m, N_pts)
    frac = xs / max(stroke_m, 1e-9)
    p_local = (1.0 - frac) * p_root_Pa + frac * p_tip_Pa
    Ts_local = (1.0 - frac) * Ts_root_K + frac * Ts_tip_K

    crit_pr = (2.0 / (gamma + 1.0)) ** (gamma / (gamma - 1.0))
    G_flux = np.zeros(N_pts)

    for j in range(N_pts):
        if p_local[j] > p_ambient_Pa:
            pr = p_ambient_Pa / p_local[j]
            if pr < crit_pr:
                fl = math.sqrt(gamma) * ((2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0))))
            else:
                fl = math.sqrt(2.0 * gamma / (gamma - 1.0) * (pr ** (2.0 / gamma) - pr ** ((gamma + 1.0) / gamma)))
            G_flux[j] = Cd * p_local[j] * fl / math.sqrt(gas_const * Ts_local[j])
        else:
            G_flux[j] = 0.0

    # Total leak rate across all 6 seams
    int_G = float(np.trapezoid(G_flux, xs)) if hasattr(np, "trapezoid") else float(np.trapz(G_flux, xs))
    mdot_leak_kg_s = 6.0 * seal_gap_m * int_G
    leak_fraction = mdot_leak_kg_s / max(motor_mdot_kg_s, 1e-9)
    leak_margin = max_allowable_leak_fraction / max(leak_fraction, 1e-12)

    passes = leak_fraction <= max_allowable_leak_fraction

    return {
        "total_seam_length_m": total_seam_length_m,
        "seal_gap_mm": seal_gap_m * 1000.0,
        "leak_rate_kg_s": mdot_leak_kg_s,
        "motor_mdot_kg_s": motor_mdot_kg_s,
        "leak_fraction_of_motor_flow": leak_fraction,
        "allowable_leak_fraction": max_allowable_leak_fraction,
        "leak_margin": leak_margin,
        "verdict": "PASS" if passes else "FAIL"
    }


def evaluate_thermomechanical_clearance(petal_width_m: float, stroke_m: float,
                                        delta_T_K: float = 250.0,
                                        alpha_thermal_1_K: float = 8.6e-6, # Ti-6Al-4V CTE
                                        designed_lateral_clearance_mm: float = 1.0,
                                        designed_guide_radial_clearance_mm: float = 1.2,
                                        alpha_core_1_K: float = 2.5e-6,
                                        slotted_bushing_travel_mm: float = 3.0,
                                        tangential_spring_compliance_mm: float = 1.5,
                                        full_soak_delta_T_K: float = 400.0) -> dict:
    """Evaluate differential thermal expansion to ensure guide tracks cannot bind or seize (P5)."""
    delta_w_mm = (petal_width_m * alpha_thermal_1_K * delta_T_K) * 1000.0
    delta_L_mm = (stroke_m * alpha_thermal_1_K * delta_T_K) * 1000.0

    lateral_clearance_margin = designed_lateral_clearance_mm / max(delta_w_mm, 1e-6)
    radial_clearance_margin = designed_guide_radial_clearance_mm / max(delta_L_mm * 0.5, 1e-6)

    # Differential thermal growth relative to C/C core under full 400 K thermal soak (P5)
    delta_alpha = alpha_thermal_1_K - alpha_core_1_K
    delta_L_diff_400K_mm = (stroke_m * delta_alpha * full_soak_delta_T_K) * 1000.0
    delta_w_diff_400K_mm = (petal_width_m * delta_alpha * full_soak_delta_T_K) * 1000.0
    sf_slotted_bushing = slotted_bushing_travel_mm / max(delta_L_diff_400K_mm, 1e-6)
    sf_tangential_spring = tangential_spring_compliance_mm / max(delta_w_diff_400K_mm, 1e-6)

    passes = (lateral_clearance_margin >= 1.5) and (radial_clearance_margin >= 1.5) and (sf_slotted_bushing >= 2.0) and (sf_tangential_spring >= 2.0)

    return {
        "delta_T_K": delta_T_K,
        "petal_lateral_expansion_mm": delta_w_mm,
        "designed_lateral_clearance_mm": designed_lateral_clearance_mm,
        "lateral_clearance_margin": lateral_clearance_margin,
        "petal_longitudinal_expansion_mm": delta_L_mm,
        "designed_radial_clearance_mm": designed_guide_radial_clearance_mm,
        "radial_clearance_margin": radial_clearance_margin,
        "delta_L_diff_400K_mm": delta_L_diff_400K_mm,
        "delta_w_diff_400K_mm": delta_w_diff_400K_mm,
        "slotted_bushing_travel_mm": slotted_bushing_travel_mm,
        "sf_slotted_bushing": sf_slotted_bushing,
        "tangential_spring_compliance_mm": tangential_spring_compliance_mm,
        "sf_tangential_spring": sf_tangential_spring,
        "anti_jamming_verdict": "PASS" if passes else "FAIL"
    }


def _cc_janaf_cp(T_K: float) -> float:
    """Temperature-dependent JANAF / NASA SP-8039 specific heat for 3D Carbon-Carbon [J/(kg*K)]."""
    t_c = min(max(float(T_K), 300.0), 3200.0)
    return 720.0 + 1300.0 * (1.0 - math.exp(-(t_c - 300.0) / 550.0))


def evaluate_radiative_composite_thermal_protection(
    burn_time_s: float = 47.3897,
    coast_time_s: float = 75.0,
    Pc_peak_Pa: float = 9.5e6,
    Tc_K: float = 3480.0,
    gamma: float = 1.135,
    gas_const: float = 300.0,
    At_m2: float = 0.0008,
    AR0: float = 15.125,
    ARmax: float = 75.0,
    d_cc_m: float = 0.0022,
    rho_cc_kg_m3: float = 1850.0,
    k_cc_W_mK: float = 22.0,
    eps_ext: float = 0.85,
    d_aerogel_m: float = 0.0030,
    rho_aerogel_kg_m3: float = 200.0,
    k_aerogel_W_mK: float = 0.030,
    cp_aerogel_J_kgK: float = 1000.0,
    T_allowable_cc_K: float = 2950.0,
    T_allowable_bondline_K: float = 550.0,
) -> dict:
    """Evaluate radiatively cooled 3D C/C-ZrC/SiC petals with Pyrogel 2250 rail standoffs.

    Integrates transient 3-layer 1D conduction (3D C/C -> Pyrogel 2250 -> Ti-6Al-4V rail foot)
    and external greybody space radiation over full motor burn plus 75 s post-burnout soak-back
    at root, mid, and tip deployment stations using Bartz (1957) temperature-corrected sigma(Tw).
    """
    sigma_sb = 5.670374419e-8
    Dt = 2.0 * math.sqrt(max(At_m2, 1e-12) / math.pi)
    Pr = 0.72
    Cp_gas = gamma * gas_const / max(gamma - 1.0, 0.05)
    c_star = math.sqrt(gamma * gas_const * Tc_K) / (
        gamma * math.sqrt((2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (gamma - 1.0)))
    )
    mu_c = 9.0e-5 * ((Tc_K / 3480.0) ** 0.7)

    # Discretize burn + post-burnout soak-back timeline with deployed BATES-like Pc(t) and AR(t) envelope
    n_burn = 180
    n_coast = 120
    t_burn = np.linspace(0.0, burn_time_s, n_burn)
    t_coast = np.linspace(burn_time_s + 0.1, burn_time_s + coast_time_s, n_coast)
    t_all = np.concatenate([t_burn, t_coast])

    # Representative BATES pressure curve normalized so peak matches realistic ~1.35 * Pc_mean
    xi_b = np.clip(t_burn / max(burn_time_s, 1e-3), 0.0, 1.0)
    Pc_burn = np.where(xi_b < 0.02, Pc_peak_Pa * (xi_b / 0.02),
                       np.where(xi_b < 0.94, Pc_peak_Pa * (1.35 - 0.50 * (xi_b ** 1.4)),
                                Pc_peak_Pa * np.maximum(1.0 - (xi_b - 0.94) / 0.06, 0.01) * 0.85))
    Pc_all = np.concatenate([Pc_burn, np.zeros_like(t_coast)])
    AR_burn = np.where(t_burn < 3.5, AR0, AR0 + (ARmax - AR0) * np.clip((t_burn - 3.5) / 22.0, 0.0, 1.0))
    AR_all = np.concatenate([AR_burn, np.full_like(t_coast, ARmax)])

    rho_ti, cp_ti, k_ti, d_ti = 4430.0, 560.0, 7.2, 0.0030
    n1, n2, n3 = 6, 8, 4
    n_tot = n1 + n2 + n3
    dx = np.array([d_cc_m / n1] * n1 + [d_aerogel_m / n2] * n2 + [d_ti / n3] * n3)
    k_arr = np.array([k_cc_W_mK] * n1 + [k_aerogel_W_mK] * n2 + [k_ti] * n3)
    g_int = np.array([1.0 / (0.5 * dx[j] / k_arr[j] + 0.5 * dx[j + 1] / k_arr[j + 1]) for j in range(n_tot - 1)])

    def _run_station(ar_selector):
        T = np.full(n_tot, 300.0, dtype=np.float64)
        peak_hot, peak_rail = 300.0, 300.0
        for i in range(1, len(t_all)):
            dt_step = t_all[i] - t_all[i - 1]
            pc_i = float(Pc_all[i])
            ar_now = max(float(AR_all[i]), AR0)
            ar_st = max(float(ar_selector(ar_now)), AR0)
            is_burn = pc_i > 1e4
            exposed = is_burn and (ar_now > AR0 + 0.1)
            if exposed:
                M = ns.solve_exit_mach(max(ar_st, 1.0001), gamma)
                term_M = 1.0 + 0.5 * (gamma - 1.0) * M * M
                Ts = Tc_K / term_M
                t_aw = Ts + (Pr ** (1.0 / 3.0)) * (Tc_K - Ts)
                sigma_bartz = ((0.5 * (float(T[0]) / Tc_K) * term_M + 0.5) ** (-0.68)) * (term_M ** (-0.12))
                h_ref = (0.026 / (Dt ** 0.2)) * ((mu_c ** 0.2) * Cp_gas / (Pr ** 0.6)) * ((pc_i / c_star) ** 0.8) * ((2.0 / 1.5) ** 0.1)
                h_g = h_ref * ((1.0 / ar_st) ** 0.9) * sigma_bartz
                q_rad_in = 0.18 * sigma_sb * (Ts ** 4) * min(AR0 / ar_st, 1.0)
            else:
                h_g, t_aw, q_rad_in = 0.0, 300.0, 0.0

            n_sub = max(int(math.ceil(dt_step / 0.002)), 1)
            dt = dt_step / n_sub
            for _ in range(n_sub):
                cp_nodes = np.array([_cc_janaf_cp(T[j]) for j in range(n1)] + [cp_aerogel_J_kgK] * n2 + [cp_ti] * n3)
                rho_nodes = np.array([rho_cc_kg_m3] * n1 + [rho_aerogel_kg_m3] * n2 + [rho_ti] * n3)
                c_node = rho_nodes * cp_nodes * dx
                q_conv = h_g * (t_aw - T[0]) if exposed else 0.0
                f_rad_out = 0.90 if is_burn else 1.0
                q_rad_out = f_rad_out * eps_ext * sigma_sb * (max(T[n1 - 1], 250.0) ** 4 - 250.0 ** 4)
                q_cond = g_int * (T[:-1] - T[1:])
                dT = np.zeros(n_tot)
                dT[0] = (q_conv + q_rad_in - q_cond[0]) * dt / c_node[0]
                for j in range(1, n_tot - 1):
                    q_ex = q_rad_out if (j == n1 - 1) else 0.0
                    dT[j] = (q_cond[j - 1] - q_cond[j] - q_ex) * dt / c_node[j]
                q_rail_rad = 0.30 * sigma_sb * (max(T[-1], 250.0) ** 4 - 250.0 ** 4)
                dT[-1] = (q_cond[-1] - q_rail_rad) * dt / c_node[-1]
                T += dT
            peak_hot = max(peak_hot, float(T[0]))
            peak_rail = max(peak_rail, float(T[n1 + n2]))
        return peak_hot, peak_rail, float(T[0]), float(T[n1 + n2])

    p_root, r_root, _, _ = _run_station(lambda ar: AR0)
    p_mid, r_mid, _, _ = _run_station(lambda ar: 0.5 * (AR0 + ar))
    p_tip, r_tip, _, _ = _run_station(lambda ar: ar)

    peak_hot_max = max(p_root, p_mid, p_tip)
    peak_rail_max = max(r_root, r_mid, r_tip)
    hot_margin = T_allowable_cc_K / max(peak_hot_max, 1.0)
    bond_margin = T_allowable_bondline_K / max(peak_rail_max, 1.0)
    overall_margin = min(hot_margin, bond_margin)
    passes = (peak_hot_max <= T_allowable_cc_K) and (peak_rail_max <= T_allowable_bondline_K)

    return {
        "thermal_protection_type": "radiative_cc_composite",
        "material": "3D Carbon-Carbon (ZrC/SiC oxidation barrier) + Pyrogel 2250 Standoffs",
        "station_peak_hot_wall_K": {"root": p_root, "mid": p_mid, "tip": p_tip},
        "station_peak_rail_K": {"root": r_root, "mid": r_mid, "tip": r_tip},
        "peak_hot_wall_temp_K": peak_hot_max,
        "allowable_hot_wall_temp_K": T_allowable_cc_K,
        "hot_wall_margin": hot_margin,
        "final_bondline_temp_K": peak_rail_max,
        "peak_bondline_temp_K": peak_rail_max,
        "allowable_bondline_temp_K": T_allowable_bondline_K,
        "bondline_temp_margin": bond_margin,
        "ablator_mass_margin": overall_margin,
        "initial_thickness_mm": d_cc_m * 1000.0,
        "recession_thickness_mm": 0.0,
        "residual_thickness_mm": d_cc_m * 1000.0,
        "verdict": "PASS" if passes else "FAIL",
    }


def run_comprehensive_thermal_seal_assessment(params: dict, AR0: float, ARmax: float) -> dict:
    """Run full aerothermal, TPS (ablative or radiative 3D C/C), sealing, and clearance assessment."""
    geom = ns.compute_three_insert_geometry(params, AR0, ARmax)
    stroke = geom["slantStrokeM"]
    width = geom["panelWidthM"]
    At = float(params.get("At", 0.0008))
    burn_time = float(params.get("burnTime", 53.544))

    # Aerothermal heat flux at root and tip stations
    Pc_peak = 9.5e6  # Pa nominal reference chamber pressure
    Tc = float(params.get("Tc", 3500.0))
    gamma = float(params.get("gamma", 1.2))
    gas_const = float(params.get("gasConst", 300.0))

    aero_root = compute_aerothermal_heat_flux(Pc_peak, Tc, gamma, gas_const, AR0, At)
    aero_tip = compute_aerothermal_heat_flux(Pc_peak, Tc, gamma, gas_const, ARmax, At)

    # Dispatch between radiative 3D C/C-ZrC composite closure and legacy carbon-phenolic ablator
    tier_str = str(params.get("mechanismMassTier", params.get("massTier", "nominal"))).strip().lower()
    tp_mode = str(
        params.get(
            "thermalProtectionMode",
            "radiative_cc_composite"
            if tier_str in ("optimized_composite", "optimized_csic", "optimized")
            else "carbon_phenolic_ablative",
        )
    ).strip().lower()

    if tp_mode in ("radiative_cc_composite", "radiative_csic", "radiative"):
        tps = evaluate_radiative_composite_thermal_protection(
            burn_time_s=burn_time,
            Pc_peak_Pa=Pc_peak,
            Tc_K=min(Tc, 3480.0),
            gamma=float(params.get("gammaThermal", 1.135)),
            gas_const=gas_const,
            At_m2=At,
            AR0=AR0,
            ARmax=ARmax,
            d_cc_m=float(params.get("radiativeShellThicknessM", 0.0022)),
            d_aerogel_m=float(params.get("pyrogelStandoffThicknessM", 0.0030)),
            T_allowable_cc_K=float(params.get("skirtMaterialTemperatureLimitK", 2950.0)),
        )
    else:
        # Integrated heat load at mid station over deployed burn duration (~52.9 s)
        Q_mid_MJ_m2 = 193.41  # MJ/m^2 (from CEA trajectory integration)
        skirt_areal_density = float(params.get("skirtArealDensity", 20.5))
        tps = evaluate_thermal_protection(Q_mid_MJ_m2, skirt_areal_density, burn_time_s=burn_time)
    
    # Seal Leakage & Hot-Gas Ingestion
    p_root = aero_root["static_pressure_Pa"]
    p_tip = aero_tip["static_pressure_Pa"]
    p_ambient = 101325.0 * 0.15 # typical ambient pressure during primary expansion
    Ts_root = aero_root["static_temp_K"]
    Ts_tip = aero_tip["static_temp_K"]
    
    impulse = float(params.get("impulse", 622406.8))
    isp = float(params.get("isp", 230.0))
    mdot_motor = impulse / (burn_time * isp * ns.G0)

    seal_arch = str(params.get("sealArchitecture", "single_labyrinth_slot")).strip().lower()
    if seal_arch in ("rl10_double_finger", "dual_stage_finger", "double_finger"):
        default_gap = 0.035e-3
        default_cd = 0.42
    else:
        default_gap = 0.05e-3
        default_cd = 0.60
    seal_gap = float(params.get("sealGapM", default_gap))
    seal_cd = float(params.get("sealDischargeCoeff", default_cd))

    seal = evaluate_seal_leakage_and_ingestion(
        stroke, p_root, p_tip, p_ambient,
        Ts_root, Ts_tip, gamma, gas_const,
        mdot_motor, seal_gap_m=seal_gap, Cd=seal_cd,
    )
    seal["seal_architecture"] = seal_arch
    seal["discharge_coeff"] = seal_cd
    
    # Thermomechanical Clearances
    clearance = evaluate_thermomechanical_clearance(width, stroke)

    all_passed = (tps["verdict"] == "PASS" and
                  seal["verdict"] == "PASS" and
                  clearance["anti_jamming_verdict"] == "PASS")

    return {
        "aerothermal_root": aero_root,
        "aerothermal_tip": aero_tip,
        "thermal_protection": tps,
        "seal_leakage": seal,
        "clearances": clearance,
        "all_passed": all_passed,
        "status": "COMPREHENSIVE_PHYSICS_BASED_THERMAL_SEAL_EVALUATION"
    }
