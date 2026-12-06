import os
import sys

def main():
    with open('primary_mission_config.py', 'r', encoding='utf-8') as f:
        content = f.read().rstrip()

    section_38 = '''


# ===========================================================================
# Section 38: Nozzle Exit Plane Asymmetric Boundary-Layer Relaminarization & Dynamic Viscous Separation Inception Model
# Grounded in:
#   1. NASA SP-8120: "Liquid Rocket Engine Nozzles", NASA Space Vehicle Design Criteria, 1976.
#   2. Green, J. E., "Prediction of Boundary Layer Relaminarization Under Strong Favorable Pressure Gradients",
#      Aeronautical Research Council R&M No. 3705, 1973.
#   3. Bradshaw, P., "Compressible Turbulent Shear Layers", Annual Review of Fluid Mechanics, Vol. 9, 1977.
#   4. Schmucker, R. H., "Flow Separation in Overexpanded Rocket Nozzles", NASA TM X-64790, 1973.
#   5. Summerfield, M., Foster, C. R., and Swan, W. C., "Flow Separation in Overexpanded Supersonic Exhaust Nozzles",
#      Jet Propulsion, Vol. 24, No. 5, 1954, pp. 319–321.
#   6. Kays, W. M., and Crawford, M. E., "Convective Heat and Mass Transfer", McGraw-Hill, 1993.
# ===========================================================================

DEFAULT_ENABLE_BOUNDARY_LAYER_RELAMINARIZATION: bool = False
DEFAULT_RELAMINARIZATION_ACCELERATION_PARAM_ONSET: float = 2.0e-6 # K onset threshold (Green 1973)
DEFAULT_RELAMINARIZATION_ACCELERATION_PARAM_CRIT: float = 3.0e-6  # Critical K threshold for full relaminarization
DEFAULT_RELAMINARIZATION_ACCELERATION_PARAM_FULL: float = 4.0e-6  # Saturated relaminarization threshold
DEFAULT_TURBULENT_SEPARATION_PRESSURE_RATIO: float = 0.30        # Nominal Schmucker/Summerfield ratio P_sep/P_a
DEFAULT_RELAMINARIZATION_SEPARATION_RATIO_BOOST: float = 0.35    # Boost factor Delta_relam (+35% earlier separation)
DEFAULT_SEPARATION_ASYMMETRY_FACTOR: float = 0.06                # Azimuthal asymmetry fraction (NASA SP-8120)
DEFAULT_DYNAMIC_VISCOSITY_PA_S: float = 5.0e-5                   # Typical exhaust gas dynamic viscosity (Pa*s)
DEFAULT_NOZZLE_DIVERGENCE_LENGTH_M: float = 0.40                 # Supersonic bell divergence length (m)
DEFAULT_RELAM_SAFETY_MARGIN_THRESHOLD: float = 0.50              # NASA-STD-5001 MS >= 0.50 requirement


def compute_boundary_layer_acceleration_parameter(
    pc_pa: Union[float, np.ndarray],
    tc_k: float,
    mach_exit: Union[float, np.ndarray],
    ve_m_s: Union[float, np.ndarray],
    l_nozzle_m: float = DEFAULT_NOZZLE_DIVERGENCE_LENGTH_M,
    gas_constant_r: float = 300.0,
    gamma: float = 1.20,
    mu_pa_s: float = DEFAULT_DYNAMIC_VISCOSITY_PA_S,
) -> Union[float, np.ndarray]:
    """
    Computes the non-dimensional boundary layer acceleration parameter K:
    K = (nu_e / U_e^2) * (dU/dx)
    Per Green (1973), Bradshaw (1977), and NASA SP-8120.
    """
    is_scalar = np.isscalar(pc_pa) and np.isscalar(mach_exit) and np.isscalar(ve_m_s)
    pc = np.atleast_1d(np.asarray(pc_pa, dtype=np.float64))
    me = np.atleast_1d(np.asarray(mach_exit, dtype=np.float64))
    ve = np.atleast_1d(np.asarray(ve_m_s, dtype=np.float64))

    tc = max(float(tc_k), 300.0)
    rg = max(float(gas_constant_r), 10.0)
    g = max(float(gamma), 1.05)
    l_div = max(float(l_nozzle_m), 0.05)
    mu = max(float(mu_pa_s), 1e-7)

    # Throat sonic velocity: a* = sqrt(gamma * R * T*) where T* = 2 / (gamma + 1) * Tc
    a_star = math.sqrt(g * rg * (tc * 2.0 / (g + 1.0)))
    du_dx = np.maximum(ve - a_star, 10.0) / l_div

    # Exit temperature Te and exit pressure Pe
    temp_ratio = 1.0 + 0.5 * (g - 1.0) * (me ** 2)
    te = tc / np.maximum(temp_ratio, 1.0)
    pe = pc * (np.maximum(temp_ratio, 1.0) ** (-g / (g - 1.0)))

    # Gas density and kinematic viscosity nu = mu / rho
    rho_e = pe / np.maximum(rg * te, 1e-3)
    nu_e = mu / np.maximum(rho_e, 1e-6)

    # Acceleration parameter K = (nu / U^2) * dU/dx
    ve_sq = np.maximum(ve ** 2, 1.0)
    k_param = (nu_e / ve_sq) * du_dx

    return float(k_param[0]) if is_scalar else k_param


def compute_relaminarization_fraction(
    k_parameter: Union[float, np.ndarray],
    k_onset: float = DEFAULT_RELAMINARIZATION_ACCELERATION_PARAM_ONSET,
    k_full: float = DEFAULT_RELAMINARIZATION_ACCELERATION_PARAM_FULL,
) -> Union[float, np.ndarray]:
    """
    Computes relaminarization fraction chi_relam in [0.0, 1.0] indicating boundary layer state:
    chi_relam = 0.0 -> Fully turbulent boundary layer
    chi_relam = 1.0 -> Fully relaminarized boundary layer
    """
    is_scalar = np.isscalar(k_parameter)
    k = np.atleast_1d(np.asarray(k_parameter, dtype=np.float64))
    k_on = max(float(k_onset), 1e-8)
    k_fl = max(float(k_full), k_on + 1e-8)

    chi = np.clip((k - k_on) / (k_fl - k_on), 0.0, 1.0)
    return float(chi[0]) if is_scalar else chi


def compute_effective_separation_pressure_ratio(
    mach_exit: Union[float, np.ndarray],
    chi_relam: Union[float, np.ndarray],
    base_turbulent_ratio: float = DEFAULT_TURBULENT_SEPARATION_PRESSURE_RATIO,
    boost_factor: float = DEFAULT_RELAMINARIZATION_SEPARATION_RATIO_BOOST,
) -> Union[float, np.ndarray]:
    """
    Computes the effective flow separation pressure ratio (P_sep / P_a)_eff considering
    turbulent Schmucker criterion and relaminarization fragility boost per Green & Schmucker.
    """
    is_scalar = np.isscalar(mach_exit) and np.isscalar(chi_relam)
    me = np.atleast_1d(np.asarray(mach_exit, dtype=np.float64))
    chi = np.atleast_1d(np.asarray(chi_relam, dtype=np.float64))

    # Base turbulent Schmucker separation ratio: P_sep/P_a ~ (1.88 * M - 1)^(-0.64)
    # Clamped to reasonable physical range [0.20, 0.45]
    schmucker = np.clip((1.88 * np.maximum(me, 1.0) - 1.0) ** (-0.64), 0.20, 0.45)
    base_ratio = np.where(me > 1.2, schmucker, float(base_turbulent_ratio))

    boost = max(float(boost_factor), 0.0)
    eff_ratio = base_ratio * (1.0 + boost * chi)

    return float(eff_ratio[0]) if is_scalar else eff_ratio


def compute_boundary_layer_relaminarization_and_separation(
    t_series: np.ndarray,
    pc_series: np.ndarray,
    pa_series: np.ndarray,
    pe_series: np.ndarray,
    ve_series: np.ndarray,
    mach_exit_series: np.ndarray,
    exit_area_m2_series: np.ndarray,
    tc_k: float = 2600.0,
    gas_constant_r: float = 300.0,
    gamma: float = 1.20,
    l_nozzle_m: float = DEFAULT_NOZZLE_DIVERGENCE_LENGTH_M,
    mu_pa_s: float = DEFAULT_DYNAMIC_VISCOSITY_PA_S,
    k_onset: float = DEFAULT_RELAMINARIZATION_ACCELERATION_PARAM_ONSET,
    k_full: float = DEFAULT_RELAMINARIZATION_ACCELERATION_PARAM_FULL,
    boost_factor: float = DEFAULT_RELAMINARIZATION_SEPARATION_RATIO_BOOST,
    asymmetry_factor: float = DEFAULT_SEPARATION_ASYMMETRY_FACTOR,
    side_force_cap_n: float = 5000.0,
    enable_relam: bool = DEFAULT_ENABLE_BOUNDARY_LAYER_RELAMINARIZATION,
) -> Dict[str, Any]:
    """
    Evaluates dynamic nozzle boundary layer relaminarization, effective separation ratio,
    separation onset pressure, and asymmetric side forces across flight trajectory.
    """
    t = np.asarray(t_series, dtype=np.float64)
    n_pts = len(t)
    zero_arr = np.zeros(n_pts, dtype=np.float64)

    if not enable_relam or n_pts == 0:
        return {
            "accelerationParameterK": zero_arr,
            "relaminarizationFraction": zero_arr,
            "effectiveSeparationPressureRatio": np.full(n_pts, DEFAULT_TURBULENT_SEPARATION_PRESSURE_RATIO),
            "separationPressurePa": zero_arr,
            "asymmetricRelamSideForceN": zero_arr,
            "peakAccelerationParameterK": 0.0,
            "peakRelaminarizationFraction": 0.0,
            "peakEffectiveSeparationRatio": float(DEFAULT_TURBULENT_SEPARATION_PRESSURE_RATIO),
            "peakAsymmetricRelamSideForceN": 0.0,
            "relamSideLoadMarginOfSafety": 10.0,
            "isRelamSafe": True,
        }

    pc = np.asarray(pc_series, dtype=np.float64)
    pa = np.asarray(pa_series, dtype=np.float64)
    pe = np.asarray(pe_series, dtype=np.float64)
    ve = np.asarray(ve_series, dtype=np.float64)
    me = np.asarray(mach_exit_series, dtype=np.float64)
    ae = np.asarray(exit_area_m2_series, dtype=np.float64)

    # 1. Acceleration parameter K
    k_arr = compute_boundary_layer_acceleration_parameter(
        pc, tc_k, me, ve, l_nozzle_m=l_nozzle_m, gas_constant_r=gas_constant_r, gamma=gamma, mu_pa_s=mu_pa_s
    )

    # 2. Relaminarization fraction chi_relam
    chi_relam = compute_relaminarization_fraction(k_arr, k_onset=k_onset, k_full=k_full)

    # 3. Effective separation pressure ratio
    eff_sep_ratio = compute_effective_separation_pressure_ratio(
        me, chi_relam, boost_factor=boost_factor
    )

    # 4. Separation pressure threshold: P_sep = eff_ratio * Pa
    p_sep = eff_sep_ratio * pa

    # 5. Asymmetric wall separation side force (NASA SP-8120):
    # F_side = chi_relam * eta_asym * |Pa - Pe| * Ae
    delta_p = np.maximum(pa - pe, 0.0)
    eta = max(float(asymmetry_factor), 0.0)
    f_side = chi_relam * eta * delta_p * ae

    # Peak metrics
    peak_k = float(np.max(k_arr)) if n_pts > 0 else 0.0
    peak_chi = float(np.max(chi_relam)) if n_pts > 0 else 0.0
    peak_sep_ratio = float(np.max(eff_sep_ratio)) if n_pts > 0 else float(DEFAULT_TURBULENT_SEPARATION_PRESSURE_RATIO)
    peak_f_side = float(np.max(f_side)) if n_pts > 0 else 0.0

    # Margin of safety
    cap = max(float(side_force_cap_n), 100.0)
    ms_side = (cap / max(peak_f_side, 1e-6)) - 1.0 if peak_f_side > 0.0 else 10.0
    is_safe = bool(ms_side >= DEFAULT_RELAM_SAFETY_MARGIN_THRESHOLD)

    return {
        "accelerationParameterK": k_arr,
        "relaminarizationFraction": chi_relam,
        "effectiveSeparationPressureRatio": eff_sep_ratio,
        "separationPressurePa": p_sep,
        "asymmetricRelamSideForceN": f_side,
        "peakAccelerationParameterK": peak_k,
        "peakRelaminarizationFraction": peak_chi,
        "peakEffectiveSeparationRatio": peak_sep_ratio,
        "peakAsymmetricRelamSideForceN": peak_f_side,
        "relamSideLoadMarginOfSafety": ms_side,
        "isRelamSafe": is_safe,
    }


def compute_boundary_layer_relaminarization_params(
    enable_relaminarization: bool = True,
    k_onset: float = DEFAULT_RELAMINARIZATION_ACCELERATION_PARAM_ONSET,
    k_full: float = DEFAULT_RELAMINARIZATION_ACCELERATION_PARAM_FULL,
    boost_factor: float = DEFAULT_RELAMINARIZATION_SEPARATION_RATIO_BOOST,
    asymmetry_factor: float = DEFAULT_SEPARATION_ASYMMETRY_FACTOR,
    base_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate parameters dictionary configured with boundary layer relaminarization enabled."""
    p = dict(base_params) if base_params is not None else {}
    p["enableBoundaryLayerRelaminarization"] = bool(enable_relaminarization)
    p["relaminarizationKOnset"] = float(k_onset)
    p["relaminarizationKFull"] = float(k_full)
    p["relaminarizationSeparationRatioBoost"] = float(boost_factor)
    p["relaminarizationAsymmetryFactor"] = float(asymmetry_factor)
    return p
'''

    with open('primary_mission_config.py', 'w', encoding='utf-8') as f:
        f.write(content + section_38 + '\n')

    print("Section 38 appended cleanly.")

if __name__ == '__main__':
    main()
