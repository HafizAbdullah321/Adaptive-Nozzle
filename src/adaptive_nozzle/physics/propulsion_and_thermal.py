"""adaptive_nozzle.physics.propulsion_and_thermal

Solid motor internal ballistics, rail thermal clearance, ablative coupling, plume & internal
radiation, pogo thrust oscillation, compartment venting, propellant swirl, and slag retention.
"""

import math
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from adaptive_nozzle.config.constants import PETAL_WIDTH_MID_M, SLANT_STROKE_M
from adaptive_nozzle.physics.aerodynamics_and_gravity import STANDARD_GRAVITY

# =============================================================================
# 14. PETAL RAIL THERMAL CLEARANCE & COMPLIANCE SPECIFICATION (P5)
# =============================================================================
# Differential thermal expansion between Titanium Grade 5 (Ti-6Al-4V) sliding
# petals (alpha = 8.6e-6 1/K) and Carbon-Carbon / carbon-phenolic core substructure
# (alpha = 2.5e-6 1/K) over a Delta_T = 400 K full-burn thermal soak.
# Differential CTE:
#     Delta_alpha = alpha_ti - alpha_core = 6.1e-6 1/K
# Longitudinal differential expansion across max stroke (L = 0.500 m):
#     Delta_L_diff_max = Delta_alpha * L * Delta_T = 1.220 mm
# Longitudinal differential expansion across nominal AR75 stroke (L = 0.29417 m):
#     Delta_L_diff_nom = Delta_alpha * L * Delta_T = 0.718 mm
# Lateral differential expansion across petal panel width (w = 0.20971 m):
#     Delta_w_diff = Delta_alpha * w * Delta_T = 0.512 mm
# Compliance Hardware Design:
#   - Master fixed carriage at root transmits axial ball screw drive force.
#   - Slotted bushing carriage at forward/tip tracks provides 3.0 mm longitudinal slip travel (SF >= 2.0).
#   - Tangential floating preloaded spring packs provide 1.5 mm lateral compliance travel (SF >= 2.0).
PETAL_TITANIUM_CTE_1_K = 8.6e-6
CORE_CARBON_CARBON_CTE_1_K = 2.5e-6
DIFFERENTIAL_THERMAL_EXPANSION_COEFF_1_K = 6.1e-6
FULL_BURN_THERMAL_SOAK_DELTA_T_K = 400.0
SLOTTED_BUSHING_LONGITUDINAL_TRAVEL_MM = 3.0
TANGENTIAL_SPRING_COMPLIANCE_TRAVEL_MM = 1.5
TANGENTIAL_SPRING_STIFFNESS_N_MM = 200.0


def compute_differential_thermal_expansion(
    length_m: float,
    delta_T_K: float = FULL_BURN_THERMAL_SOAK_DELTA_T_K,
    alpha_ti: float = PETAL_TITANIUM_CTE_1_K,
    alpha_core: float = CORE_CARBON_CARBON_CTE_1_K,
) -> float:
    """Compute differential thermal expansion in meters between titanium petal and carbon core:
    Delta_L = (alpha_ti - alpha_core) * length_m * delta_T_K.
    """
    delta_alpha = float(alpha_ti) - float(alpha_core)
    return max(delta_alpha * float(length_m) * float(delta_T_K), 0.0)


def evaluate_petal_rail_thermal_clearance_compliance(
    stroke_m: float = SLANT_STROKE_M,
    width_m: float = PETAL_WIDTH_MID_M,
    delta_T_K: float = FULL_BURN_THERMAL_SOAK_DELTA_T_K,
    slotted_travel_mm: float = SLOTTED_BUSHING_LONGITUDINAL_TRAVEL_MM,
    spring_compliance_mm: float = TANGENTIAL_SPRING_COMPLIANCE_TRAVEL_MM,
    target_sf: float = 2.0,
) -> Dict[str, Any]:
    """Evaluate petal guide rail thermal clearance and compliance against differential thermal growth.
    Verifies that slotted bushing axial slip and lateral tangential spring compliance maintain
    anti-binding safety factors SF >= 2.0 under full Delta T = 400 K thermal soak.
    """
    delta_L_diff_m = compute_differential_thermal_expansion(stroke_m, delta_T_K)
    delta_L_diff_mm = delta_L_diff_m * 1000.0

    delta_w_diff_m = compute_differential_thermal_expansion(width_m, delta_T_K)
    delta_w_diff_mm = delta_w_diff_m * 1000.0

    sf_longitudinal = slotted_travel_mm / max(delta_L_diff_mm, 1e-6)
    sf_lateral = spring_compliance_mm / max(delta_w_diff_mm, 1e-6)
    governing_sf = min(sf_longitudinal, sf_lateral)

    passes = (sf_longitudinal >= target_sf) and (sf_lateral >= target_sf)

    return {
        "delta_T_soak_K": delta_T_K,
        "differential_cte_1_K": DIFFERENTIAL_THERMAL_EXPANSION_COEFF_1_K,
        "stroke_m": stroke_m,
        "delta_L_diff_mm": delta_L_diff_mm,
        "slotted_travel_allowable_mm": slotted_travel_mm,
        "sf_longitudinal": sf_longitudinal,
        "petal_width_m": width_m,
        "delta_w_diff_mm": delta_w_diff_mm,
        "spring_compliance_allowable_mm": spring_compliance_mm,
        "sf_lateral": sf_lateral,
        "governing_safety_factor": governing_sf,
        "required_sf": target_sf,
        "verdict": "PASS" if passes else "FAIL",
    }


# =============================================================================
# 15. SOLID MOTOR INTERNAL BALLISTICS: EROSIVE BURNING & TEMPERATURE SENSITIVITY (P6)
# =============================================================================
# Formulates internal ballistics refinements for BATES solid propellant grain:
# 1. Lenoir-Robillard Erosive Burning Model:
#    At motor ignition (t < 4 s), the port-to-throat area ratio A_port/At is at its
#    minimum, producing high core flow velocities (M_port > 0.20, G > G_crit).
#    Convective boundary-layer heat transfer enhances solid deflagration:
#        r_b = r_0 + Delta_r_erosive
#        Delta_r_erosive = alpha_er * (G^0.8 / D_port^0.2) * exp(-beta_er * rho_p * r_0 / G)
#    when core mass flux G = mdot / A_port > G_crit.
#    References:
#      - Lenoir, J. M., and Robillard, G., "A Mathematical Method to Predict the Effects
#        of Erosive Burning in Solid-Propellant Rockets", Proc. Combust. Inst., 1957.
#      - Sutton, G. P., and Biblarz, O., "Rocket Propulsion Elements", 9th Ed., Chapter 11.
#      - Greatrix, D. R., "Erosive Burning in Solid Rocket Motors", J. Propul. Power, 2007.
#
# 2. Propellant Bulk Temperature Sensitivity (sigma_p and pi_K):
#    Propellant burn rate coefficient scales with initial uniform grain temperature T0:
#        a(T0) = a_ref * exp(sigma_p * (T0 - T_ref))
#    where T_ref = 294.15 K (ambient standard), sigma_p = 0.0020 1/K.
#    Chamber pressure sensitivity at constant burn area:
#        pi_K = sigma_p / (1 - n) ~ 0.00308 1/K (for n = 0.35).
#    Operational qualification envelope:
#        T_cold = 253.15 K (-20 deg C): Delta Pc ~ -11.9%
#        T_hot  = 318.15 K (+45 deg C): Delta Pc ~ +7.7%
EROSIVE_BURNING_ENABLED_DEFAULT = False
LENOIR_ROBILLARD_ALPHA_SI = 6.0e-7           # m^2.6 / (s^0.2 * kg^0.8) (calibrated for 5% to 8% ignition spike)
LENOIR_ROBILLARD_BETA = 85.0                 # Transpiration damping factor
EROSIVE_CRITICAL_MASS_FLUX_KG_M2_S = 180.0   # G_crit threshold in kg/(m^2*s)

PROPELLANT_REFERENCE_TEMP_K = 294.15         # Standard reference temperature (+21 C)
PROPELLANT_TEMPERATURE_SENSITIVITY_SIGMA_P_1_K = 0.0020  # d(ln r)/dT0 at const Pc
PROPELLANT_PRESSURE_SENSITIVITY_PI_K = 0.0030769         # sigma_p / (1 - n) for n = 0.35


def compute_port_mass_flux(mdot_core_kg_s: float, r_port_m: float) -> float:
    """Compute propellant core mass flux G = mdot / A_port [kg/(m^2*s)]."""
    a_port = math.pi * (max(float(r_port_m), 1e-4) ** 2)
    return max(float(mdot_core_kg_s), 0.0) / a_port


def compute_lenoir_robillard_erosive_burn_rate(
    mass_flux_G: float,
    d_port_m: float,
    r0_base_m_s: float,
    rho_p_kg_m3: float = 1750.0,
    alpha_er: float = LENOIR_ROBILLARD_ALPHA_SI,
    beta_er: float = LENOIR_ROBILLARD_BETA,
    g_crit: float = EROSIVE_CRITICAL_MASS_FLUX_KG_M2_S,
) -> float:
    """Compute Lenoir-Robillard erosive burn rate augmentation Delta_r [m/s].
    If mass flux G <= G_crit, returns 0.0.
    """
    g = max(float(mass_flux_G), 0.0)
    if g <= g_crit:
        return 0.0
    d_port = max(float(d_port_m), 1e-4)
    r0 = max(float(r0_base_m_s), 1e-8)
    rho = max(float(rho_p_kg_m3), 1.0)

    # Transpiration blowing exponential damping
    arg = np.clip(beta_er * rho * r0 / g, 0.0, 50.0)
    exp_damping = math.exp(-arg)
    delta_r = alpha_er * (g ** 0.8) / (d_port ** 0.2) * exp_damping
    return max(delta_r, 0.0)


def compute_temperature_adjusted_burn_rate_a(
    a_ref: float,
    t0_k: float,
    sigma_p: float = PROPELLANT_TEMPERATURE_SENSITIVITY_SIGMA_P_1_K,
    t_ref_k: float = PROPELLANT_REFERENCE_TEMP_K,
) -> float:
    """Compute temperature-adjusted Saint-Robert burn rate coefficient a(T0):
    a(T0) = a_ref * exp(sigma_p * (T0 - T_ref)).
    """
    delta_t = float(t0_k) - float(t_ref_k)
    return float(a_ref) * math.exp(float(sigma_p) * delta_t)


def compute_temperature_adjusted_chamber_pressure(
    pc_ref_pa: float,
    t0_k: float,
    n: float = 0.35,
    sigma_p: float = PROPELLANT_TEMPERATURE_SENSITIVITY_SIGMA_P_1_K,
    t_ref_k: float = PROPELLANT_REFERENCE_TEMP_K,
) -> float:
    """Compute temperature-adjusted quasi-steady chamber pressure Pc(T0):
    Pc(T0) = Pc_ref * exp(pi_K * (T0 - T_ref))
    where pi_K = sigma_p / (1 - n).
    """
    pi_k = float(sigma_p) / (1.0 - float(n))
    delta_t = float(t0_k) - float(t_ref_k)
    return float(pc_ref_pa) * math.exp(pi_k * delta_t)


def evaluate_solid_motor_environmental_envelope(
    a_ref: float = 5.9e-6,
    pc_nominal_pa: float = 7.5e6,
    t_cold_k: float = 253.15,
    t_hot_k: float = 318.15,
    n: float = 0.35,
    sigma_p: float = PROPELLANT_TEMPERATURE_SENSITIVITY_SIGMA_P_1_K,
) -> Dict[str, Any]:
    """Evaluate solid motor ballistics across the extreme environmental operational envelope:
    Cold winter (-20 C) to hot desert (+45 C) launch conditions.
    """
    a_cold = compute_temperature_adjusted_burn_rate_a(a_ref, t_cold_k, sigma_p)
    a_hot = compute_temperature_adjusted_burn_rate_a(a_ref, t_hot_k, sigma_p)

    pc_cold = compute_temperature_adjusted_chamber_pressure(pc_nominal_pa, t_cold_k, n, sigma_p)
    pc_hot = compute_temperature_adjusted_chamber_pressure(pc_nominal_pa, t_hot_k, n, sigma_p)

    delta_pc_cold_pct = (pc_cold - pc_nominal_pa) / pc_nominal_pa * 100.0
    delta_pc_hot_pct = (pc_hot - pc_nominal_pa) / pc_nominal_pa * 100.0

    return {
        "t_ref_k": PROPELLANT_REFERENCE_TEMP_K,
        "t_cold_k": t_cold_k,
        "t_hot_k": t_hot_k,
        "sigma_p_1_K": sigma_p,
        "pi_k_1_K": sigma_p / (1.0 - n),
        "a_ref": a_ref,
        "a_cold": a_cold,
        "a_hot": a_hot,
        "pc_nominal_pa": pc_nominal_pa,
        "pc_cold_pa": pc_cold,
        "pc_hot_pa": pc_hot,
        "delta_pc_cold_pct": delta_pc_cold_pct,
        "delta_pc_hot_pct": delta_pc_hot_pct,
        "operational_envelope_passed": abs(delta_pc_cold_pct) < 15.0 and abs(delta_pc_hot_pct) < 15.0,
    }


# =============================================================================
# 31. CONTINUOUS ABLATIVE MASS EXPULSION TRAJECTORY COUPLING (NASA SP-8043 / SP-8039 / BARTZ)
# =============================================================================
# In solid rocket motors, extreme convective and radiative heat flux in the chamber,
# throat, and nozzle divergent section drives high-temperature thermochemical pyrolysis
# and surface recession of carbon-phenolic and graphite ablative liners (NASA SP-8043).
# The pyrolyzed resin and eroded carbon mass is expelled continuously into the supersonic
# exhaust stream throughout the burn duration.
#
# References:
#   1. NASA SP-8043: "Solid Rocket Motor Nozzles", NASA Space Vehicle Design Criteria (Chemical Propulsion), 1970.
#   2. NASA SP-8039: "Solid Rocket Motor Performance Analysis and Prediction", 1971.
#   3. Bartz, D. R., "A Simple Equation for Rapid Estimation of Rocket Nozzle Convective Heat Transfer Coefficients",
#      Jet Propulsion, Vol. 27, No. 1, 1957.
#   4. Sutton, G. P., & Biblarz, O., "Rocket Propulsion Elements", 9th ed., Wiley, 2017 (Sec. 14.3).

NOMINAL_ABLATIVE_MASS_LOSS_KG: float = 0.656       # Authoritative pyrolyzed and expelled liner mass during burn (NASA SP-8043)
DEFAULT_COUPLE_ABLATION_MASS: bool = False         # Master toggle (default False for exact backward compatibility)


def compute_ablative_mass_depletion(
    t: Union[float, np.ndarray],
    burn_time: float,
    total_ablation_mass_kg: float = NOMINAL_ABLATIVE_MASS_LOSS_KG,
    burned_fraction: Optional[Union[float, np.ndarray]] = None,
    enable_coupling: bool = True,
) -> Dict[str, Any]:
    """
    Computes dynamic continuous ablative mass loss depletion throughout the motor burn.

    If burned_fraction is provided (e.g. from integrated grain mdot), the ablation depletion
    tracks propellant mass consumption: m_abl(t) = total_ablation_mass_kg * burned_fraction(t).
    Otherwise, a smooth quasi-steady ablation depletion curve is evaluated based on normalized time:
    xi_b(t) = clamp(t / burn_time, 0, 1).

    Parameters:
        t: Time or array of times (s).
        burn_time: Total motor burn duration (s).
        total_ablation_mass_kg: Total mass of ablatant expelled over the burn (kg). Default 0.656 kg.
        burned_fraction: Optional precomputed propellant consumed fraction (0 to 1).
        enable_coupling: Whether ablative mass depletion is active. If False, returns 0.0 kg expelled.

    Returns:
        dict containing:
            - 'ablative_mass_expelled_kg': Instantaneous cumulative mass expelled (kg).
            - 'depletion_fraction': Instantaneous fraction of total ablation mass expelled (0 to 1).
            - 'ablation_rate_kg_s': Instantaneous mass loss rate (kg/s).
    """
    is_scalar = np.isscalar(t)
    t_arr = np.atleast_1d(np.asarray(t, dtype=np.float64))

    if not enable_coupling or total_ablation_mass_kg <= 0.0 or burn_time <= 1e-6:
        zero_mass = np.zeros_like(t_arr)
        if is_scalar:
            return {
                "ablative_mass_expelled_kg": 0.0,
                "depletion_fraction": 0.0,
                "ablation_rate_kg_s": 0.0,
            }
        return {
            "ablative_mass_expelled_kg": zero_mass,
            "depletion_fraction": zero_mass,
            "ablation_rate_kg_s": zero_mass,
        }

    if burned_fraction is not None:
        frac = np.clip(np.atleast_1d(np.asarray(burned_fraction, dtype=np.float64)), 0.0, 1.0)
    else:
        frac = np.clip(t_arr / max(burn_time, 1e-4), 0.0, 1.0)

    m_expelled = total_ablation_mass_kg * frac
    m_dot_abl = np.where(t_arr <= burn_time, total_ablation_mass_kg / max(burn_time, 1e-4), 0.0)

    if is_scalar:
        return {
            "ablative_mass_expelled_kg": float(m_expelled[0]),
            "depletion_fraction": float(frac[0]),
            "ablation_rate_kg_s": float(m_dot_abl[0]),
        }
    return {
        "ablative_mass_expelled_kg": m_expelled,
        "depletion_fraction": frac,
        "ablation_rate_kg_s": m_dot_abl,
    }


def compute_ablative_coupling_params(
    enable_coupling: bool = True,
    ablation_mass_kg: float = NOMINAL_ABLATIVE_MASS_LOSS_KG,
    base_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate parameters dictionary configured with continuous ablative mass loss coupling."""
    p = dict(base_params) if base_params is not None else {}
    p["coupleAblationMass"] = bool(enable_coupling)
    p["ablativeMassLossKg"] = float(ablation_mass_kg)
    return p


# ===========================================================================
# Section 35: Aft Plume Radiative Heat Transfer & External Skirt Thermal Radiation Cooling Model
# Grounded in:
#   1. NASA SP-8049: "Solid Rocket Motor Base-Heating", NASA Space Vehicle Design
#      Criteria (Chemical Propulsion), 1971.
#   2. Hottel, H. C., & Sarofim, A. F., "Radiative Transfer", McGraw-Hill, New York, 1967.
#   3. Siegel, R., & Howell, J. R., "Thermal Radiation Heat Transfer", 7th ed., CRC Press, 2020.
#   4. Edwards, D. K., & Babikian, D. S., "Radiation from a Solid Rocket Plume with Alumina Particles",
#      J. Thermophysics and Heat Transfer, Vol. 4, No. 3, 1990.
# ===========================================================================

DEFAULT_ENABLE_PLUME_RADIATION: bool = False
STEFAN_BOLTZMANN_CONSTANT: float = 5.670374419e-8    # W/(m^2 * K^4)
DEFAULT_PLUME_CORE_TEMPERATURE_K: float = 2450.0      # Exhaust plume participating core temperature (K)
DEFAULT_PLUME_EMISSIVITY: float = 0.82                # Effective alumina droplet cloud emissivity (0.75 - 0.90)
DEFAULT_SKIRT_EXTERNAL_EMISSIVITY: float = 0.85       # C/SiC or C/C refractory composite external emissivity
DEFAULT_PLUME_TO_SKIRT_VIEW_FACTOR: float = 0.20      # Geometric view factor from plume to aft skirt / base
DEFAULT_SKIRT_MAX_ALLOWABLE_TEMP_K: float = 1923.15   # 1650 deg C / 1923.15 K thermal limit for C/SiC
DEEP_SPACE_SINK_TEMPERATURE_K: float = 2.7            # Deep space blackbody radiation sink (K)
DEFAULT_CORE_INTERNAL_HEAT_FLUX_W_M2: float = 200_000.0 # ~200 kW/m^2 internal convection at exit station


def compute_plume_incident_radiation(
    plume_temperature_k: float = DEFAULT_PLUME_CORE_TEMPERATURE_K,
    view_factor: float = DEFAULT_PLUME_TO_SKIRT_VIEW_FACTOR,
    plume_emissivity: float = DEFAULT_PLUME_EMISSIVITY,
) -> float:
    """
    Computes incident radiative heat flux q_rad_in (W/m^2) from the incandescent aluminized plume
    impinging on the nozzle skirt and base cavity per NASA SP-8049:
    q_rad_in = F_p_to_s * sigma_SB * epsilon_plume * T_plume^4
    """
    f = max(float(view_factor), 0.0)
    eps = np.clip(float(plume_emissivity), 0.0, 1.0)
    t_p = max(float(plume_temperature_k), 0.0)
    q_in = f * STEFAN_BOLTZMANN_CONSTANT * eps * (t_p ** 4)
    return float(q_in)


def compute_skirt_reradiation(
    skirt_temperature_k: Union[float, np.ndarray],
    ambient_temperature_k: Union[float, np.ndarray] = DEEP_SPACE_SINK_TEMPERATURE_K,
    skirt_emissivity: float = DEFAULT_SKIRT_EXTERNAL_EMISSIVITY,
) -> Union[float, np.ndarray]:
    """
    Computes radiative heat flux q_rad_out (W/m^2) shed by the external refractory skirt surface
    to the ambient environment / deep space:
    q_rad_out = epsilon_skirt * sigma_SB * (T_skirt^4 - T_ambient^4)
    """
    is_scalar = np.isscalar(skirt_temperature_k)
    t_s = np.atleast_1d(np.asarray(skirt_temperature_k, dtype=np.float64))
    t_amb = np.atleast_1d(np.asarray(ambient_temperature_k, dtype=np.float64))
    eps = np.clip(float(skirt_emissivity), 0.0, 1.0)

    t_s_clamped = np.maximum(t_s, 0.0)
    t_amb_clamped = np.maximum(t_amb, 0.0)

    q_out = eps * STEFAN_BOLTZMANN_CONSTANT * (t_s_clamped ** 4 - t_amb_clamped ** 4)
    return float(q_out[0]) if is_scalar else q_out


def compute_skirt_thermal_equilibrium(
    plume_temperature_k: float = DEFAULT_PLUME_CORE_TEMPERATURE_K,
    internal_core_heat_flux_w_m2: float = DEFAULT_CORE_INTERNAL_HEAT_FLUX_W_M2,
    ambient_temperature_k: float = DEEP_SPACE_SINK_TEMPERATURE_K,
    view_factor: float = DEFAULT_PLUME_TO_SKIRT_VIEW_FACTOR,
    plume_emissivity: float = DEFAULT_PLUME_EMISSIVITY,
    skirt_emissivity: float = DEFAULT_SKIRT_EXTERNAL_EMISSIVITY,
) -> Dict[str, float]:
    """
    Computes steady-state radiative equilibrium temperature T_skirt_eq (K) of the refractory skirt
    where total incident heat equals outward radiative cooling to cold space:
    q_total_in = q_core_in + q_rad_in = epsilon_skirt * sigma_SB * (T_skirt^4 - T_ambient^4)
    """
    q_rad_in = compute_plume_incident_radiation(plume_temperature_k, view_factor, plume_emissivity)
    q_total_in = max(float(internal_core_heat_flux_w_m2), 0.0) + q_rad_in
    eps_s = np.clip(float(skirt_emissivity), 0.01, 1.0)
    t_amb = max(float(ambient_temperature_k), 0.0)

    # T_eq^4 = (q_total_in / (eps_s * sigma_SB)) + T_amb^4
    t_eq_4 = (q_total_in / (eps_s * STEFAN_BOLTZMANN_CONSTANT)) + (t_amb ** 4)
    t_skirt_eq = float(t_eq_4 ** 0.25)

    margin_k = DEFAULT_SKIRT_MAX_ALLOWABLE_TEMP_K - t_skirt_eq
    thermal_ms = margin_k / (DEFAULT_SKIRT_MAX_ALLOWABLE_TEMP_K - 298.15)
    is_safe = bool(t_skirt_eq <= DEFAULT_SKIRT_MAX_ALLOWABLE_TEMP_K)

    return {
        "incidentPlumeFluxKWm2": q_rad_in / 1000.0,
        "internalCoreFluxKWm2": float(internal_core_heat_flux_w_m2) / 1000.0,
        "totalIncidentFluxKWm2": q_total_in / 1000.0,
        "skirtEquilibriumTempK": t_skirt_eq,
        "skirtEquilibriumTempC": t_skirt_eq - 273.15,
        "maxAllowableTempK": DEFAULT_SKIRT_MAX_ALLOWABLE_TEMP_K,
        "thermalMarginK": margin_k,
        "thermalMarginOfSafety": thermal_ms,
        "isThermallySafe": is_safe,
    }


def compute_plume_radiation_params(
    enable_plume_radiation: bool = True,
    plume_temperature_k: float = DEFAULT_PLUME_CORE_TEMPERATURE_K,
    view_factor: float = DEFAULT_PLUME_TO_SKIRT_VIEW_FACTOR,
    skirt_emissivity: float = DEFAULT_SKIRT_EXTERNAL_EMISSIVITY,
    base_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate parameters dictionary configured with plume radiative heat transfer enabled."""
    p = dict(base_params) if base_params is not None else {}
    p["enablePlumeRadiation"] = bool(enable_plume_radiation)
    p["plumeTemperatureK"] = float(plume_temperature_k)
    p["plumeToSkirtViewFactor"] = float(view_factor)
    p["skirtExternalEmissivity"] = float(skirt_emissivity)
    return p


# ===========================================================================
# Section 36: Dynamic Structural Thrust Oscillation & Pogo Longitudinal Coupling Model
# Grounded in:
#   1. NASA SP-8079: "Prevention of Coupled Structure-Propulsion Instability (Pogo)",
#      NASA Space Vehicle Design Criteria (Structures), 1970.
#   2. Rubin, S., "Longitudinal Instability of Liquid Rockets Due to Propulsion Feedback (Pogo)",
#      Journal of Spacecraft and Rockets, Vol. 3, No. 8, 1966, pp. 1188–1195.
#   3. NASA SP-8007: "Buckling of Thin-Walled Circular Cylinders", NASA Space Vehicle Design Criteria, 1968.
#   4. Flandro, G. A., "Vortex Driving Mechanism in Oscillatory Rocket Flows",
#      Journal of Propulsion and Power, Vol. 2, No. 3, 1986.
# ===========================================================================

DEFAULT_ENABLE_THRUST_OSCILLATION: bool = False
DEFAULT_POGO_AMPLITUDE_FRACTION: float = 0.025         # Nominal 2.5% baseline thrust oscillation amplitude
DEFAULT_COMBUSTION_ACOUSTIC_FREQ_HZ: float = 28.0      # Fundamental longitudinal pogo/acoustic frequency (Hz)
DEFAULT_VEHICLE_STRUCTURAL_STIFFNESS_N_M: float = 3.5e6 # Effective vehicle longitudinal spring constant k_axial (N/m)
DEFAULT_STRUCTURAL_DAMPING_RATIO: float = 0.020        # Typical structural modal damping zeta = 2.0% (Q_max = 25)
DEFAULT_POGO_SAFETY_MARGIN_THRESHOLD: float = 0.50     # NASA-STD-5001 MS >= 0.50 requirement
DEFAULT_ACTUATOR_HOLDING_FORCE_N: float = 2000.0       # Holding/locking capacity of sleeve actuator (N)


def compute_vehicle_structural_frequency(
    mass_kg: Union[float, np.ndarray],
    k_axial: float = DEFAULT_VEHICLE_STRUCTURAL_STIFFNESS_N_M,
) -> Union[float, np.ndarray]:
    """
    Computes the instantaneous fundamental longitudinal structural natural frequency f_struct(t) (Hz)
    of the rocket vehicle as propellant mass is consumed:
    f_struct(t) = (1 / 2*pi) * sqrt(k_axial / m(t))
    Per NASA SP-8079 Eq. (4).
    """
    is_scalar = np.isscalar(mass_kg)
    m = np.atleast_1d(np.asarray(mass_kg, dtype=np.float64))
    m_clamped = np.maximum(m, 1.0)
    k = max(float(k_axial), 1000.0)

    f_struct = (1.0 / (2.0 * math.pi)) * np.sqrt(k / m_clamped)
    return float(f_struct[0]) if is_scalar else f_struct


def compute_dynamic_magnification_factor(
    f_struct_hz: Union[float, np.ndarray],
    f_pogo_hz: float = DEFAULT_COMBUSTION_ACOUSTIC_FREQ_HZ,
    zeta: float = DEFAULT_STRUCTURAL_DAMPING_RATIO,
) -> Union[float, np.ndarray]:
    """
    Computes the dynamic magnification factor (DMF) for a damped harmonic oscillator excited
    near resonant structural frequency per NASA SP-8079:
    DMF = 1 / sqrt( (1 - (f_struct / f_pogo)^2)^2 + (2 * zeta * (f_struct / f_pogo))^2 )
    Capped at resonance peak Q = 1 / (2 * zeta).
    """
    is_scalar = np.isscalar(f_struct_hz)
    f_s = np.atleast_1d(np.asarray(f_struct_hz, dtype=np.float64))
    f_p = max(float(f_pogo_hz), 0.1)
    z = np.clip(float(zeta), 0.001, 0.5)

    r = f_s / f_p
    denom_sq = ((1.0 - r ** 2) ** 2) + ((2.0 * z * r) ** 2)
    denom = np.sqrt(np.maximum(denom_sq, 1e-12))
    dmf = 1.0 / denom

    max_dmf = 1.0 / (2.0 * z)
    dmf_clamped = np.minimum(dmf, max_dmf)

    return float(dmf_clamped[0]) if is_scalar else dmf_clamped


def compute_thrust_oscillation(
    t_series: np.ndarray,
    thrust_mean: np.ndarray,
    mass_series: np.ndarray,
    amp_frac: float = DEFAULT_POGO_AMPLITUDE_FRACTION,
    f_pogo_hz: float = DEFAULT_COMBUSTION_ACOUSTIC_FREQ_HZ,
    k_axial: float = DEFAULT_VEHICLE_STRUCTURAL_STIFFNESS_N_M,
    zeta: float = DEFAULT_STRUCTURAL_DAMPING_RATIO,
    enable_oscillation: bool = True,
) -> Dict[str, Any]:
    """
    Computes dynamic thrust oscillation timeseries and pogo longitudinal structural metrics.
    """
    t = np.asarray(t_series, dtype=np.float64)
    f_mean = np.asarray(thrust_mean, dtype=np.float64)
    m = np.asarray(mass_series, dtype=np.float64)
    g0 = STANDARD_GRAVITY

    if not enable_oscillation or len(t) == 0:
        zeros = np.zeros_like(t)
        return {
            "fStructHz": compute_vehicle_structural_frequency(m, k_axial) if len(m) else zeros,
            "dynamicMagnificationFactor": np.ones_like(t),
            "oscillatoryThrustN": zeros,
            "totalDynamicThrustN": f_mean,
            "pogoDynamicAccelerationM_S2": zeros,
            "pogoDynamicG": zeros,
            "peakDynamicMagnificationFactor": 1.0,
            "peakPogoDynamicG": 0.0,
            "resonanceTimeS": None,
            "resonanceFrequencyHz": f_pogo_hz,
        }

    f_s = compute_vehicle_structural_frequency(m, k_axial)
    dmf = compute_dynamic_magnification_factor(f_s, f_pogo_hz, zeta)

    # Harmonic acoustic perturbation
    sin_term = np.sin(2.0 * math.pi * float(f_pogo_hz) * t)
    f_osc = f_mean * float(amp_frac) * dmf * sin_term

    # Instantaneous dynamic acceleration perturbation
    m_clamped = np.maximum(m, 1.0)
    a_pogo = np.abs(f_osc) / m_clamped
    g_pogo = a_pogo / g0

    dmf_arr = np.atleast_1d(dmf)
    peak_idx = int(np.argmax(dmf_arr)) if dmf_arr.size else 0
    t_res = float(t[peak_idx]) if len(t) else 0.0

    return {
        "fStructHz": f_s,
        "dynamicMagnificationFactor": dmf,
        "oscillatoryThrustN": f_osc,
        "totalDynamicThrustN": f_mean + f_osc,
        "pogoDynamicAccelerationM_S2": a_pogo,
        "pogoDynamicG": g_pogo,
        "peakDynamicMagnificationFactor": float(np.max(dmf)),
        "peakPogoDynamicG": float(np.max(g_pogo)),
        "resonanceTimeS": t_res,
        "resonanceFrequencyHz": float(f_pogo_hz),
    }


def compute_actuator_pogo_margin(
    peak_pogo_g: float,
    mechanism_mass_kg: float = 3.8,
    holding_force_n: float = DEFAULT_ACTUATOR_HOLDING_FORCE_N,
    g0: float = 9.80665,
) -> Dict[str, float]:
    """
    Computes structural inertia holding margin of safety for deployable/adaptive nozzle actuators
    under longitudinal pogo acceleration per NASA SP-8079 & NASA-STD-5001.
    """
    m_mech = float(mechanism_mass_kg)
    f_hold = max(float(holding_force_n), 1.0)
    g_peak = max(float(peak_pogo_g), 0.0)

    if m_mech <= 0.0:
        return {
            "mechanismMassKg": 0.0,
            "holdingForceN": f_hold,
            "peakInertialForceN": 0.0,
            "marginN": f_hold,
            "pogoMarginOfSafety": 10.0,
            "isPogoSafe": True,
        }

    # Inertial back-driving force = m_mechanism * a_peak = m_mechanism * g_peak * g0
    f_inertial = m_mech * g_peak * g0
    margin_n = f_hold - f_inertial
    margin_sf = (f_hold / max(f_inertial, 1e-6)) - 1.0 if f_inertial > 0.0 else 10.0
    is_safe = bool(margin_sf >= DEFAULT_POGO_SAFETY_MARGIN_THRESHOLD)

    return {
        "mechanismMassKg": m_mech,
        "holdingForceN": f_hold,
        "peakInertialForceN": f_inertial,
        "marginN": margin_n,
        "pogoMarginOfSafety": margin_sf,
        "isPogoSafe": is_safe,
    }


def compute_thrust_oscillation_params(
    enable_thrust_oscillation: bool = True,
    amplitude_fraction: float = DEFAULT_POGO_AMPLITUDE_FRACTION,
    acoustic_frequency_hz: float = DEFAULT_COMBUSTION_ACOUSTIC_FREQ_HZ,
    structural_stiffness_n_m: float = DEFAULT_VEHICLE_STRUCTURAL_STIFFNESS_N_M,
    damping_ratio: float = DEFAULT_STRUCTURAL_DAMPING_RATIO,
    base_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate parameters dictionary configured with dynamic thrust oscillation enabled."""
    p = dict(base_params) if base_params is not None else {}
    p["enableThrustOscillation"] = bool(enable_thrust_oscillation)
    p["pogoAmplitudeFraction"] = float(amplitude_fraction)
    p["combustionAcousticFreqHz"] = float(acoustic_frequency_hz)
    p["vehicleStructuralStiffnessNM"] = float(structural_stiffness_n_m)
    p["structuralDampingRatio"] = float(damping_ratio)
    return p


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
DEFAULT_THERMAL_SAFETY_FACTOR: float = 1.15                 # NASA-STD-5001B thermal safety factor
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
            eps_cloud=float(eps_c), eps_wall_in=eps_wall_in, eps_wall_ext=eps_wall_ext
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
) -> Any:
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
        omega_struct = np.maximum(np.asarray(f_struct_hz_series, dtype=np.float64) * (2.0 * math.pi), 0.05)
    else:
        # Default AR75 first bending mode ~ 28 Hz = 175.9 rad/s
        omega_struct = np.full(n_pts, 28.0 * (2.0 * math.pi), dtype=np.float64)

    t_swirl_arr = np.atleast_1d(compute_propellant_swirl_roll_torque(thrust, rt, k_swirl=k_sw))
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


# ==============================================================================
# Section 44: Solid Propellant Grain Slag Mass Retention & Dynamic Center of Mass Migration
# NASA SP-8039 / Salita (1995) / Johnston & Murdock (1995) / NASA-STD-5001B
# ==============================================================================

DEFAULT_ENABLE_SLAG_RETENTION: bool = False
DEFAULT_ALUMINA_MASS_FRACTION: float = 0.35             # Mass fraction of Al2O3 in combustion products (~18.5% Al propellant)
DEFAULT_SLAG_RETENTION_FRACTION: float = 0.020          # Empirical fraction of produced Al2O3 retained in aft dome (2.0%)
DEFAULT_SLAG_AXIAL_LOCATION_M: float = 2.85             # Axial station of motor aft cavity / submerged entry from nose (m)
DEFAULT_MIN_STATIC_MARGIN_SLAG: float = 1.0             # Minimum allowable static stability margin (calibers, NASA SP-8001)


def compute_slag_mass_accumulation(
    t_series: np.ndarray,
    mdot_series: np.ndarray,
    alumina_mass_fraction: float = DEFAULT_ALUMINA_MASS_FRACTION,
    slag_retention_fraction: float = DEFAULT_SLAG_RETENTION_FRACTION,
    enable_slag: bool = DEFAULT_ENABLE_SLAG_RETENTION,
) -> Dict[str, Any]:
    """
    Computes solid motor alumina slag mass accumulation rate and cumulative retained mass
    according to NASA SP-8039, Salita (1995), and Johnston & Murdock (1995).

    Args:
        t_series: Time series array [s].
        mdot_series: Propellant combustion mass flow rate [kg/s].
        alumina_mass_fraction: Mass fraction of molten Al2O3 in combustion products (~0.35).
        slag_retention_fraction: Trapping efficiency fraction in aft closure (~0.020).
        enable_slag: Boolean flag to enable slag deposition physics.

    Returns:
        Dictionary containing slag accumulation rates, cumulative retained mass, and burnout slag.
    """
    t = np.asarray(t_series, dtype=np.float64)
    mdot = np.asarray(mdot_series, dtype=np.float64)
    n_pts = len(t)

    if not enable_slag or n_pts == 0:
        return {
            "slagAccumulationRateKgS": np.zeros(n_pts, dtype=np.float64),
            "retainedSlagMassKg": np.zeros(n_pts, dtype=np.float64),
            "burnoutSlagMassKg": 0.0,
        }

    # Slag generation rate: mdot_slag = eta_slag * xi_Al2O3 * mdot
    slag_rate = float(slag_retention_fraction) * float(alumina_mass_fraction) * np.maximum(mdot, 0.0)

    # Cumulative retained mass via trapezoidal integration
    m_slag = np.zeros(n_pts, dtype=np.float64)
    if n_pts > 1:
        dt = np.diff(t)
        avg_rate = 0.5 * (slag_rate[:-1] + slag_rate[1:])
        m_slag[1:] = np.cumsum(avg_rate * dt)

    burnout_slag = float(m_slag[-1]) if n_pts > 0 else 0.0

    return {
        "slagAccumulationRateKgS": slag_rate,
        "retainedSlagMassKg": m_slag,
        "burnoutSlagMassKg": burnout_slag,
    }


def compute_slag_cg_and_delta_v_impact(
    t_series: np.ndarray,
    mdot_series: np.ndarray,
    vehicle_mass_kg_series: np.ndarray,
    nominal_cg_m_series: Optional[np.ndarray] = None,
    cp_m_series: Optional[np.ndarray] = None,
    diameter_m: float = 0.30,
    vehicle_length_m: float = 3.60,
    isp_s: float = 250.0,
    dry_mass_kg: Optional[float] = None,
    alumina_mass_fraction: float = DEFAULT_ALUMINA_MASS_FRACTION,
    slag_retention_fraction: float = DEFAULT_SLAG_RETENTION_FRACTION,
    slag_axial_station_m: float = DEFAULT_SLAG_AXIAL_LOCATION_M,
    min_sm_calibers: float = DEFAULT_MIN_STATIC_MARGIN_SLAG,
    enable_slag: bool = DEFAULT_ENABLE_SLAG_RETENTION,
) -> Dict[str, Any]:
    """
    Evaluates dynamic center of mass migration, aerodynamic static stability degradation,
    and burnout payload / delta-V penalty due to aft dome slag retention.

    Physics:
        1. Liquid alumina accumulation: m_slag(t) = int(eta_slag * xi_Al2O3 * mdot) dt
        2. Effective total vehicle mass: m_eff(t) = m_veh(t) + m_slag(t)
        3. Dynamic CG migration: x_cg_eff(t) = (m_veh(t)*x_cg_nom(t) + m_slag(t)*x_slag) / m_eff(t)
        4. Static stability margin: SM(t) = (x_cp(t) - x_cg_eff(t)) / D_body
        5. Tsiolkovsky delta-V penalty: dV_deficit = Isp * g0 * ln(1 + m_slag_bo / m_dry)
    """
    t = np.asarray(t_series, dtype=np.float64)
    mdot = np.asarray(mdot_series, dtype=np.float64)
    m_veh = np.asarray(vehicle_mass_kg_series, dtype=np.float64)
    n_pts = len(t)
    d_ref = max(float(diameter_m), 0.05)
    l_veh = max(float(vehicle_length_m), 1.0)
    x_slag = float(slag_axial_station_m)

    if nominal_cg_m_series is not None:
        x_cg_nom = np.asarray(nominal_cg_m_series, dtype=np.float64)
    else:
        # Default nominal CG station during burn (~0.58 to 0.62 of body length from nose)
        x_cg_nom = np.full(n_pts, 0.60 * l_veh, dtype=np.float64)

    if cp_m_series is not None:
        x_cp = np.asarray(cp_m_series, dtype=np.float64)
    else:
        # Default CP station (~0.72 of body length from nose)
        x_cp = np.full(n_pts, 0.72 * l_veh, dtype=np.float64)

    sm_nom = (x_cp - x_cg_nom) / d_ref

    if not enable_slag or n_pts == 0:
        return {
            "slagAccumulationRateKgS": np.zeros(n_pts, dtype=np.float64),
            "retainedSlagMassKg": np.zeros(n_pts, dtype=np.float64),
            "effectiveVehicleMassKg": np.copy(m_veh),
            "nominalCgM": x_cg_nom,
            "effectiveCgM": np.copy(x_cg_nom),
            "cgShiftM": np.zeros(n_pts, dtype=np.float64),
            "nominalStaticMarginCalibers": sm_nom,
            "effectiveStaticMarginCalibers": sm_nom,
            "staticMarginLossCalibers": np.zeros(n_pts, dtype=np.float64),
            "stabilityMarginOfSafety": (sm_nom / float(min_sm_calibers)) - 1.0,
            "burnoutSlagMassKg": 0.0,
            "peakCgShiftM": 0.0,
            "minEffectiveStaticMarginCalibers": float(np.min(sm_nom)) if n_pts > 0 else 2.0,
            "minStabilityMargin": float(np.min((sm_nom / float(min_sm_calibers)) - 1.0)) if n_pts > 0 else 1.0,
            "deltaVDeficitMs": 0.0,
            "isStabilitySafe": True,
        }

    # 1. Slag accumulation kinetics
    slag_res = compute_slag_mass_accumulation(
        t_series=t,
        mdot_series=mdot,
        alumina_mass_fraction=alumina_mass_fraction,
        slag_retention_fraction=slag_retention_fraction,
        enable_slag=True,
    )
    m_slag = slag_res["retainedSlagMassKg"]
    burnout_slag = slag_res["burnoutSlagMassKg"]

    # 2. Vehicle mass and dynamic CG migration
    m_eff = m_veh + m_slag
    # Weighted center of mass:
    x_cg_eff = (m_veh * x_cg_nom + m_slag * x_slag) / np.maximum(m_eff, 1e-6)
    cg_shift = x_cg_eff - x_cg_nom

    # 3. Static margin degradation
    sm_eff = (x_cp - x_cg_eff) / d_ref
    sm_loss = sm_nom - sm_eff

    # 4. Stability safety margin
    ms_stab = (sm_eff / float(min_sm_calibers)) - 1.0
    min_ms_stab = float(np.min(ms_stab)) if n_pts > 0 else 1.0
    is_safe = bool(min_ms_stab >= -1e-9)

    # 5. Tsiolkovsky delta-V deficit
    m_dry = float(dry_mass_kg) if dry_mass_kg is not None else float(m_veh[-1])
    m_dry = max(m_dry, 1.0)
    g0 = 9.80665
    dv_deficit = float(isp_s) * g0 * math.log(1.0 + (burnout_slag / m_dry))

    return {
        "slagAccumulationRateKgS": slag_res["slagAccumulationRateKgS"],
        "retainedSlagMassKg": m_slag,
        "effectiveVehicleMassKg": m_eff,
        "nominalCgM": x_cg_nom,
        "effectiveCgM": x_cg_eff,
        "cgShiftM": cg_shift,
        "nominalStaticMarginCalibers": sm_nom,
        "effectiveStaticMarginCalibers": sm_eff,
        "staticMarginLossCalibers": sm_loss,
        "stabilityMarginOfSafety": ms_stab,
        "burnoutSlagMassKg": burnout_slag,
        "peakCgShiftM": float(np.max(cg_shift)) if n_pts > 0 else 0.0,
        "minEffectiveStaticMarginCalibers": float(np.min(sm_eff)) if n_pts > 0 else 2.0,
        "minStabilityMargin": min_ms_stab,
        "deltaVDeficitMs": dv_deficit,
        "isStabilitySafe": is_safe,
    }


def compute_slag_retention_params(
    enable_slag: bool = True,
    alumina_mass_fraction: float = DEFAULT_ALUMINA_MASS_FRACTION,
    slag_retention_fraction: float = DEFAULT_SLAG_RETENTION_FRACTION,
    slag_axial_station_m: float = DEFAULT_SLAG_AXIAL_LOCATION_M,
    min_sm_calibers: float = DEFAULT_MIN_STATIC_MARGIN_SLAG,
    base_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate parameters dictionary configured with propellant slag mass retention enabled."""
    p = dict(base_params) if base_params is not None else {}
    p["enableSlagRetention"] = bool(enable_slag)
    p["aluminaMassFraction"] = float(alumina_mass_fraction)
    p["slagRetentionFraction"] = float(slag_retention_fraction)
    p["slagAxialLocationM"] = float(slag_axial_station_m)
    p["minStaticMarginSlag"] = float(min_sm_calibers)
    return p


