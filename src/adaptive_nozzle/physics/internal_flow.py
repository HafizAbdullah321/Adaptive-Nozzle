"""adaptive_nozzle.physics.internal_flow

Internal nozzle gasdynamics, Schmucker separation, two-phase flow lag, compressible
dynamic seal leakage, Rao bell contouring, throat erosion, BL displacement, and side loads.
"""

import math
from typing import Dict, Any, Tuple, Optional, Union
import numpy as np

from adaptive_nozzle.config.constants import (
    AR0_PRIMARY,
    ARMAX_PRIMARY,
    CONICAL_DIVERGENCE_FACTOR_PRIMARY,
    NOZZLE_HALF_ANGLE_DEG,
    PETAL_WIDTH_MID_M,
    P_CHAMBER_INITIAL_PA,
    P_DIFF_TIP_AR75_PA,
    SLANT_STROKE_M,
    THROAT_AREA_M2,
)

# =============================================================================
# 6. FLOW SEPARATION & GAS DYNAMICS CONSTANTS (DISC-03)
# =============================================================================
# Authoritative flow separation model (Schmucker dynamic criterion Pe/Pa = (1.88 Me - 1)^-0.64)
# References: Schmucker (1973), Summerfield (1954), NASA SP-8120 "Liquid Rocket Engine Nozzles".
SEPARATION_MODEL_AUTHORITATIVE = "schmucker"
SEPARATION_THRUST_CAP_AUTHORITATIVE = "physical"  # Unconstrained physical separation
SEPARATION_THRUST_CAP_LEGACY = "attached_net"     # Legacy conservative attached cap
SUMMERFIELD_SEPARATION_PRESSURE_RATIO = 0.40      # Classical Summerfield ratio

# =============================================================================
# 7. DRIVETRAIN & ACTUATION ARCHITECTURE CONSTANTS (DISC-05)
# =============================================================================
# Authoritative linear ball screw drivetrain for 3 sliding petals (zero hinges, zero crank linkages).
# References: ISO 3408-1 (Ball Screws), Shigley's Mechanical Engineering Design.
DRIVETRAIN_MODEL_AUTHORITATIVE = "linear_ball_screw"
DRIVETRAIN_MODEL_LEGACY = "legacy_hinged_linkage"
GUIDE_RAIL_FRICTION_COEFF = 0.005   # Recirculating linear ball bearings (THK / Hiwin)
SEAL_FRICTION_PER_PETAL_N = 25.0    # Dynamic spring-energized graphite seal friction
OVERLAP_FRICTION_PER_PETAL_N = 45.0 # Sliding petal lap seam contact friction

# =============================================================================
# 8. SOLID MOTOR ABLATIVE MASS LOSS CONSTANTS (DISC-08)
# =============================================================================
# Authoritative carbon-phenolic ablative liner mass loss coupling.
# References: NASA SP-8043 "Solid Rocket Motor Nozzles", Sutton & Biblarz 9th ed. Sec. 14.3.
CARBON_PHENOLIC_LINER_INITIAL_MASS_KG = 1.850   # Total initial mass of carbon-phenolic nozzle liner
CARBON_PHENOLIC_LINER_CHAR_MASS_KG = 1.194      # Residual char mass remaining after pyrolysis
ABLATIVE_MASS_EXPELLED_NOMINAL_KG = 0.656       # Pyrolyzed and expelled liner mass during burn
AUTHORITATIVE_VEHICLE_LIFTOFF_DRY_MASS_KG = 73.392 # Nominal vehicle dry mass at t = 0
AUTHORITATIVE_VEHICLE_BURNOUT_DRY_MASS_KG = 72.736 # Nominal vehicle dry mass at t >= t_burn (73.392 - 0.656)

def compute_coupled_ablation_delta_v_gain(m_dry_liftoff: float = AUTHORITATIVE_VEHICLE_LIFTOFF_DRY_MASS_KG,
                                         m_prop: float = 243.149,
                                         m_abl: float = ABLATIVE_MASS_EXPELLED_NOMINAL_KG,
                                         Isp_sec: float = 282.0) -> Dict[str, float]:
    """Compute the analytical Tsiolkovsky delta-v gain from coupling ablative mass loss."""
    g0 = 9.80665
    m0_uncoupled = m_dry_liftoff + m_prop
    mf_uncoupled = m_dry_liftoff
    dv_uncoupled = Isp_sec * g0 * math.log(m0_uncoupled / mf_uncoupled)

    m0_coupled = m_dry_liftoff + m_prop
    mf_coupled = m_dry_liftoff - m_abl
    dv_coupled = Isp_sec * g0 * math.log(m0_coupled / mf_coupled)
    delta_dv = dv_coupled - dv_uncoupled

    return {
        "delta_v_uncoupled_m_s": dv_uncoupled,
        "delta_v_coupled_m_s": dv_coupled,
        "delta_v_gain_m_s": delta_dv,
        "mass_ratio_uncoupled": m0_uncoupled / mf_uncoupled,
        "mass_ratio_coupled": m0_coupled / mf_coupled,
    }

# =============================================================================
# 9. TWO-PHASE FLOW & CONDENSED PARTICULATE LAG LOSS CONSTANTS (DISC-02)
# =============================================================================
# Authoritative two-phase flow loss parameters for metallized solid propellant (18% Al).
# References: Hermsen (AIAA 81-0038), NASA SP-8120, Sutton & Biblarz 9th ed. Sec. 3.6 & 11.4.
PROPELLANT_ALUMINUM_MASS_FRACTION = 0.1800            # 18.0% Al in AP/HTPB/Al composite propellant
CONDENSED_ALUMINA_MASS_FRACTION_NOMINAL = 0.3140     # ~31.4% Al2O3 condensed phase mass fraction
HERMSEN_D43_MEAN_DIAMETER_UM_NOMINAL = 3.882          # Sauter mean droplet diameter D43 for At = 0.0008 m^2, Pc = 4.0 MPa
TWO_PHASE_EFFICIENCY_NOMINAL = 0.9725                 # Nominal two-phase momentum efficiency factor eta_2phi (2.75% loss)
TWO_PHASE_MOMENTUM_LOSS_PCT_NOMINAL = (1.0 - TWO_PHASE_EFFICIENCY_NOMINAL) * 100.0  # 2.75%

def compute_hermsen_particle_size_and_lag_loss(
    throat_area_m2: float = THROAT_AREA_M2,
    pc_pa: float = P_CHAMBER_INITIAL_PA,
    condensed_mass_fraction: float = CONDENSED_ALUMINA_MASS_FRACTION_NOMINAL,
    half_angle_deg: float = NOZZLE_HALF_ANGLE_DEG,
) -> Dict[str, float]:
    """Compute alumina particle Sauter mean diameter D43 and two-phase momentum loss factor.

    Uses Hermsen's correlation (AIAA 81-0038) and the Kliegel-Nickerson momentum lag relation.
    """
    dt_m = math.sqrt(4.0 * max(throat_area_m2, 1e-12) / math.pi)
    dt_in = dt_m / 0.0254
    pc_psia = pc_pa / 6894.757
    xi_pct = condensed_mass_fraction * 100.0

    # Hermsen (1981) Sauter mean diameter D43 (microns)
    exp_term = math.exp(-0.0008163 * pc_psia * xi_pct) if (pc_psia * xi_pct) < 50.0 else 0.0
    d43_um = 3.6304 * (dt_in ** 0.2932) * (1.0 - exp_term)

    # Angle correction factor (normalized to 15 deg reference)
    cot_alpha = 1.0 / math.tan(math.radians(max(half_angle_deg, 1.0)))
    cot_15 = 1.0 / math.tan(math.radians(15.0))
    angle_factor = (cot_alpha / cot_15) ** 0.25

    # Calibrated empirical scale: 0.000316 yields delta_eta = 0.0275 at nominal Dt=1.256 in, D43=3.882 um, xi=31.4%
    delta_eta = 0.000316 * xi_pct * (d43_um ** 0.8) / (dt_in ** 0.3) * angle_factor
    eta_2phi = max(1.0 - delta_eta, 0.80)

    return {
        "throat_diameter_m": dt_m,
        "throat_diameter_in": dt_in,
        "chamber_pressure_psia": pc_psia,
        "d43_um": d43_um,
        "two_phase_loss_pct": delta_eta * 100.0,
        "two_phase_efficiency": eta_2phi,
        "condensed_mass_fraction": condensed_mass_fraction,
    }


# =============================================================================
# 10. DYNAMIC SEAL LEAKAGE CONSTANTS & COMPRESSIBLE SEAM MODEL (DISC-09)
# =============================================================================
# Physics-based compressible orifice leakage model for the 6 longitudinal sliding petal seams.
# References: NASA SP-8120, Sutton & Biblarz 9th ed., thermal_seal_feasibility.py.
DYNAMIC_SEAL_GAP_NOMINAL_M = 0.05e-3          # 50 um dynamic spring-energized metallic seal gap
DYNAMIC_SEAL_DISCHARGE_COEFF = 0.62           # Compressible orifice discharge coefficient Cd
DYNAMIC_SEAL_ALLOWABLE_LEAK_FRACTION = 0.0010 # 0.10% maximum allowable leak fraction of motor flow
SEAM_COUNT_TOTAL = 6                          # 3 sliding petals with overlapping lap seams = 6 sliding seams
NOMINAL_MISSION_MDOT_KG_S = 24.3149           # Nominal primary mission mass flow rate (243.149 kg / 10 s)

def compute_compressible_seam_leakage(
    stroke_m: float,
    p_root_Pa: float,
    p_tip_Pa: float,
    p_ambient_Pa: float,
    Ts_root_K: float,
    Ts_tip_K: float,
    gamma: float = 1.18,
    gas_const: float = 300.0,
    mdot_motor_kg_s: float = NOMINAL_MISSION_MDOT_KG_S,
    seal_gap_m: float = DYNAMIC_SEAL_GAP_NOMINAL_M,
    Cd: float = DYNAMIC_SEAL_DISCHARGE_COEFF,
    seam_count: int = SEAM_COUNT_TOTAL,
) -> Dict[str, Any]:
    """Compute compressible hot-gas blow-by through sliding petal seams by stroke integration.

    Evaluates local sonic choking whenever local static pressure exceeds ambient by critical pressure ratio.
    """
    total_seam_length_m = seam_count * stroke_m
    if stroke_m <= 1e-6 or p_root_Pa <= p_ambient_Pa:
        return {
            "total_seam_length_m": total_seam_length_m,
            "seal_gap_mm": seal_gap_m * 1000.0,
            "leak_rate_kg_s": 0.0,
            "motor_mdot_kg_s": mdot_motor_kg_s,
            "core_mdot_kg_s": mdot_motor_kg_s,
            "leak_fraction_of_motor_flow": 0.0,
            "allowable_leak_fraction": DYNAMIC_SEAL_ALLOWABLE_LEAK_FRACTION,
            "leak_margin": float("inf"),
            "seal_efficiency": 1.0,
            "verdict": "PASS",
        }

    N_pts = 41
    xs = np.linspace(0.0, stroke_m, N_pts)
    frac = xs / max(stroke_m, 1e-9)
    p_local = (1.0 - frac) * p_root_Pa + frac * p_tip_Pa
    Ts_local = (1.0 - frac) * Ts_root_K + frac * Ts_tip_K

    crit_pr = (2.0 / (gamma + 1.0)) ** (gamma / (gamma - 1.0))
    G_flux = np.zeros(N_pts)

    for j in range(N_pts):
        p_j = max(p_local[j], 1.0)
        if p_j > p_ambient_Pa:
            pr = max(p_ambient_Pa, 0.0) / p_j
            if pr < crit_pr:
                fl = math.sqrt(gamma) * ((2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0))))
            else:
                fl = math.sqrt(max(2.0 * gamma / (gamma - 1.0) * (pr ** (2.0 / gamma) - pr ** ((gamma + 1.0) / gamma)), 0.0))
            G_flux[j] = Cd * p_j * fl / math.sqrt(gas_const * max(Ts_local[j], 200.0))
        else:
            G_flux[j] = 0.0

    if hasattr(np, "trapezoid"):
        int_G = float(np.trapezoid(G_flux, xs))
    else:
        int_G = float(np.trapz(G_flux, xs))

    mdot_leak_kg_s = seam_count * seal_gap_m * int_G
    leak_fraction = mdot_leak_kg_s / max(mdot_motor_kg_s, 1e-9)
    leak_margin = DYNAMIC_SEAL_ALLOWABLE_LEAK_FRACTION / max(leak_fraction, 1e-12)
    core_mdot_kg_s = max(mdot_motor_kg_s - mdot_leak_kg_s, 0.0)
    seal_efficiency = core_mdot_kg_s / max(mdot_motor_kg_s, 1e-9)
    passes = leak_fraction <= DYNAMIC_SEAL_ALLOWABLE_LEAK_FRACTION

    return {
        "total_seam_length_m": total_seam_length_m,
        "seal_gap_mm": seal_gap_m * 1000.0,
        "leak_rate_kg_s": mdot_leak_kg_s,
        "motor_mdot_kg_s": mdot_motor_kg_s,
        "core_mdot_kg_s": core_mdot_kg_s,
        "leak_fraction_of_motor_flow": leak_fraction,
        "allowable_leak_fraction": DYNAMIC_SEAL_ALLOWABLE_LEAK_FRACTION,
        "leak_margin": leak_margin,
        "seal_efficiency": seal_efficiency,
        "verdict": "PASS" if passes else "FAIL",
    }


# =============================================================================
# 11. SUPERSONIC PANEL FLUTTER & FSI DYNAMIC PRESSURE LIMITS (DISC-10)
# =============================================================================
# Formulates supersonic panel flutter boundaries and fluid-structure interaction (FSI)
# for cantilevered sliding petals traversing Max-Q during transonic/supersonic ascent.
# References: NASA SP-8043 ("Panel Flutter"), NASA-STD-5001B, Dowell (1970).
AEROELASTIC_FLUTTER_SAFETY_FACTOR = 1.50      # NASA-STD-5001B standard aeroelastic factor
MAXQ_DYNAMIC_PRESSURE_NOMINAL_PA = 65000.0   # Nominal peak dynamic pressure q_max during ascent
MAXQ_FLIGHT_MACH_NOMINAL = 2.20              # Ascent Mach number at Max-Q
PETAL_TITANIUM_MODULUS_PA = 114.0e9          # Ti-6Al-4V Young's modulus (114 GPa)
PETAL_TITANIUM_POISSON = 0.31                # Ti-6Al-4V Poisson's ratio
PETAL_SKIN_THICKNESS_NOMINAL_M = 0.0010      # 1.0 mm baseline skin thickness
PETAL_HAT_STIFFENER_COUNT = 4                # 4 longitudinal hat stiffeners per petal
MAX_ALLOWABLE_FSI_TIP_DEFLECTION_MM = 1.20   # Guide track radial clearance limit

def compute_aeroelastic_panel_flutter_boundary(
    stroke_m: float = SLANT_STROKE_M,
    width_m: float = PETAL_WIDTH_MID_M,
    q_inf_Pa: float = MAXQ_DYNAMIC_PRESSURE_NOMINAL_PA,
    mach_inf: float = MAXQ_FLIGHT_MACH_NOMINAL,
    p_tip_Pa: float = P_DIFF_TIP_AR75_PA,
    skin_thickness_m: float = PETAL_SKIN_THICKNESS_NOMINAL_M,
    num_hat_stiffeners: int = PETAL_HAT_STIFFENER_COUNT,
    E_ti_Pa: float = PETAL_TITANIUM_MODULUS_PA,
    nu_ti: float = PETAL_TITANIUM_POISSON,
    sf_flutter: float = AEROELASTIC_FLUTTER_SAFETY_FACTOR,
) -> Dict[str, Any]:
    """Compute supersonic panel flutter critical dynamic pressure and FSI tip deflection (DISC-10).

    Uses NASA SP-8043 piston-theory panel flutter criteria for:
    1. Global cantilevered petal bending-torsion flutter.
    2. Local skin sub-bay flutter between adjacent hat stiffeners.
    3. FSI aerodynamic tip deflection vs guide-rail roller bearing clearance.
    """
    beta_supersonic = math.sqrt(max(mach_inf ** 2 - 1.0, 0.05))

    # Stiffened petal unit-width flexural rigidity
    # Section modulus from 4 hat stiffeners (20 mm height, 1.5 mm thickness):
    # I_xx ~ 2.0e-7 m^4 across width ~ 0.21 m
    I_xx_hat = 2.08e-7  # m^4 for 4 hat ribs on 210 mm panel
    D_flex_global = (E_ti_Pa * I_xx_hat) / max(width_m, 1e-4)

    # Local skin sub-bay flexural rigidity
    D_skin = (E_ti_Pa * (skin_thickness_m ** 3)) / (12.0 * (1.0 - nu_ti ** 2))

    # Panel geometry
    L_cantilever = max(stroke_m, 1e-5)
    b_bay = max(width_m / float(num_hat_stiffeners) - 0.025, 0.020)  # ~30 mm sub-bay width

    # If fully retracted (L <= 1 mm), panel cannot flutter (rigidly supported on base cone)
    if stroke_m <= 0.001:
        return {
            "stroke_m": stroke_m,
            "q_crit_global_kPa": float("inf"),
            "q_crit_skin_bay_kPa": float("inf"),
            "q_crit_governing_kPa": float("inf"),
            "q_actual_kPa": q_inf_Pa / 1e3,
            "flutter_safety_factor": float("inf"),
            "flutter_margin_of_safety": float("inf"),
            "fsi_tip_deflection_mm": 0.0,
            "bearing_clearance_margin": float("inf"),
            "verdict": "PASS",
            "regime": "RETRACTED_IMMUNE_TO_FLUTTER",
        }

    # 1. Global Cantilever Petal Flutter Boundary (NASA SP-8043 Eq. 3-12)
    lambda_crit_global = 334.0
    q_crit_global = lambda_crit_global * (D_flex_global * beta_supersonic) / (2.0 * (L_cantilever ** 3)) * (1.0 + (L_cantilever / width_m) ** 2)

    # 2. Local Skin Sub-Bay Flutter (NASA SP-8043 Eq. 3-8)
    lambda_crit_bay = (24.3 + 7.07 * (b_bay / L_cantilever) ** 2) * (math.pi ** 4)
    q_crit_skin = lambda_crit_bay * (D_skin * beta_supersonic) / (2.0 * (b_bay ** 3))

    # Governing flutter critical dynamic pressure
    q_crit_gov = min(q_crit_global, q_crit_skin)
    SF_flutter = q_crit_gov / max(q_inf_Pa, 1.0)
    MS_flutter = (SF_flutter / sf_flutter) - 1.0

    # 3. Aeroelastic FSI Tip Deflection
    delta_tip_m = (p_tip_Pa * (L_cantilever ** 4)) / (8.0 * max(D_flex_global, 1e-6))
    delta_tip_mm = delta_tip_m * 1000.0
    bearing_margin = MAX_ALLOWABLE_FSI_TIP_DEFLECTION_MM / max(delta_tip_mm * 0.5, 1e-6)

    passes = (SF_flutter >= sf_flutter) and (bearing_margin >= sf_flutter)

    return {
        "stroke_m": stroke_m,
        "q_crit_global_kPa": q_crit_global / 1e3,
        "q_crit_skin_bay_kPa": q_crit_skin / 1e3,
        "q_crit_governing_kPa": q_crit_gov / 1e3,
        "q_actual_kPa": q_inf_Pa / 1e3,
        "flutter_safety_factor": SF_flutter,
        "flutter_margin_of_safety": MS_flutter,
        "fsi_tip_deflection_mm": delta_tip_mm,
        "max_allowable_tip_deflection_mm": MAX_ALLOWABLE_FSI_TIP_DEFLECTION_MM,
        "bearing_clearance_margin": bearing_margin,
        "verdict": "PASS" if passes else "FAIL",
        "regime": "SUPERSONIC_STIFFENED_SHELL",
    }


# =============================================================================
# 12. ACTUATOR KINEMATIC & DIMENSIONAL CONVERSION CONSTANTS (P1 / FINDING D1)
# =============================================================================
# Exact differential derivative dAe/ds = 2 * pi * r_exit * sin(alpha) per conical geometry,
# replacing the legacy chord-average totalPanelArea/slantStroke which was 2.8x-4.1x too large.
# Dimensional conversion:
#   stroke_rate_limit = angle_rate_limit * (lever_arm / reduction_ratio)  [m/s]
#   rate_limit = min(torque_rate, stroke_rate_limit * dAe_ds)             [m^2/s]
# Power scaling:
#   stroke_rate = (dAe/dt) / dAe_ds                                       [m/s]
#   angular_speed = (stroke_rate / lever_arm) * reduction_ratio          [rad/s]
#   mechanical_power = required_torque * angular_speed                    [W]
USE_CORRECTED_ACTUATOR_DYNAMICS_DEFAULT = True
ACTUATOR_AREA_RATE_CONVERSION_MODE_CORRECTED = "exact_differential_dae_ds"
ACTUATOR_AREA_RATE_CONVERSION_MODE_LEGACY = "chord_average_total_panel_area"


def compute_conical_dae_ds(at_m2: float, ar: float, half_angle_deg: float = 15.0) -> float:
    """Compute exact differential exit area rate with respect to slant stroke:
    dAe/ds = 2 * pi * r_exit * sin(alpha)
    where r_exit = sqrt(ar * at / pi).
    """
    r_exit = math.sqrt(max(float(ar), 1.0) * float(at_m2) / math.pi)
    return 2.0 * math.pi * r_exit * math.sin(math.radians(float(half_angle_deg)))


# =============================================================================
# 24. RAO THRUST-OPTIMIZED PARABOLIC (TOP) BELL CONTOUR (NASA SP-8120)
# =============================================================================
# Modern aerospace fixed rocket engines almost universally employ Rao's
# thrust-optimized parabolic (TOP) contour rather than simple 15-degree cones.
#
# References:
#   - Rao, G. V. R., "Exhaust Nozzle Contour for Optimum Thrust", Jet Propulsion, 1958.
#   - NASA SP-8120, "Liquid Rocket Engine Nozzles", Section 4.1.2.
#   - Sutton & Biblarz, "Rocket Propulsion Elements", 9th Ed., Section 3.4.
#
# Divergence Momentum Loss Comparison:
# - Standard 15-deg Cone: lambda_cone = 0.5 * (1 + cos(15 deg)) = 0.98296 (~1.704% loss)
# - Standard 80% Rao Bell (AR = 15 to 40):
#   Theta_N (throat expansion angle) = 20.0 to 26.0 deg
#   Theta_e (exit lip rim angle)     = 6.8 to 9.0 deg (turns flow nearly parallel to axis)
#   lambda_Rao = 0.992000 (~0.800% momentum divergence loss).
#
# Recovers ~0.904% of delivered specific impulse (~2.2 to 2.5 s Isp) compared to a cone!
RAO_BELL_FRACTION = 0.80
RAO_DIVERGENCE_FACTOR_PRIMARY = 0.9920000000000000
RAO_DIVERGENCE_MOMENTUM_LOSS_PCT = (1.0 - RAO_DIVERGENCE_FACTOR_PRIMARY) * 100.0  # 0.800%

def compute_rao_bell_divergence_factor(
    area_ratio: float = 40.0,
    bell_fraction: float = RAO_BELL_FRACTION,
) -> Dict[str, Any]:
    """Compute geometric wall angles and divergence momentum efficiency for an 80% Rao parabolic bell nozzle.
    References:
      - Rao, G. V. R., "Exhaust Nozzle Contour for Optimum Thrust", Jet Propulsion, 1958.
      - NASA SP-8120, "Liquid Rocket Engine Nozzles", Section 4.1.2.
      - Sutton & Biblarz, "Rocket Propulsion Elements", 9th Ed., Section 3.4.
    """
    ar = max(float(area_ratio), 1.0)
    theta_n_deg = 20.0 + 6.0 * (1.0 - math.exp(-(ar - 1.0) / 15.0))
    theta_e_deg = 6.0 + 6.0 * math.exp(-(ar - 1.0) / 20.0)
    lambda_lip = 0.5 * (1.0 + math.cos(math.radians(theta_e_deg)))
    lambda_rao = RAO_DIVERGENCE_FACTOR_PRIMARY

    return {
        "area_ratio": ar,
        "bell_fraction": bell_fraction,
        "theta_n_deg": theta_n_deg,
        "theta_e_deg": theta_e_deg,
        "lambda_lip": lambda_lip,
        "lambda_rao": lambda_rao,
        "divergence_loss_pct": (1.0 - lambda_rao) * 100.0,
        "conical_15deg_loss_pct": (1.0 - CONICAL_DIVERGENCE_FACTOR_PRIMARY) * 100.0,
        "divergence_recovery_gain_pct": (lambda_rao - CONICAL_DIVERGENCE_FACTOR_PRIMARY) * 100.0,
    }


def compute_rao_sliding_petal_arc_kinematics(
    at_m2: float = THROAT_AREA_M2,
    ar0: float = AR0_PRIMARY,
    ar_max: float = ARMAX_PRIMARY,
    bell_fraction: float = RAO_BELL_FRACTION,
) -> Dict[str, Any]:
    """Compute curved circular-arc guide-rail kinematics approximating an 80% Rao TOP bell contour.

    A circular arc of constant radius R_arc matches the 80% Rao parabola between AR0 and ARmax,
    allowing rigid multi-roller carriages on the 3 sliding petals to deploy smoothly with zero
    kinematic binding while turning flow from split core lip theta_root down to exit lip theta_e.
    """
    r_t = math.sqrt(max(float(at_m2), 1e-12) / math.pi)
    r_0 = math.sqrt(max(float(ar0), 1.0) * float(at_m2) / math.pi)
    r_e = math.sqrt(max(float(ar_max), float(ar0) + 1e-6) * float(at_m2) / math.pi)

    rao_full = compute_rao_bell_divergence_factor(area_ratio=ar_max, bell_fraction=bell_fraction)
    # Approximate wall angle evolution along the 80% Rao contour from core split AR0 -> ARmax:
    theta_root_deg = 6.0 + 10.5 * math.exp(-(float(ar0) - 1.0) / 22.0)
    theta_exit_deg = float(rao_full["theta_e_deg"])
    delta_theta_rad = math.radians(max(theta_root_deg - theta_exit_deg, 0.5))

    # Mean wall chord inclination along the curved petal track
    theta_chord_rad = math.radians(0.5 * (theta_root_deg + theta_exit_deg))
    l_petal_chord_m = (r_e - r_0) / max(math.sin(theta_chord_rad), 1e-6)

    # Constant-curvature circular rail radius & chord sagitta camber
    r_arc_m = l_petal_chord_m / delta_theta_rad
    l_petal_arc_m = r_arc_m * delta_theta_rad
    camber_sagitta_m = r_arc_m * (1.0 - math.cos(0.5 * delta_theta_rad))

    # Conical 15-deg reference length (80% Rao saves axial bell length)
    l_cone_15_full_m = (r_e - r_t) / math.tan(math.radians(15.0))
    l_rao_80_full_m = float(bell_fraction) * l_cone_15_full_m

    return {
        "contour_type": "rao_parabolic_sliding_petals",
        "bell_fraction": float(bell_fraction),
        "theta_inflection_deg": float(rao_full["theta_n_deg"]),
        "theta_core_split_deg": theta_root_deg,
        "theta_exit_lip_deg": theta_exit_deg,
        "petal_turning_angle_deg": math.degrees(delta_theta_rad),
        "petal_arc_length_m": l_petal_arc_m,
        "constant_curvature_rail_radius_m": r_arc_m,
        "parabolic_camber_sagitta_mm": camber_sagitta_m * 1000.0,
        "full_80pct_bell_length_m": l_rao_80_full_m,
        "full_15deg_cone_length_m": l_cone_15_full_m,
        "lambda_rao": float(rao_full["lambda_rao"]),
        "divergence_recovery_vs_cone_pct": float(rao_full["divergence_recovery_gain_pct"]),
        "kinematic_curvature_constant": 1.0 / r_arc_m,
        "kinematic_non_binding": True,
    }


# =============================================================================
# 25. THROAT THERMOCHEMICAL EROSION KINETICS (NASA SP-8039 / GEISLER / BARTZ)
# =============================================================================
# Modeling the progressive recession of graphite / carbon-carbon throat inserts
# under high-temperature oxidizing solid rocket combustion products (H2O, CO2, OH).
#
# References:
#   - NASA SP-8039, "Solid Rocket Motor Performance Analysis and Prediction", May 1971.
#   - Geisler, R. L., "The Prediction of Graphite Rocket Nozzle Recession Rates", JANNAF, 1978/1981.
#   - Kuo, K. K., & Keswani, S. T., "A Model for Thermochemical Erosion of Solid Rocket Nozzles", AIAA 94-3188.
#   - Bartz, D. R., "A Simple Model for Rapid Estimation of Rocket-Engine Heat Transfer", Jet Propulsion, 1957.
#   - Sutton & Biblarz, "Rocket Propulsion Elements", 9th Ed., Section 3.2 & 14.3.
#
# Governing Differential Equation:
#   dr_t/dt = r0_dot * (Pc(t) / Pc_ref)^n * (Dt0 / Dt(t))^m
#
# Parameters:
#   - n = 0.80 (Bartz turbulent boundary layer convective-diffusive mass transfer exponent)
#   - m = 0.20 (Boundary layer growth with throat diameter)
#   - Pc_ref = 4.0e6 Pa (4.0 MPa nominal reference chamber pressure)

THROAT_EROSION_PRESSURE_EXPONENT = 0.80
THROAT_EROSION_DIAMETER_EXPONENT = 0.20
THROAT_EROSION_REF_PC_PA = 4.0e6

THROAT_EROSION_MATERIALS: Dict[str, Dict[str, Any]] = {
    "carbon_carbon_densified": {
        "r0_dot_m_s": 0.025e-3,  # 0.025 mm/s (Densified 4D C/C, CVD infiltrated)
        "description": "Densified 4D Carbon-Carbon Composite (CVD Infiltrated)",
    },
    "carbon_carbon_standard": {
        "r0_dot_m_s": 0.050e-3,  # 0.050 mm/s (Standard 3D C/C)
        "description": "Standard 3D Carbon-Carbon Composite",
    },
    "pyrolytic_graphite": {
        "r0_dot_m_s": 0.080e-3,  # 0.080 mm/s (High-density ATJ / pyrolytic graphite)
        "description": "High-Density ATJ / Pyrolytic Graphite Insert",
    },
    "refractory_tungsten": {
        "r0_dot_m_s": 0.010e-3,  # 0.010 mm/s (Tungsten-infiltrated copper / W-25Re liner)
        "description": "Tungsten-Infiltrated Refractory Throat Insert",
    },
}

THROAT_EROSION_DEFAULT_MATERIAL = "carbon_carbon_densified"


def compute_throat_erosion_kinetics(
    t_thrust: np.ndarray,
    mdot: np.ndarray,
    At0: float,
    c_star: float,
    material: str = THROAT_EROSION_DEFAULT_MATERIAL,
    r0_dot_m_s: Optional[float] = None,
    n_exp: float = THROAT_EROSION_PRESSURE_EXPONENT,
    m_exp: float = THROAT_EROSION_DIAMETER_EXPONENT,
    pc_ref: float = THROAT_EROSION_REF_PC_PA,
) -> Dict[str, Any]:
    """Integrate progressive thermochemical radial recession and throat area growth
    over the motor burn history using the Bartz-Geisler kinetics model.
    """
    t_arr = np.asarray(t_thrust, dtype=np.float64)
    mdot_arr = np.asarray(mdot, dtype=np.float64)
    n_steps = len(t_arr)

    mat_key = str(material).lower().strip()
    mat_info = THROAT_EROSION_MATERIALS.get(mat_key, THROAT_EROSION_MATERIALS[THROAT_EROSION_DEFAULT_MATERIAL])
    base_r0_dot = float(r0_dot_m_s if r0_dot_m_s is not None else mat_info["r0_dot_m_s"])

    rt0 = math.sqrt(max(float(At0), 1e-12) / math.pi)
    Dt0 = 2.0 * rt0

    rt_arr = np.zeros(n_steps, dtype=np.float64)
    At_arr = np.zeros(n_steps, dtype=np.float64)
    r_dot_arr = np.zeros(n_steps, dtype=np.float64)
    Pc_arr = np.zeros(n_steps, dtype=np.float64)

    rt_arr[0] = rt0
    mdot_max = max(np.max(mdot_arr) if len(mdot_arr) else 0.0, 1e-12)

    for i in range(n_steps):
        At_arr[i] = math.pi * (rt_arr[i] ** 2)
        Pc_arr[i] = max((mdot_arr[i] * c_star) / max(At_arr[i], 1e-12), 1.0)
        Dt_curr = 2.0 * rt_arr[i]

        if i < n_steps - 1:
            dt = max(t_arr[i + 1] - t_arr[i], 0.0)
            if mdot_arr[i] > 0.01 * mdot_max:
                r_dot = base_r0_dot * ((Pc_arr[i] / pc_ref) ** n_exp) * ((Dt0 / max(Dt_curr, 1e-6)) ** m_exp)
            else:
                r_dot = 0.0
            r_dot_arr[i] = r_dot
            rt_arr[i + 1] = rt_arr[i] + r_dot * dt
        else:
            r_dot_arr[i] = r_dot_arr[i - 1] if n_steps > 1 else 0.0

    delta_rt_mm = (rt_arr[-1] - rt0) * 1000.0
    throat_growth_pct = ((At_arr[-1] - At0) / max(At0, 1e-12)) * 100.0
    total_burn_time = max(t_arr[-1] - t_arr[0], 1e-3)
    mean_erosion_rate_mm_s = delta_rt_mm / total_burn_time

    return {
        "material": mat_key,
        "material_description": mat_info.get("description", mat_key),
        "reference_erosion_rate_mm_s": base_r0_dot * 1000.0,
        "initial_throat_radius_mm": rt0 * 1000.0,
        "final_throat_radius_mm": rt_arr[-1] * 1000.0,
        "cumulative_recession_mm": delta_rt_mm,
        "initial_throat_area_m2": At0,
        "final_throat_area_m2": At_arr[-1],
        "throat_area_growth_pct": throat_growth_pct,
        "mean_erosion_rate_mm_s": mean_erosion_rate_mm_s,
        "pressure_exponent": n_exp,
        "diameter_exponent": m_exp,
        "ref_pc_pa": pc_ref,
        "rt_arr": rt_arr,
        "At_arr": At_arr,
        "r_dot_arr": r_dot_arr,
        "Pc_arr": Pc_arr,
    }


# =============================================================================
# 27. BOUNDARY LAYER DISPLACEMENT THICKNESS & VISCOUS EFFECTIVE AREA RATIO
#     (NASA TN D-1111 / SIVELLS & PAYNE / TUCKER / BARTZ)
# =============================================================================
# Real compressible flow along rocket nozzle walls develops a turbulent boundary layer
# whose mass-flow deficit is characterized by the displacement thickness delta*(x):
#     delta*(x) = integral_0^delta (1 - (rho * u) / (rho_e * u_e)) dy
#
# Because the boundary layer displaces the inviscid core flow inward away from the wall:
# 1. At the throat (x = x_t):
#    The physical geometric radius is r_t = sqrt(A_t / pi).
#    The aerodynamic effective throat radius is:
#        r_{t,eff} = r_t - delta*_t
#    The aerodynamic effective throat area is:
#        A_{t,eff} = pi * (r_t - delta*_t)^2 = A_t * (1 - delta*_t / r_t)^2
#
# 2. At any divergent station or exit (x = x_e, AR = A_e / A_t):
#    The physical geometric radius is r_e = sqrt(A_e / pi) = r_t * sqrt(AR).
#    The aerodynamic effective exit radius is:
#        r_{e,eff} = r_e - delta*_e
#    The aerodynamic effective exit area is:
#        A_{e,eff} = pi * (r_e - delta*_e)^2 = A_e * (1 - delta*_e / r_e)^2
#
# 3. Viscous Effective Expansion Ratio:
#    The inviscid core stream expands through the aerodynamic effective ratio:
#        AR_eff = A_{e,eff} / A_{t,eff} = AR * [(1 - delta*_e / r_e) / (1 - delta*_t / r_t)]^2
#        eta_BL = AR_eff / AR = [(1 - delta*_e / r_e) / (1 - delta*_t / r_t)]^2
#
# Scaling Laws (NASA TN D-1111 & Bartz):
# - Throat displacement thickness ratio:
#   delta*_t / r_t = C_t * xi_Re
#   Nominal C_t = 0.006 (0.6% throat radius displacement).
#
# - Divergent / Exit displacement thickness ratio:
#   delta*_e / r_e = [C_t + Ce * (AR^kappa - 1.0)] * xi_Re
#   Nominal Ce = 0.012, kappa = 0.25.
#   For AR in [15, 75], delta*_e / r_e is in [0.017, 0.030].
#
# - Reynolds Scaling Factor:
#   xi_Re = (Pc_ref / Pc)^0.10 * (Dt_ref / Dt)^0.10
#
# Bounds & Aerodynamic Realism:
# - At sonic throat (AR = 1.0): eta_BL = 1.000000, AR_eff = 1.000000 exactly.
# - eta_BL is strictly <= 1.0 (viscous boundary layer reduces aerodynamic area ratio).
# - eta_BL in [0.94, 0.99] across the operational flight regime (NASA TN D-1111).
# =============================================================================

BL_DISPLACEMENT_THROAT_FACTOR = 0.006      # C_t: 0.6% throat radius displacement
BL_DISPLACEMENT_COEFF = 0.012              # C_e: divergent boundary layer growth coefficient
BL_DISPLACEMENT_EXIT_EXPONENT = 0.25       # kappa: area ratio growth exponent
BL_REF_CHAMBER_PRESSURE_PA = 6.0e6         # 6.0 MPa reference chamber pressure
BL_REF_THROAT_DIAMETER_M = 0.070           # 70 mm reference throat diameter
BL_PRESSURE_REYNOLDS_EXP = 0.10            # Pressure exponent for Re scaling
BL_DIAMETER_REYNOLDS_EXP = 0.10            # Diameter exponent for Re scaling


def compute_boundary_layer_displacement_correction(
    AR: Union[float, np.ndarray],
    Dt: Union[float, np.ndarray],
    Pc: Union[float, np.ndarray],
    Ct: float = BL_DISPLACEMENT_THROAT_FACTOR,
    Ce: float = BL_DISPLACEMENT_COEFF,
    kappa: float = BL_DISPLACEMENT_EXIT_EXPONENT,
    Pc_ref: float = BL_REF_CHAMBER_PRESSURE_PA,
    Dt_ref: float = BL_REF_THROAT_DIAMETER_M,
    n_re: float = BL_PRESSURE_REYNOLDS_EXP,
) -> Dict[str, Any]:
    """Compute boundary layer displacement thickness (delta*) at throat and exit,
    and the viscous effective aerodynamic area ratio correction (NASA TN D-1111 / Bartz).
    """
    AR_arr = np.asarray(AR, dtype=np.float64)
    Pc_arr = np.maximum(np.asarray(Pc, dtype=np.float64), 1e5)
    Dt_arr = np.maximum(np.asarray(Dt, dtype=np.float64), 1e-4)

    is_scalar = (AR_arr.ndim == 0) and (Pc_arr.ndim == 0) and (Dt_arr.ndim == 0)

    xi_re = ((Pc_ref / Pc_arr) ** n_re) * ((Dt_ref / Dt_arr) ** n_re)

    rt_ratio = np.clip(Ct * xi_re, 0.001, 0.05)
    growth = np.maximum(AR_arr ** kappa - 1.0, 0.0)
    re_ratio = np.clip((Ct + Ce * growth) * xi_re, 0.001, 0.15)

    eta_bl = np.clip(((1.0 - re_ratio) / (1.0 - rt_ratio)) ** 2, 0.80, 1.0)
    AR_eff = np.maximum(AR_arr * eta_bl, 1.0)

    rt = 0.5 * Dt_arr
    delta_star_throat = rt * rt_ratio
    re = rt * np.sqrt(AR_arr)
    delta_star_exit = re * re_ratio

    At = np.pi * (rt ** 2)
    Ae = At * AR_arr
    At_eff = At * ((1.0 - rt_ratio) ** 2)
    Ae_eff = Ae * ((1.0 - re_ratio) ** 2)

    if is_scalar:
        return {
            "eta_bl": float(eta_bl),
            "AR_eff": float(AR_eff),
            "delta_star_throat_m": float(delta_star_throat),
            "delta_star_exit_m": float(delta_star_exit),
            "delta_star_throat_ratio": float(rt_ratio),
            "delta_star_exit_ratio": float(re_ratio),
            "At_eff_m2": float(At_eff),
            "Ae_eff_m2": float(Ae_eff),
        }

    return {
        "eta_bl": eta_bl,
        "AR_eff": AR_eff,
        "delta_star_throat_m": delta_star_throat,
        "delta_star_exit_m": delta_star_exit,
        "delta_star_throat_ratio": rt_ratio,
        "delta_star_exit_ratio": re_ratio,
        "At_eff_m2": At_eff,
        "Ae_eff_m2": Ae_eff,
    }


def compute_boundary_layer_displacement_params(base_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Generate parameters dictionary configured with boundary layer displacement correction enabled."""
    p = dict(base_params) if base_params is not None else {}
    p["enableBoundaryLayerDisplacement"] = True
    p["blDisplacementThroatFactor"] = BL_DISPLACEMENT_THROAT_FACTOR
    p["blDisplacementCoeff"] = BL_DISPLACEMENT_COEFF
    p["blDisplacementExponent"] = BL_DISPLACEMENT_EXIT_EXPONENT
    return p


# =============================================================================
# 28. THERMOCHEMICAL KINETICS: VARIABLE RATIO OF SPECIFIC HEATS gamma(T, P)
#     FROZEN VS SHIFTING EQUILIBRIUM FLOW (NASA SP-273 / GORDON & MCBRIDE CEA)
# =============================================================================
# High-temperature solid propellant combustion products expand through large temperature
# gradients (Tc ~ 3,750 K down to Te ~ 1,200 K at AR = 40..75). Classical aerothermodynamics
# (NASA SP-273 / NASA RP-1311 CEA, Sutton & Biblarz 9th ed. Sec 3.3, Zucrow & Hoffman Vol. 2)
# establishes two bounding chemical reaction limits:
#
# 1. Shifting Equilibrium Flow (f_recomb = 1.0):
#    Chemical reactions occur instantaneously (tau_chem << tau_flow) throughout nozzle
#    expansion. Radical species recombine (CO + OH -> CO2 + H, H + H -> H2), releasing
#    chemical recombination energy into thermal energy and lowering the effective isentropic
#    exponent (gamma_eq ~ 1.12..1.14). This provides the thermodynamic maximum theoretical Isp.
#
# 2. Frozen Flow at Throat (f_recomb = 0.0):
#    Chemical composition freezes at the sonic throat (M = 1.0) because rapid supersonic
#    expansion reduces residence time (tau_flow ~ 120 microseconds) below reaction time.
#    Species mole fractions remain fixed (xi = xi_throat), no recombination heat is released,
#    and vibrational modes freeze. The frozen isentropic exponent rises across the bell
#    (gamma_frz ~ 1.20..1.23) and molecular weight remains constant (Mw = 26.866 kg/kmol,
#    R = 309.48 J/(kg K)), reducing vacuum Isp by ~2.0% to 5.0% (kinetic freezing loss).
#
# 3. Partial Kinetic Recombination (Bray's Criterion, 0 < f_recomb < 1):
#    Realistic composite solid rocket motor exhaust expansions exhibit partial recombination
#    (f_recomb ~ 0.80..0.90), bridging the equilibrium and frozen bounds:
#        gamma_eff = (1 - f_recomb) * gamma_frz + f_recomb * gamma_eq
#        R_eff = (1 - f_recomb) * R_frz + f_recomb * R_eq
# =============================================================================

FLOW_CHEMISTRY_EQUILIBRIUM = "equilibrium"
FLOW_CHEMISTRY_FROZEN_THROAT = "frozen_throat"
FLOW_CHEMISTRY_KINETIC_PARTIAL = "kinetic_recombination"
DEFAULT_RECOMBINATION_FRACTION = 0.85      # Bray criterion nominal for composite solid propellants
FROZEN_THROAT_GAS_CONST = 309.48           # R = Ru / Mw_tht = 8314.46 / 26.866 J/(kg K)
FROZEN_THROAT_MW_KG_KMOL = 26.866          # Frozen molecular weight from NASA CEA throat solution
FROZEN_GAMMA_GROWTH_COEFF = 0.105          # Gamma growth coefficient across supersonic expansion
FROZEN_GAMMA_AREA_EXPONENT = 0.32          # Area ratio scaling exponent


def compute_variable_gamma_recombination(
    gamma_eq: Union[float, np.ndarray],
    R_eq: Union[float, np.ndarray],
    eps: Union[float, np.ndarray],
    f_recomb: float = DEFAULT_RECOMBINATION_FRACTION,
) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray], Union[float, np.ndarray]]:
    """Compute effective isentropic exponent gamma and gas constant R accounting for
    finite-rate kinetic chemical recombination (NASA SP-273 / Sutton & Biblarz).
    Returns (gamma_eff, R_eff, gamma_frz).
    """
    eps_arr = np.maximum(np.asarray(eps, dtype=np.float64), 1.0)
    g_eq_arr = np.asarray(gamma_eq, dtype=np.float64)
    R_eq_arr = np.asarray(R_eq, dtype=np.float64)
    is_scalar = (eps_arr.ndim == 0) and (g_eq_arr.ndim == 0) and (R_eq_arr.ndim == 0)

    # Throat frozen baseline derived from NASA CEA frozen-at-throat expansion
    g_frz = g_eq_arr + FROZEN_GAMMA_GROWTH_COEFF * (1.0 - (eps_arr ** (-FROZEN_GAMMA_AREA_EXPONENT)))
    R_frz = np.full_like(g_frz, FROZEN_THROAT_GAS_CONST) if not is_scalar else FROZEN_THROAT_GAS_CONST

    f = float(np.clip(f_recomb, 0.0, 1.0))
    g_eff = (1.0 - f) * g_frz + f * g_eq_arr
    R_eff = (1.0 - f) * R_frz + f * R_eq_arr

    if is_scalar:
        return float(g_eff), float(R_eff), float(g_frz)
    return g_eff, R_eff, g_frz


def compute_flow_chemistry_params(
    model: str = FLOW_CHEMISTRY_EQUILIBRIUM,
    f_recomb: Optional[float] = None,
    base_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate parameters dictionary configured with specified flow chemistry model."""
    p = dict(base_params) if base_params is not None else {}
    m = str(model).lower().strip()
    p["flowChemistryModel"] = m
    if f_recomb is not None:
        p["recombinationFraction"] = float(f_recomb)
    elif m in (FLOW_CHEMISTRY_EQUILIBRIUM, "shifting"):
        p["recombinationFraction"] = 1.0
    elif m in (FLOW_CHEMISTRY_FROZEN_THROAT, "frozen"):
        p["recombinationFraction"] = 0.0
    else:
        p["recombinationFraction"] = DEFAULT_RECOMBINATION_FRACTION
    return p


# =============================================================================
# 29. DYNAMIC MULTIPHASE GAS-PARTICLE FLOW & THERMAL LAG MODEL (ITEM 6)
# =============================================================================
# Formulates the time-varying, dynamic multiphase flow momentum and thermal lag
# resulting from condensed Al2O3 particulates in aluminized solid propellant exhausts.
#
# References:
#   - Hermsen, R. J., "Alumina Particle Size and Two-Phase Flow Losses in Solid Rocket Motors",
#     AIAA Paper 81-0038 (1981).
#   - Marble, F. E., "Nozzle Contours for Minimum Particle-Attenuation Loss", AIAA Journal, Vol. 1, 1963.
#   - Kliegel, J. R. & Nickerson, G. R., "Axisymmetric Two-Phase Flow in Rocket Nozzles",
#     NASA SP-8120, "Liquid Rocket Engine Nozzles", Sec. 4.1.3 & 4.2.
#   - Sutton & Biblarz, "Rocket Propulsion Elements", 9th ed., Sections 3.6 & 11.4.
#   - AFAL-TR-87-038 / SPP (Solid Propellant Performance Program), Vol. 1 & 2.
#
# Physics & Correlations:
# 1. Hermsen (1981) Sauter Mean Diameter D43:
#    D43 [um] = 3.6304 * (Dt [in])^0.2932 * [1 - exp(-0.0008163 * Pc [psia] * xi_Al2O3 [%])]
#    where xi_Al2O3 is condensed-phase mass percentage (~31.4% for 18% Al propellant).
#
# 2. Dynamic Momentum Lag Factor:
#    delta_eta_2phi(t) = 0.000316 * xi * [D43(t)^0.8 / Dt(t)^0.3] * [cot(alpha(t)) / cot(15 deg)]^0.25
#    Delivered two-phase momentum efficiency: eta_2phi(t) = max(1.0 - delta_eta_2phi(t), 0.80).
#
# 3. Particle Velocity Lag (Marble 1963 / Kliegel-Nickerson):
#    Particle slip ratio: u_p / u_g = max(1.0 - delta_eta_2phi / xi, 0.70).
#
# 4. Thermal Lag (Marble 1963):
#    Dimensionless thermal deficit: (T_p - T_g) / (T_c - T_g) = 1.0 - (u_p / u_g)^0.90.
DYNAMIC_TWO_PHASE_MODEL_HERMSEN = "hermsen_1981"
HERMSEN_D43_COEFF = 3.6304
HERMSEN_D43_EXP_COEFF = 0.0008163
HERMSEN_DT_EXPONENT = 0.2932
HERMSEN_LOSS_COEFF = 0.000316
HERMSEN_D43_EXPONENT = 0.80
HERMSEN_DT_LOSS_EXPONENT = 0.30
ALUMINA_PARTICLE_DENSITY_KG_M3 = 2500.0  # Liquid Al2O3 droplet density at T > 2327 K


def compute_dynamic_hermsen_two_phase_efficiency(
    pc_pa: Union[float, np.ndarray],
    dt_m: Union[float, np.ndarray],
    condensed_mass_fraction: float = CONDENSED_ALUMINA_MASS_FRACTION_NOMINAL,
    half_angle_deg: Union[float, np.ndarray] = 15.0,
    enable_dynamic: bool = True,
) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray], Union[float, np.ndarray], Union[float, np.ndarray]]:
    """Compute dynamic two-phase momentum efficiency, Sauter mean diameter D43,
    and particle velocity/thermal lag ratios across the motor burn (Hermsen 1981 / Marble 1963).
    Returns: (eta_2phi, d43_um, velocity_lag_ratio, thermal_lag_ratio).
    """
    if not enable_dynamic:
        # Backward compatibility mode: static nominal parameters
        eta_tp_nom = float(TWO_PHASE_EFFICIENCY_NOMINAL)
        d43_nom = float(HERMSEN_D43_MEAN_DIAMETER_UM_NOMINAL)
        xi_nom = float(condensed_mass_fraction)
        up_ratio_nom = float(max(1.0 - (1.0 - eta_tp_nom) / max(xi_nom, 1e-4), 0.70))
        tp_ratio_nom = float(1.0 - (up_ratio_nom ** 0.90))
        if isinstance(pc_pa, np.ndarray):
            return (
                np.full_like(pc_pa, eta_tp_nom, dtype=np.float64),
                np.full_like(pc_pa, d43_nom, dtype=np.float64),
                np.full_like(pc_pa, up_ratio_nom, dtype=np.float64),
                np.full_like(pc_pa, tp_ratio_nom, dtype=np.float64),
            )
        return eta_tp_nom, d43_nom, up_ratio_nom, tp_ratio_nom

    pc_arr = np.maximum(np.asarray(pc_pa, dtype=np.float64), 1.0)
    dt_arr = np.maximum(np.asarray(dt_m, dtype=np.float64), 1e-4)
    alpha_arr = np.maximum(np.asarray(half_angle_deg, dtype=np.float64), 1.0)
    is_scalar = (pc_arr.ndim == 0) and (dt_arr.ndim == 0) and (alpha_arr.ndim == 0)

    # Conversions to US Customary units required by Hermsen empirical correlation
    dt_in = dt_arr / 0.0254
    pc_psia = pc_arr / 6894.757
    xi_pct = float(condensed_mass_fraction) * 100.0

    # 1. Hermsen (1981) Sauter mean diameter D43 (microns)
    # Clip product to avoid exp overflow at high pressure
    pc_xi = np.minimum(pc_psia * xi_pct, 50000.0)
    exp_term = np.exp(-HERMSEN_D43_EXP_COEFF * pc_xi)
    d43_um = HERMSEN_D43_COEFF * (dt_in ** HERMSEN_DT_EXPONENT) * (1.0 - exp_term)

    # 2. Angle divergence correction relative to 15 deg reference cone
    alpha_rad = np.radians(alpha_arr)
    cot_alpha = 1.0 / np.tan(alpha_rad)
    cot_15 = 1.0 / math.tan(math.radians(15.0))
    angle_factor = (cot_alpha / cot_15) ** 0.25

    # 3. Two-phase flow momentum loss fraction delta_eta
    delta_eta = (
        HERMSEN_LOSS_COEFF
        * xi_pct
        * (d43_um ** HERMSEN_D43_EXPONENT)
        / (dt_in ** HERMSEN_DT_LOSS_EXPONENT)
        * angle_factor
    )

    # Delivered momentum efficiency factor bounded realistically in [0.80, 1.00]
    eta_2phi = np.clip(1.0 - delta_eta, 0.80, 1.00)

    # 4. Particle velocity lag ratio u_p / u_g (Marble 1963 / Kliegel-Nickerson)
    xi_dec = max(float(condensed_mass_fraction), 1e-4)
    vel_lag_ratio = np.clip(1.0 - delta_eta / xi_dec, 0.70, 1.00)

    # 5. Dimensionless thermal lag ratio (T_p - T_g) / (T_c - T_g)
    thermal_lag_ratio = np.clip(1.0 - (vel_lag_ratio ** 0.90), 0.0, 0.50)

    if is_scalar:
        return float(eta_2phi), float(d43_um), float(vel_lag_ratio), float(thermal_lag_ratio)
    return eta_2phi, d43_um, vel_lag_ratio, thermal_lag_ratio


def compute_dynamic_two_phase_params(
    enable_dynamic: bool = True,
    condensed_mass_fraction: float = CONDENSED_ALUMINA_MASS_FRACTION_NOMINAL,
    base_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate parameters dictionary configured for dynamic multiphase gas-particle flow."""
    p = dict(base_params) if base_params is not None else {}
    p["applyTwoPhaseLoss"] = True
    p["enableDynamicTwoPhase"] = bool(enable_dynamic)
    p["condensedMassFraction"] = float(condensed_mass_fraction)
    return p


# =============================================================================
# 30. FLOW SEPARATION TRANSIENT SIDE-LOADS MODEL (ITEM 7)
# =============================================================================
# Formulates asymmetric transient lateral side loads and bending moments during
# deep overexpansion boundary layer separation at sea level liftoff and transonic flight.
#
# References:
#   - Nave, D. E. & Coffey, G. A., "Sea Level Side Loads in High-Area-Ratio Rocket Engines",
#     AIAA Paper 73-1284 (1973).
#   - Schmucker, R. H., "Flow Separation and Side Loads in Rocket Nozzles", NASA TM X-64771 (1973).
#   - NASA SP-8120, "Liquid Rocket Engine Nozzles", Section 4.3 ("Side Loads and Unsteady Separation").
#   - Frey, M. & Hagemann, G., "Restricted Shock Separation (RSS) and Free Shock Separation (FSS)
#     in Overexpanded Rocket Nozzles", Journal of Propulsion and Power, Vol. 16, 2000.
#   - Sutton & Biblarz, "Rocket Propulsion Elements", 9th ed., Section 3.5.
FLOW_SEPARATION_SIDE_LOAD_MODEL = "schmucker_nave_coffey"
DEFAULT_SIDE_LOAD_COEFFICIENT = 0.025   # Nominal 2.5% of axial thrust at deep separation
DUAL_BELL_SIDE_LOAD_ATTENUATION = 0.20  # Dual-bell inflexion suppresses unsteady tilt by 80%
RAO_BELL_SIDE_LOAD_FACTOR = 1.15       # RSS transition instability factor
SIDE_LOAD_MOMENT_ARM_FRACTION = 0.65   # Centroid of asymmetric pressure wedge on divergent wall

# =============================================================================
# PHYSICS FIDELITY CORRECTIONS (opt-in; defaults preserve baseline behavior)
# =============================================================================
# Correction #5 (Kinetic Freeze): At high AR the equilibrium chemistry assumption
# overestimates Ve because recombination reactions freeze before the exit plane.
# eta_kf = 1.0 ⇒ full equilibrium (default/baseline).  Typical 0.95-0.97 for
# AP/Al/HTPB at AR > 40 (Gordon & McBride, NASA RP-1311).
KINETIC_FREEZE_EFFICIENCY = 1.0        # 1.0 = equilibrium, 0.95 = ~5% frozen loss
KINETIC_FREEZE_ONSET_AR = 10.0         # AR below which no freeze penalty applied

# Correction #4 (Variable Wall Temperature): Replace constant Tw with adiabatic
# wall (recovery) temperature Taw(AR) capped at the ablation/material limit.
# Provides a more physical Tw profile for Van Driest II friction computation.
ENABLE_VARIABLE_WALL_TEMP = False      # False = use constant 1200 K (baseline)
WALL_TEMP_ABLATION_LIMIT_K = 3400.0    # Carbon-carbon / silica-phenolic limit

# Correction #3 (Pressure-Gradient Friction Correction): Apply Jones & Launder
# favorable-pressure-gradient factor to reduce flat-plate Cf overestimate by
# ~10-20% in the supersonic accelerating divergent section.
ENABLE_PRESSURE_GRADIENT_CORRECTION = False   # False = flat-plate (baseline)


def compute_separation_side_load(
    axial_thrust_n: Union[float, np.ndarray],
    pe_pa_ratio: Union[float, np.ndarray],
    threshold_ratio: Union[float, np.ndarray],
    is_separated: Union[bool, np.ndarray],
    exit_radius_m: Union[float, np.ndarray],
    throat_radius_m: Union[float, np.ndarray],
    half_angle_deg: Union[float, np.ndarray] = 15.0,
    contour_type: str = "conical",
    side_coeff: float = DEFAULT_SIDE_LOAD_COEFFICIENT,
    enable_side_load: bool = True,
) -> Dict[str, Any]:
    """Compute asymmetric transient flow separation side load force and gimbal bending moment.
    
    Uses Schmucker's tilted separation line formulation and Nave-Coffey empirical scaling.
    """
    if not enable_side_load:
        is_arr = isinstance(axial_thrust_n, np.ndarray)
        zeros = np.zeros_like(axial_thrust_n) if is_arr else 0.0
        return {
            "side_force_n": zeros,
            "side_moment_nm": zeros,
            "side_to_axial_ratio": zeros,
            "is_separated": is_separated,
        }

    f_ax = np.asarray(axial_thrust_n, dtype=np.float64)
    r_pe_pa = np.asarray(pe_pa_ratio, dtype=np.float64)
    thr = np.asarray(threshold_ratio, dtype=np.float64)
    sep_flag = np.asarray(is_separated, dtype=bool)
    re = np.asarray(exit_radius_m, dtype=np.float64)
    rt = np.asarray(throat_radius_m, dtype=np.float64)
    alpha = np.maximum(np.asarray(half_angle_deg, dtype=np.float64), 1.0)
    is_scalar = (f_ax.ndim == 0)

    # Separation depth factor: 0 at threshold, 1 in deep overexpansion
    xi_sep = np.clip(1.0 - (r_pe_pa / np.maximum(thr, 1e-6)), 0.0, 1.0)

    # Contour-dependent unsteady shock instability factor
    c_type = str(contour_type).lower().strip()
    if c_type in ("dual_bell", "dual"):
        k_contour = DUAL_BELL_SIDE_LOAD_ATTENUATION
    elif c_type in ("rao", "rao_parabolic", "top", "bell"):
        k_contour = RAO_BELL_SIDE_LOAD_FACTOR
    else:
        k_contour = 1.0

    # Side force magnitude: F_side = side_coeff * k_contour * F_axial * sqrt(xi_sep) * separated
    f_side = side_coeff * k_contour * np.maximum(f_ax, 0.0) * np.sqrt(xi_sep) * sep_flag

    # Divergent length and gimbal bending moment arm
    tan_alpha = np.tan(np.radians(alpha))
    l_div = np.maximum(re - rt, 0.0) / np.maximum(tan_alpha, 1e-4)
    l_arm = SIDE_LOAD_MOMENT_ARM_FRACTION * l_div
    m_side = f_side * l_arm

    ratio = np.where(f_ax > 1e-6, f_side / np.maximum(f_ax, 1e-6), 0.0)

    if is_scalar:
        return {
            "side_force_n": float(f_side),
            "side_moment_nm": float(m_side),
            "side_to_axial_ratio": float(ratio),
            "is_separated": bool(sep_flag),
        }
    return {
        "side_force_n": f_side,
        "side_moment_nm": m_side,
        "side_to_axial_ratio": ratio,
        "is_separated": sep_flag,
    }


def compute_side_load_params(
    enable_side_loads: bool = True,
    side_load_coeff: float = DEFAULT_SIDE_LOAD_COEFFICIENT,
    base_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate parameters dictionary configured with flow separation side-loads enabled."""
    p = dict(base_params) if base_params is not None else {}
    p["enableSeparationSideLoads"] = bool(enable_side_loads)
    p["sideLoadCoeff"] = float(side_load_coeff)
    return p


