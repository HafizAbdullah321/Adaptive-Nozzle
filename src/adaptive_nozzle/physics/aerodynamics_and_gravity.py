"""adaptive_nozzle.physics.aerodynamics_and_gravity

External aerodynamics, annular base drag relief, Hoerner plume base bleed, skirt flare wave drag,
aeroelastic flutter, Newtonian gravity, trim drag, PIBLS recirculation, OASPL, and buffet.
"""

import math
from typing import Dict, Any, Tuple, Optional, Union
import numpy as np

# =============================================================================
# 13. ANNULAR PLUME-INDUCED BASE DRAG RELIEF MODEL (P4)
# =============================================================================
# Couples variable nozzle area expansion Ae(t) to aerodynamic base suction relief:
# As the adaptive nozzle expands from AR0 (Ae0) to ARmax (Aemax), the exposed
# aft-facing annular base cavity area:
#     A_base(t) = max(pi/4 * D_body^2 - Ae(t), 0)
# shrinks from 0.0841 m^2 to 0.0362 m^2 (a 56.95% reduction in base suction area).
# References:
#   - Hoerner, S. F., "Fluid-Dynamic Drag", Chapter X: Base Drag (1965).
#   - Brazzel, C. E. and Henderson, J. H., "An Analytical and Experimental Investigation
#     of Rocket Base Pressures", J. Spacecraft, Vol. 3, No. 6, 1966.
#   - NASA SP-8049, "Solid Rocket Motor Nozzles", 1976.
ANNULAR_BASE_DRAG_RELIEF_ENABLED_DEFAULT = False
ANNULAR_BASE_DRAG_FRACTION_DEFAULT = 0.40       # Base drag fraction of total subsonic Cd
ANNULAR_BASE_AREA_OVER_M2_DEFAULT = 0.80        # High-Mach asymptote parameter


def compute_annular_base_area(d_body_m: float, ae_m2: float) -> float:
    """Compute the exposed aft-facing blunt annular base area:
    A_base = max(pi/4 * D_body^2 - Ae, 0.0).
    """
    a_body = math.pi * 0.25 * (float(d_body_m) ** 2)
    return max(a_body - float(ae_m2), 0.0)


def compute_base_area_relief_factor(d_body_m: float, ae_m2: float, ae0_m2: float) -> float:
    """Compute the normalized base area relief factor:
    eta_base = A_base(Ae) / A_base(Ae0)
    Ranges from 1.0 at launch (Ae = Ae0, 0% relief) down to ~0.4305 at full expansion (56.95% relief).
    """
    a_base_0 = compute_annular_base_area(d_body_m, ae0_m2)
    if a_base_0 <= 1e-12:
        return 1.0
    a_base_curr = compute_annular_base_area(d_body_m, ae_m2)
    return float(np.clip(a_base_curr / a_base_0, 0.0, 1.0))


def compute_annular_base_cavity_reduction_percent(d_body_m: float, ae0_m2: float, aemax_m2: float) -> float:
    """Compute percentage reduction in base cavity area from launch to full expansion:
    reduction = (A_base(Ae0) - A_base(Aemax)) / A_base(Ae0) * 100%.
    """
    a_base_0 = compute_annular_base_area(d_body_m, ae0_m2)
    a_base_max = compute_annular_base_area(d_body_m, aemax_m2)
    if a_base_0 <= 1e-12:
        return 0.0
    return float((a_base_0 - a_base_max) / a_base_0 * 100.0)


# =============================================================================
# 26. TRANSONIC WAVE DRAG & POWERED PLUME BASE BLEED MODEL (NASA SP-8061 / HOERNER / STONEY)
# =============================================================================
# Modeling the coupled interaction between rocket vehicle transonic wave drag,
# base cavity expansion geometry, and supersonic exhaust plume recompression.
#
# References:
#   - NASA SP-8061, "Aerodynamic Drag of Rocket Vehicles", May 1970, Section 3.2 (Base Drag).
#   - Hoerner, S. F., "Fluid-Dynamic Drag", 1965, Chapter 10 (Base Drag), Eq. 10-22 & 10-23.
#   - Stoney, W. E., "Collection of Zero-Lift Drag Data on Bodies of Revolution Between
#     Mach Numbers of 0.8 and 2.0", NASA TR-R-100, 1961.
#   - Cortright, A. H. & Schroeder, A. H., "Preliminary Investigation of Effectiveness of Base Bleed
#     in Reducing Drag of Blunt-Base Bodies in Supersonic Stream", NACA RM-E51A26, 1951.
#   - Baughman, L. E. & Kochendorfer, F. D., "Jet Effects on Base Pressures of Conical Afterbodies",
#     NACA RM-E57E06, 1957.
#
# Aerodynamic Formulation:
#   1. Zero-lift drag breakdown:
#      Cd(M) = Cd_fric(M) + Cd_wave(M) + Cd_base(M)
#   2. Geometric Base Annular Area Ratio:
#      A_base(t) = max(A_body - Ae(t), 0.0)
#      eta_base(t) = A_base(t) / A_base_0
#   3. Powered Exhaust Plume Base Bleed Recompression:
#      Under powered ascent with an underexpanded or moderately expanded jet plume,
#      the supersonic jet boundary induces a recompression oblique shock that deflects
#      the external freestream and pressurizes the base cavity (plume-induced boattailing):
#      zeta_bleed(Pe/Pa) = 1.0 - k_plume * tanh(beta_plume * (Pe / Pa))
#      When power is off (coast / post-burnout), zeta_bleed = 1.0 (unpowered base suction).
#   4. Coupled Effective Base Drag:
#      Cd_base_powered(M, t) = Cd_base_poweroff(M) * eta_base(t) * zeta_bleed(Pe/Pa)
# =============================================================================

BASE_BLEED_PLUME_FACTOR = 0.45            # Max plume recompression base suction relief (NASA SP-8061 / Hoerner)
BASE_BLEED_PRESSURE_RATIO_SCALE = 0.50    # Plume expansion scale factor beta_plume
TRANSONIC_WAVE_DRAG_PEAK_MACH = 1.05      # Stoney TR-R-100 transonic wave drag peak Mach


def compute_hoerner_base_drag_relief(
    M: Union[float, np.ndarray],
    Ae: Union[float, np.ndarray],
    D_body: float,
    Ae0: float,
    Pe_over_Pa: Optional[Union[float, np.ndarray]] = None,
    is_powered: bool = True,
    k_plume: float = BASE_BLEED_PLUME_FACTOR,
    beta_plume: float = BASE_BLEED_PRESSURE_RATIO_SCALE,
) -> Dict[str, Any]:
    """Compute geometric base area reduction and supersonic plume base bleed relief factor
    following NASA SP-8061 and Hoerner (1965).
    """
    M_arr = np.asarray(M, dtype=np.float64)
    Ae_arr = np.asarray(Ae, dtype=np.float64)
    A_body = math.pi * 0.25 * (float(D_body) ** 2)
    A_base_0 = max(A_body - float(Ae0), 1e-9)

    A_base = np.maximum(A_body - Ae_arr, 0.0)
    eta_base = np.clip(A_base / A_base_0, 0.0, 1.0)

    if is_powered and Pe_over_Pa is not None:
        pr = np.maximum(np.asarray(Pe_over_Pa, dtype=np.float64), 0.0)
        # Transonic/supersonic shear layer activation: plume recompression requires external freestream flow
        phi_m = np.clip(M_arr / 0.6, 0.0, 1.0)
        # Underexpanded plume mushrooms outwards, raising base cavity pressure
        zeta_plume = 1.0 - phi_m * float(k_plume) * np.tanh(float(beta_plume) * pr)
        zeta_plume = np.clip(zeta_plume, 1.0 - float(k_plume), 1.0)
    else:
        zeta_plume = np.ones_like(eta_base) if isinstance(eta_base, np.ndarray) else 1.0

    total_relief_factor = eta_base * zeta_plume

    return {
        "A_body_m2": float(A_body) if np.ndim(A_body) == 0 else A_body,
        "A_base_0_m2": float(A_base_0) if np.ndim(A_base_0) == 0 else A_base_0,
        "A_base_m2": A_base,
        "eta_base_geometric": eta_base,
        "zeta_plume_bleed": zeta_plume,
        "total_relief_factor": total_relief_factor,
        "base_cavity_reduction_pct": (1.0 - eta_base) * 100.0,
        "max_plume_relief_pct": float(k_plume) * 100.0,
    }


# =============================================================================
# 32. SUPERSONIC CONICAL SKIRT FLARE WAVE DRAG (HOERNER CH. 16 / NASA SP-8061 / STONEY)
# =============================================================================
# When a rocket nozzle exit area Ae(t) expands beyond the cylindrical body cross-section
# A_body = (pi/4)*D_body^2, the protruding skirt lip acts as a forward-facing conical flare
# in the supersonic freestream flow (Hoerner 1965, NASA TR R-100, NASA SP-8061).
# The attached oblique conical shock wave induces positive wave drag on the protruding
# frontal area Delta_A_flare = max(Ae - A_body, 0), penalizing unconstrained lateral expansion.
#
# References:
#   1. Hoerner, S. F., "Fluid-Dynamic Drag: Theoretical, Experimental and Statistical Information",
#      1965, Chapter 16 ("Drag of Streamlined and Ring-Shaped Bodies - Conical Flares and Boattails").
#   2. NASA SP-8061: "Aerodynamic and Rocket-Exhaust-Plume Interaction", 1972.
#   3. Stoney, W. E. Jr., "Collection of Zero-Lift Drag Data on Bodies of Revolution from Free-Flight Tests",
#      NASA TR R-100, 1961.
#   4. ESDU 76015: "Transonic and Supersonic Wave Drag of Conical Flares on Axisymmetric Bodies".

DEFAULT_ENABLE_SKIRT_FLARE_WAVE_DRAG: bool = False
DEFAULT_SKIRT_FLARE_HALF_ANGLE_DEG: float = 15.0
DEFAULT_SKIRT_FLARE_VISC_FACTOR: float = 1.12
SKIRT_FLARE_TRANSONIC_M_LOWER: float = 0.85
SKIRT_FLARE_TRANSONIC_M_UPPER: float = 1.20


def compute_skirt_flare_wave_drag(
    mach: Union[float, np.ndarray],
    ae: Optional[Union[float, np.ndarray]],
    d_body: Optional[float],
    flare_half_angle_deg: float = DEFAULT_SKIRT_FLARE_HALF_ANGLE_DEG,
    k_visc: float = DEFAULT_SKIRT_FLARE_VISC_FACTOR,
    enable_flare: bool = True,
) -> Union[float, np.ndarray]:
    """
    Computes supersonic conical flare wave drag coefficient Delta_Cd_flare(M) referenced to vehicle body area.

    If Ae <= A_body, Delta_A_flare = 0.0, returning 0.0 drag.
    If Ae > A_body, calculates the wave drag on the protruding annular flare using Hoerner's conical shock model.

    Parameters:
        mach: Mach number or array of Mach numbers.
        ae: Nozzle exit area or array of exit areas (m^2).
        d_body: Vehicle cylindrical body diameter (m).
        flare_half_angle_deg: External flare half-angle in degrees (nominally 15.0 deg).
        k_visc: Viscous displacement correction factor (nominally 1.12).
        enable_flare: Master toggle. If False, returns 0.0.

    Returns:
        Delta_Cd_flare referenced to A_body (float or np.ndarray matching mach).
    """
    is_scalar = np.isscalar(mach) and (ae is None or np.isscalar(ae))
    m_arr = np.atleast_1d(np.asarray(mach, dtype=np.float64))

    if not enable_flare or ae is None or d_body is None or d_body <= 1e-6:
        res = np.zeros_like(m_arr)
        return float(res[0]) if is_scalar else res

    ae_arr = np.atleast_1d(np.asarray(ae, dtype=np.float64))
    a_body = math.pi * 0.25 * (float(d_body) ** 2)

    delta_a = np.maximum(ae_arr - a_body, 0.0)
    sigma_flare = delta_a / max(a_body, 1e-9)

    # Transonic ramp: 0 for M <= 0.85; cosine blend 0.85 to 1.20; 1 for M >= 1.20
    psi = np.where(
        m_arr <= SKIRT_FLARE_TRANSONIC_M_LOWER,
        0.0,
        np.where(
            m_arr >= SKIRT_FLARE_TRANSONIC_M_UPPER,
            1.0,
            0.5 * (1.0 - np.cos(math.pi * (m_arr - SKIRT_FLARE_TRANSONIC_M_LOWER) / (SKIRT_FLARE_TRANSONIC_M_UPPER - SKIRT_FLARE_TRANSONIC_M_LOWER))),
        ),
    )

    theta = math.radians(float(flare_half_angle_deg))
    sin2 = (math.sin(theta)) ** 2

    m_term = np.sqrt(np.maximum(m_arr ** 2 - 1.0, 0.04))
    cd_front = k_visc * 2.0 * sin2 * (1.0 / m_term + 1.0) * (m_arr ** 2 / (m_arr ** 2 + 1.0))

    cd_flare = sigma_flare * cd_front * psi
    return float(cd_flare[0]) if is_scalar else cd_flare


def compute_skirt_flare_params(
    enable_flare: bool = True,
    flare_half_angle_deg: float = DEFAULT_SKIRT_FLARE_HALF_ANGLE_DEG,
    flare_visc_factor: float = DEFAULT_SKIRT_FLARE_VISC_FACTOR,
    base_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate parameters dictionary configured with supersonic skirt flare wave drag enabled."""
    p = dict(base_params) if base_params is not None else {}
    p["enableSkirtFlareWaveDrag"] = bool(enable_flare)
    p["skirtFlareHalfAngleDeg"] = float(flare_half_angle_deg)
    p["skirtFlareViscFactor"] = float(flare_visc_factor)
    return p


# ===========================================================================
# Section 33: Dynamic Aeroelastic Flutter & Panel Divergence Limits on Thin-Wall Skirts
# Grounded in:
#   1. Bisplinghoff, R. L., & Ashley, H., "Principles of Aeroelasticity",
#      John Wiley & Sons, New York, 1962 (Chapter 10: "Panel Flutter").
#   2. Dowell, E. H., "A Modern Course in Aeroelasticity",
#      Sijthoff & Noordhoff, 1978.
#   3. NASA SP-8022: "Dynamic Flutter and Divergence of Aircraft and Spacecraft
#      Shells and Panels", NASA Space Vehicle Design Criteria (Structures), 1970.
#   4. Dugundji, J., "Theoretical Considerations of Panel Flutter at High
#      Supersonic Mach Numbers", AIAA Journal, Vol. 4, No. 7, 1966.
#   5. Hedgepeth, J. M., "Flutter of Rectangular Simply Supported Panels at High
#      Supersonic Speeds", J. Aeronautical Sciences, Vol. 24, No. 8, 1957.
# ===========================================================================

DEFAULT_ENABLE_AEROELASTIC_FLUTTER: bool = False
DEFAULT_SKIRT_WALL_THICKNESS_M: float = 0.0018        # 1.8 mm refractory composite (C/SiC or C/C)
DEFAULT_SKIRT_YOUNGS_MODULUS_PA: float = 95.0e9       # 95 GPa Young's modulus at elevated T (~1400 K)
DEFAULT_SKIRT_POISSON_RATIO: float = 0.18             # Poisson's ratio for C/SiC ceramic matrix composite
DEFAULT_SKIRT_DENSITY_KG_M3: float = 2200.0           # 2200 kg/m^3 density for 2.5D C/SiC
FLUTTER_SAFETY_MARGIN_THRESHOLD: float = 0.50         # NASA-STD-5001 / NASA SP-8022 minimum required MS
LAMBDA_CRIT_FLAT_PANEL: float = 512.6                 # Clamped supersonic panel flutter eigenvalue
SKIRT_CURVATURE_STIFFENING_FACTOR: float = 0.085      # NASA SP-8022 curvature stiffening parameter K_curv


def compute_skirt_flexural_rigidity(
    thickness_m: float = DEFAULT_SKIRT_WALL_THICKNESS_M,
    youngs_modulus_pa: float = DEFAULT_SKIRT_YOUNGS_MODULUS_PA,
    poisson_ratio: float = DEFAULT_SKIRT_POISSON_RATIO,
) -> float:
    """
    Computes flexural rigidity D_flex (N*m) of the skirt shell per unit width.
    D_flex = E * t_w^3 / [12 * (1 - nu^2)]
    """
    t = max(float(thickness_m), 1e-6)
    e = max(float(youngs_modulus_pa), 1e6)
    nu = float(poisson_ratio)
    d_flex = (e * (t ** 3)) / (12.0 * max(1.0 - nu ** 2, 0.01))
    return float(d_flex)


def compute_skirt_critical_flutter_q(
    mach: Union[float, np.ndarray],
    exit_radius_m: Union[float, np.ndarray],
    skirt_length_m: Union[float, np.ndarray] = 0.35,
    thickness_m: float = DEFAULT_SKIRT_WALL_THICKNESS_M,
    youngs_modulus_pa: float = DEFAULT_SKIRT_YOUNGS_MODULUS_PA,
    poisson_ratio: float = DEFAULT_SKIRT_POISSON_RATIO,
    k_curv: float = SKIRT_CURVATURE_STIFFENING_FACTOR,
) -> Union[float, np.ndarray]:
    """
    Computes critical freestream flutter dynamic pressure q_crit(M) (Pa) for an axisymmetric
    conical/cylindrical thin-walled shell per Bisplinghoff & Ashley (1962) and NASA SP-8022.

    q_crit = (lambda_eff * beta * D_flex) / (2 * L_skirt^3) * f_dip(M)

    where:
      D_flex = E * t_w^3 / (12 * (1 - nu^2))
      lambda_eff = lambda_flat * [1 + K_curv * L_skirt^2 / (R_exit * t_w)]
      beta = sqrt(max(M^2 - 1, 0.04))
      f_dip = transonic reduction factor for M in [0.85, 1.25]
    """
    is_scalar = np.isscalar(mach) and np.isscalar(exit_radius_m) and np.isscalar(skirt_length_m)
    m_arr = np.atleast_1d(np.asarray(mach, dtype=np.float64))
    r_arr = np.atleast_1d(np.asarray(exit_radius_m, dtype=np.float64))
    l_arr = np.atleast_1d(np.asarray(skirt_length_m, dtype=np.float64))

    # Broadcast to common shape
    m_arr, r_arr, l_arr = np.broadcast_arrays(m_arr, r_arr, l_arr)

    d_flex = compute_skirt_flexural_rigidity(thickness_m, youngs_modulus_pa, poisson_ratio)
    t_w = max(float(thickness_m), 1e-6)

    # Shell curvature geometric stiffening factor (NASA SP-8022 Sec. 4.2)
    # Cylindrical/conical curvature couples circumferential membrane tension with bending
    curv_factor = 1.0 + float(k_curv) * (l_arr ** 2) / np.maximum(r_arr * t_w, 1e-9)
    lambda_eff = LAMBDA_CRIT_FLAT_PANEL * curv_factor

    # Supersonic aerodynamic parameter beta = sqrt(M^2 - 1)
    beta = np.sqrt(np.maximum(m_arr ** 2 - 1.0, 0.04))

    # Transonic dip function: accounts for near-sonic unsteady acoustic reflection (Dowell 1978)
    # Reaches a minimum at M ~ 1.15 and rises into high supersonic speeds
    f_dip = 0.65 + 0.35 * np.tanh(4.0 * (m_arr - 1.10))
    f_dip = np.clip(f_dip, 0.50, 1.0)

    # Critical flutter dynamic pressure (Piston Theory with curvature & edge restraint)
    q_crit = (lambda_eff * beta * d_flex) / (2.0 * np.maximum(l_arr ** 3, 1e-6)) * f_dip

    return float(q_crit[0]) if is_scalar else q_crit


def compute_aeroelastic_flutter_margins(
    freestream_q_pa: Union[float, np.ndarray],
    mach: Union[float, np.ndarray],
    exit_radius_m: Union[float, np.ndarray],
    skirt_length_m: Union[float, np.ndarray] = 0.35,
    thickness_m: float = DEFAULT_SKIRT_WALL_THICKNESS_M,
    youngs_modulus_pa: float = DEFAULT_SKIRT_YOUNGS_MODULUS_PA,
    poisson_ratio: float = DEFAULT_SKIRT_POISSON_RATIO,
    enable_flutter: bool = True,
) -> Dict[str, Any]:
    """
    Computes instantaneous flutter dynamic pressure and aeroelastic margin of safety:
    MS_flutter(t) = q_crit(t) / q_freestream(t) - 1.0
    """
    if not enable_flutter:
        return {
            "enableAeroelasticFlutter": False,
            "qCritPa": np.zeros_like(freestream_q_pa),
            "marginOfSafety": np.full_like(freestream_q_pa, 999.0),
            "minMarginOfSafety": 999.0,
            "isFlutterSafe": True,
        }

    q_crit = compute_skirt_critical_flutter_q(
        mach=mach,
        exit_radius_m=exit_radius_m,
        skirt_length_m=skirt_length_m,
        thickness_m=thickness_m,
        youngs_modulus_pa=youngs_modulus_pa,
        poisson_ratio=poisson_ratio,
    )
    q_flight = np.maximum(np.asarray(freestream_q_pa, dtype=np.float64), 1.0)
    ms_series = (q_crit / q_flight) - 1.0
    min_ms = float(np.min(ms_series))
    is_safe = bool(min_ms >= FLUTTER_SAFETY_MARGIN_THRESHOLD)

    return {
        "enableAeroelasticFlutter": True,
        "qCritPa": q_crit,
        "marginOfSafety": ms_series,
        "minMarginOfSafety": min_ms,
        "isFlutterSafe": is_safe,
    }


def compute_aeroelastic_flutter_params(
    enable_flutter: bool = True,
    thickness_m: float = DEFAULT_SKIRT_WALL_THICKNESS_M,
    youngs_modulus_pa: float = DEFAULT_SKIRT_YOUNGS_MODULUS_PA,
    poisson_ratio: float = DEFAULT_SKIRT_POISSON_RATIO,
    base_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate parameters dictionary configured with aeroelastic flutter verification enabled."""
    p = dict(base_params) if base_params is not None else {}
    p["enableAeroelasticFlutter"] = bool(enable_flutter)
    p["skirtWallThicknessM"] = float(thickness_m)
    p["skirtYoungsModulusPa"] = float(youngs_modulus_pa)
    p["skirtPoissonRatio"] = float(poisson_ratio)
    return p


# ===========================================================================
# Section 34: High-Altitude Newtonian Gravitational Potential & Keplerian Energy Parity Model
# Grounded in:
#   1. US Standard Atmosphere, 1976 (USSA-1976), NOAA/NASA/USAF, Washington D.C., 1976.
#   2. National Imagery and Mapping Agency (NIMA), "Department of Defense World
#      Geodetic System 1984: Its Definition and Relationships with Local Geodetic
#      Systems", NIMA TR 8350.2, 3rd ed., 2000.
#   3. Bate, R. R., Mueller, D. D., & White, J. E., "Fundamentals of Astrodynamics",
#      Dover Publications, 1971 (Chapter 1: "Two-Body Orbital Mechanics").
#   4. Somigliana, C., "Teoria del campo gravitazionale dell'ellissoide di rotazione",
#      Memorie della Societa Astronomica Italiana, 1929.
# ===========================================================================

STANDARD_GRAVITY: float = 9.80665                    # Standard gravitational acceleration g0 (m/s^2)
EARTH_RADIUS_EQUATORIAL_M: float = 6_378_137.0        # WGS-84 semi-major axis a (m)
EARTH_RADIUS_POLAR_M: float = 6_356_752.3142         # WGS-84 semi-minor axis b (m)
EARTH_RADIUS_MEAN_M: float = 6_371_000.0             # Standard spherical volumetric mean radius R_E (m)
EARTH_MU_M3_S2: float = 3.986004418e14               # Earth standard gravitational parameter GM (m^3/s^2)
EARTH_J2_ZONAL_HARMONIC: float = 1.08263e-3          # WGS-84 second dynamic form factor J_2
DEFAULT_GRAVITATIONAL_MODEL: str = "inverse_square"   # "inverse_square", "keplerian_j2", "constant_g0"


def compute_newtonian_gravity(
    altitude_m: Union[float, np.ndarray],
    latitude_deg: float = 0.0,
    model: str = DEFAULT_GRAVITATIONAL_MODEL,
    r_earth: float = EARTH_RADIUS_MEAN_M,
    g0: float = STANDARD_GRAVITY,
) -> Union[float, np.ndarray]:
    """
    Computes local gravitational acceleration g(z) (m/s^2) as a function of geometric
    altitude ASL per USSA-1976, Newton, and WGS-84.

    Models:
      - "constant_g0": Legacy flat-Earth uncoupled constant g = g0.
      - "inverse_square": High-altitude Newtonian inverse-square g(z) = g0 * (Re / (Re + z))^2.
      - "keplerian_j2": Oblate Earth inverse-square with WGS-84 J2 zonal harmonic oblateness.
    """
    is_scalar = np.isscalar(altitude_m)
    z_arr = np.atleast_1d(np.asarray(altitude_m, dtype=np.float64))
    z_clamped = np.maximum(z_arr, 0.0)

    if model == "constant_g0":
        res = np.full_like(z_clamped, float(g0))
        return float(res[0]) if is_scalar else res

    # Inverse-square core: g(z) = g0 * (Re / (Re + z))^2
    ratio = float(r_earth) / (float(r_earth) + z_clamped)
    g_inv_sq = float(g0) * (ratio ** 2)

    if model == "keplerian_j2":
        phi = math.radians(float(latitude_deg))
        sin2 = math.sin(phi) ** 2
        # J2 zonal harmonic Legendre term: P2(sin phi) = 0.5 * (3*sin^2(phi) - 1)
        j2_factor = 1.0 - 1.5 * EARTH_J2_ZONAL_HARMONIC * (ratio ** 2) * (3.0 * sin2 - 1.0)
        res = g_inv_sq * j2_factor
        return float(res[0]) if is_scalar else res

    return float(g_inv_sq[0]) if is_scalar else g_inv_sq


def compute_geopotential_altitude(
    geometric_alt_m: Union[float, np.ndarray],
    r_earth: float = EARTH_RADIUS_MEAN_M,
) -> Union[float, np.ndarray]:
    """
    Converts geometric altitude z (m) to geopotential altitude H (m) per USSA-1976:
    H = (R_E * z) / (R_E + z)
    """
    is_scalar = np.isscalar(geometric_alt_m)
    z = np.atleast_1d(np.asarray(geometric_alt_m, dtype=np.float64))
    h_geo = (float(r_earth) * z) / (float(r_earth) + z)
    return float(h_geo[0]) if is_scalar else h_geo


def compute_geometric_altitude(
    geopotential_alt_m: Union[float, np.ndarray],
    r_earth: float = EARTH_RADIUS_MEAN_M,
) -> Union[float, np.ndarray]:
    """
    Converts geopotential altitude H (m) to geometric altitude z (m) per USSA-1976:
    z = (R_E * H) / (R_E - H)
    """
    is_scalar = np.isscalar(geopotential_alt_m)
    h = np.atleast_1d(np.asarray(geopotential_alt_m, dtype=np.float64))
    z_geom = (float(r_earth) * h) / np.maximum(float(r_earth) - h, 1e-3)
    return float(z_geom[0]) if is_scalar else z_geom


def compute_keplerian_apogee(
    burnout_alt_m: float,
    burnout_vel_m_s: float,
    r_earth: float = EARTH_RADIUS_MEAN_M,
    mu: float = EARTH_MU_M3_S2,
) -> float:
    """
    Computes analytical two-body Keplerian ballistic apogee altitude (m) from burnout state
    assuming purely radial exoatmospheric ballistic coast (zero atmospheric drag):
    E_spec = 0.5 * v_b^2 - mu / (R_E + z_b) = -mu / (R_E + z_apogee)
    """
    r_b = float(r_earth) + max(float(burnout_alt_m), 0.0)
    v_b = max(float(burnout_vel_m_s), 0.0)
    spec_energy = 0.5 * (v_b ** 2) - (float(mu) / r_b)

    # Parabolic escape threshold (E >= 0)
    if spec_energy >= 0.0:
        return float("inf")

    r_apogee = -float(mu) / (2.0 * spec_energy) if spec_energy < -1e-6 else float("inf")
    # For a radial trajectory, r_apogee = r_b / [1 - r_b * v_b^2 / (2 * mu)]
    denom = 1.0 - (r_b * (v_b ** 2)) / (2.0 * float(mu))
    if denom <= 1e-6:
        return float("inf")
    r_apogee_radial = r_b / denom
    z_apogee = r_apogee_radial - float(r_earth)
    return float(max(z_apogee, burnout_alt_m))


def compute_gravity_loss(
    t_series: np.ndarray,
    alt_series: np.ndarray,
    model: str = DEFAULT_GRAVITATIONAL_MODEL,
    r_earth: float = EARTH_RADIUS_MEAN_M,
) -> float:
    """
    Computes integrated flight gravity loss Delta_v_grav = int_0^tb g(z(t)) dt (m/s).
    """
    t = np.asarray(t_series, dtype=np.float64)
    z = np.asarray(alt_series, dtype=np.float64)
    if len(t) < 2 or len(z) < 2:
        return 0.0
    g_vals = compute_newtonian_gravity(z, model=model, r_earth=r_earth)
    loss = float(np.trapz(g_vals, t)) if hasattr(np, "trapz") else float(np.trapezoid(g_vals, t))
    return float(loss)


def compute_gravity_parameters(
    model: str = DEFAULT_GRAVITATIONAL_MODEL,
    base_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate parameters dictionary configured with gravitational model selection."""
    p = dict(base_params) if base_params is not None else {}
    p["gravityModel"] = str(model)
    return p


# ===========================================================================
# Section 37: Dynamic High-Angle Aerodynamic Alpha Pitch-Yaw Trim Drag & Nozzle Vectoring Side-Force Moment Coupling Model
# Grounded in:
#   1. NASA SP-8001: "Atmospheric Winds, Gusts and Turbulence Guidelines for Aerospace Vehicle Design", 1971.
#   2. Etkin, B., and Reid, L. D., "Dynamics of Flight: Stability and Control", 3rd ed., John Wiley & Sons, 1996.
#   3. Hoerner, S. F., "Fluid-Dynamic Drag", Chapter 17: "Transverse Force and Drag at Angle of Attack", 1965.
#   4. Barrowman, J. S., "The Theoretical Prediction of the Center of Pressure", Centuri Engineering Co., 1966.
#   5. Roskam, J., "Airplane Flight Dynamics and Automatic Flight Controls", DARcorporation, 2001.
# ===========================================================================

DEFAULT_ENABLE_ALPHA_TRIM_DRAG_VECTORING: bool = False
DEFAULT_WIND_SHEAR_PEAK_VELOCITY_M_S: float = 25.0       # 95% design wind gust in tropopause jet stream (NASA SP-8001)
DEFAULT_WIND_SHEAR_PEAK_ALTITUDE_M: float = 11000.0      # Altitude of peak jet stream wind shear (m)
DEFAULT_WIND_SHEAR_LAYER_WIDTH_M: float = 3500.0         # Jet stream Gaussian thickness parameter sigma_z (m)
DEFAULT_NORMAL_FORCE_COEFFICIENT_SLOPE: float = 3.20     # C_N_alpha per radian (Barrowman / NASA SP-8007 slender body)
DEFAULT_MAX_GIMBAL_ANGLE_DEG: float = 6.0                # TVC maximum mechanical gimbal limit (deg)
DEFAULT_GIMBAL_ACTUATOR_SIDE_FORCE_CAPACITY_N: float = 5000.0 # Transverse load holding rating for TVC actuator (N)
DEFAULT_VEHICLE_LENGTH_M: float = 4.20                   # Nominal airframe overall length (m)
DEFAULT_CP_LOCATION_FRACTION: float = 0.60               # Center of Pressure location from nose (x_CP / L)
DEFAULT_CG_DRY_FRACTION: float = 0.65                    # Dry mass Center of Gravity location from nose (x_CG,dry / L)
DEFAULT_CG_PROP_FRACTION: float = 0.55                   # Propellant grain Center of Gravity location from nose (x_CG,prop / L)
DEFAULT_TVC_AUTHORITY_MARGIN_THRESHOLD: float = 0.20     # Minimum TVC gimbal reserve authority margin (20%)
DEFAULT_GIMBAL_STRUCTURAL_MARGIN_THRESHOLD: float = 0.50 # NASA-STD-5001 MS >= 0.50 requirement


def compute_wind_shear_velocity(
    altitude_m: Union[float, np.ndarray],
    v_peak: float = DEFAULT_WIND_SHEAR_PEAK_VELOCITY_M_S,
    z_peak: float = DEFAULT_WIND_SHEAR_PEAK_ALTITUDE_M,
    sigma_z: float = DEFAULT_WIND_SHEAR_LAYER_WIDTH_M,
) -> Union[float, np.ndarray]:
    """
    Computes crosswind velocity (m/s) as a function of altitude z using the standard NASA SP-8001
    atmospheric jet-stream wind shear Gaussian profile:
    V_wind(z) = V_peak * exp( - (z - z_peak)^2 / (2 * sigma_z^2) )
    """
    is_scalar = np.isscalar(altitude_m)
    z = np.atleast_1d(np.asarray(altitude_m, dtype=np.float64))
    v_p = max(float(v_peak), 0.0)
    z_p = float(z_peak)
    s_z = max(float(sigma_z), 100.0)

    arg = -((z - z_p) ** 2) / (2.0 * (s_z ** 2))
    v_wind = v_p * np.exp(np.clip(arg, -50.0, 0.0))
    return float(v_wind[0]) if is_scalar else v_wind


def compute_effective_angle_of_attack(
    altitude_m: Union[float, np.ndarray],
    velocity_m_s: Union[float, np.ndarray],
    v_peak: float = DEFAULT_WIND_SHEAR_PEAK_VELOCITY_M_S,
    z_peak: float = DEFAULT_WIND_SHEAR_PEAK_ALTITUDE_M,
    sigma_z: float = DEFAULT_WIND_SHEAR_LAYER_WIDTH_M,
    rail_length_m: float = 4.0,
    trajectory_alpha_rad: Union[float, np.ndarray] = 0.0,
) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray]]:
    """
    Computes effective angle of attack (rad and deg) combining atmospheric crosswind shear
    and trajectory pitch-over steering angles per NASA SP-8001 and Etkin & Reid.
    Constrained to 0 on launch rail (z <= rail_length_m).
    """
    is_scalar = np.isscalar(altitude_m) and np.isscalar(velocity_m_s)
    z = np.atleast_1d(np.asarray(altitude_m, dtype=np.float64))
    v = np.atleast_1d(np.asarray(velocity_m_s, dtype=np.float64))
    alpha_traj = np.atleast_1d(np.asarray(trajectory_alpha_rad, dtype=np.float64))
    if len(alpha_traj) == 1 and len(z) > 1:
        alpha_traj = np.full_like(z, alpha_traj[0])

    v_wind = compute_wind_shear_velocity(z, v_peak, z_peak, sigma_z)
    v_clamped = np.maximum(v, 1.0)
    alpha_wind = np.arctan(v_wind / v_clamped)

    alpha_total = np.sqrt(alpha_wind ** 2 + alpha_traj ** 2)
    # Rail constraint: while rocket is on the launcher rail, aerodynamic yaw/pitch rotation is constrained
    alpha_total = np.where(z <= float(rail_length_m), 0.0, alpha_total)
    alpha_deg = np.rad2deg(alpha_total)

    if is_scalar:
        return float(alpha_total[0]), float(alpha_deg[0])
    return alpha_total, alpha_deg


def compute_alpha_trim_drag_and_vectoring(
    t_series: np.ndarray,
    altitude_series: np.ndarray,
    velocity_series: np.ndarray,
    dynamic_pressure_series: np.ndarray,
    thrust_series: np.ndarray,
    mass_series: np.ndarray,
    propellant_mass_initial_kg: float = 213.0,
    dry_mass_kg: float = 65.0,
    mechanism_mass_kg: float = 0.0,
    diameter_m: float = 0.35,
    vehicle_length_m: float = DEFAULT_VEHICLE_LENGTH_M,
    c_n_alpha: float = DEFAULT_NORMAL_FORCE_COEFFICIENT_SLOPE,
    max_gimbal_deg: float = DEFAULT_MAX_GIMBAL_ANGLE_DEG,
    actuator_side_cap_n: float = DEFAULT_GIMBAL_ACTUATOR_SIDE_FORCE_CAPACITY_N,
    v_peak: float = DEFAULT_WIND_SHEAR_PEAK_VELOCITY_M_S,
    z_peak: float = DEFAULT_WIND_SHEAR_PEAK_ALTITUDE_M,
    sigma_z: float = DEFAULT_WIND_SHEAR_LAYER_WIDTH_M,
    rail_length_m: float = 4.0,
    cp_frac: float = DEFAULT_CP_LOCATION_FRACTION,
    cg_dry_frac: float = DEFAULT_CG_DRY_FRACTION,
    cg_prop_frac: float = DEFAULT_CG_PROP_FRACTION,
    enable_trim: bool = DEFAULT_ENABLE_ALPHA_TRIM_DRAG_VECTORING,
) -> Dict[str, Any]:
    """
    Computes dynamic angle-of-attack, trim-induced drag, aerodynamic pitching moment,
    required nozzle gimbal deflection angle, transverse side-force, and thrust cosine losses
    per NASA SP-8001, Etkin & Reid, and Hoerner Ch. 17.
    """
    t = np.asarray(t_series, dtype=np.float64)
    n_pts = len(t)
    zero_arr = np.zeros(n_pts, dtype=np.float64)

    if not enable_trim or n_pts == 0:
        return {
            "effectiveAlphaRad": zero_arr,
            "effectiveAlphaDeg": zero_arr,
            "trimDragN": zero_arr,
            "aerodynamicNormalForceN": zero_arr,
            "aerodynamicPitchingMomentNm": zero_arr,
            "gimbalAngleRad": zero_arr,
            "gimbalAngleDeg": zero_arr,
            "tvcSideForceN": zero_arr,
            "tvcThrustCosineLossN": zero_arr,
            "peakAlphaDeg": 0.0,
            "peakTrimDragN": 0.0,
            "peakGimbalAngleDeg": 0.0,
            "peakTvcSideForceN": 0.0,
            "peakTvcThrustCosineLossN": 0.0,
            "tvcAuthorityMargin": 10.0,
            "gimbalStructuralMargin": 10.0,
            "isTrimSafe": True,
        }

    z = np.asarray(altitude_series, dtype=np.float64)
    v = np.asarray(velocity_series, dtype=np.float64)
    q = np.asarray(dynamic_pressure_series, dtype=np.float64)
    thrust = np.asarray(thrust_series, dtype=np.float64)
    total_mass = np.asarray(mass_series, dtype=np.float64)

    # Reference area
    d = max(float(diameter_m), 0.01)
    a_ref = math.pi * 0.25 * (d ** 2)
    l_veh = max(float(vehicle_length_m), 0.5)

    # Effective angle of attack
    alpha_rad, alpha_deg = compute_effective_angle_of_attack(
        z, v, v_peak=v_peak, z_peak=z_peak, sigma_z=sigma_z, rail_length_m=rail_length_m
    )

    # Aerodynamic Normal force N_aero = C_N_alpha * alpha * q * A_ref (Etkin & Reid)
    c_na = max(float(c_n_alpha), 0.1)
    n_aero = c_na * alpha_rad * q * a_ref

    # Hoerner Ch. 17: Induced trim drag Delta C_D_alpha = C_N_alpha * alpha^2
    # Trim drag force D_trim = q * A_ref * C_N_alpha * alpha^2
    trim_drag = q * a_ref * c_na * (alpha_rad ** 2)

    # Center of Pressure location from nose
    x_cp = cp_frac * l_veh

    # Center of Gravity location x_cg(t) from nose
    m_dry_base = max(float(dry_mass_kg), 1.0)
    m_mech = max(float(mechanism_mass_kg), 0.0)
    m_prop = np.maximum(total_mass - m_dry_base - m_mech, 0.0)

    # Weighted CG: dry structure at cg_dry_frac, prop at cg_prop_frac, mechanism at nozzle (l_veh)
    x_cg = (
        (m_dry_base * (cg_dry_frac * l_veh)) +
        (m_prop * (cg_prop_frac * l_veh)) +
        (m_mech * l_veh)
    ) / np.maximum(total_mass, 1.0)

    # Moment arm from CG to nozzle gimbal pivot (located at nozzle station x_gimbal = l_veh)
    l_gimbal = np.maximum(l_veh - x_cg, 0.1)

    # Aerodynamic moment arm about CG
    l_aero = np.abs(x_cp - x_cg)

    # Aerodynamic pitching moment M_aero(t)
    m_aero = n_aero * l_aero

    # Gimbal trim deflection angle delta_trim(t)
    # M_control = F_thrust * sin(delta) * L_gimbal = M_aero
    # Zeroed while on the rail (z <= rail_length_m)
    denom = np.maximum(thrust * l_gimbal, 1.0)
    sin_delta = np.where(z > float(rail_length_m), np.clip(m_aero / denom, -1.0, 1.0), 0.0)
    delta_rad = np.arcsin(sin_delta)
    delta_deg = np.rad2deg(delta_rad)

    # Maximum gimbal angle authority clamp
    delta_max_deg = max(float(max_gimbal_deg), 0.5)
    delta_max_rad = math.radians(delta_max_deg)
    delta_clamped_rad = np.clip(delta_rad, -delta_max_rad, delta_max_rad)
    delta_clamped_deg = np.rad2deg(delta_clamped_rad)

    # Transverse side force exerted on TVC gimbal actuator: F_side = F_thrust * sin(delta)
    f_side = np.abs(thrust * np.sin(delta_clamped_rad))

    # Thrust vectoring axial cosine loss: Delta F_cosine = F_thrust * (1 - cos(delta))
    f_cosine_loss = thrust * (1.0 - np.cos(delta_clamped_rad))

    # Peak metrics
    peak_alpha_deg = float(np.max(alpha_deg)) if n_pts > 0 else 0.0
    peak_trim_drag = float(np.max(trim_drag)) if n_pts > 0 else 0.0
    peak_gimbal_deg = float(np.max(np.abs(delta_clamped_deg))) if n_pts > 0 else 0.0
    peak_side_force = float(np.max(f_side)) if n_pts > 0 else 0.0
    peak_cosine_loss = float(np.max(f_cosine_loss)) if n_pts > 0 else 0.0

    # Safety Margins
    tvc_margin = (delta_max_deg / max(peak_gimbal_deg, 1e-6)) - 1.0 if peak_gimbal_deg > 0.0 else 10.0
    side_cap = max(float(actuator_side_cap_n), 100.0)
    struct_margin = (side_cap / max(peak_side_force, 1e-6)) - 1.0 if peak_side_force > 0.0 else 10.0

    is_safe = bool(
        tvc_margin >= DEFAULT_TVC_AUTHORITY_MARGIN_THRESHOLD and
        struct_margin >= DEFAULT_GIMBAL_STRUCTURAL_MARGIN_THRESHOLD
    )

    return {
        "effectiveAlphaRad": alpha_rad,
        "effectiveAlphaDeg": alpha_deg,
        "trimDragN": trim_drag,
        "aerodynamicNormalForceN": n_aero,
        "aerodynamicPitchingMomentNm": m_aero,
        "gimbalAngleRad": delta_clamped_rad,
        "gimbalAngleDeg": delta_clamped_deg,
        "tvcSideForceN": f_side,
        "tvcThrustCosineLossN": f_cosine_loss,
        "peakAlphaDeg": peak_alpha_deg,
        "peakTrimDragN": peak_trim_drag,
        "peakGimbalAngleDeg": peak_gimbal_deg,
        "peakTvcSideForceN": peak_side_force,
        "peakTvcThrustCosineLossN": peak_cosine_loss,
        "tvcAuthorityMargin": tvc_margin,
        "gimbalStructuralMargin": struct_margin,
        "isTrimSafe": is_safe,
    }


def compute_alpha_trim_drag_vectoring_params(
    enable_alpha_trim_drag_vectoring: bool = True,
    v_peak: float = DEFAULT_WIND_SHEAR_PEAK_VELOCITY_M_S,
    z_peak: float = DEFAULT_WIND_SHEAR_PEAK_ALTITUDE_M,
    sigma_z: float = DEFAULT_WIND_SHEAR_LAYER_WIDTH_M,
    c_n_alpha: float = DEFAULT_NORMAL_FORCE_COEFFICIENT_SLOPE,
    max_gimbal_deg: float = DEFAULT_MAX_GIMBAL_ANGLE_DEG,
    actuator_side_cap_n: float = DEFAULT_GIMBAL_ACTUATOR_SIDE_FORCE_CAPACITY_N,
    base_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate parameters dictionary configured with dynamic alpha trim drag and vectoring enabled."""
    p = dict(base_params) if base_params is not None else {}
    p["enableAlphaTrimDragVectoring"] = bool(enable_alpha_trim_drag_vectoring)
    p["windShearPeakVelocityMS"] = float(v_peak)
    p["windShearPeakAltitudeM"] = float(z_peak)
    p["windShearLayerWidthM"] = float(sigma_z)
    p["normalForceCoefficientSlope"] = float(c_n_alpha)
    p["maxGimbalAngleDeg"] = float(max_gimbal_deg)
    p["gimbalActuatorSideForceCapacityN"] = float(actuator_side_cap_n)
    return p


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


# ===========================================================================
# Section 40: Supersonic Exhaust Jet Turbulence Entrainment & Near-Field Aeroacoustic Sound Pressure Level (OASPL) Model
# Grounded in:
#   1. NASA SP-8072: "Acoustic Loads Generated by the Propulsion System", NASA Space Vehicle Design Criteria (Structures), 1971.
#   2. Lighthill, M. J., "On Sound Generated Aerodynamically: I. General Theory", Proc. Royal Soc. London, Vol. 211, 1952.
#   3. Ffowcs Williams, J. E., "The Noise from Turbulence Convected at High Speed", Phil. Trans. Roy. Soc., Vol. 255, 1963.
#   4. Eldred, K. M., "Acoustic Loads Generated by the Propulsion System", NASA SP-8072, 1971.
#   5. NASA-STD-5001B: "Structural Design and Test Factors of Safety for Spaceflight Systems".
# ===========================================================================

DEFAULT_ENABLE_AEROACOUSTIC_NOISE: bool = False
DEFAULT_ACOUSTIC_EFFICIENCY_ETA_OA: float = 0.0060        # 0.60% mechanical-to-acoustic efficiency (NASA SP-8072)
DEFAULT_ACOUSTIC_DIRECTIVITY_FACTOR: float = 2.20         # Aft near-field directivity amplification D_f
DEFAULT_NEAR_FIELD_STANDOFF_DISTANCE_M: float = 0.35      # Standoff radius R_near to skirt lip (m)
DEFAULT_REFERENCE_ACOUSTIC_PRESSURE_PA: float = 20.0e-6   # Standard acoustic reference pressure 20 uPa
DEFAULT_DYNAMIC_MODAL_AMPLIFICATION_KAPPA: float = 1.25   # Shell modal acoustic response amplification factor
DEFAULT_SKIRT_MATERIAL_ENDURANCE_LIMIT_PA: float = 150.0e6 # C/SiC high-cycle fatigue endurance limit (Pa)
DEFAULT_ACOUSTIC_SAFETY_MARGIN_THRESHOLD: float = 0.50    # NASA-STD-5001 MS >= 0.50 requirement


def compute_jet_acoustic_sound_power(
    mdot_kg_s: Union[float, np.ndarray],
    ve_m_s: Union[float, np.ndarray],
    eta_oa: float = DEFAULT_ACOUSTIC_EFFICIENCY_ETA_OA,
) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray]]:
    """
    Computes jet mechanical kinetic power P_mech (W) and radiated acoustic sound power W_acoust (W)
    per NASA SP-8072 and Lighthill's acoustic analogy:
    P_mech = 0.5 * mdot * Ve^2
    W_acoust = eta_oa * P_mech
    """
    is_scalar = np.isscalar(mdot_kg_s) and np.isscalar(ve_m_s)
    mdot = np.atleast_1d(np.asarray(mdot_kg_s, dtype=np.float64))
    ve = np.atleast_1d(np.asarray(ve_m_s, dtype=np.float64))
    eff = max(float(eta_oa), 0.0)

    p_mech = 0.5 * np.maximum(mdot, 0.0) * (np.maximum(ve, 0.0) ** 2)
    w_acoust = eff * p_mech

    if is_scalar:
        return float(p_mech[0]), float(w_acoust[0])
    return p_mech, w_acoust


def compute_near_field_acoustic_pressure_and_oaspl(
    w_acoust_w: Union[float, np.ndarray],
    rho_inf_kg_m3: Union[float, np.ndarray],
    c_inf_m_s: Union[float, np.ndarray],
    r_near_m: float = DEFAULT_NEAR_FIELD_STANDOFF_DISTANCE_M,
    directivity_factor: float = DEFAULT_ACOUSTIC_DIRECTIVITY_FACTOR,
    p_ref_pa: float = DEFAULT_REFERENCE_ACOUSTIC_PRESSURE_PA,
) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray], Union[float, np.ndarray]]:
    """
    Computes near-field acoustic intensity I_acoust (W/m^2), root-mean-square acoustic pressure p'_rms (Pa),
    and Overall Sound Pressure Level (OASPL, in dB re 20 uPa) per Eldred (1971) and NASA SP-8072.
    """
    is_scalar = np.isscalar(w_acoust_w) and np.isscalar(rho_inf_kg_m3) and np.isscalar(c_inf_m_s)
    w = np.atleast_1d(np.asarray(w_acoust_w, dtype=np.float64))
    rho = np.atleast_1d(np.asarray(rho_inf_kg_m3, dtype=np.float64))
    c = np.atleast_1d(np.asarray(c_inf_m_s, dtype=np.float64))

    r = max(float(r_near_m), 0.05)
    df = max(float(directivity_factor), 1.0)
    p_ref = max(float(p_ref_pa), 1e-12)

    # Acoustic intensity I = (W / (4 * pi * R^2)) * D_f
    area_sphere = 4.0 * math.pi * (r ** 2)
    i_acoust = (w / area_sphere) * df

    # Fluctuating pressure p'_rms = sqrt(I * rho * c)
    z_acoust = np.maximum(rho * c, 0.0)
    p_rms = np.sqrt(np.maximum(i_acoust * z_acoust, 0.0))

    # OASPL = 20 * log10(p_rms / p_ref)
    p_clamped = np.maximum(p_rms, p_ref)
    oaspl_db = 20.0 * np.log10(p_clamped / p_ref)

    if is_scalar:
        return float(i_acoust[0]), float(p_rms[0]), float(oaspl_db[0])
    return i_acoust, p_rms, oaspl_db


def compute_aeroacoustic_noise_and_skirt_fatigue(
    t_series: np.ndarray,
    altitude_series: np.ndarray,
    mdot_series: np.ndarray,
    ve_series: np.ndarray,
    exit_radius_m_series: np.ndarray,
    skirt_thickness_m: float = 0.0015,
    eta_oa: float = DEFAULT_ACOUSTIC_EFFICIENCY_ETA_OA,
    directivity_factor: float = DEFAULT_ACOUSTIC_DIRECTIVITY_FACTOR,
    r_near_m: float = DEFAULT_NEAR_FIELD_STANDOFF_DISTANCE_M,
    p_ref_pa: float = DEFAULT_REFERENCE_ACOUSTIC_PRESSURE_PA,
    kappa_vib: float = DEFAULT_DYNAMIC_MODAL_AMPLIFICATION_KAPPA,
    endurance_limit_pa: float = DEFAULT_SKIRT_MATERIAL_ENDURANCE_LIMIT_PA,
    enable_acoustic: bool = DEFAULT_ENABLE_AEROACOUSTIC_NOISE,
) -> Dict[str, Any]:
    """
    Evaluates dynamic supersonic jet turbulence acoustic sound power, near-field OASPL,
    acoustic dynamic shell stress, and high-cycle fatigue margins across trajectory.
    """
    t = np.asarray(t_series, dtype=np.float64)
    n_pts = len(t)
    zero_arr = np.zeros(n_pts, dtype=np.float64)

    if not enable_acoustic or n_pts == 0:
        return {
            "mechanicalPowerMW": zero_arr,
            "radiatedAcousticPowerKW": zero_arr,
            "acousticIntensityKWm2": zero_arr,
            "acousticPressureRmsPa": zero_arr,
            "overallSoundPressureLevelDb": zero_arr,
            "acousticPeakStressMPa": zero_arr,
            "acousticFatigueMarginOfSafety": np.full(n_pts, 10.0, dtype=np.float64),
            "peakRadiatedAcousticPowerKW": 0.0,
            "peakAcousticPressureRmsPa": 0.0,
            "peakOverallSoundPressureLevelDb": 0.0,
            "peakAcousticStressMPa": 0.0,
            "minAcousticFatigueMargin": 10.0,
            "isAcousticallySafe": True,
        }

    z = np.asarray(altitude_series, dtype=np.float64)
    mdot = np.asarray(mdot_series, dtype=np.float64)
    ve = np.asarray(ve_series, dtype=np.float64)
    r_exit = np.asarray(exit_radius_m_series, dtype=np.float64)

    # Atmospheric properties via standard atmosphere exponential model
    rho_inf = 1.225 * np.exp(-np.maximum(z, 0.0) / 7200.0)
    c_inf = np.maximum(340.0 - 0.004 * np.maximum(z, 0.0), 280.0)

    # 1. Jet acoustic sound power
    p_mech, w_acoust = compute_jet_acoustic_sound_power(mdot, ve, eta_oa=eta_oa)

    # 2. Near-field acoustic pressure & OASPL
    i_acoust, p_rms, oaspl = compute_near_field_acoustic_pressure_and_oaspl(
        w_acoust, rho_inf, c_inf, r_near_m=r_near_m, directivity_factor=directivity_factor, p_ref_pa=p_ref_pa
    )

    # 3. Dynamic hoop stress on skirt shell:
    t_skirt = max(float(skirt_thickness_m), 0.0002)
    r_ratio = r_exit / t_skirt
    sigma_rms = p_rms * r_ratio * float(kappa_vib)
    sigma_peak = 3.0 * sigma_rms

    # 4. Acoustic fatigue margin of safety: MS = (S_endurance / sigma_peak) - 1.0
    s_endurance = max(float(endurance_limit_pa), 1.0e6)
    ms_acoustic = (s_endurance / np.maximum(sigma_peak, 1.0)) - 1.0

    peak_w_kw = float(np.max(w_acoust)) / 1000.0 if n_pts > 0 else 0.0
    peak_p_rms = float(np.max(p_rms)) if n_pts > 0 else 0.0
    peak_oaspl = float(np.max(oaspl)) if n_pts > 0 else 0.0
    peak_stress_mpa = float(np.max(sigma_peak)) / 1.0e6 if n_pts > 0 else 0.0
    min_ms = float(np.min(ms_acoustic)) if n_pts > 0 else 10.0
    is_safe = bool(min_ms >= DEFAULT_ACOUSTIC_SAFETY_MARGIN_THRESHOLD)

    return {
        "mechanicalPowerMW": p_mech / 1.0e6,
        "radiatedAcousticPowerKW": w_acoust / 1000.0,
        "acousticIntensityKWm2": i_acoust / 1000.0,
        "acousticPressureRmsPa": p_rms,
        "overallSoundPressureLevelDb": oaspl,
        "acousticPeakStressMPa": sigma_peak / 1.0e6,
        "acousticFatigueMarginOfSafety": ms_acoustic,
        "peakRadiatedAcousticPowerKW": peak_w_kw,
        "peakAcousticPressureRmsPa": peak_p_rms,
        "peakOverallSoundPressureLevelDb": peak_oaspl,
        "peakAcousticStressMPa": peak_stress_mpa,
        "minAcousticFatigueMargin": min_ms,
        "isAcousticallySafe": is_safe,
    }


def compute_aeroacoustic_noise_params(
    enable_aeroacoustic_noise: bool = True,
    eta_oa: float = DEFAULT_ACOUSTIC_EFFICIENCY_ETA_OA,
    directivity_factor: float = DEFAULT_ACOUSTIC_DIRECTIVITY_FACTOR,
    r_near_m: float = DEFAULT_NEAR_FIELD_STANDOFF_DISTANCE_M,
    skirt_thickness_m: float = 0.0015,
    endurance_limit_pa: float = DEFAULT_SKIRT_MATERIAL_ENDURANCE_LIMIT_PA,
    base_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate parameters dictionary configured with aeroacoustic noise enabled."""
    p = dict(base_params) if base_params is not None else {}
    p["enableAeroacousticNoise"] = bool(enable_aeroacoustic_noise)
    p["acousticEfficiencyEtaOa"] = float(eta_oa)
    p["acousticDirectivityFactor"] = float(directivity_factor)
    p["nearFieldStandoffDistanceM"] = float(r_near_m)
    p["skirtThicknessM"] = float(skirt_thickness_m)
    p["skirtMaterialEnduranceLimitPa"] = float(endurance_limit_pa)
    return p



# ==============================================================================
# Section 45: Dynamic Transonic Buffet Aerodynamic Pressure Fluctuations on Base/Aft Skirt
# NASA SP-8001 / Coe & Nute (1962) / Huston (1964) / NASA-STD-5001B
# ==============================================================================

DEFAULT_ENABLE_TRANSONIC_BUFFET: bool = False
DEFAULT_BUFFET_PEAK_MACH: float = 1.02                  # Peak buffet Mach number (~1.00 - 1.05)
DEFAULT_BUFFET_MACH_WIDTH: float = 0.12                 # Gaussian Mach width parameter sigma_M
DEFAULT_BUFFET_PEAK_CP_RMS: float = 0.095               # Peak RMS fluctuating buffet pressure coefficient
DEFAULT_BUFFET_FLOOR_CP_RMS: float = 0.005              # Broadband turbulent boundary layer baseline Cp,rms
DEFAULT_BUFFET_DYNAMIC_AMPLIFICATION: float = 1.25       # Dynamic amplification factor K_dyn for shell breathing modes
DEFAULT_BUFFET_CREST_FACTOR: float = 3.0                # 3-sigma peak instantaneous excursion factor
DEFAULT_SKIRT_THICKNESS_BUFFET_M: float = 0.003         # Skirt shell wall thickness (3.0 mm)
DEFAULT_SKIRT_ENDURANCE_LIMIT_PA: float = 240.0e6       # High-cycle fatigue endurance limit (240 MPa)
DEFAULT_BUFFET_SAFETY_FACTOR: float = 1.25              # Structural safety factor (NASA-STD-5001B)
DEFAULT_BUFFET_MIN_MARGIN_THRESHOLD: float = 0.50       # Structural certification threshold (MS >= +0.50)


def compute_transonic_buffet_aerodynamics(
    t_series: np.ndarray,
    mach_series: np.ndarray,
    dynamic_pressure_pa_series: np.ndarray,
    exit_radius_m_series: np.ndarray,
    skirt_thickness_m: float = DEFAULT_SKIRT_THICKNESS_BUFFET_M,
    cp_peak: float = DEFAULT_BUFFET_PEAK_CP_RMS,
    cp_floor: float = DEFAULT_BUFFET_FLOOR_CP_RMS,
    mach_peak: float = DEFAULT_BUFFET_PEAK_MACH,
    mach_width: float = DEFAULT_BUFFET_MACH_WIDTH,
    k_dyn: float = DEFAULT_BUFFET_DYNAMIC_AMPLIFICATION,
    crest_factor: float = DEFAULT_BUFFET_CREST_FACTOR,
    endurance_limit_pa: float = DEFAULT_SKIRT_ENDURANCE_LIMIT_PA,
    safety_factor: float = DEFAULT_BUFFET_SAFETY_FACTOR,
    enable_buffet: bool = DEFAULT_ENABLE_TRANSONIC_BUFFET,
) -> Dict[str, Any]:
    """
    Computes transonic buffet aerodynamic pressure fluctuations, unsteady aft skirt shell stresses,
    and high-cycle fatigue structural margins according to NASA SP-8001, Coe & Nute (1962), and NASA-STD-5001B.

    Args:
        t_series: Time series array [s].
        mach_series: Vehicle freestream Mach number trajectory.
        dynamic_pressure_pa_series: Freestream dynamic pressure q_inf = 0.5 * rho * V^2 [Pa].
        exit_radius_m_series: Nozzle exit / skirt radius [m].
        skirt_thickness_m: Skirt shell wall thickness [m].
        cp_peak: Peak unsteady pressure coefficient Cp,rms (~0.095).
        cp_floor: Off-peak turbulent floor (~0.005).
        mach_peak: Freestream Mach number of maximum buffet excitation (~1.02).
        mach_width: Width parameter of transonic buffet spectrum (~0.12).
        k_dyn: Structural dynamic amplification factor (~1.25).
        crest_factor: Random peak crest factor (~3.0 for 3-sigma).
        endurance_limit_pa: Skirt material high-cycle fatigue endurance limit [Pa].
        safety_factor: NASA-STD-5001B structural safety factor (1.25).
        enable_buffet: Boolean toggle for transonic buffet physics.

    Returns:
        Dictionary containing buffet pressure spectra, hoop stresses, and margins of safety.
    """
    t = np.asarray(t_series, dtype=np.float64)
    mach = np.asarray(mach_series, dtype=np.float64)
    q_inf = np.asarray(dynamic_pressure_pa_series, dtype=np.float64)
    r_exit = np.asarray(exit_radius_m_series, dtype=np.float64)
    n_pts = len(t)
    t_skirt = max(float(skirt_thickness_m), 0.0005)
    se = max(float(endurance_limit_pa), 1.0e6)
    fs = max(float(safety_factor), 1.0)

    if not enable_buffet or n_pts == 0:
        return {
            "buffetCpRms": np.zeros(n_pts, dtype=np.float64),
            "buffetRmsPressurePa": np.zeros(n_pts, dtype=np.float64),
            "buffetPeakPressurePa": np.zeros(n_pts, dtype=np.float64),
            "buffetHoopStressPa": np.zeros(n_pts, dtype=np.float64),
            "buffetHoopStressMPa": np.zeros(n_pts, dtype=np.float64),
            "buffetMarginOfSafety": np.full(n_pts, 10.0, dtype=np.float64),
            "peakBuffetCpRms": 0.0,
            "peakBuffetRmsPressurePa": 0.0,
            "peakBuffetPressurePa": 0.0,
            "peakBuffetHoopStressMPa": 0.0,
            "minBuffetMarginOfSafety": 10.0,
            "isBuffetSafe": True,
        }

    # 1. Transonic buffet pressure coefficient spectrum:
    # Cp_rms(M) = Cp_floor + Cp_peak * exp( - (M - M_peak)^2 / (2 * sigma_M^2) )
    d_m = mach - float(mach_peak)
    cp_rms = float(cp_floor) + float(cp_peak) * np.exp(-0.5 * (d_m / float(mach_width)) ** 2)

    # 2. Fluctuating RMS and peak dynamic pressure:
    p_rms = cp_rms * np.maximum(q_inf, 0.0)
    p_peak = float(crest_factor) * p_rms

    # 3. Dynamic shell hoop stress:
    # sigma_buffet = K_dyn * (p_peak * r_exit / t_skirt)
    sigma_buffet = float(k_dyn) * (p_peak * r_exit / t_skirt)
    sigma_buffet_mpa = sigma_buffet * 1.0e-6

    # 4. Margin of safety against fatigue endurance limit:
    # MS = (S_e / (sigma_buffet * FS)) - 1.0
    ms_buffet = (se / np.maximum(sigma_buffet * fs, 1e-3)) - 1.0

    peak_cp = float(np.max(cp_rms)) if n_pts > 0 else 0.0
    peak_p_rms = float(np.max(p_rms)) if n_pts > 0 else 0.0
    peak_p = float(np.max(p_peak)) if n_pts > 0 else 0.0
    peak_sigma_mpa = float(np.max(sigma_buffet_mpa)) if n_pts > 0 else 0.0
    min_ms = float(np.min(ms_buffet)) if n_pts > 0 else 10.0
    is_safe = bool(min_ms >= DEFAULT_BUFFET_MIN_MARGIN_THRESHOLD)

    return {
        "buffetCpRms": cp_rms,
        "buffetRmsPressurePa": p_rms,
        "buffetPeakPressurePa": p_peak,
        "buffetHoopStressPa": sigma_buffet,
        "buffetHoopStressMPa": sigma_buffet_mpa,
        "buffetMarginOfSafety": ms_buffet,
        "peakBuffetCpRms": peak_cp,
        "peakBuffetRmsPressurePa": peak_p_rms,
        "peakBuffetPressurePa": peak_p,
        "peakBuffetHoopStressMPa": peak_sigma_mpa,
        "minBuffetMarginOfSafety": min_ms,
        "isBuffetSafe": is_safe,
    }


def compute_transonic_buffet_params(
    enable_buffet: bool = True,
    cp_peak: float = DEFAULT_BUFFET_PEAK_CP_RMS,
    skirt_thickness_m: float = DEFAULT_SKIRT_THICKNESS_BUFFET_M,
    endurance_limit_pa: float = DEFAULT_SKIRT_ENDURANCE_LIMIT_PA,
    safety_factor: float = DEFAULT_BUFFET_SAFETY_FACTOR,
    base_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate parameters dictionary configured with transonic buffet aerodynamics enabled."""
    p = dict(base_params) if base_params is not None else {}
    p["enableTransonicBuffet"] = bool(enable_buffet)
    p["buffetPeakCpRms"] = float(cp_peak)
    p["skirtThicknessBuffetM"] = float(skirt_thickness_m)
    p["skirtEnduranceLimitPa"] = float(endurance_limit_pa)
    p["buffetSafetyFactor"] = float(safety_factor)
    return p


