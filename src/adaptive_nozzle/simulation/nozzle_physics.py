"""Adaptive exit-area tracking, actuator dynamics, boundary-layer friction, and thrust calculation."""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning, module="rocketpy")

import math
import os
from typing import Any, Optional, Union

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

pmc: Any
try:
    import primary_mission_config as pmc
except ImportError:
    pmc = None

from adaptive_nozzle.simulation import thermo_and_flow_core as _thermo_core
from adaptive_nozzle.simulation.motor_and_drag import configure_motor_model
from adaptive_nozzle.simulation.thermo_and_flow_core import (
    AREA_RATIO_EPS,
    MDOT_ACTIVE_FRACTION,
    MOTOR_MODEL,
    SUMMERFIELD_RATIO_THRESHOLD,
    THRUST_GRID_DT_S,
    area_mach_relation,
    configure_thermo,
    find_schmucker_station,
    gravity_at,
    isentropic_pressure_ratio,
    isentropic_temperature_ratio,
    schmucker_ratio,
    solve_exit_mach,
)

# =============================================================================
# SECTION 2 -- GOVERNING ADAPTIVE-NOZZLE AREA LAW + ACTUATOR DYNAMICS
# (Section 2's law was replaced: ideal-isentropic Pe=Pa targeting, clamped to
# the mechanical envelope -- see `calculate_pe_pa_target_area` below and
# its use in `compare_nozzles`. Actuator dynamics are unchanged.)
# =============================================================================

PA_PC_RATIO_MIN = 1.01  # numerical safety clamp: Pc/Pa must exceed this to keep M_ideal real/finite


def calculate_pe_pa_target_area(Pa_arr, Pc_arr, At: Union[float, np.ndarray], gamma: float):
    """
    THE governing law: continuously target perfect expansion (Pe = Pa).

    First solve for the ideal exit Mach number that expands the chamber
    pressure Pc(t) down to the ambient pressure Pa(t):

        M_ideal(t) = sqrt( (2/(gamma-1)) * ( (Pc(t)/Pa(t))**((gamma-1)/gamma) - 1 ) )

    then map that Mach number to the theoretical ideal exit area via the
    standard area-Mach relation:

        A_ideal(t) = At * area_mach_relation(M_ideal(t), gamma)

    This is the *unclamped* theoretical ideal area -- callers are
    responsible for constraining it to the nozzle's physical hardware
    limits (see the Amin/Amax clamp applied in `compare_nozzles`) before
    handing it to `apply_actuator_dynamics`.
    """
    Pa_arr = np.asarray(Pa_arr, dtype=np.float64)
    Pc_arr = np.asarray(Pc_arr, dtype=np.float64)
    n = len(Pa_arr)
    At_arr = np.asarray(At, dtype=np.float64)
    if At_arr.ndim == 0:
        At_arr = np.full(n, float(At), dtype=np.float64)
    elif len(At_arr) != n:
        At_arr = np.full(n, float(At_arr[0]), dtype=np.float64)
    ideal_area = np.zeros(n, dtype=np.float64)
    ideal_mach = np.zeros(n, dtype=np.float64)
    ratio_clamped = [False] * n

    for i in range(n):
        pa = max(Pa_arr[i], 1e-12)
        pc = max(Pc_arr[i], 1e-12)
        ratio = pc / pa
        # Numerical safety clamp: keeps Pc/Pa strictly > 1.01 so the term
        # under the square root can never go negative (or the division
        # blow up) as the motor approaches burnout and Pc -> 0.
        if ratio <= PA_PC_RATIO_MIN:
            ratio = PA_PC_RATIO_MIN
            ratio_clamped[i] = True
        g_i = gamma
        for _pass in range(3 if _thermo_core.THERMO is not None else 1):
            # v12: with the CEA table gamma depends on (Pc, eps); the ideal eps is what we are solving for, so iterate
            M_ideal = math.sqrt((2.0 / (g_i - 1.0)) * (ratio ** ((g_i - 1.0) / g_i) - 1.0))
            if _thermo_core.THERMO is None or M_ideal < 1.0:
                break
            g_i = _thermo_core.THERMO.gamma(pc, area_mach_relation(M_ideal, g_i))
        gamma_i = g_i
        if _thermo_core.THERMO is not None:
            M_ideal = math.sqrt((2.0 / (gamma_i - 1.0)) * (ratio ** ((gamma_i - 1.0) / gamma_i) - 1.0))
        # Choked-flow floor: below the critical pressure ratio the isentropic
        # solution is SUBSONIC (M<1) and area_mach_relation would return a
        # subsonic-branch area (>At) that is meaningless for a supersonic bell
        # (the throat is not choked). The best a converging-diverging nozzle
        # can do there is the minimum area, AR=1, which the caller then clamps
        # up to the hardware floor Amin. This only became reachable once Amin
        # stopped being pinned to AR0 (previously the AR0 clamp masked it).
        if M_ideal < 1.0:
            M_ideal = 1.0
            ratio_clamped[i] = True
        ideal_mach[i] = M_ideal
        ideal_area[i] = At_arr[i] * area_mach_relation(M_ideal, gamma_i)

    return {"idealArea": ideal_area, "idealMach": ideal_mach, "ratioClamped": ratio_clamped}


def apply_actuator_dynamics(t, target_arr, Ae_initial: float, Amin: float, Amax: float, tau: float, max_rate: float):
    t = np.asarray(t, dtype=np.float64)
    target_arr = np.asarray(target_arr, dtype=np.float64)
    n = len(t)
    actual = np.zeros(n, dtype=np.float64)
    rate = np.zeros(n, dtype=np.float64)
    rate_saturated = [False] * n

    actual[0] = min(max(Ae_initial, Amin), Amax)
    for i in range(1, n):
        dt = t[i] - t[i - 1]
        target = min(max(target_arr[i], Amin), Amax)
        error = target - actual[i - 1]
        if tau <= 0:
            trial = target
        else:
            alpha = 1 - math.exp(-dt / tau)
            trial = actual[i - 1] + error * alpha

        if math.isfinite(max_rate):
            delta_max = max_rate * dt
            desired = trial - actual[i - 1]
            delta = min(max(desired, -delta_max), delta_max)
            rate_saturated[i] = abs(desired) > delta_max + 1e-15
        else:
            delta = trial - actual[i - 1]

        nxt = min(max(actual[i - 1] + delta, Amin), Amax)
        actual[i] = nxt
        rate[i] = (nxt - actual[i - 1]) / dt

    bound_saturated = [a <= Amin + 1e-9 or a >= Amax - 1e-9 for a in actual]
    return {"actual": actual, "rate": rate, "rateSaturated": rate_saturated, "boundSaturated": bound_saturated}


# -----------------------------------------------------------------------------
# NOZZLE LOSS / CONTROL-LAW CONFIGURATION (v10)
# Module-level so the shared physics functions keep their signatures. `configure_nozzle_models(params)` copies the
# values from a params dict (called at the top of run_full_mission and compare_nozzles); defaults below apply otherwise.
#   separationModel         "schmucker" (default: dynamic Mach-dependent criterion + truncation at the separation station)
#                           | "summerfield" (legacy static Pe/Pa = 0.35) | "zero_pressure_thrust" (Schmucker flag, pressure term dropped) | "off"
#   nozzleCfModel           "van_driest2" (default: local compressible turbulent Cf, see van_driest2_cf) | "constant"
#   nozzleSkinFrictionCf    the constant Cf used only when nozzleCfModel="constant" (0.003)
#   nozzleWallTempK         assumed wall temperature for Van Driest II (1200 K, ASSUMPTION)
#   nozzleWallRoughnessM    assumed equivalent sand-grain wall roughness (10 micron, ASSUMPTION)
#   nozzleBLRunUpRadii      boundary-layer run-up before the throat, in throat radii (4, ASSUMPTION)
#   skirtHalfAngleDeg       divergent-wall half-angle used for the friction axial component (15 deg; same knob as the skirt mass)
#   frictionMaxFraction     safety cap: friction loss never exceeds this fraction of momentum thrust (0.05)
#   controlLaw              "net_thrust" (default) | "pressure_match" (the original Pe = Pa law)
#   controlDeployMarginPa   expand only while the marginal net-thrust return per unit area exceeds this pressure (0)
#   controlLookahead        (net_thrust law only) True (default): weigh the deployed skirt's dead-weight burden and
#                           the remaining friction cost over the REMAINING FLIGHT TIME (burn + an estimated coast to
#                           apogee), not just the instant, before committing to an expansion. False: purely
#                           instantaneous marginal decision (the v10-v15 behaviour).
#   skirtArealDensity      dm/dAe of the deployable skirt, kg/m^2 (same model and default, 8.5, as compute_actuator_mass)
# -----------------------------------------------------------------------------
def conical_divergence_factor(half_angle_deg: float) -> float:
    """Conical nozzle axial momentum recovery factor:
    lambda = 0.5 * (1.0 + cos(alpha)), where alpha is the divergence semi-angle.
    For alpha = 15.0 deg: lambda = 0.9829629131445341 (~1.704% geometric momentum loss).
    References: Sutton & Biblarz (9th ed., Eq 3-33); Huzel & Huang (NASA SP-125, Sec 4.1).
    """
    alpha_rad = math.radians(float(half_angle_deg))
    return 0.5 * (1.0 + math.cos(alpha_rad))


RAO_BELL_DIVERGENCE_FACTOR = 0.9920000000000000


def rao_parabolic_divergence_factor(area_ratio: float = 40.0, bell_fraction: float = 0.80) -> float:
    """Axial momentum recovery factor for an 80% Rao Thrust-Optimized Parabolic (TOP) bell nozzle.

    In a contoured bell nozzle, the wall angle gradually decreases from theta_N near the throat
    to theta_e at the exit lip (typically 6 to 9 degrees for AR=15-40), directing exhaust gases
    much more axially than a 15-degree cone (half-angle 15 deg).
    lambda_Rao is approximately 0.9920 (only ~0.80% momentum loss, compared to 1.704% for a cone).

    References:
      - Rao, G. V. R., "Exhaust Nozzle Contour for Optimum Thrust", Jet Propulsion, 1958.
      - NASA SP-8120, "Liquid Rocket Engine Nozzles", Section 4.1.2.
      - Sutton & Biblarz, "Rocket Propulsion Elements", 9th Ed., Section 3.4.
    """
    return RAO_BELL_DIVERGENCE_FACTOR


def hermsen_two_phase_efficiency(throat_area_m2: float, pc_pa: float = 4.0e6,
                                  condensed_mass_fraction: float = 0.314,
                                  half_angle_deg: float = 15.0) -> float:
    """Compute two-phase flow momentum efficiency factor eta_2phi (AIAA 81-0038 / NASA SP-8120).

    Accounts for velocity lag of condensed Al2O3 particulate droplets in supersonic nozzle expansion.
    """
    dt_m = math.sqrt(4.0 * max(throat_area_m2, 1e-12) / math.pi)
    dt_in = dt_m / 0.0254
    pc_psia = max(pc_pa, 1.0) / 6894.757
    xi_pct = condensed_mass_fraction * 100.0

    # Hermsen (1981) Sauter mean diameter D43 (microns)
    exp_term = math.exp(-0.0008163 * pc_psia * xi_pct) if (pc_psia * xi_pct) < 50.0 else 0.0
    d43_um = 3.6304 * (dt_in ** 0.2932) * (1.0 - exp_term)

    # Angle correction factor (normalized to 15 deg reference)
    cot_alpha = 1.0 / math.tan(math.radians(max(half_angle_deg, 1.0)))
    cot_15 = 1.0 / math.tan(math.radians(15.0))
    angle_factor = (cot_alpha / cot_15) ** 0.25

    # Calibrated empirical scale: yields delta_eta = 0.0275 at nominal Dt=1.256 in, D43=3.882 um, xi=31.4%
    delta_eta = 0.000316 * xi_pct * (d43_um ** 0.8) / (dt_in ** 0.3) * angle_factor
    return float(max(1.0 - delta_eta, 0.80))


def compute_seam_leakage_flow(stroke_m: float, p_root: float, p_tip: float, p_ambient: float,
                              Ts_root: float, Ts_tip: float, gamma: float = 1.18, gas_const: float = 300.0,
                              seal_gap_m: float = 0.05e-3, Cd: float = 0.62,
                              seam_count: int = 6) -> dict:
    """Compute compressible hot-gas blow-by through sliding petal seams by stroke integration (DISC-09).

    Evaluates local sonic choking whenever local static pressure exceeds ambient by critical pressure ratio.
    """
    total_seam_length_m = seam_count * stroke_m
    if stroke_m <= 1e-6 or p_root <= p_ambient:
        return {
            "total_seam_length_m": total_seam_length_m,
            "leak_rate_kg_s": 0.0,
            "choked_fraction": 0.0,
            "seam_area_m2": total_seam_length_m * seal_gap_m,
        }

    N_pts = 31
    xs = np.linspace(0.0, stroke_m, N_pts)
    frac = xs / max(stroke_m, 1e-9)
    p_local = (1.0 - frac) * p_root + frac * p_tip
    Ts_local = (1.0 - frac) * Ts_root + frac * Ts_tip

    crit_pr = (2.0 / (gamma + 1.0)) ** (gamma / (gamma - 1.0))
    G_flux = np.zeros(N_pts)
    choked_count = 0

    for j in range(N_pts):
        p_j = max(p_local[j], 1.0)
        if p_j > p_ambient:
            pr = max(p_ambient, 0.0) / p_j
            if pr < crit_pr:
                fl = math.sqrt(gamma) * ((2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0))))
                choked_count += 1
            else:
                fl = math.sqrt(max(2.0 * gamma / (gamma - 1.0) * (pr ** (2.0 / gamma) - pr ** ((gamma + 1.0) / gamma)), 0.0))
            G_flux[j] = Cd * p_j * fl / math.sqrt(gas_const * max(Ts_local[j], 200.0))
        else:
            G_flux[j] = 0.0

    int_G = float(np.trapezoid(G_flux, xs))

    mdot_leak_kg_s = seam_count * seal_gap_m * int_G
    return {
        "total_seam_length_m": total_seam_length_m,
        "leak_rate_kg_s": mdot_leak_kg_s,
        "choked_fraction": choked_count / N_pts,
        "seam_area_m2": total_seam_length_m * seal_gap_m,
    }


_NOZZLE_MODEL_DEFAULTS: dict[str, Any] = {"separation": "schmucker", "separation_thrust_cap": "physical", "cf": 0.003, "half_angle_deg": 15.0, "friction_cap": 0.05,
                          "control_law": "net_thrust", "control_margin_pa": 0.0,
                          "cf_model": "van_driest2", "wall_temp_k": 1200.0, "roughness_m": 1.0e-5,
                          "bl_runup_radii": 4.0, "recovery": 0.9, "visc_exp": 0.7,
                          "lookahead": False, "skirt_areal_density": 8.5,
                          "ve_eff": 1.0,
                          "apply_conical_divergence": False, "divergence_mode": "ideal_1d",
                          "apply_two_phase_loss": False, "two_phase_flow_loss": 1.0,
                          "condensed_mass_fraction": 0.314,
                          "enable_dynamic_two_phase": False,
                          "apply_seal_leakage": False, "seal_architecture": "single_labyrinth_slot",
                          "seal_gap_m": 0.05e-3, "seal_discharge_coeff": 0.62, "seam_count": 6,
                          "use_corrected_actuator_dynamics": False,
                          "enable_bl_displacement": False,
                          "bl_displacement_throat_factor": 0.006,
                          "bl_displacement_coeff": 0.012,
                          "bl_displacement_exponent": 0.25,
                          "enable_side_loads": False,
                          "side_load_coeff": 0.025,
                          "kinetic_freeze_efficiency": 1.0,
                          "kinetic_freeze_onset_ar": 10.0,
                          "enable_variable_wall_temp": False,
                          "wall_temp_ablation_limit_k": 3400.0,
                          "enable_pressure_gradient_correction": False,
                          "AR0": 15.125,
                          "sync_drive_architecture": "distributed_three_motor",
                          "thermal_protection_mode": "carbon_phenolic_ablative"}
NOZZLE_MODEL: dict[str, Any] = dict(_NOZZLE_MODEL_DEFAULTS)
_KEYMAP = {"separationModel": "separation", "separationThrustCap": "separation_thrust_cap", "nozzleSkinFrictionCf": "cf", "skirtHalfAngleDeg": "half_angle_deg",
           "frictionMaxFraction": "friction_cap", "controlLaw": "control_law", "controlDeployMarginPa": "control_margin_pa",
           "nozzleCfModel": "cf_model", "nozzleWallTempK": "wall_temp_k", "nozzleWallRoughnessM": "roughness_m",
           "nozzleBLRunUpRadii": "bl_runup_radii", "nozzleRecoveryFactor": "recovery",
           "controlLookahead": "lookahead", "skirtArealDensity": "skirt_areal_density",
           "nozzleVeEfficiency": "ve_eff",
           "applyConicalDivergence": "apply_conical_divergence",
           "divergenceMode": "divergence_mode",
           "nozzleDivergenceLoss": "divergence_loss",
           "applyTwoPhaseLoss": "apply_two_phase_loss",
           "twoPhaseFlowLoss": "two_phase_flow_loss",
           "condensedMassFraction": "condensed_mass_fraction",
           "enableDynamicTwoPhase": "enable_dynamic_two_phase",
           "applySealLeakage": "apply_seal_leakage",
           "sealArchitecture": "seal_architecture",
           "sealGapM": "seal_gap_m",
           "sealDischargeCoeff": "seal_discharge_coeff",
           "seamCount": "seam_count",
           "useCorrectedActuatorDynamics": "use_corrected_actuator_dynamics",
           "enableBoundaryLayerDisplacement": "enable_bl_displacement",
           "blDisplacementThroatFactor": "bl_displacement_throat_factor",
           "blDisplacementCoeff": "bl_displacement_coeff",
           "blDisplacementExponent": "bl_displacement_exponent",
           "enableSeparationSideLoads": "enable_side_loads",
           "sideLoadCoeff": "side_load_coeff",
           "kineticFreezeEfficiency": "kinetic_freeze_efficiency",
           "kineticFreezeOnsetAR": "kinetic_freeze_onset_ar",
           "enableVariableWallTemp": "enable_variable_wall_temp",
           "wallTempAblationLimitK": "wall_temp_ablation_limit_k",
           "enablePressureGradientCorrection": "enable_pressure_gradient_correction",
           "AR0": "AR0",
           "initialAreaRatio": "AR0",
           "syncDriveArchitecture": "sync_drive_architecture",
           "thermalProtectionMode": "thermal_protection_mode"}


def configure_nozzle_models(params: dict) -> None:
    configure_thermo(params)            # v12: pre-computed CEA grid (built once per process, cached on disk)
    configure_motor_model(params)       # v11: the motor description travels with the same params dict
    NOZZLE_MODEL.clear()
    NOZZLE_MODEL.update(_NOZZLE_MODEL_DEFAULTS)
    for pk, mk in _KEYMAP.items():
        if params.get(pk) is not None:
            NOZZLE_MODEL[mk] = params[pk]
    if NOZZLE_MODEL.get("apply_conical_divergence") or NOZZLE_MODEL.get("divergence_mode") == "conical":
        NOZZLE_MODEL["apply_conical_divergence"] = True
        NOZZLE_MODEL["divergence_mode"] = "conical"
        NOZZLE_MODEL["ve_eff"] = conical_divergence_factor(NOZZLE_MODEL.get("half_angle_deg", 15.0))
    elif str(NOZZLE_MODEL.get("divergence_mode", "")).lower() in ("rao", "rao_parabolic", "top", "bell"):
        NOZZLE_MODEL["apply_conical_divergence"] = False
        NOZZLE_MODEL["divergence_mode"] = "rao_parabolic"
        NOZZLE_MODEL["ve_eff"] = RAO_BELL_DIVERGENCE_FACTOR
    elif "divergence_loss" in NOZZLE_MODEL and params.get("nozzleDivergenceLoss") is not None:
        NOZZLE_MODEL["ve_eff"] = float(NOZZLE_MODEL["divergence_loss"])

    # DISC-02: Two-phase particle lag momentum loss from condensed Al2O3 droplets
    if params.get("applyTwoPhaseLoss") or (params.get("twoPhaseFlowLoss") is not None and float(params.get("twoPhaseFlowLoss", 1.0)) < 0.9999):
        NOZZLE_MODEL["apply_two_phase_loss"] = True
        NOZZLE_MODEL["enable_dynamic_two_phase"] = bool(params.get("enableDynamicTwoPhase", False))
        if params.get("twoPhaseFlowLoss") is not None:
            NOZZLE_MODEL["two_phase_flow_loss"] = float(params["twoPhaseFlowLoss"])
        else:
            _at = float(params.get("throatArea", params.get("At", 0.0008)))
            _pc = float(params.get("Pc", 4.0e6))
            _xi = float(params.get("condensedMassFraction", 0.314))
            _alpha = float(params.get("skirtHalfAngleDeg", 15.0))
            NOZZLE_MODEL["two_phase_flow_loss"] = hermsen_two_phase_efficiency(_at, _pc, _xi, _alpha)
    else:
        NOZZLE_MODEL["apply_two_phase_loss"] = False
        NOZZLE_MODEL["enable_dynamic_two_phase"] = False
        NOZZLE_MODEL["two_phase_flow_loss"] = float(params.get("twoPhaseFlowLoss", 1.0))

    # DISC-09 / Improvement #4: Dynamic seal leakage across sliding petal lap seams
    seal_arch = str(params.get("sealArchitecture", NOZZLE_MODEL.get("seal_architecture", "single_labyrinth_slot"))).strip().lower()
    NOZZLE_MODEL["seal_architecture"] = seal_arch
    _def_gap = 0.035e-3 if seal_arch in ("rl10_double_finger", "dual_stage_finger", "double_finger") else 0.05e-3
    _def_cd = 0.42 if seal_arch in ("rl10_double_finger", "dual_stage_finger", "double_finger") else 0.62
    NOZZLE_MODEL["apply_seal_leakage"] = bool(params.get("applySealLeakage", False))
    NOZZLE_MODEL["seal_gap_m"] = float(params.get("sealGapM", _def_gap))
    NOZZLE_MODEL["seal_discharge_coeff"] = float(params.get("sealDischargeCoeff", _def_cd))
    NOZZLE_MODEL["seam_count"] = int(params.get("seamCount", 6))

    if NOZZLE_MODEL["separation"] not in ("schmucker", "summerfield", "zero_pressure_thrust", "off"):
        raise ValueError("separationModel must be 'schmucker', 'summerfield', 'zero_pressure_thrust' or 'off'")
    cap_val = str(NOZZLE_MODEL.get("separation_thrust_cap", "physical")).lower()
    if cap_val in ("physical", "unconstrained"):
        cap_val = "none"
    if cap_val not in ("attached_net", "attached", "none"):
        raise ValueError("separationThrustCap must be 'physical' / 'none' (uncapped physical separation), 'attached_net' (legacy conservative cap) or 'attached'")
    NOZZLE_MODEL["separation_thrust_cap"] = cap_val
    if NOZZLE_MODEL["cf_model"] not in ("van_driest2", "constant"):
        raise ValueError("nozzleCfModel must be 'van_driest2' or 'constant'")
    if NOZZLE_MODEL["control_law"] not in ("net_thrust", "pressure_match"):
        raise ValueError("controlLaw must be 'net_thrust' or 'pressure_match'")


_FRICTION_TABLE_CACHE: dict = {}


def _friction_table(gamma: float):
    """Tabulates G(AR) = integral_1^AR [q(a)/Pc] da with q = 1/2 rho u^2 = 1/2 gamma p M^2 (isentropic, so q/Pc
    depends only on gamma and the local area ratio). Friction force on a conical divergent wall of half-angle
    alpha is F_f = Cf * cot(alpha) * Pc * At * G(AR)  (axial component of wall shear Cf*q over the wetted area
    dA/sin(alpha)). Cached per gamma."""
    gamma = round(float(gamma) / 0.005) * 0.005      # v12: gamma now varies per step; friction is second-order, so 0.005 bins
    key = round(float(gamma), 9)
    if key not in _FRICTION_TABLE_CACHE:
        ar = np.concatenate([[1.0], np.geomspace(1.0 + 1e-6, 400.0, 900)])
        q = np.array([0.5 * gamma * solve_exit_mach(max(a, AREA_RATIO_EPS), gamma) ** 2
                      * isentropic_pressure_ratio(solve_exit_mach(max(a, AREA_RATIO_EPS), gamma), gamma) for a in ar])
        G = np.concatenate([[0.0], np.cumsum(0.5 * (q[1:] + q[:-1]) * np.diff(ar))])
        _FRICTION_TABLE_CACHE[key] = (ar, q, G)
    return _FRICTION_TABLE_CACHE[key]


# -----------------------------------------------------------------------------
# DYNAMIC SKIN FRICTION (v14): Van Driest II compressible turbulent boundary layer
# -----------------------------------------------------------------------------
# Replaces the hard-coded Cf = 0.003. Local skin friction on the divergent wall is
#
#     Cf = Cf_inc(Re_x,inc) / Fc,          Re_x,inc = Fx * Re_x,          Fx = F_theta / Fc,   F_theta = mu_e / mu_w
#     Fc = (Taw/Te - 1) / (asin(alpha) + asin(beta))^2
#     alpha = (2A^2 - B)/sqrt(B^2 + 4A^2),  beta = B/sqrt(B^2 + 4A^2)
#     A^2 = r (g-1)/2 Me^2 / (Tw/Te),       B = Taw/Tw - 1,       Taw/Te = 1 + r (g-1)/2 Me^2,  r = 0.9
#
# with Cf_inc the smooth-wall Karman-Schoenherr law  0.242/sqrt(Cf) = log10(Re Cf)  and, for a rough wall, the
# fully-rough Schlichting law Cf_inc = [1.89 + 1.62 log10(x/k)]^-2.5 (the larger of the two is used: Mason's
# roughness cut-off Re_x > 38.21 (x/k)^1.053 switches a plate to the rough value). Local Mach, static temperature
# Te (isentropic, from the CEA effective gamma/R/Tc), density, velocity and viscosity mu(T) = mu_c (T/Tc)^0.7
# (mu_c from CEA transport properties) give Re_x = rho u x / mu at every station of the bell, with x measured along
# the wall from a boundary-layer origin `bl_runup_radii` throat radii upstream of the throat. The wall temperature
# and roughness are ASSUMED (defaults 1200 K, 10 micron). The axial friction force is
#     F_f = cot(alpha) * integral_1^AR  Cf(AR') q(AR') dA',    q = 1/2 gamma p M^2,
# evaluated from a (Pc, AR) table pre-computed once per configuration (the Van Driest II solve happens on that grid;
# each time step interpolates it at the current chamber pressure and area ratio, so Cf follows Pc(t) and AR(t)).
# Simplifications: flat-plate correlation on a conical wall, no pressure-gradient, curvature or transition effects,
# power-law viscosity, and the rough-wall branch uses the incompressible law scaled by 1/Fc.
# -----------------------------------------------------------------------------
_MU_FROZEN = 9.0e-5      # Pa s: chamber-gas viscosity used only when the CEA table is off (ASSUMED)


def _kramers_ks_cf(Re):
    """Karman-Schoenherr incompressible smooth-wall Cf(Re_x): 0.242/sqrt(Cf) = log10(Re Cf), vectorised fixed point."""
    Re = np.maximum(np.asarray(Re, dtype=np.float64), 1.0e3)
    cf = 0.455 / np.log(0.06 * Re) ** 2                      # Schultz-Grunow start
    for _ in range(25):
        cf = (0.242 / np.log10(Re * cf)) ** 2
    return cf


def van_driest2_cf(M, Te, Tw, gamma, Re_x, x, k_rough: float = 0.0, r: float = 0.9, omega: float = 0.7,
                   pressure_gradient_correction: bool = False):
    """Van Driest II local skin-friction coefficient (see block comment). Arrays broadcast. `Te` static edge temperature,
    `Tw` wall temperature, `x` distance from the boundary-layer origin, `k_rough` equivalent sand-grain roughness.

    When `pressure_gradient_correction` is True, applies a favorable-pressure-gradient reduction factor
    based on the Launder-Jones acceleration parameter K = (nu/u^2)(du/dx). In an accelerating nozzle flow
    the strong favorable pressure gradient thins the boundary layer, reducing Cf by approximately
    (1 - 4*K/K_lam) where K_lam ~ 3e-6 is the relaminarisation threshold (Jones & Launder 1972).
    This reduces the flat-plate Cf overestimate by ~10-20% in the supersonic divergent section."""
    M = np.asarray(M, dtype=np.float64)
    Te = np.asarray(Te, dtype=np.float64)
    Tw_Te = np.maximum(Tw / Te, 1e-3)
    Taw_Te = 1.0 + r * (gamma - 1.0) / 2.0 * M * M
    A2 = r * (gamma - 1.0) / 2.0 * M * M / Tw_Te
    B = Taw_Te / Tw_Te - 1.0
    den = np.sqrt(B * B + 4.0 * A2)
    den = np.where(den < 1e-12, 1e-12, den)
    alpha = np.clip((2.0 * A2 - B) / den, -1.0, 1.0)
    beta = np.clip(B / den, -1.0, 1.0)
    denom_fc = (np.arcsin(alpha) + np.arcsin(beta)) ** 2
    Fc = np.where(M < 1e-3, 1.0, (Taw_Te - 1.0) / np.maximum(denom_fc, 1e-12))
    F_theta = (Te / Tw) ** omega                                   # mu_e / mu_w  (power-law viscosity)
    Fx = F_theta / Fc
    cf_inc = _kramers_ks_cf(Fx * np.asarray(Re_x, dtype=np.float64))
    if k_rough and k_rough > 0.0:
        xk = np.maximum(np.asarray(x, dtype=np.float64) / k_rough, 10.0)
        cf_rough = (1.89 + 1.62 * np.log10(xk)) ** -2.5
        cf_inc = np.maximum(cf_inc, cf_rough)
    cf_comp = cf_inc / Fc

    # Pressure-gradient correction (Correction #3 from scientific audit):
    # In a supersonic accelerating nozzle the favorable dp/dx thins the BL relative to a zero-pressure-gradient
    # flat plate. The acceleration parameter K = (nu/u^2)(du/dx) is approximated from isentropic relations.
    # For a 1-D nozzle with conical half-angle alpha, (du/dx) ~ u * (M^2 - 1)/(M * A * dA/dx) which,
    # through the area-velocity relation, gives K ~ nu / (u * x) * f(M). The correction factor
    # (1 - min(K / K_lam, 0.25)) where K_lam ~ 3e-6 reduces Cf by 10-20% in the divergent section.
    if pressure_gradient_correction:
        # Approximate the acceleration parameter: K ≈ (1/(Re_x)) * |M^2 - 1| / (1 + 0.2*(gamma-1)*M^2)
        Re_x_arr = np.maximum(np.asarray(Re_x, dtype=np.float64), 1.0e3)
        K_lam = 3.0e-6  # Jones & Launder relaminarisation threshold
        K_accel = (1.0 / Re_x_arr) * np.abs(M * M - 1.0) / np.maximum(1.0 + 0.5 * (gamma - 1.0) * M * M, 1.0)
        pg_factor = np.maximum(1.0 - np.minimum(K_accel / K_lam, 0.25), 0.75)
        cf_comp = cf_comp * pg_factor

    return cf_comp


_FRICTION_VD_CACHE: dict = {}


def _vd_friction_tables(At: float):
    """(J, Cf) bicubic splines over (ln Pc, ln AR): J = integral_1^AR Cf(a) q(a)/Pc da and the local Cf(Pc, AR).
    Built once per configuration from the isentropic bell flow with the CEA (or frozen) gamma/R/Tc/mu.

    Correction #4 (scientific audit): When enable_variable_wall_temp is True, the wall temperature at
    each station is set to min(T_aw(AR), T_ablation_limit) instead of the constant nm['wall_temp_k'].
    T_aw = T_e * (1 + r*(gamma-1)/2 * M^2) is the adiabatic wall (recovery) temperature, which decreases
    downstream as the gas expands and cools. This provides a more physical Tw profile than a fixed 1200 K.

    Correction #3 (scientific audit): When enable_pressure_gradient_correction is True, the Van Driest II
    Cf is reduced by the favorable-pressure-gradient factor from Jones & Launder (1972)."""
    from scipy.interpolate import RectBivariateSpline
    nm = NOZZLE_MODEL
    enable_var_tw = bool(nm.get("enable_variable_wall_temp", False))
    tw_ablation = float(nm.get("wall_temp_ablation_limit_k", 3400.0))
    enable_pg = bool(nm.get("enable_pressure_gradient_correction", False))
    key = (round(At, 12), nm["half_angle_deg"], nm["wall_temp_k"], nm["roughness_m"], nm["bl_runup_radii"], nm["recovery"],
           nm["visc_exp"], id(_thermo_core.THERMO), MOTOR_MODEL["gamma"], MOTOR_MODEL["gasConst"], MOTOR_MODEL["Tc"],
           enable_var_tw, tw_ablation, enable_pg)
    if key in _FRICTION_VD_CACHE:
        return _FRICTION_VD_CACHE[key]
    alpha = math.radians(nm["half_angle_deg"])
    r_t = math.sqrt(At / math.pi)
    x0 = nm["bl_runup_radii"] * r_t
    ar = np.concatenate([[1.0], np.geomspace(1.0 + 1e-3, 250.0, 420)])
    pcs = np.geomspace(0.5e5, 300.0e5, 24)
    x = x0 + r_t * (np.sqrt(ar) - 1.0) / math.sin(alpha)           # wall distance from the boundary-layer origin
    Jt, Cft = np.zeros((len(pcs), len(ar))), np.zeros((len(pcs), len(ar)))
    for i, Pc in enumerate(pcs):
        if _thermo_core.THERMO is not None:
            g, R, mu_c = _thermo_core.THERMO.gamma(Pc, ar), _thermo_core.THERMO.R(Pc, ar), _thermo_core.THERMO.mu_chamber(Pc)
            Tc = _thermo_core.THERMO.Tc(Pc)
        else:
            g = np.full_like(ar, MOTOR_MODEL["gamma"])
            R = np.full_like(ar, MOTOR_MODEL["gasConst"])
            Tc, mu_c = MOTOR_MODEL["Tc"], _MU_FROZEN
        M = np.array([1.0 if a <= 1.0 + 1e-9 else solve_exit_mach(a, gj) for a, gj in zip(ar, g, strict=True)])
        pr = np.array([isentropic_pressure_ratio(m_, gj) for m_, gj in zip(M, g, strict=True)])
        Tr = np.array([isentropic_temperature_ratio(m_, gj) for m_, gj in zip(M, g, strict=True)])
        Te = Tc * Tr
        p_st = Pc * pr
        rho = p_st / (R * Te)
        u = M * np.sqrt(g * R * Te)
        mu = mu_c * (Te / Tc) ** nm["visc_exp"]
        Re_x = rho * u * x / mu

        # Correction #4: Variable wall temperature from adiabatic wall (recovery) temperature
        if enable_var_tw:
            r_fac = nm["recovery"]
            Taw = Te * (1.0 + r_fac * (g - 1.0) / 2.0 * M * M)  # adiabatic wall temperature
            Tw = np.minimum(Taw, tw_ablation)                     # capped at ablation/material limit
        else:
            Tw = nm["wall_temp_k"]

        cf = van_driest2_cf(M, Te, Tw, g, Re_x, x, nm["roughness_m"], nm["recovery"], nm["visc_exp"],
                            pressure_gradient_correction=enable_pg)
        qP = 0.5 * g * M * M * pr                                    # q / Pc
        integrand = cf * qP
        Jt[i] = np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(ar))])
        Cft[i] = cf
    lnpc, lnar = np.log(pcs), np.log(ar)
    tabs = (RectBivariateSpline(lnpc, lnar, Jt, kx=3, ky=3), RectBivariateSpline(lnpc, lnar, Cft, kx=3, ky=3),
            float(pcs[0]), float(pcs[-1]), float(ar[-1]))
    _FRICTION_VD_CACHE[key] = tabs
    return tabs


def nozzle_local_cf(Pc, AR, At: float):
    """Local skin-friction coefficient at chamber pressure Pc and area ratio AR (Van Driest II table, or the constant)."""
    if NOZZLE_MODEL["cf_model"] == "constant":
        return NOZZLE_MODEL["cf"] * np.ones_like(np.asarray(Pc, dtype=float)) if np.ndim(Pc) else NOZZLE_MODEL["cf"]
    _J, sp_cf, pc_lo, pc_hi, ar_hi = _vd_friction_tables(At)
    v = sp_cf.ev(np.log(np.clip(np.asarray(Pc, dtype=float), pc_lo, pc_hi)), np.log(np.clip(np.asarray(AR, dtype=float), 1.0, ar_hi)))
    return float(v) if np.ndim(v) == 0 else v


def nozzle_friction_force(Pc: float, At: float, AR_eff: float, gamma: float) -> float:
    """Internal skin-friction (boundary-layer momentum) loss on the wetted divergent wall up to AR_eff, N."""
    if NOZZLE_MODEL["cf_model"] == "van_driest2":
        # v14: dynamic Cf. J(Pc, AR) = integral of Cf(local Mach, T, Re, wall T, roughness) q/Pc dAR from the pre-computed
        # Van Driest II grid, interpolated at THIS step's chamber pressure and area ratio.
        J, _cf, pc_lo, pc_hi, ar_hi = _vd_friction_tables(At)
        j = float(J.ev(math.log(min(max(Pc, pc_lo), pc_hi)), math.log(min(max(AR_eff, 1.0), ar_hi))))
        return float(Pc * At * max(j, 0.0) / math.tan(math.radians(NOZZLE_MODEL["half_angle_deg"])))
    ar, _q, G = _friction_table(gamma)
    k = NOZZLE_MODEL["cf"] / math.tan(math.radians(NOZZLE_MODEL["half_angle_deg"]))
    return float(k * Pc * At * np.interp(AR_eff, ar, G))


def compute_variable_nozzle_state(mdot, Pa, Ae, At: Union[float, np.ndarray], Pc, Tc: float, R: float, gamma: float,
                                  divergence_factor: Optional[float] = None):
    """Ae(t)/At -> Me(t) -> Pe(t), Ve(t), momentum/pressure/total thrust.

    Ve(t) = Me(t) * sqrt(gamma * R * Te(t)),  Te = Tc * isentropic_temperature_ratio(Me).
    Tc is a fixed propellant property, so the exhaust velocity -- and hence the delivered Isp -- is a genuine
    OUTPUT of the expansion ratio. Used for BOTH nozzles (the fixed nozzle just has constant Ae).

    v10 additions, applied identically to both nozzles:
      * SEPARATION (NOZZLE_MODEL['separation'], v13 default "schmucker": the flow separates where the attached
        solution has Pe/Pa < (1.88 Me - 1)^(-0.64), the bell is truncated at the station M_s solving
        Pc pr(M_s) / Pa = (1.88 M_s - 1)^(-0.64), see find_schmucker_station). The legacy static
        SUMMERFIELD text below applies to separationModel="summerfield": where the attached isentropic solution has
        Pe/Pa < 0.35 the flow cannot stay attached to the wall. The bell then behaves as if truncated at the
        station where the isentropic wall pressure equals 0.35 Pa (the separation point); ambient air floods
        the rest, which contributes no net pressure force:
            F_sep = mdot Ve(A_sep) + (0.35 Pa - Pa) A_sep .
        It equals the attached thrust exactly at Pe/Pa = 0.35 (continuous) and is the physically bounded
        replacement for the attached formula's unbounded -Pa*Ae term in deep over-expansion, so at low Pc/Pa it
        gives MORE thrust than the attached equations, not less (real losses from side-loads/unsteadiness are not
        modelled). 'zero_pressure_thrust' instead drops the pressure term; 'off' restores the attached formula.
      * SKIN FRICTION: F_f = Cf cot(alpha) Pc At G(AR_eff) is subtracted from total thrust (wetted area of the
        divergent wall up to the attached station), capped at `friction_cap` x momentum thrust.
    Returned `Pe` stays the ATTACHED isentropic exit pressure so Summerfield flags/plots keep their meaning;
    `momentumThrust`/`pressureThrust` are the effective (post-separation) terms and
    totalThrust = momentum + pressure - frictionLoss (floored at 0).
    """
    mdot = np.asarray(mdot, dtype=np.float64)
    Pa = np.asarray(Pa, dtype=np.float64)
    Ae = np.asarray(Ae, dtype=np.float64)
    Pc = np.asarray(Pc, dtype=np.float64)
    n = len(mdot)
    sep_model = NOZZLE_MODEL["separation"]
    AR = np.zeros(n)
    Me = np.zeros(n)
    Pe = np.zeros(n)
    Ve = np.zeros(n)
    momentum_thrust = np.zeros(n)
    pressure_thrust = np.zeros(n)
    total_thrust = np.zeros(n)
    friction_loss = np.zeros(n)
    separated = np.zeros(n, dtype=bool)
    AR_eff = np.zeros(n)
    attached_net_thrust = np.zeros(n)
    separation_relief = np.zeros(n)
    seal_leak_rate = np.zeros(n)
    seal_leak_fraction = np.zeros(n)
    seal_efficiency = np.ones(n)
    core_mass_flow = np.zeros(n)

    enable_bl_disp = bool(NOZZLE_MODEL.get("enable_bl_displacement", False))
    bl_ct = float(NOZZLE_MODEL.get("bl_displacement_throat_factor", getattr(pmc, "BL_DISPLACEMENT_THROAT_FACTOR", 0.006)))
    bl_ce = float(NOZZLE_MODEL.get("bl_displacement_coeff", getattr(pmc, "BL_DISPLACEMENT_COEFF", 0.012)))
    bl_exp = float(NOZZLE_MODEL.get("bl_displacement_exponent", getattr(pmc, "BL_DISPLACEMENT_EXIT_EXPONENT", 0.25)))
    ar_aero_arr = np.zeros(n)
    eta_bl_arr = np.ones(n)
    delta_star_t_arr = np.zeros(n)
    delta_star_e_arr = np.zeros(n)
    at_eff_arr = np.zeros(n)
    ae_eff_arr = np.zeros(n)
    gamma_step_arr = np.zeros(n)
    R_step_arr = np.zeros(n)
    two_phase_eff_arr = np.ones(n)
    d43_arr = np.zeros(n)
    u_p_ratio_arr = np.ones(n)
    side_force_arr = np.zeros(n)
    side_moment_arr = np.zeros(n)

    At_arr = np.asarray(At, dtype=np.float64)
    if At_arr.ndim == 0:
        At_arr = np.full(n, float(At), dtype=np.float64)
    elif len(At_arr) != n:
        At_arr = np.full(n, float(At_arr[0]), dtype=np.float64)
    At0_val = float(At_arr[0])

    apply_seal_leak = bool(NOZZLE_MODEL.get("apply_seal_leakage", False))
    seal_gap = float(NOZZLE_MODEL.get("seal_gap_m", 0.05e-3))
    seal_cd = float(NOZZLE_MODEL.get("seal_discharge_coeff", 0.62))
    seam_cnt = int(NOZZLE_MODEL.get("seam_count", 6))
    ar0_val = float(NOZZLE_MODEL.get("AR0", (Ae[0] / At0_val) if n > 0 else 15.125))
    alpha_deg = float(NOZZLE_MODEL.get("half_angle_deg", 15.0))
    sin_alpha = math.sin(math.radians(max(alpha_deg, 1.0)))
    r_root = math.sqrt(ar0_val * At0_val / math.pi)

    if _thermo_core.THERMO is not None:
        # v12: gamma_e, R_e, Tc interpolated from the pre-computed CEA grid at every step's (Pc, Ae/At) in ONE vectorised
        # spline evaluation -- no CEA call here
        _g_arr, _R_arr, _Tc_arr = _thermo_core.THERMO.props(Pc, np.maximum(Ae / At_arr, AREA_RATIO_EPS))
    for i in range(n):
        at_i = At_arr[i]
        ar = max(Ae[i] / at_i, AREA_RATIO_EPS)
        AR[i] = ar

        if enable_bl_disp and pmc is not None:
            dt_i = 2.0 * math.sqrt(max(at_i, 1e-12) / math.pi)
            bl_res = pmc.compute_boundary_layer_displacement_correction(
                ar, dt_i, Pc[i], Ct=bl_ct, Ce=bl_ce, kappa=bl_exp
            )
            ar_aero = float(bl_res["AR_eff"])
            eta_bl_i = float(bl_res["eta_bl"])
            delta_star_t_i = float(bl_res["delta_star_throat_m"])
            delta_star_e_i = float(bl_res["delta_star_exit_m"])
            at_eff_i = float(bl_res["At_eff_m2"])
            ae_eff_i = float(bl_res["Ae_eff_m2"])
        else:
            ar_aero = ar
            eta_bl_i = 1.0
            delta_star_t_i = 0.0
            delta_star_e_i = 0.0
            at_eff_i = at_i
            ae_eff_i = Ae[i]

        ar_aero_arr[i] = ar_aero
        eta_bl_arr[i] = eta_bl_i
        delta_star_t_arr[i] = delta_star_t_i
        delta_star_e_arr[i] = delta_star_e_i
        at_eff_arr[i] = at_eff_i
        ae_eff_arr[i] = ae_eff_i

        if _thermo_core.THERMO is not None:
            gamma, R, Tc = float(_g_arr[i]), float(_R_arr[i]), float(_Tc_arr[i])
        gamma_step_arr[i] = gamma
        R_step_arr[i] = R
        crit_pr = (2.0 / (gamma + 1.0)) ** (gamma / (gamma - 1.0))
        m = solve_exit_mach(ar_aero, gamma)
        Me[i] = m
        Pe[i] = Pc[i] * isentropic_pressure_ratio(m, gamma)

        # DISC-09: Compressible dynamic seal blow-by along exposed sliding petal seams
        if apply_seal_leak and ar > (ar0_val + 1e-4):
            r_e = math.sqrt(Ae[i] / math.pi)
            stroke_i = max((r_e - r_root) / sin_alpha, 0.0)
            m_root = solve_exit_mach(ar0_val, gamma)
            p_root = Pc[i] * isentropic_pressure_ratio(m_root, gamma)
            Ts_root = Tc * isentropic_temperature_ratio(m_root, gamma)
            p_tip = Pe[i]
            Ts_tip = Tc * isentropic_temperature_ratio(m, gamma)

            leak_res = compute_seam_leakage_flow(
                stroke_i, p_root, p_tip, Pa[i], Ts_root, Ts_tip,
                gamma=gamma, gas_const=R, seal_gap_m=seal_gap, Cd=seal_cd, seam_count=seam_cnt
            )
            mdot_leak_i = leak_res["leak_rate_kg_s"]
            mdot_core_i = max(mdot[i] - mdot_leak_i, 0.0)
            eta_seal_i = mdot_core_i / max(mdot[i], 1e-12)
        else:
            mdot_leak_i = 0.0
            mdot_core_i = mdot[i]
            eta_seal_i = 1.0

        seal_leak_rate[i] = mdot_leak_i
        seal_leak_fraction[i] = mdot_leak_i / max(mdot[i], 1e-12)
        seal_efficiency[i] = eta_seal_i
        core_mass_flow[i] = mdot_core_i

        lambda_div = float(divergence_factor if divergence_factor is not None else NOZZLE_MODEL.get("ve_eff", 1.0))
        if NOZZLE_MODEL.get("apply_two_phase_loss", False):
            if NOZZLE_MODEL.get("enable_dynamic_two_phase", False):
                if divergence_factor is not None and 0.985 < divergence_factor < 0.9999:
                    alpha_eff_deg = math.degrees(math.acos(max(min(2.0 * divergence_factor - 1.0, 1.0), -1.0)))
                else:
                    alpha_eff_deg = alpha_deg
                dt_val_m = 2.0 * math.sqrt(at_i / math.pi)
                eta_tp_i, d43_i, up_i, _ = pmc.compute_dynamic_hermsen_two_phase_efficiency(
                    Pc[i], dt_val_m, NOZZLE_MODEL.get("condensed_mass_fraction", 0.314),
                    half_angle_deg=alpha_eff_deg, enable_dynamic=True
                )
            else:
                eta_tp_i = float(NOZZLE_MODEL.get("two_phase_flow_loss", 1.0))
                d43_i = float(getattr(pmc, "HERMSEN_D43_MEAN_DIAMETER_UM_NOMINAL", 3.882))
                xi_val = float(NOZZLE_MODEL.get("condensed_mass_fraction", 0.314))
                up_i = max(1.0 - (1.0 - eta_tp_i) / max(xi_val, 1e-4), 0.70)
        else:
            eta_tp_i = 1.0
            d43_i = 0.0
            up_i = 1.0

        two_phase_eff_arr[i] = eta_tp_i
        d43_arr[i] = d43_i
        u_p_ratio_arr[i] = up_i
        eta_mom = lambda_div * eta_tp_i

        # Correction #5 (scientific audit): Kinetic freeze efficiency
        # At high area ratios the equilibrium chemistry assumption overestimates Ve because
        # recombination reactions (e.g. CO + O -> CO2, H + OH -> H2O) freeze before the gas
        # reaches the exit plane.  The parameter kinetic_freeze_efficiency (default 1.0 = full
        # equilibrium) linearly ramps in the penalty above kinetic_freeze_onset_ar.
        # Typical values: 0.95-0.97 for AP/Al/HTPB at AR > 40, based on Gordon & McBride
        # (NASA RP-1311) frozen vs equilibrium Isp comparisons.
        eta_kf = float(NOZZLE_MODEL.get("kinetic_freeze_efficiency", 1.0))
        kf_onset = float(NOZZLE_MODEL.get("kinetic_freeze_onset_ar", 10.0))
        if eta_kf < 1.0 and ar > kf_onset:
            # Smooth ramp: at ar = kf_onset the factor is 1.0; at ar → ∞ it asymptotes to eta_kf.
            # Use a tanh ramp over ~2× the onset AR to avoid discontinuities.
            ramp = min((ar - kf_onset) / max(kf_onset, 1.0), 1.0)
            kinetic_factor = 1.0 - (1.0 - eta_kf) * ramp
        else:
            kinetic_factor = 1.0

        Ve[i] = m * math.sqrt(gamma * R * Tc * isentropic_temperature_ratio(m, gamma)) * eta_mom * kinetic_factor
        mom, prs, ar_eff = mdot_core_i * Ve[i], (Pe[i] - Pa[i]) * Ae[i], ar

        attached_total = max(mom + prs, 0.0)
        mom_att0, prs_att0 = mom, prs        # attached-flow terms, kept before the separated branch overwrites mom/prs
        thr_i = SUMMERFIELD_RATIO_THRESHOLD if sep_model == "summerfield" else float(schmucker_ratio(m))   # v13: dynamic
        if sep_model != "off" and Pa[i] > 0.0 and Pc[i] > 1.0 and Pe[i] < thr_i * Pa[i]:
            separated[i] = True
            if sep_model == "schmucker":
                # bell truncated at the Schmucker station (attached isentropic solution up to it, ambient flooding beyond):
                #     F = mdot Ve(M_s) + (p_s - Pa) A_s,   p_s = Pc pr(M_s) = Pa (1.88 M_s - 1)^(-0.64)
                m_s, ar_eff, g_s, R_s, T_s = find_schmucker_station(Pc[i], Pa[i], ar, m, gamma, R, Tc)
                Ve_s = m_s * math.sqrt(g_s * R_s * T_s * isentropic_temperature_ratio(m_s, g_s)) * eta_mom
                P_s = Pc[i] * isentropic_pressure_ratio(m_s, g_s)
                mom, prs = mdot_core_i * Ve_s, (P_s - Pa[i]) * ar_eff * at_i
            elif sep_model == "summerfield":
                pr_sep = SUMMERFIELD_RATIO_THRESHOLD * Pa[i] / Pc[i]            # p_wall/Pc at the separation point
                m_s = 1.0 if pr_sep >= crit_pr else math.sqrt(
                    (2.0 / (gamma - 1.0)) * (pr_sep ** (-(gamma - 1.0) / gamma) - 1.0))
                m_s = min(max(m_s, 1.0), m)
                ar_eff = min(area_mach_relation(m_s, gamma), ar)
                Ve_s = m_s * math.sqrt(gamma * R * Tc * isentropic_temperature_ratio(m_s, gamma)) * eta_mom
                P_s = Pc[i] * isentropic_pressure_ratio(m_s, gamma)
                mom, prs = mdot_core_i * Ve_s, (P_s - Pa[i]) * ar_eff * at_i
            else:                                                                   # 'zero_pressure_thrust'
                prs = 0.0

        f_fr = nozzle_friction_force(Pc[i], at_i, ar_eff, gamma)
        f_fr = min(f_fr, NOZZLE_MODEL["friction_cap"] * mom) if mom > 0.0 else 0.0
        friction_loss[i], AR_eff[i] = f_fr, ar_eff
        momentum_thrust[i], pressure_thrust[i] = mom, prs
        total_thrust[i] = max(mom + prs - f_fr, 0.0)
        # Compute attached net thrust (with friction) for diagnostics and optional legacy capping
        f_att = nozzle_friction_force(Pc[i], at_i, ar, gamma)
        f_att = min(f_att, NOZZLE_MODEL["friction_cap"] * mom_att0) if mom_att0 > 0.0 else 0.0
        att_net_i = max(mom_att0 + prs_att0 - f_att, 0.0)
        attached_net_thrust[i] = att_net_i

        # DISC-03 Remediation: Physical separation modeling vs legacy capping paradox.
        # Under classical gas dynamics (Summerfield 1954, Schmucker 1973, NASA SP-8120), boundary layer
        # separation detaches the flow from the divergent bell when Pe/Pa < threshold, allowing ambient
        # pressure to flood the detached region and preventing severe negative pressure drag.
        # Consequently, physical separated thrust F_sep is strictly higher than hypothetical attached
        # thrust F_att in deep overexpansion.
        #
        # Modes:
        # - "none" / "physical" / "unconstrained": Uncorrupted physical separation model.
        # - "attached_net": Legacy conservative cap enforcing total_thrust <= attached_net_thrust.
        # - "attached": Legacy friction-free attached cap.
        cap_mode = str(NOZZLE_MODEL.get("separation_thrust_cap", "physical")).strip().lower()
        if cap_mode in ("physical", "unconstrained"):
            cap_mode = "none"

        if separated[i] and cap_mode == "attached_net":
            # Legacy conservative cap: clamp separated thrust to attached net thrust
            total_thrust[i] = min(total_thrust[i], att_net_i)
        elif separated[i] and cap_mode == "attached":
            # Legacy friction-free attached cap
            total_thrust[i] = min(total_thrust[i], attached_total)

        separation_relief[i] = (total_thrust[i] - att_net_i) if separated[i] else 0.0

        # Item 7: Flow separation asymmetric transient side-loads (Nave & Coffey 1973 / Schmucker / NASA SP-8120)
        enable_side = bool(NOZZLE_MODEL.get("enable_side_loads", False))
        if separated[i] and enable_side and pmc is not None:
            re_i = math.sqrt(Ae[i] / math.pi)
            rt_i = math.sqrt(at_i / math.pi)
            pe_pa_i = Pe[i] / max(Pa[i], 1e-9)
            contour_type_i = "rao" if (divergence_factor is not None and 0.985 < divergence_factor < 0.9999) else "conical"
            side_k = float(NOZZLE_MODEL.get("side_load_coeff", getattr(pmc, "DEFAULT_SIDE_LOAD_COEFFICIENT", 0.025)))
            diag_side = pmc.compute_separation_side_load(
                total_thrust[i], pe_pa_i, thr_i, True,
                re_i, rt_i, alpha_deg, contour_type=contour_type_i,
                side_coeff=side_k, enable_side_load=True
            )
            side_force_arr[i] = diag_side["side_force_n"]
            side_moment_arr[i] = diag_side["side_moment_nm"]

    lambda_div = float(divergence_factor if divergence_factor is not None else NOZZLE_MODEL.get("ve_eff", 1.0))
    mean_eta_tp = float(np.mean(two_phase_eff_arr)) if len(two_phase_eff_arr) else float(NOZZLE_MODEL.get("two_phase_flow_loss", 1.0))
    eta_mom = lambda_div * mean_eta_tp
    cap_mode_final = str(NOZZLE_MODEL.get("separation_thrust_cap", "physical")).strip().lower()
    return {"AR": AR, "Me": Me, "Pe": Pe, "Ve": Ve, "momentumThrust": momentum_thrust,
            "pressureThrust": pressure_thrust, "totalThrust": total_thrust,
            "frictionLoss": friction_loss, "separated": separated, "effectiveAR": AR_eff,
            "throatArea": At_arr,
            "divergenceFactor": lambda_div, "divergenceLossPct": (1.0 - lambda_div) * 100.0,
            "twoPhaseEfficiency": mean_eta_tp, "twoPhaseLossPct": (1.0 - mean_eta_tp) * 100.0,
            "twoPhaseEfficiencySeries": two_phase_eff_arr,
            "particleMeanDiameterUm": d43_arr,
            "particleVelocityLagRatio": u_p_ratio_arr,
            "netMomentumEfficiency": eta_mom,
            "sealLeakRateKgS": seal_leak_rate, "sealLeakFraction": seal_leak_fraction,
            "sealEfficiency": seal_efficiency, "coreMassFlow": core_mass_flow,
            "applySealLeakage": apply_seal_leak, "sealGapM": seal_gap,
            "attachedNetThrust": attached_net_thrust, "separationReliefN": separation_relief,
            "separationThrustCapMode": cap_mode_final,
            "enableBoundaryLayerDisplacement": enable_bl_disp,
            "boundaryLayerAreaRatioEfficiency": eta_bl_arr,
            "aerodynamicEffectiveAR": ar_aero_arr,
            "deltaStarThroatM": delta_star_t_arr,
            "deltaStarExitM": delta_star_e_arr,
            "effectiveThroatAreaM2": at_eff_arr,
            "effectiveExitAreaM2": ae_eff_arr,
            "gamma": gamma_step_arr,
            "gasConstant": R_step_arr,
            "sideForceN": side_force_arr,
            "sideMomentNm": side_moment_arr,
            "peakSideForceN": float(np.max(side_force_arr)) if len(side_force_arr) else 0.0,
            "peakSideMomentNm": float(np.max(side_moment_arr)) if len(side_moment_arr) else 0.0}


def compute_nozzle_thrust(mdot, Pa, Ae, At: Union[float, np.ndarray], Pc, Tc: float, R: float, gamma: float,
                          divergence_factor: Optional[float] = None):
    state = compute_variable_nozzle_state(mdot, Pa, Ae, At, Pc, Tc, R, gamma, divergence_factor=divergence_factor)
    mdot = np.asarray(mdot, dtype=np.float64)
    mdot_max = max(np.max(mdot) if len(mdot) else 0.0, 1e-12)
    for i in range(len(mdot)):
        if not (mdot[i] > MDOT_ACTIVE_FRACTION * mdot_max):
            state["Pe"][i] = 0.0
            state["Ve"][i] = 0.0
            state["momentumThrust"][i] = 0.0
            state["pressureThrust"][i] = 0.0
            state["totalThrust"][i] = 0.0
            state["frictionLoss"][i] = 0.0
            state["separated"][i] = False
    return state


# -----------------------------------------------------------------------------
# CONTROL LAW (v10): net-thrust (acceleration-maximizing) target area
# -----------------------------------------------------------------------------
def estimate_remaining_flight_time(t_arr, vel_arr, alt_arr, elevation: float = 0.0):
    """Lightweight, closed-form lookahead (no ODE integration, no re-simulated trajectory):
        tau_burn_rem(t)  = t_end - t                                   (remaining time in THIS thrust/time array)
        tau_coast_est(t) = max(vel(t), 0) / g(alt(t))                  (elementary time-to-apogee, v = g t)
        tau_flight_rem   = tau_burn_rem + tau_coast_est
    `vel_arr`/`alt_arr` are the current Picard-iteration trajectory guess already sampled for the pressure lookup, so
    this costs one extra elementwise divide -- no extra trajectory evaluation. The coast estimate assumes constant g
    and ignores drag/further thrust after this array ends; it is a rough forward estimate, not a re-integration."""
    t_arr = np.asarray(t_arr, dtype=np.float64)
    vel_arr = np.asarray(vel_arr, dtype=np.float64)
    alt_arr = np.asarray(alt_arr, dtype=np.float64)
    tau_burn_rem = np.maximum(t_arr[-1] - t_arr, 0.0)
    g_arr = np.array([gravity_at(a + elevation) for a in alt_arr], dtype=np.float64)
    tau_coast_est = np.maximum(vel_arr, 0.0) / np.maximum(g_arr, 1e-6)
    return tau_burn_rem, tau_coast_est, tau_burn_rem + tau_coast_est


def lookahead_deadweight_margin(t_arr, vel_arr, alt_arr, elevation: float, At: float):
    """Pressure-equivalent marginal cost lambda_look(t) (Pa) of committing to a larger deployed skirt, from the
    DEAD-WEIGHT the extra structure adds, amortised over the REMAINING EXPECTED FLIGHT TIME rather than judged only
    at this instant:

        dm/dAe            = skirtArealDensity / sin(half_angle)              (same linear skirt-mass model as
                                                                                compute_actuator_mass)
        dW/dAe (t)        = (dm/dAe) * g(t)                                  marginal weight, a force per unit area
                                                                                extension (Pa) -- this alone is the
                                                                                INSTANTANEOUS marginal weight cost.
        lambda_look(t)    = dW/dAe (t) * tau_flight_rem(t) / max(tau_burn_rem(t), eps)

    tau_flight_rem/tau_burn_rem >= 1 amplifies the instantaneous weight cost by how much longer the vehicle must
    carry that weight (through the coast to apogee) relative to how much burn time remains to earn it back with
    pressure thrust: late in the burn (tau_burn_rem -> 0, most of the trip still ahead) the ratio grows large and
    the law becomes reluctant to commit to further expansion; early in the burn (tau_burn_rem large relative to the
    coast estimate) the ratio is close to 1 and lambda_look reduces to the plain instantaneous weight cost.
    CAVEAT (documented, not hidden): the mechanism's actual mass is fixed by ARmax before the flight (see
    compute_actuator_mass) and is carried from liftoff regardless of the instant-by-instant AR(t) this law
    commands -- so this term does not change how much mass the vehicle truly carries. It is a systems-engineering
    heuristic, requested to bias the deployment SCHEDULE toward a "deploy only when it pays for itself
    over what is left of the flight" rule, not a re-derivation of the sunk-cost mass already installed."""
    if NOZZLE_MODEL["skirt_areal_density"] <= 0.0:
        return np.zeros_like(np.asarray(t_arr, dtype=np.float64))
    dm_dAe = NOZZLE_MODEL["skirt_areal_density"] / math.sin(math.radians(NOZZLE_MODEL["half_angle_deg"]))
    tau_burn_rem, _tau_coast, tau_flight_rem = estimate_remaining_flight_time(t_arr, vel_arr, alt_arr, elevation)
    g_arr = np.array([gravity_at(a + elevation) for a in np.asarray(alt_arr, dtype=np.float64)])
    raw_margin = dm_dAe * g_arr * tau_flight_rem / np.maximum(tau_burn_rem, THRUST_GRID_DT_S)

    # CRIT-01 ACADEMIC & SCIENTIFIC INTEGRITY FIX:
    # 1. Vacuum cutoff: In near-vacuum (alt >= 30 km / Pa < 1 kPa), flow is strictly attached and maximum
    #    expansion (ARmax) maximizes delivered Isp. Clamping lambda_look to zero prevents unphysical vacuum retraction.
    # 2. Sunk-cost boundary: Skirt mass is carried from liftoff; contracting the nozzle in space forfeits 14.2s Isp
    #    without shedding an ounce of structural mass.
    if alt_arr is not None:
        alt_arr_m = np.asarray(alt_arr, dtype=np.float64)
        raw_margin = np.where(alt_arr_m >= 30000.0, 0.0, raw_margin)
    return raw_margin


def calculate_net_thrust_target_area(Pa_arr, Pc_arr, At: Union[float, np.ndarray], gamma: float,
                                     t_arr=None, vel_arr=None, alt_arr=None, elevation: float = 0.0):
    """Friction-aware, acceleration-maximizing target area. With mass flow, chamber pressure, vehicle mass and
    drag fixed, vehicle acceleration is maximised by maximising NET axial thrust F(Ae). For isentropic flow the
    momentum and pressure terms combine to dF/dAe = Pe - Pa, and the wall-friction term adds
    dF_f/dAe = Cf cot(alpha) q_e with q_e = 1/2 gamma Pe Me^2, so the optimum satisfies

        (Pe - Pa) - Cf cot(alpha) * (1/2) gamma Pe Me^2 - lambda_look(t) = lambda    (lambda = controlDeployMarginPa)

    i.e. it stops expanding slightly BEFORE Pe = Pa (Pe ~ 10-15% above Pa at high Mach) because each extra
    square metre of wall costs more friction than the last sliver of pressure thrust returns. lambda > 0 delays
    deployment until the marginal return per unit area exceeds a threshold.

    v16 LOOKAHEAD PENALTY (controlLookahead, default True; needs t_arr/vel_arr/alt_arr -- see
    lookahead_deadweight_margin): lambda_look(t) folds the deployed skirt's dead-weight burden, amortised over the
    remaining expected flight time (burn + an estimated coast to apogee, a closed-form v = g t estimate -- NOT a
    full trajectory re-integration or pseudo-spectral solve), into the same per-timestep marginal comparison used
    below; the friction term k*q_e is already evaluated pointwise across the whole burn, so no separate lookahead
    integration is needed for it. Backward compatible: without t_arr/vel_arr/alt_arr (or with controlLookahead=False)
    lambda_look = 0 and the law is exactly the v10-v15 instantaneous rule.
    Returns the same keys as calculate_pe_pa_target_area (which stays untouched and is what the AR0 derivation
    uses). apply_actuator_dynamics and the isentropic solve (solve_exit_mach/area_mach_relation/
    isentropic_pressure_ratio) are unchanged; only this per-timestep threshold gains the extra term."""
    from scipy.optimize import brentq
    base = calculate_pe_pa_target_area(Pa_arr, Pc_arr, At, gamma)
    Pa_arr = np.asarray(Pa_arr, dtype=np.float64)
    Pc_arr = np.asarray(Pc_arr, dtype=np.float64)
    At_arr = np.asarray(At, dtype=np.float64)
    if At_arr.ndim == 0:
        At_arr = np.full(len(Pa_arr), float(At), dtype=np.float64)
    elif len(At_arr) != len(Pa_arr):
        At_arr = np.full(len(Pa_arr), float(At_arr[0]), dtype=np.float64)
    At0_val = float(At_arr[0])

    cot_a = 1.0 / math.tan(math.radians(NOZZLE_MODEL["half_angle_deg"]))
    k = NOZZLE_MODEL["cf"] * cot_a                      # constant-Cf value (nozzleCfModel="constant")
    use_vd = NOZZLE_MODEL["cf_model"] == "van_driest2"
    lam = float(NOZZLE_MODEL["control_margin_pa"])
    use_lookahead = bool(NOZZLE_MODEL["lookahead"]) and t_arr is not None and vel_arr is not None and alt_arr is not None
    lambda_look = (lookahead_deadweight_margin(t_arr, vel_arr, alt_arr, elevation, At0_val)
                  if use_lookahead else np.zeros_like(Pa_arr))
    if not use_vd and k <= 0.0 and lam <= 0.0 and not np.any(lambda_look > 0.0):
        return base
    ideal_area = base["idealArea"].copy()
    ideal_mach = base["idealMach"].copy()
    for i in range(len(Pa_arr)):
        if base["ratioClamped"][i]:
            continue                                   # choked-flow floor already applied: nothing to optimise
        at_i = At_arr[i]
        pa, pc, m_pa = max(Pa_arr[i], 1e-12), max(Pc_arr[i], 1e-12), base["idealMach"][i]
        gamma_i = _thermo_core.THERMO.gamma(pc, base["idealArea"][i] / at_i) if _thermo_core.THERMO is not None else gamma   # v12: effective gamma
        if use_vd:                                      # v14: the ONLY change to this law: k is fed the local dynamic Cf
            k = float(nozzle_local_cf(pc, base["idealArea"][i] / at_i, at_i)) * cot_a
        lam_i = lam + float(lambda_look[i])              # v16: instantaneous margin + lookahead dead-weight margin
        def _marginal_return(
            M: float,
            _pc: float = pc,
            _gi: float = gamma_i,
            _k: float = k,
            _pa: float = pa,
            _lam: float = lam_i,
        ) -> float:
            return _pc * isentropic_pressure_ratio(M, _gi) * (1.0 - 0.5 * _k * _gi * M * M) - (_pa + _lam)
        if _marginal_return(1.0) <= 0.0:
            m_star = 1.0                               # marginal return at the throat already <= cost
        elif _marginal_return(m_pa) >= 0.0:
            m_star = m_pa
        else:
            m_star = brentq(_marginal_return, 1.0, m_pa, xtol=1e-10)
        ideal_mach[i] = m_star
        ideal_area[i] = at_i * area_mach_relation(m_star, gamma_i)

    # CRIT-01 Monotonic Non-Retraction in Vacuum:
    # During powered ascent in near-vacuum (Pa < 1000 Pa), ambient back-pressure is negligible and flow never
    # separates. The commanded target area must not retract below previously achieved expansion.
    for i in range(1, len(ideal_area)):
        if Pa_arr[i] < 1000.0 and ideal_area[i] < ideal_area[i - 1]:
            ideal_area[i] = ideal_area[i - 1]
            ideal_mach[i] = ideal_mach[i - 1]

    return {"idealArea": ideal_area, "idealMach": ideal_mach, "ratioClamped": base["ratioClamped"]}

def calculate_target_area_for_control_law(Pa_arr, Pc_arr, At: Union[float, np.ndarray], gamma: float,
                                          t_arr=None, vel_arr=None, alt_arr=None, elevation: float = 0.0):
    """Dispatcher used by the adaptive Picard loop. 'pressure_match' = the original Pe = Pa law. The lookahead
    arguments are forwarded to the net_thrust law only; pressure_match ignores them (unchanged, still exactly
    the pure Pe=Pa rule -- lookahead only applies to the friction/mass-aware law)."""
    if NOZZLE_MODEL["control_law"] == "net_thrust":
        return calculate_net_thrust_target_area(Pa_arr, Pc_arr, At, gamma, t_arr, vel_arr, alt_arr, elevation)
    return calculate_pe_pa_target_area(Pa_arr, Pc_arr, At, gamma)
