"""adaptive_nozzle.config.presets

Authoritative nozzle presets: Pe=Pa sliding-petal configuration, RL10B-2 single-master
synchronous belt drive, Rao TOP + radiative 3D C/C-ZrC closure, and NASA RL10 finger seals.
"""

import math
from typing import Dict, Any, Tuple, Optional, Union
import numpy as np

from adaptive_nozzle.config.constants import (
    BALL_SCREW_EFFICIENCY,
    BALL_SCREW_LEAD_M,
    CORE_VEHICLE_DRY_MASS_KG,
    G0,
    INTEGRATED_NORMAL_FORCE_PER_PETAL_N,
    NOZZLE_HALF_ANGLE_RAD,
    PROPELLANT_MASS_KG,
    P_DIFF_ROOT_CEA_PA,
    P_DIFF_TIP_AR75_PA,
    SLANT_STROKE_M,
    compute_detailed_bottom_up_mass,
)
from adaptive_nozzle.physics.internal_flow import (
    DYNAMIC_SEAL_DISCHARGE_COEFF,
    SEAM_COUNT_TOTAL,
    compute_compressible_seam_leakage,
)

# ==============================================================================
# Section 46: Optimized Sliding-Petal Pe = Pa Adaptive Nozzle Specification
# Lightweight C/SiC Composite Isogrid Petals & Precision Electromechanical Drivetrain
# ==============================================================================

DEFAULT_OPTIMIZED_PETAL_MASS_KG: float = 4.50           # Optimized C/SiC isogrid mechanism mass (kg)
DEFAULT_OPTIMIZED_GUIDE_RAIL_MU: float = 0.003          # Ceramic hybrid linear bearing friction coefficient
DEFAULT_OPTIMIZED_SEAL_FRICTION_N: float = 10.0         # Spring-energized CMC refractory seal sliding friction (N)
DEFAULT_OPTIMIZED_OVERLAP_FRICTION_N: float = 15.0      # Coated composite petal overlap sliding friction (N)
DEFAULT_OPTIMIZED_BALL_SCREW_LEAD_M: float = 0.020      # 20 mm/rev precision ground titanium ball screw
DEFAULT_OPTIMIZED_DRIVE_EFFICIENCY: float = 0.90        # High-efficiency preloaded ball nut & bearing drive
DEFAULT_OPTIMIZED_SERVO_TORQUE_NM: float = 45.0         # Usable continuous servo torque (N*m)
DEFAULT_OPTIMIZED_SERVO_POWER_W: float = 800.0          # Peak electrical servo power (W)


def get_optimized_sliding_petal_params(
    base_params: Optional[Dict[str, Any]] = None,
    actuator_mass_kg: Optional[float] = DEFAULT_OPTIMIZED_PETAL_MASS_KG,
    control_law: str = "pressure_match",
    guide_rail_mu: float = DEFAULT_OPTIMIZED_GUIDE_RAIL_MU,
    servo_lead_m: float = DEFAULT_OPTIMIZED_BALL_SCREW_LEAD_M,
    servo_torque_nm: float = DEFAULT_OPTIMIZED_SERVO_TORQUE_NM,
    servo_power_w: float = DEFAULT_OPTIMIZED_SERVO_POWER_W,
    sync_drive_architecture: str = "distributed_three_motor",
) -> Dict[str, Any]:
    """
    Generates configuration parameters for the optimized sliding-petal Pe = Pa adaptive nozzle.

    Features:
    - Strictly maintains the sliding-petal geometry with 3 expanding petals.
    - Control law: 'pressure_match' (tracks Pe = Pa continuously).
    - Advanced lightweight Carbon/Silicon-Carbide (C/SiC) composite isogrid petals (mechanismMassTier = 'optimized_composite').
    - Mechanism mass optimized to ~4.50 kg (or 4.320 kg bottom-up with RL10B-2 single-master belt).
    - Precision high-efficiency ball screws with optimized lead (20 mm/rev) and ceramic hybrid bearings.
    - Zero hot-gas blow-by with refractory spring-energized CMC seals.
    - High-power frameless 48V BLDC actuator motors providing abundant force/torque margins (SF >= 2.0).
    """
    p = dict(base_params) if base_params is not None else {}
    p["controlLaw"] = str(control_law)
    p["drivetrainModel"] = "linear_ball_screw"
    p["useCorrectedActuatorDynamics"] = True
    p["mechanismMassTier"] = "optimized_composite"
    p["syncDriveArchitecture"] = str(sync_drive_architecture)
    p["actuatorMass"] = float(actuator_mass_kg) if actuator_mass_kg is not None else None
    p["guideRailFrictionCoeff"] = float(guide_rail_mu)
    p["sealFrictionN"] = float(DEFAULT_OPTIMIZED_SEAL_FRICTION_N)
    p["overlapFrictionN"] = float(DEFAULT_OPTIMIZED_OVERLAP_FRICTION_N)
    p["servoLeadMPerRev"] = float(servo_lead_m)
    p["linkageEfficiency"] = float(DEFAULT_OPTIMIZED_DRIVE_EFFICIENCY)
    p["linkageReductionRatio"] = 1.0
    p["servoSpeedRpm"] = 300.0
    p["actuatorMaxSpeedRpm"] = 300.0
    p["servoTorqueNm"] = float(servo_torque_nm)
    p["actuatorUsableTorqueNm"] = float(servo_torque_nm)
    p["actuatorRatedTorqueNm"] = float(servo_torque_nm)
    p["servoPowerW"] = float(servo_power_w)
    p["actuatorPowerW"] = float(servo_power_w)
    p["actuatorLoadSafetyFactor"] = 2.0
    p["skirtMaterialTemperatureLimitK"] = 2200.0  # C/SiC refractory limit
    p["insertAllowableStressPa"] = 350.0e6       # High-strength composite yield
    return p


# ==============================================================================
# Section 47: RL10B-2 Single-Master Actuator & Synchronous Kevlar Belt Drive
# Certified Heritage: Pratt & Whitney / NASA / AIAA RL10B-2 CCNE Deployment System
# (3 equally-spaced ball screws synchronized by 1 master motor + Kevlar cogged belt)
# ==============================================================================

SYNC_DRIVE_LEGACY: str = "distributed_three_motor"
SYNC_DRIVE_RL10B2: str = "rl10b2_master_belt"
DEFAULT_SYNC_DRIVE_ARCHITECTURE: str = SYNC_DRIVE_LEGACY

RL10B2_MASTER_MOTOR_COUNT: int = 1
RL10B2_BALL_SCREW_COUNT: int = 3
RL10B2_BELT_PULLEY_RADIUS_M: float = 0.025       # 50 mm PD lightened Ti/Al-Li synchronous timing pulleys
RL10B2_BELT_SPAN_RADIUS_M: float = 0.155         # Nozzle shroud pitch radius (3 screws @ 120 deg)
RL10B2_KEVLAR_BELT_EA_N: float = 85_000.0        # Tensile modulus * cord area of 15 mm Kevlar HTD belt
RL10B2_BELT_BREAKING_STRENGTH_N: float = 7_500.0 # Ultimate tensile breaking load (Gates Poly Chain / Kevlar HTD)
RL10B2_BELT_TOOTH_SHEAR_CAP_N: float = 3_200.0   # Allowable tooth shear force over pulley arc of engagement
RL10B2_BELT_EFFICIENCY: float = 0.985            # Cogged synchronous belt efficiency (zero slip)
RL10B2_PULLEY_INERTIA_KG_M2: float = 1.2e-5      # Reflected inertia per synchronous drive pulley
RL10B2_MASTER_BRAKE_HOLDING_TORQUE_NM: float = 4.50  # Single master brake holding all 3 coupled screws (> 2x 22.8g shock)
RL10B2_BRAKE_MIN_SAFETY_FACTOR: float = 2.0


def evaluate_rl10b2_synchronous_belt_mechanics(
    normal_force_per_petal_N: float = INTEGRATED_NORMAL_FORCE_PER_PETAL_N,
    delta_friction_coeff: float = 0.15,
    nominal_axial_force_per_screw_N: float = 120.0,
    petal_mass_kg: float = 1.305,
    screw_lead_m: float = BALL_SCREW_LEAD_M,
    screw_efficiency: float = BALL_SCREW_EFFICIENCY,
    belt_efficiency: float = RL10B2_BELT_EFFICIENCY,
    pulley_pitch_radius_m: float = RL10B2_BELT_PULLEY_RADIUS_M,
    ring_radius_m: float = RL10B2_BELT_SPAN_RADIUS_M,
    belt_EA_N: float = RL10B2_KEVLAR_BELT_EA_N,
    belt_breaking_strength_N: float = RL10B2_BELT_BREAKING_STRENGTH_N,
    belt_tooth_shear_cap_N: float = RL10B2_BELT_TOOTH_SHEAR_CAP_N,
    master_brake_holding_torque_Nm: float = RL10B2_MASTER_BRAKE_HOLDING_TORQUE_NM,
    max_allowable_skew_m: float = 0.00020,
    safety_factor: float = 2.0,
) -> Dict[str, Any]:
    """Analyze the RL10B-2 single-master actuator & Kevlar synchronous cogged belt system.

    Mechanics:
    1. A single master BLDC motor drives three equally-spaced ball screws via a synchronous
       Kevlar-reinforced polyurethane cogged belt, eliminating slave motors/gearboxes/brakes
       and removing inter-motor electronic timing jitter (delta_control = 0.0 m).
    2. Differential friction delta_F = delta_mu * F_N creates differential screw torque
       delta_tau, reacted as differential belt span tension delta_T_belt = delta_tau / (eta_b * r_p).
    3. Belt stretch along span L_span = 2*pi*R/3 creates screw angle lag delta_theta = dL / r_p,
       which converts through screw lead into linear petal skew delta_skew = delta_theta * lead / (2*pi).
    4. Single master holding brake reacts all 3 screws' back-drive torque summed through the belt.
    """
    r_p = max(float(pulley_pitch_radius_m), 1e-6)
    ea = max(float(belt_EA_N), 1.0)
    l_span = (2.0 * math.pi / 3.0) * float(ring_radius_m)

    # 1. Total combined driving load at the single master drive pulley
    total_axial_force_raw_n = 3.0 * max(float(nominal_axial_force_per_screw_N), 0.0)
    total_axial_force_design_n = total_axial_force_raw_n * float(safety_factor)
    single_screw_torque_design_nm = (
        (max(float(nominal_axial_force_per_screw_N), 0.0) * float(safety_factor) * float(screw_lead_m))
        / (2.0 * math.pi * max(float(screw_efficiency), 1e-6))
    )
    master_belt_torque_design_nm = (3.0 * single_screw_torque_design_nm) / max(float(belt_efficiency), 1e-6)

    # 2. Differential friction loading & Kevlar belt stretch skew
    delta_f_friction_n = float(delta_friction_coeff) * float(normal_force_per_petal_N)
    delta_tau_screw_nm = (delta_f_friction_n * float(screw_lead_m)) / (2.0 * math.pi * max(float(screw_efficiency), 1e-6))
    delta_t_belt_n = delta_tau_screw_nm / (max(float(belt_efficiency), 1e-6) * r_p)

    # Peak tight-side belt tension = nominal drive tension + differential anti-racking tension
    nominal_belt_drive_tension_n = (2.0 * single_screw_torque_design_nm) / r_p
    peak_belt_tension_n = nominal_belt_drive_tension_n + delta_t_belt_n

    # Elastic cord elongation over span L_span -> angular lag -> linear stroke skew
    delta_l_belt_m = (delta_t_belt_n * l_span) / ea
    delta_theta_rad = delta_l_belt_m / r_p
    delta_skew_m = delta_theta_rad * (float(screw_lead_m) / (2.0 * math.pi))
    delta_seam_gap_m = delta_skew_m * math.sin(NOZZLE_HALF_ANGLE_RAD)

    sf_belt_tensile = float(belt_breaking_strength_N) / max(peak_belt_tension_n, 1e-6)
    sf_belt_tooth_shear = float(belt_tooth_shear_cap_N) / max(peak_belt_tension_n, 1e-6)
    sf_sync = float(max_allowable_skew_m) / max(delta_skew_m, 1e-9)

    # 3. Single master holding brake reacting all 3 screws under 14.3g steady & 22.8g shock
    cos_a = math.cos(NOZZLE_HALF_ANGLE_RAD)
    f_inert_steady_total = 3.0 * float(petal_mass_kg) * (14.3 * G0 * cos_a)
    f_inert_shock_total = 3.0 * float(petal_mass_kg) * (22.8 * G0 * cos_a)
    t_back_steady_total_nm = (
        (f_inert_steady_total * float(screw_lead_m) * float(screw_efficiency))
        / (2.0 * math.pi)
    ) * float(belt_efficiency)
    t_back_shock_total_nm = (
        (f_inert_shock_total * float(screw_lead_m) * float(screw_efficiency))
        / (2.0 * math.pi)
    ) * float(belt_efficiency)

    sf_brake_steady = float(master_brake_holding_torque_Nm) / max(t_back_steady_total_nm, 1e-9)
    sf_brake_shock = float(master_brake_holding_torque_Nm) / max(t_back_shock_total_nm, 1e-9)

    passed = (
        delta_skew_m <= float(max_allowable_skew_m)
        and sf_sync >= RL10B2_BRAKE_MIN_SAFETY_FACTOR
        and sf_belt_tensile >= RL10B2_BRAKE_MIN_SAFETY_FACTOR
        and sf_belt_tooth_shear >= RL10B2_BRAKE_MIN_SAFETY_FACTOR
        and sf_brake_steady >= RL10B2_BRAKE_MIN_SAFETY_FACTOR
        and sf_brake_shock >= RL10B2_BRAKE_MIN_SAFETY_FACTOR
    )

    return {
        "architecture": SYNC_DRIVE_RL10B2,
        "heritage": "Pratt & Whitney / SEP RL10B-2 CCNE Single-Master Belt Drive",
        "master_motor_count": RL10B2_MASTER_MOTOR_COUNT,
        "driven_ball_screw_count": RL10B2_BALL_SCREW_COUNT,
        "electronic_timing_jitter_skew_m": 0.0,
        "differential_friction_load_N": delta_f_friction_n,
        "differential_belt_tension_N": delta_t_belt_n,
        "peak_belt_tension_N": peak_belt_tension_n,
        "belt_breaking_strength_N": float(belt_breaking_strength_N),
        "belt_tensile_safety_factor": sf_belt_tensile,
        "belt_tooth_shear_safety_factor": sf_belt_tooth_shear,
        "belt_stretch_mm": delta_l_belt_m * 1000.0,
        "petal_skew_mm": delta_skew_m * 1000.0,
        "induced_seam_gap_um": delta_seam_gap_m * 1e6,
        "allowable_skew_mm": float(max_allowable_skew_m) * 1000.0,
        "SF_synchronization": sf_sync,
        "master_drive_torque_design_Nm": master_belt_torque_design_nm,
        "backdrive_torque_steady_3screws_Nm": t_back_steady_total_nm,
        "backdrive_torque_shock_3screws_Nm": t_back_shock_total_nm,
        "master_brake_holding_torque_Nm": float(master_brake_holding_torque_Nm),
        "brake_steady_safety_factor": sf_brake_steady,
        "brake_shock_safety_factor": sf_brake_shock,
        "verdict": "PASS" if passed else "FAIL",
    }


def get_rl10b2_master_belt_params(
    base_params: Optional[Dict[str, Any]] = None,
    mass_tier: str = "optimized_composite",
    use_bottom_up_mass: bool = True,
) -> Dict[str, Any]:
    """Configure an adaptive nozzle parameter dict for the RL10B-2 single-master belt drive."""
    p = get_optimized_sliding_petal_params(
        base_params=base_params,
        actuator_mass_kg=None if use_bottom_up_mass else compute_detailed_bottom_up_mass(mass_tier, SYNC_DRIVE_RL10B2)["total_mechanism_mass_kg"],
        sync_drive_architecture=SYNC_DRIVE_RL10B2,
    )
    p["mechanismMassTier"] = str(mass_tier)
    p["syncDriveArchitecture"] = SYNC_DRIVE_RL10B2
    p["beltDriveEfficiency"] = RL10B2_BELT_EFFICIENCY
    p["beltPulleyPitchRadiusM"] = RL10B2_BELT_PULLEY_RADIUS_M
    p["beltEA_N"] = RL10B2_KEVLAR_BELT_EA_N
    p["brakeHoldingTorqueNm"] = RL10B2_MASTER_BRAKE_HOLDING_TORQUE_NM
    return p


# ==============================================================================
# Section 48: Parabolic Rao Bell Contouring & Radiative 3D C/C-SiC Thermal Closure
# Certified Heritage: Rao (1958) / NASA SP-8120 TOP Contour & NASA SP-8039
# Structural 3D Carbon-Carbon (C/C-ZrC/SiC) + Pyrogel 2250 Standoff Thermal Closure
# ==============================================================================

RADIATIVE_CC_DENSITY_KG_M3: float = 1850.0             # 3D Carbon-Carbon density (NASA SP-8039)
RADIATIVE_CC_ALLOWABLE_TEMP_K: float = 2950.0          # Structural C/C-ZrC reducing-exhaust rating (K)
RADIATIVE_CC_WALL_THICKNESS_M: float = 0.0022          # Thin-gauge 2.2 mm radiative C/C shell (~4.07 kg/m^2)
RADIATIVE_CC_EXTERNAL_EMISSIVITY: float = 0.85         # Surface emissivity radiating to space
PYROGEL_STANDOFF_THICKNESS_M: float = 0.0030           # 3.0 mm Pyrogel 2250 ceramic rail standoff pad
TI_RAIL_BONDLINE_ALLOWABLE_TEMP_K: float = 550.0       # Conservative thermal cap for Ti rail lugs / retainers
DEFAULT_OPTIMIZED_SKIRT_AREAL_DENSITY_KG_M2: float = 8.00  # 1.480 kg (petals + stiffeners + TPS) / 0.185 m^2
DEFAULT_VARIABLE_WALL_TEMP_LIMIT_K: float = 2550.0     # Hot radiative wall limit in Van Driest II friction solver


def get_rao_radiative_thermal_params(
    base_params: Optional[Dict[str, Any]] = None,
    enable_internal_radiation: bool = True,
    wall_temp_limit_k: float = DEFAULT_VARIABLE_WALL_TEMP_LIMIT_K,
) -> Dict[str, Any]:
    """Configure Improvement #2 on top of RL10B-2 single-master sliding-petal baseline:

    - Symmetric 80% Rao TOP parabolic bell contour (fixed & adaptive petals, lambda=0.9920).
    - Variable hot-wall temperature Van Driest II + Jones-Launder favorable pressure gradient BL physics.
    - Mass-consistent radiative 3D C/C-ZrC composite TPS (8.00 kg/m^2, 0.230 kg TPS within 4.320 kg budget).
    """
    p = get_rl10b2_master_belt_params(base_params=base_params)
    p["fixedContourType"] = "rao_parabolic"
    p["adaptiveContourType"] = "rao_parabolic"
    p["enableVariableWallTemp"] = True
    p["wallTempAblationLimitK"] = float(wall_temp_limit_k)
    p["enablePressureGradientCorrection"] = True
    p["enableInternalParticleRadiation"] = bool(enable_internal_radiation)
    p["thermalProtectionMode"] = "radiative_cc_composite"
    p["skirtArealDensity"] = DEFAULT_OPTIMIZED_SKIRT_AREAL_DENSITY_KG_M2
    p["skirtMaterialTemperatureLimitK"] = RADIATIVE_CC_ALLOWABLE_TEMP_K
    p["radiativeShellThicknessM"] = RADIATIVE_CC_WALL_THICKNESS_M
    p["pyrogelStandoffThicknessM"] = PYROGEL_STANDOFF_THICKNESS_M
    return p


# ==============================================================================
# Section 49: Propulsive/Aerodynamic Full-Fidelity Closure & NASA RL10 Finger Seals
# Certified Heritage:
#   - NASA/TM-2003-212388 & NASA SP-8076: Staggered Double Finger Seals + Autogenous
#     Al2O3 particulate filtration along deployable CMC/refractory nozzle joints
#   - NASA SP-8061 / Hoerner Ch. 10: Powered plume base-bleed vs unpowered coast
#     geometric annular base drag separation
#   - NASA TN D-1111 & Hermsen AFAL-TR-87-038: Turbulent BL displacement & dynamic
#     condensed-phase Al2O3 particle velocity lag
#   - NASA SP-8039: High-solids AP/Al/HTPB energetics & composite motor-case mass trades
# ==============================================================================

RL10_DOUBLE_FINGER_SEAL_ARCHITECTURE: str = "rl10_double_finger"
RL10_DOUBLE_FINGER_SEAL_GAP_M: float = 0.035e-3          # 35 um 3-sigma hot gap (spring-energized C-SiC/Inconel X-750)
RL10_DOUBLE_FINGER_DISCHARGE_COEFF: float = 0.42         # Dual-stage labyrinth Cd (two series throttlings)
RL10_DOUBLE_FINGER_ALLOWABLE_LEAK_FRACTION: float = 0.0010

HIGH_SOLIDS_PROPELLANT_CARD: str = """
 name NH4CLO4(I)   wt%=70.0
 name AL(cr)   wt%=18.0
 name R-45(HTPB FROM_RPL_DATA) C 7.3165 H 10.3360 O 0.1063    wt%=12.00
 h,cal= 1200.0 t(k)=298.15 rho=0.9220
"""
LIGHTWEIGHT_COMPOSITE_CORE_DRY_MASS_KG: float = 52.0     # Carbon-epoxy filament-wound case trade mass (kg)


def compute_rl10_double_finger_seal_leakage(
    stroke_m: float = SLANT_STROKE_M,
    p_root_Pa: float = P_DIFF_ROOT_CEA_PA,
    p_tip_Pa: float = P_DIFF_TIP_AR75_PA,
    p_ambient_Pa: float = 15000.0,
    Ts_root_K: float = 1540.0,
    Ts_tip_K: float = 1030.0,
    gamma: float = 1.135,
    gas_const: float = 313.0,
    mdot_motor_kg_s: float = 5.13,
    seal_gap_m: float = RL10_DOUBLE_FINGER_SEAL_GAP_M,
    Cd_dual_stage: float = RL10_DOUBLE_FINGER_DISCHARGE_COEFF,
    seam_count: int = SEAM_COUNT_TOTAL,
) -> Dict[str, Any]:
    """Evaluate compressible seam leakage for NASA RL10-heritage dual-stage finger seals."""
    res = compute_compressible_seam_leakage(
        stroke_m=stroke_m,
        p_root_Pa=p_root_Pa,
        p_tip_Pa=p_tip_Pa,
        p_ambient_Pa=p_ambient_Pa,
        Ts_root_K=Ts_root_K,
        Ts_tip_K=Ts_tip_K,
        gamma=gamma,
        gas_const=gas_const,
        mdot_motor_kg_s=mdot_motor_kg_s,
        seal_gap_m=seal_gap_m,
        Cd=Cd_dual_stage,
        seam_count=seam_count,
    )
    res["seal_architecture"] = RL10_DOUBLE_FINGER_SEAL_ARCHITECTURE
    res["discharge_coeff"] = float(Cd_dual_stage)
    res["single_slot_reference_cd"] = float(DYNAMIC_SEAL_DISCHARGE_COEFF)
    res["throttling_reduction_factor"] = float(Cd_dual_stage) / max(float(DYNAMIC_SEAL_DISCHARGE_COEFF), 1e-9)
    return res


def evaluate_propulsive_aero_trade_space(
    core_dry_mass_kg: float = CORE_VEHICLE_DRY_MASS_KG,
    lightweight_core_dry_mass_kg: float = LIGHTWEIGHT_COMPOSITE_CORE_DRY_MASS_KG,
    propellant_mass_kg: float = PROPELLANT_MASS_KG,
    mech_mass_kg: float = 4.320,
    isp_fixed_eff_s: float = 299.5,
    isp_adapt_eff_s: float = 312.5,
) -> Dict[str, Any]:
    """Compute exact Tsiolkovsky ideal delta-V comparisons across propellant & core-mass tiers."""
    def _dv(m_dry: float, isp_s: float) -> float:
        m0 = m_dry + propellant_mass_kg
        return isp_s * G0 * math.log(m0 / max(m_dry, 1e-6))

    dv_base_fx = _dv(core_dry_mass_kg, isp_fixed_eff_s)
    dv_base_ad = _dv(core_dry_mass_kg + mech_mass_kg, isp_adapt_eff_s)
    dv_lw_fx = _dv(lightweight_core_dry_mass_kg, isp_fixed_eff_s)
    dv_lw_ad = _dv(lightweight_core_dry_mass_kg + mech_mass_kg, isp_adapt_eff_s)
    return {
        "baseline_core_dry_kg": float(core_dry_mass_kg),
        "lightweight_core_dry_kg": float(lightweight_core_dry_mass_kg),
        "mechanism_mass_kg": float(mech_mass_kg),
        "delta_v_baseline_fixed_m_s": dv_base_fx,
        "delta_v_baseline_adaptive_m_s": dv_base_ad,
        "delta_v_gain_baseline_m_s": dv_base_ad - dv_base_fx,
        "delta_v_lightweight_fixed_m_s": dv_lw_fx,
        "delta_v_lightweight_adaptive_m_s": dv_lw_ad,
        "delta_v_gain_lightweight_m_s": dv_lw_ad - dv_lw_fx,
        "lightweight_core_adaptive_bonus_m_s": dv_lw_ad - dv_base_ad,
    }


def get_propulsive_aero_upgrade_params(
    base_params: Optional[Dict[str, Any]] = None,
    use_rl10_double_finger_seals: bool = True,
    enable_base_drag_split: bool = True,
    enable_two_phase_and_bl: bool = True,
    use_high_solids_propellant: bool = False,
    core_dry_mass_kg: Optional[float] = None,
) -> Dict[str, Any]:
    """Configure Improvement #4 full-fidelity propulsive, sealing, and aerodynamic closure:

    - Powered vs unpowered coast base-drag separation (NASA SP-8061 / Hoerner Eq. 10-22).
    - NASA RL10-heritage dual-stage staggered finger seals (applySealLeakage=True, Cd=0.42, 35 um gap).
    - Symmetric BL displacement (NASA TN D-1111), dynamic Hermsen two-phase particle lag
      (AFAL-TR-87-038), and Schmucker separation side loads.
    """
    p = get_rao_radiative_thermal_params(base_params=base_params)
    p["coupleBaseDragRelief"] = bool(enable_base_drag_split)
    p["enablePlumeBaseBleed"] = bool(enable_base_drag_split)
    p["splitPoweredCoastDrag"] = bool(enable_base_drag_split)
    if use_rl10_double_finger_seals:
        p["applySealLeakage"] = True
        p["sealArchitecture"] = RL10_DOUBLE_FINGER_SEAL_ARCHITECTURE
        p["sealGapM"] = RL10_DOUBLE_FINGER_SEAL_GAP_M
        p["sealDischargeCoeff"] = RL10_DOUBLE_FINGER_DISCHARGE_COEFF
        p["seamCount"] = SEAM_COUNT_TOTAL
    if enable_two_phase_and_bl:
        p["enableBoundaryLayerDisplacement"] = True
        p["applyTwoPhaseLoss"] = True
        p["enableDynamicTwoPhase"] = True
        p["enableSeparationSideLoads"] = True
        p["gravityModel"] = "inverse_square"
    if use_high_solids_propellant:
        p["thermoPropellantCard"] = HIGH_SOLIDS_PROPELLANT_CARD
    if core_dry_mass_kg is not None:
        p["dryMass"] = float(core_dry_mass_kg)
    return p



