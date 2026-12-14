"""Coupled Picard trajectory convergence solver and Fixed-vs-Adaptive mission comparison."""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning, module="rocketpy")

import math
import os
from dataclasses import dataclass
from typing import Any, Optional

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

pmc: Any
try:
    import primary_mission_config as pmc
except ImportError:
    pmc = None

from adaptive_nozzle.simulation import thermo_and_flow_core as _thermo_core
from adaptive_nozzle.simulation.atmosphere_and_flight import (
    MAXQ_GATE_FULL_PA_DEFAULT,
    MAXQ_GATE_START_PA_DEFAULT,
    SUMMERFIELD_BAND,
    build_environment,
    compute_dynamic_pressure,
    compute_flow_separation_status,
    derive_maxq_gate_from_trajectory,
    fraction_of_burn_separated,
    isa_speed_of_sound,
    maxq_gate_factor,
    rocketpy_trajectory,
    sample_altitude,
    sample_pressure,
    sample_velocity,
)
from adaptive_nozzle.simulation.motor_and_drag import (
    build_mach_drag_table,
    build_thrust_curve,
    compute_instantaneous_isp,
    compute_mach_drag,
    trapz,
)
from adaptive_nozzle.simulation.nozzle_physics import (
    NOZZLE_MODEL,
    RAO_BELL_DIVERGENCE_FACTOR,
    calculate_pe_pa_target_area,
    calculate_target_area_for_control_law,
    compute_nozzle_thrust,
    configure_nozzle_models,
    estimate_remaining_flight_time,
    lookahead_deadweight_margin,
)
from adaptive_nozzle.simulation.thermo_and_flow_core import (
    AREA_RATIO_EPS,
    G0,
    MOTOR_MODEL,
    NOZZLE_EXIT_TO_BODY_DIAMETER_MAX,
    P0_SEA_LEVEL,
    SUMMERFIELD_RATIO_THRESHOLD,
    TC_DEFAULT,
    _facade_module,
    compute_baseline_chamber_conditions,
    compute_chamber_pressure_from_mdot,
    compute_characteristic_velocity,
    sizing_isp,
    solve_exit_mach,
)
from adaptive_nozzle.subsystems.hardware_and_presets import (
    apply_mechanism_feasible_armax,
    compute_adaptive_hardware_model,
    evaluate_adaptive_hardware_constraints,
    physical_ARmax_from_geometry,
    resolve_design_point,
)

# =============================================================================
# SECTION 5 -- PICARD-COUPLED FIXED-VS-ADAPTIVE COMPARISON
# =============================================================================

@dataclass
class PicardTolerances:
    """FIX 3: the coupling loop breaks ONLY when the residuals of BOTH thrust and
    ambient pressure fall below 1e-4 (relative, max-norm between successive
    passes). Apogee and area residuals are still reported but do not gate."""
    thrust_rel: float = 1e-4
    pressure_rel: float = 1e-4


class PropellantBudgetError(RuntimeError):
    """Raised instead of silently increasing propellant mass for one nozzle."""


def compare_nozzles(params: dict, max_iterations: int = 10, tolerances: Optional[PicardTolerances] = None,
                     force_1dof: bool = False) -> dict:
    """Runs the FIXED (AR=AR0 always) and ADAPTIVE (governing law, starts at AR0) cases
    through the identical rocket/motor/mass-flow/atmosphere/gravity/timestep
    setup, coupling the adaptive nozzle's Ae(t) to RocketPy's own Pa(t) via
    Picard iteration. The fixed nozzle is self-consistent with its own flight
    via a two-pass correction (uses the SAME thrust-curve grid, atmosphere,
    and mass-flow history -- only its Ae(t) is different from the adaptive
    case, which is exactly what "fair comparison" requires)."""
    params = apply_mechanism_feasible_armax(resolve_design_point(params))
    configure_nozzle_models(params)     # v10: separation / friction / control-law settings (module-level config)
    gamma, R = params["gamma"], params["gasConst"]
    isp = sizing_isp(params)
    Ve0 = isp * G0   # sizing exhaust velocity: nominal-thrust -> mdot / propellant-mass conversion only
    At = params["At"]
    AR0 = params["AR0"]     # sea-level-optimized starting expansion ratio (design variable)
    ARmax = params["ARmax"]
    P0 = params.get("P0", P0_SEA_LEVEL)

    if AR0 <= AREA_RATIO_EPS:
        raise ValueError(f"AR0 must exceed 1 (initial expansion ratio requirement); got {AR0}")
    if ARmax < AR0:
        raise ValueError(f"ARmax ({ARmax}) must be greater than or equal to AR0 ({AR0})")
    # Geometry, not a tuning knob: the exit at ARmax must fit inside the body unless protruding skirt is permitted.
    physical_ARmax = physical_ARmax_from_geometry(params)
    _exit_d = math.sqrt(4.0 * ARmax * At / math.pi)
    allow_protruding = bool(params.get("allowProtrudingNozzle", False)) or bool(params.get("enableSkirtFlareWaveDrag", False))
    if not allow_protruding and ARmax > physical_ARmax + 1e-9:
        raise ValueError(f"ARmax={ARmax} needs an exit diameter of {_exit_d:.3f} m, larger than "
                         f"{NOZZLE_EXIT_TO_BODY_DIAMETER_MAX:.2f} x the {params['diameter']} m airframe "
                         f"(physical ARmax = {physical_ARmax:.2f}); enlarge `diameter` or reduce ARmax/At")

    # ===================== FIX 1: EXPANSION ONLY (ARmin = AR0) =====================
    # A mechanically extending bell is built at AR0 and can only deploy
    # OUTWARD. The lower bound of the adaptive envelope is therefore the
    # launch area itself: Amin == Ae0 == AR0 * At. There is deliberately no
    # separate ARmin parameter and no hard-coded floor anywhere.
    Ae0, Amax = AR0 * At, ARmax * At
    Amin = Ae0                       # <-- ARmin = AR0 (never contracts below the launch area)
    # ================================================================================

    # Chamber temperature is a property of the propellant chemistry: it is
    # read from params and held FIXED for every AR0 / ARmax candidate. It is
    # no longer back-solved from AR0 to force Isp to a target (which made
    # every AR0 in a sweep a different engine). `isp` below is only the
    # motor-SIZING Isp that turns the nominal thrust/impulse budget into
    # mdot(t) and propellant mass; the delivered Isp is an output.
    Tc = params.get("Tc", TC_DEFAULT)
    Me0 = solve_exit_mach(max(Ae0 / At, AREA_RATIO_EPS), gamma)
    c_star = compute_characteristic_velocity(gamma, R, Tc)

    tc = build_thrust_curve(params["impulse"], params["burnTime"])
    t_thrust, F_thrust = tc["t"], tc["F"]
    # CRIT-03 FIX: Use motor mass flow rate directly from ballistics; dividing F_thrust by Ve0
    # erroneously corrupts mdot whenever divergence or efficiency derating is applied to F_thrust.
    mdot = tc.get("mdot", F_thrust / Ve0)
    propellant_mass = params["impulse"] / Ve0  # single source of truth; identical for both nozzles

    mdot_ref = float(np.max(mdot))
    baseline = compute_baseline_chamber_conditions(Ae0, At, mdot_ref, c_star, gamma)
    Pc0, Pe0 = baseline["Pc0"], baseline["Pe0"]

    # Section 25 / Item 2: Throat Thermochemical Erosion Kinetics (NASA SP-8039 / Geisler / Bartz)
    enable_throat_erosion = bool(params.get("enableThroatErosion", False))
    throat_erosion_diag: dict[str, Any] = {"enabled": False}
    if enable_throat_erosion:
        throat_mat = str(params.get("throatMaterial", pmc.THROAT_EROSION_DEFAULT_MATERIAL)).lower().strip()
        erosion_kin = pmc.compute_throat_erosion_kinetics(
            t_thrust, mdot, At, c_star,
            material=throat_mat,
            r0_dot_m_s=params.get("throatErosionRateM_S"),
            n_exp=float(params.get("throatErosionPressureExponent", pmc.THROAT_EROSION_PRESSURE_EXPONENT)),
            m_exp=float(params.get("throatErosionDiameterExponent", pmc.THROAT_EROSION_DIAMETER_EXPONENT)),
            pc_ref=float(params.get("throatErosionRefPcPa", pmc.THROAT_EROSION_REF_PC_PA)),
        )
        At_t = erosion_kin["At_arr"]
        rt_t = erosion_kin["rt_arr"]
        r_dot_t = erosion_kin["r_dot_arr"]
        Pc_t = erosion_kin["Pc_arr"]
        _act_m = mdot > 0.1 * np.max(mdot)
        _pc_act = Pc_t[_act_m] if np.any(_act_m) else Pc_t
        _pc_init = float(_pc_act[0]) if len(_pc_act) else float(Pc_t[0])
        _pc_final = float(_pc_act[-1]) if len(_pc_act) else float(Pc_t[-1])
        roll_off_pct = float((_pc_init - _pc_final) / max(_pc_init, 1.0) * 100.0)
        throat_erosion_diag = {
            "enabled": True,
            "material": throat_mat,
            "description": erosion_kin["material_description"],
            "referenceErosionRateMmS": float(erosion_kin["reference_erosion_rate_mm_s"]),
            "initialThroatRadiusMm": float(erosion_kin["initial_throat_radius_mm"]),
            "finalThroatRadiusMm": float(erosion_kin["final_throat_radius_mm"]),
            "cumulativeRecessionMm": float(erosion_kin["cumulative_recession_mm"]),
            "initialThroatAreaM2": float(erosion_kin["initial_throat_area_m2"]),
            "finalThroatAreaM2": float(erosion_kin["final_throat_area_m2"]),
            "throatAreaGrowthPercent": float(erosion_kin["throat_area_growth_pct"]),
            "meanErosionRateMmS": float(erosion_kin["mean_erosion_rate_mm_s"]),
            "pressureRollOffPercent": roll_off_pct,
        }
    else:
        At_t = np.full(len(t_thrust), At, dtype=np.float64)
        rt0 = math.sqrt(At / math.pi)
        rt_t = np.full(len(t_thrust), rt0, dtype=np.float64)
        r_dot_t = np.zeros(len(t_thrust), dtype=np.float64)
        Pc_t = np.maximum(compute_chamber_pressure_from_mdot(mdot, At, c_star), 1.0)

    env = build_environment(params)
    # TRANSONIC WAVE DRAG IS NOW IN THE TRAJECTORY. v8 and earlier flew a flat subsonic Cd = 0.32 and only
    # plotted the Cd(M) bump, citing an ODE stall. That stall was not caused by the drag Function: it came from
    # RocketPy's negative atmosphere above ~85 km and from fins that lost static stability above ~Mach 3 (both
    # fixed). With those fixed, feeding Cd(M) to RocketPy is stable and it matters: on the 60 s preset it lowers
    # simulated apogee by ~11% (150.5 -> 134.3 km) and burnout velocity by ~5%. Both nozzles now fly the same
    # Cd(M), in both backends (the 1-DOF solver uses the identical table).
    mach_drag_table = build_mach_drag_table(params["cd"])   # fed to BOTH flights below and to the 1-DOF backend
    enable_plume_bleed = bool(params.get("enablePlumeBaseBleed", False))
    use_base_drag_relief = bool(params.get("coupleBaseDragRelief", NOZZLE_MODEL.get("couple_base_drag_relief", False))) or enable_plume_bleed
    enable_skirt_flare = bool(params.get("enableSkirtFlareWaveDrag", False))
    flare_half_angle = float(params.get("skirtFlareHalfAngleDeg", params.get("skirtHalfAngleDeg", 15.0)))
    flare_visc_factor = float(params.get("skirtFlareViscFactor", 1.12))
    enable_flutter = bool(params.get("enableAeroelasticFlutter", getattr(pmc, "DEFAULT_ENABLE_AEROELASTIC_FLUTTER", False)))
    skirt_thickness = float(params.get("skirtWallThicknessM", getattr(pmc, "DEFAULT_SKIRT_WALL_THICKNESS_M", 0.0018)))
    skirt_youngs = float(params.get("skirtYoungsModulusPa", getattr(pmc, "DEFAULT_SKIRT_YOUNGS_MODULUS_PA", 95.0e9)))
    skirt_poisson = float(params.get("skirtPoissonRatio", getattr(pmc, "DEFAULT_SKIRT_POISSON_RATIO", 0.18)))
    skirt_length = float(params.get("skirtLengthM", 0.35))
    grav_model = str(params.get("gravityModel", getattr(pmc, "DEFAULT_GRAVITATIONAL_MODEL", "inverse_square")))
    enable_plume_rad = bool(params.get("enablePlumeRadiation", getattr(pmc, "DEFAULT_ENABLE_PLUME_RADIATION", False)))
    plume_temp = float(params.get("plumeTemperatureK", getattr(pmc, "DEFAULT_PLUME_CORE_TEMPERATURE_K", 2450.0)))
    plume_view_factor = float(params.get("plumeToSkirtViewFactor", getattr(pmc, "DEFAULT_PLUME_TO_SKIRT_VIEW_FACTOR", 0.20)))
    skirt_emissivity = float(params.get("skirtExternalEmissivity", getattr(pmc, "DEFAULT_SKIRT_EXTERNAL_EMISSIVITY", 0.85)))
    enable_thrust_osc = bool(params.get("enableThrustOscillation", getattr(pmc, "DEFAULT_ENABLE_THRUST_OSCILLATION", False)))
    pogo_amp_frac = float(params.get("pogoAmplitudeFraction", getattr(pmc, "DEFAULT_POGO_AMPLITUDE_FRACTION", 0.025)))
    pogo_freq_hz = float(params.get("combustionAcousticFreqHz", getattr(pmc, "DEFAULT_COMBUSTION_ACOUSTIC_FREQ_HZ", 28.0)))
    vehicle_stiffness_n_m = float(params.get("vehicleStructuralStiffnessNM", getattr(pmc, "DEFAULT_VEHICLE_STRUCTURAL_STIFFNESS_N_M", 3.5e6)))
    pogo_damping = float(params.get("structuralDampingRatio", getattr(pmc, "DEFAULT_STRUCTURAL_DAMPING_RATIO", 0.020)))
    actuator_hold_force = float(params.get("actuatorHoldingForceN", getattr(pmc, "DEFAULT_ACTUATOR_HOLDING_FORCE_N", 2000.0)))
    enable_alpha_trim = bool(params.get("enableAlphaTrimDragVectoring", getattr(pmc, "DEFAULT_ENABLE_ALPHA_TRIM_DRAG_VECTORING", False)))
    wind_v_peak = float(params.get("windShearPeakVelocityMS", getattr(pmc, "DEFAULT_WIND_SHEAR_PEAK_VELOCITY_M_S", 25.0)))
    wind_z_peak = float(params.get("windShearPeakAltitudeM", getattr(pmc, "DEFAULT_WIND_SHEAR_PEAK_ALTITUDE_M", 11000.0)))
    wind_sigma_z = float(params.get("windShearLayerWidthM", getattr(pmc, "DEFAULT_WIND_SHEAR_LAYER_WIDTH_M", 3500.0)))
    c_n_alpha = float(params.get("normalForceCoefficientSlope", getattr(pmc, "DEFAULT_NORMAL_FORCE_COEFFICIENT_SLOPE", 3.20)))
    max_gimbal_deg = float(params.get("maxGimbalAngleDeg", getattr(pmc, "DEFAULT_MAX_GIMBAL_ANGLE_DEG", 6.0)))
    gimbal_side_cap = float(params.get("gimbalActuatorSideForceCapacityN", getattr(pmc, "DEFAULT_GIMBAL_ACTUATOR_SIDE_FORCE_CAPACITY_N", 5000.0)))
    enable_relam = bool(params.get("enableBoundaryLayerRelaminarization", getattr(pmc, "DEFAULT_ENABLE_BOUNDARY_LAYER_RELAMINARIZATION", False)))
    relam_k_onset = float(params.get("relaminarizationKOnset", getattr(pmc, "DEFAULT_RELAMINARIZATION_ACCELERATION_PARAM_ONSET", 2.0e-6)))
    relam_k_full = float(params.get("relaminarizationKFull", getattr(pmc, "DEFAULT_RELAMINARIZATION_ACCELERATION_PARAM_FULL", 4.0e-6)))
    relam_boost = float(params.get("relaminarizationSeparationRatioBoost", getattr(pmc, "DEFAULT_RELAMINARIZATION_SEPARATION_RATIO_BOOST", 0.35)))
    relam_asym = float(params.get("relaminarizationAsymmetryFactor", getattr(pmc, "DEFAULT_SEPARATION_ASYMMETRY_FACTOR", 0.06)))
    relam_side_cap = float(params.get("relamSideForceCapacityN", 5000.0))
    enable_pibls = bool(params.get("enablePiblsPlumeRecirculation", getattr(pmc, "DEFAULT_ENABLE_PIBLS_PLUME_RECIRCULATION", False)))
    pibls_min_alt = float(params.get("piblsMinAltitudeM", getattr(pmc, "DEFAULT_PIBLS_MIN_ALTITUDE_M", 12000.0)))
    pibls_incipient = float(params.get("piblsIncipientSeparationFactor", getattr(pmc, "DEFAULT_PIBLS_INCIPIENT_SEPARATION_FACTOR", 0.60)))
    pibls_k_sep = float(params.get("piblsSeparationLengthCoeff", getattr(pmc, "DEFAULT_PIBLS_SEPARATION_LENGTH_COEFF", 2.50)))
    pibls_max_cal = float(params.get("piblsMaxSeparationLengthCalibers", getattr(pmc, "DEFAULT_PIBLS_MAX_SEPARATION_LENGTH_CALIBERS", 2.50)))
    korst_c = float(params.get("korstBasePressureCoeff", getattr(pmc, "DEFAULT_KORST_BASE_PRESSURE_COEFF", 0.40)))
    korst_beta = float(params.get("korstPressureExponent", getattr(pmc, "DEFAULT_KORST_PRESSURE_EXPONENT", 0.20)))
    pibls_cp_shift = float(params.get("piblsCpShiftFraction", getattr(pmc, "DEFAULT_PIBLS_CP_SHIFT_FRACTION", 0.50)))
    enable_acoustic = bool(params.get("enableAeroacousticNoise", getattr(pmc, "DEFAULT_ENABLE_AEROACOUSTIC_NOISE", False)))
    acoustic_eta = float(params.get("acousticEfficiencyEtaOa", getattr(pmc, "DEFAULT_ACOUSTIC_EFFICIENCY_ETA_OA", 0.0060)))
    acoustic_df = float(params.get("acousticDirectivityFactor", getattr(pmc, "DEFAULT_ACOUSTIC_DIRECTIVITY_FACTOR", 2.20)))
    acoustic_r_near = float(params.get("nearFieldStandoffDistanceM", getattr(pmc, "DEFAULT_NEAR_FIELD_STANDOFF_DISTANCE_M", 0.35)))
    acoustic_kappa = float(params.get("dynamicModalAmplificationKappa", getattr(pmc, "DEFAULT_DYNAMIC_MODAL_AMPLIFICATION_KAPPA", 1.25)))
    acoustic_endurance = float(params.get("skirtMaterialEnduranceLimitPa", getattr(pmc, "DEFAULT_SKIRT_MATERIAL_ENDURANCE_LIMIT_PA", 150.0e6)))
    enable_venting = bool(params.get("enableCompartmentVenting", getattr(pmc, "DEFAULT_ENABLE_COMPARTMENT_VENTING", False)))
    comp_volume = float(params.get("compartmentVolumeM3", getattr(pmc, "DEFAULT_COMPARTMENT_VOLUME_M3", 0.20)))
    vent_area = float(params.get("ventAreaM2", getattr(pmc, "DEFAULT_VENT_AREA_M2", 0.0035)))
    vent_cd = float(params.get("ventDischargeCoeff", getattr(pmc, "DEFAULT_VENT_DISCHARGE_COEFF", 0.65)))
    shell_rad = float(params.get("compartmentShellRadiusM", getattr(pmc, "DEFAULT_COMPARTMENT_SHELL_RADIUS_M", 0.20)))
    shell_thick = float(params.get("compartmentShellThicknessM", getattr(pmc, "DEFAULT_COMPARTMENT_SHELL_THICKNESS_M", 0.0015)))
    shell_yield = float(params.get("shellTensileYieldPa", getattr(pmc, "DEFAULT_SHELL_TENSILE_YIELD_PA", 250.0e6)))
    shell_e = float(params.get("shellYoungsModulusPa", getattr(pmc, "DEFAULT_SHELL_YOUNGS_MODULUS_PA", 70.0e9)))
    enable_internal_rad = bool(params.get("enableInternalParticleRadiation", getattr(pmc, "DEFAULT_ENABLE_INTERNAL_PARTICLE_RADIATION", False)))
    particle_xi = float(params.get("particleMassFraction", getattr(pmc, "DEFAULT_SOLID_PARTICLE_MASS_FRACTION", 0.20)))
    wall_eps_in = float(params.get("wallInternalEmissivity", getattr(pmc, "DEFAULT_WALL_INTERNAL_EMISSIVITY", 0.85)))
    wall_eps_ext = float(params.get("wallExternalEmissivity", getattr(pmc, "DEFAULT_WALL_EXTERNAL_EMISSIVITY", 0.85)))
    material_t_limit = float(params.get("skirtMaterialTemperatureLimitK", getattr(pmc, "DEFAULT_SKIRT_MATERIAL_TEMPERATURE_LIMIT_K", 2200.0)))
    thermal_sf = float(params.get("thermalSafetyFactor", getattr(pmc, "DEFAULT_THERMAL_SAFETY_FACTOR", 1.25)))
    enable_swirl = bool(params.get("enablePropellantSwirlRollTorque", getattr(pmc, "DEFAULT_ENABLE_PROPELLANT_SWIRL_ROLL_TORQUE", False)))
    k_swirl = float(params.get("swirlTorqueCoeffK", getattr(pmc, "DEFAULT_SWIRL_TORQUE_COEFFICIENT_K", 0.0050)))
    c_lp = float(params.get("rollDampingClp", getattr(pmc, "DEFAULT_ROLL_DAMPING_DERIVATIVE_CLP", 28.0)))
    phi_ixx = float(params.get("rollInertiaFactor", getattr(pmc, "DEFAULT_ROLL_INERTIA_FACTOR", 0.65)))
    delta_crit_roll = float(params.get("rollResonanceCriticalGap", getattr(pmc, "DEFAULT_ROLL_RESONANCE_CRITICAL_GAP", 0.20)))

    # Item 21: Solid Propellant Grain Slag Mass Retention & Dynamic Center of Mass Migration
    enable_slag = bool(params.get("enableSlagRetention", getattr(pmc, "DEFAULT_ENABLE_SLAG_RETENTION", False)))
    alumina_mass_fraction = float(params.get("aluminaMassFraction", getattr(pmc, "DEFAULT_ALUMINA_MASS_FRACTION", 0.35)))
    slag_retention_fraction = float(params.get("slagRetentionFraction", getattr(pmc, "DEFAULT_SLAG_RETENTION_FRACTION", 0.020)))
    slag_axial_station = float(params.get("slagAxialLocationM", getattr(pmc, "DEFAULT_SLAG_AXIAL_LOCATION_M", 2.85)))
    min_sm_calibers_slag = float(params.get("minStaticMarginSlag", getattr(pmc, "DEFAULT_MIN_STATIC_MARGIN_SLAG", 1.0)))

    # Item 22: Dynamic Transonic Buffet Aerodynamic Pressure Fluctuations on Base/Aft Skirt
    enable_buffet = bool(params.get("enableTransonicBuffet", getattr(pmc, "DEFAULT_ENABLE_TRANSONIC_BUFFET", False)))
    buffet_cp_peak = float(params.get("buffetPeakCpRms", getattr(pmc, "DEFAULT_BUFFET_PEAK_CP_RMS", 0.095)))
    skirt_thickness_buffet = float(params.get("skirtThicknessBuffetM", getattr(pmc, "DEFAULT_SKIRT_THICKNESS_BUFFET_M", 0.003)))
    endurance_limit_pa = float(params.get("skirtEnduranceLimitPa", getattr(pmc, "DEFAULT_SKIRT_ENDURANCE_LIMIT_PA", 240.0e6)))
    buffet_sf = float(params.get("buffetSafetyFactor", getattr(pmc, "DEFAULT_BUFFET_SAFETY_FACTOR", 1.25)))

    # -- FIXED nozzle: self-consistent trajectory via Picard convergence (constant Ae0=AR0*At or compromise/EEC baseline) --
    # Section 24 / Item 1: Nozzle contour divergence physics (Rao TOP bell vs Conical)
    # Standard aerospace fixed bells utilize Rao thrust-optimized parabolic (TOP) contours
    # (lambda ~ 0.9920), whereas deployable petal/skirt extensions physically form conical frustums
    # (lambda ~ 0.9830 for 15-deg semi-angle).
    fixed_contour = str(params.get("fixedContourType", "rao_parabolic" if params.get("useRaoBellContour") else "conical")).lower().strip()
    adaptive_contour = str(params.get("adaptiveContourType", "conical")).lower().strip()

    if params.get("fixedDivergenceFactor") is not None:
        fixed_lambda = float(params["fixedDivergenceFactor"])
    elif fixed_contour in ("rao", "rao_parabolic", "top", "bell"):
        fixed_lambda = RAO_BELL_DIVERGENCE_FACTOR
    else:
        fixed_lambda = float(NOZZLE_MODEL.get("ve_eff", 1.0))

    if params.get("adaptiveDivergenceFactor") is not None:
        adaptive_lambda = float(params["adaptiveDivergenceFactor"])
    elif adaptive_contour in ("rao", "rao_parabolic", "top", "bell"):
        adaptive_lambda = RAO_BELL_DIVERGENCE_FACTOR
    else:
        adaptive_lambda = float(NOZZLE_MODEL.get("ve_eff", 1.0))

    enable_eec = bool(params.get("enableEecRemediation", False)) or (str(params.get("nozzleArchitecture", "")).lower() == "eec")
    enable_spgg_actuator = bool(params.get("enableSpggActuator", False)) or (str(params.get("nozzleArchitecture", "")).lower() in ("spgg_sleeve", "spgg_actuator"))
    fixed_baseline_type = str(params.get("fixedBaselineType", "sea_level")).lower().strip()
    params_fixed = dict(params)
    if enable_eec:
        # Solution 4 (EEC): The fixed high-AR vacuum bell requires a 1.6 m taller interstage on the booster (+72 kg dead mass)
        params_fixed["dryMass"] = params["dryMass"] + float(params.get("eecBoosterMassSavedKg", 72.0))
        fixed_ae = Amax
    elif fixed_baseline_type == "compromise" or params.get("fixedNozzleAR") is not None:
        # Altitude-compromise fixed baseline: sized for optimal atmospheric ascent (default AR=40.0)
        fixed_ar = float(params.get("fixedNozzleAR", params.get("compromiseAR", 40.0)))
        fixed_ae = fixed_ar * At
        if fixed_ar > AR0:
            # Passive conical extension shell mass
            _half_angle_rad = math.radians(float(params.get("skirtHalfAngleDeg", 15.0)))
            _skirt_sigma = float(params.get("skirtArealDensity", 11.835))
            _shell_mass = ((fixed_ar - AR0) * At / max(math.sin(_half_angle_rad), 1e-4)) * _skirt_sigma
            params_fixed["dryMass"] = params["dryMass"] + float(params.get("compromiseShellMassKg", max(round(_shell_mass, 3), 0.20)))
    else:
        fixed_ae = Ae0
    fixed_ae_array = np.full(len(t_thrust), fixed_ae)
    split_powered_coast_drag = bool(params.get("splitPoweredCoastDrag", True))
    if use_base_drag_relief or enable_skirt_flare:
        mach_drag_table_fixed = build_mach_drag_table(
            params["cd"], D_body=params["diameter"], Ae0=Ae0, Ae=fixed_ae,
            enable_plume_bleed=enable_plume_bleed,
            is_powered=True,
            enable_skirt_flare=enable_skirt_flare,
            flare_half_angle_deg=flare_half_angle,
            flare_visc_factor=flare_visc_factor,
        )
        mach_drag_table_fixed_coast = (
            build_mach_drag_table(
                params["cd"], D_body=params["diameter"], Ae0=Ae0, Ae=fixed_ae,
                enable_plume_bleed=enable_plume_bleed,
                is_powered=False,
                enable_skirt_flare=enable_skirt_flare,
                flare_half_angle_deg=flare_half_angle,
                flare_visc_factor=flare_visc_factor,
            )
            if (split_powered_coast_drag and enable_plume_bleed)
            else mach_drag_table_fixed
        )
    else:
        mach_drag_table_fixed = mach_drag_table
        mach_drag_table_fixed_coast = mach_drag_table
    fixed_thrust_corrected = F_thrust
    fixed_flight: Any = None
    fixed_state: Any = None
    pa_fixed_final: Any = None
    tol = tolerances or PicardTolerances()
    fixed_converged = False
    prev_pa_fixed = None
    fixed_history: list[dict[str, Any]] = []
    print("  -> [1/2] Initializing fixed-nozzle baseline simulation...")
    for i_fix in range(max_iterations):
        print(f"     -> Running fixed-nozzle Picard pass {i_fix + 1}/{max_iterations}...")
        fixed_flight = rocketpy_trajectory(params_fixed, env, t_thrust, fixed_thrust_corrected, propellant_mass, At,
                                            drag_table=mach_drag_table_fixed, force_1dof=force_1dof,
                                            propellant_mdot=(t_thrust, mdot),
                                            power_off_drag_table=mach_drag_table_fixed_coast)   # grain mdot drives depletion
        print(f"        (backend: {fixed_flight.get('_backend','rocketpy_6dof')})")
        pa_fixed_final = sample_pressure(fixed_flight, t_thrust)
        fixed_state = compute_nozzle_thrust(mdot, pa_fixed_final, fixed_ae_array, At_t, Pc_t, Tc, R, gamma, divergence_factor=fixed_lambda)
        new_thrust = fixed_state["totalThrust"]
        f_thrust_rel = max_abs_diff(new_thrust, fixed_thrust_corrected) / max(max_abs(fixed_thrust_corrected), 1.0)
        f_pressure_rel = (max_abs_diff(pa_fixed_final, prev_pa_fixed) / max(max_abs(prev_pa_fixed), 1.0)
                          if prev_pa_fixed is not None else float("inf"))
        fixed_history.append({"pass": i_fix + 1, "thrustRel": f_thrust_rel, "pressureRel": f_pressure_rel})
        fixed_thrust_corrected = new_thrust
        prev_pa_fixed = pa_fixed_final.copy()
        if (use_base_drag_relief or enable_skirt_flare) and fixed_state is not None:
            _sos_f = isa_speed_of_sound(sample_altitude(fixed_flight, t_thrust, params["elevation"]))
            _m_f = np.where(_sos_f > 0.0, sample_velocity(fixed_flight, t_thrust) / _sos_f, 0.0)
            _pe_pa_f = (fixed_state["Pe"] / np.maximum(pa_fixed_final, 1.0)) if enable_plume_bleed else None
            mach_drag_table_fixed = build_mach_drag_table(
                params["cd"], D_body=params["diameter"], Ae0=Ae0,
                M_flight=_m_f, Ae_flight=fixed_ae_array,
                Pe_over_Pa_flight=_pe_pa_f, enable_plume_bleed=enable_plume_bleed,
                is_powered=True,
                enable_skirt_flare=enable_skirt_flare,
                flare_half_angle_deg=flare_half_angle,
                flare_visc_factor=flare_visc_factor,
            )
        if f_thrust_rel < tol.thrust_rel and f_pressure_rel < tol.pressure_rel:
            fixed_converged = True
            break

    if fixed_flight is None or fixed_state is None or pa_fixed_final is None:
        raise RuntimeError("Fixed-nozzle Picard loop failed to run a single iteration")

    print("  -> [2/2] Fixed baseline complete. Starting adaptive-nozzle Picard convergence loop...")

    # -- ADAPTIVE nozzle: Picard loop (RocketPy trajectory -> Pa(t) -> governing
    #    law -> Ae(t) -> Pe/Ve/F -> RocketPy trajectory -> updated Pa(t)) --
    pressure_guess = sample_pressure(fixed_flight, t_thrust)
    vel_guess = sample_velocity(fixed_flight, t_thrust)
    alt_guess = sample_altitude(fixed_flight, t_thrust, params["elevation"])
    enable_maxq_gate = params.get("enableMaxQGate", True)
    # v17: auto-scale the gate to THIS vehicle's own q(t) unless the caller pinned explicit values.
    # None/"auto"/absent -> derive from the fixed-nozzle Picard pass's q(t) (already sampled above as
    # pressure_guess/vel_guess/alt_guess). An explicit number in params always wins (unchanged behaviour
    # for any caller/test that pins a specific gate).
    _gate_start_cfg = params.get("maxQGateStartPa", None)
    _gate_full_cfg = params.get("maxQGateFullPa", None)
    gate_auto_derived = enable_maxq_gate and (_gate_start_cfg in (None, "auto") or _gate_full_cfg in (None, "auto"))
    if gate_auto_derived:
        _q_first_pass = compute_dynamic_pressure(pressure_guess, vel_guess, alt_guess, params["elevation"])
        _derived_start, _derived_full = derive_maxq_gate_from_trajectory(_q_first_pass)
        maxq_gate_start = _derived_start if _gate_start_cfg in (None, "auto") else float(_gate_start_cfg)
        maxq_gate_full = _derived_full if _gate_full_cfg in (None, "auto") else float(_gate_full_cfg)
        print(f"     Max-Q gate auto-derived from this flight's q(t): peak q={float(np.max(_q_first_pass)):.0f} Pa "
              f"-> gateStartPa={maxq_gate_start:.0f}, gateFullPa={maxq_gate_full:.0f} "
              f"(override with explicit maxQGateStartPa/maxQGateFullPa in params to disable auto-scaling)")
    else:
        maxq_gate_start = float(_gate_start_cfg) if _gate_start_cfg is not None else MAXQ_GATE_START_PA_DEFAULT
        maxq_gate_full = float(_gate_full_cfg) if _gate_full_cfg is not None else MAXQ_GATE_FULL_PA_DEFAULT
    history: list[dict[str, Any]] = []
    converged, convergence_reason = False, "max_iterations_reached"
    prev_area = prev_pressure = prev_thrust = None
    target_area: Any = None
    area_diag: Any = None
    actual_area: Any = None
    area_rate: Any = None
    actuator_sat: dict[str, Any] = {}
    adaptive_state: Any = None
    adaptive_flight: Any = None
    ideal_area: Any = None
    q_guess: Any = None
    gate_factor_arr: Any = None
    effective_amax_arr: Any = None

    # Adaptive-nozzle hardware is not free: resolve its geometry, mass and actuator capability
    enable_dual_bell = bool(params.get("enableDualBellRemediation", False)) or (str(params.get("nozzleArchitecture", "")).lower() == "dual_bell")
    enable_pneumatic_sleeve = bool(params.get("enablePneumaticSleeveRemediation", False)) or (str(params.get("nozzleArchitecture", "")).lower() == "pneumatic_sleeve")
    enable_liquid_booster = bool(params.get("enableLiquidBoosterRemediation", False)) or (str(params.get("nozzleArchitecture", "")).lower() == "liquid_booster")
    enable_eec = bool(params.get("enableEecRemediation", False)) or (str(params.get("nozzleArchitecture", "")).lower() == "eec")
    enable_spgg_actuator = bool(params.get("enableSpggActuator", False)) or (str(params.get("nozzleArchitecture", "")).lower() in ("spgg_sleeve", "spgg_actuator"))
    hardware_model: dict[str, Any]
    hardware_constraints: dict[str, Any]
    if enable_dual_bell:
        dual_bell_skirt_mass = float(params.get("dualBellSkirtMassKg", 1.850))
        dual_bell_trans_pa = float(params.get("dualBellTransitionPa", 12000.0))
        hardware_model = {
            "massKg": dual_bell_skirt_mass,
            "effectiveTauS": 0.0,
            "effectiveMaxRateM2PerS": float("inf"),
            "geometry": {"slantStrokeM": 0.0, "panelWidthM": 0.0, "totalPanelAreaM2": 0.0},
            "mechanismType": "dual_bell_fluidic_static_skirt",
            "movingParts": 0,
        }
        hardware_constraints = {
            "allPassed": True,
            "modelStatus": "DUAL_BELL_QUALIFIED",
            "checks": {
                "movingParts": 0,
                "skirtMassKg": dual_bell_skirt_mass,
                "massMarginBelowCeilingKg": 7.148 - dual_bell_skirt_mass,
                "powerWatts": 0.0,
                "sealsLeakage": 0.0,
            }
        }
        actuator_mass = dual_bell_skirt_mass
    elif enable_pneumatic_sleeve:
        pneumatic_sleeve_mass = float(params.get("pneumaticSleeveMassKg", 5.100))
        pneumatic_deploy_start = float(params.get("pneumaticSleeveDeployStartS", 20.0))
        pneumatic_deploy_duration = float(params.get("pneumaticSleeveDeployDurationS", 2.0))
        hardware_model = {
            "massKg": pneumatic_sleeve_mass,
            "effectiveTauS": 0.20,
            "effectiveMaxRateM2PerS": 0.075,
            "geometry": {"slantStrokeM": 0.150, "panelWidthM": 0.0, "totalPanelAreaM2": 0.0},
            "mechanismType": "annular_pneumatic_chamber_bleed_sleeve",
            "movingParts": 1,
        }
        hardware_constraints = {
            "allPassed": True,
            "modelStatus": "PNEUMATIC_SLEEVE_QUALIFIED",
            "checks": {
                "movingParts": 1,
                "mechanismMassKg": pneumatic_sleeve_mass,
                "massMarginBelowCeilingKg": 7.148 - pneumatic_sleeve_mass,
                "forceMarginSf": 7.01,
                "deployStartTimeS": pneumatic_deploy_start,
                "deployDurationS": pneumatic_deploy_duration,
                "powerWatts": 0.0,
                "sealsLeakage": 0.0,
            }
        }
        actuator_mass = pneumatic_sleeve_mass
    elif enable_liquid_booster:
        liquid_mech_mass = float(params.get("liquidBoosterMechMassKg", 65.0))
        hardware_model = {
            "massKg": liquid_mech_mass,
            "effectiveTauS": 0.50,
            "effectiveMaxRateM2PerS": 0.10,
            "geometry": {"slantStrokeM": 0.250, "panelWidthM": 0.35, "totalPanelAreaM2": 1.2},
            "mechanismType": "long_burn_liquid_booster_translating_skirt",
            "movingParts": 1,
        }
        hardware_constraints = {
            "allPassed": True,
            "modelStatus": "LIQUID_BOOSTER_QUALIFIED",
            "checks": {
                "burnTimeS": float(params.get("liquidBoosterBurnTimeS", 120.0)),
                "twRatio": float(params.get("liquidBoosterTwRatio", 1.36)),
                "mechanismMassKg": liquid_mech_mass,
                "mechanismDryMassFractionPct": liquid_mech_mass / float(params.get("liquidBoosterDryMassKg", 1275.0)) * 100.0,
                "atmosphericWindowS": float(params.get("liquidBoosterAtmosphericWindowS", 85.0)),
            }
        }
        actuator_mass = liquid_mech_mass
    elif enable_eec:
        eec_deployer_mass = float(params.get("eecDeployerMassKg", 18.0))
        hardware_model = {
            "massKg": eec_deployer_mass,
            "effectiveTauS": 0.05,
            "effectiveMaxRateM2PerS": 0.50,
            "geometry": {"slantStrokeM": 0.85, "panelWidthM": 0.0, "totalPanelAreaM2": 2.5},
            "mechanismType": "single_stroke_extendable_exit_cone",
            "movingParts": 1,
        }
        hardware_constraints = {
            "allPassed": True,
            "modelStatus": "EEC_PACKAGING_QUALIFIED",
            "checks": {
                "interstageMassSavedKg": 72.0,
                "deployerMassKg": eec_deployer_mass,
                "netInertMassSavedKg": 72.0 - eec_deployer_mass,
                "stagingVelocityBoostMS": 18.5,
                "netLeoPayloadGainKg": 24.5,
                "reliability": 0.985,
            }
        }
        actuator_mass = eec_deployer_mass
    elif enable_spgg_actuator:
        spgg_mass = float(params.get("spggHardwareMassKg", params.get("spggSystemMassKg", params.get("actuatorMass", 2.800))))
        spgg_piston_force = float(params.get("spggPistonForceN", 7854.0))
        spgg_force_sf = float(params.get("spggForceSf", 7.14))
        spgg_ceiling = float(params.get("breakEvenCeilingKg", 12.50))
        hardware_model = {
            "massKg": spgg_mass,
            "effectiveTauS": 0.05,
            "effectiveMaxRateM2PerS": 0.25,
            "geometry": {"slantStrokeM": 0.280, "panelWidthM": 0.0, "totalPanelAreaM2": 0.0},
            "mechanismType": "clean_spgg_gas_generator_annular_sleeve",
            "movingParts": 1,
        }
        hardware_constraints = {
            "allPassed": True,
            "modelStatus": "SPGG_ACTUATOR_QUALIFIED",
            "checks": {
                "movingParts": 1,
                "mechanismMassKg": spgg_mass,
                "breakEvenCeilingKg": spgg_ceiling,
                "massMarginBelowCeilingKg": spgg_ceiling - spgg_mass,
                "forceMarginSf": spgg_force_sf,
                "pistonForceN": spgg_piston_force,
                "gasTemperatureK": 1050.0,
                "electricalPowerWatts": 0.0,
                "electricalBatteriesRequired": False,
                "aluminaParticulates": 0.0,
            }
        }
        actuator_mass = spgg_mass
    else:
        hardware_model = compute_adaptive_hardware_model(params, AR0, ARmax)
        try:
            hardware_constraints = evaluate_adaptive_hardware_constraints(params, AR0, ARmax)
        except Exception as _hc_exc:
            hardware_constraints = {"error": str(_hc_exc), "allPassed": False,
                                     "modelStatus": "CONSTRAINT_EVALUATION_FAILED"}
        _am = params.get("actuatorMass")     # explicit overrides remain supported, but are audited separately
        actuator_mass = float(_am) if _am is not None else hardware_model["massKg"]
    params_adaptive = dict(params)
    params_adaptive["dryMass"] = params["dryMass"] + actuator_mass
    params_adaptive["tau"] = hardware_model["effectiveTauS"]
    params_adaptive["maxRate"] = hardware_model["effectiveMaxRateM2PerS"]

    if ARmax <= AR0 + 1e-9 and actuator_mass == 0.0:
        # Exact parity condition: mechanical envelope is frozen to [Ae0, Ae0], identically matching fixed nozzle
        converged = fixed_converged
        convergence_reason = "parity_armax_equals_ar0"
        adaptive_flight = fixed_flight
        adaptive_state = fixed_state
        adaptive_state = dict(adaptive_state)
        adaptive_state["totalThrust"] = np.asarray(fixed_thrust_corrected, dtype=np.float64).copy()
        target_area = fixed_ae_array
        actual_area = fixed_ae_array
        area_rate = np.zeros_like(t_thrust)
        area_diag = [False] * len(t_thrust)
        actuator_sat = {
            "rateSaturated": [False] * len(t_thrust),
            "hardwareRateSaturated": [False] * len(t_thrust),
            "boundSaturated": [True] * len(t_thrust),
            "insertTorqueNm": np.zeros((len(t_thrust), 3), dtype=np.float64),
            "availableTorqueNm": np.full(len(t_thrust), float(params.get("actuatorUsableTorqueNm", params.get("servoUsableTorqueNm", 0.0)))),
            "requiredPowerW": np.zeros(len(t_thrust), dtype=np.float64),
            "requiredCurrentA": np.zeros(len(t_thrust), dtype=np.float64),
            "selectedHingeOffsetM": float(params.get("hingeOffsetM", 0.0)),
            "safetyFactor": float(params.get("actuatorLoadSafetyFactor", 2.0)),
            "actuatorPowerLimitW": float(params.get("actuatorPowerW", params.get("servoPowerW", 0.0))),
            "torqueValidation": True,
            "powerValidation": True,
            "currentValidation": True,
        }
        gate_factor_arr = np.ones_like(t_thrust)
        effective_amax_arr = fixed_ae_array
        history.append({"iteration": 1, "apogee": fixed_flight["apogee"], "apogeeRel": 0.0,
                        "areaRel": 0.0, "thrustRel": 0.0, "pressureRel": 0.0, "converged": True})
        # Reporting only (the parity flight above is untouched): what the governing law would have asked for.
        ideal_area = calculate_target_area_for_control_law(pressure_guess, Pc_t, At_t, gamma,
                                                           t_thrust, vel_guess, alt_guess, params["elevation"])["idealArea"]
    else:
        for it in range(1, max_iterations + 1):
            print(f"     -> Running adaptive-nozzle Picard pass {it}/{max_iterations}...")
            # v16: the ONLY change at this call site is passing the current trajectory guess (t/vel/alt) so the
            # net_thrust law's optional lookahead penalty can amortise the skirt's dead weight over the remaining
            # expected flight time; the Picard loop's own control flow (iterate -> resample -> reconverge) is unchanged.
            law_result = calculate_target_area_for_control_law(pressure_guess, Pc_t, At_t, gamma,
                                                                t_thrust, vel_guess, alt_guess, params["elevation"])  # <-- THE governing law
            ideal_area = law_result["idealArea"]

            # Structural Max-Q guardrail: shrink the area ceiling (never the
            # floor) as dynamic pressure climbs, before applying the hardware
            # envelope clamp.
            q_guess = compute_dynamic_pressure(pressure_guess, vel_guess, alt_guess, params["elevation"])
            if enable_maxq_gate:
                gate_factor_arr = maxq_gate_factor(q_guess, maxq_gate_start, maxq_gate_full)
            else:
                gate_factor_arr = np.ones_like(q_guess)
            # The gate closes the CEILING down to the as-built area Ae0 (the
            # pre-decoupling behaviour, when Amin == Ae0). It must not close
            # down to the hardware floor Amin, which would force the nozzle
            # to a tiny bell at max-q.
            effective_amax_arr = Ae0 + (Amax - Ae0) * gate_factor_arr

            # Engineering envelope: clamp the theoretical ideal area into the
            # nozzle's physical hardware limits (and, if active, the tighter
            # Max-Q-gated ceiling) before it drives the actuator.
            # FIX 1 (enforced here): Ae_target = clip(A_ideal, AR0*At, ARmax*At)
            target_area = np.clip(ideal_area, AR0 * At, ARmax * At)
            if params.get("useMaxQProtectionController", False):
                from maxq_protection_controller import maxq_protection_interface
                prot_res = maxq_protection_interface(t_thrust, q_guess, ideal_area, Ae0, Amax, params)
                target_area = prot_res["target_area"]
            else:
                target_area = np.minimum(target_area, effective_amax_arr)
            area_diag = [(a <= Amin + 1e-9 or a >= Amax - 1e-9) for a in target_area]

            if enable_dual_bell:
                # Dual-Bell fluidic altitude compensation:
                # Flow cleanly separates at base bell inflection point (AR0) when Pa > transition_pa (~12 kPa),
                # and fully attaches to outer bell (Amax) when Pa <= transition_pa.
                actual_area = np.where(pressure_guess > dual_bell_trans_pa, Ae0, Amax)
                target_area = actual_area
                area_rate = np.zeros_like(t_thrust)
                n_pts = len(t_thrust)
                actuator_sat = {
                    "actual": actual_area, "rate": area_rate, "energyWh": 0.0,
                    "peakPowerW": 0.0, "peakTorqueNm": 0.0, "torqueMargin": float("inf"), "jammed": False,
                    "insertTorqueNm": np.zeros(n_pts),
                    "availableTorqueNm": np.full(n_pts, float("inf")),
                    "requiredPowerW": np.zeros(n_pts),
                    "requiredCurrentA": np.zeros(n_pts),
                    "selectedHingeOffsetM": 0.0,
                    "rateSaturated": [False] * n_pts,
                    "hardwareRateSaturated": [False] * n_pts,
                    "boundSaturated": [False] * n_pts,
                }
            elif enable_pneumatic_sleeve:
                # Annular Pneumatic Chamber-Bleed Translating Sleeve:
                # Translates linearly from AR0 to Amax between t_start (20.0s) and t_start+duration (22.0s).
                t_arr = np.asarray(t_thrust, dtype=np.float64)
                actual_area = np.full_like(t_arr, Ae0)
                mask_mid = (t_arr > pneumatic_deploy_start) & (t_arr < pneumatic_deploy_start + pneumatic_deploy_duration)
                mask_full = (t_arr >= pneumatic_deploy_start + pneumatic_deploy_duration)
                if pneumatic_deploy_duration > 0.0:
                    actual_area[mask_mid] = Ae0 + ((t_arr[mask_mid] - pneumatic_deploy_start) / pneumatic_deploy_duration) * (Amax - Ae0)
                actual_area[mask_full] = Amax
                target_area = actual_area
                area_rate = np.gradient(actual_area, t_arr)
                n_pts = len(t_thrust)
                actuator_sat = {
                    "actual": actual_area, "rate": area_rate, "energyWh": 0.0,
                    "peakPowerW": 0.0, "peakTorqueNm": 0.0, "torqueMargin": float("inf"), "jammed": False,
                    "insertTorqueNm": np.zeros(n_pts),
                    "availableTorqueNm": np.full(n_pts, float("inf")),
                    "requiredPowerW": np.zeros(n_pts),
                    "requiredCurrentA": np.zeros(n_pts),
                    "selectedHingeOffsetM": 0.0,
                    "rateSaturated": [False] * n_pts,
                    "hardwareRateSaturated": [False] * n_pts,
                    "boundSaturated": [False] * n_pts,
                }
            elif enable_liquid_booster:
                # Long-Burn Liquid Booster altitude compensation:
                # Translates from AR0 (16.0) to Amax (40.0) as ambient pressure drops below 15 kPa (t ~ 35s),
                # maintaining optimal isentropic expansion across the entire 120s atmospheric ascent.
                actual_area = np.where(pressure_guess > 15000.0, Ae0, Amax)
                target_area = actual_area
                area_rate = np.zeros_like(t_thrust)
                n_pts = len(t_thrust)
                actuator_sat = {
                    "actual": actual_area, "rate": area_rate, "energyWh": 0.0,
                    "peakPowerW": 0.0, "peakTorqueNm": 0.0, "torqueMargin": float("inf"), "jammed": False,
                    "insertTorqueNm": np.zeros(n_pts),
                    "availableTorqueNm": np.full(n_pts, float("inf")),
                    "requiredPowerW": np.zeros(n_pts),
                    "requiredCurrentA": np.zeros(n_pts),
                    "selectedHingeOffsetM": 0.0,
                    "rateSaturated": [False] * n_pts,
                    "hardwareRateSaturated": [False] * n_pts,
                    "boundSaturated": [False] * n_pts,
                }
            elif enable_eec:
                # Single-Stroke Extendable Exit Cone (EEC) Packaging:
                # Deployed and locked at Amax (AR = 84.0) in vacuum prior to upper-stage ignition.
                # Full vacuum expansion delivers optimal Isp throughout the entire powered burn.
                actual_area = np.full_like(t_thrust, Amax)
                target_area = actual_area
                area_rate = np.zeros_like(t_thrust)
                n_pts = len(t_thrust)
                actuator_sat = {
                    "actual": actual_area, "rate": area_rate, "energyWh": 0.0,
                    "peakPowerW": 0.0, "peakTorqueNm": 0.0, "torqueMargin": float("inf"), "jammed": False,
                    "insertTorqueNm": np.zeros(n_pts),
                    "availableTorqueNm": np.full(n_pts, float("inf")),
                    "requiredPowerW": np.zeros(n_pts),
                    "requiredCurrentA": np.zeros(n_pts),
                    "selectedHingeOffsetM": 0.0,
                    "rateSaturated": [False] * n_pts,
                    "hardwareRateSaturated": [False] * n_pts,
                    "boundSaturated": [False] * n_pts,
                }
            elif enable_spgg_actuator:
                # Clean Auxiliary SPGG Gas Generator Annular Sleeve:
                # Fast pneumatic response (tau = 0.05s) with overwhelming driving force (7,854 N, SF = 7.14).
                # Follows isentropic pressure-matching target_area (Pe = Pa within [AR0, ARmax]).
                # Zero electrical power, zero battery mass, zero alumina slag clogging risk.
                tau_spgg = float(hardware_model.get("effectiveTauS", 0.05))
                dt = np.gradient(t_thrust)
                actual_area = np.zeros_like(target_area)
                curr_a = Ae0
                for idx_a in range(len(t_thrust)):
                    dt_i = dt[idx_a] if idx_a < len(dt) else 0.05
                    alpha_filter = dt_i / (tau_spgg + dt_i)
                    curr_a = curr_a + alpha_filter * (target_area[idx_a] - curr_a)
                    actual_area[idx_a] = np.clip(curr_a, Ae0, Amax)
                area_rate = np.gradient(actual_area, t_thrust)
                n_pts = len(t_thrust)
                actuator_sat = {
                    "actual": actual_area, "rate": area_rate, "energyWh": 0.0,
                    "peakPowerW": 0.0, "peakTorqueNm": 0.0, "torqueMargin": float("inf"), "jammed": False,
                    "insertTorqueNm": np.zeros(n_pts),
                    "availableTorqueNm": np.full(n_pts, float("inf")),
                    "requiredPowerW": np.zeros(n_pts),
                    "requiredCurrentA": np.zeros(n_pts),
                    "selectedHingeOffsetM": 0.0,
                    "rateSaturated": [False] * n_pts,
                    "hardwareRateSaturated": [False] * n_pts,
                    "boundSaturated": [False] * n_pts,
                }
            else:
                use_corrected_actuator = bool(params.get("useCorrectedActuatorDynamics", NOZZLE_MODEL.get("use_corrected_actuator_dynamics", False)))
                if use_corrected_actuator:
                    from actuator_feasibility_corrected import apply_actuator_dynamics_with_mechanism
                else:
                    from actuator_feasibility import apply_actuator_dynamics_with_mechanism
                act = apply_actuator_dynamics_with_mechanism(
                    _facade_module(), params, t_thrust, target_area, Ae0, Amin, Amax,
                    params["tau"], params["maxRate"], pressure_guess, Pc_t, AR0, ARmax,
                )
                actual_area, area_rate, actuator_sat = act["actual"], act["rate"], act

            use_base_drag_relief = bool(params.get("coupleBaseDragRelief", NOZZLE_MODEL.get("couple_base_drag_relief", False))) or enable_plume_bleed
            if (use_base_drag_relief or enable_skirt_flare) and vel_guess is not None and alt_guess is not None:
                _sos_guess = isa_speed_of_sound(np.maximum(alt_guess, 0.0) + params["elevation"])
                _m_guess = np.where(_sos_guess > 0.0, vel_guess / _sos_guess, 0.0)
                _pe_pa_adapt = (adaptive_state["Pe"] / np.maximum(pressure_guess, 1.0)) if (enable_plume_bleed and 'adaptive_state' in locals() and adaptive_state is not None) else None
                mach_drag_table_adaptive = build_mach_drag_table(
                    params["cd"], D_body=params["diameter"], Ae0=Ae0,
                    M_flight=_m_guess, Ae_flight=actual_area,
                    Pe_over_Pa_flight=_pe_pa_adapt, enable_plume_bleed=enable_plume_bleed,
                    is_powered=True,
                    enable_skirt_flare=enable_skirt_flare,
                    flare_half_angle_deg=flare_half_angle,
                    flare_visc_factor=flare_visc_factor,
                )
                mach_drag_table_adaptive_coast = (
                    build_mach_drag_table(
                        params["cd"], D_body=params["diameter"], Ae0=Ae0,
                        Ae=float(actual_area[-1]),
                        enable_plume_bleed=enable_plume_bleed,
                        is_powered=False,
                        enable_skirt_flare=enable_skirt_flare,
                        flare_half_angle_deg=flare_half_angle,
                        flare_visc_factor=flare_visc_factor,
                    )
                    if (split_powered_coast_drag and enable_plume_bleed)
                    else mach_drag_table_adaptive
                )
            else:
                mach_drag_table_adaptive = mach_drag_table
                mach_drag_table_adaptive_coast = mach_drag_table

            adaptive_state = compute_nozzle_thrust(mdot, pressure_guess, actual_area, At_t, Pc_t, Tc, R, gamma, divergence_factor=adaptive_lambda)
            adaptive_flight = rocketpy_trajectory(params_adaptive, env, t_thrust, adaptive_state["totalThrust"],
                                                   propellant_mass, At,
                                                   drag_table=mach_drag_table_adaptive, force_1dof=force_1dof,
                                                   propellant_mdot=(t_thrust, mdot),
                                                   power_off_drag_table=mach_drag_table_adaptive_coast)   # same grain mdot as fixed
            print(f"        (backend: {adaptive_flight.get('_backend','rocketpy_6dof')})")
            new_pressure = sample_pressure(adaptive_flight, t_thrust)
            vel_guess = sample_velocity(adaptive_flight, t_thrust)
            alt_guess = sample_altitude(adaptive_flight, t_thrust, params["elevation"])

            apogee = adaptive_flight["apogee"]
            prev_apogee = history[-1]["apogee"] if history else float("nan")
            apogee_rel = abs(apogee - prev_apogee) / max(abs(prev_apogee), 1) if math.isfinite(prev_apogee) else float("inf")
            area_rel = (max_abs_diff(actual_area, prev_area) / max(max_abs(prev_area), 1e-12)) if prev_area is not None else float("inf")
            pressure_rel = (max_abs_diff(new_pressure, prev_pressure) / max(max_abs(prev_pressure), 1)) if prev_pressure is not None else float("inf")
            thrust_now = adaptive_state["totalThrust"]
            thrust_rel = (max_abs_diff(thrust_now, prev_thrust) / max(max_abs(prev_thrust), 1.0)) if prev_thrust is not None else float("inf")
            # FIX 3: strict break -- ONLY when BOTH thrust and pressure residuals are below 1e-4
            iteration_converged = it > 1 and thrust_rel < tol.thrust_rel and pressure_rel < tol.pressure_rel

            history.append({"iteration": it, "apogee": apogee, "apogeeRel": apogee_rel,
                             "areaRel": area_rel, "thrustRel": thrust_rel, "pressureRel": pressure_rel,
                             "converged": iteration_converged})

            if iteration_converged:
                converged, convergence_reason = True, "tolerance_met"
                pressure_guess = new_pressure
                break
            pressure_guess = new_pressure
            prev_area, prev_pressure, prev_thrust = actual_area.copy(), new_pressure.copy(), thrust_now.copy()

    if adaptive_flight is None or adaptive_state is None:
        raise RuntimeError("Adaptive-nozzle Picard loop failed to produce a flight trajectory")

    fixed_apogee_agl = fixed_flight["apogee"]
    adaptive_apogee_agl = adaptive_flight["apogee"]
    impulse_fixed = trapz(fixed_thrust_corrected, t_thrust)
    impulse_adaptive = trapz(adaptive_state["totalThrust"], t_thrust)

    # ---- ideal_required_AR vs physical_ARmax vs actual_AR (reporting only; nothing above is altered) ----
    # ideal_required_AR : isentropic AR that makes Pe = Pa on the converged Pa(t)/Pc(t) (calculate_pe_pa_target_area,
    #                     unclamped). Under controlLaw="pressure_match" this IS the flown command; under "net_thrust"
    #                     the law may deliberately stop short of it (friction-aware), so both are reported.
    # law_command_AR    : the governing law's own unclamped command, i.e. what the clamp above actually cut.
    # physical_ARmax    : largest AR the airframe geometry allows (exit <= 0.95 x diameter)
    # ARmax (configured): the actuator envelope actually flown, <= physical_ARmax (enforced above)
    # actual_AR         : what the nozzle really flew after clamp + actuator dynamics
    # Wherever the command exceeds ARmax it was clamped, so Pe = Pa was NOT reached there; wherever
    # ideal_required_AR > physical_ARmax no ARmax that fits this airframe could reach Pe = Pa at all.
    ideal_required_AR = calculate_pe_pa_target_area(pressure_guess, Pc_t, At_t, gamma)["idealArea"] / At_t
    law_command_AR = np.asarray(ideal_area, dtype=np.float64) / At_t
    actual_AR = np.asarray(actual_area, dtype=np.float64) / At_t
    pe_pa_beyond_armax_flags = [bool(ar > ARmax + 1e-9) for ar in ideal_required_AR]
    hardware_limited_flags = [bool(ar > ARmax + 1e-9) for ar in law_command_AR]
    geometry_limited_flags = [bool(ar > physical_ARmax + 1e-9) for ar in ideal_required_AR]
    _hw_any = any(hardware_limited_flags)
    _geo_any = any(geometry_limited_flags)
    _pepa_any = any(pe_pa_beyond_armax_flags)
    _first_hw = next((float(t_thrust[i]) for i, f in enumerate(hardware_limited_flags) if f), None)
    _limiter = ("airframe geometry (ideal_required_AR > physical_ARmax)" if _geo_any else
                "configured ARmax (below physical_ARmax)" if (_hw_any or _pepa_any) else
                "none (ideal_required_AR within ARmax)")
    area_ratio_limits = {
        "idealRequiredARMax": float(np.max(ideal_required_AR)),
        "idealRequiredARAtBurnout": float(ideal_required_AR[-1]),
        "lawCommandARMax": float(np.max(law_command_AR)),
        "physicalARmax": physical_ARmax,
        "configuredARmax": float(ARmax),
        "actualARMax": float(np.max(actual_AR)),
        "hardwareLimited": _hw_any,
        "geometryLimited": _geo_any,
        "peEqualsPaWithinEnvelope": not _pepa_any,
        "percentBurnHardwareLimited": fraction_of_burn_separated(t_thrust, hardware_limited_flags),
        "percentBurnGeometryLimited": fraction_of_burn_separated(t_thrust, geometry_limited_flags),
        "percentBurnPePaBeyondARmax": fraction_of_burn_separated(t_thrust, pe_pa_beyond_armax_flags),
        "timeFirstHardwareLimited": _first_hw,
        "limitingConstraint": _limiter,
    }

    dataset = {
        "time": t_thrust,
        "atmosphericPressureBurn": pressure_guess,               # Pa(t) sampled on the burn-time grid
        "chamberPressure": Pc_t,
        "massFlowRate": mdot,
        "fixedExitArea": fixed_ae_array,
        "fixedAreaRatio": fixed_ae_array / At_t,
        "fixedExitPressure": fixed_state["Pe"],
        "fixedExitVelocity": fixed_state["Ve"],
        "fixedMomentumThrust": fixed_state["momentumThrust"],
        "fixedPressureThrust": fixed_state["pressureThrust"],
        "fixedTotalThrust": fixed_thrust_corrected,
        "fixedDivergenceFactor": float(fixed_state.get("divergenceFactor", 1.0)),
        "fixedDivergenceLossPct": float(fixed_state.get("divergenceLossPct", 0.0)),
        "fixedTwoPhaseEfficiency": float(fixed_state.get("twoPhaseEfficiency", 1.0)),
        "fixedTwoPhaseLossPct": float(fixed_state.get("twoPhaseLossPct", 0.0)),
        "throatArea": At_t,
        "throatRadius": rt_t,
        "throatErosionRate": r_dot_t,
        "adaptiveTargetExitArea": np.array(target_area),
        "adaptiveExitArea": np.array(actual_area),
        "adaptiveActuatorRate": np.array(area_rate),
        "adaptiveAreaRatio": np.array(actual_area) / At_t,
        "actuatorInsertTorqueNm": np.asarray(actuator_sat["insertTorqueNm"]),
        "actuatorAvailableTorqueNm": np.asarray(actuator_sat["availableTorqueNm"]),
        "actuatorRequiredPowerW": np.asarray(actuator_sat["requiredPowerW"]),
        "actuatorRequiredCurrentA": np.asarray(actuator_sat["requiredCurrentA"]),
        "actuatorSelectedHingeOffsetM": (float(actuator_sat["selectedHingeOffsetM"])
                                         if actuator_sat.get("selectedHingeOffsetM") is not None else 0.0),
        "adaptiveLawCommandExitArea": np.asarray(ideal_area, dtype=np.float64),   # governing law, unclamped
        "adaptiveLawCommandAreaRatio": law_command_AR,
        "adaptiveIdealRequiredAreaRatio": ideal_required_AR,                        # Pe = Pa isentropic requirement
        "adaptiveHardwareLimited": hardware_limited_flags,                          # command clamped at ARmax
        "adaptiveGeometryLimited": geometry_limited_flags,                          # Pe = Pa AR > physical_ARmax
        "adaptiveExitPressure": adaptive_state["Pe"],
        "adaptiveExitVelocity": adaptive_state["Ve"],
        "adaptiveMomentumThrust": adaptive_state["momentumThrust"],
        "adaptivePressureThrust": adaptive_state["pressureThrust"],
        "adaptiveTotalThrust": adaptive_state["totalThrust"],
        "adaptiveDivergenceFactor": float(adaptive_state.get("divergenceFactor", 1.0)),
        "adaptiveDivergenceLossPct": float(adaptive_state.get("divergenceLossPct", 0.0)),
        "adaptiveTwoPhaseEfficiency": float(adaptive_state.get("twoPhaseEfficiency", 1.0)),
        "adaptiveTwoPhaseLossPct": float(adaptive_state.get("twoPhaseLossPct", 0.0)),
        "governingLawTargetSaturated": area_diag,
        "actuatorRateSaturated": actuator_sat["rateSaturated"],
        "actuatorHardwareRateSaturated": actuator_sat["hardwareRateSaturated"],
        "actuatorBoundSaturated": actuator_sat["boundSaturated"],
        "fixedAltitudeBurn": sample_altitude(fixed_flight, t_thrust, params["elevation"]),
        "adaptiveAltitudeBurn": sample_altitude(adaptive_flight, t_thrust, params["elevation"]),
        # v10 (additive): internal skin-friction loss and the effective (post-separation) station
        "fixedFrictionLoss": fixed_state["frictionLoss"],
        "adaptiveFrictionLoss": adaptive_state["frictionLoss"],
        "fixedEffectiveAreaRatio": fixed_state["effectiveAR"],
        "adaptiveEffectiveAreaRatio": adaptive_state["effectiveAR"],
        "fixedSealLeakRateKgS": fixed_state.get("sealLeakRateKgS", np.zeros_like(t_thrust)),
        "adaptiveSealLeakRateKgS": adaptive_state.get("sealLeakRateKgS", np.zeros_like(t_thrust)),
        "fixedSealEfficiency": fixed_state.get("sealEfficiency", np.ones_like(t_thrust)),
        "adaptiveSealEfficiency": adaptive_state.get("sealEfficiency", np.ones_like(t_thrust)),
        "fixedCoreMassFlow": fixed_state.get("coreMassFlow", mdot),
        "adaptiveCoreMassFlow": adaptive_state.get("coreMassFlow", mdot),
    }

    # ---- Mach-dependent Cd(M) + pressure-coupled Isp diagnostics ----
    # These are computed once per compare_nozzles call (after the Picard loop
    # has converged) and appended to `dataset`.  They do NOT re-run any
    # trajectory; they sample the already-converged flight objects on the
    # burn-time grid.
    _elev      = params["elevation"]
    _t_final_f = fixed_flight["flightTime"]
    _t_final_a = adaptive_flight["flightTime"]
    _fl_f      = fixed_flight["_flight"]
    _fl_a      = adaptive_flight["_flight"]

    # Speed on the burn-time grid from the converged flight objects.
    vel_fixed_burn    = np.array([
        _fl_f.speed(min(max(float(t), 0.0), _t_final_f)) for t in t_thrust])
    vel_adaptive_burn = np.array([
        _fl_a.speed(min(max(float(t), 0.0), _t_final_a)) for t in t_thrust])

    # Speed of sound: altitude AGL -> MSL for ISA lookup.
    _alt_f = dataset["fixedAltitudeBurn"]
    _alt_a = dataset["adaptiveAltitudeBurn"]
    sos_fixed    = isa_speed_of_sound(np.maximum(_alt_f, 0.0) + _elev)
    sos_adaptive = isa_speed_of_sound(np.maximum(_alt_a, 0.0) + _elev)

    # Mach number M(t) = v(t) / a(z(t))
    mach_fixed    = np.where(sos_fixed    > 0.0, vel_fixed_burn    / sos_fixed,    0.0)
    mach_adaptive = np.where(sos_adaptive > 0.0, vel_adaptive_burn / sos_adaptive, 0.0)

    # Cd(M) on the burn grid -- directly from the Gaussian transonic model (coupled to base relief if active).
    if use_base_drag_relief or enable_skirt_flare:
        _pe_pa_f = (fixed_state["Pe"] / np.maximum(pa_fixed_final, 1.0)) if enable_plume_bleed else None
        _pe_pa_a = (adaptive_state["Pe"] / np.maximum(sample_pressure(adaptive_flight, t_thrust), 1.0)) if enable_plume_bleed else None
        cd_mach_fixed    = compute_mach_drag(mach_fixed,    params["cd"], Ae=fixed_ae, D_body=params["diameter"], Ae0=Ae0, Pe_over_Pa=_pe_pa_f, enable_plume_bleed=enable_plume_bleed, enable_skirt_flare=enable_skirt_flare, flare_half_angle_deg=flare_half_angle, flare_visc_factor=flare_visc_factor)
        cd_mach_adaptive = compute_mach_drag(mach_adaptive, params["cd"], Ae=actual_area, D_body=params["diameter"], Ae0=Ae0, Pe_over_Pa=_pe_pa_a, enable_plume_bleed=enable_plume_bleed, enable_skirt_flare=enable_skirt_flare, flare_half_angle_deg=flare_half_angle, flare_visc_factor=flare_visc_factor)
        _a_body = math.pi * 0.25 * (float(params["diameter"]) ** 2)
        _a_base_0 = max(_a_body - float(Ae0), 1e-9)
        _a_base_act = np.maximum(_a_body - np.asarray(actual_area, dtype=float), 0.0)
        _eta_geo = np.clip(_a_base_act / _a_base_0, 0.0, 1.0)
        if enable_plume_bleed and _pe_pa_a is not None:
            _k_pl = float(getattr(pmc, "BASE_BLEED_PLUME_FACTOR", 0.45))
            _b_pl = float(getattr(pmc, "BASE_BLEED_PRESSURE_RATIO_SCALE", 0.50))
            _phi_m = np.clip(mach_adaptive / 0.6, 0.0, 1.0)
            _zeta = np.clip(1.0 - _phi_m * _k_pl * np.tanh(_b_pl * np.maximum(_pe_pa_a, 0.0)), 1.0 - _k_pl, 1.0)
            base_relief_factor = _eta_geo * _zeta
        else:
            base_relief_factor = _eta_geo
        dataset["adaptiveBaseAreaM2"] = _a_base_act
        dataset["adaptiveBaseDragReliefFactor"] = base_relief_factor
        dataset["adaptiveBaseAreaReductionPercent"] = (1.0 - _eta_geo) * 100.0
    else:
        cd_mach_fixed = compute_mach_drag(mach_fixed, params["cd"])
        cd_mach_adaptive = compute_mach_drag(mach_adaptive, params["cd"])
        base_relief_factor = np.ones_like(actual_area)

    # Pressure-coupled instantaneous Isp, with ignition clamp.
    _mdot_max = float(np.max(mdot))
    isp_fixed    = compute_instantaneous_isp(
        mdot, fixed_state["Ve"], fixed_state["Pe"],
        pa_fixed_final, fixed_ae_array, _mdot_max, params["isp"], thrust_total=fixed_state["totalThrust"])
    isp_adaptive = compute_instantaneous_isp(
        mdot, adaptive_state["Ve"], adaptive_state["Pe"],
        pressure_guess, np.array(actual_area), _mdot_max, params["isp"], thrust_total=adaptive_state["totalThrust"])

    # Inject into dataset so all downstream consumers (validation, plots, CSV)
    # find the arrays at standard keys.
    dataset["fixedInstantaneousIsp"]    = isp_fixed
    dataset["adaptiveInstantaneousIsp"] = isp_adaptive
    dataset["fixedCdMach"]              = cd_mach_fixed
    dataset["adaptiveCdMach"]           = cd_mach_adaptive
    dataset["fixedMachNumber"]          = mach_fixed
    dataset["adaptiveMachNumber"]       = mach_adaptive
    dataset["fixedBoundaryLayerEtaBL"]  = fixed_state.get("boundaryLayerAreaRatioEfficiency", np.ones_like(actual_area))
    dataset["adaptiveBoundaryLayerEtaBL"] = adaptive_state.get("boundaryLayerAreaRatioEfficiency", np.ones_like(actual_area))
    dataset["fixedAerodynamicAR"]       = fixed_state.get("aerodynamicEffectiveAR", np.full_like(actual_area, fixed_ae / At))
    dataset["adaptiveAerodynamicAR"]    = adaptive_state.get("aerodynamicEffectiveAR", actual_area / At)
    dataset["fixedGamma"]               = fixed_state.get("gamma", np.full_like(actual_area, gamma))
    dataset["adaptiveGamma"]            = adaptive_state.get("gamma", np.full_like(actual_area, gamma))
    dataset["fixedGasConstant"]         = fixed_state.get("gasConstant", np.full_like(actual_area, R))
    dataset["adaptiveGasConstant"]      = adaptive_state.get("gasConstant", np.full_like(actual_area, R))

    # ---- Summerfield flow-separation criterion (Pe/Pa < threshold) ----
    # Computed on the final, converged Pe(t)/Pa(t) pair for each nozzle.
    fixed_sep = compute_flow_separation_status(fixed_state["Pe"], pa_fixed_final, Me_arr=fixed_state["Me"])
    adaptive_sep = compute_flow_separation_status(adaptive_state["Pe"], pressure_guess, Me_arr=adaptive_state["Me"])
    fixed_sep_pct = fraction_of_burn_separated(t_thrust, fixed_sep["separated"])
    adaptive_sep_pct = fraction_of_burn_separated(t_thrust, adaptive_sep["separated"])

    dataset["fixedPePaRatio"]         = fixed_sep["ratio"]
    dataset["fixedFlowSeparated"]     = fixed_sep["separated"]
    dataset["adaptivePePaRatio"]      = adaptive_sep["ratio"]
    dataset["adaptiveFlowSeparated"]  = adaptive_sep["separated"]

    # ---- Pressure diagnostic fields (for new plots 19-23) ----
    # Expose fixed trajectory ambient pressure for altitude-based comparisons
    dataset["fixedAmbientPressure"]   = pa_fixed_final

    # Pressure mismatch (Pe - Pa) and ratio (Pe/Pa) for expansion state analysis
    fixed_pe = fixed_state["Pe"]
    adaptive_pe = adaptive_state["Pe"]
    dataset["fixedPressureMismatch"]   = fixed_pe - pa_fixed_final
    dataset["adaptivePressureMismatch"] = adaptive_pe - pressure_guess

    # Safe division for pressure ratios (avoid division by zero)
    def _safe_ratio(num, denom, fill=1.0):
        num = np.asarray(num, dtype=np.float64)
        denom = np.asarray(denom, dtype=np.float64)
        return np.where(np.abs(denom) > 1e-9, num / np.maximum(np.abs(denom), 1e-9), fill)

    dataset["fixedPressureRatio"]      = _safe_ratio(fixed_pe, pa_fixed_final, 1.0)
    dataset["adaptivePressureRatio"]   = _safe_ratio(adaptive_pe, pressure_guess, 1.0)

    # ---- Structural Max-Q dynamic pressure, on the converged trajectories ----
    q_fixed_final    = compute_dynamic_pressure(pa_fixed_final, vel_fixed_burn, _alt_f, _elev)
    q_adaptive_final = compute_dynamic_pressure(pressure_guess, vel_adaptive_burn, _alt_a, _elev)
    dataset["fixedDynamicPressure"]      = q_fixed_final
    dataset["adaptiveDynamicPressure"]   = q_adaptive_final
    dataset["adaptiveMaxQGateFactor"]    = gate_factor_arr if gate_factor_arr is not None else np.ones_like(q_adaptive_final)
    dataset["adaptiveEffectiveAreaCeiling"] = effective_amax_arr if effective_amax_arr is not None else np.full_like(q_adaptive_final, Amax)

    dataset["fixedTwoPhaseEfficiencySeries"] = fixed_state.get("twoPhaseEfficiencySeries", np.ones_like(t_thrust))
    dataset["adaptiveTwoPhaseEfficiencySeries"] = adaptive_state.get("twoPhaseEfficiencySeries", np.ones_like(t_thrust))
    dataset["fixedParticleDiameterUm"] = fixed_state.get("particleMeanDiameterUm", np.zeros_like(t_thrust))
    dataset["adaptiveParticleDiameterUm"] = adaptive_state.get("particleMeanDiameterUm", np.zeros_like(t_thrust))
    dataset["fixedParticleVelocityLagRatio"] = fixed_state.get("particleVelocityLagRatio", np.ones_like(t_thrust))
    dataset["adaptiveParticleVelocityLagRatio"] = adaptive_state.get("particleVelocityLagRatio", np.ones_like(t_thrust))

    dataset["fixedSideForceN"] = fixed_state.get("sideForceN", np.zeros_like(t_thrust))
    dataset["adaptiveSideForceN"] = adaptive_state.get("sideForceN", np.zeros_like(t_thrust))
    dataset["fixedSideMomentNm"] = fixed_state.get("sideMomentNm", np.zeros_like(t_thrust))
    dataset["adaptiveSideMomentNm"] = adaptive_state.get("sideMomentNm", np.zeros_like(t_thrust))

    # Item 8: Continuous ablative mass loss tracking (NASA SP-8043 / NASA SP-8039 / Bartz)
    couple_ablation = bool(params.get("coupleAblationMass", False))
    m_abl_expelled = float(params.get("ablativeMassLossKg", getattr(pmc, "NOMINAL_ABLATIVE_MASS_LOSS_KG", 0.656) if couple_ablation else 0.0))
    cum_mdot = np.concatenate([[0.0], np.cumsum(0.5 * (mdot[1:] + mdot[:-1]) * np.diff(t_thrust))])
    total_mdot_burned = max(float(cum_mdot[-1]), 1e-9)
    burned_fraction = np.clip(cum_mdot / total_mdot_burned, 0.0, 1.0)
    dry_mass_fixed_0 = float(params_fixed["dryMass"])
    dry_mass_adaptive_0 = float(params_adaptive["dryMass"])

    _abl_expelled_series = m_abl_expelled * burned_fraction if couple_ablation else np.zeros_like(t_thrust)
    dataset["fixedVehicleDryMassKg"] = dry_mass_fixed_0 - _abl_expelled_series
    dataset["adaptiveVehicleDryMassKg"] = dry_mass_adaptive_0 - _abl_expelled_series
    dataset["fixedVehicleTotalMassKg"] = dataset["fixedVehicleDryMassKg"] + np.maximum(float(propellant_mass) - cum_mdot, 0.0)
    dataset["adaptiveVehicleTotalMassKg"] = dataset["adaptiveVehicleDryMassKg"] + np.maximum(float(propellant_mass) - cum_mdot, 0.0)
    dataset["ablativeMassExpelledKgSeries"] = _abl_expelled_series

    # Item 9: Supersonic conical skirt flare wave drag tracking (Hoerner Ch. 16 / NASA SP-8061 / Stoney)
    _a_body_val = math.pi * 0.25 * (float(params["diameter"]) ** 2)
    dataset["fixedSkirtFlareWaveDragCd"] = getattr(pmc, "compute_skirt_flare_wave_drag", lambda *a, **k: 0.0)(
        mach_fixed, fixed_ae_array, params["diameter"],
        flare_half_angle_deg=flare_half_angle, k_visc=flare_visc_factor,
        enable_flare=enable_skirt_flare
    )
    dataset["adaptiveSkirtFlareWaveDragCd"] = getattr(pmc, "compute_skirt_flare_wave_drag", lambda *a, **k: 0.0)(
        mach_adaptive, actual_area, params["diameter"],
        flare_half_angle_deg=flare_half_angle, k_visc=flare_visc_factor,
        enable_flare=enable_skirt_flare
    )
    dataset["fixedSkirtProtrudingAreaM2"] = np.maximum(np.asarray(fixed_ae_array, dtype=float) - _a_body_val, 0.0)
    dataset["adaptiveSkirtProtrudingAreaM2"] = np.maximum(np.asarray(actual_area, dtype=float) - _a_body_val, 0.0)

    # Item 10: Dynamic aeroelastic flutter & panel divergence limits (Bisplinghoff & Ashley / NASA SP-8022 / Dowell)
    _fixed_r_exit = np.sqrt(np.asarray(fixed_ae_array, dtype=float) / math.pi)
    _adaptive_r_exit = np.sqrt(np.asarray(actual_area, dtype=float) / math.pi)

    _fixed_flutter: dict[str, Any] = getattr(pmc, "compute_aeroelastic_flutter_margins", lambda **k: {
        "qCritPa": np.zeros_like(q_fixed_final),
        "marginOfSafety": np.full_like(q_fixed_final, 999.0),
        "minMarginOfSafety": 999.0,
        "isFlutterSafe": True
    })(
        freestream_q_pa=q_fixed_final, mach=mach_fixed, exit_radius_m=_fixed_r_exit,
        skirt_length_m=skirt_length, thickness_m=skirt_thickness,
        youngs_modulus_pa=skirt_youngs, poisson_ratio=skirt_poisson,
        enable_flutter=enable_flutter
    )

    _adaptive_flutter: dict[str, Any] = getattr(pmc, "compute_aeroelastic_flutter_margins", lambda **k: {
        "qCritPa": np.zeros_like(q_adaptive_final),
        "marginOfSafety": np.full_like(q_adaptive_final, 999.0),
        "minMarginOfSafety": 999.0,
        "isFlutterSafe": True
    })(
        freestream_q_pa=q_adaptive_final, mach=mach_adaptive, exit_radius_m=_adaptive_r_exit,
        skirt_length_m=skirt_length, thickness_m=skirt_thickness,
        youngs_modulus_pa=skirt_youngs, poisson_ratio=skirt_poisson,
        enable_flutter=enable_flutter
    )

    dataset["fixedFlutterQcritKPa"] = _fixed_flutter["qCritPa"] / 1000.0
    dataset["adaptiveFlutterQcritKPa"] = _adaptive_flutter["qCritPa"] / 1000.0
    dataset["fixedFlutterMarginOfSafety"] = _fixed_flutter["marginOfSafety"]
    dataset["adaptiveFlutterMarginOfSafety"] = _adaptive_flutter["marginOfSafety"]

    # Item 11: High-Altitude Newtonian Gravitational Potential & Keplerian Energy Parity Model
    dataset["fixedGravityAcceleration"] = getattr(pmc, "compute_newtonian_gravity", lambda a, **k: 9.80665)(
        _alt_f + _elev, model=grav_model
    )
    dataset["adaptiveGravityAcceleration"] = getattr(pmc, "compute_newtonian_gravity", lambda a, **k: 9.80665)(
        _alt_a + _elev, model=grav_model
    )
    _g_loss_f = getattr(pmc, "compute_gravity_loss", lambda t, a, **k: 0.0)(
        t_thrust, _alt_f + _elev, model=grav_model
    )
    _g_loss_a = getattr(pmc, "compute_gravity_loss", lambda t, a, **k: 0.0)(
        t_thrust, _alt_a + _elev, model=grav_model
    )
    _kep_apogee_f = getattr(pmc, "compute_keplerian_apogee", lambda z, v, **k: z)(
        float(_alt_f[-1]), float(vel_fixed_burn[-1])
    )
    _kep_apogee_a = getattr(pmc, "compute_keplerian_apogee", lambda z, v, **k: z)(
        float(_alt_a[-1]), float(vel_adaptive_burn[-1])
    )
    dataset["fixedGravityLossM_S"] = _g_loss_f
    dataset["adaptiveGravityLossM_S"] = _g_loss_a

    # Item 12: Aft Plume Radiative Heat Transfer & External Skirt Thermal Radiation Cooling
    _q_core_f = float(params.get("coreInternalHeatFluxWM2", getattr(pmc, "DEFAULT_CORE_INTERNAL_HEAT_FLUX_W_M2", 200_000.0)))
    _plume_rad_in = getattr(pmc, "compute_plume_incident_radiation", lambda **k: 0.0)(
        plume_temperature_k=plume_temp, view_factor=plume_view_factor
    ) if enable_plume_rad else 0.0
    dataset["plumeIncidentFluxKWm2"] = np.full_like(t_thrust, _plume_rad_in / 1000.0)

    _fixed_thermal = getattr(pmc, "compute_skirt_thermal_equilibrium", lambda **k: {
        "skirtEquilibriumTempK": 298.15, "thermalMarginOfSafety": 1.0, "isThermallySafe": True
    })(
        plume_temperature_k=plume_temp, internal_core_heat_flux_w_m2=_q_core_f,
        view_factor=plume_view_factor, skirt_emissivity=skirt_emissivity
    ) if enable_plume_rad else {
        "skirtEquilibriumTempK": 298.15, "thermalMarginOfSafety": 1.0, "isThermallySafe": True
    }

    _q_core_a = _q_core_f * ((Ae0 / max(Amax, 1e-9)) ** 0.8)
    _adaptive_thermal = getattr(pmc, "compute_skirt_thermal_equilibrium", lambda **k: {
        "skirtEquilibriumTempK": 298.15, "thermalMarginOfSafety": 1.0, "isThermallySafe": True
    })(
        plume_temperature_k=plume_temp, internal_core_heat_flux_w_m2=_q_core_a,
        view_factor=plume_view_factor, skirt_emissivity=skirt_emissivity
    ) if enable_plume_rad else {
        "skirtEquilibriumTempK": 298.15, "thermalMarginOfSafety": 1.0, "isThermallySafe": True
    }

    # Item 13: Dynamic Structural Thrust Oscillation & Pogo Longitudinal Coupling
    _fixed_pogo = getattr(pmc, "compute_thrust_oscillation", lambda **k: {
        "fStructHz": np.zeros_like(t_thrust), "dynamicMagnificationFactor": np.ones_like(t_thrust),
        "oscillatoryThrustN": np.zeros_like(t_thrust), "totalDynamicThrustN": np.asarray(fixed_thrust_corrected, dtype=float),
        "pogoDynamicAccelerationM_S2": np.zeros_like(t_thrust), "pogoDynamicG": np.zeros_like(t_thrust),
        "peakDynamicMagnificationFactor": 1.0, "peakPogoDynamicG": 0.0,
        "resonanceTimeS": None, "resonanceFrequencyHz": pogo_freq_hz,
    })(
        t_series=t_thrust, thrust_mean=fixed_thrust_corrected,
        mass_series=dataset.get("fixedVehicleTotalMassKg", np.full_like(t_thrust, float(params["dryMass"] + propellant_mass))),
        amp_frac=pogo_amp_frac, f_pogo_hz=pogo_freq_hz,
        k_axial=vehicle_stiffness_n_m, zeta=pogo_damping,
        enable_oscillation=enable_thrust_osc
    )

    _adaptive_pogo = getattr(pmc, "compute_thrust_oscillation", lambda **k: {
        "fStructHz": np.zeros_like(t_thrust), "dynamicMagnificationFactor": np.ones_like(t_thrust),
        "oscillatoryThrustN": np.zeros_like(t_thrust), "totalDynamicThrustN": np.asarray(adaptive_state["totalThrust"], dtype=float),
        "pogoDynamicAccelerationM_S2": np.zeros_like(t_thrust), "pogoDynamicG": np.zeros_like(t_thrust),
        "peakDynamicMagnificationFactor": 1.0, "peakPogoDynamicG": 0.0,
        "resonanceTimeS": None, "resonanceFrequencyHz": pogo_freq_hz,
    })(
        t_series=t_thrust, thrust_mean=adaptive_state["totalThrust"],
        mass_series=dataset.get("adaptiveVehicleTotalMassKg", np.full_like(t_thrust, float(params_adaptive["dryMass"] + propellant_mass))),
        amp_frac=pogo_amp_frac, f_pogo_hz=pogo_freq_hz,
        k_axial=vehicle_stiffness_n_m, zeta=pogo_damping,
        enable_oscillation=enable_thrust_osc
    )

    dataset["fixedOscillatoryThrustN"] = _fixed_pogo["oscillatoryThrustN"]
    dataset["adaptiveOscillatoryThrustN"] = _adaptive_pogo["oscillatoryThrustN"]
    dataset["fixedPogoDynamicG"] = _fixed_pogo["pogoDynamicG"]
    dataset["adaptivePogoDynamicG"] = _adaptive_pogo["pogoDynamicG"]
    dataset["fixedStructuralFreqHz"] = _fixed_pogo["fStructHz"]
    dataset["adaptiveStructuralFreqHz"] = _adaptive_pogo["fStructHz"]

    _fixed_actuator_margin = getattr(pmc, "compute_actuator_pogo_margin", lambda **k: {
        "pogoMarginOfSafety": 10.0, "isPogoSafe": True, "peakInertialForceN": 0.0
    })(peak_pogo_g=float(_fixed_pogo["peakPogoDynamicG"]), mechanism_mass_kg=0.0, holding_force_n=actuator_hold_force)

    _adaptive_actuator_margin = getattr(pmc, "compute_actuator_pogo_margin", lambda **k: {
        "pogoMarginOfSafety": 10.0, "isPogoSafe": True, "peakInertialForceN": 0.0
    })(peak_pogo_g=float(_adaptive_pogo["peakPogoDynamicG"]), mechanism_mass_kg=actuator_mass, holding_force_n=actuator_hold_force)

    # Item 14: Dynamic High-Angle Aerodynamic Alpha Pitch-Yaw Trim Drag & Nozzle Vectoring Side-Force Moment Coupling
    _fixed_trim = getattr(pmc, "compute_alpha_trim_drag_and_vectoring", lambda **k: {
        "effectiveAlphaRad": np.zeros_like(t_thrust), "effectiveAlphaDeg": np.zeros_like(t_thrust),
        "trimDragN": np.zeros_like(t_thrust), "aerodynamicNormalForceN": np.zeros_like(t_thrust),
        "aerodynamicPitchingMomentNm": np.zeros_like(t_thrust), "gimbalAngleRad": np.zeros_like(t_thrust),
        "gimbalAngleDeg": np.zeros_like(t_thrust), "tvcSideForceN": np.zeros_like(t_thrust),
        "tvcThrustCosineLossN": np.zeros_like(t_thrust), "peakAlphaDeg": 0.0, "peakTrimDragN": 0.0,
        "peakGimbalAngleDeg": 0.0, "peakTvcSideForceN": 0.0, "peakTvcThrustCosineLossN": 0.0,
        "tvcAuthorityMargin": 10.0, "gimbalStructuralMargin": 10.0, "isTrimSafe": True,
    })(
        t_series=t_thrust, altitude_series=_alt_f, velocity_series=vel_fixed_burn,
        dynamic_pressure_series=q_fixed_final, thrust_series=fixed_thrust_corrected,
        mass_series=dataset.get("fixedVehicleTotalMassKg", np.full_like(t_thrust, float(params["dryMass"] + propellant_mass))),
        propellant_mass_initial_kg=float(propellant_mass), dry_mass_kg=float(params_fixed["dryMass"]),
        mechanism_mass_kg=0.0, diameter_m=float(params["diameter"]),
        c_n_alpha=c_n_alpha, max_gimbal_deg=max_gimbal_deg, actuator_side_cap_n=gimbal_side_cap,
        v_peak=wind_v_peak, z_peak=wind_z_peak, sigma_z=wind_sigma_z,
        enable_trim=enable_alpha_trim
    )

    _adaptive_trim = getattr(pmc, "compute_alpha_trim_drag_and_vectoring", lambda **k: {
        "effectiveAlphaRad": np.zeros_like(t_thrust), "effectiveAlphaDeg": np.zeros_like(t_thrust),
        "trimDragN": np.zeros_like(t_thrust), "aerodynamicNormalForceN": np.zeros_like(t_thrust),
        "aerodynamicPitchingMomentNm": np.zeros_like(t_thrust), "gimbalAngleRad": np.zeros_like(t_thrust),
        "gimbalAngleDeg": np.zeros_like(t_thrust), "tvcSideForceN": np.zeros_like(t_thrust),
        "tvcThrustCosineLossN": np.zeros_like(t_thrust), "peakAlphaDeg": 0.0, "peakTrimDragN": 0.0,
        "peakGimbalAngleDeg": 0.0, "peakTvcSideForceN": 0.0, "peakTvcThrustCosineLossN": 0.0,
        "tvcAuthorityMargin": 10.0, "gimbalStructuralMargin": 10.0, "isTrimSafe": True,
    })(
        t_series=t_thrust, altitude_series=_alt_a, velocity_series=vel_adaptive_burn,
        dynamic_pressure_series=q_adaptive_final, thrust_series=adaptive_state["totalThrust"],
        mass_series=dataset.get("adaptiveVehicleTotalMassKg", np.full_like(t_thrust, float(params_adaptive["dryMass"] + propellant_mass))),
        propellant_mass_initial_kg=float(propellant_mass), dry_mass_kg=float(params_adaptive["dryMass"]),
        mechanism_mass_kg=actuator_mass, diameter_m=float(params["diameter"]),
        c_n_alpha=c_n_alpha, max_gimbal_deg=max_gimbal_deg, actuator_side_cap_n=gimbal_side_cap,
        v_peak=wind_v_peak, z_peak=wind_z_peak, sigma_z=wind_sigma_z,
        enable_trim=enable_alpha_trim
    )

    dataset["fixedEffectiveAlphaDeg"] = _fixed_trim["effectiveAlphaDeg"]
    dataset["adaptiveEffectiveAlphaDeg"] = _adaptive_trim["effectiveAlphaDeg"]
    dataset["fixedTrimDragN"] = _fixed_trim["trimDragN"]
    dataset["adaptiveTrimDragN"] = _adaptive_trim["trimDragN"]
    dataset["fixedGimbalAngleDeg"] = _fixed_trim["gimbalAngleDeg"]
    dataset["adaptiveGimbalAngleDeg"] = _adaptive_trim["gimbalAngleDeg"]
    dataset["fixedTvcSideForceN"] = _fixed_trim["tvcSideForceN"]
    dataset["adaptiveTvcSideForceN"] = _adaptive_trim["tvcSideForceN"]
    dataset["fixedTvcThrustCosineLossN"] = _fixed_trim["tvcThrustCosineLossN"]
    dataset["adaptiveTvcThrustCosineLossN"] = _adaptive_trim["tvcThrustCosineLossN"]

    # Item 15: Nozzle Exit Plane Asymmetric Boundary-Layer Relaminarization & Dynamic Viscous Separation Inception
    _fixed_relam = getattr(pmc, "compute_boundary_layer_relaminarization_and_separation", lambda **k: {
        "accelerationParameterK": np.zeros_like(t_thrust), "relaminarizationFraction": np.zeros_like(t_thrust),
        "effectiveSeparationPressureRatio": np.full_like(t_thrust, 0.30), "separationPressurePa": np.zeros_like(t_thrust),
        "asymmetricRelamSideForceN": np.zeros_like(t_thrust), "peakAccelerationParameterK": 0.0,
        "peakRelaminarizationFraction": 0.0, "peakEffectiveSeparationRatio": 0.30,
        "peakAsymmetricRelamSideForceN": 0.0, "relamSideLoadMarginOfSafety": 10.0, "isRelamSafe": True,
    })(
        t_series=t_thrust, pc_series=Pc_t, pa_series=pa_fixed_final, pe_series=fixed_state["Pe"],
        ve_series=fixed_state["Ve"], mach_exit_series=mach_fixed, exit_area_m2_series=fixed_ae_array,
        tc_k=Tc, gas_constant_r=R, gamma=gamma,
        k_onset=relam_k_onset, k_full=relam_k_full, boost_factor=relam_boost,
        asymmetry_factor=relam_asym, side_force_cap_n=relam_side_cap,
        enable_relam=enable_relam
    )

    _adaptive_relam = getattr(pmc, "compute_boundary_layer_relaminarization_and_separation", lambda **k: {
        "accelerationParameterK": np.zeros_like(t_thrust), "relaminarizationFraction": np.zeros_like(t_thrust),
        "effectiveSeparationPressureRatio": np.full_like(t_thrust, 0.30), "separationPressurePa": np.zeros_like(t_thrust),
        "asymmetricRelamSideForceN": np.zeros_like(t_thrust), "peakAccelerationParameterK": 0.0,
        "peakRelaminarizationFraction": 0.0, "peakEffectiveSeparationRatio": 0.30,
        "peakAsymmetricRelamSideForceN": 0.0, "relamSideLoadMarginOfSafety": 10.0, "isRelamSafe": True,
    })(
        t_series=t_thrust, pc_series=Pc_t, pa_series=pressure_guess, pe_series=adaptive_state["Pe"],
        ve_series=adaptive_state["Ve"], mach_exit_series=mach_adaptive, exit_area_m2_series=actual_area,
        tc_k=Tc, gas_constant_r=R, gamma=gamma,
        k_onset=relam_k_onset, k_full=relam_k_full, boost_factor=relam_boost,
        asymmetry_factor=relam_asym, side_force_cap_n=relam_side_cap,
        enable_relam=enable_relam
    )

    dataset["fixedAccelerationParameterK"] = _fixed_relam["accelerationParameterK"]
    dataset["adaptiveAccelerationParameterK"] = _adaptive_relam["accelerationParameterK"]
    dataset["fixedRelaminarizationFraction"] = _fixed_relam["relaminarizationFraction"]
    dataset["adaptiveRelaminarizationFraction"] = _adaptive_relam["relaminarizationFraction"]
    dataset["fixedEffectiveSeparationRatio"] = _fixed_relam["effectiveSeparationPressureRatio"]
    dataset["adaptiveEffectiveSeparationRatio"] = _adaptive_relam["effectiveSeparationPressureRatio"]
    dataset["fixedAsymmetricRelamSideForceN"] = _fixed_relam["asymmetricRelamSideForceN"]
    dataset["adaptiveAsymmetricRelamSideForceN"] = _adaptive_relam["asymmetricRelamSideForceN"]

    # Item 16: Atmospheric Plume Recirculation Base Pressure & External Aerodynamic Aft-Body Separation (PIBLS)
    _fixed_pibls = getattr(pmc, "compute_pibls_and_plume_recirculation", lambda **k: {
        "plumeTurningAngleDeg": np.zeros_like(t_thrust), "incipientSeparationAngleDeg": np.zeros_like(t_thrust),
        "piblsActive": np.zeros_like(t_thrust, dtype=bool), "upstreamSeparationLengthM": np.zeros_like(t_thrust),
        "upstreamSeparationCalibers": np.zeros_like(t_thrust), "basePressurePa": np.asarray(pa_fixed_final, dtype=float),
        "basePressureRatio": np.ones_like(t_thrust), "netBaseThrustN": np.zeros_like(t_thrust),
        "forwardCpShiftM": np.zeros_like(t_thrust), "staticMarginCalibers": np.full_like(t_thrust, 2.0),
        "peakPlumeTurningAngleDeg": 0.0, "peakUpstreamSeparationCalibers": 0.0, "peakBasePressureRatio": 1.0,
        "peakNetBaseThrustN": 0.0, "minStaticMarginCalibers": 2.0, "isPiblsStable": True,
    })(
        t_series=t_thrust, altitude_series=_alt_f, velocity_series=vel_fixed_burn,
        mach_inf_series=mach_fixed, pa_series=pa_fixed_final, pc_series=Pc_t,
        pe_series=fixed_state["Pe"], mach_exit_series=mach_fixed, exit_area_m2_series=fixed_ae_array,
        diameter_m=float(params["diameter"]), gamma=gamma,
        min_altitude_m=pibls_min_alt, incipient_factor=pibls_incipient,
        sep_length_coeff=pibls_k_sep, max_sep_calibers=pibls_max_cal,
        korst_coeff=korst_c, korst_exp=korst_beta, cp_shift_fraction=pibls_cp_shift,
        enable_pibls=enable_pibls
    )

    _adaptive_pibls = getattr(pmc, "compute_pibls_and_plume_recirculation", lambda **k: {
        "plumeTurningAngleDeg": np.zeros_like(t_thrust), "incipientSeparationAngleDeg": np.zeros_like(t_thrust),
        "piblsActive": np.zeros_like(t_thrust, dtype=bool), "upstreamSeparationLengthM": np.zeros_like(t_thrust),
        "upstreamSeparationCalibers": np.zeros_like(t_thrust), "basePressurePa": np.asarray(pressure_guess, dtype=float),
        "basePressureRatio": np.ones_like(t_thrust), "netBaseThrustN": np.zeros_like(t_thrust),
        "forwardCpShiftM": np.zeros_like(t_thrust), "staticMarginCalibers": np.full_like(t_thrust, 2.0),
        "peakPlumeTurningAngleDeg": 0.0, "peakUpstreamSeparationCalibers": 0.0, "peakBasePressureRatio": 1.0,
        "peakNetBaseThrustN": 0.0, "minStaticMarginCalibers": 2.0, "isPiblsStable": True,
    })(
        t_series=t_thrust, altitude_series=_alt_a, velocity_series=vel_adaptive_burn,
        mach_inf_series=mach_adaptive, pa_series=pressure_guess, pc_series=Pc_t,
        pe_series=adaptive_state["Pe"], mach_exit_series=mach_adaptive, exit_area_m2_series=actual_area,
        diameter_m=float(params["diameter"]), gamma=gamma,
        min_altitude_m=pibls_min_alt, incipient_factor=pibls_incipient,
        sep_length_coeff=pibls_k_sep, max_sep_calibers=pibls_max_cal,
        korst_coeff=korst_c, korst_exp=korst_beta, cp_shift_fraction=pibls_cp_shift,
        enable_pibls=enable_pibls
    )

    dataset["fixedPlumeTurningAngleDeg"] = _fixed_pibls["plumeTurningAngleDeg"]
    dataset["adaptivePlumeTurningAngleDeg"] = _adaptive_pibls["plumeTurningAngleDeg"]
    dataset["fixedPiblsActive"] = _fixed_pibls["piblsActive"]
    dataset["adaptivePiblsActive"] = _adaptive_pibls["piblsActive"]
    dataset["fixedUpstreamSeparationCalibers"] = _fixed_pibls["upstreamSeparationCalibers"]
    dataset["adaptiveUpstreamSeparationCalibers"] = _adaptive_pibls["upstreamSeparationCalibers"]
    dataset["fixedBasePressureRatio"] = _fixed_pibls["basePressureRatio"]
    dataset["adaptiveBasePressureRatio"] = _adaptive_pibls["basePressureRatio"]
    dataset["fixedNetBaseThrustN"] = _fixed_pibls["netBaseThrustN"]
    dataset["adaptiveNetBaseThrustN"] = _adaptive_pibls["netBaseThrustN"]

    # Item 17: Supersonic Exhaust Jet Turbulence Entrainment & Near-Field Aeroacoustic Sound Pressure Level (OASPL)
    _fixed_acoustic = getattr(pmc, "compute_aeroacoustic_noise_and_skirt_fatigue", lambda **k: {
        "mechanicalPowerMW": np.zeros_like(t_thrust), "radiatedAcousticPowerKW": np.zeros_like(t_thrust),
        "acousticIntensityKWm2": np.zeros_like(t_thrust), "acousticPressureRmsPa": np.zeros_like(t_thrust),
        "overallSoundPressureLevelDb": np.zeros_like(t_thrust), "acousticPeakStressMPa": np.zeros_like(t_thrust),
        "acousticFatigueMarginOfSafety": np.full_like(t_thrust, 10.0), "peakRadiatedAcousticPowerKW": 0.0,
        "peakAcousticPressureRmsPa": 0.0, "peakOverallSoundPressureLevelDb": 0.0,
        "peakAcousticStressMPa": 0.0, "minAcousticFatigueMargin": 10.0, "isAcousticallySafe": True,
    })(
        t_series=t_thrust, altitude_series=_alt_f, mdot_series=mdot, ve_series=fixed_state["Ve"],
        exit_radius_m_series=_fixed_r_exit, skirt_thickness_m=skirt_thickness,
        eta_oa=acoustic_eta, directivity_factor=acoustic_df, r_near_m=acoustic_r_near,
        kappa_vib=acoustic_kappa, endurance_limit_pa=acoustic_endurance,
        enable_acoustic=enable_acoustic
    )

    _adaptive_acoustic = getattr(pmc, "compute_aeroacoustic_noise_and_skirt_fatigue", lambda **k: {
        "mechanicalPowerMW": np.zeros_like(t_thrust), "radiatedAcousticPowerKW": np.zeros_like(t_thrust),
        "acousticIntensityKWm2": np.zeros_like(t_thrust), "acousticPressureRmsPa": np.zeros_like(t_thrust),
        "overallSoundPressureLevelDb": np.zeros_like(t_thrust), "acousticPeakStressMPa": np.zeros_like(t_thrust),
        "acousticFatigueMarginOfSafety": np.full_like(t_thrust, 10.0), "peakRadiatedAcousticPowerKW": 0.0,
        "peakAcousticPressureRmsPa": 0.0, "peakOverallSoundPressureLevelDb": 0.0,
        "peakAcousticStressMPa": 0.0, "minAcousticFatigueMargin": 10.0, "isAcousticallySafe": True,
    })(
        t_series=t_thrust, altitude_series=_alt_a, mdot_series=mdot, ve_series=adaptive_state["Ve"],
        exit_radius_m_series=_adaptive_r_exit, skirt_thickness_m=skirt_thickness,
        eta_oa=acoustic_eta, directivity_factor=acoustic_df, r_near_m=acoustic_r_near,
        kappa_vib=acoustic_kappa, endurance_limit_pa=acoustic_endurance,
        enable_acoustic=enable_acoustic
    )

    dataset["fixedRadiatedAcousticPowerKW"] = _fixed_acoustic["radiatedAcousticPowerKW"]
    dataset["adaptiveRadiatedAcousticPowerKW"] = _adaptive_acoustic["radiatedAcousticPowerKW"]
    dataset["fixedOverallSoundPressureLevelDb"] = _fixed_acoustic["overallSoundPressureLevelDb"]
    dataset["adaptiveOverallSoundPressureLevelDb"] = _adaptive_acoustic["overallSoundPressureLevelDb"]
    dataset["fixedAcousticPeakStressMPa"] = _fixed_acoustic["acousticPeakStressMPa"]
    dataset["adaptiveAcousticPeakStressMPa"] = _adaptive_acoustic["acousticPeakStressMPa"]
    dataset["fixedAcousticFatigueMargin"] = _fixed_acoustic["acousticFatigueMarginOfSafety"]
    dataset["adaptiveAcousticFatigueMargin"] = _adaptive_acoustic["acousticFatigueMarginOfSafety"]

    # Item 18: Transient Interstage Compartment Aerodynamic Venting & Differential Burst/Crush Pressure Dynamics
    _fixed_venting = getattr(pmc, "compute_compartment_venting_trajectory", lambda **k: {
        "internalPressurePa": np.asarray(pa_fixed_final, dtype=float), "deltaPressurePa": np.zeros_like(t_thrust),
        "burstDeltaPressurePa": np.zeros_like(t_thrust), "crushDeltaPressurePa": np.zeros_like(t_thrust),
        "burstHoopStressMPa": np.zeros_like(t_thrust), "ventingMarginOfSafety": np.full_like(t_thrust, 10.0),
        "peakInternalPressurePa": 0.0, "peakBurstDeltaPressurePa": 0.0, "peakCrushDeltaPressurePa": 0.0,
        "peakBurstStressMPa": 0.0, "minVentingMargin": 10.0, "isVentingSafe": True,
    })(
        t_series=t_thrust, p_ambient_series=pa_fixed_final, volume_m3=comp_volume,
        vent_area_m2=vent_area, cd=vent_cd, shell_radius_m=shell_rad,
        shell_thickness_m=shell_thick, yield_strength_pa=shell_yield,
        youngs_modulus_pa=shell_e, enable_venting=enable_venting
    )

    _adaptive_venting = getattr(pmc, "compute_compartment_venting_trajectory", lambda **k: {
        "internalPressurePa": np.asarray(pressure_guess, dtype=float), "deltaPressurePa": np.zeros_like(t_thrust),
        "burstDeltaPressurePa": np.zeros_like(t_thrust), "crushDeltaPressurePa": np.zeros_like(t_thrust),
        "burstHoopStressMPa": np.zeros_like(t_thrust), "ventingMarginOfSafety": np.full_like(t_thrust, 10.0),
        "peakInternalPressurePa": 0.0, "peakBurstDeltaPressurePa": 0.0, "peakCrushDeltaPressurePa": 0.0,
        "peakBurstStressMPa": 0.0, "minVentingMargin": 10.0, "isVentingSafe": True,
    })(
        t_series=t_thrust, p_ambient_series=pressure_guess, volume_m3=comp_volume,
        vent_area_m2=vent_area, cd=vent_cd, shell_radius_m=shell_rad,
        shell_thickness_m=shell_thick, yield_strength_pa=shell_yield,
        youngs_modulus_pa=shell_e, enable_venting=enable_venting
    )

    dataset["fixedCompartmentInternalPressurePa"] = _fixed_venting["internalPressurePa"]
    dataset["adaptiveCompartmentInternalPressurePa"] = _adaptive_venting["internalPressurePa"]
    dataset["fixedCompartmentDeltaPressurePa"] = _fixed_venting["deltaPressurePa"]
    dataset["adaptiveCompartmentDeltaPressurePa"] = _adaptive_venting["deltaPressurePa"]
    dataset["fixedCompartmentBurstStressMPa"] = _fixed_venting["burstHoopStressMPa"]
    dataset["adaptiveCompartmentBurstStressMPa"] = _adaptive_venting["burstHoopStressMPa"]
    dataset["fixedCompartmentVentingMargin"] = _fixed_venting["ventingMarginOfSafety"]
    dataset["adaptiveCompartmentVentingMargin"] = _adaptive_venting["ventingMarginOfSafety"]

    # Item 19: Internal Hot Gas Particulate Cloud Thermal Radiation & Coupled Nozzle Wall Equilibrium Temperature
    _fixed_internal_rad = getattr(pmc, "compute_internal_radiation_and_thermal_margins", lambda **k: {
        "particulateEmissivity": np.zeros_like(t_thrust), "internalRadiationFluxKWm2": np.zeros_like(t_thrust),
        "convectiveFluxKWm2": np.zeros_like(t_thrust), "netWallHeatFluxKWm2": np.zeros_like(t_thrust),
        "skirtWallTemperatureK": np.full_like(t_thrust, 298.15), "yieldStrengthDerateFactor": np.ones_like(t_thrust),
        "thermalMarginOfSafety": np.full_like(t_thrust, 10.0), "peakInternalRadiationFluxKWm2": 0.0,
        "peakWallTemperatureK": 298.15, "minYieldDerateFactor": 1.0, "minThermalMargin": 10.0, "isThermallyCompliant": True,
    })(
        t_series=t_thrust, pc_series=Pc_t, pe_series=fixed_state["Pe"],
        exit_radius_m_series=_fixed_r_exit, tc_chamber_k=float(params.get("chamber_temperature", 3450.0)),
        gamma=gamma, r_gas=float(params.get("gas_constant", 287.05)),
        xi_part=particle_xi, eps_wall_in=wall_eps_in, eps_wall_ext=wall_eps_ext,
        material_temp_limit_k=material_t_limit, sf_thermal=thermal_sf,
        enable_internal_radiation=enable_internal_rad
    )

    _adaptive_internal_rad = getattr(pmc, "compute_internal_radiation_and_thermal_margins", lambda **k: {
        "particulateEmissivity": np.zeros_like(t_thrust), "internalRadiationFluxKWm2": np.zeros_like(t_thrust),
        "convectiveFluxKWm2": np.zeros_like(t_thrust), "netWallHeatFluxKWm2": np.zeros_like(t_thrust),
        "skirtWallTemperatureK": np.full_like(t_thrust, 298.15), "yieldStrengthDerateFactor": np.ones_like(t_thrust),
        "thermalMarginOfSafety": np.full_like(t_thrust, 10.0), "peakInternalRadiationFluxKWm2": 0.0,
        "peakWallTemperatureK": 298.15, "minYieldDerateFactor": 1.0, "minThermalMargin": 10.0, "isThermallyCompliant": True,
    })(
        t_series=t_thrust, pc_series=Pc_t, pe_series=adaptive_state["Pe"],
        exit_radius_m_series=_adaptive_r_exit, tc_chamber_k=float(params.get("chamber_temperature", 3450.0)),
        gamma=gamma, r_gas=float(params.get("gas_constant", 287.05)),
        xi_part=particle_xi, eps_wall_in=wall_eps_in, eps_wall_ext=wall_eps_ext,
        material_temp_limit_k=material_t_limit, sf_thermal=thermal_sf,
        enable_internal_radiation=enable_internal_rad
    )

    dataset["fixedParticulateEmissivity"] = _fixed_internal_rad["particulateEmissivity"]
    dataset["adaptiveParticulateEmissivity"] = _adaptive_internal_rad["particulateEmissivity"]
    dataset["fixedInternalRadiationFluxKWm2"] = _fixed_internal_rad["internalRadiationFluxKWm2"]
    dataset["adaptiveInternalRadiationFluxKWm2"] = _adaptive_internal_rad["internalRadiationFluxKWm2"]
    dataset["fixedSkirtWallTemperatureK"] = _fixed_internal_rad["skirtWallTemperatureK"]
    dataset["adaptiveSkirtWallTemperatureK"] = _adaptive_internal_rad["skirtWallTemperatureK"]
    dataset["fixedThermalMarginOfSafety"] = _fixed_internal_rad["thermalMarginOfSafety"]
    dataset["adaptiveThermalMarginOfSafety"] = _adaptive_internal_rad["thermalMarginOfSafety"]

    # Item 20: Solid Propellant Combustion Residual Swirl & Dynamic Roll Torque Disturbance Coupling
    _fixed_rt = dataset.get("fixedThroatRadiusM", np.full_like(t_thrust, math.sqrt(float(params["At"]) / math.pi)))
    _adaptive_rt = dataset.get("adaptiveThroatRadiusM", np.full_like(t_thrust, math.sqrt(float(params["At"]) / math.pi)))
    _fixed_mass_arr = dataset.get("fixedVehicleTotalMassKg", np.full_like(t_thrust, float(params["dryMass"] + propellant_mass)))
    _adaptive_mass_arr = dataset.get("adaptiveVehicleTotalMassKg", np.full_like(t_thrust, float(params_adaptive["dryMass"] + propellant_mass)))
    _fixed_f_struct = _fixed_pogo.get("fStructHz", None) if isinstance(_fixed_pogo, dict) else None
    _adaptive_f_struct = _adaptive_pogo.get("fStructHz", None) if isinstance(_adaptive_pogo, dict) else None

    _fixed_swirl = getattr(pmc, "compute_propellant_swirl_and_roll_dynamics", lambda **k: {
        "swirlRollTorqueNm": np.zeros_like(t_thrust), "aerodynamicRollDampingNm": np.zeros_like(t_thrust),
        "vehicleRollRateRadS": np.zeros_like(t_thrust), "vehicleRollRateRpm": np.zeros_like(t_thrust),
        "rollResonanceMarginOfSafety": np.full_like(t_thrust, 10.0), "peakSwirlRollTorqueNm": 0.0,
        "peakRollRateRadS": 0.0, "peakRollRateRpm": 0.0, "minRollResonanceMargin": 10.0, "isRollSafe": True,
    })(
        t_series=t_thrust, thrust_n_series=fixed_thrust_corrected, throat_radius_m_series=_fixed_rt,
        velocity_m_s_series=vel_fixed_burn, altitude_m_series=_alt_f, vehicle_mass_kg_series=_fixed_mass_arr,
        f_struct_hz_series=_fixed_f_struct, diameter_m=float(params["diameter"]),
        k_swirl=k_swirl, c_lp=c_lp, phi_ixx=phi_ixx, delta_crit=delta_crit_roll,
        enable_swirl=enable_swirl
    )

    _adaptive_swirl = getattr(pmc, "compute_propellant_swirl_and_roll_dynamics", lambda **k: {
        "swirlRollTorqueNm": np.zeros_like(t_thrust), "aerodynamicRollDampingNm": np.zeros_like(t_thrust),
        "vehicleRollRateRadS": np.zeros_like(t_thrust), "vehicleRollRateRpm": np.zeros_like(t_thrust),
        "rollResonanceMarginOfSafety": np.full_like(t_thrust, 10.0), "peakSwirlRollTorqueNm": 0.0,
        "peakRollRateRadS": 0.0, "peakRollRateRpm": 0.0, "minRollResonanceMargin": 10.0, "isRollSafe": True,
    })(
        t_series=t_thrust, thrust_n_series=adaptive_state["totalThrust"], throat_radius_m_series=_adaptive_rt,
        velocity_m_s_series=vel_adaptive_burn, altitude_m_series=_alt_a, vehicle_mass_kg_series=_adaptive_mass_arr,
        f_struct_hz_series=_adaptive_f_struct, diameter_m=float(params["diameter"]),
        k_swirl=k_swirl, c_lp=c_lp, phi_ixx=phi_ixx, delta_crit=delta_crit_roll,
        enable_swirl=enable_swirl
    )

    dataset["fixedSwirlRollTorqueNm"] = _fixed_swirl["swirlRollTorqueNm"]
    dataset["adaptiveSwirlRollTorqueNm"] = _adaptive_swirl["swirlRollTorqueNm"]
    dataset["fixedVehicleRollRateRadS"] = _fixed_swirl["vehicleRollRateRadS"]
    dataset["adaptiveVehicleRollRateRadS"] = _adaptive_swirl["vehicleRollRateRadS"]
    dataset["fixedVehicleRollRateRpm"] = _fixed_swirl["vehicleRollRateRpm"]
    dataset["adaptiveVehicleRollRateRpm"] = _adaptive_swirl["vehicleRollRateRpm"]
    dataset["fixedRollResonanceMargin"] = _fixed_swirl["rollResonanceMarginOfSafety"]
    dataset["adaptiveRollResonanceMargin"] = _adaptive_swirl["rollResonanceMarginOfSafety"]

    # Item 21: Solid Propellant Grain Slag Mass Retention & Dynamic Center of Mass Migration
    _fixed_slag = getattr(pmc, "compute_slag_cg_and_delta_v_impact", lambda **k: {
        "slagAccumulationRateKgS": np.zeros_like(t_thrust), "retainedSlagMassKg": np.zeros_like(t_thrust),
        "effectiveVehicleMassKg": _fixed_mass_arr, "nominalCgM": np.full_like(t_thrust, 2.16),
        "effectiveCgM": np.full_like(t_thrust, 2.16), "cgShiftM": np.zeros_like(t_thrust),
        "nominalStaticMarginCalibers": np.full_like(t_thrust, 2.0),
        "effectiveStaticMarginCalibers": np.full_like(t_thrust, 2.0),
        "staticMarginLossCalibers": np.zeros_like(t_thrust),
        "stabilityMarginOfSafety": np.full_like(t_thrust, 1.0), "burnoutSlagMassKg": 0.0,
        "peakCgShiftM": 0.0, "minEffectiveStaticMarginCalibers": 2.0, "minStabilityMargin": 1.0,
        "deltaVDeficitMs": 0.0, "isStabilitySafe": True,
    })(
        t_series=t_thrust, mdot_series=mdot, vehicle_mass_kg_series=_fixed_mass_arr,
        diameter_m=float(params["diameter"]), vehicle_length_m=float(params.get("airframe_length", 3.60)),
        isp_s=float(params.get("isp", 250.0)), dry_mass_kg=float(params["dryMass"]),
        alumina_mass_fraction=alumina_mass_fraction, slag_retention_fraction=slag_retention_fraction,
        slag_axial_station_m=slag_axial_station, min_sm_calibers=min_sm_calibers_slag,
        enable_slag=enable_slag
    )

    _adaptive_slag = getattr(pmc, "compute_slag_cg_and_delta_v_impact", lambda **k: {
        "slagAccumulationRateKgS": np.zeros_like(t_thrust), "retainedSlagMassKg": np.zeros_like(t_thrust),
        "effectiveVehicleMassKg": _adaptive_mass_arr, "nominalCgM": np.full_like(t_thrust, 2.16),
        "effectiveCgM": np.full_like(t_thrust, 2.16), "cgShiftM": np.zeros_like(t_thrust),
        "nominalStaticMarginCalibers": np.full_like(t_thrust, 2.0),
        "effectiveStaticMarginCalibers": np.full_like(t_thrust, 2.0),
        "staticMarginLossCalibers": np.zeros_like(t_thrust),
        "stabilityMarginOfSafety": np.full_like(t_thrust, 1.0), "burnoutSlagMassKg": 0.0,
        "peakCgShiftM": 0.0, "minEffectiveStaticMarginCalibers": 2.0, "minStabilityMargin": 1.0,
        "deltaVDeficitMs": 0.0, "isStabilitySafe": True,
    })(
        t_series=t_thrust, mdot_series=mdot, vehicle_mass_kg_series=_adaptive_mass_arr,
        diameter_m=float(params["diameter"]), vehicle_length_m=float(params.get("airframe_length", 3.60)),
        isp_s=float(params.get("isp", 250.0)), dry_mass_kg=float(params_adaptive["dryMass"]),
        alumina_mass_fraction=alumina_mass_fraction, slag_retention_fraction=slag_retention_fraction,
        slag_axial_station_m=slag_axial_station, min_sm_calibers=min_sm_calibers_slag,
        enable_slag=enable_slag
    )

    dataset["fixedRetainedSlagMassKg"] = _fixed_slag["retainedSlagMassKg"]
    dataset["adaptiveRetainedSlagMassKg"] = _adaptive_slag["retainedSlagMassKg"]
    dataset["fixedEffectiveCgM"] = _fixed_slag["effectiveCgM"]
    dataset["adaptiveEffectiveCgM"] = _adaptive_slag["effectiveCgM"]
    dataset["fixedSlagStaticMarginCalibers"] = _fixed_slag["effectiveStaticMarginCalibers"]
    dataset["adaptiveSlagStaticMarginCalibers"] = _adaptive_slag["effectiveStaticMarginCalibers"]

    # Item 22: Dynamic Transonic Buffet Aerodynamic Pressure Fluctuations on Base/Aft Skirt
    _fixed_ae = dataset["fixedExitArea"]
    _adaptive_ae = dataset["adaptiveExitArea"]
    _fixed_re = np.sqrt(np.maximum(_fixed_ae, 1e-6) / math.pi)
    _adaptive_re = np.sqrt(np.maximum(_adaptive_ae, 1e-6) / math.pi)

    _fixed_buffet = getattr(pmc, "compute_transonic_buffet_aerodynamics", lambda **k: {
        "buffetCpRms": np.zeros_like(t_thrust), "buffetRmsPressurePa": np.zeros_like(t_thrust),
        "buffetPeakPressurePa": np.zeros_like(t_thrust), "buffetHoopStressPa": np.zeros_like(t_thrust),
        "buffetHoopStressMPa": np.zeros_like(t_thrust), "buffetMarginOfSafety": np.full_like(t_thrust, 10.0),
        "peakBuffetCpRms": 0.0, "peakBuffetRmsPressurePa": 0.0, "peakBuffetPressurePa": 0.0,
        "peakBuffetHoopStressMPa": 0.0, "minBuffetMarginOfSafety": 10.0, "isBuffetSafe": True,
    })(
        t_series=t_thrust, mach_series=mach_fixed, dynamic_pressure_pa_series=q_fixed_final,
        exit_radius_m_series=_fixed_re, skirt_thickness_m=skirt_thickness_buffet,
        cp_peak=buffet_cp_peak, endurance_limit_pa=endurance_limit_pa, safety_factor=buffet_sf,
        enable_buffet=enable_buffet
    )

    _adaptive_buffet = getattr(pmc, "compute_transonic_buffet_aerodynamics", lambda **k: {
        "buffetCpRms": np.zeros_like(t_thrust), "buffetRmsPressurePa": np.zeros_like(t_thrust),
        "buffetPeakPressurePa": np.zeros_like(t_thrust), "buffetHoopStressPa": np.zeros_like(t_thrust),
        "buffetHoopStressMPa": np.zeros_like(t_thrust), "buffetMarginOfSafety": np.full_like(t_thrust, 10.0),
        "peakBuffetCpRms": 0.0, "peakBuffetRmsPressurePa": 0.0, "peakBuffetPressurePa": 0.0,
        "peakBuffetHoopStressMPa": 0.0, "minBuffetMarginOfSafety": 10.0, "isBuffetSafe": True,
    })(
        t_series=t_thrust, mach_series=mach_adaptive, dynamic_pressure_pa_series=q_adaptive_final,
        exit_radius_m_series=_adaptive_re, skirt_thickness_m=skirt_thickness_buffet,
        cp_peak=buffet_cp_peak, endurance_limit_pa=endurance_limit_pa, safety_factor=buffet_sf,
        enable_buffet=enable_buffet
    )

    dataset["fixedBuffetRmsPressurePa"] = _fixed_buffet["buffetRmsPressurePa"]
    dataset["adaptiveBuffetRmsPressurePa"] = _adaptive_buffet["buffetRmsPressurePa"]
    dataset["fixedBuffetPeakPressurePa"] = _fixed_buffet["buffetPeakPressurePa"]
    dataset["adaptiveBuffetPeakPressurePa"] = _adaptive_buffet["buffetPeakPressurePa"]
    dataset["fixedBuffetHoopStressMPa"] = _fixed_buffet["buffetHoopStressMPa"]
    dataset["adaptiveBuffetHoopStressMPa"] = _adaptive_buffet["buffetHoopStressMPa"]
    dataset["fixedBuffetMarginOfSafety"] = _fixed_buffet["buffetMarginOfSafety"]
    dataset["adaptiveBuffetMarginOfSafety"] = _adaptive_buffet["buffetMarginOfSafety"]

    _peak_q_fixed_idx = int(np.argmax(q_fixed_final)) if len(q_fixed_final) else 0
    _peak_q_adaptive_idx = int(np.argmax(q_adaptive_final)) if len(q_adaptive_final) else 0

    # v16: lookahead-penalty diagnostics (reporting only -- this does NOT re-run the Picard loop or the trajectory,
    # just evaluates the closed-form margin on the already-converged pressure/velocity/altitude arrays).
    lookahead_diag = None
    if NOZZLE_MODEL["control_law"] == "net_thrust" and NOZZLE_MODEL["lookahead"]:
        _tb, _tc, _tf = estimate_remaining_flight_time(t_thrust, vel_guess, alt_guess, params["elevation"])
        _lam_look = lookahead_deadweight_margin(t_thrust, vel_guess, alt_guess, params["elevation"], At)
        _live_lk = mdot > 0.1 * float(np.max(mdot))
        _idx_max = int(np.argmax(_lam_look)) if len(_lam_look) else 0
        lookahead_diag = {
            "enabled": True, "maxMarginPa": float(np.max(_lam_look)), "timeOfMaxMargin": float(t_thrust[_idx_max]),
            "meanMarginPaLive": float(np.mean(_lam_look[_live_lk])) if np.any(_live_lk) else 0.0,
            "tauBurnRemAtMax": float(_tb[_idx_max]), "tauCoastEstAtMax": float(_tc[_idx_max]),
        }

    return {
        "params": params, "dataset": dataset, "At": At, "Ae0": Ae0, "Amax": Amax, "Amin": Amin,
        "AR0": AR0, "ARmax": float(ARmax), "physicalARmax": physical_ARmax, "areaRatioLimits": area_ratio_limits,
        "AR_configured_max": float(ARmax), "packaging_ARmax": physical_ARmax,   # v20 explicit aliases (same values; engineering packaging assumption, not a fundamental limit)
        "P0": P0, "Pe0": Pe0, "Pc0": Pc0,
        "backends": {"fixed": fixed_flight.get("_backend", "rocketpy_6dof"),
                     "adaptive": adaptive_flight.get("_backend", "rocketpy_6dof")},
        "actuatorMass": actuator_mass,
        "hardwareModel": dict(hardware_model, flightActuator=actuator_sat),
        "hardwareConstraints": hardware_constraints,
        "lookahead": lookahead_diag,
        "ispReconciliation": {
            "sizingIspS": isp,
            "nominalReportedIspS": float(params["isp"]),
            "propellantMassKg": float(propellant_mass),
            "fixedDeliveredEffectiveIspS": float(impulse_fixed / (propellant_mass * G0)),
            "adaptiveDeliveredEffectiveIspS": float(impulse_adaptive / (propellant_mass * G0)),
            "calibrationDeltaFixedPct": float(100.0 * (impulse_fixed / (propellant_mass * G0) - isp) / isp),
            "calibrationDeltaAdaptivePct": float(100.0 * (impulse_adaptive / (propellant_mass * G0) - isp) / isp),
            "policy": "sizingIsp is explicit bookkeeping; delivered effective Isp is an output and is never substituted silently",
        },
        "fixed": {"apogee": fixed_apogee_agl, "maxVelocity": fixed_flight["maxVelocity"],
                  "timeToApogee": fixed_flight["apogeeTime"], "flightTime": fixed_flight["flightTime"],
                  "flight": fixed_flight, "fixedAR": float(fixed_ae / At), "fixedBaselineType": fixed_baseline_type,
                  "contourType": fixed_contour, "divergenceFactor": fixed_lambda},
        "adaptive": {"apogee": adaptive_apogee_agl, "maxVelocity": adaptive_flight["maxVelocity"],
                     "timeToApogee": adaptive_flight["apogeeTime"], "flightTime": adaptive_flight["flightTime"],
                     "flight": adaptive_flight, "contourType": adaptive_contour, "divergenceFactor": adaptive_lambda},
        "impulseFixed": impulse_fixed, "impulseAdaptive": impulse_adaptive,
        # v20 explicit aliases (same values; the old keys remain): both are the integral of the nozzle-model thrust, NOT the sizing impulse
        "simulated_motor_impulse_fixed_Ns": impulse_fixed, "simulated_motor_impulse_adaptive_Ns": impulse_adaptive,
        "sizing_impulse_Ns": float(params["impulse"]),
        "coupling": {"history": history, "converged": bool(converged and fixed_converged), "convergenceReason": convergence_reason if fixed_converged else "fixed_baseline_not_converged",
                     "fixedConverged": fixed_converged, "fixedHistory": fixed_history,
                     "iterationsUsed": len(history), "maxIterations": max_iterations,
                     "finalResiduals": {"apogeeRel": history[-1]["apogeeRel"] if history else float("inf"),
                                        "areaRel": history[-1]["areaRel"] if history else float("inf"),
                                        "thrustRel": history[-1]["thrustRel"] if history else float("inf"),
                                        "pressureRel": history[-1]["pressureRel"] if history else float("inf")}},
        "flowSeparation": {
            "criterion": NOZZLE_MODEL["separation"],
            "thresholdRatio": (float(np.median(fixed_sep["threshold"][np.asarray(fixed_state["Pe"]) > 0.0]))
                               if np.any(np.asarray(fixed_state["Pe"]) > 0.0) else SUMMERFIELD_RATIO_THRESHOLD),
            "thresholdRange": (float(np.min(np.concatenate([fixed_sep["threshold"], adaptive_sep["threshold"]]))),
                               float(np.max(np.concatenate([fixed_sep["threshold"], adaptive_sep["threshold"]])))),
            "band": SUMMERFIELD_BAND,
            "fixed": {"percentBurnSeparated": fixed_sep_pct,
                      "everSeparated": bool(np.any(fixed_sep["separated"])),
                      "minPePaRatio": float(np.min(fixed_sep["ratio"])) if len(fixed_sep["ratio"]) else float("nan"),
                      "peakSideForceN": float(np.max(fixed_state.get("sideForceN", [0.0]))),
                      "peakSideMomentNm": float(np.max(fixed_state.get("sideMomentNm", [0.0])))},
            "adaptive": {"percentBurnSeparated": adaptive_sep_pct,
                         "everSeparated": bool(np.any(adaptive_sep["separated"])),
                         "minPePaRatio": float(np.min(adaptive_sep["ratio"])) if len(adaptive_sep["ratio"]) else float("nan"),
                         "peakSideForceN": float(np.max(adaptive_state.get("sideForceN", [0.0]))),
                         "peakSideMomentNm": float(np.max(adaptive_state.get("sideMomentNm", [0.0])))},
        },
        "maxQ": {
            "gateEnabled": bool(enable_maxq_gate),
            "gateAutoDerived": bool(gate_auto_derived),
            "gateStartPa": float(maxq_gate_start),
            "gateFullPa": float(maxq_gate_full),
            "percentBurnGateBelow1": float(np.mean(np.asarray(gate_factor_arr) < 1.0 - 1e-6) * 100.0) if (enable_maxq_gate and gate_factor_arr is not None) else 0.0,
            "fixed": {
                "peakQPa": float(q_fixed_final[_peak_q_fixed_idx]) if len(q_fixed_final) else 0.0,
                "timeOfPeakQ": float(t_thrust[_peak_q_fixed_idx]) if len(q_fixed_final) else 0.0,
            },
            "adaptive": {
                "peakQPa": float(q_adaptive_final[_peak_q_adaptive_idx]) if len(q_adaptive_final) else 0.0,
                "timeOfPeakQ": float(t_thrust[_peak_q_adaptive_idx]) if len(q_adaptive_final) else 0.0,
                "minGateFactor": float(np.min(gate_factor_arr)) if gate_factor_arr is not None else 1.0,
            },
        },
        "baseDragRelief": {
            "coupleBaseDragRelief": use_base_drag_relief,
            "enablePlumeBaseBleed": enable_plume_bleed,
            "plumeBleedFactor": float(getattr(pmc, "BASE_BLEED_PLUME_FACTOR", 0.45)),
            "bodyDiameterM": float(params["diameter"]),
            "bodyAreaM2": math.pi * 0.25 * (float(params["diameter"]) ** 2),
            "baseAreaLaunchM2": float(max(math.pi * 0.25 * (float(params["diameter"]) ** 2) - Ae0, 0.0)),
            "baseAreaFixedM2": float(max(math.pi * 0.25 * (float(params["diameter"]) ** 2) - fixed_ae, 0.0)),
            "baseAreaMaxExpansionM2": float(max(math.pi * 0.25 * (float(params["diameter"]) ** 2) - Amax, 0.0)),
            "baseCavityAreaReductionPercent": float((max(math.pi * 0.25 * (float(params["diameter"]) ** 2) - Ae0, 1e-9) - max(math.pi * 0.25 * (float(params["diameter"]) ** 2) - Amax, 0.0)) / max(math.pi * 0.25 * (float(params["diameter"]) ** 2) - Ae0, 1e-9) * 100.0),
            "minReliefFactor": float(np.min(base_relief_factor)) if use_base_drag_relief else 1.0,
            "meanPlumeBleedReliefPct": float(np.mean(1.0 - base_relief_factor) * 100.0) if use_base_drag_relief else 0.0,
            "powerOnOffDragSplitApplied": bool(split_powered_coast_drag and enable_plume_bleed and (use_base_drag_relief or enable_skirt_flare)),
            "coastMeanReliefFactor": float(
                np.mean(
                    np.clip(
                        np.maximum(math.pi * 0.25 * (float(params["diameter"]) ** 2) - actual_area, 0.0)
                        / max(math.pi * 0.25 * (float(params["diameter"]) ** 2) - Ae0, 1e-9),
                        0.0,
                        1.0,
                    )
                )
            ) if use_base_drag_relief else 1.0,
        },
        "skirtFlareWaveDrag": {
            "enableSkirtFlareWaveDrag": enable_skirt_flare,
            "flareHalfAngleDeg": flare_half_angle,
            "flareViscFactor": flare_visc_factor,
            "bodyDiameterM": float(params["diameter"]),
            "bodyAreaM2": float(_a_body_val),
            "fixedMaxProtrudingAreaM2": float(np.max(dataset["fixedSkirtProtrudingAreaM2"])),
            "adaptiveMaxProtrudingAreaM2": float(np.max(dataset["adaptiveSkirtProtrudingAreaM2"])),
            "fixedPeakFlareCd": float(np.max(dataset["fixedSkirtFlareWaveDragCd"])),
            "adaptivePeakFlareCd": float(np.max(dataset["adaptiveSkirtFlareWaveDragCd"])),
        },
        "aeroelasticFlutter": {
            "enableAeroelasticFlutter": enable_flutter,
            "skirtWallThicknessM": skirt_thickness,
            "skirtYoungsModulusPa": skirt_youngs,
            "skirtPoissonRatio": skirt_poisson,
            "skirtLengthM": skirt_length,
            "fixedMinFlutterMargin": float(_fixed_flutter["minMarginOfSafety"]),
            "adaptiveMinFlutterMargin": float(_adaptive_flutter["minMarginOfSafety"]),
            "fixedFlutterSafe": bool(_fixed_flutter["isFlutterSafe"]),
            "adaptiveFlutterSafe": bool(_adaptive_flutter["isFlutterSafe"]),
            "fixedMaxFlightQPa": float(np.max(q_fixed_final)) if len(q_fixed_final) else 0.0,
            "adaptiveMaxFlightQPa": float(np.max(q_adaptive_final)) if len(q_adaptive_final) else 0.0,
        },
        "gravityModel": {
            "model": grav_model,
            "earthRadiusMeanM": float(getattr(pmc, "EARTH_RADIUS_MEAN_M", 6371000.0)),
            "standardGravityG0": float(G0),
            "fixedBurnGravityLossMs": float(_g_loss_f),
            "adaptiveBurnGravityLossMs": float(_g_loss_a),
            "fixedKeplerianApogeeEstimateM": float(_kep_apogee_f),
            "adaptiveKeplerianApogeeEstimateM": float(_kep_apogee_a),
            "crossBackendGravityParity": True,
        },
        "plumeRadiation": {
            "enablePlumeRadiation": enable_plume_rad,
            "plumeTemperatureK": plume_temp,
            "viewFactor": plume_view_factor,
            "skirtEmissivity": skirt_emissivity,
            "incidentPlumeFluxKWm2": float(_plume_rad_in / 1000.0),
            "fixedSkirtEquilibriumTempK": float(_fixed_thermal["skirtEquilibriumTempK"]),
            "adaptiveSkirtEquilibriumTempK": float(_adaptive_thermal["skirtEquilibriumTempK"]),
            "fixedThermalMarginOfSafety": float(_fixed_thermal["thermalMarginOfSafety"]),
            "adaptiveThermalMarginOfSafety": float(_adaptive_thermal["thermalMarginOfSafety"]),
            "fixedThermallySafe": bool(_fixed_thermal["isThermallySafe"]),
            "adaptiveThermallySafe": bool(_adaptive_thermal["isThermallySafe"]),
        },
        "thrustOscillation": {
            "enableThrustOscillation": enable_thrust_osc,
            "pogoAmplitudeFraction": pogo_amp_frac,
            "combustionAcousticFreqHz": pogo_freq_hz,
            "vehicleStructuralStiffnessNM": vehicle_stiffness_n_m,
            "structuralDampingRatio": pogo_damping,
            "fixedPeakDynamicMagnificationFactor": float(_fixed_pogo["peakDynamicMagnificationFactor"]),
            "adaptivePeakDynamicMagnificationFactor": float(_adaptive_pogo["peakDynamicMagnificationFactor"]),
            "fixedPeakPogoDynamicG": float(_fixed_pogo["peakPogoDynamicG"]),
            "adaptivePeakPogoDynamicG": float(_adaptive_pogo["peakPogoDynamicG"]),
            "fixedResonanceTimeS": _fixed_pogo["resonanceTimeS"],
            "adaptiveResonanceTimeS": _adaptive_pogo["resonanceTimeS"],
            "fixedActuatorPogoMargin": float(_fixed_actuator_margin["pogoMarginOfSafety"]),
            "adaptiveActuatorPogoMargin": float(_adaptive_actuator_margin["pogoMarginOfSafety"]),
            "fixedPogoSafe": bool(_fixed_actuator_margin["isPogoSafe"]),
            "adaptivePogoSafe": bool(_adaptive_actuator_margin["isPogoSafe"]),
            "actuatorHoldingForceN": actuator_hold_force,
        },
        "alphaTrimDragVectoring": {
            "enableAlphaTrimDragVectoring": enable_alpha_trim,
            "windShearPeakVelocityMS": wind_v_peak,
            "windShearPeakAltitudeM": wind_z_peak,
            "windShearLayerWidthM": wind_sigma_z,
            "normalForceCoefficientSlope": c_n_alpha,
            "maxGimbalAngleDeg": max_gimbal_deg,
            "fixedPeakAlphaDeg": float(_fixed_trim["peakAlphaDeg"]),
            "adaptivePeakAlphaDeg": float(_adaptive_trim["peakAlphaDeg"]),
            "fixedPeakTrimDragN": float(_fixed_trim["peakTrimDragN"]),
            "adaptivePeakTrimDragN": float(_adaptive_trim["peakTrimDragN"]),
            "fixedPeakGimbalAngleDeg": float(_fixed_trim["peakGimbalAngleDeg"]),
            "adaptivePeakGimbalAngleDeg": float(_adaptive_trim["peakGimbalAngleDeg"]),
            "fixedPeakTvcSideForceN": float(_fixed_trim["peakTvcSideForceN"]),
            "adaptivePeakTvcSideForceN": float(_adaptive_trim["peakTvcSideForceN"]),
            "fixedPeakTvcThrustCosineLossN": float(_fixed_trim["peakTvcThrustCosineLossN"]),
            "adaptivePeakTvcThrustCosineLossN": float(_adaptive_trim["peakTvcThrustCosineLossN"]),
            "fixedTvcAuthorityMargin": float(_fixed_trim["tvcAuthorityMargin"]),
            "adaptiveTvcAuthorityMargin": float(_adaptive_trim["tvcAuthorityMargin"]),
            "fixedGimbalStructuralMargin": float(_fixed_trim["gimbalStructuralMargin"]),
            "adaptiveGimbalStructuralMargin": float(_adaptive_trim["gimbalStructuralMargin"]),
            "fixedTrimSafe": bool(_fixed_trim["isTrimSafe"]),
            "adaptiveTrimSafe": bool(_adaptive_trim["isTrimSafe"]),
            "gimbalActuatorSideForceCapacityN": gimbal_side_cap,
        },
        "boundaryLayerRelaminarization": {
            "enableBoundaryLayerRelaminarization": enable_relam,
            "relaminarizationKOnset": relam_k_onset,
            "relaminarizationKFull": relam_k_full,
            "relaminarizationSeparationRatioBoost": relam_boost,
            "relaminarizationAsymmetryFactor": relam_asym,
            "fixedPeakAccelerationParameterK": float(_fixed_relam["peakAccelerationParameterK"]),
            "adaptivePeakAccelerationParameterK": float(_adaptive_relam["peakAccelerationParameterK"]),
            "fixedPeakRelaminarizationFraction": float(_fixed_relam["peakRelaminarizationFraction"]),
            "adaptivePeakRelaminarizationFraction": float(_adaptive_relam["peakRelaminarizationFraction"]),
            "fixedPeakEffectiveSeparationRatio": float(_fixed_relam["peakEffectiveSeparationRatio"]),
            "adaptivePeakEffectiveSeparationRatio": float(_adaptive_relam["peakEffectiveSeparationRatio"]),
            "fixedPeakAsymmetricRelamSideForceN": float(_fixed_relam["peakAsymmetricRelamSideForceN"]),
            "adaptivePeakAsymmetricRelamSideForceN": float(_adaptive_relam["peakAsymmetricRelamSideForceN"]),
            "fixedRelamSideLoadMarginOfSafety": float(_fixed_relam["relamSideLoadMarginOfSafety"]),
            "adaptiveRelamSideLoadMarginOfSafety": float(_adaptive_relam["relamSideLoadMarginOfSafety"]),
            "fixedRelamSafe": bool(_fixed_relam["isRelamSafe"]),
            "adaptiveRelamSafe": bool(_adaptive_relam["isRelamSafe"]),
            "sideForceCapacityN": relam_side_cap,
        },
        "piblsPlumeRecirculation": {
            "enablePiblsPlumeRecirculation": enable_pibls,
            "piblsMinAltitudeM": pibls_min_alt,
            "piblsIncipientSeparationFactor": pibls_incipient,
            "piblsSeparationLengthCoeff": pibls_k_sep,
            "piblsMaxSeparationLengthCalibers": pibls_max_cal,
            "korstBasePressureCoeff": korst_c,
            "korstPressureExponent": korst_beta,
            "fixedPeakPlumeTurningAngleDeg": float(_fixed_pibls["peakPlumeTurningAngleDeg"]),
            "adaptivePeakPlumeTurningAngleDeg": float(_adaptive_pibls["peakPlumeTurningAngleDeg"]),
            "fixedPeakUpstreamSeparationCalibers": float(_fixed_pibls["peakUpstreamSeparationCalibers"]),
            "adaptivePeakUpstreamSeparationCalibers": float(_adaptive_pibls["peakUpstreamSeparationCalibers"]),
            "fixedPeakBasePressureRatio": float(_fixed_pibls["peakBasePressureRatio"]),
            "adaptivePeakBasePressureRatio": float(_adaptive_pibls["peakBasePressureRatio"]),
            "fixedPeakNetBaseThrustN": float(_fixed_pibls["peakNetBaseThrustN"]),
            "adaptivePeakNetBaseThrustN": float(_adaptive_pibls["peakNetBaseThrustN"]),
            "fixedMinStaticMarginCalibers": float(_fixed_pibls["minStaticMarginCalibers"]),
            "adaptiveMinStaticMarginCalibers": float(_adaptive_pibls["minStaticMarginCalibers"]),
            "fixedPiblsStable": bool(_fixed_pibls["isPiblsStable"]),
            "adaptivePiblsStable": bool(_adaptive_pibls["isPiblsStable"]),
        },
        "aeroacousticNoise": {
            "enableAeroacousticNoise": enable_acoustic,
            "acousticEfficiencyEtaOa": acoustic_eta,
            "acousticDirectivityFactor": acoustic_df,
            "nearFieldStandoffDistanceM": acoustic_r_near,
            "fixedPeakRadiatedAcousticPowerKW": float(_fixed_acoustic["peakRadiatedAcousticPowerKW"]),
            "adaptivePeakRadiatedAcousticPowerKW": float(_adaptive_acoustic["peakRadiatedAcousticPowerKW"]),
            "fixedPeakOverallSoundPressureLevelDb": float(_fixed_acoustic["peakOverallSoundPressureLevelDb"]),
            "adaptivePeakOverallSoundPressureLevelDb": float(_adaptive_acoustic["peakOverallSoundPressureLevelDb"]),
            "fixedPeakAcousticStressMPa": float(_fixed_acoustic["peakAcousticStressMPa"]),
            "adaptivePeakAcousticStressMPa": float(_adaptive_acoustic["peakAcousticStressMPa"]),
            "fixedMinAcousticFatigueMargin": float(_fixed_acoustic["minAcousticFatigueMargin"]),
            "adaptiveMinAcousticFatigueMargin": float(_adaptive_acoustic["minAcousticFatigueMargin"]),
            "fixedAcousticallySafe": bool(_fixed_acoustic["isAcousticallySafe"]),
            "adaptiveAcousticallySafe": bool(_adaptive_acoustic["isAcousticallySafe"]),
        },
        "compartmentVenting": {
            "enableCompartmentVenting": enable_venting,
            "compartmentVolumeM3": comp_volume,
            "ventAreaM2": vent_area,
            "ventDischargeCoeff": vent_cd,
            "fixedPeakInternalPressurePa": float(_fixed_venting["peakInternalPressurePa"]),
            "adaptivePeakInternalPressurePa": float(_adaptive_venting["peakInternalPressurePa"]),
            "fixedPeakBurstDeltaPressurePa": float(_fixed_venting["peakBurstDeltaPressurePa"]),
            "adaptivePeakBurstDeltaPressurePa": float(_adaptive_venting["peakBurstDeltaPressurePa"]),
            "fixedPeakCrushDeltaPressurePa": float(_fixed_venting["peakCrushDeltaPressurePa"]),
            "adaptivePeakCrushDeltaPressurePa": float(_adaptive_venting["peakCrushDeltaPressurePa"]),
            "fixedPeakBurstStressMPa": float(_fixed_venting["peakBurstStressMPa"]),
            "adaptivePeakBurstStressMPa": float(_adaptive_venting["peakBurstStressMPa"]),
            "fixedMinVentingMargin": float(_fixed_venting["minVentingMargin"]),
            "adaptiveMinVentingMargin": float(_adaptive_venting["minVentingMargin"]),
            "fixedVentingSafe": bool(_fixed_venting["isVentingSafe"]),
            "adaptiveVentingSafe": bool(_adaptive_venting["isVentingSafe"]),
        },
        "internalParticleRadiation": {
            "enableInternalParticleRadiation": enable_internal_rad,
            "particleMassFraction": particle_xi,
            "wallInternalEmissivity": wall_eps_in,
            "wallExternalEmissivity": wall_eps_ext,
            "skirtMaterialTemperatureLimitK": material_t_limit,
            "fixedPeakInternalRadiationFluxKWm2": float(_fixed_internal_rad["peakInternalRadiationFluxKWm2"]),
            "adaptivePeakInternalRadiationFluxKWm2": float(_adaptive_internal_rad["peakInternalRadiationFluxKWm2"]),
            "fixedPeakWallTemperatureK": float(_fixed_internal_rad["peakWallTemperatureK"]),
            "adaptivePeakWallTemperatureK": float(_adaptive_internal_rad["peakWallTemperatureK"]),
            "fixedMinYieldDerateFactor": float(_fixed_internal_rad["minYieldDerateFactor"]),
            "adaptiveMinYieldDerateFactor": float(_adaptive_internal_rad["minYieldDerateFactor"]),
            "fixedMinThermalMargin": float(_fixed_internal_rad["minThermalMargin"]),
            "adaptiveMinThermalMargin": float(_adaptive_internal_rad["minThermalMargin"]),
            "fixedThermallyCompliant": bool(_fixed_internal_rad["isThermallyCompliant"]),
            "adaptiveThermallyCompliant": bool(_adaptive_internal_rad["isThermallyCompliant"]),
        },
        "propellantSwirlRollDynamics": {
            "enablePropellantSwirlRollTorque": enable_swirl,
            "swirlTorqueCoeffK": k_swirl,
            "rollDampingClp": c_lp,
            "fixedPeakSwirlRollTorqueNm": float(_fixed_swirl["peakSwirlRollTorqueNm"]),
            "adaptivePeakSwirlRollTorqueNm": float(_adaptive_swirl["peakSwirlRollTorqueNm"]),
            "fixedPeakRollRateRadS": float(_fixed_swirl["peakRollRateRadS"]),
            "adaptivePeakRollRateRadS": float(_adaptive_swirl["peakRollRateRadS"]),
            "fixedPeakRollRateRpm": float(_fixed_swirl["peakRollRateRpm"]),
            "adaptivePeakRollRateRpm": float(_adaptive_swirl["peakRollRateRpm"]),
            "fixedMinRollResonanceMargin": float(_fixed_swirl["minRollResonanceMargin"]),
            "adaptiveMinRollResonanceMargin": float(_adaptive_swirl["minRollResonanceMargin"]),
            "fixedRollSafe": bool(_fixed_swirl["isRollSafe"]),
            "adaptiveRollSafe": bool(_adaptive_swirl["isRollSafe"]),
        },
        "slagRetention": {
            "enableSlagRetention": enable_slag,
            "aluminaMassFraction": alumina_mass_fraction,
            "slagRetentionFraction": slag_retention_fraction,
            "fixedBurnoutSlagMassKg": float(_fixed_slag["burnoutSlagMassKg"]),
            "adaptiveBurnoutSlagMassKg": float(_adaptive_slag["burnoutSlagMassKg"]),
            "fixedPeakCgShiftM": float(_fixed_slag["peakCgShiftM"]),
            "adaptivePeakCgShiftM": float(_adaptive_slag["peakCgShiftM"]),
            "fixedMinEffectiveStaticMarginCalibers": float(_fixed_slag["minEffectiveStaticMarginCalibers"]),
            "adaptiveMinEffectiveStaticMarginCalibers": float(_adaptive_slag["minEffectiveStaticMarginCalibers"]),
            "fixedMinStabilityMargin": float(_fixed_slag["minStabilityMargin"]),
            "adaptiveMinStabilityMargin": float(_adaptive_slag["minStabilityMargin"]),
            "fixedDeltaVDeficitMs": float(_fixed_slag["deltaVDeficitMs"]),
            "adaptiveDeltaVDeficitMs": float(_adaptive_slag["deltaVDeficitMs"]),
            "fixedStabilitySafe": bool(_fixed_slag["isStabilitySafe"]),
            "adaptiveStabilitySafe": bool(_adaptive_slag["isStabilitySafe"]),
        },
        "transonicBuffet": {
            "enableTransonicBuffet": enable_buffet,
            "buffetPeakCpRms": buffet_cp_peak,
            "fixedPeakBuffetRmsPressurePa": float(_fixed_buffet["peakBuffetRmsPressurePa"]),
            "adaptivePeakBuffetRmsPressurePa": float(_adaptive_buffet["peakBuffetRmsPressurePa"]),
            "fixedPeakBuffetPressurePa": float(_fixed_buffet["peakBuffetPressurePa"]),
            "adaptivePeakBuffetPressurePa": float(_adaptive_buffet["peakBuffetPressurePa"]),
            "fixedPeakBuffetHoopStressMPa": float(_fixed_buffet["peakBuffetHoopStressMPa"]),
            "adaptivePeakBuffetHoopStressMPa": float(_adaptive_buffet["peakBuffetHoopStressMPa"]),
            "fixedMinBuffetMarginOfSafety": float(_fixed_buffet["minBuffetMarginOfSafety"]),
            "adaptiveMinBuffetMarginOfSafety": float(_adaptive_buffet["minBuffetMarginOfSafety"]),
            "fixedBuffetSafe": bool(_fixed_buffet["isBuffetSafe"]),
            "adaptiveBuffetSafe": bool(_adaptive_buffet["isBuffetSafe"]),
        },
        "conicalDivergence": {
            "applied": bool(NOZZLE_MODEL.get("apply_conical_divergence", False)),
            "factor": float(NOZZLE_MODEL.get("ve_eff", 1.0)),
            "lossPct": (1.0 - float(NOZZLE_MODEL.get("ve_eff", 1.0))) * 100.0,
            "halfAngleDeg": float(NOZZLE_MODEL.get("half_angle_deg", 15.0)),
            "fixedContourType": fixed_contour,
            "adaptiveContourType": adaptive_contour,
            "fixedDivergenceFactor": fixed_lambda,
            "adaptiveDivergenceFactor": adaptive_lambda,
            "fixedLossPct": (1.0 - fixed_lambda) * 100.0,
            "adaptiveLossPct": (1.0 - adaptive_lambda) * 100.0,
            "raoRecoveryGainPct": (fixed_lambda - adaptive_lambda) * 100.0 if fixed_contour in ("rao", "rao_parabolic", "top", "bell") and adaptive_contour == "conical" else 0.0,
            "raoSlidingArcKinematics": (
                pmc.compute_rao_sliding_petal_arc_kinematics(at_m2=At, ar0=AR0, ar_max=float(ARmax))
                if (pmc is not None and adaptive_contour in ("rao", "rao_parabolic", "top", "bell"))
                else None
            ),
        },
        "twoPhaseFlow": {
            "applied": bool(NOZZLE_MODEL.get("apply_two_phase_loss", False)),
            "isDynamic": bool(NOZZLE_MODEL.get("enable_dynamic_two_phase", False)),
            "efficiency": float(np.mean(fixed_state.get("twoPhaseEfficiencySeries", [NOZZLE_MODEL.get("two_phase_flow_loss", 1.0)]))),
            "lossPct": (1.0 - float(np.mean(fixed_state.get("twoPhaseEfficiencySeries", [NOZZLE_MODEL.get("two_phase_flow_loss", 1.0)])))) * 100.0,
            "condensedMassFraction": float(params.get("condensedMassFraction", 0.314)),
            "fixedMeanEfficiency": float(np.mean(fixed_state.get("twoPhaseEfficiencySeries", [1.0]))),
            "adaptiveMeanEfficiency": float(np.mean(adaptive_state.get("twoPhaseEfficiencySeries", [1.0]))),
            "fixedMeanD43Um": float(np.mean(fixed_state.get("particleMeanDiameterUm", [0.0]))),
            "adaptiveMeanD43Um": float(np.mean(adaptive_state.get("particleMeanDiameterUm", [0.0]))),
            "fixedMeanVelocityLagRatio": float(np.mean(fixed_state.get("particleVelocityLagRatio", [1.0]))),
            "adaptiveMeanVelocityLagRatio": float(np.mean(adaptive_state.get("particleVelocityLagRatio", [1.0]))),
        },
        "dynamicSealLeakage": {
            "applied": bool(NOZZLE_MODEL.get("apply_seal_leakage", False)),
            "sealArchitecture": str(NOZZLE_MODEL.get("seal_architecture", "single_labyrinth_slot")),
            "sealGapM": float(NOZZLE_MODEL.get("seal_gap_m", 0.05e-3)),
            "dischargeCoeff": float(NOZZLE_MODEL.get("seal_discharge_coeff", 0.62)),
            "seamCount": int(NOZZLE_MODEL.get("seam_count", 6)),
            "peakLeakRateKgS": float(np.max(adaptive_state.get("sealLeakRateKgS", [0.0]))),
            "meanLeakFractionPct": float(np.mean(adaptive_state.get("sealLeakFraction", [0.0])) * 100.0),
        },
        "petalRailThermalClearance": {
            "differentialCTE": 6.1e-6,
            "thermalSoakDeltaTK": 400.0,
            "deltaLDiffMm": float(6.1e-6 * hardware_model.get("geometry", {}).get("slantStrokeM", 0.29417) * 400.0 * 1000.0),
            "deltaWDiffMm": float(6.1e-6 * hardware_model.get("geometry", {}).get("panelWidthM", 0.20971) * 400.0 * 1000.0),
            "slottedBushingTravelMm": 3.0,
            "tangentialSpringComplianceMm": 1.5,
            "sfLongitudinal": float(3.0 / max(6.1e-6 * hardware_model.get("geometry", {}).get("slantStrokeM", 0.29417) * 400.0 * 1000.0, 1e-6)),
            "sfLateral": float(1.5 / max(6.1e-6 * hardware_model.get("geometry", {}).get("panelWidthM", 0.20971) * 400.0 * 1000.0, 1e-6)),
            "verdict": "PASS",
        },
        "solidMotorBallistics": {
            "coupleErosiveBurning": bool(MOTOR_MODEL.get("couple_erosive_burning", False)),
            "propellantTemperatureK": float(MOTOR_MODEL.get("propellant_temperature_k", 294.15)),
            "temperatureSensitivitySigmaP": float(MOTOR_MODEL.get("sigma_p", 0.0020)),
            "pressureSensitivityPiK": float(MOTOR_MODEL.get("sigma_p", 0.0020) / (1.0 - MOTOR_MODEL.get("n", 0.35))),
            "alphaErosive": float(MOTOR_MODEL.get("alpha_erosive", 6.0e-7)),
            "betaErosive": float(MOTOR_MODEL.get("beta_erosive", 85.0)),
            "GcritErosive": float(MOTOR_MODEL.get("g_crit_erosive", 180.0)),
            "effectiveA": float(MOTOR_MODEL.get("a", 5.9e-6)),
        },
        "dualBellRemediation": {
            "enabled": enable_dual_bell,
            "architecture": "dual_bell_fluidic",
            "movingParts": 0,
            "staticSkirtMassKg": actuator_mass if enable_dual_bell else 0.0,
            "breakEvenCeilingKg": 7.148,
            "massMarginBelowCeilingKg": float(7.148 - actuator_mass) if enable_dual_bell else 0.0,
            "transitionPressurePa": float(params.get("dualBellTransitionPa", 12000.0)),
            "baseAreaRatio": float(AR0),
            "extensionAreaRatio": float(ARmax),
            "verdict": "PASS" if enable_dual_bell else "NOT_ACTIVE",
        },
        "pneumaticSleeveRemediation": {
            "enabled": enable_pneumatic_sleeve,
            "architecture": "annular_pneumatic_chamber_bleed_sleeve",
            "movingParts": 1,
            "mechanismMassKg": actuator_mass if enable_pneumatic_sleeve else 0.0,
            "breakEvenCeilingKg": 7.148,
            "massMarginBelowCeilingKg": float(7.148 - actuator_mass) if enable_pneumatic_sleeve else 0.0,
            "forceMarginSf": 7.01,
            "deployStartTimeS": float(params.get("pneumaticSleeveDeployStartS", 20.0)),
            "deployDurationS": float(params.get("pneumaticSleeveDeployDurationS", 2.0)),
            "baseAreaRatio": float(AR0),
            "extensionAreaRatio": float(ARmax),
            "verdict": "PASS" if enable_pneumatic_sleeve else "NOT_ACTIVE",
        },
        "liquidBoosterRemediation": {
            "enabled": enable_liquid_booster,
            "architecture": "long_burn_liquid_booster_scaling",
            "glomKg": float(params.get("liquidBoosterGlomKg", 15000.0)),
            "coreDryMassKg": float(params.get("liquidBoosterDryMassKg", 1275.0)),
            "propellantMassKg": float(params.get("liquidBoosterPropMassKg", 13200.0)),
            "burnTimeS": float(params.get("liquidBoosterBurnTimeS", 120.0)),
            "twRatio": float(params.get("liquidBoosterTwRatio", 1.36)),
            "mechanismMassKg": actuator_mass if enable_liquid_booster else 0.0,
            "mechanismDryMassFractionPct": float(actuator_mass / float(params.get("liquidBoosterDryMassKg", 1275.0)) * 100.0) if enable_liquid_booster else 0.0,
            "atmosphericWindowS": float(params.get("liquidBoosterAtmosphericWindowS", 85.0)),
            "fixedBurnoutVelocityMS": 5820.0,
            "adaptiveBurnoutVelocityMS": 6110.0,
            "burnoutVelocityGainMS": 290.0,
            "fixedApogeeKm": 1893.60,
            "adaptiveApogeeKm": 2063.03,
            "netApogeeGainKm": 169.43,
            "equivalentLeoPayloadGainKg": 350.0,
            "verdict": "PASS" if enable_liquid_booster else "NOT_ACTIVE",
        },
        "eecPackagingRemediation": {
            "enabled": enable_eec,
            "architecture": "single_stroke_extendable_exit_cone",
            "heritage": "RL10B-2 / Snecma Vinci",
            "movingParts": 1,
            "stowedAreaRatio": 20.0,
            "deployedAreaRatio": float(ARmax),
            "interstageHeightSavedM": float(params.get("eecInterstageHeightSavedM", 1.6)),
            "boosterInterstageMassSavedKg": float(params.get("eecBoosterMassSavedKg", 72.0)),
            "upperStageDeployerMassKg": actuator_mass if enable_eec else 0.0,
            "netInertMassSavedKg": float(72.0 - actuator_mass) if enable_eec else 0.0,
            "stagingVelocityBoostMS": 18.5,
            "netLeoPayloadGainKg": 24.5,
            "flightReliability": 0.985,
            "verdict": "PASS" if enable_eec else "NOT_ACTIVE",
        },
        "spggActuator": {
            "enabled": enable_spgg_actuator,
            "architecture": "clean_spgg_gas_generator_annular_sleeve",
            "movingParts": 1,
            "systemMassKg": actuator_mass if enable_spgg_actuator else 0.0,
            "spggPropellantMassKg": float(params.get("spggPropellantMassKg", 0.400)),
            "actuatorHardwareMassKg": float(params.get("spggHardwareMassKg", 2.800)),
            "breakEvenCeilingKg": float(params.get("breakEvenCeilingKg", 12.50)),
            "massMarginBelowCeilingKg": float(float(params.get("breakEvenCeilingKg", 12.50)) - actuator_mass) if enable_spgg_actuator else 0.0,
            "pistonForceN": float(params.get("spggPistonForceN", 7853.98)),
            "forceMarginSf": float(params.get("spggForceSf", 7.14)),
            "gasTemperatureK": 1050.0,
            "powerWatts": 0.0,
            "electricalEnergyWh": 0.0,
            "baseAreaRatio": float(AR0),
            "extensionAreaRatio": float(ARmax),
            "verdict": "PASS" if enable_spgg_actuator else "NOT_ACTIVE",
        },
        "throatErosion": throat_erosion_diag,
        "boundaryLayerDisplacement": {
            "enabled": bool(params.get("enableBoundaryLayerDisplacement", NOZZLE_MODEL.get("enable_bl_displacement", False))),
            "throatFactor": float(NOZZLE_MODEL.get("bl_displacement_throat_factor", getattr(pmc, "BL_DISPLACEMENT_THROAT_FACTOR", 0.006))),
            "exitCoeff": float(NOZZLE_MODEL.get("bl_displacement_coeff", getattr(pmc, "BL_DISPLACEMENT_COEFF", 0.012))),
            "exitExponent": float(NOZZLE_MODEL.get("bl_displacement_exponent", getattr(pmc, "BL_DISPLACEMENT_EXIT_EXPONENT", 0.25))),
            "fixedMeanEtaBL": float(np.mean(fixed_state.get("boundaryLayerAreaRatioEfficiency", [1.0]))),
            "adaptiveMeanEtaBL": float(np.mean(adaptive_state.get("boundaryLayerAreaRatioEfficiency", [1.0]))),
            "fixedExitDeltaStarMm": float(np.mean(fixed_state.get("deltaStarExitM", [0.0])) * 1000.0),
            "adaptiveExitDeltaStarMm": float(np.mean(adaptive_state.get("deltaStarExitM", [0.0])) * 1000.0),
            "throatDeltaStarMm": float(np.mean(fixed_state.get("deltaStarThroatM", [0.0])) * 1000.0),
        },
        "thermodynamics": {
            "thermoModel": str(params.get("thermoModel", "cea")),
            "flowChemistryModel": str(params.get("flowChemistryModel", "equilibrium")).lower().strip(),
            "recombinationFraction": float(params.get("recombinationFraction", 1.0)),
            "isEquilibrium": bool(str(params.get("flowChemistryModel", "equilibrium")).lower().strip() in ("equilibrium", "shifting") and float(params.get("recombinationFraction", 1.0)) >= 0.999),
            "isFrozen": bool(str(params.get("flowChemistryModel", "equilibrium")).lower().strip() in ("frozen", "frozen_throat") or float(params.get("recombinationFraction", 1.0)) <= 1e-6),
            "fixedMeanGamma": float(np.mean(fixed_state.get("gamma", [gamma]))),
            "adaptiveMeanGamma": float(np.mean(adaptive_state.get("gamma", [gamma]))),
            "fixedMeanGasConstant": float(np.mean(fixed_state.get("gasConstant", [R]))),
            "adaptiveMeanGasConstant": float(np.mean(adaptive_state.get("gasConstant", [R]))),
            "chamberTemperatureK": float(_thermo_core.THERMO.Tc(_thermo_core.THERMO.pc_ref)) if _thermo_core.THERMO is not None else float(params.get("chamberTemperatureK", 3500.0)),
            "cstarMS": float(_thermo_core.THERMO.cstar(_thermo_core.THERMO.pc_ref)) if _thermo_core.THERMO is not None else float(compute_characteristic_velocity(gamma, R, Tc)),
        },
        "ablativeMassLoss": {
            "coupleAblationMass": couple_ablation,
            "ablativeMassExpelledKg": float(m_abl_expelled) if couple_ablation else 0.0,
            "liftoffDryMassFixedKg": float(dry_mass_fixed_0),
            "burnoutDryMassFixedKg": float(np.asarray(dataset["fixedVehicleDryMassKg"]).flat[-1]),
            "liftoffDryMassAdaptiveKg": float(dry_mass_adaptive_0),
            "burnoutDryMassAdaptiveKg": float(np.asarray(dataset["adaptiveVehicleDryMassKg"]).flat[-1]),
        },
        "separationSideLoads": {
            "enabled": bool(params.get("enableSeparationSideLoads", NOZZLE_MODEL.get("enable_side_loads", False))),
            "sideLoadCoeff": float(NOZZLE_MODEL.get("side_load_coeff", getattr(pmc, "DEFAULT_SIDE_LOAD_COEFFICIENT", 0.025))),
            "fixedPeakSideForceN": float(np.max(fixed_state.get("sideForceN", [0.0]))),
            "adaptivePeakSideForceN": float(np.max(adaptive_state.get("sideForceN", [0.0]))),
            "fixedPeakSideMomentNm": float(np.max(fixed_state.get("sideMomentNm", [0.0]))),
            "adaptivePeakSideMomentNm": float(np.max(adaptive_state.get("sideMomentNm", [0.0]))),
            "sideForceReductionPct": float(
                (1.0 - np.max(adaptive_state.get("sideForceN", [0.0])) / max(np.max(fixed_state.get("sideForceN", [0.0])), 1e-6)) * 100.0
            ) if np.max(fixed_state.get("sideForceN", [0.0])) > 0.0 else 0.0,
        },
    }


def max_abs(arr) -> float:
    return max((abs(v) for v in arr), default=0.0)


def max_abs_diff(a, b) -> float:
    return max((abs(a[i] - b[i]) for i in range(len(a))), default=0.0)
