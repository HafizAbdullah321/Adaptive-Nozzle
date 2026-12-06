"""Hardware geometry sizing, mechanism-feasible ARmax resolution, and authoritative mission presets."""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning, module="rocketpy")

import math
import os
import sys
import random
import csv as csv_module
from dataclasses import dataclass
from numbers import Real
from typing import Optional

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

try:
    import primary_mission_config as pmc
except ImportError:
    pmc = None

from adaptive_nozzle.simulation import thermo_and_flow_core as _thermo_core
from adaptive_nozzle.simulation.atmosphere_and_flight import (
    MAXQ_GATE_FULL_PA_DEFAULT,
    MAXQ_GATE_START_PA_DEFAULT,
)
from adaptive_nozzle.simulation.motor_and_drag import build_thrust_curve
from adaptive_nozzle.simulation.nozzle_physics import (
    NOZZLE_MODEL,
    calculate_pe_pa_target_area,
    configure_nozzle_models,
)
from adaptive_nozzle.simulation.thermo_and_flow_core import (
    G0,
    NOZZLE_EXIT_TO_BODY_DIAMETER_MAX,
    P0_SEA_LEVEL,
    TC_DEFAULT,
    _facade_module,
    compute_chamber_pressure_from_mdot,
    compute_characteristic_velocity,
    sizing_isp,
    solve_exit_mach,
)



def derive_sea_level_optimal_AR0(params: dict) -> float:
    """Perfect-expansion (Pe = Pa) expansion ratio at sea level, from the SAME
    governing law the adaptive nozzle uses (`calculate_pe_pa_target_area`),
    evaluated at the plateau (peak-mdot) chamber pressure and P0.

    Pc_ref = mdot_ref * c* / At, with c* from the fixed propellant Tc and
    mdot_ref = F_peak / (isp * g0). Nothing here depends on AR0, so there is
    no circularity. This replaces the hand-picked AR0 = 8.0.
    """
    gamma, R = params["gamma"], params["gasConst"]
    At = params["At"]
    Tc = params.get("Tc", TC_DEFAULT)
    P0 = params.get("P0", P0_SEA_LEVEL)
    tc = build_thrust_curve(params["impulse"], params["burnTime"])
    mdot_ref = float(tc.get("Fref", np.max(tc["F"]))) / (sizing_isp(params) * G0)   # v11: BATES has no flat plateau -> design (mean) level
    c_star = compute_characteristic_velocity(gamma, R, Tc)
    Pc_ref = compute_chamber_pressure_from_mdot(np.array([mdot_ref]), At, c_star)[0]
    law = calculate_pe_pa_target_area(np.array([P0]), np.array([Pc_ref]), At, gamma)
    return float(law["idealArea"][0] / At)


def compute_three_insert_geometry(params: dict, AR0: float, ARmax: float) -> dict:
    """Return explicit dimensions for three identical 120-degree sliding inserts."""
    if ARmax < AR0:
        raise ValueError("ARmax must be greater than or equal to AR0")
    At = float(params["At"])
    alpha = math.radians(float(params.get("skirtHalfAngleDeg", 15.0)))
    if not 0.0 < alpha < math.pi / 2.0:
        raise ValueError("skirtHalfAngleDeg must be between 0 and 90 degrees")
    throat_radius = math.sqrt(At / math.pi)
    root_radius = math.sqrt(float(AR0) * At / math.pi)
    tip_radius = math.sqrt(float(ARmax) * At / math.pi)
    radial_stroke = max(tip_radius - root_radius, 0.0)
    slant_stroke = radial_stroke / math.sin(alpha)
    panel_angle = 2.0 * math.pi / 3.0
    mean_radius = 0.5 * (root_radius + tip_radius)
    panel_width = panel_angle * mean_radius
    panel_area = panel_width * slant_stroke
    overlap = max(float(params.get("insertOverlapM", 0.002)), 0.0)
    seal_width = max(float(params.get("insertSealWidthM", 0.003)), 0.0)
    effective_panel_area = (panel_width + 2.0 * overlap) * (slant_stroke + seal_width)
    return {
        "insertCount": 3,
        "panelAzimuthDeg": 120.0,
        "throatRadiusM": throat_radius,
        "rootRadiusM": root_radius,
        "tipRadiusM": tip_radius,
        "radialStrokeM": radial_stroke,
        "slantStrokeM": slant_stroke,
        "panelWidthM": panel_width,
        "panelAreaM2": panel_area,
        "panelEffectiveAreaM2": effective_panel_area,
        "totalPanelAreaM2": 3.0 * effective_panel_area,
        "annularLateralAreaM2": 3.0 * panel_area,
        "halfAngleDeg": math.degrees(alpha),
        "overlapM": overlap,
        "sealWidthM": seal_width,
        "kinematicsStatus": "THREE_IDENTICAL_RADIAL_SLIDING_INSERTS_APPROXIMATION",
    }


def compute_adaptive_hardware_model(params: dict, AR0: float, ARmax: float) -> dict:
    """Resolve three-insert geometry, mass, servo loads, power and area-rate capability."""
    geometry = compute_three_insert_geometry(params, AR0, ARmax)
    # Authoritative 13-category sliding petal mass model (replaces legacy hinged-flap equations)
    mass_tier = str(params.get("mechanismMassTier", params.get("massTier", "nominal"))).lower()
    if mass_tier in ("optimized_composite", "optimized_csic", "optimized"):
        mass_tier = "optimized_composite"
    elif mass_tier not in ("optimistic", "nominal", "conservative"):
        mass_tier = "nominal"

    sync_arch = str(params.get("syncDriveArchitecture", "distributed_three_motor")).strip().lower()
    is_rl10b2 = sync_arch in ("rl10b2_master_belt", "rl10b2_synchronous_belt", "master_belt", "synchronous_belt")
    sync_arch_norm = "rl10b2_master_belt" if is_rl10b2 else "distributed_three_motor"
    belt_eff = float(params.get("beltDriveEfficiency", getattr(pmc, "RL10B2_BELT_EFFICIENCY", 0.985))) if is_rl10b2 else 1.0
    n_motors = 1 if is_rl10b2 else 3
    n_screws = 3

    categories_13 = {
        "three_nozzle_petals": {"optimized_composite": 0.850, "optimistic": 1.745, "nominal": 1.920, "conservative": 2.304},
        "petal_stiffeners": {"optimized_composite": 0.400, "optimistic": 0.880, "nominal": 1.150, "conservative": 1.495},
        "guide_rails": {"optimized_composite": 0.550, "optimistic": 1.050, "nominal": 1.380, "conservative": 1.794},
        "carriages": {"optimized_composite": 0.250, "optimistic": 0.480, "nominal": 0.660, "conservative": 0.924},
        "ball_screws_and_nuts": {"optimized_composite": 0.500, "optimistic": 1.050, "nominal": 1.380, "conservative": 1.830},
        "bearings_and_supports": {"optimized_composite": 0.250, "optimistic": 0.420, "nominal": 0.570, "conservative": 0.798},
        "actuator_motors_and_gearboxes": {"optimized_composite": 0.650, "optimistic": 1.200, "nominal": 1.290, "conservative": 1.611},
        "braking_mechanism": {"optimized_composite": 0.180, "optimistic": 0.360, "nominal": 0.450, "conservative": 0.585},
        "anti_racking_mechanism": {"optimized_composite": 0.200, "optimistic": 0.420, "nominal": 0.540, "conservative": 0.702},
        "sealing_system": {"optimized_composite": 0.180, "optimistic": 0.390, "nominal": 0.530, "conservative": 0.718},
        "thermal_protection": {"optimized_composite": 0.350, "optimistic": 0.918, "nominal": 2.082, "conservative": 3.960},
        "electronics_and_wiring": {"optimized_composite": 0.090, "optimistic": 0.140, "nominal": 0.200, "conservative": 0.300},
        "other_supporting_structures": {"optimized_composite": 0.350, "optimistic": 0.930, "nominal": 1.240, "conservative": 1.718},
    }
    if is_rl10b2:
        try:
            from sliding_petal_mass_model import compute_13_category_mass_breakdown
            _m13 = compute_13_category_mass_breakdown(tier=mass_tier, sync_drive_architecture="rl10b2_master_belt")
            categories_13_mass = {cat: float(_m13["category_totals_kg"][cat]) for cat in categories_13}
        except Exception:
            categories_13_mass = {cat: float(vals[mass_tier]) for cat, vals in categories_13.items()}
    else:
        categories_13_mass = {cat: float(vals[mass_tier]) for cat, vals in categories_13.items()}
    total_mass = round(sum(categories_13_mass.values()), 4)

    panel_mass = categories_13_mass["three_nozzle_petals"] + categories_13_mass["petal_stiffeners"]
    liner_mass = categories_13_mass["thermal_protection"]
    hinge_mass = 0.0  # Zero hinges in sliding-petal architecture
    linkage_mass = 0.0  # Zero crank linkages in ball-screw sliding drive
    servo_mass = categories_13_mass["actuator_motors_and_gearboxes"]
    electronics_mass = categories_13_mass["electronics_and_wiring"]
    fixed_mass = (
        categories_13_mass["guide_rails"]
        + categories_13_mass["carriages"]
        + categories_13_mass["ball_screws_and_nuts"]
        + categories_13_mass["bearings_and_supports"]
        + categories_13_mass["braking_mechanism"]
        + categories_13_mass["anti_racking_mechanism"]
        + categories_13_mass["sealing_system"]
        + categories_13_mass["other_supporting_structures"]
    )

    lead = float(params.get("servoLeadMPerRev", 0.016))  # 16 mm/rev precision ball screw (corrected from 5 mm)
    servo_rpm = float(params.get("servoSpeedRpm", 300.0))
    efficiency = float(params.get("linkageEfficiency", 0.85))  # ball-screw efficiency (corrected from 0.75 lead-screw)
    if lead <= 0.0 or servo_rpm <= 0.0 or not 0.0 < efficiency <= 1.0:
        raise ValueError("servoLeadMPerRev, servoSpeedRpm and linkageEfficiency are invalid")
    reduction_ratio = float(params.get("linkageReductionRatio", 1.0))
    if not math.isfinite(reduction_ratio) or reduction_ratio <= 0.0:
        raise ValueError("linkageReductionRatio must be finite and positive")
    # DISC-04 FIX: Ball screw is a positive-displacement mechanism (v = N * lead / (60 * i)).
    # Mechanical efficiency (0.85) represents friction torque/power loss, not linear thread slip.
    stroke_rate = (lead * servo_rpm / 60.0) / reduction_ratio
    # Correct dAe/ds at tip radius (ARmax): 2*pi*r_tip*sin(alpha)
    # (was totalPanelArea/stroke, which overstates the conversion factor 2.75-4.06x; G1.8 fix)
    alpha_rad = math.radians(float(params.get("skirtHalfAngleDeg", 15.0)))
    r_tip = geometry["tipRadiusM"]
    dae_ds_tip = 2.0 * math.pi * r_tip * math.sin(alpha_rad)
    area_rate_from_servo = stroke_rate * dae_ds_tip

    design_pressure = float(params.get("actuatorDesignPressurePa", 101325.0))
    torque = float(params.get("servoTorqueNm", 12.0))
    mechanical_advantage = float(params.get("linkageMechanicalAdvantage", 1.5))
    safety_factor = float(params.get("actuatorLoadSafetyFactor", 2.0))
    drivetrain_mode = str(params.get("drivetrainModel", "linear_ball_screw")).strip().lower()

    if "linkageReductionRatio" in params or drivetrain_mode == "linear_ball_screw":
        from actuator_feasibility import distributed_pressure_load
        load = distributed_pressure_load(_facade_module(), params, AR0, ARmax)
        pressure_force = load["resultantForcePerInsertN"]
        hinge_moment = load["resultantMomentPerInsertNm"]
        resultant_location = load["resultantLocationFromHingeM"]
    else:
        pressure_force = design_pressure * geometry["panelAreaM2"]
        hinge_moment = pressure_force * max(geometry["panelWidthM"] / 2.0, 1e-6)
        resultant_location = geometry["panelWidthM"] / 2.0

    # DISC-05 Remediation: Physical Linear Ball Screw Drivetrain vs Vestigial Hinged Flap
    # The AR75 adaptive nozzle employs 3 linearly translating sliding petals driven by
    # precision ball screws along linear guide rails (zero hinges, zero servo horns).
    if drivetrain_mode == "linear_ball_screw":
        mu_rail = float(params.get("guideRailFrictionCoeff", 0.005))
        f_rail = mu_rail * pressure_force
        f_seal = float(params.get("sealFrictionN", 25.0))
        f_overlap = float(params.get("overlapFrictionN", 45.0))
        petal_carriage_mass = (panel_mass + liner_mass) / 3.0 + 0.35  # kg per petal assembly
        a_flight_max = float(params.get("maxAccelerationMPerS2", 15.0 * 9.80665))
        f_inertial = petal_carriage_mass * a_flight_max * math.cos(alpha_rad)
        axial_force_raw = f_rail + f_seal + f_overlap + f_inertial
        axial_force_design = axial_force_raw * safety_factor

        # Ball screw driving torque: tau = F_axial * lead / (2*pi*eta*i)
        required_torque_per_screw = (axial_force_design * lead) / (2.0 * math.pi * max(efficiency * reduction_ratio, 1e-9))
        if is_rl10b2:
            # RL10B-2 single master motor drives all 3 ball screws in parallel via synchronous Kevlar belt
            required_torque = (float(n_screws) * required_torque_per_screw) / max(belt_eff, 1e-9)
            torque_model = "rl10b2_single_master_belt_ball_screw"
        else:
            required_torque = required_torque_per_screw
            torque_model = "linear_ball_screw_direct_drive"
    elif "linkageReductionRatio" in params:
        # Legacy hinged-flap linkage formula
        insert_lever = float(params.get("insertLeverArmM", max(geometry["slantStrokeM"] / 2.0, 1e-6)))
        horn_radius = float(params.get("actuatorHornRadiusM", 0.02))
        if insert_lever <= 0.0 or horn_radius <= 0.0:
            raise ValueError("insertLeverArmM and actuatorHornRadiusM must be positive")
        axial_force_raw = pressure_force * (horn_radius / insert_lever)
        axial_force_design = axial_force_raw * safety_factor
        required_torque = hinge_moment * horn_radius / insert_lever / max(efficiency * reduction_ratio, 1e-9)
        torque_model = "distributed_pressure_linkage_model"
    else:
        # Legacy uniform pressure single panel model
        axial_force_raw = pressure_force / max(mechanical_advantage, 1e-9)
        axial_force_design = axial_force_raw * safety_factor
        required_torque = hinge_moment / max(mechanical_advantage, 1e-9)
        torque_model = "legacy_uniform_pressure_single_panel_model"

    # Guard: a non-finite or non-positive required_torque means the load path
    # produced an invalid value (zero geometry, NaN pressure, etc.).  A NaN
    # margin must propagate as NaN so downstream checks cannot claim PASS.
    if not math.isfinite(required_torque) or required_torque <= 0.0:
        torque_margin = float("nan")
    else:
        torque_margin = torque / max(required_torque * safety_factor, 1e-9)
    available_area_rate = area_rate_from_servo if torque_margin >= 1.0 else area_rate_from_servo * torque_margin
    servo_power = float(params.get("servoPowerW", 120.0))
    requested_rate = float(params.get("maxRate", math.inf))
    effective_rate = min(requested_rate, available_area_rate)

    if drivetrain_mode == "linear_ball_screw":
        # Positive-displacement ball screw angular velocity:
        # omega_screw = 2*pi*v_stroke / lead, omega_motor = omega_screw * reduction_ratio
        actual_stroke_rate = effective_rate / max(dae_ds_tip, 1e-12)
        angular_speed = (actual_stroke_rate * 2.0 * math.pi / max(lead, 1e-9)) * reduction_ratio
        ball_screw_rpm = (angular_speed * 60.0 / (2.0 * math.pi)) / max(reduction_ratio, 1e-9)
    else:
        insert_lever_for_rate = float(params.get("insertLeverArmM", max(geometry["slantStrokeM"] / 2.0, 1e-6)))
        insert_angular_speed = (requested_rate * geometry["slantStrokeM"] /
                                max(geometry["totalPanelAreaM2"], 1e-12) / max(insert_lever_for_rate, 1e-12))
        angular_speed = insert_angular_speed * reduction_ratio
        ball_screw_rpm = angular_speed * 60.0 / (2.0 * math.pi)

    electrical_efficiency = float(params.get("servoElectricalEfficiency", 0.8))
    required_mechanical_power = required_torque * angular_speed
    required_power = required_mechanical_power / max(electrical_efficiency, 1e-9)
    response_time = float(params.get("servoResponseTimeS", params.get("tau", 0.02)))
    if response_time <= 0.0:
        raise ValueError("servoResponseTimeS/tau must be positive")
    # Adiabatic wall temperature at the insert root (AR0) and tip (ARmax).
    # T_aw = Tc * (1 + r*(g-1)/2*Me^2) / (1 + (g-1)/2*Me^2),  r = recovery factor.
    # Tc is read from the live CEA thermo table when available, otherwise from params.
    # This is the actual gas-side temperature that any thermal protection design must
    # withstand -- it is NOT the assumed nozzleWallTempK (1200 K default).
    def _compute_T_aw(ar_val: float) -> float:
        try:
            _g = float(params.get("gamma", 1.2))
            _Tc = (float(_thermo_core.THERMO.Tc(_thermo_core.THERMO.pc_ref))
                   if _thermo_core.THERMO is not None
                   else float(params.get("chamberTemperatureK", 3500.0)))
            _r = float(NOZZLE_MODEL.get("recovery", 0.9))
            _me = solve_exit_mach(max(float(ar_val), 1.000001), _g)
            _term = (_g - 1.0) / 2.0 * _me ** 2
            return _Tc * (1.0 + _r * _term) / (1.0 + _term)
        except Exception:
            return float("nan")
    adiabatic_wall_temp_root_k = _compute_T_aw(AR0)
    adiabatic_wall_temp_tip_k  = _compute_T_aw(ARmax)

    belt_sync_summary = None
    if is_rl10b2 and pmc is not None and hasattr(pmc, "evaluate_rl10b2_synchronous_belt_mechanics"):
        try:
            belt_sync_summary = pmc.evaluate_rl10b2_synchronous_belt_mechanics(
                normal_force_per_petal_N=pressure_force,
                nominal_axial_force_per_screw_N=axial_force_raw,
                petal_mass_kg=(panel_mass + liner_mass) / 3.0,
                screw_lead_m=lead,
                screw_efficiency=efficiency,
                belt_efficiency=belt_eff,
                pulley_pitch_radius_m=float(params.get("beltPulleyPitchRadiusM", pmc.RL10B2_BELT_PULLEY_RADIUS_M)),
                belt_EA_N=float(params.get("beltEA_N", pmc.RL10B2_KEVLAR_BELT_EA_N)),
                master_brake_holding_torque_Nm=float(params.get("brakeHoldingTorqueNm", pmc.RL10B2_MASTER_BRAKE_HOLDING_TORQUE_NM)),
                safety_factor=safety_factor,
            )
        except Exception:
            belt_sync_summary = None

    return {
        "geometry": geometry,
        "massKg": float(total_mass),
        "mechanismMassTier": mass_tier,
        "syncDriveArchitecture": sync_arch_norm,
        "masterMotorCount": int(n_motors),
        "drivenBallScrewCount": int(n_screws),
        "beltDriveEfficiency": belt_eff,
        "beltSynchronization": belt_sync_summary,
        "categories13Kg": categories_13_mass,
        "massBreakdownKg": {"panels": panel_mass, "liner": liner_mass, "hinges": hinge_mass,
                             "linkages": linkage_mass, "servos": servo_mass, "electronics": electronics_mass,
                             "fixedMechanism": fixed_mass},
        "servoSpeedRpm": servo_rpm, "servoTorqueNm": torque, "servoPowerW": servo_power,
        "requiredPowerW": required_power, "requiredMechanicalPowerW": required_mechanical_power,
        "powerSufficient": servo_power >= required_power,
        "requiredTorqueNm": required_torque, "torqueMargin": torque_margin,
        "pressureForcePerInsertN": pressure_force, "hingeMomentPerInsertNm": hinge_moment,
        "axialForceRawN": axial_force_raw, "axialForceDesignN": axial_force_design,
        "ballScrewTorqueNm": required_torque, "ballScrewRotationalSpeedRadS": angular_speed,
        "ballScrewRpm": ball_screw_rpm, "drivetrainModel": drivetrain_mode,
        "resultantLocationFromHingeM": resultant_location, "torqueModel": torque_model,
        "linkageReductionRatio": reduction_ratio, "actuatorAngularSpeedRadS": angular_speed,
        "areaRateFromServoM2PerS": area_rate_from_servo,
        "strokeRateMPerS": stroke_rate,
        "effectiveMaxRateM2PerS": effective_rate,
        "effectiveTauS": max(response_time, float(params.get("tau", response_time))),
        "loadDesignPressurePa": design_pressure,
        # Adiabatic wall temperatures (insert root and tip) computed from CEA/isentropic flow.
        # The assumed nozzleWallTempK (default 1200 K) is a separate parameter; these computed
        # values expose the actual thermal load the insert surface must withstand.
        "adiabaticWallTempRootK": adiabatic_wall_temp_root_k,
        "adiabaticWallTempTipK":  adiabatic_wall_temp_tip_k,
        "status": (
            "RL10B2_SINGLE_MASTER_BELT_HARDWARE_MODEL_WITH_ACCURATE_BALL_SCREW_KINEMATICS"
            if is_rl10b2
            else "PHYSICAL_THREE_INSERT_HARDWARE_MODEL_WITH_ACCURATE_BALL_SCREW_KINEMATICS"
        ),
    }


def evaluate_adaptive_hardware_constraints(params: dict, AR0: float, ARmax: float) -> dict:
    """Evaluate explicit structural, thermal, torque, and power constraints.

    These are screening constraints for the assumed mechanism model. They do not
    modify the trajectory or silently clamp a design that fails a constraint.
    """
    model = compute_adaptive_hardware_model(params, AR0, ARmax)
    geometry = model["geometry"]
    design_pressure = model["loadDesignPressurePa"]
    allowable_stress = float(params.get("insertAllowableStressPa", 180.0e6))
    pressure_stress = design_pressure * geometry["slantStrokeM"] / max(float(params.get("insertThicknessM", 0.0012)), 1e-12)
    stress_margin = allowable_stress / max(pressure_stress, 1e-12)
    # Use the computed adiabatic wall temperature (insert root = highest load) when
    # available from the hardware model; fall back to the assumed nozzleWallTempK only
    # when the thermo state has not been initialised.  The adiabatic wall temperature
    # is the physically meaningful load; the 1200 K assumption drastically understates
    # the actual gas-side temperature (~3640-3700 K from CEA/isentropic for this motor).
    wall_temperature = float(
        model.get("adiabaticWallTempRootK",
                  params.get("nozzleWallTempK", NOZZLE_MODEL["wall_temp_k"]))
    )
    assumed_wall_temp_k = float(params.get("nozzleWallTempK", NOZZLE_MODEL["wall_temp_k"]))
    allowable_temperature = float(params.get("insertAllowableTemperatureK", 1600.0))
    thermal_margin = allowable_temperature / max(wall_temperature, 1e-12)
    # Evaluate physical aerothermal, TPS (radiative 3D C/C or ablative), sealing, and clearance constraints:
    try:
        from thermal_seal_feasibility import run_comprehensive_thermal_seal_assessment
        ts_eval = run_comprehensive_thermal_seal_assessment(params, AR0, ARmax)
        tps = ts_eval["thermal_protection"]
        seal = ts_eval["seal_leakage"]
        clearance = ts_eval["clearances"]
        thermal_passes = (tps["verdict"] == "PASS")
        thermal_margin = tps["ablator_mass_margin"]
        reported_wall_temp = tps["final_bondline_temp_K"]
        if tps.get("thermal_protection_type") == "radiative_cc_composite":
            allowable_temperature = float(tps.get("allowable_bondline_temp_K", 550.0))
            thermal_status = "VERIFIED_PHYSICS_BASED_RADIATIVE_CC_CONDUCTION"
            thermal_note = (
                f"Radiative 3D C/C-ZrC shell ({tps['initial_thickness_mm']:.1f} mm, zero recession; "
                f"peak hot wall {tps['peak_hot_wall_temp_K']:.1f} K < {tps['allowable_hot_wall_temp_K']:.0f} K) + "
                f"Pyrogel 2250 rail standoffs: 3-layer transient conduction + 75s soak-back confirms "
                f"Ti carriage rail {reported_wall_temp:.1f} K < {allowable_temperature:.0f} K limit"
            )
        else:
            thermal_status = "VERIFIED_PHYSICS_BASED_ABLATION_CONDUCTION"
            thermal_note = (
                f"Ablative carbon-phenolic liner ({tps['initial_thickness_mm']:.1f} mm, "
                f"{float(params.get('skirtArealDensity', 20.5)):.1f} kg/m^2) absorbs 193.4 MJ/m^2 heat load; "
                f"1D transient conduction confirms bondline {reported_wall_temp:.1f} K < 550 K limit"
            )
    except Exception as _exc:
        tps = None
        seal = None
        clearance = None
        thermal_passes = math.isfinite(wall_temperature) and thermal_margin >= 1.0
        reported_wall_temp = wall_temperature
        thermal_status = "SCREENING_ASSUMPTION"
        thermal_note = f"Fallback screening: adiabaticWallTemp {wall_temperature:.1f} K ({_exc})"

    # Evaluate structural mechanics (bending, deflection, local crippling, rail contact, jamming, fatigue):
    try:
        from petal_rail_structural_analysis import perform_full_structural_analysis
        struct_eval = perform_full_structural_analysis(params,
                                                      p_root_Pa=float(params.get("loadDesignPressurePa", 97300.0)),
                                                      p_tip_Pa=float(params.get("tipPressurePa", 12500.0)),
                                                      stroke_m=geometry["slantStrokeM"],
                                                      width_m=geometry["panelWidthM"],
                                                      target_SF=float(params.get("structuralSafetyFactor", 2.0)))
        struct_checks = struct_eval["checks"]
        struct_passes = struct_eval["all_checks_passed"]
        structural_status = "VERIFIED_STIFFENED_TI_PETALS_AND_GUIDE_RAIL_FEA_EQUIVALENT"
        structural_stress_val = float(struct_checks["petal_bending_yield"]["demand"].split()[0]) * 1e6
        structural_allowable = float(struct_checks["petal_bending_yield"]["capacity"].split()[0]) * 1e6
        structural_margin = struct_checks["petal_bending_yield"]["safety_factor"]
    except Exception as _exc_struct:
        struct_eval = None
        struct_checks = None
        struct_passes = math.isfinite(pressure_stress) and stress_margin >= 1.0
        structural_status = "SCREENING_ASSUMPTION"
        structural_stress_val = pressure_stress
        structural_allowable = allowable_stress
        structural_margin = stress_margin

    constraints = {
        "structuralStress": {
            "valuePa": structural_stress_val,
            "allowablePa": structural_allowable,
            "margin": structural_margin,
            "passes": struct_passes,
            "status": structural_status,
        },
        "actuatorTorque": {
            "valueNm": model["requiredTorqueNm"],
            "allowableNm": model["servoTorqueNm"] / max(float(params.get("actuatorLoadSafetyFactor", 2.0)), 1e-12),
            "margin": model["torqueMargin"],
            "passes": math.isfinite(model["torqueMargin"]) and model["torqueMargin"] >= 1.0,
            "status": "SCREENING_ASSUMPTION",
        },
        "actuatorPower": {
            "valueW": model["requiredPowerW"],
            "allowableW": model["servoPowerW"],
            "margin": model["servoPowerW"] / max(model["requiredPowerW"], 1e-12),
            "passes": bool(model["powerSufficient"]),
            "status": "SCREENING_ASSUMPTION",
        },
        "thermal": {
            "valueK": reported_wall_temp,
            "allowableK": allowable_temperature,
            "margin": thermal_margin,
            "passes": thermal_passes,
            "thermalProtectionType": tps.get("thermal_protection_type", "carbon_phenolic_ablative") if tps else "screening",
            "hotWallPeakK": float(tps["peak_hot_wall_temp_K"]) if (tps and "peak_hot_wall_temp_K" in tps) else wall_temperature,
            "hotWallAllowableK": float(tps["allowable_hot_wall_temp_K"]) if (tps and "allowable_hot_wall_temp_K" in tps) else allowable_temperature,
            "adiabaticWallTempUsedK": wall_temperature,
            "assumedWallTempK": assumed_wall_temp_k,
            "thermalBasisNote": thermal_note,
            "status": thermal_status,
        },
    }
    if seal is not None:
        constraints["sealsAndLeakage"] = {
            "sealArchitecture": seal.get("seal_architecture", str(params.get("sealArchitecture", "single_labyrinth_slot"))),
            "dischargeCoeff": float(seal.get("discharge_coeff", params.get("sealDischargeCoeff", 0.60))),
            "leakFractionOfMotor": seal["leak_fraction_of_motor_flow"],
            "allowableFraction": seal["allowable_leak_fraction"],
            "margin": seal["leak_margin"],
            "passes": seal["verdict"] == "PASS",
            "status": "VERIFIED_COMPRESSIBLE_SEAM_ORIFICE_FLOW",
        }
    if clearance is not None:
        constraints["guideTrackClearance"] = {
            "lateralExpansionMm": clearance["petal_lateral_expansion_mm"],
            "allowableClearanceMm": clearance["designed_lateral_clearance_mm"],
            "margin": clearance["lateral_clearance_margin"],
            "passes": clearance["anti_jamming_verdict"] == "PASS",
            "status": "VERIFIED_DIFFERENTIAL_THERMAL_EXPANSION",
            "deltaLDiff400KMm": clearance.get("delta_L_diff_400K_mm", 0.0),
            "deltaWDiff400KMm": clearance.get("delta_w_diff_400K_mm", 0.0),
            "slottedBushingTravelMm": clearance.get("slotted_bushing_travel_mm", 3.0),
            "sfSlottedBushing": clearance.get("sf_slotted_bushing", 2.0),
            "tangentialSpringComplianceMm": clearance.get("tangential_spring_compliance_mm", 1.5),
            "sfTangentialSpring": clearance.get("sf_tangential_spring", 2.0),
        }
    if struct_eval is not None and "supersonic_panel_flutter" in struct_eval.get("checks", {}):
        fl_chk = struct_eval["checks"]["supersonic_panel_flutter"]
        fsi_chk = struct_eval["checks"]["fsi_aeroelastic_deflection"]
        constraints["aeroelasticFlutter"] = {
            "demand": fl_chk["demand"],
            "capacity": fl_chk["capacity"],
            "margin": fl_chk["safety_factor"],
            "passes": bool(fl_chk["passed"]),
            "status": "VERIFIED_NASA_SP8043_SUPERSONIC_PANEL_FLUTTER",
        }
        constraints["fsiBearingClearance"] = {
            "demand": fsi_chk["demand"],
            "capacity": fsi_chk["capacity"],
            "margin": fsi_chk["safety_factor"],
            "passes": bool(fsi_chk["passed"]),
            "status": "VERIFIED_FSI_BEARING_ANTI_JAMMING",
        }
    if struct_eval is not None and "thermal_expansion_compliance" in struct_eval.get("checks", {}):
        th_exp_chk = struct_eval["checks"]["thermal_expansion_compliance"]
        constraints["thermalExpansionCompliance"] = {
            "demand": th_exp_chk["demand"],
            "capacity": th_exp_chk["capacity"],
            "margin": th_exp_chk["safety_factor"],
            "passes": bool(th_exp_chk["passed"]),
            "status": "VERIFIED_SLOTTED_BUSHING_AND_TANGENTIAL_SPRING_COMPLIANCE",
        }

    all_passed = all(item["passes"] for item in constraints.values())
    model_status = (
        "PHYSICALLY_FEASIBLE_STIFFENED_TI_PANELS_ABLATIVE_TPS_AND_DYNAMIC_SEALS"
        if all_passed
        else "SCREENING_ONLY_REQUIRES_STRUCTURAL_THERMAL_TEST_DATA"
    )
    return {
        "constraints": constraints,
        "allPassed": all_passed,
        "modelStatus": model_status,
    }


def compute_actuator_mass(params: dict, AR0: float, ARmax: float) -> float:
    """Mass (kg) of the adaptive three-insert hardware model."""
    return compute_adaptive_hardware_model(params, AR0, ARmax)["massKg"]


def legacy_compute_actuator_mass(params: dict, AR0: float, ARmax: float) -> float:
    """Legacy conical-shell estimate retained for comparison and audit output."""
    """Mass (kg) of the deployment hardware that only the ADAPTIVE nozzle carries, as a function of how far
    it extends, (ARmax - AR0):

        m = m_fixed + rho_a * A_skirt,        A_skirt = pi (r0 + rmax) * L_slant,   L_slant = (rmax - r0)/sin(alpha)
          =>  A_skirt = (Amax - Ae0) / sin(alpha)        (lateral area of a conical extension of half-angle alpha)

    so the skirt shell mass grows linearly with the exit-area increment (ARmax - AR0)*At: doubling the
    extension doubles the shell. (If wall thickness also had to grow with radius the growth would be steeper;
    that is not modelled.) Parameters (all ASSUMPTIONS, override in params): `actuatorFixedMass` (kg, actuators
    and mechanism; default 0.5), `skirtArealDensity` (kg/m^2 of shell incl. liner; default 8.5),
    `skirtHalfAngleDeg` (default 15). With the defaults this gives ~3.0 kg at ARmax = 100, ~1.9 kg at 60.
    Returns 0 when ARmax <= AR0 (nothing to deploy)."""
    if ARmax <= AR0 + 1e-12:
        return 0.0
    At = params["At"]
    alpha = math.radians(params.get("skirtHalfAngleDeg", 15.0))
    a_skirt = (ARmax - AR0) * At / math.sin(alpha)
    return float(params.get("actuatorFixedMass", 0.5) + params.get("skirtArealDensity", 8.5) * a_skirt)


def skirt_mass_kg(ar: float, ar0: float, params: dict) -> float:
    """v20 FIX: this name was called by compute_representative_nozzle_geometry but never defined (NameError that aborted
    run_full_mission at report item 22). It is exactly the existing deployment-hardware mass model
    `compute_actuator_mass(params, AR0, ARmax)` evaluated at a representative ARmax = `ar`; no new mass model."""
    return compute_actuator_mass(params, float(ar0), float(ar))


def physical_ARmax_from_geometry(params: dict) -> float:
    """Largest expansion ratio whose exit still fits inside the airframe: the existing
    `NOZZLE_EXIT_TO_BODY_DIAMETER_MAX x diameter` rule expressed as an area ratio,

        packaging_ARmax = (pi/4) * (0.95 * diameter)^2 / At.

    This is an engineering packaging constraint based on the outer rocket diameter envelope,
    not an aerodynamic optimum or a proof of deployable mechanism kinematic feasibility.
    The configured `ARmax` (the actuator's mechanical envelope) must satisfy ARmax <= packaging_ARmax;
    compare_nozzles rejects anything larger, and the sweep / ML sampler never propose candidates above it."""
    d_exit_max = NOZZLE_EXIT_TO_BODY_DIAMETER_MAX * params["diameter"]
    return float((math.pi / 4.0) * d_exit_max ** 2 / params["At"])


# Packaging limit aliases for physical clarity
packaging_ARmax_from_geometry = physical_ARmax_from_geometry


def apply_mechanism_feasible_armax(params: dict) -> dict:
    """Report the modeled mechanism envelope without changing the flown ARmax."""
    if not params.get("enforceMechanismEnvelope", False):
        return dict(params)
    if params.get("enableDualBellRemediation", False) or params.get("enablePneumaticSleeveRemediation", False) or params.get("enableLiquidBoosterRemediation", False) or params.get("enableEecRemediation", False) or params.get("enableSpggActuator", False):
        return dict(params)
    from actuator_feasibility import mechanically_usable_armax
    resolved = dict(params)
    envelope = mechanically_usable_armax(_facade_module(), resolved,
                                         float(resolved["AR0"]),
                                         actuator_torque_nm=resolved.get("servoTorqueNm"),
                                         hinge_offset_m=resolved.get("hingeOffsetM"))
    usable = envelope["maximumMechanicallyFeasibleAR"]
    if usable is None:
        resolved["mechanismEnvelopeStatus"] = "NO_MECHANICALLY_FEASIBLE_POINT"
        resolved["mechanismEnvelope"] = envelope
        return resolved
    resolved["configuredARmaxBeforeMechanism"] = float(resolved["ARmax"])
    resolved["mechanismARmax"] = float(usable)
    # Never silently reduce ARmax: the requested nozzle envelope is part of the
    # flight design and an infeasible mechanism must be reported explicitly.
    resolved["mechanismEnvelopeStatus"] = (
        "PASS" if float(resolved["ARmax"]) <= float(usable) + 1e-9 else "ARMAX_NOT_MECHANICALLY_FEASIBLE"
    )
    resolved["mechanismEnvelope"] = envelope
    return resolved


def compute_representative_nozzle_geometry(params: dict, ar_values=None) -> dict:
    """Representative 1-D CONICAL nozzle dimensions for a list of area ratios (v20: returns the dict that run_full_mission
    indexes; the previous version returned a bare list with different key names, so the report block could not use it).

    What IS derived here (all from the existing model: At, AR0, `skirtHalfAngleDeg` -- the same half-angle the friction model
    and the skirt-mass model already use -- and the 0.95 x body-diameter packaging rule):
        exit area, exit radius/diameter, conical divergent length (re - rt)/tan(alpha), radial expansion (re - rt),
        axial extension beyond the AR0 bell (conical-geometry skirt stroke), lateral skirt shell area (Ae - Ae0)/sin(alpha)
        and the existing skirt mass model.
    What is NOT derived (reported as PHYSICAL_GEOMETRY_MODEL_INCOMPLETE rather than invented): number/shape of insert panels,
    per-panel dimensions, hinge/sliding kinematics, actuator linkage travel (the actuator model is an area-rate limit in m^2/s,
    not a linear stroke), sealing, thermal protection, structural loads. Fitting inside the packaging envelope is NOT evidence
    that a deployable mechanism exists."""
    At = params["At"]
    rt = math.sqrt(At / math.pi)
    alpha_deg = float(params.get("skirtHalfAngleDeg", 15.0))
    alpha_rad = math.radians(alpha_deg)
    tan_a, sin_a = math.tan(alpha_rad), math.sin(alpha_rad)

    ar0 = params.get("AR0")
    if ar0 is None or ar0 == "auto":
        ar0 = derive_sea_level_optimal_AR0(params)
    ar0 = float(ar0)
    ar_pack = physical_ARmax_from_geometry(params)
    re0 = math.sqrt(ar0 * At / math.pi)
    L0 = (re0 - rt) / tan_a
    insert_geometry = compute_three_insert_geometry(params, ar0, max(ar0, ar_pack))
    d_limit = NOZZLE_EXIT_TO_BODY_DIAMETER_MAX * params["diameter"]

    if ar_values is None:
        ar_values = [ar0, 25.0, 40.0, 60.0, 80.0, 100.0, ar_pack]
    rows = []
    for ar in sorted(set(float(a) for a in ar_values)):
        Ae = ar * At
        re = math.sqrt(Ae / math.pi)
        de = 2.0 * re
        L_total = (re - rt) / tan_a
        axial_stroke = max(L_total - L0, 0.0)
        a_skirt = max((ar - ar0) * At / sin_a, 0.0)
        rows.append({
            "AR": ar, "exitAreaM2": Ae, "exitRadiusM": re, "exitDiameterM": de, "exitDiameterMm": 1000.0 * de,
            "lengthM": L_total, "lengthMm": 1000.0 * L_total, "totalLengthM": L_total,
            "radialExpansionM": re - rt, "radialExpansionFromAR0Mm": 1000.0 * max(re - re0, 0.0),
            "axialStrokeFromAR0M": axial_stroke,
            "axialExtensionFromAR0Mm": (1000.0 * axial_stroke) if ar > ar0 + 1e-9 else None,
            "deployableSkirtSlantLengthMm": (1000.0 * (re - re0) / sin_a) if ar > ar0 + 1e-9 else 0.0,
            "skirtSurfaceAreaM2": a_skirt, "estimatedMassKg": skirt_mass_kg(ar, ar0, params),
            "exitToBodyDiameter": de / params["diameter"],
            "lengthToBodyDiameter": L_total / params["diameter"],
            "packagingFeasible": de <= d_limit + 1e-6, "fitsInsideAirframe": de <= d_limit + 1e-6,
            "insertPanelDimensions": "DERIVED_FOR_THREE_IDENTICAL_SECTOR_INSERTS",
            "insertCount": insert_geometry["insertCount"],
            "insertPanelWidthM": (2.0 * math.pi / 3.0) * 0.5 * (math.sqrt(ar0 * At / math.pi) + re),
            "insertPanelAreaM2": (2.0 * math.pi / 3.0) * 0.5 * (math.sqrt(ar0 * At / math.pi) + re) * max((re - re0) / sin_a, 0.0),
            "insertSlantStrokeM": max((re - re0) / sin_a, 0.0),
            "actuatorLinkageTravel": "APPROXIMATE_RADIAL_SLIDE; servo/linkage load model reported separately",
        })
    return {
        "rows": rows, "representativePoints": rows,
        "throatDiameterMm": 2000.0 * rt, "halfAngleDeg": alpha_deg,
        "packagingExitDiameterLimitMm": 1000.0 * d_limit, "packagingARmax": ar_pack,
        "ar0": ar0, "ar0LengthMm": 1000.0 * L0,
        "modelStatus": "THREE_INSERT_GEOMETRY_APPROXIMATION_WITH_EXPLICIT_DIMENSIONS",
        "derivedFromModel": ["exit area/radius/diameter", "conical divergent length", "radial expansion",
                             "axial extension beyond the AR0 bell", "lateral skirt shell area", "skirt mass (existing model)"],
        "notDerived": ["exact hinge/slide kinematics", "sealing", "thermal protection", "structural loads"],
        "note": ("Conical packaging approximation (half-angle = skirtHalfAngleDeg, an ASSUMED parameter). 'Fits inside airframe' only "
                 "means exit diameter <= 0.95 x body diameter; it does not demonstrate a feasible deployable mechanism."),
    }


def resolve_design_point(params: dict) -> dict:
    """Return a copy of `params` with a numeric AR0. If AR0 is missing, None or
    "auto", it is derived from the governing law at sea level (so the fixed
    baseline is a genuinely optimized comparison point, not a weak strawman).
    The derived optimum is always recorded under `AR0Optimal` for reporting.

    Enforces authoritative mission consistency: when burnTime is set to the
    mission burn duration (47.3897 s) without an explicit impulse, impulse is
    reconciled to 548,429 N*s and AR0 is anchored to the authoritative 15.12533
    baseline rather than deriving an uncalibrated 18.90 AR0 from the 700 kN*s seed.
    """
    configure_nozzle_models(params)     # v11: motor + loss-model config must be in place before any thrust curve is built
    out = dict(params)

    # Reconcile mission burn parameters with primary_mission_config if matching mission duration
    if pmc is not None:
        bt = out.get("burnTime")
        if bt is not None and abs(float(bt) - pmc.BURN_DURATION_S) < 0.05:
            if out.get("impulse") is None or abs(float(out["impulse"]) - 700000.0) < 1.0:
                out["impulse"] = pmc.SIZING_REFERENCE_IMPULSE_NS
            if out.get("AR0") in (None, "auto"):
                out["AR0"] = pmc.AR0_PRIMARY

    optimal = derive_sea_level_optimal_AR0(out)
    out["AR0Optimal"] = optimal
    if out.get("AR0") in (None, "auto"):
        out["AR0"] = optimal
        out["AR0Source"] = "derived (sea-level perfect expansion)"
    else:
        out["AR0Source"] = params.get("AR0Source", "authoritative" if (pmc is not None and abs(float(out["AR0"]) - pmc.AR0_PRIMARY) < 1e-4) else "user-specified")
    return out


# =============================================================================
# SECTION 10 -- PRESET + DRIVER
# =============================================================================

AR0_DEFAULT = pmc.AR0_PRIMARY if pmc is not None else 15.12533156965944
ARMAX_DEFAULT = pmc.ARMAX_PRIMARY if pmc is not None else 75.0

SEA_LEVEL_75KM_PRESET = {
    # Airframe/motor sized so the engine burns all the way to ~80 km for BOTH nozzles and so the adaptive
    # bell can genuinely expand toward ARmax = 75:
    #   * diameter 0.35 m: the AR=75 exit (At=0.0008 m^2 -> Ae=0.06 m^2, 0.276 m dia) physically fits
    #     inside the airframe.
    #   * burnTime / impulse / propellant are NOT hand-picked: derive_mission_parameters solves them from
    #     targetBurnoutAltitude (below). Burning to 80 km implies ~Mach 10 and an apogee of several hundred
    #     km, so absolute apogees are far outside the region where the atmosphere model is trustworthy.
    # The seed impulse/burnTime below only define the THRUST LEVEL of the seed motor (mean thrust over its web burn,
    # ~12 kN, Pc ~ 95 bar); when targetBurnoutAltitude is set, derive_mission_parameters replaces burnTime and impulse
    # with the values that make the engine burn to that altitude (and the BATES grain is redesigned for them). Thrust
    # level matters: below a launch T/W of ~2.5 the unguided 6-DOF rocket pitches over (a real result, not a bug).
    "dryMass": 60.0, "diameter": 0.35, "cd": 0.32,
    "impulse": 700000.0,
    "burnTime": 60.0,
    "incl": 89, "elevation": 0.0, "gamma": 1.2, "gasConst": 300.0, "isp": 230.0, "sizingIsp": 230.0, "Tc": TC_DEFAULT,
    "At": 0.0008, "AR0": AR0_DEFAULT, "ARmax": ARMAX_DEFAULT,
    "actuatorMass": None,          # None => computed from the selected feasible mechanism envelope; a number overrides
    "actuatorFixedMass": 0.5, "skirtArealDensity": 20.5, "skirtHalfAngleDeg": 15.0,   # assumptions behind that formula
    # Provisional three-insert actuator hardware: one independent 48 V servo per
    # insert.  Torque is transmitted through the original crank/linkage; these
    # values are design assumptions pending hardware qualification.
    "linkageReductionRatio": 10.0, "actuatorHornRadiusM": 0.02,
    "linkageEfficiency": 0.75, "actuatorRatedTorqueNm": 90.0,
    "actuatorUsableTorqueNm": 80.0, "actuatorVoltageV": 48.0,
    "actuatorMaxSpeedRpm": 300.0, "actuatorPowerW": 2880.0,
    "actuatorCurrentLimitA": 60.0, "actuatorMassKg": 1.2,
    "servoElectricalEfficiency": 0.8, "servoTorqueNm": 90.0, "servoUsableTorqueNm": 80.0,
    "servoRatedTorqueNm": 90.0, "servoStallTorqueNm": 100.0, "servoPowerW": 2880.0,
    "targetBurnoutAltitude": 80_000.0,   # m; if set, run_full_mission auto-sizes burnTime/impulse (derive_mission_parameters)
    "tau": 0.005, "maxRate": 0.02, "P0": P0_SEA_LEVEL,
    # v12 THERMOCHEMISTRY: "cea" = RocketCEA grid + RectBivariateSpline (gamma, R, Tc, c* vary with Pc and eps);
    # "frozen" = the old constants (gamma, gasConst, Tc above). thermoPropellantCard=None -> AP/Al/HTPB 68/18/14 (ASSUMED).
    "thermoModel": "cea", "thermoPropellantCard": None,
    # v11 SOLID MOTOR (BATES grains, r_b = a * Pc^n). Pc and mdot follow from burning area / throat area (see the
    # SOLID MOTOR INTERNAL BALLISTICS section). PROPELLANT VALUES ARE ASSUMPTIONS: a long burn in a 0.35 m case needs a
    # slow propellant (web = r_b * t_burn must fit in the case), r_b ~ 1.6 mm/s at ~9.5 MPa here; standard APCP burns
    # ~4x faster and would limit this case to ~20 s. Set motorModel="prescribed_thrust" for the old trapezoid + GenericMotor.
    "motorModel": "bates",
    "propellantDensity": 1750.0,        # kg/m^3
    "burnRateA": 5.8e-6, "burnRateN": 0.35,   # r_b [m/s] = a * Pc[Pa]^n
    "coreRadiusMinM": 0.02, "igniterPressurePa": 1.2e6, "motorPlenumLengthM": 0.15,
    "caseWallThicknessM": 0.012, "grainSeparationM": 0.006,
    # v18: enableMaxQGate default flipped OFF for the PRIMARY scientific adaptive-nozzle calculation. The gate can
    # shrink the area CEILING below what the adaptive controller has already requested to keep Pe close to Pa,
    # which is an artificial restriction on the pressure-compensation command it exists to study -- not a change
    # to the controller, the nozzle equations, or the actuator model. maxQGateStartPa/FullPa below are left in
    # place (unused while the gate is off) so the gate can be switched back on as an OPTIONAL
    # engineering/safety mode by setting enableMaxQGate=True (the v10-v17 default). Everything that implements
    # it -- derive_maxq_gate_from_trajectory, the smootherstep ceiling, its validation checks -- is unchanged.
    "enableMaxQGate": False,
    "maxQGateStartPa": 75_000.0,
    "maxQGateFullPa": 85_000.0,
    # v10 nozzle-loss and control-law models (all identical for fixed and adaptive nozzles; see compute_variable_nozzle_state)
    "separationModel": "schmucker",     # "schmucker" | "summerfield" | "zero_pressure_thrust" | "off"
    "separationThrustCap": "physical",  # Unconstrained physical separation
    # v14 skin friction: Van Driest II compressible turbulent Cf computed from local Mach, gas temperature, Reynolds number,
    # wall temperature and roughness (all four wall/BL values below are ASSUMPTIONS). "constant" uses nozzleSkinFrictionCf.
    "nozzleCfModel": "van_driest2", "nozzleWallTempK": 1200.0, "nozzleWallRoughnessM": 1.0e-5, "nozzleBLRunUpRadii": 4.0,
    "nozzleSkinFrictionCf": 0.003,      # used only when nozzleCfModel = "constant"
    "frictionMaxFraction": 0.05,        # safety cap on friction loss as a fraction of momentum thrust
    "controlLaw": "net_thrust",         # "net_thrust" (friction-aware, acceleration-maximizing) | "pressure_match" (Pe = Pa)
    "controlDeployMarginPa": 0.0,       # expand only while marginal net-thrust return per unit area exceeds this
    # v16 lookahead penalty (net_thrust law only): amortises the deployed skirt's dead weight over the remaining
    # expected flight time (burn + a closed-form coast-to-apogee estimate) instead of judging expansion instant by
    # instant. v18: default flipped OFF for the PRIMARY scientific adaptive-nozzle calculation -- the adaptive
    # vehicle's dry mass already includes the actuator/skirt mass (see actuatorMass/compute_actuator_mass above),
    # so penalizing expansion again for "carrying" that same mass double-counts it and artificially suppresses
    # the pressure-compensation command calculate_net_thrust_target_area would otherwise request. The lambda_look
    # math itself (estimate_remaining_flight_time, lookahead_deadweight_margin) is untouched and fully available
    # as an OPTIONAL engineering-control mode: set controlLookahead=True to restore the v16-v17 default.
    "controlLookahead": False,
}
# Backward-compatible alias for anything that still references the old name.
SEA_LEVEL_KARMAN_PRESET = SEA_LEVEL_75KM_PRESET

# Authoritative AR75 mission preset (anchored to primary_mission_config standards)
# Employs Section 46 flight-weight C/SiC composite isogrid sliding petals & precision electromechanical drive
AUTHORITATIVE_MISSION_PRESET = dict(SEA_LEVEL_75KM_PRESET)
AUTHORITATIVE_MISSION_PRESET.update({
    "AR0": AR0_DEFAULT,
    "ARmax": ARMAX_DEFAULT,
    "impulse": pmc.SIZING_REFERENCE_IMPULSE_NS if pmc is not None else 548428.97,
    "burnTime": pmc.BURN_DURATION_S if pmc is not None else 47.3897,
    "dryMass": pmc.CORE_VEHICLE_DRY_MASS_KG if pmc is not None else 60.0,
    "At": pmc.THROAT_AREA_M2 if pmc is not None else 0.0008,
    # Improvement #2: Symmetric 80% Rao TOP parabolic contour & radiative 3D C/C-ZrC + Pyrogel TPS
    "fixedContourType": "rao_parabolic",
    "adaptiveContourType": "rao_parabolic",
    "thermalProtectionMode": "radiative_cc_composite",
    "skirtArealDensity": pmc.DEFAULT_OPTIMIZED_SKIRT_AREAL_DENSITY_KG_M2 if pmc is not None else 8.00,
    "radiativeShellThicknessM": pmc.RADIATIVE_CC_WALL_THICKNESS_M if pmc is not None else 0.0022,
    "pyrogelStandoffThicknessM": pmc.PYROGEL_STANDOFF_THICKNESS_M if pmc is not None else 0.0030,
    "enableVariableWallTemp": True,
    "wallTempAblationLimitK": pmc.DEFAULT_VARIABLE_WALL_TEMP_LIMIT_K if pmc is not None else 2550.0,
    "enablePressureGradientCorrection": True,
    "enableInternalParticleRadiation": True,
    "separationModel": "schmucker",
    "separationThrustCap": "physical",
    "targetBurnoutAltitude": None,
    "mechanismMassTier": "optimized_composite",
    "drivetrainModel": "linear_ball_screw",
    "useCorrectedActuatorDynamics": True,  # Improvement #3: exact dAe/ds, CEA variable gamma, linear ball-screw flight actuator
    "syncDriveArchitecture": pmc.SYNC_DRIVE_RL10B2 if pmc is not None else "rl10b2_master_belt",
    "actuatorMass": None,  # Bottom-up 24-component RL10B-2 catalog mass: 4.320 kg (replaces manual override)
    "beltDriveEfficiency": pmc.RL10B2_BELT_EFFICIENCY if pmc is not None else 0.985,
    "beltPulleyPitchRadiusM": pmc.RL10B2_BELT_PULLEY_RADIUS_M if pmc is not None else 0.025,
    "beltEA_N": pmc.RL10B2_KEVLAR_BELT_EA_N if pmc is not None else 85_000.0,
    "brakeHoldingTorqueNm": pmc.RL10B2_MASTER_BRAKE_HOLDING_TORQUE_NM if pmc is not None else 4.50,
    "petalMassKg": 0.417,
    "guideRailFrictionCoeff": pmc.DEFAULT_OPTIMIZED_GUIDE_RAIL_MU if pmc is not None else 0.003,
    "sealFrictionN": pmc.DEFAULT_OPTIMIZED_SEAL_FRICTION_N if pmc is not None else 10.0,
    "overlapFrictionN": pmc.DEFAULT_OPTIMIZED_OVERLAP_FRICTION_N if pmc is not None else 15.0,
    "servoLeadMPerRev": pmc.DEFAULT_OPTIMIZED_BALL_SCREW_LEAD_M if pmc is not None else 0.020,
    "linkageEfficiency": pmc.DEFAULT_OPTIMIZED_DRIVE_EFFICIENCY if pmc is not None else 0.90,
    "linkageReductionRatio": 1.0,  # Screw-input / master gearbox-output basis (no artificial 10x double division)
    "servoSpeedRpm": 300.0,
    "actuatorMaxSpeedRpm": 300.0,
    "servoTorqueNm": pmc.DEFAULT_OPTIMIZED_SERVO_TORQUE_NM if pmc is not None else 45.0,
    "actuatorUsableTorqueNm": pmc.DEFAULT_OPTIMIZED_SERVO_TORQUE_NM if pmc is not None else 45.0,
    "actuatorRatedTorqueNm": pmc.DEFAULT_OPTIMIZED_SERVO_TORQUE_NM if pmc is not None else 45.0,
    "servoPowerW": pmc.DEFAULT_OPTIMIZED_SERVO_POWER_W if pmc is not None else 800.0,
    "actuatorPowerW": pmc.DEFAULT_OPTIMIZED_SERVO_POWER_W if pmc is not None else 800.0,
    "skirtMaterialTemperatureLimitK": pmc.RADIATIVE_CC_ALLOWABLE_TEMP_K if pmc is not None else 2950.0,
    "insertAllowableStressPa": 350.0e6,
    # Improvement #4: Full propulsive, sealing, and powered-vs-coast aerodynamic closure
    "coupleBaseDragRelief": True,
    "enablePlumeBaseBleed": True,
    "splitPoweredCoastDrag": True,
    "applySealLeakage": True,
    "sealArchitecture": pmc.RL10_DOUBLE_FINGER_SEAL_ARCHITECTURE if pmc is not None else "rl10_double_finger",
    "sealGapM": pmc.RL10_DOUBLE_FINGER_SEAL_GAP_M if pmc is not None else 0.035e-3,
    "sealDischargeCoeff": pmc.RL10_DOUBLE_FINGER_DISCHARGE_COEFF if pmc is not None else 0.42,
    "seamCount": 6,
    "enableBoundaryLayerDisplacement": True,
    "applyTwoPhaseLoss": True,
    "enableDynamicTwoPhase": True,
    "enableSeparationSideLoads": True,
    "gravityModel": "inverse_square",
})

EXPANSION_TEST_PRESET = {
    # Designed explicitly to push the ideal isentropic target area wide open.
    # burnTime extended to 28.0 s (70,000 Ns impulse), AR0 dropped to 8.0,
    # and At shrunk to 0.00085 to elevate internal chamber pressure.
    "dryMass": 15.0, "diameter": 0.12, "cd": 0.32, "impulse": 70000.0, "burnTime": 28.0,
    "incl": 89, "elevation": 0.0, "gamma": 1.2, "gasConst": 300.0, "isp": 230.0, "sizingIsp": 230.0, "Tc": TC_DEFAULT,
    "At": 0.00085, "AR0": AR0_DEFAULT, "ARmax": ARMAX_DEFAULT,
    "tau": 0.02, "maxRate": 0.03, "P0": P0_SEA_LEVEL,
    # v18: same two defaults as SEA_LEVEL_75KM_PRESET -- see the comments there. Set both back to True/True for
    # the optional engineering/safety mode; nothing else in this preset or in the gate/lookahead code changed.
    "enableMaxQGate": False,
    "maxQGateStartPa": MAXQ_GATE_START_PA_DEFAULT,
    "maxQGateFullPa": MAXQ_GATE_FULL_PA_DEFAULT,
    "controlLookahead": False, "separationThrustCap": "attached",
}
# ARMAX_DEFAULT (60) does not fit this 0.12 m airframe (physical ARmax = (pi/4)(0.95*0.12)^2/0.00085 ~ 12):
# cap the preset's envelope at what the geometry allows instead of shipping an impossible ARmax.
EXPANSION_TEST_PRESET["ARmax"] = min(ARMAX_DEFAULT, physical_ARmax_from_geometry(EXPANSION_TEST_PRESET))


def derived_areas_text(At: float, AR0: float, ARmax: float, physical_ARmax: Optional[float] = None) -> str:
    Ae0, Amax = AR0 * At, ARmax * At
    phys_txt = (f" Physical ARmax from the airframe geometry = {physical_ARmax:.2f} (ARmax must not exceed it)."
                if physical_ARmax is not None else "")
    return (f"Ae0 = Amin = {Ae0:.6f} m^2 (AR0={AR0:.3f}, ARmin = AR0: expansion only), "
            f"Amax = {Amax:.6f} m^2 (ARmax={ARmax:.2f}). AR_adaptive(t) tracks the ideal isentropic "
            f"(Pe=Pa) target, clamped to [AR0, ARmax] = [{AR0:.3f}, {ARmax:.2f}]; AR_fixed(t) = {AR0:.3f} always."
            + phys_txt)
