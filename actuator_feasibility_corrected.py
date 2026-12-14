"""Traceable pressure-load, linkage, actuator, and AR feasibility analysis.

This module is deliberately separate from the flight model. It reports
simulation feasibility and physical-validation readiness without modifying the
nozzle controller or trajectory equations.
"""
from __future__ import annotations

import math
from typing import Any, Iterable

DEFAULT_AR_SWEEP = (15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 80.0, 100.0)
DEFAULT_ACTUATOR_CAPABILITIES_NM = (12.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0)
DEFAULT_HINGE_OFFSETS_M = (0.0, 0.25, 0.5)

# Provisional flight-hardware assumptions.  These are deliberately explicit
# rather than hidden in a pass/fail threshold; they must be replaced by a
# qualified servo datasheet before hardware release.
DEFAULT_ACTUATOR_RATED_TORQUE_NM = 80.0
DEFAULT_ACTUATOR_VOLTAGE_V = 48.0
DEFAULT_ACTUATOR_POWER_W = 2880.0
DEFAULT_ACTUATOR_CURRENT_A = 60.0
DEFAULT_ACTUATOR_MASS_KG = 1.2


def _dae_ds(geometry: dict, area_ratio: float) -> float:
    """v4-evidence CORRECTED mode: exit-area change per unit insert slant stroke, dAe/ds = 2 pi r_exit sin(alpha), from the same cone geometry
    that defines the stroke (r_exit = throat radius x sqrt(area ratio)). The uploaded code uses totalPanelArea/stroke instead, which is
    2.75 to 4.06 times larger over area ratio 20 to 100."""
    import math as _m
    r_exit = float(geometry["throatRadiusM"]) * _m.sqrt(max(float(area_ratio), 1.0))
    return 2.0 * _m.pi * r_exit * _m.sin(_m.radians(float(geometry["halfAngleDeg"])))


def _positive(params: dict, key: str, default: float) -> float:
    value = float(params.get(key, default))
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{key} must be finite and positive")
    return value


def audit_legacy_torque_model(simulator, params: dict, ar0: float, armax: float) -> dict:
    """Reproduce and label the existing 685.5 N m calculation term by term."""
    geometry = simulator.compute_three_insert_geometry(params, ar0, armax)
    pressure_pa = _positive(params, "actuatorDesignPressurePa", 101325.0)
    mechanical_advantage = _positive(params, "linkageMechanicalAdvantage", 1.5)
    loaded_area = geometry["panelAreaM2"]
    pressure_force = pressure_pa * loaded_area
    moment_arm = geometry["panelWidthM"] / 2.0
    hinge_moment = pressure_force * moment_arm
    actuator_torque = hinge_moment / mechanical_advantage
    insert_count = int(geometry["insertCount"])
    return {
        "model": "LEGACY_UNIFORM_PRESSURE_SINGLE_PANEL_ESTIMATE",
        "pressureLoadPa": pressure_pa,
        "pressureDistribution": "uniform",
        "loadedAreaM2": loaded_area,
        "pressureForceN": pressure_force,
        "resultantLocationM": moment_arm,
        "hingeLocation": "not represented; panel_width/2 used as moment arm",
        "perpendicularMomentArmM": moment_arm,
        "hingeMomentNm": hinge_moment,
        "mechanicalAdvantage": mechanical_advantage,
        "insertCount": insert_count,
        "loadSharingAssumption": "not applied; this is one panel/one actuator estimate",
        "actuatorTorquePerInsertNm": actuator_torque,
        "actuatorTorqueTotalNm": actuator_torque * insert_count,
        "actuatorSpeedRpm": float(params.get("servoSpeedRpm", 300.0)),
        "actuatorPowerW": float(params.get("servoTorqueNm", 12.0)) *
                          float(params.get("servoSpeedRpm", 300.0)) * 2.0 * math.pi / 60.0,
        "why685Point5": "The current implementation computes pressure*one panel area*(panel width/2)/mechanical advantage; it does not divide by three.",
    }


def _pressure_value(params: dict, key: str, fallback: float) -> float:
    value = float(params.get(key, fallback))
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{key} must be finite and non-negative")
    return value


def _linkage_transmission(params: dict, hinge_m: float, insert_position_m: float) -> dict:
    """Return the instantaneous planar-linkage torque transmission.

    The actuator crank, connecting link, and insert lever form a triangle.
    Virtual work gives tau_a = M_h * (r*sin(phi_a))/(l*sin(phi_i)).
    Both transmission angles are evaluated at the current insert position,
    rather than replacing the linkage with an arbitrary torque multiplier.
    """
    horn = _positive(params, "actuatorHornRadiusM", 0.02)
    lever = max(float(hinge_m) + max(float(insert_position_m), 0.0), 1e-6)
    # A right-triangle neutral layout is the default.  It remains physically
    # valid as the insert position changes; a supplied fixed linkage length is
    # still checked against the triangle inequalities below.
    link_default = math.hypot(horn, lever)
    linkage_length = _positive(params, "linkageLengthM", link_default)
    if linkage_length < abs(horn - lever) or linkage_length > horn + lever:
        raise ValueError("linkageLengthM cannot form a physical crank-link-insert triangle")
    cos_actuator = (horn * horn + linkage_length * linkage_length - lever * lever) / (2.0 * horn * linkage_length)
    cos_insert = (lever * lever + linkage_length * linkage_length - horn * horn) / (2.0 * lever * linkage_length)
    actuator_angle = math.acos(max(-1.0, min(1.0, cos_actuator)))
    insert_angle = math.acos(max(-1.0, min(1.0, cos_insert)))
    transmission_angle = min(actuator_angle, insert_angle)
    efficiency = _positive(params, "linkageEfficiency", 0.75)
    ratio = horn * max(math.sin(actuator_angle), 1e-6) / (
        lever * max(math.sin(insert_angle), 1e-6) * efficiency
    )
    reduction = _positive(params, "linkageReductionRatio", 1.0)
    ratio /= reduction
    return {
        "linkageLengthM": linkage_length,
        "leverArmM": lever,
        "actuatorAngleDeg": math.degrees(actuator_angle),
        "insertAngleDeg": math.degrees(insert_angle),
        "transmissionAngleDeg": math.degrees(transmission_angle),
        "torqueTransmissionRatio": ratio,
        "mechanicalAdvantage": 1.0 / max(ratio, 1e-12),
        "reductionRatio": reduction,
    }


def optimize_hinge_linkage(simulator, params: dict, ar0: float, armax: float,
                           pressure_differential_pa: float,
                           pressure_root_pa: float | None = None,
                           pressure_tip_pa: float | None = None) -> dict:
    """Select a physical hinge location that minimizes worst-case insert torque.

    The hinge remains on the existing insert stroke.  Candidate locations are
    restricted to the root through 35% of the stroke so the hinge cannot pass
    through the throat or eliminate the insert.  The selected design is a
    reported mechanism parameter; ARmax is never changed by this optimization.
    """
    geometry = simulator.compute_three_insert_geometry(params, ar0, armax)
    stroke = geometry["slantStrokeM"]
    candidates = [stroke * fraction for fraction in (0.0, 0.10, 0.20, 0.30, 0.35)]
    width = geometry["panelWidthM"]
    samples = 41
    designs = []
    for hinge in candidates:
        force = 0.0
        moment = 0.0
        worst_ratio = 0.0
        for index in range(samples):
            x = stroke * index / (samples - 1) if stroke > 0.0 else 0.0
            weight = 0.5 if index in (0, samples - 1) else 1.0
            fraction = x / stroke if stroke > 0.0 else 0.0
            if pressure_root_pa is None or pressure_tip_pa is None:
                local_differential = max(pressure_differential_pa, 0.0)
            else:
                local_differential = max(
                    (1.0 - fraction) * float(pressure_root_pa) +
                    fraction * float(pressure_tip_pa), 0.0
                )
            d_force = weight * local_differential * width * (
                stroke / (samples - 1) if stroke > 0.0 else max(geometry["sealWidthM"], 1e-9)
            )
            force += d_force
            moment += d_force * (hinge + x)
            # The link attaches to the insert at a finite fraction of its
            # length, not at the sealing edge itself; this avoids an
            # impossible zero-moment attachment at the root.
            linkage_position = max(x, 0.20 * stroke)
            transmission = _linkage_transmission(params, hinge, linkage_position)
            worst_ratio = max(worst_ratio, transmission["torqueTransmissionRatio"])
        designs.append({
            "hingeOffsetM": hinge,
            "hingeOffsetFractionOfStroke": hinge / max(stroke, 1e-12),
            "forcePerInsertN": force,
            "hingeMomentPerInsertNm": moment,
            "worstTransmissionRatio": worst_ratio,
            "worstTorqueNm": moment * worst_ratio,
        })
    selected = min(designs, key=lambda item: item["worstTorqueNm"])
    return {
        "selected": selected,
        "candidates": designs,
        "bounds": {"minimumM": 0.0, "maximumM": 0.35 * stroke},
        "optimization": "minimum worst-case per-insert actuator torque",
        "pressureDifferentialPa": pressure_differential_pa,
        "pressureRootPa": pressure_root_pa,
        "pressureTipPa": pressure_tip_pa,
    }


def apply_actuator_dynamics_with_mechanism(
    simulator, params: dict, t, target_arr, Ae_initial: float, Amin: float, Amax: float,
    tau: float, max_rate: float, pressure_arr, chamber_pressure_arr,
    ar0: float, armax: float,
) -> dict:
    """Drive the existing area dynamics through three actuators (or RL10B-2 single-master belt).

    Supports both:
    - 'linear_ball_screw': physical 3-sliding-petal axial drive (guide rail friction + seals +
      overlap drag + inertial load transmitted via precision ball screw, single master RL10B-2
      belt or 3 distributed motors).
    - legacy hinged linkage: explicit crank/link Jacobian when drivetrainModel != 'linear_ball_screw'.

    Uses CEA-derived variable gamma(Pc, AR) when THERMO is available (G1.9 fix), exact
    conical derivative dAe/ds = 2*pi*r_exit*sin(alpha) (G1.8 fix), and non-zero peak-load
    sizing audit (G1.10 fix).
    """
    import numpy as np

    t = np.asarray(t, dtype=np.float64)
    target_arr = np.asarray(target_arr, dtype=np.float64)
    pressure_arr = np.asarray(pressure_arr, dtype=np.float64)
    chamber_pressure_arr = np.asarray(chamber_pressure_arr, dtype=np.float64)
    actual = np.zeros(len(t), dtype=np.float64)
    rate = np.zeros(len(t), dtype=np.float64)
    rate_saturated = [False] * len(t)
    insert_torques = np.zeros((len(t), 3), dtype=np.float64)
    master_torques = np.zeros(len(t), dtype=np.float64)
    available_torque = np.zeros(len(t), dtype=np.float64)
    required_power = np.zeros(len(t), dtype=np.float64)
    required_current = np.zeros(len(t), dtype=np.float64)
    hardware_rate_saturated = [False] * len(t)
    safety_factor = _positive(params, "actuatorLoadSafetyFactor", 2.0)
    voltage = _positive(params, "actuatorVoltageV", DEFAULT_ACTUATOR_VOLTAGE_V)
    power_limit = _positive(params, "actuatorPowerW", params.get("servoPowerW", DEFAULT_ACTUATOR_POWER_W))
    current_limit = _positive(params, "actuatorCurrentLimitA", DEFAULT_ACTUATOR_CURRENT_A)
    rated_torque = _positive(params, "actuatorRatedTorqueNm", params.get("servoTorqueNm", DEFAULT_ACTUATOR_RATED_TORQUE_NM))
    usable_torque = _positive(params, "actuatorUsableTorqueNm", params.get("servoUsableTorqueNm", rated_torque))
    speed_limit_rpm = _positive(params, "actuatorMaxSpeedRpm", params.get("servoSpeedRpm", 300.0))

    drivetrain_mode = str(params.get("drivetrainModel", "")).strip().lower()
    is_sliding_screw = drivetrain_mode == "linear_ball_screw"
    sync_arch = str(params.get("syncDriveArchitecture", "distributed_three_motor")).strip().lower()
    is_rl10b2 = sync_arch in ("rl10b2_master_belt", "rl10b2_synchronous_belt", "master_belt", "synchronous_belt")
    belt_eff = float(params.get("beltDriveEfficiency", 0.985)) if is_rl10b2 else 1.0

    _th = getattr(simulator, "THERMO", None)
    gamma_samples: list[float] = []
    geometry = simulator.compute_three_insert_geometry(params, ar0, armax)
    actual[0] = min(max(Ae_initial, Amin), Amax)

    # Pre-identify non-zero peak pressure differential index for G1.10 audit (never use unignited t=0 if later samples are active)
    diffs_all = chamber_pressure_arr - pressure_arr
    idx_peak_diff = int(np.argmax(diffs_all)) if len(diffs_all) else 0
    _pc_peak = float(chamber_pressure_arr[idx_peak_diff]) if len(chamber_pressure_arr) else 0.0
    if _th is not None and _pc_peak > 0.0:
        _pcl_pk = max(_pc_peak, 0.6e5)
        _g_r_pk = float(_th.props(_pcl_pk, max(ar0, 1.000001))[0])
        _g_t_pk = float(_th.props(_pcl_pk, max(armax, 1.000001))[0])
    else:
        _g_r_pk = _g_t_pk = float(params.get("gamma", 1.2))
    _m_r_pk = simulator.solve_exit_mach(max(ar0, 1.000001), _g_r_pk)
    _m_t_pk = simulator.solve_exit_mach(max(armax, 1.000001), _g_t_pk)
    _p_r_pk = _pc_peak * simulator.isentropic_pressure_ratio(_m_r_pk, _g_r_pk) - float(pressure_arr[idx_peak_diff])
    _p_t_pk = _pc_peak * simulator.isentropic_pressure_ratio(_m_t_pk, _g_t_pk) - float(pressure_arr[idx_peak_diff])

    if not is_sliding_screw:
        selected = optimize_hinge_linkage(
            simulator, params, ar0, armax,
            max(float(diffs_all[idx_peak_diff]), 0.0),
            pressure_root_pa=_p_r_pk,
            pressure_tip_pa=_p_t_pk,
        )["selected"]
        hinge = selected["hingeOffsetM"]
    else:
        selected = None
        hinge = None
        lead_bs = _positive(params, "servoLeadMPerRev", 0.020)
        eta_bs = _positive(params, "linkageEfficiency", 0.90)
        red_bs = _positive(params, "linkageReductionRatio", 1.0)
        mu_rail = max(float(params.get("guideRailFrictionCoeff", 0.003)), 0.0)
        f_seal = max(float(params.get("sealFrictionN", 10.0)), 0.0)
        f_overlap = max(float(params.get("overlapFrictionN", 15.0)), 0.0)
        petal_carriage_mass = float(params.get("petalMassKg", 0.417)) + 0.35
        a_flight_max = float(params.get("maxAccelerationMPerS2", 15.0 * 9.80665))
        alpha_rad = math.radians(float(geometry["halfAngleDeg"]))
        peak_normal_force_n = 0.0
        peak_axial_raw_n = 0.0
        peak_master_torque_nm = 0.0

    for index in range(len(t)):
        current_ar = actual[index - 1] / geometry["throatRadiusM"] ** 2 / math.pi if index else ar0
        current_ar = max(ar0, min(armax, current_ar))
        current_geometry = simulator.compute_three_insert_geometry(params, ar0, current_ar)
        differential = max(float(chamber_pressure_arr[index] - pressure_arr[index]), 0.0)
        # CORRECTED: use the thrust model's CEA-derived effective gamma (depends on chamber pressure and area ratio)
        _pc = float(chamber_pressure_arr[index])
        if _th is not None and _pc > 0.0:
            _pcl = max(_pc, 0.6e5)          # CEA grid floor; the pressure load is ~0 below it
            gamma_root = float(_th.props(_pcl, max(ar0, 1.000001))[0])
            gamma_tip = float(_th.props(_pcl, max(current_ar, 1.000001))[0])
            gamma_samples.extend((gamma_root, gamma_tip))
        else:
            gamma_root = gamma_tip = float(params.get("gamma", 1.2))
        root_mach = simulator.solve_exit_mach(max(ar0, 1.000001), gamma_root)
        tip_mach = simulator.solve_exit_mach(max(current_ar, 1.000001), gamma_tip)
        root_gas_pressure = _pc * simulator.isentropic_pressure_ratio(root_mach, gamma_root)
        tip_gas_pressure = _pc * simulator.isentropic_pressure_ratio(tip_mach, gamma_tip)
        p_root_diff = root_gas_pressure - float(pressure_arr[index])
        p_tip_diff = tip_gas_pressure - float(pressure_arr[index])

        if is_sliding_screw:
            # Physical sliding-petal linear ball-screw load integration
            p_mean_diff = 0.5 * (max(p_root_diff, 0.0) + max(p_tip_diff, 0.0))
            loaded_area = current_geometry["panelWidthM"] * max(current_geometry["slantStrokeM"], 0.0)
            force_normal = p_mean_diff * loaded_area
            f_inertial = (petal_carriage_mass * a_flight_max * math.cos(alpha_rad)) if _pc > 1e3 else 0.0
            f_axial_raw = mu_rail * force_normal + f_seal + f_overlap + f_inertial
            raw_torque = (f_axial_raw * lead_bs) / (2.0 * math.pi * eta_bs * red_bs)
            required_per_screw = raw_torque * safety_factor
            if is_rl10b2:
                master_raw = (3.0 * raw_torque) / max(belt_eff, 1e-6)
                required = master_raw * safety_factor
                # Equal allocation per screw of the single master motor capacity (exact virtual-work equivalence)
                available = (min(rated_torque, usable_torque) * belt_eff) / 3.0
            else:
                master_raw = raw_torque
                required = required_per_screw
                available = min(rated_torque, usable_torque)
            insert_torques[index, :] = raw_torque
            master_torques[index] = master_raw
            available_torque[index] = available
            peak_normal_force_n = max(peak_normal_force_n, force_normal)
            peak_axial_raw_n = max(peak_axial_raw_n, f_axial_raw)
            peak_master_torque_nm = max(peak_master_torque_nm, master_raw)
            torque_margin_ratio = available / max(required_per_screw, 1e-12)
        else:
            local = optimize_hinge_linkage(
                simulator, params, ar0, current_ar, differential,
                pressure_root_pa=p_root_diff,
                pressure_tip_pa=p_tip_diff,
            )["selected"]
            transmission = _linkage_transmission(params, local["hingeOffsetM"], current_geometry["slantStrokeM"] / 2.0)
            raw_torque = local["hingeMomentPerInsertNm"] * transmission["torqueTransmissionRatio"]
            required = raw_torque * safety_factor
            available = min(rated_torque, usable_torque)
            insert_torques[index, :] = raw_torque
            master_torques[index] = raw_torque
            available_torque[index] = available
            torque_margin_ratio = available / max(required, 1e-12)

        if index:
            dt = max(t[index] - t[index - 1], 1e-12)
            target = min(max(target_arr[index], Amin), Amax)
            error = target - actual[index - 1]
            alpha = 1.0 if tau <= 0.0 else 1.0 - math.exp(-dt / tau)
            desired = error * alpha
            torque_margin = min(1.0, torque_margin_ratio)
            angle_rate_limit = speed_limit_rpm * 2.0 * math.pi / 60.0
            area_per_stroke = max(_dae_ds(current_geometry, current_ar), 1e-9)          # CORRECTED: true dAe/ds
            if is_sliding_screw:
                stroke_rate_limit = (speed_limit_rpm / 60.0) * lead_bs / red_bs         # Positive-displacement ball screw (m/s)
            else:
                _lever_rl = max(float(params.get("insertLeverArmM", max(current_geometry["slantStrokeM"] / 2.0, 1e-6))), 1e-9)
                _red_rl = max(float(params.get("linkageReductionRatio", 1.0)), 1e-9)
                stroke_rate_limit = angle_rate_limit * _lever_rl / _red_rl              # CORRECTED: shaft rad/s -> insert stroke m/s
            torque_rate = max_rate * torque_margin
            rate_limit = min(torque_rate, stroke_rate_limit * area_per_stroke)
            delta_max = rate_limit * dt
            delta = min(max(desired, -delta_max), delta_max)
            hardware_rate_saturated[index] = torque_margin < 1.0 or (
                abs(desired) > stroke_rate_limit * area_per_stroke * dt + 1e-15
            )
            rate_saturated[index] = abs(desired) > delta_max + 1e-15
            actual[index] = min(max(actual[index - 1] + delta, Amin), Amax)
            rate[index] = (actual[index] - actual[index - 1]) / dt

        # Convert total exit-area slew rate (m^2/s) -> per-insert stroke rate (m/s) -> motor/screw rad/s -> power
        _area_to_stroke_pw = max(_dae_ds(current_geometry, current_ar), 1e-9)   # CORRECTED: true dAe/ds
        _stroke_rate_pw = abs(rate[index]) / _area_to_stroke_pw                 # m/s (per-insert by symmetry)
        if is_sliding_screw:
            angular_speed = (_stroke_rate_pw * 2.0 * math.pi / lead_bs) * red_bs
            # Power for single master (3 screws / belt_eff) vs single distributed actuator screw
            mechanical_power = required * angular_speed
        else:
            _lever_m_pw = max(float(params.get("insertLeverArmM",
                              max(current_geometry["slantStrokeM"] / 2.0, 1e-6))), 1e-9)
            _reduction_pw = max(float(params.get("linkageReductionRatio", 1.0)), 1e-9)
            angular_speed = _stroke_rate_pw / _lever_m_pw * _reduction_pw  # actuator shaft rad/s
            mechanical_power = required * angular_speed
        required_power[index] = mechanical_power / _positive(params, "servoElectricalEfficiency", 0.8)
        required_current[index] = required_power[index] / voltage

    if is_sliding_screw:
        # Also evaluate physical full-panel peak load so zero-hinge G1.10 audit is grounded in non-zero CEA gas pressure
        _full_area = geometry["panelWidthM"] * max(geometry["slantStrokeM"], 0.0)
        _full_peak_fn = 0.5 * (max(_p_r_pk, 0.0) + max(_p_t_pk, 0.0)) * _full_area
        _audit_fn = max(peak_normal_force_n, _full_peak_fn)
        selected_audit = {
            "model": "LINEAR_BALL_SCREW_SLIDING_PETALS",
            "hingePresent": False,
            "syncDriveArchitecture": "rl10b2_master_belt" if is_rl10b2 else "distributed_three_motor",
            "forcePerInsertN": float(_audit_fn),
            "peakAxialForcePerScrewN": float(peak_axial_raw_n),
            "peakMasterDriveTorqueNm": float(peak_master_torque_nm),
        }
    else:
        selected_audit = selected

    gamma_range = [float(min(gamma_samples)), float(max(gamma_samples))] if gamma_samples else [float(params.get("gamma", 1.2)), float(params.get("gamma", 1.2))]
    if _th is not None and gamma_samples:
        _g100_vals = [float(_th.props(100e5, max(eps, 1.000001))[0]) for eps in (ar0, 0.5 * (ar0 + armax), armax)]
        gamma_100bar_range = [float(min(_g100_vals)), float(max(_g100_vals))]
    else:
        gamma_100bar_range = list(gamma_range)

    return {
        "actual": actual,
        "rate": rate,
        "rateSaturated": rate_saturated,
        "hardwareRateSaturated": hardware_rate_saturated,
        "boundSaturated": [a <= Amin + 1e-9 or a >= Amax - 1e-9 for a in actual],
        "insertTorqueNm": insert_torques,
        "masterDriveTorqueNm": master_torques,
        "availableTorqueNm": available_torque,
        "requiredPowerW": required_power,
        "requiredCurrentA": required_current,
        "actuatorRatedTorqueNm": rated_torque,
        "actuatorVoltageV": voltage,
        "actuatorPowerLimitW": power_limit,
        "actuatorCurrentLimitA": current_limit,
        "actuatorMaxSpeedRpm": speed_limit_rpm,
        "mechanismLayout": "linear_ball_screw_sliding_petals" if is_sliding_screw else "hinged_linkage",
        "syncDriveArchitecture": "rl10b2_master_belt" if (is_sliding_screw and is_rl10b2) else "distributed_three_motor",
        "daeDsModel": "exact_conical_derivative",
        "gasGammaModel": "cea_variable" if gamma_samples else "fixed_gamma",
        "gasGammaRange": gamma_range,
        "gasGamma100BarRange": gamma_100bar_range,
        "selectedHingeOffsetM": hinge,
        "selectedHingeOptimization": selected_audit,
        "safetyFactor": safety_factor,
        "torqueValidation": bool(np.all(available_torque >= np.max(insert_torques, axis=1) * safety_factor)),
        "powerValidation": bool(np.all(required_power <= power_limit + 1e-9)),
        "currentValidation": bool(np.all(required_current <= current_limit + 1e-9)),
    }


def distributed_pressure_load(simulator, params: dict, ar0: float, armax: float,
                              samples: int = 101) -> dict:
    """Integrate pressure force and moment over one insert.

    The insert is represented as a rectangular pressure-loaded surface with
    width and slant stroke from the existing geometry. Pressure varies linearly
    from root to tip. The hinge/load-line geometry is an explicit assumption;
    it is not claimed to be a certified mechanism layout.
    """
    if samples < 3:
        raise ValueError("samples must be at least 3")
    geometry = simulator.compute_three_insert_geometry(params, ar0, armax)
    width = geometry["panelWidthM"]
    stroke = geometry["slantStrokeM"]
    root_pressure = _pressure_value(params, "pressureLoadRootPa", _positive(params, "actuatorDesignPressurePa", 101325.0))
    tip_pressure = _pressure_value(params, "pressureLoadTipPa", root_pressure)
    hinge_offset = float(params.get("hingeOffsetM", 0.0))
    if not math.isfinite(hinge_offset) or hinge_offset < 0.0:
        raise ValueError("hingeOffsetM must be finite and non-negative")
    dx = stroke / (samples - 1) if stroke > 0.0 else 0.0
    force = moment = area = 0.0
    for index in range(samples):
        x = index * dx
        pressure = root_pressure + (tip_pressure - root_pressure) * (x / stroke if stroke > 0.0 else 0.0)
        differential_area = width * dx if stroke > 0.0 else width * max(geometry["sealWidthM"], 1e-9)
        weight = 0.5 if index in (0, samples - 1) else 1.0
        d_force = weight * pressure * differential_area
        force += d_force
        moment += d_force * (hinge_offset + x)
        area += weight * differential_area
    insert_count = int(geometry["insertCount"])
    equal_sharing = bool(params.get("equalInsertLoadSharing", True))
    total_moment = moment * insert_count if equal_sharing else moment
    return {
        "model": "DISTRIBUTED_LINEAR_PRESSURE_LOAD",
        "pressureRootPa": root_pressure,
        "pressureTipPa": tip_pressure,
        "pressureDistribution": "linear root-to-tip",
        "loadedAreaM2": area,
        "resultantForcePerInsertN": force,
        "resultantMomentPerInsertNm": moment,
        "resultantLocationFromHingeM": moment / max(force, 1e-12),
        "hingeOffsetM": hinge_offset,
        "insertCount": insert_count,
        "equalInsertLoadSharing": equal_sharing,
        "loadSharingAssumption": "equal symmetric sharing" if equal_sharing else "no total-load multiplication",
        "totalPressureMomentNm": total_moment,
        "perInsertPressureMomentNm": moment,
        "samples": samples,
    }


def _available_torque(params: dict, angle_deg: float, speed_rpm: float) -> dict:
    """Return angle/speed/temperature derated usable actuator torque."""
    usable = _positive(params, "servoUsableTorqueNm", params.get("servoTorqueNm", 12.0))
    stall = _positive(params, "servoStallTorqueNm", usable)
    rated = _positive(params, "servoRatedTorqueNm", usable)
    if rated > stall:
        raise ValueError("servoRatedTorqueNm cannot exceed servoStallTorqueNm")
    curve = params.get("servoTorqueCurveNm", [])
    curve_factor = 1.0
    if curve:
        points = sorted((float(point[0]), _positive({"value": point[1]}, "value", 0.0)) for point in curve)
        if any(not math.isfinite(angle) for angle, _ in points):
            raise ValueError("servoTorqueCurveNm contains a non-finite angle")
        if angle_deg <= points[0][0]:
            curve_factor = points[0][1] / rated
        elif angle_deg >= points[-1][0]:
            curve_factor = points[-1][1] / rated
        else:
            for (a0, t0), (a1, t1) in zip(points, points[1:], strict=True):
                if a0 <= angle_deg <= a1:
                    fraction = (angle_deg - a0) / max(a1 - a0, 1e-12)
                    curve_factor = ((1.0 - fraction) * t0 + fraction * t1) / rated
                    break
    speed_limit = _positive(params, "servoSpeedRpm", 300.0)
    speed_factor = max(0.0, 1.0 - max(speed_rpm - speed_limit, 0.0) / speed_limit)
    temp_factor = _positive(params, "servoTemperatureDerating", 1.0)
    usable_torque = min(rated, usable) * curve_factor * speed_factor * temp_factor
    return {"stallTorqueNm": stall, "ratedTorqueNm": rated, "usableTorqueNm": usable_torque,
            "curveFactor": curve_factor, "speedFactor": speed_factor, "temperatureFactor": temp_factor,
            "angleDeg": angle_deg, "speedRpm": speed_rpm}


def evaluate_configuration(simulator, params: dict, ar0: float, armax: float) -> dict:
    geometry = simulator.compute_three_insert_geometry(params, ar0, armax)
    load = distributed_pressure_load(simulator, params, ar0, armax)
    safety_factor = _positive(params, "actuatorLoadSafetyFactor", 2.0)
    efficiency = _positive(params, "linkageEfficiency", 0.75)
    reduction_ratio = _positive(params, "linkageReductionRatio", 1.0)
    insert_lever = _positive(params, "insertLeverArmM", max(geometry["slantStrokeM"] / 2.0, 1e-6))
    horn_radius = _positive(params, "actuatorHornRadiusM", 0.02)
    linkage_ratio = horn_radius / insert_lever / efficiency / reduction_ratio
    actuator_torque = load["perInsertPressureMomentNm"] * linkage_ratio
    design_torque = actuator_torque * safety_factor
    angle_deg = float(params.get("actuatorAngleDeg", 90.0))
    speed_rpm = _positive(params, "servoSpeedRpm", 300.0)
    available = _available_torque(params, angle_deg, speed_rpm)
    linear_rate = _positive(params, "maxRate", 0.06) * geometry["slantStrokeM"] / max(geometry["totalPanelAreaM2"], 1e-12)
    angular_rate = linear_rate / insert_lever
    angular_speed = angular_rate * reduction_ratio
    mechanical_power = design_torque * angular_speed
    electrical_efficiency = _positive(params, "servoElectricalEfficiency", 0.8)
    electrical_power = mechanical_power / electrical_efficiency
    rated_power = _positive(params, "servoPowerW", 120.0)
    physical_armax = simulator.physical_ARmax_from_geometry(params)
    checks = {
        "geometry": armax <= physical_armax + 1e-9,
        "stroke": geometry["slantStrokeM"] >= 0.0,
        "torque": available["usableTorqueNm"] >= design_torque,
        "power": rated_power >= electrical_power,
        "rate": angular_speed <= speed_rpm * 2.0 * math.pi / 60.0 + 1e-12,
    }
    active = "geometry" if not checks["geometry"] else next((name for name in ("torque", "power", "stroke", "rate") if not checks[name]), "none")
    return {
        "AR0": float(ar0), "ARmax": float(armax), "physicalARmax": float(physical_armax),
        "exitDiameterM": geometry["tipRadiusM"] * 2.0, "insertStrokeM": geometry["slantStrokeM"],
        "insertAngleDeg": float(params.get("insertAngleDeg", params.get("skirtHalfAngleDeg", 15.0))),
        "hingeLocation": params.get("hingeLocation", "UNSPECIFIED_RADIAL_SLIDE_REFERENCE"),
        "actuatorMountingLocation": params.get("actuatorMountingLocation", "UNSPECIFIED"),
        "actuatorHornRadiusM": horn_radius, "insertLeverArmM": insert_lever,
        "linkageTransmissionRatio": linkage_ratio, "linkageReductionRatio": reduction_ratio,
        "linkageEfficiency": efficiency,
        "safetyFactor": safety_factor, "load": load, "availableTorque": available,
        "actuatorTorquePerInsertNm": actuator_torque, "designTorquePerInsertNm": design_torque,
        "requiredAngularSpeedRadS": angular_speed, "requiredMechanicalPowerW": mechanical_power,
        "requiredElectricalPowerW": electrical_power, "availableElectricalPowerW": rated_power,
        "margins": {"geometry": physical_armax / max(armax, 1e-12),
                    "torque": available["usableTorqueNm"] / max(design_torque, 1e-12),
                    "power": rated_power / max(electrical_power, 1e-12),
                    "rate": (speed_rpm * 2.0 * math.pi / 60.0) / max(angular_speed, 1e-12)},
        "checks": checks, "activeConstraint": active,
        "simulationStatus": "PASS" if all(checks.values()) else "FAIL",
        "physicalValidationStatus": "NOT_READY",
        "assumptions": ["pressure distribution is linear root-to-tip", "three inserts share load equally" if load["equalInsertLoadSharing"] else "total moment is not multiplied by insert count", "linkage geometry is assumed until measured", "thermal and structural data are not available"],
    }


def feasibility_sweep(simulator, params: dict, ar0: float, area_ratios: Iterable[float] = DEFAULT_AR_SWEEP) -> list[dict]:
    rows = []
    physical = simulator.physical_ARmax_from_geometry(params)
    for armax in area_ratios:
        armax = float(armax)
        if not math.isfinite(armax) or armax < ar0:
            rows.append({"ARmax": armax, "simulationStatus": "FAIL", "activeConstraint": "invalid_area_ratio"})
            continue
        result = evaluate_configuration(simulator, params, ar0, armax)
        result["geometryFeasible"] = armax <= physical + 1e-9
        rows.append(result)
    return rows


def architecture_studies(simulator, params: dict, ar0: float) -> list[dict]:
    """Evaluate explicit mechanism redesign candidates without changing the baseline."""
    candidates = (
        ("current_assumed_direct_linkage", 1.0, float(params.get("maxRate", 0.06))),
        ("4_to_1_reduction_same_rate", 4.0, float(params.get("maxRate", 0.06))),
        ("4_to_1_reduction_reduced_rate", 4.0, min(float(params.get("maxRate", 0.06)), 0.02)),
    )
    rows = []
    for name, reduction, max_rate in candidates:
        candidate = dict(params)
        candidate["linkageReductionRatio"] = reduction
        candidate["maxRate"] = max_rate
        result = evaluate_configuration(simulator, candidate, ar0, max(ar0, 20.0))
        candidate_rows = feasibility_sweep(simulator, candidate, ar0)
        feasible_rows = [row for row in candidate_rows if row.get("simulationStatus") == "PASS"]
        result["feasibilitySweep"] = candidate_rows
        result["maximumSimulationFeasibleAR"] = max((row["ARmax"] for row in feasible_rows), default=None)
        result["finalUsableAREnvelopeStatus"] = "SIMULATION_ONLY" if feasible_rows else "NO_SIMULATION_FEASIBLE_DEPLOYMENT"
        result["architecture"] = name
        result["designDecision"] = "CANDIDATE_ONLY_REQUIRES_LINKAGE_BUILD_AND_TEST"
        rows.append(result)
    return rows


def _mechanism_status(checks: dict) -> str:
    """Return the first physical limiter without hiding the other checks."""
    if not checks["geometry"]:
        return "GEOMETRY_FAIL"
    if not checks["mechanism"]:
        return "MECHANISM_FAIL"
    if not checks["torque"]:
        return "TORQUE_FAIL"
    if not checks["power"]:
        return "POWER_FAIL"
    if not checks["rate"]:
        return "RATE_FAIL"
    return "FULLY_FEASIBLE"


def evaluate_mechanism_design(simulator, params: dict, ar0: float, armax: float,
                              actuator_torque_nm: float | None = None,
                              hinge_offset_m: float | None = None,
                              actuator_horn_radius_m: float | None = None,
                              insert_lever_arm_m: float | None = None,
                              linkage_length_m: float | None = None,
                              actuator_mount_position_m: float | None = None) -> dict:
    """Evaluate one three-insert mechanism design without changing the flight model.

    The existing distributed pressure model remains the source of force and hinge
    moment.  This layer makes the per-insert actuator chain explicit and treats
    linkage dimensions as design variables.  The simple lever relationship is
    ``tau_actuator = tau_hinge * horn / (insert_lever * efficiency * reduction)``;
    a measured multi-body linkage can replace this relationship later.
    """
    candidate = dict(params)
    if actuator_torque_nm is not None:
        candidate["servoTorqueNm"] = float(actuator_torque_nm)
        candidate["servoUsableTorqueNm"] = float(actuator_torque_nm)
        candidate["servoRatedTorqueNm"] = float(actuator_torque_nm)
        candidate["servoStallTorqueNm"] = float(actuator_torque_nm)
    if hinge_offset_m is not None:
        candidate["hingeOffsetM"] = float(hinge_offset_m)
    if actuator_horn_radius_m is not None:
        candidate["actuatorHornRadiusM"] = float(actuator_horn_radius_m)
    if insert_lever_arm_m is not None:
        candidate["insertLeverArmM"] = float(insert_lever_arm_m)
    if linkage_length_m is not None:
        candidate["linkageLengthM"] = float(linkage_length_m)
    if actuator_mount_position_m is not None:
        candidate["actuatorMountPositionM"] = float(actuator_mount_position_m)

    geometry = simulator.compute_three_insert_geometry(candidate, ar0, armax)
    load = distributed_pressure_load(simulator, candidate, ar0, armax)
    efficiency = _positive(candidate, "linkageEfficiency", 0.75)
    reduction = _positive(candidate, "linkageReductionRatio", 1.0)
    horn = _positive(candidate, "actuatorHornRadiusM", 0.02)
    lever = _positive(candidate, "insertLeverArmM", max(geometry["slantStrokeM"] / 2.0, 1e-6))
    linkage_length = _positive(candidate, "linkageLengthM", max(horn + lever, 1e-6))
    mount_position = float(candidate.get("actuatorMountPositionM", 0.0))
    if not math.isfinite(mount_position):
        raise ValueError("actuatorMountPositionM must be finite")

    # A simple planar linkage must have enough link length to span the two lever
    # radii. This is a screening check, not a claim of certified kinematics.
    mechanism_ok = (linkage_length >= abs(horn - lever) and
                    linkage_length <= horn + lever and
                    0.0 <= mount_position <= linkage_length)
    ratio = horn / (lever * efficiency * reduction)
    raw_torque = load["perInsertPressureMomentNm"] * ratio
    safety_factor = _positive(candidate, "actuatorLoadSafetyFactor", 2.0)
    design_torque = raw_torque * safety_factor
    capability = _positive(candidate, "servoUsableTorqueNm", candidate.get("servoTorqueNm", 12.0))
    speed_rpm = _positive(candidate, "servoSpeedRpm", 300.0)
    rate = _positive(candidate, "maxRate", 0.06)
    angular_speed = (rate * geometry["slantStrokeM"] /
                     max(geometry["totalPanelAreaM2"], 1e-12) /
                     lever * reduction)
    mechanical_power = design_torque * angular_speed
    electrical_efficiency = _positive(candidate, "servoElectricalEfficiency", 0.8)
    electrical_power = mechanical_power / electrical_efficiency
    power_limit = _positive(candidate, "servoPowerW", 120.0)
    speed_limit = speed_rpm * 2.0 * math.pi / 60.0
    physical_armax = simulator.physical_ARmax_from_geometry(candidate)
    checks = {
        "geometry": armax >= ar0 and armax <= physical_armax + 1e-9,
        "mechanism": mechanism_ok and geometry["slantStrokeM"] >= 0.0,
        "torque": capability >= design_torque,
        "power": power_limit >= electrical_power,
        "rate": angular_speed <= speed_limit + 1e-12,
    }
    status = _mechanism_status(checks)
    torque_values = [raw_torque] * int(geometry["insertCount"])
    design_values = [design_torque] * int(geometry["insertCount"])
    return {
        "AR0": float(ar0), "ARmax": float(armax), "physicalARmax": float(physical_armax),
        "actuatorCapabilityNm": capability, "hingeOffsetM": float(candidate.get("hingeOffsetM", 0.0)),
        "actuatorHornRadiusM": horn, "insertLeverArmM": lever,
        "linkageLengthM": linkage_length, "actuatorMountPositionM": mount_position,
        "linkageTransmissionRatio": ratio, "linkageReductionRatio": reduction,
        "linkageEfficiency": efficiency, "safetyFactor": safety_factor,
        "insertTorqueNm": torque_values, "insertDesignTorqueNm": design_values,
        "maximumInsertTorqueNm": max(torque_values), "maximumInsertDesignTorqueNm": max(design_values),
        "pressureLoad": load, "insertStrokeM": geometry["slantStrokeM"],
        "requiredAngularSpeedRadS": angular_speed, "requiredActuatorSpeedRpm": angular_speed * 60.0 / (2.0 * math.pi),
        "requiredMechanicalPowerW": mechanical_power, "requiredElectricalPowerW": electrical_power,
        "availableActuatorPowerW": power_limit, "torqueMargin": capability / max(design_torque, 1e-12),
        "powerMargin": power_limit / max(electrical_power, 1e-12), "rateMargin": speed_limit / max(angular_speed, 1e-12),
        "checks": checks, "status": status,
        "simulationStatus": "PASS" if all(checks.values()) else "FAIL",
        "physicalValidationStatus": "NOT_READY",
        "assumptions": ["three independent actuators, one per insert",
                         "symmetric inserts produce equal loads in this screening model",
                         "simple lever Jacobian; linkage geometry requires hardware measurement",
                         "safety factor is an engineering assumption until tested"],
    }


def mechanism_design_sweep(simulator, params: dict, ar0: float,
                           area_ratios: Iterable[float] = DEFAULT_AR_SWEEP,
                           actuator_capabilities: Iterable[float] = DEFAULT_ACTUATOR_CAPABILITIES_NM,
                           hinge_offsets: Iterable[float] = DEFAULT_HINGE_OFFSETS_M) -> dict:
    """Sweep actuator and mechanism choices and derive the usable AR envelope."""
    rows: list[dict[str, Any]] = []
    capability_summary: list[dict[str, Any]] = []
    for capability in actuator_capabilities:
        capability_rows: list[dict[str, Any]] = []
        for hinge_offset in hinge_offsets:
            for armax in area_ratios:
                armax = float(armax)
                if not math.isfinite(armax) or armax < ar0:
                    result = {
                        "AR0": float(ar0), "ARmax": armax,
                        "actuatorCapabilityNm": float(capability),
                        "hingeOffsetM": float(hinge_offset),
                        "checks": {"geometry": False, "mechanism": False, "torque": False,
                                    "power": False, "rate": False},
                        "status": "GEOMETRY_FAIL", "simulationStatus": "FAIL",
                        "physicalValidationStatus": "NOT_READY",
                    }
                else:
                    result = evaluate_mechanism_design(simulator, params, ar0, armax,
                                                       actuator_torque_nm=float(capability),
                                                       hinge_offset_m=float(hinge_offset))
                capability_rows.append(result)
                rows.append(result)
        feasible: list[float] = [float(row["ARmax"]) for row in capability_rows if row["status"] == "FULLY_FEASIBLE"]
        capability_summary.append({
            "actuatorCapabilityNm": float(capability),
            "maximumMechanicallyFeasibleAR": max(feasible, default=None),
            "physicalValidationStatus": "NOT_READY",
        })
    feasible_rows = [row for row in rows if row["status"] == "FULLY_FEASIBLE"]
    best = max(feasible_rows, key=lambda row: float(row["ARmax"])) if feasible_rows else None
    return {
        "baselineActuatorTorqueNm": float(params.get("servoTorqueNm", 12.0)),
        "actuatorCapabilitiesNm": [float(value) for value in actuator_capabilities],
        "hingeOffsetsM": [float(value) for value in hinge_offsets],
        "areaRatios": [float(value) for value in area_ratios],
        "rows": rows,
        "capabilitySummary": capability_summary,
        "maximumMechanicallyFeasibleAR": best["ARmax"] if best else None,
        "limitingDesign": best,
        "physicalValidationStatus": "NOT_READY",
        "note": "FULLY_FEASIBLE means all modeled simulation constraints pass; hardware validation remains NOT_READY.",
    }


def mechanically_usable_armax(simulator, params: dict, ar0: float,
                              actuator_torque_nm: float | None = None,
                              hinge_offset_m: float | None = None,
                              samples: int = 201) -> dict:
    """Derive a continuous screening envelope for an explicitly selected design."""
    physical = simulator.physical_ARmax_from_geometry(params)
    if samples < 2:
        raise ValueError("samples must be at least 2")
    candidates = [ar0 + (physical - ar0) * index / (samples - 1) for index in range(samples)]
    results = [evaluate_mechanism_design(simulator, params, ar0, ar,
                                         actuator_torque_nm=actuator_torque_nm,
                                         hinge_offset_m=hinge_offset_m)
               for ar in candidates]
    feasible = [row for row in results if row["status"] == "FULLY_FEASIBLE"]
    maximum = max(feasible, key=lambda row: row["ARmax"]) if feasible else None
    return {
        "AR0": float(ar0), "physicalARmax": float(physical),
        "maximumMechanicallyFeasibleAR": maximum["ARmax"] if maximum else None,
        "limitingDesign": maximum,
        "checks": maximum["checks"] if maximum else None,
        "physicalValidationStatus": "NOT_READY",
    }
