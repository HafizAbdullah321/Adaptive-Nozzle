import sys

def main():
    with open('nozzle_sim_21_v4_evidence.py', 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # 1. Parameter extraction
    target_param = '    actuator_hold_force = float(params.get("actuatorHoldingForceN", getattr(pmc, "DEFAULT_ACTUATOR_HOLDING_FORCE_N", 2000.0)))\n'
    idx_param = None
    for i, l in enumerate(lines):
        if l == target_param:
            idx_param = i
            break
    if idx_param is None:
        raise ValueError("Target param line not found!")

    param_lines = [
        '    enable_alpha_trim = bool(params.get("enableAlphaTrimDragVectoring", getattr(pmc, "DEFAULT_ENABLE_ALPHA_TRIM_DRAG_VECTORING", False)))\n',
        '    wind_v_peak = float(params.get("windShearPeakVelocityMS", getattr(pmc, "DEFAULT_WIND_SHEAR_PEAK_VELOCITY_M_S", 25.0)))\n',
        '    wind_z_peak = float(params.get("windShearPeakAltitudeM", getattr(pmc, "DEFAULT_WIND_SHEAR_PEAK_ALTITUDE_M", 11000.0)))\n',
        '    wind_sigma_z = float(params.get("windShearLayerWidthM", getattr(pmc, "DEFAULT_WIND_SHEAR_LAYER_WIDTH_M", 3500.0)))\n',
        '    c_n_alpha = float(params.get("normalForceCoefficientSlope", getattr(pmc, "DEFAULT_NORMAL_FORCE_COEFFICIENT_SLOPE", 3.20)))\n',
        '    max_gimbal_deg = float(params.get("maxGimbalAngleDeg", getattr(pmc, "DEFAULT_MAX_GIMBAL_ANGLE_DEG", 6.0)))\n',
        '    gimbal_side_cap = float(params.get("gimbalActuatorSideForceCapacityN", getattr(pmc, "DEFAULT_GIMBAL_ACTUATOR_SIDE_FORCE_CAPACITY_N", 5000.0)))\n',
    ]

    # Insert parameters
    lines = lines[:idx_param+1] + param_lines + lines[idx_param+1:]

    # 2. Computation and dataset mapping
    target_comp = '    _adaptive_actuator_margin = getattr(pmc, "compute_actuator_pogo_margin", lambda **k: {\n'
    idx_comp = None
    for i, l in enumerate(lines):
        if l == target_comp:
            # find end of this call
            for j in range(i, i+10):
                if '})(peak_pogo_g=' in lines[j]:
                    idx_comp = j
                    break
            break
    if idx_comp is None:
        raise ValueError("Target comp line not found!")

    comp_lines = [
        '\n',
        '    # Item 14: Dynamic High-Angle Aerodynamic Alpha Pitch-Yaw Trim Drag & Nozzle Vectoring Side-Force Moment Coupling\n',
        '    _fixed_trim = getattr(pmc, "compute_alpha_trim_drag_and_vectoring", lambda **k: {\n',
        '        "effectiveAlphaRad": np.zeros_like(t_thrust), "effectiveAlphaDeg": np.zeros_like(t_thrust),\n',
        '        "trimDragN": np.zeros_like(t_thrust), "aerodynamicNormalForceN": np.zeros_like(t_thrust),\n',
        '        "aerodynamicPitchingMomentNm": np.zeros_like(t_thrust), "gimbalAngleRad": np.zeros_like(t_thrust),\n',
        '        "gimbalAngleDeg": np.zeros_like(t_thrust), "tvcSideForceN": np.zeros_like(t_thrust),\n',
        '        "tvcThrustCosineLossN": np.zeros_like(t_thrust), "peakAlphaDeg": 0.0, "peakTrimDragN": 0.0,\n',
        '        "peakGimbalAngleDeg": 0.0, "peakTvcSideForceN": 0.0, "peakTvcThrustCosineLossN": 0.0,\n',
        '        "tvcAuthorityMargin": 10.0, "gimbalStructuralMargin": 10.0, "isTrimSafe": True,\n',
        '    })(\n',
        '        t_series=t_thrust, altitude_series=_alt_f, velocity_series=vel_fixed_burn,\n',
        '        dynamic_pressure_series=q_fixed_final, thrust_series=fixed_thrust_corrected,\n',
        '        mass_series=dataset.get("fixedVehicleTotalMassKg", np.full_like(t_thrust, float(params["dryMass"] + propellant_mass))),\n',
        '        propellant_mass_initial_kg=float(propellant_mass), dry_mass_kg=float(params_fixed["dryMass"]),\n',
        '        mechanism_mass_kg=0.0, diameter_m=float(params["diameter"]),\n',
        '        c_n_alpha=c_n_alpha, max_gimbal_deg=max_gimbal_deg, actuator_side_cap_n=gimbal_side_cap,\n',
        '        v_peak=wind_v_peak, z_peak=wind_z_peak, sigma_z=wind_sigma_z,\n',
        '        enable_trim=enable_alpha_trim\n',
        '    )\n',
        '\n',
        '    _adaptive_trim = getattr(pmc, "compute_alpha_trim_drag_and_vectoring", lambda **k: {\n',
        '        "effectiveAlphaRad": np.zeros_like(t_thrust), "effectiveAlphaDeg": np.zeros_like(t_thrust),\n',
        '        "trimDragN": np.zeros_like(t_thrust), "aerodynamicNormalForceN": np.zeros_like(t_thrust),\n',
        '        "aerodynamicPitchingMomentNm": np.zeros_like(t_thrust), "gimbalAngleRad": np.zeros_like(t_thrust),\n',
        '        "gimbalAngleDeg": np.zeros_like(t_thrust), "tvcSideForceN": np.zeros_like(t_thrust),\n',
        '        "tvcThrustCosineLossN": np.zeros_like(t_thrust), "peakAlphaDeg": 0.0, "peakTrimDragN": 0.0,\n',
        '        "peakGimbalAngleDeg": 0.0, "peakTvcSideForceN": 0.0, "peakTvcThrustCosineLossN": 0.0,\n',
        '        "tvcAuthorityMargin": 10.0, "gimbalStructuralMargin": 10.0, "isTrimSafe": True,\n',
        '    })(\n',
        '        t_series=t_thrust, altitude_series=_alt_a, velocity_series=vel_adaptive_burn,\n',
        '        dynamic_pressure_series=q_adaptive_final, thrust_series=adaptive_state["totalThrust"],\n',
        '        mass_series=dataset.get("adaptiveVehicleTotalMassKg", np.full_like(t_thrust, float(params_adaptive["dryMass"] + propellant_mass))),\n',
        '        propellant_mass_initial_kg=float(propellant_mass), dry_mass_kg=float(params_adaptive["dryMass"]),\n',
        '        mechanism_mass_kg=actuator_mass, diameter_m=float(params["diameter"]),\n',
        '        c_n_alpha=c_n_alpha, max_gimbal_deg=max_gimbal_deg, actuator_side_cap_n=gimbal_side_cap,\n',
        '        v_peak=wind_v_peak, z_peak=wind_z_peak, sigma_z=wind_sigma_z,\n',
        '        enable_trim=enable_alpha_trim\n',
        '    )\n',
        '\n',
        '    dataset["fixedEffectiveAlphaDeg"] = _fixed_trim["effectiveAlphaDeg"]\n',
        '    dataset["adaptiveEffectiveAlphaDeg"] = _adaptive_trim["effectiveAlphaDeg"]\n',
        '    dataset["fixedTrimDragN"] = _fixed_trim["trimDragN"]\n',
        '    dataset["adaptiveTrimDragN"] = _adaptive_trim["trimDragN"]\n',
        '    dataset["fixedGimbalAngleDeg"] = _fixed_trim["gimbalAngleDeg"]\n',
        '    dataset["adaptiveGimbalAngleDeg"] = _adaptive_trim["gimbalAngleDeg"]\n',
        '    dataset["fixedTvcSideForceN"] = _fixed_trim["tvcSideForceN"]\n',
        '    dataset["adaptiveTvcSideForceN"] = _adaptive_trim["tvcSideForceN"]\n',
        '    dataset["fixedTvcThrustCosineLossN"] = _fixed_trim["tvcThrustCosineLossN"]\n',
        '    dataset["adaptiveTvcThrustCosineLossN"] = _adaptive_trim["tvcThrustCosineLossN"]\n',
    ]

    # Insert computation
    lines = lines[:idx_comp+1] + comp_lines + lines[idx_comp+1:]

    # 3. Telemetry dictionary
    target_dict = '            "actuatorHoldingForceN": actuator_hold_force,\n'
    idx_dict = None
    for i, l in enumerate(lines):
        if l == target_dict:
            # find the closing brace of thrustOscillation
            for j in range(i, i+5):
                if lines[j].strip() == '},':
                    idx_dict = j
                    break
            break
    if idx_dict is None:
        raise ValueError("Target dict line not found!")

    dict_lines = [
        '        "alphaTrimDragVectoring": {\n',
        '            "enableAlphaTrimDragVectoring": enable_alpha_trim,\n',
        '            "windShearPeakVelocityMS": wind_v_peak,\n',
        '            "windShearPeakAltitudeM": wind_z_peak,\n',
        '            "windShearLayerWidthM": wind_sigma_z,\n',
        '            "normalForceCoefficientSlope": c_n_alpha,\n',
        '            "maxGimbalAngleDeg": max_gimbal_deg,\n',
        '            "fixedPeakAlphaDeg": float(_fixed_trim["peakAlphaDeg"]),\n',
        '            "adaptivePeakAlphaDeg": float(_adaptive_trim["peakAlphaDeg"]),\n',
        '            "fixedPeakTrimDragN": float(_fixed_trim["peakTrimDragN"]),\n',
        '            "adaptivePeakTrimDragN": float(_adaptive_trim["peakTrimDragN"]),\n',
        '            "fixedPeakGimbalAngleDeg": float(_fixed_trim["peakGimbalAngleDeg"]),\n',
        '            "adaptivePeakGimbalAngleDeg": float(_adaptive_trim["peakGimbalAngleDeg"]),\n',
        '            "fixedPeakTvcSideForceN": float(_fixed_trim["peakTvcSideForceN"]),\n',
        '            "adaptivePeakTvcSideForceN": float(_adaptive_trim["peakTvcSideForceN"]),\n',
        '            "fixedPeakTvcThrustCosineLossN": float(_fixed_trim["peakTvcThrustCosineLossN"]),\n',
        '            "adaptivePeakTvcThrustCosineLossN": float(_adaptive_trim["peakTvcThrustCosineLossN"]),\n',
        '            "fixedTvcAuthorityMargin": float(_fixed_trim["tvcAuthorityMargin"]),\n',
        '            "adaptiveTvcAuthorityMargin": float(_adaptive_trim["tvcAuthorityMargin"]),\n',
        '            "fixedGimbalStructuralMargin": float(_fixed_trim["gimbalStructuralMargin"]),\n',
        '            "adaptiveGimbalStructuralMargin": float(_adaptive_trim["gimbalStructuralMargin"]),\n',
        '            "fixedTrimSafe": bool(_fixed_trim["isTrimSafe"]),\n',
        '            "adaptiveTrimSafe": bool(_adaptive_trim["isTrimSafe"]),\n',
        '            "gimbalActuatorSideForceCapacityN": gimbal_side_cap,\n',
        '        },\n',
    ]

    # Insert dict
    lines = lines[:idx_dict+1] + dict_lines + lines[idx_dict+1:]

    with open('nozzle_sim_21_v4_evidence.py', 'w', encoding='utf-8') as f:
        f.writelines(lines)

    print("nozzle_sim_21_v4_evidence.py updated successfully.")

if __name__ == '__main__':
    main()
