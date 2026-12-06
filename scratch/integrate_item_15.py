import sys

def main():
    with open('nozzle_sim_21_v4_evidence.py', 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # 1. Parameter extraction
    idx_param = None
    for i, l in enumerate(lines):
        if 'gimbal_side_cap = ' in l:
            idx_param = i
            break
    if idx_param is None:
        raise ValueError("Target param line not found!")

    param_lines = [
        '    enable_relam = bool(params.get("enableBoundaryLayerRelaminarization", getattr(pmc, "DEFAULT_ENABLE_BOUNDARY_LAYER_RELAMINARIZATION", False)))\n',
        '    relam_k_onset = float(params.get("relaminarizationKOnset", getattr(pmc, "DEFAULT_RELAMINARIZATION_ACCELERATION_PARAM_ONSET", 2.0e-6)))\n',
        '    relam_k_full = float(params.get("relaminarizationKFull", getattr(pmc, "DEFAULT_RELAMINARIZATION_ACCELERATION_PARAM_FULL", 4.0e-6)))\n',
        '    relam_boost = float(params.get("relaminarizationSeparationRatioBoost", getattr(pmc, "DEFAULT_RELAMINARIZATION_SEPARATION_RATIO_BOOST", 0.35)))\n',
        '    relam_asym = float(params.get("relaminarizationAsymmetryFactor", getattr(pmc, "DEFAULT_SEPARATION_ASYMMETRY_FACTOR", 0.06)))\n',
        '    relam_side_cap = float(params.get("relamSideForceCapacityN", 5000.0))\n',
    ]
    lines = lines[:idx_param+1] + param_lines + lines[idx_param+1:]

    # 2. Computation and dataset mapping
    idx_comp = None
    for i, l in enumerate(lines):
        if 'adaptiveTvcThrustCosineLossN' in l:
            idx_comp = i
            break
    if idx_comp is None:
        raise ValueError("Target comp line not found!")

    comp_lines = [
        '\n',
        '    # Item 15: Nozzle Exit Plane Asymmetric Boundary-Layer Relaminarization & Dynamic Viscous Separation Inception\n',
        '    _fixed_relam = getattr(pmc, "compute_boundary_layer_relaminarization_and_separation", lambda **k: {\n',
        '        "accelerationParameterK": np.zeros_like(t_thrust), "relaminarizationFraction": np.zeros_like(t_thrust),\n',
        '        "effectiveSeparationPressureRatio": np.full_like(t_thrust, 0.30), "separationPressurePa": np.zeros_like(t_thrust),\n',
        '        "asymmetricRelamSideForceN": np.zeros_like(t_thrust), "peakAccelerationParameterK": 0.0,\n',
        '        "peakRelaminarizationFraction": 0.0, "peakEffectiveSeparationRatio": 0.30,\n',
        '        "peakAsymmetricRelamSideForceN": 0.0, "relamSideLoadMarginOfSafety": 10.0, "isRelamSafe": True,\n',
        '    })(\n',
        '        t_series=t_thrust, pc_series=Pc_t, pa_series=pa_fixed_final, pe_series=fixed_state["Pe"],\n',
        '        ve_series=fixed_state["Ve"], mach_exit_series=mach_fixed, exit_area_m2_series=fixed_ae_array,\n',
        '        tc_k=Tc, gas_constant_r=R, gamma=gamma,\n',
        '        k_onset=relam_k_onset, k_full=relam_k_full, boost_factor=relam_boost,\n',
        '        asymmetry_factor=relam_asym, side_force_cap_n=relam_side_cap,\n',
        '        enable_relam=enable_relam\n',
        '    )\n',
        '\n',
        '    _adaptive_relam = getattr(pmc, "compute_boundary_layer_relaminarization_and_separation", lambda **k: {\n',
        '        "accelerationParameterK": np.zeros_like(t_thrust), "relaminarizationFraction": np.zeros_like(t_thrust),\n',
        '        "effectiveSeparationPressureRatio": np.full_like(t_thrust, 0.30), "separationPressurePa": np.zeros_like(t_thrust),\n',
        '        "asymmetricRelamSideForceN": np.zeros_like(t_thrust), "peakAccelerationParameterK": 0.0,\n',
        '        "peakRelaminarizationFraction": 0.0, "peakEffectiveSeparationRatio": 0.30,\n',
        '        "peakAsymmetricRelamSideForceN": 0.0, "relamSideLoadMarginOfSafety": 10.0, "isRelamSafe": True,\n',
        '    })(\n',
        '        t_series=t_thrust, pc_series=Pc_t, pa_series=pressure_guess, pe_series=adaptive_state["Pe"],\n',
        '        ve_series=adaptive_state["Ve"], mach_exit_series=mach_adaptive, exit_area_m2_series=actual_area,\n',
        '        tc_k=Tc, gas_constant_r=R, gamma=gamma,\n',
        '        k_onset=relam_k_onset, k_full=relam_k_full, boost_factor=relam_boost,\n',
        '        asymmetry_factor=relam_asym, side_force_cap_n=relam_side_cap,\n',
        '        enable_relam=enable_relam\n',
        '    )\n',
        '\n',
        '    dataset["fixedAccelerationParameterK"] = _fixed_relam["accelerationParameterK"]\n',
        '    dataset["adaptiveAccelerationParameterK"] = _adaptive_relam["accelerationParameterK"]\n',
        '    dataset["fixedRelaminarizationFraction"] = _fixed_relam["relaminarizationFraction"]\n',
        '    dataset["adaptiveRelaminarizationFraction"] = _adaptive_relam["relaminarizationFraction"]\n',
        '    dataset["fixedEffectiveSeparationRatio"] = _fixed_relam["effectiveSeparationPressureRatio"]\n',
        '    dataset["adaptiveEffectiveSeparationRatio"] = _adaptive_relam["effectiveSeparationPressureRatio"]\n',
        '    dataset["fixedAsymmetricRelamSideForceN"] = _fixed_relam["asymmetricRelamSideForceN"]\n',
        '    dataset["adaptiveAsymmetricRelamSideForceN"] = _adaptive_relam["asymmetricRelamSideForceN"]\n',
    ]
    lines = lines[:idx_comp+1] + comp_lines + lines[idx_comp+1:]

    # 3. Telemetry dictionary
    idx_dict = None
    for i, l in enumerate(lines):
        if '"alphaTrimDragVectoring": {' in l:
            # find matching closing brace
            for j in range(i, i+35):
                if lines[j].strip() == '},':
                    idx_dict = j
                    break
            break
    if idx_dict is None:
        raise ValueError("Target dict line not found!")

    dict_lines = [
        '        "boundaryLayerRelaminarization": {\n',
        '            "enableBoundaryLayerRelaminarization": enable_relam,\n',
        '            "relaminarizationKOnset": relam_k_onset,\n',
        '            "relaminarizationKFull": relam_k_full,\n',
        '            "relaminarizationSeparationRatioBoost": relam_boost,\n',
        '            "relaminarizationAsymmetryFactor": relam_asym,\n',
        '            "fixedPeakAccelerationParameterK": float(_fixed_relam["peakAccelerationParameterK"]),\n',
        '            "adaptivePeakAccelerationParameterK": float(_adaptive_relam["peakAccelerationParameterK"]),\n',
        '            "fixedPeakRelaminarizationFraction": float(_fixed_relam["peakRelaminarizationFraction"]),\n',
        '            "adaptivePeakRelaminarizationFraction": float(_adaptive_relam["peakRelaminarizationFraction"]),\n',
        '            "fixedPeakEffectiveSeparationRatio": float(_fixed_relam["peakEffectiveSeparationRatio"]),\n',
        '            "adaptivePeakEffectiveSeparationRatio": float(_adaptive_relam["peakEffectiveSeparationRatio"]),\n',
        '            "fixedPeakAsymmetricRelamSideForceN": float(_fixed_relam["peakAsymmetricRelamSideForceN"]),\n',
        '            "adaptivePeakAsymmetricRelamSideForceN": float(_adaptive_relam["peakAsymmetricRelamSideForceN"]),\n',
        '            "fixedRelamSideLoadMarginOfSafety": float(_fixed_relam["relamSideLoadMarginOfSafety"]),\n',
        '            "adaptiveRelamSideLoadMarginOfSafety": float(_adaptive_relam["relamSideLoadMarginOfSafety"]),\n',
        '            "fixedRelamSafe": bool(_fixed_relam["isRelamSafe"]),\n',
        '            "adaptiveRelamSafe": bool(_adaptive_relam["isRelamSafe"]),\n',
        '            "sideForceCapacityN": relam_side_cap,\n',
        '        },\n',
    ]
    lines = lines[:idx_dict+1] + dict_lines + lines[idx_dict+1:]

    with open('nozzle_sim_21_v4_evidence.py', 'w', encoding='utf-8') as f:
        f.writelines(lines)

    print("nozzle_sim_21_v4_evidence.py updated successfully for Item 15.")

if __name__ == '__main__':
    main()
