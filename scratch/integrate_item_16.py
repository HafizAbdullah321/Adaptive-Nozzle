import sys

def main():
    with open('nozzle_sim_21_v4_evidence.py', 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # 1. Parameter extraction
    idx_param = None
    for i, l in enumerate(lines):
        if 'relam_side_cap = ' in l:
            idx_param = i
            break
    if idx_param is None:
        raise ValueError("Target param line not found!")

    param_lines = [
        '    enable_pibls = bool(params.get("enablePiblsPlumeRecirculation", getattr(pmc, "DEFAULT_ENABLE_PIBLS_PLUME_RECIRCULATION", False)))\n',
        '    pibls_min_alt = float(params.get("piblsMinAltitudeM", getattr(pmc, "DEFAULT_PIBLS_MIN_ALTITUDE_M", 12000.0)))\n',
        '    pibls_incipient = float(params.get("piblsIncipientSeparationFactor", getattr(pmc, "DEFAULT_PIBLS_INCIPIENT_SEPARATION_FACTOR", 0.60)))\n',
        '    pibls_k_sep = float(params.get("piblsSeparationLengthCoeff", getattr(pmc, "DEFAULT_PIBLS_SEPARATION_LENGTH_COEFF", 2.50)))\n',
        '    pibls_max_cal = float(params.get("piblsMaxSeparationLengthCalibers", getattr(pmc, "DEFAULT_PIBLS_MAX_SEPARATION_LENGTH_CALIBERS", 2.50)))\n',
        '    korst_c = float(params.get("korstBasePressureCoeff", getattr(pmc, "DEFAULT_KORST_BASE_PRESSURE_COEFF", 0.40)))\n',
        '    korst_beta = float(params.get("korstPressureExponent", getattr(pmc, "DEFAULT_KORST_PRESSURE_EXPONENT", 0.20)))\n',
        '    pibls_cp_shift = float(params.get("piblsCpShiftFraction", getattr(pmc, "DEFAULT_PIBLS_CP_SHIFT_FRACTION", 0.50)))\n',
    ]
    lines = lines[:idx_param+1] + param_lines + lines[idx_param+1:]

    # 2. Computation and dataset mapping
    idx_comp = None
    for i, l in enumerate(lines):
        if 'adaptiveAsymmetricRelamSideForceN' in l:
            idx_comp = i
            break
    if idx_comp is None:
        raise ValueError("Target comp line not found!")

    comp_lines = [
        '\n',
        '    # Item 16: Atmospheric Plume Recirculation Base Pressure & External Aerodynamic Aft-Body Separation (PIBLS)\n',
        '    _fixed_pibls = getattr(pmc, "compute_pibls_and_plume_recirculation", lambda **k: {\n',
        '        "plumeTurningAngleDeg": np.zeros_like(t_thrust), "incipientSeparationAngleDeg": np.zeros_like(t_thrust),\n',
        '        "piblsActive": np.zeros_like(t_thrust, dtype=bool), "upstreamSeparationLengthM": np.zeros_like(t_thrust),\n',
        '        "upstreamSeparationCalibers": np.zeros_like(t_thrust), "basePressurePa": np.asarray(pa_fixed_final, dtype=float),\n',
        '        "basePressureRatio": np.ones_like(t_thrust), "netBaseThrustN": np.zeros_like(t_thrust),\n',
        '        "forwardCpShiftM": np.zeros_like(t_thrust), "staticMarginCalibers": np.full_like(t_thrust, 2.0),\n',
        '        "peakPlumeTurningAngleDeg": 0.0, "peakUpstreamSeparationCalibers": 0.0, "peakBasePressureRatio": 1.0,\n',
        '        "peakNetBaseThrustN": 0.0, "minStaticMarginCalibers": 2.0, "isPiblsStable": True,\n',
        '    })(\n',
        '        t_series=t_thrust, altitude_series=_alt_f, velocity_series=vel_fixed_burn,\n',
        '        mach_inf_series=mach_fixed, pa_series=pa_fixed_final, pc_series=Pc_t,\n',
        '        pe_series=fixed_state["Pe"], mach_exit_series=mach_fixed, exit_area_m2_series=fixed_ae_array,\n',
        '        diameter_m=float(params["diameter"]), gamma=gamma,\n',
        '        min_altitude_m=pibls_min_alt, incipient_factor=pibls_incipient,\n',
        '        sep_length_coeff=pibls_k_sep, max_sep_calibers=pibls_max_cal,\n',
        '        korst_coeff=korst_c, korst_exp=korst_beta, cp_shift_fraction=pibls_cp_shift,\n',
        '        enable_pibls=enable_pibls\n',
        '    )\n',
        '\n',
        '    _adaptive_pibls = getattr(pmc, "compute_pibls_and_plume_recirculation", lambda **k: {\n',
        '        "plumeTurningAngleDeg": np.zeros_like(t_thrust), "incipientSeparationAngleDeg": np.zeros_like(t_thrust),\n',
        '        "piblsActive": np.zeros_like(t_thrust, dtype=bool), "upstreamSeparationLengthM": np.zeros_like(t_thrust),\n',
        '        "upstreamSeparationCalibers": np.zeros_like(t_thrust), "basePressurePa": np.asarray(pressure_guess, dtype=float),\n',
        '        "basePressureRatio": np.ones_like(t_thrust), "netBaseThrustN": np.zeros_like(t_thrust),\n',
        '        "forwardCpShiftM": np.zeros_like(t_thrust), "staticMarginCalibers": np.full_like(t_thrust, 2.0),\n',
        '        "peakPlumeTurningAngleDeg": 0.0, "peakUpstreamSeparationCalibers": 0.0, "peakBasePressureRatio": 1.0,\n',
        '        "peakNetBaseThrustN": 0.0, "minStaticMarginCalibers": 2.0, "isPiblsStable": True,\n',
        '    })(\n',
        '        t_series=t_thrust, altitude_series=_alt_a, velocity_series=vel_adaptive_burn,\n',
        '        mach_inf_series=mach_adaptive, pa_series=pressure_guess, pc_series=Pc_t,\n',
        '        pe_series=adaptive_state["Pe"], mach_exit_series=mach_adaptive, exit_area_m2_series=actual_area,\n',
        '        diameter_m=float(params["diameter"]), gamma=gamma,\n',
        '        min_altitude_m=pibls_min_alt, incipient_factor=pibls_incipient,\n',
        '        sep_length_coeff=pibls_k_sep, max_sep_calibers=pibls_max_cal,\n',
        '        korst_coeff=korst_c, korst_exp=korst_beta, cp_shift_fraction=pibls_cp_shift,\n',
        '        enable_pibls=enable_pibls\n',
        '    )\n',
        '\n',
        '    dataset["fixedPlumeTurningAngleDeg"] = _fixed_pibls["plumeTurningAngleDeg"]\n',
        '    dataset["adaptivePlumeTurningAngleDeg"] = _adaptive_pibls["plumeTurningAngleDeg"]\n',
        '    dataset["fixedPiblsActive"] = _fixed_pibls["piblsActive"]\n',
        '    dataset["adaptivePiblsActive"] = _adaptive_pibls["piblsActive"]\n',
        '    dataset["fixedUpstreamSeparationCalibers"] = _fixed_pibls["upstreamSeparationCalibers"]\n',
        '    dataset["adaptiveUpstreamSeparationCalibers"] = _adaptive_pibls["upstreamSeparationCalibers"]\n',
        '    dataset["fixedBasePressureRatio"] = _fixed_pibls["basePressureRatio"]\n',
        '    dataset["adaptiveBasePressureRatio"] = _adaptive_pibls["basePressureRatio"]\n',
        '    dataset["fixedNetBaseThrustN"] = _fixed_pibls["netBaseThrustN"]\n',
        '    dataset["adaptiveNetBaseThrustN"] = _adaptive_pibls["netBaseThrustN"]\n',
    ]
    lines = lines[:idx_comp+1] + comp_lines + lines[idx_comp+1:]

    # 3. Telemetry dictionary
    idx_dict = None
    for i, l in enumerate(lines):
        if '"boundaryLayerRelaminarization": {' in l:
            # find matching closing brace
            for j in range(i, i+30):
                if lines[j].strip() == '},':
                    idx_dict = j
                    break
            break
    if idx_dict is None:
        raise ValueError("Target dict line not found!")

    dict_lines = [
        '        "piblsPlumeRecirculation": {\n',
        '            "enablePiblsPlumeRecirculation": enable_pibls,\n',
        '            "piblsMinAltitudeM": pibls_min_alt,\n',
        '            "piblsIncipientSeparationFactor": pibls_incipient,\n',
        '            "piblsSeparationLengthCoeff": pibls_k_sep,\n',
        '            "piblsMaxSeparationLengthCalibers": pibls_max_cal,\n',
        '            "korstBasePressureCoeff": korst_c,\n',
        '            "korstPressureExponent": korst_beta,\n',
        '            "fixedPeakPlumeTurningAngleDeg": float(_fixed_pibls["peakPlumeTurningAngleDeg"]),\n',
        '            "adaptivePeakPlumeTurningAngleDeg": float(_adaptive_pibls["peakPlumeTurningAngleDeg"]),\n',
        '            "fixedPeakUpstreamSeparationCalibers": float(_fixed_pibls["peakUpstreamSeparationCalibers"]),\n',
        '            "adaptivePeakUpstreamSeparationCalibers": float(_adaptive_pibls["peakUpstreamSeparationCalibers"]),\n',
        '            "fixedPeakBasePressureRatio": float(_fixed_pibls["peakBasePressureRatio"]),\n',
        '            "adaptivePeakBasePressureRatio": float(_adaptive_pibls["peakBasePressureRatio"]),\n',
        '            "fixedPeakNetBaseThrustN": float(_fixed_pibls["peakNetBaseThrustN"]),\n',
        '            "adaptivePeakNetBaseThrustN": float(_adaptive_pibls["peakNetBaseThrustN"]),\n',
        '            "fixedMinStaticMarginCalibers": float(_fixed_pibls["minStaticMarginCalibers"]),\n',
        '            "adaptiveMinStaticMarginCalibers": float(_adaptive_pibls["minStaticMarginCalibers"]),\n',
        '            "fixedPiblsStable": bool(_fixed_pibls["isPiblsStable"]),\n',
        '            "adaptivePiblsStable": bool(_adaptive_pibls["isPiblsStable"]),\n',
        '        },\n',
    ]
    lines = lines[:idx_dict+1] + dict_lines + lines[idx_dict+1:]

    with open('nozzle_sim_21_v4_evidence.py', 'w', encoding='utf-8') as f:
        f.writelines(lines)

    print("nozzle_sim_21_v4_evidence.py updated successfully for Item 16.")

if __name__ == '__main__':
    main()
