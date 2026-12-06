import sys

def main():
    with open('nozzle_sim_21_v4_evidence.py', 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # 1. Parameter extraction
    idx_param = None
    for i, l in enumerate(lines):
        if 'pibls_cp_shift = ' in l:
            idx_param = i
            break
    if idx_param is None:
        raise ValueError("Target param line not found!")

    param_lines = [
        '    enable_acoustic = bool(params.get("enableAeroacousticNoise", getattr(pmc, "DEFAULT_ENABLE_AEROACOUSTIC_NOISE", False)))\n',
        '    acoustic_eta = float(params.get("acousticEfficiencyEtaOa", getattr(pmc, "DEFAULT_ACOUSTIC_EFFICIENCY_ETA_OA", 0.0060)))\n',
        '    acoustic_df = float(params.get("acousticDirectivityFactor", getattr(pmc, "DEFAULT_ACOUSTIC_DIRECTIVITY_FACTOR", 2.20)))\n',
        '    acoustic_r_near = float(params.get("nearFieldStandoffDistanceM", getattr(pmc, "DEFAULT_NEAR_FIELD_STANDOFF_DISTANCE_M", 0.35)))\n',
        '    acoustic_kappa = float(params.get("dynamicModalAmplificationKappa", getattr(pmc, "DEFAULT_DYNAMIC_MODAL_AMPLIFICATION_KAPPA", 1.25)))\n',
        '    acoustic_endurance = float(params.get("skirtMaterialEnduranceLimitPa", getattr(pmc, "DEFAULT_SKIRT_MATERIAL_ENDURANCE_LIMIT_PA", 150.0e6)))\n',
    ]
    lines = lines[:idx_param+1] + param_lines + lines[idx_param+1:]

    # 2. Computation and dataset mapping
    idx_comp = None
    for i, l in enumerate(lines):
        if 'adaptiveNetBaseThrustN' in l:
            idx_comp = i
            break
    if idx_comp is None:
        raise ValueError("Target comp line not found!")

    comp_lines = [
        '\n',
        '    # Item 17: Supersonic Exhaust Jet Turbulence Entrainment & Near-Field Aeroacoustic Sound Pressure Level (OASPL)\n',
        '    _fixed_acoustic = getattr(pmc, "compute_aeroacoustic_noise_and_skirt_fatigue", lambda **k: {\n',
        '        "mechanicalPowerMW": np.zeros_like(t_thrust), "radiatedAcousticPowerKW": np.zeros_like(t_thrust),\n',
        '        "acousticIntensityKWm2": np.zeros_like(t_thrust), "acousticPressureRmsPa": np.zeros_like(t_thrust),\n',
        '        "overallSoundPressureLevelDb": np.zeros_like(t_thrust), "acousticPeakStressMPa": np.zeros_like(t_thrust),\n',
        '        "acousticFatigueMarginOfSafety": np.full_like(t_thrust, 10.0), "peakRadiatedAcousticPowerKW": 0.0,\n',
        '        "peakAcousticPressureRmsPa": 0.0, "peakOverallSoundPressureLevelDb": 0.0,\n',
        '        "peakAcousticStressMPa": 0.0, "minAcousticFatigueMargin": 10.0, "isAcousticallySafe": True,\n',
        '    })(\n',
        '        t_series=t_thrust, altitude_series=_alt_f, mdot_series=mdot, ve_series=fixed_state["Ve"],\n',
        '        exit_radius_m_series=_fixed_r_exit, skirt_thickness_m=skirt_thickness,\n',
        '        eta_oa=acoustic_eta, directivity_factor=acoustic_df, r_near_m=acoustic_r_near,\n',
        '        kappa_vib=acoustic_kappa, endurance_limit_pa=acoustic_endurance,\n',
        '        enable_acoustic=enable_acoustic\n',
        '    )\n',
        '\n',
        '    _adaptive_acoustic = getattr(pmc, "compute_aeroacoustic_noise_and_skirt_fatigue", lambda **k: {\n',
        '        "mechanicalPowerMW": np.zeros_like(t_thrust), "radiatedAcousticPowerKW": np.zeros_like(t_thrust),\n',
        '        "acousticIntensityKWm2": np.zeros_like(t_thrust), "acousticPressureRmsPa": np.zeros_like(t_thrust),\n',
        '        "overallSoundPressureLevelDb": np.zeros_like(t_thrust), "acousticPeakStressMPa": np.zeros_like(t_thrust),\n',
        '        "acousticFatigueMarginOfSafety": np.full_like(t_thrust, 10.0), "peakRadiatedAcousticPowerKW": 0.0,\n',
        '        "peakAcousticPressureRmsPa": 0.0, "peakOverallSoundPressureLevelDb": 0.0,\n',
        '        "peakAcousticStressMPa": 0.0, "minAcousticFatigueMargin": 10.0, "isAcousticallySafe": True,\n',
        '    })(\n',
        '        t_series=t_thrust, altitude_series=_alt_a, mdot_series=mdot, ve_series=adaptive_state["Ve"],\n',
        '        exit_radius_m_series=_adaptive_r_exit, skirt_thickness_m=skirt_thickness,\n',
        '        eta_oa=acoustic_eta, directivity_factor=acoustic_df, r_near_m=acoustic_r_near,\n',
        '        kappa_vib=acoustic_kappa, endurance_limit_pa=acoustic_endurance,\n',
        '        enable_acoustic=enable_acoustic\n',
        '    )\n',
        '\n',
        '    dataset["fixedRadiatedAcousticPowerKW"] = _fixed_acoustic["radiatedAcousticPowerKW"]\n',
        '    dataset["adaptiveRadiatedAcousticPowerKW"] = _adaptive_acoustic["radiatedAcousticPowerKW"]\n',
        '    dataset["fixedOverallSoundPressureLevelDb"] = _fixed_acoustic["overallSoundPressureLevelDb"]\n',
        '    dataset["adaptiveOverallSoundPressureLevelDb"] = _adaptive_acoustic["overallSoundPressureLevelDb"]\n',
        '    dataset["fixedAcousticPeakStressMPa"] = _fixed_acoustic["acousticPeakStressMPa"]\n',
        '    dataset["adaptiveAcousticPeakStressMPa"] = _adaptive_acoustic["acousticPeakStressMPa"]\n',
        '    dataset["fixedAcousticFatigueMargin"] = _fixed_acoustic["acousticFatigueMarginOfSafety"]\n',
        '    dataset["adaptiveAcousticFatigueMargin"] = _adaptive_acoustic["acousticFatigueMarginOfSafety"]\n',
    ]
    lines = lines[:idx_comp+1] + comp_lines + lines[idx_comp+1:]

    # 3. Telemetry dictionary
    idx_dict = None
    for i, l in enumerate(lines):
        if '"piblsPlumeRecirculation": {' in l:
            # find matching closing brace
            for j in range(i, i+30):
                if lines[j].strip() == '},':
                    idx_dict = j
                    break
            break
    if idx_dict is None:
        raise ValueError("Target dict line not found!")

    dict_lines = [
        '        "aeroacousticNoise": {\n',
        '            "enableAeroacousticNoise": enable_acoustic,\n',
        '            "acousticEfficiencyEtaOa": acoustic_eta,\n',
        '            "acousticDirectivityFactor": acoustic_df,\n',
        '            "nearFieldStandoffDistanceM": acoustic_r_near,\n',
        '            "fixedPeakRadiatedAcousticPowerKW": float(_fixed_acoustic["peakRadiatedAcousticPowerKW"]),\n',
        '            "adaptivePeakRadiatedAcousticPowerKW": float(_adaptive_acoustic["peakRadiatedAcousticPowerKW"]),\n',
        '            "fixedPeakOverallSoundPressureLevelDb": float(_fixed_acoustic["peakOverallSoundPressureLevelDb"]),\n',
        '            "adaptivePeakOverallSoundPressureLevelDb": float(_adaptive_acoustic["peakOverallSoundPressureLevelDb"]),\n',
        '            "fixedPeakAcousticStressMPa": float(_fixed_acoustic["peakAcousticStressMPa"]),\n',
        '            "adaptivePeakAcousticStressMPa": float(_adaptive_acoustic["peakAcousticStressMPa"]),\n',
        '            "fixedMinAcousticFatigueMargin": float(_fixed_acoustic["minAcousticFatigueMargin"]),\n',
        '            "adaptiveMinAcousticFatigueMargin": float(_adaptive_acoustic["minAcousticFatigueMargin"]),\n',
        '            "fixedAcousticallySafe": bool(_fixed_acoustic["isAcousticallySafe"]),\n',
        '            "adaptiveAcousticallySafe": bool(_adaptive_acoustic["isAcousticallySafe"]),\n',
        '        },\n',
    ]
    lines = lines[:idx_dict+1] + dict_lines + lines[idx_dict+1:]

    with open('nozzle_sim_21_v4_evidence.py', 'w', encoding='utf-8') as f:
        f.writelines(lines)

    print("nozzle_sim_21_v4_evidence.py updated successfully for Item 17.")

if __name__ == '__main__':
    main()
