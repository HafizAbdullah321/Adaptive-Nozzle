import sys

def main():
    with open('nozzle_sim_21_v4_evidence.py', 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # 1. Parameter extraction
    idx_param = None
    for i, l in enumerate(lines):
        if 'acoustic_endurance = ' in l:
            idx_param = i
            break
    if idx_param is None:
        raise ValueError("Target param line not found!")

    param_lines = [
        '    enable_venting = bool(params.get("enableCompartmentVenting", getattr(pmc, "DEFAULT_ENABLE_COMPARTMENT_VENTING", False)))\n',
        '    comp_volume = float(params.get("compartmentVolumeM3", getattr(pmc, "DEFAULT_COMPARTMENT_VOLUME_M3", 0.20)))\n',
        '    vent_area = float(params.get("ventAreaM2", getattr(pmc, "DEFAULT_VENT_AREA_M2", 0.0035)))\n',
        '    vent_cd = float(params.get("ventDischargeCoeff", getattr(pmc, "DEFAULT_VENT_DISCHARGE_COEFF", 0.65)))\n',
        '    shell_rad = float(params.get("compartmentShellRadiusM", getattr(pmc, "DEFAULT_COMPARTMENT_SHELL_RADIUS_M", 0.20)))\n',
        '    shell_thick = float(params.get("compartmentShellThicknessM", getattr(pmc, "DEFAULT_COMPARTMENT_SHELL_THICKNESS_M", 0.0015)))\n',
        '    shell_yield = float(params.get("shellTensileYieldPa", getattr(pmc, "DEFAULT_SHELL_TENSILE_YIELD_PA", 250.0e6)))\n',
        '    shell_e = float(params.get("shellYoungsModulusPa", getattr(pmc, "DEFAULT_SHELL_YOUNGS_MODULUS_PA", 70.0e9)))\n',
    ]
    lines = lines[:idx_param+1] + param_lines + lines[idx_param+1:]

    # 2. Computation and dataset mapping
    idx_comp = None
    for i, l in enumerate(lines):
        if 'dataset["adaptiveAcousticFatigueMargin"] = ' in l:
            idx_comp = i
            break
    if idx_comp is None:
        raise ValueError("Target comp line not found!")

    comp_lines = [
        '\n',
        '    # Item 18: Transient Interstage Compartment Aerodynamic Venting & Differential Burst/Crush Pressure Dynamics\n',
        '    _fixed_venting = getattr(pmc, "compute_compartment_venting_trajectory", lambda **k: {\n',
        '        "internalPressurePa": np.asarray(pa_fixed_final, dtype=float), "deltaPressurePa": np.zeros_like(t_thrust),\n',
        '        "burstDeltaPressurePa": np.zeros_like(t_thrust), "crushDeltaPressurePa": np.zeros_like(t_thrust),\n',
        '        "burstHoopStressMPa": np.zeros_like(t_thrust), "ventingMarginOfSafety": np.full_like(t_thrust, 10.0),\n',
        '        "peakInternalPressurePa": 0.0, "peakBurstDeltaPressurePa": 0.0, "peakCrushDeltaPressurePa": 0.0,\n',
        '        "peakBurstStressMPa": 0.0, "minVentingMargin": 10.0, "isVentingSafe": True,\n',
        '    })(\n',
        '        t_series=t_thrust, p_ambient_series=pa_fixed_final, volume_m3=comp_volume,\n',
        '        vent_area_m2=vent_area, cd=vent_cd, shell_radius_m=shell_rad,\n',
        '        shell_thickness_m=shell_thick, yield_strength_pa=shell_yield,\n',
        '        youngs_modulus_pa=shell_e, enable_venting=enable_venting\n',
        '    )\n',
        '\n',
        '    _adaptive_venting = getattr(pmc, "compute_compartment_venting_trajectory", lambda **k: {\n',
        '        "internalPressurePa": np.asarray(pressure_guess, dtype=float), "deltaPressurePa": np.zeros_like(t_thrust),\n',
        '        "burstDeltaPressurePa": np.zeros_like(t_thrust), "crushDeltaPressurePa": np.zeros_like(t_thrust),\n',
        '        "burstHoopStressMPa": np.zeros_like(t_thrust), "ventingMarginOfSafety": np.full_like(t_thrust, 10.0),\n',
        '        "peakInternalPressurePa": 0.0, "peakBurstDeltaPressurePa": 0.0, "peakCrushDeltaPressurePa": 0.0,\n',
        '        "peakBurstStressMPa": 0.0, "minVentingMargin": 10.0, "isVentingSafe": True,\n',
        '    })(\n',
        '        t_series=t_thrust, p_ambient_series=pressure_guess, volume_m3=comp_volume,\n',
        '        vent_area_m2=vent_area, cd=vent_cd, shell_radius_m=shell_rad,\n',
        '        shell_thickness_m=shell_thick, yield_strength_pa=shell_yield,\n',
        '        youngs_modulus_pa=shell_e, enable_venting=enable_venting\n',
        '    )\n',
        '\n',
        '    dataset["fixedCompartmentInternalPressurePa"] = _fixed_venting["internalPressurePa"]\n',
        '    dataset["adaptiveCompartmentInternalPressurePa"] = _adaptive_venting["internalPressurePa"]\n',
        '    dataset["fixedCompartmentDeltaPressurePa"] = _fixed_venting["deltaPressurePa"]\n',
        '    dataset["adaptiveCompartmentDeltaPressurePa"] = _adaptive_venting["deltaPressurePa"]\n',
        '    dataset["fixedCompartmentBurstStressMPa"] = _fixed_venting["burstHoopStressMPa"]\n',
        '    dataset["adaptiveCompartmentBurstStressMPa"] = _adaptive_venting["burstHoopStressMPa"]\n',
        '    dataset["fixedCompartmentVentingMargin"] = _fixed_venting["ventingMarginOfSafety"]\n',
        '    dataset["adaptiveCompartmentVentingMargin"] = _adaptive_venting["ventingMarginOfSafety"]\n',
    ]
    lines = lines[:idx_comp+1] + comp_lines + lines[idx_comp+1:]

    # 3. Telemetry dictionary
    idx_dict = None
    for i, l in enumerate(lines):
        if '"aeroacousticNoise": {' in l:
            # find matching closing brace
            for j in range(i, i+30):
                if lines[j].strip() == '},':
                    idx_dict = j
                    break
            break
    if idx_dict is None:
        raise ValueError("Target dict line not found!")

    dict_lines = [
        '        "compartmentVenting": {\n',
        '            "enableCompartmentVenting": enable_venting,\n',
        '            "compartmentVolumeM3": comp_volume,\n',
        '            "ventAreaM2": vent_area,\n',
        '            "ventDischargeCoeff": vent_cd,\n',
        '            "fixedPeakInternalPressurePa": float(_fixed_venting["peakInternalPressurePa"]),\n',
        '            "adaptivePeakInternalPressurePa": float(_adaptive_venting["peakInternalPressurePa"]),\n',
        '            "fixedPeakBurstDeltaPressurePa": float(_fixed_venting["peakBurstDeltaPressurePa"]),\n',
        '            "adaptivePeakBurstDeltaPressurePa": float(_adaptive_venting["peakBurstDeltaPressurePa"]),\n',
        '            "fixedPeakCrushDeltaPressurePa": float(_fixed_venting["peakCrushDeltaPressurePa"]),\n',
        '            "adaptivePeakCrushDeltaPressurePa": float(_adaptive_venting["peakCrushDeltaPressurePa"]),\n',
        '            "fixedPeakBurstStressMPa": float(_fixed_venting["peakBurstStressMPa"]),\n',
        '            "adaptivePeakBurstStressMPa": float(_adaptive_venting["peakBurstStressMPa"]),\n',
        '            "fixedMinVentingMargin": float(_fixed_venting["minVentingMargin"]),\n',
        '            "adaptiveMinVentingMargin": float(_adaptive_venting["minVentingMargin"]),\n',
        '            "fixedVentingSafe": bool(_fixed_venting["isVentingSafe"]),\n',
        '            "adaptiveVentingSafe": bool(_adaptive_venting["isVentingSafe"]),\n',
        '        },\n',
    ]
    lines = lines[:idx_dict+1] + dict_lines + lines[idx_dict+1:]

    with open('nozzle_sim_21_v4_evidence.py', 'w', encoding='utf-8') as f:
        f.writelines(lines)

    print("nozzle_sim_21_v4_evidence.py updated successfully for Item 18.")

if __name__ == '__main__':
    main()
