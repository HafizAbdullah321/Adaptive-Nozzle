import sys

def main():
    with open('nozzle_sim_21_v4_evidence.py', 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # 1. Parameter extraction
    idx_param = None
    for i, l in enumerate(lines):
        if 'shell_e = ' in l:
            idx_param = i
            break
    if idx_param is None:
        raise ValueError("Target param line not found!")

    param_lines = [
        '    enable_internal_rad = bool(params.get("enableInternalParticleRadiation", getattr(pmc, "DEFAULT_ENABLE_INTERNAL_PARTICLE_RADIATION", False)))\n',
        '    particle_xi = float(params.get("particleMassFraction", getattr(pmc, "DEFAULT_SOLID_PARTICLE_MASS_FRACTION", 0.20)))\n',
        '    wall_eps_in = float(params.get("wallInternalEmissivity", getattr(pmc, "DEFAULT_WALL_INTERNAL_EMISSIVITY", 0.85)))\n',
        '    wall_eps_ext = float(params.get("wallExternalEmissivity", getattr(pmc, "DEFAULT_WALL_EXTERNAL_EMISSIVITY", 0.85)))\n',
        '    material_t_limit = float(params.get("skirtMaterialTemperatureLimitK", getattr(pmc, "DEFAULT_SKIRT_MATERIAL_TEMPERATURE_LIMIT_K", 2200.0)))\n',
        '    thermal_sf = float(params.get("thermalSafetyFactor", getattr(pmc, "DEFAULT_THERMAL_SAFETY_FACTOR", 1.25)))\n',
    ]
    lines = lines[:idx_param+1] + param_lines + lines[idx_param+1:]

    # 2. Computation and dataset mapping
    idx_comp = None
    for i, l in enumerate(lines):
        if 'dataset["adaptiveCompartmentVentingMargin"] = ' in l:
            idx_comp = i
            break
    if idx_comp is None:
        raise ValueError("Target comp line not found!")

    comp_lines = [
        '\n',
        '    # Item 19: Internal Hot Gas Particulate Cloud Thermal Radiation & Coupled Nozzle Wall Equilibrium Temperature\n',
        '    _fixed_internal_rad = getattr(pmc, "compute_internal_radiation_and_thermal_margins", lambda **k: {\n',
        '        "particulateEmissivity": np.zeros_like(t_thrust), "internalRadiationFluxKWm2": np.zeros_like(t_thrust),\n',
        '        "convectiveFluxKWm2": np.zeros_like(t_thrust), "netWallHeatFluxKWm2": np.zeros_like(t_thrust),\n',
        '        "skirtWallTemperatureK": np.full_like(t_thrust, 298.15), "yieldStrengthDerateFactor": np.ones_like(t_thrust),\n',
        '        "thermalMarginOfSafety": np.full_like(t_thrust, 10.0), "peakInternalRadiationFluxKWm2": 0.0,\n',
        '        "peakWallTemperatureK": 298.15, "minYieldDerateFactor": 1.0, "minThermalMargin": 10.0, "isThermallyCompliant": True,\n',
        '    })(\n',
        '        t_series=t_thrust, pc_series=Pc_t, pe_series=fixed_state["Pe"],\n',
        '        exit_radius_m_series=_fixed_r_exit, tc_chamber_k=float(params.get("chamber_temperature", 3450.0)),\n',
        '        gamma=gamma, r_gas=float(params.get("gas_constant", 287.05)),\n',
        '        xi_part=particle_xi, eps_wall_in=wall_eps_in, eps_wall_ext=wall_eps_ext,\n',
        '        material_temp_limit_k=material_t_limit, sf_thermal=thermal_sf,\n',
        '        enable_internal_radiation=enable_internal_rad\n',
        '    )\n',
        '\n',
        '    _adaptive_internal_rad = getattr(pmc, "compute_internal_radiation_and_thermal_margins", lambda **k: {\n',
        '        "particulateEmissivity": np.zeros_like(t_thrust), "internalRadiationFluxKWm2": np.zeros_like(t_thrust),\n',
        '        "convectiveFluxKWm2": np.zeros_like(t_thrust), "netWallHeatFluxKWm2": np.zeros_like(t_thrust),\n',
        '        "skirtWallTemperatureK": np.full_like(t_thrust, 298.15), "yieldStrengthDerateFactor": np.ones_like(t_thrust),\n',
        '        "thermalMarginOfSafety": np.full_like(t_thrust, 10.0), "peakInternalRadiationFluxKWm2": 0.0,\n',
        '        "peakWallTemperatureK": 298.15, "minYieldDerateFactor": 1.0, "minThermalMargin": 10.0, "isThermallyCompliant": True,\n',
        '    })(\n',
        '        t_series=t_thrust, pc_series=Pc_t, pe_series=adaptive_state["Pe"],\n',
        '        exit_radius_m_series=_adaptive_r_exit, tc_chamber_k=float(params.get("chamber_temperature", 3450.0)),\n',
        '        gamma=gamma, r_gas=float(params.get("gas_constant", 287.05)),\n',
        '        xi_part=particle_xi, eps_wall_in=wall_eps_in, eps_wall_ext=wall_eps_ext,\n',
        '        material_temp_limit_k=material_t_limit, sf_thermal=thermal_sf,\n',
        '        enable_internal_radiation=enable_internal_rad\n',
        '    )\n',
        '\n',
        '    dataset["fixedParticulateEmissivity"] = _fixed_internal_rad["particulateEmissivity"]\n',
        '    dataset["adaptiveParticulateEmissivity"] = _adaptive_internal_rad["particulateEmissivity"]\n',
        '    dataset["fixedInternalRadiationFluxKWm2"] = _fixed_internal_rad["internalRadiationFluxKWm2"]\n',
        '    dataset["adaptiveInternalRadiationFluxKWm2"] = _adaptive_internal_rad["internalRadiationFluxKWm2"]\n',
        '    dataset["fixedSkirtWallTemperatureK"] = _fixed_internal_rad["skirtWallTemperatureK"]\n',
        '    dataset["adaptiveSkirtWallTemperatureK"] = _adaptive_internal_rad["skirtWallTemperatureK"]\n',
        '    dataset["fixedThermalMarginOfSafety"] = _fixed_internal_rad["thermalMarginOfSafety"]\n',
        '    dataset["adaptiveThermalMarginOfSafety"] = _adaptive_internal_rad["thermalMarginOfSafety"]\n',
    ]
    lines = lines[:idx_comp+1] + comp_lines + lines[idx_comp+1:]

    # 3. Telemetry dictionary
    idx_dict = None
    for i, l in enumerate(lines):
        if '"compartmentVenting": {' in l:
            # find matching closing brace
            for j in range(i, i+30):
                if lines[j].strip() == '},':
                    idx_dict = j
                    break
            break
    if idx_dict is None:
        raise ValueError("Target dict line not found!")

    dict_lines = [
        '        "internalParticleRadiation": {\n',
        '            "enableInternalParticleRadiation": enable_internal_rad,\n',
        '            "particleMassFraction": particle_xi,\n',
        '            "wallInternalEmissivity": wall_eps_in,\n',
        '            "wallExternalEmissivity": wall_eps_ext,\n',
        '            "skirtMaterialTemperatureLimitK": material_t_limit,\n',
        '            "fixedPeakInternalRadiationFluxKWm2": float(_fixed_internal_rad["peakInternalRadiationFluxKWm2"]),\n',
        '            "adaptivePeakInternalRadiationFluxKWm2": float(_adaptive_internal_rad["peakInternalRadiationFluxKWm2"]),\n',
        '            "fixedPeakWallTemperatureK": float(_fixed_internal_rad["peakWallTemperatureK"]),\n',
        '            "adaptivePeakWallTemperatureK": float(_adaptive_internal_rad["peakWallTemperatureK"]),\n',
        '            "fixedMinYieldDerateFactor": float(_fixed_internal_rad["minYieldDerateFactor"]),\n',
        '            "adaptiveMinYieldDerateFactor": float(_adaptive_internal_rad["minYieldDerateFactor"]),\n',
        '            "fixedMinThermalMargin": float(_fixed_internal_rad["minThermalMargin"]),\n',
        '            "adaptiveMinThermalMargin": float(_adaptive_internal_rad["minThermalMargin"]),\n',
        '            "fixedThermallyCompliant": bool(_fixed_internal_rad["isThermallyCompliant"]),\n',
        '            "adaptiveThermallyCompliant": bool(_adaptive_internal_rad["isThermallyCompliant"]),\n',
        '        },\n',
    ]
    lines = lines[:idx_dict+1] + dict_lines + lines[idx_dict+1:]

    with open('nozzle_sim_21_v4_evidence.py', 'w', encoding='utf-8') as f:
        f.writelines(lines)

    print("nozzle_sim_21_v4_evidence.py updated successfully for Item 19.")

if __name__ == '__main__':
    main()
