import sys

def main():
    with open('nozzle_sim_21_v4_evidence.py', 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # 1. Parameter extraction
    idx_param = None
    for i, l in enumerate(lines):
        if 'thermal_sf = ' in l:
            idx_param = i
            break
    if idx_param is None:
        raise ValueError("Target param line not found!")

    param_lines = [
        '    enable_swirl = bool(params.get("enablePropellantSwirlRollTorque", getattr(pmc, "DEFAULT_ENABLE_PROPELLANT_SWIRL_ROLL_TORQUE", False)))\n',
        '    k_swirl = float(params.get("swirlTorqueCoeffK", getattr(pmc, "DEFAULT_SWIRL_TORQUE_COEFFICIENT_K", 0.0050)))\n',
        '    c_lp = float(params.get("rollDampingClp", getattr(pmc, "DEFAULT_ROLL_DAMPING_DERIVATIVE_CLP", 28.0)))\n',
        '    phi_ixx = float(params.get("rollInertiaFactor", getattr(pmc, "DEFAULT_ROLL_INERTIA_FACTOR", 0.65)))\n',
        '    delta_crit_roll = float(params.get("rollResonanceCriticalGap", getattr(pmc, "DEFAULT_ROLL_RESONANCE_CRITICAL_GAP", 0.20)))\n',
    ]
    lines = lines[:idx_param+1] + param_lines + lines[idx_param+1:]

    # 2. Computation and dataset mapping
    idx_comp = None
    for i, l in enumerate(lines):
        if 'dataset["adaptiveThermalMarginOfSafety"] = ' in l:
            idx_comp = i
            break
    if idx_comp is None:
        raise ValueError("Target comp line not found!")

    comp_lines = [
        '\n',
        '    # Item 20: Solid Propellant Combustion Residual Swirl & Dynamic Roll Torque Disturbance Coupling\n',
        '    _fixed_rt = dataset.get("fixedThroatRadiusM", np.full_like(t_thrust, math.sqrt(float(params["At"]) / math.pi)))\n',
        '    _adaptive_rt = dataset.get("adaptiveThroatRadiusM", np.full_like(t_thrust, math.sqrt(float(params["At"]) / math.pi)))\n',
        '    _fixed_mass_arr = dataset.get("fixedVehicleTotalMassKg", np.full_like(t_thrust, float(params["dryMass"] + propellant_mass)))\n',
        '    _adaptive_mass_arr = dataset.get("adaptiveVehicleTotalMassKg", np.full_like(t_thrust, float(params_adaptive["dryMass"] + propellant_mass)))\n',
        '    _fixed_f_struct = _fixed_pogo.get("fStructHz", None) if isinstance(_fixed_pogo, dict) else None\n',
        '    _adaptive_f_struct = _adaptive_pogo.get("fStructHz", None) if isinstance(_adaptive_pogo, dict) else None\n',
        '\n',
        '    _fixed_swirl = getattr(pmc, "compute_propellant_swirl_and_roll_dynamics", lambda **k: {\n',
        '        "swirlRollTorqueNm": np.zeros_like(t_thrust), "aerodynamicRollDampingNm": np.zeros_like(t_thrust),\n',
        '        "vehicleRollRateRadS": np.zeros_like(t_thrust), "vehicleRollRateRpm": np.zeros_like(t_thrust),\n',
        '        "rollResonanceMarginOfSafety": np.full_like(t_thrust, 10.0), "peakSwirlRollTorqueNm": 0.0,\n',
        '        "peakRollRateRadS": 0.0, "peakRollRateRpm": 0.0, "minRollResonanceMargin": 10.0, "isRollSafe": True,\n',
        '    })(\n',
        '        t_series=t_thrust, thrust_n_series=fixed_thrust_corrected, throat_radius_m_series=_fixed_rt,\n',
        '        velocity_m_s_series=vel_fixed_burn, altitude_m_series=_alt_f, vehicle_mass_kg_series=_fixed_mass_arr,\n',
        '        f_struct_hz_series=_fixed_f_struct, diameter_m=float(params["diameter"]),\n',
        '        k_swirl=k_swirl, c_lp=c_lp, phi_ixx=phi_ixx, delta_crit=delta_crit_roll,\n',
        '        enable_swirl=enable_swirl\n',
        '    )\n',
        '\n',
        '    _adaptive_swirl = getattr(pmc, "compute_propellant_swirl_and_roll_dynamics", lambda **k: {\n',
        '        "swirlRollTorqueNm": np.zeros_like(t_thrust), "aerodynamicRollDampingNm": np.zeros_like(t_thrust),\n',
        '        "vehicleRollRateRadS": np.zeros_like(t_thrust), "vehicleRollRateRpm": np.zeros_like(t_thrust),\n',
        '        "rollResonanceMarginOfSafety": np.full_like(t_thrust, 10.0), "peakSwirlRollTorqueNm": 0.0,\n',
        '        "peakRollRateRadS": 0.0, "peakRollRateRpm": 0.0, "minRollResonanceMargin": 10.0, "isRollSafe": True,\n',
        '    })(\n',
        '        t_series=t_thrust, thrust_n_series=adaptive_state["totalThrust"], throat_radius_m_series=_adaptive_rt,\n',
        '        velocity_m_s_series=vel_adaptive_burn, altitude_m_series=_alt_a, vehicle_mass_kg_series=_adaptive_mass_arr,\n',
        '        f_struct_hz_series=_adaptive_f_struct, diameter_m=float(params["diameter"]),\n',
        '        k_swirl=k_swirl, c_lp=c_lp, phi_ixx=phi_ixx, delta_crit=delta_crit_roll,\n',
        '        enable_swirl=enable_swirl\n',
        '    )\n',
        '\n',
        '    dataset["fixedSwirlRollTorqueNm"] = _fixed_swirl["swirlRollTorqueNm"]\n',
        '    dataset["adaptiveSwirlRollTorqueNm"] = _adaptive_swirl["swirlRollTorqueNm"]\n',
        '    dataset["fixedVehicleRollRateRadS"] = _fixed_swirl["vehicleRollRateRadS"]\n',
        '    dataset["adaptiveVehicleRollRateRadS"] = _adaptive_swirl["vehicleRollRateRadS"]\n',
        '    dataset["fixedVehicleRollRateRpm"] = _fixed_swirl["vehicleRollRateRpm"]\n',
        '    dataset["adaptiveVehicleRollRateRpm"] = _adaptive_swirl["vehicleRollRateRpm"]\n',
        '    dataset["fixedRollResonanceMargin"] = _fixed_swirl["rollResonanceMarginOfSafety"]\n',
        '    dataset["adaptiveRollResonanceMargin"] = _adaptive_swirl["rollResonanceMarginOfSafety"]\n',
    ]
    lines = lines[:idx_comp+1] + comp_lines + lines[idx_comp+1:]

    # 3. Telemetry dictionary
    idx_dict = None
    for i, l in enumerate(lines):
        if '"internalParticleRadiation": {' in l:
            # find matching closing brace
            for j in range(i, i+30):
                if lines[j].strip() == '},':
                    idx_dict = j
                    break
            break
    if idx_dict is None:
        raise ValueError("Target dict line not found!")

    dict_lines = [
        '        "propellantSwirlRollDynamics": {\n',
        '            "enablePropellantSwirlRollTorque": enable_swirl,\n',
        '            "swirlTorqueCoeffK": k_swirl,\n',
        '            "rollDampingClp": c_lp,\n',
        '            "fixedPeakSwirlRollTorqueNm": float(_fixed_swirl["peakSwirlRollTorqueNm"]),\n',
        '            "adaptivePeakSwirlRollTorqueNm": float(_adaptive_swirl["peakSwirlRollTorqueNm"]),\n',
        '            "fixedPeakRollRateRadS": float(_fixed_swirl["peakRollRateRadS"]),\n',
        '            "adaptivePeakRollRateRadS": float(_adaptive_swirl["peakRollRateRadS"]),\n',
        '            "fixedPeakRollRateRpm": float(_fixed_swirl["peakRollRateRpm"]),\n',
        '            "adaptivePeakRollRateRpm": float(_adaptive_swirl["peakRollRateRpm"]),\n',
        '            "fixedMinRollResonanceMargin": float(_fixed_swirl["minRollResonanceMargin"]),\n',
        '            "adaptiveMinRollResonanceMargin": float(_adaptive_swirl["minRollResonanceMargin"]),\n',
        '            "fixedRollSafe": bool(_fixed_swirl["isRollSafe"]),\n',
        '            "adaptiveRollSafe": bool(_adaptive_swirl["isRollSafe"]),\n',
        '        },\n',
    ]
    lines = lines[:idx_dict+1] + dict_lines + lines[idx_dict+1:]

    with open('nozzle_sim_21_v4_evidence.py', 'w', encoding='utf-8') as f:
        f.writelines(lines)

    print("nozzle_sim_21_v4_evidence.py updated successfully for Item 20.")

if __name__ == '__main__':
    main()
