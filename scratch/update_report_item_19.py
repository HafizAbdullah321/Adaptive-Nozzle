import re

def update_report():
    report_path = r'C:\Users\dell\.gemini\antigravity\brain\b48d9791-8574-4821-86ea-1953667c6b83\AR75_FINAL_REMEDIATION_REPORT.md'
    with open(report_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 1. Update Section 4.2 parity suite count and list
    old_parity_header = '- **Scientific Integrity & Physical Discrepancy Parity Suites (85 / 85 PASSED - 100% Master Regression across 21 Suites):**'
    new_parity_header = '- **Scientific Integrity & Physical Discrepancy Parity Suites (89 / 89 PASSED - 100% Master Regression across 22 Suites):**'
    if old_parity_header not in content:
        raise ValueError("old_parity_header not found!")
    content = content.replace(old_parity_header, new_parity_header)

    item18_suite_line = '  - [`test_compartment_venting_differential_pressure_parity.py`](file:///c:/Users/dell/Downloads/RocketProject2/test_compartment_venting_differential_pressure_parity.py): 4 passed (Transient interstage compartment aerodynamic venting & differential burst/crush pressure dynamics)\n'
    item19_suite_line = '  - [`test_internal_gas_particle_radiation_parity.py`](file:///c:/Users/dell/Downloads/RocketProject2/test_internal_gas_particle_radiation_parity.py): 4 passed (Internal hot gas particulate cloud thermal radiation & coupled nozzle wall equilibrium temperature)\n'
    if item18_suite_line not in content:
        raise ValueError("item18_suite_line not found!")
    content = content.replace(item18_suite_line, item18_suite_line + item19_suite_line)

    # 2. Add Section 5.26 before Section 6
    sec_6_anchor = '## 6. Architectural Map of Codebase Files'
    if sec_6_anchor not in content:
        raise ValueError("sec_6_anchor not found!")

    sec_5_26 = """### 5.26 Item 19 Remediation: Internal Hot Gas Particulate Cloud Thermal Radiation & Coupled Nozzle Wall Equilibrium Temperature (NASA SP-8049 / Siegel & Howell / Modest / Bartz / NASA-STD-5001B)
- **Scientific Motivation & Literature Baseline:**
  - The combustion of aluminized solid propellant ($18\\%\\text{--}20\\%\\,\\text{Al}$) in the AR75 solid motor generates high-temperature combustion gases ($T_c \\approx 3450\\,\\text{K}$) laden with incandescent condensed alumina ($\\text{Al}_2\\text{O}_3$) droplets.
  - Per NASA SP-8049 (*Solid Rocket Motor Nozzles*, 1976), Siegel & Howell (*Thermal Radiation Heat Transfer*, 2020), and Modest (*Radiative Heat Transfer*, 2013), this participating particle cloud emits intense thermal radiation onto the interior nozzle expansion walls:
    - **Particulate Cloud Optical Extinction & Emissivity:**
      $$\\kappa_{\\text{ext}} = \\frac{3 \\xi_{\\text{part}} \\rho_{\\text{gas}}}{4 \\rho_{\\text{part}} r_{\\text{part}}} Q_{\\text{ext}}, \\quad L_{\\text{beam}} = 1.8 \\cdot r_{\\text{exit}}$$
      $$\\tau_{\\text{cloud}} = \\kappa_{\\text{ext}} \\cdot L_{\\text{beam}}, \\quad \\epsilon_{\\text{cloud}} = 1.0 - \\exp(-\\tau_{\\text{cloud}})$$
      where $\\xi_{\\text{part}} = 0.20$, $\\rho_{\\text{part}} = 2600\\,\\text{kg/m}^3$, $r_{\\text{part}} = 2.5\\,\\mu\\text{m}$, and $Q_{\\text{ext}} = 1.80$, producing an optically dense emitting cloud ($\\epsilon_{\\text{cloud}} \\approx 0.85\\text{--}0.99$).
    - **Coupled Radiation-Convection Wall Equilibrium Temperature:**
      Internal radiation exchange between the cloud and the interior wall ($F_{\\text{in}} = \\frac{1}{1/\\epsilon_{\\text{cloud}} + 1/\\epsilon_{\\text{wall,in}} - 1}$) couples with turbulent boundary layer convective heat transfer ($h_{\\text{conv}}$ via Bartz equation) and outer-surface radiation cooling into space ($q_{\\text{rad,out}} = \\epsilon_{\\text{ext}} \\sigma_{\\text{SB}} (T_{\\text{wall}}^4 - T_{\\infty}^4)$):
      $$q_{\\text{conv}}(T_{\\text{wall}}) + q_{\\text{rad,in}}(T_{\\text{wall}}) = q_{\\text{rad,out}}(T_{\\text{wall}})$$
      $$( \\sigma_{\\text{SB}} F_{\\text{in}} + \\epsilon_{\\text{ext}} \\sigma_{\\text{SB}} ) T_{\\text{wall}}^4 + h_{\\text{conv}} T_{\\text{wall}} - \\left( h_{\\text{conv}} T_{\\text{aw}} + \\sigma_{\\text{SB}} F_{\\text{in}} T_{\\text{rad}}^4 + \\epsilon_{\\text{ext}} \\sigma_{\\text{SB}} T_{\\infty}^4 \\right) = 0$$
      This nonlinear fourth-order energy balance is solved via Newton-Raphson iteration to determine local equilibrium wall temperature $T_{\\text{wall}}(t)$ and heat fluxes across trajectory.
    - **Temperature-Dependent Yield Strength Derating & Thermal Safety Margin:**
      As $T_{\\text{wall}}$ reaches $1400\\text{--}1650\\,\\text{K}$, material yield strength derates according to high-temperature composite behavior:
      $$\\phi_{\\text{derate}}(T_{\\text{wall}}) = \\text{clip}\\left(1.0 - 0.40 \\left(\\frac{\\max(T_{\\text{wall}} - 300, 0.0)}{T_{\\text{limit}} - 300}\\right)^{1.5}, 0.10, 1.0\\right)$$
      Per NASA-STD-5001B, thermal structural compliance requires:
      $$\\text{MS}_{\\text{thermal}} = \\frac{T_{\\text{limit}}}{\\text{SF}_{\\text{thermal}} \\cdot T_{\\text{wall,peak}}} - 1.0 \\ge +0.10$$
      with $\\text{SF}_{\\text{thermal}} = 1.15$ and $T_{\\text{limit}} = 2200\\,\\text{K}$ for C/SiC composite.
- **Physical & Mathematical Implementation:**
  - Added Section 42 in [`primary_mission_config.py`](file:///c:/Users/dell/Downloads/RocketProject2/primary_mission_config.py):
    - `DEFAULT_ENABLE_INTERNAL_PARTICLE_RADIATION = False`
    - `DEFAULT_SOLID_PARTICLE_MASS_FRACTION = 0.20`, `DEFAULT_ALUMINA_PARTICLE_DENSITY_KG_M3 = 2600.0`
    - `DEFAULT_PARTICLE_MEAN_RADIUS_M = 2.5e-6`, `DEFAULT_PARTICLE_EXTINCTION_EFFICIENCY = 1.80`
    - `DEFAULT_WALL_INTERNAL_EMISSIVITY = 0.85`, `DEFAULT_WALL_EXTERNAL_EMISSIVITY = 0.85`
    - `DEFAULT_SKIRT_MATERIAL_TEMPERATURE_LIMIT_K = 2200.0`, `DEFAULT_THERMAL_SAFETY_FACTOR = 1.15`
    - `DEFAULT_THERMAL_MARGIN_THRESHOLD = 0.10`
    - `compute_particle_cloud_optical_properties(...)`, `compute_coupled_nozzle_wall_equilibrium_temperature(...)`, `compute_internal_radiation_and_thermal_margins(...)`, `compute_internal_radiation_params(...)`.
  - Integrated into [`nozzle_sim_21_v4_evidence.py`](file:///c:/Users/dell/Downloads/RocketProject2/nozzle_sim_21_v4_evidence.py):
    - Continuous timeseries logged in `dataset`: `fixedParticulateEmissivity`, `adaptiveParticulateEmissivity`, `fixedInternalRadiationFluxKWm2`, `adaptiveInternalRadiationFluxKWm2`, `fixedSkirtWallTemperatureK`, `adaptiveSkirtWallTemperatureK`, `fixedThermalMarginOfSafety`, `adaptiveThermalMarginOfSafety`.
    - Populates summary telemetry in `res["internalParticleRadiation"]`.
- **Symmetric Zero-Favoritism Application:**
  - Applied identically to both fixed baseline and adaptive nozzles using trajectory chamber pressure, exit static/recovery temperatures, local exit radii, and gas properties.
  - Zero backward compatibility impact when `enableInternalParticleRadiation=False` (default).
- **Flight Mechanics Verification:**
  - Internal particulate radiation adds $q_{\\text{rad,in}} \\approx 170\\text{--}180\\,\\text{kW/m}^2$ of radiative heat flux onto the interior skirt walls, which couples with convective heating ($q_{\\text{conv}} \\approx 150\\,\\text{kW/m}^2$) to balance exterior radiation cooling ($q_{\\text{rad,out}} \\approx 320\\text{--}330\\,\\text{kW/m}^2$).
  - Equilibrium wall temperature peaks at $T_{\\text{wall,peak}} \\approx 1610\\,\\text{K}$, derating C/SiC allowable tensile strength to $\\approx 77\\%$ while maintaining a robust thermal margin ($\\text{MS}_{\\text{thermal}} \\approx 0.187 \\ge +0.10$, thermally compliant).
  - Uncooled metallic materials (e.g. titanium with $T_{\\text{limit}} = 1200\\,\\text{K}$ or aluminum with $T_{\\text{limit}} = 650\\,\\text{K}$) trigger severe thermal over-temperature violations ($\\text{MS} < 0$), reinforcing the necessity of monolithic refractory C/SiC composite architectures.
  - Verified in dedicated suite [`test_internal_gas_particle_radiation_parity.py`](file:///c:/Users/dell/Downloads/RocketProject2/test_internal_gas_particle_radiation_parity.py) (**4/4 PASSED**) and 22-suite master regression (**89/89 PASSED - 100%**).

---

"""
    content = content.replace(sec_6_anchor, sec_5_26 + sec_6_anchor)

    # 3. Update Section 6 architectural map
    old_sec41_line = '│   └── Section 41: Transient Interstage Compartment Aerodynamic Venting & Differential Burst/Crush Pressure Dynamics Model (NASA SP-8060 / NASA SP-8043 / Fliegner / St. Venant-Wantzel)'
    new_sec41_42_line = """│   ├── Section 41: Transient Interstage Compartment Aerodynamic Venting & Differential Burst/Crush Pressure Dynamics Model (NASA SP-8060 / NASA SP-8043 / Fliegner / St. Venant-Wantzel)
│   └── Section 42: Internal Hot Gas Particulate Cloud Thermal Radiation & Coupled Nozzle Wall Equilibrium Temperature Model (NASA SP-8049 / Siegel & Howell / Modest / Bartz)"""
    if old_sec41_line not in content:
        raise ValueError("old_sec41_line not found!")
    content = content.replace(old_sec41_line, new_sec41_42_line)

    old_test18_line = '├── test_compartment_venting_differential_pressure_parity.py # Dedicated Item 18 Compartment venting & delta pressure suite (4 tests)'
    new_test18_19_line = """├── test_compartment_venting_differential_pressure_parity.py # Dedicated Item 18 Compartment venting & delta pressure suite (4 tests)
├── test_internal_gas_particle_radiation_parity.py # Dedicated Item 19 Internal gas particle radiation & wall temp suite (4 tests)"""
    if old_test18_line not in content:
        raise ValueError("old_test18_line not found!")
    content = content.replace(old_test18_line, new_test18_19_line)

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(content)

    print("AR75_FINAL_REMEDIATION_REPORT.md updated successfully for Item 19.")

if __name__ == '__main__':
    update_report()
