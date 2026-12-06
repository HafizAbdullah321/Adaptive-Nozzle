import re

def update_report():
    report_path = r'C:\Users\dell\.gemini\antigravity\brain\b48d9791-8574-4821-86ea-1953667c6b83\AR75_FINAL_REMEDIATION_REPORT.md'
    with open(report_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 1. Update Section 4.2 parity suite count and list
    old_parity_header = '- **Scientific Integrity & Physical Discrepancy Parity Suites (81 / 81 PASSED - 100% Master Regression across 20 Suites):**'
    new_parity_header = '- **Scientific Integrity & Physical Discrepancy Parity Suites (85 / 85 PASSED - 100% Master Regression across 21 Suites):**'
    if old_parity_header not in content:
        raise ValueError("old_parity_header not found!")
    content = content.replace(old_parity_header, new_parity_header)

    item17_suite_line = '  - [`test_jet_acoustic_radiation_oaspl_parity.py`](file:///c:/Users/dell/Downloads/RocketProject2/test_jet_acoustic_radiation_oaspl_parity.py): 4 passed (Supersonic exhaust jet turbulence entrainment & near-field aeroacoustic sound pressure level OASPL)\n'
    item18_suite_line = '  - [`test_compartment_venting_differential_pressure_parity.py`](file:///c:/Users/dell/Downloads/RocketProject2/test_compartment_venting_differential_pressure_parity.py): 4 passed (Transient interstage compartment aerodynamic venting & differential burst/crush pressure dynamics)\n'
    if item17_suite_line not in content:
        raise ValueError("item17_suite_line not found!")
    content = content.replace(item17_suite_line, item17_suite_line + item18_suite_line)

    # 2. Add Section 5.25 before Section 6
    sec_6_anchor = '## 6. Architectural Map of Codebase Files'
    if sec_6_anchor not in content:
        raise ValueError("sec_6_anchor not found!")

    sec_5_25 = """### 5.25 Item 18 Remediation: Transient Interstage Compartment Aerodynamic Venting & Differential Burst/Crush Pressure Dynamics (NASA SP-8060 / NASA SP-8043 / Fliegner / St. Venant-Wantzel / NASA-STD-5001B)
- **Scientific Motivation & Literature Baseline:**
  - Launch vehicle internal compartments (interstage adapter, payload fairing, forward skirt, and nozzle shroud cavities) undergo extreme depressurization transients during atmospheric ascent from sea level ($101.3\\,\\text{kPa}$) into space vacuum.
  - Per NASA SP-8060 (*Compartment Venting*, 1970) and NASA SP-8043 (*Staging Vibrations and Structural Loading*, 1970), the internal-to-external differential pressure $\\Delta P(t) = P_{\\text{int}}(t) - P_{\\infty}(t)$ is governed by compressible orifice mass flow dynamics:
    - **Critical Pressure Ratio for Sonic Choking:**
      $$PR_{\\text{crit}} = \\left(\\frac{2}{\\gamma + 1}\\right)^{\\frac{\\gamma}{\\gamma - 1}} \\approx 0.52828 \\quad (\\text{for air, } \\gamma = 1.40)$$
    - **Compressible Orifice Flow (St. Venant-Wantzel / Fliegner Formulation):**
      - When $P_{\\infty} / P_{\\text{int}} \\le PR_{\\text{crit}}$ (choked / sonic discharge):
        $$\\dot{m}_{\\text{vent}} = C_d A_{\\text{vent}} \\frac{P_{\\text{int}}}{\\sqrt{R T_{\\text{int}}}} \\sqrt{\\gamma} \\left(\\frac{2}{\\gamma + 1}\\right)^{\\frac{\\gamma + 1}{2(\\gamma - 1)}}$$
      - When $P_{\\infty} / P_{\\text{int}} > PR_{\\text{crit}}$ (subcritical / subsonic discharge):
        $$\\dot{m}_{\\text{vent}} = C_d A_{\\text{vent}} \\frac{P_{\\text{int}}}{\\sqrt{R T_{\\text{int}}}} \\sqrt{\\frac{2\\gamma}{\\gamma - 1} \\left[\\left(\\frac{P_{\\infty}}{P_{\\text{int}}}\\right)^{\\frac{2}{\\gamma}} - \\left(\\frac{P_{\\infty}}{P_{\\text{int}}}\\right)^{\\frac{\\gamma + 1}{\\gamma}}\\right]}$$
    - **Thermodynamic Polytropic Expansion & Shell Structural Margins:**
      - Internal cavity air mass is integrated via sub-cycled ODE integration ($dt_{\\text{sub}} \\le 5\\,\\text{ms}$) to guarantee numerical stability:
        $$m_{\\text{int}}(t + \\Delta t) = m_{\\text{int}}(t) - \\dot{m}_{\\text{vent}} \\cdot \\Delta t$$
        $$T_{\\text{int}}(t) = T_0 \\cdot \\left(\\frac{m_{\\text{int}}(t)}{m_0}\\right)^{\\gamma - 1}, \\quad P_{\\text{int}}(t) = \\frac{m_{\\text{int}}(t) R_{\\text{air}} T_{\\text{int}}(t)}{V_{\\text{comp}}}$$
      - Tensile burst hoop stress across cylindrical shell ($R_{\\text{comp}} = 0.20\\,\\text{m}$, $t_{\\text{shell}} = 1.5\\,\\text{mm}$):
        $$\\sigma_{\\text{burst}}(t) = \\frac{\\Delta P_{\\text{burst}}(t) \\cdot R_{\\text{comp}}}{t_{\\text{shell}}}$$
        $$\\text{MS}_{\\text{burst}} = \\frac{\\sigma_{\\text{yield}}}{\\text{SF}_{\\text{burst}} \\cdot \\sigma_{\\text{burst,peak}}} - 1.0$$
      - Compressive crush buckling limit (NASA SP-8007 / Timoshenko):
        $$P_{\\text{buckling,crit}} = \\frac{E}{4(1 - \\nu^2)} \\left(\\frac{t_{\\text{shell}}}{R_{\\text{comp}}}\\right)^3$$
        $$\\text{MS}_{\\text{crush}} = \\frac{P_{\\text{buckling,crit}}}{\\text{SF}_{\\text{crush}} \\cdot \\Delta P_{\\text{crush,peak}}} - 1.0$$
      - Structural venting compliance requires $\\text{MS} \\ge +0.25$ per NASA-STD-5001B.
- **Physical & Mathematical Implementation:**
  - Added Section 41 in [`primary_mission_config.py`](file:///c:/Users/dell/Downloads/RocketProject2/primary_mission_config.py):
    - `DEFAULT_ENABLE_COMPARTMENT_VENTING = False`
    - `DEFAULT_COMPARTMENT_VOLUME_M3 = 0.20`, `DEFAULT_VENT_AREA_M2 = 0.0035` ($35\\,\\text{cm}^2$)
    - `DEFAULT_VENT_DISCHARGE_COEFF = 0.65`, `DEFAULT_COMPARTMENT_SHELL_RADIUS_M = 0.20`
    - `DEFAULT_COMPARTMENT_SHELL_THICKNESS_M = 0.0015`, `DEFAULT_SHELL_TENSILE_YIELD_PA = 250.0e6`
    - `DEFAULT_SHELL_YOUNGS_MODULUS_PA = 70.0e9`, `DEFAULT_SHELL_POISSON_RATIO = 0.30`
    - `DEFAULT_VENTING_BURST_SAFETY_FACTOR = 1.40`, `DEFAULT_VENTING_CRUSH_SAFETY_FACTOR = 1.65`
    - `DEFAULT_VENTING_SAFETY_MARGIN_THRESHOLD = 0.25`
    - `compute_orifice_vent_mass_flow_rate(...)`, `compute_compartment_venting_trajectory(...)`, `compute_compartment_venting_params(...)`.
  - Integrated into [`nozzle_sim_21_v4_evidence.py`](file:///c:/Users/dell/Downloads/RocketProject2/nozzle_sim_21_v4_evidence.py):
    - Continuous timeseries logged in `dataset`: `fixedCompartmentInternalPressurePa`, `adaptiveCompartmentInternalPressurePa`, `fixedCompartmentDeltaPressurePa`, `adaptiveCompartmentDeltaPressurePa`, `fixedCompartmentBurstStressMPa`, `adaptiveCompartmentBurstStressMPa`, `fixedCompartmentVentingMargin`, `adaptiveCompartmentVentingMargin`.
    - Populates summary telemetry in `res["compartmentVenting"]`.
- **Symmetric Zero-Favoritism Application:**
  - Applied identically to both fixed baseline and adaptive nozzles using trajectory ambient pressure, vehicle geometry, and standard atmospheric gas kinetics.
  - Zero backward compatibility impact when `enableCompartmentVenting=False` (default).
- **Flight Mechanics Verification:**
  - With properly sized vents ($A_{\\text{vent}} = 35.0\\,\\text{cm}^2$, $V = 0.20\\,\\text{m}^3$), internal compartment air depressurizes with a minimal transient lag ($\\Delta P_{\\text{burst}} \\approx 25\\text{--}35\\,\\text{Pa}$), generating negligible burst stress ($\\sigma_{\\text{burst}} \\ll 1\\,\\text{MPa}$) and large structural margins ($\\text{MS} \\gg 100 \\gg +0.25$).
  - Undersized or choked vents ($A_{\\text{vent}} \\le 0.5\\,\\text{cm}^2$) trap internal pressure, driving $\\Delta P_{\\text{burst}} > 80\\,\\text{kPa}$ and triggering structural venting violations on thin shells ($\\text{MS} < +0.25$).
  - Verified in dedicated suite [`test_compartment_venting_differential_pressure_parity.py`](file:///c:/Users/dell/Downloads/RocketProject2/test_compartment_venting_differential_pressure_parity.py) (**4/4 PASSED**) and 21-suite master regression (**85/85 PASSED - 100%**).

---

"""
    content = content.replace(sec_6_anchor, sec_5_25 + sec_6_anchor)

    # 3. Update Section 6 architectural map
    old_sec40_line = '│   └── Section 40: Supersonic Exhaust Jet Turbulence Entrainment & Near-Field Aeroacoustic Sound Pressure Level (OASPL) Model (NASA SP-8072 / Lighthill / Ffowcs Williams / Eldred)'
    new_sec40_41_line = """│   ├── Section 40: Supersonic Exhaust Jet Turbulence Entrainment & Near-Field Aeroacoustic Sound Pressure Level (OASPL) Model (NASA SP-8072 / Lighthill / Ffowcs Williams / Eldred)
│   └── Section 41: Transient Interstage Compartment Aerodynamic Venting & Differential Burst/Crush Pressure Dynamics Model (NASA SP-8060 / NASA SP-8043 / Fliegner / St. Venant-Wantzel)"""
    if old_sec40_line not in content:
        raise ValueError("old_sec40_line not found!")
    content = content.replace(old_sec40_line, new_sec40_41_line)

    old_test17_line = '├── test_jet_acoustic_radiation_oaspl_parity.py # Dedicated Item 17 Jet acoustic radiation & OASPL suite (4 tests)'
    new_test17_18_line = """├── test_jet_acoustic_radiation_oaspl_parity.py # Dedicated Item 17 Jet acoustic radiation & OASPL suite (4 tests)
├── test_compartment_venting_differential_pressure_parity.py # Dedicated Item 18 Compartment venting & delta pressure suite (4 tests)"""
    if old_test17_line not in content:
        raise ValueError("old_test17_line not found!")
    content = content.replace(old_test17_line, new_test17_18_line)

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(content)

    print("AR75_FINAL_REMEDIATION_REPORT.md updated successfully for Item 18.")

if __name__ == '__main__':
    update_report()
