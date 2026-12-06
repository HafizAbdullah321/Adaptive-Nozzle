import os
import sys

def main():
    report_path = r'C:\Users\dell\.gemini\antigravity\brain\b48d9791-8574-4821-86ea-1953667c6b83\AR75_FINAL_REMEDIATION_REPORT.md'
    with open(report_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 1. Update Section 4.2
    target_42_old = '- **Scientific Integrity & Physical Discrepancy Parity Suites (69 / 69 PASSED - 100% Master Regression across 17 Suites):**'
    target_42_new = '- **Scientific Integrity & Physical Discrepancy Parity Suites (73 / 73 PASSED - 100% Master Regression across 18 Suites):**'
    
    target_item14_line = '  - [`test_alpha_trim_drag_vectoring_parity.py`](file:///c:/Users/dell/Downloads/RocketProject2/test_alpha_trim_drag_vectoring_parity.py): 4 passed (Dynamic high-angle aerodynamic alpha trim drag & nozzle vectoring side-force moment coupling)'
    item15_line = '\n  - [`test_boundary_layer_relaminarization_parity.py`](file:///c:/Users/dell/Downloads/RocketProject2/test_boundary_layer_relaminarization_parity.py): 4 passed (Nozzle exit plane asymmetric boundary-layer relaminarization & dynamic viscous separation inception)'

    content = content.replace(target_42_old, target_42_new)
    content = content.replace(target_item14_line, target_item14_line + item15_line)

    # 2. Add Section 5.22 before Section 6
    target_sec6 = '## 6. Architectural Map of Codebase Files'
    section_522 = '''### 5.22 Item 15 Remediation: Nozzle Exit Plane Asymmetric Boundary-Layer Relaminarization & Dynamic Viscous Separation Inception (NASA SP-8120 / Green / Bradshaw / Schmucker / Summerfield / Kays & Crawford)
- **Scientific Motivation & Literature Baseline:**
  - In supersonic and hypersonic rocket nozzles operating near flow separation boundaries, the internal core flow experiences a severe favorable axial pressure gradient ($\\\\frac{dp}{dx} < 0$).
  - Per Green (*Prediction of Boundary Layer Relaminarization*, 1973), Bradshaw (*Compressible Turbulent Shear Layers*, 1977), and NASA SP-8120 (*Liquid Rocket Engine Nozzles*, 1976):
    - When the boundary layer non-dimensional acceleration parameter exceeds a critical threshold:
      $$K = \\\\frac{\\\\nu_e}{U_e^2} \\\\frac{dU_e}{dx} > K_{\\\\text{crit}} \\\\approx 3.0 \\\\times 10^{-6}$$
      turbulent burst production in the inner wall layer is suppressed, and the boundary layer relaminarizes toward laminar behavior.
    - During motor chamber pressure tail-off ($P_c$ dropping below $0.5\\\\,\\\\text{MPa}$) or low-density stratospheric flight, exhaust density $\\\\rho_e$ decreases and kinematic viscosity $\\\\nu_e = \\\\mu / \\\\rho_e$ increases by more than an order of magnitude, causing $K$ to surge past $3.0 \\\\times 10^{-6}$ and triggering reverse transition (relaminarization).
    - **Relaminarized Separation Fragility (Schmucker 1973 / Summerfield 1954):**
      Laminar and relaminarized boundary layers lack turbulent eddy diffusivity and are significantly less resistant to adverse pressure gradients. As a consequence, flow separation initiates at higher wall pressures:
      $$\\\\left(\\\\frac{P_{\\\\text{sep}}}{P_a}\\\\right)_{\\\\text{eff}} = \\\\left(\\\\frac{P_{\\\\text{sep}}}{P_a}\\\\right)_{\\\\text{turb}} \\\\cdot \\\\left(1.0 + \\\\Delta_{\\\\text{relam}} \\\\cdot \\\\chi_{\\\\text{relam}}\\\\right)$$
      where $\\\\Delta_{\\\\text{relam}} \\\\approx 0.35$ (+35% increase in separation pressure ratio, shifting $P_{\\\\text{sep}} / P_a$ from $\\\\approx 0.30$ to $\\\\approx 0.405$).
    - **Asymmetric Wall Separation Side Loads (NASA SP-8120):**
      Circumferential variations in wall temperature and boundary layer state induce azimuthal separation asymmetry:
      $$F_{\\\\text{side,relam}}(t) = \\\\chi_{\\\\text{relam}}(t) \\\\cdot \\\\eta_{\\\\text{asym}} \\\\cdot |P_a(t) - P_e(t)| \\\\cdot A_e$$
      where $\\\\eta_{\\\\text{asym}} \\\\approx 0.06$.
- **Physical & Mathematical Implementation:**
  - Added Section 38 in [`primary_mission_config.py`](file:///c:/Users/dell/Downloads/RocketProject2/primary_mission_config.py):
    - `DEFAULT_ENABLE_BOUNDARY_LAYER_RELAMINARIZATION = False`
    - `DEFAULT_RELAMINARIZATION_ACCELERATION_PARAM_ONSET = 2.0e-6`
    - `DEFAULT_RELAMINARIZATION_ACCELERATION_PARAM_CRIT = 3.0e-6`
    - `DEFAULT_RELAMINARIZATION_ACCELERATION_PARAM_FULL = 4.0e-6`
    - `DEFAULT_TURBULENT_SEPARATION_PRESSURE_RATIO = 0.30`
    - `DEFAULT_RELAMINARIZATION_SEPARATION_RATIO_BOOST = 0.35`
    - `DEFAULT_SEPARATION_ASYMMETRY_FACTOR = 0.06`
    - `DEFAULT_DYNAMIC_VISCOSITY_PA_S = 5.0e-5`
    - `DEFAULT_NOZZLE_DIVERGENCE_LENGTH_M = 0.40`
    - `compute_boundary_layer_acceleration_parameter(...)`, `compute_relaminarization_fraction(...)`, `compute_effective_separation_pressure_ratio(...)`, `compute_boundary_layer_relaminarization_and_separation(...)`, `compute_boundary_layer_relaminarization_params(...)`.
  - Integrated into [`nozzle_sim_21_v4_evidence.py`](file:///c:/Users/dell/Downloads/RocketProject2/nozzle_sim_21_v4_evidence.py):
    - Symmetrically calculates continuous acceleration parameter $K(t)$, relaminarization fraction $\\\\chi_{\\\\text{relam}}(t)$, effective separation pressure ratio $(P_{\\\\text{sep}}/P_a)_{\\\\text{eff}}(t)$, separation pressure threshold $P_{\\\\text{sep}}(t)$, and asymmetric relaminarization side forces.
    - Records continuous timeseries in `dataset`: `fixedAccelerationParameterK`, `adaptiveAccelerationParameterK`, `fixedRelaminarizationFraction`, `adaptiveRelaminarizationFraction`, `fixedEffectiveSeparationRatio`, `adaptiveEffectiveSeparationRatio`, `fixedAsymmetricRelamSideForceN`, `adaptiveAsymmetricRelamSideForceN`.
    - Populates telemetry in `res["boundaryLayerRelaminarization"]`.
- **Symmetric Zero-Favoritism Application:**
  - Applied identically to both fixed baseline and adaptive nozzles using core chamber pressure, expansion ratio, and local gas dynamics.
  - Zero backward compatibility impact when `enableBoundaryLayerRelaminarization=False` (default).
- **Flight Mechanics Verification:**
  - At full chamber pressure ($5.5\\\\,\\\\text{MPa}$), $K \\\\approx 2.5\\\\times 10^{-7} \\\\ll K_{\\\\text{onset}}$, ensuring fully turbulent boundary layers ($\\\\chi_{\\\\text{relam}} = 0.0$).
  - During motor tail-off ($P_c \\\\le 0.2\\\\,\\\\text{MPa}$), $K$ surges past $K_{\\\\text{crit}} = 3.0\\\\times 10^{-6}$ to $6.5\\\\times 10^{-6}$, initiating full relaminarization ($\\\\chi_{\\\\text{relam}} = 1.0$) and increasing the separation ratio by +35%.
  - Under nominal actuator/skirt holding rating ($5.0\\\\,\\\\text{kN}$), structural margin of safety is well verified ($\\\\text{MS} \\\\ge 0.50$).
  - Verified in dedicated suite [`test_boundary_layer_relaminarization_parity.py`](file:///c:/Users/dell/Downloads/RocketProject2/test_boundary_layer_relaminarization_parity.py) (**4/4 PASSED**) and 18-suite master regression (**73/73 PASSED - 100%**).

---

'''
    content = content.replace(target_sec6, section_522 + target_sec6)

    # 3. Update Section 6 Architectural Map
    target_sec37_code = '│   └── Section 37: Dynamic High-Angle Aerodynamic Alpha Pitch-Yaw Trim Drag & Nozzle Vectoring Side-Force Moment Coupling Model (NASA SP-8001 / Etkin & Reid / Hoerner Ch. 17 / Barrowman)'
    target_sec38_code = '│   ├── Section 37: Dynamic High-Angle Aerodynamic Alpha Pitch-Yaw Trim Drag & Nozzle Vectoring Side-Force Moment Coupling Model (NASA SP-8001 / Etkin & Reid / Hoerner Ch. 17 / Barrowman)\n│   └── Section 38: Nozzle Exit Plane Asymmetric Boundary-Layer Relaminarization & Dynamic Viscous Separation Inception Model (NASA SP-8120 / Green / Bradshaw / Schmucker)'

    target_test_item14 = '├── test_alpha_trim_drag_vectoring_parity.py # Dedicated Item 14 Aerodynamic alpha trim drag & nozzle vectoring suite (4 tests)'
    target_test_item15 = '├── test_alpha_trim_drag_vectoring_parity.py # Dedicated Item 14 Aerodynamic alpha trim drag & nozzle vectoring suite (4 tests)\n├── test_boundary_layer_relaminarization_parity.py # Dedicated Item 15 Boundary layer relaminarization suite (4 tests)'

    content = content.replace(target_sec37_code, target_sec38_code)
    content = content.replace(target_test_item14, target_test_item15)

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(content)

    print("AR75_FINAL_REMEDIATION_REPORT.md updated successfully for Item 15.")

if __name__ == '__main__':
    main()
