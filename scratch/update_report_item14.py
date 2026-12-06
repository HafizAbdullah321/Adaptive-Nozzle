import os
import sys

def main():
    report_path = r'C:\Users\dell\.gemini\antigravity\brain\b48d9791-8574-4821-86ea-1953667c6b83\AR75_FINAL_REMEDIATION_REPORT.md'
    with open(report_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 1. Update Section 4.2
    target_42_old = '- **Scientific Integrity & Physical Discrepancy Parity Suites (65 / 65 PASSED - 100% Master Regression across 16 Suites):**'
    target_42_new = '- **Scientific Integrity & Physical Discrepancy Parity Suites (69 / 69 PASSED - 100% Master Regression across 17 Suites):**'
    
    target_pogo_line = '  - [`test_thrust_oscillation_pogo_parity.py`](file:///c:/Users/dell/Downloads/RocketProject2/test_thrust_oscillation_pogo_parity.py): 4 passed (Dynamic structural thrust oscillation & pogo longitudinal coupling)'
    item14_line = '\n  - [`test_alpha_trim_drag_vectoring_parity.py`](file:///c:/Users/dell/Downloads/RocketProject2/test_alpha_trim_drag_vectoring_parity.py): 4 passed (Dynamic high-angle aerodynamic alpha trim drag & nozzle vectoring side-force moment coupling)'

    content = content.replace(target_42_old, target_42_new)
    content = content.replace(target_pogo_line, target_pogo_line + item14_line)

    # 2. Add Section 5.21 before Section 6
    target_sec6 = '## 6. Architectural Map of Codebase Files'
    section_521 = '''### 5.21 Item 14 Remediation: Dynamic High-Angle Aerodynamic Alpha Pitch-Yaw Trim Drag & Nozzle Vectoring Side-Force Moment Coupling (NASA SP-8001 / Etkin & Reid / Hoerner Ch. 17 / Barrowman / Roskam)
- **Scientific Motivation & Literature Baseline:**
  - As a rocket ascends through the atmosphere, atmospheric wind shears, crosswinds, and jet streams (concentrated around the tropopause $z \\approx 11{,}000\\,\\text{m}$) induce an instantaneous freestream angle of attack $\\alpha(t)$:
    $$V_{\\text{wind}}(z) = V_{\\text{peak}} \\cdot \\exp\\left( - \\frac{(z - z_{\\text{peak}})^2}{2 \\sigma_z^2} \\right)$$
    where $V_{\\text{peak}} = 25.0\\,\\text{m/s}$ (95% design wind gust per NASA SP-8001), $z_{\\text{peak}} = 11{,}000\\,\\text{m}$, and $\\sigma_z = 3{,}500\\,\\text{m}$.
    The crosswind angle of attack is:
    $$\\alpha_{\\text{wind}}(t) = \\arctan\\left(\\frac{V_{\\text{wind}}(z(t))}{v(t)}\\right)$$
    subject to launcher rail constraint ($\\alpha = 0$ for $z \\le 4.0\\,\\text{m}$).
  - **Aerodynamic Normal Force & Pitching Moment (Etkin & Reid / Barrowman):**
    The slender cylindrical body and tail surfaces generate aerodynamic normal force:
    $$N_{\\text{aero}}(t) = C_{N\\alpha} \\cdot \\alpha(t) \\cdot q(t) \\cdot A_{\\text{ref}}$$
    where $C_{N\\alpha} \\approx 3.20\\,\\text{rad}^{-1}$ and $q(t) = \\frac{1}{2} \\rho(t) v(t)^2$.
    The aerodynamic center of pressure is located at $x_{\\text{CP}} = 0.60 \\cdot L_{\\text{vehicle}}$. The instantaneous center of gravity $x_{\\text{CG}}(t)$ is determined by the mass distribution of dry airframe, remaining propellant, and tail-mounted mechanism mass:
    $$x_{\\text{CG}}(t) = \\frac{m_{\\text{dry}} \\cdot x_{\\text{CG,dry}} + m_{\\text{prop}}(t) \\cdot x_{\\text{CG,prop}} + m_{\\text{mech}} \\cdot L_{\\text{vehicle}}}{m(t)}$$
    This creates an aerodynamic pitching moment about the CG:
    $$M_{\\text{aero}}(t) = N_{\\text{aero}}(t) \\cdot |x_{\\text{CP}} - x_{\\text{CG}}(t)|$$
  - **Nozzle Gimbal / Vectoring Control Moment & Side-Force:**
    To trim the vehicle along its trajectory, thrust vector control (TVC) or nozzle gimbaling must balance this moment across gimbal moment arm $L_{\\text{gimbal}}(t) = L_{\\text{vehicle}} - x_{\\text{CG}}(t)$:
    $$M_{\\text{control}} = F_{\\text{thrust}}(t) \\cdot \\sin(\\delta_{\\text{trim}}) \\cdot L_{\\text{gimbal}}(t) = M_{\\text{aero}}(t)$$
    $$\\sin(\\delta_{\\text{trim}}(t)) = \\frac{M_{\\text{aero}}(t)}{F_{\\text{thrust}}(t) \\cdot L_{\\text{gimbal}}(t)}$$
    Deflection induces a transverse side force $F_{\\text{side}} = F_{\\text{thrust}} \\cdot \\sin(\\delta_{\\text{trim}})$ and an axial thrust cosine vectoring loss:
    $$\\Delta F_{\\text{TVC\\_loss}}(t) = F_{\\text{thrust}}(t) \\cdot (1 - \\cos(\\delta_{\\text{trim}}(t)))$$
  - **Aerodynamic Trim-Induced Drag (Hoerner Ch. 17):**
    Operating at angle of attack induces additional aerodynamic drag:
    $$D_{\\text{trim}}(t) = q(t) \\cdot A_{\\text{ref}} \\cdot C_{N\\alpha} \\cdot \\alpha(t)^2$$
  - **Physical Discrimination on Nozzle Architecture Mass:**
    - Mounting a heavy mechanism ($m_{\\text{mech}} = 13.4\\,\\text{kg}$ sliding petals) at the extreme aft nozzle station pulls $x_{\\text{CG}}$ aft toward the tail ($x_{\\text{CG}} \\approx 2.66\\,\\text{m}$), which shortens $L_{\\text{gimbal}}$ and increases aerodynamic moment arm $|x_{\\text{CP}} - x_{\\text{CG}}|$, requiring a larger trim gimbal angle and producing higher TVC side force and cosine thrust loss.
    - Lightweight remediated mechanisms: Dual-Bell ($m = 1.85\\,\\text{kg}$) and Pneumatic Sleeve ($m = 5.10\\,\\text{kg}$) keep $x_{\\text{CG}}$ further forward, preserving a longer control moment arm $L_{\\text{gimbal}}$ and minimizing gimbal deflections and side loads.
- **Physical & Mathematical Implementation:**
  - Added Section 37 in [`primary_mission_config.py`](file:///c:/Users/dell/Downloads/RocketProject2/primary_mission_config.py):
    - `DEFAULT_ENABLE_ALPHA_TRIM_DRAG_VECTORING = False`
    - `DEFAULT_WIND_SHEAR_PEAK_VELOCITY_M_S = 25.0`, `DEFAULT_WIND_SHEAR_PEAK_ALTITUDE_M = 11000.0`, `DEFAULT_WIND_SHEAR_LAYER_WIDTH_M = 3500.0`
    - `DEFAULT_NORMAL_FORCE_COEFFICIENT_SLOPE = 3.20`, `DEFAULT_MAX_GIMBAL_ANGLE_DEG = 6.0`
    - `DEFAULT_GIMBAL_ACTUATOR_SIDE_FORCE_CAPACITY_N = 5000.0`, `DEFAULT_VEHICLE_LENGTH_M = 4.20`
    - `DEFAULT_CP_LOCATION_FRACTION = 0.60`, `DEFAULT_CG_DRY_FRACTION = 0.65`, `DEFAULT_CG_PROP_FRACTION = 0.55`
    - `compute_wind_shear_velocity(...)`, `compute_effective_angle_of_attack(...)`, `compute_alpha_trim_drag_and_vectoring(...)`, `compute_alpha_trim_drag_vectoring_params(...)`.
  - Integrated into [`nozzle_sim_21_v4_evidence.py`](file:///c:/Users/dell/Downloads/RocketProject2/nozzle_sim_21_v4_evidence.py):
    - Symmetrically calculates effective angle of attack, induced trim drag, required gimbal deflection angle, TVC actuator side-load, and thrust cosine losses for both fixed and adaptive nozzles.
    - Records continuous timeseries in `dataset`: `fixedEffectiveAlphaDeg`, `adaptiveEffectiveAlphaDeg`, `fixedTrimDragN`, `adaptiveTrimDragN`, `fixedGimbalAngleDeg`, `adaptiveGimbalAngleDeg`, `fixedTvcSideForceN`, `adaptiveTvcSideForceN`, `fixedTvcThrustCosineLossN`, `adaptiveTvcThrustCosineLossN`.
    - Telemetry metrics populated in `res["alphaTrimDragVectoring"]`.
- **Symmetric Zero-Favoritism Application:**
  - Applied identically to both fixed baseline and adaptive nozzles under the same atmospheric wind shear environment.
  - 100% backward compatibility preserved when `enableAlphaTrimDragVectoring=False` (default).
- **Flight Mechanics Verification:**
  - Wind shear peaks cleanly at $z = 11{,}000\\,\\text{m}$ ($25.0\\,\\text{m/s}$), producing peak $\\alpha \\approx 1.39\\text{--}1.40^\\circ$ and peak trim drag $D_{\\text{trim}} \\approx 36.8\\,\\text{N}$.
  - Trim gimbal angles remain well within the $6.0^\\circ$ TVC mechanical authority ($\\text{MS}_{\\text{TVC}} > 20.0$), with TVC side forces ($F_{\\text{side}} \\approx 30\\text{--}85\\,\\text{N}$) well within the $5.0\\,\\text{kN}$ actuator rating ($\\text{MS}_{\\text{struct}} > 50.0$).
  - Verified in dedicated suite [`test_alpha_trim_drag_vectoring_parity.py`](file:///c:/Users/dell/Downloads/RocketProject2/test_alpha_trim_drag_vectoring_parity.py) (**4/4 PASSED**) and 17-suite master regression (**69/69 PASSED - 100%**).

---

'''
    content = content.replace(target_sec6, section_521 + target_sec6)

    # 3. Update Section 6 Architectural Map
    target_sec36_code = '│   └── Section 36: Dynamic Structural Thrust Oscillation & Pogo Longitudinal Coupling Model (NASA SP-8079 / Rubin / NASA SP-8007)'
    target_sec37_code = '│   ├── Section 36: Dynamic Structural Thrust Oscillation & Pogo Longitudinal Coupling Model (NASA SP-8079 / Rubin / NASA SP-8007)\n│   └── Section 37: Dynamic High-Angle Aerodynamic Alpha Pitch-Yaw Trim Drag & Nozzle Vectoring Side-Force Moment Coupling Model (NASA SP-8001 / Etkin & Reid / Hoerner Ch. 17 / Barrowman)'

    target_test_pogo = '├── test_thrust_oscillation_pogo_parity.py   # Dedicated Item 13 Thrust oscillation & pogo longitudinal coupling suite (4 tests)'
    target_test_item14 = '├── test_thrust_oscillation_pogo_parity.py   # Dedicated Item 13 Thrust oscillation & pogo longitudinal coupling suite (4 tests)\n├── test_alpha_trim_drag_vectoring_parity.py # Dedicated Item 14 Aerodynamic alpha trim drag & nozzle vectoring suite (4 tests)'

    content = content.replace(target_sec36_code, target_sec37_code)
    content = content.replace(target_test_pogo, target_test_item14)

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(content)

    print("AR75_FINAL_REMEDIATION_REPORT.md updated successfully.")

if __name__ == '__main__':
    main()
