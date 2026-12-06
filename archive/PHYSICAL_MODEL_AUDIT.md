# Physical-model fidelity audit

Scope: `nozzle_sim_21_v3.py` (your original plus my earlier corrections; **line numbers refer to this file**) and `actuator_feasibility.py`. Baseline files are untouched; this audit changed no source. Everything below is labelled:
**[SOURCE]** read from code · **[EXECUTED]** measured in this session · **[GENERAL]** general engineering knowledge I did not verify here · **[UNVERIFIED]**.
Sensitivity runs are *probes*, not uncertainty estimates and not tuning. Thrust arrays were held at their converged values in those runs (no re-converged Picard loop). Reference case: primary as-configured run, 1-DOF unless stated (fixed 1204.7 km, adaptive 1298.3 km, +7.77%; 6-DOF 1199.3 / 1292.5 km). Your quoted 1,194 / 1,287 km I could not reproduce (section 6.4).

---------------------------------------------------------------------
## 1. Where each model lives

| Topic | Source (v3) |
|---|---|
| Isentropic relations (area-Mach, p/T ratios, bisection exit Mach) | `area_mach_relation` 426, `solve_exit_mach` 432, `isentropic_pressure_ratio` 461 |
| Combustion gas (CEA equilibrium table; calibrated effective gamma, R) | `CEA_PROPELLANT_CARD_DEFAULT` 489, `ThermoTable` 500, `build_thermo_table` ~550, `configure_thermo` 621, `compute_characteristic_velocity` 633 |
| Internal ballistics, chamber pressure | `bates_ballistics` 1758, `_bates_thrust_curve` 1813, `compute_chamber_pressure_from_mdot` 642 |
| Nozzle thrust, friction, over-expansion, separation | `compute_variable_nozzle_state` 1368, `compute_nozzle_thrust` 1467, `van_driest2_cf` 1238, `nozzle_friction_force` 1319, `schmucker_ratio` 1332, `find_schmucker_station` 1342 |
| Control law and actuator | `calculate_pe_pa_target_area` 1036 (`net_thrust` law is the default), `apply_actuator_dynamics` 1098; flight actuator in `actuator_feasibility.py` (~177-287) |
| Atmosphere | embedded USSA-76 tables, `_atm_interpolants` 2606, `ussa76` 2620, `_isa_density` 4797, `isa_speed_of_sound` 4816 |
| Gravity / environment | `gravity_at` 2129, `build_environment` 2136 |
| Aerodynamics | `compute_mach_drag` 1968, `build_mach_drag_table` 1985 (component build-up with assumed splits) |
| Flight dynamics | `_ballistic_1dof` 4859 (vertical), RocketPy 6-DOF via `build_rocketpy_rocket` 2196 / `rocketpy_trajectory` 4993 (inclination 89 deg) |
| Nozzle <-> flight coupling | `sample_pressure` 5062 (freestream static pressure as Pa), Picard loop in `compare_nozzles` 5214 |
| Process state | `_BATES_LOCK` 1643-1750 (grain count locked per process) |

---------------------------------------------------------------------
## 2. Assumption-by-assumption audit

### 2.1 Quasi-1D isentropic nozzle with calibrated gamma_e, R_e
- **Assumes** a uniform 1-D isentropic expansion; `gamma_e`, `R_e` are *calibrated equivalents* chosen so the isentropic relations reproduce CEA's equilibrium Pe/Pc and exit velocity at each (Pc, eps) [SOURCE, 500-620].
- **Verified [EXECUTED]:** the area-Mach solve has residual 3.7e-11; the table reproduces RocketCEA's vacuum Isp to < 0.001 s and Pe/Pc to < 0.2% at six (Pc, eps) points (e.g. Pc 108 bar, eps 100: 361.183 vs 361.183 s). Pc stays inside the table (peak 142.6 bar, table 0.5-300 bar; AR <= 100, table <= 200), so nothing is clipped.
- **Reasonable** inside its range as an *ideal* nozzle calculator.
- **Unreliable / biased:** it contains no divergence loss, boundary-layer displacement, heat loss, or flow non-uniformity (the source itself says so, lines ~10389, ~10408). The 1-D result is an upper bound on thrust for a given Pc and AR [GENERAL]. Effect: overstates thrust, impulse, acceleration, apogee by the size of the real loss; the sensitivity probe shows delivered thrust -3% / -5% on both nozzles moves apogee by -99 / -163 km (section 5).

### 2.2 Combustion chemistry and gas properties
- **Assumes** shifting-equilibrium CEA for an *assumed* composition (AP 68 / Al 18 / HTPB 14; the code labels it ASSUMED), no kinetic freezing, no condensed-phase velocity/thermal lag.
- **Result [EXECUTED]:** Tc 3830 K, c* 1722 m/s, ideal vacuum Isp 323.9 s at eps 15 and 361.2 s at eps 100. Delivered Isp in the runs is 309 s (fixed) and 324 s (adaptive) versus the 230 s used for sizing.
- Composition variants (Al 0-18%) give nearly the same c* (1722-1742 m/s) and Isp, so the number is not an artefact of the Al fraction. I could not cross-check against RocketCEA's built-in AP/HTPB data (name rejected), test data or literature [UNVERIFIED].
- **Unreliable:** ideal equilibrium performance is an upper bound. Real motors lose some c* and Isp to incomplete combustion, two-phase flow, kinetics and divergence [GENERAL]; the source quotes ~2-8% for two-phase and kinetic losses alone. Equilibrium vs frozen flow was not quantified (my frozen CEA query returned 0.0, discarded).
- **Bias:** thrust, impulse, velocity, apogee all biased high; effect on the *gain* is small for uniform losses (7.77% -> 7.73% / 7.71% at -3% / -5%) but nozzle-expansion-dependent losses are not uniform and are not modelled.

### 2.3 Internal ballistics and the 230 s sizing bookkeeping
- `bates_ballistics` solves a lumped Pc ODE with a burn-rate law and `mdot = Pc At / c*` [SOURCE 1758-1811]; `_bates_thrust_curve` then renormalises mdot so the integral equals m_prop (~0.2%) and uses `F = mdot Ve0` with Ve0 = 230 s x g0 only to size mass [SOURCE 1813-1832].
- **Reasonable** for a first-order BATES motor. **Not modelled:** erosive burning, throat erosion, slag, igniter details beyond a pulse.
- **Consistency issue [EXECUTED]:** the vehicle is sized with a 230 s Isp but flown with Ve from CEA (about 300-324 s), so delivered impulse is 34% / 41% above the sizing impulse. The code treats this explicitly as bookkeeping (it warns, does not rescale), which is honest, but it means "sized for 80 km" says nothing about the flown vehicle (finding B7, section 6.1).

### 2.4 Skin friction
- Van Driest II with a 5% cap relative to momentum thrust [SOURCE 1238-1331, 1445]. Reasonable as a small correction in the attached region; unverified against tests.

### 2.5 Over-expansion and flow separation
See section 3 (full investigation).

### 2.6 Ambient pressure at the nozzle exit
- **Assumes** Pa = free-stream static pressure at the vehicle altitude [SOURCE 5062]. No base pressure, plume-wake or shock interaction. At hypersonic speeds in the dense lower atmosphere the exit-plane back-pressure can differ from free-stream static [GENERAL]; this affects the timing and depth of over-expansion early in flight and is an **experimental / higher-fidelity item** (no data here).
- **Verified [EXECUTED]:** RocketPy's own pressure-thrust correction is *inactive* (`reference_pressure` is never set; `pressure_thrust` returns 0.0 at 0, 1e3, 1e5 Pa), so the external pressure term is not double-counted.

### 2.7 Atmosphere
See section 4.

### 2.8 Aerodynamics
- Component build-up: friction 35% / base 40% / pressure 25% of Cd0 = 0.32 (explicitly ASSUMED split), transonic peak 4.25x, modified-Newtonian hypersonic limit, smooth blend Mach 3-5 [SOURCE 1925-1990]. No angle-of-attack, Reynolds, aerothermal or power-on base-drag effects; reference area 0.0962 m^2.
- **Measured [EXECUTED]:** Cd(0) 0.32, peak 0.548 at M 1.1, 0.193 at M 5, 0.143 at M 15, 0.134 at M 30; max |dCd/dM| 1.58 at M 0.96 (transonic); the [0.05, 2.5] clamp is never active. The curve is smooth for the integrators.
- **Where it matters [EXECUTED]:** 95.7% of the drag delta-v (474.7 of 496.1 m/s, fixed) is spent below 30 km; 0.0127 m/s between 86 and 120 km; 0.0002 m/s above 120 km. So the *only* aerodynamic regime that controls apogee is dense-air supersonic/hypersonic drag, which is exactly what has no calibration data here.
- **Bias:** apogee is very sensitive to it: Cd x0.5 -> +171 km, x1.5 -> -156 km (fixed).

### 2.9 Gravity, geometry, frame
- Inverse-square gravity in both backends; no Earth rotation, oblateness or wind; 1-DOF is purely vertical, 6-DOF flies 89 deg. The 1-DOF/6-DOF apogee difference is 5.4 km (0.45%) [EXECUTED].

### 2.10 Nozzle <-> flight coupling
- Pa(t) comes from the previous Picard pass; thrust feeds the trajectory. **Verified [EXECUTED]:** converged in 3 iterations (tolerance met), final relative residuals: apogee 3.2e-5, area 6.5e-4, thrust 5.7e-5, pressure 3.3e-6. Coupling convergence is not a concern.
- Control law default is `net_thrust` with a dead-weight/lookahead margin [SOURCE 1036, ~1146]; the target area exceeds ARmax for 50.5% of the burn and the nozzle sits at ARmax for 50.0% of burn time (AR0 0.7%, interior 49.2%) [EXECUTED]. Hardware-rate saturation flag active 47.4% of burn. So the "adaptive" result is dominated by hardware limits, not by free tracking of a target.

---------------------------------------------------------------------
## 3. Flow-separation investigation

### 3.1 What the model assumes [SOURCE 1332-1466]
Attached exit state (Me, Pe) from isentropic relations. Trigger: `Pe < (1.88 Me - 1)^-0.64 * Pa` (Schmucker-type correlation, evaluated at the exit Mach). If triggered, find the station Ms where `Pc p(Ms)/Pa = (1.88 Ms - 1)^-0.64`, then
`F_sep = mdot Ve(Ms) + (Ps - Pa) As - friction`, with `Ps = Pc p/Pc(Ms)`, `As = At A/At(Ms)`; flow downstream of the station is treated as ambient-flooded (no wall force). It is a truncated-bell, instantaneous, axisymmetric model.

### 3.2 Equations, signs, areas, units, transitions [EXECUTED]
- **Independent re-implementation** (own bisection/brentq, zero friction, no cap, frozen gas): max relative difference to the code 1.9e-14 over 45 cases (Pc 2-10 MPa, AR 15-100, Pa 50 Pa-100 kPa). Signs, reference area (`As = ar_eff * At`), and units are as documented.
- **Trigger equivalence:** over 1,920 (Pc, Pa, AR) cases the station equation had exactly one root in every case, and there was no case where an interior station violates the criterion while the exit trigger does not fire. So testing at the exit is equivalent to "separates somewhere upstream" for this correlation.
- **Over-expansion != separation:** separation requires Pe/Pa below ~0.26-0.5 (the threshold), so a sample can be over-expanded (Pe < Pa) without separating. In the hypothetical AR=100 case 52.0% of the burn is over-expanded, 35.6% separated, 16.4% over-expanded but attached.
- **Continuity at onset:** sweeping Pa at Pc 100 bar, AR 100, onset at Pa = 25.5 kPa (Pe/Pa = 0.258); thrust jump at onset 13.4 N versus a 44 N natural step between neighbouring samples, i.e. no discontinuity at the resolution tested.
- **Upper bound respected:** `F_sep / F_ideal(Pe = Pa)` never exceeds 0.9999997, so the separated thrust never exceeds the best any isentropic nozzle could produce at that Pa.
- **No hysteresis, transient or memory** (each sample is independent) [SOURCE].

### 3.3 Why separated thrust exceeds the attached-flow thrust
For an isentropic nozzle `dF/dAe = Pe - Pa` (since `mdot dVe = -Ae dPe`). Truncating at the station As instead of the exit Ae therefore changes the (frictionless) thrust by
`F_sep - F_att = integral from As to Ae of (Pa - P(A)) dA`,
which is strictly positive whenever the wall pressure is below ambient over the removed section, as it always is downstream of the separation station. **Verified numerically to 1e-10** at three (Pc, Pa) points (e.g. Pc 10 MPa, Pa 100 kPa: 4846.095 N from the model vs 4846.095 N from the integral).
Conclusion: this is **a mathematical consequence of the model, not a coding bug**; the "attached" branch in deep over-expansion is an unphysical thrust penalty (negative wall pressure integrated over area where the flow would have detached). It becomes a *non-conservative* result only relative to reality, because ideal truncation ignores shock losses, unsteadiness, hysteresis, side loads and asymmetric detachment, all of which lower real thrust [GENERAL]. The model captures none of these and must not be described as capturing them.

### 3.4 The one genuine implementation inconsistency (already corrected in v3)
The legacy `"attached"` cap was meant to stop separated thrust exceeding attached thrust, but compared the friction-reduced separated total with a friction-free attached total, so excess remained (hypothetical AR=100, 6-DOF: 221 separated samples, separated > attached on 218, max ratio 2.62, impulse +1.69%). The v3 cap (`attached_net`) removes it exactly (0 samples, ratio 1.0). **Correction of a bug in the cap's own stated intent, not a change of physical model.** With it, fixed AR=100 on 1-DOF falls from 1264.1 to 1213.2 km.

### 3.5 Effect on fixed-vs-adaptive results
In the primary cases separation touches 2 liftoff samples (t = 0.02, 0.04 s; 0.075% of burn) with impulse effect +0.0005%; switching the model to `off` or `zero_pressure_thrust` changes the 1-DOF gain by 0.0001 percentage points [EXECUTED]. It does not bias the headline gain. It *does* bias any large-fixed-nozzle control and any design that deploys into deep over-expansion at low altitude. The two liftoff samples are also resolved by only two time steps (dt = 0.02 s): there is no time-step convergence study of the separated interval [UNVERIFIED].

---------------------------------------------------------------------
## 4. Atmospheric extrapolation

### 4.1 What the code does [SOURCE 2294-2640, 4797-4830]
USSA-76 tables (421 nodes, 0-1000 km, PCHIP in ln p, ln rho, T) are used by both backends; above 1000 km pressure and density continue exponentially with the top-node scale height; T is held at ~1000 K. Speed of sound is sqrt(1.4 p / rho), a formal definition only below 86 km. The code comment correctly states the continuation is not part of USSA-76.

### 4.2 Is USSA-76 itself defensible above ~100 km? [EXECUTED, NRLMSIS 2.x via pymsis 0.13.0, lat 0, lon 0, 2026-10-11 12:00 UTC]
Density ratio MSIS/USSA-76 for three solar/geomagnetic scenarios (F10.7 70 / 150 / 250, Ap 4 / 15 / 100):

| Alt (km) | low | mid | high |
|---|---|---|---|
| 86 | 0.85 | 0.85 | 0.85 |
| 100 | 1.04 | 1.06 | 1.09 |
| 150 | 0.78 | 0.91 | 1.13 |
| 200 | 0.71 | 1.15 | 1.84 |
| 400 | 0.38 | 2.06 | 6.70 |
| 600 | 0.24 | 2.98 | 16.65 |
| 800 | 0.38 | 2.94 | 22.82 |
| 1000 | 0.49 | 2.08 | 13.21 |

USSA-76 is a single mean profile; above ~200 km it sits within a spread of more than an order of magnitude of real conditions. It is a reasonable *reference* atmosphere, not a representation of any actual day. (Scenario values are a demonstration envelope, not a forecast; MSIS output above 1000 km is an extrapolation of that model and I did not verify its validity there.)

### 4.3 Is the exponential continuation appropriate above 1000 km? No, but it is immaterial here
The continuation keeps a constant density scale height (235 km at 1000 km) while real scale height rises as gravity falls and composition lightens. An isothermal diffusive-equilibrium extrapolation of the MSIS 1000 km species densities (no escape, no satellite particles; illustrative) gives density at 1200 / 2000 km of:

| | code | low | mid | high |
|---|---|---|---|---|
| 1200 km (kg/m^3) | 1.52e-15 | 8.2e-16 | 3.15e-15 | 1.28e-14 |
| 2000 km (kg/m^3) | 5.0e-17 | 1.16e-16 | 3.9e-16 | 1.42e-15 |

so the continuation is 1.9x too high to 8.4x too low at 1200 km and 2.3x to 28x too low at 2000 km, depending on activity. A mathematically smooth continuation is not physics.

### 4.4 Does it matter for the reported trajectory? [EXECUTED]
No. Burnout is at 92.1 / 94.2 km (Mach 15.5 / 15.9); drag delta-v above 86 km is 0.013 m/s (fixed). Replacing the atmosphere above 120 km with NRLMSIS 2.x (low, mid or high), or scaling density x0.1 or x10 there, changes apogee by < 0.001 km. Simulated apogee equals the vacuum-ballistic apogee from the burnout state to 0.004 km. Therefore the apogees depend on **ascent drag below ~30 km, the propulsion model, and the burnout state**, not on the upper atmosphere.
Sensitivity that *does* matter: standard-day density x0.9 / x1.1 below 86 km moves apogee by +33.0 / -32.3 km; +-1% burnout speed moves it by ~26-29 km.

### 4.5 Continuum drag and Knudsen number [EXECUTED]
With D = 0.35 m, N2 hard-sphere mean free path from USSA-76: Kn = 0.01 at 79 km, 0.1 at 92.5 km, 1 at 105.5 km, 10 at 121 km. Powered flight (burnout 92-94 km) ends where the transition begins; the vehicle spends 546-574 s in the free-molecular regime while the model applies continuum Cd(M) throughout. The error there is harmless for apogee (drag delta-v above 120 km ~ 1e-4 m/s) but the model must not be called valid for rarefied-gas aerodynamics.

### 4.6 Defensible atmosphere by altitude band
| Band | Defensible choice | Note |
|---|---|---|
| 0-86 km | USSA-76 for *relative* comparisons; a site/date profile (radiosonde/reanalysis) or NRLMSIS 2.x for any absolute claim | +-10% density here moves apogee by about +-32 km |
| 86-1000 km | NRLMSIS 2.x with an explicit F10.7/Ap scenario (report the spread) | USSA-76 off by 0.24-23x above ~400 km |
| >1000 km | No validated neutral-density source. Either truncate drag (justified for this trajectory) or use a diffusive-equilibrium extrapolation from the MSIS 1000 km state, clearly labelled | the current exponential continuation is neither |

---------------------------------------------------------------------
## 5. Sensitivity probes [EXECUTED; 1-DOF; thrust arrays fixed; not tuning]
| Perturbation | Fixed (km) | Adaptive (km) | Gain |
|---|---|---|---|
| Baseline | 1204.7 | 1298.3 | 7.77% |
| Cd x0.5 | 1376.2 | 1475.6 | 7.23% |
| Cd x1.5 | 1048.5 | 1136.7 | 8.40% |
| Density x0.9 below 86 km | 1237.7 | 1332.5 | 7.66% |
| Density x1.1 below 86 km | 1172.4 | 1264.9 | 7.89% |
| Density x0.1 / x10 above 120 km | 1204.7 | 1298.3 | 7.77% |
| NRLMSIS 2.x above 120 km (low / mid / high) | 1204.7 | 1298.3 | 7.77% |
| Delivered thrust x0.97 (both) | 1105.2 | 1190.6 | 7.73% |
| Delivered thrust x0.95 (both) | 1042.2 | 1122.5 | 7.71% |
| Actuator rate capped at the static model's servo limit (earlier diagnostic) | 1204.7 | 1269.1 | 5.34% |

Reading: absolute apogee moves by hundreds of km under modest drag or performance changes; the gain moves by about 0.5-0.6 percentage points under *uniform* perturbations, but by 2.4 points when the actuator assumption changes. Stability under uniform perturbations does not validate the gain.

---------------------------------------------------------------------
## 6. Findings

### 6.1 Verified implementation bugs / defects
| # | Finding | Status |
|---|---|---|
| B1 | Propellant depleted in proportion to delivered thrust instead of the grain mdot (both backends) | corrected earlier (v2) |
| B2 | Legacy separation cap compares unlike quantities (friction); excess thrust remains | corrected (v3, `attached_net`) |
| B3 | Report read the wrong dict key -> NaN per-insert torque; one shared verdict | corrected (v3) |
| B4 | **Hidden global state:** `_BATES_LOCK` makes the motor depend on process history. Same parameters give grain count 7 in a fresh process and 8 if the seed motor is designed first; the sizing function's burnout altitude is 91.1 km vs 97.0 km depending on history, and the sizing run prints 79.9 km in its own history. 6-DOF apogee changes by ~1 km (1199.4 vs 1200.3 km fixed), gain 7.77% vs 7.75% | **open** |
| B5 | Flight actuator power/current/speed formulas are dimensionally inconsistent (linear stroke rate treated as angular speed; rad/s multiplied by m for the rate limit). Reported power 2.26 W as coded vs 118.5 W with consistent units | **open** (reporting only for power; the rate limit part affects dynamics) |
| B6 | Static and flight actuator models disagree (transmission ratio 9.4x, rated 90 vs usable 80 N.m, load case, rate limit) | **open** |
| B7 | The 80 km sizing target is not met by the flown vehicle: the final fixed baseline burns out at 91.1 km (original code, fresh process) / 92.0 km (corrected) | **open**, linked to B4 |

### 6.2 Physically questionable assumptions
Ideal equilibrium CEA performance with no efficiency factors; assumed propellant composition; 1-D nozzle with no divergence or boundary-layer loss; Pa = free-stream static pressure (no base/plume interaction); ideal truncated-bell separation without shock losses or side loads; Cd(M) built from assumed splits with continuum drag everywhere; USSA-76 mean atmosphere; vertical 1-DOF / no wind / no rotation; axial thrust only; no throat erosion or erosive burning; the adaptive nozzle's result is hardware-limited (50% of burn at ARmax) and its actuator fails its torque criterion.

### 6.3 Numerically unstable or discontinuous behaviour
- Verified benign: mdot activity mask removes 1 sample (t = 0) with 0 kg propellant and 0 N.s impulse; thermo table never clipped; Cd(M) smooth; separation onset continuous; Picard converged in 3 iterations; ODE tolerances 1e-8.
- Real concerns: process-history dependence (B4); min() kink at the separated-thrust cap; saturating controller (50% at ARmax, 47% hardware-rate-saturated) makes the response piecewise; non-uniform time grid (0.02-0.12 s) with the separated interval at only 2 samples; 1-DOF vs 6-DOF model-form difference of 5.4 km.

### 6.4 Items that need experiments or higher-fidelity modelling
Separation location, shock structure, side loads, hysteresis and transients; two-phase and kinetic nozzle losses; wall heat loss and erosion; base-pressure and plume interaction; hypersonic aerodynamics and aerothermal effects; actual atmosphere variability; grain burn-rate law (a, n) and erosive burning; mechanism linkage geometry and servo hardware.
I also could not reproduce your quoted 1,194 / 1,287 km: my numbers are 1,199 / 1,292 km (6-DOF). Process history (B4) changes apogee by only ~1 km, so it does not explain the 5 km gap; the cause is unidentified [UNVERIFIED].

---------------------------------------------------------------------
## 7. Prioritised remediation plan
Each item says whether it fixes a bug or changes the physical model.

**P1 - Remove process-history dependence (bug).** `_BATES_LOCK`, `bates_design`, `configure_motor_model` (1643-1750). Make the grain count an explicit stored parameter (set once, saved in `params`), no module-level mutable state. Equation: N chosen from the design inputs only. Effect: removes the ~1 km apogee and ~6 km burnout-altitude run-to-run variation. Test: designing motors in two different orders in two fresh processes must give identical thrust curve, Pc history and apogee (<= 1e-9 relative).

**P2 - Make sizing consistent with the flown vehicle (bug/process).** `derive_mission_parameters` 9972, `_fixed_baseline_burnout_altitude` 9947, `compare_nozzles`. After sizing, re-evaluate the burnout altitude in the final process and fail/warn if |h_b - h_target| exceeds a stated tolerance. Effect: the 80 km claim becomes testable (currently 91-92 km). Test: sizing then main run in one fresh process, assert tolerance.

**P3 - Fix flight actuator units (bug; changes reported verdicts, possibly dynamics).** `apply_actuator_dynamics_with_mechanism` (~177-287). Use motor speed omega = (rate x stroke / panel area) / lever x reduction and P = T_motor x omega / eta; derive the rate limit from motor speed with the same chain. Effect: power/current become meaningful (about 118 W peak vs 2.26 W as coded); the speed limit becomes meaningful. Test: at identical load the flight function must reproduce `evaluate_configuration` power within 1e-6.

**P4 - Single source of truth for the actuator model (bug/decision).** `compute_adaptive_hardware_model` vs `apply_actuator_dynamics_with_mechanism` / `_linkage_transmission`. Resolve the 9.4x transmission difference from real linkage geometry. Effect: removes the 1.90-vs-0.63 contradiction. Test: static model evaluated at the flight's peak pressure distribution must equal the flight margin.

**P5 - Keep and test the separation cap (done in v3).** Tests: `F_sep <= min(F_att_net, F_ideal(Pe=Pa))` for a grid of (Pc, Pa, AR); thrust continuous across onset; zero excess impulse.

**P6 - Expose propulsion efficiency explicitly (model change, default off).** `compute_variable_nozzle_state` momentum term and `compute_chamber_pressure_from_mdot`: add documented c* efficiency, divergence factor (1 + cos alpha)/2 and two-phase loss, default 1.0 (reproduces today's numbers). Effect per the probe: -3% / -5% thrust gives about -99 / -163 km apogee with the gain nearly unchanged. Test: eta = 1 reproduces baseline bit-for-bit; apogee decreases monotonically with eta.

**P7 - Replace the above-86 km atmosphere (model change).** `ussa76` / `_atm_interpolants` 2606-2640, `build_environment`. Use NRLMSIS 2.x with an explicit F10.7/Ap scenario; truncate or use a labelled diffusive-equilibrium extrapolation above 1000 km. Expected effect on this trajectory: < 0.001 km (verified), so this is about defensibility, not numbers. Test: density continuous at splice altitudes (86, 120, 1000 km), positive, monotonic scale height; apogee change documented.

**P8 - Calibrate or bound drag (model change).** `compute_mach_drag` 1968. Replace the assumed 35/40/25 split with measured or CFD data, or report results as a band over a stated Cd range. This is the highest-leverage aerodynamic item (Cd x0.5 / x1.5 = +171 / -156 km). Test: Cd(M) continuity; sensitivity table regenerated each release.

**P9 - Report/validation-suite upgrades (bug-prevention).** The existing 50-check suite passes on baseline, v2 and v3, so it detects none of B1-B7. Add: history-level mass check, separated <= attached, per-insert verdicts, static/flight consistency, process-order independence, sizing-target check.

**P10 - Research items (need data).** Base-pressure/plume model, separation shock structure and side loads, two-phase flow, nozzle thermal model.

---------------------------------------------------------------------
## 8. Claims this simulation cannot scientifically support
1. The absolute apogees (1,199 / 1,292 km here, 1,194 / 1,287 km as quoted) as flight predictions. They are reproducible model outputs; apogee moves by ~-163 km for a 5% performance shortfall and by hundreds of km for plausible drag changes.
2. A real-world apogee gain of +7.8%. The gain is stable under uniform perturbations but drops to +5.3% under a servo rate cap, depends on an actuator that fails its torque margin (0.63 / 0.94), and rests on ideal-nozzle physics.
3. That the adaptive nozzle is mechanically feasible as modelled (torque FAIL; static and flight models contradict each other).
4. That the separated-flow thrust is accurate. It is an ideal truncated-bell estimate; shock structure, side loads, hysteresis and transients are not modelled.
5. That the atmosphere is valid above 1000 km or represents actual conditions (USSA-76 differs from NRLMSIS by 0.24-23x above ~400 km; the exponential continuation is unphysical). This does not change apogee here, so the *claim* is unsupported but the *number* is insensitive.
6. That delivered Isp of 309-324 s is achievable (ideal equilibrium CEA for an assumed composition, no losses; 34-41% above the sizing Isp).
7. That the vehicle was sized to reach 80 km: the flown fixed baseline burns out at 91-92 km.
8. That the results are reproducible across processes or machines (B4), or experimentally validated at all.
9. Any statement about rarefied-gas aerodynamics (continuum Cd is applied through free-molecular flow).

## 9. Files
Inspected: `nozzle_sim_21_v3.py` (and v2/original for context), `actuator_feasibility.py`, installed RocketPy 1.13.0 (`Flight.u_dot*`, `Motor.pressure_thrust`), earlier result files from this session. Nothing was changed by this audit. Supporting scripts and results: `scripts/`, `phys_part1.json`, `phys_part2.json`, `separation_sweep_AR100_Pc100bar.npz`, `logs/`.
