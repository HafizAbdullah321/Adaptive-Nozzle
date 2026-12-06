# Adaptive-nozzle comparison and counterfactual-baseline audit

Source: `nozzle_sim_21_v4.py` (numerically identical to v3; verified: base A/B reproduce v3 to the last digit). Primary configuration (ARmax 100, tau 0.005 s, maxRate 0.02 m²/s), fresh process (grain count 7). Nothing in the baseline was changed; new cases are separate runs. Labels: **[EXECUTED]**, **[SOURCE]**, **[ESTIMATE]**, **[UNVERIFIED]**. Run families are never mixed: every table below states its backend and method.

## 0. Bottom line
1. The existing model gives the adaptive nozzle +7.77% apogee over the sea-level fixed nozzle (1-DOF 1298.3 vs 1204.7 km; 6-DOF 1292.6 vs 1199.4 km). I recomputed it from the saved flight CSV: 7.7705%.
2. That gain is **not specific to adaptation.** A fixed nozzle at AR 40 carrying only its own shell mass reaches 1302.7 km (1-DOF) / 1296.6 km (6-DOF): **+0.34% / +0.31% above the adaptive**, and a simple one-time deployment nozzle reaches 89% of the adaptive gain. These differences are smaller than the effect of 0.2 kg of hardware mass.
3. The adaptive result depends strongly on its assumed 5.011 kg hardware mass: the gain vanishes at about 8.8 kg.
4. The hypothetical fixed AR = ARmax nozzle is **not a defensible counterfactual**: its result moves by 127 km with the unmodelled bell mass and by 131 km with the separation assumption, and AR 100 is far from the best fixed ratio (about 40-50).
5. Your quoted 1,194 / 1,287 / 7.83% / 1,063 km are **not reproduced** (mine: 1,199.4 / 1,292.6 / 7.77% / 1,081.4 km, 6-DOF).

## 1. Configurations, inputs, outputs
Your report's own input files and outputs were not available to me, so the quoted numbers cannot be traced to files. The cases below are my reproductions from `SEA_LEVEL_75KM_PRESET` with the derived design (`primary_params.pkl`: impulse 622,406.8 N·s, burn 53.544 s, AR0 15.125). Outputs: `cmp4_*.pkl`, saved flight CSVs (`rep/v3legacy_*_full_flight.csv`, 260 rows), JSON files in this folder.

**Sameness check [EXECUTED]:** parameter dictionaries differ only where intended.
| Case | Parameters that differ from the primary run |
|---|---|
| A, B | none (one `compare_nozzles` call yields both) |
| C (code's Case C) | AR0 = 100, actuatorMass = 0, dryMass = 65.011 |
| C60 (my earlier control) | AR0 = 100 only (dry 60, hardware mass computed) |
Identical across all cases: motor (BATES, 7 grains, L 0.342 m), propellant 275.947 kg, launch (elevation 0, inclination 89 deg), atmosphere (USSA-76), drag table, solver (rtol = atol = 1e-6), separation model (Schmucker with the net cap), control law (net_thrust). Picard converged in 3 iterations for A/B (both backends) and in 1 for C (parity path).

## 2. Mass accounting [EXECUTED]
| Case | Dry mass | RocketPy dry / total at t0 / at burnout (kg) |
|---|---|---|
| A fixed | 60.000 | 60.000 / 335.947 / 60.000 |
| B adaptive | 65.011 | 65.011 / 340.959 / 65.011 |
| C (code) | 65.011 | 65.011 / 340.959 / 65.011 |
Hardware is included consistently in B (dry mass = 60 + 5.011 in both the flight call and the RocketPy rocket). The fixed baseline carries no mechanism mass (intended: the adaptive pays it). Against that, A is a weak performance baseline: AR0 is a sea-level design point, and a larger fixed bell beats it (section 5).
The 5.011 kg breaks down (report section 13) as panels 0.87 + liner 2.23 + hinges 0.24 + linkages 0.36 + servos 0.66 + electronics 0.15 + mechanism lump 0.50 kg. The model's skirt-mass law (`compute_actuator_mass`) gives a mechanism-only floor of 1.914 kg and an AR-dependent shell of 0.18 / 0.91 / 1.28 / 1.64 / 3.10 kg at AR 20 / 40 / 50 / 60 / 100. A fixed bell would need the shell but not the servos, linkages or electronics. **The mass of a fixed 100:1 bell is not modelled**: the code gives Case C the full 5.011 kg ("equal vehicle mass"), which over-penalises it by about 1.9 kg of actuation hardware [my inference from the breakdown].

## 3. Data flow into the flight solver [SOURCE, v4 line numbers]
`compare_nozzles` (5223) builds one `mdot` and `Pc` for both nozzles. Fixed: constant area AR0·At, flown at line ~5303 with `propellant_mdot=(t, mdot)`. Adaptive: the control law (default `net_thrust`) gives a target area, clipped to [AR0·At, ARmax·At] and to the Max-Q ceiling; `apply_actuator_dynamics_with_mechanism` (5429) applies the configured tau, maxRate and a torque throttle; `compute_nozzle_thrust` uses the Picard pressure history and the actual area; the thrust is flown with dryMass + actuator mass (5355-5358, 5436); pressure and altitude are resampled and iterated to a 1e-4 tolerance. If ARmax <= AR0 and actuatorMass = 0, the adaptive result is the fixed result (parity path, used by Case C).
**Backend agreement is not validation.** 1-DOF vs 6-DOF differ by 0.44% in apogee and 0.0001 percentage points in gain, but both use the same atmosphere, drag table, mass history and nozzle model. Their 5.4 km spread is tiny compared with the effect of the mass convention (about 130 km) or Cd (about 150 km).

## 4. The hypothetical fixed maximum-area nozzle
| Assumption varied (1-DOF, equal mass 65.011 kg) | Apogee |
|---|---|
| Corrected net cap (v3/v4) = attached-flow equations | 1086.7 km |
| Legacy friction-free cap | 1133.3 km |
| Separation off / zero-pressure-thrust | 1086.7 / 1086.7 km (identical: the net cap collapses to attached flow) |
| No cap (ideal truncated bell, upper bound) | 1217.5 km |
Impulse: 797,699 / 815,562 / 848,048 N·s. 37.2% of the burn is separated. The corrected cap is a lower bound (the attached equations are an unphysical penalty in deep over-expansion), the no-cap case an upper bound (ideal truncation ignores shock losses and side loads); truth lies between and cannot be settled without data.
| Bell mass assumed (1-DOF, net cap) | Apogee |
|---|---|
| 60.0 kg (no penalty) | 1213.2 km |
| 63.1 kg (shell only) | 1132.3 km |
| 65.011 kg (code's convention) | 1086.7 km |
Local slope about −25 km per kg.
**Validity as a comparator: no.** (i) AR 100 is not the best fixed expansion (best 40-50), so B-vs-C (+19.5% in the code's section 23) mostly measures how poor a 100:1 fixed bell is. (ii) Its mass is arbitrary and moves the result by 127 km. (iii) Its thrust depends on an ideal-truncation separation model: 131 km spread. (iv) The code's own warning applies. It can be kept as a labelled over-expansion stress case, not as the baseline for isolating adaptation. (The case-C value from the 6-DOF run, 1081.4 km, matches the code's section 23; your 1,063 km differs by 18 km, cause unidentified.)

## 5. Reproducing and stress-testing the gain
**Reproduction [EXECUTED]:**
| | Reported | Mine 6-DOF | Mine 1-DOF |
|---|---|---|---|
| Fixed | 1,194 km | 1,199.4 | 1,204.7 |
| Adaptive | 1,287 km | 1,292.6 | 1,298.3 |
| Gain | 7.83% | 7.77% | 7.77% |
| Hypothetical fixed ARmax | 1,063 km | 1,081.4 | 1,086.7 |
Hypotheses tried and rejected: AR0 = 14.18 (reproduces the fixed impulse but not apogees or the adaptive impulse), grain counts 2-14, integration rule. **The reported 7.83% is not reproducible by me.**

**Sensitivity of the gain (B vs A), same configuration, `compare_nozzles`, 1-DOF, fully re-converged:**
| Variation | Adaptive (km) | Gain |
|---|---|---|
| Hardware mass 0 kg | 1444.7 | +19.92% |
| 5.011 kg (base) | 1298.3 | +7.77% |
| 7.5 kg | 1234.6 | +2.48% |
| 10 kg | 1175.7 | −2.41% |
| 15 kg | 1071.1 | −11.10% |
| maxRate capped at the static servo limit (0.001339 m²/s) | 1269.1 | +5.34% |
Break-even hardware mass about 8.8 kg; local slope −29 to −21 km/kg. Probes from the earlier physical-model audit (separate family: 1-DOF, thrust arrays held fixed, v2 code): Cd ×0.5 / ×1.5 -> 7.23% / 8.40%; density ±10% below 86 km -> 7.66% / 7.89%; thrust ×0.97 / ×0.95 -> 7.73% / 7.71%. Separation treatment does not change A or B (separated < 0.1% of burn).

**Alternative comparators (1-DOF; 6-DOF verified with the same machinery):**
| Case | Dry (kg) | 1-DOF km | 6-DOF km | vs A | vs B |
|---|---|---|---|---|---|
| A fixed AR0 | 60.0 | 1204.7 | 1199.4 | 0 | −7.2% |
| B adaptive | 65.011 | 1298.3 | 1292.6 | +7.77% | 0 |
| C code (AR 100) | 65.011 | 1086.7 | 1081.4 | −9.8% | −16.3% |
| C60 (AR 100, no mass penalty) | 60.0 | 1213.2 | 1206.9 | +0.7% | −6.6% |
| F60 best fixed (AR 50), no penalty | 60.0 | 1331.3 | 1324.9 | +10.5% | +2.5% |
| F65 best fixed (AR 50), full 5.011 kg | 65.011 | 1197.7 | 1192.3 | −0.6% | −7.8% |
| **F-shell best fixed (AR 40), own shell mass** | 60.91 | **1302.7** | **1296.6** | +8.1% | **+0.34%** |
| S best two-position nozzle (AR 100 from t = 20 s) | 65.011 | 1288.1 | 1282.5 | +6.9% | −0.79% |
Full table: `case_by_case_comparison.csv`. F-shell is the most defensible comparator (it uses the code's own skirt-mass law and is separated only 0.5% of the burn, so it does not depend on the separation model). The step nozzle assumes an ideal mechanism (no torque limit) with the same 65.011 kg as the adaptive, which is conservative for the step nozzle.

## 6. Three levels of claim
**Direct numerical comparison (existing model).** Adaptive +7.77% over fixed A; +19.5% over code Case C; both depend on the baselines chosen.
**Under physically defensible common assumptions** (same motor, propellant, atmosphere, aero, solver; separation assumption irrelevant at AR <= 45; each nozzle carries only its own mass): adaptive is level with the best fixed nozzle (−0.34% / −0.31% for the adaptive) and 0.8% above a two-position nozzle. The sign of these small differences is not meaningful: 0.2-0.5 kg of hardware mass reverses them.
**Needs higher fidelity or experiments:** actual bell and mechanism mass; actuator torque (the adaptive fails its margin, 0.63; upsizing adds mass and lowers the gain); separation behaviour; nozzle performance losses; hypersonic drag; hardware rate limits (the static model's servo limit gives +5.34%).

## 7. What the simulation actually demonstrates
Within the model, a nozzle with more expansion than the sea-level design point improves apogee by about 7-10% for this vehicle and trajectory. It does **not** demonstrate that continuous adaptation beats a well-chosen fixed nozzle, nor that the 7.8% gain would survive realistic hardware mass, actuator sizing, or nozzle losses. It does not support the absolute apogees or the 19.5% figure against the hypothetical fixed maximum-area nozzle.

## 8. Files and notes
Reports and tables: this file, `case_by_case_comparison.csv`, `comparison_analysis.json`, plots. Raw runs: `counterfactual_runs_*.json`. Scripts: `scripts/`. Code: `nozzle_sim_21_v4.py` (additive reporting and tests; 51/51 validation checks pass; `v3_to_v4.diff`). The baseline v3 and your original files are untouched.
Corrections and limits: my earlier statement of an adaptive gain over a fixed AR = 100 control of +7.0% used a 60 kg bell and is superseded by section 4. The sweeps used 1-DOF with my own Picard loop (it reproduces `compare_nozzles` at A and C to 0.02 km on 6-DOF). The step nozzle uses an ideal mechanism. The adaptive hardware mass is the code's own estimate and is the largest unmodelled uncertainty.
