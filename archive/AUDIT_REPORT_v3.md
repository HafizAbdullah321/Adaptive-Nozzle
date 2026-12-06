# Actuator / flow-separation / configuration / trajectory-claim audit

Evidence labels: **[EXECUTED]** measured in this session; **[SOURCE]** read from code; **[INFERRED]** my reasoning, not directly measured; **[UNVERIFIED]** not established.
Reference configuration: `nozzle_sim_21_v2.py` (your original + the earlier mass-depletion fix), primary parameters (derived 80 km design: 622,406.8 N·s, 275.947 kg propellant, 53.544 s burn), CEA on. Baseline files are preserved; corrections live only in `nozzle_sim_21_v3.py`.

## 0. Findings at a glance

**Confirmed**
- The two contradictory actuator outputs both reproduce in my run [EXECUTED] and come from two different models with different load cases and linkage formulas (section 1). Neither is stale; the report simply prints both without reconciling them.
- The NaN is a key-name bug in the report code, not missing data (section 1.2). The "FAIL" verdict itself is genuine under the flight model.
- The flow-separation model is implemented as documented. Separated thrust exceeds attached thrust in deep over-expansion partly by mathematics (truncation removes the unbounded -Pa·Ae term) and partly by an implementation inconsistency in the thrust cap (section 2).
- The as-configured and sweep-selected cases are distinct configurations; each has its own fixed baseline, and the fixed baseline is identical across the two (section 3).
- Apogee is set by the burnout state; post-burnout drag changes it by < 0.01 km in 1-DOF (section 4).

**Failed checks**
- Flight actuator torque margin 0.627 (primary) and 0.941 (sweep-selected): both FAIL with safety factor 2 (42.0% and 11.7% of burn samples below margin 1).
- Report section 10 printed NaN for every insert and gave one shared verdict for all three (fixed in v3).
- The legacy `"attached"` separation cap does not do what its comment says (fixed in v3 as `"attached_net"`).
- Flight and static actuator models do not share hardware assumptions (section 1.4).

**Unresolved**
- I could not identify which source version/log produced your reported numbers (primary +7.827%, sweep +8.062%, apogees ~1,194 / 1,287 km, AR 100 separation counts 258 / 254 / 2.418 / 1.89%). My reproductions: +7.77% and +8.03%, 1,199.3 / 1,292.5 km, 221 / 218 / 2.624 / 1.69% (all with the unfixed cap). One candidate cause, [UNVERIFIED]: the code says the BATES grain count is locked on the first motor design in a process, so results can depend on process history.
- Which linkage transmission formula is physically right is undetermined (no measured mechanism geometry).
- I did not rerun the full parameter sweep, so "+8.062% is the best candidate" is not confirmed by me.

**Modelling limitations**: section 4.

## 1. Actuator feasibility contradiction

### 1.1 Where each output comes from [SOURCE + EXECUTED]
| Output | Code | Model |
|---|---|---|
| "Insert 1-3: FAIL; peak required torque = nan", "Mechanism/Flight actuator feasibility: FAIL" | report item 10 | Reads the **flight** actuator results (`apply_actuator_dynamics_with_mechanism`): time-resolved gas pressure load, flight hinge/linkage transmission, usable torque 80 N·m, safety factor 2 |
| "[PASS] Actuator feasibility ... torque margin 1.90, 43.9 W vs 2880 W" | validation status table | The **static screening** model (`compute_adaptive_hardware_model`): uniform design pressure 101,325 Pa (default, not in the preset), rated torque 90 N·m, horn/lever linkage formula, nominal maxRate |

The static model's own result is reproduced exactly: margin 1.9045, required power 43.92 W (I recomputed it and compared with the report line).

### 1.2 NaN origin [EXECUTED]
Report item 10 read `flightActuator["actuatorInsertTorqueNm"]`. That dict stores the array as `insertTorqueNm`; `actuatorInsertTorqueNm` exists only in the dataset. The `.get(..., [])` returned an empty array, so every insert printed NaN. The data exists: shape (677, 3), peak 63.80 N·m per insert, all three columns identical to 0.0 N·m (equal load sharing is assumed by the model, so the three inserts are not independently evaluated). The report also used one shared `torqueValidation` flag for all three inserts, and `.get(..., False)` turned any missing flag into FAIL. Not a missing lever arm, division by zero or legitimate undefined quantity.

### 1.3 Consolidated actuator table (flight model, peak-load case, 6-DOF run; each insert identical)
| | Primary (ARmax 100, tau 0.005, maxRate 0.02) | Sweep-selected (ARmax 80, tau 0.010, maxRate 0.038) |
|---|---|---|
| Peak raw torque per insert (N·m) | 63.80 (t = 32.22 s) | 42.52 (t = 31.98 s) |
| Required = raw × SF 2.0 (N·m) | 127.60 | 85.04 |
| Available torque (N·m) | 80.0 (usable; 90 rated); speed-derated value at max speed also 80.0 | 80.0 |
| **Torque margin** | **0.627 -> FAIL** | **0.941 -> FAIL** |
| Required power: as coded / dimensionally consistent (W) | 2.26 / 118.5 | 1.16 / 74.0 |
| Available power (W) | 2880 | 2880 |
| Power verdict | PASS (either formula) | PASS |
| Required area rate (m²/s) | 0.0120 | 0.0090 |
| Available rate: configured / static servo-limited (m²/s) | 0.02 / 0.00134 | 0.038 / 0.00124 |
| Rate verdict | PASS vs configured; **FAIL vs static servo limit** | same pattern |
| Required motor speed, full-stroke kinematics / limit (rpm) | 8.5 / 300 | 8.4 / 300 |
| Current: as coded / consistent (A) vs 60 A limit | 0.047 / 2.47 | 0.024 / 1.54 |
| Safety factor | 2.0 | 2.0 |
| **Final verdict (each insert)** | **FAIL (torque)** | **FAIL (torque)** |
| As printed by the original report | FAIL, peak torque NaN | not printed |

Peak-case replication: I rebuilt the peak torque from first principles (pressure distribution, hinge optimisation, linkage transmission) and matched the stored 63.80 N·m to 0.0003 N·m [EXECUTED]. The "dimensionally consistent" power uses the same chain as `evaluate_configuration` (area rate -> stroke rate -> insert lever -> reduction ratio); it is my computation, not a model output.

### 1.4 Why 1.90 vs 0.63 and what is inconsistent [EXECUTED unless noted]
1. **Load case.** The static model applies 101,325 Pa uniformly; the flight model applies the gas pressure over the insert (77 kPa at the root, 5 kPa at the tip at the peak case). Evaluating the static model at the flight's peak pressures gives margin 5.90, so the load alone does not explain the FAIL.
2. **Linkage transmission formula (dominant).** Both models give the same hinge moment (~479 N·m per insert). The static model converts it with horn/lever/η/reduction = 0.01415; the flight model with `_linkage_transmission` = 1/(η·reduction) = 0.1333 for the default right-triangle layout. That 9.4x difference turns margin 1.69 into 0.63. Which is correct needs the real mechanism geometry. [INFERRED]
3. **Available torque.** Static uses rated 90 N·m; flight uses min(rated, usable) = 80 N·m.
4. **Rate limit.** The flight actuator is called with the configured `params["tau"]`, `params["maxRate"]`. The static model's "effective maxRate" (0.00134 m²/s, from lead-screw defaults absent from the preset) is applied only to a trajectory call that does not use it. The flight reaches 0.012 m²/s, 9x the static servo limit.
5. **Units in the flight function [SOURCE].** `angular_speed` is a linear stroke rate (no division by lever, no reduction ratio), so its power and current are dimensionally inconsistent (2.26 W as coded vs 118.5 W consistently); the speed limit is `rad/s × m` and never binds. Only the reported power/current are affected, not the dynamics. I did not change this: it would change reported verdicts, and the right fix depends on mechanism data.
6. **Saturation flags.** The status table's "0.0% rate saturation" uses the area-rate flag; the per-insert section uses the hardware flag, which is True on 42.1% of samples. That flag equals the fraction of samples with torque margin < 1, so it reflects torque throttling, not area-rate limiting.
7. **Consequence for the headline gain.** The flight model throttles the actuator when torque margin < 1, so the reported gain is for an actuator that fails its own torque criterion.

## 2. Flow-separation audit (hypothetical fixed nozzle AR = 100, 6-DOF, unfixed cap)

Per-sample logs: `results/separation_samples_*.csv` (time, ambient/chamber pressure, Pe, Me, Schmucker threshold, over-expanded/separated flags, attached and separated momentum/pressure/friction/total, station Ms/AR/area, cap reference, ratio).

| Quantity | Your report | My reproduction (v2) |
|---|---|---|
| Separated samples | 258 | 221 |
| Separated thrust > attached | 254 | 218 (3 samples have attached thrust 0) |
| Max separated/attached ratio | 2.418 | 2.624 |
| Impulse excess, full burn | +1.89% | +1.69% |
| Burn over-expanded / separated / over-expanded but attached | not given | 52.0% / 35.6% / 16.4% |
| Impulse on separated samples: separated vs attached | not given | 312,854 vs 299,055 N·s (uncapped 340,028) |

**Implementation check [EXECUTED]:** the separation flag equals the documented criterion Pe < (1.88·Me − 1)^−0.64 · Pa on every active sample (0 mismatches); no sample separates without being over-expanded, but 16.4% of burn is over-expanded and attached, so the two are not conflated. The station equation residual is ≤ 2.3e-4; the reconstructed thrust matches the stored thrust exactly.

**Why separated can exceed attached:**
- *Mathematics [SOURCE, documented in the code's own docstring]:* the attached formula's pressure term (Pe − Pa)·Ae is unbounded in deep over-expansion; truncating the bell at the station replaces it with (Ps − Pa)·As at a smaller area.
- *Implementation inconsistency [EXECUTED]:* the legacy `"attached"` cap sets total = min(separated total, attached momentum + pressure) with **no friction subtracted** from the attached side, while the separated total has friction subtracted and the attached-flow reference (`separation off`) does too. The cap binds on 194 samples but still leaves the excess. A friction-consistent reference removes it exactly (excess impulse 0.0 N·s), which is the cap's stated intent ("separated truncation cannot manufacture extra thrust").
- *Not modelled:* shock structure, side loads, asymmetric or transient separation. The treatment is a modelling approximation and is non-conservative in this regime.

**Effect on interpretation.** In the primary cases separation touches 2 samples at liftoff (0.075% of burn); impulse effect +0.0005%; separation off or zero-pressure-thrust changes the 1-DOF gain by < 0.001 percentage points. It does not bias the fixed-vs-adaptive gain. It does bias large-fixed-nozzle controls: under v3, fixed AR = 100 on 6-DOF falls from 1257.8 to 1206.9 km (impulse −17,650 N·s).

## 3. Configuration matrix and separate comparisons

Full matrix: `results/config_matrix.csv`. Tables are kept per configuration; no run is mixed with another.

| | Primary as-configured | Sweep-selected (best of tested candidates, not a proven optimum) |
|---|---|---|
| Source / backends | v2; 1-DOF and 6-DOF | v2; 1-DOF and 6-DOF |
| ARmax / tau / maxRate (configured = used by flight actuator) | 100 / 0.005 s / 0.02 m²/s | 80 / 0.010 s / 0.038 m²/s |
| Static-model effective maxRate | 0.00134 | 0.00124 |
| Dry mass fixed / adaptive (kg) | 60.000 / 65.0115 | 60.000 / 64.2827 |
| Propellant (kg); motor | 275.947; same BATES design | 275.947; same |
| Impulse fixed / adaptive (N·s), 6-DOF | 837,064 / 877,288 | 837,064 / 874,788 |
| Max velocity fixed / adaptive (m/s), 6-DOF | 4257.7 / 4402.0 | 4257.7 / 4406.4 |
| Apogee fixed / adaptive (km) 1-DOF | 1204.7 / 1298.3 | 1204.7 / 1301.5 |
| Apogee fixed / adaptive (km) 6-DOF | 1199.3 / 1292.5 | 1199.3 / 1295.7 |
| Gain (this session) 1-DOF / 6-DOF | +7.77% / +7.77% | +8.03% / +8.03% |
| Gain as reported in your brief | +7.827% | +8.062% |
| ARmax within physical geometry (108.54) | yes | yes |
| Flight torque margin | 0.627 FAIL | 0.941 FAIL |

Fixed apogee is identical across the two configurations on each backend [EXECUTED], so each gain uses a matched fixed baseline. Both configurations fail the same torque criterion with the same ratings. Fields I could not obtain for your reported runs (source file, backend, mass assumptions, actuator mass) are MISSING, not inferred.

Per-configuration tables: `results/comparison_tables_primary.md`, `results/comparison_tables_sweep_selected.md`.

## 4. Limits of absolute apogee

**Atmosphere [SOURCE].** Both backends use USSA-76 tables (421 nodes, 0-1000 km) with pressure and density continued exponentially above 1000 km (not part of USSA-76). The speed of sound is sqrt(1.4·p/ρ), which is a formal definition only below 86 km. Gravity is inverse-square in both. The report's item 6 wording ("valid to ~85-90 km, clamped above") was stale; v3 corrects the text.
**Drag [SOURCE].** One Cd(M) curve (Mach 0-30), continuum drag at all altitudes, no Reynolds or rarefied-gas effects, no experimental data. 1-DOF is vertical; 6-DOF flies 89° inclination, no wind, no Earth rotation.
**Trajectory facts [EXECUTED].** Burnout at 92.1 km (fixed) / 94.2 km (adaptive), Mach ~15.5 / 15.9, dynamic pressure 21 / 16 Pa. 93% of apogee altitude lies above 85 km; 17% (fixed) and 23% (adaptive) above 1000 km. Simulated apogee equals the vacuum-ballistic apogee from the burnout state to within 0.004 km (1-DOF).

**Conclusion 1: absolute trajectory confidence.** The 1,199-1,298 km apogees are reproducible numbers (repeat runs identical; `[UNVERIFIED]` across process history), not physical predictions. Apogee is determined by the burnout state (altitude, speed), so it rests on the ascent drag through the lower atmosphere, the equilibrium-CEA / 1-D isentropic nozzle performance (delivered Isp 309 s vs the 230 s sizing assumption), and the separation/hardware approximations. The above-1000 km extrapolation has essentially no effect on apogee (density ~1e-15 kg/m³). Nothing here is experimentally validated, and passing software checks does not make it physically validated.

**Conclusion 2: relative comparison confidence.** Fixed and adaptive are internally comparable on mass accounting (same grain schedule, hardware mass included), atmosphere, drag and backend. The gain amplifies a 3.4% burnout-speed gain into +7.8% apogee. Unresolved items that could bias it (direction not quantified except where measured):
- *Actuator rate and torque assumptions.* Capping the rate at the static model's servo limit (0.00134 m²/s) cuts the 1-DOF gain from +7.77% to +5.35% [EXECUTED diagnostic, not a corrected result]. The flight actuator also fails its torque margin.
- *Linkage transmission formula* (9.4x apart) feeds the torque throttling.
- *Large-fixed-nozzle controls* were inflated by the separation cap (corrected in v3; section 5).
- Unmeasured: Cd(M) accuracy, CEA/isentropic nozzle assumptions, the mass of hardware beyond the modelled allowance.
No uncertainty percentages are claimed.

## 5. Changes made (v3) and before/after

Only `nozzle_sim_21_v3.py` changed (diff: `changes_v2_to_v3.diff`; vs your original: `changes_original_to_v3.diff`):
1. Report item 10 reads the correct key, prints per-insert verdicts, and reports NaN/missing as UNVERIFIED (never PASS).
2. The status-table actuator line now states the flight verdict and labels the static model as a different case; it becomes WARN when the flight model fails.
3. New `separationThrustCap="attached_net"` (the default in v3) caps at net attached thrust including friction; `"attached"` restores the legacy cap.
4. Stale text only: the 1-DOF docstring and report item 6 wording.
Not changed: control law, thermochemistry, motor, mass depletion, actuator ratings, aerodynamics, separation equations, atmosphere.

| Same configuration, v2 -> v3 | Fixed apogee (km) | Adaptive apogee (km) | Impulse fixed / adaptive (N·s) |
|---|---|---|---|
| Primary 6-DOF | 1199.33 -> 1199.38 | 1292.54 -> 1292.58 | 837,064 -> 837,060 / 877,288 -> 877,284 |
| Primary 1-DOF | 1204.73 -> 1204.72 | 1298.34 -> 1298.34 | 837,067 -> 837,063 / 877,191 -> 877,186 |
| Hypothetical fixed AR 100, 6-DOF | 1257.82 -> 1206.94 | (degenerate, not a comparison) | 816,767 -> 799,117 |

The primary-case changes (≤ 0.05 km) are within the ~0.09 km differences I saw between repeated 6-DOF evaluations, so no sign is claimed. After v3, no separated sample exceeds the attached thrust (max ratio 1.0). The existing validation suite (`run_validation_checks`, 50 checks) passes on the v3 results (it passed on v2 and baseline too, so it does not test any of the issues above).

**Correction to my previous message.** Experiment C controls were run with the legacy cap. Under v3 (1-DOF) the fixed controls are: AR 100 = 1213.2 km, mechanical max AR 108.54 = 1179.0 km (v2 gave 1264.1 / 1236.0 km). The adaptive gain over the best fixed control is therefore +85.1 km (+7.02%), not +34 km (+2.7%) as I said before.

## 6. Files

Inspected: `nozzle_sim_21_original.py` (your upload), `actuator_feasibility.py` (your upload), `nozzle_sim_21_v2.py`, saved result files and logs from this session (`logs/report_v2_before.log`, `logs/report_v3_after.log`). I did not have your original report, logs or sweep outputs.
Changed: `nozzle_sim_21_v3.py` only (new file). Original, v2 and your actuator module are untouched.
Produced: audit scripts (`scripts/`), per-sample separation logs, config matrix, consolidated actuator table, apogee-limits audit, diagnostics (`results/`).
