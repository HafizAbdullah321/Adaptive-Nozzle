> **CORRECTION (added after the v8 analyses):** (1) the inward tip loading described in section 6 is an artifact of the flight actuator's frozen-gamma gas model; (2) with the CEA-consistent gas model the peak hinge moment is 598.1 N.m (not 478.5), so the torque margin is about 0.50 (not 0.627); (3) the loads quoted in section 5 (3,592 N, 478.5 N.m, 2,540 N, 1,051 N) are on the code's frozen-gamma basis. Details: `../v8_mechanical_analyses/MECHANICAL_ANALYSES_COMPLETED.md`.

# Mechanical feasibility and actuator-consistency audit

Scope: `nozzle_sim_21_v4.py` (line numbers) and your unmodified `actuator_feasibility.py` (lines ~). Primary configuration, 6-DOF run (`cmp4_base_6dof.pkl`). The control law, motor, thrust model and actuator ratings were not changed. Originals are preserved in `original_outputs_preserved/`. The only code change is the separate `nozzle_sim_21_v5.py` (reporting guard, 214 changed lines, `v4_to_v5.diff`). Labels: **[EXECUTED]** measured here, **[SOURCE]** read from code, **[GENERAL]** engineering knowledge I did not verify here, **[MISSING]** no input in the model.

## 0. Verdict
The code demonstrates **computational screening only, not mechanical feasibility.** The report's PASS and FAIL come from two different feasibility definitions, not from stale data. The NaN is a display bug, not a physical result. Under the flight model the actuator **fails** its torque criterion (margin 0.627, all three inserts). Whether the inserts can follow the schedule depends on a drivetrain that the model never specifies. Hinge geometry, seals, thermal protection, structure and qualification have no real calculation behind them.

## 1. Where each quantity is calculated or reported
| Quantity | Implementation | Notes |
|---|---|---|
| Insert position, exit-area change | `compute_three_insert_geometry` (683) | radial-sliding approximation, 15 deg half angle, 3 identical 120 deg panels; stroke 0.3768 m for AR 15.13 -> 100 |
| Static torque, margin, power, rate | `compute_adaptive_hardware_model` (723) | called once at `compare_nozzles` start (5354); feeds the status-table PASS |
| Structural / thermal screening | `evaluate_adaptive_hardware_constraints` (808) | **no call site (dead code)** |
| Flight torque, power, current, speed, rate | `apply_actuator_dynamics_with_mechanism` (actuator_feasibility ~177-287), called inside the Picard loop (5429) | feeds section 10 |
| Pressure load, hinge moment, force | `distributed_pressure_load` (~288), `optimize_hinge_linkage` (~114) | |
| Linkage transmission | `_linkage_transmission` (~67) | |
| Torque available / speed derating | `_available_torque` (~340) | used by `evaluate_configuration`, not by the flight model |
| Configuration PASS/FAIL | `evaluate_configuration` (~372), `evaluate_mechanism_design` | not called by the standard report |
| Seal geometry | seal width, overlap, liner | mass only; **no leakage calculation** |
| Report | status table (v4 ~9698), section 10 (v4 ~10364) | v5: `evaluate_actuator_verdict`, `print_actuator_validation`, `actuator_status_row` |

## 2. The conflicting PASS and FAIL [EXECUTED + SOURCE]
Execution order in one run: static model once (5354) -> flight actuator every Picard pass (5429) -> results assembled (5667) -> report prints both. Same run, same moment: neither is stale.
| | Section 10: FAIL, torque NaN | Status table: PASS, margin 1.90 |
|---|---|---|
| Model | flight actuator, time-resolved | static screening |
| Load | gas pressure over the insert, peak 77.1 kPa root, 5.0 kPa tip at t = 32.2 s | uniform 101,325 Pa over the full stroke |
| Torque conversion | 1/(eta x reduction) = 0.1333 | horn/lever/(eta x reduction) = 0.01415 |
| Capacity | min(rated 90, usable 80) = 80 N.m | rated 90 N.m |
| Torque (raw) | 63.80 N.m (peak) | 23.63 N.m |
| Margin with SF 2 | **0.627** | **1.904** |
| Rate | configured maxRate 0.02 m2/s, torque-throttled | servo-limited 0.001339 m2/s (not applied to the flight) |
Cause classification: **different feasibility definitions and parameter sets** (load case, linkage formula, capacity, rate); **inconsistent units** in the flight power/speed/rate formulas; **missing-key display bug** for the NaN. Not invalid arithmetic in the torque itself: I rebuilt the peak torque from first principles and matched the stored 63.801 N.m to 0.0007 N.m. A third formula, `evaluate_configuration`, gives margin 1.693 (PASS) while its own `physicalValidationStatus` is NOT_READY. The 9.4x gap between the two transmission factors is exactly lever/horn = 0.1062; the static load is 3.5x the flight gas load, so the effects partly cancel.

## 3. The NaN [EXECUTED]
**First non-finite operation:** `_peak = float(np.max(...)) if ... else float("nan")` (original line 10226): an explicit NaN sentinel, reached because line 10217 reads `flightActuator["actuatorInsertTorqueNm"]`. That dict stores the array as `insertTorqueNm`; `actuatorInsertTorqueNm` exists only in the dataset (written at 5456). The `.get(..., [])` default returned an empty array. The data exist (677 x 3, identical columns, peak 63.80 N.m). The report also used one shared flag for all three inserts and `.get(..., False)` turned a missing flag into FAIL.
**Appropriate response:** report code bug -> corrected, and missing or non-finite data must be reported UNVERIFIED (never zero, never PASS). v5 does this.
**Does the flight function itself generate NaN?** No. Degenerate inputs [EXECUTED]:
| Input | Result |
|---|---|
| NaN chamber or ambient pressure | NaN torque; flags silently become False (FAIL) |
| ARmax = AR0, maxRate = 0, chamber pressure 0 or negative, ambient >> chamber | torque 0, `torqueValidation = True`: **vacuous PASS** |
| all `actuator*` ratings removed | identical result: silently replaced by built-in defaults |
The vacuous-PASS and silent-default cases are guarded in v5 and tested.

## 4. Can all three inserts follow the schedule? [EXECUTED]
- **Travel:** yes by construction (0 to 0.3768 m, clipped; the nozzle sits at ARmax for 50.0% of the burn). Three panels' lateral area equals the frustum area exactly, and the exit-area change equals the sum of three 120 deg sectors exactly.
- **Simultaneity:** the schedule is identical for the three inserts by construction, with equal loads. Real mismatch, backlash and unequal loads are not modelled.
- **Area-rate to stroke-rate conversion is wrong in the code:** it uses panel area/stroke, but the exit area changes at dA/ds = 2 pi r sin(alpha). Code factor over true: 4.03 (AR 20) down to 2.75 (AR 100). Peak demand is 0.01186 m2/s of exit area = **64.8 mm/s per insert** (the code's conversion would give 16.8 mm/s).
- **Capability depends on an undefined drivetrain:**
| Drivetrain assumption | Required motor speed | Verdict |
|---|---|---|
| Static model lead screw (5 mm/rev, 300 rpm, eta 0.75, reduction 10: **defaults not in the preset**) | 10,372 rpm; demand is 34.6x the 1.875 mm/s capability | FAIL |
| `evaluate_configuration` rotary lever (lever = half stroke, reduction 10) | 32.9 rpm vs 300 (margin 9.1) | PASS |
| Flight code limit (rad/s x m2/m) | 22.4 "m2/s" against 0.02 | never binds (units) |
The mechanism is labelled "radial sliding" but is loaded as a "hinge" with a lever, and the static and rotary kinematics contradict each other. **Whether the schedule is achievable cannot be decided from this model.** Power is not the binding item: 2.26 W as coded, 43.9 W static, about 158 W per insert (473 W for three) with consistent rotary kinematics, against a 2,880 W allowance whose scope (per servo or total) is not defined.

## 5. Verified actuator calculation path (peak case, t = 32.22 s, AR 100)
pressure load: root 77.1 kPa, tip 5.0 kPa above ambient (linear) over a 0.3768 m x 0.23 m panel -> resultant force **3,592 N** per insert -> hinge moment **478.5 N.m** (hinge at the root) -> link force 2,540 N (M/lever, lever 0.188 m) -> hinge-pin reaction 1,051 N (collinear-normal statics, my derivation under the model assumptions) -> actuator torque = 478.5 x 0.1333 = **63.80 N.m** -> x safety factor 2 = 127.6 vs 80 usable -> margin **0.627**.
Hinge position matters: the optimiser always selects offset 0 (the most favourable candidate; it does **not** vary in time, which I checked after suspecting it might). Fixed hinges at 0.1 / 0.2 / 0.3 / 0.35 of full stroke give peak torque 81.9 / 99.9 / 118.0 / 127.1 N.m (margins 0.49 / 0.40 / 0.34 / 0.31). The 0.627 FAIL is therefore the best case among the candidate hinge positions.
The transmission ratio is 0.1333 independent of horn radius, lever and link (checked over 16 combinations), so the "linkage geometry" has no effect: it equals 1/(eta x reduction) by construction of the default right-triangle layout.
The flight actuator computes root/tip pressure with a frozen gamma of 1.2, giving 0.64-0.84x (median 0.75) the CEA-based exit pressure the thrust model uses.

## 6. What the model cannot show (missing calculations and inputs)
| Area | What the code does | What is missing |
|---|---|---|
| Pressure and side loads | linear root-to-tip gas minus ambient, equal on three inserts; negative values clipped to zero | asymmetric/transient separation loads, shock loads, unequal insert loads. [CORRECTED, see v8_mechanical_analyses] Under the flight actuator's own frozen-gamma gas model the tip appears below ambient for 50.5% of the deployed time (down to -10.5 kPa), but that is an artifact of its pressure model: with the CEA-consistent gas state used by the thrust model the tip is never below ambient while deployed. The clipping of negative loads in the code remains unguarded, so a vacuous zero-torque PASS is still possible |
| Hinge and linkage | one assumed lever, default right-triangle transmission | measured pivots, link length, transmission angles, joint loads, backlash, drivetrain (lead/gear), mechanism type (sliding vs hinged) |
| Seals and leakage | 3 mm seal width and 2 mm overlap used only for mass | clearances, gap geometry, hot-gas ingestion, seal materials and loads |
| Thermal | assumed wall temperature 1,200 K compared with an assumed allowable 1,600 K (margin 1.33: two inputs, no heat transfer). The inserts are deployed from t = 0.4 s, i.e. 52.9 s of the 53.5 s burn | model gas-side adiabatic-wall (recovery) temperature is **3,640-3,700 K** (stagnation 3,867 K, recovery factor 0.9); heat flux, wall temperature, TPS/liner design, ablation, soak. The default density (2,700 kg/m3) is typical of aluminium alloys [GENERAL], whose temperature limit is far below the 1,600 K default |
| Structure | screening stress p x L/t = 31.8 MPa vs an assumed 180 MPa (dead code) | the formula is not a plate/beam model; bending scaling 0.75 p (L/t)^2 gives 235x larger for the same defaults. Actual material, thickness, stiffeners, stiffness, vibration, fatigue and dynamic loads are absent |
| Actuator response and failure | first-order lag, torque throttle, identical servos | stall, jamming, loss of one servo (asymmetry), rate against real drivetrain, thermal derating, back-driving by pressure |
| Qualification | none | any test: structural, thermal, seal, actuator life, vibration |
If `evaluate_adaptive_hardware_constraints` were wired in it would report all PASS (structural 5.66, torque 1.90, power 65.6, thermal 1.33), each tagged "SCREENING_ASSUMPTION". That is a software tick against assumed numbers, not evidence.

## 7. Computational feasibility versus demonstrated hardware feasibility
Computational: geometry identities hold, travel is respected, and a torque, power and rate bookkeeping runs and gives FAIL on torque. Demonstrated hardware feasibility would need measured geometry, a defined drivetrain, loads for asymmetric and transient cases, a thermal and structural analysis with real materials and test evidence. None exist here. Nominal servo ratings (90 / 80 N.m, 300 rpm, 2,880 W) are inputs, not proof of flight suitability, and I have not invented any hardware values.

## 8. Correction plan (prioritised) and tests
| # | Change | Source | Expected effect | Test |
|---|---|---|---|---|
| 1 | Strict verdict: UNVERIFIED on missing/non-finite/zero-load, FAIL if the schedule is not followed, hardware qualification always NOT_DEMONSTRATED. **Done in v5** | `evaluate_actuator_verdict`, `print_actuator_validation`, `actuator_status_row` | report cannot claim PASS on bad inputs | 26 tests pass (test_actuator_report_guard.py) |
| 2 | Fix the area-to-stroke conversion to dA/ds = 2 pi r sin(alpha) and the power/speed units | `apply_actuator_dynamics_with_mechanism`, `compute_adaptive_hardware_model` | rate and speed demands 2.7-4x larger; power about 158 W per insert | xfail test `test_area_to_stroke_conversion...` becomes a pass |
| 3 | One torque model for static and flight (one load case, one transmission) | `_linkage_transmission`, `compute_adaptive_hardware_model` | removes the 1.90 vs 0.63 contradiction | `test_static_and_flight_torque_margins_agree...` |
| 4 | Treat negative pressure explicitly (signed loads, load-reversal flag) | `optimize_hinge_linkage`, `distributed_pressure_load` | inward and vacuous-zero cases visible | `test_inward_only_load_is_not_silently_zero` |
| 5 | Use the same gas model as the thrust model for insert pressure | flight actuator | removes the 25% pressure gap | new test: tip pressure within 1% of CEA exit pressure |
| 6 | Require explicit drivetrain, hinge geometry, hinge position and mass inputs; fail loudly if defaulted | preset, `compute_adaptive_hardware_model` | removes silent defaults | missing-input test |
| 7 | Replace the thermal and structural screening with real analyses (and call or delete the dead function) | `evaluate_adaptive_hardware_constraints` | honest thermal and structural status | needs material data |
| 8 | Hardware qualification plan (tests, seal and TPS design) | outside the code | the only route to "feasible" | n/a |
Items 2-5 change results (rate limits, margins); I did not apply them, because they change dynamics or require your design decision, and I did not tune anything to obtain a PASS.

## 9. Files, limits and corrections
Files (this folder): this report, `nozzle_sim_21_v5.py`, `v4_to_v5.diff`, `test_actuator_report_guard.py` (26 pass, 4 documented defects as strict xfail), `test_results_v5.txt`, `actuator_path_audit.json`, `nan_probe.json`, `deployed_pressure_sign.json`, `report_v5_actuator_sections.log`, and `original_outputs_preserved/` (original-style report log with the NaN and the PASS, unmodified `actuator_feasibility.py`).
Limits: one configuration and one run; statics are my derivation under the model's own assumptions; the drivetrain defaults used for the lead-screw case are the code's, not yours; the 6-DOF report run needed about 5 minutes.
Corrections to earlier messages: the hinge is not re-optimised into different positions over time (it is always offset 0); the area-to-stroke error is 2.75-4.0x (not up to 6x); consistent-kinematics power is 158 W per insert (earlier estimate 118 W used the code's conversion).
