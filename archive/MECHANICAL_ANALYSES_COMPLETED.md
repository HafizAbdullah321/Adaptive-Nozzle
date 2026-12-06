# Mechanical analyses completed (screening level)

Basis: primary adaptive run (ARmax 100, tau 0.005 s, 5.011 kg hardware), `nozzle_sim_21_v4.py` physics, unmodified `actuator_feasibility.py`. Results: `mech_analyses_AtoC.json`, `mech_thermal_seal_response.json`, `mech_failure_modes.json`.
**What this is and is not.** These are screening calculations driven by the model's own gas state, loads and geometry. Where the model has no input (materials, thickness, friction, link length, gap, drivetrain) I swept it over a stated range and report the **requirement**; none of that is your hardware, and materials values marked [GENERAL] are generic handbook-order numbers I did not verify here. None of this is hardware qualification.

## 0. Corrections to my earlier audit (MECHANICAL_FEASIBILITY_AUDIT.md)
1. **Inward tip loading was an artifact of the flight actuator's frozen-gamma (1.2) gas model.** With the CEA-consistent gas state that the thrust model uses, the tip pressure is never below ambient while the inserts are deployed (minimum +0.10 kPa, no sign changes). The "50.5% of deployed time inward, down to -10.5 kPa" statement is withdrawn.
2. **Loads are about 25% higher with the consistent gas model:** peak hinge moment 598.1 N.m (not 478.5), force 4,473 N per insert (not 3,606), link force 3,175 N, pin reaction 1,281 N. Holding everything else, the torque margin falls from 0.627 to about **0.50**.
3. The inserts are "deployed" (AR > 1.01 x AR0) from t = 0.4 s, but the extension grows slowly: AR 16.9 at 2 s, 28 at 15 s, 100 by about 30 s. Exposure times below are station-based, not material-point histories.

## 1. Pressure loads, inertial and side loads [EXECUTED]
| Quantity | Value |
|---|---|
| Peak root / tip pressure above ambient (CEA gas) | 97.3 / 12.5 kPa |
| Peak force, hinge moment per insert | 4,473 N, 598 N.m (t = 31.5 s) |
| Peak load rate | 6,535 N/s |
| Inertial load per panel at peak 14.3 g | 41 N (0.9% of the pressure force: negligible) |
| One insert stuck retracted, two deployed: net lateral force | **4.3 kN peak at t = 30.2 s**, 2.8 g lateral on a 155 kg vehicle; ratio to axial thrust about 0.2-0.3; needs the nozzle-to-CG arm (not in the model) |
| Margin if one insert carries 1.25 / 1.5 / 2x the load | 0.50 / 0.42 / 0.31 (frozen-gamma basis) |
Not modelled in the simulation: this lateral force, unequal insert loads, transient or asymmetric separation loads.

## 2. Hinge, linkage and drivetrain requirements
- **Hinge-type mechanism:** actuator torque = M x g / (eta x reduction), g = (horn/lever) x (sin phi_a / sin phi_i). Margin 1 needs **g <= 0.63** (frozen basis; **0.50** with consistent loads). Margin vs g: 0.05 -> 12.5, 0.106 (static model) -> 5.9, 0.5 -> 1.25, 1.0 (flight model's implicit value) -> 0.63, 2.0 -> 0.31. The PASS/FAIL difference is exactly this unspecified geometry factor.
- **Sliding-type mechanism (what the geometry labels it):** the pressure load (4,473 N per insert) is perpendicular to travel and goes into guides; the actuator only overcomes friction. Actuation force 224 N (mu 0.05) to 4,473 N (mu 1.0); mechanical power 15-290 W per insert at the 64.8 mm/s peak stroke rate. Servo speed (300 rpm assumed rating) needs a direct-drive lead of at least **13.0 mm/rev**; leads of 20 mm/rev give 3.8-10 kN capacity at the safety factor. So under a sliding design the assumed servo ratings are not the limit; guides, friction, structure and heat are.
- **Pin and link sizing requirements (SF 2, generic allowables):** pin diameter >= 1.8-3.7 mm (double shear, 400-100 MPa); round link >= 4.8-12.4 mm (Euler buckling, E 70-200 GPa, length 0.1-0.4 m). Quasi-static hinge and link loads are modest.
The model's hinge-moment kinetics and sliding geometry describe different mechanisms; the model cannot decide which is real.

## 3. Structure and vibration [EXECUTED, handbook plate coefficients (GENERAL)]
Panel 0.377 x 0.232 m (a/b = 1.62), uniform peak load 97.3 kPa (conservative: the real load tapers to 12 kPa at the tip, which would cut the required thickness by roughly a quarter).
| Allowable stress | Required thickness, simply supported / clamped |
|---|---|
| 100 / 200 / 400 MPa | 5.2 / 3.7 / 2.6 mm; 5.0 / 3.5 / 2.5 mm |
The model's panel-mass allowance corresponds to **1.23 mm** of aluminium-class plate: at that thickness bending stress is about 1.9 GPa and deflection about 210 mm, so an unstiffened panel of that mass cannot carry the load (stiffeners and ribs are not in the model). Meeting bending alone (no stiffener, no thermal protection) adds **1.0-2.8 kg** of aluminium-class panel mass. At the measured sensitivity (about 25 km of adaptive apogee per kg) the adaptive gain over the fixed baseline falls from +93.6 km (+7.8%) to roughly **+69 / +49 / +22 km (+5.7% / +4.1% / +1.8%)** for the three allowables.
Plate fundamental frequency 75-313 Hz (aluminium-class, 1.2-5 mm; steel-class 74-308 Hz). Ignition pressure rise peaks at 1,090 bar/s (t = 0). **No vibration spectrum or combustion-instability model exists**, so resonance and fatigue cannot be assessed.

## 4. Thermal [EXECUTED; Dittus-Boelter screening, typically +-30-50%]
Model gas state with CEA exit-state transport properties. Over about 53 s of deployment:
| Station | h (W/m2K) peak / median | Recovery T (K) | Peak cold-wall heat flux | Heat load, cold wall |
|---|---|---|---|---|
| root | 3,585 / 2,968 | 3,661 (code recovery 0.9); 3,363 (Pr^1/3) | 12.2 MW/m2 | 541 MJ/m2 |
| mid | 3,450 / 834 | 3,635; 3,347 | 11.7 MW/m2 | 300 MJ/m2 |
| tip | 3,365 / 347 | 3,607; 3,347 | 11.4 MW/m2 | 215 MJ/m2 |
- **Uncooled thin metal cannot survive.** Time to reach the limit (aluminium-class ~900 K, steel-class ~1,500 K [GENERAL]) at the mid station: 0.15 / 0.35 / 0.55 s for 1.2 / 3 / 5 mm aluminium; 0.5 / 0.95 / 1.05 s for steel. The conclusion holds across the +-50% uncertainty.
- **Non-ablating insulator (generic rho 1700, cp 1500, k 0.4):** back face 1,727 K at 5 mm, 405 K at 10 mm (17 kg/m2).
- **Ablative requirement:** the model's liner allowance is 2.23 kg = 8.3 kg/m2 (4.9 mm at rho 1700). Heat load to a 1,500 K surface at the mid station is 193 MJ/m2, so 12.9 / 19.3 / 38.7 kg/m2 would have to ablate for an effective heat of ablation of 15 / 10 / 5 MJ/kg [GENERAL range]. The allowance covers only 64% / 43% / 21% of that, and more is needed at the root. Surface recession would also drift the area ratio (not modelled).
No heat-transfer model, material or thermal protection exists in the simulation; the 1,200 K wall and 1,600 K limit "margin 1.33" compared two assumed numbers.

## 5. Seals and leakage [EXECUTED; Cd 0.6 assumed [GENERAL]]
Seam length 2.26 m (six edges at full stroke). For a uniform gap of 1 mm the outward leakage peaks at **0.064 kg/s = 1.2% of the motor mass flow** (t = 26.9 s). Gap needed for a leak of 0.1% of mass flow: **0.08 mm**; for 1%: **0.82 mm**. The seams see gas at 1,630-2,160 K static (recovery 3,350-3,660 K). The model has only a 3 mm seal width and 2 mm overlap, used for mass. Inward air ingress does not occur while deployed (consistent gas model). Gap tolerances, thermal growth, seal materials and hot-gas ingestion heating are not available.

## 6. Actuator response and failure modes [EXECUTED]
- **Response:** the first-order lag (tau 0.005 s) has a 32 Hz bandwidth; 99% of the commanded-area power is below 0.5 Hz; tracking error at most 3.6e-5 of the range. Lag is not limiting. The 42% hardware-rate-saturated flag reflects torque throttling, not a tracking error. Under the static model's servo rate cap the gain falls to +5.3% (earlier run).
- **Failure consequences (1-DOF, same thrust/pressure loop, vs replay of the adaptive schedule, apogee 1,298.3 km):**
| Failure | Apogee | Loss |
|---|---|---|
| all actuators freeze at 2 s (AR 16.9) | 1,105.1 km | -193 km (-14.9%) |
| freeze at 5 s (AR 17.8) | 1,113.5 km | -185 km (-14.2%) |
| freeze at 15 s (AR 28.0) | 1,176.7 km | -122 km (-9.4%) |
| freeze at 30 s or later (AR 100 reached) | 1,298.3 km | none |
| one insert stuck retracted (area-only) | 1,271.9 km | -26 km (-2.0%) |
| two inserts stuck retracted (area-only) | 1,221.1 km | -77 km (-5.9%) |
| no insert deploys | 1,088.3 km | -210 km (-16.2%) |
The stuck-insert cases omit the 4.3 kN side force, attitude response and possible structural overload: the real consequence is likely worse than these apogee numbers.

## 7. What changes in the feasibility conclusion
- **Torque:** FAIL stays, and is worse with consistent loads (margin about 0.50). Feasible only if the mechanism's effective geometry factor is <= 0.5-0.63 or a sliding design with friction-limited loads is chosen.
- **Rate:** achievable under a sliding screw with lead >= 13 mm/rev; not under the code's lead-screw defaults.
- **Structure:** bending alone needs 1.0-2.8 kg more than the allowance, cutting the adaptive gain to about +2% to +6%; stiffeners and thermal protection add more.
- **Thermal:** the 2.23 kg liner allowance covers 21-64% of a generic ablation requirement; uncooled metal fails in about a second.
- **Seals:** the leakage requirement is a gap of about 0.08 mm per 0.1% of flow, with no seal design.
- **Failure modes:** an early actuator failure costs 9-15% of apogee; one stuck insert creates a lateral force of about 4.3 kN not modelled.
Overall: the adaptive nozzle's mass penalty is likely to grow beyond the 5.011 kg assumed, which weakens the case for it further. The hardware items remaining (measured geometry, drivetrain, materials, thermal protection design, seals, test data, vibration spectrum, CG location) cannot be completed from the simulation; they require the design and tests listed in section 7 of the earlier audit.

## 8. Limits
Single configuration and run. Heat transfer is a correlation, not a boundary-layer solution; materials are generic; plate loading is uniform and conservative; failure cases are area-only; the mechanism type is unresolved. The earlier audit file has not been rewritten: this document supersedes the statements corrected in section 0.
