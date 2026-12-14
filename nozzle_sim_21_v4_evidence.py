"""
nozzle_sim.py

Sea-level-launch, 75-km-target revision of the adaptive-nozzle vs.
fixed-nozzle RocketPy comparison.

=== WHAT CHANGED vs. the prior Karman-line revision, AND WHY ===

1. GOVERNING LAW -- IDEAL ISENTROPIC (PERFECT-EXPANSION) TARGETING.
   The adaptive nozzle no longer chases a fitted density-ratio curve. Instead
   it continuously targets perfect expansion (Pe = Pa) at every timestep:

       M_ideal(t) solves Pc(t)/Pa(t) = isentropic_pressure_ratio(M_ideal, gamma)
       A_ideal(t) = At * area_mach_relation(M_ideal(t), gamma)

   `calculate_pe_pa_target_area` computes A_ideal(t) directly from the
   current chamber and ambient pressures -- there is no free exponent to fit
   or tune. The theoretical A_ideal(t) is then clamped into the nozzle's
   mechanical envelope, [Ae0, Amax] (expansion only: Amin = Ae0 = AR0*At), before being handed to the actuator
   dynamics. The old `n`-parameterized law has been removed entirely; `n` no
   longer appears anywhere in this file (params dict, sweep, or ML surrogate).

2. LAUNCH SITE: sea level. `elevation = 0.0 m` (RocketPy Environment default
   sea-level pressure, verified below to equal 101,325 Pa), so the full
   pressure drop from 101,325 Pa down to upper-stratosphere pressures is
   modeled, not a truncated 10 km-AGL slice.

3. TARGET ALTITUDE: ~75,000 m (`MISSION_MIN_ALTITUDE_M`), mirroring a
   real-world first-stage/booster separation altitude, NOT the 100 km Karman
   line. The airframe WAS resized for this revision (dry mass, impulse, burn
   time, and the fin/CG bookkeeping constants that keep RocketPy's 6-DOF
   model aerodynamically well-posed) specifically so it carries enough
   energy to climb deep into the upper stratosphere from sea level without
   destabilizing or stalling the RocketPy integrator.

   IMPORTANT, HONESTLY REPORTED CAVEAT: even with AR0 chosen to be close to
   sea-level-optimal, the nozzle is still fixed geometry (or actuator-lagged)
   through a burn that spans a huge pressure range, so *some* off-design
   pressure-thrust penalty is unavoidable and is still physically accounted
   for in the two-pass/Picard-coupled thrust (the only thrust this file ever
   actually flies). This file reports whatever apogee that produces rather
   than hiding the penalty behind a naive, uncorrected thrust curve.
   Earlier scaling attempts pushed for the full 100 km Karman line and for
   the full 75 km target and repeatedly triggered a RocketPy integrator
   stiffness/hang once the propellant fraction, fin size, and CG shift grew
   past a fairly narrow, empirically-discovered envelope (see Section 3
   below and `MISSION_MIN_ALTITUDE_M` usage). Rather than force, rescale, or
   fake a 75 km result, this file reports the real, validated apogee and
   says so -- exactly as it did in the Karman-line revision.

4. BOTH NOZZLES START FROM THE SAME SEA-LEVEL-OPTIMIZED GEOMETRY, AND THE
   ADAPTIVE NOZZLE CAN ONLY EXPAND (ARmin = AR0).
       AR_fixed(t)      = AR0                     for the entire burn
       AR_adaptive(0)   = AR0 (Ae0 = AR0*At), then
       Ae_target(t)     = clip(A_ideal(t), AR0*At, ARmax*At)
   A mechanically extending bell cannot retract below its launch area, so the
   lower bound of the envelope IS the launch area. There is no separate ARmin
   parameter and no hard-coded floor anywhere in this file.
   AR0 = None ("auto") is resolved once by `derive_sea_level_optimal_AR0`
   (perfect expansion at P0 and the plateau chamber pressure; 6.479 for the
   preset) and is LOCKED: it is not swept and not sampled by the ML
   surrogate. Sweeps vary only ARmax / tau / maxRate, so every adaptive
   candidate is compared against the exact same fixed-nozzle baseline.

   REVISION NOTES (v8): expansion-only clamp (ARmin = AR0), AR0 locked in the
   sweep and ML surrogate, deterministic/strict numerics (see below), and
   report text downgraded to "simulation estimate" language.
     * Numerics: RocketPy rtol/atol 1e-6 (was 1e-3), max_time_step (0.1, 0.05),
       1-DOF RK45 rtol/atol 1e-8 with max_step 0.05, thrust grid 0.1 s (was
       0.4 s). Picard breaks ONLY when the relative residuals of BOTH thrust and
       ambient pressure are < 1e-4, for the fixed AND the adaptive loop. The
       only random code (ML sampler) is seeded. Re-running any case on the same
       backend is bit-identical; the old "reproducibility failure" was the
       sweep (1-DOF) being compared with a RocketPy 6-DOF re-run.
     * The exit at ARmax must fit inside the airframe (<= 0.95 x diameter).

   REVISION NOTES (v21): FINAL CLEANUP PASS. ONE numerical change to the 6-DOF result, a bug fix: RocketPy's gravity was frozen at its 80 km
   value above 80 km (RP_FULL_RANGE_GRAVITY=True now gives it the documented inverse-square model; False reproduces v19/v20). Otherwise no physical
   model was changed. Fixes: (0) gravity parity above; (1) burn-window mean thrust was an
   arithmetic sample mean on a non-uniform grid (-11..12% vs I/T), now I/T; (2) pressure diagnostics now exclude the engine-inactive t=0 sample
   (its Pe = 0 is an engine-off clamp; v20's time-weighted log10(Pe/Pa) had absorbed a -300 from it) and report relative mismatch only where
   Pa >= P_min; (3) constraint percentages carry explicit denominators (time vs samples: 44.0% vs 53.8% at ARmax); (4) A/B/C now runs on the
   same backend with equal vehicle mass; (5) added hardware-mass accounting, separation audit, backend burnout-state attribution, labelled
   SIZING_ASSUMPTION / SIMULATED_DELIVERED_IMPULSE, transition detail.

   REVISION NOTES (v20): SCIENTIFIC / NUMERICAL / REPORTING AUDIT. No underlying physical model was intentionally changed (motor,
   CEA thermochemistry, nozzle equations, controller, actuator, atmosphere, aero, friction, separation, Picard loop, presets).
     * BUG FIXES: skirt_mass_kg, export_burn_phase_csv and export_full_flight_csv were called but never defined (NameError aborted the run at
       report item 22; CSV export silently skipped). Regional velocity/acceleration were np.interp'd from a coarse whole-flight grid.
     * METRICS/REPORTING: regional F_bar = I/dt from the same mask; Pe/Pa no longer clipped; relative mismatch uses a documented reporting floor;
       impulse reconciliation (sizing vs simulated vs delivered); AR hierarchy; active-constraint taxonomy; 75 km = checkpoint; apogee in Mm.

   REVISION NOTES (v19): ARmax HANDLING / REPORTING ONLY (no physics, control-law, actuator, trajectory, Picard,
   motor, atmosphere, aero, friction, separation or numerical change; no preset value changed except the
   EXPANSION_TEST_PRESET ARmax cap noted below).
     * The existing 0.95 x diameter exit rule is exposed as `physical_ARmax_from_geometry(params)` =
       (pi/4)(0.95 D)^2 / At. compare_nozzles still rejects any configured ARmax above it (same ValueError).
     * compare_nozzles now reports, side by side, `ideal_required_AR` (unclamped isentropic AR for Pe = Pa on the
       converged Pa(t), Pc(t)), the governing law's unclamped command, `physical_ARmax`, the configured ARmax and
       `actual_AR` (result["areaRatioLimits"], dataset adaptiveIdealRequiredAreaRatio / adaptiveLawCommandAreaRatio /
       adaptiveHardwareLimited / adaptiveGeometryLimited). Wherever the command exceeds ARmax the run is flagged
       HARDWARE LIMITED (Pe = Pa NOT achieved there); wherever ideal_required_AR exceeds physical_ARmax it is flagged
       GEOMETRY LIMITED (no ARmax that fits the airframe could reach Pe = Pa). The clamp itself is unchanged.
     * Validation: 4 new checks (ARmax <= physical_ARmax; actual_AR <= ARmax and <= physical_ARmax; finite ideal
       AR; limit flags consistent with the data and the clamped target sitting on the ceiling).
     * parameter_sweep skips (and records as 'geometryInfeasible') ARmax candidates above physical_ARmax; the ML
       sampler caps PARAM_RANGES["ARmax"] at physical_ARmax (effective_param_ranges). EXPANSION_TEST_PRESET's
       ARmax=60 could never fit its 0.12 m airframe (physical_ARmax ~ 12.0) and is capped to that value.

   REVISION NOTES (v18): REMOVE TWO ARTIFICIAL RESTRICTIONS ON THE ADAPTIVE CONTROLLER (default-value change only;
   confirmed zero function bodies changed vs v17, including compare_nozzles, calculate_net_thrust_target_area,
   calculate_target_area_for_control_law, derive_maxq_gate_from_trajectory, maxq_gate_factor,
   lookahead_deadweight_margin, run_validation_checks -- diffed byte-for-byte).
     * enableMaxQGate default flipped True -> False in SEA_LEVEL_75KM_PRESET and EXPANSION_TEST_PRESET. The gate
       could shrink the area CEILING below what the adaptive controller had already requested to track Pe = Pa,
       which restricted the pressure-compensation command the adaptive nozzle exists to study. maxQGateStartPa/
       FullPa are left in the presets (inert while the gate is off) so enableMaxQGate=True still gives the exact
       v10-v17 behaviour as an opt-in engineering/safety mode -- same gate math, same auto-derivation, same
       validation checks (which test the smootherstep math directly and do not depend on this default).
     * controlLookahead default flipped True -> False in both presets (added explicitly to EXPANSION_TEST_PRESET,
       which previously inherited the module default). The adaptive vehicle's dry mass already includes the
       actuator/skirt mass (actuatorMass / compute_actuator_mass); the lookahead penalty then charged the
       control law again for "carrying" that same already-counted mass, double-penalizing it and suppressing
       expansion beyond what the underlying physics (friction, separation, Max-Q where re-enabled) requires.
       lambda_look's math (estimate_remaining_flight_time, lookahead_deadweight_margin) is untouched;
       controlLookahead=True restores the exact v16-v17 default as an opt-in engineering-control mode.
     * Effect on the auto-sized vehicle (both new defaults vs both old defaults): simulated apogee gain
       +1.648% -> +6.723% (sweep-optimized: +6.943%). Isolated: Max-Q alone accounted for +1.635 points of that,
       lookahead alone for +3.440 points. validation suite: 46/46 passed, no threshold changed or loosened.

   REVISION NOTES (v17): FOUR SCOPED FIXES (Max-Q auto-scaling, AR0 derivation confirmed, lookahead delta
   reporting, sweep-optimized KPI feedback). All four are additive/config-level; no physics, motor, sizing,
   Picard-loop control flow, or validation-threshold code was touched (confirmed by direct function-body diff
   against v16 for every protected function named below).
     * FIX 1 (Max-Q gate auto-scaling): new derive_maxq_gate_from_trajectory(q_arr) sizes gateStartPa/gateFullPa as
       fractions (0.75/0.98 default) of THIS vehicle's own simulated peak q, instead of the fixed
       MAXQ_GATE_START/FULL_PA_DEFAULT constants (75/85 kPa) tuned for one specific vehicle. Wired into
       compare_nozzles(): fires only when params["maxQGateStartPa"/"maxQGateFullPa"] is None/"auto"/absent; an
       explicit numeric override always wins, unchanged. The derived values, whether auto-derivation fired, and
       the % of burn the gate was actually active for are logged and stored in result["maxQ"] (gateAutoDerived,
       percentBurnGateBelow1) -- not hidden. MAXQ_GATE_*_DEFAULT constants are kept, now documented as the
       fallback for when no q(t) exists yet, not a universal truth for every vehicle.
     * FIX 2 (AR0 derivation): confirmed, not changed -- AR0_DEFAULT is already None ("auto") in this file's
       presets, so derive_sea_level_optimal_AR0 already runs by default; there was no hardcoded AR0 to fix here.
     * FIX 3 (lookahead delta reporting): the item-21 lookahead report now automatically re-runs compare_nozzles
       once more with controlLookahead=False (same params otherwise) and prints the instantaneous-rule gain next
       to the lookahead-penalized gain, so the size of the penalty is always visible instead of a manual
       experiment. NOZZLE_MODEL is restored to the as-configured run's settings immediately afterward.
     * FIX 4 (sweep-optimized KPI feedback): the pre-sweep compare_nozzles(params) result is kept as
       result["kpis"]["asConfigured"]; after parameter_sweep() finds its best point, that exact point's stored
       fixed/adaptive apogee (already simulated by the sweep -- not re-run) become
       result["kpis"]["sweepOptimized"]. Both are printed side by side in the report (item 12b) and both remain
       in the returned dict; the old flat kpis keys are kept, pointing at the same as-configured numbers, so no
       existing caller breaks.
     * Full run_full_mission(do_sweep=True, do_ml=False) on the auto-sized vehicle: 46/46 validation checks pass;
       as-configured gain +1.648%, sweep-optimized gain +2.602% (tuning alone moved it +0.955 points).

   REVISION NOTES (v16): CONTROL-LAW LOOKAHEAD PENALTY. calculate_net_thrust_target_area's per-timestep marginal
   rule (Pe-Pa) - k q_e = lambda gains an additional term lambda_look(t):
     * estimate_remaining_flight_time (new): tau_burn_rem = t_end - t (remaining time in the current time array) and
       a closed-form coast-to-apogee estimate tau_coast_est = max(v,0)/g(h) (v = g t, no ODE re-integration).
     * lookahead_deadweight_margin (new): lambda_look = (dm/dAe) g(t) * tau_flight_rem/tau_burn_rem, where dm/dAe is
       the SAME linear skirt-mass model compute_actuator_mass already uses. The ratio (>= 1) amplifies the plain
       instantaneous weight cost by how much of the vehicle's remaining life is coast (where the dead weight buys
       nothing) versus burn (the only window left to earn it back with pressure thrust); late in the burn, with
       little tau_burn_rem left but a long coast ahead, lambda_look grows large and the law retracts toward AR0
       (still clamped there, never below -- expansion-only holds). controlLookahead=False, or omitting the new
       optional t_arr/vel_arr/alt_arr/elevation arguments, reproduces the exact pre-v16 instantaneous rule.
     * CAVEAT (stated candidly): the mechanism's real mass is fixed by ARmax before flight and is carried from
       liftoff regardless of the AR(t) this law commands, so the term is a systems-engineering heuristic that biases
       the DEPLOYMENT SCHEDULE, not a re-derivation of the sunk-cost mass itself.
     * Unchanged, as required: apply_actuator_dynamics (confirmed byte-identical), the isentropic core
       (solve_exit_mach/area_mach_relation/isentropic_pressure_ratio/calculate_pe_pa_target_area, all confirmed
       byte-identical), the Picard loop's control flow (one call site now also passes the trajectory guess), and
       'pressure_match' (ignores the new arguments). No extra optimisation loop or trajectory re-simulation: the
       added cost is one elementwise divide and a gravity lookup per Picard pass.
     * Effect: on the auto-sized vehicle, simulated apogee gain drops from +3.28% (no lookahead) to +1.65% (default
       lookahead ON) -- the model now retracts from ARmax back to AR0 in roughly the last 15% of the burn instead of
       holding ARmax to burnout.

   REVISION NOTES (v15): ATMOSPHERE. The ICAO layer model (temperature flat at 186.87 K above 86 km, which understated
   pressure by up to 100% by 150 km and left density undefined for flights above the layer table) is replaced by the
   U.S. Standard Atmosphere 1976, embedded as 421 nodes from 0 to 1000 km (generated with the `ussa1976` package) with
   PCHIP interpolation; temperature rises correctly (360 K at 120 km, 855 K at 200 km, ~1000 K above 400 km). Both the
   1-DOF solver (_isa_pressure/_isa_density/isa_speed_of_sound) and RocketPy's custom_atmosphere read the SAME tables,
   verified to match at the table nodes and off-node to < 5e-4 relative. RocketPy is given the molecular-scale
   temperature T_M = p/(rho R_dry) so its own p/(R T) density and sqrt(1.4 R T) sound speed equal USSA-76's; up to
   86 km T_M equals the kinetic temperature. Above 1000 km (outside USSA-76) pressure and density continue
   exponentially at the top-node scale height, staying strictly positive for arbitrarily high apogees. Not touched:
   the gravity model (gravity_at, unchanged), dry mass, motor and nozzle physics -- only the atmospheric data arrays
   and the functions that generate them.

   REVISION NOTES (v14): DYNAMIC SKIN FRICTION. The constant Cf = 0.003 is replaced by a Van Driest II compressible
   turbulent boundary-layer Cf (nozzleCfModel = "van_driest2", default; "constant" restores the old value).
     * Cf follows the local Mach number, static gas temperature (CEA effective gamma/R/Tc), Reynolds number
       (density, velocity, x from a boundary-layer origin 4 throat radii upstream, CEA chamber viscosity with a
       T^0.7 law), wall temperature (ASSUMED 1200 K) and equivalent sand-grain roughness (ASSUMED 10 micron; the
       larger of the smooth Karman-Schoenherr and the fully rough Schlichting value is used).
     * The Van Driest II solve is done once on a (Pc, AR) grid (~0.4 s) and each step interpolates it, so Cf follows Pc(t)
       and AR(t) without a per-step solve. nozzle_friction_force integrates Cf q dA along the wall; the net-thrust
       control law is unchanged except that its friction gradient now uses the local Cf.
     * Result: Cf ~ 0.0045-0.0086 (throat region highest) instead of 0.003, so friction loss is ~2x larger.

   REVISION NOTES (v13): SCHMUCKER SEPARATION. The static Summerfield trigger (Pe/Pa < 0.35) is replaced by the
   Mach-dependent Schmucker criterion p_sep/p_a = (1.88 Ma_sep - 1)^(-0.64) (default separationModel="schmucker").
     * Detection: the attached solution separates when Pe/Pa < (1.88 Me - 1)^(-0.64) at the step's exit Mach number
       (0.52 at Ma 2, 0.37 at Ma 3, 0.26 at Ma 5). compute_flow_separation_status takes an optional `Me_arr`.
     * Station: the bell is truncated at M_s solving Pc pr(M_s, gamma)/Pa = (1.88 M_s - 1)^(-0.64) on 1 <= M_s <= Me
       (find_schmucker_station; throat if violated there), thrust = mdot Ve(M_s) + (p_s - Pa) A_s. The formula has no
       explicit gamma; the effective CEA gamma enters through the wall pressure, and is re-evaluated at the station.
     * Baseline attached-flow equations, Picard loop, dataset keys and function signatures are unchanged; the only
       call-site change is passing Me_arr to the two post-loop diagnostics.

   REVISION NOTES (v12): CEA thermochemistry + hypersonic drag (built on v11, which includes the v10 loss models).
     * Thermochemistry: with thermoModel = "cea" (default) gamma, R, Tc and c* are no longer constants. A grid over chamber
       pressure (0.5-300 bar) and expansion ratio (1-200) is pre-computed ONCE from NASA CEA via RocketCEA (equilibrium
       expansion of an assumed AP/Al/HTPB 68/18/14 composite; ~1 s, cached in memory and on disk) and evaluated with
       scipy RectBivariateSpline at every time step. CEA is never called inside the flight, Picard or sizing loops.
       gamma_e and R_e are CALIBRATED equivalents (they make the isentropic relations reproduce CEA's exit pressure and
       exit velocity); interpolation error vs direct CEA at random off-grid points is < 0.3 % in Pe/Pc, 0.03 % in Ve.
       Fetch points changed: compute_variable_nozzle_state, compute_characteristic_velocity, compute_chamber_pressure_from_mdot,
       calculate_pe_pa_target_area (iterated effective gamma), the net-thrust law, the BATES ballistics (c*(Pc), chamber
       gas energy) and four validation lookups. thermoModel = "frozen" restores the constant gamma/R/Tc.
       `isp` remains only a mass<->nominal-thrust bookkeeping constant.
     * Drag: Cd(M) is a friction + base + pressure build-up for Mach 0-30 (transonic peak, supersonic decay, modified
       Newtonian hypersonic). The old flat-above-Mach-1.4 curve overstated hypersonic drag by ~2x.
     * Grain count: chosen once for the seed motor and held for all burn times (a per-burn-time choice made burnout
       altitude jump in steps, so the burn-to-altitude sizing could not hit its target).

   REVISION NOTES (v11): SOLID MOTOR. GenericMotor + prescribed thrust curve replaced by BATES internal ballistics
   and RocketPy's SolidMotor (motorModel = "bates", default; "prescribed_thrust" keeps the old path).
     * Grains (N, length, outer/core radius) are DESIGNED for the requested propellant mass and burn time; burning
       area A_b(x), the burn law r_b = a Pc^n and the throat area At determine Pc(t) and mdot(t) through a
       lumped-volume ODE (ignition transient from the igniter pressure, chamber blowdown after web burnout).
       F_nom(t) = mdot(t) * isp * g0 is what the unchanged nozzle model consumes (so Pc = mdot c*/At is exactly the
       ballistic Pc). RocketPy gets the same grains, and each nozzle's delivered thrust as its thrust source.
     * A physical BATES burn is not a flat plateau (this one is progressive-regressive, Pc ~ 78 -> 100 bar), so the
       "sea-level optimal" AR0 is derived at the motor's DESIGN (mean-over-web-burn) chamber pressure, and the sizer
       holds that mean thrust level (generic ramp loss). Small edits outside the motor code: AR0 derivation and sizer
       use `Fref`, the sizer bounds T by the grain feasibility, one validation check moved from "first plateau sample"
       to the mean chamber pressure, resolve_design_point configures the motor first.
     * The propellant values are assumptions: a long burn in a 0.35 m case needs r_b ~ 1.6 mm/s (slow); standard APCP
       (~7 mm/s at 7 MPa) would limit this case to ~20 s (MotorInfeasible is raised if the web cannot fit).

   REVISION NOTES (v10): nozzle-loss models, friction-aware control law, Max-Q gate ON.
     * Summerfield separation thrust model, skin-friction loss (Cf cot(alpha) Pc At G(AR)) and a net-thrust
       (acceleration-maximizing) target-area law, all inside the shared nozzle functions so they hit BOTH nozzles
       identically. derive_mission_parameters, the Picard loop control flow and derive_sea_level_optimal_AR0 (which
       uses the pure Pe = Pa law) are unchanged. Toggles: separationModel, nozzleSkinFrictionCf, controlLaw, ...
     * enableMaxQGate defaults to True with the gate range tuned to this trajectory: maxQGateStartPa = 75 kPa,
       maxQGateFullPa = 85 kPa (peak q ~ 85 kPa). On the auto-sized preset the gate engages (min gate factor ~0.002)
       and holds the adaptive bell near Ae0 through peak q; a 450-600 kPa range would never engage here. It is also
       validated by unit checks and can be re-tuned via maxQGateStartPa/FullPa.

   REVISION NOTES (v9): burn-to-altitude auto-sizing and coupled updates.
     * derive_mission_parameters solves burnTime so the fixed baseline burns out at
       `targetBurnoutAltitude` (80 km). The seed motor fixes only the PLATEAU THRUST (10 kN,
       Pc ~ 79 bar); impulse = F_plateau (burn - (rise+fall)/2), so peak mass flow, Pc(t) plateau and the
       derived AR0 (9.84) do not change with burn time. Ignition/tail-off ramps are absolute (6 s / 9 s).
       Propellant, mdot(t), Pc(t), Pa(t), Mach, q, thrust grid (<= 0.1 s), 1-DOF window (runs to the apogee
       event) and the RocketPy coast window all follow from the sized burn.
     * Transonic wave drag Cd(M) is now fed to RocketPy and the 1-DOF solver (v8 flew a flat Cd = 0.32).
       The "ODE stall" that motivated the bypass came from the negative atmosphere and the unstable fins,
       not from the drag Function. Effect: about -11% apogee on the old 60 s preset.
     * One inverse-square gravity model for both backends (RocketPy's own is frozen above 80 km).
     * 1-DOF solver: Cd(M), thrust-proportional propellant burn (as RocketPy does), apogee event.
     * actuatorMass = f(ARmax - AR0): shell of a conical skirt, linear in the exit-area increment.
     * Fins enlarged again (span 2.5 d, root 1.8 d): the 80 km burn reaches ~Mach 10 and the previous
       fins lost static stability above Mach ~6.
     * Not implemented (see final report): a thrust penalty for flow separation, real-gas (shifting
       equilibrium) nozzle flow, CEA-based Tc/gamma.

   REVISION NOTES (v7, from an external review of nozzle_sim_6.py; item a
   below was superseded by the expansion-only rule in v8):
     a) (superseded) Amin was tied to AR0 in v6; v7 decoupled it, v8 restores
        Amin = AR0 deliberately, but WITH AR0 derived (not hand-picked), so the
        launch geometry is the perfectly-expanded sea-level nozzle.
     b) The hand-picked AR0 = 8.0 was over-expanded at sea level
        (Pe/Pa ~ 0.35, on the Summerfield threshold). AR0 is now derived.
     c) Tc was back-solved from AR0 so Isp came out exactly `isp` for every
        candidate. Tc is now a fixed propellant property (`Tc`, default
        2860 K); `isp` is only the motor-sizing Isp that converts the nominal
        thrust/impulse budget into mdot(t) and propellant mass. Delivered Isp
        is an output of the expansion ratio.
     d) The sweep/ML AR0 range moved from 8-14 to 2.5-10.
     e) Exposed by (a): with Amin no longer masking it, Pc/Pa below the
        critical ratio put the governing law on the SUBSONIC area branch.
        The law now floors M_ideal at 1 (AR=1, clamped up to Amin).
     f) build_rocketpy_rocket no longer pads propellant mass per nozzle up to
        delivered_impulse / (isp*g0); with Isp an output that padding would
        have given a better nozzle extra propellant.
     g) RocketPy's built-in atmosphere is a polynomial fit that goes NEGATIVE
        above ~85 km (pressure -9 Pa at 90 km, negative density = negative
        drag). It caused the ODE-solver stalls that silently dropped flights
        to the 1-DOF fallback, and corrupted any flight above ~85 km.
        build_environment now supplies a positive ISA table to 250 km, and
        the RocketPy timeout is 90 s instead of 8 s.
     h) Fins were too small: static margin went NEGATIVE above ~Mach 3
        (-0.08 cal at M3, -0.78 at M4) and the 6-DOF rocket flipped mid-burn,
        making 6-DOF apogees chaotic (a 0.1% AR0 change flipped one run from
        -1.5% to +62%). Fins enlarged (span 1.5 d, root 1.2 d): margin >= 1
        cal up to Mach 4.
     i) (superseded in v9) mission resized in v7 to 300 kN*s over 60 s; v9 sizes
        burnTime/impulse automatically, see the v9 notes.
     j) `actuatorMass` is added to the ADAPTIVE dry mass only. By default,
        the RL10B-2 `optimized_composite` 24-component catalog computes
        `4.320 kg`; sensitivity is evaluated across mass tiers & UQ.
     k) Picard default iterations 10; sweep reports the gain against the BEST
        fixed nozzle in the sweep, not only against each point's own baseline.
     l) 1-DOF ground-impact indexing bug (indexed with a bool) fixed.

5. FIXED NOZZLE: geometry frozen, ambient pressure NOT frozen.
   The fixed nozzle keeps Ae_fixed(t) = AR0*At for the whole burn. Its thrust
   is still evaluated with the CURRENT atmospheric pressure Pa(t) from
   RocketPy's Environment at every step (F = mdot*Ve + Ae*(Pe - Pa(t))), so
   it experiences the same pressure-thrust variation the adaptive nozzle
   does -- only its geometry is frozen.

6. FAIR-COMPARISON GUARANTEE.
   Both cases are built from one shared `params` dict and one shared thrust
   time-grid/mass-flow history/chamber-pressure history; only Ae(t) differs
   between the two nozzle models. Propellant mass is derived once from the
   motor impulse and Isp and is never adjusted per-nozzle. If a per-nozzle
   thrust curve's actual delivered impulse would require more propellant
   than that budget, `compare_nozzles` raises rather than silently padding
   the propellant mass (see `_propellant_budget_check`).

7. STABILITY & INTEGRATOR NOTES (see airframe constants in Section 4 below).
   `CG_FORWARD_SHIFT_FRACTION`, `FIN_SPAN_TO_DIAMETER`, and
   `FIN_ROOT_CHORD_TO_DIAMETER` were re-tuned (not left at their small-rocket
   values) for the heavier, higher-propellant-fraction airframe below, and
   verified via RocketPy's own `Rocket.static_margin()` to keep the static
   margin positive at ignition (motor fully loaded, CG furthest aft) at sea
   level. `COAST_BUDGET_S` is kept generous (900 s): empirically, RocketPy's
   adaptive-step apogee detection with `terminate_on_apogee=True` can be
   sensitive to how tight the `max_time` bound is, independent of when the
   real apogee occurs, so a short/"just enough" coast budget is workable
   right up until it silently isn't -- generous margin is the reliable
   choice, exactly as in the prior revision.

8. physical/numerical validation suite (`run_validation_checks`),
   15 required plots (`render_mission_plots`), a mission-altitude report
   block (`mission_altitude_report`), a researched (not invented) real-engine
   reference table (`REAL_ENGINE_REFERENCE`), a parameter sweep over
   AR0 / ARmax / tau / maxRate (`parameter_sweep`), and an ML surrogate over
   the same 4 design axes (`run_ml_surrogate`).

Section 1 (isentropic gas relations) and Section 3 (the thrust-curve
builder) are copied term-for-term from the original nozzle model. Section 2
is NOT unchanged: the density-ratio governing law has been replaced with
`calculate_pe_pa_target_area`, an ideal-isentropic (Pe=Pa) targeting law;
`apply_actuator_dynamics` (mechanical lag/slew-rate limiting) is unchanged.

Requires `rocketpy` (`pip install rocketpy`); optionally `scikit-learn` for
the random-forest ML supplement (falls back to the ridge/logistic models
only if absent).
"""

from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning, module="rocketpy")

import math
import os
import sys
import random
import csv as csv_module
from dataclasses import dataclass
from numbers import Real
from typing import Any, Optional

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

pmc: Any
try:
    import primary_mission_config as pmc
except ImportError:
    pmc = None

_SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from adaptive_nozzle.simulation import thermo_and_flow_core as _thermo_core
from adaptive_nozzle.simulation.thermo_and_flow_core import (
    G0,
    SUMMERFIELD_RATIO_THRESHOLD,
    SCHMUCKER_A,
    SCHMUCKER_EXP,
    AREA_RATIO_EPS,
    MDOT_ACTIVE_FRACTION,
    EARTH_RADIUS_M,
    RP_FULL_RANGE_GRAVITY,
    ATMOSPHERE_TABLE_TOP_M,
    TC_DEFAULT,
    RP_RTOL,
    RP_ATOL,
    RP_MAX_TIME_STEPS,
    ODE1D_RTOL,
    ODE1D_ATOL,
    ODE1D_MAX_STEP,
    NOZZLE_EXIT_TO_BODY_DIAMETER_MAX,
    MISSION_MIN_ALTITUDE_M,
    MISSION_ALTITUDE_CHECKPOINT_M,
    PRESSURE_REPORTING_FLOOR_PA,
    IMPULSE_SIZING_VS_SIMULATED_WARN_FRAC,
    REGRESSION_INTEGRAL_RTOL,
    P0_SEA_LEVEL,
    sizing_isp,
    area_mach_relation,
    solve_exit_mach,
    isentropic_pressure_ratio,
    isentropic_temperature_ratio,
    CEA_PROPELLANT_CARD_DEFAULT,
    THERMO_PC_BAR_GRID,
    THERMO_EPS_GRID,
    _PSI_PER_BAR,
    _FT_TO_M,
    _RANKINE_TO_K,
    _RU,
    ThermoTable,
    _THERMO_CACHE,
    build_thermo_table,
    configure_thermo,
    compute_characteristic_velocity,
    compute_chamber_pressure_from_mdot,
    compute_baseline_chamber_conditions,
    schmucker_ratio,
    find_schmucker_station,
    MotorInfeasible,
    _MOTOR_DEFAULTS,
    MOTOR_MODEL,
    _MOTOR_KEYMAP,
    _BATES_CACHE,
    THRUST_GRID_DT_S,
    THRUST_RISE_S,
    THRUST_FALL_S,
    gravity_at,
    _facade_module,
)
from adaptive_nozzle.reporting.plot_helpers import (
    REAL_ENGINE_REFERENCE,
    print_real_engine_table,
    export_real_engine_csv,
    _mpl,
    COLORS,
    _mark_boundaries,
    _integrate_trapz,
    ACTIVE_CONSTRAINT_LABELS,
    _fmt_sci,
    _print_region_block,
)
from adaptive_nozzle.simulation.motor_and_drag import (
    configure_motor_model,
    _bates_case_radius,
    _bates_qs_pressure,
    _bates_burn_area,
    _bates_quasi_steady_burn_time,
    bates_design,
    bates_ballistics,
    _bates_grid,
    _bates_thrust_curve,
    motor_max_feasible_burn_time,
    build_thrust_curve,
    trapz,
    cumtrapz,
    _GAMMA_AIR,
    _R_AIR,
    _CD_FRAC_FRICTION,
    _CD_FRAC_BASE,
    _CD_FRAC_PRESSURE,
    _CD_BASE_AREA_OVER_M2,
    _CD_PRESSURE_ANCHOR_M,
    _CD_PRESSURE_ANCHOR_X,
    _CD_NEWTON_LIMIT_X,
    _CD_NEWTON_BLEND,
    _CD_GAMMA_AIR,
    _cp_max_newtonian,
    compute_mach_drag,
    build_mach_drag_table,
    compute_instantaneous_isp,
)
from adaptive_nozzle.simulation.nozzle_physics import (
    PA_PC_RATIO_MIN,
    calculate_pe_pa_target_area,
    apply_actuator_dynamics,
    conical_divergence_factor,
    RAO_BELL_DIVERGENCE_FACTOR,
    rao_parabolic_divergence_factor,
    hermsen_two_phase_efficiency,
    compute_seam_leakage_flow,
    _NOZZLE_MODEL_DEFAULTS,
    NOZZLE_MODEL,
    _KEYMAP,
    configure_nozzle_models,
    _FRICTION_TABLE_CACHE,
    _friction_table,
    _MU_FROZEN,
    _kramers_ks_cf,
    van_driest2_cf,
    _FRICTION_VD_CACHE,
    _vd_friction_tables,
    nozzle_local_cf,
    nozzle_friction_force,
    compute_variable_nozzle_state,
    compute_nozzle_thrust,
    estimate_remaining_flight_time,
    lookahead_deadweight_margin,
    calculate_net_thrust_target_area,
    calculate_target_area_for_control_law,
)
from adaptive_nozzle.simulation.atmosphere_and_flight import (
    ROCKETPY_AVAILABLE,
    _ROCKETPY_IMPORT_ERROR,
    _RPEnvironment,
    _RPGenericMotor,
    _RPSolidMotor,
    _RPRocket,
    _RPFlight,
    _RPFunction,
    _require_rocketpy,
    AIRFRAME_LENGTH_TO_DIAMETER,
    NOSE_LENGTH_FRACTION,
    FIN_COUNT,
    FIN_ROOT_CHORD_TO_DIAMETER,
    FIN_TIP_CHORD_TO_DIAMETER,
    FIN_SPAN_TO_DIAMETER,
    CHAMBER_RADIUS_FRACTION,
    CHAMBER_HEIGHT_TO_LENGTH,
    CHAMBER_PROPELLANT_CG_FRACTION,
    CG_FORWARD_SHIFT_FRACTION,
    RAIL_LENGTH_M,
    N_TRAJECTORY_SAMPLES,
    COAST_BUDGET_S,
    build_environment,
    _make_grain_mdot_motor_class,
    _make_grain_mdot_solid_motor_class,
    build_rocketpy_rocket,
    _USSA76_Z_KM,
    _USSA76_T_K,
    _USSA76_P_PA,
    _USSA76_RHO,
    _G0_ISA,
    _ATM_INTERP,
    _atm_interpolants,
    ussa76,
    _isa_pressure,
    calculate_mission_atmospheric_pressure,
    _isa_density,
    isa_temperature,
    isa_molecular_scale_temperature,
    isa_speed_of_sound,
    _MockFlight,
    _ballistic_1dof,
    _run_with_timeout,
    rocketpy_trajectory,
    sample_pressure,
    sample_altitude,
    sample_velocity,
    SUMMERFIELD_BAND,
    compute_flow_separation_status,
    fraction_of_burn_separated,
    MAXQ_GATE_START_PA_DEFAULT,
    MAXQ_GATE_FULL_PA_DEFAULT,
    MAXQ_GATE_START_FRACTION_DEFAULT,
    MAXQ_GATE_FULL_FRACTION_DEFAULT,
    derive_maxq_gate_from_trajectory,
    compute_dynamic_pressure,
    smootherstep,
    maxq_gate_factor,
    _time_of_altitude_crossing,
    pressure_at_key_altitudes,
    _flight_burnout_exact,
    mission_altitude_report,
    print_mission_altitude_checkpoint,
    _burnout_vertical_state,
    _vertical_ballistic_apogee,
)
from adaptive_nozzle.subsystems.hardware_and_presets import (
    derive_sea_level_optimal_AR0,
    compute_three_insert_geometry,
    compute_adaptive_hardware_model,
    evaluate_adaptive_hardware_constraints,
    compute_actuator_mass,
    legacy_compute_actuator_mass,
    skirt_mass_kg,
    physical_ARmax_from_geometry,
    packaging_ARmax_from_geometry,
    apply_mechanism_feasible_armax,
    compute_representative_nozzle_geometry,
    resolve_design_point,
    AR0_DEFAULT,
    ARMAX_DEFAULT,
    SEA_LEVEL_75KM_PRESET,
    SEA_LEVEL_KARMAN_PRESET,
    AUTHORITATIVE_MISSION_PRESET,
    EXPANSION_TEST_PRESET,
    derived_areas_text,
)
from adaptive_nozzle.simulation.picard_solver import (
    PicardTolerances,
    PropellantBudgetError,
    compare_nozzles,
    max_abs,
    max_abs_diff,
)
from adaptive_nozzle.verification.diagnostics_and_metrics import (
    compute_mass_history,
    compute_fixed_ideal_area_ratio,
    compute_powered_flight_mask,
    compute_pressure_matching_diagnostics,
    compute_ideal_vs_actual_ar_diagnostics,
    run_pressure_matching_diagnostics,
    print_pressure_matching_report,
    validate_pressure_matching_diagnostics,
    compute_relative_pressure_mismatch_summary,
    compute_full_flight_vehicle_metrics,
    compute_burn_window_nozzle_metrics,
    compute_actuator_limitation_diagnostics,
    build_expansion_and_separation_report,
    build_expanded_comparison_report,
    print_expanded_comparison_report,
    validate_expanded_comparison_report,
    mission_altitude_report_for_target,
    print_mission_altitude_accounting,
    validate_mission_altitude_accounting,
    compute_pressure_mismatch_metrics,
    classify_active_constraints,
    sample_flight_kinematics,
    identify_ar_regime_transition,
    compute_regime_window_statistics,
    print_ar_regime_analysis,
    validate_ar_regime_analysis,
    compute_impulse_reconciliation,
    print_impulse_reconciliation,
    compute_motor_balance,
    print_motor_balance,
    investigate_pe_pa_minimum,
    print_pe_pa_investigation,
    print_constraint_hierarchy,
    audit_separation_thrust,
    print_separation_audit,
    hardware_mass_accounting,
    print_hardware_mass_accounting,
)
from adaptive_nozzle.verification.design_chains_and_sweeps import (
    resolve_mission_design_point,
    print_mission_design_point,
    validate_mission_design_point,
    resolve_mission_ideal_exit_mach,
    print_mission_ideal_exit_mach,
    validate_mission_ideal_exit_mach,
    resolve_mission_required_area_ratio,
    print_mission_required_area_ratio,
    validate_mission_required_area_ratio,
    resolve_mission_armax_feasibility,
    print_mission_armax_feasibility,
    validate_mission_armax_feasibility,
    test_mission_armax_feasibility_classification,
    find_altitude_at_area_ratio,
    compute_mission_ideal_ar_vs_altitude,
    print_mission_ideal_ar_vs_altitude,
    validate_mission_ideal_ar_vs_altitude,
    audit_mission_ar_chain,
    print_mission_ar_chain_audit,
    validate_mission_ar_chain,
    resolve_effective_armax_for_mode,
    apply_armax_mode,
    compare_armax_modes,
    print_armax_mode_comparison,
    validate_armax_mode_connection,
    audit_experimental_controls,
    run_controlled_experiment_report,
    print_controlled_experiment_report,
    validate_controlled_experiment,
    solve_mission_design_mach_and_area_ratio,
    compute_consistent_mission_design_chain,
    validate_gamma_consistency,
    assess_consistent_mission_feasibility,
    compute_ideal_design_area_ratio_vs_altitude,
    compute_ideal_design_area_ratio_at_flight_pa,
    print_mission_design_consistency_validation,
    parameter_sweep,
    coarse_refine_verify_sweep,
    resolve_mission_sweep_point,
    mission_parameter_sweep,
    print_mission_parameter_sweep_summary,
    validate_mission_parameter_sweep,
    PARAM_RANGES,
    FEATURE_KEYS,
    ML_RANDOM_SEED,
    effective_param_ranges,
    SKLEARN_AVAILABLE,
    _SKRandomForestRegressor,
    random_sample_params,
    _mean,
    _std,
    regression_metrics,
    shuffle_idx,
    export_ml_dataset_csv,
    run_ml_surrogate,
    STRENGTHENED_SWEEP_VARIABLE_KEYS,
    _grid_combinations,
    evaluate_design_candidate,
    strengthened_parameter_sweep,
    print_strengthened_sweep_summary,
    validate_strengthened_sweep,
    select_and_verify_sweep_candidate,
    validate_select_and_verify,
    run_coarse_to_refine_workflow,
    print_coarse_to_refine_workflow,
    SIZING_USES_GRAIN_DEPLETION,
    _fixed_baseline_burnout_altitude,
    derive_mission_parameters,
)
from adaptive_nozzle.reporting.plots import (
    plot_mission_ideal_ar_vs_altitude,
    render_pressure_matching_diagnostics_plots,
    render_ar_chain_comparison_diagnostic,
    render_mission_plots,
    plot_mission_parameter_sweep,
    render_ar_regime_plots,
    export_burn_phase_csv,
    export_full_flight_csv,
    render_all_plots,
)
from adaptive_nozzle.verification.validation_and_audits import (
    run_validation_checks,
    run_phase14_validation_report,
    print_phase14_validation_report,
    classify_validation_checks,
    run_physics_model_audit,
    print_validation_summary,
    run_reproducibility_check,
    run_fixed_armax_controlled_experiment,
    print_controlled_experiment,
    run_model_backend_comparison,
    print_model_backend_comparison,
    EVIDENCE_CLASSES,
    _EVIDENCE_RULES,
    classify_evidence,
    component_status,
    _independent_atmosphere_layers,
    run_independent_analytic_checks,
    _textbook_cf_ideal,
    run_extended_independent_checks,
    run_stage1_verification_checks,
    audit_actuator_dimensional_consistency,
    build_evidence_audit,
    EVIDENCE_REPORT_TIERS,
    EVIDENCE_CLAIMS_TO_QUALIFY,
    print_evidence_audit,
    print_motor_provenance,
    write_provenance_manifest,
)
from adaptive_nozzle.mission_runner import (
    run_full_mission,
)


def __getattr__(name: str):
    """Resolve dynamic THERMO binding live after configure_thermo()."""
    if name == "THERMO":
        return _thermo_core.THERMO
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_PUBLIC_EXPORTS = ['ACTIVE_CONSTRAINT_LABELS', 'AIRFRAME_LENGTH_TO_DIAMETER', 'AR0_DEFAULT', 'AREA_RATIO_EPS', 'ARMAX_DEFAULT', 'ATMOSPHERE_TABLE_TOP_M', 'AUTHORITATIVE_MISSION_PRESET', 'CEA_PROPELLANT_CARD_DEFAULT', 'CG_FORWARD_SHIFT_FRACTION', 'CHAMBER_HEIGHT_TO_LENGTH', 'CHAMBER_PROPELLANT_CG_FRACTION', 'CHAMBER_RADIUS_FRACTION', 'COAST_BUDGET_S', 'COLORS', 'EARTH_RADIUS_M', 'EVIDENCE_CLAIMS_TO_QUALIFY', 'EVIDENCE_CLASSES', 'EVIDENCE_REPORT_TIERS', 'EXPANSION_TEST_PRESET', 'FEATURE_KEYS', 'FIN_COUNT', 'FIN_ROOT_CHORD_TO_DIAMETER', 'FIN_SPAN_TO_DIAMETER', 'FIN_TIP_CHORD_TO_DIAMETER', 'G0', 'IMPULSE_SIZING_VS_SIMULATED_WARN_FRAC', 'MAXQ_GATE_FULL_FRACTION_DEFAULT', 'MAXQ_GATE_FULL_PA_DEFAULT', 'MAXQ_GATE_START_FRACTION_DEFAULT', 'MAXQ_GATE_START_PA_DEFAULT', 'MDOT_ACTIVE_FRACTION', 'MISSION_ALTITUDE_CHECKPOINT_M', 'MISSION_MIN_ALTITUDE_M', 'ML_RANDOM_SEED', 'MOTOR_MODEL', 'MotorInfeasible', 'NOSE_LENGTH_FRACTION', 'NOZZLE_EXIT_TO_BODY_DIAMETER_MAX', 'NOZZLE_MODEL', 'N_TRAJECTORY_SAMPLES', 'ODE1D_ATOL', 'ODE1D_MAX_STEP', 'ODE1D_RTOL', 'P0_SEA_LEVEL', 'PARAM_RANGES', 'PA_PC_RATIO_MIN', 'PRESSURE_REPORTING_FLOOR_PA', 'PicardTolerances', 'PropellantBudgetError', 'RAIL_LENGTH_M', 'RAO_BELL_DIVERGENCE_FACTOR', 'REAL_ENGINE_REFERENCE', 'REGRESSION_INTEGRAL_RTOL', 'ROCKETPY_AVAILABLE', 'RP_ATOL', 'RP_FULL_RANGE_GRAVITY', 'RP_MAX_TIME_STEPS', 'RP_RTOL', 'SCHMUCKER_A', 'SCHMUCKER_EXP', 'SEA_LEVEL_75KM_PRESET', 'SEA_LEVEL_KARMAN_PRESET', 'SIZING_USES_GRAIN_DEPLETION', 'SKLEARN_AVAILABLE', 'STRENGTHENED_SWEEP_VARIABLE_KEYS', 'SUMMERFIELD_BAND', 'SUMMERFIELD_RATIO_THRESHOLD', 'TC_DEFAULT', 'THERMO_EPS_GRID', 'THERMO_PC_BAR_GRID', 'THRUST_FALL_S', 'THRUST_GRID_DT_S', 'THRUST_RISE_S', 'ThermoTable', 'apply_actuator_dynamics', 'apply_armax_mode', 'apply_mechanism_feasible_armax', 'area_mach_relation', 'assess_consistent_mission_feasibility', 'audit_actuator_dimensional_consistency', 'audit_experimental_controls', 'audit_mission_ar_chain', 'audit_separation_thrust', 'bates_ballistics', 'bates_design', 'build_environment', 'build_evidence_audit', 'build_expanded_comparison_report', 'build_expansion_and_separation_report', 'build_mach_drag_table', 'build_rocketpy_rocket', 'build_thermo_table', 'build_thrust_curve', 'calculate_mission_atmospheric_pressure', 'calculate_net_thrust_target_area', 'calculate_pe_pa_target_area', 'calculate_target_area_for_control_law', 'classify_active_constraints', 'classify_evidence', 'classify_validation_checks', 'coarse_refine_verify_sweep', 'compare_armax_modes', 'compare_nozzles', 'component_status', 'compute_actuator_limitation_diagnostics', 'compute_actuator_mass', 'compute_adaptive_hardware_model', 'compute_baseline_chamber_conditions', 'compute_burn_window_nozzle_metrics', 'compute_chamber_pressure_from_mdot', 'compute_characteristic_velocity', 'compute_consistent_mission_design_chain', 'compute_dynamic_pressure', 'compute_fixed_ideal_area_ratio', 'compute_flow_separation_status', 'compute_full_flight_vehicle_metrics', 'compute_ideal_design_area_ratio_at_flight_pa', 'compute_ideal_design_area_ratio_vs_altitude', 'compute_ideal_vs_actual_ar_diagnostics', 'compute_impulse_reconciliation', 'compute_instantaneous_isp', 'compute_mach_drag', 'compute_mass_history', 'compute_mission_ideal_ar_vs_altitude', 'compute_motor_balance', 'compute_nozzle_thrust', 'compute_powered_flight_mask', 'compute_pressure_matching_diagnostics', 'compute_pressure_mismatch_metrics', 'compute_regime_window_statistics', 'compute_relative_pressure_mismatch_summary', 'compute_representative_nozzle_geometry', 'compute_seam_leakage_flow', 'compute_three_insert_geometry', 'compute_variable_nozzle_state', 'configure_motor_model', 'configure_nozzle_models', 'configure_thermo', 'conical_divergence_factor', 'cumtrapz', 'derive_maxq_gate_from_trajectory', 'derive_mission_parameters', 'derive_sea_level_optimal_AR0', 'derived_areas_text', 'effective_param_ranges', 'estimate_remaining_flight_time', 'evaluate_adaptive_hardware_constraints', 'evaluate_design_candidate', 'export_burn_phase_csv', 'export_full_flight_csv', 'export_ml_dataset_csv', 'export_real_engine_csv', 'find_altitude_at_area_ratio', 'find_schmucker_station', 'fraction_of_burn_separated', 'gravity_at', 'hardware_mass_accounting', 'hermsen_two_phase_efficiency', 'identify_ar_regime_transition', 'investigate_pe_pa_minimum', 'isa_molecular_scale_temperature', 'isa_speed_of_sound', 'isa_temperature', 'isentropic_pressure_ratio', 'isentropic_temperature_ratio', 'legacy_compute_actuator_mass', 'lookahead_deadweight_margin', 'max_abs', 'max_abs_diff', 'maxq_gate_factor', 'mission_altitude_report', 'mission_altitude_report_for_target', 'mission_parameter_sweep', 'motor_max_feasible_burn_time', 'nozzle_friction_force', 'nozzle_local_cf', 'packaging_ARmax_from_geometry', 'parameter_sweep', 'physical_ARmax_from_geometry', 'plot_mission_ideal_ar_vs_altitude', 'plot_mission_parameter_sweep', 'pressure_at_key_altitudes', 'print_ar_regime_analysis', 'print_armax_mode_comparison', 'print_coarse_to_refine_workflow', 'print_constraint_hierarchy', 'print_controlled_experiment', 'print_controlled_experiment_report', 'print_evidence_audit', 'print_expanded_comparison_report', 'print_hardware_mass_accounting', 'print_impulse_reconciliation', 'print_mission_altitude_accounting', 'print_mission_altitude_checkpoint', 'print_mission_ar_chain_audit', 'print_mission_armax_feasibility', 'print_mission_design_consistency_validation', 'print_mission_design_point', 'print_mission_ideal_ar_vs_altitude', 'print_mission_ideal_exit_mach', 'print_mission_parameter_sweep_summary', 'print_mission_required_area_ratio', 'print_model_backend_comparison', 'print_motor_balance', 'print_motor_provenance', 'print_pe_pa_investigation', 'print_phase14_validation_report', 'print_pressure_matching_report', 'print_real_engine_table', 'print_separation_audit', 'print_strengthened_sweep_summary', 'print_validation_summary', 'random_sample_params', 'rao_parabolic_divergence_factor', 'regression_metrics', 'render_all_plots', 'render_ar_chain_comparison_diagnostic', 'render_ar_regime_plots', 'render_mission_plots', 'render_pressure_matching_diagnostics_plots', 'resolve_design_point', 'resolve_effective_armax_for_mode', 'resolve_mission_armax_feasibility', 'resolve_mission_design_point', 'resolve_mission_ideal_exit_mach', 'resolve_mission_required_area_ratio', 'resolve_mission_sweep_point', 'rocketpy_trajectory', 'run_coarse_to_refine_workflow', 'run_controlled_experiment_report', 'run_extended_independent_checks', 'run_fixed_armax_controlled_experiment', 'run_full_mission', 'run_independent_analytic_checks', 'run_ml_surrogate', 'run_model_backend_comparison', 'run_phase14_validation_report', 'run_physics_model_audit', 'run_pressure_matching_diagnostics', 'run_reproducibility_check', 'run_stage1_verification_checks', 'run_validation_checks', 'sample_altitude', 'sample_flight_kinematics', 'sample_pressure', 'sample_velocity', 'schmucker_ratio', 'select_and_verify_sweep_candidate', 'shuffle_idx', 'sizing_isp', 'skirt_mass_kg', 'smootherstep', 'solve_exit_mach', 'solve_mission_design_mach_and_area_ratio', 'strengthened_parameter_sweep', 'test_mission_armax_feasibility_classification', 'trapz', 'ussa76', 'validate_ar_regime_analysis', 'validate_armax_mode_connection', 'validate_controlled_experiment', 'validate_expanded_comparison_report', 'validate_gamma_consistency', 'validate_mission_altitude_accounting', 'validate_mission_ar_chain', 'validate_mission_armax_feasibility', 'validate_mission_design_point', 'validate_mission_ideal_ar_vs_altitude', 'validate_mission_ideal_exit_mach', 'validate_mission_parameter_sweep', 'validate_mission_required_area_ratio', 'validate_pressure_matching_diagnostics', 'validate_select_and_verify', 'validate_strengthened_sweep', 'van_driest2_cf', 'write_provenance_manifest']
_UNDERSCORE_EXPORTS = ['_ATM_INTERP', '_BATES_CACHE', '_CD_BASE_AREA_OVER_M2', '_CD_FRAC_BASE', '_CD_FRAC_FRICTION', '_CD_FRAC_PRESSURE', '_CD_GAMMA_AIR', '_CD_NEWTON_BLEND', '_CD_NEWTON_LIMIT_X', '_CD_PRESSURE_ANCHOR_M', '_CD_PRESSURE_ANCHOR_X', '_EVIDENCE_RULES', '_FRICTION_TABLE_CACHE', '_FRICTION_VD_CACHE', '_FT_TO_M', '_G0_ISA', '_GAMMA_AIR', '_KEYMAP', '_MOTOR_DEFAULTS', '_MOTOR_KEYMAP', '_MU_FROZEN', '_MockFlight', '_NOZZLE_MODEL_DEFAULTS', '_PSI_PER_BAR', '_RANKINE_TO_K', '_ROCKETPY_IMPORT_ERROR', '_RPEnvironment', '_RPFlight', '_RPFunction', '_RPGenericMotor', '_RPRocket', '_RPSolidMotor', '_RU', '_R_AIR', '_SKRandomForestRegressor', '_THERMO_CACHE', '_USSA76_P_PA', '_USSA76_RHO', '_USSA76_T_K', '_USSA76_Z_KM', '_atm_interpolants', '_ballistic_1dof', '_bates_burn_area', '_bates_case_radius', '_bates_grid', '_bates_qs_pressure', '_bates_quasi_steady_burn_time', '_bates_thrust_curve', '_burnout_vertical_state', '_cp_max_newtonian', '_facade_module', '_fixed_baseline_burnout_altitude', '_flight_burnout_exact', '_fmt_sci', '_friction_table', '_grid_combinations', '_independent_atmosphere_layers', '_integrate_trapz', '_isa_density', '_isa_pressure', '_kramers_ks_cf', '_make_grain_mdot_motor_class', '_make_grain_mdot_solid_motor_class', '_mark_boundaries', '_mean', '_mpl', '_print_region_block', '_require_rocketpy', '_run_with_timeout', '_std', '_textbook_cf_ideal', '_time_of_altitude_crossing', '_vd_friction_tables', '_vertical_ballistic_apogee']
__all__ = _PUBLIC_EXPORTS + ["THERMO", "pmc", "np", "math", "os", "sys", "random", "csv_module", "dataclass", "Real", "Optional"]  # noqa: F822


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | set(_UNDERSCORE_EXPORTS))


if __name__ == "__main__":
    import argparse
    _p = argparse.ArgumentParser(description="Run full adaptive nozzle mission & evidence audit.")
    _p.add_argument("--preset", choices=["authoritative", "75km", "karman"], default="authoritative",
                    help="Mission preset: 'authoritative' (~1,000 km target, default) or '75km' / 'karman'.")
    _args = _p.parse_args()
    _presets = {"authoritative": AUTHORITATIVE_MISSION_PRESET, "75km": SEA_LEVEL_75KM_PRESET, "karman": SEA_LEVEL_KARMAN_PRESET}
    run_full_mission(_presets[_args.preset])
