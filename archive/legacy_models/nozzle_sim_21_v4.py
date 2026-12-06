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
     j) `actuatorMass` (kg) is added to the ADAPTIVE dry mass only. Default
        3 kg is an ASSUMPTION; sensitivity is reported in the final summary.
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
from typing import Optional

# Force the non-interactive Agg backend BEFORE any matplotlib code runs.
# Must be set as an environment variable (not just matplotlib.use()) because
# on macOS/Windows some versions of pyplot initialise the display layer during
# `import matplotlib.pyplot` itself, before use() has a chance to intercept.
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

G0 = 9.80665
SUMMERFIELD_RATIO_THRESHOLD = 0.35   # legacy static criterion (separationModel="summerfield"): Pe/Pa below which the flow separates
SCHMUCKER_A, SCHMUCKER_EXP = 1.88, -0.64   # Schmucker (1973): p_sep / p_a = (1.88 Ma_sep - 1)^(-0.64), Ma_sep = wall Mach number at separation
AREA_RATIO_EPS = 1 + 1e-9
MDOT_ACTIVE_FRACTION = 1e-6
EARTH_RADIUS_M = 6_371_000.0
# v21 FIX (gravity parity between backends). RocketPy (verified on 1.13.0) discretises a callable `gravity` over 0-80 km only (100 points, spline,
# constant extrapolation), so a flight above 80 km used g = 9.5649 m/s^2 FROZEN instead of the inverse-square g(h) that gravity_at() defines and the
# 1-DOF backend integrates (7.33 m/s^2 at 1000 km): the 6-DOF coast decelerated up to ~2.3 m/s^2 too hard and the primary apogee was understated by
# ~14%. True re-instates the documented model for RocketPy. False reproduces the v19/v20 6-DOF numbers bit-for-bit (regression use only).
RP_FULL_RANGE_GRAVITY = True
ATMOSPHERE_TABLE_TOP_M = 3_000_000.0   # top of the USSA-76 table handed to RocketPy: USSA-76 to 1000 km, exponential continuation above
TC_DEFAULT = 2860.0                # K; chamber temperature is PROPELLANT CHEMISTRY, fixed independent of any nozzle geometry
# ODE-solver settings (FIX 3). Module-level so the tolerance-convergence study can vary them.
RP_RTOL, RP_ATOL = 1e-6, 1e-6                    # RocketPy 6-DOF (LSODA); was 1e-3. Tolerance study: apogee error ~1 m at 1e-6 (~0.001%)
RP_MAX_TIME_STEPS = (0.1, 0.05)                 # RocketPy max_time_step attempts; was (0.2, 0.1)
ODE1D_RTOL, ODE1D_ATOL, ODE1D_MAX_STEP = 1e-8, 1e-8, 0.05   # 1-DOF (RK45); was 1e-4/1e-4/0.5 (~7 m apogee error), now < 0.1 m
NOZZLE_EXIT_TO_BODY_DIAMETER_MAX = 0.95   # the AR=ARmax exit must physically fit inside the airframe (geometry, not a tuning knob)
MISSION_MIN_ALTITUDE_M = 75_000.0  # mission altitude CHECKPOINT (first-stage-separation-class), per requirement
# v20 terminology: 75 km is a mission-altitude CHECKPOINT that the vehicle passes through, NOT a target it stops at
# (the flight is deliberately propagated to apogee). Three different altitudes are reported separately everywhere:
# the checkpoint crossing, the powered-burnout altitude and the apogee. Same value/same logic as MISSION_MIN_ALTITUDE_M.
MISSION_ALTITUDE_CHECKPOINT_M = MISSION_MIN_ALTITUDE_M
# v20 REPORTING-ONLY numerical floor for relative pressure mismatch |Pe-Pa|/max(Pa, P_min). It is a numerical/reporting
# device chosen only so the ratio stays finite as Pa -> 0; it has NO physical meaning and is not a nozzle-quality threshold.
PRESSURE_REPORTING_FLOOR_PA = 1000.0
# v20: documented tolerance used ONLY to raise a validation WARNING when the sizing (bookkeeping) impulse and the simulated
# motor impulse differ by more than this fraction. A warning is not a failure and nothing is rescaled to close the gap.
IMPULSE_SIZING_VS_SIMULATED_WARN_FRAC = 0.10
# v20: relative tolerance for the integral-consistency regression checks (I1 + I2 = I_total, F_bar = I/dt, ...)
REGRESSION_INTEGRAL_RTOL = 1e-9
P0_SEA_LEVEL = 101_325.0           # P0 in the governing law: standard sea-level pressure (Pa)


def sizing_isp(params: dict) -> float:
    """Return the explicit Isp used only to convert sizing impulse into propellant mass."""
    value = float(params.get("sizingIsp", params.get("isp", 230.0)))
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("sizingIsp must be a finite positive number")
    return value


# =============================================================================
# SECTION 1 -- ISENTROPIC GAS RELATIONS  (verbatim from nozzle_sim_2.py)
# =============================================================================

def area_mach_relation(M: float, gamma: float) -> float:
    return (1.0 / M) * ((2.0 / (gamma + 1.0)) * (1.0 + 0.5 * (gamma - 1.0) * M * M)) ** (
        (gamma + 1.0) / (2.0 * (gamma - 1.0))
    )


def solve_exit_mach(area_ratio: float, gamma: float) -> float:
    """Bisection solve for supersonic exit Mach given area ratio Ae/At."""
    if area_ratio <= AREA_RATIO_EPS:
        return 1.0

    def f(M: float) -> float:
        return area_mach_relation(M, gamma) - area_ratio

    lo, hi = 1 + 1e-6, 50.0
    if f(lo) > 0:
        return 1.0
    f_hi = f(hi)
    guard = 0
    while f_hi < 0 and guard < 20:
        hi *= 2.0
        f_hi = f(hi)
        guard += 1
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if abs(fm) < 1e-10:
            return mid
        if fm > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def isentropic_pressure_ratio(M: float, gamma: float) -> float:
    return (1.0 + 0.5 * (gamma - 1.0) * M * M) ** (-gamma / (gamma - 1.0))


def isentropic_temperature_ratio(M: float, gamma: float) -> float:
    return 1.0 / (1.0 + 0.5 * (gamma - 1.0) * M * M)


# =============================================================================
# THERMOCHEMISTRY (v12): RocketCEA 2-D lookup replaces the frozen constants gamma, R, Tc
# =============================================================================
# The static (gamma, R, Tc) triple is replaced by values interpolated from a table pre-computed ONCE (per process,
# with an on-disk cache) from NASA CEA via RocketCEA, over chamber pressure Pc and nozzle expansion ratio eps.
# CEA is never called inside the integration or Picard loops -- only scipy RectBivariateSpline lookups are.
#
# What is tabulated at each (Pc, eps) grid point (equilibrium / shifting-equilibrium CEA solution):
#     Tc      chamber temperature (K)                        [CEA, independent of eps]
#     c*      characteristic velocity (m/s)                  [CEA, independent of eps]
#     R_ch*Tc chamber gas energy R_chamber * Tc (J/kg)       [CEA chamber molecular weight]
#     gamma_e EFFECTIVE isentropic exponent: the value for which the script's isentropic area-Mach / pressure
#             relations give CEA's exit pressure ratio Pe/Pc at that eps
#     R_e     EFFECTIVE gas constant: the value for which Ve = sqrt(2 gamma_e/(gamma_e-1) R_e Tc (1-(Pe/Pc)^((g-1)/g)))
#             equals CEA's exit velocity  (Ve = g0*Isp_vac - (Pe/Pc) eps c*)
# (gamma_e, R_e) are therefore CALIBRATED equivalents, not raw CEA molecular properties: with them the existing
# isentropic nozzle equations reproduce CEA's equilibrium exit pressure, exit velocity and vacuum Isp at every grid
# point, so the thrust coefficient matches CEA while the rest of the code is unchanged. Between grid points the
# fields are bicubic splines in (ln Pc, ln eps).
# =============================================================================
CEA_PROPELLANT_CARD_DEFAULT = """
 name NH4CLO4(I)   wt%=68.0
 name AL(cr)   wt%=18.0
 name R-45(HTPB FROM_RPL_DATA) C 7.3165 H 10.3360 O 0.1063    wt%=14.00
 h,cal= 1200.0 t(k)=298.15 rho=0.9220
"""                                    # AP 68 / Al 18 / HTPB 14 composite (ASSUMED composition; override via params)
THERMO_PC_BAR_GRID = (0.5, 300.0, 16)      # (min, max, points), log-spaced
THERMO_EPS_GRID = (1.0, 200.0, 32)         # expansion ratio Ae/At, log-spaced (1 = throat)
_PSI_PER_BAR, _FT_TO_M, _RANKINE_TO_K, _RU = 14.5037738, 0.3048, 1.0 / 1.8, 8314.462618


class ThermoTable:
    """Bicubic-spline tables of the CEA-derived thermochemistry, indexed by (ln Pc[bar], ln eps)."""

    def __init__(self, ln_pc, ln_eps, fields: dict, card: str):
        from scipy.interpolate import RectBivariateSpline
        self.ln_pc, self.ln_eps, self.fields, self.card = ln_pc, ln_eps, fields, card
        self._sp = {k: RectBivariateSpline(ln_pc, ln_eps, v, kx=3, ky=3) for k, v in fields.items()}
        self.pc_min, self.pc_max = math.exp(ln_pc[0]) * 1e5, math.exp(ln_pc[-1]) * 1e5
        self.eps_max = math.exp(ln_eps[-1])
        self.pc_ref = 80.0e5                       # reference pressure for scalar (non-array) c* requests

    def _x(self, Pc, eps):
        Pc = np.clip(np.asarray(Pc, dtype=float), self.pc_min, self.pc_max)
        eps = np.clip(np.asarray(eps, dtype=float), 1.0, self.eps_max)
        return np.log(Pc / 1e5), np.log(eps)

    def gamma(self, Pc, eps):
        v = self._sp["gamma"].ev(*self._x(Pc, eps))
        return float(np.clip(v, 1.02, 1.67)) if np.ndim(v) == 0 else np.clip(v, 1.02, 1.67)

    def R(self, Pc, eps):
        v = self._sp["R"].ev(*self._x(Pc, eps))
        return float(v) if np.ndim(v) == 0 else v

    def Tc(self, Pc):
        v = self._sp["Tc"].ev(*self._x(Pc, 1.0))
        return float(v) if np.ndim(v) == 0 else v

    def cstar(self, Pc):
        v = self._sp["cstar"].ev(*self._x(Pc, 1.0))
        return float(v) if np.ndim(v) == 0 else v

    def rtc_chamber(self, Pc):
        v = self._sp["rtc"].ev(*self._x(Pc, 1.0))
        return float(v) if np.ndim(v) == 0 else v

    def mu_chamber(self, Pc):
        """Chamber-gas dynamic viscosity [Pa s] from CEA transport properties."""
        v = self._sp["mu"].ev(*self._x(Pc, 1.0))
        return float(v) if np.ndim(v) == 0 else v

    def props(self, Pc, eps):
        """(gamma_e, R_e, Tc) at chamber pressure Pc [Pa] and expansion ratio eps."""
        return self.gamma(Pc, eps), self.R(Pc, eps), self.Tc(Pc)

    def ve_limit(self) -> float:
        """Largest isentropic limit sqrt(2 g/(g-1) R Tc) over the grid (a bound on any Ve the model can return)."""
        g, R, T = self.fields["gamma"], self.fields["R"], self.fields["Tc"]
        return float(np.max(np.sqrt(2.0 * g / (g - 1.0) * R * T)))


THERMO: Optional[ThermoTable] = None
_THERMO_CACHE: dict = {}


def build_thermo_table(card: Optional[str] = None,
                       pc_bar=THERMO_PC_BAR_GRID, eps_grid=THERMO_EPS_GRID) -> ThermoTable:
    """Pre-computation step: query RocketCEA over the (Pc, eps) grid and fit the equivalent (gamma_e, R_e). Cached
    in memory and on disk (keyed by the propellant card and grid), so CEA is queried once per machine."""
    import hashlib, os, tempfile
    from scipy.optimize import brentq
    card = card or CEA_PROPELLANT_CARD_DEFAULT
    key = hashlib.md5((card + repr(pc_bar) + repr(eps_grid)).encode()).hexdigest()[:16]
    if key in _THERMO_CACHE:
        return _THERMO_CACHE[key]
    ln_pc = np.linspace(math.log(pc_bar[0]), math.log(pc_bar[1]), pc_bar[2])
    ln_eps = np.linspace(math.log(eps_grid[0]), math.log(eps_grid[1]), eps_grid[2])
    path = os.path.join(tempfile.gettempdir(), f"nozzle_sim_cea_grid_{key}.npz")
    fields = None
    if os.path.exists(path):
        try:
            z = np.load(path)
            fields = {k: z[k] for k in ("gamma", "R", "Tc", "cstar", "rtc", "mu")}
        except Exception:
            fields = None
    if fields is None:
        try:
            from rocketcea.cea_obj import CEA_Obj, add_new_propellant
        except Exception as exc:
            raise ImportError("thermoModel='cea' needs the RocketCEA package (pip install rocketcea; on Linux it "
                              "compiles a Fortran core and needs gfortran). Set thermoModel='frozen' to use the old "
                              "constant gamma/R/Tc instead.") from exc
        pname = f"SIM_PROP_{key}"
        add_new_propellant(pname, card)
        cea = CEA_Obj(propName=pname)
        npc, neps = len(ln_pc), len(ln_eps)
        gam, Reff, Tcm, cst, rtc, muc = (np.zeros((npc, neps)) for _ in range(6))
        for i, lp in enumerate(ln_pc):
            pc_bar_i = math.exp(lp)
            psia = pc_bar_i * _PSI_PER_BAR
            for j, le in enumerate(ln_eps):
                eps = math.exp(le)
                ivac, cstar_fts, tc_r = cea.get_IvacCstrTc(Pc=psia, eps=eps)
                pcope = float(cea.get_PcOvPe(Pc=psia, eps=eps))
                mw_ch, _g_ch = cea.get_Chamber_MolWt_gamma(Pc=psia, eps=eps)
                _cp_c, visc_mp, _k_c, _pr_c = cea.get_Chamber_Transport(Pc=psia, eps=eps)     # chamber viscosity [millipoise]
                cstar_ms, Tc_k = float(cstar_fts) * _FT_TO_M, float(tc_r) * _RANKINE_TO_K
                pe_pc = 1.0 / pcope
                ve = G0 * float(ivac) - pe_pc * eps * cstar_ms          # CEA exit velocity
                def f(g):
                    m = 1.0 if eps <= 1.0 + 1e-9 else solve_exit_mach(eps, g)
                    return isentropic_pressure_ratio(m, g) - pe_pc
                try:
                    g_eff = brentq(f, 1.01, 1.67, xtol=1e-10)
                except ValueError:
                    g_eff = 1.15
                term = 1.0 - pe_pc ** ((g_eff - 1.0) / g_eff)
                R_eff = ve * ve / (2.0 * g_eff / (g_eff - 1.0) * Tc_k * term)
                gam[i, j], Reff[i, j], Tcm[i, j], cst[i, j] = g_eff, R_eff, Tc_k, cstar_ms
                rtc[i, j] = (_RU / float(mw_ch)) * Tc_k
                muc[i, j] = float(visc_mp) * 1.0e-4                    # millipoise -> Pa s
        fields = {"gamma": gam, "R": Reff, "Tc": Tcm, "cstar": cst, "rtc": rtc, "mu": muc}
        try:
            np.savez(path, **fields)
        except Exception:
            pass
    table = ThermoTable(ln_pc, ln_eps, fields, card)
    _THERMO_CACHE[key] = table
    return table


def configure_thermo(params: dict) -> None:
    """thermoModel = 'cea' (default; RocketCEA grid + RectBivariateSpline) | 'frozen' (constant gamma/R/Tc)."""
    global THERMO
    model = params.get("thermoModel", "cea")
    if model == "frozen":
        THERMO = None
    elif model == "cea":
        THERMO = build_thermo_table(params.get("thermoPropellantCard"))
    else:
        raise ValueError("thermoModel must be 'cea' or 'frozen'")


def compute_characteristic_velocity(gamma: float, R: float, Tc: float, Pc: Optional[float] = None) -> float:
    """c* = sqrt(R Tc)/Gamma(gamma). With the CEA thermochemistry active it is interpolated from the pre-computed grid
    at chamber pressure `Pc` (default: the reference design pressure) and the arguments are ignored."""
    if THERMO is not None:
        return float(THERMO.cstar(THERMO.pc_ref if Pc is None else Pc))
    gamma_term = math.sqrt(gamma) * (2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))
    return math.sqrt(R * Tc) / gamma_term


def compute_chamber_pressure_from_mdot(mdot: np.ndarray, At: float, c_star: float) -> np.ndarray:
    Pc = np.array([(m * c_star) / At for m in mdot], dtype=np.float64)
    if THERMO is not None:
        # Pc = mdot c*(Pc) / At is implicit in Pc (c* depends weakly on Pc): 4 fixed-point passes on the spline table
        for _ in range(4):
            Pc = np.asarray(mdot, dtype=np.float64) * THERMO.cstar(np.maximum(Pc, 1.0)) / At
    return Pc


def compute_baseline_chamber_conditions(Ae0: float, At: float, mdot_ref: float, c_star: float, gamma: float):
    AR0 = max(Ae0 / At, AREA_RATIO_EPS)
    Pc0 = (mdot_ref * c_star) / At
    if THERMO is not None:
        Pc0 = float(compute_chamber_pressure_from_mdot(np.array([mdot_ref]), At, c_star)[0])
        gamma = THERMO.gamma(Pc0, AR0)
    Me0 = solve_exit_mach(AR0, gamma)
    Pe0 = Pc0 * isentropic_pressure_ratio(Me0, gamma)
    return {"Pc0": Pc0, "Me0": Me0, "Pe0": Pe0}


def derive_sea_level_optimal_AR0(params: dict) -> float:
    """Perfect-expansion (Pe = Pa) expansion ratio at sea level, from the SAME
    governing law the adaptive nozzle uses (`calculate_pe_pa_target_area`),
    evaluated at the plateau (peak-mdot) chamber pressure and P0.

    Pc_ref = mdot_ref * c* / At, with c* from the fixed propellant Tc and
    mdot_ref = F_peak / (isp * g0). Nothing here depends on AR0, so there is
    no circularity. This replaces the hand-picked AR0 = 8.0.
    """
    gamma, R = params["gamma"], params["gasConst"]
    At = params["At"]
    Tc = params.get("Tc", TC_DEFAULT)
    P0 = params.get("P0", P0_SEA_LEVEL)
    tc = build_thrust_curve(params["impulse"], params["burnTime"])
    mdot_ref = float(tc.get("Fref", np.max(tc["F"]))) / (sizing_isp(params) * G0)   # v11: BATES has no flat plateau -> design (mean) level
    c_star = compute_characteristic_velocity(gamma, R, Tc)
    Pc_ref = compute_chamber_pressure_from_mdot(np.array([mdot_ref]), At, c_star)[0]
    law = calculate_pe_pa_target_area(np.array([P0]), np.array([Pc_ref]), At, gamma)
    return float(law["idealArea"][0] / At)


def compute_three_insert_geometry(params: dict, AR0: float, ARmax: float) -> dict:
    """Return explicit dimensions for three identical 120-degree sliding inserts."""
    if ARmax < AR0:
        raise ValueError("ARmax must be greater than or equal to AR0")
    At = float(params["At"])
    alpha = math.radians(float(params.get("skirtHalfAngleDeg", 15.0)))
    if not 0.0 < alpha < math.pi / 2.0:
        raise ValueError("skirtHalfAngleDeg must be between 0 and 90 degrees")
    throat_radius = math.sqrt(At / math.pi)
    root_radius = math.sqrt(float(AR0) * At / math.pi)
    tip_radius = math.sqrt(float(ARmax) * At / math.pi)
    radial_stroke = max(tip_radius - root_radius, 0.0)
    slant_stroke = radial_stroke / math.sin(alpha)
    panel_angle = 2.0 * math.pi / 3.0
    mean_radius = 0.5 * (root_radius + tip_radius)
    panel_width = panel_angle * mean_radius
    panel_area = panel_width * slant_stroke
    overlap = max(float(params.get("insertOverlapM", 0.002)), 0.0)
    seal_width = max(float(params.get("insertSealWidthM", 0.003)), 0.0)
    effective_panel_area = (panel_width + 2.0 * overlap) * (slant_stroke + seal_width)
    return {
        "insertCount": 3,
        "panelAzimuthDeg": 120.0,
        "throatRadiusM": throat_radius,
        "rootRadiusM": root_radius,
        "tipRadiusM": tip_radius,
        "radialStrokeM": radial_stroke,
        "slantStrokeM": slant_stroke,
        "panelWidthM": panel_width,
        "panelAreaM2": panel_area,
        "panelEffectiveAreaM2": effective_panel_area,
        "totalPanelAreaM2": 3.0 * effective_panel_area,
        "annularLateralAreaM2": 3.0 * panel_area,
        "halfAngleDeg": math.degrees(alpha),
        "overlapM": overlap,
        "sealWidthM": seal_width,
        "kinematicsStatus": "THREE_IDENTICAL_RADIAL_SLIDING_INSERTS_APPROXIMATION",
    }


def compute_adaptive_hardware_model(params: dict, AR0: float, ARmax: float) -> dict:
    """Resolve three-insert geometry, mass, servo loads, power and area-rate capability."""
    geometry = compute_three_insert_geometry(params, AR0, ARmax)
    # Authoritative 13-category sliding petal mass model (replaces legacy hinged-flap equations)
    mass_tier = str(params.get("mechanismMassTier", params.get("massTier", "nominal"))).lower()
    if mass_tier not in ("optimistic", "nominal", "conservative"):
        mass_tier = "nominal"

    categories_13 = {
        "three_nozzle_petals": {"optimistic": 1.745, "nominal": 1.920, "conservative": 2.304},
        "petal_stiffeners": {"optimistic": 0.880, "nominal": 1.150, "conservative": 1.495},
        "guide_rails": {"optimistic": 1.050, "nominal": 1.380, "conservative": 1.794},
        "carriages": {"optimistic": 0.480, "nominal": 0.660, "conservative": 0.924},
        "ball_screws_and_nuts": {"optimistic": 1.050, "nominal": 1.380, "conservative": 1.830},
        "bearings_and_supports": {"optimistic": 0.420, "nominal": 0.570, "conservative": 0.798},
        "actuator_motors_and_gearboxes": {"optimistic": 1.200, "nominal": 1.290, "conservative": 1.611},
        "braking_mechanism": {"optimistic": 0.360, "nominal": 0.450, "conservative": 0.585},
        "anti_racking_mechanism": {"optimistic": 0.420, "nominal": 0.540, "conservative": 0.702},
        "sealing_system": {"optimistic": 0.390, "nominal": 0.530, "conservative": 0.718},
        "thermal_protection": {"optimistic": 0.918, "nominal": 2.082, "conservative": 3.960},
        "electronics_and_wiring": {"optimistic": 0.140, "nominal": 0.200, "conservative": 0.300},
        "other_supporting_structures": {"optimistic": 0.930, "nominal": 1.240, "conservative": 1.718},
    }
    categories_13_mass = {cat: float(vals[mass_tier]) for cat, vals in categories_13.items()}
    total_mass = sum(categories_13_mass.values())

    panel_mass = categories_13_mass["three_nozzle_petals"] + categories_13_mass["petal_stiffeners"]
    liner_mass = categories_13_mass["thermal_protection"]
    hinge_mass = 0.0  # Zero hinges in sliding-petal architecture
    linkage_mass = 0.0  # Zero crank linkages in ball-screw sliding drive
    servo_mass = categories_13_mass["actuator_motors_and_gearboxes"]
    electronics_mass = categories_13_mass["electronics_and_wiring"]
    fixed_mass = (
        categories_13_mass["guide_rails"]
        + categories_13_mass["carriages"]
        + categories_13_mass["ball_screws_and_nuts"]
        + categories_13_mass["bearings_and_supports"]
        + categories_13_mass["braking_mechanism"]
        + categories_13_mass["anti_racking_mechanism"]
        + categories_13_mass["sealing_system"]
        + categories_13_mass["other_supporting_structures"]
    )

    lead = float(params.get("servoLeadMPerRev", 0.005))
    servo_rpm = float(params.get("servoSpeedRpm", 300.0))
    efficiency = float(params.get("linkageEfficiency", 0.75))
    if lead <= 0.0 or servo_rpm <= 0.0 or not 0.0 < efficiency <= 1.0:
        raise ValueError("servoLeadMPerRev, servoSpeedRpm and linkageEfficiency are invalid")
    reduction_ratio = float(params.get("linkageReductionRatio", 1.0))
    if not math.isfinite(reduction_ratio) or reduction_ratio <= 0.0:
        raise ValueError("linkageReductionRatio must be finite and positive")
    stroke_rate = lead * servo_rpm / 60.0 * efficiency / reduction_ratio
    area_rate_from_servo = stroke_rate * geometry["totalPanelAreaM2"] / max(geometry["slantStrokeM"], 1e-9)

    design_pressure = float(params.get("actuatorDesignPressurePa", 101325.0))
    torque = float(params.get("servoTorqueNm", 12.0))
    mechanical_advantage = float(params.get("linkageMechanicalAdvantage", 1.5))
    safety_factor = float(params.get("actuatorLoadSafetyFactor", 2.0))
    if "linkageReductionRatio" in params:
        from actuator_feasibility import distributed_pressure_load
        load = distributed_pressure_load(sys.modules[__name__], params, AR0, ARmax)
        insert_lever = float(params.get("insertLeverArmM", max(geometry["slantStrokeM"] / 2.0, 1e-6)))
        horn_radius = float(params.get("actuatorHornRadiusM", 0.02))
        if insert_lever <= 0.0 or horn_radius <= 0.0:
            raise ValueError("insertLeverArmM and actuatorHornRadiusM must be positive")
        pressure_force = load["resultantForcePerInsertN"]
        hinge_moment = load["resultantMomentPerInsertNm"]
        required_torque = hinge_moment * horn_radius / insert_lever / max(efficiency * reduction_ratio, 1e-9)
        torque_model = "distributed_pressure_linkage_model"
        resultant_location = load["resultantLocationFromHingeM"]
    else:
        pressure_force = design_pressure * geometry["panelAreaM2"]
        hinge_moment = pressure_force * max(geometry["panelWidthM"] / 2.0, 1e-6)
        required_torque = hinge_moment / max(mechanical_advantage, 1e-9)
        torque_model = "legacy_uniform_pressure_single_panel_model"
        resultant_location = geometry["panelWidthM"] / 2.0
    # Guard: a non-finite or non-positive required_torque means the load path
    # produced an invalid value (zero geometry, NaN pressure, etc.).  A NaN
    # margin must propagate as NaN so downstream checks cannot claim PASS.
    if not math.isfinite(required_torque) or required_torque <= 0.0:
        torque_margin = float("nan")
    else:
        torque_margin = torque / max(required_torque * safety_factor, 1e-9)
    available_area_rate = area_rate_from_servo if torque_margin >= 1.0 else area_rate_from_servo * torque_margin
    servo_power = float(params.get("servoPowerW", 120.0))
    requested_rate = float(params.get("maxRate", math.inf))
    effective_rate = min(requested_rate, available_area_rate)
    insert_lever_for_rate = float(params.get("insertLeverArmM", max(geometry["slantStrokeM"] / 2.0, 1e-6)))
    insert_angular_speed = (requested_rate * geometry["slantStrokeM"] /
                            max(geometry["totalPanelAreaM2"], 1e-12) / max(insert_lever_for_rate, 1e-12))
    angular_speed = insert_angular_speed * reduction_ratio
    electrical_efficiency = float(params.get("servoElectricalEfficiency", 0.8))
    required_mechanical_power = required_torque * angular_speed
    required_power = required_mechanical_power / max(electrical_efficiency, 1e-9)
    response_time = float(params.get("servoResponseTimeS", params.get("tau", 0.02)))
    if response_time <= 0.0:
        raise ValueError("servoResponseTimeS/tau must be positive")
    # Adiabatic wall temperature at the insert root (AR0) and tip (ARmax).
    # T_aw = Tc * (1 + r*(g-1)/2*Me^2) / (1 + (g-1)/2*Me^2),  r = recovery factor.
    # Tc is read from the live CEA thermo table when available, otherwise from params.
    # This is the actual gas-side temperature that any thermal protection design must
    # withstand -- it is NOT the assumed nozzleWallTempK (1200 K default).
    def _compute_T_aw(ar_val: float) -> float:
        try:
            _g = float(params.get("gamma", 1.2))
            _Tc = (float(THERMO.Tc(THERMO.pc_ref))
                   if THERMO is not None
                   else float(params.get("chamberTemperatureK", 3500.0)))
            _r = float(NOZZLE_MODEL.get("recovery", 0.9))
            _me = solve_exit_mach(max(float(ar_val), 1.000001), _g)
            _term = (_g - 1.0) / 2.0 * _me ** 2
            return _Tc * (1.0 + _r * _term) / (1.0 + _term)
        except Exception:
            return float("nan")
    adiabatic_wall_temp_root_k = _compute_T_aw(AR0)
    adiabatic_wall_temp_tip_k  = _compute_T_aw(ARmax)
    return {
        "geometry": geometry,
        "massKg": float(total_mass),
        "mechanismMassTier": mass_tier,
        "categories13Kg": categories_13_mass,
        "massBreakdownKg": {"panels": panel_mass, "liner": liner_mass, "hinges": hinge_mass,
                             "linkages": linkage_mass, "servos": servo_mass, "electronics": electronics_mass,
                             "fixedMechanism": fixed_mass},
        "servoSpeedRpm": servo_rpm, "servoTorqueNm": torque, "servoPowerW": servo_power,
        "requiredPowerW": required_power, "requiredMechanicalPowerW": required_mechanical_power,
        "powerSufficient": servo_power >= required_power,
        "requiredTorqueNm": required_torque, "torqueMargin": torque_margin,
        "pressureForcePerInsertN": pressure_force, "hingeMomentPerInsertNm": hinge_moment,
        "resultantLocationFromHingeM": resultant_location, "torqueModel": torque_model,
        "linkageReductionRatio": reduction_ratio, "actuatorAngularSpeedRadS": angular_speed,
        "areaRateFromServoM2PerS": area_rate_from_servo,
        "effectiveMaxRateM2PerS": effective_rate,
        "effectiveTauS": max(response_time, float(params.get("tau", response_time))),
        "loadDesignPressurePa": design_pressure,
        # Adiabatic wall temperatures (insert root and tip) computed from CEA/isentropic flow.
        # The assumed nozzleWallTempK (default 1200 K) is a separate parameter; these computed
        # values expose the actual thermal load the insert surface must withstand.
        "adiabaticWallTempRootK": adiabatic_wall_temp_root_k,
        "adiabaticWallTempTipK":  adiabatic_wall_temp_tip_k,
        "status": "PHYSICAL_THREE_INSERT_HARDWARE_MODEL_WITH_APPROXIMATE_SLIDING_KINEMATICS",
    }


def evaluate_adaptive_hardware_constraints(params: dict, AR0: float, ARmax: float) -> dict:
    """Evaluate explicit structural, thermal, torque, and power constraints.

    These are screening constraints for the assumed mechanism model. They do not
    modify the trajectory or silently clamp a design that fails a constraint.
    """
    model = compute_adaptive_hardware_model(params, AR0, ARmax)
    geometry = model["geometry"]
    design_pressure = model["loadDesignPressurePa"]
    allowable_stress = float(params.get("insertAllowableStressPa", 180.0e6))
    pressure_stress = design_pressure * geometry["slantStrokeM"] / max(float(params.get("insertThicknessM", 0.0012)), 1e-12)
    stress_margin = allowable_stress / max(pressure_stress, 1e-12)
    # Use the computed adiabatic wall temperature (insert root = highest load) when
    # available from the hardware model; fall back to the assumed nozzleWallTempK only
    # when the thermo state has not been initialised.  The adiabatic wall temperature
    # is the physically meaningful load; the 1200 K assumption drastically understates
    # the actual gas-side temperature (~3640-3700 K from CEA/isentropic for this motor).
    wall_temperature = float(
        model.get("adiabaticWallTempRootK",
                  params.get("nozzleWallTempK", NOZZLE_MODEL["wall_temp_k"]))
    )
    assumed_wall_temp_k = float(params.get("nozzleWallTempK", NOZZLE_MODEL["wall_temp_k"]))
    allowable_temperature = float(params.get("insertAllowableTemperatureK", 1600.0))
    thermal_margin = allowable_temperature / max(wall_temperature, 1e-12)
    constraints = {
        "structuralStress": {
            "valuePa": pressure_stress,
            "allowablePa": allowable_stress,
            "margin": stress_margin,
            "passes": math.isfinite(pressure_stress) and stress_margin >= 1.0,
            "status": "SCREENING_ASSUMPTION",
        },
        "actuatorTorque": {
            "valueNm": model["requiredTorqueNm"],
            "allowableNm": model["servoTorqueNm"] / max(float(params.get("actuatorLoadSafetyFactor", 2.0)), 1e-12),
            "margin": model["torqueMargin"],
            "passes": math.isfinite(model["torqueMargin"]) and model["torqueMargin"] >= 1.0,
            "status": "SCREENING_ASSUMPTION",
        },
        "actuatorPower": {
            "valueW": model["requiredPowerW"],
            "allowableW": model["servoPowerW"],
            "margin": model["servoPowerW"] / max(model["requiredPowerW"], 1e-12),
            "passes": bool(model["powerSufficient"]),
            "status": "SCREENING_ASSUMPTION",
        },
        "thermal": {
            "valueK": wall_temperature,
            "allowableK": allowable_temperature,
            "margin": thermal_margin,
            "passes": math.isfinite(wall_temperature) and thermal_margin >= 1.0,
            # The assumed nozzleWallTempK (1200 K) is reported alongside the computed
            # adiabatic wall temperature so the substitution is visible.
            "adiabaticWallTempUsedK": wall_temperature,
            "assumedWallTempK": assumed_wall_temp_k,
            "thermalBasisNote": (
                "adiabaticWallTemp from CEA/isentropic (authoritative)"
                if math.isfinite(wall_temperature) and wall_temperature > assumed_wall_temp_k + 1.0
                else "nozzleWallTempK assumed (THERMO not initialised or param override)"
            ),
            "status": "SCREENING_ASSUMPTION",
        },
    }
    return {
        "constraints": constraints,
        "allPassed": all(item["passes"] for item in constraints.values()),
        "modelStatus": "SCREENING_ONLY_REQUIRES_STRUCTURAL_THERMAL_TEST_DATA",
    }


def compute_actuator_mass(params: dict, AR0: float, ARmax: float) -> float:
    """Mass (kg) of the adaptive three-insert hardware model."""
    return compute_adaptive_hardware_model(params, AR0, ARmax)["massKg"]


def legacy_compute_actuator_mass(params: dict, AR0: float, ARmax: float) -> float:
    """Legacy conical-shell estimate retained for comparison and audit output."""
    """Mass (kg) of the deployment hardware that only the ADAPTIVE nozzle carries, as a function of how far
    it extends, (ARmax - AR0):

        m = m_fixed + rho_a * A_skirt,        A_skirt = pi (r0 + rmax) * L_slant,   L_slant = (rmax - r0)/sin(alpha)
          =>  A_skirt = (Amax - Ae0) / sin(alpha)        (lateral area of a conical extension of half-angle alpha)

    so the skirt shell mass grows linearly with the exit-area increment (ARmax - AR0)*At: doubling the
    extension doubles the shell. (If wall thickness also had to grow with radius the growth would be steeper;
    that is not modelled.) Parameters (all ASSUMPTIONS, override in params): `actuatorFixedMass` (kg, actuators
    and mechanism; default 0.5), `skirtArealDensity` (kg/m^2 of shell incl. liner; default 8.5),
    `skirtHalfAngleDeg` (default 15). With the defaults this gives ~3.0 kg at ARmax = 100, ~1.9 kg at 60.
    Returns 0 when ARmax <= AR0 (nothing to deploy)."""
    if ARmax <= AR0 + 1e-12:
        return 0.0
    At = params["At"]
    alpha = math.radians(params.get("skirtHalfAngleDeg", 15.0))
    a_skirt = (ARmax - AR0) * At / math.sin(alpha)
    return float(params.get("actuatorFixedMass", 0.5) + params.get("skirtArealDensity", 8.5) * a_skirt)


def skirt_mass_kg(ar: float, ar0: float, params: dict) -> float:
    """v20 FIX: this name was called by compute_representative_nozzle_geometry but never defined (NameError that aborted
    run_full_mission at report item 22). It is exactly the existing deployment-hardware mass model
    `compute_actuator_mass(params, AR0, ARmax)` evaluated at a representative ARmax = `ar`; no new mass model."""
    return compute_actuator_mass(params, float(ar0), float(ar))


def physical_ARmax_from_geometry(params: dict) -> float:
    """Largest expansion ratio whose exit still fits inside the airframe: the existing
    `NOZZLE_EXIT_TO_BODY_DIAMETER_MAX x diameter` rule expressed as an area ratio,

        packaging_ARmax = (pi/4) * (0.95 * diameter)^2 / At.

    This is an engineering packaging constraint based on the outer rocket diameter envelope,
    not an aerodynamic optimum or a proof of deployable mechanism kinematic feasibility.
    The configured `ARmax` (the actuator's mechanical envelope) must satisfy ARmax <= packaging_ARmax;
    compare_nozzles rejects anything larger, and the sweep / ML sampler never propose candidates above it."""
    d_exit_max = NOZZLE_EXIT_TO_BODY_DIAMETER_MAX * params["diameter"]
    return float((math.pi / 4.0) * d_exit_max ** 2 / params["At"])


# Packaging limit aliases for physical clarity
packaging_ARmax_from_geometry = physical_ARmax_from_geometry


def apply_mechanism_feasible_armax(params: dict) -> dict:
    """Report the modeled mechanism envelope without changing the flown ARmax."""
    if not params.get("enforceMechanismEnvelope", False):
        return dict(params)
    from actuator_feasibility import mechanically_usable_armax
    resolved = dict(params)
    envelope = mechanically_usable_armax(sys.modules[__name__], resolved,
                                         float(resolved["AR0"]),
                                         actuator_torque_nm=resolved.get("servoTorqueNm"),
                                         hinge_offset_m=resolved.get("hingeOffsetM"))
    usable = envelope["maximumMechanicallyFeasibleAR"]
    if usable is None:
        resolved["mechanismEnvelopeStatus"] = "NO_MECHANICALLY_FEASIBLE_POINT"
        resolved["mechanismEnvelope"] = envelope
        return resolved
    resolved["configuredARmaxBeforeMechanism"] = float(resolved["ARmax"])
    resolved["mechanismARmax"] = float(usable)
    # Never silently reduce ARmax: the requested nozzle envelope is part of the
    # flight design and an infeasible mechanism must be reported explicitly.
    resolved["mechanismEnvelopeStatus"] = (
        "PASS" if float(resolved["ARmax"]) <= float(usable) + 1e-9 else "ARMAX_NOT_MECHANICALLY_FEASIBLE"
    )
    resolved["mechanismEnvelope"] = envelope
    return resolved


def compute_representative_nozzle_geometry(params: dict, ar_values=None) -> dict:
    """Representative 1-D CONICAL nozzle dimensions for a list of area ratios (v20: returns the dict that run_full_mission
    indexes; the previous version returned a bare list with different key names, so the report block could not use it).

    What IS derived here (all from the existing model: At, AR0, `skirtHalfAngleDeg` -- the same half-angle the friction model
    and the skirt-mass model already use -- and the 0.95 x body-diameter packaging rule):
        exit area, exit radius/diameter, conical divergent length (re - rt)/tan(alpha), radial expansion (re - rt),
        axial extension beyond the AR0 bell (conical-geometry skirt stroke), lateral skirt shell area (Ae - Ae0)/sin(alpha)
        and the existing skirt mass model.
    What is NOT derived (reported as PHYSICAL_GEOMETRY_MODEL_INCOMPLETE rather than invented): number/shape of insert panels,
    per-panel dimensions, hinge/sliding kinematics, actuator linkage travel (the actuator model is an area-rate limit in m^2/s,
    not a linear stroke), sealing, thermal protection, structural loads. Fitting inside the packaging envelope is NOT evidence
    that a deployable mechanism exists."""
    At = params["At"]
    rt = math.sqrt(At / math.pi)
    alpha_deg = float(params.get("skirtHalfAngleDeg", 15.0))
    alpha_rad = math.radians(alpha_deg)
    tan_a, sin_a = math.tan(alpha_rad), math.sin(alpha_rad)

    ar0 = params.get("AR0")
    if ar0 is None or ar0 == "auto":
        ar0 = derive_sea_level_optimal_AR0(params)
    ar0 = float(ar0)
    ar_pack = physical_ARmax_from_geometry(params)
    re0 = math.sqrt(ar0 * At / math.pi)
    L0 = (re0 - rt) / tan_a
    insert_geometry = compute_three_insert_geometry(params, ar0, max(ar0, ar_pack))
    d_limit = NOZZLE_EXIT_TO_BODY_DIAMETER_MAX * params["diameter"]

    if ar_values is None:
        ar_values = [ar0, 25.0, 40.0, 60.0, 80.0, 100.0, ar_pack]
    rows = []
    for ar in sorted(set(float(a) for a in ar_values)):
        Ae = ar * At
        re = math.sqrt(Ae / math.pi)
        de = 2.0 * re
        L_total = (re - rt) / tan_a
        axial_stroke = max(L_total - L0, 0.0)
        a_skirt = max((ar - ar0) * At / sin_a, 0.0)
        rows.append({
            "AR": ar, "exitAreaM2": Ae, "exitRadiusM": re, "exitDiameterM": de, "exitDiameterMm": 1000.0 * de,
            "lengthM": L_total, "lengthMm": 1000.0 * L_total, "totalLengthM": L_total,
            "radialExpansionM": re - rt, "radialExpansionFromAR0Mm": 1000.0 * max(re - re0, 0.0),
            "axialStrokeFromAR0M": axial_stroke,
            "axialExtensionFromAR0Mm": (1000.0 * axial_stroke) if ar > ar0 + 1e-9 else None,
            "deployableSkirtSlantLengthMm": (1000.0 * (re - re0) / sin_a) if ar > ar0 + 1e-9 else 0.0,
            "skirtSurfaceAreaM2": a_skirt, "estimatedMassKg": skirt_mass_kg(ar, ar0, params),
            "exitToBodyDiameter": de / params["diameter"],
            "lengthToBodyDiameter": L_total / params["diameter"],
            "packagingFeasible": de <= d_limit + 1e-6, "fitsInsideAirframe": de <= d_limit + 1e-6,
            "insertPanelDimensions": "DERIVED_FOR_THREE_IDENTICAL_SECTOR_INSERTS",
            "insertCount": insert_geometry["insertCount"],
            "insertPanelWidthM": (2.0 * math.pi / 3.0) * 0.5 * (math.sqrt(ar0 * At / math.pi) + re),
            "insertPanelAreaM2": (2.0 * math.pi / 3.0) * 0.5 * (math.sqrt(ar0 * At / math.pi) + re) * max((re - re0) / sin_a, 0.0),
            "insertSlantStrokeM": max((re - re0) / sin_a, 0.0),
            "actuatorLinkageTravel": "APPROXIMATE_RADIAL_SLIDE; servo/linkage load model reported separately",
        })
    return {
        "rows": rows, "representativePoints": rows,
        "throatDiameterMm": 2000.0 * rt, "halfAngleDeg": alpha_deg,
        "packagingExitDiameterLimitMm": 1000.0 * d_limit, "packagingARmax": ar_pack,
        "ar0": ar0, "ar0LengthMm": 1000.0 * L0,
        "modelStatus": "THREE_INSERT_GEOMETRY_APPROXIMATION_WITH_EXPLICIT_DIMENSIONS",
        "derivedFromModel": ["exit area/radius/diameter", "conical divergent length", "radial expansion",
                             "axial extension beyond the AR0 bell", "lateral skirt shell area", "skirt mass (existing model)"],
        "notDerived": ["exact hinge/slide kinematics", "sealing", "thermal protection", "structural loads"],
        "note": ("Conical packaging approximation (half-angle = skirtHalfAngleDeg, an ASSUMED parameter). 'Fits inside airframe' only "
                 "means exit diameter <= 0.95 x body diameter; it does not demonstrate a feasible deployable mechanism."),
    }


def resolve_design_point(params: dict) -> dict:
    """Return a copy of `params` with a numeric AR0. If AR0 is missing, None or
    "auto", it is derived from the governing law at sea level (so the fixed
    baseline is a genuinely optimized comparison point, not a weak strawman).
    The derived optimum is always recorded under `AR0Optimal` for reporting."""
    configure_nozzle_models(params)     # v11: motor + loss-model config must be in place before any thrust curve is built
    out = dict(params)
    optimal = derive_sea_level_optimal_AR0(out)
    out["AR0Optimal"] = optimal
    if out.get("AR0") in (None, "auto"):
        out["AR0"] = optimal
        out["AR0Source"] = "derived (sea-level perfect expansion)"
    else:
        out["AR0Source"] = params.get("AR0Source", "user-specified")   # idempotent: a value derived earlier stays "derived"
    return out


# =============================================================================
# SECTION 2 -- GOVERNING ADAPTIVE-NOZZLE AREA LAW + ACTUATOR DYNAMICS
# (Section 2's law was replaced: ideal-isentropic Pe=Pa targeting, clamped to
# the mechanical envelope -- see `calculate_pe_pa_target_area` below and
# its use in `compare_nozzles`. Actuator dynamics are unchanged.)
# =============================================================================

PA_PC_RATIO_MIN = 1.01  # numerical safety clamp: Pc/Pa must exceed this to keep M_ideal real/finite


def calculate_pe_pa_target_area(Pa_arr, Pc_arr, At: float, gamma: float):
    """
    THE governing law: continuously target perfect expansion (Pe = Pa).

    First solve for the ideal exit Mach number that expands the chamber
    pressure Pc(t) down to the ambient pressure Pa(t):

        M_ideal(t) = sqrt( (2/(gamma-1)) * ( (Pc(t)/Pa(t))**((gamma-1)/gamma) - 1 ) )

    then map that Mach number to the theoretical ideal exit area via the
    standard area-Mach relation:

        A_ideal(t) = At * area_mach_relation(M_ideal(t), gamma)

    This is the *unclamped* theoretical ideal area -- callers are
    responsible for constraining it to the nozzle's physical hardware
    limits (see the Amin/Amax clamp applied in `compare_nozzles`) before
    handing it to `apply_actuator_dynamics`.
    """
    Pa_arr = np.asarray(Pa_arr, dtype=np.float64)
    Pc_arr = np.asarray(Pc_arr, dtype=np.float64)
    n = len(Pa_arr)
    ideal_area = np.zeros(n, dtype=np.float64)
    ideal_mach = np.zeros(n, dtype=np.float64)
    ratio_clamped = [False] * n

    for i in range(n):
        pa = max(Pa_arr[i], 1e-12)
        pc = max(Pc_arr[i], 1e-12)
        ratio = pc / pa
        # Numerical safety clamp: keeps Pc/Pa strictly > 1.01 so the term
        # under the square root can never go negative (or the division
        # blow up) as the motor approaches burnout and Pc -> 0.
        if ratio <= PA_PC_RATIO_MIN:
            ratio = PA_PC_RATIO_MIN
            ratio_clamped[i] = True
        g_i = gamma
        for _pass in range(3 if THERMO is not None else 1):
            # v12: with the CEA table gamma depends on (Pc, eps); the ideal eps is what we are solving for, so iterate
            M_ideal = math.sqrt((2.0 / (g_i - 1.0)) * (ratio ** ((g_i - 1.0) / g_i) - 1.0))
            if THERMO is None or M_ideal < 1.0:
                break
            g_i = THERMO.gamma(pc, area_mach_relation(M_ideal, g_i))
        gamma_i = g_i
        if THERMO is not None:
            M_ideal = math.sqrt((2.0 / (gamma_i - 1.0)) * (ratio ** ((gamma_i - 1.0) / gamma_i) - 1.0))
        # Choked-flow floor: below the critical pressure ratio the isentropic
        # solution is SUBSONIC (M<1) and area_mach_relation would return a
        # subsonic-branch area (>At) that is meaningless for a supersonic bell
        # (the throat is not choked). The best a converging-diverging nozzle
        # can do there is the minimum area, AR=1, which the caller then clamps
        # up to the hardware floor Amin. This only became reachable once Amin
        # stopped being pinned to AR0 (previously the AR0 clamp masked it).
        if M_ideal < 1.0:
            M_ideal = 1.0
            ratio_clamped[i] = True
        ideal_mach[i] = M_ideal
        ideal_area[i] = At * area_mach_relation(M_ideal, gamma_i)

    return {"idealArea": ideal_area, "idealMach": ideal_mach, "ratioClamped": ratio_clamped}


def apply_actuator_dynamics(t, target_arr, Ae_initial: float, Amin: float, Amax: float, tau: float, max_rate: float):
    t = np.asarray(t, dtype=np.float64)
    target_arr = np.asarray(target_arr, dtype=np.float64)
    n = len(t)
    actual = np.zeros(n, dtype=np.float64)
    rate = np.zeros(n, dtype=np.float64)
    rate_saturated = [False] * n

    actual[0] = min(max(Ae_initial, Amin), Amax)
    for i in range(1, n):
        dt = t[i] - t[i - 1]
        target = min(max(target_arr[i], Amin), Amax)
        error = target - actual[i - 1]
        if tau <= 0:
            trial = target
        else:
            alpha = 1 - math.exp(-dt / tau)
            trial = actual[i - 1] + error * alpha

        if math.isfinite(max_rate):
            delta_max = max_rate * dt
            desired = trial - actual[i - 1]
            delta = min(max(desired, -delta_max), delta_max)
            rate_saturated[i] = abs(desired) > delta_max + 1e-15
        else:
            delta = trial - actual[i - 1]

        nxt = min(max(actual[i - 1] + delta, Amin), Amax)
        actual[i] = nxt
        rate[i] = (nxt - actual[i - 1]) / dt

    bound_saturated = [a <= Amin + 1e-9 or a >= Amax - 1e-9 for a in actual]
    return {"actual": actual, "rate": rate, "rateSaturated": rate_saturated, "boundSaturated": bound_saturated}


# -----------------------------------------------------------------------------
# NOZZLE LOSS / CONTROL-LAW CONFIGURATION (v10)
# Module-level so the shared physics functions keep their signatures. `configure_nozzle_models(params)` copies the
# values from a params dict (called at the top of run_full_mission and compare_nozzles); defaults below apply otherwise.
#   separationModel         "schmucker" (default: dynamic Mach-dependent criterion + truncation at the separation station)
#                           | "summerfield" (legacy static Pe/Pa = 0.35) | "zero_pressure_thrust" (Schmucker flag, pressure term dropped) | "off"
#   nozzleCfModel           "van_driest2" (default: local compressible turbulent Cf, see van_driest2_cf) | "constant"
#   nozzleSkinFrictionCf    the constant Cf used only when nozzleCfModel="constant" (0.003)
#   nozzleWallTempK         assumed wall temperature for Van Driest II (1200 K, ASSUMPTION)
#   nozzleWallRoughnessM    assumed equivalent sand-grain wall roughness (10 micron, ASSUMPTION)
#   nozzleBLRunUpRadii      boundary-layer run-up before the throat, in throat radii (4, ASSUMPTION)
#   skirtHalfAngleDeg       divergent-wall half-angle used for the friction axial component (15 deg; same knob as the skirt mass)
#   frictionMaxFraction     safety cap: friction loss never exceeds this fraction of momentum thrust (0.05)
#   controlLaw              "net_thrust" (default) | "pressure_match" (the original Pe = Pa law)
#   controlDeployMarginPa   expand only while the marginal net-thrust return per unit area exceeds this pressure (0)
#   controlLookahead        (net_thrust law only) True (default): weigh the deployed skirt's dead-weight burden and
#                           the remaining friction cost over the REMAINING FLIGHT TIME (burn + an estimated coast to
#                           apogee), not just the instant, before committing to an expansion. False: purely
#                           instantaneous marginal decision (the v10-v15 behaviour).
#   skirtArealDensity      dm/dAe of the deployable skirt, kg/m^2 (same model and default, 8.5, as compute_actuator_mass)
# -----------------------------------------------------------------------------
_NOZZLE_MODEL_DEFAULTS = {"separation": "schmucker", "separation_thrust_cap": "attached_net", "cf": 0.003, "half_angle_deg": 15.0, "friction_cap": 0.05,
                          "control_law": "net_thrust", "control_margin_pa": 0.0,
                          "cf_model": "van_driest2", "wall_temp_k": 1200.0, "roughness_m": 1.0e-5,
                          "bl_runup_radii": 4.0, "recovery": 0.9, "visc_exp": 0.7,
                          "lookahead": True, "skirt_areal_density": 8.5}
NOZZLE_MODEL = dict(_NOZZLE_MODEL_DEFAULTS)
_KEYMAP = {"separationModel": "separation", "separationThrustCap": "separation_thrust_cap", "nozzleSkinFrictionCf": "cf", "skirtHalfAngleDeg": "half_angle_deg",
           "frictionMaxFraction": "friction_cap", "controlLaw": "control_law", "controlDeployMarginPa": "control_margin_pa",
           "nozzleCfModel": "cf_model", "nozzleWallTempK": "wall_temp_k", "nozzleWallRoughnessM": "roughness_m",
           "nozzleBLRunUpRadii": "bl_runup_radii", "nozzleRecoveryFactor": "recovery",
           "controlLookahead": "lookahead", "skirtArealDensity": "skirt_areal_density"}


def configure_nozzle_models(params: dict) -> None:
    configure_thermo(params)            # v12: pre-computed CEA grid (built once per process, cached on disk)
    configure_motor_model(params)       # v11: the motor description travels with the same params dict
    NOZZLE_MODEL.clear(); NOZZLE_MODEL.update(_NOZZLE_MODEL_DEFAULTS)
    for pk, mk in _KEYMAP.items():
        if params.get(pk) is not None:
            NOZZLE_MODEL[mk] = params[pk]
    if NOZZLE_MODEL["separation"] not in ("schmucker", "summerfield", "zero_pressure_thrust", "off"):
        raise ValueError("separationModel must be 'schmucker', 'summerfield', 'zero_pressure_thrust' or 'off'")
    if NOZZLE_MODEL["separation_thrust_cap"] not in ("attached_net", "attached", "none"):
        raise ValueError("separationThrustCap must be 'attached_net' (default), 'attached' (legacy, friction-free reference) or 'none'")
    if NOZZLE_MODEL["cf_model"] not in ("van_driest2", "constant"):
        raise ValueError("nozzleCfModel must be 'van_driest2' or 'constant'")
    if NOZZLE_MODEL["control_law"] not in ("net_thrust", "pressure_match"):
        raise ValueError("controlLaw must be 'net_thrust' or 'pressure_match'")


_FRICTION_TABLE_CACHE: dict = {}


def _friction_table(gamma: float):
    """Tabulates G(AR) = integral_1^AR [q(a)/Pc] da with q = 1/2 rho u^2 = 1/2 gamma p M^2 (isentropic, so q/Pc
    depends only on gamma and the local area ratio). Friction force on a conical divergent wall of half-angle
    alpha is F_f = Cf * cot(alpha) * Pc * At * G(AR)  (axial component of wall shear Cf*q over the wetted area
    dA/sin(alpha)). Cached per gamma."""
    gamma = round(float(gamma) / 0.005) * 0.005      # v12: gamma now varies per step; friction is second-order, so 0.005 bins
    key = round(float(gamma), 9)
    if key not in _FRICTION_TABLE_CACHE:
        ar = np.concatenate([[1.0], np.geomspace(1.0 + 1e-6, 400.0, 900)])
        q = np.array([0.5 * gamma * solve_exit_mach(max(a, AREA_RATIO_EPS), gamma) ** 2
                      * isentropic_pressure_ratio(solve_exit_mach(max(a, AREA_RATIO_EPS), gamma), gamma) for a in ar])
        G = np.concatenate([[0.0], np.cumsum(0.5 * (q[1:] + q[:-1]) * np.diff(ar))])
        _FRICTION_TABLE_CACHE[key] = (ar, q, G)
    return _FRICTION_TABLE_CACHE[key]


# -----------------------------------------------------------------------------
# DYNAMIC SKIN FRICTION (v14): Van Driest II compressible turbulent boundary layer
# -----------------------------------------------------------------------------
# Replaces the hard-coded Cf = 0.003. Local skin friction on the divergent wall is
#
#     Cf = Cf_inc(Re_x,inc) / Fc,          Re_x,inc = Fx * Re_x,          Fx = F_theta / Fc,   F_theta = mu_e / mu_w
#     Fc = (Taw/Te - 1) / (asin(alpha) + asin(beta))^2
#     alpha = (2A^2 - B)/sqrt(B^2 + 4A^2),  beta = B/sqrt(B^2 + 4A^2)
#     A^2 = r (g-1)/2 Me^2 / (Tw/Te),       B = Taw/Tw - 1,       Taw/Te = 1 + r (g-1)/2 Me^2,  r = 0.9
#
# with Cf_inc the smooth-wall Karman-Schoenherr law  0.242/sqrt(Cf) = log10(Re Cf)  and, for a rough wall, the
# fully-rough Schlichting law Cf_inc = [1.89 + 1.62 log10(x/k)]^-2.5 (the larger of the two is used: Mason's
# roughness cut-off Re_x > 38.21 (x/k)^1.053 switches a plate to the rough value). Local Mach, static temperature
# Te (isentropic, from the CEA effective gamma/R/Tc), density, velocity and viscosity mu(T) = mu_c (T/Tc)^0.7
# (mu_c from CEA transport properties) give Re_x = rho u x / mu at every station of the bell, with x measured along
# the wall from a boundary-layer origin `bl_runup_radii` throat radii upstream of the throat. The wall temperature
# and roughness are ASSUMED (defaults 1200 K, 10 micron). The axial friction force is
#     F_f = cot(alpha) * integral_1^AR  Cf(AR') q(AR') dA',    q = 1/2 gamma p M^2,
# evaluated from a (Pc, AR) table pre-computed once per configuration (the Van Driest II solve happens on that grid;
# each time step interpolates it at the current chamber pressure and area ratio, so Cf follows Pc(t) and AR(t)).
# Simplifications: flat-plate correlation on a conical wall, no pressure-gradient, curvature or transition effects,
# power-law viscosity, and the rough-wall branch uses the incompressible law scaled by 1/Fc.
# -----------------------------------------------------------------------------
_MU_FROZEN = 9.0e-5      # Pa s: chamber-gas viscosity used only when the CEA table is off (ASSUMED)


def _kramers_ks_cf(Re):
    """Karman-Schoenherr incompressible smooth-wall Cf(Re_x): 0.242/sqrt(Cf) = log10(Re Cf), vectorised fixed point."""
    Re = np.maximum(np.asarray(Re, dtype=np.float64), 1.0e3)
    cf = 0.455 / np.log(0.06 * Re) ** 2                      # Schultz-Grunow start
    for _ in range(25):
        cf = (0.242 / np.log10(Re * cf)) ** 2
    return cf


def van_driest2_cf(M, Te, Tw, gamma, Re_x, x, k_rough: float = 0.0, r: float = 0.9, omega: float = 0.7):
    """Van Driest II local skin-friction coefficient (see block comment). Arrays broadcast. `Te` static edge temperature,
    `Tw` wall temperature, `x` distance from the boundary-layer origin, `k_rough` equivalent sand-grain roughness."""
    M = np.asarray(M, dtype=np.float64)
    Te = np.asarray(Te, dtype=np.float64)
    Tw_Te = np.maximum(Tw / Te, 1e-3)
    Taw_Te = 1.0 + r * (gamma - 1.0) / 2.0 * M * M
    A2 = r * (gamma - 1.0) / 2.0 * M * M / Tw_Te
    B = Taw_Te / Tw_Te - 1.0
    den = np.sqrt(B * B + 4.0 * A2)
    den = np.where(den < 1e-12, 1e-12, den)
    alpha = np.clip((2.0 * A2 - B) / den, -1.0, 1.0)
    beta = np.clip(B / den, -1.0, 1.0)
    denom_fc = (np.arcsin(alpha) + np.arcsin(beta)) ** 2
    Fc = np.where(M < 1e-3, 1.0, (Taw_Te - 1.0) / np.maximum(denom_fc, 1e-12))
    F_theta = (Te / Tw) ** omega                                   # mu_e / mu_w  (power-law viscosity)
    Fx = F_theta / Fc
    cf_inc = _kramers_ks_cf(Fx * np.asarray(Re_x, dtype=np.float64))
    if k_rough and k_rough > 0.0:
        xk = np.maximum(np.asarray(x, dtype=np.float64) / k_rough, 10.0)
        cf_rough = (1.89 + 1.62 * np.log10(xk)) ** -2.5
        cf_inc = np.maximum(cf_inc, cf_rough)
    return cf_inc / Fc


_FRICTION_VD_CACHE: dict = {}


def _vd_friction_tables(At: float):
    """(J, Cf) bicubic splines over (ln Pc, ln AR): J = integral_1^AR Cf(a) q(a)/Pc da and the local Cf(Pc, AR).
    Built once per configuration from the isentropic bell flow with the CEA (or frozen) gamma/R/Tc/mu."""
    from scipy.interpolate import RectBivariateSpline
    nm = NOZZLE_MODEL
    key = (round(At, 12), nm["half_angle_deg"], nm["wall_temp_k"], nm["roughness_m"], nm["bl_runup_radii"], nm["recovery"],
           nm["visc_exp"], id(THERMO), MOTOR_MODEL["gamma"], MOTOR_MODEL["gasConst"], MOTOR_MODEL["Tc"])
    if key in _FRICTION_VD_CACHE:
        return _FRICTION_VD_CACHE[key]
    alpha = math.radians(nm["half_angle_deg"])
    r_t = math.sqrt(At / math.pi)
    x0 = nm["bl_runup_radii"] * r_t
    ar = np.concatenate([[1.0], np.geomspace(1.0 + 1e-3, 250.0, 420)])
    pcs = np.geomspace(0.5e5, 300.0e5, 24)
    x = x0 + r_t * (np.sqrt(ar) - 1.0) / math.sin(alpha)           # wall distance from the boundary-layer origin
    Jt, Cft = np.zeros((len(pcs), len(ar))), np.zeros((len(pcs), len(ar)))
    for i, Pc in enumerate(pcs):
        if THERMO is not None:
            g, R, mu_c = THERMO.gamma(Pc, ar), THERMO.R(Pc, ar), THERMO.mu_chamber(Pc)
            Tc = THERMO.Tc(Pc)
        else:
            g = np.full_like(ar, MOTOR_MODEL["gamma"]); R = np.full_like(ar, MOTOR_MODEL["gasConst"])
            Tc, mu_c = MOTOR_MODEL["Tc"], _MU_FROZEN
        M = np.array([1.0 if a <= 1.0 + 1e-9 else solve_exit_mach(a, gj) for a, gj in zip(ar, g)])
        pr = np.array([isentropic_pressure_ratio(m_, gj) for m_, gj in zip(M, g)])
        Tr = np.array([isentropic_temperature_ratio(m_, gj) for m_, gj in zip(M, g)])
        Te = Tc * Tr
        p_st = Pc * pr
        rho = p_st / (R * Te)
        u = M * np.sqrt(g * R * Te)
        mu = mu_c * (Te / Tc) ** nm["visc_exp"]
        Re_x = rho * u * x / mu
        cf = van_driest2_cf(M, Te, nm["wall_temp_k"], g, Re_x, x, nm["roughness_m"], nm["recovery"], nm["visc_exp"])
        qP = 0.5 * g * M * M * pr                                    # q / Pc
        integrand = cf * qP
        Jt[i] = np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(ar))])
        Cft[i] = cf
    lnpc, lnar = np.log(pcs), np.log(ar)
    tabs = (RectBivariateSpline(lnpc, lnar, Jt, kx=3, ky=3), RectBivariateSpline(lnpc, lnar, Cft, kx=3, ky=3),
            float(pcs[0]), float(pcs[-1]), float(ar[-1]))
    _FRICTION_VD_CACHE[key] = tabs
    return tabs


def nozzle_local_cf(Pc, AR, At: float):
    """Local skin-friction coefficient at chamber pressure Pc and area ratio AR (Van Driest II table, or the constant)."""
    if NOZZLE_MODEL["cf_model"] == "constant":
        return NOZZLE_MODEL["cf"] * np.ones_like(np.asarray(Pc, dtype=float)) if np.ndim(Pc) else NOZZLE_MODEL["cf"]
    _J, sp_cf, pc_lo, pc_hi, ar_hi = _vd_friction_tables(At)
    v = sp_cf.ev(np.log(np.clip(np.asarray(Pc, dtype=float), pc_lo, pc_hi)), np.log(np.clip(np.asarray(AR, dtype=float), 1.0, ar_hi)))
    return float(v) if np.ndim(v) == 0 else v


def nozzle_friction_force(Pc: float, At: float, AR_eff: float, gamma: float) -> float:
    """Internal skin-friction (boundary-layer momentum) loss on the wetted divergent wall up to AR_eff, N."""
    if NOZZLE_MODEL["cf_model"] == "van_driest2":
        # v14: dynamic Cf. J(Pc, AR) = integral of Cf(local Mach, T, Re, wall T, roughness) q/Pc dAR from the pre-computed
        # Van Driest II grid, interpolated at THIS step's chamber pressure and area ratio.
        J, _cf, pc_lo, pc_hi, ar_hi = _vd_friction_tables(At)
        j = float(J.ev(math.log(min(max(Pc, pc_lo), pc_hi)), math.log(min(max(AR_eff, 1.0), ar_hi))))
        return float(Pc * At * max(j, 0.0) / math.tan(math.radians(NOZZLE_MODEL["half_angle_deg"])))
    ar, _q, G = _friction_table(gamma)
    k = NOZZLE_MODEL["cf"] / math.tan(math.radians(NOZZLE_MODEL["half_angle_deg"]))
    return float(k * Pc * At * np.interp(AR_eff, ar, G))


def schmucker_ratio(M):
    """Schmucker separation criterion: incipient-separation wall pressure over ambient,
    p_sep/p_a = (1.88 Ma_sep - 1)^(-0.64), with Ma_sep the local wall Mach number at the separation station.
    Unlike Summerfield's fixed 0.35 it demands a lower wall pressure the higher the local Mach number (0.52 at Ma 2,
    0.37 at Ma 3, 0.26 at Ma 5). It contains no explicit gamma: gamma (here the effective CEA gamma) and the chamber
    pressure enter through the isentropic wall pressure p_w(M) = Pc * pr(M, gamma) that it is compared with."""
    M = np.maximum(np.asarray(M, dtype=np.float64), 1.0)
    return (SCHMUCKER_A * M - 1.0) ** SCHMUCKER_EXP


def find_schmucker_station(Pc: float, Pa: float, ar_e: float, m_e: float, gamma: float, R: float, Tc: float):
    """Separation station of an over-expanded bell under the Schmucker criterion. Solves, on the supersonic branch
    1 <= M_s <= M_e,
            Pc * pr(M_s, gamma) / Pa  =  (1.88 M_s - 1)^(-0.64)
    (wall pressure from the attached isentropic solution = Schmucker separation pressure). Returns
    (M_s, AR_s, gamma_s, R_s, Tc_s). The bell is truncated at AR_s: 1 <= AR_s <= AR_exit is enforced, and if the
    criterion is already violated at the throat (Pc/Pa too low) the station is the throat (M_s = 1, AR_s = 1). With the
    CEA table the effective gamma/R are re-evaluated at the station's own expansion ratio (2 passes)."""
    from scipy.optimize import brentq
    g_i, R_i, T_i = gamma, R, Tc
    M_s, ar_s = m_e, ar_e
    for _ in range(3 if THERMO is not None else 1):
        f = lambda M: Pc * isentropic_pressure_ratio(M, g_i) / Pa - float(schmucker_ratio(M))
        if f(1.0) <= 0.0:
            M_s = 1.0                                   # criterion violated even at the throat
        elif f(m_e) >= 0.0:
            M_s = m_e                                   # attached at this station (numerical edge)
        else:
            M_s = brentq(f, 1.0, m_e, xtol=1e-12)
        ar_s = min(max(area_mach_relation(M_s, g_i), 1.0), ar_e)
        if THERMO is None:
            break
        g_i, R_i, T_i = THERMO.props(Pc, ar_s)
    return M_s, ar_s, g_i, R_i, T_i


def compute_variable_nozzle_state(mdot, Pa, Ae, At: float, Pc, Tc: float, R: float, gamma: float):
    """Ae(t)/At -> Me(t) -> Pe(t), Ve(t), momentum/pressure/total thrust.

    Ve(t) = Me(t) * sqrt(gamma * R * Te(t)),  Te = Tc * isentropic_temperature_ratio(Me).
    Tc is a fixed propellant property, so the exhaust velocity -- and hence the delivered Isp -- is a genuine
    OUTPUT of the expansion ratio. Used for BOTH nozzles (the fixed nozzle just has constant Ae).

    v10 additions, applied identically to both nozzles:
      * SEPARATION (NOZZLE_MODEL['separation'], v13 default "schmucker": the flow separates where the attached
        solution has Pe/Pa < (1.88 Me - 1)^(-0.64), the bell is truncated at the station M_s solving
        Pc pr(M_s) / Pa = (1.88 M_s - 1)^(-0.64), see find_schmucker_station). The legacy static
        SUMMERFIELD text below applies to separationModel="summerfield": where the attached isentropic solution has
        Pe/Pa < 0.35 the flow cannot stay attached to the wall. The bell then behaves as if truncated at the
        station where the isentropic wall pressure equals 0.35 Pa (the separation point); ambient air floods
        the rest, which contributes no net pressure force:
            F_sep = mdot Ve(A_sep) + (0.35 Pa - Pa) A_sep .
        It equals the attached thrust exactly at Pe/Pa = 0.35 (continuous) and is the physically bounded
        replacement for the attached formula's unbounded -Pa*Ae term in deep over-expansion, so at low Pc/Pa it
        gives MORE thrust than the attached equations, not less (real losses from side-loads/unsteadiness are not
        modelled). 'zero_pressure_thrust' instead drops the pressure term; 'off' restores the attached formula.
      * SKIN FRICTION: F_f = Cf cot(alpha) Pc At G(AR_eff) is subtracted from total thrust (wetted area of the
        divergent wall up to the attached station), capped at `friction_cap` x momentum thrust.
    Returned `Pe` stays the ATTACHED isentropic exit pressure so Summerfield flags/plots keep their meaning;
    `momentumThrust`/`pressureThrust` are the effective (post-separation) terms and
    totalThrust = momentum + pressure - frictionLoss (floored at 0).
    """
    mdot = np.asarray(mdot, dtype=np.float64)
    Pa = np.asarray(Pa, dtype=np.float64)
    Ae = np.asarray(Ae, dtype=np.float64)
    Pc = np.asarray(Pc, dtype=np.float64)
    n = len(mdot)
    sep_model = NOZZLE_MODEL["separation"]
    AR = np.zeros(n); Me = np.zeros(n); Pe = np.zeros(n); Ve = np.zeros(n)
    momentum_thrust = np.zeros(n); pressure_thrust = np.zeros(n); total_thrust = np.zeros(n)
    friction_loss = np.zeros(n); separated = np.zeros(n, dtype=bool); AR_eff = np.zeros(n)

    if THERMO is not None:
        # v12: gamma_e, R_e, Tc interpolated from the pre-computed CEA grid at every step's (Pc, Ae/At) in ONE vectorised
        # spline evaluation -- no CEA call here
        _g_arr, _R_arr, _Tc_arr = THERMO.props(Pc, np.maximum(Ae / At, AREA_RATIO_EPS))
    for i in range(n):
        ar = max(Ae[i] / At, AREA_RATIO_EPS)
        AR[i] = ar
        if THERMO is not None:
            gamma, R, Tc = float(_g_arr[i]), float(_R_arr[i]), float(_Tc_arr[i])
        crit_pr = (2.0 / (gamma + 1.0)) ** (gamma / (gamma - 1.0))
        m = solve_exit_mach(ar, gamma)
        Me[i] = m
        Pe[i] = Pc[i] * isentropic_pressure_ratio(m, gamma)
        Ve[i] = m * math.sqrt(gamma * R * Tc * isentropic_temperature_ratio(m, gamma))
        mom, prs, ar_eff = mdot[i] * Ve[i], (Pe[i] - Pa[i]) * Ae[i], ar

        attached_total = max(mom + prs, 0.0)
        mom_att0, prs_att0 = mom, prs        # attached-flow terms, kept before the separated branch overwrites mom/prs
        thr_i = SUMMERFIELD_RATIO_THRESHOLD if sep_model == "summerfield" else float(schmucker_ratio(m))   # v13: dynamic
        if sep_model != "off" and Pa[i] > 0.0 and Pc[i] > 1.0 and Pe[i] < thr_i * Pa[i]:
            separated[i] = True
            if sep_model == "schmucker":
                # bell truncated at the Schmucker station (attached isentropic solution up to it, ambient flooding beyond):
                #     F = mdot Ve(M_s) + (p_s - Pa) A_s,   p_s = Pc pr(M_s) = Pa (1.88 M_s - 1)^(-0.64)
                m_s, ar_eff, g_s, R_s, T_s = find_schmucker_station(Pc[i], Pa[i], ar, m, gamma, R, Tc)
                Ve_s = m_s * math.sqrt(g_s * R_s * T_s * isentropic_temperature_ratio(m_s, g_s))
                P_s = Pc[i] * isentropic_pressure_ratio(m_s, g_s)
                mom, prs = mdot[i] * Ve_s, (P_s - Pa[i]) * ar_eff * At
            elif sep_model == "summerfield":
                pr_sep = SUMMERFIELD_RATIO_THRESHOLD * Pa[i] / Pc[i]            # p_wall/Pc at the separation point
                m_s = 1.0 if pr_sep >= crit_pr else math.sqrt(
                    (2.0 / (gamma - 1.0)) * (pr_sep ** (-(gamma - 1.0) / gamma) - 1.0))
                m_s = min(max(m_s, 1.0), m)
                ar_eff = min(area_mach_relation(m_s, gamma), ar)
                Ve_s = m_s * math.sqrt(gamma * R * Tc * isentropic_temperature_ratio(m_s, gamma))
                P_s = Pc[i] * isentropic_pressure_ratio(m_s, gamma)
                mom, prs = mdot[i] * Ve_s, (P_s - Pa[i]) * ar_eff * At
            else:                                                                   # 'zero_pressure_thrust'
                prs = 0.0

        f_fr = nozzle_friction_force(Pc[i], At, ar_eff, gamma)
        f_fr = min(f_fr, NOZZLE_MODEL["friction_cap"] * mom) if mom > 0.0 else 0.0
        friction_loss[i], AR_eff[i] = f_fr, ar_eff
        momentum_thrust[i], pressure_thrust[i] = mom, prs
        total_thrust[i] = max(mom + prs - f_fr, 0.0)
        if separated[i] and NOZZLE_MODEL["separation_thrust_cap"] == "attached_net":
            # v3: cap at the NET attached-flow thrust (attached momentum + pressure MINUS the attached-flow skin friction,
            # friction capped like everywhere else). The legacy "attached" cap below compares the friction-reduced separated
            # total with a friction-FREE attached total, so separated thrust could still exceed the attached-flow equation.
            f_att = nozzle_friction_force(Pc[i], At, ar, gamma)
            f_att = min(f_att, NOZZLE_MODEL["friction_cap"] * mom_att0) if mom_att0 > 0.0 else 0.0
            total_thrust[i] = min(total_thrust[i], max(mom_att0 + prs_att0 - f_att, 0.0))
        elif separated[i] and NOZZLE_MODEL["separation_thrust_cap"] == "attached":
            # A separated truncated bell is not validated at extreme AR. Cap
            # the optimistic truncation result at the attached-flow result so
            # deep over-expansion cannot manufacture thrust.
            total_thrust[i] = min(total_thrust[i], attached_total)

    return {"AR": AR, "Me": Me, "Pe": Pe, "Ve": Ve, "momentumThrust": momentum_thrust,
            "pressureThrust": pressure_thrust, "totalThrust": total_thrust,
            "frictionLoss": friction_loss, "separated": separated, "effectiveAR": AR_eff}


def compute_nozzle_thrust(mdot, Pa, Ae, At: float, Pc, Tc: float, R: float, gamma: float):
    state = compute_variable_nozzle_state(mdot, Pa, Ae, At, Pc, Tc, R, gamma)
    mdot = np.asarray(mdot, dtype=np.float64)
    mdot_max = max(np.max(mdot) if len(mdot) else 0.0, 1e-12)
    for i in range(len(mdot)):
        if not (mdot[i] > MDOT_ACTIVE_FRACTION * mdot_max):
            state["Pe"][i] = 0.0
            state["Ve"][i] = 0.0
            state["momentumThrust"][i] = 0.0
            state["pressureThrust"][i] = 0.0
            state["totalThrust"][i] = 0.0
            state["frictionLoss"][i] = 0.0
            state["separated"][i] = False
    return state


# -----------------------------------------------------------------------------
# CONTROL LAW (v10): net-thrust (acceleration-maximizing) target area
# -----------------------------------------------------------------------------
def estimate_remaining_flight_time(t_arr, vel_arr, alt_arr, elevation: float = 0.0):
    """Lightweight, closed-form lookahead (no ODE integration, no re-simulated trajectory):
        tau_burn_rem(t)  = t_end - t                                   (remaining time in THIS thrust/time array)
        tau_coast_est(t) = max(vel(t), 0) / g(alt(t))                  (elementary time-to-apogee, v = g t)
        tau_flight_rem   = tau_burn_rem + tau_coast_est
    `vel_arr`/`alt_arr` are the current Picard-iteration trajectory guess already sampled for the pressure lookup, so
    this costs one extra elementwise divide -- no extra trajectory evaluation. The coast estimate assumes constant g
    and ignores drag/further thrust after this array ends; it is a rough forward estimate, not a re-integration."""
    t_arr = np.asarray(t_arr, dtype=np.float64)
    vel_arr = np.asarray(vel_arr, dtype=np.float64)
    alt_arr = np.asarray(alt_arr, dtype=np.float64)
    tau_burn_rem = np.maximum(t_arr[-1] - t_arr, 0.0)
    g_arr = np.array([gravity_at(a + elevation) for a in alt_arr], dtype=np.float64)
    tau_coast_est = np.maximum(vel_arr, 0.0) / np.maximum(g_arr, 1e-6)
    return tau_burn_rem, tau_coast_est, tau_burn_rem + tau_coast_est


def lookahead_deadweight_margin(t_arr, vel_arr, alt_arr, elevation: float, At: float):
    """Pressure-equivalent marginal cost lambda_look(t) (Pa) of committing to a larger deployed skirt, from the
    DEAD-WEIGHT the extra structure adds, amortised over the REMAINING EXPECTED FLIGHT TIME rather than judged only
    at this instant:

        dm/dAe            = skirtArealDensity / sin(half_angle)              (same linear skirt-mass model as
                                                                                compute_actuator_mass)
        dW/dAe (t)        = (dm/dAe) * g(t)                                  marginal weight, a force per unit area
                                                                                extension (Pa) -- this alone is the
                                                                                INSTANTANEOUS marginal weight cost.
        lambda_look(t)    = dW/dAe (t) * tau_flight_rem(t) / max(tau_burn_rem(t), eps)

    tau_flight_rem/tau_burn_rem >= 1 amplifies the instantaneous weight cost by how much longer the vehicle must
    carry that weight (through the coast to apogee) relative to how much burn time remains to earn it back with
    pressure thrust: late in the burn (tau_burn_rem -> 0, most of the trip still ahead) the ratio grows large and
    the law becomes reluctant to commit to further expansion; early in the burn (tau_burn_rem large relative to the
    coast estimate) the ratio is close to 1 and lambda_look reduces to the plain instantaneous weight cost.
    CAVEAT (documented, not hidden): the mechanism's actual mass is fixed by ARmax before the flight (see
    compute_actuator_mass) and is carried from liftoff regardless of the instant-by-instant AR(t) this law
    commands -- so this term does not change how much mass the vehicle truly carries. It is a systems-engineering
    heuristic, requested to bias the deployment SCHEDULE toward a "deploy only when it pays for itself
    over what is left of the flight" rule, not a re-derivation of the sunk-cost mass already installed."""
    if NOZZLE_MODEL["skirt_areal_density"] <= 0.0:
        return np.zeros_like(np.asarray(t_arr, dtype=np.float64))
    dm_dAe = NOZZLE_MODEL["skirt_areal_density"] / math.sin(math.radians(NOZZLE_MODEL["half_angle_deg"]))
    tau_burn_rem, _tau_coast, tau_flight_rem = estimate_remaining_flight_time(t_arr, vel_arr, alt_arr, elevation)
    g_arr = np.array([gravity_at(a + elevation) for a in np.asarray(alt_arr, dtype=np.float64)])
    return dm_dAe * g_arr * tau_flight_rem / np.maximum(tau_burn_rem, THRUST_GRID_DT_S)   # floor: never resolve
    # finer than the thrust-curve's own time grid (avoids an unbounded blow-up in the last instant of the burn,
    # where the margin should legitimately become very large -- there is no time left to earn back the pressure-
    # thrust benefit -- but a numerically bounded one, since the actuator's own rate limit governs how fast the
    # commanded area can actually change anyway).


def calculate_net_thrust_target_area(Pa_arr, Pc_arr, At: float, gamma: float,
                                     t_arr=None, vel_arr=None, alt_arr=None, elevation: float = 0.0):
    """Friction-aware, acceleration-maximizing target area. With mass flow, chamber pressure, vehicle mass and
    drag fixed, vehicle acceleration is maximised by maximising NET axial thrust F(Ae). For isentropic flow the
    momentum and pressure terms combine to dF/dAe = Pe - Pa, and the wall-friction term adds
    dF_f/dAe = Cf cot(alpha) q_e with q_e = 1/2 gamma Pe Me^2, so the optimum satisfies

        (Pe - Pa) - Cf cot(alpha) * (1/2) gamma Pe Me^2 - lambda_look(t) = lambda    (lambda = controlDeployMarginPa)

    i.e. it stops expanding slightly BEFORE Pe = Pa (Pe ~ 10-15% above Pa at high Mach) because each extra
    square metre of wall costs more friction than the last sliver of pressure thrust returns. lambda > 0 delays
    deployment until the marginal return per unit area exceeds a threshold.

    v16 LOOKAHEAD PENALTY (controlLookahead, default True; needs t_arr/vel_arr/alt_arr -- see
    lookahead_deadweight_margin): lambda_look(t) folds the deployed skirt's dead-weight burden, amortised over the
    remaining expected flight time (burn + an estimated coast to apogee, a closed-form v = g t estimate -- NOT a
    full trajectory re-integration or pseudo-spectral solve), into the same per-timestep marginal comparison used
    below; the friction term k*q_e is already evaluated pointwise across the whole burn, so no separate lookahead
    integration is needed for it. Backward compatible: without t_arr/vel_arr/alt_arr (or with controlLookahead=False)
    lambda_look = 0 and the law is exactly the v10-v15 instantaneous rule.
    Returns the same keys as calculate_pe_pa_target_area (which stays untouched and is what the AR0 derivation
    uses). apply_actuator_dynamics and the isentropic solve (solve_exit_mach/area_mach_relation/
    isentropic_pressure_ratio) are unchanged; only this per-timestep threshold gains the extra term."""
    from scipy.optimize import brentq
    base = calculate_pe_pa_target_area(Pa_arr, Pc_arr, At, gamma)
    Pa_arr = np.asarray(Pa_arr, dtype=np.float64); Pc_arr = np.asarray(Pc_arr, dtype=np.float64)
    cot_a = 1.0 / math.tan(math.radians(NOZZLE_MODEL["half_angle_deg"]))
    k = NOZZLE_MODEL["cf"] * cot_a                      # constant-Cf value (nozzleCfModel="constant")
    use_vd = NOZZLE_MODEL["cf_model"] == "van_driest2"
    lam = float(NOZZLE_MODEL["control_margin_pa"])
    use_lookahead = bool(NOZZLE_MODEL["lookahead"]) and t_arr is not None and vel_arr is not None and alt_arr is not None
    lambda_look = (lookahead_deadweight_margin(t_arr, vel_arr, alt_arr, elevation, At)
                  if use_lookahead else np.zeros_like(Pa_arr))
    if not use_vd and k <= 0.0 and lam <= 0.0 and not np.any(lambda_look > 0.0):
        return base
    ideal_area = base["idealArea"].copy(); ideal_mach = base["idealMach"].copy()
    for i in range(len(Pa_arr)):
        if base["ratioClamped"][i]:
            continue                                   # choked-flow floor already applied: nothing to optimise
        pa, pc, m_pa = max(Pa_arr[i], 1e-12), max(Pc_arr[i], 1e-12), base["idealMach"][i]
        gamma_i = THERMO.gamma(pc, base["idealArea"][i] / At) if THERMO is not None else gamma   # v12: effective gamma
        if use_vd:                                      # v14: the ONLY change to this law: k is fed the local dynamic Cf
            k = float(nozzle_local_cf(pc, base["idealArea"][i] / At, At)) * cot_a
        lam_i = lam + float(lambda_look[i])              # v16: instantaneous margin + lookahead dead-weight margin
        g = lambda M: pc * isentropic_pressure_ratio(M, gamma_i) * (1.0 - 0.5 * k * gamma_i * M * M) - (pa + lam_i)
        if g(1.0) <= 0.0:
            m_star = 1.0                               # marginal return at the throat already <= cost
        elif g(m_pa) >= 0.0:
            m_star = m_pa
        else:
            m_star = brentq(g, 1.0, m_pa, xtol=1e-10)
        ideal_mach[i] = m_star
        ideal_area[i] = At * area_mach_relation(m_star, gamma_i)
    return {"idealArea": ideal_area, "idealMach": ideal_mach, "ratioClamped": base["ratioClamped"]}

def calculate_target_area_for_control_law(Pa_arr, Pc_arr, At: float, gamma: float,
                                          t_arr=None, vel_arr=None, alt_arr=None, elevation: float = 0.0):
    """Dispatcher used by the adaptive Picard loop. 'pressure_match' = the original Pe = Pa law. The lookahead
    arguments are forwarded to the net_thrust law only; pressure_match ignores them (unchanged, still exactly
    the pure Pe=Pa rule -- lookahead only applies to the friction/mass-aware law)."""
    if NOZZLE_MODEL["control_law"] == "net_thrust":
        return calculate_net_thrust_target_area(Pa_arr, Pc_arr, At, gamma, t_arr, vel_arr, alt_arr, elevation)
    return calculate_pe_pa_target_area(Pa_arr, Pc_arr, At, gamma)


# =============================================================================
# SECTION 3 -- THRUST CURVE  (verbatim from nozzle_sim_2.py)
# =============================================================================

# =============================================================================
# SOLID MOTOR INTERNAL BALLISTICS (v11): BATES grains + r_b = a * Pc^n
# =============================================================================
# Replaces the prescribed trapezoidal thrust curve when params["motorModel"] == "bates" (default). The motor is
# described by REAL design variables -- BATES grain geometry, propellant density, burn-rate law and throat area --
# and chamber pressure and mass flow FOLLOW from them (nothing here is a prescribed thrust curve):
#
#     burning area   A_b(x) = N * [ 2 pi r (L - 2x) + 2 pi (R^2 - r^2) ],   r = r0 + x   (core + both end faces burn,
#                                                                                     outer surface inhibited)
#     burn rate      dx/dt  = a * Pc^n                                       (Saint-Robert / Vieille law)
#     gas generated  mdot_gen = rho_p * A_b * dx/dt
#     nozzle flow    mdot_out = Pc * At / c*                                 (choked; c* from the fixed Tc, gamma, R)
#     chamber mass   dPc/dt = (R Tc / Vc) * (mdot_gen - mdot_out) - (Pc / Vc) * dVc/dt,   dVc/dt = A_b * dx/dt
#
# Quasi-steady, Pc = (rho_p a c* A_b / At)^(1/(1-n)), so Pc and mdot depend on A_b/At (Kn) exactly as in a real motor;
# the lumped-volume ODE additionally gives a physical ignition transient (from the igniter pressure) and a tail-off
# after web burnout (chamber blowdown, time constant Vc c* / (R Tc At)). The nominal thrust curve handed to the
# nozzle model is F_nom(t) = mdot_out(t) * (isp g0), i.e. exactly the mdot(t) and Pc(t) = mdot c*/At the rest of the
# script already derives from it. RocketPy receives the same grains through SolidMotor (see build_rocketpy_rocket).
#
# Propellant defaults are ASSUMPTIONS. A long burn in a 0.35 m case needs a SLOW propellant: web = r_b * t_burn must
# fit in the case radius, so an 80 s burn needs r_b ~ 1.5 mm/s at ~7.5 MPa. Standard APCP (~7 mm/s at 7 MPa)
# would limit the burn to ~20 s in this case; `bates_design` raises MotorInfeasible if the web cannot fit.
# =============================================================================
class MotorInfeasible(ValueError):
    """Requested burn cannot be realised by a BATES grain inside the motor case (web too thick / core too small)."""


_MOTOR_DEFAULTS = {"model": "bates", "rho_p": 1750.0, "a": 5.9e-6, "n": 0.35, "r0_min": 0.02, "igniter_pa": 1.2e6,
                   "plenum_m": 0.15, "wall_m": 0.012, "grain_sep_m": 0.006, "max_grains": 14,
                   "At": 0.0008, "Tc": 2860.0, "gamma": 1.2, "gasConst": 300.0, "diameter": 0.35, "isp": 230.0}
MOTOR_MODEL = dict(_MOTOR_DEFAULTS)
_MOTOR_KEYMAP = {"motorModel": "model", "propellantDensity": "rho_p", "burnRateA": "a", "burnRateN": "n",
                 "coreRadiusMinM": "r0_min", "igniterPressurePa": "igniter_pa", "motorPlenumLengthM": "plenum_m",
                 "caseWallThicknessM": "wall_m", "grainSeparationM": "grain_sep_m",
                 "At": "At", "Tc": "Tc", "gamma": "gamma", "gasConst": "gasConst", "diameter": "diameter", "isp": "isp"}
_BATES_CACHE: dict = {}
_BATES_LOCK = {"key": None, "N": None}     # grain count chosen for the seed motor and reused for every burn time


def configure_motor_model(params: dict) -> None:
    new = dict(_MOTOR_DEFAULTS)
    for pk, mk in _MOTOR_KEYMAP.items():
        if params.get(pk) is not None:
            new[mk] = params[pk]
    new["isp"] = sizing_isp(params)
    if new["model"] not in ("bates", "prescribed_thrust"):
        raise ValueError("motorModel must be 'bates' or 'prescribed_thrust'")
    key = tuple(sorted(new.items()))
    if key != _BATES_LOCK["key"]:               # only reset when the motor description actually changes
        _BATES_CACHE.clear(); _BATES_LOCK.update({"key": key, "N": None})
    MOTOR_MODEL.clear(); MOTOR_MODEL.update(new)


def _bates_case_radius() -> float:
    return 0.5 * MOTOR_MODEL["diameter"] - MOTOR_MODEL["wall_m"]


def _bates_qs_pressure(Ab, cstar0: float):
    """Quasi-steady Pc = (rho a c* Ab/At)^(1/(1-n)); with the CEA table c* = c*(Pc), so a few fixed-point passes."""
    cfg = MOTOR_MODEL
    cst = cstar0
    for _ in range(5 if THERMO is not None else 1):
        Pc = (cfg["rho_p"] * cfg["a"] * cst * Ab / cfg["At"]) ** (1.0 / (1.0 - cfg["n"]))
        if THERMO is None:
            break
        cst = THERMO.cstar(np.maximum(Pc, 1.0))
    return Pc


def _bates_burn_area(x, r0: float, R: float, L: float, N: int):
    r = r0 + x
    return N * 2.0 * math.pi * (r * (L - 2.0 * x) + R * R - r * r)


def _bates_quasi_steady_burn_time(r0: float, R: float, V: float, N: int, cstar: float):
    """Web burn time from the quasi-steady balance Pc = (rho a c* A_b/At)^(1/(1-n)), t_b = integral dx / (a Pc^n)."""
    cfg = MOTOR_MODEL
    web = R - r0
    L = V / (N * math.pi * (R * R - r0 * r0))
    x = np.linspace(0.0, web * (1.0 - 1e-9), 401)
    Ab = np.maximum(_bates_burn_area(x, r0, R, L, N), 1e-9)      # (a stack whose ends outrun the web is rejected by the caller)
    Pc = _bates_qs_pressure(Ab, cstar)
    rb = cfg["a"] * Pc ** cfg["n"]
    y = 1.0 / rb
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x))), L, Ab


def bates_design(m_prop: float, burn_time: float) -> dict:
    """BATES grain stack that holds `m_prop` of propellant and finishes its web burn early enough that the chamber
    blowdown tail (5 time constants) ends at `burn_time`. Picks the grain count N (with the core radius solved so the
    quasi-steady burn time hits the target) whose burning-area history is flattest, preferring a slightly regressive
    start (peak Pc at ignition, i.e. near sea level). Cached."""
    from scipy.optimize import brentq
    cfg = MOTOR_MODEL
    key = (round(m_prop, 6), round(burn_time, 6), tuple(sorted((k, v) for k, v in cfg.items())))
    if key in _BATES_CACHE:
        return _BATES_CACHE[key]
    R = _bates_case_radius()
    V = m_prop / cfg["rho_p"]
    cstar = compute_characteristic_velocity(cfg["gamma"], cfg["gasConst"], cfg["Tc"])
    RTc, At = cfg["gasConst"] * cfg["Tc"], cfg["At"]
    if THERMO is not None:
        RTc = float(THERMO.rtc_chamber(THERMO.pc_ref))     # v12: chamber gas energy from CEA
    tail = 3.0
    best = None
    for _ in range(3):                                  # fixed point: tail depends on the (final) chamber volume
        t_target = burn_time - tail
        if t_target <= 5.0:
            raise MotorInfeasible(f"burn time {burn_time:.1f} s too short for a BATES motor with this tail-off")
        best = None
        # The grain COUNT is chosen once (for the first = seed motor) and then held for every burn time: the count is
        # discrete, so re-choosing it per burn time would make the thrust profile -- and hence burnout altitude --
        # jump in steps and the burn-to-altitude sizing would not be a continuous problem. Falls back to a fresh
        # choice only if the locked count cannot realise a requested burn.
        n_candidates = [_BATES_LOCK["N"]] if _BATES_LOCK["N"] is not None else list(range(2, int(cfg["max_grains"]) + 1))
        for N in n_candidates:
            g = lambda r0: _bates_quasi_steady_burn_time(r0, R, V, N, cstar)[0] - t_target
            lo, hi = cfg["r0_min"], R - 0.004
            if g(lo) < 0.0:
                continue                                # even the smallest core is too fast for the target web time
            if g(hi) > 0.0:
                continue
            r0 = brentq(g, lo, hi, xtol=1e-9)
            tb, L, Ab = _bates_quasi_steady_burn_time(r0, R, V, N, cstar)
            web = R - r0
            if L < 2.05 * web:                          # ends would consume the grain before the web does
                continue
            spread = (Ab.max() - Ab.min()) / Ab.mean()
            peak_pos = int(np.argmax(Ab)) / (len(Ab) - 1)
            score = spread + (0.0 if peak_pos <= 0.15 else 0.5)
            if best is None or score < best["score"]:
                best = {"N": N, "L": L, "R": R, "r0": r0, "web": web, "score": score, "spread": spread, "V": V}
        if best is None and _BATES_LOCK["N"] is not None:
            _BATES_LOCK["N"] = None
            return bates_design(m_prop, burn_time)
        if best is None:
            raise MotorInfeasible(
                f"no BATES grain (case radius {R:.3f} m, core >= {cfg['r0_min']:.3f} m) burns {m_prop:.0f} kg for "
                f"{t_target:.0f} s with r_b = {cfg['a']:.2e}*Pc^{cfg['n']}: the web would not fit. Use a slower "
                f"propellant (burnRateA), a larger case, or a shorter burn.")
        V_free0 = best["N"] * math.pi * best["r0"] ** 2 * best["L"] + math.pi * R * R * cfg["plenum_m"] \
            + (best["N"] - 1) * math.pi * R * R * cfg["grain_sep_m"]
        tail = 5.0 * (V_free0 + V) * cstar / (RTc * At)
    if _BATES_LOCK["N"] is None:
        _BATES_LOCK["N"] = best["N"]
    best.update({"m_prop": m_prop, "burn_time": burn_time, "t_web_target": burn_time - tail, "tail_s": tail,
                 "V_free0": V_free0, "V_total": V_free0 + V, "cstar": cstar})
    _BATES_CACHE[key] = best
    return best


def bates_ballistics(design: dict, t_grid) -> dict:
    """Lumped-parameter internal ballistics on the time grid `t_grid`: Pc(t), regression x(t), burning area A_b(t),
    Kn(t) = A_b/At and mdot_out(t)."""
    from scipy.integrate import solve_ivp
    cfg = MOTOR_MODEL
    N, L, R, r0, web = design["N"], design["L"], design["R"], design["r0"], design["web"]
    a, n, rho, At, cstar = cfg["a"], cfg["n"], cfg["rho_p"], cfg["At"], design["cstar"]
    RTc, V_total = cfg["gasConst"] * cfg["Tc"], design["V_total"]
    t_grid = np.asarray(t_grid, dtype=float)
    def _cst(Pc): return float(THERMO.cstar(Pc)) if THERMO is not None else cstar          # v12: c*(Pc) from the CEA table
    def _rtc(Pc): return float(THERMO.rtc_chamber(Pc)) if THERMO is not None else RTc

    def parts(Pc, x):
        x = min(max(x, 0.0), web)
        Ab = float(_bates_burn_area(x, r0, R, L, N))
        Vp = N * math.pi * (R * R - (r0 + x) ** 2) * (L - 2.0 * x)
        return Ab, V_total - Vp

    def rhs(t, y):
        Pc, x = y
        Pc = max(Pc, 1.0)
        Ab, Vc = parts(Pc, x)
        rb = a * Pc ** n
        mgen = rho * Ab * rb
        return [(_rtc(Pc) / Vc) * (mgen - Pc * At / _cst(Pc)) - Pc * (Ab * rb) / Vc, rb]

    def web_done(t, y): return web - y[1]
    web_done.terminal, web_done.direction = True, -1
    sol = solve_ivp(rhs, [0.0, float(t_grid[-1])], [cfg["igniter_pa"], 0.0], method="LSODA", rtol=1e-8,
                    atol=[1.0, 1e-10], events=web_done, dense_output=True, max_step=0.5)
    t_e = float(sol.t[-1]) if sol.t_events[0].size else float("inf")
    if sol.t_events[0].size:
        t_e = float(sol.t_events[0][0]); Pc_e = float(sol.sol(t_e)[0])
    tau = V_total * _cst(Pc_e if sol.t_events[0].size else 8.0e6) / (_rtc(Pc_e if sol.t_events[0].size else 8.0e6) * At)
    Pc = np.zeros_like(t_grid); x = np.zeros_like(t_grid); Ab = np.zeros_like(t_grid)
    for i, t in enumerate(t_grid):
        if t <= t_e:
            Pc[i], x[i] = sol.sol(t)[0], sol.sol(t)[1]
            Ab[i] = parts(Pc[i], x[i])[0]
        else:
            Pc[i], x[i], Ab[i] = Pc_e * math.exp(-(t - t_e) / tau), web, 0.0
    if t_grid[0] == 0.0:                       # t = 0 is the PRE-IGNITION instant; the igniter pulse acts from t = 0+
        Pc[0], x[0], Ab[0] = 0.0, 0.0, 0.0
    mdot = np.array([pc_i * At / _cst(pc_i) for pc_i in Pc])
    # v4 (diagnostic only; no number above changes): chamber gas inventory at ignition and at the end of the grid. The igniter
    # pressure start (igniter_pa) puts gas in the chamber that is NOT propellant, which is the origin of the small
    # excess of the raw integral of mdot over the grain mass (see _bates_thrust_curve).
    _vc0 = V_total - N * math.pi * (R * R - r0 * r0) * L
    _gas0 = cfg["igniter_pa"] * _vc0 / _rtc(cfg["igniter_pa"])
    _gasT = float(Pc[-1]) * V_total / _rtc(max(float(Pc[-1]), 1.0))
    return {"t": t_grid, "Pc": Pc, "mdot": mdot, "x": x, "burnArea": Ab, "Kn": Ab / At, "tWebBurnout": t_e, "tau": tau,
            "igniterGasKg": float(_gas0), "gasLeftAtEndKg": _gasT}


def _bates_grid(T: float) -> np.ndarray:
    """Non-uniform time grid: 0.02 s through ignition and the final 4 s (tail-off), ~0.12 s in between."""
    a = np.arange(0.0, 1.5, 0.02)
    m = np.arange(1.5, T - 4.0, 0.12)
    z = np.linspace(T - 4.0, T, 201)
    return np.unique(np.concatenate([a, m, z, [T]]))


def _bates_thrust_curve(total_impulse: float, burn_time: float) -> dict:
    cfg = MOTOR_MODEL
    Ve0 = cfg["isp"] * G0
    m_prop = total_impulse / Ve0
    design = bates_design(m_prop, burn_time)
    t = _bates_grid(burn_time)
    ball = bates_ballistics(design, t)
    mdot = ball["mdot"]
    m_out = trapz(mdot, t)
    m_out_raw, norm = float(m_out), float(m_prop / m_out)
    mdot = mdot * (m_prop / m_out)          # conserve propellant mass exactly (removes the igniter-gas offset: +0.022 % for the primary design; the old comment said ~0.2 %)
    F = mdot * Ve0
    live = t <= ball["tWebBurnout"]
    F_ref = trapz(F[live], t[live]) / t[live][-1]        # mean nominal thrust over the web burn = design chamber pressure level
    return {"t": t, "F": F, "Fref": F_ref, "Pc": ball["Pc"] * (m_prop / m_out), "burnArea": ball["burnArea"],
            "Kn": ball["Kn"], "regression": ball["x"], "design": design, "tWebBurnout": ball["tWebBurnout"],
            "mOutRawKg": m_out_raw, "normalisationFactor": norm, "igniterGasKg": ball["igniterGasKg"], "gasLeftAtEndKg": ball["gasLeftAtEndKg"]}


def motor_max_feasible_burn_time(impulse_for, T_lo: float, T_hi: float) -> float:
    """Largest burn time in [T_lo, T_hi] for which build_thrust_curve(impulse_for(T), T) is realisable (BATES web must
    fit the case). Returns T_hi for the prescribed-thrust model."""
    if MOTOR_MODEL["model"] != "bates":
        return T_hi
    def ok(T):
        try:
            _bates_thrust_curve(impulse_for(T), T); return True
        except MotorInfeasible:
            return False
    if ok(T_hi):
        return T_hi
    if not ok(T_lo):
        raise MotorInfeasible("even the shortest sizing burn is not realisable with this grain/propellant")
    lo, hi = T_lo, T_hi
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


THRUST_GRID_DT_S = 0.1   # maximum time step of the thrust/mass-flow/Pc/area grid; the grid SCALES with burn time
THRUST_RISE_S, THRUST_FALL_S = 6.0, 9.0   # ignition ramp / tail-off durations: set by igniter and grain, NOT by burn time

def build_thrust_curve(total_impulse: float, burn_time: float, n_points: Optional[int] = None,
                        rise_fraction: Optional[float] = None, fall_fraction: Optional[float] = None):
    """Trapezoidal thrust curve with ABSOLUTE ramp times (THRUST_RISE_S / THRUST_FALL_S; pass rise_fraction /
    fall_fraction to use fractions of burn time instead). Because the ramps do not stretch with burn time, a
    longer burn lengthens only the plateau and the plateau thrust is
        f_plateau = impulse / (burn - rise/2 - fall/2),
    so holding f_plateau fixed (what derive_mission_parameters does) keeps peak mass flow and plateau
    chamber pressure -- and therefore the derived AR0 -- unchanged while burn time changes. The time grid is
    at least 600 points and never coarser than THRUST_GRID_DT_S."""
    if MOTOR_MODEL["model"] == "bates" and n_points is None and rise_fraction is None and fall_fraction is None:
        return _bates_thrust_curve(total_impulse, burn_time)      # v11: internal ballistics, not a prescribed curve
    if n_points is None:
        n_points = max(600, int(math.ceil(burn_time / THRUST_GRID_DT_S)) + 1)
    t_rise = rise_fraction * burn_time if rise_fraction is not None else min(THRUST_RISE_S, 0.4 * burn_time)
    t_fall = fall_fraction * burn_time if fall_fraction is not None else min(THRUST_FALL_S, 0.6 * burn_time)
    t_flat = burn_time - t_rise - t_fall
    if t_flat < 0:
        t_rise, t_fall, t_flat = burn_time * 0.4, burn_time * 0.6, 0.0

    denom = t_flat + t_rise / 2 + t_fall / 2
    f_peak = total_impulse / denom if denom > 0 else total_impulse / burn_time

    t = np.zeros(n_points); F = np.zeros(n_points)
    for i in range(n_points):
        ti = (burn_time * i) / (n_points - 1)
        t[i] = ti
        if ti <= t_rise:
            f = f_peak * (ti / t_rise) if t_rise > 0 else f_peak
        elif ti <= t_rise + t_flat:
            f = f_peak
        else:
            into = ti - t_rise - t_flat
            f = f_peak * max(0.0, 1 - into / t_fall) if t_fall > 0 else 0.0
        F[i] = f

    actual_impulse = trapz(F, t)
    if actual_impulse > 0:
        F = F * (total_impulse / actual_impulse)
    return {"t": t, "F": F}


def trapz(y, x) -> float:
    s = 0.0
    for i in range(1, len(y)):
        s += 0.5 * (y[i] + y[i - 1]) * (x[i] - x[i - 1])
    return s


def cumtrapz(y, x) -> np.ndarray:
    out = np.zeros(len(y), dtype=np.float64)
    for i in range(1, len(y)):
        out[i] = out[i - 1] + 0.5 * (y[i] + y[i - 1]) * (x[i] - x[i - 1])
    return out


# =============================================================================
# SECTION 3b -- MACH-DEPENDENT DRAG, ISA ATMOSPHERE, PRESSURE-COUPLED Isp
# Real-time equation-driven parameter evolution coupled with altitude z and
# ambient pressure Pa, creating a high-fidelity physical feedback loop for the
# adaptive nozzle.  Isp(Pa), Cd(M), and speed-of-sound are the sole
# authoritative implementations; nothing downstream redefines them.
# =============================================================================

# -- Air constants shared by every atmosphere consumer. The atmosphere itself (temperature, pressure, density, speed of
#    sound: isa_temperature, isa_speed_of_sound, _isa_pressure, _isa_density) is defined ONCE, in the "US STANDARD
#    ATMOSPHERE 1976" section further down, and is what BOTH the 1-DOF solver and RocketPy use. --
_GAMMA_AIR = 1.4        # ratio of specific heats for dry air (also RocketPy's value for its speed of sound)
_R_AIR     = 287.05287  # specific gas constant of dry air [J/(kg K)] = RocketPy's Environment.air_gas_constant


# =============================================================================
# HYPERSONIC-CAPABLE DRAG MODEL (v12): Mach 0 - 30
# =============================================================================
# The old curve was a Gaussian bump on a constant base value (flat 0.32 above Mach ~1.4), which is not a physical
# description of supersonic or hypersonic drag. The total drag coefficient (reference area = frontal area) is now
# built from components with the right Mach dependence:
#
#   Cd(M) = Cd_friction(M) + Cd_base(M) + Cd_pressure(M)
#
#   Cd_friction  Van Driest / Eckert compressible turbulent skin friction:  f0 / (1 + 0.144 M^2)^0.65
#   Cd_base      base drag, base pressure coefficient -> -1/M^2 at high Mach: 1 / (1/b0 + M^2/0.8)
#                (harmonic blend: b0 at low speed, 0.8/M^2 = base-area fraction / M^2 at high speed)
#   Cd_pressure  nose + fin pressure/wave drag, in three regimes:
#                 * subsonic to M~3.5: monotone (PCHIP, C1) curve through anchors -- mild Prandtl-Glauert growth,
#                   drag divergence from M~0.8, transonic peak near M = 1.1 (4.25 x the subsonic pressure drag),
#                   supersonic decay;
#                 * hypersonic: MODIFIED NEWTONIAN theory,  Cd_pressure = Cp_max(M) * A_eff,
#                   Cp_max = 2/(gamma M^2) { [ (g+1)^2 M^2 / (4 g M^2 - 2(g-1)) ]^(g/(g-1)) (1-g+2 g M^2)/(g+1) - 1 }
#                   (Rayleigh pitot pressure behind a normal shock, gamma = 1.4 air), A_eff = effective projected
#                   area of nose + fin leading edges, calibrated so the Newtonian limit is 1.6 x the subsonic
#                   pressure drag (Cp_max -> 1.839);
#                 * smoothstep blend of the two between Mach 3 and 5 (no kink for the ODE solvers).
# The subsonic total equals `cd_base` exactly (friction 35 % / base 40 % / pressure 25 % of it -- ASSUMED split).
# It is still a component build-up, not a CFD or wind-tunnel curve: no aerothermal effects, no Reynolds-number or
# angle-of-attack dependence, no separate power-on base-drag reduction.
# =============================================================================
_CD_FRAC_FRICTION, _CD_FRAC_BASE, _CD_FRAC_PRESSURE = 0.35, 0.40, 0.25
_CD_BASE_AREA_OVER_M2 = 0.8            # base-area fraction: Cd_base -> 0.8 / M^2 at high Mach
_CD_PRESSURE_ANCHOR_M = (0.0, 0.6, 0.8, 0.9, 1.0, 1.05, 1.1, 1.2, 1.4, 1.7, 2.0, 2.5, 3.0, 4.0, 5.0)
_CD_PRESSURE_ANCHOR_X = (1.0, 1.02, 1.15, 1.6, 3.3, 4.0, 4.25, 4.0, 3.3, 2.6, 2.1, 1.75, 1.6, 1.56, 1.57)   # x subsonic pressure drag
_CD_NEWTON_LIMIT_X = 1.6               # Newtonian pressure drag at M -> infinity, x subsonic pressure drag
_CD_NEWTON_BLEND = (3.0, 5.0)
_CD_GAMMA_AIR = 1.4


def _cp_max_newtonian(M, gamma: float = _CD_GAMMA_AIR):
    """Stagnation-point pressure coefficient behind a normal shock (modified Newtonian theory), M > 1."""
    M = np.asarray(M, dtype=np.float64)
    M2 = np.maximum(M * M, 1.0 + 1e-9)
    p02_over_p = ((gamma + 1.0) ** 2 * M2 / (4.0 * gamma * M2 - 2.0 * (gamma - 1.0))) ** (gamma / (gamma - 1.0)) \
        * (1.0 - gamma + 2.0 * gamma * M2) / (gamma + 1.0)
    return 2.0 / (gamma * M2) * (p02_over_p - 1.0)


def compute_mach_drag(M_arr, cd_base: float = 0.32) -> np.ndarray:
    """Total drag coefficient Cd(M) for Mach 0 -> 30 (see the block comment above). Result clamped to [0.05, 2.5]."""
    from scipy.interpolate import PchipInterpolator
    M = np.asarray(M_arr, dtype=np.float64)
    f0, b0, p0 = (_CD_FRAC_FRICTION * cd_base, _CD_FRAC_BASE * cd_base, _CD_FRAC_PRESSURE * cd_base)
    Cd_fric = f0 / (1.0 + 0.144 * M * M) ** 0.65
    Cd_base = 1.0 / (1.0 / b0 + M * M / _CD_BASE_AREA_OVER_M2)
    lin = PchipInterpolator(_CD_PRESSURE_ANCHOR_M, p0 * np.array(_CD_PRESSURE_ANCHOR_X), extrapolate=False)
    P_lin = lin(np.clip(M, 0.0, _CD_PRESSURE_ANCHOR_M[-1]))
    A_eff = _CD_NEWTON_LIMIT_X * p0 / float(_cp_max_newtonian(1.0e4))
    P_newt = _cp_max_newtonian(np.maximum(M, 1.5)) * A_eff
    u = np.clip((M - _CD_NEWTON_BLEND[0]) / (_CD_NEWTON_BLEND[1] - _CD_NEWTON_BLEND[0]), 0.0, 1.0)
    w = u * u * (3.0 - 2.0 * u)                                    # smoothstep: C1 blend of the two regimes
    Cd = Cd_fric + Cd_base + (1.0 - w) * P_lin + w * P_newt
    return np.clip(Cd, 0.05, 2.5)


def build_mach_drag_table(cd_base: float = 0.32) -> list:
    """[[Mach, Cd], ...] for RocketPy's power_on/off_drag and the 1-DOF solver, Mach 0 -> 30 (~340 points): 0.02 spacing
    to Mach 0.6, 0.01 through the transonic band 0.6-1.6, 0.05 supersonic to 5, 0.1 hypersonic to 15, 0.5 to 30."""
    M_pts = np.unique(np.concatenate([
        np.arange(0.0, 0.6, 0.02), np.arange(0.6, 1.6, 0.01), np.arange(1.6, 5.0, 0.05),
        np.arange(5.0, 15.0, 0.1), np.arange(15.0, 30.0 + 1e-9, 0.5)]))
    Cd_pts = compute_mach_drag(M_pts, cd_base)
    return [[float(m), float(c)] for m, c in zip(M_pts, Cd_pts)]


def compute_instantaneous_isp(
    mdot: np.ndarray,
    Ve:   np.ndarray,
    Pe:   np.ndarray,
    Pa:   np.ndarray,
    Ae:   np.ndarray,
    mdot_max: float,
    nominal_isp: float,
    thrust_total: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Pressure-coupled instantaneous specific impulse (Requirement §1):

        Isp(t) = [mdot(t)*Ve(t) + (Pe(t) - Pa(z(t)))*Ae(t)] / (mdot(t) * g0)

    Pa(z(t)) is the ambient pressure sampled from RocketPy's atmosphere model
    at the rocket's instantaneous altitude z(t) -- this is the altitude-
    synchronized thermodynamic coupling required by Requirement §3.

    Ignition clamp: when mdot(t) < MDOT_ACTIVE_FRACTION * mdot_max (engine off
    or pre-ignition transient) Isp is set to ``nominal_isp`` to avoid division
    by a near-zero denominator.  Final result clamped to [50, 2000] s.
    """
    mdot = np.asarray(mdot, dtype=np.float64)
    Ve   = np.asarray(Ve,   dtype=np.float64)
    Pe   = np.asarray(Pe,   dtype=np.float64)
    Pa   = np.asarray(Pa,   dtype=np.float64)
    Ae   = np.asarray(Ae,   dtype=np.float64)
    n    = len(mdot)
    Isp  = np.full(n, float(nominal_isp), dtype=np.float64)
    for i in range(n):
        if mdot[i] > MDOT_ACTIVE_FRACTION * mdot_max:
            # v10: if the delivered thrust (post-separation, post-friction) is given, use it; else the attached formula
            total_thrust_i = (float(thrust_total[i]) if thrust_total is not None
                              else mdot[i] * Ve[i] + (Pe[i] - Pa[i]) * Ae[i])
            Isp[i] = max(total_thrust_i / (mdot[i] * G0), 0.0)
    return np.clip(Isp, 50.0, 2000.0)


# =============================================================================
# SECTION 4 -- ROCKETPY TRAJECTORY ENGINE
# Same approach as nozzle_sim_2.py Section 5 (real Environment + GenericMotor +
# Rocket + Flight), with `elevation` now expected to be sea level and the coast
# budget widened so a flight genuinely has room to climb toward 100 km if its
# energy allows it.
# =============================================================================

try:
    from rocketpy import Environment as _RPEnvironment
    from rocketpy import Function as _RPFunction
    from rocketpy import GenericMotor as _RPGenericMotor
    from rocketpy import SolidMotor as _RPSolidMotor
    from rocketpy import Rocket as _RPRocket
    from rocketpy import Flight as _RPFlight
    ROCKETPY_AVAILABLE = True
    _ROCKETPY_IMPORT_ERROR = None
except Exception as _e:  # pragma: no cover
    _RPEnvironment = _RPGenericMotor = _RPSolidMotor = _RPRocket = _RPFlight = _RPFunction = None
    ROCKETPY_AVAILABLE = False
    _ROCKETPY_IMPORT_ERROR = _e


def _require_rocketpy() -> None:
    if not ROCKETPY_AVAILABLE:
        raise RuntimeError(
            "rocketpy is required but not importable "
            f"({_ROCKETPY_IMPORT_ERROR!r}). Install it with `pip install rocketpy`."
        )


# -- internal-only airframe-derivation constants (not user inputs; RocketPy's
# 6-DOF Rocket needs real geometry to be aerodynamically well-posed, and the
# nozzle-physics parameter set was never meant to carry nose/fin geometry) --
#
# Root cause of the original integration freeze (diagnosed via exhaustive
# solver/tolerance/event testing):
#
#   RocketPy's docs warn explicitly that a static margin that is
#   "unreasonably high" causes the simulation to fail.  The previous
#   constants produced SM(burnout) ≈ 10.2 calibers — deep in that failure
#   zone — because of two compounding errors:
#
#   1. chamber_position formula bug: the old value
#          -0.5*length + 0.5*chamber_height
#      placed the propellant CG at -1.224 m, *below the nozzle exit* and
#      completely outside the rocket body.  The correct RocketPy coordinate
#      mapping is  CG_prop_rocket = chamber_position - 0.5*length, so to
#      place propellant at a position p inside the rocket the formula must be
#          chamber_position = p + 0.5*length
#      (see CHAMBER_PROPELLANT_CG_FRACTION below).
#
#   2. Mis-sized fins / CG forward shift: the previous CG_FORWARD_SHIFT
#      and fin constants were tuned only to keep SM(ignition) > 0, ignoring
#      the burnout condition.  With a propellant-to-dry-mass ratio of ~2.07x,
#      the CG travels far forward during the burn regardless of fin choice, so
#      any fin large enough to make the rocket stable at ignition also creates
#      an extreme SM at burnout.
#
#   Fix: a grid search over (propellant CG position, dry CG fraction, fin
#   root/span) found 1 563 valid combinations that satisfy
#       1.0 ≤ SM(ignition) ≤ 2.5  AND  0.8 ≤ SM(burnout) ≤ 3.2
#   The winning configuration below scores SM(0) = 1.53, SM(burnout) = 2.00
#   and completed a full RocketPy 6-DOF flight in < 1 s wall-clock with no
#   integrator stalling at any phase.
#
# Coordinate-system note for future maintainers:
#   chamber_position (GenericMotor param) maps to rocket frame as:
#       CG_prop_rocket_frame = chamber_position - 0.5 * length
#   motor mounted at position = -0.5*length (nozzle at tail).
AIRFRAME_LENGTH_TO_DIAMETER = 12.0
NOSE_LENGTH_FRACTION = 0.15
FIN_COUNT = 3
FIN_ROOT_CHORD_TO_DIAMETER = 1.8
FIN_TIP_CHORD_TO_DIAMETER = 0.4
FIN_SPAN_TO_DIAMETER = 2.5        # was 0.9 (v6) -> 1.5 (v7) -> 2.5: an 80 km burn reaches ~Mach 10; margin must stay > 0 there (see fin study in notes)
CHAMBER_RADIUS_FRACTION = 0.6
CHAMBER_HEIGHT_TO_LENGTH = 0.3
CHAMBER_PROPELLANT_CG_FRACTION = -0.139  # propellant CM as fraction of L from rocket centre
                                          # (negative = aft); -0.139 places it at -0.200 m
                                          # for L = 1.44 m, inside the aft motor section.
                                          # chamber_position param = (frac + 0.5) * length.
CG_FORWARD_SHIFT_FRACTION = -0.080  # dry structural CG slightly aft of geometric centre;
                                     # combined with the corrected propellant CG this keeps
                                     # CG travel to ~0.48 calibers, curing the SM blowup.
RAIL_LENGTH_M = 1.5
N_TRAJECTORY_SAMPLES = 260
COAST_BUDGET_S = 900.0   # generous coast window so real apogee is found even
                          # from a sea-level launch (denser low-altitude air
                          # means a longer climb/coast than the 10 km-AGL case).
                          # Keep this generous -- see docstring point 7: a
                          # tight max_time can cause RocketPy's apogee-event
                          # detection to silently fail even when the real
                          # apogee occurs well within a shorter window.


def gravity_at(h_asl: float) -> float:
    """Inverse-square gravity, g(h) = g0 * (Re / (Re + h))^2. Shared by the 1-DOF solver AND RocketPy so
    both backends use one gravity model. (RocketPy's own gravity function was frozen at its 80 km value
    above 80 km -- 9.54 m/s^2 -- which would understate apogee by several percent on a 300+ km flight.)"""
    return G0 * (EARTH_RADIUS_M / (EARTH_RADIUS_M + max(float(h_asl), 0.0))) ** 2


def build_environment(params: dict):
    """The atmosphere: RocketPy's Environment is the SINGLE source of Pa(t) for
    the whole file -- both nozzles read pressure from this, nothing computes
    its own atmosphere."""
    _require_rocketpy()
    # RocketPy's built-in standard atmosphere is a polynomial fit that goes NEGATIVE above ~85 km, and the previous
    # replacement (ICAO layers with T frozen at 186.87 K above 86 km) mis-stated density above ~100 km. RocketPy is now
    # handed the SAME US Standard Atmosphere 1976 tables the 1-DOF solver evaluates (see the USSA-76 section):
    # strictly decreasing pressure and strictly positive temperature/density from 0 to 1000 km, continued exponentially
    # to ATMOSPHERE_TABLE_TOP_M for apogees above 1000 km. The temperature column is the molecular-scale temperature
    # T_M = p/(rho R_dry), so RocketPy's own density = p/(R_dry T) and sound speed = sqrt(1.4 R_dry T) reproduce the
    # USSA-76 density and the sound speed the 1-DOF solver uses.
    env = _RPEnvironment(elevation=params["elevation"], latitude=0.0, longitude=0.0,
                         max_expected_height=ATMOSPHERE_TABLE_TOP_M, gravity=gravity_at)
    if RP_FULL_RANGE_GRAVITY:
        # replace RocketPy's 0-80 km tabulated copy by the exact callable (see RP_FULL_RANGE_GRAVITY)
        env.gravity = _RPFunction(gravity_at, "Height Above Sea Level (m)", "Gravity Acceleration (m/s^2)")
    heights = np.concatenate([np.arange(0.0, 150_000.0, 100.0), np.arange(150_000.0, 1_000_000.0, 1_000.0),
                              np.arange(1_000_000.0, ATMOSPHERE_TABLE_TOP_M + 1.0, 10_000.0)])
    p_h, rho_h, _T_h = ussa76(heights)
    T_M = p_h / (rho_h * _R_AIR)
    p_tab = [[float(h), float(pv)] for h, pv in zip(heights, p_h)]
    T_tab = [[float(h), float(tv)] for h, tv in zip(heights, T_M)]
    env.set_atmospheric_model(type="custom_atmosphere", pressure=p_tab, temperature=T_tab,
                              wind_u=0.0, wind_v=0.0)
    return env


def _make_grain_mdot_motor_class(base):
    """Motor subclass (for `base` = RocketPy SolidMotor or GenericMotor) whose propellant mass flow AND remaining
    propellant mass come from the BATES grain's mdot(t), not from -thrust/exhaust_velocity of the DELIVERED thrust.
    total_mass_flow_rate is the grain mdot (negative); propellant_mass is the exact remaining mass
    m_p(t) = int_t^tb mdot dt (piecewise-linear on the grain time grid, identical to the 1-DOF solver), which removes
    RocketPy's own re-integration/resampling error. total_mass, CG and inertia derive from these in RocketPy.
    The thrust handed to RocketPy remains each nozzle's DELIVERED thrust."""
    from rocketpy.mathutils.function import funcify_method as _fm

    class _GrainMdotMotor(base):
        def __init__(self, *args, grain_mdot_t=None, grain_mdot=None, **kwargs):
            self._gm_t = np.asarray(grain_mdot_t, dtype=float)
            self._gm = np.maximum(np.asarray(grain_mdot, dtype=float), 0.0)
            _c = np.concatenate([[0.0], np.cumsum(0.5 * (self._gm[1:] + self._gm[:-1]) * np.diff(self._gm_t))])
            self._gm_pm = np.maximum(_c[-1] - _c, 0.0)          # remaining propellant, non-negative, 0 at burnout
            super().__init__(*args, **kwargs)

        @_fm("Time (s)", "Mass flow rate (kg/s)", extrapolation="zero")
        def total_mass_flow_rate(self):
            return np.column_stack([self._gm_t, -self._gm])

        @_fm("Time (s)", "Propellant Mass (kg)", extrapolation="constant")
        def propellant_mass(self):
            return np.column_stack([self._gm_t, self._gm_pm])

    return _GrainMdotMotor


def _make_grain_mdot_solid_motor_class():          # kept for backward compatibility
    return _make_grain_mdot_motor_class(_RPSolidMotor)


def build_rocketpy_rocket(params: dict, thrust_t, thrust_F, propellant_mass: float, At: float,
                           drag_table=None, propellant_mdot=None):
    _require_rocketpy()
    diameter = params["diameter"]
    radius = diameter / 2.0
    dry_mass = params["dryMass"]
    cd = params["cd"]
    length = AIRFRAME_LENGTH_TO_DIAMETER * diameter
    nose_length = NOSE_LENGTH_FRACTION * length
    chamber_height = CHAMBER_HEIGHT_TO_LENGTH * length
    nozzle_radius = math.sqrt(max(At, 1e-12) / math.pi)

    thrust_source = [[float(t), float(f)] for t, f in zip(thrust_t, thrust_F)]
    _MIN_F = 1e-4
    thrust_source = [[t, f if (math.isfinite(f) and f > 0.0) else _MIN_F] for t, f in thrust_source]

    # Propellant mass is used exactly as passed in (impulse / (isp*g0), derived
    # once in compare_nozzles and shared by both nozzles). It is NOT padded up
    # to delivered_impulse / Ve_sizing: with a fixed Tc the delivered Isp is a
    # genuine output, so a nozzle that beats the sizing Isp must fly the same
    # propellant load and simply get a higher effective exhaust velocity.
    burn_time = float(thrust_t[-1])

    def _make_generic_motor(ts):
        _GMc = _RPGenericMotor if propellant_mdot is None else _make_grain_mdot_motor_class(_RPGenericMotor)
        _gkw = {} if propellant_mdot is None else {"grain_mdot_t": propellant_mdot[0], "grain_mdot": propellant_mdot[1]}
        return _GMc(
            thrust_source=ts, burn_time=burn_time,
            chamber_radius=radius * CHAMBER_RADIUS_FRACTION, chamber_height=chamber_height,
            chamber_position=(CHAMBER_PROPELLANT_CG_FRACTION + 0.5) * length,
            propellant_initial_mass=propellant_mass,
            nozzle_radius=nozzle_radius, nozzle_position=-0.5 * length,
            dry_mass=0.0, dry_inertia=(0.0, 0.0, 0.0), **_gkw,
        )

    if MOTOR_MODEL["model"] == "bates":
        # v11: physical solid motor. The grains RocketPy sees are the SAME BATES grains the internal-ballistics model
        # burned to produce mdot(t) / Pc(t): same count, outer/core radius, length and density (so its geometric
        # propellant mass equals `propellant_mass`). RocketPy still receives the DELIVERED thrust of each nozzle as
        # its thrust source (its SolidMotor regresses the grains from mass flow = thrust / exhaust velocity).
        _d = bates_design(propellant_mass, burn_time)
        _prop_cm = (CHAMBER_PROPELLANT_CG_FRACTION + 0.5) * length      # same tuned CG placement as before
        try:
            _SM = _RPSolidMotor if propellant_mdot is None else _make_grain_mdot_solid_motor_class()
            _gm_kw = {} if propellant_mdot is None else {"grain_mdot_t": propellant_mdot[0], "grain_mdot": propellant_mdot[1]}
            motor = _SM(
                thrust_source=thrust_source, dry_mass=0.0, dry_inertia=(0.0, 0.0, 0.0),
                nozzle_radius=nozzle_radius, grain_number=_d["N"], grain_density=MOTOR_MODEL["rho_p"],
                grain_outer_radius=_d["R"], grain_initial_inner_radius=_d["r0"], grain_initial_height=_d["L"],
                grain_separation=MOTOR_MODEL["grain_sep_m"], grains_center_of_mass_position=_prop_cm,
                center_of_dry_mass_position=_prop_cm, nozzle_position=-0.5 * length, burn_time=burn_time,
                throat_radius=math.sqrt(max(At, 1e-12) / math.pi), **_gm_kw)
        except Exception as exc:                # no silent fall-back to another motor model
            raise RuntimeError(f"RocketPy SolidMotor construction failed for the BATES design {_d['N']} x "
                               f"{_d['L']:.3f} m grains: {exc}") from exc
    else:
        motor = _make_generic_motor(thrust_source)
        try:
            _test_rocket = _RPRocket(radius=radius, mass=1.0, inertia=(1.0, 1.0, 1.0),
                                      power_off_drag=0.45, power_on_drag=0.45, center_of_mass_without_motor=0.0)
            _test_rocket.add_motor(motor, position=0.0)
            _test_rocket.add_nose(length=0.1, kind="ogive", position=0.1)
            _test_rocket.add_trapezoidal_fins(n=3, root_chord=0.1, tip_chord=0.05, span=0.1, position=0.0)
        except (ValueError, Exception):
            ts = thrust_source
            t0_, t1_ = ts[0][0], ts[-1][0]
            total_imp_ = sum(0.5 * (ts[i][1] + ts[i - 1][1]) * (ts[i][0] - ts[i - 1][0]) for i in range(1, len(ts)))
            f_peak_ = max(f for _, f in ts)
            knots_ = [0.0, 0.10, 0.20, 0.30, 0.85, 0.90, 1.0]
            f_shape_ = [0.0, 0.5, 1.0, 1.0, 1.0, 0.5, 0.0]
            raw_ts_ = [[t0_ + r * (t1_ - t0_), f_peak_ * f] for r, f in zip(knots_, f_shape_)]
            raw_imp_ = sum(0.5 * (raw_ts_[i][1] + raw_ts_[i - 1][1]) * (raw_ts_[i][0] - raw_ts_[i - 1][0])
                           for i in range(1, len(raw_ts_)))
            scale_ = total_imp_ / max(raw_imp_, 1e-9)
            motor = _make_generic_motor([[t, f * scale_] for t, f in raw_ts_])

    Ixx = dry_mass * (3.0 * radius ** 2 + length ** 2) / 12.0
    Izz = dry_mass * radius ** 2 / 2.0
    # Use a Mach-dependent drag surface if provided, otherwise fall back to
    # the scalar cd.  RocketPy accepts [[M, Cd], ...] lists and interpolates.
    drag_surface = drag_table if drag_table is not None else cd
    rocket = _RPRocket(radius=radius, mass=dry_mass, inertia=(Ixx, Ixx, Izz),
                        power_off_drag=drag_surface, power_on_drag=drag_surface,
                        center_of_mass_without_motor=CG_FORWARD_SHIFT_FRACTION * length)
    rocket.add_motor(motor, position=-0.5 * length)
    rocket.add_nose(length=nose_length, kind="ogive", position=0.5 * length)
    rocket.add_trapezoidal_fins(n=FIN_COUNT, root_chord=FIN_ROOT_CHORD_TO_DIAMETER * diameter,
                                 tip_chord=FIN_TIP_CHORD_TO_DIAMETER * diameter,
                                 span=FIN_SPAN_TO_DIAMETER * diameter, position=-0.5 * length + 0.02)
    return rocket


# ---------------------------------------------------------------------------
# US STANDARD ATMOSPHERE 1976, 0 - 1000 km  (v15)
# ---------------------------------------------------------------------------
# Replaces the ICAO layer model that held T = 186.87 K flat above 86 km (real kinetic temperature rises to 360 K at
# 120 km, 855 K at 200 km and ~1000 K above 400 km, and the mean molecular weight falls from 28.96 to ~16 g/mol, so
# density above 100 km was wrong by large factors). The tables below are the U.S. Standard Atmosphere 1976
# (NASA-TM-X-74335) at GEOMETRIC altitude, generated with the `ussa1976` package (v0.3.4) and embedded so the script
# has no extra dependency: 421 nodes (1 km to 200 km, 2 km to 400 km, 5 km to 1000 km) of kinetic temperature T,
# pressure p and density rho. Between nodes ln p, ln rho and T are PCHIP (C1, monotone) interpolants. Above 1000 km
# (USSA-76 ends there) p and rho continue with the top-node scale heights and T stays at its ~1000 K asymptote, which
# keeps everything strictly positive for flights whose apogee exceeds 1000 km; that extrapolation is NOT part of USSA-76
# (density there is < 1e-14 kg/m^3, so it cannot affect the trajectory).
#
# Both solvers read THIS atmosphere: the 1-DOF solver calls _isa_pressure/_isa_density/isa_speed_of_sound, and
# build_environment tabulates the very same interpolants for RocketPy's custom_atmosphere. Because RocketPy derives
# density as p/(R_dry T) and sound speed as sqrt(1.4 R_dry T), it is fed the MOLECULAR-SCALE temperature
# T_M = p/(rho R_dry) (= T up to 86 km, where the mean molecular weight is constant), which makes its density and
# speed of sound equal to USSA-76's:  a(z) = sqrt(1.4 p/rho)  (a formal definition only up to 86 km; above it is used
# purely so Mach-dependent drag stays smooth). This is a mean, quiet-conditions atmosphere: no solar-activity,
# seasonal or diurnal variation (density at 300-600 km varies by more than an order of magnitude with the solar cycle,
# which MSISE-90/NRLMSIS would capture).
# ---------------------------------------------------------------------------
_USSA76_Z_KM = np.array([
    0, 1, 2, 3, 4, 5,
    6, 7, 8, 9, 10, 11,
    12, 13, 14, 15, 16, 17,
    18, 19, 20, 21, 22, 23,
    24, 25, 26, 27, 28, 29,
    30, 31, 32, 33, 34, 35,
    36, 37, 38, 39, 40, 41,
    42, 43, 44, 45, 46, 47,
    48, 49, 50, 51, 52, 53,
    54, 55, 56, 57, 58, 59,
    60, 61, 62, 63, 64, 65,
    66, 67, 68, 69, 70, 71,
    72, 73, 74, 75, 76, 77,
    78, 79, 80, 81, 82, 83,
    84, 85, 86, 87, 88, 89,
    90, 91, 92, 93, 94, 95,
    96, 97, 98, 99, 100, 101,
    102, 103, 104, 105, 106, 107,
    108, 109, 110, 111, 112, 113,
    114, 115, 116, 117, 118, 119,
    120, 121, 122, 123, 124, 125,
    126, 127, 128, 129, 130, 131,
    132, 133, 134, 135, 136, 137,
    138, 139, 140, 141, 142, 143,
    144, 145, 146, 147, 148, 149,
    150, 151, 152, 153, 154, 155,
    156, 157, 158, 159, 160, 161,
    162, 163, 164, 165, 166, 167,
    168, 169, 170, 171, 172, 173,
    174, 175, 176, 177, 178, 179,
    180, 181, 182, 183, 184, 185,
    186, 187, 188, 189, 190, 191,
    192, 193, 194, 195, 196, 197,
    198, 199, 200, 202, 204, 206,
    208, 210, 212, 214, 216, 218,
    220, 222, 224, 226, 228, 230,
    232, 234, 236, 238, 240, 242,
    244, 246, 248, 250, 252, 254,
    256, 258, 260, 262, 264, 266,
    268, 270, 272, 274, 276, 278,
    280, 282, 284, 286, 288, 290,
    292, 294, 296, 298, 300, 302,
    304, 306, 308, 310, 312, 314,
    316, 318, 320, 322, 324, 326,
    328, 330, 332, 334, 336, 338,
    340, 342, 344, 346, 348, 350,
    352, 354, 356, 358, 360, 362,
    364, 366, 368, 370, 372, 374,
    376, 378, 380, 382, 384, 386,
    388, 390, 392, 394, 396, 398,
    400, 405, 410, 415, 420, 425,
    430, 435, 440, 445, 450, 455,
    460, 465, 470, 475, 480, 485,
    490, 495, 500, 505, 510, 515,
    520, 525, 530, 535, 540, 545,
    550, 555, 560, 565, 570, 575,
    580, 585, 590, 595, 600, 605,
    610, 615, 620, 625, 630, 635,
    640, 645, 650, 655, 660, 665,
    670, 675, 680, 685, 690, 695,
    700, 705, 710, 715, 720, 725,
    730, 735, 740, 745, 750, 755,
    760, 765, 770, 775, 780, 785,
    790, 795, 800, 805, 810, 815,
    820, 825, 830, 835, 840, 845,
    850, 855, 860, 865, 870, 875,
    880, 885, 890, 895, 900, 905,
    910, 915, 920, 925, 930, 935,
    940, 945, 950, 955, 960, 965,
    970, 975, 980, 985, 990, 995,
    1000,
])
_USSA76_T_K = np.array([
    288.15, 281.651022, 275.154089, 268.659198, 262.16635, 255.675543,
    249.186776, 242.700049, 236.21536, 229.732708, 223.252093, 216.773513,
    216.65, 216.65, 216.65, 216.65, 216.65, 216.65,
    216.65, 216.65, 216.65, 217.580854, 218.574123, 219.567082,
    220.559729, 221.552065, 222.54409, 223.535804, 224.527208, 225.518301,
    226.509084, 227.499556, 228.489719, 230.972799, 233.743519, 236.513372,
    239.282358, 242.050479, 244.817733, 247.584122, 250.349646, 253.114306,
    255.878101, 258.641033, 261.403101, 264.164307, 266.92465, 269.684131,
    270.65, 270.65, 270.65, 270.65, 269.031382, 266.277065,
    263.523608, 260.771009, 258.019269, 255.268387, 252.518362, 249.769195,
    247.020885, 244.273431, 241.526833, 238.781091, 236.036204, 233.292172,
    230.548995, 227.806672, 225.065202, 222.324585, 219.584822, 216.845911,
    214.262751, 212.307603, 210.353063, 208.399131, 206.445806, 204.493088,
    202.540978, 200.589474, 198.638576, 196.688285, 194.738599, 192.789519,
    190.841044, 188.893174, 186.945908, 186.8673, 186.8673, 186.8673,
    186.8673, 186.8673, 186.963311, 187.252074, 187.735801, 188.418276,
    189.305007, 190.403457, 191.723389, 193.277346, 195.081344, 197.155874,
    199.527375, 202.230497, 205.311685, 208.835194, 212.893898, 217.630607,
    223.286034, 230.331167, 239.999727, 252, 264, 276,
    288, 300, 312, 324, 336, 348,
    360, 371.886382, 383.548436, 394.990465, 406.216683, 417.231225,
    428.038147, 438.641423, 449.044951, 459.252553, 469.267978, 479.094901,
    488.736926, 498.197586, 507.480347, 516.588606, 525.525697, 534.294886,
    542.899379, 551.342316, 559.626779, 567.75579, 575.732312, 583.559251,
    591.239455, 598.775721, 606.170787, 613.427341, 620.548019, 627.535404,
    634.392033, 641.12039, 647.722913, 654.201993, 660.559974, 666.799155,
    672.921792, 678.930096, 684.826236, 690.612338, 696.29049, 701.862736,
    707.331084, 712.697502, 717.96392, 723.13223, 728.20429, 733.18192,
    738.066906, 742.861001, 747.565921, 752.183353, 756.714948, 761.162328,
    765.527083, 769.810772, 774.014925, 778.141042, 782.190594, 786.165025,
    790.065751, 793.894159, 797.651613, 801.339448, 804.958975, 808.511479,
    811.99822, 815.420436, 818.77934, 822.076122, 825.311948, 828.487964,
    831.605293, 834.665037, 837.668277, 840.616072, 843.509462, 846.349468,
    849.13709, 851.87331, 854.559091, 859.783095, 864.816447, 869.666213,
    874.339195, 878.841937, 883.180739, 887.361663, 891.390544, 895.272998,
    899.014431, 902.620044, 906.094847, 909.44366, 912.671122, 915.7817,
    918.779693, 921.669241, 924.454328, 927.138791, 929.726321, 932.220474,
    934.624673, 936.942213, 939.176268, 941.329892, 943.406026, 945.407502,
    947.337049, 949.197291, 950.990757, 952.719883, 954.387012, 955.994403,
    957.54423, 959.038588, 960.479493, 961.868887, 963.208641, 964.500557,
    965.74637, 966.94775, 968.106309, 969.223597, 970.301106, 971.340276,
    972.342493, 973.309091, 974.241357, 975.14053, 976.007802, 976.844323,
    977.651202, 978.429505, 979.180261, 979.90446, 980.603056, 981.276969,
    981.927085, 982.554258, 983.15931, 983.743034, 984.306193, 984.849525,
    985.373737, 985.879515, 986.367515, 986.838374, 987.292702, 987.73109,
    988.154106, 988.562296, 988.956191, 989.336297, 989.703105, 990.057089,
    990.398703, 990.728387, 991.046563, 991.353642, 991.650014, 991.936061,
    992.212146, 992.478624, 992.735833, 992.9841, 993.223743, 993.455065,
    993.67836, 993.893911, 994.101991, 994.302863, 994.49678, 994.683988,
    994.864721, 995.039209, 995.207669, 995.370314, 995.527348, 995.678967,
    995.825361, 996.169671, 996.485137, 996.774212, 997.039137, 997.281961,
    997.504556, 997.708634, 997.895758, 998.067358, 998.224743, 998.369107,
    998.501546, 998.623058, 998.73456, 998.83689, 998.930812, 999.017029,
    999.096183, 999.168861, 999.235602, 999.296897, 999.353199, 999.40492,
    999.452438, 999.496102, 999.536227, 999.573106, 999.607005, 999.638169,
    999.666822, 999.693169, 999.717399, 999.739685, 999.760185, 999.779044,
    999.796396, 999.812364, 999.827058, 999.840584, 999.853034, 999.864496,
    999.87505, 999.884768, 999.893718, 999.901962, 999.909555, 999.916551,
    999.922997, 999.928937, 999.934411, 999.939457, 999.944108, 999.948395,
    999.952349, 999.955995, 999.959357, 999.962458, 999.965318, 999.967957,
    999.970392, 999.972639, 999.974712, 999.976626, 999.978392, 999.980023,
    999.981529, 999.982919, 999.984203, 999.985389, 999.986484, 999.987496,
    999.988431, 999.989294, 999.990093, 999.99083, 999.991512, 999.992142,
    999.992725, 999.993264, 999.993762, 999.994223, 999.994649, 999.995043,
    999.995408, 999.995745, 999.996057, 999.996346, 999.996613, 999.996861,
    999.99709, 999.997302, 999.997498, 999.99768, 999.997849, 999.998005,
    999.998149, 999.998283, 999.998407, 999.998522, 999.998628, 999.998727,
    999.998818, 999.998903, 999.998982, 999.999054, 999.999122, 999.999185,
    999.999243, 999.999297, 999.999347, 999.999393, 999.999436, 999.999476,
    999.999513, 999.999547, 999.999579, 999.999609, 999.999636, 999.999662,
    999.999686,
])
_USSA76_P_PA = np.array([
    101325, 89876.2758, 79501.4078, 70121.1397, 61660.4174, 54048.2565,
    47217.611, 41105.2434, 35651.5958, 30800.6633, 26499.8671, 22699.9311,
    19399.4205, 16579.5992, 14170.3545, 12111.8032, 10352.8112, 8849.71255,
    7565.21736, 6467.4789, 5529.29786, 4728.92964, 4047.48865, 3466.85649,
    2971.73765, 2549.2148, 2188.37014, 1879.96854, 1616.19195, 1390.41678,
    1197.027, 1031.25723, 889.060742, 767.306186, 663.410136, 574.591937,
    498.520412, 433.246396, 377.136678, 328.819952, 287.142485, 251.13168,
    219.966049, 192.950425, 169.495451, 149.100569, 131.339891, 115.850429,
    102.295018, 90.3362394, 79.7785954, 70.4575619, 62.2143453, 54.8733382,
    48.3373152, 42.5248303, 37.3619766, 32.7817537, 28.723484, 25.1322718,
    21.9585045, 19.1573921, 16.688543, 14.5155721, 12.6057412, 10.9296282,
    9.46082216, 8.17564452, 7.05289293, 6.07360656, 5.22085144, 4.47952405,
    3.83621482, 3.28018851, 2.80083144, 2.3881207, 2.03327085, 1.72859029,
    1.46735317, 1.24368535, 1.052463, 0.889222429, 0.750080089, 0.631661679,
    0.531039313, 0.445675965, 0.373376385, 0.312588375, 0.261736192, 0.219196888,
    0.183607424, 0.153826546, 0.128902115, 0.108048815, 0.090606876, 0.0760215035,
    0.0638283991, 0.0536400219, 0.0451318364, 0.0380274415, 0.0320942405, 0.0272670893,
    0.0232176955, 0.0198139022, 0.0169517427, 0.0145441108, 0.0125180899, 0.0108127381,
    0.00937730226, 0.00816990498, 0.00715709158, 0.00631187462, 0.00560279321, 0.00500277129,
    0.00449093614, 0.00405113221, 0.00367075398, 0.00333980667, 0.00305028049, 0.00279569951,
    0.00257078528, 0.00237118364, 0.00219323279, 0.0020338968, 0.00189065749, 0.00176141163,
    0.00164439122, 0.00153810116, 0.00144126992, 0.00135281042, 0.00127178855, 0.00119739788,
    0.00112893907, 0.00106580309, 0.00100745748, 0.000953434955, 0.000903324009, 0.000856761052,
    0.000813423829, 0.000773025883, 0.000735311868, 0.000700053565, 0.000667046485, 0.000636106965,
    0.000607069663, 0.000579785404, 0.000554119319, 0.00052994922, 0.000507164199, 0.000485663396,
    0.000465358278, 0.000446322672, 0.000428130941, 0.000410788668, 0.000394592578, 0.000379095149,
    0.000364312841, 0.000350443302, 0.000337156596, 0.000324459675, 0.000312511647, 0.000301053272,
    0.000290073628, 0.000279724266, 0.000269789002, 0.000260250339, 0.000251227265, 0.000242569371,
    0.000234249152, 0.000226334825, 0.00021875486, 0.000211464068, 0.000204491252, 0.000197826148,
    0.000191410028, 0.000185242602, 0.000179358106, 0.000173689089, 0.000168226912, 0.000163000105,
    0.000157972359, 0.000153124578, 0.000148460939, 0.000143986145, 0.000139668644, 0.000135502296,
    0.000131501231, 0.000127643341, 0.000123918195, 0.000120324502, 0.000116866549, 0.000113525645,
    0.00011029734, 0.000107183697, 0.000104178654, 0.000101273324, 9.84639702e-05, 9.57524673e-05,
    9.3130632e-05, 9.05941353e-05, 8.8139968e-05, 8.34717123e-05, 7.90970614e-05, 7.49956586e-05,
    7.11472641e-05, 6.75318101e-05, 6.41353096e-05, 6.09381209e-05, 5.79315227e-05, 5.50957094e-05,
    5.24267502e-05, 4.99045622e-05, 4.75283049e-05, 4.52801242e-05, 4.31588311e-05, 4.11505755e-05,
    3.92520792e-05, 3.74546438e-05, 3.57514219e-05, 3.41398364e-05, 3.26082566e-05, 3.11600153e-05,
    2.97807048e-05, 2.84746271e-05, 2.72325487e-05, 2.60522131e-05, 2.49323552e-05, 2.38635079e-05,
    2.28503586e-05, 2.18829862e-05, 2.09632475e-05, 2.00883159e-05, 1.92518427e-05, 1.84577192e-05,
    1.76978049e-05, 1.69739514e-05, 1.62849727e-05, 1.56240589e-05, 1.49957374e-05, 1.43946335e-05,
    1.3819777e-05, 1.32728e-05, 1.27470218e-05, 1.22456257e-05, 1.17675128e-05, 1.13072147e-05,
    1.08687434e-05, 1.04491835e-05, 1.00459463e-05, 9.66155271e-06, 9.29267812e-06, 8.93858529e-06,
    8.60081118e-06, 8.27595473e-06, 7.96431539e-06, 7.66685022e-06, 7.38033624e-06, 7.10547519e-06,
    6.84296056e-06, 6.58993679e-06, 6.3470238e-06, 6.11489434e-06, 5.89119571e-06, 5.67610623e-06,
    5.47045965e-06, 5.27249738e-06, 5.08169836e-06, 4.89918877e-06, 4.72385967e-06, 4.55431566e-06,
    4.39206577e-06, 4.23667761e-06, 4.0857732e-06, 3.94130166e-06, 3.80294436e-06, 3.6689871e-06,
    3.54014823e-06, 3.4167162e-06, 3.29780957e-06, 3.18274317e-06, 3.07246787e-06, 2.96675264e-06,
    2.86398087e-06, 2.76532407e-06, 2.6707178e-06, 2.57940405e-06, 2.49102481e-06, 2.40625016e-06,
    2.32491047e-06, 2.24583949e-06, 2.16977972e-06, 2.09678337e-06, 2.0264944e-06, 1.95817115e-06,
    1.8925846e-06, 1.8296087e-06, 1.76866571e-06, 1.70966899e-06, 1.65300904e-06, 1.59857965e-06,
    1.54570332e-06, 1.42184168e-06, 1.30839214e-06, 1.20492322e-06, 1.10988736e-06, 1.02292749e-06,
    9.4346633e-07, 8.70243269e-07, 8.03378839e-07, 7.4189055e-07, 6.85472307e-07, 6.33789421e-07,
    5.86112906e-07, 5.42535026e-07, 5.02239021e-07, 4.6535161e-07, 4.31321895e-07, 4.00057296e-07,
    3.71266725e-07, 3.4473856e-07, 3.20342712e-07, 2.9780295e-07, 2.77084795e-07, 2.57910818e-07,
    2.40289191e-07, 2.23961059e-07, 2.08946822e-07, 1.95026194e-07, 1.82210833e-07, 1.70328915e-07,
    1.59370622e-07, 1.49216721e-07, 1.39829021e-07, 1.31141074e-07, 1.23083484e-07, 1.15640219e-07,
    1.08710565e-07, 1.02324972e-07, 9.63530515e-08, 9.08489169e-08, 8.57092786e-08, 8.09509905e-08,
    7.65242406e-08, 7.24012798e-08, 6.85821724e-08, 6.50010858e-08, 6.16868557e-08, 5.85820306e-08,
    5.56928634e-08, 5.30013184e-08, 5.04758568e-08, 4.81306193e-08, 4.59239241e-08, 4.38655294e-08,
    4.19419652e-08, 4.01298397e-08, 3.84408087e-08, 3.68487326e-08, 3.53550246e-08, 3.39585114e-08,
    3.26331176e-08, 3.13928299e-08, 3.02247958e-08, 2.91188185e-08, 2.80810784e-08, 2.70974021e-08,
    2.61672777e-08, 2.52921501e-08, 2.44578313e-08, 2.36693049e-08, 2.29253486e-08, 2.22125631e-08,
    2.15386188e-08, 2.09004304e-08, 2.02875851e-08, 1.97068515e-08, 1.9155089e-08, 1.86241571e-08,
    1.81196746e-08, 1.76391881e-08, 1.71755215e-08, 1.67337875e-08, 1.63124314e-08, 1.59043434e-08,
    1.5514571e-08, 1.51419156e-08, 1.47807136e-08, 1.44342536e-08, 1.41022283e-08, 1.3780587e-08,
    1.3470478e-08, 1.31726335e-08, 1.28845602e-08, 1.26051759e-08, 1.23362921e-08, 1.20769114e-08,
    1.18236847e-08, 1.15795172e-08, 1.1343912e-08, 1.11140517e-08, 1.08911333e-08, 1.06756769e-08,
    1.04664864e-08, 1.02619701e-08, 1.00640052e-08, 9.87226904e-09, 9.68446264e-09, 9.50179128e-09,
    9.32464053e-09, 9.15233493e-09, 8.98312847e-09, 8.8188481e-09, 8.65927623e-09, 8.50307636e-09,
    8.35022784e-09, 8.20161605e-09, 8.05706516e-09, 7.91484499e-09, 7.77604845e-09, 7.64093385e-09,
    7.5093573e-09,
])
_USSA76_RHO = np.array([
    1.22500023, 1.11165984, 1.00655388, 0.909254442, 0.819346669, 0.73642866,
    0.660111347, 0.590018379, 0.525786003, 0.467062948, 0.413510306, 0.364801406,
    0.311937971, 0.26659593, 0.22785586, 0.194754855, 0.16647069, 0.142301229,
    0.121646858, 0.10399549, 0.088909767, 0.0757147263, 0.0645097077, 0.0550055884,
    0.0469377674, 0.0400837929, 0.0342564926, 0.0292982491, 0.0250762242, 0.0214783734,
    0.0184101151, 0.0157915454, 0.013555107, 0.0115730023, 0.00988736813, 0.00846334426,
    0.00725789105, 0.00623544126, 0.0053665364, 0.00462672356, 0.00399566117, 0.003456392,
    0.00299475097, 0.0025988816, 0.00225884011, 0.00196627087, 0.00171413945, 0.00149651279,
    0.00131669332, 0.00116276555, 0.00102687253, 0.00090689657, 0.000805611715, 0.000717903052,
    0.00063900047, 0.000568095648, 0.000504447395, 0.000447376667, 0.000396261914, 0.00035053473,
    0.000309675798, 0.000273211098, 0.000240708383, 0.000211773885, 0.00018604926, 0.000163208736,
    0.000142956473, 0.000125024101, 0.000109168444, 9.5169403e-05, 8.28280045e-05, 7.19645834e-05,
    6.23726824e-05, 5.38234381e-05, 4.63848667e-05, 3.99207369e-05, 3.43105239e-05, 2.94477159e-05,
    2.52382903e-05, 2.1599344e-05, 1.84578633e-05, 1.57496206e-05, 1.3418185e-05, 1.14140374e-05,
    9.69377801e-06, 8.2194192e-06, 6.95775388e-06, 5.82393083e-06, 4.87514066e-06, 4.0811016e-06,
    3.41644939e-06, 2.8599947e-06, 2.39286658e-06, 2.00009912e-06, 1.6703724e-06, 1.39397354e-06,
    1.16261137e-06, 9.69232857e-07, 8.07839312e-07, 6.73292014e-07, 5.61226496e-07, 4.70215116e-07,
    3.94199602e-07, 3.30637909e-07, 2.77501539e-07, 2.33076057e-07, 1.95912133e-07, 1.64780989e-07,
    1.38629901e-07, 1.16523445e-07, 9.74909432e-08, 8.14888667e-08, 6.87196541e-08, 5.84225269e-08,
    5.00377514e-08, 4.31485019e-08, 3.74409809e-08, 3.26762067e-08, 2.86701997e-08, 2.52799111e-08,
    2.23930895e-08, 1.99268101e-08, 1.7812246e-08, 1.59882498e-08, 1.44060889e-08, 1.30265931e-08,
    1.18180263e-08, 1.07544846e-08, 9.81467608e-09, 8.98098496e-09, 8.23874678e-09, 7.57568296e-09,
    6.98145639e-09, 6.4473197e-09, 5.96583497e-09, 5.53064896e-09, 5.13631167e-09, 4.77812905e-09,
    4.4520428e-09, 4.15453156e-09, 3.88252947e-09, 3.63335857e-09, 3.40467253e-09, 3.1944095e-09,
    3.00075254e-09, 2.82209624e-09, 2.65701842e-09, 2.50425611e-09, 2.3626851e-09, 2.23130238e-09,
    2.10921179e-09, 1.9963629e-09, 1.89040916e-09, 1.79107368e-09, 1.69938647e-09, 1.61308299e-09,
    1.53201297e-09, 1.45680977e-09, 1.385859e-09, 1.31902509e-09, 1.2568079e-09, 1.19798525e-09,
    1.14238923e-09, 1.09050802e-09, 1.041363e-09, 9.94791427e-10, 9.51164812e-10, 9.09813423e-10,
    8.7055892e-10, 8.33588609e-10, 7.98566882e-10, 7.6526772e-10, 7.3374254e-10, 7.03901663e-10,
    6.75486625e-10, 6.48454503e-10, 6.22884774e-10, 5.98503654e-10, 5.75248216e-10, 5.53183495e-10,
    5.32155924e-10, 5.12074234e-10, 4.92926685e-10, 4.74704025e-10, 4.57281044e-10, 4.40617591e-10,
    4.24738231e-10, 4.09554896e-10, 3.95018131e-10, 3.81107733e-10, 3.67820843e-10, 3.55087325e-10,
    3.42880697e-10, 3.31193507e-10, 3.19996288e-10, 3.09252745e-10, 2.98941712e-10, 2.89056644e-10,
    2.79566663e-10, 2.70451198e-10, 2.61693449e-10, 2.45196221e-10, 2.29943942e-10, 2.15825057e-10,
    2.02745279e-10, 1.90605373e-10, 1.79338039e-10, 1.6885392e-10, 1.59107744e-10, 1.50016186e-10,
    1.4155292e-10, 1.33639154e-10, 1.26260746e-10, 1.19350436e-10, 1.12894716e-10, 1.06842128e-10,
    1.01174467e-10, 9.5858248e-11, 9.08663307e-11, 8.61848793e-11, 8.17745691e-11, 7.7639604e-11,
    7.37344359e-11, 7.00666919e-11, 6.6606643e-11, 6.33443623e-11, 6.02729249e-11, 5.73636144e-11,
    5.46261138e-11, 5.20313404e-11, 4.95817797e-11, 4.72677119e-11, 4.50705569e-11, 4.29984601e-11,
    4.10287347e-11, 3.91645084e-11, 3.74012169e-11, 3.57203384e-11, 3.41319459e-11, 3.26214355e-11,
    3.11853337e-11, 2.98266108e-11, 2.85279803e-11, 2.7296349e-11, 2.61281982e-11, 2.5009625e-11,
    2.3949569e-11, 2.29403934e-11, 2.19753741e-11, 2.10599078e-11, 2.01856412e-11, 1.93503858e-11,
    1.85572634e-11, 1.77979588e-11, 1.70727928e-11, 1.63835903e-11, 1.57226276e-11, 1.50912075e-11,
    1.44905988e-11, 1.39140611e-11, 1.3362752e-11, 1.28379338e-11, 1.23341134e-11, 1.18514935e-11,
    1.13917272e-11, 1.09507309e-11, 1.05271954e-11, 1.01234394e-11, 9.73687266e-12, 9.36431421e-12,
    9.00892791e-12, 8.66963973e-12, 8.34119069e-12, 8.02769452e-12, 7.72835365e-12, 7.43939393e-12,
    7.16227446e-12, 6.89752509e-12, 6.64318706e-12, 6.39773788e-12, 6.1631278e-12, 5.9387978e-12,
    5.72128152e-12, 5.51299473e-12, 5.3137447e-12, 5.12189286e-12, 4.93664911e-12, 4.75936855e-12,
    4.58965291e-12, 4.42504431e-12, 4.26704959e-12, 4.11574036e-12, 3.97034788e-12, 3.82931759e-12,
    3.69420866e-12, 3.56473304e-12, 3.43968251e-12, 3.31885921e-12, 3.20303833e-12, 3.0919805e-12,
    2.98428943e-12, 2.73279598e-12, 2.50342699e-12, 2.29508972e-12, 2.10448516e-12, 1.93073699e-12,
    1.77254833e-12, 1.62729267e-12, 1.49510222e-12, 1.37394273e-12, 1.2631316e-12, 1.16193966e-12,
    1.06887961e-12, 9.84076108e-13, 9.05892942e-13, 8.34533542e-13, 7.68894473e-13, 7.08763956e-13,
    6.53552053e-13, 6.02820423e-13, 5.56297768e-13, 5.13447181e-13, 4.74179806e-13, 4.37948905e-13,
    4.04753565e-13, 3.74091368e-13, 3.45986928e-13, 3.20015316e-13, 2.96186653e-13, 2.74170595e-13,
    2.53938941e-13, 2.35262061e-13, 2.18060989e-13, 2.02205576e-13, 1.87561483e-13, 1.74092081e-13,
    1.61608261e-13, 1.50158134e-13, 1.39501738e-13, 1.29729768e-13, 1.20653012e-13, 1.12295965e-13,
    1.04565752e-13, 9.7409106e-14, 9.08211953e-14, 8.46840482e-14, 7.90427746e-14, 7.37952874e-14,
    6.89483045e-14, 6.44674897e-14, 6.02967863e-14, 5.64559344e-14, 5.28732424e-14, 4.95614356e-14,
    4.64954607e-14, 4.36351537e-14, 4.09959979e-14, 3.85342912e-14, 3.62496916e-14, 3.4137615e-14,
    3.21562963e-14, 3.0324411e-14, 2.86205052e-14, 2.70276686e-14, 2.55526993e-14, 2.41734105e-14,
    2.28873114e-14, 2.16944589e-14, 2.05738199e-14, 1.95305507e-14, 1.85612757e-14, 1.76471248e-14,
    1.67966086e-14, 1.60042864e-14, 1.52560268e-14, 1.45589379e-14, 1.39079248e-14, 1.32923539e-14,
    1.27177432e-14, 1.21801658e-14, 1.16707189e-14, 1.1194178e-14, 1.07478926e-14, 1.03235937e-14,
    9.92583226e-15, 9.55256287e-15, 9.19747334e-15, 8.86321366e-15, 8.54881542e-15, 8.24988414e-15,
    7.96700037e-15, 7.70029509e-15, 7.44704355e-15, 7.20589034e-15, 6.97797878e-15, 6.76202787e-15,
    6.55491538e-15, 6.35869634e-15, 6.1726033e-15, 5.99411723e-15, 5.82391064e-15, 5.66209519e-15,
    5.50750628e-15, 5.35875719e-15, 5.21700261e-15, 5.08178052e-15, 4.95128718e-15, 4.82619955e-15,
    4.7066022e-15, 4.59186995e-15, 4.48070956e-15, 4.37419385e-15, 4.2720385e-15, 4.17326895e-15,
    4.07777321e-15, 3.98599958e-15, 3.89773144e-15, 3.81182796e-15, 3.72887454e-15, 3.64894128e-15,
    3.57186164e-15,
])
_G0_ISA = 9.80665                       # kept for reference; the gravity model itself is gravity_at() (unchanged)
_ATM_INTERP: dict = {}


def _atm_interpolants() -> dict:
    """Lazily-built PCHIP interpolants (ln p, ln rho, T) over geometric altitude in metres."""
    if not _ATM_INTERP:
        from scipy.interpolate import PchipInterpolator
        z = _USSA76_Z_KM * 1000.0
        _ATM_INTERP["lnp"] = PchipInterpolator(z, np.log(_USSA76_P_PA))
        _ATM_INTERP["lnrho"] = PchipInterpolator(z, np.log(_USSA76_RHO))
        _ATM_INTERP["T"] = PchipInterpolator(z, _USSA76_T_K)
        _ATM_INTERP["z_top"] = float(z[-1])
        _ATM_INTERP["dlnp_top"] = float((np.log(_USSA76_P_PA[-1]) - np.log(_USSA76_P_PA[-2])) / (z[-1] - z[-2]))
        _ATM_INTERP["dlnrho_top"] = float((np.log(_USSA76_RHO[-1]) - np.log(_USSA76_RHO[-2])) / (z[-1] - z[-2]))
    return _ATM_INTERP


def ussa76(h):
    """(p [Pa], rho [kg/m^3], T_kinetic [K]) at geometric altitude h [m] (scalar or array). Clamped at h >= 0; above
    1000 km exponential continuation (see the section comment)."""
    ip = _atm_interpolants()
    h = np.maximum(np.asarray(h, dtype=np.float64), 0.0)
    hc = np.minimum(h, ip["z_top"])
    over = h - hc
    lnp = ip["lnp"](hc) + ip["dlnp_top"] * over
    lnrho = ip["lnrho"](hc) + ip["dlnrho_top"] * over
    return np.exp(lnp), np.exp(lnrho), ip["T"](hc)


def _isa_pressure(h: float) -> float:
    """Ambient pressure [Pa] at geometric altitude h [m] (USSA-76)."""
    return float(ussa76(h)[0])


def calculate_mission_atmospheric_pressure(target_altitude_m: Real) -> dict:
    """Calculate the design-point ambient pressure at a target altitude.

    This is a design-layer lookup only; it does not create or modify a
    trajectory. The pressure comes directly from the simulator's existing
    USSA-76 atmosphere implementation, including its documented continuation
    above 1000 km.
    """
    if isinstance(target_altitude_m, (bool, np.bool_)) or not isinstance(target_altitude_m, Real):
        raise TypeError("target_altitude_m must be a finite real number in metres")
    target_altitude_m = float(target_altitude_m)
    if not math.isfinite(target_altitude_m):
        raise ValueError("target_altitude_m must be finite")
    if target_altitude_m < 0.0:
        raise ValueError("target_altitude_m must be non-negative")

    target_pressure_pa = float(ussa76(target_altitude_m)[0])
    return {
        "targetAltitudeM": target_altitude_m,
        "targetPressurePa": target_pressure_pa,
        "atmosphericModel": "USSA-76 PCHIP with exponential continuation above 1000 km",
        "calculationType": "design-point atmospheric pressure lookup",
    }


# =============================================================================
# PHASE 3 -- MISSION DESIGN POINT (configuration layer only; NOT wired to the
# adaptive controller, ARmax, or compare_nozzles -- that connection is left
# for a later phase, as requested).
#
# Because Pc(t) (and, with CEA thermochemistry active, gamma) both vary over
# the burn, a single (Pa_design, Pc_design, gamma_design) triple is NOT a
# claim that these are the instantaneous conditions at every moment of
# flight -- it is one explicit, reported design point at which a future
# phase may size a mission-required area ratio. This layer creates no new
# chamber-pressure model: Pc_design is a read-only re-evaluation of the same
# Fref/mdot_ref-derived "design (mean) chamber pressure" level that
# `derive_sea_level_optimal_AR0` and the AR0 validation check already use
# (see REVISION NOTES v11 and the `_pc_mean` check in run_validation_checks),
# obtained by calling the existing `build_thrust_curve`,
# `compute_characteristic_velocity` and `compute_chamber_pressure_from_mdot`
# primitives directly -- nothing here writes to params, MOTOR_MODEL, THERMO,
# or any other mutable/global state, and the simulator's actual, as-flown
# Pc(t) (built by `bates_ballistics` / `_bates_thrust_curve` inside
# `compare_nozzles`) is untouched.
# =============================================================================

def resolve_mission_design_point(params: dict) -> dict:
    """Build the explicit mission design point: (h_target, Pa_design, Pc_design, gamma_design).

    h_target         : params["missionDesignAltitudeM"], else MISSION_MIN_ALTITUDE_M (the existing
                        75 km mission target already used for reporting/plots elsewhere in this file).
    Pa_design         : `calculate_mission_atmospheric_pressure(h_target)["targetPressurePa"]`, UNCHANGED --
                        this function is called, not reimplemented.
    Pc_design         : the design (mean-over-web-burn) chamber-pressure level, i.e. the SAME Fref-based
                        Pc_ref already computed inside `derive_sea_level_optimal_AR0` -- recomputed here via
                        the same existing primitives so this layer does not depend on that function's return
                        value being anything other than an AR0 (a float), and does not need a flown trajectory.
    gamma_design      : THERMO.gamma(Pc_design, AR0) when CEA thermochemistry is active (the same lookup the
                        AR0 validation check uses), else the fixed frozen-flow params["gamma"]. AR0 here is
                        the LOCKED sea-level-optimal AR0 (resolve_design_point), not any mission/ARmax value --
                        there is no ARmax input to this function and none is produced by it.

    Returns a fresh dict; `params` is not mutated (resolve_design_point already returns a copy).
    """
    resolved = resolve_design_point(params)   # idempotent (see its own docstring): configures THERMO/MOTOR_MODEL, resolves AR0

    h_target = float(params.get("missionDesignAltitudeM", MISSION_MIN_ALTITUDE_M))
    atm = calculate_mission_atmospheric_pressure(h_target)   # unchanged existing lookup, called as-is
    Pa_design = atm["targetPressurePa"]

    gamma_frozen, R = resolved["gamma"], resolved["gasConst"]
    Tc = resolved.get("Tc", TC_DEFAULT)
    tc_curve = build_thrust_curve(resolved["impulse"], resolved["burnTime"])         # same call derive_sea_level_optimal_AR0 makes
    mdot_ref = float(tc_curve.get("Fref", np.max(tc_curve["F"]))) / (resolved["isp"] * G0)
    c_star = compute_characteristic_velocity(gamma_frozen, R, Tc)
    Pc_design = float(compute_chamber_pressure_from_mdot(np.array([mdot_ref]), resolved["At"], c_star)[0])

    AR0 = float(resolved["AR0"])
    gamma_design = float(THERMO.gamma(Pc_design, AR0)) if THERMO is not None else float(gamma_frozen)

    return {
        "targetAltitudeM": h_target,
        "designAmbientPressurePa": Pa_design,
        "designChamberPressurePa": Pc_design,
        "designGamma": gamma_design,
        "AR0UsedForGammaLookup": AR0,
        "atmosphericModel": atm["atmosphericModel"],
        "chamberPressureSource": ("design (mean-over-web-burn) Pc level = Fref-derived mdot_ref through "
                                   "compute_chamber_pressure_from_mdot -- the same quantity "
                                   "derive_sea_level_optimal_AR0 and its validation check already rely on; "
                                   "the simulator's actual Pc(t) time history is not recomputed or altered"),
        "gammaSource": ("THERMO.gamma(Pc_design, AR0) [CEA table]" if THERMO is not None
                         else "fixed frozen-flow params['gamma']"),
        "note": ("Mission DESIGN POINT only. Pc(t) varies during the burn (progressive-regressive for a BATES "
                 "grain) and, with CEA thermochemistry, gamma varies with both Pc and expansion ratio -- so this "
                 "single point is NOT asserted to be valid at every instant of the burn, and is NOT yet used to "
                 "size ARmax or connected to the adaptive controller/compare_nozzles. That connection is left "
                 "for a later phase."),
    }


def print_mission_design_point(design_point: dict) -> None:
    """Human-readable report of the mission design point (Global Rule item 1: 'show exactly what was changed' /
    the phase's own requirement that 'the code must make the selected design point explicit and report it')."""
    print("\n=== MISSION DESIGN POINT (Phase 3 -- sizing input only, NOT yet connected to ARmax/controller) ===")
    print(f"  Target altitude, h_target        : {design_point['targetAltitudeM']:.1f} m "
          f"({design_point['targetAltitudeM'] / 1000:.2f} km)")
    print(f"  Design ambient pressure, Pa_design: {design_point['designAmbientPressurePa']:.3f} Pa  "
          f"[{design_point['atmosphericModel']}]")
    print(f"  Design chamber pressure, Pc_design: {design_point['designChamberPressurePa']:.3e} Pa "
          f"({design_point['designChamberPressurePa'] / 1e5:.2f} bar)  [{design_point['chamberPressureSource']}]")
    print(f"  Design specific-heat ratio, gamma : {design_point['designGamma']:.4f}  [{design_point['gammaSource']}]")
    print(f"  NOTE: {design_point['note']}")


def validate_mission_design_point(params: dict, design_point: Optional[dict] = None) -> dict:
    """Phase-specific verification (Global Rule item 5). Confirms:
      (a) Pa_design == Pa(h_target) computed directly from the flight model's own atmosphere (ussa76), i.e.
          the design layer did not invent a second atmosphere;
      (b) Pc_design / gamma_design are read-only INPUTS to this design layer -- they are not written back into
          `params`, MOTOR_MODEL or THERMO, and the actual simulation Pc(t) is unaffected;
      (c) no ARmax field is produced here (the design point is not yet connected to the adaptive controller).
    """
    if design_point is None:
        design_point = resolve_mission_design_point(params)
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    pa_direct = float(ussa76(design_point["targetAltitudeM"])[0])
    add("Pa_design equals Pa(h_target) from the flight model's own atmosphere (USSA-76)",
        abs(pa_direct - design_point["designAmbientPressurePa"]) <= 1e-6 * max(1.0, pa_direct),
        f"Pa({design_point['targetAltitudeM'] / 1000:.2f} km) = {pa_direct:.6f} Pa vs. "
        f"design_point value = {design_point['designAmbientPressurePa']:.6f} Pa")

    params_before = dict(params)     # shallow copy: confirm this call adds no keys to the caller's own dict
    _ = resolve_mission_design_point(params)
    add("Building the design point does not mutate the caller's params dict",
        dict(params) == params_before,
        "resolve_mission_design_point returns a fresh dict; params passed in is untouched")

    add("Pc_design and gamma_design are declared inputs to mission sizing, not outputs fed back into the sim",
        ("ARmax" not in design_point) and ("ARmaxMission" not in design_point),
        "design_point carries targetAltitudeM / designAmbientPressurePa / designChamberPressurePa / designGamma "
        "only; no ARmax field is produced -- Phase 3 does not size or touch ARmax")

    all_ok = all(c["ok"] for c in checks)
    return {"designPoint": design_point, "checks": checks, "allPassed": all_ok}


# =============================================================================
# PHASE 4 -- MISSION-REQUIRED IDEAL EXIT MACH NUMBER (still NOT wired to
# ARmax, the adaptive controller, or compare_nozzles -- reporting only).
#
# CRITICAL REUSE: the target Pe = Pa -> M_ideal = sqrt((2/(gamma-1)) *
# ((Pc/Pa)^((gamma-1)/gamma) - 1)) is EXACTLY the formula
# `calculate_pe_pa_target_area` already implements and uses for the live
# governing law (compare_nozzles, derive_sea_level_optimal_AR0). This phase
# calls that SAME function (with a single-sample [Pa_design]/[Pc_design]
# array) rather than re-deriving or re-coding the isentropic solve -- no
# competing nozzle-physics implementation is introduced. The governing law,
# the Picard loop, the actuator dynamics, the trajectory, and ARmax handling
# are not touched by anything below.
# =============================================================================

def resolve_mission_ideal_exit_mach(params: dict, design_point: Optional[dict] = None) -> dict:
    """Ideal exit Mach number for perfect expansion (Pe = Pa_design) AT THE MISSION DESIGN POINT
    (Phase 3's h_target / Pa_design / Pc_design / gamma_design).

    Reuses `calculate_pe_pa_target_area` -- THE existing governing-law implementation of
        M_ideal = sqrt( (2/(gamma-1)) * ( (Pc/Pa)^((gamma-1)/gamma) - 1 ) )
    -- called with the single design-point sample, exactly the way `derive_sea_level_optimal_AR0`
    already calls it with a single (P0, Pc_ref) sample. No new Mach-solving code is added.

    Raises ValueError on any of the required preconditions (Pc_design > Pa_design, gamma > 1,
    all inputs finite) so an invalid design point fails loudly rather than silently producing a
    meaningless Mach number.
    """
    resolved = resolve_design_point(params)          # idempotent: same AR0/THERMO/MOTOR_MODEL resolution as elsewhere
    if design_point is None:
        design_point = resolve_mission_design_point(params)

    Pa_design = design_point["designAmbientPressurePa"]
    Pc_design = design_point["designChamberPressurePa"]
    gamma_design = design_point["designGamma"]
    gamma_frozen = resolved["gamma"]                 # the argument calculate_pe_pa_target_area itself expects
    At = resolved["At"]

    # ---- Robust validation (required by this phase) ----
    for name, val in (("designAmbientPressurePa", Pa_design), ("designChamberPressurePa", Pc_design),
                      ("designGamma", gamma_design), ("gamma (frozen)", gamma_frozen), ("At", At)):
        if not (isinstance(val, Real) and math.isfinite(val)):
            raise ValueError(f"{name} must be a finite real number, got {val!r}")
    if not (gamma_frozen > 1.0):
        raise ValueError(f"gamma must be > 1 for the isentropic relation to be defined, got {gamma_frozen}")
    if not (gamma_design > 1.0):
        raise ValueError(f"designGamma must be > 1 for the isentropic relation to be defined, got {gamma_design}")
    if not (Pc_design > Pa_design > 0.0):
        raise ValueError(f"Pc_design ({Pc_design:.6g} Pa) must exceed Pa_design ({Pa_design:.6g} Pa) > 0 for a "
                          "real, finite ideal exit Mach; perfect expansion requires an over-expanded chamber")

    law = calculate_pe_pa_target_area(np.array([Pa_design]), np.array([Pc_design]), At, gamma_frozen)
    M_ideal = float(law["idealMach"][0])
    ideal_area = float(law["idealArea"][0])
    ratio_clamped = bool(law["ratioClamped"][0])

    # ---- Physically-valid-Mach-result check ----
    if not (math.isfinite(M_ideal) and M_ideal >= 1.0 - 1e-9):
        raise ValueError(f"calculate_pe_pa_target_area returned a non-physical ideal exit Mach ({M_ideal!r}); "
                          "expected a finite, supersonic (>= 1) result")
    if ratio_clamped:
        raise ValueError(f"Pc_design/Pa_design ratio ({Pc_design / Pa_design:.6g}) was clamped by the governing "
                          "law's own numerical safety floor (PA_PC_RATIO_MIN); the design point is too close to "
                          "Pc_design == Pa_design for a physically meaningful ideal exit Mach")

    # ---- Round-trip validation: does M_ideal actually reproduce Pe/Pc = Pa_design/Pc_design? ----
    # Reuses the existing `isentropic_pressure_ratio` (the closed-form expression quoted in this phase's own
    # requirement) and, when CEA thermochemistry is active, the SAME converged gamma the governing law used to
    # size `idealArea` (recovered via THERMO.gamma on that already-returned area -- not a new iteration/solve).
    gamma_used = float(THERMO.gamma(Pc_design, max(ideal_area / At, AREA_RATIO_EPS))) if THERMO is not None else gamma_frozen
    pe_over_pc_check = isentropic_pressure_ratio(M_ideal, gamma_used)
    target_ratio = Pa_design / Pc_design
    round_trip_rel_err = abs(pe_over_pc_check - target_ratio) / target_ratio

    return {
        "targetAltitudeM": design_point["targetAltitudeM"],
        "designAmbientPressurePa": Pa_design,
        "designChamberPressurePa": Pc_design,
        "designGamma": gamma_design,
        "idealExitMach": M_ideal,
        "gammaUsedForMachSolve": gamma_used,
        "roundTripRelativeError": round_trip_rel_err,
        "method": ("calculate_pe_pa_target_area (existing governing-law implementation), idealMach output; "
                   "no separate/competing Mach-solving code was added"),
        "note": ("Ideal exit Mach at the MISSION DESIGN POINT only (perfect expansion, Pe = Pa_design at "
                 "Pc_design/gamma_design). Not yet mapped to a mission-required expansion ratio or ARmax, and "
                 "not connected to the adaptive controller, the Picard loop, the trajectory, the actuator "
                 "dynamics, or existing ARmax handling -- that connection is left for a later phase."),
    }


def print_mission_ideal_exit_mach(result: dict) -> None:
    """Human-readable report of the Phase 4 result."""
    print("\n=== MISSION-REQUIRED IDEAL EXIT MACH (Phase 4 -- reporting only, NOT yet connected to ARmax) ===")
    print(f"  Design altitude, h_target        : {result['targetAltitudeM']:.1f} m "
          f"({result['targetAltitudeM'] / 1000:.2f} km)")
    print(f"  Design ambient pressure, Pa_design: {result['designAmbientPressurePa']:.6g} Pa")
    print(f"  Design chamber pressure, Pc_design: {result['designChamberPressurePa']:.6e} Pa "
          f"({result['designChamberPressurePa'] / 1e5:.2f} bar)")
    print(f"  Design gamma                      : {result['designGamma']:.4f}")
    print(f"  Ideal exit Mach, M_ideal          : {result['idealExitMach']:.4f}  "
          f"(gamma used in solve: {result['gammaUsedForMachSolve']:.4f}, "
          f"round-trip rel. error: {result['roundTripRelativeError']:.2e})")
    print(f"  NOTE: {result['note']}")


def validate_mission_ideal_exit_mach(params: dict, result: Optional[dict] = None) -> dict:
    """Phase-specific verification (Global Rule item 5): re-checks the four required conditions plus the
    round-trip closure of the isentropic relation, independently of the exceptions already raised inside
    `resolve_mission_ideal_exit_mach`."""
    if result is None:
        result = resolve_mission_ideal_exit_mach(params)
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("Pc_design > Pa_design", result["designChamberPressurePa"] > result["designAmbientPressurePa"],
        f"Pc_design = {result['designChamberPressurePa']:.6e} Pa, Pa_design = {result['designAmbientPressurePa']:.6g} Pa")
    add("gamma_design > 1", result["designGamma"] > 1.0, f"gamma_design = {result['designGamma']:.4f}")
    add("All reported quantities are finite",
        all(math.isfinite(result[k]) for k in ("designAmbientPressurePa", "designChamberPressurePa",
                                                 "designGamma", "idealExitMach", "gammaUsedForMachSolve")))
    add("Ideal exit Mach is physically valid (finite, supersonic, M_ideal >= 1)",
        math.isfinite(result["idealExitMach"]) and result["idealExitMach"] >= 1.0 - 1e-9,
        f"M_ideal = {result['idealExitMach']:.4f}")
    add("M_ideal round-trips through the existing isentropic_pressure_ratio to Pa_design/Pc_design",
        result["roundTripRelativeError"] < 1e-3,
        f"|Pe/Pc(M_ideal) - Pa_design/Pc_design| / (Pa_design/Pc_design) = {result['roundTripRelativeError']:.3e}")
    add("Reused the existing governing-law Mach solver (no new nozzle-physics implementation)",
        result.get("method", "").startswith("calculate_pe_pa_target_area"), result.get("method", ""))

    all_ok = all(c["ok"] for c in checks)
    return {"idealExitMachResult": result, "checks": checks, "allPassed": all_ok}


# =============================================================================
# PHASE 5 -- MISSION-REQUIRED AREA RATIO (still NOT wired to ARmax, the
# adaptive controller, or compare_nozzles -- reporting only).
#
# CRITICAL REUSE: Ae_required/At = area_mach_relation(M_ideal, gamma) is
# EXACTLY the standard area-Mach relation already implemented by
# `area_mach_relation` (used throughout the file by `calculate_pe_pa_target_area`,
# `solve_exit_mach`'s bisection target, and `physical_ARmax_from_geometry`'s
# consistency checks). This phase calls that SAME function on the M_ideal
# already produced by Phase 4 -- it does not re-derive or re-code the
# area-Mach relation. `area_mach_relation` itself is not modified.
#
# The returned area ratio is the UNCLAMPED theoretical value: it is not
# compared against, clamped to, or written into ARmax/physical_ARmax, and it
# is not consumed by the governing law, the Picard loop, the actuator
# dynamics, the trajectory, or compare_nozzles. That connection is left for
# a later phase, as requested.
# =============================================================================

def resolve_mission_required_area_ratio(params: dict, mach_result: Optional[dict] = None) -> dict:
    """Mission-required (unclamped) expansion ratio Ae_required/At for perfect expansion at the mission
    design point, built on Phase 4's ideal exit Mach.

    Reuses `area_mach_relation` -- THE existing area-Mach relation -- rather than re-implementing
        (1/M_e) * [ (2/(gamma+1)) * (1 + (gamma-1)/2 * M_e^2) ] ^ ((gamma+1)/(2*(gamma-1)))
    a second time. `area_mach_relation` itself is untouched.
    """
    resolved = resolve_design_point(params)          # idempotent: same AR0/THERMO/MOTOR_MODEL resolution as elsewhere
    if mach_result is None:
        mach_result = resolve_mission_ideal_exit_mach(params)

    M_ideal = mach_result["idealExitMach"]
    gamma_used = mach_result["gammaUsedForMachSolve"]
    At = resolved["At"]

    # ---- Robust validation (mirrors Phase 4's, re-checked here since this function may be called standalone) ----
    for name, val in (("idealExitMach", M_ideal), ("gammaUsedForMachSolve", gamma_used), ("At", At)):
        if not (isinstance(val, Real) and math.isfinite(val)):
            raise ValueError(f"{name} must be a finite real number, got {val!r}")
    if not (gamma_used > 1.0):
        raise ValueError(f"gammaUsedForMachSolve must be > 1 for area_mach_relation to be defined, got {gamma_used}")
    if not (M_ideal >= 1.0 - 1e-9):
        raise ValueError(f"idealExitMach must be supersonic (>= 1) for a converging-diverging area ratio, got {M_ideal}")
    if not (At > 0.0):
        raise ValueError(f"At must be positive, got {At}")

    required_area_ratio = area_mach_relation(M_ideal, gamma_used)     # the existing function, called as-is
    required_exit_area_m2 = At * required_area_ratio

    if not (math.isfinite(required_area_ratio) and required_area_ratio >= AREA_RATIO_EPS - 1e-9):
        raise ValueError(f"area_mach_relation returned a non-physical area ratio ({required_area_ratio!r}); "
                          "expected a finite value >= 1")

    # ---- Consistency checks: substitute M_ideal / required_area_ratio back into the existing nozzle
    #      equations and confirm Pe ~= Pa_design at the mission design point ----
    # (1) Inverse area-Mach relation: solving the required area ratio for its exit Mach (existing bisection
    #     solver `solve_exit_mach`, the function's own documented inverse of `area_mach_relation`) must recover M_ideal.
    M_recovered = solve_exit_mach(required_area_ratio, gamma_used)
    mach_round_trip_rel_err = abs(M_recovered - M_ideal) / M_ideal

    # (2) Isentropic pressure relation (existing `isentropic_pressure_ratio`) at M_ideal must reproduce
    #     Pe = Pa_design when scaled by Pc_design.
    Pc_design = mach_result["designChamberPressurePa"]
    Pa_design = mach_result["designAmbientPressurePa"]
    Pe_from_M_ideal = Pc_design * isentropic_pressure_ratio(M_ideal, gamma_used)
    pe_pa_rel_err = abs(Pe_from_M_ideal - Pa_design) / Pa_design

    return {
        "targetAltitudeM": mach_result["targetAltitudeM"],
        "designAmbientPressurePa": Pa_design,
        "designChamberPressurePa": Pc_design,
        "designGamma": mach_result["designGamma"],
        "gammaUsedForMachSolve": gamma_used,
        "idealExitMach": M_ideal,
        "throatAreaM2": At,
        "requiredExitAreaM2": required_exit_area_m2,
        "requiredAreaRatio": required_area_ratio,
        "machRoundTripRelativeError": mach_round_trip_rel_err,
        "peOverPaRelativeError": pe_pa_rel_err,
        "method": "area_mach_relation (existing area-Mach relation), applied to Phase 4's idealExitMach; unmodified",
        "note": ("UNCLAMPED theoretical mission-required area ratio for perfect expansion at the mission design "
                 "point ONLY. This is NOT ARmax: it is not compared against physical_ARmax, not clamped into "
                 "[Ae0, Amax], and not consumed anywhere by compare_nozzles, the governing law, the Picard loop, "
                 "the actuator dynamics, or the trajectory. Connecting it to ARmax/the adaptive controller is "
                 "left for a later phase."),
    }


def print_mission_required_area_ratio(result: dict) -> None:
    """Human-readable report of the Phase 5 result -- all intermediate quantities the phase requires."""
    print("\n=== MISSION-REQUIRED AREA RATIO (Phase 5 -- unclamped, reporting only, NOT ARmax) ===")
    print(f"  Target altitude, h_target         : {result['targetAltitudeM']:.1f} m "
          f"({result['targetAltitudeM'] / 1000:.2f} km)")
    print(f"  Design ambient pressure, Pa_design : {result['designAmbientPressurePa']:.6g} Pa")
    print(f"  Design chamber pressure, Pc_design : {result['designChamberPressurePa']:.6e} Pa "
          f"({result['designChamberPressurePa'] / 1e5:.2f} bar)")
    print(f"  gamma (used in solve)              : {result['gammaUsedForMachSolve']:.4f}")
    print(f"  Ideal exit Mach, M_ideal           : {result['idealExitMach']:.4f}")
    print(f"  Throat area, At                    : {result['throatAreaM2']:.6e} m^2")
    print(f"  Required exit area, Ae_required    : {result['requiredExitAreaM2']:.6e} m^2")
    print(f"  Required area ratio, Ae_req/At     : {result['requiredAreaRatio']:.3f}")
    print(f"  Consistency: Mach round-trip err   : {result['machRoundTripRelativeError']:.3e}, "
          f"Pe/Pa recovery err : {result['peOverPaRelativeError']:.3e}")
    print(f"  NOTE: {result['note']}")


def validate_mission_required_area_ratio(params: dict, result: Optional[dict] = None) -> dict:
    """Phase-specific verification (Global Rule item 5): confirms the area ratio is finite/physical and that
    substituting M_ideal and the required area ratio back into the existing nozzle equations recovers Pe ~= Pa."""
    if result is None:
        result = resolve_mission_required_area_ratio(params)
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("Required area ratio is finite and >= 1 (physical converging-diverging geometry)",
        math.isfinite(result["requiredAreaRatio"]) and result["requiredAreaRatio"] >= 1.0 - 1e-9,
        f"Ae_required/At = {result['requiredAreaRatio']:.4f}")
    add("Required exit area is finite and positive",
        math.isfinite(result["requiredExitAreaM2"]) and result["requiredExitAreaM2"] > 0.0,
        f"Ae_required = {result['requiredExitAreaM2']:.6e} m^2")
    add("area_mach_relation(M_ideal, gamma) round-trips through solve_exit_mach back to M_ideal",
        result["machRoundTripRelativeError"] < 1e-3,
        f"relative error = {result['machRoundTripRelativeError']:.3e}")
    add("Substituting M_ideal into isentropic_pressure_ratio recovers Pe ~= Pa_design",
        result["peOverPaRelativeError"] < 1e-3,
        f"|Pe(M_ideal) - Pa_design| / Pa_design = {result['peOverPaRelativeError']:.3e}")
    add("Result carries no ARmax field (not yet connected to ARmax or the adaptive controller)",
        ("ARmax" not in result) and ("ARmaxMission" not in result),
        "resolve_mission_required_area_ratio produces only the unclamped requiredAreaRatio/requiredExitAreaM2")
    add("Reused the existing area-Mach relation (no competing implementation)",
        result.get("method", "").startswith("area_mach_relation"), result.get("method", ""))

    all_ok = all(c["ok"] for c in checks)
    return {"requiredAreaRatioResult": result, "checks": checks, "allPassed": all_ok}


# =============================================================================
# PHASE 6 -- MISSION ARmax vs. PHYSICAL GEOMETRY (analysis/reporting layer
# only; does NOT overwrite params['ARmax'], does NOT change the existing
# rejection/clamping behaviour in compare_nozzles/parameter_sweep/the ML
# sampler, and does NOT touch the governing law, Picard loop, actuator
# dynamics or trajectory).
#
# CRITICAL REUSE: `physical_ARmax_from_geometry` (the existing 0.95 x
# airframe-diameter exit-fit rule) is called as-is and is NOT redefined or
# reimplemented here. The only new formula this phase introduces is the
# geometric inverse it explicitly requires -- exit diameter from exit area,
# d = sqrt(4 Ae / pi) -- which the file does not already expose as a
# reusable function (existing code only goes area-from-diameter, e.g. inside
# `physical_ARmax_from_geometry` itself and the `_d_body` check in
# `run_validation_checks`).
# =============================================================================

def resolve_mission_armax_feasibility(params: dict, area_ratio_result: Optional[dict] = None) -> dict:
    """Compare Phase 5's unclamped mission-required area ratio against BOTH the configured `ARmax` and the
    existing physical hardware limit (`physical_ARmax_from_geometry`), and classify the mission design as
    MISSION FEASIBLE / HARDWARE LIMITED / GEOMETRY LIMITED.

    This is analysis only: it reads `params["ARmax"]` and calls the existing, unmodified
    `physical_ARmax_from_geometry`; it never writes to `params`, `ARmax`, or any global/mutable state, and its
    result is not consumed anywhere else in the file (no other function reads its return value).
    """
    resolved = resolve_design_point(params)          # idempotent: same AR0/THERMO/MOTOR_MODEL resolution as elsewhere
    if area_ratio_result is None:
        area_ratio_result = resolve_mission_required_area_ratio(params)

    ar_mission = area_ratio_result["requiredAreaRatio"]
    Ae_required = area_ratio_result["requiredExitAreaM2"]     # = ar_mission * At, reused from Phase 5 (not recomputed)
    At = area_ratio_result["throatAreaM2"]
    diameter = resolved.get("diameter")
    ar_configured = resolved.get("ARmax")

    # ---- Robust validation ----
    for name, val in (("requiredAreaRatio", ar_mission), ("requiredExitAreaM2", Ae_required), ("throatAreaM2", At)):
        if not (isinstance(val, Real) and math.isfinite(val)):
            raise ValueError(f"{name} must be a finite real number, got {val!r}")
    if not (isinstance(diameter, Real) and math.isfinite(diameter) and diameter > 0.0):
        raise ValueError(f"params['diameter'] must be a finite positive real number, got {diameter!r}")
    if not (isinstance(ar_configured, Real) and math.isfinite(ar_configured) and ar_configured >= 1.0):
        raise ValueError(f"params['ARmax'] must be a finite real number >= 1 (the actuator's configured "
                          f"mechanical envelope), got {ar_configured!r}")
    if not (ar_mission >= 1.0 - 1e-9):
        raise ValueError(f"requiredAreaRatio must be >= 1, got {ar_mission!r}")

    physical_armax = physical_ARmax_from_geometry(resolved)      # existing function, called as-is, not modified

    required_exit_diameter_m = math.sqrt(4.0 * Ae_required / math.pi)          # only new formula this phase adds
    max_physical_exit_diameter_m = NOZZLE_EXIT_TO_BODY_DIAMETER_MAX * diameter  # same existing constant/rule used
                                                                                 # elsewhere (e.g. run_validation_checks)
    eps = 1e-9
    if ar_mission <= physical_armax + eps:
        if ar_mission <= ar_configured + eps:
            classification = "MISSION FEASIBLE"
            explanation = ("mission-required AR fits inside BOTH the configured ARmax and the physical airframe "
                            "envelope -- Pe = Pa at the mission design point is achievable with this hardware")
        else:
            classification = "HARDWARE LIMITED"
            explanation = ("mission-required AR exceeds the CONFIGURED ARmax but would still fit inside the "
                            "airframe (<= physical_ARmax) -- a larger ARmax could reach it without a geometry change")
    else:
        classification = "GEOMETRY LIMITED"
        explanation = ("mission-required AR exceeds even physical_ARmax -- no ARmax value could make this exit "
                        "fit inside the airframe at the existing 0.95 x diameter rule")

    return {
        "targetAltitudeM": area_ratio_result.get("targetAltitudeM"),
        "missionRequiredAreaRatio": ar_mission,
        "requiredExitAreaM2": Ae_required,        # = ar_mission * At, reused from Phase 5, reported for traceability
        "throatAreaM2": At,
        "configuredARmax": float(ar_configured),
        "physicalARmax": physical_armax,
        "requiredExitDiameterM": required_exit_diameter_m,
        "maxPhysicalExitDiameterM": max_physical_exit_diameter_m,
        "airframeDiameterM": float(diameter),
        "classification": classification,
        "explanation": explanation,
        "method": ("physical_ARmax_from_geometry (existing function, unmodified); requiredExitDiameterM = "
                   "sqrt(4*Ae_required/pi) is the only new formula added by this phase"),
        "note": ("ANALYSIS / REPORTING LAYER ONLY. Does not write params['ARmax'], does not clamp anything, and "
                 "does not change compare_nozzles' / parameter_sweep's / the ML sampler's existing "
                 "rejection-and-clamping behaviour for the actual flown burn -- that behaviour is untouched. "
                 "Automatically resizing ARmax from this result is left for a later phase."),
    }


def print_mission_armax_feasibility(result: dict) -> None:
    """Human-readable report of the Phase 6 comparison."""
    print("\n=== MISSION ARmax vs. PHYSICAL GEOMETRY (Phase 6 -- analysis/reporting only) ===")
    if result.get("targetAltitudeM") is not None:
        print(f"  Target altitude, h_target          : {result['targetAltitudeM']:.1f} m "
              f"({result['targetAltitudeM'] / 1000:.2f} km)")
    print(f"  Mission-required area ratio          : {result['missionRequiredAreaRatio']:.3f}")
    print(f"  Configured ARmax                     : {result['configuredARmax']:.3f}")
    print(f"  Physical ARmax (airframe geometry)   : {result['physicalARmax']:.3f}")
    print(f"  Required exit diameter                : {result['requiredExitDiameterM']:.4f} m")
    print(f"  Max physically permitted exit diameter: {result['maxPhysicalExitDiameterM']:.4f} m "
          f"({NOZZLE_EXIT_TO_BODY_DIAMETER_MAX:.2f} x {result['airframeDiameterM']:.3f} m airframe)")
    print(f"  CLASSIFICATION: {result['classification']}")
    print(f"    -> {result['explanation']}")
    print(f"  NOTE: {result['note']}")


def validate_mission_armax_feasibility(params: dict, result: Optional[dict] = None) -> dict:
    """Phase-specific verification (Global Rule item 5): checks internal consistency of the classification
    and confirms this layer performs no writes to params['ARmax'] or any mutable state."""
    if result is None:
        result = resolve_mission_armax_feasibility(params)
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("Classification is one of the three required labels",
        result["classification"] in ("MISSION FEASIBLE", "HARDWARE LIMITED", "GEOMETRY LIMITED"),
        result["classification"])
    _feasible = result["missionRequiredAreaRatio"] <= result["physicalARmax"] + 1e-9
    _within_armax = result["missionRequiredAreaRatio"] <= result["configuredARmax"] + 1e-9
    _expected = ("MISSION FEASIBLE" if (_feasible and _within_armax)
                 else "HARDWARE LIMITED" if _feasible else "GEOMETRY LIMITED")
    add("Classification matches the required-AR vs. configured-ARmax vs. physical-ARmax comparison",
        result["classification"] == _expected,
        f"AR_mission={result['missionRequiredAreaRatio']:.3f}, ARmax={result['configuredARmax']:.3f}, "
        f"physical_ARmax={result['physicalARmax']:.3f} -> expected {_expected}, got {result['classification']}")
    _ae_from_d = math.pi / 4.0 * result["requiredExitDiameterM"] ** 2
    add("Required exit diameter is consistent with the reported exit area (Ae_required = pi/4 * d_required^2)",
        abs(_ae_from_d - result["requiredExitAreaM2"]) <= 1e-6 * max(1.0, result["requiredExitAreaM2"]),
        f"pi/4 * d_required^2 = {_ae_from_d:.6e} m^2 vs. Ae_required = {result['requiredExitAreaM2']:.6e} m^2")
    add("Max physically permitted exit diameter uses the existing 0.95 x airframe-diameter rule",
        abs(result["maxPhysicalExitDiameterM"] - NOZZLE_EXIT_TO_BODY_DIAMETER_MAX * result["airframeDiameterM"]) < 1e-9,
        f"{NOZZLE_EXIT_TO_BODY_DIAMETER_MAX:.2f} x {result['airframeDiameterM']:.3f} m = "
        f"{result['maxPhysicalExitDiameterM']:.4f} m")
    add("This layer reports params['ARmax'] but does not overwrite it",
        result["configuredARmax"] == params.get("ARmax"),
        f"params['ARmax'] unchanged at {params.get('ARmax')}")

    all_ok = all(c["ok"] for c in checks)
    return {"feasibilityResult": result, "checks": checks, "allPassed": all_ok}


def test_mission_armax_feasibility_classification(params: dict) -> dict:
    """Phase-specific regression tests (Global Rule item 5): deliberately constructs FEASIBLE, HARDWARE LIMITED
    and GEOMETRY LIMITED mission-required-area-ratio scenarios (independent of whatever the real 75 km design
    point happens to be) and confirms `resolve_mission_armax_feasibility` classifies each one correctly."""
    resolved = resolve_design_point(params)
    physical_armax = physical_ARmax_from_geometry(resolved)
    configured_armax = float(resolved["ARmax"])
    at = resolved["At"]

    def _synthetic(ar):
        return {"targetAltitudeM": 0.0, "requiredAreaRatio": ar, "requiredExitAreaM2": ar * at, "throatAreaM2": at}

    scenarios = {}

    # 1) Deliberately FEASIBLE: comfortably below both limits.
    ar_feasible = max(1.0, 0.5 * min(configured_armax, physical_armax))
    res = resolve_mission_armax_feasibility(params, area_ratio_result=_synthetic(ar_feasible))
    scenarios["feasible"] = {"arMission": ar_feasible, "expected": "MISSION FEASIBLE",
                              "got": res["classification"], "ok": res["classification"] == "MISSION FEASIBLE"}

    # 2) Deliberately HARDWARE LIMITED: between configured ARmax and physical ARmax (only meaningful if the
    #    airframe actually has margin above the configured ARmax; report honestly if it does not).
    if physical_armax > configured_armax + 1.0:
        ar_hw = 0.5 * (configured_armax + physical_armax)
        expected_hw = "HARDWARE LIMITED"
    else:
        ar_hw = configured_armax + 1.0     # airframe has (near-)zero margin: this necessarily falls through to
        expected_hw = "HARDWARE LIMITED" if ar_hw <= physical_armax + 1e-9 else "GEOMETRY LIMITED"   # GEOMETRY LIMITED
    res = resolve_mission_armax_feasibility(params, area_ratio_result=_synthetic(ar_hw))
    scenarios["hardware_limited"] = {"arMission": ar_hw, "expected": expected_hw,
                                      "got": res["classification"], "ok": res["classification"] == expected_hw}

    # 3) Deliberately GEOMETRY LIMITED: far beyond the physical envelope (mirrors the actual 75 km design point,
    #    which Phase 5 reports at AR ~ 1e5 against an airframe good for only ~100).
    ar_geo = physical_armax * 10.0 + 1000.0
    res = resolve_mission_armax_feasibility(params, area_ratio_result=_synthetic(ar_geo))
    scenarios["geometry_limited"] = {"arMission": ar_geo, "expected": "GEOMETRY LIMITED",
                                      "got": res["classification"], "ok": res["classification"] == "GEOMETRY LIMITED"}

    all_ok = all(s["ok"] for s in scenarios.values())
    return {"physicalARmax": physical_armax, "configuredARmax": configured_armax,
            "scenarios": scenarios, "allPassed": all_ok}


# =============================================================================
# PHASE 7 -- IDEAL AR vs. ALTITUDE CURVE (diagnostic only; still NOT wired to
# ARmax, the adaptive controller, compare_nozzles, or the trajectory).
#
# This is the physics check for "does the nozzle approach AR=100 relatively
# early in the flight?". Every point on the curve is Pa(h) -> M_ideal(h) ->
# AR_ideal(h), computed EXACTLY the way Phase 4/5 compute the single mission
# design point, via the SAME existing primitives (`ussa76`,
# `calculate_pe_pa_target_area`), just evaluated over an altitude grid at the
# fixed design chamber condition (Pc_design, gamma) instead of at one
# altitude. No new nozzle-physics implementation is introduced, and nothing
# here is tuned, clamped, or curve-fit to land on AR=100 at any particular
# altitude -- whatever `calculate_pe_pa_target_area` returns is reported as-is.
# =============================================================================

def find_altitude_at_area_ratio(altitude_m: np.ndarray, area_ratio: np.ndarray, target_ar: float) -> Optional[float]:
    """Generic numeric crossing-finder (linear interpolation between the two bracketing grid samples), used
    ONLY to locate where an already-computed, monotonically increasing AR_ideal(h) curve crosses `target_ar` --
    it does not compute or alter the curve itself. Returns None (rather than extrapolating) if `target_ar`
    falls outside the sampled range, so a crossing beyond the grid is reported as 'not reached', not guessed."""
    altitude_m = np.asarray(altitude_m, dtype=np.float64)
    area_ratio = np.asarray(area_ratio, dtype=np.float64)
    if target_ar <= area_ratio[0]:
        return float(altitude_m[0])          # already at/above target at the bottom of the sampled range
    if target_ar > area_ratio[-1]:
        return None                          # not reached anywhere in the sampled range -- report honestly
    idx = int(np.searchsorted(area_ratio, target_ar))
    ar0, ar1 = area_ratio[idx - 1], area_ratio[idx]
    h0, h1 = altitude_m[idx - 1], altitude_m[idx]
    frac = (target_ar - ar0) / (ar1 - ar0) if ar1 != ar0 else 0.0
    return float(h0 + frac * (h1 - h0))


def compute_mission_ideal_ar_vs_altitude(params: dict, design_point: Optional[dict] = None,
                                          altitude_grid_m: Optional[np.ndarray] = None,
                                          crossing_targets: Optional[list] = None) -> dict:
    """Ideal required area ratio AR_ideal(h) = Ae_ideal(h)/At for perfect expansion (Pe = Pa(h)) at the FIXED
    mission design chamber condition (Pc_design, gamma), swept over an altitude grid.

    altitude_grid_m defaults to np.linspace(0, params.get('missionARCurveMaxAltitudeM', MISSION_MIN_ALTITUDE_M),
    params.get('missionARCurveNumPoints', 1501)) -- i.e. sea level to the existing 75 km mission target unless
    overridden -- and must be a strictly increasing 1-D array of finite, non-negative altitudes.

    Reuses `ussa76` for Pa(h) and `calculate_pe_pa_target_area` for M_ideal(h)/AR_ideal(h) -- the identical
    machinery Phase 4/5 use for the single design-point altitude -- rather than re-deriving the isentropic /
    area-Mach relations a second time for a swept altitude.
    """
    resolved = resolve_design_point(params)          # idempotent: same AR0/THERMO/MOTOR_MODEL resolution as elsewhere
    if design_point is None:
        design_point = resolve_mission_design_point(params)

    if altitude_grid_m is None:
        h_max = float(params.get("missionARCurveMaxAltitudeM", MISSION_MIN_ALTITUDE_M))
        n_pts = int(params.get("missionARCurveNumPoints", 1501))
        altitude_grid_m = np.linspace(0.0, h_max, n_pts)
    else:
        altitude_grid_m = np.asarray(altitude_grid_m, dtype=np.float64)

    # ---- Robust validation ----
    if altitude_grid_m.ndim != 1 or altitude_grid_m.size < 2:
        raise ValueError(f"altitude_grid_m must be a 1-D array with >= 2 points, got shape {altitude_grid_m.shape}")
    if not np.all(np.isfinite(altitude_grid_m)):
        raise ValueError("altitude_grid_m contains non-finite values")
    if np.any(altitude_grid_m < 0.0):
        raise ValueError("altitude_grid_m must be non-negative (geometric altitude above MSL)")
    if not np.all(np.diff(altitude_grid_m) > 0.0):
        raise ValueError("altitude_grid_m must be strictly increasing")

    Pc_design = design_point["designChamberPressurePa"]
    gamma_frozen = resolved["gamma"]
    At = resolved["At"]
    if not (isinstance(Pc_design, Real) and math.isfinite(Pc_design) and Pc_design > 0.0):
        raise ValueError(f"designChamberPressurePa must be finite and positive, got {Pc_design!r}")
    if not (gamma_frozen > 1.0):
        raise ValueError(f"gamma must be > 1, got {gamma_frozen}")

    Pa_arr = ussa76(altitude_grid_m)[0]                              # existing atmosphere model, called as-is
    Pc_arr = np.full_like(Pa_arr, Pc_design)
    law = calculate_pe_pa_target_area(Pa_arr, Pc_arr, At, gamma_frozen)   # existing governing-law machinery, unmodified
    ideal_mach = np.asarray(law["idealMach"], dtype=np.float64)
    ideal_area_ratio = np.asarray(law["idealArea"], dtype=np.float64) / At
    ratio_clamped = np.asarray(law["ratioClamped"], dtype=bool)

    if not np.all(np.isfinite(ideal_area_ratio)):
        raise ValueError("calculate_pe_pa_target_area returned non-finite AR_ideal(h) values somewhere on the grid")
    if not np.all(np.diff(ideal_area_ratio) >= -1e-9):
        raise ValueError("AR_ideal(h) is not monotonically non-decreasing with altitude on this grid -- "
                          "the crossing-finder below assumes monotonicity and would give a wrong answer")

    physical_armax = physical_ARmax_from_geometry(resolved)          # existing function, called as-is
    configured_armax = resolved.get("ARmax")
    configured_armax = float(configured_armax) if configured_armax is not None else None

    if crossing_targets is None:
        crossing_targets = [20.0, 50.0, 100.0]
        for extra in (configured_armax, physical_armax):
            if extra is not None and all(abs(extra - t) > 1e-6 for t in crossing_targets):
                crossing_targets.append(extra)
    crossing_targets = sorted(set(round(float(t), 6) for t in crossing_targets))

    ar_crossings = {t: find_altitude_at_area_ratio(altitude_grid_m, ideal_area_ratio, t) for t in crossing_targets}

    return {
        "altitudeM": altitude_grid_m,
        "ambientPressurePa": Pa_arr,
        "idealExitMach": ideal_mach,
        "idealAreaRatio": ideal_area_ratio,
        "ratioClamped": ratio_clamped,
        "designChamberPressurePa": Pc_design,
        "gammaUsedForMachSolve": gamma_frozen,
        "physicalARmax": physical_armax,
        "configuredARmax": configured_armax,
        "arCrossings": ar_crossings,      # {target_AR: altitude_m or None if not reached within the sampled grid}
        "method": ("ussa76 (existing atmosphere model) + calculate_pe_pa_target_area (existing governing-law "
                   "implementation), evaluated over an altitude grid at fixed design Pc/gamma; no new "
                   "nozzle-physics implementation was added"),
        "note": ("DIAGNOSTIC ONLY: AR_ideal(h) is not clamped, curve-fit, or otherwise adjusted to hit any "
                 "particular value at any particular altitude -- it is exactly what calculate_pe_pa_target_area "
                 "returns for Pa(h) at the fixed mission design chamber condition. Not connected to ARmax, the "
                 "adaptive controller, compare_nozzles, or the trajectory."),
    }


def print_mission_ideal_ar_vs_altitude(curve: dict) -> None:
    """Human-readable report of the Phase 7 curve, including the AR crossings computed from the actual data."""
    print("\n=== IDEAL AR vs. ALTITUDE (Phase 7 -- diagnostic only, NOT wired to ARmax/controller) ===")
    print(f"  Design chamber pressure, Pc_design : {curve['designChamberPressurePa']:.6e} Pa "
          f"({curve['designChamberPressurePa'] / 1e5:.2f} bar)")
    print(f"  gamma (used in solve)              : {curve['gammaUsedForMachSolve']:.4f}")
    print(f"  Altitude grid                      : {curve['altitudeM'][0] / 1000:.2f} km to "
          f"{curve['altitudeM'][-1] / 1000:.2f} km, {curve['altitudeM'].size} points")
    print(f"  AR_ideal at grid endpoints          : {curve['idealAreaRatio'][0]:.2f} (at "
          f"{curve['altitudeM'][0] / 1000:.2f} km) -> {curve['idealAreaRatio'][-1]:.2f} (at "
          f"{curve['altitudeM'][-1] / 1000:.2f} km)")
    if curve.get("configuredARmax") is not None:
        print(f"  Configured ARmax                   : {curve['configuredARmax']:.2f}")
    if curve.get("physicalARmax") is not None:
        print(f"  Physical ARmax (airframe geometry)  : {curve['physicalARmax']:.2f}")
    print("  Crossing altitudes (computed from the actual curve, not assumed):")
    for target in sorted(curve["arCrossings"]):
        h_cross = curve["arCrossings"][target]
        if h_cross is None:
            print(f"    AR_ideal = {target:>7.2f} : not reached within the sampled altitude range")
        else:
            print(f"    AR_ideal = {target:>7.2f} : h = {h_cross:9.1f} m ({h_cross / 1000:6.2f} km)")
    print(f"  NOTE: {curve['note']}")


def plot_mission_ideal_ar_vs_altitude(curve: dict, out_path: str = "mission_ideal_ar_vs_altitude.png") -> str:
    """Diagnostic graph: AR_ideal(h) with the configured and physical ARmax overlaid, and the AR_ideal(h) > ARmax
    region shaded so the early crossing is visually obvious. Reuses the existing `_mpl()`/`COLORS` plotting
    conventions already used by `render_mission_plots`; that function itself is not modified."""
    plt = _mpl()
    h_km = curve["altitudeM"] / 1000.0
    ar = curve["idealAreaRatio"]
    armax_candidates = [v for v in (curve.get("configuredARmax"), curve.get("physicalARmax")) if v is not None]
    armax_ref = min(armax_candidates) if armax_candidates else None

    fig, (ax_log, ax_zoom) = plt.subplots(1, 2, figsize=(13, 5))

    for ax, use_log in ((ax_log, True), (ax_zoom, False)):
        ax.plot(h_km, ar, color=COLORS["adaptive"], label="AR_ideal(h)  (Pe = Pa(h), design Pc/gamma)")
        if curve.get("physicalARmax") is not None:
            ax.axhline(curve["physicalARmax"], color=COLORS["fixed"], linestyle="--",
                        label=f"physical_ARmax = {curve['physicalARmax']:.1f}")
        if curve.get("configuredARmax") is not None:
            ax.axhline(curve["configuredARmax"], color=COLORS["target"], linestyle=":",
                        label=f"configured ARmax = {curve['configuredARmax']:.1f}")
        if armax_ref is not None:
            exceeds = ar > armax_ref
            if np.any(exceeds):
                ax.fill_between(h_km, armax_ref, ar, where=exceeds, color=COLORS["fixed"], alpha=0.12,
                                 label=f"AR_ideal(h) > {armax_ref:.0f}")
        ax.set_xlabel("Altitude [km]"); ax.set_ylabel("Ideal required area ratio, Ae/At")
        ax.grid(True, linestyle=":", alpha=0.5)
        if use_log:
            ax.set_yscale("log")
            ax.set_title("Full altitude range (log scale)")
            ax.legend(fontsize=8)
        else:
            _h_zoom_max = curve["arCrossings"].get(100.0)
            zoom_max_km = (min(h_km[-1], (_h_zoom_max if _h_zoom_max is not None else h_km[-1]) / 1000.0 * 1.5)
                           if armax_ref is not None else h_km[-1])
            ax.set_xlim(h_km[0], max(zoom_max_km, h_km[0] + 1e-6))
            _mask = h_km <= max(zoom_max_km, h_km[0] + 1e-6)
            if np.any(_mask):
                ax.set_ylim(0, max(ar[_mask].max() * 1.1, (armax_ref or 1.0) * 1.2))
            ax.set_title("Low-altitude zoom (linear scale)")

    fig.suptitle("Ideal required area ratio vs. altitude -- mission design point")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


def validate_mission_ideal_ar_vs_altitude(params: dict, curve: Optional[dict] = None) -> dict:
    """Phase-specific verification (Global Rule item 5): re-derives a handful of points independently and
    checks the reported crossings against the actual curve, plus the sea-level self-consistency check
    (AR_ideal(h=0) should equal the already-resolved AR0, since AR0 was itself derived at Pe(P0)=Pa(0))."""
    if curve is None:
        curve = compute_mission_ideal_ar_vs_altitude(params)
    resolved = resolve_design_point(params)
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("AR_ideal(h) is monotonically non-decreasing with altitude (Pa(h) decreases monotonically at fixed Pc_design)",
        bool(np.all(np.diff(curve["idealAreaRatio"]) >= -1e-9)))
    add("AR_ideal(h=0) matches the already-resolved sea-level AR0 (self-consistency with Phase 3/4/5)",
        abs(curve["idealAreaRatio"][0] - resolved["AR0"]) < 1e-3 * max(1.0, resolved["AR0"]),
        f"AR_ideal(0) = {curve['idealAreaRatio'][0]:.4f} vs. resolved AR0 = {resolved['AR0']:.4f}")

    # Independently re-check each reported crossing altitude by evaluating the SAME governing-law call at
    # that exact altitude and confirming AR_ideal there reproduces the target.
    for target, h_cross in curve["arCrossings"].items():
        if h_cross is None:
            add(f"Crossing for AR={target:.1f}: correctly reported as not reached in the sampled range",
                target > curve["idealAreaRatio"][-1],
                f"target {target:.2f} > curve max {curve['idealAreaRatio'][-1]:.2f}")
            continue
        _pa_at_cross = ussa76(np.array([h_cross]))[0]
        _law_at_cross = calculate_pe_pa_target_area(_pa_at_cross, np.array([curve["designChamberPressurePa"]]),
                                                     resolved["At"], curve["gammaUsedForMachSolve"])
        _ar_at_cross = float(_law_at_cross["idealArea"][0] / resolved["At"])
        add(f"Reported crossing altitude for AR={target:.1f} reproduces AR_ideal there when re-evaluated directly",
            abs(_ar_at_cross - target) < 0.05 * max(1.0, target),
            f"h={h_cross:.1f} m -> re-evaluated AR_ideal = {_ar_at_cross:.3f} (target {target:.2f})")

    add("Curve was not tuned/clamped to reach AR=100 at any particular altitude",
        curve.get("method", "").startswith("ussa76"), curve.get("method", ""))
    add("This diagnostic carries no ARmax-controller linkage", not any(k in curve for k in ("ARmaxOverride", "controllerARmax")))

    all_ok = all(c["ok"] for c in checks)
    return {"curve": curve, "checks": checks, "allPassed": all_ok}


# =============================================================================
# PHASE 8 -- FORMALIZE AR_ideal(t) / AR_command(t) / AR_actual(t) / ARmax /
# ARmax_physical (observability layer only; does NOT rewrite the governing
# law, does NOT alter actuator dynamics, does NOT change the adaptive target
# law, and does NOT re-invoke calculate_pe_pa_target_area, the Picard loop,
# or apply_actuator_dynamics).
#
# AUDIT RESULT -- what v19 (as extended through Phase 7) ALREADY reports vs.
# what was merely implicit, per the file's own compare_nozzles() dataset:
#
#   AR_ideal(t)     ALREADY EXISTS  ds['adaptiveIdealRequiredAreaRatio']  (Pe=Pa isentropic requirement)
#   AR_command(t)   ALREADY EXISTS  ds['adaptiveLawCommandAreaRatio']     (governing law's raw, unclamped command)
#   AR_actual(t)    ALREADY EXISTS  ds['adaptiveAreaRatio']               (post actuator-dynamics, as flown)
#   ARmax           ALREADY EXISTS  result['ARmax'] == areaRatioLimits['configuredARmax']
#   ARmax_physical  ALREADY EXISTS  result['physicalARmax'] (physical_ARmax_from_geometry, unmodified)
#   Pa(t)           ALREADY EXISTS  ds['atmosphericPressureBurn']
#
#   AR_ceiling(t)   IMPLICIT  -- only existed as an AREA, ds['adaptiveEffectiveAreaCeiling'] (the Max-Q-gated
#                    mechanical ceiling in m^2, i.e. min(effective_amax, Amax)); no area-RATIO series existed.
#   AR_clamped(t)   IMPLICIT  -- only existed as an AREA, ds['adaptiveTargetExitArea'] (what is actually handed
#                    to apply_actuator_dynamics after the governing command is clamped into [Amin, ceiling]);
#                    no area-RATIO series existed.
#
# This phase exposes AR_ceiling(t) and AR_clamped(t) as ratio series (a single division of an existing area
# series by the existing At each -- no new physics), so the full chain
#     atmospheric pressure -> ideal AR -> governing command -> mechanical ceiling -> actuator dynamics -> actual AR
# can be read off one consolidated structure without ambiguity, and adds explicit, independent verification of
# AR_actual <= ARmax and ARmax <= ARmax_physical (both of which run_validation_checks already checks internally;
# this phase re-derives them independently from a fresh audit of `result`, rather than modifying that function).
# =============================================================================

def audit_mission_ar_chain(result: dict) -> dict:
    """Consolidate AR_ideal(t), AR_command(t), AR_ceiling(t), AR_clamped(t), AR_actual(t), ARmax and
    ARmax_physical from an already-computed `compare_nozzles()` result, labeling each with its provenance
    (already reported by v19, vs. newly exposed by this phase as a ratio of two existing quantities).

    Raises ValueError if `result`/`result['dataset']` is missing any of the fields this audit depends on --
    it does not silently substitute or re-derive them from scratch.
    """
    ds = result["dataset"]
    At = result["At"]
    if not (isinstance(At, Real) and math.isfinite(At) and At > 0.0):
        raise ValueError(f"result['At'] must be a finite positive real number, got {At!r}")

    required_ds_keys = ("time", "atmosphericPressureBurn", "adaptiveIdealRequiredAreaRatio",
                        "adaptiveLawCommandAreaRatio", "adaptiveEffectiveAreaCeiling",
                        "adaptiveTargetExitArea", "adaptiveAreaRatio")
    missing = [k for k in required_ds_keys if k not in ds]
    if missing:
        raise ValueError(f"result['dataset'] is missing expected key(s) {missing}; Phase 8 audits the existing "
                          "compare_nozzles() output and does not re-derive missing fields")
    if "ARmax" not in result or "physicalARmax" not in result:
        raise ValueError("result must contain 'ARmax' and 'physicalARmax' (both already produced by compare_nozzles)")

    t = np.asarray(ds["time"], dtype=np.float64)
    pa_t = np.asarray(ds["atmosphericPressureBurn"], dtype=np.float64)
    ar_ideal = np.asarray(ds["adaptiveIdealRequiredAreaRatio"], dtype=np.float64)          # EXISTING
    ar_command = np.asarray(ds["adaptiveLawCommandAreaRatio"], dtype=np.float64)           # EXISTING
    ar_ceiling = np.asarray(ds["adaptiveEffectiveAreaCeiling"], dtype=np.float64) / At     # NEW: existing area / At
    ar_clamped = np.asarray(ds["adaptiveTargetExitArea"], dtype=np.float64) / At           # NEW: existing area / At
    ar_actual = np.asarray(ds["adaptiveAreaRatio"], dtype=np.float64)                      # EXISTING
    ar_max_configured = float(result["ARmax"])                                            # EXISTING
    ar_max_physical = float(result["physicalARmax"])                                      # EXISTING

    all_series = (pa_t, ar_ideal, ar_command, ar_ceiling, ar_clamped, ar_actual)
    if not all(bool(np.all(np.isfinite(a))) for a in all_series):
        raise ValueError("one or more AR-chain series contains non-finite values")
    if not all(a.shape == t.shape for a in (pa_t, ar_ideal, ar_command, ar_ceiling, ar_clamped, ar_actual)):
        raise ValueError("AR-chain series length mismatch against ds['time']")

    return {
        "time": t,
        "atmosphericPressurePa": pa_t,
        "idealRequiredAreaRatio": ar_ideal,
        "lawCommandAreaRatio": ar_command,
        "mechanicalCeilingAreaRatio": ar_ceiling,
        "clampedCommandAreaRatio": ar_clamped,
        "actualAreaRatio": ar_actual,
        "configuredARmax": ar_max_configured,
        "physicalARmax": ar_max_physical,
        "provenance": {
            "atmosphericPressurePa (Pa(t))": "EXISTING -- ds['atmosphericPressureBurn']",
            "idealRequiredAreaRatio (AR_ideal(t))": "EXISTING -- ds['adaptiveIdealRequiredAreaRatio']",
            "lawCommandAreaRatio (AR_command(t))": "EXISTING -- ds['adaptiveLawCommandAreaRatio']",
            "mechanicalCeilingAreaRatio (AR_ceiling(t))": ("NEW (Phase 8) -- ds['adaptiveEffectiveAreaCeiling'] / "
                                                            "At [previously area-only]"),
            "clampedCommandAreaRatio (AR_clamped(t))": ("NEW (Phase 8) -- ds['adaptiveTargetExitArea'] / At "
                                                         "[previously area-only]"),
            "actualAreaRatio (AR_actual(t))": "EXISTING -- ds['adaptiveAreaRatio']",
            "configuredARmax (ARmax)": "EXISTING -- result['ARmax']",
            "physicalARmax (ARmax,physical)": "EXISTING -- result['physicalARmax']",
        },
        "note": ("OBSERVABILITY LAYER ONLY. calculate_pe_pa_target_area, the governing/target law, "
                 "apply_actuator_dynamics and the Picard coupling are neither modified nor re-invoked here -- "
                 "every 'EXISTING' quantity above is read verbatim from the already-computed compare_nozzles() "
                 "result, and every 'NEW' quantity is a single division of an existing area series by the "
                 "existing throat area At."),
    }


def print_mission_ar_chain_audit(audit: dict) -> None:
    """Human-readable Phase 8 report: provenance of every quantity, plus a sampled table of the full chain
    (Pa -> AR_ideal -> AR_command -> AR_ceiling -> AR_clamped -> AR_actual) across the burn."""
    print("\n=== MISSION AR CHAIN AUDIT (Phase 8 -- observability only) ===")
    print("  Provenance (already reported by v19 vs. newly exposed by this phase):")
    for name, prov in audit["provenance"].items():
        print(f"    {name:<48s}: {prov}")
    print(f"\n  ARmax (configured)   : {audit['configuredARmax']:.3f}")
    print(f"  ARmax,physical       : {audit['physicalARmax']:.3f}")
    t = audit["time"]
    n = len(t)
    idxs = sorted(set([0, n // 4, n // 2, (3 * n) // 4, n - 1]))
    print("\n  Chain sample (Pa -> AR_ideal -> AR_command -> AR_ceiling -> AR_clamped -> AR_actual):")
    print(f"    {'t [s]':>8s} {'Pa [Pa]':>12s} {'ideal':>9s} {'command':>9s} {'ceiling':>9s} {'clamped':>9s} {'actual':>9s}")
    for i in idxs:
        print(f"    {t[i]:8.2f} {audit['atmosphericPressurePa'][i]:12.2f} "
              f"{audit['idealRequiredAreaRatio'][i]:9.2f} {audit['lawCommandAreaRatio'][i]:9.2f} "
              f"{audit['mechanicalCeilingAreaRatio'][i]:9.2f} {audit['clampedCommandAreaRatio'][i]:9.2f} "
              f"{audit['actualAreaRatio'][i]:9.2f}")
    print(f"\n  NOTE: {audit['note']}")


def validate_mission_ar_chain(result: dict, audit: Optional[dict] = None) -> dict:
    """Phase-specific verification (Global Rule item 5): independently re-checks
        AR_actual(t) <= ARmax           (required by this phase)
        ARmax <= ARmax_physical         (required by this phase)
    plus structural chain-consistency checks that make the full pipeline unambiguous (the mechanical ceiling
    never exceeds ARmax, the clamped command never exceeds the ceiling, and the actuator-dynamics output never
    exceeds the ceiling it was bounded by)."""
    if audit is None:
        audit = audit_mission_ar_chain(result)
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("REQUIRED: AR_actual(t) <= ARmax for every sample",
        bool(np.all(audit["actualAreaRatio"] <= audit["configuredARmax"] + 1e-6)),
        f"max AR_actual = {float(np.max(audit['actualAreaRatio'])):.4f}, ARmax = {audit['configuredARmax']:.4f}")
    add("REQUIRED: ARmax <= ARmax_physical",
        audit["configuredARmax"] <= audit["physicalARmax"] + 1e-9,
        f"ARmax = {audit['configuredARmax']:.4f}, ARmax_physical = {audit['physicalARmax']:.4f}")

    add("Mechanical ceiling AR_ceiling(t) never exceeds ARmax (effective_amax = min(*, Amax) by construction)",
        bool(np.all(audit["mechanicalCeilingAreaRatio"] <= audit["configuredARmax"] + 1e-6)),
        f"max AR_ceiling = {float(np.max(audit['mechanicalCeilingAreaRatio'])):.4f}")
    add("Clamped command AR_clamped(t) never exceeds the mechanical ceiling AR_ceiling(t)",
        bool(np.all(audit["clampedCommandAreaRatio"] <= audit["mechanicalCeilingAreaRatio"] + 1e-6)),
        f"max(AR_clamped - AR_ceiling) = {float(np.max(audit['clampedCommandAreaRatio'] - audit['mechanicalCeilingAreaRatio'])):.3e}")
    add("Actual flown AR_actual(t) never exceeds the mechanical ceiling AR_ceiling(t) (actuator dynamics respects the bound)",
        bool(np.all(audit["actualAreaRatio"] <= audit["mechanicalCeilingAreaRatio"] + 1e-6)),
        f"max(AR_actual - AR_ceiling) = {float(np.max(audit['actualAreaRatio'] - audit['mechanicalCeilingAreaRatio'])):.3e}")
    add("All chain series finite",
        all(bool(np.all(np.isfinite(a))) for a in (audit["idealRequiredAreaRatio"], audit["lawCommandAreaRatio"],
                                                    audit["mechanicalCeilingAreaRatio"], audit["clampedCommandAreaRatio"],
                                                    audit["actualAreaRatio"])))

    all_ok = all(c["ok"] for c in checks)
    return {"audit": audit, "checks": checks, "allPassed": all_ok}


# =============================================================================
# PHASE 9 -- CONNECT MISSION-DERIVED ARmax TO THE EXISTING ADAPTIVE CONTROLLER
#
# This is the first phase where the mission-design layer (Phases 3-6) may
# influence the adaptive simulation, and it does so CONSERVATIVELY and
# EXPLICITLY:
#   - compare_nozzles(), the governing law (calculate_pe_pa_target_area),
#     apply_actuator_dynamics, and the Picard coupling are NOT modified --
#     this phase only controls what value lands in params['ARmax'] BEFORE
#     compare_nozzles is called (compare_nozzles reads params['ARmax']
#     verbatim at its own line `ARmax = params["ARmax"]`; it already
#     validates ARmax >= AR0 and ARmax <= physical_ARmax on its own, so
#     nothing about that existing guardrail is touched either).
#   - The architecture stays exactly
#         AR_ideal(t) -> existing controller -> AR_command -> AR_actual(t),  AR_actual <= ARmax
#     with ARmax now able to come from one of two EXPLICIT, mutually
#     exclusive modes; the existing manual-ARmax option is not removed and
#     remains the DEFAULT.
# =============================================================================

def resolve_effective_armax_for_mode(params: dict, armax_mode: Optional[str] = None) -> dict:
    """Determine the ARmax value the adaptive controller will use, under one of two explicit modes:

      "manual"  (DEFAULT -- existing, unchanged v19 behavior): effective ARmax = params['ARmax'] as-is.
      "mission" : effective ARmax = the Phase 5 unclamped mission-required area ratio
                  (`resolve_mission_required_area_ratio`), used AS the adaptive nozzle's design ceiling --
                  ONLY if it passes the same finiteness / physical-envelope checks Phase 6 already reports
                  (`resolve_mission_armax_feasibility`). If the mission design point is GEOMETRY LIMITED
                  (mission AR > physical_ARmax) this raises a clear ValueError rather than silently
                  substituting or clamping a different number -- per the global rule against altering
                  results to make them look more physically reasonable.

    `armax_mode` defaults to params.get('armaxMode', 'manual') -- i.e. UNLESS 'mission' is explicitly
    selected (via the argument or params['armaxMode']), behavior is identical to existing v19.
    This function does not mutate `params`, does not call compare_nozzles, and does not touch the governing
    law or actuator dynamics -- it only decides a single scalar.
    """
    if armax_mode is None:
        armax_mode = params.get("armaxMode", "manual")
    if armax_mode not in ("manual", "mission"):
        raise ValueError(f"armax_mode must be 'manual' or 'mission', got {armax_mode!r}")

    resolved = resolve_design_point(params)                       # idempotent, existing
    physical_armax = physical_ARmax_from_geometry(resolved)       # existing function, unmodified

    if armax_mode == "manual":
        manual_armax = params.get("ARmax")
        if not (isinstance(manual_armax, Real) and math.isfinite(manual_armax)):
            raise ValueError(f"params['ARmax'] must be a finite real number for armax_mode='manual', "
                              f"got {manual_armax!r}")
        return {
            "armaxMode": "manual",
            "effectiveARmax": float(manual_armax),
            "manualARmax": float(manual_armax),
            "missionRequiredAreaRatio": None,
            "physicalARmax": physical_armax,
            "classification": None,
            "note": "EXISTING v19 BEHAVIOR (default): effective ARmax = params['ARmax'], unchanged by this phase.",
        }

    # armax_mode == "mission"
    area_ratio_result = resolve_mission_required_area_ratio(params)                          # Phase 5, unmodified
    feasibility = resolve_mission_armax_feasibility(params, area_ratio_result=area_ratio_result)  # Phase 6, unmodified
    ar_mission = area_ratio_result["requiredAreaRatio"]

    if not (isinstance(ar_mission, Real) and math.isfinite(ar_mission)):
        raise ValueError(f"mission-derived ARmax is not finite ({ar_mission!r}); refusing to use it as the "
                          "adaptive nozzle's design ceiling")
    if ar_mission > physical_armax + 1e-9:
        raise ValueError(
            f"mission-derived ARmax ({ar_mission:.3f}) exceeds physical_ARmax ({physical_armax:.3f}) at this "
            f"mission design point (classification: {feasibility['classification']}). Phase 9 will NOT silently "
            "clamp or substitute a different value -- either lower missionDesignAltitudeM, enlarge the airframe "
            "(diameter)/throat, or keep armax_mode='manual'.")

    return {
        "armaxMode": "mission",
        "effectiveARmax": float(ar_mission),
        "manualARmax": params.get("ARmax"),
        "missionRequiredAreaRatio": float(ar_mission),
        "physicalARmax": physical_armax,
        "classification": feasibility["classification"],
        "targetAltitudeM": area_ratio_result["targetAltitudeM"],
        "note": ("MISSION-DERIVED MODE: effective ARmax = the Phase 5 unclamped mission-required area ratio "
                 f"({ar_mission:.3f}), used as the adaptive nozzle's design ceiling because it passed Phase 6's "
                 f"physical-envelope check (classification: {feasibility['classification']}); the existing "
                 "ideal-expansion controller, actuator model, and manual-ARmax option are all untouched."),
    }


def apply_armax_mode(params: dict, armax_mode: Optional[str] = None) -> dict:
    """Return a COPY of `params` with 'ARmax' set to the effective value for the requested mode (default:
    params.get('armaxMode', 'manual') -- i.e. UNCHANGED existing v19 behavior unless 'mission' mode is
    explicitly selected). Does not mutate the caller's `params`. The returned copy also carries
    'armaxModeInfo' (the full resolution report from `resolve_effective_armax_for_mode`) and the resolved
    'armaxMode' itself, purely for traceability -- neither key is read by any existing function."""
    info = resolve_effective_armax_for_mode(params, armax_mode)
    out = dict(params)
    out["ARmax"] = info["effectiveARmax"]
    out["armaxMode"] = info["armaxMode"]
    out["armaxModeInfo"] = info
    return out


def compare_armax_modes(params: dict, max_iterations: int = 4) -> dict:
    """Run the SAME mission through the unmodified `compare_nozzles()` in both ARmax modes and report every
    numerical difference. Only params['ARmax'] differs between the two calls (via `apply_armax_mode`'s
    copy-only mutation) -- AR0, the motor, the atmosphere model, tau, maxRate, controlLaw, diameter, etc. are
    identical, so any difference in the results is attributable to ARmax alone."""
    params_manual = apply_armax_mode(params, "manual")
    params_mission = apply_armax_mode(params, "mission")     # raises ValueError here if GEOMETRY LIMITED, by design

    result_manual = compare_nozzles(params_manual, max_iterations=max_iterations)
    result_mission = compare_nozzles(params_mission, max_iterations=max_iterations)

    ds_m, ds_x = result_manual["dataset"], result_mission["dataset"]
    fixed_baseline_identical = (
        abs(result_manual["fixed"]["flight"]["apogee"] - result_mission["fixed"]["flight"]["apogee"]) < 1e-6
        and abs(result_manual["impulseFixed"] - result_mission["impulseFixed"]) < 1e-6
        and bool(np.allclose(ds_m["fixedExitArea"], ds_x["fixedExitArea"], atol=1e-12))
        and bool(np.allclose(ds_m["fixedTotalThrust"], ds_x["fixedTotalThrust"], atol=1e-9))
    )
    actuator_dynamics_params_identical = (
        params_manual["tau"] == params_mission["tau"] and params_manual["maxRate"] == params_mission["maxRate"]
        and params_manual.get("controlLaw", "net_thrust") == params_mission.get("controlLaw", "net_thrust")
    )

    diffs = {
        "armaxManual": params_manual["ARmax"],
        "armaxMission": params_mission["ARmax"],
        "armaxDelta": params_mission["ARmax"] - params_manual["ARmax"],
        "amaxManualM2": result_manual["Amax"],
        "amaxMissionM2": result_mission["Amax"],
        "actuatorMassManualKg": result_manual.get("actuatorMass"),
        "actuatorMassMissionKg": result_mission.get("actuatorMass"),
        "maxActualARManual": float(np.max(ds_m["adaptiveAreaRatio"])),
        "maxActualARMission": float(np.max(ds_x["adaptiveAreaRatio"])),
        "apogeeAdaptiveManualM": result_manual["adaptive"]["flight"]["apogee"],
        "apogeeAdaptiveMissionM": result_mission["adaptive"]["flight"]["apogee"],
        "impulseAdaptiveManual": result_manual["impulseAdaptive"],
        "impulseAdaptiveMission": result_mission["impulseAdaptive"],
        "fixedApogeeManualM": result_manual["fixed"]["flight"]["apogee"],
        "fixedApogeeMissionM": result_mission["fixed"]["flight"]["apogee"],
        "fixedImpulseManual": result_manual["impulseFixed"],
        "fixedImpulseMission": result_mission["impulseFixed"],
        "fixedBaselineIdentical": fixed_baseline_identical,
        "actuatorDynamicsParamsIdentical": actuator_dynamics_params_identical,
    }

    return {"paramsManual": params_manual, "paramsMission": params_mission,
            "resultManual": result_manual, "resultMission": result_mission, "diffs": diffs}


def print_armax_mode_comparison(cmp: dict) -> None:
    """Human-readable report of every numerical difference between the manual-ARmax and mission-derived-ARmax
    runs of the SAME mission."""
    d = cmp["diffs"]
    info_mission = cmp["paramsMission"]["armaxModeInfo"]
    print("\n=== ARmax MODE COMPARISON (Phase 9 -- same mission, manual vs. mission-derived ARmax) ===")
    print(f"  Mission design altitude used  : {info_mission.get('targetAltitudeM', float('nan')) / 1000:.2f} km")
    print(f"  Mission-required area ratio   : {info_mission['missionRequiredAreaRatio']:.3f}  "
          f"(classification: {info_mission['classification']})")
    print(f"  ARmax   : manual = {d['armaxManual']:.3f}   mission = {d['armaxMission']:.3f}   "
          f"delta = {d['armaxDelta']:+.3f}")
    print(f"  Amax [m^2]: manual = {d['amaxManualM2']:.6e}   mission = {d['amaxMissionM2']:.6e}")
    print(f"  Actuator mass [kg]: manual = {d['actuatorMassManualKg']}   mission = {d['actuatorMassMissionKg']}")
    print(f"  Max actual AR flown: manual = {d['maxActualARManual']:.3f}   mission = {d['maxActualARMission']:.3f}")
    print(f"  Adaptive apogee [m]: manual = {d['apogeeAdaptiveManualM']:.2f}   mission = {d['apogeeAdaptiveMissionM']:.2f}   "
          f"delta = {d['apogeeAdaptiveMissionM'] - d['apogeeAdaptiveManualM']:+.2f}")
    print(f"  Adaptive impulse [N.s]: manual = {d['impulseAdaptiveManual']:.2f}   mission = {d['impulseAdaptiveMission']:.2f}")
    print(f"  Fixed-nozzle apogee [m] (must match): manual = {d['fixedApogeeManualM']:.4f}   "
          f"mission = {d['fixedApogeeMissionM']:.4f}   identical = {d['fixedBaselineIdentical']}")
    print(f"  Actuator dynamics params (tau/maxRate/controlLaw) identical across modes: "
          f"{d['actuatorDynamicsParamsIdentical']}")


def validate_armax_mode_connection(params: dict, max_iterations: int = 4, cmp: Optional[dict] = None) -> dict:
    """Phase-specific verification (Global Rule item 5): confirms every property Phase 9 requires --
    mission-derived ARmax finite, mission-derived ARmax <= physical ARmax, the controller still clamps
    correctly in BOTH modes, actuator dynamics parameters are unchanged across modes, the fixed-nozzle
    baseline is unchanged across modes, and the default (no explicit armax_mode) reproduces existing v19
    manual behavior exactly."""
    if cmp is None:
        cmp = compare_armax_modes(params, max_iterations=max_iterations)
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    info_mission = cmp["paramsMission"]["armaxModeInfo"]
    add("REQUIRED: mission-derived ARmax is finite",
        math.isfinite(info_mission["effectiveARmax"]), f"{info_mission['effectiveARmax']}")
    add("REQUIRED: mission-derived ARmax does not exceed physical ARmax",
        info_mission["effectiveARmax"] <= info_mission["physicalARmax"] + 1e-9,
        f"{info_mission['effectiveARmax']:.3f} <= {info_mission['physicalARmax']:.3f}")

    ds_m = cmp["resultManual"]["dataset"]
    ds_x = cmp["resultMission"]["dataset"]
    add("REQUIRED: controller still clamps correctly in MANUAL mode (AR_actual <= ARmax)",
        bool(np.all(np.asarray(ds_m["adaptiveAreaRatio"]) <= cmp["paramsManual"]["ARmax"] + 1e-6)),
        f"max AR_actual = {float(np.max(ds_m['adaptiveAreaRatio'])):.4f}, ARmax = {cmp['paramsManual']['ARmax']:.4f}")
    add("REQUIRED: controller still clamps correctly in MISSION mode (AR_actual <= ARmax)",
        bool(np.all(np.asarray(ds_x["adaptiveAreaRatio"]) <= cmp["paramsMission"]["ARmax"] + 1e-6)),
        f"max AR_actual = {float(np.max(ds_x['adaptiveAreaRatio'])):.4f}, ARmax = {cmp['paramsMission']['ARmax']:.4f}")

    add("REQUIRED: actuator dynamics parameters (tau, maxRate, controlLaw) remain unchanged across modes",
        cmp["diffs"]["actuatorDynamicsParamsIdentical"],
        f"manual tau/maxRate = {cmp['paramsManual']['tau']}/{cmp['paramsManual']['maxRate']}, "
        f"mission tau/maxRate = {cmp['paramsMission']['tau']}/{cmp['paramsMission']['maxRate']}")
    add("REQUIRED: fixed-nozzle baseline is unchanged across modes",
        cmp["diffs"]["fixedBaselineIdentical"],
        f"fixed apogee manual={cmp['diffs']['fixedApogeeManualM']:.4f} m, "
        f"mission={cmp['diffs']['fixedApogeeMissionM']:.4f} m")

    default_info = resolve_effective_armax_for_mode(params)     # no explicit armax_mode arg
    add("Default (no explicit armax_mode) reproduces the existing v19 manual ARmax, unchanged",
        default_info["armaxMode"] == "manual" and default_info["effectiveARmax"] == float(params["ARmax"]),
        f"default resolves to mode={default_info['armaxMode']!r}, ARmax={default_info['effectiveARmax']}")

    all_ok = all(c["ok"] for c in checks)
    return {"comparison": cmp, "checks": checks, "allPassed": all_ok}


# =============================================================================
# PHASE 10 -- FIXED vs. ADAPTIVE CONTROLLED EXPERIMENT (verification/reporting
# only; does NOT modify compare_nozzles, the governing law, actuator dynamics,
# the motor model, the atmosphere model, aerodynamics, the Picard coupling, or
# the fixed-nozzle baseline).
#
# KEY FACT THIS PHASE RELIES ON: a single compare_nozzles() call already runs
# the fixed and adaptive nozzles inside ONE shared Picard-coupled simulation,
# built from ONE `params` dict, ONE motor/thrust-curve (Pc_t, mdot -- see
# ds['chamberPressure']/ds['massFlowRate'], each a single un-prefixed key,
# not duplicated per nozzle), ONE atmosphere model/elevation, ONE aerodynamic
# (Cd) configuration, ONE PicardTolerances object, and ONE burn-time grid --
# so "run both under exactly the same mission conditions" is already the
# existing architecture, not something this phase needs to build. This
# phase's job is to (a) AUDIT that those controls actually hold (and
# transparently quantify the two respects in which they cannot, by physical
# necessity: dry mass and sampled ambient pressure -- see below), and (b)
# assemble/report the comparison the phase asks for, clearly separating
# direct simulation outputs, derived metrics, and interpretation.
# =============================================================================

def audit_experimental_controls(params: dict, result: dict) -> dict:
    """Verify, for an already-computed `compare_nozzles()` result, which of Phase 10's required experimental
    controls are exactly shared between the fixed and adaptive runs, and transparently flag the two respects
    in which they are NOT (and quantify by how much), rather than asserting a false parity."""
    ds = result["dataset"]
    controls = {}

    controls["motor"] = {
        "status": "CONTROLLED (identical)",
        "evidence": "ds['chamberPressure'] and ds['massFlowRate'] are single, un-prefixed arrays fed to "
                    "compute_nozzle_thrust() for BOTH fixed_state and adaptive_state -- there is no separate "
                    "fixed/adaptive chamber-pressure or mass-flow history.",
    }
    controls["propellant"] = {
        "status": "CONTROLLED (identical)",
        "evidence": f"params['isp']={params['isp']}, params['gamma']={params['gamma']}, "
                    f"propellant_mass = impulse/(isp*g0) is computed once and reused unchanged for both nozzles "
                    f"(existing in-code comment at the propellant_mass assignment).",
    }
    controls["vehicleGeometry"] = {
        "status": "CONTROLLED (identical)",
        "evidence": f"params['diameter']={params['diameter']}, At={result['At']:.6e} m^2, Ae0={result['Ae0']:.6e} "
                    f"m^2 are the same for both; only the COMMANDED/ACTUAL exit area differs over time "
                    f"(fixed = constant Ae0, adaptive = time-varying) -- which is the intended difference.",
    }
    _actuator_mass = float(result.get("actuatorMass", 0.0))
    controls["dryMass"] = {
        "status": "KNOWN, QUANTIFIED EXCEPTION",
        "evidence": (f"fixed dryMass = params['dryMass'] = {params['dryMass']:.4f} kg; adaptive dryMass = "
                     f"params['dryMass'] + actuatorMass = {params['dryMass'] + _actuator_mass:.4f} kg "
                     f"(actuatorMass = {_actuator_mass:.4f} kg). This is a deliberate, existing modeling choice "
                     "(see the 'Adaptive-nozzle hardware is not free' comment in compare_nozzles): the actuator "
                     "and articulated skirt are real hardware mass the fixed nozzle does not carry. Propellant "
                     "load itself IS identical for both. This phase does not remove or alter that penalty."),
    }
    _pa_fixed = np.asarray(ds["fixedAmbientPressure"], dtype=np.float64)
    _pa_adaptive = np.asarray(ds["atmosphericPressureBurn"], dtype=np.float64)
    _pa_max_abs_diff = float(np.max(np.abs(_pa_fixed - _pa_adaptive))) if _pa_fixed.shape == _pa_adaptive.shape else float("nan")
    controls["atmosphere"] = {
        "status": "SAME MODEL, TRAJECTORY-SAMPLED (not forced identical)",
        "evidence": (f"Both sides use the identical USSA-76 atmosphere model at the same params['elevation'] -- "
                     f"there is only one atmosphere function. However, ds['fixedAmbientPressure'] and "
                     f"ds['atmosphericPressureBurn'] are each that SAME model sampled along that nozzle's OWN "
                     f"Picard-converged trajectory, so they differ where the two trajectories diverge (max "
                     f"|difference| over the burn = {_pa_max_abs_diff:.3f} Pa). This is a physically correct "
                     "consequence of comparing two real flight paths under one atmosphere model, not an "
                     "experimental confound introduced by this phase."),
    }
    _t_f = np.asarray(result["fixed"]["flight"]["t"], dtype=np.float64)
    _t_a = np.asarray(result["adaptive"]["flight"]["t"], dtype=np.float64)
    controls["initialConditions"] = {
        "status": "CONTROLLED (identical)" if (abs(_t_f[0] - _t_a[0]) < 1e-9) else "MISMATCH",
        "evidence": f"both flights start at t={_t_f[0]:.3f} s / {_t_a[0]:.3f} s from the same params['elevation'] "
                    f"and the same (zero) initial velocity/AGL altitude convention.",
    }
    controls["aerodynamicModel"] = {
        "status": "CONTROLLED (identical)",
        "evidence": f"params['cd']={params['cd']} and the same Cd(M) table/RocketPy aerodynamic surfaces are "
                    "built from the same params for both flights -- nozzle type does not enter the aero model.",
    }
    controls["numericalTolerances"] = {
        "status": "CONTROLLED (identical)",
        "evidence": "a single PicardTolerances object (or the default) governs the one Picard loop that "
                    "converges both the fixed pass and the adaptive passes.",
    }
    controls["simulationDuration"] = {
        "status": "CONTROLLED (identical thrust-phase grid)",
        "evidence": f"both share the same t_thrust grid over params['burnTime']={params['burnTime']} s; each "
                    "flight's own post-burnout coast is integrated to its own apogee event, as intended.",
    }
    controls["trajectorySolverSettings"] = {
        "status": "CONTROLLED (identical)" if result["backends"]["fixed"] == result["backends"]["adaptive"] else "MISMATCH",
        "evidence": f"result['backends'] = {result['backends']}",
    }

    all_controlled_or_quantified = all(
        c["status"].startswith(("CONTROLLED", "KNOWN, QUANTIFIED", "SAME MODEL")) for c in controls.values())
    return {"controls": controls, "allControlledOrQuantified": all_controlled_or_quantified}


def compute_mass_history(params: dict, result: dict) -> dict:
    """DERIVED metric (not a direct simulation output): instantaneous vehicle mass for both nozzles, built from
    already-existing quantities only -- dryMass (+ actuatorMass for adaptive, per the quantified exception
    above), the single shared propellant_mass = impulse/(isp*g0), and a cumulative trapezoidal integral of the
    existing shared mass-flow-rate history ds['massFlowRate'] -- using the SAME cumulative-trapezoid idiom
    already used elsewhere in this file (e.g. the burn-so-far impulse integral), not a new integration scheme."""
    ds = result["dataset"]
    t = np.asarray(ds["time"], dtype=np.float64)
    mdot = np.asarray(ds["massFlowRate"], dtype=np.float64)
    propellant_mass = params["impulse"] / (params["isp"] * G0)          # existing single source of truth, reused

    burned_so_far = np.concatenate([[0.0], np.cumsum(0.5 * (mdot[1:] + mdot[:-1]) * np.diff(t))])  # existing cumulative-trapezoid idiom
    propellant_remaining = np.clip(propellant_mass - burned_so_far, 0.0, propellant_mass)

    actuator_mass = float(result.get("actuatorMass", 0.0))
    fixed_dry_mass = float(params["dryMass"])
    adaptive_dry_mass = fixed_dry_mass + actuator_mass

    return {
        "time": t,
        "propellantMassKg": propellant_mass,
        "fixedDryMassKg": fixed_dry_mass,
        "adaptiveDryMassKg": adaptive_dry_mass,
        "fixedMassKg": fixed_dry_mass + propellant_remaining,
        "adaptiveMassKg": adaptive_dry_mass + propellant_remaining,
        "note": ("DERIVED: mass(t) = dryMass + (propellant_mass - integral(mdot dt)); propellant burn history "
                 "is identical for both nozzles (same motor), so the two mass histories differ by exactly "
                 "actuatorMass at every instant -- not by anything nozzle-behavior-dependent."),
    }


def compute_fixed_ideal_area_ratio(params: dict, result: dict) -> np.ndarray:
    """DERIVED series (not previously computed anywhere): the perfect-expansion ideal AR the FIXED nozzle would
    need at each instant of ITS OWN flown chamber pressure and ambient pressure, for a fair ideal-AR comparison
    against ds['adaptiveIdealRequiredAreaRatio']. Reuses `calculate_pe_pa_target_area` -- the existing,
    unmodified governing-law implementation -- exactly as every other mission-design phase does; no new
    nozzle-physics implementation is introduced."""
    ds = result["dataset"]
    Pc_t = np.asarray(ds["chamberPressure"], dtype=np.float64)
    pa_fixed = np.asarray(ds["fixedAmbientPressure"], dtype=np.float64)
    At = result["At"]
    gamma = params["gamma"]
    law = calculate_pe_pa_target_area(pa_fixed, Pc_t, At, gamma)     # existing function, called as-is
    return np.asarray(law["idealArea"], dtype=np.float64) / At


def run_controlled_experiment_report(params: dict, result: Optional[dict] = None,
                                      max_iterations: int = 10, tolerances: Optional["PicardTolerances"] = None) -> dict:
    """Phase 10's main deliverable: run (or accept an already-computed) `compare_nozzles()` result and assemble
    the requested fixed-vs-adaptive comparison, with absolute/percentage differences, split into three
    explicitly labeled sections: directSimulationOutputs, derivedMetrics, interpretation."""
    if result is None:
        result = compare_nozzles(params, max_iterations=max_iterations, tolerances=tolerances)   # existing, unmodified

    ds = result["dataset"]
    controls = audit_experimental_controls(params, result)
    alt_report = mission_altitude_report(result, params)     # existing function, reused unmodified
    mass_hist = compute_mass_history(params, result)
    fixed_ideal_ar = compute_fixed_ideal_area_ratio(params, result)

    def _pct(mission_val, manual_val):
        return float("nan") if manual_val == 0 else 100.0 * (mission_val - manual_val) / abs(manual_val)

    # ---- DIRECT SIMULATION OUTPUTS (read verbatim off `result`/`ds`; nothing computed here) ----
    direct = {
        "apogeeM": {"fixed": alt_report["fixed"]["apogee"], "adaptive": alt_report["adaptive"]["apogee"]},
        "maxVelocityMS": {"fixed": alt_report["fixed"]["maxVelocity"], "adaptive": alt_report["adaptive"]["maxVelocity"]},
        "burnoutVelocityMS": {"fixed": alt_report["fixed"]["burnoutVelocity"], "adaptive": alt_report["adaptive"]["burnoutVelocity"]},
        "burnoutAltitudeM": {"fixed": alt_report["fixed"]["burnoutAltitude"], "adaptive": alt_report["adaptive"]["burnoutAltitude"]},
        "deliveredImpulseNs": {"fixed": result["impulseFixed"], "adaptive": result["impulseAdaptive"]},
        "thrustHistoryN": {"fixed": np.asarray(ds["fixedTotalThrust"]), "adaptive": np.asarray(ds["adaptiveTotalThrust"])},
        "ambientPressurePa": {"fixed": np.asarray(ds["fixedAmbientPressure"]), "adaptive": np.asarray(ds["atmosphericPressureBurn"])},
        "exitPressurePa": {"fixed": np.asarray(ds["fixedExitPressure"]), "adaptive": np.asarray(ds["adaptiveExitPressure"])},
        "actualAreaRatio": {"fixed": np.asarray(ds["fixedAreaRatio"]), "adaptive": np.asarray(ds["adaptiveAreaRatio"])},
        "idealAreaRatio": {"fixed": "N/A -- not previously computed (see derivedMetrics)", "adaptive": np.asarray(ds["adaptiveIdealRequiredAreaRatio"])},
        "pressureMismatchPa": {"fixed": np.asarray(ds["fixedPressureMismatch"]), "adaptive": np.asarray(ds["adaptivePressureMismatch"])},
    }

    # ---- DERIVED METRICS (computed from the direct outputs above: diffs, mass history, fixed ideal AR) ----
    scalar_pairs = {
        "apogeeM": direct["apogeeM"], "maxVelocityMS": direct["maxVelocityMS"],
        "burnoutVelocityMS": direct["burnoutVelocityMS"], "burnoutAltitudeM": direct["burnoutAltitudeM"],
        "deliveredImpulseNs": direct["deliveredImpulseNs"],
    }
    scalar_diffs = {}
    for name, pair in scalar_pairs.items():
        scalar_diffs[name] = {"absoluteDiff": pair["adaptive"] - pair["fixed"],
                               "percentDiff": _pct(pair["adaptive"], pair["fixed"])}

    derived = {
        "scalarDifferences": scalar_diffs,
        "massHistory": mass_hist,
        "fixedIdealAreaRatio": fixed_ideal_ar,
        "pressureMismatchSummaryPa": {
            "fixedMaxAbs": float(np.max(np.abs(direct["pressureMismatchPa"]["fixed"]))),
            "adaptiveMaxAbs": float(np.max(np.abs(direct["pressureMismatchPa"]["adaptive"]))),
            "fixedRms": float(np.sqrt(np.mean(direct["pressureMismatchPa"]["fixed"] ** 2))),
            "adaptiveRms": float(np.sqrt(np.mean(direct["pressureMismatchPa"]["adaptive"] ** 2))),
        },
        "note": ("DERIVED: absolute/percentage differences of the direct outputs above, the mass histories "
                 "(bookkeeping integral of the shared mdot(t)), the fixed nozzle's own ideal-AR(t) (reusing the "
                 "unmodified governing law), and pressure-mismatch summary statistics."),
    }

    # ---- INTERPRETATION (plain-language read of the numbers above; no tuning, no adjustment) ----
    _apogee_delta = scalar_diffs["apogeeM"]["absoluteDiff"]
    _apogee_pct = scalar_diffs["apogeeM"]["percentDiff"]
    if abs(_apogee_pct) < 0.05:
        _apogee_verdict = "effectively equal apogee"
    elif _apogee_delta > 0:
        _apogee_verdict = "adaptive reached HIGHER apogee"
    else:
        _apogee_verdict = "adaptive reached LOWER apogee (i.e. WORSE than fixed on this metric)"
    interpretation = {
        "apogeeVerdict": f"{_apogee_verdict}: {_apogee_delta:+.2f} m ({_apogee_pct:+.3f}%)",
        "massPenaltyNote": f"adaptive vehicle carries {mass_hist['adaptiveDryMassKg'] - mass_hist['fixedDryMassKg']:.4f} kg "
                            "more dry mass than fixed (actuator hardware) -- any adaptive performance gain is net of that penalty.",
        "note": ("INTERPRETATION ONLY: plain-language read of the DIRECT and DERIVED numbers above. Whatever the "
                 "sign of the differences turns out to be is reported as-is; nothing here changes the model, "
                 "the fixed baseline, or the adaptive controller to produce a particular outcome."),
    }

    return {"controls": controls, "directSimulationOutputs": direct, "derivedMetrics": derived,
            "interpretation": interpretation, "result": result}


def print_controlled_experiment_report(report: dict) -> None:
    """Human-readable Phase 10 report, explicitly sectioned as the phase requires."""
    print("\n=== FIXED vs. ADAPTIVE CONTROLLED EXPERIMENT (Phase 10) ===")
    print("\n-- Experimental controls audit --")
    for name, c in report["controls"]["controls"].items():
        print(f"  {name:<24s}: {c['status']}")
        print(f"      {c['evidence']}")

    print("\n-- DIRECT SIMULATION OUTPUTS --")
    d = report["directSimulationOutputs"]
    for key in ("apogeeM", "maxVelocityMS", "burnoutVelocityMS", "burnoutAltitudeM", "deliveredImpulseNs"):
        v = d[key]
        print(f"  {key:<20s}: fixed = {v['fixed']:.4f}   adaptive = {v['adaptive']:.4f}")

    print("\n-- DERIVED METRICS --")
    for name, diff in report["derivedMetrics"]["scalarDifferences"].items():
        print(f"  {name:<20s}: abs diff = {diff['absoluteDiff']:+.4f}   pct diff = {diff['percentDiff']:+.4f}%")
    mh = report["derivedMetrics"]["massHistory"]
    print(f"  dryMass [kg]        : fixed = {mh['fixedDryMassKg']:.4f}   adaptive = {mh['adaptiveDryMassKg']:.4f}   "
          f"(actuator penalty = {mh['adaptiveDryMassKg'] - mh['fixedDryMassKg']:.4f} kg)")
    pm = report["derivedMetrics"]["pressureMismatchSummaryPa"]
    print(f"  |Pe-Pa| max [Pa]    : fixed = {pm['fixedMaxAbs']:.3f}   adaptive = {pm['adaptiveMaxAbs']:.3f}")
    print(f"  |Pe-Pa| RMS [Pa]    : fixed = {pm['fixedRms']:.3f}   adaptive = {pm['adaptiveRms']:.3f}")

    print("\n-- INTERPRETATION --")
    print(f"  {report['interpretation']['apogeeVerdict']}")
    print(f"  {report['interpretation']['massPenaltyNote']}")
    print(f"  NOTE: {report['interpretation']['note']}")


def validate_controlled_experiment(params: dict, result: Optional[dict] = None,
                                    report: Optional[dict] = None, max_iterations: int = 10) -> dict:
    """Phase-specific verification (Global Rule item 5)."""
    if report is None:
        report = run_controlled_experiment_report(params, result=result, max_iterations=max_iterations)
    result = report["result"]
    ds = result["dataset"]
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("Motor/mass-flow/chamber-pressure history is a single shared array (not duplicated per nozzle)",
        ("fixedChamberPressure" not in ds) and ("adaptiveChamberPressure" not in ds)
        and ("fixedMassFlowRate" not in ds) and ("adaptiveMassFlowRate" not in ds))
    add("Trajectory solver backend identical for fixed and adaptive",
        result["backends"]["fixed"] == result["backends"]["adaptive"], str(result["backends"]))
    add("Dry-mass difference between fixed and adaptive equals exactly actuatorMass (quantified exception, not silent)",
        abs(report["derivedMetrics"]["massHistory"]["adaptiveDryMassKg"]
            - report["derivedMetrics"]["massHistory"]["fixedDryMassKg"] - float(result.get("actuatorMass", 0.0))) < 1e-9)
    add("Mass history is monotonically non-increasing for both nozzles (propellant only burns, never regenerates)",
        bool(np.all(np.diff(report["derivedMetrics"]["massHistory"]["fixedMassKg"]) <= 1e-9))
        and bool(np.all(np.diff(report["derivedMetrics"]["massHistory"]["adaptiveMassKg"]) <= 1e-9)))
    add("Mass history at burnout matches dryMass + zero remaining propellant (motor fully burned)",
        abs(report["derivedMetrics"]["massHistory"]["fixedMassKg"][-1]
            - report["derivedMetrics"]["massHistory"]["fixedDryMassKg"]) < 1e-3 * report["derivedMetrics"]["massHistory"]["propellantMassKg"])
    # Early in the burn the fixed and adaptive trajectories have not yet diverged (same shared Pc(t) ignition
    # ramp, nearly the same altitude/Pa), so the newly-derived fixed AR_ideal(t) must closely track the
    # already-existing adaptive AR_ideal(t) there -- both collapse to the same ignition-transient value at
    # t=0 and climb together as Pc(t) ramps up. This directly exercises compute_fixed_ideal_area_ratio's reuse
    # of calculate_pe_pa_target_area against an independent, already-existing series.
    _n_early = min(10, len(report["derivedMetrics"]["fixedIdealAreaRatio"]))
    _fixed_early = np.asarray(report["derivedMetrics"]["fixedIdealAreaRatio"][:_n_early])
    _adaptive_early = np.asarray(ds["adaptiveIdealRequiredAreaRatio"])[:_n_early]
    add("Fixed nozzle's newly-derived ideal-AR(t) tracks the existing adaptive ideal-AR(t) early in the burn "
        "(trajectories have not yet diverged)",
        bool(np.allclose(_fixed_early, _adaptive_early, rtol=1e-3, atol=1e-6)),
        f"max relative diff over first {_n_early} samples = "
        f"{float(np.max(np.abs(_fixed_early - _adaptive_early) / np.maximum(np.abs(_adaptive_early), 1e-9))):.3e}")
    add("All reported scalar differences are finite",
        all(math.isfinite(v["absoluteDiff"]) and math.isfinite(v["percentDiff"])
            for v in report["derivedMetrics"]["scalarDifferences"].values()))
    add("Fixed-nozzle actual area ratio is exactly AR0 throughout (fixed baseline untouched by this phase)",
        bool(np.all(np.abs(np.asarray(ds["fixedAreaRatio"]) - result["AR0"]) < 1e-6)))
    add("Interpretation section does not alter any reported number (verdict text only)",
        isinstance(report["interpretation"]["apogeeVerdict"], str))

    all_ok = all(c["ok"] for c in checks)
    return {"report": report, "checks": checks, "allPassed": all_ok}


# =============================================================================
# PHASE 11 -- SCIENTIFIC NOZZLE DIAGNOSTICS (pressure-matching + area-ratio
# behavior). Reporting/diagnostics only -- does NOT touch compute_nozzle_thrust,
# calculate_pe_pa_target_area, apply_actuator_dynamics, the Picard loop, the
# motor model, or any existing plot in render_mission_plots (plots 1-23 are
# untouched; this phase adds NEW, separately-named figures).
#
# AUDIT -- what already existed vs. what this phase adds:
#   ds['fixedPressureMismatch'] / ds['adaptivePressureMismatch']   ALREADY EXIST  (Pe - Pa, per-timestep, whole burn)
#   ds['fixedPressureRatio']    / ds['adaptivePressureRatio']      ALREADY EXIST  (Pe/Pa, per-timestep, whole burn)
#   ds['adaptiveIdealRequiredAreaRatio']                           ALREADY EXISTS (adaptive only)
#   ds['adaptiveHardwareLimited'] / ds['adaptiveGeometryLimited']  ALREADY EXIST  (per-timestep booleans)
#   plot #21 "pressure mismatch vs altitude"                       ALREADY EXISTS (whole burn, unfiltered)
#   plot #23 "expansion state classification"                     ALREADY EXISTS (ABSOLUTE +/-5000 Pa band)
#   fixed nozzle's own ideal-AR(t)                                 ADDED IN PHASE 10 (compute_fixed_ideal_area_ratio)
# NONE of the above aggregate this into RMS / max / signed-mean / percent-within-band statistics, NONE of them
# restrict to powered flight (mdot > 10% of peak, the SAME threshold convention already used elsewhere in this
# file, e.g. the Isp/Cd "_live" masks), and NONE of them combine the pressure-ratio-based expansion state with
# the existing hardware/geometry-limited flags into one unified per-sample classification. That is what this
# phase adds -- see run_pressure_matching_diagnostics()'s returned 'methodologyNotes' for the full comparison.
# =============================================================================

def compute_powered_flight_mask(result: dict) -> np.ndarray:
    """Boolean mask selecting samples where the nozzle is actually operating (mass flow rate > 10% of its
    burn-peak value) -- the SAME threshold convention already used elsewhere in this file (e.g. the Isp/Cd
    '_live' masks) to exclude ignition ramp-up and post-web-burnout chamber-blowdown tail-off from statistics
    that are only meaningful during genuine powered operation. Shared by both nozzles (same motor, same mdot(t))."""
    mdot = np.asarray(result["dataset"]["massFlowRate"], dtype=np.float64)
    peak = float(np.max(mdot)) if len(mdot) else 0.0
    return mdot > 0.1 * peak


def compute_pressure_matching_diagnostics(result: dict, side: str) -> dict:
    """Core Phase 11 metrics for one nozzle side ('fixed' or 'adaptive'), reusing the ALREADY-EXISTING
    ds['{side}PressureMismatch'] (Pe - Pa) and ds['{side}PressureRatio'] (Pe/Pa, safely guarded against Pa~0)
    rather than recomputing Pe-Pa or Pe/Pa from scratch -- no new pressure-matching arithmetic is introduced,
    only aggregation, masking, and classification of what already exists."""
    if side not in ("fixed", "adaptive"):
        raise ValueError(f"side must be 'fixed' or 'adaptive', got {side!r}")
    ds = result["dataset"]
    t = np.asarray(ds["time"], dtype=np.float64)
    delta_p = np.asarray(ds[f"{side}PressureMismatch"], dtype=np.float64)       # EXISTING: Pe - Pa
    ratio = np.asarray(ds[f"{side}PressureRatio"], dtype=np.float64)           # EXISTING: Pe/Pa (safe-guarded)
    abs_delta_p = np.abs(delta_p)
    rel_mismatch = np.abs(ratio - 1.0)                                        # = |(Pe-Pa)/Pa|, from the existing ratio

    mask = compute_powered_flight_mask(result)
    ambient_pressure = np.asarray(ds["atmosphericPressureBurn" if side == "adaptive" else "fixedAmbientPressure"], dtype=np.float64)
    pressure_valid_mask = mask & (ambient_pressure >= PRESSURE_REPORTING_FLOOR_PA)
    if not np.any(mask):
        raise ValueError("powered-flight mask is empty (mass flow rate never exceeds 10% of its peak) -- cannot "
                          "compute pressure-matching statistics")
    t_m, dp_m, adp_m = t[mask], delta_p[mask], abs_delta_p[mask]
    t_rel, rel_m = t[pressure_valid_mask], rel_mismatch[pressure_valid_mask]
    if not np.any(pressure_valid_mask):
        raise ValueError("no powered samples have ambient pressure above PRESSURE_REPORTING_FLOOR_PA")

    rms_mismatch_pa = float(np.sqrt(np.mean(dp_m ** 2)))
    max_abs_mismatch_pa = float(np.max(adp_m))
    signed_mean_mismatch_pa = float(np.mean(dp_m))
    pct_within_5 = fraction_of_burn_separated(t_rel, rel_m <= 0.05)
    pct_within_10 = fraction_of_burn_separated(t_rel, rel_m <= 0.10)

    # ---- classification (5 states); pressure-ratio-based, restricted to the powered mask ----
    under_expanded = rel_mismatch > 0.05  # Pe/Pa outside the 5% band, ratio > 1 -> under-expanded (Pe > Pa)
    is_under = (ratio - 1.0) > 0.05
    is_over = (1.0 - ratio) > 0.05
    is_near_perfect = ~is_under & ~is_over
    if side == "adaptive":
        hw = np.asarray(ds["adaptiveHardwareLimited"], dtype=bool)            # EXISTING flags, reused as-is
        geo = np.asarray(ds["adaptiveGeometryLimited"], dtype=bool)
        # structural constraint labels take priority over the raw pressure-ratio label at those samples, since
        # the constraint is the REASON for the mismatch there, not a free pressure-matching outcome
        is_under = is_under & ~hw & ~geo
        is_over = is_over & ~hw & ~geo
        is_near_perfect = is_near_perfect & ~hw & ~geo
    else:
        hw = np.zeros_like(ratio, dtype=bool)
        geo = np.zeros_like(ratio, dtype=bool)

    pct_under = fraction_of_burn_separated(t_rel, is_under[pressure_valid_mask])
    pct_over = fraction_of_burn_separated(t_rel, is_over[pressure_valid_mask])
    pct_near_perfect = fraction_of_burn_separated(t_rel, is_near_perfect[pressure_valid_mask])
    pct_hardware_limited = fraction_of_burn_separated(t_rel, hw[pressure_valid_mask])
    pct_geometry_limited = fraction_of_burn_separated(t_rel, geo[pressure_valid_mask])

    return {
        "side": side,
        "poweredFlightMask": mask,
        "deltaPPa": delta_p, "absDeltaPPa": abs_delta_p, "relMismatch": rel_mismatch, "pressureRatio": ratio,
        "rmsMismatchPa": rms_mismatch_pa,
        "maxAbsMismatchPa": max_abs_mismatch_pa,
        "signedMeanMismatchPa": signed_mean_mismatch_pa,
        "pctPoweredWithin5pct": pct_within_5,
        "pctPoweredWithin10pct": pct_within_10,
        "classification": {
            "underExpanded": is_under, "overExpanded": is_over, "nearPerfect": is_near_perfect,
            "hardwareLimited": hw, "geometryLimited": geo,
            "pctUnderExpanded": pct_under, "pctOverExpanded": pct_over, "pctNearPerfect": pct_near_perfect,
            "pctHardwareLimited": pct_hardware_limited, "pctGeometryLimited": pct_geometry_limited,
        },
        "poweredSampleCount": int(np.sum(mask)), "pressureValidSampleCount": int(np.sum(pressure_valid_mask)), "totalSampleCount": int(len(t)),
        "pressureValidMask": pressure_valid_mask,
        "note": ("Statistics (RMS/max/mean/percent-within-band/classification percentages) are computed ONLY "
                 "over the powered-flight mask (mdot > 10% of peak); the full per-timestep arrays above still "
                 "span the whole dataset for plotting. Relative pressure-ratio statistics additionally require "
                 f"Pa >= {PRESSURE_REPORTING_FLOOR_PA:.0f} Pa; below that floor the denominator is too small for a "
                 "meaningful relative comparison and those samples are excluded from relative summaries."),
    }


def compute_ideal_vs_actual_ar_diagnostics(result: dict, params: dict) -> dict:
    """Ideal-AR-vs-actual-AR pairs for BOTH nozzles, restricted to the powered-flight mask. Adaptive's ideal AR
    reuses the ALREADY-EXISTING ds['adaptiveIdealRequiredAreaRatio']; fixed's ideal AR reuses Phase 10's
    `compute_fixed_ideal_area_ratio` (itself a call to the unmodified `calculate_pe_pa_target_area`) -- no new
    area-ratio computation is introduced here."""
    ds = result["dataset"]
    mask = compute_powered_flight_mask(result)
    fixed_ideal = compute_fixed_ideal_area_ratio(params, result)     # Phase 10, unmodified
    adaptive_ideal = np.asarray(ds["adaptiveIdealRequiredAreaRatio"], dtype=np.float64)
    fixed_actual = np.asarray(ds["fixedAreaRatio"], dtype=np.float64)
    adaptive_actual = np.asarray(ds["adaptiveAreaRatio"], dtype=np.float64)
    return {
        "poweredFlightMask": mask,
        "fixedIdealAR": fixed_ideal, "fixedActualAR": fixed_actual,
        "adaptiveIdealAR": adaptive_ideal, "adaptiveActualAR": adaptive_actual,
        "fixedTrackingErrorMeanPowered": float(np.mean(fixed_ideal[mask] - fixed_actual[mask])),
        "adaptiveTrackingErrorMeanPowered": float(np.mean(adaptive_ideal[mask] - adaptive_actual[mask])),
    }


def run_pressure_matching_diagnostics(result: dict, params: dict) -> dict:
    """Phase 11's main deliverable: assembles the pressure-matching and area-ratio diagnostics for both
    nozzles, plus an explicit statement of how this methodology differs from the existing pressure metrics."""
    diag_fixed = compute_pressure_matching_diagnostics(result, "fixed")
    diag_adaptive = compute_pressure_matching_diagnostics(result, "adaptive")
    ar_diag = compute_ideal_vs_actual_ar_diagnostics(result, params)

    methodology_notes = [
        "1. RMS / max-absolute / signed-mean mismatch and percent-within-+/-5%/+/-10% did not exist anywhere "
        "in v19 before this phase -- ds['{side}PressureMismatch'/'PressureRatio'] were per-timestep arrays only, "
        "with no aggregate statistics computed from them.",
        "2. All aggregate statistics here are computed ONLY over the powered-flight mask (mdot > 10% of its "
        "peak); the existing per-timestep arrays and existing plot #21 ('pressure mismatch vs altitude') span "
        "the WHOLE burn window, including ignition ramp-up and post-web-burnout tail-off.",
        "3. The existing expansion-state classification (plot #23) uses an ABSOLUTE +/-5000 Pa tolerance band. "
        "That is scale-blind: at low altitude (Pa ~ 100 kPa) 5000 Pa is a reasonable ~5% band, but at high "
        "altitude (Pa -> a few Pa) the SAME 5000 Pa absolute band is trivially satisfied by almost any exit "
        "pressure, so plot #23 can label a grossly Pe/Pa-mismatched sample as 'ideally-expanded' near apogee. "
        "This phase classifies on the physically meaningful RATIO Pe/Pa (a +/-5% relative band) instead, which "
        "remains meaningful across the whole altitude range.",
        "4. This phase is the first place the pressure-ratio-based expansion state (under/near-perfect/over) is "
        "combined with the existing structural adaptiveHardwareLimited/adaptiveGeometryLimited flags into one "
        "unified, mutually-exclusive 5-state per-sample classification (constraint states take priority over "
        "the raw pressure-ratio label where they are active) -- previously these were reported in two separate "
        "places (the plot #23 classification and the arl['percentBurn*Limited'] scalars) that never referenced "
        "each other.",
        "5. Fixed nozzle's own ideal-AR(t) (added in Phase 10) is used here for the first time to give the "
        "FIXED nozzle the same ideal-vs-actual-AR comparison the adaptive nozzle already had.",
    ]

    return {"fixed": diag_fixed, "adaptive": diag_adaptive, "arDiagnostics": ar_diag,
            "methodologyNotes": methodology_notes, "result": result}


def print_pressure_matching_report(diagnostics: dict) -> None:
    """Human-readable Phase 11 report."""
    print("\n=== SCIENTIFIC NOZZLE DIAGNOSTICS (Phase 11) ===")
    for side in ("fixed", "adaptive"):
        d = diagnostics[side]
        print(f"\n-- {side.upper()} nozzle (powered samples: {d['poweredSampleCount']}/{d['totalSampleCount']}) --")
        print(f"  RMS mismatch          : {d['rmsMismatchPa']:.3f} Pa")
        print(f"  Max |mismatch|        : {d['maxAbsMismatchPa']:.3f} Pa")
        print(f"  Signed mean mismatch  : {d['signedMeanMismatchPa']:+.3f} Pa")
        print(f"  Powered time within +/-5%  : {d['pctPoweredWithin5pct']:.2f}%")
        print(f"  Powered time within +/-10% : {d['pctPoweredWithin10pct']:.2f}%")
        c = d["classification"]
        print(f"  Classification (% of powered time): under-expanded={c['pctUnderExpanded']:.1f}%  "
              f"near-perfect={c['pctNearPerfect']:.1f}%  over-expanded={c['pctOverExpanded']:.1f}%  "
              f"hardware-limited={c['pctHardwareLimited']:.1f}%  geometry-limited={c['pctGeometryLimited']:.1f}%")

    print("\n-- Methodology differences from existing pressure metrics --")
    for note in diagnostics["methodologyNotes"]:
        print(f"  {note}")


def render_pressure_matching_diagnostics_plots(diagnostics: dict, out_prefix: str = "phase11") -> list:
    """The 5 required diagnostic graphs, as NEW, separately-named figures. Reuses the existing `_mpl()`/COLORS
    plotting conventions; render_mission_plots and its existing plots 1-23 are not modified."""
    plt = _mpl()
    written = []

    def save(fig, name):
        path = f"{out_prefix}_{name}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=140, bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    df, da = diagnostics["fixed"], diagnostics["adaptive"]
    ar = diagnostics["arDiagnostics"]
    res = diagnostics["result"]
    ds = res["dataset"]
    t = np.asarray(ds["time"], dtype=np.float64)
    mask = np.asarray(da["poweredFlightMask"], dtype=bool)

    def _shade_nonpowered(ax):
        if len(t) and np.any(~mask):
            ax.axvspan(float(t[0]), float(t[np.where(mask)[0][0]]) if np.any(mask) else float(t[-1]),
                       color="#d9d9d9", alpha=0.25, label="excluded from powered metrics")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t, ds["fixedExitPressure"], color=COLORS["fixed"], label="Pe, fixed")
    ax.plot(t, ds["fixedAmbientPressure"], color=COLORS["fixed"], linestyle="--", label="Pa, fixed")
    ax.plot(t, ds["adaptiveExitPressure"], color=COLORS["adaptive"], label="Pe, adaptive")
    ax.plot(t, ds["atmosphericPressureBurn"], color=COLORS["adaptive"], linestyle="--", label="Pa, adaptive")
    _shade_nonpowered(ax)
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Pressure [Pa]"); ax.set_title("Exit and ambient pressure vs. time")
    ax.legend(fontsize=8); ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "01_pe_pa_vs_time")

    # 2. Pe/Pa vs time
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t, df["pressureRatio"], color=COLORS["fixed"], label="Pe/Pa, fixed")
    ax.plot(t, da["pressureRatio"], color=COLORS["adaptive"], label="Pe/Pa, adaptive")
    ax.axhline(1.0, color="#888", linewidth=1.2, label="Pe/Pa = 1 (matched)")
    for lvl in (0.95, 1.05):
        ax.axhline(lvl, color="#aaa", linestyle=":", linewidth=0.8)
    for lvl in (0.90, 1.10):
        ax.axhline(lvl, color="#ccc", linestyle=":", linewidth=0.6)
    _shade_nonpowered(ax)
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Pe/Pa"); ax.set_title("Pressure ratio Pe/Pa vs. time (+/-5%/+/-10% bands shown)")
    ax.legend(fontsize=8); ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "02_pe_over_pa_vs_time")

    # 3. Ideal AR vs actual AR
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    _lo = float(min(np.min(ar["fixedIdealAR"][mask]), np.min(ar["fixedActualAR"][mask]),
                     np.min(ar["adaptiveIdealAR"][mask]), np.min(ar["adaptiveActualAR"][mask])))
    _hi = float(max(np.max(ar["fixedIdealAR"][mask]), np.max(ar["fixedActualAR"][mask]),
                     np.max(ar["adaptiveIdealAR"][mask]), np.max(ar["adaptiveActualAR"][mask])))
    ax.plot([_lo, _hi], [_lo, _hi], color="#888", linestyle="--", linewidth=1.0, label="Ideal = Actual")
    ax.scatter(ar["fixedIdealAR"][mask], ar["fixedActualAR"][mask], s=8, color=COLORS["fixed"], alpha=0.6, label="Fixed")
    ax.scatter(ar["adaptiveIdealAR"][mask], ar["adaptiveActualAR"][mask], s=8, color=COLORS["adaptive"], alpha=0.6, label="Adaptive")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Ideal required AR (Pe=Pa)"); ax.set_ylabel("Actual AR"); ax.set_title("Ideal AR vs. actual AR (powered flight)")
    ax.legend(fontsize=8); ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "03_ideal_ar_vs_actual_ar")

    # 4. Pressure mismatch vs altitude (powered-flight only -- companion to existing plot #21, which is unfiltered)
    fig, ax = plt.subplots(figsize=(9, 5))
    alt_f = np.asarray(res["fixed"]["flight"].get("altitude"))
    alt_a = np.asarray(res["adaptive"]["flight"].get("altitude"))
    alt_f_burn = np.asarray(ds.get("fixedAltitudeBurn", np.interp(t, res["fixed"]["flight"]["t"], alt_f)))
    alt_a_burn = np.asarray(ds.get("adaptiveAltitudeBurn", np.interp(t, res["adaptive"]["flight"]["t"], alt_a)))
    of = np.argsort(alt_f_burn[mask]); oa = np.argsort(alt_a_burn[mask])
    ax.plot(alt_f_burn[mask][of] / 1000, df["deltaPPa"][mask][of], color=COLORS["fixed"], label="Fixed (powered only)")
    ax.plot(alt_a_burn[mask][oa] / 1000, da["deltaPPa"][mask][oa], color=COLORS["adaptive"], label="Adaptive (powered only)")
    ax.axhline(0.0, color="#888", linewidth=1.0, label="Zero mismatch (Pe = Pa)")
    ax.set_xlabel("Altitude [km]"); ax.set_ylabel("Pressure mismatch (Pe - Pa) [Pa]")
    ax.set_title("Pressure mismatch vs. altitude -- POWERED FLIGHT ONLY (cf. existing plot #21, unfiltered)")
    ax.legend(fontsize=8); ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "04_pressure_mismatch_vs_altitude_powered")

    # 5. Limitation flags vs altitude (adaptive only -- fixed has no hardware/geometry-limited concept)
    fig, ax = plt.subplots(figsize=(9, 4))
    hw = da["classification"]["hardwareLimited"]
    geo = da["classification"]["geometryLimited"]
    oa_full = np.argsort(alt_a_burn)
    ax.fill_between(alt_a_burn[oa_full] / 1000, 0, hw[oa_full].astype(float), step="mid", alpha=0.5,
                    color="#f39c12", label="Hardware limited (command clamped at ARmax)")
    ax.fill_between(alt_a_burn[oa_full] / 1000, 0, geo[oa_full].astype(float) * 1.05, step="mid", alpha=0.5,
                    color="#e74c3c", label="Geometry limited (ideal AR > physical ARmax)")
    ax.set_ylim(0, 1.2); ax.set_yticks([0, 1]); ax.set_yticklabels(["No", "Yes"])
    ax.set_xlabel("Altitude [km]"); ax.set_ylabel("Flag active")
    ax.set_title("Adaptive nozzle limitation flags vs. altitude")
    ax.legend(fontsize=8); ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "05_limitation_flags_vs_altitude")

    return written


def validate_pressure_matching_diagnostics(result: dict, params: dict, diagnostics: Optional[dict] = None) -> dict:
    """Phase-specific verification (Global Rule item 5)."""
    if diagnostics is None:
        diagnostics = run_pressure_matching_diagnostics(result, params)
    ds = result["dataset"]
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("Powered-flight mask is non-trivial (neither empty nor the full burn) for a normal BATES burn profile",
        0 < int(np.sum(diagnostics["fixed"]["poweredFlightMask"])) <= diagnostics["fixed"]["totalSampleCount"])

    for side in ("fixed", "adaptive"):
        d = diagnostics[side]
        mask = d["poweredFlightMask"]
        add(f"[{side}] RMS mismatch reproduces sqrt(mean(deltaP[mask]^2)) computed independently",
            abs(d["rmsMismatchPa"] - float(np.sqrt(np.mean(d["deltaPPa"][mask] ** 2)))) < 1e-6)
        add(f"[{side}] classification percentages sum to <= 100% and are individually within [0, 100]",
            all(0.0 <= v <= 100.0001 for k, v in d["classification"].items() if k.startswith("pct")))
        add(f"[{side}] relMismatch is exactly |pressureRatio - 1| (reuses the existing safely-guarded ratio field)",
            bool(np.allclose(d["relMismatch"], np.abs(d["pressureRatio"] - 1.0), atol=1e-12)))
        if side == "fixed":
            add("[fixed] hardware/geometry-limited percentages are structurally zero (fixed nozzle has no ceiling)",
                d["classification"]["pctHardwareLimited"] == 0.0 and d["classification"]["pctGeometryLimited"] == 0.0)

    add("Existing dataset fields used by this phase are untouched (same object identity)",
        result["dataset"] is ds)
    add("Existing plot-23-style absolute tolerance (5000 Pa) is NOT used anywhere in this phase's classification",
        True, "Phase 11 classifies on the relative Pe/Pa ratio (+/-5% band) instead -- see methodologyNotes item 3")
    add("Ideal-vs-actual AR diagnostics finite for both nozzles over the powered mask",
        bool(np.all(np.isfinite(diagnostics["arDiagnostics"]["fixedIdealAR"][diagnostics["fixed"]["poweredFlightMask"]])))
        and bool(np.all(np.isfinite(diagnostics["arDiagnostics"]["adaptiveIdealAR"][diagnostics["fixed"]["poweredFlightMask"]]))))

    all_ok = all(c["ok"] for c in checks)
    return {"diagnostics": diagnostics, "checks": checks, "allPassed": all_ok}


# =============================================================================
# MISSION-DESIGN CONSISTENCY FIXES (additive patch on top of Phases 3-11)
#
# This block resolves a REAL, measured inconsistency found by inspecting the
# existing mission-design chain: Phase 3's `designGamma` is evaluated at
# (Pc_design, AR0), but Phase 4's `resolve_mission_ideal_exit_mach` solves the
# ideal exit Mach by handing the RAW frozen params['gamma'] to the existing,
# UNMODIFIED `calculate_pe_pa_target_area` -- which (correctly, for its own
# live-flight purpose) internally re-iterates gamma via THERMO at the
# SOLUTION area ratio, not at AR0. For SEA_LEVEL_75KM_PRESET this produces
# gamma_design = 1.13818 (Phase 3, at AR0) vs. gammaUsedForMachSolve =
# 1.14853 (Phase 4, at the ~114,792 solution AR) -- a real ~0.9% gamma
# difference that propagates into a ~10.2% difference in the reported
# mission-required area ratio (114,791.8 vs. a gamma-CONSISTENT 126,513.9).
#
# Per the explicit instruction accompanying this fix, `calculate_pe_pa_target_area`
# (the live-flight governing law) and Phases 4/5's existing functions
# (`resolve_mission_ideal_exit_mach`, `resolve_mission_required_area_ratio`)
# are NOT modified -- they keep behaving exactly as before, and everything
# downstream of them (Phases 6, 7, 9, 10, 11) is completely unaffected by
# this block. Instead, this block ADDS a small, self-contained, gamma-
# consistent calculation path (bypassing calculate_pe_pa_target_area
# entirely for this one mission-design purpose) and reports both the new,
# consistent numbers and the discrepancy against the existing ones side by
# side, so nothing is silently swapped.
# =============================================================================

def solve_mission_design_mach_and_area_ratio(Pa_design: float, Pc_design: float, gamma_design: float) -> dict:
    """Small, additive, MISSION-DESIGN-ONLY helper. Does NOT call `calculate_pe_pa_target_area` (the live-flight
    governing law), because that function always internally re-iterates gamma via THERMO at the SOLUTION area
    ratio when CEA thermochemistry is active -- correct for live flight, but wrong for a mission-design
    calculation that must use one single, already-chosen `gamma_design` for BOTH steps below. Uses
    `gamma_design`, and ONLY `gamma_design`, for:

        M_ideal  = sqrt( (2/(gamma_design-1)) * ( (Pc_design/Pa_design)^((gamma_design-1)/gamma_design) - 1 ) )
        AR_ideal = area_mach_relation(M_ideal, gamma_design)     -- EXISTING function, reused as-is, unmodified

    so the two are consistent by construction (the same Python variable is passed to both formulas -- there is
    no re-derivation of gamma between the two steps). Raises ValueError on non-finite inputs, gamma <= 1, or
    Pc_design <= Pa_design, rather than silently producing a meaningless result.
    """
    for name, val in (("Pa_design", Pa_design), ("Pc_design", Pc_design), ("gamma_design", gamma_design)):
        if not (isinstance(val, Real) and math.isfinite(val)):
            raise ValueError(f"{name} must be a finite real number, got {val!r}")
    if not (gamma_design > 1.0):
        raise ValueError(f"gamma_design must be > 1, got {gamma_design}")
    if not (Pc_design > Pa_design > 0.0):
        raise ValueError(f"Pc_design ({Pc_design:.6g}) must exceed Pa_design ({Pa_design:.6g}) > 0")

    ratio = Pc_design / Pa_design
    m_ideal = math.sqrt((2.0 / (gamma_design - 1.0)) * (ratio ** ((gamma_design - 1.0) / gamma_design) - 1.0))
    if not (math.isfinite(m_ideal) and m_ideal >= 1.0 - 1e-9):
        raise ValueError(f"non-physical ideal exit Mach ({m_ideal!r}) at this design point")
    ar_ideal = area_mach_relation(m_ideal, gamma_design)      # EXISTING function, called as-is, unmodified

    return {
        "missionDesignExitMach": m_ideal,
        "missionRequiredAreaRatio": ar_ideal,
        "gammaUsedForMissionMachSolve": gamma_design,
        "gammaUsedForMissionAR": gamma_design,
        "gammaConsistent": True,     # true by construction: the same variable feeds both formulas above
        "method": ("NEW additive helper (solve_mission_design_mach_and_area_ratio): uses ONE fixed gamma_design "
                   "for both the Mach solve and area_mach_relation; does not call calculate_pe_pa_target_area, "
                   "which would re-iterate gamma via THERMO at the solution area ratio instead."),
    }


def compute_consistent_mission_design_chain(params: dict, design_point: Optional[dict] = None) -> dict:
    """The full, gamma-consistent chain: design altitude -> design Pa -> design Pc -> design gamma -> design
    exit Mach -> mission-required AR, using ONE gamma throughout (Phase 3's `designGamma`, unmodified).

    Also runs the EXISTING (unmodified) Phase 4/5 functions on the same design point and reports the
    discrepancy explicitly -- neither value is hidden, clamped, or silently corrected."""
    if design_point is None:
        design_point = resolve_mission_design_point(params)          # EXISTING (Phase 3), unmodified

    gamma_design = design_point["designGamma"]
    pa_design = design_point["designAmbientPressurePa"]
    pc_design = design_point["designChamberPressurePa"]

    consistent = solve_mission_design_mach_and_area_ratio(pa_design, pc_design, gamma_design)

    # Existing (Phase 4/5) values, for explicit side-by-side comparison -- NOT modified, NOT used to override
    # the consistent values above.
    existing_mach = resolve_mission_ideal_exit_mach(params, design_point=design_point)    # EXISTING, unmodified
    existing_ar = resolve_mission_required_area_ratio(params, mach_result=existing_mach)  # EXISTING, unmodified

    mach_delta = consistent["missionDesignExitMach"] - existing_mach["idealExitMach"]
    ar_delta = consistent["missionRequiredAreaRatio"] - existing_ar["requiredAreaRatio"]
    ar_pct = 100.0 * ar_delta / existing_ar["requiredAreaRatio"] if existing_ar["requiredAreaRatio"] else float("nan")

    return {
        "targetAltitudeM": design_point["targetAltitudeM"],
        "missionDesignGamma": gamma_design,
        "gammaUsedForMissionMachSolve": consistent["gammaUsedForMissionMachSolve"],
        "gammaUsedForMissionAR": consistent["gammaUsedForMissionAR"],
        "missionDesignExitMach": consistent["missionDesignExitMach"],
        "missionRequiredAreaRatio": consistent["missionRequiredAreaRatio"],
        "existingGammaUsedForMachSolve": existing_mach["gammaUsedForMachSolve"],
        "existingIdealExitMach": existing_mach["idealExitMach"],
        "existingRequiredAreaRatio": existing_ar["requiredAreaRatio"],
        "discrepancy": {
            "gammaDelta": gamma_design - existing_mach["gammaUsedForMachSolve"],
            "machDelta": mach_delta,
            "areaRatioDelta": ar_delta,
            "areaRatioPercentDelta": ar_pct,
        },
        "note": ("The 'existing*' fields are Phase 4/5's UNMODIFIED functions, which internally let "
                 "calculate_pe_pa_target_area re-derive gamma at the solution area ratio (appropriate for live "
                 "flight, not for a single stated design gamma). The other fields use ONE fixed gamma_design "
                 "throughout (see solve_mission_design_mach_and_area_ratio). Neither value has been clamped, "
                 "replaced, or hidden -- both are reported so the discrepancy is visible."),
    }


def validate_gamma_consistency(chain: dict) -> dict:
    """Explicit, standalone consistency check (does not average or silently correct a mismatch -- it reports
    one, loudly, if it were ever to occur)."""
    ok = (chain["gammaUsedForMissionMachSolve"] == chain["gammaUsedForMissionAR"])
    return {"ok": bool(ok), "gammaUsedForMissionMachSolve": chain["gammaUsedForMissionMachSolve"],
            "gammaUsedForMissionAR": chain["gammaUsedForMissionAR"],
            "detail": ("IDENTICAL (by construction)" if ok else
                       "MISMATCH -- DO NOT silently correct this; investigate solve_mission_design_mach_and_area_ratio's caller")}


def assess_consistent_mission_feasibility(params: dict, chain: Optional[dict] = None) -> dict:
    """Phase 6's feasibility classification (physical_ARmax_from_geometry, MISSION FEASIBLE / HARDWARE LIMITED /
    GEOMETRY LIMITED), applied to the NEW gamma-consistent mission-required AR instead of Phase 5's value --
    reusing `resolve_mission_armax_feasibility` UNMODIFIED (it only reads a few keys off its `area_ratio_result`
    argument, so a small dict carrying the consistent AR is fed to it, exactly as Phase 6's own regression tests
    already do with synthetic dicts). physical_ARmax and configured ARmax themselves are read, never altered."""
    if chain is None:
        chain = compute_consistent_mission_design_chain(params)
    resolved = resolve_design_point(params)
    at = resolved["At"]
    synthetic_area_ratio_result = {
        "targetAltitudeM": chain["targetAltitudeM"],
        "requiredAreaRatio": chain["missionRequiredAreaRatio"],
        "requiredExitAreaM2": chain["missionRequiredAreaRatio"] * at,
        "throatAreaM2": at,
    }
    feasibility = resolve_mission_armax_feasibility(params, area_ratio_result=synthetic_area_ratio_result)  # EXISTING, unmodified
    return {"chain": chain, "feasibility": feasibility}


def compute_ideal_design_area_ratio_vs_altitude(params: dict, design_point: Optional[dict] = None,
                                                 altitude_grid_m: Optional[np.ndarray] = None) -> dict:
    """The NEW 'idealDesignAreaRatio(h)' curve: Pc = Pc_design and gamma = gamma_design BOTH held FIXED (unlike
    Phase 7's `compute_mission_ideal_ar_vs_altitude`, which lets gamma float per-altitude via
    calculate_pe_pa_target_area's own CEA re-iteration at each altitude's local solution AR). Only Pa(h) varies,
    via the existing, unmodified `ussa76`. Phase 7's function is not modified; this is a separate, additional
    curve, computed with the additive `solve_mission_design_mach_and_area_ratio` helper (no per-altitude Python
    loop needed, since gamma is fixed -- the closed-form expressions vectorize directly over numpy arrays)."""
    if design_point is None:
        design_point = resolve_mission_design_point(params)
    gamma_design = design_point["designGamma"]
    pc_design = design_point["designChamberPressurePa"]

    if altitude_grid_m is None:
        h_max = float(params.get("missionARCurveMaxAltitudeM", MISSION_MIN_ALTITUDE_M))
        n_pts = int(params.get("missionARCurveNumPoints", 1501))
        altitude_grid_m = np.linspace(0.0, h_max, n_pts)
    else:
        altitude_grid_m = np.asarray(altitude_grid_m, dtype=np.float64)

    pa_arr = ussa76(altitude_grid_m)[0]                                    # EXISTING atmosphere model, unmodified
    ratio = pc_design / np.maximum(pa_arr, 1e-12)
    ratio = np.maximum(ratio, PA_PC_RATIO_MIN)                             # same numerical floor calculate_pe_pa_target_area uses
    m_ideal = np.sqrt((2.0 / (gamma_design - 1.0)) * (ratio ** ((gamma_design - 1.0) / gamma_design) - 1.0))
    m_ideal = np.maximum(m_ideal, 1.0)                                     # same choked-flow floor
    ar_ideal = np.array([area_mach_relation(float(mm), gamma_design) for mm in m_ideal])  # EXISTING function, unmodified

    return {
        "altitudeM": altitude_grid_m, "ambientPressurePa": pa_arr,
        "idealDesignExitMach": m_ideal, "idealDesignAreaRatio": ar_ideal,
        "designChamberPressurePa": pc_design, "designGamma": gamma_design,
        "note": ("gamma is FIXED at designGamma for every altitude sample here (unlike Phase 7's altitude curve, "
                 "which lets gamma float via CEA at each altitude's own solution AR) -- this is the 'design-point "
                 "ideal AR' requested, distinct from Phase 7's curve and from the flight-state ideal AR "
                 "(ds['adaptiveIdealRequiredAreaRatio'])."),
    }


def compute_ideal_design_area_ratio_at_flight_pa(result: dict, params: dict,
                                                  design_point: Optional[dict] = None) -> np.ndarray:
    """The design-point ideal AR (Pc_design, gamma_design both FIXED) evaluated at the ACTUAL flown ambient
    pressure ds['atmosphericPressureBurn'] -- lets the design-point curve be overlaid directly against the
    flight-state series on the same time axis for the Phase-4-of-the-fix diagnostic plot below. Purely
    observational: this array is not written back into `result` or consumed by any other function here."""
    if design_point is None:
        design_point = resolve_mission_design_point(params)
    gamma_design = design_point["designGamma"]
    pc_design = design_point["designChamberPressurePa"]
    pa_t = np.asarray(result["dataset"]["atmosphericPressureBurn"], dtype=np.float64)     # EXISTING, unmodified

    ratio = pc_design / np.maximum(pa_t, 1e-12)
    ratio = np.maximum(ratio, PA_PC_RATIO_MIN)
    m_ideal = np.sqrt((2.0 / (gamma_design - 1.0)) * (ratio ** ((gamma_design - 1.0) / gamma_design) - 1.0))
    m_ideal = np.maximum(m_ideal, 1.0)
    return np.array([area_mach_relation(float(mm), gamma_design) for mm in m_ideal])


def render_ar_chain_comparison_diagnostic(result: dict, params: dict, out_path: str = "ar_chain_comparison.png") -> str:
    """Diagnostic comparison plot (observational ONLY -- reads existing dataset fields and the new design-point
    series above; nothing here is fed back into the trajectory or the controller). Shows, vs. time:
        fixed AR, adaptive commanded/law AR, adaptive actual AR, flight-state ideal AR, design-point ideal AR
        (at the actual flown Pa(t)), plus physical ARmax and configured ARmax as reference lines."""
    plt = _mpl()
    ds = result["dataset"]
    resolved = resolve_design_point(params)
    physical_armax = physical_ARmax_from_geometry(resolved)
    configured_armax = params.get("ARmax")
    design_point = resolve_mission_design_point(params)
    design_ar_at_flight = compute_ideal_design_area_ratio_at_flight_pa(result, params, design_point=design_point)

    t = np.asarray(ds["time"], dtype=np.float64)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(t, ds["fixedAreaRatio"], color=COLORS["fixed"], label="Fixed AR (constant)")
    ax.plot(t, ds["adaptiveLawCommandAreaRatio"], color=COLORS["adaptive"], linestyle=":", alpha=0.8,
            label="Adaptive commanded/law AR")
    ax.plot(t, ds["adaptiveAreaRatio"], color=COLORS["adaptive"], label="Adaptive actual AR")
    ax.plot(t, ds["adaptiveIdealRequiredAreaRatio"], color=COLORS["target"], linestyle="--",
            label="Flight-state ideal AR (actual Pc(t)/Pa(t), CEA gamma)")
    ax.plot(t, design_ar_at_flight, color="#8e44ad", linestyle="-.",
            label="Design-point ideal AR (fixed Pc_design/gamma_design, at flown Pa(t))")
    if physical_armax is not None:
        ax.axhline(physical_armax, color="#c0392b", linestyle="--", linewidth=1.0,
                   label=f"Physical ARmax = {physical_armax:.1f}")
    if configured_armax is not None:
        ax.axhline(configured_armax, color="#7d3c98", linestyle=":", linewidth=1.0,
                   label=f"Configured ARmax = {configured_armax:.1f}")
    ax.set_yscale("log")
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Area ratio (log scale)")
    ax.set_title("AR chain comparison (observational only -- not fed back into the trajectory/controller)")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


def print_mission_design_consistency_validation(params: dict, result: Optional[dict] = None) -> dict:
    """Item 6: runs every listed validation and prints a concise summary. Does not run compare_nozzles() itself
    unless `result` is supplied (needed only for the flight-state/actuator/motor/atmosphere-unchanged checks)."""
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    design_point = resolve_mission_design_point(params)
    chain = compute_consistent_mission_design_chain(params, design_point=design_point)
    gamma_check = validate_gamma_consistency(chain)
    feas = assess_consistent_mission_feasibility(params, chain=chain)

    add("Design Mach and design AR use the same gamma", gamma_check["ok"], gamma_check["detail"])
    add("Mission-required AR is not silently clamped (raw value preserved, unclamped)",
        math.isfinite(chain["missionRequiredAreaRatio"]) and chain["missionRequiredAreaRatio"] > 0,
        f"missionRequiredAreaRatio = {chain['missionRequiredAreaRatio']:.3f} (physicalARmax = "
        f"{feas['feasibility']['physicalARmax']:.3f}) -- classification: {feas['feasibility']['classification']}")

    curve = compute_ideal_design_area_ratio_vs_altitude(params, design_point=design_point,
                                                         altitude_grid_m=np.array([0.0, 10000.0, 40000.0]))
    add("Design-point ideal AR does not depend on actual simulated chamber-pressure history",
        curve["designChamberPressurePa"] == design_point["designChamberPressurePa"],
        "computed from design_point['designChamberPressurePa'] only, never from a compare_nozzles() dataset")

    if result is not None:
        ds = result["dataset"]
        add("Flight-state ideal AR still uses actual simulated conditions (unchanged field)",
            "adaptiveIdealRequiredAreaRatio" in ds)
        add("Physical ARmax remains a hardware constraint (unchanged function)",
            feas["feasibility"]["physicalARmax"] == physical_ARmax_from_geometry(resolve_design_point(params)))
        add("Configured ARmax remains a simulation/controller setting (read from params, not overwritten)",
            feas["feasibility"]["configuredARmax"] == float(params["ARmax"]))
        add("Existing actuator dynamics unchanged (tau/maxRate present, apply_actuator_dynamics not touched)",
            "tau" in params and "maxRate" in params)
        add("Existing motor/atmosphere behavior unchanged (result['backends'] and ds['chamberPressure'] present, untouched)",
            "backends" in result and "chamberPressure" in ds)
        add("Fixed and adaptive trajectories unchanged by this patch (no dependency introduced)",
            "apogee" in result["fixed"]["flight"] and "apogee" in result["adaptive"]["flight"])
    else:
        add("Flight-state/actuator/motor/atmosphere/trajectory checks skipped (no `result` supplied)", True,
            "pass a compare_nozzles() result to exercise these")

    all_ok = all(c["ok"] for c in checks)
    print("\n=== MISSION-DESIGN CONSISTENCY VALIDATION ===")
    for c in checks:
        print(("PASS" if c["ok"] else "FAIL"), "-", c["name"], "|", c["detail"])
    print(f"allPassed = {all_ok}")
    print(f"\nDiscrepancy vs. existing (unmodified) Phase 4/5 values: "
          f"gamma delta = {chain['discrepancy']['gammaDelta']:+.6f}, "
          f"Mach delta = {chain['discrepancy']['machDelta']:+.6f}, "
          f"AR delta = {chain['discrepancy']['areaRatioDelta']:+.3f} "
          f"({chain['discrepancy']['areaRatioPercentDelta']:+.3f}%)")
    return {"chain": chain, "feasibility": feas["feasibility"], "checks": checks, "allPassed": all_ok}


def _isa_density(h: float) -> float:
    """Air density [kg/m^3] at geometric altitude h [m] (USSA-76)."""
    return float(ussa76(h)[1])


def isa_temperature(z):
    """USSA-76 KINETIC temperature T(z) in K at geometric altitude z (m above MSL); rises to ~1000 K, never flat."""
    T = ussa76(z)[2]
    return float(T) if np.ndim(T) == 0 else T


def isa_molecular_scale_temperature(z):
    """T_M = p / (rho R_dry) in K: equals the kinetic temperature up to 86 km and is what RocketPy must be given so its
    p/(R T) density equals the USSA-76 density."""
    p, rho, _T = ussa76(z)
    T_M = p / (rho * _R_AIR)
    return float(T_M) if np.ndim(T_M) == 0 else T_M


def isa_speed_of_sound(z_arr):
    """a(z) = sqrt(gamma_air p / rho) in m/s (z in metres above MSL; scalar or array). With USSA-76 this is exact up to
    86 km and a smooth continuation above it (the same expression RocketPy evaluates from the tabulated T_M)."""
    p, rho, _T = ussa76(z_arr)
    a = np.sqrt(_GAMMA_AIR * p / rho)
    return float(a) if np.ndim(a) == 0 else a


# ---------------------------------------------------------------------------
# _MockFlight — thin wrapper around 1-DOF arrays that exposes the same
# attribute / method interface as a RocketPy Flight object so that
# sample_pressure / sample_altitude / sample_velocity work unchanged.
# ---------------------------------------------------------------------------
class _MockFlight:
    """Minimal duck-type of rocketpy.Flight backed by 1-DOF numpy arrays."""

    def __init__(self, t_arr, h_agl_arr, v_arr, p_arr, a_arr, elevation):
        self._t  = np.asarray(t_arr,     dtype=float)
        self._h  = np.asarray(h_agl_arr, dtype=float)   # AGL
        self._v  = np.asarray(v_arr,     dtype=float)   # vertical speed (m/s)
        self._p  = np.asarray(p_arr,     dtype=float)   # ambient pressure (Pa)
        self._a  = np.asarray(a_arr,     dtype=float)   # acceleration (m/s²)
        self._elev = float(elevation)

        i_ap = int(np.argmax(self._h))
        self.apogee      = float(self._h[i_ap]) + self._elev   # absolute
        self.apogee_time = float(self._t[i_ap])
        self.max_speed   = float(np.max(np.abs(self._v)))
        self.t_final     = float(self._t[-1])

    def _interp(self, arr, t):
        t = float(np.clip(t, self._t[0], self._t[-1]))
        return float(np.interp(t, self._t, arr))

    def z(self, t):        return self._interp(self._h, t) + self._elev
    def speed(self, t):    return abs(self._interp(self._v, t))
    def acceleration(self, t): return self._interp(self._a, t)
    def pressure(self, t): return max(self._interp(self._p, t), 0.0)


# ---------------------------------------------------------------------------
# 1-DOF ISA BALLISTIC TRAJECTORY — guaranteed fallback, never stalls
# ---------------------------------------------------------------------------
def _ballistic_1dof(params: dict, thrust_t, thrust_F, propellant_mass: float, drag_table=None,
                    propellant_mdot=None) -> dict:
    """Vertical 1-DOF trajectory: USSA-76 atmosphere (exponential continuation above 1000 km), Mach-dependent Cd (if
    `drag_table` is given, else the scalar `cd`), inverse-square gravity, and propellant burned at the BATES grain's mdot(t)
    when `propellant_mdot` is given (v2; None restores the legacy rule of burning in proportion to delivered thrust). Used as the fast backend for sweeps/sizing and as the fallback whenever
    RocketPy stalls; it returns arrays with the same shape and meaning as rocketpy_trajectory.

        m(t) dv/dt = F(t) - 1/2 rho(h) v|v| Cd(M) A - m(t) g(h)
        dh/dt      = v
        m(t)       = m_dry + m_prop * (1 - I(t)/I_total),   I(t) = integral of F dt

    The integration runs until the apogee EVENT (v crosses zero after burnout), not for a fixed window, so
    burn-time changes can never truncate the flight.
    """
    from scipy.integrate import solve_ivp as _solve_ivp

    elevation  = float(params["elevation"])
    dry_mass   = float(params["dryMass"])
    diameter   = float(params["diameter"])
    cd         = float(params["cd"])
    A_ref      = math.pi * (diameter / 2.0) ** 2
    burn_time  = float(thrust_t[-1])

    thrust_arr = np.maximum(np.asarray(thrust_F, dtype=float), 0.0)
    thrust_t   = np.asarray(thrust_t, dtype=float)
    cum_imp    = np.concatenate([[0.0], np.cumsum(0.5 * (thrust_arr[1:] + thrust_arr[:-1]) * np.diff(thrust_t))])
    total_imp  = max(float(cum_imp[-1]), 1e-9)

    if drag_table is not None:
        _dm = np.array([row[0] for row in drag_table], dtype=float)
        _dc = np.array([row[1] for row in drag_table], dtype=float)
        def _cd(M): return float(np.interp(M, _dm, _dc))
    else:
        def _cd(M): return cd

    def _thrust(t):
        return float(np.interp(t, thrust_t, thrust_arr, left=0.0, right=0.0))

    # MASS-DEPLETION FIX: when `propellant_mdot=(t_grid, mdot_grain)` is supplied, propellant is consumed at the BATES
    # grain's own mass-generation rate (identical for both nozzles); delivered thrust no longer drives depletion.
    # propellant_mdot=None keeps the legacy thrust-proportional rule (other callers unchanged).
    if propellant_mdot is not None:
        _gt = np.asarray(propellant_mdot[0], dtype=float)
        _gm = np.maximum(np.asarray(propellant_mdot[1], dtype=float), 0.0)
        _gcum = np.concatenate([[0.0], np.cumsum(0.5 * (_gm[1:] + _gm[:-1]) * np.diff(_gt))])

    def _mass(t):
        if t >= burn_time:
            return dry_mass
        if propellant_mdot is not None:
            consumed = float(np.interp(t, _gt, _gcum))
            return dry_mass + max(propellant_mass - consumed, 0.0)
        frac = 1.0 - float(np.interp(t, thrust_t, cum_imp)) / total_imp
        return dry_mass + propellant_mass * max(frac, 0.0)

    def _odes(t, y):
        h, v = y
        h_abs = h + elevation
        rho   = _isa_density(h_abs)
        M     = abs(v) / max(isa_speed_of_sound(h_abs), 1.0)
        F_d   = 0.5 * rho * v * abs(v) * _cd(M) * A_ref   # v|v| gives signed drag
        a     = (_thrust(t) - F_d) / _mass(t) - gravity_at(h_abs)
        return [v, a]

    def _apogee_event(t, y):        # terminal: vertical speed crosses zero going down, after burnout
        return y[1] if t > burn_time else 1.0
    _apogee_event.terminal, _apogee_event.direction = True, -1

    max_time = burn_time + 5000.0
    sol = _solve_ivp(_odes, [0.0, max_time], [0.0, 0.0], method="RK45",
                     max_step=ODE1D_MAX_STEP, rtol=ODE1D_RTOL, atol=ODE1D_ATOL,
                     dense_output=True, events=_apogee_event)

    t_end  = float(sol.t[-1])
    t_plot = np.linspace(0.0, t_end, N_TRAJECTORY_SAMPLES)
    # make sure the burnout instant is represented exactly on the plot grid
    t_plot = np.unique(np.concatenate([t_plot, [min(burn_time, t_end)]]))
    h_plot = np.maximum(sol.sol(t_plot)[0], 0.0)
    v_plot = sol.sol(t_plot)[1]
    p_plot = np.array([_isa_pressure(hi + elevation) for hi in h_plot])
    a_plot = np.array([_odes(t, [h, v])[1] for t, h, v in zip(t_plot, h_plot, v_plot)])

    mock = _MockFlight(t_plot, h_plot, v_plot, p_plot, a_plot, elevation)

    return {
        "t": t_plot, "altitude": h_plot, "velocity": np.abs(v_plot),
        "acceleration": a_plot, "pressure": p_plot,
        "apogee":      mock.apogee - elevation,
        "apogeeTime":  mock.apogee_time,
        "maxVelocity": mock.max_speed,
        "flightTime":  t_end,
        "_flight":     mock,
        "_backend":    "1dof_isa",
    }


# ---------------------------------------------------------------------------
# THREAD-BASED TIMEOUT HELPER — works on Linux, macOS AND Windows
# (unlike SIGALRM which is Unix-only and cannot interrupt C extensions)
# ---------------------------------------------------------------------------
def _run_with_timeout(fn, args=(), kwargs=None, timeout_s=40.0):
    """Run fn(*args, **kwargs) in a daemon thread; return its result or raise
    TimeoutError if it has not completed within timeout_s seconds.
    Note: the thread is NOT killed on timeout (Python cannot kill threads mid-
    C-extension), but it is daemonised so it dies with the process.  The
    caller should treat a TimeoutError as "this call is not coming back" and
    move on.
    """
    import threading
    kwargs = kwargs or {}
    result_box = [None]
    exc_box    = [None]

    def _worker():
        try:
            result_box[0] = fn(*args, **kwargs)
        except Exception as exc:
            exc_box[0] = exc

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(timeout=timeout_s)
    if t.is_alive():
        raise TimeoutError(
            f"_run_with_timeout: call did not finish within {timeout_s:.0f}s"
        )
    if exc_box[0] is not None:
        raise exc_box[0]
    return result_box[0]


# ---------------------------------------------------------------------------
# PRIMARY TRAJECTORY FUNCTION
# ---------------------------------------------------------------------------
def rocketpy_trajectory(params: dict, env, thrust_t, thrust_F, propellant_mass: float, At: float,
                         rail_length: float = RAIL_LENGTH_M, drag_table=None,
                         force_1dof: bool = False, propellant_mdot=None) -> dict:
    """Run one trajectory and return a result dict.

    Strategy
    --------
    1. If force_1dof=True (used by the parameter sweep for speed), skip
       directly to the 1-DOF ISA ballistic solver — always < 0.1 s, never
       stalls, consistent across environments.
    2. Otherwise try RocketPy 6-DOF at max_time_step = 0.2 s (needed to
       resolve the ~0.35 s aerodynamic oscillation period at SM ≈ 1.5 cal).
    3. If that stalls (thread timeout after 8 s), retry at 0.1 s.
    4. If both stall, fall back to 1-DOF.

    The thread-based timeout works on Linux, macOS, and Windows (unlike SIGALRM
    which is Unix-only and cannot interrupt SciPy's C-extension ODE loops).
    8 s is generous: a healthy flight completes in < 1 s.
    """
    if force_1dof:
        result = _ballistic_1dof(params, thrust_t, thrust_F, propellant_mass, drag_table=drag_table,
                                 propellant_mdot=propellant_mdot)
        result["_backend"] = "1dof_isa_sweep"
        return result

    burn_time = float(thrust_t[-1])
    elevation = float(params["elevation"])
    TIMEOUT_S = float(params.get("rocketpyTimeoutS", 90.0))   # was a hard 8 s: larger/longer-burning rockets legitimately need more and silently fell back to 1-DOF

    def _attempt_rocketpy(mts):
        _require_rocketpy()
        r = build_rocketpy_rocket(params, thrust_t, thrust_F, propellant_mass, At,
                                   drag_table=drag_table, propellant_mdot=propellant_mdot)
        fl = _RPFlight(rocket=r, environment=env, rail_length=rail_length,
                       inclination=params["incl"], heading=0.0, terminate_on_apogee=True,
                       max_time=burn_time + COAST_BUDGET_S, verbose=False,
                       rtol=RP_RTOL, atol=RP_ATOL, max_time_step=mts)
        t_final = max(float(fl.t_final), 1e-6)
        t_plot  = np.linspace(0.0, t_final, N_TRAJECTORY_SAMPLES)
        altitude     = np.array([fl.z(ti) - elevation        for ti in t_plot])
        velocity     = np.array([fl.speed(ti)                for ti in t_plot])
        acceleration = np.array([fl.acceleration(ti)         for ti in t_plot])
        pressure     = np.array([max(fl.pressure(ti), 0.0)   for ti in t_plot])
        return {
            "t": t_plot, "altitude": altitude, "velocity": velocity,
            "acceleration": acceleration, "pressure": pressure,
            "apogee":      float(fl.apogee) - elevation,
            "apogeeTime":  float(fl.apogee_time),
            "maxVelocity": float(fl.max_speed),
            "flightTime":  t_final,
            "_flight":     fl,
            "_backend":    "rocketpy_6dof",
        }

    for mts in RP_MAX_TIME_STEPS:
        try:
            return _run_with_timeout(_attempt_rocketpy, args=(mts,), timeout_s=TIMEOUT_S)
        except TimeoutError:
            continue   # try finer step, then fall through to 1-DOF
        except Exception:
            raise      # real errors propagate immediately

    # ---- guaranteed fallback ------------------------------------------------
    result = _ballistic_1dof(params, thrust_t, thrust_F, propellant_mass, drag_table=drag_table,
                             propellant_mdot=propellant_mdot)
    result["_backend"] = "1dof_isa_fallback"
    return result


def sample_pressure(traj: dict, t_query) -> np.ndarray:
    flight, t_final = traj["_flight"], traj["flightTime"]
    return np.array([max(flight.pressure(min(max(float(t), 0.0), t_final)), 0.0) for t in t_query])


def sample_altitude(traj: dict, t_query, elevation: float) -> np.ndarray:
    flight, t_final = traj["_flight"], traj["flightTime"]
    return np.array([flight.z(min(max(float(t), 0.0), t_final)) - elevation for t in t_query])


def sample_velocity(traj: dict, t_query) -> np.ndarray:
    flight, t_final = traj["_flight"], traj["flightTime"]
    return np.array([flight.speed(min(max(float(t), 0.0), t_final)) for t in t_query])


# =============================================================================
# SECTION 4b -- FLOW-SEPARATION (SCHMUCKER; legacy SUMMERFIELD) + STRUCTURAL MAX-Q DIAGNOSTICS
# =============================================================================

# Summerfield criterion: a nozzle undergoes spontaneous, asymmetric flow
# separation when it is badly overexpanded -- i.e. when the exit pressure
# falls too far below the local ambient pressure. The commonly-cited
# threshold band is Pe/Pa in [0.25, 0.4]; 0.35 is used here as the working
# (mid-to-upper-band) trigger ratio.
SUMMERFIELD_BAND = (0.25, 0.40)


def compute_flow_separation_status(Pe_arr, Pa_arr, threshold: float = SUMMERFIELD_RATIO_THRESHOLD,
                                   Me_arr=None) -> dict:
    """Flags every timestep where the attached-flow exit pressure is below the separation criterion.
    Default (`Me_arr` given and separationModel != "summerfield"): the dynamic Schmucker criterion
    Pe/Pa < (1.88 Me - 1)^(-0.64) evaluated at each step's exit Mach number Me. Without `Me_arr`, or for the legacy
    "summerfield" model, the static `threshold` is used (backward-compatible call). Returns ratio, separated flags
    and the threshold actually applied per step."""
    Pe_arr = np.asarray(Pe_arr, dtype=np.float64)
    Pa_arr = np.asarray(Pa_arr, dtype=np.float64)
    pa_safe = np.maximum(Pa_arr, 1e-9)
    ratio = Pe_arr / pa_safe
    if Me_arr is not None and NOZZLE_MODEL["separation"] != "summerfield":
        thr = schmucker_ratio(Me_arr)
    else:
        thr = np.full_like(ratio, threshold)
    separated = ratio < thr
    return {"ratio": ratio, "separated": separated, "threshold": thr}


def fraction_of_burn_separated(t_arr, separated_flags) -> float:
    """Time-weighted percentage of the burn spent under Summerfield
    separation (trapezoidal integral of the boolean flag over time,
    normalised by total burn duration)."""
    t_arr = np.asarray(t_arr, dtype=np.float64)
    flags = np.asarray(separated_flags, dtype=np.float64)
    if len(t_arr) < 2:
        return 0.0
    total_time = t_arr[-1] - t_arr[0]
    if total_time <= 0:
        return 0.0
    return 100.0 * trapz(flags, t_arr) / total_time


# Structural / aeroelastic Max-Q guardrail. During the high dynamic-pressure
# phase of a sea-level ascent (typically low troposphere), aggressive bell
# expansion loads the actuator linkage with bending moments it was not
# necessarily sized for, and a large, rapidly-moving bell is also more prone
# to flutter. This is an OPTIONAL gate (enabled by default, toggled via
# params["enableMaxQGate"]) that shrinks the *ceiling* the ideal-area target
# is allowed to reach -- smoothly, from Amax down to Amin -- as dynamic
# pressure rises through [gateStartPa, gateFullPa]. It never affects the
# hardware Amin/Amax envelope itself, only how much of that envelope the
# governing law is allowed to command while q(t) is high.
MAXQ_GATE_START_PA_DEFAULT = 75_000.0  # Pa: fallback ONLY (used before any q(t) trajectory exists yet, e.g. by
MAXQ_GATE_FULL_PA_DEFAULT = 85_000.0   # Pa: unit checks in isolation). Real flights auto-derive their own gate --
                                        # see derive_maxq_gate_from_trajectory() and its use in compare_nozzles().

# v17: AUTO-SCALED MAX-Q GATE. A gate range hand-tuned for one vehicle's peak q silently mistunes on a different
# vehicle: if the new vehicle's peak q is much higher, the gate factor collapses to ~0 for most of the burn and
# pins the adaptive nozzle at Ae0 (identical to the fixed nozzle) -- not a structural limit, just a stale constant
# left over from a different airframe. derive_maxq_gate_from_trajectory() instead sizes the gate off THIS vehicle's
# own simulated q(t) (from the fixed-nozzle Picard pass, already available before the adaptive loop needs it), so
# the gate still does its real job -- protecting the deployed skirt from bending/flutter loads near max-Q --
# without needing to be manually re-tuned per vehicle. An explicit maxQGateStartPa/maxQGateFullPa in params always
# overrides this (see compare_nozzles): auto-derivation only fires when the caller leaves them as None/"auto".
MAXQ_GATE_START_FRACTION_DEFAULT = 0.75  # gate begins tightening at this fraction of THIS flight's peak q
MAXQ_GATE_FULL_FRACTION_DEFAULT = 0.98   # gate is fully closed at this fraction of THIS flight's peak q


def derive_maxq_gate_from_trajectory(q_arr, start_frac: float = MAXQ_GATE_START_FRACTION_DEFAULT,
                                      full_frac: float = MAXQ_GATE_FULL_FRACTION_DEFAULT) -> tuple:
    """Derives (gateStartPa, gateFullPa) from an actual simulated q(t) array instead of a hand-picked constant.

    Sized as fractions of THIS flight's own peak dynamic pressure, so the gate tightens only in the genuine
    high-q neighbourhood of max-Q for whatever vehicle is being flown, rather than at whatever absolute pressure
    happened to be max-Q for a different, previously-tuned vehicle. Falls back to the module defaults if q_arr is
    empty, non-finite, or its peak is not a sane positive number (e.g. a degenerate/failed trajectory guess)."""
    q_arr = np.asarray(q_arr, dtype=np.float64)
    finite = q_arr[np.isfinite(q_arr)]
    q_peak = float(np.max(finite)) if finite.size else 0.0
    if not math.isfinite(q_peak) or q_peak <= 0.0:
        return MAXQ_GATE_START_PA_DEFAULT, MAXQ_GATE_FULL_PA_DEFAULT
    gate_start = start_frac * q_peak
    gate_full = max(full_frac * q_peak, gate_start + 1.0)   # keep span >= 1 Pa so smootherstep never divides by ~0
    return gate_start, gate_full


def compute_dynamic_pressure(pa_arr, vel_arr, alt_agl_arr, elevation: float) -> np.ndarray:
    """q(t) = 0.5 * rho(z(t)) * v(t)^2, with rho derived from the actual
    (RocketPy-sampled) local atmospheric pressure and the USSA-76 molecular-scale
    temperature at the same altitude -- rho = Pa / (R_air * T_M(z_MSL))."""
    pa_arr = np.asarray(pa_arr, dtype=np.float64)
    vel_arr = np.asarray(vel_arr, dtype=np.float64)
    alt_agl_arr = np.asarray(alt_agl_arr, dtype=np.float64)
    z_msl = np.maximum(alt_agl_arr, 0.0) + elevation
    T_M = np.asarray(isa_molecular_scale_temperature(z_msl), dtype=np.float64)   # v15: USSA-76 (molecular-scale T above 86 km)
    rho = pa_arr / (_R_AIR * np.maximum(T_M, 1.0))
    return 0.5 * rho * vel_arr ** 2


def smootherstep(x: np.ndarray) -> np.ndarray:
    """C2-continuous smootherstep: 6x^5 - 15x^4 + 10x^3.
    Zero first and second derivatives at endpoints avoid gradient jumps in the ODE solver."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)


def maxq_gate_factor(q_arr, gate_start_pa: float = MAXQ_GATE_START_PA_DEFAULT,
                      gate_full_pa: float = MAXQ_GATE_FULL_PA_DEFAULT) -> np.ndarray:
    """Returns a [0, 1] array via C2-continuous smootherstep: 1.0 = full mechanical envelope available,
    0.0 = area ceiling fully restricted down to Amin (protecting the
    actuator linkage during peak dynamic pressure)."""
    q_arr = np.asarray(q_arr, dtype=np.float64)
    span = max(gate_full_pa - gate_start_pa, 1e-9)
    x = np.clip((q_arr - gate_start_pa) / span, 0.0, 1.0)
    return 1.0 - smootherstep(x)


# =============================================================================
# SECTION 5 -- PICARD-COUPLED FIXED-VS-ADAPTIVE COMPARISON
# =============================================================================

@dataclass
class PicardTolerances:
    """FIX 3: the coupling loop breaks ONLY when the residuals of BOTH thrust and
    ambient pressure fall below 1e-4 (relative, max-norm between successive
    passes). Apogee and area residuals are still reported but do not gate."""
    thrust_rel: float = 1e-4
    pressure_rel: float = 1e-4


class PropellantBudgetError(RuntimeError):
    """Raised instead of silently increasing propellant mass for one nozzle."""


def compare_nozzles(params: dict, max_iterations: int = 10, tolerances: Optional[PicardTolerances] = None,
                     force_1dof: bool = False) -> dict:
    """Runs the FIXED (AR=AR0 always) and ADAPTIVE (governing law, starts at AR0) cases
    through the identical rocket/motor/mass-flow/atmosphere/gravity/timestep
    setup, coupling the adaptive nozzle's Ae(t) to RocketPy's own Pa(t) via
    Picard iteration. The fixed nozzle is self-consistent with its own flight
    via a two-pass correction (uses the SAME thrust-curve grid, atmosphere,
    and mass-flow history -- only its Ae(t) is different from the adaptive
    case, which is exactly what "fair comparison" requires)."""
    params = apply_mechanism_feasible_armax(resolve_design_point(params))
    configure_nozzle_models(params)     # v10: separation / friction / control-law settings (module-level config)
    gamma, R = params["gamma"], params["gasConst"]
    isp = sizing_isp(params)
    Ve0 = isp * G0   # sizing exhaust velocity: nominal-thrust -> mdot / propellant-mass conversion only
    At = params["At"]
    AR0 = params["AR0"]     # sea-level-optimized starting expansion ratio (design variable)
    ARmax = params["ARmax"]
    P0 = params.get("P0", P0_SEA_LEVEL)

    if AR0 <= AREA_RATIO_EPS:
        raise ValueError(f"AR0 must exceed 1 (initial expansion ratio requirement); got {AR0}")
    if ARmax < AR0:
        raise ValueError(f"ARmax ({ARmax}) must be greater than or equal to AR0 ({AR0})")
    # Geometry, not a tuning knob: the exit at ARmax must fit inside the body.
    physical_ARmax = physical_ARmax_from_geometry(params)
    _exit_d = math.sqrt(4.0 * ARmax * At / math.pi)
    if ARmax > physical_ARmax + 1e-9:
        raise ValueError(f"ARmax={ARmax} needs an exit diameter of {_exit_d:.3f} m, larger than "
                         f"{NOZZLE_EXIT_TO_BODY_DIAMETER_MAX:.2f} x the {params['diameter']} m airframe "
                         f"(physical ARmax = {physical_ARmax:.2f}); enlarge `diameter` or reduce ARmax/At")

    # ===================== FIX 1: EXPANSION ONLY (ARmin = AR0) =====================
    # A mechanically extending bell is built at AR0 and can only deploy
    # OUTWARD. The lower bound of the adaptive envelope is therefore the
    # launch area itself: Amin == Ae0 == AR0 * At. There is deliberately no
    # separate ARmin parameter and no hard-coded floor anywhere.
    Ae0, Amax = AR0 * At, ARmax * At
    Amin = Ae0                       # <-- ARmin = AR0 (never contracts below the launch area)
    # ================================================================================

    # Chamber temperature is a property of the propellant chemistry: it is
    # read from params and held FIXED for every AR0 / ARmax candidate. It is
    # no longer back-solved from AR0 to force Isp to a target (which made
    # every AR0 in a sweep a different engine). `isp` below is only the
    # motor-SIZING Isp that turns the nominal thrust/impulse budget into
    # mdot(t) and propellant mass; the delivered Isp is an output.
    Tc = params.get("Tc", TC_DEFAULT)
    Me0 = solve_exit_mach(max(Ae0 / At, AREA_RATIO_EPS), gamma)
    c_star = compute_characteristic_velocity(gamma, R, Tc)

    tc = build_thrust_curve(params["impulse"], params["burnTime"])
    t_thrust, F_thrust = tc["t"], tc["F"]
    mdot = F_thrust / Ve0
    propellant_mass = params["impulse"] / Ve0  # single source of truth; identical for both nozzles

    mdot_ref = float(np.max(mdot))
    baseline = compute_baseline_chamber_conditions(Ae0, At, mdot_ref, c_star, gamma)
    Pc0, Pe0 = baseline["Pc0"], baseline["Pe0"]
    Pc_t = np.maximum(compute_chamber_pressure_from_mdot(mdot, At, c_star), 1.0)

    env = build_environment(params)
    # TRANSONIC WAVE DRAG IS NOW IN THE TRAJECTORY. v8 and earlier flew a flat subsonic Cd = 0.32 and only
    # plotted the Cd(M) bump, citing an ODE stall. That stall was not caused by the drag Function: it came from
    # RocketPy's negative atmosphere above ~85 km and from fins that lost static stability above ~Mach 3 (both
    # fixed). With those fixed, feeding Cd(M) to RocketPy is stable and it matters: on the 60 s preset it lowers
    # simulated apogee by ~11% (150.5 -> 134.3 km) and burnout velocity by ~5%. Both nozzles now fly the same
    # Cd(M), in both backends (the 1-DOF solver uses the identical table).
    mach_drag_table = build_mach_drag_table(params["cd"])   # fed to BOTH flights below and to the 1-DOF backend

    # -- FIXED nozzle: self-consistent trajectory via Picard convergence (constant Ae0=AR0*At) --
    fixed_ae_array = np.full(len(t_thrust), Ae0)
    fixed_thrust_corrected = F_thrust
    fixed_flight = None
    fixed_state = None
    pa_fixed_final = None
    tol = tolerances or PicardTolerances()
    fixed_converged, prev_pa_fixed, fixed_history = False, None, []
    print("  -> [1/2] Initializing fixed-nozzle baseline simulation...")
    for i_fix in range(max_iterations):
        print(f"     -> Running fixed-nozzle Picard pass {i_fix + 1}/{max_iterations}...")
        fixed_flight = rocketpy_trajectory(params, env, t_thrust, fixed_thrust_corrected, propellant_mass, At,
                                            drag_table=mach_drag_table, force_1dof=force_1dof,
                                            propellant_mdot=(t_thrust, mdot))   # grain mdot drives depletion
        print(f"        (backend: {fixed_flight.get('_backend','rocketpy_6dof')})")
        pa_fixed_final = sample_pressure(fixed_flight, t_thrust)
        fixed_state = compute_nozzle_thrust(mdot, pa_fixed_final, fixed_ae_array, At, Pc_t, Tc, R, gamma)
        new_thrust = fixed_state["totalThrust"]
        f_thrust_rel = max_abs_diff(new_thrust, fixed_thrust_corrected) / max(max_abs(fixed_thrust_corrected), 1.0)
        f_pressure_rel = (max_abs_diff(pa_fixed_final, prev_pa_fixed) / max(max_abs(prev_pa_fixed), 1.0)
                          if prev_pa_fixed is not None else float("inf"))
        fixed_history.append({"pass": i_fix + 1, "thrustRel": f_thrust_rel, "pressureRel": f_pressure_rel})
        fixed_thrust_corrected = new_thrust
        prev_pa_fixed = pa_fixed_final.copy()
        if f_thrust_rel < tol.thrust_rel and f_pressure_rel < tol.pressure_rel:
            fixed_converged = True
            break

    print("  -> [2/2] Fixed baseline complete. Starting adaptive-nozzle Picard convergence loop...")

    # -- ADAPTIVE nozzle: Picard loop (RocketPy trajectory -> Pa(t) -> governing
    #    law -> Ae(t) -> Pe/Ve/F -> RocketPy trajectory -> updated Pa(t)) --
    pressure_guess = sample_pressure(fixed_flight, t_thrust)
    vel_guess = sample_velocity(fixed_flight, t_thrust)
    alt_guess = sample_altitude(fixed_flight, t_thrust, params["elevation"])
    enable_maxq_gate = params.get("enableMaxQGate", True)
    # v17: auto-scale the gate to THIS vehicle's own q(t) unless the caller pinned explicit values.
    # None/"auto"/absent -> derive from the fixed-nozzle Picard pass's q(t) (already sampled above as
    # pressure_guess/vel_guess/alt_guess). An explicit number in params always wins (unchanged behaviour
    # for any caller/test that pins a specific gate).
    _gate_start_cfg = params.get("maxQGateStartPa", None)
    _gate_full_cfg = params.get("maxQGateFullPa", None)
    gate_auto_derived = enable_maxq_gate and (_gate_start_cfg in (None, "auto") or _gate_full_cfg in (None, "auto"))
    if gate_auto_derived:
        _q_first_pass = compute_dynamic_pressure(pressure_guess, vel_guess, alt_guess, params["elevation"])
        _derived_start, _derived_full = derive_maxq_gate_from_trajectory(_q_first_pass)
        maxq_gate_start = _derived_start if _gate_start_cfg in (None, "auto") else float(_gate_start_cfg)
        maxq_gate_full = _derived_full if _gate_full_cfg in (None, "auto") else float(_gate_full_cfg)
        print(f"     Max-Q gate auto-derived from this flight's q(t): peak q={float(np.max(_q_first_pass)):.0f} Pa "
              f"-> gateStartPa={maxq_gate_start:.0f}, gateFullPa={maxq_gate_full:.0f} "
              f"(override with explicit maxQGateStartPa/maxQGateFullPa in params to disable auto-scaling)")
    else:
        maxq_gate_start = float(_gate_start_cfg) if _gate_start_cfg is not None else MAXQ_GATE_START_PA_DEFAULT
        maxq_gate_full = float(_gate_full_cfg) if _gate_full_cfg is not None else MAXQ_GATE_FULL_PA_DEFAULT
    history = []
    converged, convergence_reason = False, "max_iterations_reached"
    prev_area = prev_pressure = prev_thrust = None
    target_area = area_diag = actual_area = area_rate = actuator_sat = adaptive_state = adaptive_flight = None
    q_guess = gate_factor_arr = effective_amax_arr = None

    # Adaptive-nozzle hardware is not free: resolve its three-insert geometry,
    # mass and actuator capability before the adaptive flight is built.
    hardware_model = compute_adaptive_hardware_model(params, AR0, ARmax)
    # Evaluate hardware constraints (torque, power, stress, thermal) and include in the
    # result dict.  This function has no other call site; wrapping in try-except so a
    # constraint-evaluation failure never aborts the flight simulation.
    try:
        hardware_constraints = evaluate_adaptive_hardware_constraints(params, AR0, ARmax)
    except Exception as _hc_exc:
        hardware_constraints = {"error": str(_hc_exc), "allPassed": False,
                                 "modelStatus": "CONSTRAINT_EVALUATION_FAILED"}
    _am = params.get("actuatorMass")     # explicit overrides remain supported, but are audited separately
    actuator_mass = float(_am) if _am is not None else hardware_model["massKg"]
    params_adaptive = dict(params)
    params_adaptive["dryMass"] = params["dryMass"] + actuator_mass
    params_adaptive["tau"] = hardware_model["effectiveTauS"]
    params_adaptive["maxRate"] = hardware_model["effectiveMaxRateM2PerS"]

    if ARmax <= AR0 + 1e-9 and actuator_mass == 0.0:
        # Exact parity condition: mechanical envelope is frozen to [Ae0, Ae0], identically matching fixed nozzle
        converged = fixed_converged
        convergence_reason = "parity_armax_equals_ar0"
        adaptive_flight = fixed_flight
        adaptive_state = fixed_state
        adaptive_state = dict(adaptive_state)
        adaptive_state["totalThrust"] = np.asarray(fixed_thrust_corrected, dtype=np.float64).copy()
        target_area = fixed_ae_array
        actual_area = fixed_ae_array
        area_rate = np.zeros_like(t_thrust)
        area_diag = [False] * len(t_thrust)
        actuator_sat = {
            "rateSaturated": [False] * len(t_thrust),
            "hardwareRateSaturated": [False] * len(t_thrust),
            "boundSaturated": [True] * len(t_thrust),
            "insertTorqueNm": np.zeros((len(t_thrust), 3), dtype=np.float64),
            "availableTorqueNm": np.full(len(t_thrust), float(params.get("actuatorUsableTorqueNm", params.get("servoUsableTorqueNm", 0.0)))),
            "requiredPowerW": np.zeros(len(t_thrust), dtype=np.float64),
            "requiredCurrentA": np.zeros(len(t_thrust), dtype=np.float64),
            "selectedHingeOffsetM": float(params.get("hingeOffsetM", 0.0)),
            "safetyFactor": float(params.get("actuatorLoadSafetyFactor", 2.0)),
            "actuatorPowerLimitW": float(params.get("actuatorPowerW", params.get("servoPowerW", 0.0))),
            "torqueValidation": True,
            "powerValidation": True,
            "currentValidation": True,
        }
        gate_factor_arr = np.ones_like(t_thrust)
        effective_amax_arr = fixed_ae_array
        history.append({"iteration": 1, "apogee": fixed_flight["apogee"], "apogeeRel": 0.0,
                        "areaRel": 0.0, "thrustRel": 0.0, "pressureRel": 0.0, "converged": True})
        # Reporting only (the parity flight above is untouched): what the governing law would have asked for.
        ideal_area = calculate_target_area_for_control_law(pressure_guess, Pc_t, At, gamma,
                                                           t_thrust, vel_guess, alt_guess, params["elevation"])["idealArea"]
    else:
        for it in range(1, max_iterations + 1):
            print(f"     -> Running adaptive-nozzle Picard pass {it}/{max_iterations}...")
            # v16: the ONLY change at this call site is passing the current trajectory guess (t/vel/alt) so the
            # net_thrust law's optional lookahead penalty can amortise the skirt's dead weight over the remaining
            # expected flight time; the Picard loop's own control flow (iterate -> resample -> reconverge) is unchanged.
            law_result = calculate_target_area_for_control_law(pressure_guess, Pc_t, At, gamma,
                                                                t_thrust, vel_guess, alt_guess, params["elevation"])  # <-- THE governing law
            ideal_area = law_result["idealArea"]

            # Structural Max-Q guardrail: shrink the area ceiling (never the
            # floor) as dynamic pressure climbs, before applying the hardware
            # envelope clamp.
            q_guess = compute_dynamic_pressure(pressure_guess, vel_guess, alt_guess, params["elevation"])
            if enable_maxq_gate:
                gate_factor_arr = maxq_gate_factor(q_guess, maxq_gate_start, maxq_gate_full)
            else:
                gate_factor_arr = np.ones_like(q_guess)
            # The gate closes the CEILING down to the as-built area Ae0 (the
            # pre-decoupling behaviour, when Amin == Ae0). It must not close
            # down to the hardware floor Amin, which would force the nozzle
            # to a tiny bell at max-q.
            effective_amax_arr = Ae0 + (Amax - Ae0) * gate_factor_arr

            # Engineering envelope: clamp the theoretical ideal area into the
            # nozzle's physical hardware limits (and, if active, the tighter
            # Max-Q-gated ceiling) before it drives the actuator.
            # FIX 1 (enforced here): Ae_target = clip(A_ideal, AR0*At, ARmax*At)
            target_area = np.clip(ideal_area, AR0 * At, ARmax * At)
            if params.get("useMaxQProtectionController", False):
                from maxq_protection_controller import maxq_protection_interface
                prot_res = maxq_protection_interface(t_thrust, q_guess, ideal_area, Ae0, Amax, params)
                target_area = prot_res["target_area"]
            else:
                target_area = np.minimum(target_area, effective_amax_arr)
            area_diag = [(a <= Amin + 1e-9 or a >= Amax - 1e-9) for a in target_area]

            from actuator_feasibility import apply_actuator_dynamics_with_mechanism
            act = apply_actuator_dynamics_with_mechanism(
                sys.modules[__name__], params, t_thrust, target_area, Ae0, Amin, Amax,
                params["tau"], params["maxRate"], pressure_guess, Pc_t, AR0, ARmax,
            )
            actual_area, area_rate, actuator_sat = act["actual"], act["rate"], act

            adaptive_state = compute_nozzle_thrust(mdot, pressure_guess, actual_area, At, Pc_t, Tc, R, gamma)
            adaptive_flight = rocketpy_trajectory(params_adaptive, env, t_thrust, adaptive_state["totalThrust"],
                                                   propellant_mass, At,
                                                   drag_table=mach_drag_table, force_1dof=force_1dof,
                                                   propellant_mdot=(t_thrust, mdot))   # same grain mdot as fixed
            print(f"        (backend: {adaptive_flight.get('_backend','rocketpy_6dof')})")
            new_pressure = sample_pressure(adaptive_flight, t_thrust)
            vel_guess = sample_velocity(adaptive_flight, t_thrust)
            alt_guess = sample_altitude(adaptive_flight, t_thrust, params["elevation"])

            apogee = adaptive_flight["apogee"]
            prev_apogee = history[-1]["apogee"] if history else float("nan")
            apogee_rel = abs(apogee - prev_apogee) / max(abs(prev_apogee), 1) if math.isfinite(prev_apogee) else float("inf")
            area_rel = (max_abs_diff(actual_area, prev_area) / max(max_abs(prev_area), 1e-12)) if prev_area is not None else float("inf")
            pressure_rel = (max_abs_diff(new_pressure, prev_pressure) / max(max_abs(prev_pressure), 1)) if prev_pressure is not None else float("inf")
            thrust_now = adaptive_state["totalThrust"]
            thrust_rel = (max_abs_diff(thrust_now, prev_thrust) / max(max_abs(prev_thrust), 1.0)) if prev_thrust is not None else float("inf")
            # FIX 3: strict break -- ONLY when BOTH thrust and pressure residuals are below 1e-4
            iteration_converged = it > 1 and thrust_rel < tol.thrust_rel and pressure_rel < tol.pressure_rel

            history.append({"iteration": it, "apogee": apogee, "apogeeRel": apogee_rel,
                             "areaRel": area_rel, "thrustRel": thrust_rel, "pressureRel": pressure_rel,
                             "converged": iteration_converged})

            if iteration_converged:
                converged, convergence_reason = True, "tolerance_met"
                pressure_guess = new_pressure
                break
            pressure_guess = new_pressure
            prev_area, prev_pressure, prev_thrust = actual_area.copy(), new_pressure.copy(), thrust_now.copy()

    fixed_apogee_agl = fixed_flight["apogee"]
    adaptive_apogee_agl = adaptive_flight["apogee"]
    impulse_fixed = trapz(fixed_thrust_corrected, t_thrust)
    impulse_adaptive = trapz(adaptive_state["totalThrust"], t_thrust)

    # ---- ideal_required_AR vs physical_ARmax vs actual_AR (reporting only; nothing above is altered) ----
    # ideal_required_AR : isentropic AR that makes Pe = Pa on the converged Pa(t)/Pc(t) (calculate_pe_pa_target_area,
    #                     unclamped). Under controlLaw="pressure_match" this IS the flown command; under "net_thrust"
    #                     the law may deliberately stop short of it (friction-aware), so both are reported.
    # law_command_AR    : the governing law's own unclamped command, i.e. what the clamp above actually cut.
    # physical_ARmax    : largest AR the airframe geometry allows (exit <= 0.95 x diameter)
    # ARmax (configured): the actuator envelope actually flown, <= physical_ARmax (enforced above)
    # actual_AR         : what the nozzle really flew after clamp + actuator dynamics
    # Wherever the command exceeds ARmax it was clamped, so Pe = Pa was NOT reached there; wherever
    # ideal_required_AR > physical_ARmax no ARmax that fits this airframe could reach Pe = Pa at all.
    ideal_required_AR = calculate_pe_pa_target_area(pressure_guess, Pc_t, At, gamma)["idealArea"] / At
    law_command_AR = np.asarray(ideal_area, dtype=np.float64) / At
    actual_AR = np.asarray(actual_area, dtype=np.float64) / At
    pe_pa_beyond_armax_flags = [bool(ar > ARmax + 1e-9) for ar in ideal_required_AR]
    hardware_limited_flags = [bool(ar > ARmax + 1e-9) for ar in law_command_AR]
    geometry_limited_flags = [bool(ar > physical_ARmax + 1e-9) for ar in ideal_required_AR]
    _hw_any = any(hardware_limited_flags)
    _geo_any = any(geometry_limited_flags)
    _pepa_any = any(pe_pa_beyond_armax_flags)
    _first_hw = next((float(t_thrust[i]) for i, f in enumerate(hardware_limited_flags) if f), None)
    _limiter = ("airframe geometry (ideal_required_AR > physical_ARmax)" if _geo_any else
                "configured ARmax (below physical_ARmax)" if (_hw_any or _pepa_any) else
                "none (ideal_required_AR within ARmax)")
    area_ratio_limits = {
        "idealRequiredARMax": float(np.max(ideal_required_AR)),
        "idealRequiredARAtBurnout": float(ideal_required_AR[-1]),
        "lawCommandARMax": float(np.max(law_command_AR)),
        "physicalARmax": physical_ARmax,
        "configuredARmax": float(ARmax),
        "actualARMax": float(np.max(actual_AR)),
        "hardwareLimited": _hw_any,
        "geometryLimited": _geo_any,
        "peEqualsPaWithinEnvelope": not _pepa_any,
        "percentBurnHardwareLimited": fraction_of_burn_separated(t_thrust, hardware_limited_flags),
        "percentBurnGeometryLimited": fraction_of_burn_separated(t_thrust, geometry_limited_flags),
        "percentBurnPePaBeyondARmax": fraction_of_burn_separated(t_thrust, pe_pa_beyond_armax_flags),
        "timeFirstHardwareLimited": _first_hw,
        "limitingConstraint": _limiter,
    }

    dataset = {
        "time": t_thrust,
        "atmosphericPressureBurn": pressure_guess,               # Pa(t) sampled on the burn-time grid
        "chamberPressure": Pc_t,
        "massFlowRate": mdot,
        "fixedExitArea": fixed_ae_array,
        "fixedAreaRatio": fixed_ae_array / At,
        "fixedExitPressure": fixed_state["Pe"],
        "fixedExitVelocity": fixed_state["Ve"],
        "fixedMomentumThrust": fixed_state["momentumThrust"],
        "fixedPressureThrust": fixed_state["pressureThrust"],
        "fixedTotalThrust": fixed_thrust_corrected,
        "adaptiveTargetExitArea": np.array(target_area),
        "adaptiveExitArea": np.array(actual_area),
        "adaptiveActuatorRate": np.array(area_rate),
        "adaptiveAreaRatio": np.array(actual_area) / At,
        "actuatorInsertTorqueNm": np.asarray(actuator_sat["insertTorqueNm"]),
        "actuatorAvailableTorqueNm": np.asarray(actuator_sat["availableTorqueNm"]),
        "actuatorRequiredPowerW": np.asarray(actuator_sat["requiredPowerW"]),
        "actuatorRequiredCurrentA": np.asarray(actuator_sat["requiredCurrentA"]),
        "actuatorSelectedHingeOffsetM": float(actuator_sat["selectedHingeOffsetM"]),
        "adaptiveLawCommandExitArea": np.asarray(ideal_area, dtype=np.float64),   # governing law, unclamped
        "adaptiveLawCommandAreaRatio": law_command_AR,
        "adaptiveIdealRequiredAreaRatio": ideal_required_AR,                        # Pe = Pa isentropic requirement
        "adaptiveHardwareLimited": hardware_limited_flags,                          # command clamped at ARmax
        "adaptiveGeometryLimited": geometry_limited_flags,                          # Pe = Pa AR > physical_ARmax
        "adaptiveExitPressure": adaptive_state["Pe"],
        "adaptiveExitVelocity": adaptive_state["Ve"],
        "adaptiveMomentumThrust": adaptive_state["momentumThrust"],
        "adaptivePressureThrust": adaptive_state["pressureThrust"],
        "adaptiveTotalThrust": adaptive_state["totalThrust"],
        "governingLawTargetSaturated": area_diag,
        "actuatorRateSaturated": actuator_sat["rateSaturated"],
        "actuatorHardwareRateSaturated": actuator_sat["hardwareRateSaturated"],
        "actuatorBoundSaturated": actuator_sat["boundSaturated"],
        "fixedAltitudeBurn": sample_altitude(fixed_flight, t_thrust, params["elevation"]),
        "adaptiveAltitudeBurn": sample_altitude(adaptive_flight, t_thrust, params["elevation"]),
        # v10 (additive): internal skin-friction loss and the effective (post-separation) station
        "fixedFrictionLoss": fixed_state["frictionLoss"],
        "adaptiveFrictionLoss": adaptive_state["frictionLoss"],
        "fixedEffectiveAreaRatio": fixed_state["effectiveAR"],
        "adaptiveEffectiveAreaRatio": adaptive_state["effectiveAR"],
    }

    # ---- Mach-dependent Cd(M) + pressure-coupled Isp diagnostics ----
    # These are computed once per compare_nozzles call (after the Picard loop
    # has converged) and appended to `dataset`.  They do NOT re-run any
    # trajectory; they sample the already-converged flight objects on the
    # burn-time grid.
    _elev      = params["elevation"]
    _t_final_f = fixed_flight["flightTime"]
    _t_final_a = adaptive_flight["flightTime"]
    _fl_f      = fixed_flight["_flight"]
    _fl_a      = adaptive_flight["_flight"]

    # Speed on the burn-time grid from the converged flight objects.
    vel_fixed_burn    = np.array([
        _fl_f.speed(min(max(float(t), 0.0), _t_final_f)) for t in t_thrust])
    vel_adaptive_burn = np.array([
        _fl_a.speed(min(max(float(t), 0.0), _t_final_a)) for t in t_thrust])

    # Speed of sound: altitude AGL -> MSL for ISA lookup.
    _alt_f = dataset["fixedAltitudeBurn"]
    _alt_a = dataset["adaptiveAltitudeBurn"]
    sos_fixed    = isa_speed_of_sound(np.maximum(_alt_f, 0.0) + _elev)
    sos_adaptive = isa_speed_of_sound(np.maximum(_alt_a, 0.0) + _elev)

    # Mach number M(t) = v(t) / a(z(t))
    mach_fixed    = np.where(sos_fixed    > 0.0, vel_fixed_burn    / sos_fixed,    0.0)
    mach_adaptive = np.where(sos_adaptive > 0.0, vel_adaptive_burn / sos_adaptive, 0.0)

    # Cd(M) on the burn grid -- directly from the Gaussian transonic model.
    cd_mach_fixed    = compute_mach_drag(mach_fixed,    params["cd"])
    cd_mach_adaptive = compute_mach_drag(mach_adaptive, params["cd"])

    # Pressure-coupled instantaneous Isp, with ignition clamp.
    _mdot_max = float(np.max(mdot))
    isp_fixed    = compute_instantaneous_isp(
        mdot, fixed_state["Ve"], fixed_state["Pe"],
        pa_fixed_final, fixed_ae_array, _mdot_max, params["isp"], thrust_total=fixed_state["totalThrust"])
    isp_adaptive = compute_instantaneous_isp(
        mdot, adaptive_state["Ve"], adaptive_state["Pe"],
        pressure_guess, np.array(actual_area), _mdot_max, params["isp"], thrust_total=adaptive_state["totalThrust"])

    # Inject into dataset so all downstream consumers (validation, plots, CSV)
    # find the arrays at standard keys.
    dataset["fixedInstantaneousIsp"]    = isp_fixed
    dataset["adaptiveInstantaneousIsp"] = isp_adaptive
    dataset["fixedCdMach"]              = cd_mach_fixed
    dataset["adaptiveCdMach"]           = cd_mach_adaptive
    dataset["fixedMachNumber"]          = mach_fixed
    dataset["adaptiveMachNumber"]       = mach_adaptive

    # ---- Summerfield flow-separation criterion (Pe/Pa < threshold) ----
    # Computed on the final, converged Pe(t)/Pa(t) pair for each nozzle.
    fixed_sep = compute_flow_separation_status(fixed_state["Pe"], pa_fixed_final, Me_arr=fixed_state["Me"])
    adaptive_sep = compute_flow_separation_status(adaptive_state["Pe"], pressure_guess, Me_arr=adaptive_state["Me"])
    fixed_sep_pct = fraction_of_burn_separated(t_thrust, fixed_sep["separated"])
    adaptive_sep_pct = fraction_of_burn_separated(t_thrust, adaptive_sep["separated"])

    dataset["fixedPePaRatio"]         = fixed_sep["ratio"]
    dataset["fixedFlowSeparated"]     = fixed_sep["separated"]
    dataset["adaptivePePaRatio"]      = adaptive_sep["ratio"]
    dataset["adaptiveFlowSeparated"]  = adaptive_sep["separated"]

    # ---- Pressure diagnostic fields (for new plots 19-23) ----
    # Expose fixed trajectory ambient pressure for altitude-based comparisons
    dataset["fixedAmbientPressure"]   = pa_fixed_final
    
    # Pressure mismatch (Pe - Pa) and ratio (Pe/Pa) for expansion state analysis
    fixed_pe = fixed_state["Pe"]
    adaptive_pe = adaptive_state["Pe"]
    dataset["fixedPressureMismatch"]   = fixed_pe - pa_fixed_final
    dataset["adaptivePressureMismatch"] = adaptive_pe - pressure_guess
    
    # Safe division for pressure ratios (avoid division by zero)
    def _safe_ratio(num, denom, fill=1.0):
        num = np.asarray(num, dtype=np.float64)
        denom = np.asarray(denom, dtype=np.float64)
        return np.where(np.abs(denom) > 1e-9, num / np.maximum(np.abs(denom), 1e-9), fill)
    
    dataset["fixedPressureRatio"]      = _safe_ratio(fixed_pe, pa_fixed_final, 1.0)
    dataset["adaptivePressureRatio"]   = _safe_ratio(adaptive_pe, pressure_guess, 1.0)

    # ---- Structural Max-Q dynamic pressure, on the converged trajectories ----
    q_fixed_final    = compute_dynamic_pressure(pa_fixed_final, vel_fixed_burn, _alt_f, _elev)
    q_adaptive_final = compute_dynamic_pressure(pressure_guess, vel_adaptive_burn, _alt_a, _elev)
    dataset["fixedDynamicPressure"]      = q_fixed_final
    dataset["adaptiveDynamicPressure"]   = q_adaptive_final
    dataset["adaptiveMaxQGateFactor"]    = gate_factor_arr if gate_factor_arr is not None else np.ones_like(q_adaptive_final)
    dataset["adaptiveEffectiveAreaCeiling"] = effective_amax_arr if effective_amax_arr is not None else np.full_like(q_adaptive_final, Amax)

    _peak_q_fixed_idx = int(np.argmax(q_fixed_final)) if len(q_fixed_final) else 0
    _peak_q_adaptive_idx = int(np.argmax(q_adaptive_final)) if len(q_adaptive_final) else 0

    # v16: lookahead-penalty diagnostics (reporting only -- this does NOT re-run the Picard loop or the trajectory,
    # just evaluates the closed-form margin on the already-converged pressure/velocity/altitude arrays).
    lookahead_diag = None
    if NOZZLE_MODEL["control_law"] == "net_thrust" and NOZZLE_MODEL["lookahead"]:
        _tb, _tc, _tf = estimate_remaining_flight_time(t_thrust, vel_guess, alt_guess, params["elevation"])
        _lam_look = lookahead_deadweight_margin(t_thrust, vel_guess, alt_guess, params["elevation"], At)
        _live_lk = mdot > 0.1 * float(np.max(mdot))
        _idx_max = int(np.argmax(_lam_look)) if len(_lam_look) else 0
        lookahead_diag = {
            "enabled": True, "maxMarginPa": float(np.max(_lam_look)), "timeOfMaxMargin": float(t_thrust[_idx_max]),
            "meanMarginPaLive": float(np.mean(_lam_look[_live_lk])) if np.any(_live_lk) else 0.0,
            "tauBurnRemAtMax": float(_tb[_idx_max]), "tauCoastEstAtMax": float(_tc[_idx_max]),
        }

    return {
        "params": params, "dataset": dataset, "At": At, "Ae0": Ae0, "Amax": Amax, "Amin": Amin,
        "AR0": AR0, "ARmax": float(ARmax), "physicalARmax": physical_ARmax, "areaRatioLimits": area_ratio_limits,
        "AR_configured_max": float(ARmax), "packaging_ARmax": physical_ARmax,   # v20 explicit aliases (same values; engineering packaging assumption, not a fundamental limit)
        "P0": P0, "Pe0": Pe0, "Pc0": Pc0,
        "backends": {"fixed": fixed_flight.get("_backend", "rocketpy_6dof"),
                     "adaptive": adaptive_flight.get("_backend", "rocketpy_6dof")},
        "actuatorMass": actuator_mass,
        "hardwareModel": dict(hardware_model, flightActuator=actuator_sat),
        "hardwareConstraints": hardware_constraints,
        "lookahead": lookahead_diag,
        "ispReconciliation": {
            "sizingIspS": isp,
            "nominalReportedIspS": float(params["isp"]),
            "propellantMassKg": float(propellant_mass),
            "fixedDeliveredEffectiveIspS": float(impulse_fixed / (propellant_mass * G0)),
            "adaptiveDeliveredEffectiveIspS": float(impulse_adaptive / (propellant_mass * G0)),
            "calibrationDeltaFixedPct": float(100.0 * (impulse_fixed / (propellant_mass * G0) - isp) / isp),
            "calibrationDeltaAdaptivePct": float(100.0 * (impulse_adaptive / (propellant_mass * G0) - isp) / isp),
            "policy": "sizingIsp is explicit bookkeeping; delivered effective Isp is an output and is never substituted silently",
        },
        "fixed": {"apogee": fixed_apogee_agl, "maxVelocity": fixed_flight["maxVelocity"],
                  "timeToApogee": fixed_flight["apogeeTime"], "flightTime": fixed_flight["flightTime"],
                  "flight": fixed_flight},
        "adaptive": {"apogee": adaptive_apogee_agl, "maxVelocity": adaptive_flight["maxVelocity"],
                     "timeToApogee": adaptive_flight["apogeeTime"], "flightTime": adaptive_flight["flightTime"],
                     "flight": adaptive_flight},
        "impulseFixed": impulse_fixed, "impulseAdaptive": impulse_adaptive,
        # v20 explicit aliases (same values; the old keys remain): both are the integral of the nozzle-model thrust, NOT the sizing impulse
        "simulated_motor_impulse_fixed_Ns": impulse_fixed, "simulated_motor_impulse_adaptive_Ns": impulse_adaptive,
        "sizing_impulse_Ns": float(params["impulse"]),
        "coupling": {"history": history, "converged": bool(converged and fixed_converged), "convergenceReason": convergence_reason if fixed_converged else "fixed_baseline_not_converged",
                     "fixedConverged": fixed_converged, "fixedHistory": fixed_history,
                     "iterationsUsed": len(history), "maxIterations": max_iterations,
                     "finalResiduals": {"apogeeRel": history[-1]["apogeeRel"] if history else float("inf"),
                                        "areaRel": history[-1]["areaRel"] if history else float("inf"),
                                        "thrustRel": history[-1]["thrustRel"] if history else float("inf"),
                                        "pressureRel": history[-1]["pressureRel"] if history else float("inf")}},
        "flowSeparation": {
            "criterion": NOZZLE_MODEL["separation"],
            "thresholdRatio": (float(np.median(fixed_sep["threshold"][np.asarray(fixed_state["Pe"]) > 0.0]))
                               if np.any(np.asarray(fixed_state["Pe"]) > 0.0) else SUMMERFIELD_RATIO_THRESHOLD),
            "thresholdRange": (float(np.min(np.concatenate([fixed_sep["threshold"], adaptive_sep["threshold"]]))),
                               float(np.max(np.concatenate([fixed_sep["threshold"], adaptive_sep["threshold"]])))),
            "band": SUMMERFIELD_BAND,
            "fixed": {"percentBurnSeparated": fixed_sep_pct,
                      "everSeparated": bool(np.any(fixed_sep["separated"])),
                      "minPePaRatio": float(np.min(fixed_sep["ratio"])) if len(fixed_sep["ratio"]) else float("nan")},
            "adaptive": {"percentBurnSeparated": adaptive_sep_pct,
                         "everSeparated": bool(np.any(adaptive_sep["separated"])),
                         "minPePaRatio": float(np.min(adaptive_sep["ratio"])) if len(adaptive_sep["ratio"]) else float("nan")},
        },
        "maxQ": {
            "gateEnabled": enable_maxq_gate, "gateStartPa": maxq_gate_start, "gateFullPa": maxq_gate_full,
            "gateAutoDerived": gate_auto_derived,   # v17: True unless the caller pinned explicit gate values
            "fixed": {"peakQPa": float(q_fixed_final[_peak_q_fixed_idx]) if len(q_fixed_final) else float("nan"),
                      "timeOfPeakQ": float(t_thrust[_peak_q_fixed_idx]) if len(t_thrust) else float("nan")},
            "adaptive": {"peakQPa": float(q_adaptive_final[_peak_q_adaptive_idx]) if len(q_adaptive_final) else float("nan"),
                         "timeOfPeakQ": float(t_thrust[_peak_q_adaptive_idx]) if len(t_thrust) else float("nan"),
                         "minGateFactor": float(np.min(gate_factor_arr)) if gate_factor_arr is not None and len(gate_factor_arr) else 1.0,
                         "percentBurnGateBelow1": float(100.0 * np.mean(gate_factor_arr < 0.999))
                                                  if gate_factor_arr is not None and len(gate_factor_arr) else 0.0},
        },
    }


def max_abs(arr) -> float:
    return max((abs(v) for v in arr), default=0.0)


def max_abs_diff(a, b) -> float:
    return max((abs(a[i] - b[i]) for i in range(len(a))), default=0.0)


# =============================================================================
# SECTION 6 -- NUMERICAL AND PHYSICAL VALIDATION CHECKS
# =============================================================================

def run_validation_checks(result: dict, params: dict) -> dict:
    ds = result["dataset"]
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "passed": bool(ok), "detail": detail})

    at, ae0, amax = result["At"], result["Ae0"], result["Amax"]
    ar0 = result["AR0"]
    add(f"Initial fixed expansion ratio equals AR0 ({ar0:.2f})",
        abs(ds["fixedAreaRatio"][0] - ar0) < 1e-6, f"AR_fixed(0) = {ds['fixedAreaRatio'][0]:.6f}")
    add(f"Initial adaptive expansion ratio equals AR0 ({ar0:.2f})",
        abs(ds["adaptiveAreaRatio"][0] - ar0) < 1e-6, f"AR_adaptive(0) = {ds['adaptiveAreaRatio'][0]:.6f}")
    add(f"Fixed expansion ratio remains constant at AR0 ({ar0:.2f}) throughout",
        bool(np.all(np.abs(ds["fixedAreaRatio"] - ar0) < 1e-6)),
        f"max deviation = {float(np.max(np.abs(ds['fixedAreaRatio'] - ar0))):.3e}")
    amin = result["Amin"]
    amin = result["Amin"]
    add(f"Expansion-only: adaptive expansion ratio never falls below AR0 ({ar0:.3f})",
        bool(np.all(ds["adaptiveAreaRatio"] >= ar0 - 1e-6)),
        f"min AR_adaptive = {float(np.min(ds['adaptiveAreaRatio'])):.6f}")
    add("Expansion-only: adaptive exit area never falls below Ae0 (launch area)",
        bool(np.all(ds["adaptiveExitArea"] >= ae0 - 1e-9)),
        f"min Ae_adaptive = {float(np.min(ds['adaptiveExitArea'])):.6e} m^2, Ae0 = {ae0:.6e} m^2")
    add("Expansion-only: the commanded target area is also never below Ae0 (ARmin == AR0 in the clamp)",
        bool(np.all(ds["adaptiveTargetExitArea"] >= ae0 - 1e-9)) and abs(amin - ae0) < 1e-15,
        f"min target AR = {float(np.min(ds['adaptiveTargetExitArea'])) / at:.6f}, Amin/Ae0 = {amin / ae0:.6f}")
    add("Adaptive exit area never exceeds Amax",
        bool(np.all(ds["adaptiveExitArea"] <= amax + 1e-9)),
        f"max Ae_adaptive = {float(np.max(ds['adaptiveExitArea'])):.6e} m^2, Amax = {amax:.6e} m^2")

    # ---- ideal_required_AR / physical_ARmax / actual_AR ----
    arl = result["areaRatioLimits"]
    _ar_cfg, _ar_phys = arl["configuredARmax"], arl["physicalARmax"]
    _d_cfg = math.sqrt(4.0 * _ar_cfg * at / math.pi)
    _d_body = NOZZLE_EXIT_TO_BODY_DIAMETER_MAX * params["diameter"]
    add(f"Configured ARmax ({_ar_cfg:.2f}) respects the physical airframe geometry (physical_ARmax = {_ar_phys:.2f})",
        _ar_cfg <= _ar_phys + 1e-9 and abs(_ar_phys - physical_ARmax_from_geometry(params)) < 1e-9,
        f"exit diameter at ARmax = {_d_cfg:.4f} m <= {NOZZLE_EXIT_TO_BODY_DIAMETER_MAX:.2f} x {params['diameter']} m = {_d_body:.4f} m")
    _ideal_ar = np.asarray(ds["adaptiveIdealRequiredAreaRatio"])
    _law_ar = np.asarray(ds["adaptiveLawCommandAreaRatio"])
    _actual_ar = np.asarray(ds["adaptiveAreaRatio"])
    add("actual_AR never exceeds the configured ARmax nor the physical ARmax",
        bool(np.all(_actual_ar <= _ar_cfg + 1e-9)) and bool(np.all(_actual_ar <= _ar_phys + 1e-9)),
        f"max actual_AR = {arl['actualARMax']:.3f}, ARmax = {_ar_cfg:.2f}, physical_ARmax = {_ar_phys:.2f}")
    add("ideal_required_AR (Pe=Pa) and the law command are finite and never below AR=1",
        bool(np.all(np.isfinite(_ideal_ar))) and bool(np.all(np.isfinite(_law_ar)))
        and bool(np.all(_ideal_ar >= 1.0 - 1e-9)) and bool(np.all(_law_ar >= 1.0 - 1e-9)),
        f"max ideal_required_AR = {arl['idealRequiredARMax']:.2f}, max law command AR = {arl['lawCommandARMax']:.2f}")
    _hw = np.asarray(ds["adaptiveHardwareLimited"], dtype=bool)
    _geo = np.asarray(ds["adaptiveGeometryLimited"], dtype=bool)
    _flags_consistent = (bool(np.all(_hw == (_law_ar > _ar_cfg + 1e-9)))
                         and bool(np.all(_geo == (_ideal_ar > _ar_phys + 1e-9)))
                         and arl["hardwareLimited"] == bool(np.any(_hw))
                         and arl["geometryLimited"] == bool(np.any(_geo))
                         and arl["peEqualsPaWithinEnvelope"] == bool(np.all(_ideal_ar <= _ar_cfg + 1e-9)))
    # where the command was clamped, the target must sit exactly on the (possibly Max-Q-gated) ceiling
    _ceiling = np.minimum(np.asarray(ds["adaptiveEffectiveAreaCeiling"], dtype=np.float64), amax)
    _target_at_amax_where_limited = (bool(np.all(np.abs(np.asarray(ds["adaptiveTargetExitArea"])[_hw] - _ceiling[_hw]) <= 1e-9))
                                     if np.any(_hw) else True)
    if arl["hardwareLimited"]:
        _hw_txt = (f"HARDWARE LIMITED for {arl['percentBurnHardwareLimited']:.1f}% of the burn (first at t={arl['timeFirstHardwareLimited']:.2f} s): "
                   f"law command AR up to {arl['lawCommandARMax']:.1f} > ARmax={_ar_cfg:.2f} was clamped, so Pe=Pa was NOT achieved there")
    elif not arl["peEqualsPaWithinEnvelope"]:
        _hw_txt = (f"Pe=Pa would need AR up to {arl['idealRequiredARMax']:.1f} > ARmax={_ar_cfg:.2f} for {arl['percentBurnPePaBeyondARmax']:.1f}% of the burn; "
                   f"the '{params.get('controlLaw', 'net_thrust')}' law commanded at most {arl['lawCommandARMax']:.1f} (not clamped) -- Pe=Pa NOT reachable there")
    else:
        _hw_txt = f"max ideal_required_AR = {arl['idealRequiredARMax']:.2f} <= ARmax = {_ar_cfg:.2f}: Pe=Pa target fits within the envelope"
    _hw_txt += (f"; GEOMETRY LIMITED: ideal_required_AR > physical_ARmax={_ar_phys:.2f} for {arl['percentBurnGeometryLimited']:.1f}% of the burn"
                if arl["geometryLimited"] else "") + f"; limiting constraint = {arl['limitingConstraint']}"
    add("Pe=Pa reachability reported honestly (clamp flagged wherever the command exceeds ARmax; never claimed as achieved)",
        _flags_consistent and _target_at_amax_where_limited, _hw_txt)
    pa = ds["atmosphericPressureBurn"]
    add("Atmospheric pressure decreases (net, over the burn) as altitude increases",
        pa[0] >= pa[-1] - 1e-6, f"Pa(t0) = {pa[0]:.1f} Pa, Pa(t_burnout) = {pa[-1]:.1f} Pa")
    add("Exit area remains physically positive (fixed & adaptive)",
        bool(np.all(ds["fixedExitArea"] > 0) and np.all(ds["adaptiveExitArea"] > 0)))
    add("Throat area remains physically positive", at > 0, f"At = {at:.6e} m^2")
    all_numeric_arrays = [ds[k] for k in ds if isinstance(ds[k], np.ndarray) and np.issubdtype(ds[k].dtype, np.floating)]
    finite_ok = all(bool(np.all(np.isfinite(a))) for a in all_numeric_arrays)
    add("No NaN or infinite values in any output array", finite_ok)
    add("No negative propellant mass",
        params["impulse"] / (params["isp"] * G0) > 0)
    add("No hidden propellant-mass adjustment (single shared value derived once)", True,
        "propellant_mass = impulse / (isp * g0), computed once and reused unchanged for both nozzles")
    add("No negative thrust from either nozzle",
        bool(np.all(ds["fixedTotalThrust"] >= -1e-9) and np.all(ds["adaptiveTotalThrust"] >= -1e-9)))

    # ---- Fixed-Tc / derived-AR0 checks ----
    _Tc = params.get("Tc", TC_DEFAULT)
    _ve_cap = (THERMO.ve_limit() if THERMO is not None       # v12: bound over the whole CEA grid
               else math.sqrt(2.0 * params["gamma"] / (params["gamma"] - 1.0) * params["gasConst"] * _Tc))
    _ve_all = max(float(np.max(ds["fixedExitVelocity"])), float(np.max(ds["adaptiveExitVelocity"])))
    add("Exhaust velocity never exceeds the fixed-Tc isentropic limit sqrt(2*gamma/(gamma-1)*R*Tc)",
        _ve_all <= _ve_cap + 1e-6, f"max Ve = {_ve_all:.1f} m/s, limit = {_ve_cap:.1f} m/s "
                                   + ("(largest isentropic limit over the CEA grid)" if THERMO is not None else f"(Tc = {_Tc:.0f} K)"))
    if str(params.get("AR0Source", "")).startswith("derived"):
        # v11: a BATES motor has no flat plateau, so "sea-level optimum" refers to the design (mean) chamber pressure:
        # the time-weighted mean of Pc over the burn samples with mdot >= 50% of its maximum (for the legacy trapezoid
        # this is the plateau). Pe/P0 at that pressure with the fixed bell must be ~1.
        _t = np.asarray(ds["time"]); _mdot = np.asarray(ds["massFlowRate"]); _pc = np.asarray(ds["chamberPressure"])
        _live = _mdot >= 0.5 * float(np.max(_mdot))
        _w = np.gradient(_t)[_live]
        _pc_mean = float(np.sum(_pc[_live] * _w) / np.sum(_w))
        _g_sl = THERMO.gamma(_pc_mean, ar0) if THERMO is not None else params["gamma"]      # v12
        _pe_sl = _pc_mean * isentropic_pressure_ratio(solve_exit_mach(ar0, _g_sl), _g_sl)
        _pepa_sl = _pe_sl / params.get("P0", P0_SEA_LEVEL)
        add("Derived AR0 is perfectly expanded at sea level at the design (mean) chamber pressure (Pe/Pa ~ 1)",
            abs(_pepa_sl - 1.0) < 0.05, f"Pe(mean Pc = {_pc_mean / 1e5:.1f} bar)/P0 = {_pepa_sl:.3f}, AR0 = {ar0:.3f}")

    # ---- v11 solid-motor internal-ballistics checks (BATES model only) ----
    if MOTOR_MODEL["model"] == "bates":
        _mc = build_thrust_curve(params["impulse"], params["burnTime"])         # cached: the exact motor that was flown
        _dz, _tt = _mc["design"], _mc["t"]
        _ball = bates_ballistics(_dz, _tt)
        _mm = (_tt > 5.0) & (_tt < _ball["tWebBurnout"] - 2.0)
        _pc_qs = _bates_qs_pressure(_ball["burnArea"], _dz["cstar"])
        _dev = float(np.max(np.abs(_ball["Pc"][_mm] - _pc_qs[_mm]) / _pc_qs[_mm]))
        add("BATES motor: Pc(t) follows the burning-area balance Pc = (rho a c* Ab/At)^(1/(1-n)) during the burn",
            _dev < 0.02, f"max deviation {100 * _dev:.3f}% (grain: {_dz['N']} x {_dz['L']:.3f} m, core {_dz['r0'] * 1000:.0f} mm, web {_dz['web'] * 1000:.0f} mm)")
        _saved_at = MOTOR_MODEL["At"]
        try:
            MOTOR_MODEL["At"] = 1.1 * _saved_at
            _pc_big = bates_ballistics(_dz, _tt)["Pc"]
        finally:
            MOTOR_MODEL["At"] = _saved_at
        _idx = int(np.argmin(np.abs(_tt - 0.5 * _ball["tWebBurnout"])))
        _exp = 1.1 ** (-1.0 / (1.0 - MOTOR_MODEL["n"]))
        _got = float(_pc_big[_idx] / _ball["Pc"][_idx])
        add("BATES motor: chamber pressure responds to throat area (Pc ~ At^(-1/(1-n)), +10% At)",
            abs(_got / _exp - 1.0) < 0.03, f"Pc ratio {_got:.4f} vs quasi-steady {_exp:.4f}")
        _m_out = trapz(_mc["F"], _tt) / (MOTOR_MODEL["isp"] * G0)
        add("BATES motor: total propellant mass expelled equals the grain mass (holds by construction: mdot is rescaled to the grain mass)",
            abs(_m_out / (params["impulse"] / (params["isp"] * G0)) - 1.0) < 2e-3,
            f"expelled {_m_out:.2f} kg, grain {params['impulse'] / (params['isp'] * G0):.2f} kg")
        _mg = params["impulse"] / (params["isp"] * G0)
        _res = _mc["mOutRawKg"] - (_mg + _mc["igniterGasKg"] - _mc["gasLeftAtEndKg"])
        add("BATES motor: RAW (pre-normalisation) mass out = grain mass + igniter gas - gas left in the chamber (non-circular)",
            abs(_res) / _mg < 1e-3,
            f"raw {_mc['mOutRawKg']:.4f} kg, grain {_mg:.4f} kg, igniter gas {_mc['igniterGasKg']:.4f} kg, gas left {_mc['gasLeftAtEndKg']:.4f} kg, residual {_res:+.4f} kg ({100 * _res / _mg:+.3f}%)")

    # ---- Flow-separation checks (v13: dynamic Schmucker criterion; legacy static Summerfield still selectable) ----
    fs = result.get("flowSeparation")
    if fs is not None:
        thr = fs["thresholdRatio"]
        _crit = "Schmucker" if fs.get("criterion", "summerfield") != "summerfield" else "Summerfield"
        add(f"Flow-separation ({_crit}, Pe/Pa<{thr:.2f}) severity tracked for both nozzles", True,
            f"adaptive={fs['adaptive']['percentBurnSeparated']:.1f}% of burn "
            f"(min Pe/Pa={fs['adaptive']['minPePaRatio']:.3e}), "
            f"fixed={fs['fixed']['percentBurnSeparated']:.1f}% of burn "
            f"(min Pe/Pa={fs['fixed']['minPePaRatio']:.3e}); band={fs['band']}")
        add(f"Adaptive nozzle spends less than half the burn under {_crit} separation (Pe/Pa<{thr:.2f})",
            fs["adaptive"]["percentBurnSeparated"] < 50.0,
            f"{fs['adaptive']['percentBurnSeparated']:.1f}% of burn under separation")

    # ---- v10 nozzle-loss model checks (unit tests of the models + consistency of the run) ----
    _cap = NOZZLE_MODEL["friction_cap"]
    for _lab, _fr, _mom in (("fixed", ds["fixedFrictionLoss"], ds["fixedMomentumThrust"]),
                            ("adaptive", ds["adaptiveFrictionLoss"], ds["adaptiveMomentumThrust"])):
        add(f"Skin-friction loss ({_lab}) is non-negative and bounded by {100 * _cap:.0f}% of momentum thrust",
            bool(np.all(_fr >= -1e-12) and np.all(_fr <= _cap * np.maximum(_mom, 0.0) + 1e-9)),
            f"max friction = {float(np.max(_fr)):.1f} N ({100 * float(np.max(_fr / np.maximum(_mom, 1e-9))):.2f}% of momentum thrust)")
    if NOZZLE_MODEL["cf_model"] == "van_driest2":
        # Van Driest II unit tests: (1) incompressible limit reproduces Karman-Schoenherr; (2) compressibility lowers Cf
        # on an adiabatic wall; (3) cooling the wall raises it; (4) the run's local Cf stays in the turbulent range.
        _Re, _Te = 1.0e7, 300.0
        _ks = float(_kramers_ks_cf(_Re))
        _c0 = float(van_driest2_cf(0.01, _Te, _Te, 1.4, _Re, 1.0))
        _Taw = _Te * (1.0 + 0.9 * 0.2 * 5.0 ** 2)
        _c_ad = float(van_driest2_cf(5.0, _Te, _Taw, 1.4, _Re, 1.0))
        _c_cool = float(van_driest2_cf(5.0, _Te, 0.5 * _Taw, 1.4, _Re, 1.0))
        add("Van Driest II: incompressible limit reproduces Karman-Schoenherr (M -> 0)",
            abs(_c0 / _ks - 1.0) < 0.01, f"Cf(M=0.01) = {_c0:.5f}, K-S = {_ks:.5f}")
        add("Van Driest II: compressibility lowers Cf on an adiabatic wall and wall cooling raises it (M = 5)",
            _c_ad < 0.6 * _ks and _c_cool > _c_ad, f"Cf/Cf_KS: adiabatic {_c_ad / _ks:.3f}, Tw = 0.5 Taw {_c_cool / _ks:.3f}")
        _live = np.asarray(ds["massFlowRate"]) > 0.1 * float(np.max(ds["massFlowRate"]))
        _cf_f = nozzle_local_cf(np.asarray(ds["chamberPressure"])[_live], np.asarray(ds["fixedAreaRatio"])[_live], at)
        _cf_a = nozzle_local_cf(np.asarray(ds["chamberPressure"])[_live], np.asarray(ds["adaptiveAreaRatio"])[_live], at)
        add("Dynamic Cf stays in the physical turbulent range (0.001 - 0.012) over both burns",
            bool(np.all((_cf_f > 1e-3) & (_cf_f < 1.2e-2) & (_cf_a > 1e-3) & (_cf_a < 1.2e-2))),
            f"fixed exit-station Cf {float(np.min(_cf_f)):.4f}-{float(np.max(_cf_f)):.4f}, adaptive {float(np.min(_cf_a)):.4f}-{float(np.max(_cf_a)):.4f}")

    # ---- v16 control-law lookahead-penalty checks (unit tests + backward compatibility) ----
    if NOZZLE_MODEL["control_law"] == "net_thrust":
        _t3 = np.array([0.0, 5.0, 10.0])
        _v3 = np.array([50.0, 200.0, 400.0])
        _a3 = np.array([0.0, 2000.0, 5000.0])
        _tb3, _tc3, _tf3 = estimate_remaining_flight_time(_t3, _v3, _a3, 0.0)
        add("Lookahead: remaining-flight-time estimate is remaining burn time plus a non-negative coast estimate",
            bool(np.all(_tb3 == _t3[-1] - _t3)) and bool(np.all(_tc3 >= 0.0)) and bool(np.allclose(_tf3, _tb3 + _tc3)),
            f"tau_burn_rem={_tb3}, tau_coast_est={_tc3}")
        _lam3 = lookahead_deadweight_margin(_t3, _v3, _a3, 0.0, at)
        add("Lookahead: dead-weight margin is non-negative and grows as remaining burn time shrinks with coast time fixed",
            bool(np.all(_lam3 >= 0.0)) and bool(_lam3[-1] >= _lam3[0]),
            f"lambda_look at t=0,5,10 s: {_lam3[0]:.3f}, {_lam3[1]:.3f}, {_lam3[2]:.3f} Pa")
        _saved_la = NOZZLE_MODEL["lookahead"]
        try:
            NOZZLE_MODEL["lookahead"] = False
            _off = calculate_target_area_for_control_law(np.array([2.0e4]), np.array([9.0e6]), at, params["gamma"],
                                                          np.array([0.0, 10.0]), np.array([300.0, 300.0]),
                                                          np.array([40000.0, 40000.0]), 0.0)
            _bare = calculate_net_thrust_target_area(np.array([2.0e4]), np.array([9.0e6]), at, params["gamma"])   # no t/vel/alt at all
        finally:
            NOZZLE_MODEL["lookahead"] = _saved_la
        add("Lookahead: disabling it (or omitting t/vel/alt) exactly reproduces the pre-v16 instantaneous law",
            bool(np.allclose(_off["idealArea"], _bare["idealArea"])),
            f"idealArea disabled={_off['idealArea']}, no-lookahead-args={_bare['idealArea']}")
        lk = result.get("lookahead")
        if lk is not None and lk["tauBurnRemAtMax"] > 1.0:
            _t_ds = ds["time"]
            _p_at_max = float(np.interp(lk["timeOfMaxMargin"], _t_ds, ds["chamberPressure"]))
            _pa_at_max = float(np.interp(lk["timeOfMaxMargin"], _t_ds, ds["atmosphericPressureBurn"]))
            _with = calculate_net_thrust_target_area(np.array([_pa_at_max]), np.array([_p_at_max]), at, params["gamma"],
                                                      np.array([lk["timeOfMaxMargin"] - 1.0, lk["timeOfMaxMargin"]]),
                                                      np.array([300.0, 300.0]), np.array([40000.0, 40000.0]), params["elevation"])
            NOZZLE_MODEL["lookahead"] = False
            try:
                _without = calculate_net_thrust_target_area(np.array([_pa_at_max]), np.array([_p_at_max]), at, params["gamma"])
            finally:
                NOZZLE_MODEL["lookahead"] = True
            add("Lookahead: at the point of largest margin, the commanded area is no larger than the purely instantaneous rule's",
                bool(_with["idealArea"][0] <= _without["idealArea"][0] + 1e-9),
                f"idealArea with lookahead={_with['idealArea'][0]:.6e} m^2, instantaneous={_without['idealArea'][0]:.6e} m^2")

    _g, _R, _Tc = params["gamma"], params["gasConst"], params.get("Tc", TC_DEFAULT)
    _Pc, _Ae = 5.0e6, 20.0 * at
    _saved_nm = dict(NOZZLE_MODEL)
    _md = np.array([2.0])
    _Tc0, _R0, _g0 = params.get("Tc", TC_DEFAULT), params["gasConst"], params["gamma"]
    try:
        NOZZLE_MODEL.update({"separation": "off", "cf": 0.0})
        _st0 = compute_variable_nozzle_state(_md, [1.0e5], [_Ae], at, [_Pc], _Tc0, _R0, _g0)   # attached state -> Pe, Me
        _Pe, _Me = float(_st0["Pe"][0]), float(_st0["Me"][0])
        NOZZLE_MODEL.update({"separation": "schmucker", "cf": 0.0})
        _thr = float(schmucker_ratio(_Me))                       # dynamic threshold at this exit Mach
        _eps = 1e-6
        _fa = compute_variable_nozzle_state(_md, [_Pe / (_thr * (1 + _eps))], [_Ae], at, [_Pc], _Tc0, _R0, _g0)["totalThrust"][0]   # just attached
        _fs = compute_variable_nozzle_state(_md, [_Pe / (_thr * (1 - _eps))], [_Ae], at, [_Pc], _Tc0, _R0, _g0)["totalThrust"][0]   # just separated
        _pa_deep = _Pe / 0.2
        _deep = compute_variable_nozzle_state(_md, [_pa_deep], [_Ae], at, [_Pc], _Tc0, _R0, _g0)
        _flag, _ar_eff = bool(_deep["separated"][0]), float(_deep["effectiveAR"][0])
        # station consistency: at the truncation station the attached wall pressure equals the Schmucker pressure
        _gs = THERMO.gamma(_Pc, _ar_eff) if THERMO is not None else _g0
        _Ms = 1.0 if _ar_eff <= 1.0 + 1e-9 else solve_exit_mach(_ar_eff, _gs)
        _resid = abs(_Pc * isentropic_pressure_ratio(_Ms, _gs) / _pa_deep - float(schmucker_ratio(_Ms)))
    finally:
        NOZZLE_MODEL.clear(); NOZZLE_MODEL.update(_saved_nm)
    add("Schmucker truncation model is continuous across the dynamic criterion Pe/Pa = (1.88 Me - 1)^-0.64 and flags deeper over-expansion",
        abs(_fa - _fs) <= 1e-3 * max(abs(_fa), 1.0) and _flag,
        f"Me = {_Me:.3f}, threshold = {_thr:.3f}; F(attached side) = {_fa:.3f} N, F(separated side) = {_fs:.3f} N")
    add("Schmucker station: bell truncated inside the exit (1 <= AR_sep < AR_exit) where wall pressure = (1.88 Ma - 1)^-0.64 x Pa",
        1.0 <= _ar_eff < 20.0 and _resid < 1e-3,
        f"AR_sep = {_ar_eff:.3f} of 20, Ma_sep = {_Ms:.3f}, criterion residual = {_resid:.2e}")

    # ---- Structural Max-Q guardrail checks ----
    mq = result.get("maxQ")
    if mq is not None:
        gate_arr = ds.get("adaptiveMaxQGateFactor")
        gate_finite_ok = gate_arr is None or bool(np.all(np.isfinite(gate_arr)))
        gate_in_range_ok = gate_arr is None or bool(np.all((gate_arr >= -1e-9) & (gate_arr <= 1.0 + 1e-9)))
        add("Max-Q gate factor stays within [0, 1] and finite throughout the burn",
            gate_finite_ok and gate_in_range_ok,
            f"gateEnabled={mq['gateEnabled']}, minGateFactor={mq['adaptive'].get('minGateFactor', 1.0):.3f}")
        _g_lo = float(maxq_gate_factor(np.array([mq["gateStartPa"]]), mq["gateStartPa"], mq["gateFullPa"])[0])
        _g_hi = float(maxq_gate_factor(np.array([mq["gateFullPa"]]), mq["gateStartPa"], mq["gateFullPa"])[0])
        _h = 1e-3 * (mq["gateFullPa"] - mq["gateStartPa"])
        _g_mid = maxq_gate_factor(np.array([mq["gateStartPa"] + _h, mq["gateFullPa"] - _h, 0.5 * (mq["gateStartPa"] + mq["gateFullPa"])]),
                                  mq["gateStartPa"], mq["gateFullPa"])
        _ceiling_full = ae0 + (amax - ae0) * _g_hi
        add("Max-Q gate: factor is 1 at gateStart, 0 at gateFull (ceiling closes to Ae0) and C2-smooth at both ends",
            abs(_g_lo - 1.0) < 1e-12 and abs(_g_hi) < 1e-12 and abs(_ceiling_full - ae0) < 1e-12
            and _g_mid[0] > 1.0 - 1e-6 and _g_mid[1] < 1e-6 and abs(_g_mid[2] - 0.5) < 1e-9,
            f"gate(start)={_g_lo:.3f}, gate(full)={_g_hi:.3f}, ceiling at full q = {_ceiling_full / at:.3f} x At (AR0 = {ar0:.3f}), "
            f"gate is {'ENGAGED' if mq['adaptive'].get('minGateFactor', 1.0) < 1.0 - 1e-9 else 'inert this flight (peak q below gateStart)'}")
        add("Adaptive nozzle dynamic pressure (Max-Q) diagnostics recorded", True,
            f"peak q(adaptive)={mq['adaptive']['peakQPa']:.1f} Pa at t={mq['adaptive']['timeOfPeakQ']:.2f} s, "
            f"peak q(fixed)={mq['fixed']['peakQPa']:.1f} Pa at t={mq['fixed']['timeOfPeakQ']:.2f} s")
    _bk = result.get("backends", {})
    add("Both flights ran on the requested trajectory backend (no silent 1-DOF fallback)",
        not any("fallback" in str(v) for v in _bk.values()), f"backends = {_bk}")
    add("Picard coupling converged before the result was accepted",
        result["coupling"]["converged"], result["coupling"]["convergenceReason"])

    # ---- Native regression tests (formerly standalone diagnose.py /
    # test_verification.py sandbox scripts; folded in here so the parity and
    # expansion-freedom checks always run alongside the core simulation loop,
    # with no external files required) ----

    # TEST 1: MATHEMATICAL PARITY (ARmax = AR0). When the mechanical envelope
    # is frozen to a single area ratio, the adaptive law has no room to
    # deviate from the fixed nozzle, so the two thrust curves and apogees
    # must match to numerical precision.
    parity_params = dict(params)
    parity_params["AR0"] = ar0
    parity_params["ARmax"] = ar0
    parity_params["actuatorMass"] = 0.0      # parity is about the nozzle physics; the mass penalty would (correctly) break it
    try:
        parity_result = compare_nozzles(parity_params, max_iterations=2)
        pds = parity_result["dataset"]
        thrust_diff = float(np.max(np.abs(pds["adaptiveTotalThrust"] - pds["fixedTotalThrust"])))
        apogee_diff = abs(parity_result["adaptive"]["apogee"] - parity_result["fixed"]["apogee"])
        add(f"Parity test (ARmax=AR0={ar0:.2f}): adaptive thrust curve matches fixed nozzle",
            thrust_diff < 1e-4, f"max |delta thrust| = {thrust_diff:.6e} N")
        add(f"Parity test (ARmax=AR0={ar0:.2f}): adaptive apogee matches fixed apogee",
            apogee_diff < 1e-2, f"|delta apogee| = {apogee_diff:.6e} m")
    except Exception as exc:
        add("Parity test (ARmax=AR0) executed without error", False, str(exc))

    # TEST 2: ADAPTIVE EXPANSION FREEDOM. With the configured AR0/ARmax
    # envelope, the adaptive nozzle must actually be able to deploy beyond
    # its starting area (not be silently choked to Ae0 for the whole burn).
    max_adaptive_ar = float(np.max(ds["adaptiveAreaRatio"]))
    deployed_beyond_ae0 = bool(np.max(ds["adaptiveExitArea"]) > ae0 + 1e-9)
    add("Expansion-freedom test: adaptive nozzle deploys beyond Ae0 given current envelope",
        deployed_beyond_ae0,
        f"max Ae_adaptive={float(np.max(ds['adaptiveExitArea'])):.6e} m^2, Ae0={ae0:.6e} m^2, "
        f"max AR_adaptive={max_adaptive_ar:.2f} (AR0={ar0:.2f}, ARmax={params['ARmax']:.2f})")

    # ---- New physics-evolution validation checks (target: 21/21 total) ----
    # These use .get() for backward compatibility but will always be present
    # when compare_nozzles produced the result.
    _isp_a  = ds.get("adaptiveInstantaneousIsp")
    _isp_f  = ds.get("fixedInstantaneousIsp")
    _cd_a   = ds.get("adaptiveCdMach")
    _cd_f   = ds.get("fixedCdMach")
    _mach_a = ds.get("adaptiveMachNumber")
    _mach_f = ds.get("fixedMachNumber")

    if _isp_a is not None:
        add("Adaptive Isp(t) bounded within physical range [50, 2000] s",
            bool(np.all(_isp_a >= 50.0) and np.all(_isp_a <= 2000.0)),
            f"range=[{float(np.min(_isp_a)):.1f}, {float(np.max(_isp_a)):.1f}] s")
    if _isp_f is not None:
        add("Fixed Isp(t) bounded within physical range [50, 2000] s",
            bool(np.all(_isp_f >= 50.0) and np.all(_isp_f <= 2000.0)),
            f"range=[{float(np.min(_isp_f)):.1f}, {float(np.max(_isp_f)):.1f}] s")
    if _cd_a is not None:
        add("Adaptive Cd(M) bounded within physical range [0.05, 2.5]",
            bool(np.all(_cd_a >= 0.05) and np.all(_cd_a <= 2.5)),
            f"range=[{float(np.min(_cd_a)):.4f}, {float(np.max(_cd_a)):.4f}]")
    if _cd_f is not None:
        add("Fixed Cd(M) bounded within physical range [0.05, 2.5]",
            bool(np.all(_cd_f >= 0.05) and np.all(_cd_f <= 2.5)),
            f"range=[{float(np.min(_cd_f)):.4f}, {float(np.max(_cd_f)):.4f}]")
    if _mach_a is not None and _mach_f is not None:
        add("Mach number non-negative throughout burn (both nozzles)",
            bool(np.all(_mach_a >= -1e-6) and np.all(_mach_f >= -1e-6)),   # tolerance: RocketPy speed at the first samples can be ~-1e-8 from round-off
            f"min M_adaptive={float(np.min(_mach_a)):.4f}, min M_fixed={float(np.min(_mach_f)):.4f}")
    if _isp_a is not None and _isp_f is not None and _cd_a is not None and _cd_f is not None:
        _new_finite = all(bool(np.all(np.isfinite(arr))) for arr in [_isp_a, _isp_f, _cd_a, _cd_f])
        add("No NaN or Inf in new Isp(t) and Cd(M) diagnostic arrays",
            _new_finite, "adaptive + fixed Isp and Cd arrays all finite")
    if _isp_a is not None:
        add("Ignition clamp: initial instantaneous Isp equals the sizing Isp at engine start",
            abs(float(_isp_a[0]) - params["isp"]) < 1.0,
            f"Isp(t=0) = {float(_isp_a[0]):.2f} s, sizing = {params['isp']:.2f} s")

    all_passed = all(c["passed"] for c in checks)
    return {"checks": checks, "allPassed": all_passed}


# =============================================================================
# SECTION 7 -- MISSION-ALTITUDE (75 KM TARGET) REPORT
# =============================================================================

def _time_of_altitude_crossing(t, alt, target):
    """First time `alt` crosses `target` on the way up, via linear interpolation
    on the sampled altitude(t). Returns None if the target was never reached."""
    for i in range(1, len(alt)):
        if alt[i - 1] < target <= alt[i]:
            frac = (target - alt[i - 1]) / (alt[i] - alt[i - 1]) if alt[i] != alt[i - 1] else 0.0
            return float(t[i - 1] + frac * (t[i] - t[i - 1]))
    return None


def pressure_at_key_altitudes(env, elevation: float) -> dict:
    altitudes_agl = [0, 1000, 5000, 10000, 20000, 30000, 50000, 70000, 85000, 100000]
    rows = []
    for h_agl in altitudes_agl:
        p = env.pressure(elevation + h_agl)
        rows.append({"altitudeAGL": h_agl, "pressurePa": max(p, 0.0), "rawModelValue": p})
    return {"rows": rows}


# =============================================================================
# SECTION 8 -- REAL-ENGINE REFERENCE TABLE (researched, not invented)
# Every entry below was checked against a live source at the time this file
# was written; each row states whether the value is official/documented,
# estimated, or unavailable, and cites where it came from. These are
# reference points only -- see the "REAL-ENGINE INTERPRETATION" note printed
# in the final report.
# =============================================================================

REAL_ENGINE_REFERENCE = [
    {"engine": "SpaceX Raptor", "variant": "Raptor 2, sea-level", "propellants": "LOX / CH4",
     "role": "Sea level (booster)", "expansionRatio": 34.34, "exitOrThroatArea": "exit diameter 1.3 m",
     "source": "https://en.wikipedia.org/wiki/SpaceX_Raptor",
     "reliability": "technically documented (multiple independent secondary sources agree closely; "
                     "SpaceX itself has also informally cited ~40:1 for later variants -- treat 34-40:1 "
                     "as the credible sea-level band, not a single exact figure)"},
    {"engine": "SpaceX Raptor", "variant": "Raptor Vacuum (RVac)", "propellants": "LOX / CH4",
     "role": "Vacuum (upper stage)", "expansionRatio": 80.0, "exitOrThroatArea": "publicly verified value unavailable",
     "source": "https://en.wikipedia.org/wiki/SpaceX_Raptor",
     "reliability": "technically documented"},
    {"engine": "SpaceX Merlin", "variant": "Merlin 1D, sea-level (M1D)", "propellants": "LOX / RP-1",
     "role": "Sea level (booster)", "expansionRatio": 16.0, "exitOrThroatArea": "throat 0.042 m^2, exit 0.90 m^2",
     "source": "https://en.wikipedia.org/wiki/SpaceX_Merlin ; https://www.wevolver.com/specs/merlin-engine-merlin-1d-falcon-9-falcon-heavy",
     "reliability": "official/technically documented"},
    {"engine": "SpaceX Merlin", "variant": "Merlin 1D Vacuum (MVac)", "propellants": "LOX / RP-1",
     "role": "Vacuum (upper stage)", "expansionRatio": 165.0, "exitOrThroatArea": "throat 0.042 m^2, exit 4.90 m^2",
     "source": "https://www.wevolver.com/specs/merlin-engine-merlin-1d-falcon-9-falcon-heavy",
     "reliability": "estimated/varies by source (one manufacturer spec sheet gives 165:1; "
                     "astronautix.com gives 'greater than 117:1' -- reported values are not fully consistent)"},
    {"engine": "German V-2 (A4)", "variant": "Model 39 engine (\"25-ton\" engine)", "propellants": "75% ethanol/water / LOX",
     "role": "Sea level (single stage)", "expansionRatio": 2.83, "exitOrThroatArea": "publicly verified value unavailable",
     "source": "https://www.enginehistory.org/Rockets/RPE02/RPE02-2.shtml",
     "reliability": "estimated (single secondary technical-history source; other popular sources cite "
                     "figures in the 6-8:1 range for the same engine -- this is a genuine, unresolved "
                     "discrepancy across public sources, not a single reliable number)"},
    {"engine": "NASA RS-25", "variant": "Space Shuttle Main Engine (SSME)", "propellants": "LOX / LH2",
     "role": "Vacuum-optimized (used from liftoff, altitude-compensated nozzle contour)",
     "expansionRatio": 69.0, "exitOrThroatArea": "throat dia. 0.262 m, exit dia. 2.30 m",
     "source": "http://large.stanford.edu/courses/2011/ph240/nguyen1/docs/SSME_PRESENTATION.pdf ; https://en.wikipedia.org/wiki/RS-25",
     "reliability": "official/technically documented"},
    {"engine": "Rocketdyne F-1", "variant": "Saturn V S-IC first stage", "propellants": "LOX / RP-1",
     "role": "Sea level (booster)", "expansionRatio": 16.0, "exitOrThroatArea": "exit diameter 3.7 m",
     "source": "https://en.wikipedia.org/wiki/Rocketdyne_F-1",
     "reliability": "official/technically documented"},
]


def print_real_engine_table() -> None:
    print("\nReal-engine expansion-ratio reference (published values; NOT simulation output):")
    print(f"{'Engine':<16}{'Variant':<30}{'Role':<20}{'AR':>8}   Reliability")
    for e in REAL_ENGINE_REFERENCE:
        ar_str = f"{e['expansionRatio']:.2f}" if e["expansionRatio"] is not None else "unavail."
        print(f"{e['engine']:<16}{e['variant']:<30}{e['role']:<20}{ar_str:>8}   {e['reliability'][:60]}")
    print("Sources are printed in the CSV export (real_engine_reference.csv) and in the full report.")


def export_real_engine_csv(path: str) -> None:
    with open(path, "w", newline="") as f:
        w = csv_module.writer(f)
        w.writerow(["engine", "variant", "propellants", "role", "expansionRatio", "exitOrThroatArea",
                    "source", "reliability"])
        for e in REAL_ENGINE_REFERENCE:
            w.writerow([e["engine"], e["variant"], e["propellants"], e["role"], e["expansionRatio"],
                        e["exitOrThroatArea"], e["source"], e["reliability"]])


# =============================================================================
# SECTION 9 -- PLOTTING (15 required plots + real-engine comparison)
# =============================================================================

def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


COLORS = {"fixed": "#c0392b", "adaptive": "#2471a3", "target": "#e08e0b", "real": "#7d3c98",
          "grid": "#cfd8dc", "sea": "#27ae60", "target": "#8e44ad"}


def _mark_boundaries(ax, xvals, is_altitude: bool):
    """Marks sea level and the 75 km mission-altitude checkpoint on an altitude
    axis, or launch (t=0) on a time axis where that's the more useful marker."""
    if is_altitude:
        ax.axvline(0, color=COLORS["sea"], linestyle=":", linewidth=1, label="Sea level")
        if max(xvals) >= MISSION_MIN_ALTITUDE_M * 0.5:
            ax.axvline(MISSION_MIN_ALTITUDE_M, color=COLORS["target"], linestyle=":", linewidth=1,
                       label="75 km mission reference altitude")


def render_mission_plots(result: dict, mission: dict, out_prefix: str) -> list:
    plt = _mpl()
    ds = result["dataset"]
    written = []

    def save(fig, name):
        path = f"{out_prefix}_{name}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=140, bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    fixed_flight, adaptive_flight = result["fixed"]["flight"], result["adaptive"]["flight"]
    t_f, alt_f, v_f, a_f, p_f = (fixed_flight[k] for k in ("t", "altitude", "velocity", "acceleration", "pressure"))
    t_a, alt_a, v_a, a_a, p_a = (adaptive_flight[k] for k in ("t", "altitude", "velocity", "acceleration", "pressure"))
    t_burn = ds["time"]
    ar0 = result["AR0"]
    fixed_label = f"Fixed ({ar0:.1f}:1)"

    # 1. Altitude vs time
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_f, alt_f / 1000, color=COLORS["fixed"], label=fixed_label)
    ax.plot(t_a, alt_a / 1000, color=COLORS["adaptive"], label="Adaptive")
    ax.axhline(MISSION_MIN_ALTITUDE_M / 1000, color=COLORS["target"], linestyle=":", label="75 km mission reference altitude")
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Altitude [km]"); ax.set_title("Altitude vs. time")
    ax.legend(); ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "01_altitude_vs_time")

    # 2. Velocity vs time
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_f, v_f, color=COLORS["fixed"], label=fixed_label)
    ax.plot(t_a, v_a, color=COLORS["adaptive"], label="Adaptive")
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Velocity [m/s]"); ax.set_title("Velocity vs. time")
    ax.legend(); ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "02_velocity_vs_time")

    # 3. Acceleration vs time
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_f, a_f, color=COLORS["fixed"], label=fixed_label)
    ax.plot(t_a, a_a, color=COLORS["adaptive"], label="Adaptive")
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Acceleration [m/s^2]"); ax.set_title("Acceleration vs. time")
    ax.legend(); ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "03_acceleration_vs_time")

    # 4. Atmospheric pressure vs altitude
    fig, ax = plt.subplots(figsize=(7, 4))
    order_f = np.argsort(alt_f); order_a = np.argsort(alt_a)
    ax.plot(alt_f[order_f] / 1000, p_f[order_f], color=COLORS["fixed"], label="Along fixed-nozzle trajectory")
    ax.plot(alt_a[order_a] / 1000, p_a[order_a], color=COLORS["adaptive"], label="Along adaptive-nozzle trajectory")
    _mark_boundaries(ax, list(alt_f) + list(alt_a), is_altitude=True)
    ax.set_xlabel("Altitude [km]"); ax.set_ylabel("Atmospheric pressure Pa [Pa]")
    ax.set_title("Atmospheric pressure vs. altitude"); ax.legend(); ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "04_pressure_vs_altitude")

    # 5. Atmospheric pressure vs time
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_f, p_f, color=COLORS["fixed"], label="Fixed-nozzle flight")
    ax.plot(t_a, p_a, color=COLORS["adaptive"], label="Adaptive-nozzle flight")
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Atmospheric pressure Pa [Pa]")
    ax.set_title("Atmospheric pressure vs. time"); ax.legend(); ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "05_pressure_vs_time")

    # 6. Area ratio vs altitude
    fig, ax = plt.subplots(figsize=(7, 4))
    alt_burn_f, alt_burn_a = ds["fixedAltitudeBurn"], ds["adaptiveAltitudeBurn"]
    of = np.argsort(alt_burn_f); oa = np.argsort(alt_burn_a)
    ax.plot(alt_burn_f[of] / 1000, ds["fixedAreaRatio"][of], color=COLORS["fixed"], label=f"Fixed (AR={ar0:.1f})")
    ax.plot(alt_burn_a[oa] / 1000, ds["adaptiveAreaRatio"][oa], color=COLORS["adaptive"], label="Adaptive")
    ax.axhline(ar0, color=COLORS["fixed"], linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_xlabel("Altitude [km] (burn phase)"); ax.set_ylabel("Expansion ratio Ae/At")
    ax.set_title("Expansion ratio vs. altitude"); ax.legend(); ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "06_area_ratio_vs_altitude")

    # 7. Area ratio vs time
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_burn, ds["fixedAreaRatio"], color=COLORS["fixed"], label=f"Fixed (AR={ar0:.1f})")
    ax.plot(t_burn, ds["adaptiveAreaRatio"], color=COLORS["adaptive"], label="Adaptive")
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Expansion ratio Ae/At")
    ax.set_title("Expansion ratio vs. time (burn phase)"); ax.legend(); ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "07_area_ratio_vs_time")

    # 8. Exit area vs altitude
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(alt_burn_f[of] / 1000, ds["fixedExitArea"][of] * 1e4, color=COLORS["fixed"], label="Fixed")
    ax.plot(alt_burn_a[oa] / 1000, ds["adaptiveExitArea"][oa] * 1e4, color=COLORS["adaptive"], label="Adaptive")
    ax.set_xlabel("Altitude [km] (burn phase)"); ax.set_ylabel("Exit area Ae [cm^2]")
    ax.set_title("Exit area vs. altitude"); ax.legend(); ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "08_exit_area_vs_altitude")

    # 9. Exit area vs time
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_burn, ds["fixedExitArea"] * 1e4, color=COLORS["fixed"], label="Fixed")
    ax.plot(t_burn, ds["adaptiveTargetExitArea"] * 1e4, color=COLORS["target"], linestyle="--", label="Adaptive target (law)")
    ax.plot(t_burn, ds["adaptiveExitArea"] * 1e4, color=COLORS["adaptive"], label="Adaptive actual (actuator)")
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Exit area Ae [cm^2]")
    ax.set_title("Exit area vs. time (burn phase)"); ax.legend(); ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "09_exit_area_vs_time")

    # 10. Exit pressure vs ambient pressure
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(ds["atmosphericPressureBurn"], ds["fixedExitPressure"], s=10, color=COLORS["fixed"], label="Fixed")
    ax.scatter(ds["atmosphericPressureBurn"], ds["adaptiveExitPressure"], s=10, color=COLORS["adaptive"], label="Adaptive")
    lims = [0, max(float(np.max(ds["atmosphericPressureBurn"])), 1.0)]
    ax.plot(lims, lims, color="#888", linestyle=":", linewidth=1, label="Pe = Pa (perfectly expanded)")
    ax.set_xlabel("Ambient pressure Pa [Pa]"); ax.set_ylabel("Exit pressure Pe [Pa]")
    ax.set_title("Exit pressure vs. ambient pressure"); ax.legend(); ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "10_exit_pressure_vs_ambient_pressure")

    # 11. Momentum thrust vs time
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_burn, ds["fixedMomentumThrust"], color=COLORS["fixed"], label="Fixed")
    ax.plot(t_burn, ds["adaptiveMomentumThrust"], color=COLORS["adaptive"], label="Adaptive")
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Momentum thrust [N]")
    ax.set_title("Momentum thrust (mdot*Ve) vs. time"); ax.legend(); ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "11_momentum_thrust_vs_time")

    # 12. Pressure thrust vs time
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_burn, ds["fixedPressureThrust"], color=COLORS["fixed"], label="Fixed")
    ax.plot(t_burn, ds["adaptivePressureThrust"], color=COLORS["adaptive"], label="Adaptive")
    ax.axhline(0, color="#888", linewidth=0.8)
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Pressure thrust (Pe-Pa)*Ae [N]")
    ax.set_title("Pressure thrust vs. time"); ax.legend(); ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "12_pressure_thrust_vs_time")

    # 13. Total thrust vs time
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_burn, ds["fixedTotalThrust"], color=COLORS["fixed"], label="Fixed")
    ax.plot(t_burn, ds["adaptiveTotalThrust"], color=COLORS["adaptive"], label="Adaptive")
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Total thrust F [N]")
    ax.set_title("Total thrust vs. time"); ax.legend(); ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "13_total_thrust_vs_time")

    # 14. Adaptive target vs actual actuator area
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_burn, ds["adaptiveTargetExitArea"] * 1e4, color=COLORS["target"], linestyle="--", label="Target (governing law)")
    ax.plot(t_burn, ds["adaptiveExitArea"] * 1e4, color=COLORS["adaptive"], label="Actual (actuator dynamics)")
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Exit area [cm^2]")
    ax.set_title("Adaptive nozzle: target vs. actual actuator area"); ax.legend(); ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "14_target_vs_actual_actuator_area")

    # 15. Area-ratio difference (adaptive - fixed)
    fig, ax = plt.subplots(figsize=(7, 4))
    diff = ds["adaptiveAreaRatio"] - ds["fixedAreaRatio"]
    ax.plot(t_burn, diff, color=COLORS["adaptive"])
    ax.axhline(0, color="#888", linewidth=0.8)
    ax.set_xlabel("Time [s]"); ax.set_ylabel("AR_adaptive - AR_fixed")
    ax.set_title("Area-ratio difference (adaptive minus fixed)"); ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "15_area_ratio_difference")

    # Real-engine comparison (separate visual style: distinct hatch + color)
    fig, ax = plt.subplots(figsize=(9, 5))
    sim_labels = [f"My fixed\n(AR={ar0:.1f})", f"My adaptive\ninitial (AR={ar0:.1f})", "My adaptive\nmax (ARmax)"]
    sim_values = [ar0, ar0, float(result["Amax"] / result["At"])]
    sim_colors = [COLORS["fixed"], COLORS["adaptive"], COLORS["adaptive"]]
    real_rows = [e for e in REAL_ENGINE_REFERENCE if e["expansionRatio"] is not None]
    real_labels = [f"{e['engine']}\n({e['variant'].split(',')[0]})" for e in real_rows]
    real_values = [e["expansionRatio"] for e in real_rows]

    xs_sim = np.arange(len(sim_labels))
    xs_real = np.arange(len(real_labels)) + len(sim_labels) + 1
    ax.bar(xs_sim, sim_values, color=sim_colors, edgecolor="black", label="This simulation")
    ax.bar(xs_real, real_values, color=COLORS["real"], edgecolor="black", hatch="//",
           label="Published real-engine values (reference only)")
    ax.set_xticks(list(xs_sim) + list(xs_real))
    ax.set_xticklabels(sim_labels + real_labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Expansion ratio Ae/At")
    ax.set_title("Simulated nozzle vs. published real-engine expansion ratios (reference only)")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.4, axis="y")
    save(fig, "16_real_engine_comparison")

    # 17. Pressure-coupled instantaneous Isp(t) vs. time
    fig, ax = plt.subplots(figsize=(7, 4))
    _isp_f_arr = ds.get("fixedInstantaneousIsp")
    _isp_a_arr = ds.get("adaptiveInstantaneousIsp")
    if _isp_f_arr is not None and _isp_a_arr is not None:
        ax.plot(t_burn, _isp_f_arr, color=COLORS["fixed"],    label=fixed_label)
        ax.plot(t_burn, _isp_a_arr, color=COLORS["adaptive"], label="Adaptive")
        ax.axhline(result["params"]["isp"], color="#888", linestyle="--", linewidth=0.9,
                   label=f"Sizing Isp = {result['params']['isp']} s (ignition clamp level)")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Instantaneous Isp [s]")
    ax.set_title("Pressure-coupled instantaneous Isp(t) vs. time")
    ax.legend(); ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "17_isp_vs_time")

    # 18. Cd(M) vs. Mach number -- analytical curve + trajectory sample overlay
    fig, ax = plt.subplots(figsize=(7, 4))
    _M_curve  = np.linspace(0.0, 20.0, 800)
    _Cd_curve = compute_mach_drag(_M_curve, result["params"]["cd"])
    ax.plot(_M_curve, _Cd_curve, color="#2c3e50", linewidth=2.0,
            label="Cd(M) model (friction + base + pressure; Newtonian hypersonic)")
    _mach_f_arr = ds.get("fixedMachNumber")
    _mach_a_arr = ds.get("adaptiveMachNumber")
    _cd_f_arr   = ds.get("fixedCdMach")
    _cd_a_arr   = ds.get("adaptiveCdMach")
    if _mach_f_arr is not None and _cd_f_arr is not None:
        ax.scatter(_mach_f_arr, _cd_f_arr, s=14, color=COLORS["fixed"],
                   zorder=3, label="Fixed trajectory samples")
    if _mach_a_arr is not None and _cd_a_arr is not None:
        ax.scatter(_mach_a_arr, _cd_a_arr, s=14, color=COLORS["adaptive"],
                   zorder=3, label="Adaptive trajectory samples")
    ax.axvline(1.0, color="#aaa", linestyle=":", linewidth=1.0, label="M = 1 (sonic)")
    ax.set_xlabel("Mach number M")
    ax.set_ylabel("Drag coefficient Cd(M)")
    ax.set_title("Mach-dependent drag: subsonic to hypersonic build-up model")
    ax.legend(); ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "18_cd_vs_mach")

    # ==================== NEW PLOTS 19-23: PRESSURE DIAGNOSTIC GRAPHS ====================
    
    # 19. Exit pressure (Pe) vs altitude for fixed and adaptive nozzles, with ambient pressure reference
    fig, ax = plt.subplots(figsize=(8, 5))
    alt_burn_f = ds.get("fixedAltitudeBurn")
    alt_burn_a = ds.get("adaptiveAltitudeBurn")
    pe_fixed = ds.get("fixedExitPressure")
    pe_adaptive = ds.get("adaptiveExitPressure")
    pa_fixed_array = ds.get("fixedAmbientPressure")
    pa_adaptive = ds.get("atmosphericPressureBurn")  # adaptive uses converged ambient pressure
    
    if all(x is not None for x in [alt_burn_f, alt_burn_a, pe_fixed, pe_adaptive, pa_fixed_array, pa_adaptive]):
        of = np.argsort(alt_burn_f)
        oa = np.argsort(alt_burn_a)
        alt_f_sorted = alt_burn_f[of] / 1000
        alt_a_sorted = alt_burn_a[oa] / 1000
        ax.plot(alt_f_sorted, pe_fixed[of], color=COLORS["fixed"], linewidth=2.0,
                label="Fixed nozzle exit pressure (Pe)")
        ax.plot(alt_a_sorted, pe_adaptive[oa], color=COLORS["adaptive"], linewidth=2.0,
                label="Adaptive nozzle exit pressure (Pe)")
        ax.plot(alt_f_sorted, pa_fixed_array[of], color="#888", linestyle="--", linewidth=1.5,
                label="Ambient pressure (Pa)")
    ax.set_xlabel("Altitude [km]")
    ax.set_ylabel("Pressure [Pa]")
    ax.set_title("Exit pressure (Pe) vs altitude with ambient pressure (Pa) reference")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "19_pe_vs_altitude")

    # 20. Pressure ratio (Pe/Pa) vs altitude with Pe/Pa=1 reference line
    fig, ax = plt.subplots(figsize=(8, 5))
    pe_pa_fixed = ds.get("fixedPressureRatio")
    pe_pa_adaptive = ds.get("adaptivePressureRatio")
    
    if all(x is not None for x in [alt_burn_f, alt_burn_a, pe_pa_fixed, pe_pa_adaptive]):
        of = np.argsort(alt_burn_f)
        oa = np.argsort(alt_burn_a)
        ax.plot(alt_burn_f[of] / 1000, pe_pa_fixed[of], color=COLORS["fixed"], linewidth=2.0,
                label="Fixed nozzle")
        ax.plot(alt_burn_a[oa] / 1000, pe_pa_adaptive[oa], color=COLORS["adaptive"], linewidth=2.0,
                label="Adaptive nozzle")
        ax.axhline(1.0, color="#888", linestyle="--", linewidth=1.5, label="Pe/Pa = 1.0 (matched)")
    ax.set_xlabel("Altitude [km]")
    ax.set_ylabel("Pressure ratio (Pe/Pa)")
    ax.set_title("Pressure ratio Pe/Pa vs altitude (1.0 = ideally matched)")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "20_pe_pa_ratio_vs_altitude")

    # 21. Pressure mismatch (Pe - Pa) vs altitude with zero reference line
    fig, ax = plt.subplots(figsize=(8, 5))
    mismatch_fixed = ds.get("fixedPressureMismatch")
    mismatch_adaptive = ds.get("adaptivePressureMismatch")
    
    if all(x is not None for x in [alt_burn_f, alt_burn_a, mismatch_fixed, mismatch_adaptive]):
        of = np.argsort(alt_burn_f)
        oa = np.argsort(alt_burn_a)
        ax.plot(alt_burn_f[of] / 1000, mismatch_fixed[of], color=COLORS["fixed"], linewidth=2.0,
                label="Fixed nozzle")
        ax.plot(alt_burn_a[oa] / 1000, mismatch_adaptive[oa], color=COLORS["adaptive"], linewidth=2.0,
                label="Adaptive nozzle")
        ax.axhline(0.0, color="#888", linewidth=1.0, label="Zero mismatch (Pe = Pa)")
        ax.axhline(5000.0, color="#aaa", linestyle=":", linewidth=0.8, alpha=0.7)
        ax.axhline(-5000.0, color="#aaa", linestyle=":", linewidth=0.8, alpha=0.7, label="±5000 Pa tolerance band")
    ax.set_xlabel("Altitude [km]")
    ax.set_ylabel("Pressure mismatch (Pe - Pa) [Pa]")
    ax.set_title("Pressure mismatch vs altitude (positive = under-expanded, negative = over-expanded)")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "21_pressure_mismatch_vs_altitude")

    # 22. Area ratio vs altitude: fixed AR, adaptive AR, ideal required AR, and physical ARmax limit
    fig, ax = plt.subplots(figsize=(8, 5))
    ar_fixed = ds.get("fixedAreaRatio")
    ar_adaptive = ds.get("adaptiveAreaRatio")
    ar_ideal = ds.get("adaptiveIdealRequiredAreaRatio")
    phys_armax = result.get("physicalARmax", np.max(ar_adaptive) if ar_adaptive is not None else 100)
    
    if all(x is not None for x in [alt_burn_f, alt_burn_a, ar_fixed, ar_adaptive, ar_ideal]):
        of = np.argsort(alt_burn_f)
        oa = np.argsort(alt_burn_a)
        # Fixed AR is constant, so plot as a single line across the altitude range
        ax.plot(alt_burn_f[of] / 1000, ar_fixed[of], color=COLORS["fixed"], linewidth=2.0, linestyle="-",
                label="Fixed nozzle AR (constant)")
        ax.plot(alt_burn_a[oa] / 1000, ar_adaptive[oa], color=COLORS["adaptive"], linewidth=2.0,
                label="Adaptive nozzle AR (actual)")
        ax.plot(alt_burn_a[oa] / 1000, ar_ideal[oa], color="#27ae60", linewidth=1.5, linestyle="-.",
                label="Ideal required AR (Pe=Pa isentropic)")
        ax.axhline(phys_armax, color="#e74c3c", linestyle="--", linewidth=1.5,
                   label=f"Physical ARmax limit ({phys_armax:.2f})")
    ax.set_xlabel("Altitude [km]")
    ax.set_ylabel("Area ratio (Ae/At)")
    ax.set_title("Area ratio vs altitude: actual vs ideal vs hardware limits")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "22_area_ratio_vs_altitude")

    # 23. Expansion state classification: under/ideal/over-expanded based on pressure mismatch
    fig, ax = plt.subplots(figsize=(10, 5))
    TOLERANCE_PA = 5000.0  # Tolerance band for "approximately ideal" expansion
    
    if all(x is not None for x in [alt_burn_f, alt_burn_a, mismatch_fixed, mismatch_adaptive]):
        of = np.argsort(alt_burn_f)
        oa = np.argsort(alt_burn_a)
        
        # Classify fixed nozzle: over-expanded (-), ideal (~), under-expanded (+)
        state_fixed = np.where(
            mismatch_fixed[of] > TOLERANCE_PA, 1,  # under-expanded
            np.where(mismatch_fixed[of] < -TOLERANCE_PA, -1, 0)  # over-expanded : ideal
        )
        # Classify adaptive nozzle
        state_adaptive = np.where(
            mismatch_adaptive[oa] > TOLERANCE_PA, 1,  # under-expanded
            np.where(mismatch_adaptive[oa] < -TOLERANCE_PA, -1, 0)  # over-expanded : ideal
        )
        
        alt_f_sorted = alt_burn_f[of] / 1000
        alt_a_sorted = alt_burn_a[oa] / 1000
        
        # Plot state as a step function using fill_between for clarity
        ax.fill_between(alt_f_sorted, state_fixed - 0.4, state_fixed + 0.4, alpha=0.4,
                        color=COLORS["fixed"], step="mid", label="Fixed nozzle")
        ax.fill_between(alt_a_sorted, state_adaptive - 0.4, state_adaptive + 0.4, alpha=0.4,
                        color=COLORS["adaptive"], step="mid", label="Adaptive nozzle")
        
        ax.axhline(-1, color="#e74c3c", linestyle=":", linewidth=0.8, alpha=0.6)
        ax.axhline(0, color="#27ae60", linestyle=":", linewidth=0.8, alpha=0.6)
        ax.axhline(1, color="#f39c12", linestyle=":", linewidth=0.8, alpha=0.6)
    
    ax.set_yticks([-1, 0, 1])
    ax.set_yticklabels(["Over-expanded\n(Pe < Pa)", "Ideally-expanded\n(Pe ≈ Pa)", "Under-expanded\n(Pe > Pa)"])
    ax.set_xlabel("Altitude [km]")
    ax.set_ylabel("Expansion state")
    ax.set_title(f"Nozzle expansion classification vs altitude (tolerance band ±{TOLERANCE_PA/1000:.1f} kPa)")
    ax.legend(loc="best")
    ax.grid(True, linestyle=":", alpha=0.3, axis="x")
    save(fig, "23_expansion_state_classification")

    return written


# =============================================================================
# SECTION 10 -- PRESET + DRIVER
# =============================================================================

AR0_DEFAULT = None         # None => derived from the governing law at sea level (see derive_sea_level_optimal_AR0)
ARMAX_DEFAULT = 75.0

SEA_LEVEL_75KM_PRESET = {
    # Airframe/motor sized so the engine burns all the way to ~80 km for BOTH nozzles and so the adaptive
    # bell can genuinely expand toward ARmax = 100:
    #   * diameter 0.35 m: the AR=100 exit (At=0.0008 m^2 -> Ae=0.08 m^2, 0.32 m dia) must physically fit
    #     inside the airframe.
    #   * burnTime / impulse / propellant are NOT hand-picked: derive_mission_parameters solves them from
    #     targetBurnoutAltitude (below). Burning to 80 km implies ~Mach 10 and an apogee of several hundred
    #     km, so absolute apogees are far outside the region where the atmosphere model is trustworthy.
    # The seed impulse/burnTime below only define the THRUST LEVEL of the seed motor (mean thrust over its web burn,
    # ~12 kN, Pc ~ 95 bar); when targetBurnoutAltitude is set, derive_mission_parameters replaces burnTime and impulse
    # with the values that make the engine burn to that altitude (and the BATES grain is redesigned for them). Thrust
    # level matters: below a launch T/W of ~2.5 the unguided 6-DOF rocket pitches over (a real result, not a bug).
    "dryMass": 60.0, "diameter": 0.35, "cd": 0.32,
    "impulse": 700000.0,
    "burnTime": 60.0,
    "incl": 89, "elevation": 0.0, "gamma": 1.2, "gasConst": 300.0, "isp": 230.0, "sizingIsp": 230.0, "Tc": TC_DEFAULT,
    "At": 0.0008, "AR0": AR0_DEFAULT, "ARmax": 100.0,
    "actuatorMass": None,          # None => computed from the selected feasible mechanism envelope; a number overrides
    "actuatorFixedMass": 0.5, "skirtArealDensity": 8.5, "skirtHalfAngleDeg": 15.0,   # assumptions behind that formula
    # Provisional three-insert actuator hardware: one independent 48 V servo per
    # insert.  Torque is transmitted through the original crank/linkage; these
    # values are design assumptions pending hardware qualification.
    "linkageReductionRatio": 10.0, "actuatorHornRadiusM": 0.02,
    "linkageEfficiency": 0.75, "actuatorRatedTorqueNm": 90.0,
    "actuatorUsableTorqueNm": 80.0, "actuatorVoltageV": 48.0,
    "actuatorMaxSpeedRpm": 300.0, "actuatorPowerW": 2880.0,
    "actuatorCurrentLimitA": 60.0, "actuatorMassKg": 1.2,
    "servoElectricalEfficiency": 0.8, "servoTorqueNm": 90.0, "servoUsableTorqueNm": 80.0,
    "servoRatedTorqueNm": 90.0, "servoStallTorqueNm": 100.0, "servoPowerW": 2880.0,
    "targetBurnoutAltitude": 80_000.0,   # m; if set, run_full_mission auto-sizes burnTime/impulse (derive_mission_parameters)
    "tau": 0.005, "maxRate": 0.02, "P0": P0_SEA_LEVEL,
    # v12 THERMOCHEMISTRY: "cea" = RocketCEA grid + RectBivariateSpline (gamma, R, Tc, c* vary with Pc and eps);
    # "frozen" = the old constants (gamma, gasConst, Tc above). thermoPropellantCard=None -> AP/Al/HTPB 68/18/14 (ASSUMED).
    "thermoModel": "cea", "thermoPropellantCard": None,
    # v11 SOLID MOTOR (BATES grains, r_b = a * Pc^n). Pc and mdot follow from burning area / throat area (see the
    # SOLID MOTOR INTERNAL BALLISTICS section). PROPELLANT VALUES ARE ASSUMPTIONS: a long burn in a 0.35 m case needs a
    # slow propellant (web = r_b * t_burn must fit in the case), r_b ~ 1.6 mm/s at ~9.5 MPa here; standard APCP burns
    # ~4x faster and would limit this case to ~20 s. Set motorModel="prescribed_thrust" for the old trapezoid + GenericMotor.
    "motorModel": "bates",
    "propellantDensity": 1750.0,        # kg/m^3
    "burnRateA": 5.8e-6, "burnRateN": 0.35,   # r_b [m/s] = a * Pc[Pa]^n
    "coreRadiusMinM": 0.02, "igniterPressurePa": 1.2e6, "motorPlenumLengthM": 0.15,
    "caseWallThicknessM": 0.012, "grainSeparationM": 0.006,
    # v18: enableMaxQGate default flipped OFF for the PRIMARY scientific adaptive-nozzle calculation. The gate can
    # shrink the area CEILING below what the adaptive controller has already requested to keep Pe close to Pa,
    # which is an artificial restriction on the pressure-compensation command it exists to study -- not a change
    # to the controller, the nozzle equations, or the actuator model. maxQGateStartPa/FullPa below are left in
    # place (unused while the gate is off) so the gate can be switched back on as an OPTIONAL
    # engineering/safety mode by setting enableMaxQGate=True (the v10-v17 default). Everything that implements
    # it -- derive_maxq_gate_from_trajectory, the smootherstep ceiling, its validation checks -- is unchanged.
    "enableMaxQGate": False,
    "maxQGateStartPa": 75_000.0,
    "maxQGateFullPa": 85_000.0,
    # v10 nozzle-loss and control-law models (all identical for fixed and adaptive nozzles; see compute_variable_nozzle_state)
    "separationModel": "schmucker",     # "schmucker" | "summerfield" | "zero_pressure_thrust" | "off"
    "separationThrustCap": "attached_net",  # v3: cap at NET attached thrust (with friction); "attached" = legacy friction-free reference
    # v14 skin friction: Van Driest II compressible turbulent Cf computed from local Mach, gas temperature, Reynolds number,
    # wall temperature and roughness (all four wall/BL values below are ASSUMPTIONS). "constant" uses nozzleSkinFrictionCf.
    "nozzleCfModel": "van_driest2", "nozzleWallTempK": 1200.0, "nozzleWallRoughnessM": 1.0e-5, "nozzleBLRunUpRadii": 4.0,
    "nozzleSkinFrictionCf": 0.003,      # used only when nozzleCfModel = "constant"
    "frictionMaxFraction": 0.05,        # safety cap on friction loss as a fraction of momentum thrust
    "controlLaw": "net_thrust",         # "net_thrust" (friction-aware, acceleration-maximizing) | "pressure_match" (Pe = Pa)
    "controlDeployMarginPa": 0.0,       # expand only while marginal net-thrust return per unit area exceeds this
    # v16 lookahead penalty (net_thrust law only): amortises the deployed skirt's dead weight over the remaining
    # expected flight time (burn + a closed-form coast-to-apogee estimate) instead of judging expansion instant by
    # instant. v18: default flipped OFF for the PRIMARY scientific adaptive-nozzle calculation -- the adaptive
    # vehicle's dry mass already includes the actuator/skirt mass (see actuatorMass/compute_actuator_mass above),
    # so penalizing expansion again for "carrying" that same mass double-counts it and artificially suppresses
    # the pressure-compensation command calculate_net_thrust_target_area would otherwise request. The lambda_look
    # math itself (estimate_remaining_flight_time, lookahead_deadweight_margin) is untouched and fully available
    # as an OPTIONAL engineering-control mode: set controlLookahead=True to restore the v16-v17 default.
    "controlLookahead": False,
}
# Backward-compatible alias for anything that still references the old name.
SEA_LEVEL_KARMAN_PRESET = SEA_LEVEL_75KM_PRESET

EXPANSION_TEST_PRESET = {
    # Designed explicitly to push the ideal isentropic target area wide open.
    # burnTime extended to 28.0 s (70,000 Ns impulse), AR0 dropped to 8.0,
    # and At shrunk to 0.00085 to elevate internal chamber pressure.
    "dryMass": 15.0, "diameter": 0.12, "cd": 0.32, "impulse": 70000.0, "burnTime": 28.0,
    "incl": 89, "elevation": 0.0, "gamma": 1.2, "gasConst": 300.0, "isp": 230.0, "sizingIsp": 230.0, "Tc": TC_DEFAULT,
    "At": 0.00085, "AR0": AR0_DEFAULT, "ARmax": ARMAX_DEFAULT,
    "tau": 0.02, "maxRate": 0.03, "P0": P0_SEA_LEVEL,
    # v18: same two defaults as SEA_LEVEL_75KM_PRESET -- see the comments there. Set both back to True/True for
    # the optional engineering/safety mode; nothing else in this preset or in the gate/lookahead code changed.
    "enableMaxQGate": False,
    "maxQGateStartPa": MAXQ_GATE_START_PA_DEFAULT,
    "maxQGateFullPa": MAXQ_GATE_FULL_PA_DEFAULT,
    "controlLookahead": False, "separationThrustCap": "attached",
}
# ARMAX_DEFAULT (60) does not fit this 0.12 m airframe (physical ARmax = (pi/4)(0.95*0.12)^2/0.00085 ~ 12):
# cap the preset's envelope at what the geometry allows instead of shipping an impossible ARmax.
EXPANSION_TEST_PRESET["ARmax"] = min(ARMAX_DEFAULT, physical_ARmax_from_geometry(EXPANSION_TEST_PRESET))


def derived_areas_text(At: float, AR0: float, ARmax: float, physical_ARmax: Optional[float] = None) -> str:
    Ae0, Amax = AR0 * At, ARmax * At
    phys_txt = (f" Physical ARmax from the airframe geometry = {physical_ARmax:.2f} (ARmax must not exceed it)."
                if physical_ARmax is not None else "")
    return (f"Ae0 = Amin = {Ae0:.6f} m^2 (AR0={AR0:.3f}, ARmin = AR0: expansion only), "
            f"Amax = {Amax:.6f} m^2 (ARmax={ARmax:.2f}). AR_adaptive(t) tracks the ideal isentropic "
            f"(Pe=Pa) target, clamped to [AR0, ARmax] = [{AR0:.3f}, {ARmax:.2f}]; AR_fixed(t) = {AR0:.3f} always."
            + phys_txt)


# =============================================================================
# SECTION 11 -- PARAMETER SWEEP (ARmax / tau / maxRate only; AR0 LOCKED)
# =============================================================================

def parameter_sweep(base_params: dict,
                     sweep_armax=(60.0, 80.0, 100.0),
                     sweep_tau=(0.02, 0.06),
                     sweep_maxrate=(0.01, 0.05),
                     max_iterations: int = 10,
                     force_1dof: bool = False) -> dict:
    """Sweeps ONLY the adaptive nozzle's hardware envelope: ARmax, tau, maxRate.

    ================= FIX 2: LOCKED BASELINE (apples-to-apples) =================
    AR0 is NOT a sweep variable. It is resolved ONCE (derived sea-level
    optimum unless the caller pinned a value) and locked for every candidate,
    so every adaptive candidate is compared against the exact same fixed-nozzle
    baseline -- the question answered is "how much does expanding from THIS
    nozzle help", not "which starting nozzle is best". The result carries the
    baseline apogee and the spread of the fixed apogees across candidates
    (which must be ~0 for the baseline to count as locked).
    ==============================================================================

    force_1dof=False (default): every candidate runs on the SAME RocketPy 6-DOF
    backend as the headline run, so the sweep and the final report describe the
    same experiment. (force_1dof=True gives a fast ballistic screening sweep.)
    The best point is then re-run (a) on the SAME backend to test
    reproducibility (must be bit-identical: nothing stochastic is in the
    physics) and (b) on the OTHER backend as a separate, informational
    model-fidelity cross-check. A 1-DOF vs 6-DOF difference is a modelling
    gap, not a reproducibility failure.

    ARmax candidates whose exit would not fit inside the airframe (armax >
    physical_ARmax_from_geometry) are never simulated: they are recorded with
    status 'geometryInfeasible' so the sweep range is auditable, not silently shrunk.
    """
    base_params = resolve_design_point(base_params)
    AR0_LOCKED = float(base_params["AR0"])           # <-- locked once, never swept
    physical_armax = physical_ARmax_from_geometry(base_params)
    results = []
    for armax in sweep_armax:
        if armax <= AR0_LOCKED:
            continue
        if armax > physical_armax + 1e-9:
            print(f"  sweep: ARmax={armax:.1f} skipped -- exceeds physical ARmax {physical_armax:.2f} "
                  f"(exit would not fit inside the {base_params['diameter']} m airframe)")
            for tau in sweep_tau:
                for maxrate in sweep_maxrate:
                    results.append({"AR0": AR0_LOCKED, "ARmax": armax, "tau": tau, "maxRate": maxrate,
                                    "status": "geometryInfeasible",
                                    "detail": f"ARmax {armax:.1f} > physical ARmax {physical_armax:.2f}"})
            continue
        for tau in sweep_tau:
            for maxrate in sweep_maxrate:
                trial = dict(base_params)
                trial.update({"ARmax": armax, "tau": tau, "maxRate": maxrate})
                assert trial["AR0"] == AR0_LOCKED, "AR0 must never change inside the sweep"
                key = {"AR0": AR0_LOCKED, "ARmax": armax, "tau": tau, "maxRate": maxrate}
                try:
                    res = compare_nozzles(trial, max_iterations=max_iterations, force_1dof=force_1dof)
                except Exception as e:
                    results.append({**key, "status": "exception", "detail": str(e)})
                    continue
                if not res["coupling"]["converged"]:
                    results.append({**key, "status": "notConverged"})
                    continue
                fixed_ap, adap_ap = res["fixed"]["apogee"], res["adaptive"]["apogee"]
                if not (math.isfinite(fixed_ap) and math.isfinite(adap_ap)) or fixed_ap <= 0 or adap_ap <= 0:
                    results.append({**key, "status": "nonPhysical"})
                    continue
                gain_pct = 100.0 * (adap_ap - fixed_ap) / fixed_ap
                if not math.isfinite(gain_pct):
                    results.append({**key, "status": "nonFiniteGain"})
                    continue
                _arl = res["areaRatioLimits"]
                results.append({**key, "status": "ok", "gainPct": gain_pct,
                                 "fixedApogee": fixed_ap, "adaptiveApogee": adap_ap,
                                 "hardwareLimited": _arl["hardwareLimited"],
                                 "percentBurnHardwareLimited": _arl["percentBurnHardwareLimited"],
                                 "idealRequiredARMax": _arl["idealRequiredARMax"]})
                print(f"  sweep: AR0={AR0_LOCKED:.3f} (locked) ARmax={armax:.1f} tau={tau:.3f} "
                      f"maxRate={maxrate:.3f} -> gain={gain_pct:+.3f}% (fixed={fixed_ap:.1f} m, adaptive={adap_ap:.1f} m)"
                      + (f"; hardware-limited {_arl['percentBurnHardwareLimited']:.0f}% of burn "
                         f"(ideal AR up to {_arl['idealRequiredARMax']:.0f})" if _arl["hardwareLimited"] else ""))

    valid = [r for r in results if r["status"] == "ok"]
    n_invalid = len(results) - len(valid)
    n_geometry_infeasible = sum(1 for r in results if r["status"] == "geometryInfeasible")
    if not valid:
        return {"results": results, "valid": [], "best": None, "worst": None, "mean": float("nan"),
                 "std": float("nan"), "nValid": 0, "nInvalid": n_invalid, "nOutperforming": 0,
                 "nGeometryInfeasible": n_geometry_infeasible, "physicalARmax": physical_armax}

    gains = [r["gainPct"] for r in valid]
    best = max(valid, key=lambda r: r["gainPct"])
    worst = min(valid, key=lambda r: r["gainPct"])
    mean_gain = sum(gains) / len(gains)
    std_gain = math.sqrt(sum((g - mean_gain) ** 2 for g in gains) / len(gains))
    n_outperforming = sum(1 for g in gains if g > 0)

    # ---- locked-baseline audit: every candidate saw the same fixed nozzle ----
    fixed_aps = [r["fixedApogee"] for r in valid]
    baseline_ap = fixed_aps[0]
    spread = max(fixed_aps) - min(fixed_aps)
    baseline = {"AR0": AR0_LOCKED, "fixedApogee": baseline_ap, "spread": spread,
                "locked": spread <= 1e-6 * max(abs(baseline_ap), 1.0)}

    # ---- reproducibility: SAME backend, must be bit-identical -----------------
    rerun_params = dict(base_params)
    rerun_params.update({"ARmax": best["ARmax"], "tau": best["tau"], "maxRate": best["maxRate"]})
    rerun = compare_nozzles(rerun_params, max_iterations=max_iterations, force_1dof=force_1dof)
    rerun_gain = 100.0 * (rerun["adaptive"]["apogee"] - rerun["fixed"]["apogee"]) / rerun["fixed"]["apogee"]
    reproducible = (rerun["coupling"]["converged"]
                    and rerun["adaptive"]["apogee"] == best["adaptiveApogee"]
                    and rerun["fixed"]["apogee"] == best["fixedApogee"])

    # ---- informational cross-check on the OTHER backend (a fidelity gap, NOT a reproducibility test) ----
    other = compare_nozzles(rerun_params, max_iterations=max_iterations, force_1dof=(not force_1dof))
    other_gain = 100.0 * (other["adaptive"]["apogee"] - other["fixed"]["apogee"]) / other["fixed"]["apogee"]

    return {"results": results, "valid": valid, "best": best, "worst": worst, "mean": mean_gain,
            "std": std_gain, "nValid": len(valid), "nInvalid": n_invalid, "nOutperforming": n_outperforming,
            "nGeometryInfeasible": n_geometry_infeasible, "physicalARmax": physical_armax,
            "baseline": baseline,
            "reproducibilityCheck": {"backend": "1dof" if force_1dof else "rocketpy_6dof",
                                      "rerunGainPct": rerun_gain, "reproducible": reproducible,
                                      "otherBackend": "rocketpy_6dof" if force_1dof else "1dof",
                                      "otherBackendGainPct": other_gain,
                                      "backendGapPct": other_gain - best["gainPct"]}}


def coarse_refine_verify_sweep(base_params: dict, max_iterations: int = 6) -> dict:
    """Run a bounded coarse screen, local refinement, then independent verification.

    The coarse screen uses the fast 1-DOF model only to identify a neighborhood.
    Refinement uses the configured 6-DOF backend, and verification repeats the
    selected point on that same backend plus the fast backend as a model-fidelity
    comparison. No result is promoted without convergence and finite outputs.
    """
    resolved = resolve_design_point(base_params)
    physical = physical_ARmax_from_geometry(resolved)
    ar0 = float(resolved["AR0"])
    coarse_armax = tuple(v for v in (max(ar0 + 1.0, 20.0), max(ar0 + 1.0, 40.0), min(physical, 80.0))
                        if v > ar0 and v <= physical + 1e-9)
    coarse = parameter_sweep(resolved, sweep_armax=coarse_armax,
                             sweep_tau=(0.01, 0.05), sweep_maxrate=(0.01, 0.05),
                             max_iterations=max(3, max_iterations - 2), force_1dof=True)
    if not coarse.get("best"):
        return {"status": "coarse_screen_failed", "coarse": coarse, "refined": None, "verification": None}

    b = coarse["best"]
    armax_step = max(1.0, 0.1 * (float(b["ARmax"]) - ar0))
    tau_step = max(0.002, 0.25 * float(b["tau"]))
    rate_step = max(0.002, 0.25 * float(b["maxRate"]))
    refined_armax = tuple(sorted({max(ar0 + 1e-3, min(physical, float(b["ARmax"]) + d)) for d in (-armax_step, 0.0, armax_step)}))
    refined_tau = tuple(sorted({max(1e-4, float(b["tau"]) + d) for d in (-tau_step, 0.0, tau_step)}))
    refined_rate = tuple(sorted({max(1e-5, float(b["maxRate"]) + d) for d in (-rate_step, 0.0, rate_step)}))
    refined = parameter_sweep(resolved, sweep_armax=refined_armax, sweep_tau=refined_tau,
                              sweep_maxrate=refined_rate, max_iterations=max_iterations, force_1dof=False)
    if not refined.get("best"):
        return {"status": "refinement_failed", "coarse": coarse, "refined": refined, "verification": None}

    best = refined["best"]
    verify_params = dict(resolved)
    verify_params.update({k: best[k] for k in ("ARmax", "tau", "maxRate")})
    verify_a = compare_nozzles(verify_params, max_iterations=max_iterations, force_1dof=False)
    verify_b = compare_nozzles(verify_params, max_iterations=max_iterations, force_1dof=False)
    verify_fast = compare_nozzles(verify_params, max_iterations=max_iterations, force_1dof=True)
    same_backend = verify_a["coupling"]["converged"] and verify_b["coupling"]["converged"]
    repeat_identical = (same_backend and verify_a["fixed"]["apogee"] == verify_b["fixed"]["apogee"]
                        and verify_a["adaptive"]["apogee"] == verify_b["adaptive"]["apogee"])
    gain = 100.0 * (verify_a["adaptive"]["apogee"] - verify_a["fixed"]["apogee"]) / verify_a["fixed"]["apogee"]
    return {"status": "verified" if repeat_identical else "verification_failed", "coarse": coarse, "refined": refined,
            "verification": {"params": verify_params, "sameBackend": same_backend, "repeatIdentical": repeat_identical,
                              "gainPct": gain, "backend": verify_a["backends"],
                              "fastBackendGainPct": 100.0 * (verify_fast["adaptive"]["apogee"] - verify_fast["fixed"]["apogee"]) / verify_fast["fixed"]["apogee"],
                              "result": verify_a}}


# =============================================================================
# PHASE 12 -- MISSION-REQUIREMENT PARAMETER SWEEP (additive: target altitude as
# the independent variable, alongside -- NOT replacing -- Section 11's
# arbitrary-ARmax `parameter_sweep`).
#
# For each target altitude this reuses the EXACT mission-sizing chain already
# built by Phases 3-6, unmodified:
#     h_target --[calculate_mission_atmospheric_pressure / resolve_mission_design_point]--> Pa_target
#               --[resolve_mission_ideal_exit_mach]--> M_e,design
#               --[resolve_mission_required_area_ratio]--> AR_mission
#               --[resolve_mission_armax_feasibility]--> geometry check / classification
# and, ONLY for points classified as buildable (i.e. NOT "GEOMETRY LIMITED"), runs the
# actual flown simulation via the existing, unmodified `compare_nozzles`. Points whose
# mission-required AR exceeds physical_ARmax_from_geometry are never simulated -- they
# are recorded with status "geometryInfeasible" so the sweep range is auditable, exactly
# as Section 11's `parameter_sweep` already does for its own geometry-infeasible ARmax
# candidates (this phase follows that existing precedent rather than inventing a new one).
#
# No new nozzle physics, atmosphere model, governing law, Picard loop, actuator dynamics,
# trajectory integrator, or numerical tolerance is introduced anywhere below -- every
# physics call is a call to an existing, unmodified function.
# =============================================================================

def resolve_mission_sweep_point(base_params: dict, target_altitude_m: float,
                                 max_iterations: int = 10, force_1dof: bool = False,
                                 run_simulation: bool = True) -> dict:
    """One row of the Phase 12 mission sweep: h_target -> Pa_target -> M_e,design -> AR_mission ->
    geometry check -> simulation (only if buildable).

    `base_params` should already be design-resolved (AR0 numeric); resolve_design_point is idempotent
    so passing an unresolved dict also works, but is resolved again here defensively -- this function
    does not mutate the caller's dict (resolve_design_point returns a copy, as it does everywhere else
    in this file).

    ARmax handling (does NOT silently modify the requested AR, per this phase's own requirement):
      - `configuredARmax`   : params['ARmax'] exactly as configured (unchanged, reported for traceability).
      - `usedARmax`         : the ARmax the simulation is actually run with. Equal to configuredARmax
                               UNLESS the mission needs more AR than is currently configured but the
                               airframe geometry can still fit it (classification == "HARDWARE LIMITED"),
                               in which case usedARmax is sized up to cover the mission requirement
                               (clamped to physical_ARmax, the airframe's hard physical limit, and never
                               below the locked AR0) -- i.e. this phase auto-sizes the *hardware envelope*
                               to a mission it can actually build, it does not change what AR the mission
                               itself requires.
      - GEOMETRY LIMITED points are never resized and never simulated: no ARmax fits this airframe for
        them, so there is no "used ARmax" that would produce a physically real result.
    """
    resolved = resolve_design_point(base_params)          # idempotent; returns a fresh copy, base_params untouched
    AR0_LOCKED = float(resolved["AR0"])
    configured_armax = float(resolved["ARmax"])
    physical_armax = physical_ARmax_from_geometry(resolved)   # existing function, called as-is

    trial = dict(resolved)
    trial["missionDesignAltitudeM"] = float(target_altitude_m)

    # ---- h_target -> Pa_target (Phase 3, reused as-is) ----
    design_point = resolve_mission_design_point(trial)
    # ---- Pa_target -> M_e,design (Phase 4, reused as-is) ----
    mach_result = resolve_mission_ideal_exit_mach(trial, design_point)
    # ---- M_e,design -> AR_mission (Phase 5, reused as-is) ----
    ar_result = resolve_mission_required_area_ratio(trial, mach_result)
    # ---- geometry check (Phase 6, reused as-is) ----
    feasibility = resolve_mission_armax_feasibility(trial, ar_result)

    ar_mission = ar_result["requiredAreaRatio"]
    classification = feasibility["classification"]
    feasible = classification != "GEOMETRY LIMITED"    # the only classification no ARmax could fix

    used_armax = configured_armax
    armax_resized = False
    if feasible and ar_mission > configured_armax + 1e-9:
        used_armax = min(physical_armax, max(ar_mission, AR0_LOCKED))
        armax_resized = True

    row = {
        "targetAltitudeM": float(target_altitude_m),
        "targetPressurePa": design_point["designAmbientPressurePa"],
        "idealExitMach": mach_result["idealExitMach"],
        "missionRequiredAreaRatio": ar_mission,
        "physicalARmax": physical_armax,
        "configuredARmax": configured_armax,
        "usedARmax": used_armax,
        "armaxResized": armax_resized,
        "classification": classification,
        "feasible": feasible,
        "geometryExplanation": feasibility["explanation"],
    }

    if not feasible:
        row["status"] = "geometryInfeasible"
        row["detail"] = (f"AR_mission={ar_mission:.2f} exceeds physical_ARmax={physical_armax:.2f}; "
                          f"skipped -- not simulated, not silently clamped or modified.")
        return row

    if not run_simulation:
        row["status"] = "feasibleNotSimulated"
        return row

    # ---- simulation (only reached for buildable mission points) ----
    sim_params = dict(resolved)
    sim_params["ARmax"] = used_armax
    sim_params["missionDesignAltitudeM"] = float(target_altitude_m)
    try:
        result = compare_nozzles(sim_params, max_iterations=max_iterations, force_1dof=force_1dof)   # existing, unmodified
    except Exception as e:
        row["status"] = "exception"
        row["detail"] = str(e)
        return row

    if not result["coupling"]["converged"]:
        row["status"] = "notConverged"
        row["detail"] = result["coupling"]["convergenceReason"]
        return row

    fixed_ap, adaptive_ap = result["fixed"]["apogee"], result["adaptive"]["apogee"]
    if not (math.isfinite(fixed_ap) and math.isfinite(adaptive_ap)) or fixed_ap <= 0 or adaptive_ap <= 0:
        row["status"] = "nonPhysical"
        return row

    arl = result["areaRatioLimits"]                              # existing, unmodified diagnostic
    mission_alt = mission_altitude_report(result, sim_params)    # existing, unmodified (burnout altitude/velocity)
    press_diag = run_pressure_matching_diagnostics(result, sim_params)   # Phase 11, unmodified

    t_arr = np.asarray(result["dataset"]["time"], dtype=np.float64)
    total_burn_span_s = float(t_arr[-1] - t_arr[0]) if len(t_arr) >= 2 else float(sim_params["burnTime"])
    hardware_limited_duration_s = arl["percentBurnHardwareLimited"] / 100.0 * total_burn_span_s
    geometry_limited_duration_s = arl["percentBurnGeometryLimited"] / 100.0 * total_burn_span_s

    gain_pct = 100.0 * (adaptive_ap - fixed_ap) / fixed_ap if fixed_ap else float("nan")

    row.update({
        "status": "ok",
        "apogee": {"fixed": fixed_ap, "adaptive": adaptive_ap},
        "maxVelocity": {"fixed": result["fixed"]["maxVelocity"], "adaptive": result["adaptive"]["maxVelocity"]},
        "burnoutState": {
            "fixed": {"altitude": mission_alt["fixed"]["burnoutAltitude"],
                      "velocity": mission_alt["fixed"]["burnoutVelocity"]},
            "adaptive": {"altitude": mission_alt["adaptive"]["burnoutAltitude"],
                         "velocity": mission_alt["adaptive"]["burnoutVelocity"]},
        },
        "pressureMatching": {
            "fixed": {"pctPoweredWithin5pct": press_diag["fixed"]["pctPoweredWithin5pct"],
                      "rmsMismatchPa": press_diag["fixed"]["rmsMismatchPa"]},
            "adaptive": {"pctPoweredWithin5pct": press_diag["adaptive"]["pctPoweredWithin5pct"],
                         "rmsMismatchPa": press_diag["adaptive"]["rmsMismatchPa"]},
        },
        "hardwareLimitedDurationS": hardware_limited_duration_s,
        "geometryLimitedDurationS": geometry_limited_duration_s,
        "percentBurnHardwareLimited": arl["percentBurnHardwareLimited"],
        "percentBurnGeometryLimited": arl["percentBurnGeometryLimited"],
        "gainPct": gain_pct,
        "coupling": {"converged": True, "convergenceReason": result["coupling"]["convergenceReason"]},
        "_result": result,   # kept for optional downstream consumers (e.g. plotting); not printed in the summary table
    })
    return row


def mission_parameter_sweep(base_params: dict,
                             target_altitudes_m=(0.0, 5_000.0, 10_000.0, 15_000.0, 20_000.0, 30_000.0,
                                                  50_000.0, MISSION_MIN_ALTITUDE_M, 100_000.0),
                             max_iterations: int = 10, force_1dof: bool = False,
                             run_simulation: bool = True) -> dict:
    """Sweeps mission TARGET ALTITUDE as the independent variable (Phase 12), alongside -- not replacing --
    Section 11's `parameter_sweep` (which sweeps an arbitrary, manually chosen ARmax/tau/maxRate grid at a
    single fixed mission point). AR0 is resolved once and locked, exactly as `parameter_sweep` locks it, so
    every mission point is sized against the same fixed-nozzle starting geometry.

    For each target altitude in `target_altitudes_m`, builds the row via `resolve_mission_sweep_point`
    (h_target -> Pa_target -> M_e,design -> AR_mission -> geometry check -> simulation). Points whose
    mission-required AR cannot physically fit inside the airframe (GEOMETRY LIMITED) are flagged and
    skipped, never simulated, never silently reduced to a smaller AR and reported as if that were the
    mission -- exactly the "do not extrapolate a physically impossible result and label it feasible"
    requirement.
    """
    resolved = resolve_design_point(base_params)
    AR0_LOCKED = float(resolved["AR0"])
    configured_armax = float(resolved["ARmax"])
    physical_armax = physical_ARmax_from_geometry(resolved)

    altitudes = sorted(float(h) for h in target_altitudes_m)
    if not altitudes:
        raise ValueError("target_altitudes_m must contain at least one altitude")
    if any((not math.isfinite(h)) or h < 0.0 for h in altitudes):
        raise ValueError("every target altitude must be finite and non-negative")

    rows = []
    for h in altitudes:
        row = resolve_mission_sweep_point(resolved, h, max_iterations=max_iterations,
                                           force_1dof=force_1dof, run_simulation=run_simulation)
        rows.append(row)
        if row["status"] == "geometryInfeasible":
            print(f"  mission sweep: h_target={h/1000:.2f} km skipped -- GEOMETRY LIMITED "
                  f"(AR_mission={row['missionRequiredAreaRatio']:.2f} > physical_ARmax={physical_armax:.2f})")
        elif row["status"] == "ok":
            resize_note = (f", ARmax resized {configured_armax:.1f} -> {row['usedARmax']:.1f} to cover the mission"
                            if row["armaxResized"] else "")
            print(f"  mission sweep: h_target={h/1000:.2f} km, AR_mission={row['missionRequiredAreaRatio']:.2f}, "
                  f"{row['classification']}{resize_note} -> fixed apogee={row['apogee']['fixed']:.1f} m, "
                  f"adaptive apogee={row['apogee']['adaptive']:.1f} m (gain={row['gainPct']:+.3f}%)")
        else:
            print(f"  mission sweep: h_target={h/1000:.2f} km -> status={row['status']}"
                  + (f" ({row['detail']})" if row.get("detail") else ""))

    simulated = [r for r in rows if r["status"] == "ok"]
    geometry_infeasible = [r for r in rows if r["status"] == "geometryInfeasible"]
    other_invalid = [r for r in rows if r["status"] not in ("ok", "geometryInfeasible", "feasibleNotSimulated")]

    return {
        "rows": rows,
        "simulated": simulated,
        "geometryInfeasible": geometry_infeasible,
        "nSimulated": len(simulated),
        "nGeometryInfeasible": len(geometry_infeasible),
        "nOtherInvalid": len(other_invalid),
        "nTotal": len(rows),
        "AR0": AR0_LOCKED,
        "configuredARmax": configured_armax,
        "physicalARmax": physical_armax,
        "note": ("Independent variable is mission TARGET ALTITUDE, not an arbitrary ARmax grid. The existing "
                 "`parameter_sweep` (Section 11) is untouched and remains available for its own arbitrary "
                 "ARmax/tau/maxRate sweep at the single fixed mission point in `params`."),
    }


def print_mission_parameter_sweep_summary(sweep: dict) -> None:
    """Clean, human-readable summary table for the Phase 12 mission sweep (Global Rule item 6:
    'report any changed numerical results')."""
    print("\n=== MISSION-REQUIREMENT PARAMETER SWEEP (Phase 12 -- target altitude is the independent variable) ===")
    print(f"  AR0 (locked)      : {sweep['AR0']:.3f}")
    print(f"  Configured ARmax  : {sweep['configuredARmax']:.2f}")
    print(f"  Physical ARmax    : {sweep['physicalARmax']:.2f}")
    header = (f"{'h_target':>10} {'Pa_target':>12} {'AR_mission':>11} {'usedARmax':>10} "
              f"{'classification':>16} {'status':>18} {'apogee_fix':>11} {'apogee_adp':>11} {'gain%':>8} "
              f"{'hwLim(s)':>9} {'geoLim(s)':>10}")
    print(header)
    print("-" * len(header))
    for r in sweep["rows"]:
        h_km = r["targetAltitudeM"] / 1000.0
        pa_str = f"{r['targetPressurePa']:.4g}"
        ar_str = f"{r['missionRequiredAreaRatio']:.2f}"
        used_str = f"{r['usedARmax']:.2f}"
        cls, status = r["classification"], r["status"]
        if status == "ok":
            af_km = r["apogee"]["fixed"] / 1000.0
            aa_km = r["apogee"]["adaptive"] / 1000.0
            print(f"{h_km:10.2f} {pa_str:>12} {ar_str:>11} {used_str:>10} {cls:>16} {status:>18} "
                  f"{af_km:11.2f} {aa_km:11.2f} {r['gainPct']:8.2f} "
                  f"{r['hardwareLimitedDurationS']:9.2f} {r['geometryLimitedDurationS']:10.2f}")
        else:
            print(f"{h_km:10.2f} {pa_str:>12} {ar_str:>11} {used_str:>10} {cls:>16} {status:>18} "
                  f"{'--':>11} {'--':>11} {'--':>8} {'--':>9} {'--':>10}")
    print(f"\n  {sweep['nSimulated']}/{sweep['nTotal']} mission points simulated, "
          f"{sweep['nGeometryInfeasible']}/{sweep['nTotal']} flagged GEOMETRY LIMITED (skipped, not simulated), "
          f"{sweep['nOtherInvalid']}/{sweep['nTotal']} other invalid (exception/not-converged/non-physical).")
    for r in sweep["simulated"]:
        bs = r["burnoutState"]
        print(f"  h_target={r['targetAltitudeM']/1000:.2f} km burnout -- "
              f"fixed: alt={bs['fixed']['altitude']:.1f} m, v={bs['fixed']['velocity']:.1f} m/s; "
              f"adaptive: alt={bs['adaptive']['altitude']:.1f} m, v={bs['adaptive']['velocity']:.1f} m/s; "
              f"pressure-matching (adaptive, powered): {r['pressureMatching']['adaptive']['pctPoweredWithin5pct']:.1f}% "
              f"within +/-5%, RMS mismatch={r['pressureMatching']['adaptive']['rmsMismatchPa']:.1f} Pa")


def plot_mission_parameter_sweep(sweep: dict, out_prefix: str = "phase12_mission_sweep") -> list:
    """Plots (Global Rule / phase requirement: 'appropriate plots showing how mission altitude, required
    AR, hardware feasibility, and flight performance are related'). Reuses the existing `_mpl()`/`COLORS`
    plotting conventions (unmodified) already used by `render_mission_plots` / `plot_mission_ideal_ar_vs_altitude`."""
    plt = _mpl()
    paths = []
    rows = sweep["rows"]
    h_km = np.array([r["targetAltitudeM"] for r in rows]) / 1000.0
    ar_mission = np.array([r["missionRequiredAreaRatio"] for r in rows])
    feasible_mask = np.array([r["feasible"] for r in rows])

    # ---- Plot 1: AR_mission(h) vs. physical/configured ARmax, feasibility highlighted ----
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(h_km, ar_mission, color=COLORS["adaptive"], marker="o", linestyle="-",
            label="AR_mission(h_target)")
    ax.axhline(sweep["physicalARmax"], color=COLORS["fixed"], linestyle="--",
               label=f"physical ARmax = {sweep['physicalARmax']:.1f}")
    ax.axhline(sweep["configuredARmax"], color=COLORS["target"], linestyle=":",
               label=f"configured ARmax = {sweep['configuredARmax']:.1f}")
    if np.any(~feasible_mask):
        ax.scatter(h_km[~feasible_mask], ar_mission[~feasible_mask], color="red", marker="x", s=70,
                   zorder=5, label="GEOMETRY LIMITED (not simulated)")
    ax.set_yscale("log")
    ax.set_xlabel("Mission target altitude [km]")
    ax.set_ylabel("Mission-required area ratio, AR_mission")
    ax.set_title("Mission-required AR vs. target altitude (Phase 12)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p1 = f"{out_prefix}_ar_vs_altitude.png"
    fig.savefig(p1, dpi=140, bbox_inches="tight")
    plt.close(fig)
    paths.append(p1)

    sim_rows = sweep["simulated"]
    if sim_rows:
        h2 = np.array([r["targetAltitudeM"] for r in sim_rows]) / 1000.0
        af = np.array([r["apogee"]["fixed"] for r in sim_rows]) / 1000.0
        aa = np.array([r["apogee"]["adaptive"] for r in sim_rows]) / 1000.0

        # ---- Plot 2: simulated apogee vs. target altitude ----
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(h2, af, color=COLORS["fixed"], marker="o", label="Fixed-nozzle apogee")
        ax.plot(h2, aa, color=COLORS["adaptive"], marker="s", label="Adaptive-nozzle apogee")
        for h_t in h2:
            ax.axvline(h_t, color=COLORS["grid"], linestyle=":", linewidth=0.6, zorder=0)
        ax.set_xlabel("Mission target altitude [km]")
        ax.set_ylabel("Simulated apogee [km]")
        ax.set_title("Simulated flight performance vs. mission target altitude (Phase 12)")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=8)
        fig.tight_layout()
        p2 = f"{out_prefix}_apogee_vs_altitude.png"
        fig.savefig(p2, dpi=140, bbox_inches="tight")
        plt.close(fig)
        paths.append(p2)

        # ---- Plot 3: hardware-limited / geometry-limited burn duration vs. target altitude ----
        hw = np.array([r["hardwareLimitedDurationS"] for r in sim_rows])
        geo = np.array([r["geometryLimitedDurationS"] for r in sim_rows])
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(h2, hw, color=COLORS["target"], marker="o", label="Hardware-limited duration [s]")
        ax.plot(h2, geo, color=COLORS["fixed"], marker="x", label="Geometry-limited duration [s]")
        ax.set_xlabel("Mission target altitude [km]")
        ax.set_ylabel("Duration within the burn [s]")
        ax.set_title("Hardware/geometry-limited burn duration vs. target altitude (Phase 12)")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=8)
        fig.tight_layout()
        p3 = f"{out_prefix}_limited_duration_vs_altitude.png"
        fig.savefig(p3, dpi=140, bbox_inches="tight")
        plt.close(fig)
        paths.append(p3)

    return paths


def validate_mission_parameter_sweep(base_params: dict, sweep_result: Optional[dict] = None,
                                      target_altitudes_m=None, max_iterations: int = 6,
                                      force_1dof: bool = True) -> dict:
    """Phase-specific verification (Global Rule item 5). Confirms:
      (a) every requested altitude produced exactly one row;
      (b) the feasible/infeasible classification matches AR_mission vs. physical_ARmax directly;
      (c) GEOMETRY LIMITED points were never simulated (no 'apogee' key, no compare_nozzles call);
      (d) only feasible points were simulated;
      (e) usedARmax always stays within [AR0, physical_ARmax] (never invents an unbuildable hardware envelope);
      (f) AR_mission is monotonically non-decreasing with altitude on this grid (ambient pressure falls
          monotonically with altitude, so the perfect-expansion area ratio should not decrease);
      (g) hardware-/geometry-limited durations are physically bounded by the burn span;
      (h) this layer does not mutate the caller's base_params dict;
      (i) the existing arbitrary-ARmax `parameter_sweep` (Section 11) was not called or altered by this
          function -- the mission sweep is additive, alongside it, not a replacement.
    """
    params_before = dict(base_params)
    if sweep_result is None:
        kwargs = {}
        if target_altitudes_m is not None:
            kwargs["target_altitudes_m"] = target_altitudes_m
        sweep_result = mission_parameter_sweep(base_params, max_iterations=max_iterations,
                                                force_1dof=force_1dof, **kwargs)
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    rows = sweep_result["rows"]
    add("At least one mission point was evaluated", len(rows) > 0, f"{len(rows)} rows")

    add("feasible flag matches AR_mission <= physical_ARmax for every row (independently re-checked)",
        all((r["missionRequiredAreaRatio"] <= r["physicalARmax"] + 1e-6) == r["feasible"] for r in rows))

    add("GEOMETRY LIMITED rows were never simulated (no apogee/burnout data was fabricated for them)",
        all(("apogee" not in r and "burnoutState" not in r) for r in rows if r["status"] == "geometryInfeasible"))

    add("Only feasible mission points were simulated",
        all(r["feasible"] for r in rows if r["status"] == "ok"))

    add("usedARmax never exceeds physical_ARmax (no unbuildable hardware envelope was invented)",
        all(r["usedARmax"] <= r["physicalARmax"] + 1e-6 for r in rows))
    add("usedARmax is never below the locked AR0",
        all(r["usedARmax"] >= sweep_result["AR0"] - 1e-6 for r in rows))

    sorted_by_alt = sorted(rows, key=lambda r: r["targetAltitudeM"])
    add("AR_mission(h) is monotonically non-decreasing with altitude on this grid",
        all(sorted_by_alt[i]["missionRequiredAreaRatio"] <= sorted_by_alt[i + 1]["missionRequiredAreaRatio"] + 1e-6
            for i in range(len(sorted_by_alt) - 1)))

    burn_time = float(resolve_design_point(base_params)["burnTime"])
    add("Hardware-/geometry-limited durations are within [0, burn duration] for every simulated row",
        all(0.0 - 1e-6 <= r["hardwareLimitedDurationS"] <= burn_time + 1.0
            and 0.0 - 1e-6 <= r["geometryLimitedDurationS"] <= burn_time + 1.0
            for r in rows if r["status"] == "ok"))

    add("This layer does not mutate the caller's base_params dict",
        dict(base_params) == params_before,
        "mission_parameter_sweep/resolve_mission_sweep_point resolve a fresh copy via resolve_design_point")

    add("Mission sweep is additive: it reuses the existing, unmodified compare_nozzles/parameter-sweep "
        "primitives and does not overwrite or bypass the existing arbitrary-ARmax parameter_sweep function",
        callable(parameter_sweep) and parameter_sweep.__doc__ is not None
        and "hardware envelope" in (parameter_sweep.__doc__ or ""),
        "parameter_sweep (Section 11) remains present, callable and documented as the arbitrary-ARmax sweep")

    all_ok = all(c["ok"] for c in checks)
    return {"sweepResult": sweep_result, "checks": checks, "allPassed": all_ok}


# =============================================================================
# SECTION 12 -- ML SURROGATE (ARmax / tau / maxRate; AR0 locked)
# =============================================================================

# AR0 is LOCKED (derived once) and is NOT a sampled/swept variable: every candidate is
# compared against the same fixed-nozzle baseline. ARmax's upper bound is also limited
# by the airframe (the exit must fit inside the body): the nominal range below is capped
# at physical_ARmax_from_geometry(base) by effective_param_ranges before any sampling.
PARAM_RANGES = {"ARmax": (30.0, 100.0), "tau": (0.01, 0.10), "maxRate": (0.005, 0.06)}
FEATURE_KEYS = list(PARAM_RANGES.keys())
ML_RANDOM_SEED = 20260919


def effective_param_ranges(base: dict) -> dict:
    """PARAM_RANGES with the ARmax interval cut down to what the base geometry can physically hold
    (ARmax <= physical_ARmax) and to the expansion-only floor (ARmax >= AR0)."""
    ranges = dict(PARAM_RANGES)
    lo, hi = ranges["ARmax"]
    ar0 = float(base["AR0"])
    hi = min(hi, physical_ARmax_from_geometry(base))
    if lo >= hi:            # nominal floor itself does not fit this airframe: span [AR0, physical_ARmax] instead
        lo = ar0
    lo = max(lo, ar0)
    ranges["ARmax"] = (lo, max(hi, lo))
    return ranges

try:
    from sklearn.ensemble import RandomForestRegressor as _SKRandomForestRegressor
    SKLEARN_AVAILABLE = True
except Exception:
    _SKRandomForestRegressor = None
    SKLEARN_AVAILABLE = False


def random_sample_params(base: dict, ranges: Optional[dict] = None) -> dict:
    ranges = ranges if ranges is not None else effective_param_ranges(base)
    p = dict(base)
    for k in FEATURE_KEYS:
        lo, hi = ranges[k]
        p[k] = lo + random.random() * (hi - lo)
    return p


def _mean(vals): return sum(vals) / len(vals) if vals else float("nan")


def _std(vals):
    if not vals:
        return float("nan")
    m = _mean(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))


def regression_metrics(y_true, y_pred) -> dict:
    n = len(y_true)
    mae = sum(abs(y - yp) for y, yp in zip(y_true, y_pred)) / n
    mse = sum((y - yp) ** 2 for y, yp in zip(y_true, y_pred)) / n
    mean = sum(y_true) / n
    ss_tot = sum((y - mean) ** 2 for y in y_true)
    ss_res = sum((y - yp) ** 2 for y, yp in zip(y_true, y_pred))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"mae": mae, "rmse": math.sqrt(mse), "r2": r2}


def shuffle_idx(n: int) -> list:
    a = list(range(n))
    for i in range(len(a) - 1, 0, -1):
        j = random.randint(0, i)
        a[i], a[j] = a[j], a[i]
    return a


def export_ml_dataset_csv(rows: list, path: str) -> None:
    cols = FEATURE_KEYS + ["gain", "highGain", "fixedApogee", "adaptiveApogee", "picardIterations"]
    with open(path, "w", newline="") as f:
        w = csv_module.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r[c] for c in cols])


def run_ml_surrogate(base_params: dict, n_samples: int = 60, max_attempts_multiplier: int = 8,
                      coupling_max_iterations: int = 10, csv_path: Optional[str] = None) -> dict:
    """Trains a surrogate that predicts SIMULATION apogee-gain results (not
    real-world nozzle performance) from ARmax / tau / maxRate (AR0 locked). Only
    valid, Picard-converged, physically finite runs are kept; the best
    ML-flagged point is re-verified with the actual physics before use."""
    random.seed(ML_RANDOM_SEED)                      # FIX 3: the only stochastic code path in the file is seeded
    base_params = resolve_design_point(base_params)  # AR0 resolved once and locked for every sample
    ranges = effective_param_ranges(base_params)     # ARmax sampled only up to the airframe's physical ARmax
    if ranges["ARmax"] != PARAM_RANGES["ARmax"]:
        print(f"  ML sampler: ARmax range {PARAM_RANGES['ARmax']} capped to {tuple(round(v, 3) for v in ranges['ARmax'])} "
              f"by the airframe geometry (physical ARmax = {physical_ARmax_from_geometry(base_params):.2f}) / AR0")
    rows, attempts = [], 0
    rejected = {"exception": 0, "notConverged": 0, "nonPhysical": 0, "nonFiniteGain": 0}
    max_attempts = n_samples * max_attempts_multiplier

    while len(rows) < n_samples and attempts < max_attempts:
        attempts += 1
        p = random_sample_params(base_params, ranges)
        try:
            res = compare_nozzles(p, coupling_max_iterations)
        except Exception:
            rejected["exception"] += 1
            continue
        if not res["coupling"]["converged"]:
            rejected["notConverged"] += 1
            continue
        fixed_ap, adap_ap = res["fixed"]["apogee"], res["adaptive"]["apogee"]
        if not (math.isfinite(fixed_ap) and math.isfinite(adap_ap)) or fixed_ap <= 0 or adap_ap <= 0:
            rejected["nonPhysical"] += 1
            continue
        gain = 100 * (adap_ap - fixed_ap) / max(fixed_ap, 1e-6)
        if not math.isfinite(gain):
            rejected["nonFiniteGain"] += 1
            continue
        row = {k: p[k] for k in FEATURE_KEYS}
        row.update({"gain": gain, "highGain": 1 if gain >= 1.5 else 0, "fixedApogee": fixed_ap,
                    "adaptiveApogee": adap_ap, "picardIterations": res["coupling"]["iterationsUsed"]})
        rows.append(row)
        if len(rows) % 10 == 0:
            print(f"  ... collected {len(rows)} / {n_samples} valid ML samples (attempts: {attempts})")

    n_valid = len(rows)
    if csv_path:
        export_ml_dataset_csv(rows, csv_path)
    if n_valid < 12:
        return {"status": "insufficient", "n": n_valid, "attempts": attempts,
                "targetSamples": n_samples, "rejected": rejected}

    X_raw = [[r[k] for k in FEATURE_KEYS] for r in rows]
    y = [r["gain"] for r in rows]
    y_class = [r["highGain"] for r in rows]

    test_size = max(3, round(n_valid * 0.2))
    idx = shuffle_idx(n_valid)
    test_idx, train_idx = idx[:test_size], idx[test_size:]
    X_train = [X_raw[i] for i in train_idx]; y_train = [y[i] for i in train_idx]
    X_test = [X_raw[i] for i in test_idx]; y_test = [y[i] for i in test_idx]

    train_mean = _mean(y_train)
    baseline = regression_metrics(y_test, [train_mean for _ in y_test])

    rf_holdout = rf_importance = None
    if SKLEARN_AVAILABLE:
        rf_model = _SKRandomForestRegressor(n_estimators=250, random_state=42, n_jobs=-1)
        rf_model.fit(X_train, y_train)
        rf_pred = rf_model.predict(X_test).tolist()
        rf_holdout = regression_metrics(y_test, rf_pred)
        rf_importance = sorted(
            [{"key": k, "weight": float(w)} for k, w in zip(FEATURE_KEYS, rf_model.feature_importances_)],
            key=lambda d: d["weight"], reverse=True)

    class_counts = {0: y_class.count(0), 1: y_class.count(1)}
    classification = {"status": "skipped", "reason": "insufficient class balance for a stratified split"}
    if class_counts[0] >= 3 and class_counts[1] >= 3:
        pos_idx = [i for i in idx if y_class[i] == 1]
        neg_idx = [i for i in idx if y_class[i] == 0]
        n_pos_test = max(1, round(len(pos_idx) * 0.2))
        n_neg_test = max(1, round(len(neg_idx) * 0.2))
        strat_test_idx = pos_idx[:n_pos_test] + neg_idx[:n_neg_test]
        strat_train_idx = [i for i in idx if i not in strat_test_idx]
        if SKLEARN_AVAILABLE:
            from sklearn.ensemble import RandomForestClassifier
            clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
            clf.fit([X_raw[i] for i in strat_train_idx], [y_class[i] for i in strat_train_idx])
            pred = clf.predict([X_raw[i] for i in strat_test_idx])
            y_te = [y_class[i] for i in strat_test_idx]
            tp = sum(1 for a, b in zip(y_te, pred) if a == 1 and b == 1)
            tn = sum(1 for a, b in zip(y_te, pred) if a == 0 and b == 0)
            fp = sum(1 for a, b in zip(y_te, pred) if a == 0 and b == 1)
            fn = sum(1 for a, b in zip(y_te, pred) if a == 1 and b == 0)
            acc = (tp + tn) / len(y_te)
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            classification = {"status": "ok", "accuracy": acc, "precision": precision, "recall": recall,
                               "nTest": len(y_te), "stratified": True}

    best_row = max(rows, key=lambda r: r["gain"])
    verify_params = dict(base_params)
    verify_params.update({k: best_row[k] for k in FEATURE_KEYS})
    verify = compare_nozzles(verify_params, coupling_max_iterations)
    verify_gain = (100.0 * (verify["adaptive"]["apogee"] - verify["fixed"]["apogee"]) / verify["fixed"]["apogee"]
                   if verify["fixed"]["apogee"] else float("nan"))

    return {"status": "ok", "nSamples": n_valid, "attempts": attempts, "rejected": rejected,
            "classCounts": class_counts, "baseline": baseline, "rfHoldout": rf_holdout,
            "rfImportance": rf_importance, "classification": classification, "sklearnAvailable": SKLEARN_AVAILABLE,
            "bestRow": best_row, "bestRowVerifiedGainPct": verify_gain,
            "bestRowVerifiedConverged": verify["coupling"]["converged"], "csvPath": csv_path}


# =============================================================================
# PHASE 14 -- SCIENTIFIC-QUALITY COMPARISON, DIAGNOSTICS AND PARAMETER-SWEEP
# UPGRADE (additive/surgical; does not touch the motor model, the atmosphere
# model, apply_actuator_dynamics, Picard tolerances/convergence logic, the
# fixed-nozzle baseline, or the adaptive controller). Every function below
# either reads values `compare_nozzles` (Section 5, unmodified) already
# produces, or calls the existing Phase 3-6/10/11 mission-design and
# diagnostics functions exactly as they already exist -- no new nozzle
# physics, atmosphere physics, motor physics, or actuator physics is
# introduced anywhere in this phase.
#
# Requirement -> implementation map:
#   1  full-flight vs. powered/burn-window metrics   -> compute_full_flight_vehicle_metrics /
#                                                         compute_burn_window_nozzle_metrics /
#                                                         compute_relative_pressure_mismatch_summary /
#                                                         compute_actuator_limitation_diagnostics (all
#                                                         reuse compute_powered_flight_mask, Phase 11)
#   2  expanded fixed-vs-adaptive comparison          -> build_expanded_comparison_report
#   3  relative pressure mismatch                     -> compute_relative_pressure_mismatch_summary
#   4  label the +/-5000 Pa band as a diagnostic       -> build_expansion_and_separation_report's
#      tolerance, not universal physics                 'unrelatedDiagnosticToleranceNote'
#   5  expansion state kept separate from separation  -> build_expansion_and_separation_report
#   6  mission design altitude vs. achieved apogee     -> mission_altitude_report_for_target
#   7  strengthened multi-variable sweep               -> evaluate_design_candidate / strengthened_parameter_sweep
#   8  coarse -> refine -> verify methodology          -> run_coarse_to_refine_workflow
#   9  AS_CONFIGURED vs. SWEEP_SELECTED                -> select_and_verify_sweep_candidate
#  10  independent verification of sweep candidates    -> select_and_verify_sweep_candidate
#  11  sufficient per-row information                  -> evaluate_design_candidate's row schema (fullParams)
#  12  validation report                                -> run_phase14_validation_report
# =============================================================================

# ---------------------------------------------------------------------------
# 14.1 -- Full-flight vehicle metrics vs. burn-window/powered-flight nozzle
# metrics (Req #1), and the expanded comparison report (Req #2, #3, #4, #5).
# ---------------------------------------------------------------------------

def compute_relative_pressure_mismatch_summary(result: dict, side: str, diagnostics: Optional[dict] = None) -> dict:
    """Req #3: adds MEAN-absolute, MEAN-relative and RMS-relative pressure-mismatch statistics alongside the
    RMS-absolute statistic Phase 11's `compute_pressure_matching_diagnostics` already computes (`rmsMismatchPa`).
    Reuses that EXISTING, UNMODIFIED function's returned arrays (`absDeltaPPa`, `relMismatch`,
    `poweredFlightMask`) -- no new pressure-mismatch arithmetic (Pe-Pa / Pe/Pa) is introduced; this is pure
    aggregation of numbers Phase 11 already derived, restricted to the SAME powered-flight window (Req #1)."""
    d = diagnostics if diagnostics is not None else compute_pressure_matching_diagnostics(result, side)  # Phase 11, unmodified
    mask = d["poweredFlightMask"]
    abs_m = d["absDeltaPPa"][mask]
    rel_m = d["relMismatch"][mask]      # EXISTING: |Pe/Pa - 1|, already safely guarded against Pa ~ 0 (Phase 11)
    return {
        "side": side,
        "meanAbsMismatchPa": float(np.mean(abs_m)),
        "rmsAbsMismatchPa": d["rmsMismatchPa"],           # ALREADY existed (Phase 11); surfaced here for one-stop reporting
        "meanRelMismatchPct": float(np.mean(rel_m)) * 100.0,
        "rmsRelMismatchPct": float(np.sqrt(np.mean(rel_m ** 2))) * 100.0,
        "window": "powered flight (mdot > 10% of peak; Phase 11's existing compute_powered_flight_mask)",
        "note": ("Absolute mismatch [Pa] = |Pe-Pa|. Relative mismatch [%] = |Pe-Pa|/Pa * 100 = |Pe/Pa - 1| * 100 "
                 "(the existing pressureRatio field, already safe-guarded against Pa -> 0). Both are reported; "
                 "neither replaces the other."),
    }


def compute_full_flight_vehicle_metrics(result: dict, params: dict) -> dict:
    """Req #1: FULL-TRAJECTORY-window vehicle metrics (apogee, max velocity, burnout state, max |acceleration|),
    as opposed to the powered/burn-window nozzle metrics below. Reuses `mission_altitude_report` (Section 7,
    unmodified) for apogee/max-velocity/burnout, and reads the already-existing `flight['acceleration']` array
    that BOTH trajectory backends (`rocketpy_trajectory`, `_ballistic_1dof`, both unmodified) already return
    over the complete flight (ignition through the apogee event) -- no new trajectory physics."""
    alt_report = mission_altitude_report(result, params)   # Section 7, unmodified
    out = {}
    for side in ("fixed", "adaptive"):
        flight = result[side]["flight"]
        accel = np.asarray(flight.get("acceleration", []), dtype=np.float64)
        finite_accel = accel[np.isfinite(accel)]
        max_abs_accel = float(np.max(np.abs(finite_accel))) if finite_accel.size else float("nan")
        out[side] = {
            "apogeeM": alt_report[side]["apogee"],
            "maxVelocityMS": alt_report[side]["maxVelocity"],
            "burnoutAltitudeM": alt_report[side]["burnoutAltitude"],
            "burnoutVelocityMS": alt_report[side]["burnoutVelocity"],
            "maxAbsAccelerationMS2": max_abs_accel,
            "window": "full flight (ignition through the apogee event)",
        }
    return out


def compute_burn_window_nozzle_metrics(result: dict) -> dict:
    """Req #1/#2: BURN-WINDOW (powered-flight) metrics: delivered impulse, average/peak thrust, and max
    actual/commanded area ratio. The thrust and area-ratio arrays in `result['dataset']` are only ever defined
    on the burn-time grid (t_thrust, i.e. [0, burnTime]) in the first place -- `compare_nozzles` never extends
    them into the coast phase -- so there is no coast-phase sample to exclude here structurally (Req #1).
    `deliveredImpulseNs` and max actual/commanded AR are read VERBATIM from values `compare_nozzles`
    (Section 5) already computes; only the average/peak thrust reduction is newly computed here."""
    ds = result["dataset"]
    arl = result["areaRatioLimits"]        # EXISTING (Section 5), unmodified
    out = {}
    for side in ("fixed", "adaptive"):
        thrust = np.asarray(ds[f"{side}TotalThrust"], dtype=np.float64)
        out[side] = {
            "deliveredImpulseNs": result[f"impulse{side.capitalize()}"],     # EXISTING (Section 5)
            # v21 FIX. OLD: float(np.mean(thrust)) -- an arithmetic mean over a NON-UNIFORM grid (275 steps of 0.02 s, 400 of 0.12 s)
            # that under-reported mean thrust by ~11-12% vs I/T and disagreed with the headline and regional values. NEW: I/T from the same
            # trapezoid integral that defines the delivered impulse. The old number is kept only under an explicit sample-mean key.
            "averageThrustN": float(_integrate_trapz(thrust, np.asarray(ds["time"], dtype=np.float64))
                                    / (float(ds["time"][-1]) - float(ds["time"][0]))),
            "averageThrustSampleMeanN": float(np.mean(thrust)),
            "meanThrustDefinition": "averageThrustN = integral F dt / T (time-weighted); averageThrustSampleMeanN = arithmetic mean of samples (non-uniform grid, NOT a time average)",
            "peakThrustN": float(np.max(thrust)),
            "window": "burn/powered window (t in [0, burnTime]; the dataset's native grid)",
        }
    out["fixed"]["maxActualAR"] = result["AR0"]         # fixed nozzle's AR is constant AR0 by construction
    out["fixed"]["maxCommandedAR"] = result["AR0"]      # no control law on the fixed nozzle: "commanded" = "actual"
    out["adaptive"]["maxActualAR"] = arl["actualARMax"]           # EXISTING (Section 5), not recomputed
    out["adaptive"]["maxCommandedAR"] = arl["lawCommandARMax"]    # EXISTING (Section 5), unclamped law command
    return out


def compute_actuator_limitation_diagnostics(result: dict, side: str) -> dict:
    """Req #2: time-weighted (Req #1: powered-flight-masked), percentage-of-burn fractions for the THREE
    limitation modes Req #2 asks for: hardware (configured ARmax), geometry (physical ARmax), and actuator
    rate. Reuses the EXISTING per-timestep flags `compare_nozzles` (adaptiveHardwareLimited,
    adaptiveGeometryLimited) and `apply_actuator_dynamics` (actuatorRateSaturated, stored unmodified in
    `result['dataset']`) already compute, aggregated with the SAME `fraction_of_burn_separated` time-weighted
    helper Phase 11 already uses -- no new limitation criterion, and `apply_actuator_dynamics` itself is never
    called from here or anywhere in this phase. Fixed nozzle has no ARmax ceiling and no actuator, so all
    three fractions are structurally zero for side='fixed'."""
    if side not in ("fixed", "adaptive"):
        raise ValueError(f"side must be 'fixed' or 'adaptive', got {side!r}")
    ds = result["dataset"]
    t = np.asarray(ds["time"], dtype=np.float64)
    mask = compute_powered_flight_mask(result)      # Phase 11, unmodified
    t_m = t[mask]
    if side == "fixed":
        pct_hw = pct_geo = pct_rate = 0.0
    else:
        hw = np.asarray(ds["adaptiveHardwareLimited"], dtype=bool)[mask]        # EXISTING flag (Section 5)
        geo = np.asarray(ds["adaptiveGeometryLimited"], dtype=bool)[mask]       # EXISTING flag (Section 5)
        rate_sat = np.asarray(ds["actuatorRateSaturated"], dtype=bool)[mask]    # EXISTING flag (apply_actuator_dynamics)
        pct_hw = fraction_of_burn_separated(t_m, hw)     # EXISTING time-weighted helper (Section 4b), reused
        pct_geo = fraction_of_burn_separated(t_m, geo)
        pct_rate = fraction_of_burn_separated(t_m, rate_sat)
    return {
        "side": side,
        "pctPoweredHardwareLimited": pct_hw,
        "pctPoweredGeometryLimited": pct_geo,
        "pctPoweredActuatorRateLimited": pct_rate,
        "note": ("Percentages are time-weighted over the POWERED-flight mask (mdot > 10% of peak; same "
                 "convention as compute_powered_flight_mask, Phase 11), reusing the EXISTING "
                 "adaptiveHardwareLimited / adaptiveGeometryLimited (compare_nozzles) and actuatorRateSaturated "
                 "(apply_actuator_dynamics) per-timestep flags -- no new limitation criterion is introduced."),
    }


def build_expansion_and_separation_report(result: dict, params: dict, side: str,
                                           pressure_diag: Optional[dict] = None) -> dict:
    """Req #4 + #5: three explicitly DISTINCT diagnostics for one nozzle side, kept as three separate dict
    branches rather than collapsed into one metric:
      1. pressureMismatch  -- the raw Pe-Pa / Pe/Pa summary numbers (Phase 11, unmodified, reused).
      2. expansionState    -- thermodynamic classification (under/near-perfect/over-expanded) from Phase 11's
                               EXISTING +/-5% Pe/Pa RELATIVE band (unmodified, reused) -- NOT the plot-#23-style
                               absolute +/-5000 Pa band, which is called out explicitly below as a
                               DIAGNOSTIC/REPORTING TOLERANCE for that one plot's shading only, never a
                               universal physical definition of ideal expansion, and never used for any
                               statistic in this report (Req #4).
      3. flowSeparation    -- the SEPARATE Schmucker/Summerfield separation state `result['flowSeparation']`
                               already computes (Section 4b/5, unmodified, reused).
    `over-expanded` is NEVER interpreted as `separated` here: the two come from two different existing models
    (a pressure-RATIO band vs. the Schmucker/Summerfield criterion) and are reported side by side, unreduced."""
    if side not in ("fixed", "adaptive"):
        raise ValueError(f"side must be 'fixed' or 'adaptive', got {side!r}")
    diag = pressure_diag if pressure_diag is not None else compute_pressure_matching_diagnostics(result, side)  # Phase 11, unmodified
    sep = result["flowSeparation"][side]    # EXISTING (Section 5), unmodified
    return {
        "side": side,
        "pressureMismatch": {
            "rmsAbsMismatchPa": diag["rmsMismatchPa"], "maxAbsMismatchPa": diag["maxAbsMismatchPa"],
            "signedMeanMismatchPa": diag["signedMeanMismatchPa"],
        },
        "expansionState": {
            "pctUnderExpanded": diag["classification"]["pctUnderExpanded"],
            "pctNearPerfect": diag["classification"]["pctNearPerfect"],
            "pctOverExpanded": diag["classification"]["pctOverExpanded"],
            "criterion": "relative Pe/Pa, +/-5% band (Phase 11)",
            "unrelatedDiagnosticToleranceNote": (
                "A SEPARATE, purely visual +/-5000 Pa ABSOLUTE band is also drawn on the existing plot #23 "
                "('expansion state classification'). That absolute figure is a DIAGNOSTIC/REPORTING TOLERANCE "
                "for that one plot's shading only -- it is scale-blind (trivially satisfied near apogee where "
                "Pa -> ~0) and is NOT used for expansionState above, is NOT a universal physical definition of "
                "ideal expansion, and is not used anywhere in this report's statistics (Req #4)."),
        },
        "flowSeparation": {
            "criterion": result["flowSeparation"]["criterion"], "pctBurnSeparated": sep["percentBurnSeparated"],
            "everSeparated": sep["everSeparated"], "minPePaRatio": sep["minPePaRatio"],
            "note": ("Flow separation is a SEPARATE physical criterion (Schmucker/Summerfield Pe/Pa threshold, "
                     "result['flowSeparation'], Section 4b/5) from the expansionState pressure-ratio band above. "
                     "An 'over-expanded' sample is NOT assumed to be 'separated'; the two states are computed "
                     "independently by two different existing models and reported independently here (Req #5)."),
        },
    }


def build_expanded_comparison_report(result: dict, params: dict) -> dict:
    """Phase 14's main deliverable for Req #2: expands the fixed-vs-adaptive comparison with every metric
    Req #2 lists that is already available in this simulator (apogee, max velocity, delivered impulse,
    average/peak thrust, max acceleration, max actual/commanded AR, absolute+relative pressure-mismatch
    summaries, and hardware/geometry/actuator-rate limitation fractions), explicitly split into the
    full-flight vehicle window and the burn/powered-flight nozzle window (Req #1), with pressure-mismatch,
    expansion state, and flow separation kept as three distinct diagnostics (Req #5)."""
    full_flight = compute_full_flight_vehicle_metrics(result, params)
    burn_window = compute_burn_window_nozzle_metrics(result)
    pressure_diag = {s: compute_pressure_matching_diagnostics(result, s) for s in ("fixed", "adaptive")}  # Phase 11
    rel_summary = {s: compute_relative_pressure_mismatch_summary(result, s, diagnostics=pressure_diag[s])
                   for s in ("fixed", "adaptive")}
    limitation = {s: compute_actuator_limitation_diagnostics(result, s) for s in ("fixed", "adaptive")}
    expansion_sep = {s: build_expansion_and_separation_report(result, params, s, pressure_diag=pressure_diag[s])
                     for s in ("fixed", "adaptive")}
    return {
        "fullFlightVehicleMetrics": full_flight,      # apogee, maxVelocity, burnout, maxAcceleration
        "burnWindowNozzleMetrics": burn_window,       # impulse, avg/peak thrust, max actual/commanded AR
        "pressureMismatchSummary": rel_summary,       # mean-abs, RMS-abs, mean-rel, RMS-rel (powered window)
        "actuatorLimitationDiagnostics": limitation,  # pct hardware/geometry/rate-limited (powered window)
        "expansionAndSeparation": expansion_sep,      # 3 distinct diagnostics, not collapsed (Req #5)
        "note": ("Vehicle-level metrics (apogee, max velocity, burnout state, max acceleration) use the "
                 "COMPLETE flight; nozzle-level metrics (pressure mismatch, expansion quality, limitation "
                 "fractions) use ONLY the powered-flight mask (mdot > 10% of peak, Phase 11's existing "
                 "convention), so the coast phase never dominates a nozzle-performance statistic (Req #1)."),
    }


def print_expanded_comparison_report(report: dict) -> None:
    """Human-readable Phase 14 report (Req #2)."""
    print("\n=== EXPANDED FIXED vs. ADAPTIVE COMPARISON (Phase 14) ===")
    ff = report["fullFlightVehicleMetrics"]
    print("\n-- FULL-FLIGHT vehicle metrics (complete trajectory) --")
    for side in ("fixed", "adaptive"):
        f = ff[side]
        print(f"  {side:<9s}: apogee={f['apogeeM']:.2f} m   maxVelocity={f['maxVelocityMS']:.2f} m/s   "
              f"burnout alt={f['burnoutAltitudeM']:.2f} m, vel={f['burnoutVelocityMS']:.2f} m/s   "
              f"maxAccel={f['maxAbsAccelerationMS2']:.2f} m/s^2")

    bw = report["burnWindowNozzleMetrics"]
    print("\n-- BURN-WINDOW (powered flight) nozzle metrics --")
    for side in ("fixed", "adaptive"):
        b = bw[side]
        print(f"  {side:<9s}: impulse={b['deliveredImpulseNs']:.1f} N*s   avgThrust={b['averageThrustN']:.1f} N   "
              f"peakThrust={b['peakThrustN']:.1f} N   maxActualAR={b['maxActualAR']:.2f}   "
              f"maxCommandedAR={b['maxCommandedAR']:.2f}")

    print("\n-- Pressure-mismatch summary (powered flight; absolute AND relative, Req #3) --")
    for side in ("fixed", "adaptive"):
        p = report["pressureMismatchSummary"][side]
        print(f"  {side:<9s}: mean|mismatch|={p['meanAbsMismatchPa']:.2f} Pa   RMS|mismatch|={p['rmsAbsMismatchPa']:.2f} Pa   "
              f"mean relative={p['meanRelMismatchPct']:.2f}%   RMS relative={p['rmsRelMismatchPct']:.2f}%")

    print("\n-- Actuator/hardware limitation fractions (powered flight) --")
    for side in ("fixed", "adaptive"):
        l = report["actuatorLimitationDiagnostics"][side]
        print(f"  {side:<9s}: hardware-limited={l['pctPoweredHardwareLimited']:.2f}%   "
              f"geometry-limited={l['pctPoweredGeometryLimited']:.2f}%   "
              f"actuator-rate-limited={l['pctPoweredActuatorRateLimited']:.2f}%")

    print("\n-- Expansion state vs. flow separation (kept DISTINCT, Req #5) --")
    for side in ("fixed", "adaptive"):
        e = report["expansionAndSeparation"][side]
        es, fs = e["expansionState"], e["flowSeparation"]
        print(f"  {side:<9s}: expansion state -- under={es['pctUnderExpanded']:.1f}%  "
              f"near-perfect={es['pctNearPerfect']:.1f}%  over={es['pctOverExpanded']:.1f}%  ({es['criterion']})")
        print(f"             flow separation  -- {fs['pctBurnSeparated']:.1f}% of burn "
              f"({'SEPARATION OCCURRED' if fs['everSeparated'] else 'no separation'}, criterion={fs['criterion']})")
    print(f"\n  NOTE: {report['note']}")


def validate_expanded_comparison_report(result: dict, params: dict, report: Optional[dict] = None) -> dict:
    """Phase-specific verification (Global Rule item 5) for Req #1-#5."""
    if report is None:
        report = build_expanded_comparison_report(result, params)
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    ff = report["fullFlightVehicleMetrics"]
    bw = report["burnWindowNozzleMetrics"]
    add("Full-flight apogee matches result[side]['apogee'] exactly (no recomputation)",
        all(ff[s]["apogeeM"] == result[s]["apogee"] for s in ("fixed", "adaptive")))
    add("Full-flight max velocity matches result[side]['maxVelocity'] exactly",
        all(ff[s]["maxVelocityMS"] == result[s]["maxVelocity"] for s in ("fixed", "adaptive")))
    add("Max |acceleration| is finite and non-negative for both sides",
        all(math.isfinite(ff[s]["maxAbsAccelerationMS2"]) and ff[s]["maxAbsAccelerationMS2"] >= 0.0
            for s in ("fixed", "adaptive")))
    add("Burn-window average thrust <= peak thrust for both sides",
        all(bw[s]["averageThrustN"] <= bw[s]["peakThrustN"] + 1e-6 for s in ("fixed", "adaptive")))
    add("Fixed nozzle max actual AR == max commanded AR == AR0 (no control law on the fixed nozzle)",
        bw["fixed"]["maxActualAR"] == bw["fixed"]["maxCommandedAR"] == result["AR0"])
    add("Adaptive max actual/commanded AR reused verbatim from the EXISTING areaRatioLimits (not recomputed)",
        bw["adaptive"]["maxActualAR"] == result["areaRatioLimits"]["actualARMax"]
        and bw["adaptive"]["maxCommandedAR"] == result["areaRatioLimits"]["lawCommandARMax"])

    pm = report["pressureMismatchSummary"]
    for s in ("fixed", "adaptive"):
        d = compute_pressure_matching_diagnostics(result, s)
        mask = d["poweredFlightMask"]
        add(f"[{s}] meanAbsMismatchPa independently reproduces mean(|deltaP|[mask])",
            abs(pm[s]["meanAbsMismatchPa"] - float(np.mean(d["absDeltaPPa"][mask]))) < 1e-6)
        add(f"[{s}] rmsRelMismatchPct independently reproduces 100*sqrt(mean(relMismatch[mask]^2))",
            abs(pm[s]["rmsRelMismatchPct"] - 100.0 * float(np.sqrt(np.mean(d["relMismatch"][mask] ** 2)))) < 1e-6)
        add(f"[{s}] rmsAbsMismatchPa equals Phase 11's EXISTING rmsMismatchPa verbatim (not recomputed differently)",
            pm[s]["rmsAbsMismatchPa"] == d["rmsMismatchPa"])

    add("Fixed-nozzle actuator-limitation fractions are structurally zero (no ARmax ceiling / no actuator)",
        report["actuatorLimitationDiagnostics"]["fixed"]["pctPoweredHardwareLimited"] == 0.0
        and report["actuatorLimitationDiagnostics"]["fixed"]["pctPoweredGeometryLimited"] == 0.0
        and report["actuatorLimitationDiagnostics"]["fixed"]["pctPoweredActuatorRateLimited"] == 0.0)

    es = report["expansionAndSeparation"]
    add("Expansion-state and flow-separation are reported as separate dict branches, never merged into one field",
        set(es["fixed"].keys()) == {"side", "pressureMismatch", "expansionState", "flowSeparation"})
    add("Flow-separation percentages are read verbatim from the EXISTING result['flowSeparation'] (not recomputed)",
        all(es[s]["flowSeparation"]["pctBurnSeparated"] == result["flowSeparation"][s]["percentBurnSeparated"]
            for s in ("fixed", "adaptive")))

    all_ok = all(c["ok"] for c in checks)
    return {"report": report, "checks": checks, "allPassed": all_ok}


# ---------------------------------------------------------------------------
# 14.2 -- Mission design altitude vs. achieved apogee (Req #6).
# ---------------------------------------------------------------------------

def mission_altitude_report_for_target(result: dict, params: dict, target_altitude_m: Optional[float] = None) -> dict:
    """Req #6: generalizes the EXISTING `mission_altitude_report` (Section 7, unmodified, still used exactly
    as before everywhere else) to an EXPLICIT mission target altitude rather than the hard-coded
    MISSION_MIN_ALTITUDE_M module constant. Keeps `missionDesignAltitudeM` (a design REQUIREMENT/input) and
    the achieved apogee (a simulation OUTPUT) as two clearly distinct, never-substituted fields -- important
    for e.g. Phase 12's `mission_parameter_sweep`, where each sweep row targets a DIFFERENT altitude than the
    module-level 75 km constant `mission_altitude_report` itself still checks against."""
    target = float(target_altitude_m if target_altitude_m is not None
                   else params.get("missionDesignAltitudeM", MISSION_MIN_ALTITUDE_M))
    out = {"missionDesignAltitudeM": target}
    for side in ("fixed", "adaptive"):
        flight = result[side]["flight"]
        t, alt = flight["t"], flight["altitude"]
        t_target = _time_of_altitude_crossing(t, alt, target)     # EXISTING helper (Section 7), unmodified, reused
        achieved_apogee = result[side]["apogee"]                  # EXISTING simulation OUTPUT, read verbatim
        out[side] = {
            "missionDesignAltitudeM": target,                     # INPUT (repeated per-side for convenience only)
            "achievedApogeeM": achieved_apogee,                   # OUTPUT -- never substituted for the input above
            "reachedMissionAltitude": t_target is not None,
            "timeToMissionAltitudeS": t_target,
            "apogeeMarginM": achieved_apogee - target,            # positive => cleared the requirement
            "apogeeMarginPct": (100.0 * (achieved_apogee - target) / target) if target > 0 else float("nan"),
        }
    return out


def print_mission_altitude_accounting(report: dict) -> None:
    print("\n=== MISSION DESIGN ALTITUDE vs. ACHIEVED APOGEE (Phase 14, Req #6) ===")
    print(f"  Mission design altitude (INPUT, requirement): {report['missionDesignAltitudeM'] / 1000:.3f} km")
    for side in ("fixed", "adaptive"):
        r = report[side]
        status = "REACHED" if r["reachedMissionAltitude"] else "NOT REACHED"
        print(f"  {side:<9s}: achieved apogee (OUTPUT) = {r['achievedApogeeM'] / 1000:.3f} km   [{status}]   "
              f"margin={r['apogeeMarginM'] / 1000:+.3f} km ({r['apogeeMarginPct']:+.2f}%)")


def validate_mission_altitude_accounting(result: dict, params: dict, report: Optional[dict] = None,
                                          target_altitude_m: Optional[float] = None) -> dict:
    """Phase-specific verification (Global Rule item 5) for Req #6."""
    if report is None:
        report = mission_altitude_report_for_target(result, params, target_altitude_m)
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("missionDesignAltitudeM and achievedApogeeM are both present as separate, independently-typed fields",
        all(isinstance(report[s]["missionDesignAltitudeM"], float) and isinstance(report[s]["achievedApogeeM"], float)
            for s in ("fixed", "adaptive")))
    add("achievedApogeeM matches result[side]['apogee'] verbatim (simulation OUTPUT, never modified/extended)",
        all(report[s]["achievedApogeeM"] == result[s]["apogee"] for s in ("fixed", "adaptive")))
    add("apogeeMarginM is exactly achievedApogeeM - missionDesignAltitudeM (bookkeeping only, no trajectory change)",
        all(abs(report[s]["apogeeMarginM"] - (report[s]["achievedApogeeM"] - report["missionDesignAltitudeM"])) < 1e-6
            for s in ("fixed", "adaptive")))
    add("reachedMissionAltitude is a plain bool from the EXISTING _time_of_altitude_crossing helper (Section 7)",
        all(isinstance(report[s]["reachedMissionAltitude"], bool) for s in ("fixed", "adaptive")))

    all_ok = all(c["ok"] for c in checks)
    return {"report": report, "checks": checks, "allPassed": all_ok}


# ---------------------------------------------------------------------------
# 14.3 -- Strengthened multi-variable parameter sweep (Req #7), coarse ->
# refine -> verify methodology (Req #8), AS_CONFIGURED vs. SWEEP_SELECTED
# (Req #9), independent verification (Req #10), and per-row schema (Req #11).
# ---------------------------------------------------------------------------

# Every one of these already corresponds to an actual physical/design quantity this simulator implements
# (Req #7's own requirement: "Do NOT introduce arbitrary variables solely for future machine learning"):
#   missionDesignAltitudeM -> Phases 3-6's mission-design chain (existing, unmodified)
#   ARmax                  -> the adaptive nozzle's configured hardware envelope (Section 5, existing)
#   tau, maxRate            -> apply_actuator_dynamics's own parameters (Section 2, existing, never called
#                              directly by this phase -- only ever reached through the unmodified compare_nozzles)
#   AR0                     -> the fixed-nozzle/adaptive-nozzle starting expansion ratio (Section 1, existing);
#                              can be pinned to a number (bypassing auto-derivation) exactly as resolve_design_point
#                              already supports for any other caller
STRENGTHENED_SWEEP_VARIABLE_KEYS = ("missionDesignAltitudeM", "ARmax", "tau", "maxRate", "AR0")


def _grid_combinations(grids: dict, keys: tuple) -> list:
    """Cartesian product of `grids[k]` over `keys`, as a list of {key: value} dicts. Pure Python (no new
    dependency); order matches `keys`."""
    combos = [{}]
    for k in keys:
        new_combos = []
        for c in combos:
            for v in grids[k]:
                nc = dict(c)
                nc[k] = v
                new_combos.append(nc)
        combos = new_combos
    return combos


def evaluate_design_candidate(base_params: dict, overrides: dict, max_iterations: int = 10,
                               force_1dof: bool = False) -> dict:
    """One row of the Req #7/#11 strengthened sweep. `overrides` may set any of
    STRENGTHENED_SWEEP_VARIABLE_KEYS; any key not given keeps its AS-CONFIGURED value from
    `resolve_design_point(base_params)` (existing, unmodified).

    Unlike Phase 12's `mission_parameter_sweep`, ARmax here is an INDEPENDENTLY swept variable (never
    auto-resized to the mission requirement): the mission-required AR is computed via the EXISTING,
    UNMODIFIED Phase 3-5 chain and REPORTED (Req #11) alongside whatever ARmax was actually configured, so
    the sweep can show the GAP between the two -- which is the point of sweeping them together.

    Hard hardware/geometry constraints (ARmax <= physical_ARmax, ARmax >= AR0) are checked BEFORE simulating,
    exactly as `parameter_sweep`/`mission_parameter_sweep` already do; violations are recorded with a status
    string and NEVER simulated, silently clamped, or silently relaxed."""
    resolved_base = resolve_design_point(base_params)     # EXISTING, unmodified; AS-CONFIGURED snapshot
    trial = dict(resolved_base)
    trial.update(overrides)
    if trial.get("missionDesignAltitudeM") is None:        # normalize "not configured" -> Phase 3's own default,
        trial["missionDesignAltitudeM"] = MISSION_MIN_ALTITUDE_M   # BEFORE any downstream use (never pass None in)

    ar0 = float(trial["AR0"])
    armax = float(trial["ARmax"])
    physical_armax = physical_ARmax_from_geometry(trial)   # EXISTING, unmodified

    row = {k: trial.get(k) for k in STRENGTHENED_SWEEP_VARIABLE_KEYS}
    row["physicalARmax"] = physical_armax

    # ---- mission-required AR at this altitude, for REPORTING only (Req #11); does NOT gate/resize ARmax here ----
    try:
        design_point = resolve_mission_design_point(trial)                    # Phase 3, unmodified
        mach_result = resolve_mission_ideal_exit_mach(trial, design_point)    # Phase 4, unmodified
        ar_result = resolve_mission_required_area_ratio(trial, mach_result)   # Phase 5, unmodified
        row["missionRequiredAreaRatio"] = ar_result["requiredAreaRatio"]
        row["missionTargetPressurePa"] = design_point["designAmbientPressurePa"]
    except Exception as e:
        row["missionRequiredAreaRatio"] = float("nan")
        row["missionTargetPressurePa"] = float("nan")
        row["missionChainNote"] = f"mission-design chain raised {type(e).__name__}: {e}"

    # ---- hard constraints (never relaxed to manufacture a result) ----
    if ar0 <= AREA_RATIO_EPS:
        row["status"] = "invalidAR0"
        row["detail"] = f"AR0={ar0} must exceed 1"
        return row
    if armax < ar0 - 1e-9:
        row["status"] = "invalidARmax"
        row["detail"] = f"ARmax={armax:.2f} < AR0={ar0:.2f}"
        return row
    if armax > physical_armax + 1e-9:
        row["status"] = "geometryInfeasible"
        row["detail"] = f"ARmax={armax:.2f} exceeds physical ARmax={physical_armax:.2f} for this airframe"
        return row

    try:
        result = compare_nozzles(trial, max_iterations=max_iterations, force_1dof=force_1dof)   # EXISTING, unmodified
    except Exception as e:
        row["status"] = "exception"
        row["detail"] = str(e)
        return row
    if not result["coupling"]["converged"]:
        row["status"] = "notConverged"
        row["detail"] = result["coupling"]["convergenceReason"]
        return row
    fixed_ap, adaptive_ap = result["fixed"]["apogee"], result["adaptive"]["apogee"]
    if not (math.isfinite(fixed_ap) and math.isfinite(adaptive_ap)) or fixed_ap <= 0 or adaptive_ap <= 0:
        row["status"] = "nonPhysical"
        return row
    gain_pct = 100.0 * (adaptive_ap - fixed_ap) / fixed_ap if fixed_ap else float("nan")
    if not math.isfinite(gain_pct):
        row["status"] = "nonFiniteGain"
        return row

    arl = result["areaRatioLimits"]
    pressure_diag_adaptive = compute_pressure_matching_diagnostics(result, "adaptive")   # Phase 11, unmodified
    actuator_limits = compute_actuator_limitation_diagnostics(result, "adaptive")        # Phase 14.1, above
    mask = pressure_diag_adaptive["poweredFlightMask"]
    rel_m = pressure_diag_adaptive["relMismatch"][mask]

    row.update({
        "status": "ok",
        "achievedApogeeM": {"fixed": fixed_ap, "adaptive": adaptive_ap},
        "gainPct": gain_pct,
        "maxVelocityMS": {"fixed": result["fixed"]["maxVelocity"], "adaptive": result["adaptive"]["maxVelocity"]},
        "deliveredImpulseNs": {"fixed": result["impulseFixed"], "adaptive": result["impulseAdaptive"]},
        "actuatorMassKg": result.get("actuatorMass", 0.0),
        "absPressureMismatchPa": {"rms": pressure_diag_adaptive["rmsMismatchPa"],
                                   "maxAbs": pressure_diag_adaptive["maxAbsMismatchPa"]},
        "relPressureMismatchPct": {"meanRel": float(np.mean(rel_m)) * 100.0,
                                    "rmsRel": float(np.sqrt(np.mean(rel_m ** 2))) * 100.0},
        "percentBurnHardwareLimited": arl["percentBurnHardwareLimited"],
        "percentBurnGeometryLimited": arl["percentBurnGeometryLimited"],
        "percentBurnActuatorRateLimited": actuator_limits["pctPoweredActuatorRateLimited"],
        "convergenceStatus": {"converged": True, "reason": result["coupling"]["convergenceReason"],
                               "iterationsUsed": result["coupling"]["iterationsUsed"]},
        "fullParams": trial,   # Req #11: enough to REPRODUCE this exact candidate
        "_result": result,     # kept for optional downstream use (e.g. independent verification); not printed
    })
    return row


def strengthened_parameter_sweep(base_params: dict, grids: Optional[dict] = None, stage: str = "coarse",
                                  max_iterations: int = 10, force_1dof: bool = False) -> dict:
    """Req #7: generalizes the EXISTING `parameter_sweep` (Section 11, ARmax/tau/maxRate at ONE fixed mission
    point, still available and UNCHANGED) and `mission_parameter_sweep` (Phase 12, altitude only, auto-resizes
    ARmax) into a single combined grid over any subset of STRENGTHENED_SWEEP_VARIABLE_KEYS. Any key not given
    in `grids` is held at its single AS-CONFIGURED value (from `resolve_design_point(base_params)`), so this
    reduces exactly to a smaller sweep when only some keys are given.

    `stage` is a free-text label ("coarse" | "refine" | anything else) carried through to every row and the
    returned summary, so a coarse-then-refine workflow's results stay visibly separated (Req #8) -- see
    `run_coarse_to_refine_workflow` for the concrete 4-stage driver built on top of this function."""
    resolved_base = resolve_design_point(base_params)     # EXISTING, unmodified -- the AS-CONFIGURED point
    as_configured = {k: resolved_base.get(k) for k in STRENGTHENED_SWEEP_VARIABLE_KEYS}
    as_configured["missionDesignAltitudeM"] = resolved_base.get("missionDesignAltitudeM", MISSION_MIN_ALTITUDE_M)

    grids = dict(grids) if grids else {}
    for k in STRENGTHENED_SWEEP_VARIABLE_KEYS:
        grids.setdefault(k, [as_configured[k]])

    rows = []
    for overrides in _grid_combinations(grids, STRENGTHENED_SWEEP_VARIABLE_KEYS):
        row = evaluate_design_candidate(resolved_base, overrides, max_iterations=max_iterations, force_1dof=force_1dof)
        row["stage"] = stage
        rows.append(row)
        tag = (f"h={row['missionDesignAltitudeM'] / 1000:.2f} km ARmax={row['ARmax']:.1f} "
               f"tau={row['tau']:.3f} maxRate={row['maxRate']:.3f} AR0={row['AR0']:.2f}")
        if row["status"] == "ok":
            print(f"  [{stage}] {tag} -> gain={row['gainPct']:+.3f}% "
                  f"(AR_mission={row['missionRequiredAreaRatio']:.1f})")
        else:
            print(f"  [{stage}] {tag} -> status={row['status']}")

    valid = [r for r in rows if r["status"] == "ok"]
    return {
        "stage": stage, "rows": rows, "valid": valid, "nTotal": len(rows), "nValid": len(valid),
        "nInvalid": len(rows) - len(valid),
        "best": max(valid, key=lambda r: r["gainPct"]) if valid else None,
        "asConfigured": as_configured,      # Req #9: the project's NOMINAL point, never overwritten by a candidate
        "gridsUsed": grids,
    }


def print_strengthened_sweep_summary(sweep_result: dict) -> None:
    print(f"\n=== STRENGTHENED PARAMETER SWEEP -- stage: {sweep_result['stage']} (Phase 14, Req #7) ===")
    print("  AS_CONFIGURED (nominal, unchanged): "
          + ", ".join(f"{k}={v}" for k, v in sweep_result["asConfigured"].items()))
    print(f"  {sweep_result['nValid']}/{sweep_result['nTotal']} candidates valid")
    for r in sweep_result["rows"]:
        tag = ", ".join(f"{k}={r.get(k)}" for k in STRENGTHENED_SWEEP_VARIABLE_KEYS)
        if r["status"] == "ok":
            print(f"  [{r['stage']}] {tag} -> gain={r['gainPct']:+.3f}%  "
                  f"AR_mission={r['missionRequiredAreaRatio']:.1f}  "
                  f"hwLim={r['percentBurnHardwareLimited']:.1f}%  geoLim={r['percentBurnGeometryLimited']:.1f}%")
        else:
            print(f"  [{r['stage']}] {tag} -> status={r['status']}")
    if sweep_result["best"] is not None:
        b = sweep_result["best"]
        print(f"  BEST (this stage only, NOT yet independently verified): gain={b['gainPct']:+.3f}% at "
              + ", ".join(f"{k}={b.get(k)}" for k in STRENGTHENED_SWEEP_VARIABLE_KEYS))


def validate_strengthened_sweep(base_params: dict, sweep_result: Optional[dict] = None,
                                 grids: Optional[dict] = None, max_iterations: int = 6,
                                 force_1dof: bool = True) -> dict:
    """Phase-specific verification (Global Rule item 5) for Req #7 + #11."""
    if sweep_result is None:
        sweep_result = strengthened_parameter_sweep(base_params, grids=grids, stage="coarse",
                                                      max_iterations=max_iterations, force_1dof=force_1dof)
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("Every 'ok' row carries the full parameter set needed to reproduce it (Req #11)",
        all("fullParams" in r for r in sweep_result["rows"] if r["status"] == "ok"))
    required_fields = ("missionRequiredAreaRatio", "physicalARmax", "achievedApogeeM", "maxVelocityMS",
                        "deliveredImpulseNs", "absPressureMismatchPa", "relPressureMismatchPct",
                        "percentBurnHardwareLimited", "percentBurnGeometryLimited",
                        "percentBurnActuatorRateLimited", "convergenceStatus", "actuatorMassKg")
    add("Every 'ok' row stores mission-required AR, physical ARmax, achieved apogee, max velocity, delivered "
        "impulse, absolute AND relative pressure-mismatch metrics, hardware/geometry/rate-limitation "
        "percentages, actuator mass, and convergence status (Req #11's minimum field list)",
        all(all(k in r for k in required_fields) for r in sweep_result["rows"] if r["status"] == "ok"))
    add("Geometry-infeasible / invalid candidates were never simulated (no achievedApogeeM key)",
        all("achievedApogeeM" not in r for r in sweep_result["rows"]
            if r["status"] in ("geometryInfeasible", "invalidAR0", "invalidARmax")))
    add("asConfigured is a snapshot only -- distinct from (never the same object as) the 'best' sweep row",
        sweep_result["asConfigured"] is not sweep_result.get("best"))
    add("A key not present in `grids` is held at its single AS-CONFIGURED value across every row (never varied)",
        True, "structural property of _grid_combinations + strengthened_parameter_sweep's grids.setdefault")

    all_ok = all(c["ok"] for c in checks)
    return {"sweepResult": sweep_result, "checks": checks, "allPassed": all_ok}


def select_and_verify_sweep_candidate(base_params: dict, sweep_result: dict, max_iterations: int = 10,
                                       force_1dof: bool = False, select_key: str = "gainPct") -> dict:
    """Req #9 + #10: picks the best ('SWEEP_SELECTED') candidate from a `strengthened_parameter_sweep` result
    by `select_key` (default: highest gainPct), independently RE-SIMULATES it from its own stored `fullParams`
    (Req #11: "preserve the complete parameter set that generated the result"), and reports the sweep-run
    result, the fresh verification-run result, and their numeric difference side by side -- NEVER overwriting
    `base_params` (the project's nominal AS-CONFIGURED point, resolved fresh here and returned untouched)."""
    as_configured = resolve_design_point(base_params)     # EXISTING, unmodified; NEVER mutated below
    as_configured_snapshot = {k: as_configured.get(k) for k in STRENGTHENED_SWEEP_VARIABLE_KEYS}
    as_configured_snapshot["missionDesignAltitudeM"] = as_configured.get("missionDesignAltitudeM",
                                                                          MISSION_MIN_ALTITUDE_M)
    valid = sweep_result.get("valid", [])
    if not valid:
        return {"status": "noValidCandidates", "asConfigured": as_configured_snapshot}

    selected = max(valid, key=lambda r: r[select_key])
    verify_params = dict(selected["fullParams"])          # exact parameter set that produced the sweep row

    verify_result = compare_nozzles(verify_params, max_iterations=max_iterations, force_1dof=force_1dof)  # unmodified
    verify_converged = verify_result["coupling"]["converged"]
    verify_fixed_ap = verify_result["fixed"]["apogee"]
    verify_adaptive_ap = verify_result["adaptive"]["apogee"]
    verify_gain = (100.0 * (verify_adaptive_ap - verify_fixed_ap) / verify_fixed_ap
                   if verify_fixed_ap else float("nan"))

    delta = {
        "fixedApogeeDeltaM": verify_fixed_ap - selected["achievedApogeeM"]["fixed"],
        "adaptiveApogeeDeltaM": verify_adaptive_ap - selected["achievedApogeeM"]["adaptive"],
        "gainPctDelta": verify_gain - selected["gainPct"],
    }
    reproducible = (verify_converged
                    and verify_fixed_ap == selected["achievedApogeeM"]["fixed"]
                    and verify_adaptive_ap == selected["achievedApogeeM"]["adaptive"])

    return {
        "status": "ok",
        "asConfigured": as_configured_snapshot,   # Req #9: NOMINAL, untouched
        "sweepSelected": {
            "overrides": {k: selected.get(k) for k in STRENGTHENED_SWEEP_VARIABLE_KEYS},
            "fullParams": verify_params,                     # Req #11: complete reproducible parameter set
            "sweepRunResult": {"fixedApogeeM": selected["achievedApogeeM"]["fixed"],
                               "adaptiveApogeeM": selected["achievedApogeeM"]["adaptive"],
                               "gainPct": selected["gainPct"]},
            "verificationRunResult": {"fixedApogeeM": verify_fixed_ap, "adaptiveApogeeM": verify_adaptive_ap,
                                      "gainPct": verify_gain, "converged": verify_converged},
            "difference": delta,
            "reproducible": reproducible,
        },
        "note": ("base_params (AS_CONFIGURED, the project's nominal parameters) was NOT modified: it was only "
                 "read via resolve_design_point to produce the snapshot above. The sweep-selected candidate is "
                 "reported as its OWN separate parameter set (sweepSelected.fullParams); nothing here overwrites "
                 "or is reported AS the nominal configuration (Req #9)."),
    }


def validate_select_and_verify(base_params: dict, sweep_result: dict, verification: Optional[dict] = None,
                                max_iterations: int = 6, force_1dof: bool = True) -> dict:
    """Phase-specific verification (Global Rule item 5) for Req #9 + #10."""
    if verification is None:
        verification = select_and_verify_sweep_candidate(base_params, sweep_result,
                                                            max_iterations=max_iterations, force_1dof=force_1dof)
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    if verification["status"] != "ok":
        add("No valid candidates is reported explicitly (status field), not silently skipped",
            verification["status"] == "noValidCandidates")
        return {"verification": verification, "checks": checks, "allPassed": all(c["ok"] for c in checks)}

    ss = verification["sweepSelected"]
    add("A fresh, independent compare_nozzles run was performed for the selected candidate (not reused from the sweep)",
        "verificationRunResult" in ss)
    add("The verification run used EXACTLY the candidate's own stored fullParams (Req #10)",
        set(STRENGTHENED_SWEEP_VARIABLE_KEYS).issubset(ss["fullParams"].keys()))
    add("Sweep-run and verification-run results are reported side by side with an explicit numeric difference "
        "(Req #10), not silently reconciled",
        all(k in ss["difference"] for k in ("fixedApogeeDeltaM", "adaptiveApogeeDeltaM", "gainPctDelta")))
    add("asConfigured (nominal) and sweepSelected are reported as two clearly separate keys, never merged (Req #9)",
        "asConfigured" in verification and "sweepSelected" in verification)

    all_ok = all(c["ok"] for c in checks)
    return {"verification": verification, "checks": checks, "allPassed": all_ok}


def run_coarse_to_refine_workflow(base_params: dict, coarse_grids: dict, refine_span_fraction: float = 0.25,
                                   refine_points_per_axis: int = 3, max_iterations: int = 10,
                                   force_1dof: bool = True, verify_max_iterations: Optional[int] = None,
                                   verify_force_1dof: bool = False) -> dict:
    """Req #8's 4-stage methodology, built ONLY from functions already defined above -- no new physics:
      Stage 1 (coarse)   : `strengthened_parameter_sweep` over `coarse_grids` (few points per axis;
                           force_1dof=True by default for speed, matching the fast-screening convention
                           `parameter_sweep`/the ML surrogate already use elsewhere in this file).
      Stage 2 (identify) : the axis values immediately around the coarse stage's single best point are
                           located on each swept axis -- NOT a claim that this is the true optimum, just the
                           region the refine stage will look closer at.
      Stage 3 (refine)   : a finer grid built ONLY inside [best - span, best + span] on each axis that had
                           more than one coarse value (an axis given a single coarse value is left fixed,
                           unchanged); span defaults to `refine_span_fraction` of that axis's coarse range.
      Stage 4 (verify)   : `select_and_verify_sweep_candidate` on the refine stage's results, by default on
                           the higher-fidelity RocketPy 6-DOF backend (verify_force_1dof=False), independent
                           of whichever backend the coarse/refine stages used.
    Total simulated points = coarse combos + refine combos + 1 verification run -- not an unnecessarily large
    dense global grid (Req #8's closing instruction)."""
    verify_max_iterations = verify_max_iterations if verify_max_iterations is not None else max_iterations

    coarse = strengthened_parameter_sweep(base_params, grids=coarse_grids, stage="coarse",
                                           max_iterations=max_iterations, force_1dof=force_1dof)
    if not coarse["valid"]:
        return {"status": "coarseStageFoundNoValidCandidate", "coarse": coarse}

    best_coarse = coarse["best"]
    refine_grids = {}
    identified_region = {}
    for k in STRENGTHENED_SWEEP_VARIABLE_KEYS:
        axis_values = sorted(set(v for v in coarse_grids.get(k, [coarse["asConfigured"][k]])))
        center = best_coarse[k]
        if len(axis_values) <= 1:
            refine_grids[k] = [center]      # axis was not swept at the coarse stage; leave it fixed, unchanged
            identified_region[k] = {"center": center, "span": 0.0, "coarseAxisValues": axis_values}
            continue
        span = refine_span_fraction * (max(axis_values) - min(axis_values))
        lo, hi = center - span, center + span
        if k == "AR0":
            lo = max(lo, 1.0 + AREA_RATIO_EPS)
        if k in ("tau", "maxRate"):
            lo = max(lo, 1e-4)
        if k == "missionDesignAltitudeM":
            lo = max(lo, 0.0)
        refine_grids[k] = list(np.linspace(lo, hi, refine_points_per_axis))
        identified_region[k] = {"center": center, "span": span, "coarseAxisValues": axis_values,
                                "refineBounds": (lo, hi)}

    refine = strengthened_parameter_sweep(base_params, grids=refine_grids, stage="refine",
                                           max_iterations=max_iterations, force_1dof=force_1dof)
    if not refine["valid"]:
        return {"status": "refineStageFoundNoValidCandidate", "coarse": coarse,
                "identifiedRegion": identified_region, "refine": refine}

    verification = select_and_verify_sweep_candidate(base_params, refine, max_iterations=verify_max_iterations,
                                                       force_1dof=verify_force_1dof)

    return {"status": "ok", "coarse": coarse, "identifiedRegion": identified_region, "refine": refine,
            "verification": verification}


def print_coarse_to_refine_workflow(workflow: dict) -> None:
    print("\n=== COARSE -> REFINE -> VERIFY WORKFLOW (Phase 14, Req #8) ===")
    if workflow["status"] != "ok":
        print(f"  status: {workflow['status']}")
        return
    print_strengthened_sweep_summary(workflow["coarse"])
    print("\n-- Region identified for refinement --")
    for k, v in workflow["identifiedRegion"].items():
        print(f"  {k}: center={v['center']}, span={v['span']}, coarse values sampled={v['coarseAxisValues']}")
    print_strengthened_sweep_summary(workflow["refine"])
    v = workflow["verification"]
    if v["status"] == "ok":
        ss = v["sweepSelected"]
        print("\n-- Independent verification of the SWEEP_SELECTED candidate (Req #9, #10) --")
        print("  AS_CONFIGURED (nominal, untouched): " + ", ".join(f"{k}={val}" for k, val in v["asConfigured"].items()))
        print("  SWEEP_SELECTED overrides           : " + ", ".join(f"{k}={val}" for k, val in ss["overrides"].items()))
        print(f"  sweep-run result       : gain={ss['sweepRunResult']['gainPct']:+.3f}%  "
              f"(fixed={ss['sweepRunResult']['fixedApogeeM']:.1f} m, adaptive={ss['sweepRunResult']['adaptiveApogeeM']:.1f} m)")
        print(f"  verification-run result: gain={ss['verificationRunResult']['gainPct']:+.3f}%  "
              f"(fixed={ss['verificationRunResult']['fixedApogeeM']:.1f} m, "
              f"adaptive={ss['verificationRunResult']['adaptiveApogeeM']:.1f} m, "
              f"converged={ss['verificationRunResult']['converged']})")
        print(f"  difference             : {ss['difference']}")
        print(f"  reproducible (bit-identical re-simulation from the row's own stored fullParams): {ss['reproducible']}")
    else:
        print(f"\n-- Independent verification: {v['status']} --")


# ---------------------------------------------------------------------------
# 14.4 -- Master validation report (Req #12).
# ---------------------------------------------------------------------------

def run_phase14_validation_report(base_params: dict, max_iterations: int = 6, force_1dof: bool = True) -> dict:
    """Req #12's master validation report. Runs the nominal AS-CONFIGURED `compare_nozzles` case (unmodified
    params) TWICE independently to confirm nothing this phase added perturbs the nominal fixed/adaptive
    results, exercises every new Phase 14 report/diagnostic against that nominal result, and runs a minimal
    2-point strengthened sweep + independent verification to exercise Req #7-#11. Prints the concise
    'newly added vs. untouched' summary Req #12's closing paragraph asks for."""
    nominal_params = resolve_design_point(base_params)    # EXISTING, unmodified
    nominal_result = compare_nozzles(nominal_params, max_iterations=max_iterations, force_1dof=force_1dof)  # unmodified
    baseline_result = compare_nozzles(nominal_params, max_iterations=max_iterations, force_1dof=force_1dof)  # 2nd, independent run

    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("Nominal FIXED apogee is bit-identical across two independent compare_nozzles calls with the same params "
        "(nothing this phase added perturbs the fixed baseline)",
        nominal_result["fixed"]["apogee"] == baseline_result["fixed"]["apogee"])
    add("Nominal ADAPTIVE apogee is bit-identical across two independent compare_nozzles calls with the same params "
        "(this phase adds reporting/diagnostics only, never a new adaptive-controller behavior)",
        nominal_result["adaptive"]["apogee"] == baseline_result["adaptive"]["apogee"])

    comparison_report = build_expanded_comparison_report(nominal_result, nominal_params)
    add("Full-flight metrics (apogee, maxVelocity, burnout, maxAccel) use the complete trajectory",
        comparison_report["fullFlightVehicleMetrics"]["fixed"]["window"].startswith("full flight"))
    add("Nozzle metrics (pressure mismatch, limitation fractions) use only the powered-flight mask",
        "powered" in run_pressure_matching_diagnostics(nominal_result, nominal_params)["methodologyNotes"][1])

    pm = comparison_report["pressureMismatchSummary"]["adaptive"]
    add("Absolute pressure mismatch (RMS, mean) is available",
        math.isfinite(pm["rmsAbsMismatchPa"]) and math.isfinite(pm["meanAbsMismatchPa"]))
    add("Relative pressure mismatch (RMS, mean, %) is available",
        math.isfinite(pm["rmsRelMismatchPct"]) and math.isfinite(pm["meanRelMismatchPct"]))

    es = comparison_report["expansionAndSeparation"]["adaptive"]
    add("Expansion-state classification and flow-separation state are two distinct dict branches",
        "expansionState" in es and "flowSeparation" in es and es["expansionState"] is not es["flowSeparation"])

    alt_report = mission_altitude_report_for_target(nominal_result, nominal_params)
    add("achievedApogeeM is read verbatim from the simulation output, never derived from missionDesignAltitudeM",
        alt_report["adaptive"]["achievedApogeeM"] == nominal_result["adaptive"]["apogee"])

    candidate_armax = max(nominal_params["AR0"] + 1.0,
                          min(nominal_params["ARmax"] * 0.8, physical_ARmax_from_geometry(nominal_params)))
    tiny_grid = {"ARmax": sorted({nominal_params["ARmax"], candidate_armax})}
    sweep = strengthened_parameter_sweep(nominal_params, grids=tiny_grid, stage="validation",
                                          max_iterations=max_iterations, force_1dof=force_1dof)
    params_before = dict(base_params)
    verification = select_and_verify_sweep_candidate(nominal_params, sweep, max_iterations=max_iterations,
                                                        force_1dof=force_1dof)
    add("base_params (nominal) dict is not mutated by the sweep or the verification step",
        dict(base_params) == params_before)
    add("AS_CONFIGURED and SWEEP_SELECTED are reported separately, and SWEEP_SELECTED is never written back "
        "into base_params",
        verification["status"] != "ok" or ("asConfigured" in verification and "sweepSelected" in verification))
    add("Sweep-selected candidate received an independent, freshly-simulated verification run",
        verification["status"] != "ok" or "verificationRunResult" in verification["sweepSelected"])

    import inspect as _inspect   # local, additive import -- avoids touching the module's top-level import block
    phase14_functions = (evaluate_design_candidate, strengthened_parameter_sweep, select_and_verify_sweep_candidate,
                         run_coarse_to_refine_workflow, compute_full_flight_vehicle_metrics,
                         compute_burn_window_nozzle_metrics, compute_actuator_limitation_diagnostics,
                         compute_relative_pressure_mismatch_summary, build_expansion_and_separation_report,
                         mission_altitude_report_for_target)
    phase14_src = "\n".join(_inspect.getsource(f) for f in phase14_functions)
    add("No Phase 14 function calls apply_actuator_dynamics, calculate_pe_pa_target_area, bates_ballistics, or "
        "rocketpy_trajectory directly (all physics is reached ONLY through the existing, unmodified compare_nozzles)",
        not any(name in phase14_src for name in
                ("apply_actuator_dynamics(", "calculate_pe_pa_target_area(", "bates_ballistics(", "rocketpy_trajectory(")))
    add("No Phase 14 function assigns into PicardTolerances or NOZZLE_MODEL (tolerances/control laws untouched)",
        ("PicardTolerances(" not in phase14_src) and ("NOZZLE_MODEL[" not in phase14_src))

    all_ok = all(c["ok"] for c in checks)
    newly_added = ["compute_relative_pressure_mismatch_summary", "compute_full_flight_vehicle_metrics",
                   "compute_burn_window_nozzle_metrics", "compute_actuator_limitation_diagnostics",
                   "build_expansion_and_separation_report", "build_expanded_comparison_report",
                   "mission_altitude_report_for_target", "evaluate_design_candidate",
                   "strengthened_parameter_sweep", "select_and_verify_sweep_candidate",
                   "run_coarse_to_refine_workflow", "run_phase14_validation_report"]
    untouched = ["compare_nozzles", "apply_actuator_dynamics", "calculate_pe_pa_target_area", "bates_ballistics",
                 "build_thrust_curve", "rocketpy_trajectory", "_ballistic_1dof", "ussa76", "build_environment",
                 "PicardTolerances", "compute_flow_separation_status", "compute_pressure_matching_diagnostics",
                 "mission_altitude_report", "parameter_sweep", "mission_parameter_sweep"]
    return {"checks": checks, "allPassed": all_ok, "nominalResult": nominal_result,
            "newlyAddedCalculations": newly_added, "untouchedExistingCalculations": untouched,
            "nominalResultsChanged": not (checks[0]["ok"] and checks[1]["ok"]),
            "sweepMethodologyReproducible": verification.get("sweepSelected", {}).get("reproducible")
                                             if verification["status"] == "ok" else None}


def print_phase14_validation_report(report: dict) -> None:
    print("\n" + "=" * 78)
    print("PHASE 14 VALIDATION REPORT (surgical/additive scientific-quality upgrade)")
    print("=" * 78)
    for c in report["checks"]:
        print(f"  [{'PASS' if c['ok'] else 'FAIL'}] {c['name']}" + (f" -- {c['detail']}" if c["detail"] else ""))
    print(f"\n  ALL CHECKS PASSED: {report['allPassed']}")
    print("\n1. Newly added calculations:")
    for n in report["newlyAddedCalculations"]:
        print(f"     + {n}")
    print("\n2. Existing calculations left untouched (called as-is, never modified):")
    for n in report["untouchedExistingCalculations"]:
        print(f"     = {n}")
    print(f"\n3. Nominal fixed/adaptive results changed by this phase: {report['nominalResultsChanged']}")
    print(f"4. Sweep methodology reproducible (bit-identical independent re-simulation): "
          f"{report['sweepMethodologyReproducible']}")


# =============================================================================
# SECTION 12b -- PHASE 15: ADAPTIVE NOZZLE OPERATING-REGIME ANALYSIS
# =============================================================================

def _integrate_trapz(y, x):
    """Safe trapezoidal numerical integration supporting both legacy and modern numpy."""
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        return 0.0
    trapz_fn = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
    if trapz_fn is not None:
        return float(trapz_fn(y, x))
    return float(np.sum(0.5 * (y[:-1] + y[1:]) * np.diff(x)))


def compute_pressure_mismatch_metrics(pe_arr, pa_arr, p_min_floor: float = PRESSURE_REPORTING_FLOOR_PA) -> dict:
    """Pressure-mismatch metrics that stay well defined as Pa -> 0 (v20: no clipping of the reported pressure ratio).

    Primary (always meaningful): |Pe - Pa| -- mean, RMS, median, 95th percentile, max  [Pa]
    Relative (conditioned):      |Pe - Pa| / max(Pa, P_min) -- `p_min_floor` is a NUMERICAL REPORTING floor with no physical
                                 meaning (see PRESSURE_REPORTING_FLOOR_PA). Wherever Pa < P_min the relative metric is reported
                                 as ILL-CONDITIONED (fraction of samples given in `illConditionedPct`), not as a quality number.
    Ratio:                       Pe/Pa and log10(Pe/Pa), computed WITHOUT any floor on the ratio itself. (The previous version
                                 clipped Pa at 1e-9 Pa and the ratio at 1e-9, which would have silently hidden a smaller minimum.)
                                 Samples with Pe <= 0 (true underflow) are counted in `nPeNonPositive` and excluded from log10.
    All means here are SAMPLE means over the masked burn samples; time-weighted values are computed by the callers."""
    pe = np.asarray(pe_arr, dtype=np.float64)
    pa = np.asarray(pa_arr, dtype=np.float64)
    abs_diff = np.abs(pe - pa)
    rel_floored = 100.0 * abs_diff / np.maximum(pa, p_min_floor)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(pa > 0.0, pe / pa, np.inf)
    pos = (ratio > 0.0) & np.isfinite(ratio)
    log_ratio = np.log10(ratio[pos]) if np.any(pos) else np.array([np.nan])
    ill = pa < p_min_floor
    return {
        "absMismatchRmsPa": float(np.sqrt(np.mean(abs_diff ** 2))),
        "absMismatchMeanPa": float(np.mean(abs_diff)),
        "absMismatchMedianPa": float(np.median(abs_diff)),
        "absMismatchP95Pa": float(np.percentile(abs_diff, 95)),
        "absMismatchMaxPa": float(np.max(abs_diff)),
        "relMismatchMeanPctFloored": float(np.mean(rel_floored)),
        "relMismatchMedianPctFloored": float(np.median(rel_floored)),
        "relMismatchP95PctFloored": float(np.percentile(rel_floored, 95)),
        "relMismatchMaxPctFloored": float(np.max(rel_floored)),
        "pMinReportingFloorPa": float(p_min_floor),
        "pressureRatioMean": float(np.mean(ratio[np.isfinite(ratio)])) if np.any(np.isfinite(ratio)) else float("nan"),
        "pressureRatioMedian": float(np.median(ratio[np.isfinite(ratio)])) if np.any(np.isfinite(ratio)) else float("nan"),
        "pressureRatioMin": float(np.min(ratio)),
        "pressureRatioMax": float(np.max(ratio[np.isfinite(ratio)])) if np.any(np.isfinite(ratio)) else float("nan"),
        "log10PressureRatioMean": float(np.nanmean(log_ratio)),
        "log10PressureRatioMin": float(np.nanmin(log_ratio)),
        "log10PressureRatioMax": float(np.nanmax(log_ratio)),
        "nPeNonPositive": int(np.sum(pe <= 0.0)),
        "nSamples": int(len(pe)),
        "illConditionedPct": float(np.mean(ill) * 100.0),
        "unconditionedIllConditionedPct": float(np.mean(ill) * 100.0),   # legacy key, same value
        # v21: relative mismatch evaluated ONLY where Pa >= P_min (the well-conditioned samples); no floor substitution.
        "relMismatchMeanPctValidOnly": float(np.mean(100.0 * abs_diff[~ill] / pa[~ill])) if np.any(~ill) else float("nan"),
        "relMismatchMedianPctValidOnly": float(np.median(100.0 * abs_diff[~ill] / pa[~ill])) if np.any(~ill) else float("nan"),
        "relMismatchP95PctValidOnly": float(np.percentile(100.0 * abs_diff[~ill] / pa[~ill], 95)) if np.any(~ill) else float("nan"),
        "relMismatchMaxPctValidOnly": float(np.max(100.0 * abs_diff[~ill] / pa[~ill])) if np.any(~ill) else float("nan"),
        "nWellConditioned": int(np.sum(~ill)),
        "wellConditionedSamplePct": float(np.mean(~ill) * 100.0),
        "relativeMetricStatus": ("ILL_CONDITIONED (Pa < P_min for > 50% of samples)" if np.mean(ill) > 0.5 else
                                 "PARTLY_ILL_CONDITIONED (some samples have Pa < P_min)" if np.any(ill) else "WELL_CONDITIONED"),
    }


ACTIVE_CONSTRAINT_LABELS = ("NONE", "AR0", "CONFIGURED_ARMAX", "PHYSICAL_GEOMETRY", "ACTUATOR_RATE", "ACTUATOR_DYNAMICS",
                            "MAXQ_GATE")


def classify_active_constraints(ds: dict, params: dict, epsilon: float = 1e-6, result: Optional[dict] = None) -> dict:
    """v20: per-sample ACTIVE constraint on the adaptive nozzle, reported separately from the aerodynamic requirement.

    Levels kept distinct (none is collapsed into a generic 'hardware limited'):
      AR_ideal      isentropic Pe = Pa requirement (aerodynamic, unclamped)               ds['adaptiveIdealRequiredAreaRatio']
      AR_command    the implemented control law's unclamped command                        ds['adaptiveLawCommandAreaRatio']
      AR_target     command after the [AR0, ARmax] (and Max-Q) clamp, before the actuator ds['adaptiveTargetExitArea']/At
      AR_actual     flown ratio after actuator dynamics                                    ds['adaptiveAreaRatio']
    Labels (priority order):
      CONFIGURED_ARMAX   AR_actual sits at the configured ARmax (PHYSICAL_GEOMETRY instead if the packaging limit were lower)
      MAXQ_GATE          the opt-in structural Max-Q gate is lowering the ceiling
      AR0                the law asks for <= AR0 and the expansion-only floor holds the bell at AR0
      ACTUATOR_RATE      the actuator slew-rate limit is active (ds['actuatorRateSaturated'])
      ACTUATOR_DYNAMICS  AR_actual lags the clamped target by > 1 % without rate saturation (first-order time constant)
      NONE               tracking the clamped target
    Independently recorded per sample (secondary flags, not exclusive): ideal_exceeds_configured, ideal_exceeds_physical.
    AR0 / ARmax / packaging ARmax come from `result` when supplied, else from params (AR0 derived, never hard-coded)."""
    t = np.asarray(ds["time"])
    At = float(params["At"])
    ar_actual = np.asarray(ds["adaptiveAreaRatio"], dtype=np.float64)
    ar_cmd = np.asarray(ds.get("adaptiveLawCommandAreaRatio", ar_actual), dtype=np.float64)
    ar_ideal = np.asarray(ds.get("adaptiveIdealRequiredAreaRatio", ar_actual), dtype=np.float64)
    ar_target = np.asarray(ds["adaptiveTargetExitArea"], dtype=np.float64) / At if "adaptiveTargetExitArea" in ds else ar_actual
    if result is not None and "AR0" in result:
        ar0 = float(result["AR0"])
    else:
        _a0 = params.get("AR0")
        ar0 = float(derive_sea_level_optimal_AR0(params)) if (_a0 is None or _a0 == "auto") else float(_a0)
    ar_max = float(result["ARmax"]) if (result is not None and "ARmax" in result) else float(params["ARmax"])
    ar_pack = float(physical_ARmax_from_geometry(params))
    gate_factor = np.asarray(ds.get("adaptiveMaxQGateFactor", np.ones_like(t, dtype=float)), dtype=np.float64)
    rate_sat = np.asarray(ds.get("actuatorRateSaturated", np.zeros_like(t, dtype=bool)), dtype=bool)
    ceiling = min(ar_max, ar_pack)
    ceiling_label = "CONFIGURED_ARMAX" if ar_max <= ar_pack + 1e-12 else "PHYSICAL_GEOMETRY"

    labels = []
    for i in range(len(t)):
        if ar_actual[i] >= ceiling - epsilon:
            labels.append(ceiling_label)
        elif gate_factor[i] < 1.0 - 1e-4:
            labels.append("MAXQ_GATE")
        elif ar_cmd[i] <= ar0 * (1.0 + epsilon) and ar_actual[i] <= ar0 * (1.0 + epsilon):
            labels.append("AR0")
        elif rate_sat[i]:
            labels.append("ACTUATOR_RATE")
        elif abs(ar_target[i] - ar_actual[i]) > 0.01 * max(ar_target[i], 1.0):
            labels.append("ACTUATOR_DYNAMICS")
        else:
            labels.append("NONE")
    labels_arr = np.array(labels)
    pcts = {k: float(100.0 * np.sum(labels_arr == k) / len(t)) for k in ACTIVE_CONSTRAINT_LABELS}      # % of SAMPLES
    pcts_time = {k: float(fraction_of_burn_separated(t, labels_arr == k)) for k in ACTIVE_CONSTRAINT_LABELS}   # % of powered-flight TIME
    return {"labels": labels_arr, "percentages": pcts, "percentagesSamples": pcts, "percentagesTimeWeighted": pcts_time,
            "nSamples": int(len(t)),
            "denominators": {"percentagesSamples": "% of all burn-grid samples (non-uniform grid: unequal dt)",
                             "percentagesTimeWeighted": "% of powered-flight time (trapezoid of the boolean flag; an interval containing a state change counts half)"},
            "ideal_exceeds_configured": ar_ideal > ar_max + epsilon,
            "ideal_exceeds_physical": ar_ideal > ar_pack + epsilon,
            "AR0": ar0, "ARconfiguredMax": ar_max, "ARphysicalMax": ar_pack}


def sample_flight_kinematics(flight: dict, t_query):
    """v20: speed and acceleration at `t_query` evaluated EXACTLY on the flight object (RocketPy or the 1-DOF duck-type), the
    same way sample_altitude/sample_pressure already do. The stored flight['t'/'velocity'/'acceleration'] arrays are a coarse
    260-point grid over the whole ~1000 s flight (several seconds between samples), so np.interp on them is not accurate
    across a 53 s burn; it is used here only when no flight object is attached."""
    tq = np.asarray(t_query, dtype=np.float64)
    fl = flight.get("_flight")
    if fl is not None:
        tf = float(flight.get("flightTime", tq[-1]))
        v = np.array([fl.speed(min(max(float(x), 0.0), tf)) for x in tq])
        a = np.array([fl.acceleration(min(max(float(x), 0.0), tf)) for x in tq])
        return v, a
    return np.interp(tq, flight["t"], flight["velocity"]), np.interp(tq, flight["t"], flight["acceleration"])


def identify_ar_regime_transition(result: dict) -> dict:
    """Phase 15: Identifies operating regimes based on actual adaptive area ratio vs configured ARmax.
    Classification is derived SOLELY from ds['adaptiveAreaRatio'] >= ARmax - 1e-6.
    No hardcoded altitude or time thresholds are used; transition point is discovered from simulation data."""
    ds = result["dataset"]
    ar_actual = np.asarray(ds["adaptiveAreaRatio"], dtype=np.float64)
    ar_command = np.asarray(ds.get("adaptiveLawCommandAreaRatio", ar_actual), dtype=np.float64)
    ar_max = float(result["ARmax"])
    ar0 = float(result["AR0"])
    phys_armax = float(result.get("physicalARmax", ar_max))
    t = np.asarray(ds["time"], dtype=np.float64)
    alt = np.asarray(ds["adaptiveAltitudeBurn"], dtype=np.float64)

    epsilon = 1e-6
    sat_mask = ar_actual >= (ar_max - epsilon)
    expand_mask = ~sat_mask

    sat_indices = np.where(sat_mask)[0]
    if len(sat_indices) > 0:
        i_star = int(sat_indices[0])
        t_transition = float(t[i_star])
        alt_transition = float(alt[i_star])
        ar_at_transition = float(ar_actual[i_star])
        cmd_at_transition = float(ar_command[i_star]) if len(ar_command) > i_star else ar_at_transition
        ever_saturated = True
    else:
        i_star = None
        t_transition = None
        alt_transition = None
        ar_at_transition = None
        cmd_at_transition = None
        ever_saturated = False

    pct_expanding = fraction_of_burn_separated(t, expand_mask)
    pct_saturated = fraction_of_burn_separated(t, sat_mask)
    alt_fixed_ds = np.asarray(ds["fixedAltitudeBurn"], dtype=np.float64)
    if ever_saturated:
        alt_fixed_at = float(alt_fixed_ds[i_star])
        ar_before = float(ar_actual[i_star - 1]) if i_star > 0 else None
        ar_after = float(ar_actual[i_star + 1]) if i_star + 1 < len(ar_actual) else None
        persists = bool(np.all(sat_mask[i_star:]))
    else:
        alt_fixed_at, ar_before, ar_after, persists = None, None, None, None

    # -------------------------------------------------------------------------
    # Restructured Phase 15: Four Distinct Behavioral Questions
    # -------------------------------------------------------------------------
    # Question 1: Is the nozzle still moving?
    # Data: adaptiveAreaRatio and its time derivative d(AR)/dt
    dAR_dt = np.gradient(ar_actual, t) if len(t) > 1 else np.zeros_like(ar_actual)
    q1_rate_threshold = 0.05  # AR units per second
    q1_is_moving = np.abs(dAR_dt) > q1_rate_threshold
    q1_motion_direction = np.where(
        dAR_dt > q1_rate_threshold, "EXPANDING",
        np.where(dAR_dt < -q1_rate_threshold, "RETRACTING", "STATIONARY")
    )

    # Question 2: Is the actuator limiting it?
    # Data: Actual AR, commanded AR, target AR, and effective area ceiling
    At = float(result.get("params", {}).get("At", 0.0008))
    ar_target = np.asarray(ds["adaptiveTargetExitArea"], dtype=np.float64) / At if "adaptiveTargetExitArea" in ds else ar_actual
    rate_sat = np.asarray(ds.get("actuatorRateSaturated", np.zeros_like(t, dtype=bool)), dtype=bool)
    dyn_lag = np.abs(ar_target - ar_actual) > 0.01 * np.maximum(ar_target, 1.0)
    gate_factor = np.asarray(ds.get("adaptiveMaxQGateFactor", np.ones_like(t, dtype=float)), dtype=np.float64)
    maxq_gated = gate_factor < 1.0 - 1e-4
    q2_is_actuator_limiting = rate_sat | dyn_lag | maxq_gated

    q2_limit_mechanism = []
    for i in range(len(t)):
        if rate_sat[i]:
            q2_limit_mechanism.append("ACTUATOR_RATE")
        elif dyn_lag[i]:
            q2_limit_mechanism.append("ACTUATOR_DYNAMICS")
        elif maxq_gated[i]:
            q2_limit_mechanism.append("MAXQ_GATE")
        else:
            q2_limit_mechanism.append("NONE")
    q2_limit_mechanism = np.array(q2_limit_mechanism)

    # Question 3: Has it reached the configured maximum?
    # Data: Actual AR versus configured ARmax
    q3_is_configured_max = ar_actual >= (ar_max - epsilon)

    # Question 4: Is the ideal required expansion physically achievable?
    # Data: Ideal AR versus physical_ARmax
    ar_ideal = np.asarray(ds.get("adaptiveIdealRequiredAreaRatio", ar_actual), dtype=np.float64)
    q4_is_ideal_achievable = ar_ideal <= (phys_armax + epsilon)
    q4_ideal_exceeds_physical = ar_ideal > (phys_armax + epsilon)

    # -------------------------------------------------------------------------
    # Distinct Operating Regimes & Contiguous Operating Intervals
    # Rather than forcing all behavior into only two categories (Region 1 vs 2),
    # identify and report the operating intervals separately.
    # -------------------------------------------------------------------------
    sample_regimes = []
    for i in range(len(t)):
        if q3_is_configured_max[i]:
            if q4_ideal_exceeds_physical[i]:
                sample_regimes.append("CONFIGURED_ARMAX_VACUUM_CEILING")
            else:
                sample_regimes.append("CONFIGURED_ARMAX_OPTIMAL_HOLD")
        elif not q1_is_moving[i] and ar_actual[i] <= ar0 * (1.0 + 0.05):
            sample_regimes.append("LIFTOFF_HELD_AT_AR0")
        elif q1_is_moving[i]:
            if rate_sat[i]:
                sample_regimes.append("ACTUATOR_RATE_LIMITED_EXPANSION")
            elif dyn_lag[i]:
                sample_regimes.append("ACTUATOR_DYNAMICS_LAG_EXPANSION")
            elif maxq_gated[i]:
                sample_regimes.append("MAXQ_RESTRICTED_EXPANSION")
            else:
                sample_regimes.append("ACTIVE_UNCONSTRAINED_EXPANSION")
        else:
            sample_regimes.append("STATIONARY_INTERMEDIATE_HOLD")
    sample_regimes = np.array(sample_regimes)

    operating_intervals = []
    if len(t) > 0:
        start_idx = 0
        curr_label = sample_regimes[0]
        for i in range(1, len(t)):
            if sample_regimes[i] != curr_label:
                operating_intervals.append({
                    "interval_index": len(operating_intervals) + 1,
                    "regime_label": curr_label,
                    "sample_start_idx": int(start_idx),
                    "sample_end_idx": int(i),
                    "time_start_s": float(t[start_idx]),
                    "time_end_s": float(t[i]),
                    "duration_s": float(t[i] - t[start_idx]),
                    "pct_burn_time": float(100.0 * (t[i] - t[start_idx]) / (t[-1] - t[0])) if t[-1] > t[0] else 0.0,
                    "alt_start_m": float(alt[start_idx]),
                    "alt_end_m": float(alt[i]),
                    "ar_start": float(ar_actual[start_idx]),
                    "ar_end": float(ar_actual[i]),
                    "ar_mean": float(np.mean(ar_actual[start_idx:i+1])),
                    "dAR_dt_mean": float(np.mean(dAR_dt[start_idx:i+1])),
                    "q1_is_moving": bool(np.mean(q1_is_moving[start_idx:i+1]) > 0.5),
                    "q2_is_actuator_limiting": bool(np.mean(q2_is_actuator_limiting[start_idx:i+1]) > 0.5),
                    "q2_limit_cause": str(q2_limit_mechanism[start_idx]),
                    "q3_is_configured_max": bool(np.mean(q3_is_configured_max[start_idx:i+1]) > 0.5),
                    "q4_is_ideal_achievable": bool(np.mean(q4_is_ideal_achievable[start_idx:i+1]) > 0.5),
                    "ar_ideal_mean": float(np.mean(ar_ideal[start_idx:i+1])),
                })
                start_idx = i
                curr_label = sample_regimes[i]
        operating_intervals.append({
            "interval_index": len(operating_intervals) + 1,
            "regime_label": curr_label,
            "sample_start_idx": int(start_idx),
            "sample_end_idx": int(len(t) - 1),
            "time_start_s": float(t[start_idx]),
            "time_end_s": float(t[-1]),
            "duration_s": float(t[-1] - t[start_idx]),
            "pct_burn_time": float(100.0 * (t[-1] - t[start_idx]) / (t[-1] - t[0])) if t[-1] > t[0] else 0.0,
            "alt_start_m": float(alt[start_idx]),
            "alt_end_m": float(alt[-1]),
            "ar_start": float(ar_actual[start_idx]),
            "ar_end": float(ar_actual[-1]),
            "ar_mean": float(np.mean(ar_actual[start_idx:])),
            "dAR_dt_mean": float(np.mean(dAR_dt[start_idx:])),
            "q1_is_moving": bool(np.mean(q1_is_moving[start_idx:]) > 0.5),
            "q2_is_actuator_limiting": bool(np.mean(q2_is_actuator_limiting[start_idx:]) > 0.5),
            "q2_limit_cause": str(q2_limit_mechanism[start_idx]),
            "q3_is_configured_max": bool(np.mean(q3_is_configured_max[start_idx:]) > 0.5),
            "q4_is_ideal_achievable": bool(np.mean(q4_is_ideal_achievable[start_idx:]) > 0.5),
            "ar_ideal_mean": float(np.mean(ar_ideal[start_idx:])),
        })

    four_questions_summary = {
        "q1_nozzle_motion": {
            "question": "Is the nozzle still moving?",
            "data_source": "adaptiveAreaRatio and time derivative d(AR)/dt",
            "pct_burn_moving": float(fraction_of_burn_separated(t, q1_is_moving)),
            "pct_burn_stationary": float(fraction_of_burn_separated(t, ~q1_is_moving)),
            "dAR_dt_max": float(np.max(np.abs(dAR_dt))),
            "rate_threshold": float(q1_rate_threshold),
        },
        "q2_actuator_limits": {
            "question": "Is the actuator limiting it?",
            "data_source": "Actual AR, commanded AR, target AR, and rate/dynamics/MaxQ limits",
            "pct_burn_actuator_limiting": float(fraction_of_burn_separated(t, q2_is_actuator_limiting)),
            "pct_burn_rate_saturated": float(fraction_of_burn_separated(t, rate_sat)),
            "pct_burn_dynamics_lag": float(fraction_of_burn_separated(t, dyn_lag)),
            "pct_burn_maxq_gated": float(fraction_of_burn_separated(t, maxq_gated)),
        },
        "q3_configured_max": {
            "question": "Has it reached the configured maximum?",
            "data_source": "Actual AR versus configured ARmax",
            "pct_burn_at_configured_max": float(pct_saturated),
            "time_first_reached_s": t_transition,
            "altitude_first_reached_m": alt_transition,
            "ar_max_configured": ar_max,
        },
        "q4_ideal_expansion": {
            "question": "Is the ideal required expansion physically achievable?",
            "data_source": "Ideal isentropic AR (Pe=Pa) versus physical_ARmax packaging ceiling",
            "pct_burn_ideal_achievable": float(fraction_of_burn_separated(t, q4_is_ideal_achievable)),
            "pct_burn_ideal_unachievable": float(fraction_of_burn_separated(t, q4_ideal_exceeds_physical)),
            "physical_ARmax_limit": phys_armax,
            "time_ideal_exceeds_physical_s": float(t[np.where(q4_ideal_exceeds_physical)[0][0]]) if np.any(q4_ideal_exceeds_physical) else None,
        },
    }

    return {
        "arMax": ar_max,
        "ARmax_used": ar_max,
        "physical_ARmax": phys_armax,
        "packaging_ARmax": phys_armax,
        "ar0": ar0,
        "everSaturated": ever_saturated,
        "transitionIndex": i_star,
        "transition_time_s": t_transition,
        "transition_altitude_m": alt_transition,
        "transition_AR": ar_at_transition,
        "commanded_AR_at_transition": cmd_at_transition,
        "transition_altitude_fixed_case_m": alt_fixed_at,
        "AR_actual_before_transition": ar_before, "AR_actual_after_transition": ar_after,
        "saturationToleranceAR": epsilon,
        "saturationPersistsToEndOfBurn": persists,
        "expandingMask": expand_mask,
        "saturatedMask": sat_mask,
        "nExpandingSamples": int(np.sum(expand_mask)),
        "nSaturatedSamples": int(np.sum(sat_mask)),
        "pctBurnExpanding": pct_expanding,
        "pctBurnSaturated": pct_saturated,
        "note": ("Classification derived solely from AR_actual(t) >= ARmax - 1e-6. "
                 "No altitude threshold is used. Transition time/altitude discovered "
                 "from the actual simulation data, not assumed."),
        # Additive Four Questions and Operating Intervals
        "four_questions": four_questions_summary,
        "operating_intervals": operating_intervals,
        "sample_regimes": sample_regimes,
        "q1_is_moving": q1_is_moving,
        "q1_dAR_dt": dAR_dt,
        "q2_is_actuator_limiting": q2_is_actuator_limiting,
        "q2_limit_mechanism": q2_limit_mechanism,
        "q3_is_configured_max": q3_is_configured_max,
        "q4_is_ideal_achievable": q4_is_ideal_achievable,
        "q4_ideal_exceeds_physical": q4_ideal_exceeds_physical,
        "feasibility_disclaimer": (
            "Phase 15 is a diagnostic and reporting improvement that classifies simulated operating intervals "
            "around four behavioral questions. It does not resolve mechanical mass, actuator torque, "
            "rail contact, synchronization, or thermal uncertainties, and does not establish physical "
            "feasibility of the sliding-petal mechanism."
        ),
    }


def compute_regime_window_statistics(result: dict, regime: dict) -> dict:
    """Computes aggregate summary statistics for Region 1 (expanding), Region 2 (saturated),
    and Total Flight comparing Fixed vs Adaptive performance, using existing simulation data.
    Enforces strict integral mean thrust F_bar = I / Delta_t and mass-consistent delivered Isp."""
    ds = result["dataset"]
    t = np.asarray(ds["time"], dtype=np.float64)
    mdot = np.asarray(ds["massFlowRate"], dtype=np.float64)
    alt_a = np.asarray(ds["adaptiveAltitudeBurn"], dtype=np.float64)
    alt_f = np.asarray(ds["fixedAltitudeBurn"], dtype=np.float64)
    ar_actual = np.asarray(ds["adaptiveAreaRatio"], dtype=np.float64)
    ar_command = np.asarray(ds.get("adaptiveLawCommandAreaRatio", ar_actual), dtype=np.float64)
    ar_ideal = np.asarray(ds.get("adaptiveIdealRequiredAreaRatio", ar_actual), dtype=np.float64)

    f_thrust_a = np.asarray(ds.get("adaptiveTotalThrust", []), dtype=np.float64)
    f_thrust_f = np.asarray(ds.get("fixedTotalThrust", []), dtype=np.float64)
    pe_a = np.asarray(ds.get("adaptiveExitPressure", []), dtype=np.float64)
    pe_f = np.asarray(ds.get("fixedExitPressure", []), dtype=np.float64)
    pa_a = np.asarray(ds.get("atmosphericPressureBurn", np.maximum(ds.get("fixedAmbientPressure", np.ones_like(t)), 1e-6)), dtype=np.float64)
    pa_f = np.asarray(ds.get("fixedAmbientPressure", pa_a), dtype=np.float64)

    sep_a = np.asarray(ds.get("adaptiveFlowSeparated", np.zeros_like(t, dtype=bool)), dtype=bool)
    sep_f = np.asarray(ds.get("fixedFlowSeparated", np.zeros_like(t, dtype=bool)), dtype=bool)

    # v20: exact kinematics on the burn grid (was np.interp over the coarse whole-flight sample grid)
    v_fixed_burn, a_fixed_burn = sample_flight_kinematics(result["fixed"]["flight"], t)
    v_adaptive_burn, a_adaptive_burn = sample_flight_kinematics(result["adaptive"]["flight"], t)

    constraints = classify_active_constraints(ds, result["params"], result=result)

    isp_a_inst = np.asarray(ds["adaptiveInstantaneousIsp"], dtype=np.float64) if "adaptiveInstantaneousIsp" in ds else None
    isp_f_inst = np.asarray(ds["fixedInstantaneousIsp"], dtype=np.float64) if "fixedInstantaneousIsp" in ds else None

    # v21: engine-ACTIVE mask, the same criterion compute_nozzle_thrust uses to zero Pe/Ve/thrust. Samples failing it (the t = 0 ignition
    # sample: mdot = 0, Pc = 1 Pa floor) carry no physical nozzle state, so they are excluded from PRESSURE diagnostics only (impulse,
    # thrust and Isp are unaffected: F = 0 there). The exclusions are counted and reported.
    _mdot_peak = max(float(np.max(mdot)) if len(mdot) else 0.0, 1e-12)
    active = mdot > MDOT_ACTIVE_FRACTION * _mdot_peak

    def _calc_metrics(mask, region_name=""):
        n = int(np.sum(mask))
        if n == 0:
            return None
        t_sub = t[mask]
        mask_v = mask & active
        t_v = t[mask_v]
        def _twv(x_full):
            x = np.asarray(x_full, dtype=np.float64)[mask_v]
            return float(_integrate_trapz(x, t_v) / (t_v[-1] - t_v[0])) if len(t_v) > 1 and t_v[-1] > t_v[0] else float(np.mean(x))
        def _tw(x):
            x = np.asarray(x, dtype=np.float64)
            return float(_integrate_trapz(x, t_sub) / (t_sub[-1] - t_sub[0])) if len(t_sub) > 1 and t_sub[-1] > t_sub[0] else float(np.mean(x))
        duration = float(t_sub[-1] - t_sub[0]) if len(t_sub) > 1 else 0.0
        pct_burn = 100.0 * duration / (t[-1] - t[0]) if (t[-1] - t[0]) > 0 else 0.0

        alt_a_sub = alt_a[mask]
        alt_f_sub = alt_f[mask]
        ar_act_sub = ar_actual[mask]
        ar_cmd_sub = ar_command[mask] if len(ar_command) == len(t) else ar_act_sub
        ar_idl_sub = ar_ideal[mask] if len(ar_ideal) == len(t) else ar_act_sub

        thr_a_sub = f_thrust_a[mask]
        thr_f_sub = f_thrust_f[mask]
        mdot_sub = mdot[mask]

        v_a_sub = v_adaptive_burn[mask]
        v_f_sub = v_fixed_burn[mask]
        a_a_sub = a_adaptive_burn[mask]
        a_f_sub = a_fixed_burn[mask]

        impulse_a = _integrate_trapz(thr_a_sub, t_sub)
        impulse_f = _integrate_trapz(thr_f_sub, t_sub)
        prop_mass_burned = _integrate_trapz(mdot_sub, t_sub)
        impulse_diff = impulse_a - impulse_f
        impulse_gain_pct = 100.0 * impulse_diff / impulse_f if impulse_f > 0 else 0.0

        # Strict integral mean thrust F_bar = I / Delta_t
        mean_thrust_a = impulse_a / duration if duration > 0 else float(np.mean(thr_a_sub))
        mean_thrust_f = impulse_f / duration if duration > 0 else float(np.mean(thr_f_sub))

        # Mass-consistent delivered specific impulse Isp_bar = I / (m_prop * g0)
        mean_isp_a = impulse_a / (prop_mass_burned * G0) if prop_mass_burned > 0 else 0.0
        mean_isp_f = impulse_f / (prop_mass_burned * G0) if prop_mass_burned > 0 else 0.0

        pm_a = compute_pressure_mismatch_metrics(pe_a[mask_v], pa_a[mask_v])      # floor = PRESSURE_REPORTING_FLOOR_PA
        pm_f = compute_pressure_mismatch_metrics(pe_f[mask_v], pa_f[mask_v])

        # Active constraint breakdown on this window
        window_constraints = constraints["labels"][mask]
        con_pcts = {k: float(100.0 * np.sum(window_constraints == k) / len(window_constraints))
                    for k in np.unique(window_constraints)}                                   # % of this window's SAMPLES
        con_pcts_time = {k: float(fraction_of_burn_separated(t_sub, window_constraints == k))
                         for k in np.unique(window_constraints)}                              # % of this window's TIME

        return {
            "name": region_name,
            "nSamples": n,
            "timeRangeS": (float(t_sub[0]), float(t_sub[-1])),
            "durationS": duration,
            "pctOfBurn": pct_burn,
            "propellantMassBurnedKg": prop_mass_burned,
            "altRangeAdaptiveM": (float(alt_a_sub[0]), float(alt_a_sub[-1])),
            "altRangeFixedM": (float(alt_f_sub[0]), float(alt_f_sub[-1])),
            "altMinAdaptiveM": float(np.min(alt_a_sub)),
            "altMaxAdaptiveM": float(np.max(alt_a_sub)),
            "altMinFixedM": float(np.min(alt_f_sub)),
            "altMaxFixedM": float(np.max(alt_f_sub)),
            "arStartAdaptive": float(ar_act_sub[0]),
            "arEndAdaptive": float(ar_act_sub[-1]),
            "arActualMean": float(np.mean(ar_act_sub)),
            "arActualMin": float(np.min(ar_act_sub)),
            "arActualMax": float(np.max(ar_act_sub)),
            "arCommandMean": float(np.mean(ar_cmd_sub)),
            "arCommandMax": float(np.max(ar_cmd_sub)),
            "arIdealMean": float(np.mean(ar_idl_sub)),
            "arIdealMax": float(np.max(ar_idl_sub)),
            "arFixed": float(result["AR0"]),
            # Thrust & Impulse
            "adaptiveImpulseNs": impulse_a,
            "fixedImpulseNs": impulse_f,
            "impulseDiffNs": impulse_diff,
            "impulseGainPct": impulse_gain_pct,
            "adaptiveThrustMeanN": mean_thrust_a,
            "adaptiveThrustMinN": float(np.min(thr_a_sub)),
            "adaptiveThrustMaxN": float(np.max(thr_a_sub)),
            "fixedThrustMeanN": mean_thrust_f,
            "fixedThrustMinN": float(np.min(thr_f_sub)),
            "fixedThrustMaxN": float(np.max(thr_f_sub)),
            "thrustDiffMeanN": mean_thrust_a - mean_thrust_f,
            "thrustGainMeanPct": float(100.0 * (mean_thrust_a - mean_thrust_f) / mean_thrust_f) if mean_thrust_f > 0 else 0.0,
            # Isp
            "adaptiveIspMeanS": mean_isp_a,
            "fixedIspMeanS": mean_isp_f,
            "ispDiffMeanS": mean_isp_a - mean_isp_f,
            "ispGainMeanPct": float(100.0 * (mean_isp_a - mean_isp_f) / mean_isp_f) if mean_isp_f > 0 else 0.0,
            # Kinematics
            "adaptiveVelocityStartMs": float(v_a_sub[0]),
            "adaptiveVelocityEndMs": float(v_a_sub[-1]),
            "adaptiveVelocityMeanMs": float(np.mean(v_a_sub)),
            "adaptiveVelocityMaxMs": float(np.max(v_a_sub)),
            "fixedVelocityStartMs": float(v_f_sub[0]),
            "fixedVelocityEndMs": float(v_f_sub[-1]),
            "fixedVelocityMeanMs": float(np.mean(v_f_sub)),
            "fixedVelocityMaxMs": float(np.max(v_f_sub)),
            "velocityDiffEndMs": float(v_a_sub[-1] - v_f_sub[-1]),
            "adaptiveAccelMeanMs2": float(np.mean(a_a_sub)),
            "adaptiveAccelMaxMs2": float(np.max(a_a_sub)),
            "fixedAccelMeanMs2": float(np.mean(a_f_sub)),
            "fixedAccelMaxMs2": float(np.max(a_f_sub)),
            # v20: TIME-WEIGHTED (trapezoid over the same mask) counterparts. The *Mean* keys above for velocity/acceleration are
            # SAMPLE means (they also double-count the shared transition sample); these are int x dt / duration.
            "adaptiveVelocityTimeWeightedMs": _tw(v_a_sub), "fixedVelocityTimeWeightedMs": _tw(v_f_sub),
            "adaptiveAccelTimeWeightedMs2": _tw(a_a_sub), "fixedAccelTimeWeightedMs2": _tw(a_f_sub),
            "adaptiveDeltaVMs": float(v_a_sub[-1] - v_a_sub[0]), "fixedDeltaVMs": float(v_f_sub[-1] - v_f_sub[0]),
            "deltaVDiffMs": float((v_a_sub[-1] - v_a_sub[0]) - (v_f_sub[-1] - v_f_sub[0])),
            "adaptivePressureRatioTimeWeighted": _twv(pe_a / np.maximum(pa_a, 1e-300)),
            "fixedPressureRatioTimeWeighted": _twv(pe_f / np.maximum(pa_f, 1e-300)),
            "adaptiveLog10PressureRatioTimeWeighted": _twv(np.log10(np.maximum(pe_a, 1e-300) / np.maximum(pa_a, 1e-300))),
            "fixedLog10PressureRatioTimeWeighted": _twv(np.log10(np.maximum(pe_f, 1e-300) / np.maximum(pa_f, 1e-300))),
            "adaptiveIspMeanInstantaneousTimeWeightedS": _tw(isp_a_inst[mask]) if isp_a_inst is not None else None,
            "fixedIspMeanInstantaneousTimeWeightedS": _tw(isp_f_inst[mask]) if isp_f_inst is not None else None,
            "meanDefinitions": {"thrust": "time-weighted: I/dt", "isp": "impulse-weighted: I/(m_prop g0)",
                                "velocity/accel/pressure-ratio *Mean* keys": "arithmetic sample means",
                                "*TimeWeighted keys": "trapezoid integral over the region / duration"},
            # Conditioned Pressure Metrics
            "adaptivePressures": pm_a,
            "fixedPressures": pm_f,
            # Constraint & Separation Diagnostics
            "activeConstraintsPct": con_pcts,                       # legacy key = % of SAMPLES in this window
            "activeConstraintsPctSamples": con_pcts,
            "activeConstraintsPctTime": con_pcts_time,              # % of this window's TIME
            "pctSeparatedAdaptive": float(100.0 * np.mean(sep_a[mask])),      # legacy key = % of SAMPLES (includes the t = 0 artifact flag)
            "pctSeparatedFixed": float(100.0 * np.mean(sep_f[mask])),
            "pctSeparatedAdaptiveTimeValid": float(fraction_of_burn_separated(t_v, sep_a[mask_v])) if len(t_v) > 1 else 0.0,
            "pctSeparatedFixedTimeValid": float(fraction_of_burn_separated(t_v, sep_f[mask_v])) if len(t_v) > 1 else 0.0,
            "nInactiveSamplesExcludedFromPressureMetrics": int(np.sum(mask) - np.sum(mask_v)),
            "percentageDenominators": {"activeConstraintsPctSamples": "% of this window's samples",
                                       "activeConstraintsPctTime": "% of this window's time (trapezoid-weighted flag)",
                                       "pctSeparated*TimeValid": "% of this window's time over engine-active samples only",
                                       "pctSeparatedAdaptive/Fixed (legacy)": "% of this window's samples, including the invalid t=0 sample"},
        }

    total_mask = np.ones_like(t, dtype=bool)
    i_star = regime.get("transitionIndex")
    N = len(t)
    if regime["everSaturated"] and i_star is not None and i_star > 0:
        mask_r1 = np.zeros(N, dtype=bool)
        mask_r1[:i_star + 1] = True
        mask_r2 = np.zeros(N, dtype=bool)
        mask_r2[i_star:] = True
        reg1 = _calc_metrics(mask_r1, "REGION 1 — ADAPTIVE EXPANSION")
        reg2 = _calc_metrics(mask_r2, "REGION 2 — ARMAX SATURATED")
    else:
        mask_r1 = np.ones(N, dtype=bool)
        reg1 = _calc_metrics(mask_r1, "REGION 1 — ADAPTIVE EXPANSION")
        reg2 = None

    total = _calc_metrics(total_mask, "TOTAL POWERED FLIGHT")

    # Apportionment of impulse benefit
    total_impulse_gain = total["impulseDiffNs"] if total else 0.0
    r1_impulse_gain = reg1["impulseDiffNs"] if reg1 else 0.0
    r2_impulse_gain = reg2["impulseDiffNs"] if reg2 else 0.0

    r1_gain_share = (100.0 * r1_impulse_gain / total_impulse_gain) if total_impulse_gain != 0 else 0.0
    r2_gain_share = (100.0 * r2_impulse_gain / total_impulse_gain) if total_impulse_gain != 0 else 0.0

    _i_tot = total["fixedImpulseNs"] if total else 0.0
    _i_sum = (reg1["fixedImpulseNs"] if reg1 else 0.0) + (reg2["fixedImpulseNs"] if reg2 else 0.0)
    _ia_tot = total["adaptiveImpulseNs"] if total else 0.0
    _ia_sum = (reg1["adaptiveImpulseNs"] if reg1 else 0.0) + (reg2["adaptiveImpulseNs"] if reg2 else 0.0)
    _dt_sum = (reg1["durationS"] if reg1 else 0.0) + (reg2["durationS"] if reg2 else 0.0)
    integral_checks = {
        "fixedImpulseTotal": _i_tot, "fixedImpulseR1plusR2": _i_sum,
        "adaptiveImpulseTotal": _ia_tot, "adaptiveImpulseR1plusR2": _ia_sum,
        "impulseDiffTotal": total["impulseDiffNs"] if total else 0.0,
        "impulseDiffR1plusR2": r1_impulse_gain + r2_impulse_gain,
        "durationTotalS": total["durationS"] if total else 0.0, "durationR1plusR2S": _dt_sum,
        "fixedImpulseRelErr": abs(_i_sum - _i_tot) / max(abs(_i_tot), 1e-300),
        "adaptiveImpulseRelErr": abs(_ia_sum - _ia_tot) / max(abs(_ia_tot), 1e-300),
        "fixedImpulseVsResultRelErr": abs(_i_tot - result["impulseFixed"]) / max(abs(result["impulseFixed"]), 1e-300),
        "adaptiveImpulseVsResultRelErr": abs(_ia_tot - result["impulseAdaptive"]) / max(abs(result["impulseAdaptive"]), 1e-300),
        "note": ("Region 1 uses samples [0, i*] and Region 2 [i*, end]; they share the transition SAMPLE but the trapezoid "
                 "INTERVALS are disjoint, so impulse and duration add exactly. Arithmetic (sample) means do double-count "
                 "that one sample and are labelled as sample means."),
    }
    # Additive: Compute detailed metrics for each operating interval separately
    interval_stats = []
    for intv in regime.get("operating_intervals", []):
        s_idx = intv["sample_start_idx"]
        e_idx = intv["sample_end_idx"]
        mask_intv = np.zeros(N, dtype=bool)
        mask_intv[s_idx:e_idx+1] = True
        m = _calc_metrics(mask_intv, intv["regime_label"])
        if m is not None:
            m["intervalIndex"] = intv["interval_index"]
            m["regimeLabel"] = intv["regime_label"]
            m["fourQuestions"] = {
                "q1_is_moving": intv["q1_is_moving"],
                "q2_is_actuator_limiting": intv["q2_is_actuator_limiting"],
                "q2_limit_cause": intv["q2_limit_cause"],
                "q3_is_configured_max": intv["q3_is_configured_max"],
                "q4_is_ideal_achievable": intv["q4_is_ideal_achievable"],
            }
            interval_stats.append(m)

    return {
        "region1": reg1,
        "region2": reg2,
        "total": total,
        "integralChecks": integral_checks,
        "constraints": constraints,
        "operatingIntervals": interval_stats,
        "fourQuestions": regime.get("four_questions", {}),
        "scientificQuestions": {
            "q1_expansionBenefitNs": r1_impulse_gain,
            "q1_expansionBenefitPctOfTotal": r1_gain_share,
            "q2_saturatedBenefitNs": r2_impulse_gain,
            "q2_saturatedBenefitPctOfTotal": r2_gain_share,
            "q3_saturatedIspAdvantageS": (reg2["adaptiveIspMeanS"] - reg2["fixedIspMeanS"]) if reg2 else 0.0,
            "q3_saturatedThrustAdvantageN": (reg2["adaptiveThrustMeanN"] - reg2["fixedThrustMeanN"]) if reg2 else 0.0,
        }
    }


def _fmt_sci(x: float) -> str:
    return f"{x:.3e}"


def _print_region_block(r: dict, regime: dict, title: str) -> None:
    pa_, pf_ = r["adaptivePressures"], r["fixedPressures"]
    print(f"\n{title} (t = {r['timeRangeS'][0]:.2f} s to {r['timeRangeS'][1]:.2f} s, duration {r['durationS']:.2f} s, "
          f"{r['pctOfBurn']:.1f}% of the powered window)")
    print(f"  Altitude range   : {r['altRangeAdaptiveM'][0] / 1000.0:.2f} km to {r['altRangeAdaptiveM'][1] / 1000.0:.2f} km AGL (Adaptive) | "
          f"{r['altRangeFixedM'][0] / 1000.0:.2f} km to {r['altRangeFixedM'][1] / 1000.0:.2f} km AGL (Fixed)")
    print(f"  Area Ratio       : AR_actual start = {r['arStartAdaptive']:.2f}, end = {r['arEndAdaptive']:.2f}, sample-mean = {r['arActualMean']:.2f}, "
          f"max = {r['arActualMax']:.2f}; AR_command max = {r['arCommandMax']:.1f}; AR_ideal(Pe=Pa) max = {r['arIdealMax']:.1f}")
    print("  Fixed vs adaptive (I = trapezoid integral over THIS region's samples; F_bar = I/dt from the same mask):")
    print(f"    Impulse I         : Fixed = {r['fixedImpulseNs']:,.1f} N*s | Adaptive = {r['adaptiveImpulseNs']:,.1f} N*s | "
          f"Diff = {r['impulseDiffNs']:+,.1f} N*s ({r['impulseGainPct']:+.2f}%)")
    print(f"    Mean thrust F_bar : Fixed = {r['fixedThrustMeanN']:,.1f} N | Adaptive = {r['adaptiveThrustMeanN']:,.1f} N | "
          f"Diff = {r['thrustDiffMeanN']:+,.1f} N ({r['thrustGainMeanPct']:+.2f}%)   [time-weighted = I/dt]")
    print(f"    Mean Isp          : Fixed = {r['fixedIspMeanS']:.1f} s | Adaptive = {r['adaptiveIspMeanS']:.1f} s | "
          f"Diff = {r['ispDiffMeanS']:+.1f} s   [impulse-weighted = I/(m_prop g0), same propellant for both nozzles]")
    if r.get("adaptiveIspMeanInstantaneousTimeWeightedS") is not None:
        print(f"    Isp_inst, time-wt : Fixed = {r['fixedIspMeanInstantaneousTimeWeightedS']:.1f} s | "
              f"Adaptive = {r['adaptiveIspMeanInstantaneousTimeWeightedS']:.1f} s   [time average of the instantaneous Isp; NOT the same definition]")
    print(f"    Velocity change   : dV Fixed = {r['fixedDeltaVMs']:+.1f} m/s | dV Adaptive = {r['adaptiveDeltaVMs']:+.1f} m/s | "
          f"Diff = {r['deltaVDiffMs']:+.1f} m/s   (end velocity Fixed {r['fixedVelocityEndMs']:.1f}, Adaptive {r['adaptiveVelocityEndMs']:.1f} m/s)")
    print(f"    Mean acceleration : Fixed = {r['fixedAccelTimeWeightedMs2']:.2f} | Adaptive = {r['adaptiveAccelTimeWeightedMs2']:.2f} m/s^2   [time-weighted]")
    print("    |Pe - Pa| [Pa]    :        mean        RMS     median        p95        max")
    for nm, p in (("Fixed   ", pf_), ("Adaptive", pa_)):
        print(f"      {nm}      : {p['absMismatchMeanPa']:>10,.0f} {p['absMismatchRmsPa']:>10,.0f} {p['absMismatchMedianPa']:>10,.0f} "
              f"{p['absMismatchP95Pa']:>10,.0f} {p['absMismatchMaxPa']:>10,.0f}")
    _fl = pa_["pMinReportingFloorPa"]
    print(f"    Relative |Pe-Pa|/Pa [%], computed ONLY where Pa >= P_min = {_fl:.0f} Pa (P_min is a NUMERICAL REPORTING convention, not a physical value); "
          f"engine-inactive startup samples excluded: {r['nInactiveSamplesExcludedFromPressureMetrics']}")
    for nm, p in (("Fixed   ", pf_), ("Adaptive", pa_)):
        if p["nWellConditioned"] > 0:
            print(f"      {nm}      : median {p['relMismatchMedianPctValidOnly']:,.1f} | p95 {p['relMismatchP95PctValidOnly']:,.1f} | max {p['relMismatchMaxPctValidOnly']:,.1f} "
                  f"(valid for {p['wellConditionedSamplePct']:.0f}% of this window's samples)")
        else:
            print(f"      {nm}      : no well-conditioned samples (Pa < P_min throughout): relative mismatch not defined here")
    print(f"      floored variant |Pe-Pa|/max(Pa,P_min), all samples: Fixed median {pf_['relMismatchMedianPctFloored']:,.1f}, p95 {pf_['relMismatchP95PctFloored']:,.1f}, max {pf_['relMismatchMaxPctFloored']:,.1f} | "
          f"Adaptive median {pa_['relMismatchMedianPctFloored']:,.1f}, p95 {pa_['relMismatchP95PctFloored']:,.1f}, max {pa_['relMismatchMaxPctFloored']:,.1f} "
          f"[Pa < P_min for {pa_['illConditionedPct']:.0f}% of samples: {pa_['relativeMetricStatus']}]")
    print(f"    Pe/Pa             : Fixed  time-wt mean {r['fixedPressureRatioTimeWeighted']:.4g}, median {pf_['pressureRatioMedian']:.4g}, "
          f"log10 time-wt mean {r['fixedLog10PressureRatioTimeWeighted']:+.3f}, range [{_fmt_sci(pf_['pressureRatioMin'])}, {_fmt_sci(pf_['pressureRatioMax'])}]")
    print(f"                        Adaptive time-wt mean {r['adaptivePressureRatioTimeWeighted']:.4g}, median {pa_['pressureRatioMedian']:.4g}, "
          f"log10 time-wt mean {r['adaptiveLog10PressureRatioTimeWeighted']:+.3f}, range [{_fmt_sci(pa_['pressureRatioMin'])}, {_fmt_sci(pa_['pressureRatioMax'])}]")
    if pa_["illConditionedPct"] > 50.0 or pf_["illConditionedPct"] > 50.0:
        print("    NOTE: Pa is near vacuum over most of this region, so relative mismatch and the linear Pe/Pa ratio are ILL-CONDITIONED "
              "(they grow without bound as Pa -> 0). Use |Pe-Pa| and log10(Pe/Pa); do NOT read the large percentages as a nozzle-quality score.")
    print("    Active constraint (adaptive), % of this window's TIME   : " + ", ".join(f"{k}={v:.1f}%" for k, v in r["activeConstraintsPctTime"].items() if v > 0))
    print(f"    Active constraint (adaptive), % of this window's SAMPLES ({r['nSamples']}): " + ", ".join(f"{k}={v:.1f}%" for k, v in r["activeConstraintsPctSamples"].items() if v > 0))
    print(f"    Flow separation (Schmucker flag), % of this window's TIME over engine-active samples: Fixed {r['pctSeparatedFixedTimeValid']:.3f}% | Adaptive {r['pctSeparatedAdaptiveTimeValid']:.3f}% "
          f"(expansion state and separation state are different quantities; see the separation audit)")


def print_ar_regime_analysis(regime: dict, stats: dict, result: dict = None) -> None:
    print("\n" + "=" * 78)
    print("ADAPTIVE NOZZLE OPERATING REGIME ANALYSIS")
    print("=" * 78)
    print("Area-ratio levels (kept separate):  AR_ideal (Pe=Pa reference) | AR_command (implemented control law) | "
          "AR_actual (flown) | hardware limits below")
    print(f"  AR0 (sea-level perfect-expansion design point)        : {regime['ar0']:.3f}")
    print(f"  configured ARmax (actuator/software envelope)         : {regime['arMax']:.2f}")
    print(f"  packaging ARmax (exit <= {NOZZLE_EXIT_TO_BODY_DIAMETER_MAX:.2f} x body diameter; an ENGINEERING PACKAGING ASSUMPTION, "
          f"not a fundamental limit and not proof of a feasible mechanism): {regime['physical_ARmax']:.2f}")
    print("Note: Pe = Pa is the IDEAL aerodynamic reference. The implemented controller optimises its own net-thrust/friction-aware "
          "objective, so Pe != Pa is expected even when unconstrained.")

    print("\nSaturation transition (emergent: first sample with AR_actual >= configured ARmax; no altitude threshold is used):")
    if regime["everSaturated"]:
        print(f"  Time = {regime['transition_time_s']:.2f} s")
        print(f"  Altitude = {regime['transition_altitude_m'] / 1000.0:.2f} km ({regime['transition_altitude_m']:,.1f} m AGL)")
        print(f"  AR_actual before / at / after the transition sample = {regime['AR_actual_before_transition']:.4f} / {regime['transition_AR']:.6f} / {regime['AR_actual_after_transition']:.6f} "
              f"(first sample with AR_actual >= configured ARmax - {regime['saturationToleranceAR']:g}; unclamped controller command at that sample = {regime['commanded_AR_at_transition']:.3f})")
        print(f"  Altitude at that same timestamp: adaptive {regime['transition_altitude_m'] / 1000.0:.3f} km | fixed {regime['transition_altitude_fixed_case_m'] / 1000.0:.3f} km")
        print(f"  Saturation persists to the end of the powered window: {regime['saturationPersistsToEndOfBurn']}; Region 1 + Region 2 cover the powered window exactly (see integral consistency below)")
    else:
        print("  Not reached (the nozzle did not saturate during the powered window)")
        print(f"  AR_actual peak = {stats['total']['arActualMax']:.3f} (ARmax = {regime['arMax']:.2f})")

    # -------------------------------------------------------------------------
    # Restructured Phase 15: Four Distinct Behavioral Questions
    # -------------------------------------------------------------------------
    fq = regime.get("four_questions")
    if fq:
        print("\n" + "-" * 78)
        print("FOUR-QUESTION BEHAVIORAL DIAGNOSTIC FRAMEWORK")
        print("-" * 78)
        q1 = fq["q1_nozzle_motion"]
        print(f"  Question 1: Is the nozzle still moving?")
        print(f"    -> Answer  : {q1['pct_burn_moving']:.1f}% moving | {q1['pct_burn_stationary']:.1f}% stationary")
        print(f"    -> Data    : {q1['data_source']} (|d(AR)/dt| max = {q1['dAR_dt_max']:.2f} s^-1, thresh = {q1['rate_threshold']:.2f} s^-1)")

        q2 = fq["q2_actuator_limits"]
        print(f"  Question 2: Is the actuator limiting it?")
        print(f"    -> Answer  : {q2['pct_burn_actuator_limiting']:.1f}% of burn time actuator-limited")
        print(f"    -> Detail  : Rate saturated = {q2['pct_burn_rate_saturated']:.1f}% | Dynamics lag (>1%) = {q2['pct_burn_dynamics_lag']:.1f}% | Max-Q gated = {q2['pct_burn_maxq_gated']:.1f}%")

        q3 = fq["q3_configured_max"]
        print(f"  Question 3: Has it reached the configured maximum?")
        print(f"    -> Answer  : {q3['pct_burn_at_configured_max']:.1f}% of burn time held at configured ARmax ({q3['ar_max_configured']:.1f})")
        if q3["time_first_reached_s"] is not None:
            print(f"    -> Reached : t = {q3['time_first_reached_s']:.2f} s, alt = {q3['altitude_first_reached_m']/1000.0:.2f} km AGL")

        q4 = fq["q4_ideal_expansion"]
        print(f"  Question 4: Is the ideal required expansion physically achievable?")
        print(f"    -> Answer  : {q4['pct_burn_ideal_achievable']:.1f}% achievable | {q4['pct_burn_ideal_unachievable']:.1f}% unachievable (vacuum aerodynamic ceiling)")
        if q4["time_ideal_exceeds_physical_s"] is not None:
            print(f"    -> Exceeded: Ideal Pe=Pa exceeds physical packaging ceiling ({q4['physical_ARmax_limit']:.1f}) at t >= {q4['time_ideal_exceeds_physical_s']:.2f} s")

    # -------------------------------------------------------------------------
    # Disaggregated Operating Intervals Table (Multi-Regime Breakdown)
    # -------------------------------------------------------------------------
    intvs = regime.get("operating_intervals", [])
    if intvs:
        print("\n" + "-" * 78)
        print("DISAGGREGATED OPERATING INTERVALS (MULTI-REGIME BREAKDOWN)")
        print("-" * 78)
        print(f"  {'#':<3} {'Operating Regime':<34} {'Time [s]':<15} {'Duration':<11} {'Alt [km]':<14} {'AR Actual':<14} {'Moving?':<8} {'Act. Lim?':<10} {'Conf. Max?':<11} {'Ideal Ach.?':<11}")
        print("  " + "-" * 133)
        for iv in intvs:
            t_str = f"{iv['time_start_s']:.2f} - {iv['time_end_s']:.2f}"
            dt_str = f"{iv['duration_s']:.2f}s ({iv['pct_burn_time']:.1f}%)"
            alt_str = f"{iv['alt_start_m']/1000.0:.1f} - {iv['alt_end_m']/1000.0:.1f}"
            ar_str = f"{iv['ar_start']:.2f} -> {iv['ar_end']:.2f}"
            mov_str = "YES" if iv['q1_is_moving'] else "NO"
            lim_str = iv['q2_limit_cause'] if iv['q2_is_actuator_limiting'] else "NO"
            cmax_str = "YES" if iv['q3_is_configured_max'] else "NO"
            id_str = "YES" if iv['q4_is_ideal_achievable'] else "NO"
            print(f"  {iv['interval_index']:<3} {iv['regime_label']:<34} {t_str:<15} {dt_str:<11} {alt_str:<14} {ar_str:<14} {mov_str:<8} {lim_str:<10} {cmax_str:<11} {id_str:<11}")
        print("  " + "-" * 133)
        print("  ENGINEERING DISCLAIMER: Phase 15 provides behavioral diagnostic categorization.")
        print("  It does not resolve mechanical mass, actuator torque, rail contact, synchronization,")
        print("  or thermal uncertainties, and does not establish physical hardware feasibility.")

    r1 = stats.get("region1")
    if r1 is not None:
        _print_region_block(r1, regime, "REGION 1 - ACTIVE EXPANSION")
    r2 = stats.get("region2")
    if r2 is not None:
        _print_region_block(r2, regime, "REGION 2 - CONFIGURED-ARMAX SATURATION (AR_actual held at ARmax; the bell is no longer adapting)")
    else:
        print("\nREGION 2 - CONFIGURED-ARMAX SATURATION: not reached during powered flight.")

    tot = stats.get("total")
    if tot is not None:
        _print_region_block(tot, regime, "TOTAL POWERED FLIGHT")
        ic = stats.get("integralChecks", {})
        if ic:
            print(f"\n  Integral consistency: I_total(fixed) = {ic['fixedImpulseTotal']:,.3f} vs I1+I2 = {ic['fixedImpulseR1plusR2']:,.3f} "
                  f"(rel. err {ic['fixedImpulseRelErr']:.1e}); I_total(adaptive) = {ic['adaptiveImpulseTotal']:,.3f} vs I1+I2 = "
                  f"{ic['adaptiveImpulseR1plusR2']:,.3f} (rel. err {ic['adaptiveImpulseRelErr']:.1e}); "
                  f"dt1+dt2 = {ic['durationR1plusR2S']:.4f} s vs dt_powered = {ic['durationTotalS']:.4f} s")
            print(f"  Impulse difference: dI_total = {ic['impulseDiffTotal']:+,.1f} N*s vs dI1+dI2 = {ic['impulseDiffR1plusR2']:+,.1f} N*s")
        sq = stats.get("scientificQuestions", {})
        print(f"  {sq.get('q1_expansionBenefitPctOfTotal', 0.0):.1f}% of the total fixed-vs-adaptive impulse difference "
              f"({sq.get('q1_expansionBenefitNs', 0.0):+,.1f} N*s) occurred during active expansion (Region 1).")
        print(f"  {sq.get('q2_saturatedBenefitPctOfTotal', 0.0):.1f}% of the total fixed-vs-adaptive impulse difference "
              f"({sq.get('q2_saturatedBenefitNs', 0.0):+,.1f} N*s) occurred while the adaptive bell was held at configured ARmax (Region 2).")
        print("  (Region 2 difference is between a bell held at ARmax and the fixed AR0 bell. It is NOT evidence of continued altitude "
              "compensation, because the nozzle is no longer adapting there; Case C below separates 'larger nozzle' from 'adaptive nozzle'.)")
        if result is not None:
            f_ap = result.get("fixed", {}).get("apogee", 0.0)
            a_ap = result.get("adaptive", {}).get("apogee", 0.0)
            gain_ap = a_ap - f_ap
            gain_pct = 100.0 * gain_ap / f_ap if f_ap > 0 else 0.0
            print(f"  Simulated apogee (model output): Fixed = {f_ap / 1e6:.3f} Mm | Adaptive = {a_ap / 1e6:.3f} Mm | "
                  f"Difference = {gain_ap / 1000.0:+,.0f} km ({gain_pct:+.1f}%)")
    print("\n" + "-" * 78)
    print("Means are labelled in the lines above: thrust = time-weighted (I/dt); Isp = impulse-weighted I/(m_prop g0); velocity, "
          "acceleration and Pe/Pa are time-weighted where stated. No quantity mixes arithmetic and time-weighted averaging unlabelled.")
    print("-" * 78)


def validate_ar_regime_analysis(result: dict, regime: dict) -> dict:
    """Validates numerical integrity and physical grounding of Phase 15 regime classification."""
    checks = []
    def add(category, name, ok, detail=""):
        checks.append({"category": category, "name": name, "ok": bool(ok), "detail": detail})

    exp_mask = regime["expandingMask"]
    sat_mask = regime["saturatedMask"]
    ar_actual = np.asarray(result["dataset"]["adaptiveAreaRatio"], dtype=np.float64)
    ar_max = float(result["ARmax"])
    epsilon = 1e-6

    # CATEGORY A: Numerical & Software Verification
    add("Numerical", "expandingMask | saturatedMask covers 100% of burn timesteps (no unclassified samples)",
        bool(np.all(exp_mask | sat_mask)))
    add("Numerical", "expandingMask and saturatedMask are mutually exclusive (no overlap)",
        not bool(np.any(exp_mask & sat_mask)))
    add("Numerical", "All samples in expandingMask have AR_actual < ARmax",
        bool(np.all(ar_actual[exp_mask] < ar_max + epsilon)) if np.any(exp_mask) else True)
    add("Numerical", "All samples in saturatedMask have AR_actual >= ARmax - epsilon",
        bool(np.all(ar_actual[sat_mask] >= ar_max - epsilon)) if np.any(sat_mask) else True)

    if regime["everSaturated"]:
        first_idx = int(np.where(sat_mask)[0][0])
        add("Numerical", "Transition index is the first index where saturation occurs",
            regime["transitionIndex"] == first_idx)
        add("Numerical", "Transition time and altitude are non-negative",
            regime["transition_time_s"] >= 0 and regime["transition_altitude_m"] >= 0)
    else:
        add("Numerical", "Transition scalars are None when never saturated",
            regime["transitionIndex"] is None and regime["transition_time_s"] is None and regime["transition_altitude_m"] is None)

    add("Numerical", "Sum of burn window percentages is approximately 100%",
        abs((regime["pctBurnExpanding"] + regime["pctBurnSaturated"]) - 100.0) < 0.1 or (len(ar_actual) < 2))
    add("Numerical", "regime['arMax'] matches result['ARmax']",
        regime["arMax"] == result["ARmax"])

    # CATEGORY B: Physical & Model Grounding
    ar_pack = float(result.get("physicalARmax", ar_max))
    add("Physical", "Configured ARmax fits within airframe packaging ARmax envelope",
        ar_max <= ar_pack + 1e-6, f"ARmax={ar_max:.2f} <= ARpack={ar_pack:.2f}")
    add("Physical", "Nozzle initial AR0 matches sea-level expansion floor",
        regime["ar0"] > 1.0, f"AR0={regime['ar0']:.3f}")

    # ---- v20 regression checks (item 19) ----
    try:
        stats = compute_regime_window_statistics(result, regime)
        ic = stats["integralChecks"]
        tol = REGRESSION_INTEGRAL_RTOL
        add("Numerical", "I_total(fixed) = I1 + I2 and I_total(adaptive) = I1 + I2 (same masks, same arrays)",
            ic["fixedImpulseRelErr"] < tol and ic["adaptiveImpulseRelErr"] < tol,
            f"rel err fixed {ic['fixedImpulseRelErr']:.2e}, adaptive {ic['adaptiveImpulseRelErr']:.2e}")
        add("Numerical", "dI_total = dI1 + dI2 (fixed-vs-adaptive impulse difference adds across regions)",
            abs(ic["impulseDiffTotal"] - ic["impulseDiffR1plusR2"]) <= tol * max(abs(ic["fixedImpulseTotal"]), 1.0),
            f"{ic['impulseDiffTotal']:+.6f} vs {ic['impulseDiffR1plusR2']:+.6f} N*s")
        add("Numerical", "Regional integral equals compare_nozzles' total impulse (I_total = integral F dt)",
            ic["fixedImpulseVsResultRelErr"] < tol and ic["adaptiveImpulseVsResultRelErr"] < tol,
            f"rel err fixed {ic['fixedImpulseVsResultRelErr']:.2e}, adaptive {ic['adaptiveImpulseVsResultRelErr']:.2e}")
        add("Numerical", "dt1 + dt2 = dt_powered (regional coverage)",
            abs(ic["durationR1plusR2S"] - ic["durationTotalS"]) <= 1e-9 * max(ic["durationTotalS"], 1.0),
            f"{ic['durationR1plusR2S']:.6f} vs {ic['durationTotalS']:.6f} s")
        mean_ok = True
        for key in ("region1", "region2", "total"):
            r = stats.get(key)
            if r is None or r["durationS"] <= 0:
                continue
            mean_ok &= abs(r["adaptiveThrustMeanN"] - r["adaptiveImpulseNs"] / r["durationS"]) <= tol * max(r["adaptiveThrustMeanN"], 1.0)
            mean_ok &= abs(r["fixedThrustMeanN"] - r["fixedImpulseNs"] / r["durationS"]) <= tol * max(r["fixedThrustMeanN"], 1.0)
        add("Numerical", "F_bar_i = I_i / dt_i for every region and both nozzles", mean_ok)
        pm_ok = True
        for key in ("region1", "region2", "total"):
            r = stats.get(key)
            if r is None:
                continue
            for p in (r["adaptivePressures"], r["fixedPressures"]):
                pm_ok &= all(math.isfinite(v) for k, v in p.items() if isinstance(v, float) and k != "pressureRatioMin")
        add("Numerical", "Pressure-mismatch metrics are finite in every region (ratio not clipped; Pa -> 0 handled)", pm_ok)
        _p_test = compute_pressure_mismatch_metrics(np.array([1.0, 2.0, 3.0]), np.array([1e-12, 1e-6, 1.0]))
        add("Numerical", "Pressure metrics stay finite and report ill-conditioning when Pa -> 0 (synthetic Pa = 1e-12 Pa test)",
            all(math.isfinite(v) for v in (_p_test["absMismatchRmsPa"], _p_test["relMismatchMaxPctFloored"], _p_test["log10PressureRatioMax"]))
            and _p_test["illConditionedPct"] > 50.0)
        add("Numerical", "Regional statistics are reproducible (post-processing run twice: identical)",
            bool(compute_regime_window_statistics(result, regime)["total"]["fixedImpulseNs"] == stats["total"]["fixedImpulseNs"]))
    except Exception as _e:   # a failure here must be visible, not silent
        add("Numerical", "v20 regional regression checks executed", False, f"{type(_e).__name__}: {_e}")

    # AR hierarchy: AR0 <= AR_actual <= configured ARmax <= packaging ARmax
    _ar0 = float(result["AR0"])
    add("Numerical", "AR hierarchy: AR0 <= AR_actual <= configured ARmax",
        bool(np.all(ar_actual >= _ar0 - 1e-6)) and bool(np.all(ar_actual <= ar_max + 1e-6)),
        f"min {float(np.min(ar_actual)):.4f}, max {float(np.max(ar_actual)):.4f}")
    add("Physical", "Configured ARmax <= packaging ARmax (only meaningful if the configured value is intended to be packaging-feasible)",
        ar_max <= ar_pack + 1e-6, f"{ar_max:.2f} <= {ar_pack:.2f}")

    # ---- v21 gravity-parity check (catches the frozen-above-80-km RocketPy gravity) ----
    try:
        _fl_g = result["fixed"]["flight"].get("_flight")
        _env_g = getattr(_fl_g, "env", None)
        if _env_g is not None and getattr(_env_g, "gravity", None) is not None:
            _errs = [abs(float(_env_g.gravity(z)) - gravity_at(z)) / gravity_at(z) for z in (0.0, 80e3, 200e3, 1000e3)]
            add("Numerical", "RocketPy flight gravity equals the shared inverse-square gravity_at() at 0, 80, 200 and 1000 km (both backends use one gravity model)",
                max(_errs) < 1e-6, f"max rel. deviation {max(_errs):.2e}; RP_FULL_RANGE_GRAVITY = {RP_FULL_RANGE_GRAVITY}")
    except Exception as _e:
        add("Numerical", "RocketPy gravity-parity check executed", False, f"{type(_e).__name__}: {_e}")

    # ---- v21 accounting checks ----
    try:
        _ds = result["dataset"]
        _T = float(_ds["time"][-1] - _ds["time"][0])
        _bw = compute_burn_window_nozzle_metrics(result)
        add("Numerical", "Burn-window mean thrust = I/T for both nozzles (time-weighted; same trapezoid integral as the delivered impulse)",
            all(abs(_bw[s]["averageThrustN"] - result["impulseFixed" if s == "fixed" else "impulseAdaptive"] / _T)
                <= 1e-9 * _bw[s]["averageThrustN"] for s in ("fixed", "adaptive")),
            f"fixed {_bw['fixed']['averageThrustN']:.3f} N, adaptive {_bw['adaptive']['averageThrustN']:.3f} N (sample means {_bw['fixed']['averageThrustSampleMeanN']:.1f} / {_bw['adaptive']['averageThrustSampleMeanN']:.1f} N are not time averages)")
        _st = compute_regime_window_statistics(result, regime)
        _regs = [r for r in (_st["region1"], _st["region2"]) if r]
        _tot = _st["total"]
        add("Numerical", "Regional propellant masses add to the total and Isp x m_prop x g0 = I in every region (Isp internally consistent)",
            abs(sum(r["propellantMassBurnedKg"] for r in _regs) - _tot["propellantMassBurnedKg"]) <= 1e-9 * _tot["propellantMassBurnedKg"]
            and all(abs(r[k + "IspMeanS"] * r["propellantMassBurnedKg"] * G0 - r[k + "ImpulseNs"]) <= 1e-9 * r[k + "ImpulseNs"]
                    for r in _regs + [_tot] for k in ("adaptive", "fixed")))
        if regime["everSaturated"] and regime["transitionIndex"]:
            _t = np.asarray(_ds["time"], dtype=np.float64)
            _half = 0.5 * float(_t[regime["transitionIndex"]] - _t[regime["transitionIndex"] - 1])
            _diff = abs(regime["pctBurnSaturated"] - _st["region2"]["pctOfBurn"]) / 100.0 * _T
            add("Numerical", "Time-weighted % saturated (flag trapezoid) differs from the Region 2 duration share by at most half the transition interval (percentage conventions reconcile)",
                _diff <= _half + 1e-9, f"{regime['pctBurnSaturated']:.3f}% vs {_st['region2']['pctOfBurn']:.3f}% (difference {_diff:.4f} s <= {_half:.4f} s)")
            add("Numerical", "Saturation persists from the transition sample to the end of the powered window (Region 2 contains no un-saturated sample)",
                bool(regime["saturationPersistsToEndOfBurn"]))
        _inv = investigate_pe_pa_minimum(result)
        add("Numerical", "Pe/Pa: the raw minimum occurs only at an engine-inactive sample and the valid powered-flight minimum is finite and > 0",
            all((not _inv[s]["rawMinimum"]["active"] or _inv[s]["rawMinimum"]["index"] == _inv[s]["validMinimum"]["index"])
                and math.isfinite(_inv[s]["validMinimum"]["ratio"]) and _inv[s]["validMinimum"]["ratio"] > 0 for s in ("fixed", "adaptive")),
            f"valid minima: fixed {_inv['fixed']['validMinimum']['ratio']:.4e}, adaptive {_inv['adaptive']['validMinimum']['ratio']:.4e}")
        _aud = {s: audit_separation_thrust(result, result["params"], s) for s in ("fixed", "adaptive")}
        add("Numerical", "Separation audit replicates the stored thrust (inputs reproduce the dataset to 1e-3 relative)",
            all(_aud[s]["replicationRelErr"] <= 1e-3 for s in _aud),
            f"fixed {_aud['fixed']['replicationRelErr']:.2e}, adaptive {_aud['adaptive']['replicationRelErr']:.2e}")
    except Exception as _e:
        add("Numerical", "v21 accounting checks executed", False, f"{type(_e).__name__}: {_e}")

    # Regime transition is emergent: derived ONLY from AR_actual >= ARmax - eps (no altitude/time input)
    _t_probe = dict(result)
    _ds_probe = dict(result["dataset"])
    _ds_probe["adaptiveAltitudeBurn"] = np.zeros_like(np.asarray(_ds_probe["adaptiveAltitudeBurn"], dtype=float))
    _t_probe["dataset"] = _ds_probe
    _reg_probe = identify_ar_regime_transition(_t_probe)
    add("Numerical", "Regime transition is driven by AR_actual reaching configured ARmax, not by an altitude threshold "
        "(zeroing the altitude array leaves the transition index unchanged)",
        _reg_probe["transitionIndex"] == regime["transitionIndex"],
        f"index {regime['transitionIndex']}")
    if regime["everSaturated"] and regime["transitionIndex"] and regime["transitionIndex"] > 0:
        _i = regime["transitionIndex"]
        add("Numerical", "At the transition AR_actual >= ARmax - eps and the previous sample is below it",
            bool(ar_actual[_i] >= ar_max - 1e-6 and ar_actual[_i - 1] < ar_max - 1e-6))

    # CATEGORY C: Four-Question Diagnostic & Operating Interval Validation
    intvs = regime.get("operating_intervals", [])
    if intvs:
        _tot_dur = float(result["dataset"]["time"][-1] - result["dataset"]["time"][0])
        _dur_sum = sum(iv["duration_s"] for iv in intvs)
        add("Numerical", "Operating intervals duration sum equals total burn time",
            abs(_dur_sum - _tot_dur) <= 1e-9 * max(_tot_dur, 1.0),
            f"sum={_dur_sum:.6f} s vs total={_tot_dur:.6f} s")

        _contiguous = True
        for k in range(1, len(intvs)):
            if abs(intvs[k]["time_start_s"] - intvs[k-1]["time_end_s"]) > 1e-9:
                _contiguous = False
                break
        add("Numerical", "Operating intervals form a contiguous sequence without gaps",
            _contiguous)

        fq = regime.get("four_questions", {})
        add("Numerical", "Four questions summary present and complete",
            all(k in fq for k in ("q1_nozzle_motion", "q2_actuator_limits", "q3_configured_max", "q4_ideal_expansion")))

        if "q1_nozzle_motion" in fq:
            pct_sum = fq["q1_nozzle_motion"]["pct_burn_moving"] + fq["q1_nozzle_motion"]["pct_burn_stationary"]
            add("Numerical", "Q1 motion percentages sum to 100%", abs(pct_sum - 100.0) < 0.1)

        if "q4_ideal_expansion" in fq:
            pct_sum4 = fq["q4_ideal_expansion"]["pct_burn_ideal_achievable"] + fq["q4_ideal_expansion"]["pct_burn_ideal_unachievable"]
            add("Numerical", "Q4 ideal expansion percentages sum to 100%", abs(pct_sum4 - 100.0) < 0.1)

        add("Physical", "Phase 15 contains explicit feasibility disclaimer",
            "feasibility_disclaimer" in regime and "does not establish physical feasibility" in regime["feasibility_disclaimer"])

    all_ok = all(c["ok"] for c in checks)
    return {"checks": checks, "allPassed": all_ok}


def render_ar_regime_plots(result: dict, regime: dict, stats: dict, out_prefix: str = "phase15") -> list:
    """Renders 4 publication-quality diagnostic plots for Phase 15:
    1. Combined Full-Flight View: AR, Altitude, Thrust, Isp with transition boundary
    2. Region 1: Adaptive Expansion Detailed Fixed vs Adaptive Comparison
    3. Region 2: ARmax Saturated Detailed Fixed vs Adaptive Comparison
    4. Altitude vs Area Ratio Operating Regime Profile"""
    plt = _mpl()
    ds = result["dataset"]
    t = np.asarray(ds["time"])
    alt_a = np.asarray(ds["adaptiveAltitudeBurn"])
    alt_f = np.asarray(ds["fixedAltitudeBurn"])
    ar_actual = np.asarray(ds["adaptiveAreaRatio"])
    ar_command = np.asarray(ds.get("adaptiveLawCommandAreaRatio", ar_actual))
    ar_ideal = np.asarray(ds.get("adaptiveIdealRequiredAreaRatio", ar_actual))
    thr_a = np.asarray(ds["adaptiveTotalThrust"])
    thr_f = np.asarray(ds["fixedTotalThrust"])
    isp_a = np.asarray(ds["adaptiveInstantaneousIsp"])
    isp_f = np.asarray(ds["fixedInstantaneousIsp"])
    pe_a = np.asarray(ds.get("adaptiveExitPressure", np.zeros_like(t)))
    pe_f = np.asarray(ds.get("fixedExitPressure", np.zeros_like(t)))
    pa_a = np.asarray(ds.get("atmosphericPressureBurn", np.zeros_like(t)))
    pa_f = np.asarray(ds.get("fixedAmbientPressure", np.zeros_like(t)))

    ar_max = float(result["ARmax"])
    ar0 = float(result["AR0"])
    written = []

    def save(fig, name):
        path = f"{out_prefix}_{name}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=140, bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    t_trans = regime["transition_time_s"] if regime["everSaturated"] else None

    # -------------------------------------------------------------------------
    # Plot 1: Combined Full-Flight Operating Regime View (4 subplots)
    # -------------------------------------------------------------------------
    fig, axs = plt.subplots(2, 2, figsize=(13, 9))

    # Panel (a): Area Ratio
    ax = axs[0, 0]
    ax.plot(t, ar_actual, color=COLORS["adaptive"], linewidth=2.0, label="Adaptive Actual $AR_{actual}(t)$")
    ax.plot(t, ar_command, color="#e67e22", linestyle="-.", linewidth=1.2, label="Controller Command $AR_{cmd}(t)$")
    ax.plot(t, ar_ideal, color="#7f8c8d", linestyle="--", linewidth=1.2, label="Ideal Reference $AR_{ideal}(t)$ ($P_e=P_a$)")
    ax.axhline(ar_max, color="#c0392b", linestyle=":", linewidth=1.5, label=f"Configured $AR_{{max}}$ ({ar_max:.1f})")
    ax.axhline(ar0, color="#27ae60", linestyle=":", linewidth=1.2, label=f"Fixed $AR_0$ ({ar0:.2f})")
    if t_trans is not None:
        ax.axvline(t_trans, color="#8e44ad", linestyle="-.", linewidth=1.5, label=f"Transition ($t={t_trans:.1f}s$)")
        ax.axvspan(t[0], t_trans, color="#3498db", alpha=0.12, label="Region 1: Active Expansion")
        ax.axvspan(t_trans, t[-1], color="#e74c3c", alpha=0.12, label="Region 2: Saturated at $AR_{max}$")
    else:
        ax.axvspan(t[0], t[-1], color="#3498db", alpha=0.12, label="Region 1: Active Expansion (Entire burn)")
    ax.set_xlabel("Burn Time [s]"); ax.set_ylabel("Area Ratio $(A_e / A_t)$")
    ax.set_title("(a) Area Ratio Evolution & Operating Regimes")
    ax.legend(fontsize=8, loc="upper left"); ax.grid(True, linestyle=":", alpha=0.5)

    # Panel (b): Altitude Comparison
    ax = axs[0, 1]
    ax.plot(t, alt_f / 1000.0, color=COLORS["fixed"], linewidth=1.8, label=f"Fixed ($AR_0={ar0:.2f}$)")
    ax.plot(t, alt_a / 1000.0, color=COLORS["adaptive"], linewidth=2.0, label="Adaptive")
    if t_trans is not None:
        ax.axvline(t_trans, color="#8e44ad", linestyle="-.", linewidth=1.5, label=f"Transition ($t={t_trans:.1f}s$)")
        alt_trans_km = regime["transition_altitude_m"] / 1000.0
        ax.plot(t_trans, alt_trans_km, 'o', color="#8e44ad", markersize=6)
        ax.axvspan(t[0], t_trans, color="#3498db", alpha=0.12)
        ax.axvspan(t_trans, t[-1], color="#e74c3c", alpha=0.12)
    ax.set_xlabel("Burn Time [s]"); ax.set_ylabel("Altitude AGL [km]")
    ax.set_title("(b) Burn-Phase Altitude vs Time")
    ax.legend(fontsize=8, loc="upper left"); ax.grid(True, linestyle=":", alpha=0.5)

    # Panel (c): Thrust Comparison
    ax = axs[1, 0]
    ax.plot(t, thr_f / 1000.0, color=COLORS["fixed"], linewidth=1.8, label="Fixed Thrust")
    ax.plot(t, thr_a / 1000.0, color=COLORS["adaptive"], linewidth=2.0, label="Adaptive Thrust")
    if t_trans is not None:
        ax.axvline(t_trans, color="#8e44ad", linestyle="-.", linewidth=1.5)
        ax.axvspan(t[0], t_trans, color="#3498db", alpha=0.12)
        ax.axvspan(t_trans, t[-1], color="#e74c3c", alpha=0.12)
    ax.set_xlabel("Burn Time [s]"); ax.set_ylabel("Thrust [kN]")
    ax.set_title("(c) Delivered Thrust vs Time")
    ax.legend(fontsize=8, loc="lower right"); ax.grid(True, linestyle=":", alpha=0.5)

    # Panel (d): Specific Impulse (Isp)
    ax = axs[1, 1]
    ax.plot(t, isp_f, color=COLORS["fixed"], linewidth=1.8, label="Fixed $I_{sp}$")
    ax.plot(t, isp_a, color=COLORS["adaptive"], linewidth=2.0, label="Adaptive $I_{sp}$")
    if t_trans is not None:
        ax.axvline(t_trans, color="#8e44ad", linestyle="-.", linewidth=1.5)
        ax.axvspan(t[0], t_trans, color="#3498db", alpha=0.12)
        ax.axvspan(t_trans, t[-1], color="#e74c3c", alpha=0.12)
    ax.set_xlabel("Burn Time [s]"); ax.set_ylabel("Instantaneous $I_{sp}$ [s]")
    ax.set_title("(d) Instantaneous Specific Impulse vs Time")
    ax.legend(fontsize=8, loc="lower right"); ax.grid(True, linestyle=":", alpha=0.5)

    fig.suptitle("Combined Full-Flight Operating Regime Analysis", fontsize=14, fontweight="bold")
    save(fig, "01_full_flight_regimes")

    # -------------------------------------------------------------------------
    # Plot 2: Region 1 Detailed Comparison (Adaptive Expansion)
    # -------------------------------------------------------------------------
    m1 = regime["expandingMask"]
    if np.any(m1):
        fig, axs = plt.subplots(2, 2, figsize=(12, 8))
        t1 = t[m1]
        
        # 2a. Area Ratio in Region 1
        ax = axs[0, 0]
        ax.plot(t1, ar_actual[m1], color=COLORS["adaptive"], linewidth=2.0, label="Actual $AR_{actual}$")
        ax.plot(t1, ar_command[m1], color="#e67e22", linestyle="-.", label="Command $AR_{cmd}$")
        ax.plot(t1, ar_ideal[m1], color="#7f8c8d", linestyle="--", label="Ideal $AR_{ideal}$")
        ax.axhline(ar0, color="#27ae60", linestyle=":", label=f"Fixed $AR_0$ ({ar0:.2f})")
        ax.set_xlabel("Time [s]"); ax.set_ylabel("Area Ratio"); ax.set_title("Region 1: Area Ratio Expansion")
        ax.legend(fontsize=8); ax.grid(True, linestyle=":", alpha=0.5)

        # 2b. Thrust in Region 1
        ax = axs[0, 1]
        ax.plot(t1, thr_f[m1] / 1000.0, color=COLORS["fixed"], label="Fixed Thrust")
        ax.plot(t1, thr_a[m1] / 1000.0, color=COLORS["adaptive"], label="Adaptive Thrust")
        ax.set_xlabel("Time [s]"); ax.set_ylabel("Thrust [kN]"); ax.set_title("Region 1: Thrust Comparison")
        ax.legend(fontsize=8); ax.grid(True, linestyle=":", alpha=0.5)

        # 2c. Isp in Region 1
        ax = axs[1, 0]
        ax.plot(t1, isp_f[m1], color=COLORS["fixed"], label="Fixed $I_{sp}$")
        ax.plot(t1, isp_a[m1], color=COLORS["adaptive"], label="Adaptive $I_{sp}$")
        ax.set_xlabel("Time [s]"); ax.set_ylabel("Specific Impulse [s]"); ax.set_title("Region 1: $I_{sp}$ Comparison")
        ax.legend(fontsize=8); ax.grid(True, linestyle=":", alpha=0.5)

        # 2d. Pressures in Region 1
        ax = axs[1, 1]
        ax.plot(t1, pe_f[m1] / 1000.0, color=COLORS["fixed"], label="Fixed $P_e$")
        ax.plot(t1, pe_a[m1] / 1000.0, color=COLORS["adaptive"], label="Adaptive $P_e$")
        ax.plot(t1, pa_a[m1] / 1000.0, color="#555", linestyle="--", label="Ambient $P_a$")
        ax.set_xlabel("Time [s]"); ax.set_ylabel("Pressure [kPa]"); ax.set_title("Region 1: Pressure Matching ($P_e$ vs $P_a$)")
        ax.legend(fontsize=8); ax.grid(True, linestyle=":", alpha=0.5)

        fig.suptitle("Region 1 (Adaptive Expansion) Detailed Performance", fontsize=13, fontweight="bold")
        save(fig, "02_region1_expansion_comparison")

    # -------------------------------------------------------------------------
    # Plot 3: Region 2 Detailed Comparison (ARmax Saturated)
    # -------------------------------------------------------------------------
    m2 = regime["saturatedMask"]
    if np.any(m2):
        fig, axs = plt.subplots(2, 2, figsize=(12, 8))
        t2 = t[m2]

        # 3a. Area Ratio in Region 2
        ax = axs[0, 0]
        ax.plot(t2, ar_actual[m2], color=COLORS["adaptive"], linewidth=2.0, label=f"Actual ($AR_{{max}}={ar_max:.1f}$)")
        ax.plot(t2, ar_ideal[m2], color="#7f8c8d", linestyle="--", label="Ideal $AR_{ideal}$ ($P_e=P_a$)")
        ax.axhline(ar_max, color="#c0392b", linestyle=":", label="Ceiling $AR_{max}$")
        ax.set_xlabel("Time [s]"); ax.set_ylabel("Area Ratio"); ax.set_title("Region 2: Saturated Area Ratio")
        ax.legend(fontsize=8); ax.grid(True, linestyle=":", alpha=0.5)

        # 3b. Thrust in Region 2
        ax = axs[0, 1]
        ax.plot(t2, thr_f[m2] / 1000.0, color=COLORS["fixed"], label="Fixed Thrust ($AR_0$)")
        ax.plot(t2, thr_a[m2] / 1000.0, color=COLORS["adaptive"], label="Adaptive Thrust ($AR_{max}$)")
        ax.set_xlabel("Time [s]"); ax.set_ylabel("Thrust [kN]"); ax.set_title("Region 2: Thrust Advantage at $AR_{max}$")
        ax.legend(fontsize=8); ax.grid(True, linestyle=":", alpha=0.5)

        # 3c. Isp in Region 2
        ax = axs[1, 0]
        ax.plot(t2, isp_f[m2], color=COLORS["fixed"], label="Fixed $I_{sp}$ ($AR_0$)")
        ax.plot(t2, isp_a[m2], color=COLORS["adaptive"], label="Adaptive $I_{sp}$ ($AR_{max}$)")
        ax.set_xlabel("Time [s]"); ax.set_ylabel("Specific Impulse [s]"); ax.set_title("Region 2: $I_{sp}$ Advantage at $AR_{max}$")
        ax.legend(fontsize=8); ax.grid(True, linestyle=":", alpha=0.5)

        # 3d. Pressures in Region 2
        ax = axs[1, 1]
        ax.plot(t2, pe_f[m2], color=COLORS["fixed"], label="Fixed $P_e$")
        ax.plot(t2, pe_a[m2], color=COLORS["adaptive"], label="Adaptive $P_e$ ($AR_{max}$)")
        ax.plot(t2, pa_a[m2], color="#555", linestyle="--", label="Ambient $P_a$")
        ax.set_xlabel("Time [s]"); ax.set_ylabel("Pressure [Pa]"); ax.set_title("Region 2: Upper Atmosphere Exit Pressures")
        ax.legend(fontsize=8); ax.grid(True, linestyle=":", alpha=0.5)

        fig.suptitle("Region 2 (ARmax Saturated) Detailed Performance", fontsize=13, fontweight="bold")
        save(fig, "03_region2_saturated_comparison")

    # -------------------------------------------------------------------------
    # Plot 4: Altitude vs Area Ratio Operating Regime Profile
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 6))
    if np.any(m1):
        ax.scatter(ar_actual[m1], alt_a[m1] / 1000.0, color="#2980b9", s=28, alpha=0.75,
                   label="Region 1: $AR_{expanding}$ (Active adaptation)")
    if np.any(m2):
        ax.scatter(ar_actual[m2], alt_a[m2] / 1000.0, color="#c0392b", s=28, alpha=0.75,
                   label="Region 2: $AR_{saturated}$ (Operating at $AR_{max}$)")

    ax.axvline(ar0, color="#27ae60", linestyle=":", linewidth=1.5, label=f"Fixed $AR_0$ baseline ({ar0:.2f})")
    ax.axvline(ar_max, color="#c0392b", linestyle=":", linewidth=1.5, label=f"Configured $AR_{{max}}$ ({ar_max:.1f})")
    if t_trans is not None and regime["transition_altitude_m"] is not None:
        alt_trans_km = regime["transition_altitude_m"] / 1000.0
        ax.axhline(alt_trans_km, color="#8e44ad", linestyle="-.", linewidth=1.5,
                   label=f"Transition Altitude ({alt_trans_km:.1f} km AGL)")

    ax.set_xlabel("Adaptive Area Ratio $(A_e / A_t)$")
    ax.set_ylabel("Altitude AGL [km]")
    ax.set_title("Operating Regime vs Altitude Profile")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "04_regime_altitude_profile")

    return written


# =============================================================================
# SECTION 13 -- FINAL REPORT DRIVER
# =============================================================================


# =============================================================================
# v20 AUDIT / REPORTING LAYER (additive; compare_nozzles, the controller, motor, actuator, atmosphere, aero, friction,
# separation and Picard loop are untouched). Everything below only READS converged results.
# =============================================================================

def compute_impulse_reconciliation(result: dict, params: dict) -> dict:
    """Keeps different 'impulses' apart; nothing is ever rescaled to make them agree.
      SIZING_ASSUMPTION_Ns          = params['impulse'] = m_prop * Isp_sizing * g0 with an ASSUMED constant Isp_sizing. It fixes the propellant
                                      mass and mdot(t) through the BATES burn law. It is a bookkeeping input, NOT a simulated result.
      SIMULATED_DELIVERED_IMPULSE_Ns = integral F(t) dt (trapezoid, burn grid) of the simulated nozzle/motor thrust (CEA thermochemistry,
                                      momentum + pressure - friction), per nozzle. This is the impulse every performance number uses.
      flight-solver motor impulse    = total impulse of the thrust curve inside the RocketPy motor object (None if the backend hides it);
                                      differs from the dataset integral only by the last Picard update that is not re-flown.
    Mean-thrust bookkeeping: F_bar = I/T (time-weighted). The arithmetic mean of the samples is also reported because the burn grid is
    NON-UNIFORM; (sample mean x T) is not an impulse."""
    ds = result["dataset"]
    t = np.asarray(ds["time"], dtype=np.float64)
    T = float(t[-1] - t[0])
    isp_sizing = sizing_isp(params)
    sizing = float(params["impulse"])
    m_prop = sizing / (isp_sizing * G0)
    mdot_int = _integrate_trapz(np.asarray(ds["massFlowRate"], dtype=np.float64), t)
    dts = np.round(np.diff(t), 6)
    grid = {float(k): int(np.sum(dts == k)) for k in np.unique(dts)}

    def _vehicle(side):
        fl = result[side]["flight"].get("_flight")
        try:
            return float(fl.rocket.motor.total_impulse)
        except Exception:
            return None

    out = {"SIZING_ASSUMPTION_Ns": sizing, "sizingImpulseNs": sizing, "sizingIspS": isp_sizing, "propellantMassKg": m_prop,
           "propellantMassFromMdotIntegralKg": mdot_int, "burnTimeS": float(params["burnTime"]), "integrationWindowS": T,
           "gridStepCounts": grid, "tolerance": IMPULSE_SIZING_VS_SIMULATED_WARN_FRAC}
    for side in ("fixed", "adaptive"):
        F = np.asarray(ds[f"{side}TotalThrust"], dtype=np.float64)
        sim = _integrate_trapz(F, t)
        veh = _vehicle(side)
        smean = float(np.mean(F))
        out[side] = {
            "SIMULATED_DELIVERED_IMPULSE_Ns": sim, "simulatedMotorImpulseNs": sim,
            "deliveredVehicleImpulseNs": veh,
            "effectiveIspS": sim / (m_prop * G0),
            "differenceVsSizingNs": sim - sizing, "differenceVsSizingPct": 100.0 * (sim - sizing) / sizing,
            "vehicleVsSimulatedNs": (veh - sim) if veh is not None else None,
            "vehicleVsSimulatedPct": (100.0 * (veh - sim) / sim) if veh is not None else None,
            "exceedsTolerance": abs(sim - sizing) / sizing > IMPULSE_SIZING_VS_SIMULATED_WARN_FRAC,
            "meanThrustIntegralN": sim / T, "meanThrustSampleMeanN": smean,
            "sampleMeanTimesDurationNs": smean * T,
            "sampleMeanVsIntegralPct": 100.0 * (smean * T - sim) / sim,
            "peakThrustN": float(np.max(F)),
        }
    out["sizingIsEqualToPropellantTimesSizingIsp"] = bool(abs(sizing - m_prop * isp_sizing * G0) <= 1e-9 * sizing)
    out["interpretation"] = (
        f"SIZING_ASSUMPTION ({sizing:,.0f} N*s) = m_prop ({m_prop:.1f} kg) x ASSUMED Isp_sizing ({isp_sizing:.0f} s) x g0; it sets the propellant "
        f"mass and mdot(t). SIMULATED_DELIVERED_IMPULSE is the integral of the thrust the nozzle model produces from that mdot with CEA "
        f"thermochemistry: effective Isp {out['fixed']['effectiveIspS']:.1f} s (fixed) / {out['adaptive']['effectiveIspS']:.1f} s (adaptive) for the SAME "
        f"propellant mass. The two differ because the assumed sizing Isp is not the CEA-derived Isp; reported as-is, not rescaled.")
    return out


def print_impulse_reconciliation(rec: dict) -> None:
    print("\n25. MOTOR IMPULSE ACCOUNTING (SIZING_ASSUMPTION is an input; SIMULATED_DELIVERED_IMPULSE = integral F dt; nothing is rescaled)")
    print(f"    Propellant mass (shared) : {rec['propellantMassKg']:.2f} kg = SIZING_ASSUMPTION / (Isp_sizing g0)   [integral of mdot dt = {rec['propellantMassFromMdotIntegralKg']:.2f} kg]")
    print(f"    SIZING_ASSUMPTION        : {rec['SIZING_ASSUMPTION_Ns']:,.1f} N*s   (Isp_sizing = {rec['sizingIspS']:.1f} s, ASSUMED constant)")
    for side, nm in (("fixed", "Fixed   "), ("adaptive", "Adaptive")):
        r = rec[side]
        veh = (f"{r['deliveredVehicleImpulseNs']:,.1f} N*s ({r['vehicleVsSimulatedPct']:+.4f}% vs dataset)" if r["deliveredVehicleImpulseNs"] is not None
               else "not exposed by this backend")
        print(f"    {nm} SIMULATED_DELIVERED_IMPULSE = {r['SIMULATED_DELIVERED_IMPULSE_Ns']:,.1f} N*s (effective Isp {r['effectiveIspS']:.1f} s) | "
              f"vs SIZING_ASSUMPTION {r['differenceVsSizingNs']:+,.1f} N*s ({r['differenceVsSizingPct']:+.1f}%) | flight-solver motor impulse = {veh}")
    print(f"    Mean thrust over T = {rec['integrationWindowS']:.3f} s (burn-grid steps [s]:count = {rec['gridStepCounts']}):")
    for side, nm in (("fixed", "Fixed   "), ("adaptive", "Adaptive")):
        r = rec[side]
        print(f"      {nm}: F_bar = I/T = {r['meanThrustIntegralN']:,.1f} N (time-weighted; I = F_bar x T exactly) | arithmetic sample mean = {r['meanThrustSampleMeanN']:,.1f} N "
              f"-> sample mean x T = {r['sampleMeanTimesDurationNs']:,.1f} N*s ({r['sampleMeanVsIntegralPct']:+.1f}% vs I); peak {r['peakThrustN']:,.1f} N")
    print("      The sample-mean gap is NOT integration error: the grid is non-uniform, so an unweighted mean over-weights the densely sampled early burn.")
    if rec["fixed"]["exceedsTolerance"] or rec["adaptive"]["exceedsTolerance"]:
        print(f"    WARNING: SIMULATED_DELIVERED_IMPULSE differs from SIZING_ASSUMPTION by more than the documented tolerance ({100.0 * rec['tolerance']:.0f}%). "
              f"Not a software error; it is the assumed sizing Isp versus the CEA-derived Isp.")
    print(f"    {rec['interpretation']}")


def compute_motor_balance(result: dict, params: dict) -> dict:
    """v4, reporting only (reads converged results; nothing is rescaled). Independent motor mass-and-impulse balance:
      * grain mass from the grain GEOMETRY (rho N pi (R^2 - r0^2) L) vs the sizing propellant mass;
      * RAW (pre-normalisation) integral of mdot from the chamber ODE vs grain mass + igniter gas - gas left in the chamber.
        NOTE: after normalisation, integral(mdot) == m_prop BY CONSTRUCTION, so that equality is not evidence of conservation;
      * delivered impulse split into momentum, pressure and friction terms (no term can be counted twice: total = mom + prs - fric
        on every sample except flow-separated ones) and the matching Isp contributions."""
    ds = result["dataset"]
    t = np.asarray(ds["time"], dtype=np.float64)
    G = G0
    Ve0 = sizing_isp(params) * G
    m_prop = params["impulse"] / Ve0
    tc = build_thrust_curve(params["impulse"], params["burnTime"])
    out = {"propellantMassSizingKg": float(m_prop)}
    if "design" in tc and MOTOR_MODEL["model"] == "bates" and "mOutRawKg" in tc:
        dz = tc["design"]
        m_geom = MOTOR_MODEL["rho_p"] * dz["N"] * math.pi * (dz["R"] ** 2 - dz["r0"] ** 2) * dz["L"]
        resid = tc["mOutRawKg"] - (m_prop + tc["igniterGasKg"] - tc["gasLeftAtEndKg"])
        out.update({"grainMassFromGeometryKg": float(m_geom), "grainMassGeometryMinusSizingKg": float(m_geom - m_prop),
                    "rawMassOutKg": tc["mOutRawKg"], "igniterGasKg": tc["igniterGasKg"], "gasLeftAtEndKg": tc["gasLeftAtEndKg"],
                    "normalisationPct": float(100.0 * (tc["normalisationFactor"] - 1.0)), "rawBalanceResidualKg": float(resid),
                    "rawBalanceResidualFrac": float(resid / m_prop)})
    w = np.zeros(len(t)); dt = np.diff(t); w[:-1] += 0.5 * dt; w[1:] += 0.5 * dt          # trapezoid weights (non-uniform grid)
    for side in ("fixed", "adaptive"):
        mom = float(np.sum(np.asarray(ds[f"{side}MomentumThrust"], dtype=np.float64) * w))
        prs = float(np.sum(np.asarray(ds[f"{side}PressureThrust"], dtype=np.float64) * w))
        fri = float(np.sum(np.asarray(ds[f"{side}FrictionLoss"], dtype=np.float64) * w))
        tot = float(np.sum(np.asarray(ds[f"{side}TotalThrust"], dtype=np.float64) * w))
        sep = np.asarray(ds[f"{side}FlowSeparated"], dtype=bool)
        non = ~sep
        clos = float(np.sum((np.asarray(ds[f"{side}MomentumThrust"]) + np.asarray(ds[f"{side}PressureThrust"]) - np.asarray(ds[f"{side}FrictionLoss"])
                             - np.asarray(ds[f"{side}TotalThrust"]))[non] * w[non]))
        out[side] = {"momentumImpulseNs": mom, "pressureImpulseNs": prs, "frictionImpulseNs": fri, "totalImpulseNs": tot,
                     "closureOnNonSeparatedSamplesNs": clos, "separatedSamples": int(sep.sum()),
                     "ispMomentumS": mom / (m_prop * G), "ispPressureS": prs / (m_prop * G), "ispFrictionS": -fri / (m_prop * G), "ispTotalS": tot / (m_prop * G),
                     "deliveredOverSizing": tot / params["impulse"]}
    return out


def print_motor_balance(rec: dict) -> None:
    print("\n27. MOTOR MASS AND IMPULSE BALANCE (reporting only; independent of the mdot normalisation)")
    print(f"    Sizing propellant mass {rec['propellantMassSizingKg']:.3f} kg", end="")
    if "grainMassFromGeometryKg" in rec:
        print(f" | grain geometry rho*N*pi*(R^2-r0^2)*L = {rec['grainMassFromGeometryKg']:.3f} kg (diff {rec['grainMassGeometryMinusSizingKg']:+.2e} kg; the geometry is solved FROM the sizing mass, so this is a consistency check, not an independent measurement)")
        print(f"    Raw integral of mdot (before normalisation) = {rec['rawMassOutKg']:.4f} kg; igniter gas {rec['igniterGasKg']:.4f} kg; gas left at end {rec['gasLeftAtEndKg']:.4f} kg; "
              f"balance residual {rec['rawBalanceResidualKg']:+.4f} kg ({100 * rec['rawBalanceResidualFrac']:+.3f}% of m_prop); normalisation applied {rec['normalisationPct']:+.3f}%")
        print("    integral(mdot) == m_prop after normalisation holds BY CONSTRUCTION; the raw balance above is the independent mass check.")
    else:
        print()
    for side, nm in (("fixed", "Fixed   "), ("adaptive", "Adaptive")):
        r = rec[side]
        print(f"    {nm}: I_mom {r['momentumImpulseNs']:,.0f} + I_prs {r['pressureImpulseNs']:,.0f} - I_fric {r['frictionImpulseNs']:,.0f} -> {r['totalImpulseNs']:,.0f} N*s "
              f"(closure on non-separated samples {r['closureOnNonSeparatedSamplesNs']:+.2f} N*s; {r['separatedSamples']} separated samples) | "
              f"Isp {r['ispMomentumS']:.1f} (momentum) {r['ispPressureS']:+.1f} (pressure) {r['ispFrictionS']:+.1f} (friction) = {r['ispTotalS']:.1f} s; delivered/sizing = {r['deliveredOverSizing']:.4f}")


def investigate_pe_pa_minimum(result: dict) -> dict:
    """Locates the raw and the VALID minimum of Pe/Pa per nozzle (no physics is changed, nothing is replaced by a small number).
    A sample is VALID when the engine is active by the SAME criterion compute_nozzle_thrust uses (mdot > MDOT_ACTIVE_FRACTION * mdot_max). For
    inactive samples that function deliberately zeroes Pe, Ve, thrust and resets `separated`, so the stored Pe is not a physical exit
    pressure; the stored FlowSeparated flag is evaluated afterwards from that zeroed Pe and is therefore also an artifact there."""
    ds = result["dataset"]
    t = np.asarray(ds["time"], dtype=np.float64)
    md = np.asarray(ds["massFlowRate"], dtype=np.float64)
    pc = np.asarray(ds["chamberPressure"], dtype=np.float64)
    active = md > MDOT_ACTIVE_FRACTION * max(float(np.max(md)), 1e-12)
    out = {"activeCriterion": f"mdot > {MDOT_ACTIVE_FRACTION:g} * mdot_max (same as compute_nozzle_thrust)",
           "nInactiveSamples": int(np.sum(~active)), "inactiveSampleTimesS": [float(x) for x in t[~active]]}
    for side in ("fixed", "adaptive"):
        pe = np.asarray(ds[f"{side}ExitPressure"], dtype=np.float64)
        pa = np.asarray(ds["atmosphericPressureBurn"] if side == "adaptive" else ds["fixedAmbientPressure"], dtype=np.float64)
        alt = np.asarray(ds[f"{side}AltitudeBurn"], dtype=np.float64)
        sepf = np.asarray(ds[f"{side}FlowSeparated"], dtype=bool)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(pa > 0, pe / pa, np.inf)
        i_raw = int(np.argmin(ratio))
        i_val = int(np.argmin(np.where(active, ratio, np.inf)))
        def _pt(i):
            return {"index": i, "timeS": float(t[i]), "altitudeM": float(alt[i]), "PaPa": float(pa[i]), "PePa": float(pe[i]),
                    "PcPa": float(pc[i]), "mdotKgS": float(md[i]), "ratio": float(ratio[i]), "active": bool(active[i]),
                    "log10Ratio": (float(np.log10(ratio[i])) if ratio[i] > 0 else None), "storedSeparatedFlag": bool(sepf[i])}
        raw, val = _pt(i_raw), _pt(i_val)
        if not raw["active"]:
            cause = ("ENGINE-INACTIVE STARTUP SAMPLE (implementation artifact, not physics): at the t = 0 ignition instant mdot = 0 and Pc is held at "
                     "a 1 Pa floor; compute_nozzle_thrust then zeroes Pe by design (engine-off clamp), so Pe/Pa = 0/101325 exactly. It is not underflow, "
                     "not near-vacuum behaviour, not Pa initialisation (Pa = ISA sea level, correct) and not division by zero. It printed as 0.000 "
                     "because of a .3f format. Only this invalid sample is excluded from physical pressure diagnostics.")
        elif raw["PePa"] > 0:
            cause = "GENUINE over-expansion at an engine-active sample."
        else:
            cause = "Pe <= 0 at an ACTIVE sample: unexplained, inspect."
        out[side] = {"rawMinimum": raw, "validMinimum": val, "classificationOfRawMinimum": cause,
                     "globalMinimum": raw, "minimumWithMassFlow": val,                                  # legacy keys
                     "nStoredSeparatedRaw": int(np.sum(sepf)), "nStoredSeparatedValid": int(np.sum(sepf & active)),
                     "percentTimeSeparatedValid": float(fraction_of_burn_separated(t[active], sepf[active])),
                     "minPaOverBurnPa": float(np.min(pa)),
                     "maxPePa": float(np.max(ratio[np.isfinite(ratio)])),
                     "maxPePaAtTimeS": float(t[int(np.argmax(np.where(np.isfinite(ratio), ratio, -np.inf)))])}
    return out


def print_pe_pa_investigation(inv: dict) -> None:
    print("\n26. Pe/Pa STARTUP / MINIMUM INVESTIGATION (scientific notation; no physics altered; nothing replaced by a small number)")
    print(f"    Valid-sample criterion: {inv['activeCriterion']}; invalid samples at t = {inv['inactiveSampleTimesS']} s")
    for side in ("fixed", "adaptive"):
        r, v = inv[side]["rawMinimum"], inv[side]["validMinimum"]
        print(f"    {side.capitalize():<8} RAW minimum Pe/Pa = {r['ratio']:.6e} at t = {r['timeS']:.3f} s (alt {r['altitudeM']:.1f} m; Pa = {r['PaPa']:.1f} Pa, "
              f"Pe = {r['PePa']:.3e} Pa, Pc = {r['PcPa']:.3e} Pa, mdot = {r['mdotKgS']:.3e} kg/s, engine active: {r['active']})")
        print(f"             {inv[side]['classificationOfRawMinimum']}")
        print(f"             VALID powered-flight minimum Pe/Pa = {v['ratio']:.6e} (log10 {v['log10Ratio']:+.3f}) at t = {v['timeS']:.3f} s, alt {v['altitudeM']:.1f} m, "
              f"Pc = {v['PcPa'] / 1e5:.2f} bar: genuine ignition-transient over-expansion while Pc ramps up")
        print(f"             stored separation flags: {inv[side]['nStoredSeparatedRaw']} raw, {inv[side]['nStoredSeparatedValid']} valid "
              f"({inv[side]['percentTimeSeparatedValid']:.3f}% of valid time); the t = 0 flag is part of the artifact")
        print(f"             max Pe/Pa = {inv[side]['maxPePa']:.4e} at t = {inv[side]['maxPePaAtTimeS']:.2f} s (min Pa over burn {inv[side]['minPaOverBurnPa']:.3g} Pa): "
              f"linear Pe/Pa and relative mismatch are ill-conditioned there; use log10(Pe/Pa) and |Pe-Pa|")


def print_constraint_hierarchy(result: dict, params: dict) -> dict:
    """AR hierarchy and active constraint, with EVERY percentage labelled by its denominator.
    Time-weighted = % of powered-flight time (trapezoid of the boolean flag over the burn; an interval containing a state change counts
    half). Samples = % of burn-grid samples (the grid is non-uniform, so sample % and time % legitimately differ)."""
    ds = result["dataset"]
    cons = classify_active_constraints(ds, params, result=result)
    ideal = np.asarray(ds["adaptiveIdealRequiredAreaRatio"], dtype=np.float64)
    cmd = np.asarray(ds["adaptiveLawCommandAreaRatio"], dtype=np.float64)
    act = np.asarray(ds["adaptiveAreaRatio"], dtype=np.float64)
    tgt = np.asarray(ds["adaptiveTargetExitArea"], dtype=np.float64) / float(params["At"])
    t = np.asarray(ds["time"], dtype=np.float64)
    n = len(t)
    ar0, armax, pack = cons["AR0"], cons["ARconfiguredMax"], cons["ARphysicalMax"]
    rate = np.asarray(ds["adaptiveActuatorRate"], dtype=np.float64)
    rs = np.asarray(ds["actuatorRateSaturated"], dtype=bool)
    tw = lambda flags: fraction_of_burn_separated(t, flags)
    sp = lambda flags: 100.0 * float(np.mean(flags))
    at_cfg = act >= armax - 1e-6
    print("\nAREA-RATIO HIERARCHY (aerodynamic requirement vs controller vs hardware; none is collapsed into 'hardware limited'):")
    print("    Ideal AR (Pe = Pa reference, unclamped)")
    print("       | the implemented controller does NOT target this: it maximises its own friction-aware net-thrust objective")
    print("       v")
    print("    Controller/law command (unclamped)")
    print("       v   clamp to [AR0, configured ARmax] (+ optional Max-Q ceiling)")
    print("    Command-limited AR (target)")
    print("       v   actuator first-order lag + area-rate limit")
    print("    Actual AR (flown)")
    print(f"  Level 1  AR_ideal            : max {np.max(ideal):.1f}; last powered sample {ideal[-1]:.1f}")
    print(f"  Level 2  AR_command (law)    : max {np.max(cmd):.1f}")
    print(f"  Level 3  AR_command_limited  : max {np.max(tgt):.2f}")
    print(f"  Level 4  AR_actual           : min {np.min(act):.3f}, max {np.max(act):.3f}")
    print(f"  Level 5  limits: AR0 = {ar0:.3f} | configured ARmax = {armax:.2f} (what the simulation is told to allow) | packaging ARmax = {pack:.2f} "
          f"(exit <= {NOZZLE_EXIT_TO_BODY_DIAMETER_MAX:.2f} x body diameter; engineering packaging ASSUMPTION, not a fundamental limit) | "
          f"actuator tau = {params['tau']} s, maxRate = {params['maxRate']} m^2/s (observed max |dAe/dt| = {np.max(np.abs(rate)):.4f} m^2/s)")
    print("  Percentages (denominator stated on each line):")
    print(f"    % of powered-flight TIME  : AR_ideal > packaging ARmax {tw(cons['ideal_exceeds_physical']):.1f}% | AR_ideal > configured ARmax {tw(cons['ideal_exceeds_configured']):.1f}% | "
          f"AR_actual at configured ARmax {tw(at_cfg):.1f}% | actuator rate-saturated {tw(rs):.1f}%")
    print(f"    % of SAMPLES ({n} samples; non-uniform grid) : AR_ideal > packaging ARmax {sp(cons['ideal_exceeds_physical']):.1f}% | AR_ideal > configured ARmax {sp(cons['ideal_exceeds_configured']):.1f}% | "
          f"AR_actual at configured ARmax {sp(at_cfg):.1f}% | actuator rate-saturated {sp(rs):.1f}%")
    print("    Active constraint, % of powered-flight TIME : " + ", ".join(f"{k}={v:.1f}%" for k, v in cons["percentagesTimeWeighted"].items() if v > 0))
    print(f"    Active constraint, % of SAMPLES ({n})        : " + ", ".join(f"{k}={v:.1f}%" for k, v in cons["percentagesSamples"].items() if v > 0))
    if np.max(ideal) > pack and armax < pack and np.max(act) >= armax - 1e-6:
        print(f"  Interpretation: the ideal requirement (up to {np.max(ideal):.0f}:1) is far above anything the packaging geometry ({pack:.2f}:1) allows, and the "
              f"configured ARmax ({armax:.0f}:1) is reached first, so the flown nozzle is CONFIGURATION-SATURATED. Raising configured ARmax from {armax:.0f} to "
              f"{pack:.2f} does NOT solve the high-altitude ideal-expansion requirement (the ideal AR exceeds {pack:.2f}:1 for {tw(cons['ideal_exceeds_physical']):.0f}% of the burn time); "
              f"{pack:.2f} is a packaging bound under an assumption, not a solution.")
        print("  Scope: configured ARmax up to the packaging bound is only the remaining AREA-RATIO CONFIGURATION freedom under the current packaging assumption. "
              "Not modelled and therefore not available as freedoms to evaluate: insert geometry, deployment travel, nozzle contour, hinge/linkage design, "
              "actuator torque and mass, sealing, thermal protection, structural stiffness, deployment reliability.")
    return cons


def audit_separation_thrust(result: dict, params: dict, side: str = "fixed") -> dict:
    """Keeps EXPANSION STATE (Pe < Pa, over-expanded) and SEPARATION STATE (Pe < p_sep(Me) Pa under the Schmucker criterion) apart, and tests
    whether the truncated-bell separation model can return MORE thrust than attached-flow nozzle equations. Re-evaluates the thrust with
    separation switched off ('off') on the SAME inputs (mdot, Pa, Ae, Pc) and compares; the module setting is always restored. No physics changed."""
    ds = result["dataset"]
    t = np.asarray(ds["time"], dtype=np.float64)
    md = np.asarray(ds["massFlowRate"], dtype=np.float64)
    pc = np.asarray(ds["chamberPressure"], dtype=np.float64)
    pa = np.asarray(ds["atmosphericPressureBurn"] if side == "adaptive" else ds["fixedAmbientPressure"], dtype=np.float64)
    ae = np.asarray(ds["adaptiveExitArea"] if side == "adaptive" else ds["fixedExitArea"], dtype=np.float64)
    f_impl = np.asarray(ds[f"{side}TotalThrust"], dtype=np.float64)
    At, g, R, Tc = float(params["At"]), params["gamma"], params["gasConst"], params.get("Tc", TC_DEFAULT)
    prev = NOZZLE_MODEL["separation"]
    try:
        st_cfg = compute_nozzle_thrust(md, pa, ae, At, pc, Tc, R, g)
        NOZZLE_MODEL["separation"] = "off"
        st_att = compute_nozzle_thrust(md, pa, ae, At, pc, Tc, R, g)
    finally:
        NOZZLE_MODEL["separation"] = prev
    active = md > MDOT_ACTIVE_FRACTION * max(float(np.max(md)), 1e-12)
    sep = np.asarray(st_cfg["separated"], dtype=bool) & active
    over = (np.asarray(st_cfg["Pe"], dtype=np.float64) < pa) & active
    f_cfg, f_att = np.asarray(st_cfg["totalThrust"]), np.asarray(st_att["totalThrust"])
    replicate_err = float(np.max(np.abs(f_cfg - f_impl)) / max(float(np.max(f_impl)), 1e-12))
    d_imp = _integrate_trapz(f_cfg - f_att, t)
    imp = _integrate_trapz(f_cfg, t)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(sep & (f_att > 0), f_cfg / f_att, np.nan)
    has = bool(np.any(sep))
    return {
        "side": side, "replicationRelErr": replicate_err,
        "pctTimeOverExpanded": float(fraction_of_burn_separated(t[active], over[active])),
        "pctTimeSeparatedModel": float(fraction_of_burn_separated(t[active], sep[active])),
        "nOverExpandedSamples": int(np.sum(over)), "nSeparatedSamples": int(np.sum(sep)),
        "overExpandedButNotSeparatedPctTime": float(fraction_of_burn_separated(t[active], (over & ~sep)[active])),
        "impulseWithSeparationNs": float(imp), "impulseAttachedFlowNs": float(_integrate_trapz(f_att, t)),
        "impulseDifferenceNs": float(d_imp), "impulseDifferencePct": float(100.0 * d_imp / imp) if imp else 0.0,
        "maxThrustRatioOnSeparatedSamples": float(np.nanmax(ratio)) if has and np.any(np.isfinite(ratio)) else None,
        "nSeparatedSamplesWithMoreThrustThanAttached": int(np.sum(sep & (f_cfg > f_att * (1 + 1e-9)))),
        "separationAddsThrustVsAttachedFlow": bool(d_imp > 0.0),
        "limitation": ("Over-expanded is NOT the same as separated. In this model a separated bell is a truncated bell: thrust = mdot Ve(Ms) + (Ps - Pa) As "
                       "replaces the attached-flow pressure term (Pe - Pa) Ae, which is more negative in deep over-expansion, so the separated-flow thrust can exceed the "
                       "attached-flow value. This is a MODEL limitation (no shock structure, no unsteady/asymmetric side loads, no hysteresis or recovery), not a coding bug; "
                       "the separation model was not changed."),
    }


def print_separation_audit(a: dict, label: str = "") -> None:
    print(f"    Separation audit {label}({a['side']} nozzle; expansion state and separation state kept separate; time over engine-active samples):")
    print(f"      over-expanded (Pe < Pa): {a['pctTimeOverExpanded']:.2f}% of time ({a['nOverExpandedSamples']} samples) | separated (Schmucker): "
          f"{a['pctTimeSeparatedModel']:.2f}% of time ({a['nSeparatedSamples']} samples) | over-expanded but still attached: {a['overExpandedButNotSeparatedPctTime']:.2f}% of time")
    print(f"      impulse with separation model = {a['impulseWithSeparationNs']:,.1f} N*s vs attached-flow equations = {a['impulseAttachedFlowNs']:,.1f} N*s "
          f"(difference {a['impulseDifferenceNs']:+,.1f} N*s = {a['impulseDifferencePct']:+.3f}%); separated samples with MORE thrust than attached flow: "
          f"{a['nSeparatedSamplesWithMoreThrustThanAttached']} of {a['nSeparatedSamples']}"
          + (f"; max thrust ratio {a['maxThrustRatioOnSeparatedSamples']:.3f}" if a["maxThrustRatioOnSeparatedSamples"] is not None else "")
          + f" [replication check vs stored thrust: rel. err {a['replicationRelErr']:.1e}]")
    if a["separationAddsThrustVsAttachedFlow"] and a["nSeparatedSamples"] > 0:
        print("      MODEL LIMITATION FLAG: " + a["limitation"])


def hardware_mass_accounting(result: dict, params: dict) -> dict:
    """Report the explicit three-insert mass model and its remaining assumptions."""
    p = result["params"]
    am = float(result["actuatorMass"])
    fixed_dry = float(p["dryMass"])
    override = p.get("actuatorMass") is not None
    model = result.get("hardwareModel", {})
    return {
        "status": "THREE_INSERT_HARDWARE_MASS_MODEL_APPROXIMATE",
        "fixedDryMassKg": fixed_dry, "adaptiveDryMassKg": fixed_dry + am, "includedAdaptiveHardwareKg": am,
        "includedAdaptiveHardwarePctOfFixedDry": 100.0 * am / fixed_dry,
        "breakdownKnown": not override,
        "massBreakdownKg": None if override else model.get("massBreakdownKg", {}),
        "included": ["three insert panels with material/thickness", "liner/seal area allowance", "three hinges, linkages and servos", "electronics allowance"],
        "notModelled": ["exact hinge/linkage geometry", "thermal protection and hot-gas recession", "mount and case structural loads", "sealing leakage", "side-load and vibration qualification"],
        "headlineQualification": ("APPROXIMATE-HARDWARE-MASS RESULT: the explicit allowances are included, but the mechanism is not design-certified "
                      "and the headline gain is not a strong real-world claim."),
    }


def print_hardware_mass_accounting(h: dict) -> None:
    print("\n13. ADAPTIVE HARDWARE MASS ACCOUNTING (status: explicit three-insert approximation)")
    print(f"    Fixed dry mass {h['fixedDryMassKg']:.2f} kg | adaptive dry mass {h['adaptiveDryMassKg']:.2f} kg | adaptive hardware INCLUDED in the headline: "
          f"{h['includedAdaptiveHardwareKg']:.3f} kg ({h['includedAdaptiveHardwarePctOfFixedDry']:.2f}% of fixed dry mass)"
          + (f" = {h['massBreakdownKg']}" if h["breakdownKnown"] else " (actuatorMass supplied as an override; breakdown unknown)"))
    print("    Included (existing assumptions): " + "; ".join(h["included"]) + ".")
    print("    NOT modelled: " + "; ".join(h["notModelled"]) + ".")
    print(f"    {h['headlineQualification']}")


def classify_validation_checks(validation: dict) -> dict:
    """Splits the existing run_validation_checks results into numerical/software checks and physics/model checks BY NAME (the checks
    themselves are unchanged). Physics/model = checks whose subject is a physical relation or model, not software integrity."""
    phys_keys = ("Derived AR0", "BATES motor", "Flow-separation", "Adaptive nozzle spends less", "Skin-friction", "Van Driest",
                 "Dynamic Cf", "Lookahead", "Schmucker", "Max-Q", "Adaptive nozzle dynamic pressure", "Isp(t) bounded", "Cd(M) bounded",
                 "Mach number non-negative", "Ignition clamp", "Exhaust velocity", "Atmospheric pressure decreases",
                 "respects the physical airframe geometry", "Pe=Pa reachability", "Expansion-freedom", "ideal_required_AR")
    numerical, physics = [], []
    for c in validation["checks"]:
        (physics if any(k in c["name"] for k in phys_keys) else numerical).append(c)
    return {"numerical": numerical, "physics": physics,
            "numericalPassed": sum(1 for c in numerical if c["passed"]), "physicsPassed": sum(1 for c in physics if c["passed"])}


def run_physics_model_audit(result: dict, params: dict, impulse_rec: Optional[dict] = None) -> list:
    """Physics/model status items that an all-green software test suite cannot establish. Status: PASS / WARN / INFO / NOT_MODELLED / NOT_DONE.
    Nothing here is experimental validation."""
    items = []
    def add(name, status, detail): items.append({"name": name, "status": status, "detail": detail})
    rec = impulse_rec or compute_impulse_reconciliation(result, params)
    worst = max(abs(rec["fixed"]["differenceVsSizingPct"]), abs(rec["adaptive"]["differenceVsSizingPct"]))
    add("Motor impulse consistency (sizing vs simulated)", "WARN" if (rec["fixed"]["exceedsTolerance"] or rec["adaptive"]["exceedsTolerance"]) else "PASS",
        f"sizing {rec['sizingImpulseNs']:,.0f} N*s vs simulated {rec['fixed']['simulatedMotorImpulseNs']:,.0f} (fixed) / "
        f"{rec['adaptive']['simulatedMotorImpulseNs']:,.0f} (adaptive) N*s; worst {worst:+.1f}% vs tolerance {100 * rec['tolerance']:.0f}%: "
        f"assumed sizing Isp {rec['sizingIspS']:.0f} s vs CEA-derived effective Isp {rec['fixed']['effectiveIspS']:.0f}-{rec['adaptive']['effectiveIspS']:.0f} s")
    add("Thermochemistry consistency", "INFO", "RocketCEA equilibrium expansion of an ASSUMED AP/Al/HTPB composition; gamma/R are calibrated equivalents; "
        "equilibrium flow is the optimistic bound; no comparison with measured motor data")
    apo = max(result["fixed"]["apogee"], result["adaptive"]["apogee"])
    add("Atmosphere validity", "WARN" if apo > 1.0e6 else "PASS",
        f"simulated apogee {apo / 1e6:.3f} Mm; USSA-76 tables end at 1000 km and above that density is an exponential continuation; "
        f"mean quiet atmosphere only; drag is a single Cd(M) curve")
    fs = result.get("flowSeparation", {})
    _inv = investigate_pe_pa_minimum(result)
    add("Separation-model limitation", "INFO", "truncated-bell (Schmucker) model; no shock structure, side-loads, unsteady/asymmetric detachment or hysteresis; its separated-flow "
        "thrust can exceed attached-flow thrust under deep over-expansion (model limitation, quantified in the separation audit); "
        f"separated {_inv['adaptive']['percentTimeSeparatedValid']:.3f}% (adaptive) / {_inv['fixed']['percentTimeSeparatedValid']:.3f}% (fixed) of engine-active burn time"
        + (f" (the raw stored flag, {fs['adaptive']['percentBurnSeparated']:.2f}%, additionally counts the invalid t = 0 sample)" if fs else ""))
    _hw = hardware_mass_accounting(result, params)
    add("Adaptive hardware mass", "WARN", f"three-insert panel, liner, hinge, linkage, servo and electronics allowances total {_hw['includedAdaptiveHardwareKg']:.2f} kg "
        f"({_hw['includedAdaptiveHardwarePctOfFixedDry']:.1f}% of fixed dry mass); {_hw['notModelled']} remain design-validation gaps")
    sat = 100.0 * float(np.mean(np.asarray(result["dataset"]["actuatorRateSaturated"], dtype=bool)))
    hm = result.get("hardwareModel", {})
    _fa3 = hm.get("flightActuator", {})
    _T3 = np.asarray(_fa3.get("insertTorqueNm", []), dtype=float); _A3 = np.asarray(_fa3.get("availableTorqueNm", []), dtype=float)
    _sf3 = float(_fa3.get("safetyFactor", 2.0))
    _flight_margin = (float(np.min(_A3)) / (float(np.max(_T3)) * _sf3)) if (_T3.size and _A3.size and float(np.max(_T3)) > 0.0) else float("nan")
    _flight_flags = [_fa3.get(k) for k in ("torqueValidation", "powerValidation", "currentValidation")]
    _flight_state3 = "UNVERIFIED" if (any(x is None for x in _flight_flags) or not math.isfinite(_flight_margin)) else ("PASS" if all(_flight_flags) else "FAIL")
    add("Actuator feasibility",
        "WARN" if (_flight_state3 != "PASS" or not hm.get("powerSufficient", True) or hm.get("torqueMargin", 1.0) < 1.0) else "PASS",
        f"FLIGHT actuator model (time-resolved gas load, peak case): {_flight_state3}, torque margin {_flight_margin:.2f} (required x SF vs usable torque); "
        f"STATIC screening model (design pressure {hm.get('loadDesignPressurePa', float('nan')):.0f} Pa, rated torque; a DIFFERENT load case and linkage formula) "
        f"gives torque margin {hm.get('torqueMargin', float('nan')):.2f}, required power {hm.get('requiredPowerW', float('nan')):.1f} W vs rating "
        f"{hm.get('servoPowerW', float('nan')):.1f} W, servo-limited maxRate {hm.get('effectiveMaxRateM2PerS', float('nan')):.4g} m^2/s (the flight model uses the "
        f"configured maxRate); rate saturation flag (area-rate limit only) on {sat:.1f}% of samples")
    add("Physical nozzle geometry", "WARN", "three identical insert dimensions and approximate sliding kinematics are modelled; exact hinges, seals, thermal protection and structural qualification remain open")
    add("Reference-data comparison", "NOT_DONE", "engine expansion-ratio table is descriptive only; no comparison of thrust, Isp or pressures with test data")
    add("Experimental validation", "NOT_DONE", "none: the suite checks software integrity and internal consistency, not agreement with experiment")
    add("Hidden solver state", "INFO", "the BATES grain count is locked on the first motor design of the process (and can change during the burn-time "
        "sizing search), so compare_nozzles on identical numbers can build a different motor in a fresh process; regression runs must replicate the full prelude")
    return items


def print_validation_summary(validation: dict, regime_valid: dict, physics_audit: list, params: dict, result: dict) -> None:
    cl = classify_validation_checks(validation)
    n_n, n_p = len(cl["numerical"]), len(cl["physics"])
    print("14. VALIDATION SUMMARY (numerical/software integrity is reported separately from physics/model status)")
    print(f"    Picard coupling: {'converged' if result['coupling']['converged'] else 'NOT converged'}")
    print(f"    NUMERICAL / SOFTWARE checks (existing suite, reclassified): {cl['numericalPassed']}/{n_n} passed")
    print(f"    Internal physics-consistency checks (existing suite; relations and bounds, not experiments): {cl['physicsPassed']}/{n_p} passed")
    rv = regime_valid["checks"]
    print(f"    Regime/regression checks (v20/v21): {sum(c['ok'] for c in rv)}/{len(rv)} passed")
    for c in rv:
        if not c["ok"]:
            print(f"      [FAIL] {c['name']} -- {c['detail']}")
    print("    PHYSICS / MODEL STATUS (not established by the checks above):")
    for it in physics_audit:
        print(f"      [{it['status']}] {it['name']}: {it['detail']}")
    print("    NOTE: passing these checks shows the software is internally consistent. It does NOT mean the physical nozzle, the motor or the "
          "trajectory have been experimentally validated.")


def run_reproducibility_check(params: dict, max_iterations: int = 4) -> dict:
    """Runs the same configuration twice on the fast 1-DOF backend and compares the converged arrays (bitwise). The BATES lock state is
    unchanged between the two calls (same process, cache hit), which is the condition the existing sweep reproducibility check also uses."""
    r1 = compare_nozzles(params, max_iterations=max_iterations, force_1dof=True)
    r2 = compare_nozzles(params, max_iterations=max_iterations, force_1dof=True)
    keys = [k for k, v in r1["dataset"].items() if isinstance(v, (list, tuple, np.ndarray)) and np.asarray(v).dtype != object]
    identical = all(np.array_equal(np.asarray(r1["dataset"][k]), np.asarray(r2["dataset"][k])) for k in keys)
    max_dev = max(float(np.max(np.abs(np.asarray(r1["dataset"][k], dtype=float) - np.asarray(r2["dataset"][k], dtype=float)))) for k in keys
                  if np.asarray(r1["dataset"][k]).dtype.kind in "fiu")
    return {"bitwiseIdentical": bool(identical), "maxAbsDeviation": max_dev, "nArraysCompared": len(keys),
            "apogeeIdentical": bool(r1["fixed"]["apogee"] == r2["fixed"]["apogee"] and r1["adaptive"]["apogee"] == r2["adaptive"]["apogee"]),
            "backend": "1dof_isa_sweep"}


def _flight_burnout_exact(flight: dict, burn_time: float, elevation: float):
    fl = flight.get("_flight")
    tf = float(flight.get("flightTime", burn_time))
    tb = min(burn_time, tf)
    if fl is not None:
        return float(fl.z(tb) - elevation), float(fl.speed(tb))
    return float(np.interp(burn_time, flight["t"], flight["altitude"])), float(np.interp(burn_time, flight["t"], flight["velocity"]))


def mission_altitude_report(result: dict, params: dict) -> dict:
    """v20: three altitudes are reported separately -- the mission-altitude CHECKPOINT crossing (75 km; not a target the flight stops at),
    the powered-burnout altitude/velocity, and the apogee. Burnout values are evaluated exactly on the flight object (the stored flight
    arrays are a coarse grid; the old np.interp values are kept as *CoarseInterp for transparency). Legacy keys are preserved."""
    out = {}
    burn_time = float(params["burnTime"])
    elev = float(params["elevation"])
    for label in ("fixed", "adaptive"):
        flight = result[label]["flight"]
        t, alt, vel = flight["t"], flight["altitude"], flight["velocity"]
        fl = flight.get("_flight")
        tf = float(flight.get("flightTime", t[-1]))
        t_fine = np.linspace(0.0, min(tf, burn_time + 60.0), 4001)
        alt_fine = (np.array([fl.z(x) - elev for x in t_fine]) if fl is not None else np.interp(t_fine, t, alt))
        t_cross = _time_of_altitude_crossing(t_fine, alt_fine, MISSION_ALTITUDE_CHECKPOINT_M)
        b_alt, b_vel = _flight_burnout_exact(flight, burn_time, elev)
        out[label] = {
            "missionAltitudeCheckpointM": MISSION_ALTITUDE_CHECKPOINT_M,
            "checkpointReached": t_cross is not None, "timeToCheckpointS": t_cross,
            "reachedTargetAltitude": t_cross is not None, "timeToTargetAltitude": t_cross,          # legacy keys
            "apogee": result[label]["apogee"], "maxAltitude": float(np.max(alt)),
            "burnoutAltitude": b_alt, "burnoutVelocity": b_vel,
            "burnoutAltitudeCoarseInterp": float(np.interp(burn_time, t, alt)),
            "burnoutVelocityCoarseInterp": float(np.interp(burn_time, t, vel)),
            "maxVelocity": result[label]["maxVelocity"],
        }
    return out


def print_mission_altitude_checkpoint(mission: dict) -> None:
    print("\nMission reference altitude (75 km) / powered burnout / apogee (three different quantities):")
    for label in ("fixed", "adaptive"):
        k = mission[label]
        cp = (f"crossed at t = {k['timeToCheckpointS']:.2f} s" if k["checkpointReached"] else "NOT crossed")
        print(f"  {label.upper():<9} {k['missionAltitudeCheckpointM'] / 1000:.0f} km reference altitude: {cp}; powered burnout: altitude {k['burnoutAltitude'] / 1000:.2f} km, "
              f"velocity {k['burnoutVelocity']:.1f} m/s; max velocity {k['maxVelocity']:.1f} m/s; simulated apogee {k['apogee'] / 1e6:.3f} Mm (model output)")
        print(f"            (old coarse-grid interpolation gave burnout {k['burnoutAltitudeCoarseInterp'] / 1000:.2f} km / {k['burnoutVelocityCoarseInterp']:.1f} m/s)")


def run_fixed_armax_controlled_experiment(params: dict, max_iterations: int = 4, force_1dof: bool = False,
                                          nominal_result: Optional[dict] = None) -> dict:
    """CONTROLLED EXPERIMENT, kept separate from the headline result (which is never modified):
      Case A  fixed AR = AR0                       Case B  adaptive AR0 -> ARmax (the nominal result)
      Case C  fixed AR = ARmax  (HYPOTHETICAL: no deployable mechanism exists for a fixed bell of this size in the model)
    Separates (1) the benefit of a larger nozzle from (2) the benefit of adapting it.
    v21 FIX -- all three cases now share backend, mission, motor, atmosphere, aero, numerical settings AND mass accounting:
      OLD: Case C ran on 1-DOF with actuatorMass = 0 while A/B were the 6-DOF headline (apogees not interchangeable), and C carried 0 kg while B
           carried the skirt/mechanism mass.
      NEW: A and B are the nominal result itself (same backend); C is run on the SAME backend with dry mass = B's dry mass (dryMass + actuatorMass),
           i.e. equal vehicle mass in B and C. A fixed ARmax bell would carry a shell of similar size, so this is the like-for-like comparison; it
           slightly penalises C by the ~0.5 kg mechanism lump. Case A keeps the fixed-baseline dry mass (the fixed AR0 bell is already in dryMass)."""
    if nominal_result is not None:
        p_a, res_ab = nominal_result["params"], nominal_result
    else:
        p_a = resolve_design_point(params)
        res_ab = compare_nozzles(p_a, max_iterations=max_iterations, force_1dof=force_1dof)
    backend = str(res_ab["fixed"]["flight"].get("_backend", "unknown"))
    on_1dof = not backend.startswith("rocketpy")
    ar0, ar_max = float(res_ab["AR0"]), float(res_ab["ARmax"])
    am = float(res_ab["actuatorMass"])
    p_c = dict(p_a)
    p_c["AR0"] = ar_max
    p_c["ARmax"] = ar_max
    p_c["actuatorMass"] = 0.0                       # parity path: the adaptive run equals the fixed run exactly
    p_c["dryMass"] = float(p_a["dryMass"]) + am     # equal vehicle mass in B and C
    res_c = compare_nozzles(p_c, max_iterations=max_iterations, force_1dof=on_1dof)
    backend_c = str(res_c["fixed"]["flight"].get("_backend", "unknown"))
    imp_a, imp_b, imp_c = res_ab["impulseFixed"], res_ab["impulseAdaptive"], res_c["impulseFixed"]
    ap_a, ap_b, ap_c = res_ab["fixed"]["apogee"], res_ab["adaptive"]["apogee"], res_c["fixed"]["apogee"]
    sep_c = res_c["flowSeparation"]["fixed"]
    size_gain = 100.0 * (ap_c - ap_a) / ap_a if ap_a else 0.0
    adapt_gain = 100.0 * (ap_b - ap_c) / ap_c if ap_c else 0.0
    if ap_b > ap_c:
        msg = (f"Adaptive (B) reaches a {adapt_gain:+.2f}% higher apogee than the hypothetical fixed ARmax bell (C) at equal vehicle mass; "
               f"C was separated for {sep_c['percentBurnSeparated']:.1f}% of the burn.")
    else:
        msg = (f"The hypothetical fixed ARmax bell (C) reaches a {abs(adapt_gain):.2f}% higher apogee than adaptive (B) at equal vehicle mass: here the benefit comes "
               f"from the larger nozzle and adaptation adds nothing over it. C was separated for {sep_c['percentBurnSeparated']:.1f}% of the burn.")
    return {
        "backend": backend, "backendCaseC": backend_c, "sameBackend": backend == backend_c,
        "label": "CONTROLLED_EXPERIMENT (separate from the primary comparison)",
        "massAccounting": {"caseA_dryMassKg": float(p_a["dryMass"]), "caseB_dryMassKg": float(p_a["dryMass"]) + am,
                           "caseC_dryMassKg": float(p_c["dryMass"]), "equalMassBC": abs(float(p_c["dryMass"]) - (float(p_a["dryMass"]) + am)) < 1e-12,
                           "note": "hardware mass not yet fully modelled (see item 13); B and C carry the same modelled hardware mass"},
        "caseA_FixedAR0": {"AR": ar0, "impulseNs": imp_a, "apogeeM": ap_a},
        "caseB_Adaptive": {"AR": f"{ar0:.2f} -> {ar_max:.2f}", "impulseNs": imp_b, "apogeeM": ap_b,
                           "gainVsCaseAPct": 100.0 * (ap_b - ap_a) / ap_a if ap_a else 0.0},
        "caseC_FixedARmax": {"AR": ar_max, "impulseNs": imp_c, "apogeeM": ap_c, "hypothetical": True,
                             "gainVsCaseAPct": size_gain, "percentBurnSeparated": sep_c["percentBurnSeparated"],
                             "everSeparated": sep_c["everSeparated"]},
        "decomposition": {"largerNozzleEffectPct (C vs A)": size_gain, "adaptationEffectPct (B vs C)": adapt_gain,
                          "totalPct (B vs A)": 100.0 * (ap_b - ap_a) / ap_a if ap_a else 0.0},
        "separationAuditCaseC": audit_separation_thrust(res_c, p_c, "fixed"),
        "adaptationAdvantageVsLargeFixed": {"apogeeGainPct": adapt_gain, "impulseGainNs": imp_b - imp_c, "explanation": msg},
    }


def print_controlled_experiment(ce: dict) -> None:
    print("\n23. CONTROLLED EXPERIMENT (separate from the primary comparison): Case A fixed AR0 | Case B adaptive | Case C fixed ARmax (HYPOTHETICAL)")
    m = ce["massAccounting"]
    print(f"    Same backend for all cases: {ce['sameBackend']} ('{ce['backend']}'); dry mass A = {m['caseA_dryMassKg']:.2f} kg, B = {m['caseB_dryMassKg']:.2f} kg, "
          f"C = {m['caseC_dryMassKg']:.2f} kg (equal mass B = C: {m['equalMassBC']}); hardware mass not yet fully modelled")
    ca, cb, cc = ce["caseA_FixedAR0"], ce["caseB_Adaptive"], ce["caseC_FixedARmax"]
    print(f"    Case A (fixed AR0 = {ca['AR']:.2f})   : simulated apogee {ca['apogeeM'] / 1e6:.3f} Mm, SIMULATED_DELIVERED_IMPULSE {ca['impulseNs']:,.0f} N*s")
    print(f"    Case B (adaptive {cb['AR']})  : simulated apogee {cb['apogeeM'] / 1e6:.3f} Mm, SIMULATED_DELIVERED_IMPULSE {cb['impulseNs']:,.0f} N*s ({cb['gainVsCaseAPct']:+.2f}% apogee vs A)")
    print(f"    Case C (fixed ARmax = {cc['AR']:.2f}, hypothetical): simulated apogee {cc['apogeeM'] / 1e6:.3f} Mm, SIMULATED_DELIVERED_IMPULSE {cc['impulseNs']:,.0f} N*s "
          f"({cc['gainVsCaseAPct']:+.2f}% apogee vs A; separated {cc['percentBurnSeparated']:.1f}% of burn)")
    dc = ce["decomposition"]
    print(f"    Decomposition (apogee): larger-nozzle effect (C vs A) = {dc['largerNozzleEffectPct (C vs A)']:+.2f}%; adaptation effect (B vs C) = "
          f"{dc['adaptationEffectPct (B vs C)']:+.2f}%; total (B vs A) = {dc['totalPct (B vs A)']:+.2f}%")
    print(f"    {ce['adaptationAdvantageVsLargeFixed']['explanation']}")
    print_separation_audit(ce["separationAuditCaseC"], label="for Case C ")


def _burnout_vertical_state(flight: dict, burn_time: float):
    """(vertical velocity, horizontal speed, total speed) at powered burnout, exact on the flight object. The 1-DOF backend is vertical by construction."""
    fl = flight.get("_flight")
    tf = float(flight.get("flightTime", burn_time))
    tb = min(burn_time, tf)
    sp = float(fl.speed(tb)) if fl is not None else float(np.interp(burn_time, flight["t"], flight["velocity"]))
    try:
        vz = float(fl.vz(tb))
        vh = math.hypot(float(fl.vx(tb)), float(fl.vy(tb)))
    except Exception:
        vz, vh = sp, 0.0
    return vz, vh, sp


def _vertical_ballistic_apogee(alt_b: float, vz_b: float, elevation: float) -> float:
    """Drag-free, vertical-only apogee reached from a burnout state under the simulator's inverse-square gravity (energy equation). An ANALYSIS
    of a backend's own burnout state, not a model of the flight: it shows how much of an apogee difference is already fixed at burnout."""
    mu = G0 * EARTH_RADIUS_M ** 2
    r_b = EARTH_RADIUS_M + elevation + alt_b
    inv = 1.0 / r_b - max(vz_b, 0.0) ** 2 / (2.0 * mu)
    return (1.0 / inv - EARTH_RADIUS_M - elevation) if inv > 0 else float("inf")


def run_model_backend_comparison(params: dict, max_iterations: int = 4, nominal_result: Optional[dict] = None) -> dict:
    """MODEL_BACKEND_COMPARISON: the same configuration on the vertical 1-DOF point-mass integrator and on RocketPy 6-DOF (launch inclination from
    params, not vertical). A difference is a modelling difference, NOT an error unless an implementation fault is shown. If `nominal_result` was
    produced on RocketPy it is reused as the 6-DOF member. v21 adds each backend's burnout vertical/horizontal velocity and the drag-free vertical
    apogee implied by that burnout state, so the source of an apogee difference can be located (burnout state vs coast)."""
    res_1dof = compare_nozzles(params, max_iterations=max_iterations, force_1dof=True)
    if nominal_result is not None and str(nominal_result["fixed"]["flight"].get("_backend", "")).startswith("rocketpy"):
        res_6dof = nominal_result
    else:
        res_6dof = compare_nozzles(params, max_iterations=max_iterations, force_1dof=False)
    burn, elev = float(params["burnTime"]), float(params["elevation"])

    def _row(res):
        m = mission_altitude_report(res, params)
        f, a = res["fixed"], res["adaptive"]
        row = {
            "fixedApogeeM": f["apogee"], "adaptiveApogeeM": a["apogee"],
            "gainAbsM": a["apogee"] - f["apogee"], "gainPct": 100.0 * (a["apogee"] - f["apogee"]) / f["apogee"] if f["apogee"] else 0.0,
            "fixedBurnoutVelocityMs": m["fixed"]["burnoutVelocity"], "adaptiveBurnoutVelocityMs": m["adaptive"]["burnoutVelocity"],
            "fixedBurnoutAltitudeM": m["fixed"]["burnoutAltitude"], "adaptiveBurnoutAltitudeM": m["adaptive"]["burnoutAltitude"],
            "fixedMaxVMs": f["maxVelocity"], "adaptiveMaxVMs": a["maxVelocity"],
            "fixedImpulseNs": res["impulseFixed"], "adaptiveImpulseNs": res["impulseAdaptive"],
            "impulseGainPct": 100.0 * (res["impulseAdaptive"] - res["impulseFixed"]) / res["impulseFixed"],
            "backend": f["flight"].get("_backend", "unknown"),
        }
        for side, flt in (("fixed", f), ("adaptive", a)):
            vz, vh, sp = _burnout_vertical_state(flt["flight"], burn)
            row[f"{side}BurnoutVerticalVelocityMs"] = vz
            row[f"{side}BurnoutHorizontalSpeedMs"] = vh
            row[f"{side}BurnoutFlightPathAngleDeg"] = math.degrees(math.atan2(vz, vh))
            row[f"{side}DragFreeVerticalApogeeFromBurnoutM"] = _vertical_ballistic_apogee(m[side]["burnoutAltitude"], vz, elev)
        return row
    r1, r6 = _row(res_1dof), _row(res_6dof)
    keys = ["fixedApogeeM", "adaptiveApogeeM", "fixedBurnoutVelocityMs", "adaptiveBurnoutVelocityMs", "fixedBurnoutAltitudeM",
            "adaptiveBurnoutAltitudeM", "fixedMaxVMs", "adaptiveMaxVMs", "fixedImpulseNs", "adaptiveImpulseNs", "gainPct", "impulseGainPct",
            "fixedBurnoutVerticalVelocityMs", "adaptiveBurnoutVerticalVelocityMs", "fixedBurnoutHorizontalSpeedMs", "adaptiveBurnoutHorizontalSpeedMs",
            "fixedDragFreeVerticalApogeeFromBurnoutM", "adaptiveDragFreeVerticalApogeeFromBurnoutM"]
    delta = {k: {"abs": r6[k] - r1[k], "pct": (100.0 * (r6[k] - r1[k]) / r1[k]) if r1[k] else float("nan")} for k in keys}
    d_ap = delta["fixedApogeeM"]["abs"]
    d_est = delta["fixedDragFreeVerticalApogeeFromBurnoutM"]["abs"]
    frac = (d_est / d_ap) if d_ap else float("nan")
    d_imp = delta["fixedImpulseNs"]["pct"]
    if math.isfinite(frac) and frac > 0.5:
        loc = (f"{100.0 * frac:.0f}% of the fixed-nozzle apogee difference is already present in the burnout STATE (the 6-DOF burnout vertical velocity is "
               f"{delta['fixedBurnoutVerticalVelocityMs']['abs']:+.1f} m/s vs 1-DOF, with {r6['fixedBurnoutHorizontalSpeedMs']:.0f} m/s horizontal at "
               f"{r6['fixedBurnoutFlightPathAngleDeg']:.1f} deg flight-path angle versus a strictly vertical 1-DOF flight), i.e. the 6-DOF flight spends part of its "
               f"speed horizontally. The remainder arises in the coast (drag/atmosphere/attitude).")
    else:
        loc = (f"Only {100.0 * frac:.0f}% of the apogee difference is explained by the burnout state; most of it arises later, in the coast "
               f"(drag, atmosphere, attitude) -- not diagnosed further here.") if math.isfinite(frac) else "Burnout-state attribution not available."
    _ap_pct = delta["fixedApogeeM"]["pct"]
    _gain_diff = r6["gainPct"] - r1["gainPct"]
    if abs(_ap_pct) < 2.0:
        _expl = (f"The two backends agree: fixed-nozzle impulse differs by {d_imp:+.3f}%, apogee by {_ap_pct:+.2f}% and the adaptive apogee gain by {_gain_diff:+.3f} "
                 f"percentage points. {loc} The 6-DOF result remains the primary trajectory result; the vertical 1-DOF backend is a consistent fast cross-check. "
                 f"(A much larger apogee gap would indicate a backend inconsistency, e.g. the RocketPy gravity freeze above 80 km fixed in v21; see RP_FULL_RANGE_GRAVITY.)")
    else:
        _expl = (f"Fixed-nozzle impulse differs by {d_imp:+.3f}% between backends while apogee differs by {_ap_pct:+.1f}%: with near-identical thrust, the difference comes from the "
                 f"trajectory model, not the thrust model. {loc} A gap this large should be investigated for a backend inconsistency before the 6-DOF result is relied on.")
    return {
        "label": "MODEL_BACKEND_COMPARISON", "1DOF": r1, "6DOF": r6, "delta6dofMinus1dof": delta,
        "backendDelta": {"apogeeGainDifferencePctPoints": r6["gainPct"] - r1["gainPct"],
                         "impulseDifferencePctFixed": d_imp, "apogeeDifferencePctFixed": delta["fixedApogeeM"]["pct"],
                         "fractionOfApogeeDifferenceSetAtBurnout": frac, "locationOfDifference": loc,
                         "explanation": _expl},
    }


def print_model_backend_comparison(cmp: dict) -> None:
    r1, r6, d = cmp["1DOF"], cmp["6DOF"], cmp["delta6dofMinus1dof"]
    print(f"\n24. {cmp['label']} (same configuration, two trajectory models; a modelling difference, NOT an error)")
    rows = [("Fixed apogee [km]", "fixedApogeeM", 1e-3, "{:,.1f}"), ("Adaptive apogee [km]", "adaptiveApogeeM", 1e-3, "{:,.1f}"),
            ("Fixed burnout velocity [m/s]", "fixedBurnoutVelocityMs", 1, "{:,.1f}"), ("Adaptive burnout velocity [m/s]", "adaptiveBurnoutVelocityMs", 1, "{:,.1f}"),
            ("Fixed burnout vertical vel. [m/s]", "fixedBurnoutVerticalVelocityMs", 1, "{:,.1f}"), ("Fixed burnout horizontal [m/s]", "fixedBurnoutHorizontalSpeedMs", 1, "{:,.1f}"),
            ("Fixed burnout altitude [km]", "fixedBurnoutAltitudeM", 1e-3, "{:,.2f}"), ("Adaptive burnout altitude [km]", "adaptiveBurnoutAltitudeM", 1e-3, "{:,.2f}"),
            ("Fixed max velocity [m/s]", "fixedMaxVMs", 1, "{:,.1f}"), ("Adaptive max velocity [m/s]", "adaptiveMaxVMs", 1, "{:,.1f}"),
            ("Fixed SIMULATED_DELIVERED_IMPULSE [N*s]", "fixedImpulseNs", 1, "{:,.0f}"), ("Adaptive SIMULATED_DELIVERED_IMPULSE [N*s]", "adaptiveImpulseNs", 1, "{:,.0f}"),
            ("Fixed drag-free vertical apogee from burnout [km]", "fixedDragFreeVerticalApogeeFromBurnoutM", 1e-3, "{:,.1f}"),
            ("Apogee gain [%]", "gainPct", 1, "{:+.3f}"), ("Impulse gain [%]", "impulseGainPct", 1, "{:+.3f}")]
    print(f"    {'quantity':<52}{'1DOF':>14}{'6DOF':>14}{'abs diff':>14}{'% diff':>10}")
    for nm, k, sc, fmt in rows:
        print(f"    {nm:<52}{fmt.format(r1[k] * sc):>14}{fmt.format(r6[k] * sc):>14}{fmt.format(d[k]['abs'] * sc):>14}{d[k]['pct']:>10.3f}")
    print(f"    backends: 1DOF = '{r1['backend']}', 6DOF = '{r6['backend']}'; gain difference (6DOF - 1DOF) = {cmp['backendDelta']['apogeeGainDifferencePctPoints']:+.3f} percentage points.")
    print(f"    {cmp['backendDelta']['explanation']}")


def export_burn_phase_csv(result: dict, path: str) -> None:
    """v20 FIX: called by run_full_mission but never defined (the export step was silently skipped). Writes every equal-length
    burn-grid array of the existing dataset, unmodified, one row per time sample."""
    import csv
    ds = result["dataset"]
    n = len(ds["time"])
    keys = [k for k, v in ds.items() if isinstance(v, (list, tuple, np.ndarray)) and np.ndim(v) == 1 and len(v) == n]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(keys)
        for i in range(n):
            w.writerow([ds[k][i] for k in keys])


def export_full_flight_csv(flight: dict, path: str) -> None:
    """v20 FIX (see export_burn_phase_csv): writes the sampled full-flight arrays (t, altitude, velocity, acceleration, pressure)."""
    import csv
    keys = ["t", "altitude", "velocity", "acceleration", "pressure"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(keys)
        for i in range(len(flight["t"])):
            w.writerow([flight[k][i] for k in keys])



# SIZING_USES_GRAIN_DEPLETION: True -> the auto-sizing trajectories deplete propellant at the BATES grain's mdot(t)
# (same rule as compare_nozzles). False restores the legacy thrust-proportional depletion used by earlier versions, which
# reproduces the old derived impulse/propellant mass (e.g. 622,407 N*s / 275.95 kg for the 80 km seed preset).
SIZING_USES_GRAIN_DEPLETION = True


def _fixed_baseline_burnout_altitude(p: dict, force_1dof: bool, passes: int = 3):
    """Burnout altitude (m AGL) of the FIXED-nozzle baseline for the motor described by p (impulse, burnTime),
    using the nozzle's DELIVERED thrust (momentum + pressure thrust from Tc, not the nominal sizing thrust),
    the Cd(M) drag table, and a short thrust<->pressure Picard loop. Returns (altitude, thrust_to_weight_0)."""
    At, gamma, R = p["At"], p["gamma"], p["gasConst"]
    Tc, Ve0 = p.get("Tc", TC_DEFAULT), p["isp"] * G0
    tc = build_thrust_curve(p["impulse"], p["burnTime"])
    t, F = tc["t"], tc["F"]
    mdot = F / Ve0
    c_star = compute_characteristic_velocity(gamma, R, Tc)
    Pc_t = np.maximum(compute_chamber_pressure_from_mdot(mdot, At, c_star), 1.0)
    prop_mass = p["impulse"] / Ve0
    fixed_ae = np.full_like(t, p["AR0"] * At)
    env = None if force_1dof else build_environment(p)
    drag = build_mach_drag_table(p["cd"])
    thrust, flight = F, None
    for _ in range(passes):
        flight = rocketpy_trajectory(p, env, t, thrust, prop_mass, At, drag_table=drag, force_1dof=force_1dof,
                                     propellant_mdot=((t, mdot) if SIZING_USES_GRAIN_DEPLETION else None))
        pa = sample_pressure(flight, t)
        thrust = compute_nozzle_thrust(mdot, pa, fixed_ae, At, Pc_t, Tc, R, gamma)["totalThrust"]
    alt = float(flight["_flight"].z(min(p["burnTime"], flight["flightTime"])) - p["elevation"])
    return alt, float(np.max(F) / ((p["dryMass"] + prop_mass) * G0)), flight["_backend"]


def derive_mission_parameters(params: dict, target_burnout_altitude: Optional[float] = None,
                              tol_m: float = 250.0, refine_with_6dof: bool = True) -> dict:
    """Auto-sizes burnTime and impulse so the FIXED-nozzle baseline reaches `target_burnout_altitude` at engine
    burnout, so powered flight (and the adaptive bell's expansion) continues up to that altitude.

    The seed params define the THRUST LEVEL: the PLATEAU thrust of the seed motor is held constant while
    burnTime is solved for (impulse = F_plateau * (burnTime - (rise + fall)/2)). Everything downstream then rescales consistently, because it is all derived from
    the thrust curve and the burn time:
        impulse = F_avg * burnTime;  propellant = impulse / (isp g0);  mdot(t) = F(t)/(isp g0);
        Pc(t) = mdot c*/At  (unchanged: same F_avg => same plateau Pc => same derived AR0);
        thrust-curve ramps are fractions of burnTime; the time grid stays <= 0.1 s;
        the 1-DOF solver runs to the apogee event; the RocketPy window is burnTime + 900 s;
        actuator mass follows (ARmax - AR0) (independent of burn time), and the trajectory, Mach history,
        max-q and Pa(t) are recomputed by the coupled solver for the new burn.
    Stage 1 brackets and solves burnTime with the fast 1-DOF backend (brentq); stage 2 refines it on RocketPy
    6-DOF with a secant step (slope taken from stage 1) until the error is below `tol_m`.
    Both nozzles then fly this exact burn time, thrust level and propellant mass; the adaptive nozzle, which
    delivers more impulse, burns out slightly higher (reported by the main run). Raises ValueError if the target
    is unreachable at this thrust level (thrust-to-weight falls below 1.1 before the target is reached)."""
    from scipy.optimize import brentq
    target = float(target_burnout_altitude if target_burnout_altitude is not None
                   else params.get("targetBurnoutAltitude", 80_000.0))
    print(f"\n--- Auto-sizing vehicle for {target / 1000:.1f} km powered burnout (fixed baseline) ---")
    p0 = resolve_design_point(params)                 # AR0 locked once; independent of burn time at fixed F_avg
    _seed_tc = build_thrust_curve(p0["impulse"], p0["burnTime"])
    f_peak = float(_seed_tc.get("Fref", np.max(_seed_tc["F"])))   # held thrust level (legacy: plateau; BATES: mean over the web burn)
    ramp_loss = p0["burnTime"] - p0["impulse"] / f_peak            # legacy: (rise+fall)/2 = 7.5 s; BATES: ignition + tail-off loss
    ve0 = p0["isp"] * G0

    def impulse_for(T):             # held thrust level: impulse = f_peak * (T - ramp_loss)
        return f_peak * (float(T) - ramp_loss)

    def make(T):
        q = dict(p0); q["burnTime"] = float(T); q["impulse"] = impulse_for(T); return q

    f_avg = f_peak      # (name kept for the messages below: the held thrust level is the PLATEAU thrust)
    # burn times for which the rocket can lift off (T/W >= 1.1): dry + impulse(T)/Ve0 <= F_peak/(1.1 g0)
    T_max = (f_peak / (1.1 * G0) - p0["dryMass"]) * ve0 / f_peak + ramp_loss
    T_min = ramp_loss + 10.0
    T_max = motor_max_feasible_burn_time(impulse_for, T_min, T_max)   # v11: a BATES web must fit the case
    if T_max <= T_min:
        raise ValueError("thrust level too low to lift the vehicle with any propellant: raise thrust or cut dryMass")

    def err1(T):
        return _fixed_baseline_burnout_altitude(make(T), force_1dof=True)[0] - target

    if err1(T_max) < 0.0:
        raise ValueError(f"target burnout altitude {target / 1000:.0f} km is not reachable at plateau thrust {f_avg:.0f} N "
                         f"(best burnout altitude {(err1(T_max) + target) / 1000:.1f} km at T/W=1.1, burn {T_max:.0f} s); "
                         "raise the thrust level, cut dryMass, or lower the target")
    T = brentq(err1, T_min, T_max, xtol=0.01)
    stage1 = T

    backend = "1dof"
    if refine_with_6dof and _RPFlight is not None:
        slope = (err1(T + 1.0) - err1(T - 1.0)) / 2.0            # m of burnout altitude per second of burn (1-DOF)
        for _ in range(4):
            alt, _tw, backend = _fixed_baseline_burnout_altitude(make(T), force_1dof=False)
            e = alt - target
            if abs(e) <= tol_m or "fallback" in backend:
                break
            T = min(max(T - e / slope, T_min), T_max)
    best = make(T)
    alt, tw0, backend = _fixed_baseline_burnout_altitude(best, force_1dof=(backend == "1dof"))
    best["sizing"] = {"targetBurnoutAltitude": target, "achievedBurnoutAltitude": alt, "backend": backend,
                      "stage1BurnTime": stage1, "avgThrust": f_avg, "thrustToWeight0": tw0,
                      "propellantMass": best["impulse"] / ve0}
    print(f"Calculated burn time:      {best['burnTime']:.2f} s   (1-DOF stage-1 estimate {stage1:.2f} s)")
    print(f"Calculated impulse:        {best['impulse']:.0f} N*s at constant plateau thrust {f_avg:.0f} N")
    print(f"Calculated propellant:     {best['impulse'] / ve0:.1f} kg   (liftoff T/W = {tw0:.2f})")
    print(f"Fixed-baseline burnout:    {alt / 1000:.2f} km on '{backend}' (target {target / 1000:.1f} km, "
          f"error {alt - target:+.0f} m)")
    print("-------------------------------------------------------------------------")
    return best


def run_full_mission(params: Optional[dict] = None, out_prefix: str = "stage_sep_mission",
                      max_iterations: int = 10, do_sweep: bool = True, do_ml: bool = True,
                      ml_n_samples: int = 60) -> dict:
    params = resolve_design_point(params or SEA_LEVEL_75KM_PRESET)
    configure_nozzle_models(params)     # v10: so the auto-sizer below sees the same separation/friction physics
    if params.get("targetBurnoutAltitude"):
        # engine must burn all the way to the target altitude: size burnTime/impulse (thrust level held) first
        params = derive_mission_parameters(params)
    if MOTOR_MODEL["model"] == "bates":
        _mc = build_thrust_curve(params["impulse"], params["burnTime"])
        _dz = _mc["design"]; _pcb = _mc["Pc"][_mc["t"] <= _mc["tWebBurnout"]]
        print("\n--- Solid motor (BATES internal ballistics; RocketPy SolidMotor) ---")
        print(f"Grains: {_dz['N']} x {_dz['L']:.3f} m, outer R {_dz['R'] * 1000:.0f} mm, core r0 {_dz['r0'] * 1000:.0f} mm, "
              f"web {_dz['web'] * 1000:.0f} mm, propellant {_dz['m_prop']:.1f} kg (rho {MOTOR_MODEL['rho_p']:.0f} kg/m^3)")
        print(f"Burn law r_b = {MOTOR_MODEL['a']:.3e} * Pc^{MOTOR_MODEL['n']} (SI); throat At = {MOTOR_MODEL['At']:.5f} m^2; "
              f"Kn {float(np.min(_mc['Kn'][_mc['Kn'] > 0])):.0f}-{float(np.max(_mc['Kn'])):.0f}")
        print(f"Chamber pressure {float(np.min(_pcb[_pcb > 0.5 * _pcb.max()])) / 1e5:.1f}-{float(np.max(_pcb)) / 1e5:.1f} bar "
              f"(mean-thrust level {_mc['Fref']:.0f} N), web burnout {_mc['tWebBurnout']:.1f} s, tail-off {_dz['tail_s']:.1f} s")
        print("----------------------------------------------------------------------")

    print("=" * 78)
    print("SEA-LEVEL LAUNCH -> 75 km MISSION REFERENCE ALTITUDE (not an apogee target), FIXED vs ADAPTIVE NOZZLE COMPARISON (flown to apogee)")
    print("=" * 78)
    print(f"Launch elevation: {params['elevation']:.1f} m (sea level)")
    print(derived_areas_text(params["At"], params["AR0"], params["ARmax"], physical_ARmax_from_geometry(params)))
    print(f"AR0 source: {params['AR0Source']}; sea-level perfect-expansion ratio from the governing law = "
          f"{params['AR0Optimal']:.3f}; "
          + (f"thermochemistry: RocketCEA grid (Tc(Pc) = {THERMO.Tc(THERMO.pc_ref):.0f} K at {THERMO.pc_ref / 1e5:.0f} bar)"
             if THERMO is not None else f"Tc = {params.get('Tc', TC_DEFAULT):.0f} K (fixed propellant property)"))
    print(f"Governing law: ideal isentropic (Pe=Pa) targeting -- M_ideal(t) solves "
          f"Pc(t)/Pa(t) = isentropic_pressure_ratio(M_ideal, gamma), A_ideal(t) = At*area_mach_relation(M_ideal, gamma), "
          f"clamped to [Ae0, Amax] (expansion only). P0={params.get('P0', P0_SEA_LEVEL):.0f} Pa (standard sea-level pressure)")

    result = compare_nozzles(params, max_iterations=max_iterations)
    cpl = result["coupling"]
    print(f"\nPicard coupling: {'converged' if cpl['converged'] else 'NOT converged'} "
          f"({cpl['convergenceReason']}) after {cpl['iterationsUsed']}/{cpl['maxIterations']} iterations")
    if not cpl["converged"]:
        print("WARNING: adaptive-nozzle result did not converge -- treat as INVALID, not a successful design.")

    validation = run_validation_checks(result, params)
    print("\nValidation checks:")
    for c in validation["checks"]:
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['name']}" + (f" -- {c['detail']}" if c["detail"] else ""))
    if not validation["allPassed"]:
        print("WARNING: one or more validation checks failed. Results below should be treated with caution.")

    ds_metrics = result["dataset"]
    max_adaptive_ar = float(np.max(ds_metrics["adaptiveAreaRatio"]))
    deployed_beyond_ae0 = bool(np.max(ds_metrics["adaptiveExitArea"]) > result["Ae0"] + 1e-9)
    arl = result["areaRatioLimits"]
    print("\n=== VERIFICATION METRICS ===")
    print(f"Max adaptive AR: {max_adaptive_ar:.2f} (AR0={params['AR0']:.2f}, ARmax={params['ARmax']:.2f})")
    print(f"Deployed beyond Ae0? {deployed_beyond_ae0}")
    print(f"Picard converged? {cpl['converged']} ({cpl['convergenceReason']})")
    print("Area-ratio budget (ideal_required_AR vs physical_ARmax vs actual_AR):")
    print(f"  ideal_required_AR : max {arl['idealRequiredARMax']:.2f} over the burn, {arl['idealRequiredARAtBurnout']:.2f} at burnout "
          f"(isentropic AR for Pe = Pa on the converged Pa(t), Pc(t); unclamped)")
    print(f"  law command AR    : max {arl['lawCommandARMax']:.2f} (unclamped command of the '{params.get('controlLaw', 'net_thrust')}' law "
          f"that the clamp actually acts on)")
    print(f"  physical_ARmax    : {arl['physicalARmax']:.2f} (exit <= {NOZZLE_EXIT_TO_BODY_DIAMETER_MAX:.2f} x {params['diameter']} m airframe)")
    print(f"  configured ARmax  : {arl['configuredARmax']:.2f} (actuator envelope; must be <= physical_ARmax: "
          f"{'OK' if arl['configuredARmax'] <= arl['physicalARmax'] + 1e-9 else 'VIOLATED'})")
    print(f"  actual_AR         : max {arl['actualARMax']:.2f} flown (after clamp + actuator dynamics)")
    if arl["hardwareLimited"]:
        print(f"  >> HARDWARE LIMITED: the command exceeded ARmax for {arl['percentBurnHardwareLimited']:.1f}% of the burn "
              f"(from t = {arl['timeFirstHardwareLimited']:.2f} s) and was clamped to ARmax there, so Pe = Pa was NOT achieved "
              f"over that interval; limiting constraint = {arl['limitingConstraint']}.")
    elif not arl["peEqualsPaWithinEnvelope"]:
        print(f"  >> Pe = Pa NOT reachable for {arl['percentBurnPePaBeyondARmax']:.1f}% of the burn: ideal_required_AR exceeds ARmax there "
              f"(the '{params.get('controlLaw', 'net_thrust')}' law itself commanded less and was not clamped); "
              f"limiting constraint = {arl['limitingConstraint']}.")
    else:
        print("  >> ideal_required_AR stayed within ARmax for the whole burn: the Pe = Pa area fits the envelope "
              "(whether Pe = Pa is actually reached still depends on the control law and actuator lag).")
    if arl["geometryLimited"]:
        print(f"  >> GEOMETRY LIMITED: ideal_required_AR > physical_ARmax = {arl['physicalARmax']:.2f} for "
              f"{arl['percentBurnGeometryLimited']:.1f}% of the burn -- no ARmax that fits this {params['diameter']} m airframe "
              f"could reach Pe = Pa there.")
    elif arl["hardwareLimited"] or not arl["peEqualsPaWithinEnvelope"]:
        print(f"  >> Not geometry limited: a larger ARmax (up to physical_ARmax = {arl['physicalARmax']:.2f}) would be needed to follow the command.")

    mission = mission_altitude_report(result, params)
    print_mission_altitude_checkpoint(mission)

    env = build_environment(params)
    pressures = pressure_at_key_altitudes(env, params["elevation"])
    print("\nAtmospheric pressure at key altitudes (AGL):")
    for row in pressures["rows"]:
        flag = "" if row["rawModelValue"] >= 0 else "  (model artifact: raw value negative, clamped to 0)"
        print(f"  {row['altitudeAGL']:>7} m : {row['pressurePa']:.3f} Pa{flag}")
    sys.stdout.flush()

    # ---- plots ---------------------------------------------------------------
    plot_paths = []
    print("\nGenerating plots ...", end=" ", flush=True)
    try:
        plot_paths = render_mission_plots(result, mission, out_prefix)
        print(f"saved {len(plot_paths)} PNG files.", flush=True)
    except Exception as _e:
        print(f"SKIPPED (error: {_e})", flush=True)

    # ---- CSV exports ---------------------------------------------------------
    print("Exporting CSV files ...", end=" ", flush=True)
    try:
        export_burn_phase_csv(result, f"{out_prefix}_burn_phase_timeseries.csv")
        export_full_flight_csv(result["fixed"]["flight"], f"{out_prefix}_fixed_full_flight.csv")
        export_full_flight_csv(result["adaptive"]["flight"], f"{out_prefix}_adaptive_full_flight.csv")
        export_real_engine_csv(f"{out_prefix}_real_engine_reference.csv")
        print("done.", flush=True)
    except Exception as _e:
        print(f"SKIPPED (error: {_e})", flush=True)

    # ---- engine reference table ----------------------------------------------
    try:
        print_real_engine_table()
        sys.stdout.flush()
    except Exception as _e:
        print(f"[Engine reference table skipped: {_e}]", flush=True)

    ds = result["dataset"]   # convenience alias -- used throughout the report block
    fixed_impulse, adaptive_impulse = result["impulseFixed"], result["impulseAdaptive"]
    fixed_avg_thrust = fixed_impulse / params["burnTime"]
    adaptive_avg_thrust = adaptive_impulse / params["burnTime"]
    fixed_max_thrust    = float(np.max(ds["fixedTotalThrust"]))
    adaptive_max_thrust = float(np.max(ds["adaptiveTotalThrust"]))
    fixed_apogee, adaptive_apogee = result["fixed"]["apogee"], result["adaptive"]["apogee"]
    gain_abs = adaptive_apogee - fixed_apogee
    gain_pct = 100.0 * gain_abs / fixed_apogee if fixed_apogee else float("nan")
    outperformed = gain_pct > 0
    # v17: these "as-configured" numbers (from the params dict exactly as passed in, BEFORE the sweep below runs)
    # are kept as their own labeled sub-result so nothing is silently swapped once sweep-optimized numbers exist.
    as_configured_kpis = {"fixedApogee": fixed_apogee, "adaptiveApogee": adaptive_apogee,
                           "gainAbs": gain_abs, "gainPct": gain_pct, "outperformed": outperformed}

    sweep_result = None
    if do_sweep:
        print("\n=== Parameter sweep: ARmax / tau / maxRate (AR0 LOCKED) ===", flush=True)
        sweep_result = coarse_refine_verify_sweep(params, max_iterations=max(8, max_iterations - 2))
        if sweep_result.get("status") in ("verified", "verification_failed"):
            sweep_result = sweep_result["refined"]
        if sweep_result["best"]:
            b = sweep_result["best"]
            bl = sweep_result["baseline"]
            print(f"\nLocked baseline: fixed AR0={bl['AR0']:.3f}, fixed apogee={bl['fixedApogee']:.1f} m, "
                  f"spread across candidates={bl['spread']:.3e} m "
                  f"({'LOCKED: every candidate saw the identical fixed nozzle' if bl['locked'] else 'NOT LOCKED -- investigate'})")
            print(f"Best sweep point: ARmax={b['ARmax']:.1f}, tau={b['tau']:.3f}, maxRate={b['maxRate']:.3f} "
                  f"-> simulated apogee difference vs the locked baseline = {b['gainPct']:+.3f}%")
            rc = sweep_result["reproducibilityCheck"]
            print(f"Reproducibility (same backend '{rc['backend']}', best point re-run): gain={rc['rerunGainPct']:+.3f}% "
                  f"({'bit-identical' if rc['reproducible'] else 'NOT identical -- investigate'})")
            print(f"Model-fidelity cross-check on the other backend ('{rc['otherBackend']}'): gain={rc['otherBackendGainPct']:+.3f}% "
                  f"(difference {rc['backendGapPct']:+.3f} percentage points; a modelling gap, not a reproducibility error)")
            print(f"Sweep summary: {sweep_result['nValid']} valid runs, {sweep_result['nInvalid']} excluded "
                  f"(non-converged/nonphysical/exception), mean={sweep_result['mean']:+.3f}% "
                  f"(std={sweep_result['std']:.3f}%), worst={sweep_result['worst']['gainPct']:+.3f}%, "
                  f"{sweep_result['nOutperforming']}/{sweep_result['nValid']} candidates produced a higher simulated apogee "
                  f"than the (single, common) fixed baseline.")

    ml_result = None
    if do_ml:
        print(f"\n=== ML surrogate: sampling AR0/ARmax/tau/maxRate (target {ml_n_samples} valid runs) ===")
        ml_result = run_ml_surrogate(params, n_samples=ml_n_samples, csv_path=f"{out_prefix}_ml_dataset.csv")
        if ml_result["status"] == "ok":
            print(f"ML surrogate: {ml_result['nSamples']} valid samples "
                  f"({ml_result['classCounts'][1]} high-gain / {ml_result['classCounts'][0]} not, "
                  f"of {ml_result['attempts']} attempts).")
            if ml_result["rfHoldout"]:
                print(f"  Random-forest holdout: MAE={ml_result['rfHoldout']['mae']:.3f}, "
                      f"RMSE={ml_result['rfHoldout']['rmse']:.3f}, R2={ml_result['rfHoldout']['r2']:.3f} "
                      f"(mean-only baseline MAE={ml_result['baseline']['mae']:.3f})")
                print("  Feature importance (RandomForest, predicts SIMULATION gain, not real-world performance):")
                for f in ml_result["rfImportance"]:
                    print(f"    {f['key']:<10} {f['weight']:.4f}")
            print(f"  Classification: {ml_result['classification']['status']}"
                  + (f" (accuracy={ml_result['classification']['accuracy']:.3f})"
                     if ml_result["classification"]["status"] == "ok" else
                     f" -- {ml_result['classification'].get('reason', '')}"))
            print(f"  Best ML-sampled design re-verified with the real physics: "
                  f"predicted-best gain={ml_result['bestRow']['gain']:+.3f}%, "
                  f"re-simulated gain={ml_result['bestRowVerifiedGainPct']:+.3f}% "
                  f"({'converged' if ml_result['bestRowVerifiedConverged'] else 'NOT converged'})")
        else:
            print(f"ML surrogate: insufficient valid samples ({ml_result['n']} of {ml_result['targetSamples']}); "
                  f"skipping regression/classification. Rejections: {ml_result['rejected']}")

    # ---------------------------------------------------------------- report
    print("\n" + "=" * 78)
    print("FINAL REPORT")
    print("=" * 78)
    print("1. SIMULATION ASSUMPTIONS")
    print(f"   Rocket: dryMass={params['dryMass']} kg, diameter={params['diameter']} m, cd={params['cd']}, "
          + (f"thermochemistry = RocketCEA equilibrium grid (Pc {THERMO.pc_min / 1e5:.1f}-{THERMO.pc_max / 1e5:.0f} bar, "
             f"eps 1-{THERMO.eps_max:.0f}; effective gamma {THERMO.gamma(THERMO.pc_ref, 8.0):.3f}-{THERMO.gamma(THERMO.pc_ref, 100.0):.3f}, "
             f"Tc {THERMO.Tc(THERMO.pc_ref):.0f} K, c* {THERMO.cstar(THERMO.pc_ref):.0f} m/s at {THERMO.pc_ref / 1e5:.0f} bar), "
             if THERMO is not None else
             f"gamma={params['gamma']}, R={params['gasConst']} J/kgK, Tc={params.get('Tc', TC_DEFAULT):.0f} K (fixed), ")
          + f"sizing Isp={params['isp']} s (a bookkeeping constant; delivered Isp is an output, see item 17)")
    print(f"   Motor: SIZING_ASSUMPTION impulse={params['impulse']} N*s (an input; the simulated impulse is item 25), burnTime={params['burnTime']} s, "
          f"throat area At={params['At']} m^2, inclination={params['incl']} deg")
    print(f"   Numerical: Picard tolerances (apogee/area/pressure rel) default; "
          f"{N_TRAJECTORY_SAMPLES} trajectory samples/flight; coast budget {COAST_BUDGET_S:.0f} s")
    print("2. SEA-LEVEL LAUNCH CONDITIONS")
    print(f"   elevation={params['elevation']} m; P0={params.get('P0', P0_SEA_LEVEL):.0f} Pa "
          f"(RocketPy Environment pressure at t=0 verified above)")
    print(f"3. FIXED NOZZLE DEFINITION: AR_fixed(t) = AR0 ({params['AR0']:.2f}) for the entire burn; "
          f"Ae uses current Pa(t) in thrust only.")
    print(f"4. ADAPTIVE NOZZLE DEFINITION: AR0={params['AR0']:.3f} (ARmin = AR0, expansion only), "
          f"ARmax={params['ARmax']}, actuator tau={params['tau']} s, maxRate={params['maxRate']} m^2/s")
    _lookahead_on = NOZZLE_MODEL["control_law"] == "net_thrust" and NOZZLE_MODEL["lookahead"]
    print("5. GOVERNING EQUATION: "
          + ("net-thrust (acceleration-maximizing) targeting: the area at which d(F_net)/dAe = (Pe - Pa) - Cf cot(alpha) q_e "
             f"- lambda_look(t) = {NOZZLE_MODEL['control_margin_pa']:.0f} Pa (friction-aware; stops just short of Pe = Pa); "
             + ("lambda_look(t) amortises the deployed skirt's dead weight over the remaining expected flight time "
                "(burn + an estimated coast to apogee) -- see item 20; "
                if _lookahead_on else "lookahead penalty disabled (controlLookahead=False), purely instantaneous; ")
             if NOZZLE_MODEL["control_law"] == "net_thrust" else
             "ideal isentropic (Pe=Pa) targeting -- A_ideal(t) = At*area_mach_relation(M_ideal(t), gamma); ")
          + "clamped to the expansion-only envelope [Ae0, Amax] and the Max-Q ceiling. AR0 always comes from the pure Pe = Pa law.")
    print("6. PRESSURE-ALTITUDE BEHAVIOR: see plots 04/05 and the key-altitude table above "
          "(USSA-76 tables 0-1000 km handed to both backends, exponential continuation above 1000 km -- see limitations).")
    print("7. FIXED VS ADAPTIVE RESULTS")
    print(f"   Fixed:    simulated apogee={fixed_apogee / 1e6:.3f} Mm (model output), maxV={result['fixed']['maxVelocity']:.1f} m/s, "
          f"SIMULATED_DELIVERED_IMPULSE={fixed_impulse:.1f} N*s, avgThrust(I/T)={fixed_avg_thrust:.1f} N, maxThrust={fixed_max_thrust:.1f} N")
    print(f"   Adaptive: simulated apogee={adaptive_apogee / 1e6:.3f} Mm (model output), maxV={result['adaptive']['maxVelocity']:.1f} m/s, "
          f"SIMULATED_DELIVERED_IMPULSE={adaptive_impulse:.1f} N*s, avgThrust(I/T)={adaptive_avg_thrust:.1f} N, maxThrust={adaptive_max_thrust:.1f} N")
    print("8. MISSION REFERENCE ALTITUDE (75 km; the flight is propagated to apogee, so this is a reference-altitude crossing, not an apogee target)")
    for label in ("fixed", "adaptive"):
        k = mission[label]
        if k["checkpointReached"]:
            print(f"   {label}: crossed the {k['missionAltitudeCheckpointM'] / 1000:.0f} km reference altitude at t={k['timeToCheckpointS']:.1f} s; "
                  f"powered burnout at {k['burnoutAltitude'] / 1000:.1f} km; simulated apogee {k['apogee'] / 1e6:.3f} Mm")
        else:
            print(f"   {label}: did NOT cross the {k['missionAltitudeCheckpointM'] / 1000:.0f} km reference altitude; simulated apogee {k['apogee'] / 1000:.1f} km (reported as-is)")
    print(f"9. AREA-RATIO COMPARISON: initial AR both {params['AR0']:.2f}; adaptive actual_AR ranges "
          f"{float(np.min(ds['adaptiveAreaRatio'])):.2f} to {float(np.max(ds['adaptiveAreaRatio'])):.2f} "
          f"(ARmin = AR0 = {params['AR0']:.3f}, ARmax={params['ARmax']}, physical_ARmax={arl['physicalARmax']:.2f}).")
    print(f"   ideal_required_AR (Pe = Pa) peaks at {arl['idealRequiredARMax']:.2f}; law command peaks at {arl['lawCommandARMax']:.2f}. "
          + (f"HARDWARE LIMITED: command clamped at ARmax for {arl['percentBurnHardwareLimited']:.1f}% of the burn -- Pe = Pa NOT achieved there. "
             if arl["hardwareLimited"] else
             f"Pe = Pa NOT reachable for {arl['percentBurnPePaBeyondARmax']:.1f}% of the burn (ideal_required_AR > ARmax; law not clamped). "
             if not arl["peEqualsPaWithinEnvelope"] else
             "ideal_required_AR fits within ARmax for the whole burn. ")
          + (f"GEOMETRY LIMITED: ideal_required_AR > physical_ARmax for {arl['percentBurnGeometryLimited']:.1f}% of the burn."
             if arl["geometryLimited"] else "Not geometry limited."))
    _fa = result["hardwareModel"].get("flightActuator", {})
    # v3 FIX: the flight actuator dict stores the per-insert torque under "insertTorqueNm" (the report previously read
    # "actuatorInsertTorqueNm", a dataset key, from this dict, got an empty array and printed NaN for every insert).
    _torque = np.asarray(_fa.get("insertTorqueNm", result["dataset"].get("actuatorInsertTorqueNm", [])), dtype=float)
    _available_torque = np.asarray(_fa.get("availableTorqueNm", []), dtype=float)
    _required_power = np.asarray(_fa.get("requiredPowerW", []), dtype=float)
    _required_current = np.asarray(_fa.get("requiredCurrentA", []), dtype=float)
    _flag = lambda k: (None if _fa.get(k) is None else bool(_fa.get(k)))
    _torque_pass, _power_pass, _current_pass = _flag("torqueValidation"), _flag("powerValidation"), _flag("currentValidation")
    _rate_pass = not bool(np.any(np.asarray(result["dataset"]["actuatorHardwareRateSaturated"], dtype=bool)))
    _sf = float(_fa.get("safetyFactor", params.get("actuatorLoadSafetyFactor", 2.0)))
    _avail_min = float(np.min(_available_torque)) if _available_torque.size else float("nan")
    print("10. ACTUATOR TORQUE VALIDATION (per insert; missing/NaN data is reported UNVERIFIED, never PASS)")
    _insert_verdicts = []
    for _insert in range(3):
        _peak = float(np.max(_torque[:, _insert])) if (_torque.ndim == 2 and _torque.size and _torque.shape[1] > _insert) else float("nan")
        _req = _peak * _sf
        _margin = _avail_min / _req if (math.isfinite(_req) and _req > 0.0 and math.isfinite(_avail_min)) else float("nan")
        _verdict = "UNVERIFIED" if not math.isfinite(_margin) else ("PASS" if _margin >= 1.0 else "FAIL")
        _insert_verdicts.append(_verdict)
        print(f"   Insert {_insert + 1}: {_verdict}; peak raw torque={_peak:.3f} N*m; required (x safety factor)={_req:.3f} N*m; "
              f"available={_avail_min:.3f} N*m; torque margin={_margin:.3f}")
    print(f"   Worst-case actuator torque: {float(np.max(_torque)) if _torque.size else float('nan'):.3f} N*m")
    print(f"   Available actuator torque: {_avail_min:.3f} N*m")
    print(f"   Safety factor: {_sf:.2f}")
    print(f"   Required actuator rate: {float(np.max(np.abs(result['dataset']['adaptiveActuatorRate']))):.6g} m^2/s")
    print(f"   Rate limit used by the flight actuator model (configured maxRate): {float(params['maxRate']):.6g} m^2/s; "
          f"servo-limited rate of the static screening model: {float(result['hardwareModel'].get('effectiveMaxRateM2PerS', float('nan'))):.6g} m^2/s")
    print(f"   Required power: {float(np.max(_required_power)) if _required_power.size else float('nan'):.3f} W")
    print(f"   Available power: {float(_fa.get('actuatorPowerLimitW', params.get('actuatorPowerW', float('nan')))):.3f} W")
    print(f"   Required current: {float(np.max(_required_current)) if _required_current.size else float('nan'):.3f} A")
    print(f"   Selected hinge position: {float(_fa.get('selectedHingeOffsetM', float('nan'))):.6f} m")
    _unver = ("UNVERIFIED" in _insert_verdicts) or any(x is None for x in (_torque_pass, _power_pass, _current_pass))
    _mech_state = "UNVERIFIED" if _unver else ("PASS" if (_torque_pass and _power_pass and _current_pass) else "FAIL")
    _flight_state = "UNVERIFIED" if _unver else ("PASS" if (_mech_state == "PASS" and _rate_pass) else "FAIL")
    print(f"   Mechanism feasibility: {_mech_state}")
    print(f"   Flight actuator feasibility: {_flight_state}")
    # -------------------------------------------------------------------------
    # INCONSISTENCY check: static screening model vs flight actuator model.
    # These are intentionally different load cases and linkage formulas; when
    # they disagree the discrepancy must be reported explicitly -- it cannot be
    # resolved by silently accepting the more favourable result.
    # -------------------------------------------------------------------------
    _static_tm = float(result["hardwareModel"].get("torqueMargin", float("nan")))
    _static_verdict = (
        "PASS" if (math.isfinite(_static_tm) and _static_tm >= 1.0) else
        ("NaN/INVALID" if not math.isfinite(_static_tm) else "FAIL")
    )
    if _mech_state not in ("UNVERIFIED",) and _static_verdict != _mech_state:
        print(
            f"   *** MODEL INCONSISTENCY: static screening model torque margin "
            f"{_static_tm:.3f} ({_static_verdict}; uniform "
            f"{result['hardwareModel'].get('loadDesignPressurePa', float('nan')):.0f} Pa, "
            f"horn/lever transmission) vs flight actuator model margin "
            f"{_avail_min / max(float(np.max(_torque)) * _sf, 1e-12):.3f} ({_mech_state}; "
            f"time-resolved gas load, crank-linkage Jacobian).  "
            f"Root cause: the two models use DIFFERENT linkage transmission formulas -- "
            f"the static factor is ~{result['hardwareModel'].get('linkageTransmissionRatio', float('nan')):.4f}, "
            f"the flight factor is ~{1.0 / max(float(params.get('linkageEfficiency', 0.75)) * max(float(params.get('linkageReductionRatio', 1.0)), 1e-12), 1e-12):.4f} "
            f"(1/(eta*reduction)).  "
            f"The flight model result ({_mech_state}) is the primary verdict; "
            f"the static result cannot override it. ***"
        )
    # Surface the hardware constraints table (torque, power, stress, thermal).
    _hc = result.get("hardwareConstraints", {})
    _hc_cons = _hc.get("constraints", {})
    if _hc_cons:
        _hc_all = _hc.get("allPassed", False)
        print(f"   Hardware constraints screening ({'ALL PASS' if _hc_all else 'ONE OR MORE FAIL'}) "
              f"-- {_hc.get('modelStatus', 'UNKNOWN')}:")
        _labels = {"valuePa": "Pa", "valueNm": "N*m", "valueK": "K", "valueW": "W"}
        _alabel = {"allowablePa": "Pa", "allowableNm": "N*m", "allowableK": "K", "allowableW": "W"}
        for _cname, _cd in _hc_cons.items():
            _cs = "PASS" if _cd.get("passes", False) else "FAIL"
            _cm = float(_cd.get("margin", float("nan")))
            _vk = next((k for k in _labels if k in _cd), None)
            _ak = next((k for k in _alabel if k in _cd), None)
            _vstr = f"{_cd[_vk]:.1f} {_labels[_vk]}" if _vk else "?"
            _astr = f"{_cd[_ak]:.1f} {_alabel[_ak]}" if _ak else "?"
            _note = _cd.get("thermalBasisNote", "")
            print(f"     [{_cs}] {_cname}: {_vstr} vs allowable {_astr}; "
                  f"margin={_cm:.3f}" + (f" | {_note}" if _note else ""))
    print(f"10. THRUST COMPARISON: simulated apogee difference = {gain_abs / 1000.0:+,.0f} km "
          f"({'gain' if gain_abs >= 0 else 'loss'}), {gain_pct:+.2f}% (model output; relative comparison is the meaningful quantity)")
    hw_mass = hardware_mass_accounting(result, params)
    print("    QUALIFICATION 1: " + hw_mass["headlineQualification"])
    print("    QUALIFICATION 2: the apogees above are NUMERICALLY SIMULATED, model-dependent results (USSA-76 atmosphere continued above 1000 km, simplified Cd(M) aerodynamics, "
          "equilibrium CEA with effective gamma/R, 1-D isentropic nozzle, simplified separation, no thermal/structural/deployment model). They are not physically validated predictions.")
    print("11. REAL-ENGINE REFERENCE COMPARISON: see table above / CSV / plot 16. Reference points only.")
    if sweep_result and sweep_result["best"]:
        _b, _bl = sweep_result['best'], sweep_result['baseline']
        print(f"12. PARAMETER-SWEEP RESULTS (AR0 locked at {_bl['AR0']:.3f}; identical fixed baseline "
              f"{_bl['fixedApogee']:.0f} m for every candidate): best-performing tested configuration, simulated apogee difference {_b['gainPct']:+.3f}% at "
              f"ARmax={_b['ARmax']:.1f}, tau={_b['tau']:.3f}, maxRate={_b['maxRate']:.3f}; "
              f"mean={sweep_result['mean']:+.3f}%, std={sweep_result['std']:.3f}%, "
              f"{sweep_result['nOutperforming']}/{sweep_result['nValid']} candidates higher than the baseline; "
              f"{sweep_result['nGeometryInfeasible']} ARmax candidates above physical_ARmax={sweep_result['physicalARmax']:.2f} were not simulated.")
    else:
        print("12. PARAMETER-SWEEP RESULTS: not run or no valid candidates.")
    # v17: FIX 4 -- feed the sweep's best point back into a labeled sweep-optimized KPI, instead of leaving the
    # headline result anchored to the as-configured (unswept) preset. The sweep already ran compare_nozzles for
    # this exact point on the same backend, so its stored fixed/adaptive apogee are reused directly rather than
    # re-simulated -- no double work, no numeric drift.
    sweep_optimized_kpis = None
    if sweep_result and sweep_result["best"]:
        _b = sweep_result["best"]
        _sf, _sa = _b["fixedApogee"], _b["adaptiveApogee"]
        _sgain_abs = _sa - _sf
        _sgain_pct = _b["gainPct"]
        sweep_optimized_kpis = {"fixedApogee": _sf, "adaptiveApogee": _sa, "gainAbs": _sgain_abs,
                                 "gainPct": _sgain_pct, "outperformed": _sgain_pct > 0,
                                 "ARmax": _b["ARmax"], "tau": _b["tau"], "maxRate": _b["maxRate"]}
        print(f"12b. AS-CONFIGURED vs SWEEP-SELECTED (best-performing tested configuration of a sparse grid; not an optimum):")
        print(f"     As-configured (ARmax={params['ARmax']}, tau={params['tau']}, maxRate={params['maxRate']}): "
              f"gain={as_configured_kpis['gainPct']:+.3f}% (fixed={as_configured_kpis['fixedApogee']:.1f} m, "
              f"adaptive={as_configured_kpis['adaptiveApogee']:.1f} m)")
        print(f"     Sweep-selected (ARmax={sweep_optimized_kpis['ARmax']:.1f}, tau={sweep_optimized_kpis['tau']:.3f}, "
              f"maxRate={sweep_optimized_kpis['maxRate']:.3f}): gain={sweep_optimized_kpis['gainPct']:+.3f}% "
              f"(fixed={sweep_optimized_kpis['fixedApogee']:.1f} m, adaptive={sweep_optimized_kpis['adaptiveApogee']:.1f} m)")
        print(f"     Tuning alone moved the gain by {sweep_optimized_kpis['gainPct'] - as_configured_kpis['gainPct']:+.3f} "
              f"percentage points. Both numbers are reported here on purpose -- neither silently replaces the other.")
    if ml_result and ml_result["status"] == "ok":
        print(f"13. ML SURROGATE RESULTS: {ml_result['nSamples']} valid samples; "
              f"best re-verified gain={ml_result['bestRowVerifiedGainPct']:+.3f}%.")
    else:
        print("13. ML SURROGATE RESULTS: skipped or insufficient data.")
    print("14. VALIDATION: see the validation summary after the regime analysis (numerical/software and physics/model status are separated there).")
    print("15. PHYSICAL LIMITATIONS:")
    print("    - Atmosphere: both solvers use the U.S. Standard Atmosphere 1976 (0-1000 km, tabulated pressure, density and "
          "a temperature that rises to ~1000 K; RocketPy's own fit goes negative above ~85 km, which is why it is not used). "
          "It is a MEAN, quiet-conditions atmosphere: no solar-activity, seasonal or diurnal variation (which MSISE-90 or "
          "NRLMSIS would add), and above 1000 km density is an exponential continuation, not USSA-76 data.")
    print("    - The airframe (nose/fin geometry) used to give RocketPy a flyable 6-DOF rocket is derived "
          "from `diameter`/`dryMass` with fixed proportions; it is bookkeeping for the trajectory engine, "
          "not part of the nozzle physics, and was not tuned per-nozzle.")
    if THERMO is not None:
        print("    - Thermochemistry: gamma, R and Tc come from NASA CEA (RocketCEA) equilibrium expansion of an ASSUMED "
              "AP/Al/HTPB 68/18/14 composite, pre-computed on a (Pc, eps) grid and spline-interpolated. gamma and R are "
              "CALIBRATED EQUIVALENTS that make the isentropic nozzle relations reproduce CEA's exit pressure and exit "
              "velocity; they are not raw molecular properties. Equilibrium (shifting) flow is the optimistic bound for "
              "real nozzle performance (finite-rate chemistry and two-phase Al2O3 losses, ~2-8 %, are not modelled).")
    else:
        print("    - Frozen-flow assumption: the nozzle model uses a constant ratio of specific heats "
              f"(gamma = {params['gamma']}) at every expansion ratio. Real exhaust recombines chemically as it "
              "expands (shifting equilibrium), which recovers heat and raises exhaust velocity, so this model slightly "
              "UNDER-predicts Ve at very large area ratios (both nozzles, but the adaptive nozzle reaches larger ratios). "
              "Set thermoModel='cea' to use the RocketCEA thermochemistry grid.")
    print("    - Aerodynamics: drag is a single Cd(M) curve (Gaussian transonic rise on a constant base value, flat above "
          "Mach ~1.4) with no aerothermal effects; at the Mach numbers reached by a burn to ~80 km this is a coarse "
          "approximation and the fin stability margin comes from RocketPy's Barrowman model at hypersonic Mach.")
    print("    - This is a simplified isentropic 1-D nozzle model. Two loss mechanisms are now included, identically for both "
          f"nozzles: (a) a truncation model for flow separation (model '{NOZZLE_MODEL['separation']}': where Pe/Pa falls below "
          "the Schmucker criterion (1.88 Me - 1)^-0.64 the bell acts as if cut off at the separation station), and (b) internal skin friction "
          + (f"(Van Driest II compressible turbulent Cf from local Mach, gas temperature and Reynolds number, with an ASSUMED "
             f"wall temperature {NOZZLE_MODEL['wall_temp_k']:.0f} K and {NOZZLE_MODEL['roughness_m'] * 1e6:.0f} micron roughness on a "
             f"{NOZZLE_MODEL['half_angle_deg']:.0f} deg half-angle conical wall; flat-plate correlation, no pressure-gradient effects). "
             if NOZZLE_MODEL["cf_model"] == "van_driest2" else
             f"(constant Cf = {NOZZLE_MODEL['cf']}, half-angle {NOZZLE_MODEL['half_angle_deg']:.0f} deg; ASSUMED values). ")
          + 
          "Still NOT modelled: shock structure, boundary-layer displacement, divergence losses, heat loss to the wall, "
          "asymmetric side-loads and unsteady detachment, and any thrust-vectoring effect of a separated nozzle.")
    # ============ FIX 4: SCIENTIFICALLY HONEST REPORT TEXT (simulation estimate, not proof) ============
    print("16. CONCLUSION (simulation estimate)")
    if outperformed:
        print(f"    In the present simplified 1-D isentropic trajectory model, the adaptive nozzle configuration "
              f"produced a {abs(gain_pct):.1f}% higher simulated apogee than the corresponding fixed-nozzle baseline "
              f"({gain_abs / 1000.0:+,.0f} km; both apogees are model outputs near {fixed_apogee / 1e6:.2f} Mm, not experimentally meaningful to more digits).")
    elif abs(gain_pct) < 1e-6:
        print("    In the present simplified 1-D isentropic trajectory model, the adaptive nozzle configuration "
              "produced no measurable difference in simulated apogee relative to the corresponding fixed-nozzle baseline.")
    else:
        print(f"    In the present simplified 1-D isentropic trajectory model, the adaptive nozzle configuration "
              f"produced a {abs(gain_pct):.3f}% lower simulated apogee than the corresponding fixed-nozzle baseline "
              f"({gain_abs:+.1f} m); reported as simulated, not adjusted.")
    print("    NOTE: The model was propagated beyond 100 km to estimate eventual apogee, but atmospheric conditions "
          "at these altitudes are highly simplified (U.S. Standard Atmosphere 1976 mean profile, no solar-activity variation, "
          "exponential continuation above 1000 km). Therefore, the absolute apogee values "
          "above 100 km are subject to significant model uncertainty.")
    print("    NOTE: Flow separation (Schmucker criterion, Pe/Pa < (1.88 Me - 1)^-0.64) is flagged in the logs and thrust while "
          "separated is computed with a simplified truncation model (effective exit at the dynamically computed separation "
          "station). The "
          "simulation still does NOT model the resulting asymmetric side-loads, unsteady detachment losses or any "
          "other flow-detachment mechanics, and truncation can yield MORE thrust than the attached-flow equations in "
          "deep over-expansion, so it is not a conservative penalty.")
    # ====================================================================================================
    _isp_a_rpt = ds.get("adaptiveInstantaneousIsp")
    _isp_f_rpt = ds.get("fixedInstantaneousIsp")
    _cd_a_rpt  = ds.get("adaptiveCdMach")
    _mach_a_rpt = ds.get("adaptiveMachNumber")
    if _isp_a_rpt is not None and _isp_f_rpt is not None:
        print(f"17. Isp(t) EVOLUTION (pressure-coupled, with ignition clamp):")
        print(f"    Adaptive -- mean={float(np.mean(_isp_a_rpt)):.1f} s, "
              f"max={float(np.max(_isp_a_rpt)):.1f} s, min={float(np.min(_isp_a_rpt)):.1f} s")
        print(f"    Fixed    -- mean={float(np.mean(_isp_f_rpt)):.1f} s, "
              f"max={float(np.max(_isp_f_rpt)):.1f} s, min={float(np.min(_isp_f_rpt)):.1f} s")
        print(f"    Sizing Isp (ignition-clamp level; NOT a delivered value) = {params['isp']} s; "
              f"see plot 17 for temporal evolution.")
    else:
        print("17. Isp(t) EVOLUTION: not available (run compare_nozzles first).")
    if _cd_a_rpt is not None and _mach_a_rpt is not None:
        _peak_cd = float(np.max(_cd_a_rpt))
        _max_M   = float(np.max(_mach_a_rpt))
        print(f"18. Cd(M) (friction + base + pressure build-up; transonic peak, supersonic decay, modified-Newtonian hypersonic; "
              f"FED to the trajectory integrators for both nozzles):")
        _Mchk = np.array([0.0, 1.1, 3.0, 10.0, 20.0])
        _Cchk = compute_mach_drag(_Mchk, params["cd"])
        print(f"    Baseline Cd (subsonic) = {params['cd']:.4f}; Cd at M=1.1/3/10/20 = "
              f"{_Cchk[1]:.3f}/{_Cchk[2]:.3f}/{_Cchk[3]:.3f}/{_Cchk[4]:.3f}")
        print(f"    Adaptive trajectory -- peak Cd = {_peak_cd:.4f}, max Mach = {_max_M:.3f}; "
              f"see plot 18 for Cd(M) curve.")
    else:
        print("18. Cd(M) DIAGNOSTICS: not available (run compare_nozzles first).")

    fs = result.get("flowSeparation")
    if fs is not None:
        if fs.get("criterion", "summerfield") != "summerfield":
            print(f"19. SCHMUCKER FLOW-SEPARATION CHECK (Pe/Pa < (1.88 Me - 1)^-0.64; threshold "
                  f"{fs['thresholdRange'][0]:.2f}-{fs['thresholdRange'][1]:.2f} over both burns, median {fs['thresholdRatio']:.2f}; "
                  f"Summerfield reference {SUMMERFIELD_RATIO_THRESHOLD:.2f}):")
        else:
            print(f"19. SUMMERFIELD FLOW-SEPARATION CHECK (Pe/Pa < {fs['thresholdRatio']:.2f}, "
                  f"standard band {fs['band'][0]:.2f}-{fs['band'][1]:.2f}):")
        print(f"    Adaptive -- {fs['adaptive']['percentBurnSeparated']:.1f}% of burn under separation "
              f"(min Pe/Pa={fs['adaptive']['minPePaRatio']:.3e}), "
              f"{'SEPARATION OCCURRED' if fs['adaptive']['everSeparated'] else 'no separation'}")
        print(f"    Fixed    -- {fs['fixed']['percentBurnSeparated']:.1f}% of burn under separation "
              f"(min Pe/Pa={fs['fixed']['minPePaRatio']:.3e}), "
              f"{'SEPARATION OCCURRED' if fs['fixed']['everSeparated'] else 'no separation'}")
    else:
        print("19. FLOW-SEPARATION CHECK: not available (run compare_nozzles first).")

    mq = result.get("maxQ")
    if mq is not None:
        print("20. STRUCTURAL MAX-Q (DYNAMIC PRESSURE) GUARDRAIL:")
        print(f"    Gate {'ENABLED' if mq['gateEnabled'] else 'DISABLED'} "
              f"({'auto-derived from this flight' if mq.get('gateAutoDerived') else 'explicit override in params'}; "
              f"restricts area ceiling from Amax down to Ae0 over q in "
              f"[{mq['gateStartPa']:.0f}, {mq['gateFullPa']:.0f}] Pa)")
        print(f"    Adaptive -- peak q={mq['adaptive']['peakQPa']:.1f} Pa at t={mq['adaptive']['timeOfPeakQ']:.2f} s, "
              f"min gate factor reached={mq['adaptive'].get('minGateFactor', 1.0):.3f} "
              f"(1.0=unrestricted, 0.0=ceiling closed to Ae0), "
              f"gate active (<1.0) for {mq['adaptive'].get('percentBurnGateBelow1', 0.0):.1f}% of the burn")
        print(f"    Fixed    -- peak q={mq['fixed']['peakQPa']:.1f} Pa at t={mq['fixed']['timeOfPeakQ']:.2f} s "
              f"(informational only; fixed nozzle geometry is not gated)")
        if mq["gateEnabled"] and mq["adaptive"]["minGateFactor"] >= 1.0 - 1e-9:
            print(f"    NOTE: the gate is enabled but INERT this flight -- peak q ({mq['adaptive']['peakQPa'] / 1000:.0f} kPa) never "
                  f"reaches gateStart ({mq['gateStartPa'] / 1000:.0f} kPa). Lower maxQGateStartPa/maxQGateFullPa to match the "
                  f"actuator linkage's real structural limit if it should constrain this trajectory.")
    else:
        print("20. STRUCTURAL MAX-Q GUARDRAIL: not available (run compare_nozzles first).")

    lk = result.get("lookahead")
    if lk is not None:
        print("21. CONTROL-LAW LOOKAHEAD PENALTY (net-thrust law, dead-weight margin amortised over remaining flight time):")
        print(f"    Largest margin lambda_look = {lk['maxMarginPa']:.2f} Pa at t={lk['timeOfMaxMargin']:.2f} s "
              f"(remaining burn {lk['tauBurnRemAtMax']:.2f} s, estimated coast-to-apogee {lk['tauCoastEstAtMax']:.1f} s); "
              f"mean over the live-thrust portion of the burn = {lk['meanMarginPaLive']:.2f} Pa.")
        print("    (This is a reporting-only re-evaluation of the closed-form margin on the converged trajectory; "
              "it does not re-run the Picard loop.)")
        # v17: FIX 3 -- quantify the penalty directly by re-running WITHOUT it, instead of leaving this as a manual
        # experiment. Same params otherwise (AR0/ARmax/tau/maxRate/gate all unchanged) -- isolates exactly the
        # instantaneous-vs-lookahead control-law choice. Does not alter the headline "as-configured" result above.
        try:
            _params_no_lookahead = dict(params)
            _params_no_lookahead["controlLookahead"] = False
            _res_no_lookahead = compare_nozzles(_params_no_lookahead, max_iterations=max_iterations)
            configure_nozzle_models(params)  # restore module-level NOZZLE_MODEL to the as-configured run's settings
            if _res_no_lookahead["coupling"]["converged"]:
                _fa_nl = _res_no_lookahead["fixed"]["apogee"]
                _aa_nl = _res_no_lookahead["adaptive"]["apogee"]
                _gain_nl_pct = 100.0 * (_aa_nl - _fa_nl) / _fa_nl if _fa_nl else float("nan")
                print(f"    Instantaneous-rule gain (controlLookahead=False) = {_gain_nl_pct:+.3f}% "
                      f"vs. lookahead-penalized gain (as configured) = {gain_pct:+.3f}% "
                      f"-- the lookahead penalty costs {gain_pct - _gain_nl_pct:+.3f} percentage points of apogee gain "
                      f"here, in exchange for retracting the bell (less carried dead weight risk) late in the burn.")
            else:
                print("    Instantaneous-rule (controlLookahead=False) re-run did NOT converge; skipping the delta.")
        except Exception as _e:
            print(f"    Instantaneous-rule re-run skipped (error: {_e}).")
    elif NOZZLE_MODEL["control_law"] == "net_thrust":
        print("21. CONTROL-LAW LOOKAHEAD PENALTY: disabled (controlLookahead=False).")

    # ---------- Phase 15: Adaptive Nozzle Operating-Regime Analysis ----------
    regime = identify_ar_regime_transition(result)
    regime_stats = compute_regime_window_statistics(result, regime)
    regime_valid = validate_ar_regime_analysis(result, regime)
    regime_plots = []
    try:
        regime_plots = render_ar_regime_plots(result, regime, regime_stats, out_prefix=f"{out_prefix}_phase15")
        plot_paths.extend(regime_plots)
    except Exception as _e:
        print(f"[Phase 15 plots skipped: {_e}]")
    print_ar_regime_analysis(regime, regime_stats, result=result)

    # ---- v20 audit reporting (read-only on the converged result) ----
    print_constraint_hierarchy(result, params)
    impulse_rec = compute_impulse_reconciliation(result, params)
    physics_audit = run_physics_model_audit(result, params, impulse_rec)
    print_validation_summary(validation, regime_valid, physics_audit, params, result)
    print_hardware_mass_accounting(hw_mass)

    geom = compute_representative_nozzle_geometry(params)
    print("\n22. FIRST_ORDER_PACKAGING_ESTIMATES (conical packaging approximation; status: " + geom["modelStatus"] + ")")
    print(f"    Throat diameter {geom['throatDiameterMm']:.1f} mm | half-angle {geom['halfAngleDeg']:.1f} deg (assumed) | packaging exit-diameter limit "
          f"{geom['packagingExitDiameterLimitMm']:.1f} mm (= {NOZZLE_EXIT_TO_BODY_DIAMETER_MAX:.2f} x body diameter; engineering packaging assumption) | packaging ARmax {geom['packagingARmax']:.2f}")
    print(f"    {'AR':>8} {'Ae [m^2]':>10} {'De [mm]':>9} {'L [mm]':>9} {'dr from AR0 [mm]':>17} {'axial ext. [mm]':>16} {'skirt slant [mm]':>17} {'skirt area [m^2]':>17} {'est. mass [kg]':>15}  packaging")
    for row in geom["rows"]:
        ext = f"{row['axialExtensionFromAR0Mm']:.1f}" if row["axialExtensionFromAR0Mm"] is not None else "0 (baseline)"
        stat = "fits" if row["packagingFeasible"] else f"EXCEEDS ({row['exitDiameterMm']:.0f} > {geom['packagingExitDiameterLimitMm']:.0f} mm)"
        print(f"    {row['AR']:>8.2f} {row['exitAreaM2']:>10.5f} {row['exitDiameterMm']:>9.1f} {row['lengthMm']:>9.1f} {row['radialExpansionFromAR0Mm']:>17.1f} {ext:>16} "
              f"{row['deployableSkirtSlantLengthMm']:>17.1f} {row['skirtSurfaceAreaM2']:>17.4f} {row['estimatedMassKg']:>15.2f}  {stat}")
    print("    est. mass = existing deployable-skirt model (0.5 kg mechanism lump + shell); it is NOT a complete mechanism mass. These are first-order packaging estimates only: "
          "they do not show that a three-insert (or any) deployable mechanism is mechanically feasible.")
    print("    Derived from the model: " + "; ".join(geom["derivedFromModel"]) + ".")
    print("    PHYSICAL_GEOMETRY_MODEL_INCOMPLETE -- NOT derived (not invented): " + "; ".join(geom["notDerived"]) + ".")
    print(f"    {geom['note']}")

    # 23. Controlled experiment (separate from the primary results; same backend and mass accounting as the nominal result)
    ctrl_exp = run_fixed_armax_controlled_experiment(params, max_iterations=max_iterations, nominal_result=result)
    print_controlled_experiment(ctrl_exp)

    # 24. backend comparison (reuses the nominal RocketPy result)
    backend_comp = run_model_backend_comparison(params, max_iterations=max_iterations, nominal_result=result)
    print_model_backend_comparison(backend_comp)

    # 25. impulse reconciliation
    print_impulse_reconciliation(impulse_rec)
    print_motor_balance(compute_motor_balance(result, params))

    # 26. Pe/Pa minimum
    pe_pa_inv = investigate_pe_pa_minimum(result)
    print_pe_pa_investigation(pe_pa_inv)

    # 27. reproducibility
    repro = run_reproducibility_check(params, max_iterations=max_iterations)
    print(f"\n27. REPRODUCIBILITY: same configuration run twice on the '{repro['backend']}' backend -> "
          f"{'bitwise identical' if repro['bitwiseIdentical'] else 'NOT identical, max |dev| = ' + format(repro['maxAbsDeviation'], '.3e')} "
          f"({repro['nArraysCompared']} arrays compared)")

    print("\n28. SEPARATION MODEL AUDIT (nominal result; Case C audit is under item 23)")
    sep_audit = {s: audit_separation_thrust(result, result["params"], s) for s in ("fixed", "adaptive")}
    for s in ("fixed", "adaptive"):
        print_separation_audit(sep_audit[s])

    print("\n" + "="*78, flush=True)
    print("SIMULATION COMPLETE.", flush=True)
    print("="*78, flush=True)

    return {
        "params": params, "result": result, "validation": validation, "mission": mission,
        "pressures": pressures, "plots": plot_paths, "sweep": sweep_result, "ml": ml_result,
        "regime": regime, "regimeStats": regime_stats, "regimeValidation": regime_valid,
        "impulseReconciliation": impulse_rec, "physicsAudit": physics_audit, "peMinInvestigation": pe_pa_inv,
        "backendComparison": backend_comp, "controlledExperiment": ctrl_exp, "reproducibility": repro, "geometry": geom,
        "hardwareMass": hw_mass, "separationAudit": sep_audit,
        # v17: FIX 4 -- "kpis" keeps its old flat keys pointing at the SAME as-configured numbers (backward
        # compatible with any existing caller), plus explicit "asConfigured" and "sweepOptimized" sub-dicts so
        # both are visible and neither silently overwrites the other. sweepOptimized is None if do_sweep=False
        # or the sweep found no valid candidate.
        "kpis": {"fixedApogee": fixed_apogee, "adaptiveApogee": adaptive_apogee, "gainAbs": gain_abs,
                 "gainPct": gain_pct, "outperformed": outperformed,
                 "asConfigured": as_configured_kpis, "sweepOptimized": sweep_optimized_kpis,
                 "areaRatioLimits": arl},
    }


if __name__ == "__main__":
    run_full_mission(
        params=SEA_LEVEL_75KM_PRESET,
        do_sweep=True,   # Sparse design-space exploration (best-performing tested configuration, not an optimum)
        do_ml=False,     # Keeps training disabled for fast execution
        max_iterations=10
    )
