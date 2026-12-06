# nozzle_sim_21_v2.py - what changed vs your original (diff: depletion_fix_v2.diff)

All changes are about propellant depletion; no nozzle physics, actuator, thermochemistry, separation, atmosphere, aero or Picard code was touched.

1. `_ballistic_1dof(..., propellant_mdot=None)`: when (t, mdot_grain) is given, mass = dry + m_p0 - integral(mdot_grain). None = legacy thrust-proportional rule.
2. `rocketpy_trajectory(..., propellant_mdot=None)` and `build_rocketpy_rocket(..., propellant_mdot=None)`: pass-through.
3. `_make_grain_mdot_motor_class(base)`: SolidMotor/GenericMotor subclass whose total_mass_flow_rate AND propellant_mass come from the grain mdot (exact remaining mass; removes RocketPy's resampling error). Used by BOTH the BATES SolidMotor path and the prescribed-thrust GenericMotor path.
4. `compare_nozzles`: fixed and adaptive flights both receive the same (t_thrust, mdot).
5. `_fixed_baseline_burnout_altitude` (auto-sizing): now passes the grain mdot too. Flag `SIZING_USES_GRAIN_DEPLETION = True`; set False to reproduce the legacy sizing (622,407 N*s / 275.95 kg for the 80 km preset).

Run order: run_primary2.py (derive / 1dof / 6dof) -> audit_primary2.py [legacy|resized] -> run_C_primary.py -> run_suite.py. Needs rocketpy and rocketcea. Scripts write to /mnt/user-data/outputs; edit OUT in audit_primary2.py for other locations.
Supersedes the earlier seed-configuration files (nozzle_sim_21_fixed.py, test_depletion.py, run_C.py, expC.json, fixed_ab_1dof.json).
