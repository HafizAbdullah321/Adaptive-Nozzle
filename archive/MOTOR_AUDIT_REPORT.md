# Motor performance and propellant-conservation audit

Scope: `nozzle_sim_21_v3.py` (baseline preserved). Proposed changes are saved separately in `nozzle_sim_21_v4.py` (additive, reporting and tests only; **no physics or number changes**). Primary configuration, fresh process (grain count 7). Labels: **[EXECUTED]** measured here, **[SOURCE]** read from code, **[UNVERIFIED]**.

## 1. Verdict
No implementation error was found in the motor mass-and-impulse chain. The delivered impulse exceeds the sizing impulse because the 230 s sizing Isp is a bookkeeping assumption and the flown thrust uses the CEA exhaust velocity. The ratio is an identity: delivered/sizing = Isp_eff/230 = 309.32/230 = 1.3449 (fixed), 324.19/230 = 1.4095 (adaptive) [EXECUTED]. Propellant is conserved. Two documentation/test weaknesses and several modelling assumptions are listed in section 5. I could not reproduce your quoted impulses (section 4).

## 2. Mass and impulse balance [EXECUTED, independent where stated]
| Quantity | Value |
|---|---|
| Sizing impulse / sizing Isp | 622,406.8 N·s / 230 s |
| Propellant (sizing) | 275.9471 kg = 622,406.8 / (230·g0) |
| Grain mass from geometry (7 grains, L 0.34196 m, R 0.163 m, r0 0.07484 m, rho 1750) | 275.9471 kg (the geometry is solved from the sizing mass, so this is a consistency check, not an independent measurement) |
| Raw integral of mdot from the chamber ODE (own DOP853 integrator; Pc agrees to 1e-6) | 276.0088 kg |
| Igniter gas inventory (1.2 MPa start x free volume) / gas left at T | 0.0574 kg / 0.0104 kg |
| Raw balance residual | +0.0146 kg (+0.005% of m_prop) |
| Normalisation applied by the code | −0.0223% (the code comment says ~0.2%) |
| integral(mdot) = 275.95 kg (the report's check) | true **by construction**: mdot is rescaled to the grain mass |
| Web burnout / tail / burn time | 51.792 s / 1.836 s (5 tau, tau 0.368 s) / 53.544 s |
| Peak / mean Pc over web burn | 142.6 / 114.3 bar |
| Burn rate law | rb = 5.8e-6·Pc^0.35 (assumed) = 1.63 mm/s at 100 bar |

Impulse decomposition, rebuilt per sample from **direct RocketCEA** calls (not the simulator's table):
| | Fixed (AR 15.13) | Adaptive |
|---|---|---|
| Momentum impulse (N·s) / Isp | 813,290 / 300.5 s | 888,204 / 328.2 s |
| Pressure impulse / Isp | +44,170 / +16.3 s | +17,879 / +6.6 s |
| Friction loss / Isp | −20,390 / −7.5 s | −28,789 / −10.6 s |
| Total (N·s) / delivered Isp | 837,060 / 309.3 s | 877,284 / 324.2 s |
| Independent ideal attached impulse | 857,448 | 906,073 |
| Closure (independent ideal − friction − code) | −1.4 N·s | +1.0 N·s |

Average thrust over the 53.544 s burn is I/T = 15,633 N (fixed), 16,384 N (adaptive), against the nominal sizing curve's 11,624 N. Peak thrust is 19,413 / 19,451 N. Thrust at the last sample is 0.39% of peak, so there is no abrupt cutoff. Caution: the mean of the samples times T gives 716,419 N·s (−14.4%) because the time grid is non-uniform (0.02-0.12 s); use I/T.

## 3. Checks requested
- **Units, grid, integration [EXECUTED]:** trapezoid differs from Simpson/PCHIP by 4.3 N·s (5e-6), so integration error is negligible.
- **Double counting [EXECUTED/SOURCE]:** F = momentum + pressure − friction closes to ±1.9 N·s on non-separated samples. RocketPy's own pressure-thrust term is zero (`reference_pressure` unset). The 1-DOF solver uses only the thrust array.
- **Same motor everywhere [EXECUTED]:** the dataset mdot equals nominal F/(230·g0) exactly; dataset Pc vs motor-model Pc agrees to 2.7e-6 on active samples; RocketPy total impulse equals the trapezoid to 1e-6 N·s; its `propellant_initial_mass` equals the design mass; thrust function equals the dataset; saved CSV equals memory (0.0 N·s); vehicle mass matches RocketPy within 1.7e-4 kg at seven times (335.947 -> 60.000 kg).
- **Burn start/stop:** t = 0 sample is the only masked one (0 kg, 0 N·s). RocketPy's grain inner radius reaches the case radius at T = 53.54 s although the ballistic web burns out at 51.79 s (a 1.75 s timing mismatch affecting CG/inertia only).

## 4. Comparison with the report
| | Report | Mine | Difference |
|---|---|---|---|
| Fixed impulse | 834,625.1 N·s (308.4 s) | 837,059.8 N·s (309.3 s) | −2,434.7 N·s (−0.29%) |
| Adaptive impulse | 874,987.7 N·s (323.3 s) | 877,283.6 N·s (324.2 s) | −2,295.9 N·s (−0.26%) |
Your Isp values are consistent with your impulses (I/(m·g0)), so the discrepancy is in the impulse, not the arithmetic. Eliminated causes [EXECUTED]: integration rule (best rule is still 0.24% off); grain count 2-14 (all give 836,950-838,066 N·s); CSV vs memory; RocketPy vs dataset; legacy depletion rule (837,016); AR0 = 14.18 (matches the fixed impulse but gives adaptive 877,289 N·s and different apogees). **Unresolved.** Information needed: the report's parameter dump, the source file version, the RocketCEA version and thermo cache, and the Picard iteration count.

## 5. Classification
| # | Finding | Class |
|---|---|---|
| 1 | Delivered impulse 34.5% / 41.0% above sizing | modelling assumption (230 s is bookkeeping, documented in the code; not a constraint) |
| 2 | "integral(mdot) = m_prop" check can never fail; tolerance 0.2% vs actual 0.022% | test weakness (fixed in v4: non-circular raw-balance check) |
| 3 | Stale "~0.2%" comment | documentation (corrected in v4) |
| 4 | Igniter gas starts the chamber at 1.2 MPa, adding a 0.057 kg non-propellant inventory | modelling convenience, removed by the normalisation |
| 5 | Burn area is 1.19 m² (58% of initial) just before web burnout, then drops to zero | modelling assumption (idealised BATES end) |
| 6 | Burn-rate coefficients are assumed; 1.63 mm/s at 100 bar is slow for what I would expect of a composite propellant [GENERAL] | unresolved physical question |
| 7 | Ideal equilibrium CEA, assumed propellant card, no efficiency factors | modelling assumption; plausibility unresolved |
| 8 | Report impulses not reproduced | unresolved |
| 9 | Motor mass flow, impulse, thrust, Pc and vehicle mass | consistent across code, RocketPy, CSV: **no bug** |

## 6. Plausibility evidence needed
Static-fire thrust and pressure traces; propellant formulation and measured c* / Isp efficiency; measured burn-rate law over 60-145 bar; nozzle geometry (half angle, throat, expansion); measured propellant mass; two-phase and divergence losses. Arithmetic only (not applied): the sizing impulse would need 205.2 kg (fixed) / 195.8 kg (adaptive) of propellant at the delivered Isp.

## 7. Prioritised correction plan (nothing applied to the baseline)
1. **Decision for you:** state what the requirement is (sizing impulse, propellant mass, or burnout altitude). Today none of the three holds together: propellant comes from 230 s, thrust from CEA, and the flown vehicle reaches 91-92 km rather than the 80 km sizing target.
2. Adopt the v4 non-circular mass check and balance report (done, 51/51 validation checks pass).
3. Replace the assumed burn-rate coefficients and propellant card with measured data.
4. Add explicit efficiency factors (default 1.0) for c*, divergence and two-phase loss.
5. Obtain the report's inputs to resolve the 0.29% gap.

Files: `motor_balance.json`, `motor_balance_timeseries.csv`, `motor_extra.json`, `grain_count_scan.json`, `ar0_scan.json`, `scripts` in the working folder; code `nozzle_sim_21_v4.py` (see `v6_comparison_audit`).
