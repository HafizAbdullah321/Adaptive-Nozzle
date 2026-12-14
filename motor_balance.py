"""Independent mass-and-impulse balance for the BATES/CEA motor of nozzle_sim_21_v4.
Reads a capture (cap_TAG.npz / cap_TAG.json written by capture_run.py) and re-derives, WITHOUT the simulator's motor, nozzle or thermo code:
  (1) the chamber ballistics (own ODE, own burn-area formula, own direct RocketCEA lookups) -> Pc(t), mdot(t), propellant mass,
  (2) the thrust and impulse of both nozzles from direct RocketCEA calls (exit velocity, exit pressure) at every sample,
  (3) the effective-Isp definition, the delivered/sizing identity, the impulse decomposition and the ideal-Isp reference points.
Friction loss is taken from the simulator's own array (it is not independently re-derived here). usage: python motor_balance.py TAG"""
import json
import math
import sys
from typing import Any, cast

import numpy as np
from scipy.integrate import simpson, solve_ivp
from scipy.interpolate import CubicSpline

G0, RU = 9.80665, 8314.462618
PSI_PER_BAR, FT_TO_M, RANKINE_TO_K = 14.5037738, 0.3048, 5.0 / 9.0
tag = sys.argv[1] if len(sys.argv) > 1 else 'base'
with open(f'cap_{tag}.json', encoding='utf-8') as _f_info:
    info = json.load(_f_info)
z = np.load(f'cap_{tag}.npz')
mm = info['motorModel']
dz = info['design']
from rocketcea.cea_obj import CEA_Obj, add_new_propellant

add_new_propellant('MB_PROP_' + tag, info['thermoCard'])
cea = CEA_Obj(propName='MB_PROP_' + tag)

def chamber(pc_pa):
    psia = pc_pa / 1e5 * PSI_PER_BAR
    _iv, cst, tcr = cea.get_IvacCstrTc(Pc=psia, eps=15.0)
    mw, _g = cea.get_Chamber_MolWt_gamma(Pc=psia, eps=15.0)
    return float(cst) * FT_TO_M, (RU / float(mw)) * float(tcr) * RANKINE_TO_K
pc_nodes = np.geomspace(0.6e5, 250e5, 40)
cs_nodes, rtc_nodes = map(np.array, zip(*[chamber(p) for p in pc_nodes], strict=True))
cstar_f = CubicSpline(np.log(pc_nodes), cs_nodes)
rtc_f = CubicSpline(np.log(pc_nodes), rtc_nodes)

def cst(pc: float) -> float:
    return float(cstar_f(math.log(max(pc, 0.6e5))))

def rtc(pc: float) -> float:
    return float(rtc_f(math.log(max(pc, 0.6e5))))

# ---------------- (1) mass: sizing, geometry, own ballistics ----------------
t = z['time']
mdot_code = z['massFlowRate']
pc_code = z['chamberPressure']
N, L, R, r0, web = int(dz['N']), dz['L'], dz['R'], dz['r0'], dz['web']
At, a, n, rho, ign = mm['At'], mm['a'], mm['n'], mm['rho_p'], mm['igniter_pa']
Vtot = dz['V_total']
m_sizing = info['impulseSizing'] / (info['sizingIspS'] * G0)
m_geom = rho * N * math.pi * (R * R - r0 * r0) * L
def rhs(_t, y, burning=True):
    pc, x = max(y[0], 1.0), y[1]
    xx = min(max(x, 0.0), web)
    r = r0 + xx
    Ab = N * 2 * math.pi * (r * (L - 2 * xx) + R * R - r * r) if burning else 0.0
    Vc = Vtot - N * math.pi * (R * R - r * r) * (L - 2 * xx)
    rb = a * pc ** n if burning else 0.0
    return [(rtc(pc) / Vc) * (rho * Ab * rb - pc * At / cst(pc)) - pc * (Ab * rb) / Vc, rb]

def ev(_t: float, y: Any, burning: bool = True) -> float:
    return float(web - y[1])

cast(Any, ev).terminal = True
cast(Any, ev).direction = -1
s1 = solve_ivp(rhs, [0, t[-1]], [ign, 0.0], method='LSODA', rtol=1e-9, atol=[1.0, 1e-12], events=ev, dense_output=True, max_step=0.25)
t_web = float(s1.t_events[0][0]) if s1.t_events[0].size else float('inf')
y_e = s1.sol(t_web) if np.isfinite(t_web) else s1.y[:, -1]
s2 = solve_ivp(lambda tt, y: rhs(tt, y, False), [t_web, t[-1]], [y_e[0], web], method='LSODA', rtol=1e-9, atol=[1.0, 1e-12], dense_output=True, max_step=0.25)
def own(ti):
    return s1.sol(ti)[0] if ti <= t_web else s2.sol(ti)[0]
pc_own = np.array([own(ti) if ti > 0 else 0.0 for ti in t])
mdot_own = np.array([p * At / cst(p) if p > 0.6e5 else p * At / cst(0.6e5) if p > 1 else 0.0 for p in pc_own])
m_raw_own = float(simpson(mdot_own, x=t))
m_raw_code = info['mOutRawKg']
act = (pc_code > 5e5) & (t <= info['tWebBurnout'])
pc_dev = float(np.max(np.abs(pc_own[act] / (pc_code[act] * (m_raw_code / m_sizing)) - 1.0)))   # code Pc is stored after the mass normalisation
mass = dict(sizing_kg=m_sizing, grain_geometry_kg=m_geom, integral_mdot_code_trapezoid_kg=float(np.trapezoid(mdot_code, t)),
            integral_mdot_code_simpson_kg=float(simpson(mdot_code, x=t)), raw_integral_code_before_normalisation_kg=m_raw_code,
            raw_integral_independent_ode_kg=m_raw_own, independent_vs_code_raw_rel=m_raw_own / m_raw_code - 1.0,
            igniter_gas_kg=info['igniterGasKg'], gas_left_kg=info['gasLeftKg'],
            raw_balance_residual_kg=m_raw_code + info['gasLeftKg'] - info['igniterGasKg'] - m_sizing,
            normalisation_applied=info['normalisation'] - 1.0, web_burnout_s_independent=t_web, web_burnout_s_code=info['tWebBurnout'],
            pc_max_rel_dev_web_burn=pc_dev, pc_peak_bar_independent=float(pc_own[act].max() / 1e5), pc_min_bar_independent=float(pc_own[act].min() / 1e5))

# ---------------- (2) thrust and impulse from direct CEA ----------------
def cea_state(pc, eps):
    psia = pc / 1e5 * PSI_PER_BAR
    ivac, cs, _tc = cea.get_IvacCstrTc(Pc=psia, eps=eps)
    pe_pc = 1.0 / float(cea.get_PcOvPe(Pc=psia, eps=eps))
    cs_m = float(cs) * FT_TO_M
    return G0 * float(ivac) - pe_pc * eps * cs_m, pe_pc * pc, float(ivac), cs_m
m_peak = mdot_code.max()
pa_all = z['fixedAmbientPressure']
res = {}
series = {'t': t, 'mdot': mdot_code, 'Pc_code': pc_code, 'Pc_independent': pc_own}
for side in ('fixed', 'adaptive'):
    ae = z[f'{side}ExitArea']
    F_code = z[f'{side}TotalThrust']
    fr = z[f'{side}FrictionLoss']
    sep = z[f'{side}FlowSeparated'] > 0.5
    pa = pa_all if side == 'fixed' else z.get('atmosphericPressureBurn', pa_all)
    F_att = np.zeros_like(t)
    ivac_s = np.zeros_like(t)
    skipped = np.zeros(len(t), bool)
    for i in range(len(t)):
        if mdot_code[i] <= 1e-6 * m_peak or pc_code[i] < 0.6e5:
            skipped[i] = True
            continue
        ve, pe, ivac, _cs = cea_state(pc_code[i], max(ae[i] / At, 1.0001))
        F_att[i] = mdot_code[i] * ve + (pe - pa[i]) * ae[i]
        ivac_s[i] = ivac
    F_ind = np.maximum(F_att - fr, 0.0)
    ok = ~sep & ~skipped
    I_code = float(np.trapezoid(F_code, t))
    I_ind_ok = float(np.trapezoid(np.where(ok, F_ind, F_code), t))
    dev = np.abs(F_ind[ok] / np.maximum(F_code[ok], 1.0) - 1.0)
    m_prop = m_sizing
    ivac_ideal = float(np.trapezoid(mdot_code * ivac_s * G0, t))            # impulse if every sample ran at its ideal vacuum Isp
    res[side] = dict(impulse_code_Ns=I_code, impulse_independent_Ns=I_ind_ok, closure_Ns=I_ind_ok - I_code, closure_rel=I_ind_ok / I_code - 1.0,
                     max_sample_rel_dev=float(dev.max()), n_samples_compared=int(ok.sum()), n_separated=int(sep.sum()), n_skipped=int(skipped.sum()),
                     effective_isp_s=I_code / (m_prop * G0), effective_isp_independent_s=I_ind_ok / (m_prop * G0),
                     delivered_over_sizing=I_code / info['impulseSizing'], identity_Isp_eff_over_sizing_isp=(I_code / (m_prop * G0)) / info['sizingIspS'],
                     ideal_vacuum_impulse_Ns=ivac_ideal, ideal_vacuum_isp_s=ivac_ideal / (m_prop * G0),
                     friction_impulse_Ns=float(np.trapezoid(fr, t)), mean_thrust_time_weighted_N=I_code / t[-1],
                     mean_thrust_sample_mean_N=float(np.mean(F_code)), peak_thrust_N=float(F_code.max()))
    series[f'F_{side}_code'] = F_code
    series[f'F_{side}_independent'] = F_ind
    series[f'eps_{side}'] = ae / At

# ---------------- (3) reference points, mass history, comparison with the report ----------------
eps0 = info['AR0']
iv, cs, tcr = cea.get_IvacCstrTc(Pc=100 * PSI_PER_BAR, eps=eps0)
pe_pc = 1.0 / float(cea.get_PcOvPe(Pc=100 * PSI_PER_BAR, eps=eps0))
cs_m = float(cs) * FT_TO_M
ve100 = G0 * float(iv) - pe_pc * eps0 * cs_m
ref = dict(pc_bar=100.0, eps=eps0, isp_vac_ideal_s=float(iv), isp_sea_level_ideal_s=(ve100 + (pe_pc * 100e5 - 101325.0) * eps0 * At / (100e5 * At / cs_m)) / G0,
           cstar_ms=cs_m, tc_K=float(tcr) * RANKINE_TO_K, pe_over_pc=pe_pc, exit_velocity_ms=ve100)
dry = info['dryMass']
burned = np.concatenate([[0.0], np.cumsum(0.5 * (mdot_code[1:] + mdot_code[:-1]) * np.diff(t))])
hist = dict(mass0_fixed_kg=dry + m_sizing, mass_burnout_fixed_kg=dry + max(m_sizing - burned[-1], 0.0), mass0_adaptive_kg=dry + info['actuatorMass'] + m_sizing,
            burned_total_kg=float(burned[-1]), tsiolkovsky_ideal_dv_fixed_ms=res['fixed']['effective_isp_s'] * G0 * math.log((dry + m_sizing) / dry))
report = dict(reported_isp_fixed_s=308.4, reported_isp_adaptive_s=323.3, reported_impulse_fixed_Ns=834625.1, reported_impulse_adaptive_Ns=874987.7,
              reported_sizing_impulse_Ns=622406.8, reported_propellant_kg=275.95)
report['reported_isp_from_its_own_numbers_fixed_s'] = report['reported_impulse_fixed_Ns'] / (report['reported_propellant_kg'] * G0)
report['reported_isp_from_its_own_numbers_adaptive_s'] = report['reported_impulse_adaptive_Ns'] / (report['reported_propellant_kg'] * G0)
report['this_run_isp_fixed_s'] = res['fixed']['effective_isp_s']
report['this_run_isp_adaptive_s'] = res['adaptive']['effective_isp_s']
report['this_run_propellant_kg'] = m_sizing
report['report_impulse_rescaled_to_this_run_propellant_fixed_Ns'] = report['reported_impulse_fixed_Ns'] * m_sizing / report['reported_propellant_kg']
report['report_impulse_rescaled_to_this_run_propellant_adaptive_Ns'] = report['reported_impulse_adaptive_Ns'] * m_sizing / report['reported_propellant_kg']
out = dict(tag=tag, grainN=N, sizingIspS=info['sizingIspS'], sizingImpulseNs=info['impulseSizing'], burnTimeS=info['burnTime'], mass=mass, impulse=res,
           reference_ideal=ref, mass_history=hist, comparison_with_report=report, apogeeKm=dict(fixed=info['apogeeFixedKm'], adaptive=info['apogeeAdaptiveKm']),
           burnoutAltitudeKm=dict(fixed=info['burnoutAltFixedKm'], adaptive=info['burnoutAltAdaptiveKm']))
json.dump(out, open(f'motor_balance_{tag}.json', 'w'), indent=1, default=float)
keys = list(series)
np.savetxt(f'motor_balance_timeseries_{tag}.csv', np.column_stack([series[k] for k in keys]), delimiter=',', header=','.join(keys), comments='')
print(json.dumps(out, indent=1, default=float))
