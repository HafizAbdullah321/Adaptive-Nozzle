"""Sensitivity and uncertainty study (validation plan stage 3). Separate from the simulator; changes no source parameter.
Fixes the sized vehicle (derive_mission_parameters once), then perturbs UNCERTAIN inputs one at a time and by Latin hypercube,
on the 1-DOF backend. Ranges are illustrative engineering spreads, NOT measured uncertainties."""
import importlib.util, sys, time, json, math, numpy as np
spec = importlib.util.spec_from_file_location('ns', 'nozzle_sim_21_v4_evidence.py'); ns = importlib.util.module_from_spec(spec)
sys.modules['ns'] = ns; spec.loader.exec_module(ns)
OUT = 'sens_results.json'
t0 = time.time()
p = ns.resolve_design_point(dict(ns.SEA_LEVEL_75KM_PRESET)); ns.configure_nozzle_models(p)
p = ns.derive_mission_parameters(p)
print('PRELUDE burnTime %.4f impulse %.1f (%.0fs)' % (p['burnTime'], p['impulse'], time.time() - t0), flush=True)
results = []
def grain_n():
    try:
        return int(ns.build_thrust_curve(p['impulse'], p['burnTime'])['design']['N'])
    except Exception as e:
        return f'unavailable ({type(e).__name__})'
def run(label, over, kind):
    q = dict(p); q.update(over); ns.configure_nozzle_models(q)
    t1 = time.time()
    r = ns.compare_nozzles(q, max_iterations=10, force_1dof=True)
    f, a = float(r['fixed']['apogee']), float(r['adaptive']['apogee'])
    rec = dict(label=label, kind=kind, over=over, fixedKm=f / 1e3, adaptiveKm=a / 1e3, gainPct=100 * (a - f) / f,
               impulseFixed=float(r['impulseFixed']), impulseAdaptive=float(r['impulseAdaptive']),
               actuatorMass=float(r.get('actuatorMass', 0.0)), converged=bool(r['coupling']['converged']), seconds=round(time.time() - t1, 1))
    results.append(rec); json.dump(dict(prelude=dict(burnTime=p['burnTime'], impulse=p['impulse']), runs=results), open(OUT, 'w'), indent=1)
    print('%-34s fixed %.1f adaptive %.1f gain %+.3f%% conv %s (%ss)' % (label, rec['fixedKm'], rec['adaptiveKm'], rec['gainPct'], rec['converged'], rec['seconds']), flush=True)
    ns.configure_nozzle_models(p)
    return rec
base = run('baseline (regression)', {}, 'baseline'); print('grain count after baseline:', grain_n(), flush=True)
am0 = base['actuatorMass']
oat = [
 ('ve_eff 0.97', {'nozzleVeEfficiency': 0.97}), ('ve_eff 0.94', {'nozzleVeEfficiency': 0.94}),
 ('cd x0.8', {'cd': p['cd'] * 0.8}), ('cd x1.2', {'cd': p['cd'] * 1.2}),
 ('wall T 900 K', {'nozzleWallTempK': 900.0}), ('wall T 1500 K', {'nozzleWallTempK': 1500.0}),
 ('dryMass -3 kg', {'dryMass': p['dryMass'] - 3.0}), ('dryMass +3 kg', {'dryMass': p['dryMass'] + 3.0}),
 ('actuatorMass +2 kg', {'actuatorMass': am0 + 2.0}), ('actuatorMass +4 kg', {'actuatorMass': am0 + 4.0}),
 ('maxRate 0.00134 (servo-limited)', {'maxRate': 0.00134}), ('ARmax 80', {'ARmax': 80.0}),
]
for lab, over in oat:
    try: run(lab, over, 'oat')
    except Exception as e: print('FAILED', lab, type(e).__name__, e, flush=True); results.append(dict(label=lab, kind='oat', over=over, error=f'{type(e).__name__}: {e}'))
# Latin hypercube, 12 samples, 6 uncertain inputs
rs = np.random.RandomState(20261015); n = 12
u = np.column_stack([(rs.permutation(n) + rs.rand(n)) / n for _ in range(6)])
for i in range(n):
    over = {'nozzleVeEfficiency': 0.94 + 0.06 * u[i, 0], 'cd': p['cd'] * (0.8 + 0.4 * u[i, 1]), 'dryMass': p['dryMass'] - 3 + 6 * u[i, 2],
            'actuatorMass': am0 + 3.0 * u[i, 3], 'nozzleWallTempK': 900 + 600 * u[i, 4], 'maxRate': float(math.exp(math.log(0.00134) + (math.log(0.02) - math.log(0.00134)) * u[i, 5]))}
    try: run('LHS %02d' % i, {k: float(v) for k, v in over.items()}, 'lhs')
    except Exception as e: print('FAILED LHS', i, type(e).__name__, e, flush=True); results.append(dict(label='LHS %02d' % i, kind='lhs', over=over, error=f'{type(e).__name__}: {e}'))
for lab, over in (('burnRateA x0.9', {'burnRateA': p['burnRateA'] * 0.9}), ('burnRateA x1.1', {'burnRateA': p['burnRateA'] * 1.1})):
    try: run(lab, over, 'oat-last')
    except Exception as e: print('FAILED', lab, type(e).__name__, e, flush=True)
print('grain count after burnRateA runs:', grain_n(), flush=True)
run('baseline (post-run, state drift check)', {}, 'baseline-post')
print('grain count at end:', grain_n(), flush=True)
print('DONE total %.0fs' % (time.time() - t0), flush=True)
