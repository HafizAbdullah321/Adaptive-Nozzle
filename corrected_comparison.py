"""Original (legacy) versus CORRECTED actuator model on the same pinned five-grain 1-DOF mission. Nothing is tuned: the corrections are the three
verified defects (area-rate to stroke-rate conversion, rate-limit units, gas state of the insert load). Geometry, drivetrain and ratings are the code's
own defaults in both runs, so neither result is a statement about real hardware."""
import importlib.util
import json
import sys

import numpy as np

spec = importlib.util.spec_from_file_location('ns', 'nozzle_sim_21_v4_evidence.py')
if spec is None or spec.loader is None:
    raise RuntimeError("Could not load nozzle_sim_21_v4_evidence.py")
ns = importlib.util.module_from_spec(spec)
sys.modules['ns'] = ns
spec.loader.exec_module(ns)
import adaptive_feasibility_gate as g

out = {}
for mode in ('legacy', 'corrected', 'corrected_fixed_lever'):
    p = ns.resolve_design_point(dict(ns.SEA_LEVEL_75KM_PRESET))
    p['motorGrainCount'] = 5
    p.update(burnTime=53.0737768837782, impulse=616749.4404538547)
    if mode.startswith('corrected'):
        p['actuatorCorrected'] = True
    if mode == 'corrected_fixed_lever':   # the static model's own lever convention: half the FULL stroke (a mechanism dimension), not half the instantaneous stroke
        p['insertLeverArmM'] = ns.compute_three_insert_geometry(p, p['AR0'], p['ARmax'])['slantStrokeM'] / 2.0
    ns.configure_nozzle_models(p)
    r = ns.compare_nozzles(dict(p), max_iterations=10, force_1dof=True)
    hm = r['hardwareModel']
    fa = hm['flightActuator']
    ds = r['dataset']
    T = np.asarray(fa['insertTorqueNm'])
    A = np.asarray(fa['availableTorqueNm'])
    sf = float(fa['safetyFactor'])
    t = np.asarray(ds['time'])
    area_rate = np.asarray(fa['rate'])
    ar = np.asarray(ds['adaptiveAreaRatio'])
    gate = g.evaluate_feasibility_gate(r, p, ns)
    out[mode] = {'impulseFixed': float(r['impulseFixed']), 'impulseAdaptive': float(r['impulseAdaptive']), 'apogeeFixedKm': float(r['fixed']['apogee']) / 1e3, 'apogeeAdaptiveKm': float(r['adaptive']['apogee']) / 1e3,
      'gainPct': 100 * (float(r['adaptive']['apogee']) / float(r['fixed']['apogee']) - 1), 'converged': bool(r['coupling']['converged']),
      'peakTorqueNm': float(T.max()), 'timeOfPeakS': float(t[T[:, 0].argmax()]), 'minAvailableNm': float(A.min()), 'safetyFactor': sf, 'torqueMargin': float(A.min() / (T.max() * sf)),
      'torqueValidation': bool(fa['torqueValidation']), 'powerValidation': bool(fa['powerValidation']), 'currentValidation': bool(fa['currentValidation']),
      'peakPowerW': float(np.max(fa['requiredPowerW'])), 'peakCurrentA': float(np.max(fa['requiredCurrentA'])),
      'hardwareRateSatFrac': float(np.mean(fa['hardwareRateSaturated'])), 'areaRateSatFrac': float(np.mean(fa['rateSaturated'])), 'peakAreaRateM2s': float(np.abs(area_rate).max()),
      'fracAtARmax': float(np.mean(ar >= p['ARmax'] * 0.9999)), 'maxAR': float(ar.max()),
      'staticMargin': float(hm['torqueMargin']), 'staticAreaRateCapabilityM2s': float(hm['effectiveMaxRateM2PerS']), 'staticPowerW': float(hm.get('requiredPowerW', float('nan'))),
      'gateOverall': gate['overall'], 'gate': {c['id']: c['status'] for c in gate['stage1Checks']}}
    print(mode, json.dumps(out[mode]), flush=True)
with open('corrected_comparison.json', 'w', encoding='utf-8') as f_out:
    json.dump(out, f_out, indent=1)
