"""lock_probe.py
Probe script used by test_motor_balance.py to test grain count pinning and call-order independence.
"""
import importlib.util
import json
import sys

sim_path = sys.argv[1]
mode = sys.argv[2]
pinned_n = int(sys.argv[3])

module_name = "sim_mod"
spec = importlib.util.spec_from_file_location(module_name, sim_path)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Could not load module spec from {sim_path}")
ns = importlib.util.module_from_spec(spec)
sys.modules[module_name] = ns
spec.loader.exec_module(ns)

p_seed = ns.resolve_design_point(dict(ns.SEA_LEVEL_75KM_PRESET))

if mode == "seed_first":
    ns.configure_motor_model(p_seed)
    d_seed = ns.bates_design(p_seed["impulse"] / (p_seed["isp"] * ns.G0), p_seed["burnTime"])

    p_derived = dict(p_seed)
    p_derived["motorGrainCount"] = pinned_n
    ns.configure_motor_model(p_derived)
    d_derived = ns.bates_design(616749.44 / (230.0 * ns.G0), 53.0738)
    print(json.dumps(d_derived))
elif mode == "derived_first":
    p_derived = dict(p_seed)
    p_derived["motorGrainCount"] = pinned_n
    ns.configure_motor_model(p_derived)
    d_derived = ns.bates_design(616749.44 / (230.0 * ns.G0), 53.0738)

    ns.configure_motor_model(p_seed)
    d_seed = ns.bates_design(p_seed["impulse"] / (p_seed["isp"] * ns.G0), p_seed["burnTime"])
    print(json.dumps(d_derived))
