"""Fast Phase 1 checks (no trajectory root-finding). Runs in <2s."""
import sys, os, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nozzle_sim_21_v4_evidence as ns

PASS = True

def check(name, cond, detail=""):
    global PASS
    status = "PASS" if cond else "FAIL"
    if not cond:
        PASS = False
    print("  [" + status + "] " + name + (": " + detail if detail else ""))

print("=== Phase 1 Fast Checks ===")

# Test 1: Order independence
print("\nT1: Order Independence")
p = ns.resolve_design_point(dict(ns.SEA_LEVEL_75KM_PRESET))
ns.configure_motor_model(p)

dA_1 = ns.bates_design(622406.8 / (230.0 * ns.G0), 53.544)
tcA_1 = ns.build_thrust_curve(622406.8, 53.544)
dB_1 = ns.bates_design(700000.0 / (230.0 * ns.G0), 60.0)
tcB_1 = ns.build_thrust_curve(700000.0, 60.0)

dB_2 = ns.bates_design(700000.0 / (230.0 * ns.G0), 60.0)
tcB_2 = ns.build_thrust_curve(700000.0, 60.0)
dA_2 = ns.bates_design(622406.8 / (230.0 * ns.G0), 53.544)
tcA_2 = ns.build_thrust_curve(622406.8, 53.544)

check("Motor A N same regardless of order", dA_1["N"] == dA_2["N"] == 7,
      "got " + str(dA_1["N"]) + " vs " + str(dA_2["N"]))
check("Motor B N same regardless of order", dB_1["N"] == dB_2["N"] == 8,
      "got " + str(dB_1["N"]) + " vs " + str(dB_2["N"]))
check("Motor A L matches (1e-12)", math.isclose(dA_1["L"], dA_2["L"], rel_tol=1e-12))
check("Motor A Fref matches (1e-12)", math.isclose(tcA_1["Fref"], tcA_2["Fref"], rel_tol=1e-12))
check("Motor B L matches (1e-12)", math.isclose(dB_1["L"], dB_2["L"], rel_tol=1e-12))
check("Motor B Fref matches (1e-12)", math.isclose(tcB_1["Fref"], tcB_2["Fref"], rel_tol=1e-12))

# Test 2: Explicit parameterization
print("\nT2: Explicit Parameterization")
p5 = dict(p); p5["motorGrainCount"] = 5
ns.configure_motor_model(p5)
d5 = ns.bates_design(616749.44 / (230.0 * ns.G0), 53.0738)
check("configure_motor_model(N=5) pins grain count", d5["N"] == 5, "got " + str(d5["N"]))

p7 = dict(p); p7["motorGrainCount"] = 7
ns.configure_motor_model(p7)
d7 = ns.bates_design(622406.8 / (230.0 * ns.G0), 53.544)
check("configure_motor_model(N=7) pins grain count", d7["N"] == 7, "got " + str(d7["N"]))

d6 = ns.bates_design(622406.8 / (230.0 * ns.G0), 53.544, grain_count=6)
check("bates_design(grain_count=6) overrides", d6["N"] == 6, "got " + str(d6["N"]))

# Test 3: Baseline fidelity
print("\nT3: Baseline Fidelity (motor_baseline_pre_phase1.json)")
base_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "motor_baseline_pre_phase1.json")
if os.path.exists(base_path):
    base = json.load(open(base_path))
    ns.configure_motor_model(p)
    d_seed = ns.bates_design(p["impulse"] / (p["isp"] * ns.G0), p["burnTime"])
    tc_seed = ns.build_thrust_curve(p["impulse"], p["burnTime"])
    b = base["unpinned_seed"]
    check("Seed N matches baseline", d_seed["N"] == b["N"], str(d_seed["N"]) + " vs " + str(b["N"]))
    check("Seed L matches baseline 1e-12", math.isclose(d_seed["L"], b["L"], rel_tol=1e-12))
    check("Seed r0 matches baseline 1e-12", math.isclose(d_seed["r0"], b["r0"], rel_tol=1e-12))
    check("Seed web matches baseline 1e-12", math.isclose(d_seed["web"], b["web"], rel_tol=1e-12))
    check("Seed Fref matches baseline 1e-12", math.isclose(tc_seed["Fref"], b["Fref"], rel_tol=1e-12))
    check("Seed mOutRawKg matches baseline 1e-12",
          math.isclose(tc_seed["mOutRawKg"], b["mOutRawKg"], rel_tol=1e-12))

    p7b = dict(p); p7b["motorGrainCount"] = 7
    ns.configure_motor_model(p7b)
    d7b = ns.bates_design(622406.8 / (230.0 * ns.G0), 53.544)
    tc7b = ns.build_thrust_curve(622406.8, 53.544)
    b7 = base["pinned_7"]
    check("Pinned-7 N matches baseline", d7b["N"] == b7["N"])
    check("Pinned-7 L matches baseline 1e-12", math.isclose(d7b["L"], b7["L"], rel_tol=1e-12))
    check("Pinned-7 Fref matches baseline 1e-12", math.isclose(tc7b["Fref"], b7["Fref"], rel_tol=1e-12))

    p5b = dict(p); p5b["motorGrainCount"] = 5
    ns.configure_motor_model(p5b)
    d5b = ns.bates_design(616749.44 / (230.0 * ns.G0), 53.0738)
    tc5b = ns.build_thrust_curve(616749.44, 53.0738)
    b5 = base["pinned_5"]
    check("Pinned-5 N matches baseline", d5b["N"] == b5["N"])
    check("Pinned-5 L matches baseline 1e-12", math.isclose(d5b["L"], b5["L"], rel_tol=1e-12))
    check("Pinned-5 Fref matches baseline 1e-12", math.isclose(tc5b["Fref"], b5["Fref"], rel_tol=1e-12))
else:
    print("  [SKIP] motor_baseline_pre_phase1.json not found")

print("")
if PASS:
    print("=== ALL PASSED ===")
else:
    print("=== SOME FAILED ===")
sys.exit(0 if PASS else 1)
