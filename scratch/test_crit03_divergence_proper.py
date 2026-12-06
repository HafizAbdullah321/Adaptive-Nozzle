import sys
import os
import math
sys.path.insert(0, os.path.abspath("."))
import numpy as np
import primary_mission_config as pmc
import nozzle_sim_21_v4_evidence as sim
from test_phase1_remediation import get_base_params

alpha_deg = 15.0
lam = 0.5 * (1.0 + math.cos(math.radians(alpha_deg)))
print(f"Geometric conical divergence factor: lambda = {lam:.8f} (-{(1-lam)*100:.3f}% momentum loss)")

# 1. Baseline: lambda = 1.0 (ideal parallel flow)
p_ideal = get_base_params()
p_ideal["dryMass"] = 60.0
p_ideal["actuatorMass"] = 0.0
res_ideal = sim.compare_nozzles(p_ideal, max_iterations=2, force_1dof=True)
h_ideal = res_ideal["fixed"]["apogee"] / 1000.0
isp_ideal = res_ideal["ispReconciliation"]["fixedDeliveredEffectiveIspS"]
imp_ideal = res_ideal["impulseFixed"]

# 2. Conical Divergence applied strictly to nozzle momentum thrust (ve_eff = lambda, mdot uncorrupted)
p_conical = get_base_params()
p_conical["dryMass"] = 60.0
p_conical["actuatorMass"] = 0.0
p_conical["nozzleVeEfficiency"] = lam  # scales Ve in compute_variable_nozzle_state, does NOT corrupt mdot

res_conical = sim.compare_nozzles(p_conical, max_iterations=2, force_1dof=True)
h_conical = res_conical["fixed"]["apogee"] / 1000.0
isp_conical = res_conical["ispReconciliation"]["fixedDeliveredEffectiveIspS"]
imp_conical = res_conical["impulseFixed"]

print("\n--- RESULTS: IDEAL PARALLEL VS REAL CONICAL DIVERGENCE ---")
print(f"Ideal 1D (lambda=1.0):   Apogee = {h_ideal:.3f} km | Isp = {isp_ideal:.2f} s | Impulse = {imp_ideal:,.1f} N*s")
print(f"Conical (lambda={lam:.4f}): Apogee = {h_conical:.3f} km | Isp = {isp_conical:.2f} s | Impulse = {imp_conical:,.1f} N*s")

delta_h = h_conical - h_ideal
delta_isp = isp_conical - isp_ideal
delta_imp = imp_conical - imp_ideal
pct_imp = (delta_imp / imp_ideal) * 100.0

print(f"\nDelta Apogee:  {delta_h:+.3f} km ({(delta_h/h_ideal)*100:+.2f}%)")
print(f"Delta Isp:     {delta_isp:+.2f} s ({(delta_isp/isp_ideal)*100:+.2f}%)")
print(f"Delta Impulse: {delta_imp:,.1f} N*s ({pct_imp:+.3f}%)")
print(f"Expected momentum scaling: -{(1-lam)*100:.3f}%")

# Adaptive comparison
p_adapt_ideal = get_base_params()
p_adapt_ideal["dryMass"] = 60.0
p_adapt_ideal["actuatorMass"] = 8.310
res_a_ideal = sim.compare_nozzles(p_adapt_ideal, max_iterations=2, force_1dof=True)

p_adapt_conical = get_base_params()
p_adapt_conical["dryMass"] = 60.0
p_adapt_conical["actuatorMass"] = 8.310
p_adapt_conical["nozzleVeEfficiency"] = lam
res_a_conical = sim.compare_nozzles(p_adapt_conical, max_iterations=2, force_1dof=True)

h_f_i = res_a_ideal["fixed"]["apogee"] / 1e3
h_a_i = res_a_ideal["adaptive"]["apogee"] / 1e3
gain_i = h_a_i - h_f_i

h_f_c = res_a_conical["fixed"]["apogee"] / 1e3
h_a_c = res_a_conical["adaptive"]["apogee"] / 1e3
gain_c = h_a_c - h_f_c

print("\n--- ADAPTIVE NOZZLE GAIN COMPARISON (Actuator Mass = 8.310 kg) ---")
print(f"Ideal 1D: Fixed = {h_f_i:.2f} km, Adaptive = {h_a_i:.2f} km, Net Gain = {gain_i:+.2f} km ({(gain_i/h_f_i)*100:+.2f}%)")
print(f"Conical:  Fixed = {h_f_c:.2f} km, Adaptive = {h_a_c:.2f} km, Net Gain = {gain_c:+.2f} km ({(gain_c/h_f_c)*100:+.2f}%)")


