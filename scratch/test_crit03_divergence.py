import sys
import os
import math
sys.path.insert(0, os.path.abspath("."))
import numpy as np
import primary_mission_config as pmc
import nozzle_sim_21_v4_evidence as sim
from test_phase1_remediation import get_base_params

def conical_divergence_factor(half_angle_deg):
    alpha = math.radians(float(half_angle_deg))
    return 0.5 * (1.0 + math.cos(alpha))

alpha_deg = 15.0
lam = conical_divergence_factor(alpha_deg)
print(f"Conical divergence factor for alpha = {alpha_deg:.1f} deg:")
print(f"  lambda = (1 + cos({alpha_deg} deg)) / 2 = {lam:.8f}")
print(f"  Theoretical momentum loss: {(1.0 - lam)*100:.3f}%")

# Baseline params (ideal 1D parallel flow: lambda = 1.0)
params_ideal = get_base_params()
params_ideal["dryMass"] = 60.0
params_ideal["actuatorMass"] = 0.0

res_ideal = sim.compare_nozzles(params_ideal, max_iterations=2, force_1dof=True)
h_ideal_fixed = res_ideal["fixed"]["apogee"] / 1000.0
isp_ideal_fixed = res_ideal["ispReconciliation"]["fixedDeliveredEffectiveIspS"]
imp_ideal_fixed = res_ideal["impulseFixed"]

print("\n--- IDEAL 1D NOZZLE (lambda = 1.000000) ---")
print(f"  Fixed apogee:            {h_ideal_fixed:.3f} km")
print(f"  Fixed delivered Isp:     {isp_ideal_fixed:.2f} s")
print(f"  Fixed total impulse:     {imp_ideal_fixed:,.1f} N*s")

# Real Conical Nozzle (lambda = 0.982963)
params_conical = get_base_params()
params_conical["dryMass"] = 60.0
params_conical["actuatorMass"] = 0.0
params_conical["nozzleVeEfficiency"] = lam
params_conical["nozzleDivergenceLoss"] = lam

res_conical = sim.compare_nozzles(params_conical, max_iterations=2, force_1dof=True)
h_conical_fixed = res_conical["fixed"]["apogee"] / 1000.0
isp_conical_fixed = res_conical["ispReconciliation"]["fixedDeliveredEffectiveIspS"]
imp_conical_fixed = res_conical["impulseFixed"]

print(f"\n--- REAL CONICAL NOZZLE (lambda = {lam:.6f}) ---")
print(f"  Fixed apogee:            {h_conical_fixed:.3f} km")
print(f"  Fixed delivered Isp:     {isp_conical_fixed:.2f} s")
print(f"  Fixed total impulse:     {imp_conical_fixed:,.1f} N*s")

delta_h = h_conical_fixed - h_ideal_fixed
delta_isp = isp_conical_fixed - isp_ideal_fixed
delta_imp = imp_conical_fixed - imp_ideal_fixed

print("\n--- DELTA / SCIENTIFIC IMPACT OF CONICAL DIVERGENCE LOSS ---")
print(f"  Apogee penalty:          {delta_h:+.3f} km ({delta_h/h_ideal_fixed*100:+.2f}%)")
print(f"  Isp deficit:             {delta_isp:+.2f} s ({delta_isp/isp_ideal_fixed*100:+.2f}%)")
print(f"  Impulse deficit:         {delta_imp:,.1f} N*s ({delta_imp/imp_ideal_fixed*100:+.2f}%)")

