import sys
import os
sys.path.insert(0, os.path.abspath("."))
import numpy as np
import primary_mission_config as pmc
import nozzle_sim_21_v4_evidence as sim
from test_phase1_remediation import get_base_params

params = get_base_params()
env = sim.build_environment(params)
res = sim.compare_nozzles(params)

fl = res['fixed']['flight']['_flight']
print('Backend:', res['fixed']['flight']['_backend'])
t_b = float(params.get('burnTime', 47.3897))
print(f'At t={t_b:.2f}s (burnout):')
vx = float(fl.vx(t_b))
vy = float(fl.vy(t_b))
vz = float(fl.vz(t_b))
v_xy = np.hypot(vx, vy)
v_tot = float(fl.speed(t_b))
print(f'  vx={vx:.2f}, vy={vy:.2f}, vz={vz:.2f}, v_xy={v_xy:.2f}, v_tot={v_tot:.2f} m/s')
h_b = float(fl.z(t_b)) - params['elevation']
print(f'  Altitude at burnout: {h_b/1e3:.2f} km')
g_b = sim.gravity_at(h_b + params['elevation'])
delta_h = (v_xy**2) / (2 * g_b)
print(f'  Horizontal kinetic energy deficit: Delta_h = v_xy^2 / (2*g_b) = {delta_h/1e3:.2f} km')
apogee_6dof = res['fixed']['apogee']
print(f'  6DOF apogee: {apogee_6dof/1e3:.2f} km')
print(f'  Equivalent vertical apogee: {(apogee_6dof + delta_h)/1e3:.2f} km')

# Now run 1DOF with identical thrust curve and identical drag table
thrust_t = res['dataset']['time']
thrust_F = res['dataset']['fixedTotalThrust']
prop_mass = float(res['ispReconciliation']['propellantMassKg'])
prop_mdot = (thrust_t, res['dataset']['massFlowRate'])
mach_drag_table = sim.build_mach_drag_table(params['cd'])
traj_1dof = sim._ballistic_1dof(params, thrust_t, thrust_F, prop_mass,
                                drag_table=mach_drag_table,
                                propellant_mdot=prop_mdot)
apogee_1dof = traj_1dof['apogee']
print(f'  1DOF apogee: {apogee_1dof/1e3:.2f} km')
print(f'  Difference (6DOF equiv vs 1DOF): {((apogee_6dof + delta_h) - apogee_1dof)/1e3:.2f} km ({abs((apogee_6dof + delta_h) - apogee_1dof)/apogee_1dof*100:.3f}%)')
print(f'  Raw difference (6DOF raw vs 1DOF): {(apogee_6dof - apogee_1dof)/1e3:.2f} km ({abs(apogee_6dof - apogee_1dof)/apogee_1dof*100:.3f}%)')

idx = np.argmin(np.abs(traj_1dof['t'] - t_b))
print(f'At burnout (t={t_b:.2f}s):')
print(f'  6DOF: h={h_b/1e3:.3f} km, vz={vz:.3f} m/s, vtot={v_tot:.3f} m/s')
print(f'  1DOF: h={traj_1dof["altitude"][idx]/1e3:.3f} km, v={traj_1dof["velocity"][idx]:.3f} m/s')

# Integrate purely from burnout in vacuum to see coast height
# Potential energy in inverse square field:
# U(r) = -mu / r, E = 1/2 v^2 - mu / r = -mu / (R_E + h_apogee)
# => 1 / (R_E + h_apogee) = 1 / (R_E + h_b) - v^2 / (2 * mu)
mu = sim.G0 * (sim.EARTH_RADIUS_M ** 2)
r_b_6 = sim.EARTH_RADIUS_M + h_b + params['elevation']
E_6_tot = 0.5 * (v_tot**2) - mu / r_b_6
r_ap_6_tot = -mu / E_6_tot
h_ap_6_calc_tot = r_ap_6_tot - sim.EARTH_RADIUS_M - params['elevation']

E_6_z = 0.5 * (vz**2) - mu / r_b_6
r_ap_6_z = -mu / E_6_z
h_ap_6_calc_z = r_ap_6_z - sim.EARTH_RADIUS_M - params['elevation']

h_b_1 = traj_1dof['altitude'][idx]
v_b_1 = traj_1dof['velocity'][idx]
r_b_1 = sim.EARTH_RADIUS_M + h_b_1 + params['elevation']
E_1 = 0.5 * (v_b_1**2) - mu / r_b_1
r_ap_1 = -mu / E_1
h_ap_1_calc = r_ap_1 - sim.EARTH_RADIUS_M - params['elevation']

print('\nVacuum 2-Body Coast Analytical Apogee from burnout conditions:')
print(f'  6DOF (v_tot): h_ap = {h_ap_6_calc_tot/1e3:.2f} km')
print(f'  6DOF (v_z):   h_ap = {h_ap_6_calc_z/1e3:.2f} km (RocketPy simulated apogee: {apogee_6dof/1e3:.2f} km)')
print(f'  1DOF (v_1):   h_ap = {h_ap_1_calc/1e3:.2f} km (1DOF simulated apogee: {apogee_1dof/1e3:.2f} km)')

print('\nt | z_6 (km) | z_1 (km) | rho_6 | rho_1 | cd_6 | cd_1 | Fd_6 (N) | Fd_1 (N)')
for t in [5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0]:
    z_6 = float(fl.z(t))
    z_1 = float(np.interp(t, traj_1dof['t'], traj_1dof['altitude'])) + params['elevation']
    v_6 = float(fl.speed(t))
    v_1 = float(np.interp(t, traj_1dof['t'], traj_1dof['velocity']))
    rho_6 = float(fl.env.density(z_6))
    rho_1 = float(sim._isa_density(z_1))
    d_6 = float(fl.aerodynamic_drag(t))
    A_ref = np.pi * (params['diameter']/2.0)**2
    cd_6 = d_6 / max(0.5 * rho_6 * (v_6**2) * A_ref, 1e-9)
    d_1 = 0.5 * rho_1 * (v_1**2) * params['cd'] * A_ref
    cd_1 = params['cd']
    print(f'{t:4.1f} | {z_6/1e3:8.2f} | {z_1/1e3:8.2f} | {rho_6:9.3e} | {rho_1:9.3e} | {cd_6:6.3f} | {cd_1:6.3f} | {d_6:9.1f} | {d_1:9.1f}')
