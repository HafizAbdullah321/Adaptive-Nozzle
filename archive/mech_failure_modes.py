import importlib.util, sys, json, math, pickle, time, warnings, numpy as np
warnings.filterwarnings("ignore")
spec=importlib.util.spec_from_file_location("ns","nozzle_sim_21_v4.py"); ns=importlib.util.module_from_spec(spec); sys.modules["ns"]=ns; spec.loader.exec_module(ns)
OUT="/mnt/user-data/outputs/v8_mechanical_analyses"; G0=ns.G0
base=pickle.load(open("cmp4_base_6dof.pkl","rb")); P=base["params"]; P["separationThrustCap"]="attached_net"; ns.configure_nozzle_models(P); d=base["dataset"]
At=P["At"]; AR0=P["AR0"]; Ve0=ns.sizing_isp(P)*G0; mp0=P["impulse"]/Ve0; gamma,Rg,Tc=P["gamma"],P["gasConst"],P.get("Tc",ns.TC_DEFAULT)
tc=ns.build_thrust_curve(P["impulse"],P["burnTime"]); t=tc["t"]; Fn=tc["F"]; mdot=Fn/Ve0; cs=ns.compute_characteristic_velocity(gamma,Rg,Tc); Pc=np.maximum(ns.compute_chamber_pressure_from_mdot(mdot,At,cs),1.0)
env=ns.build_environment(P); drag=ns.build_mach_drag_table(P["cd"]); DRY=P["dryMass"]+base["actuatorMass"]; Aact=np.asarray(d["adaptiveExitArea"]); A0=AR0*At
def run(Ae,dry=DRY,passes=10):
    p=dict(P); p["dryMass"]=dry; F=Fn.copy()
    for it in range(passes):
        fl=ns.rocketpy_trajectory(p,env,t,F,mp0,At,drag_table=drag,force_1dof=True,propellant_mdot=(t,mdot)); pa=ns.sample_pressure(fl,t)
        Fnew=ns.compute_nozzle_thrust(mdot,pa,Ae,At,Pc,Tc,Rg,gamma)["totalThrust"]; rel=float(np.max(np.abs(Fnew-F))/max(np.max(np.abs(F)),1.0)); F=Fnew
        if rel<1e-4 and it>0: break
    fl=ns.rocketpy_trajectory(p,env,t,F,mp0,At,drag_table=drag,force_1dof=True,propellant_mdot=(t,mdot)); return float(fl["apogee"])/1e3,float(ns.trapz(F,t)),float(F.max())
def freeze(tf): 
    Ae=Aact.copy(); k=int(np.searchsorted(t,tf)); Ae[k:]=Aact[min(k,len(t)-1)]; return Ae
R={"vehicle_dry_mass_kg":DRY,"method":"1-DOF, schedule replayed through the same Picard thrust/pressure loop; adaptive actual exit-area history from the converged run"}
t0=time.time(); ref,iref,_=run(Aact); R["replay_of_adaptive_schedule_apogee_km"]=ref; R["adaptive_converged_run_apogee_km"]=base["adaptive"]["apogee"]/1e3
cases={}
for tf in (2.0,5.0,15.0,30.0,45.0):
    a,i,_=run(freeze(tf)); cases[f"all three actuators freeze at t={tf:.0f} s (AR at that time: {Aact[min(int(np.searchsorted(t,tf)),len(t)-1)]/At:.1f})"]={"apogee_km":a,"loss_km":ref-a,"loss_pct":100*(ref-a)/ref,"impulse_Ns":i}; print("freeze",tf,round(a,2),round(time.time()-t0),flush=True)
for nm,frac in (("one insert stuck retracted, two follow (area-only approximation)",2/3),("two inserts stuck retracted, one follows (area-only approximation)",1/3),("no insert deploys (all stuck retracted)",0.0)):
    Ae=A0+frac*(Aact-A0); a,i,_=run(Ae); cases[nm]={"apogee_km":a,"loss_km":ref-a,"loss_pct":100*(ref-a)/ref,"impulse_Ns":i}; print(nm,round(a,2),round(time.time()-t0),flush=True)
R["cases"]=cases
R["not_modelled_in_these_cases"]=["side force and thrust-vector offset from an asymmetric exit (peak lateral force 4.3 kN if one insert is retracted, vs axial thrust of ~15-19 kN)","attitude response / loss of control","structural overload or jamming","hot-gas ingestion after seal or insert failure"]
json.dump(R,open(f"{OUT}/mech_failure_modes.json","w"),indent=1,default=float); print(json.dumps(R,indent=1,default=float)[:3500])
