import importlib.util, sys, pickle, json, numpy as np, time
pfile,tag=sys.argv[1:3]
import actuator_feasibility as af
spec=importlib.util.spec_from_file_location("ns","nozzle_sim_21_v2.py"); ns=importlib.util.module_from_spec(spec); sys.modules["ns"]=ns; spec.loader.exec_module(ns)
G0=ns.G0; P=pickle.load(open(pfile,"rb")); ns.configure_nozzle_models(P)
env=af.mechanically_usable_armax(ns,P,float(P["AR0"]),actuator_torque_nm=P.get("servoTorqueNm"),hinge_offset_m=P.get("hingeOffsetM"))
mech=float(env["maximumMechanicallyFeasibleAR"]); print("AR0",P["AR0"],"configured ARmax",P["ARmax"],"physicalARmax",env["physicalARmax"],"mechanically feasible max AR",mech,"status",env["physicalValidationStatus"],"checks",env["checks"],flush=True)
mp0=P["impulse"]/(ns.sizing_isp(P)*G0); out={"AR0":float(P["AR0"]),"configured_ARmax":float(P["ARmax"]),"mechanical_max_AR":mech,"mechanical_status":str(env["physicalValidationStatus"])}
def metrics(r,label,ARexp):
    d=r["dataset"]; t=np.asarray(d["time"]); F=np.asarray(d["fixedTotalThrust"]); I=float(np.trapezoid(F,t)); fl=r["fixed"]["flight"]; ar=np.asarray(d["fixedAreaRatio"])
    return dict(label=label,AR_requested=ARexp,AR_in_dataset_min=float(ar.min()),AR_in_dataset_max=float(ar.max()),impulse=I,mean_thrust=I/t[-1],peak_thrust=float(F.max()),isp=I/(mp0*G0),
        prop_consumed=float(np.trapezoid(np.asarray(d["massFlowRate"]),t)),burn_s=float(t[-1]),vmax=float(r["fixed"]["maxVelocity"]),v_burnout=float(np.interp(t[-1],fl["t"],fl["velocity"])),apogee_km=float(r["fixed"]["apogee"])/1e3)
for lab,AR in (("fixed_at_AR0",float(P["AR0"])),("C1_fixed_at_configured_ARmax",float(P["ARmax"])),("C2_fixed_at_mechanical_max_AR",mech)):
    p=dict(P)
    if lab!="fixed_at_AR0": p["AR0"]=AR; p["ARmax"]=AR      # degenerate adaptive range -> fixed result comes from the SAME compare_nozzles machinery
    t0=time.time(); r=ns.compare_nozzles(p,max_iterations=10,force_1dof=True); out[lab]=metrics(r,lab,AR); out[lab]["wall_s"]=round(time.time()-t0,1)
    print(lab,json.dumps({k:(round(v,3) if isinstance(v,float) else v) for k,v in out[lab].items()}),flush=True)
json.dump(out,open(f"expC_{tag}.json","w"),indent=1)
