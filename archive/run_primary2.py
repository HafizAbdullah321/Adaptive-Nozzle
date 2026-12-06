import importlib.util, sys, time, pickle, numpy as np
which,mode,pfile,tag=sys.argv[1:5]
path={"v2":"nozzle_sim_21_v2.py","old":"nozzle_sim_21_original.py"}[which]
spec=importlib.util.spec_from_file_location("ns",path); ns=importlib.util.module_from_spec(spec); sys.modules["ns"]=ns; spec.loader.exec_module(ns)
t0=time.time()
if mode=="derive":
    p=ns.resolve_design_point(ns.SEA_LEVEL_75KM_PRESET); ns.configure_nozzle_models(p); p=ns.derive_mission_parameters(p)
    pickle.dump(p,open(pfile,"wb")); print("derived impulse",p["impulse"],"burnTime",p["burnTime"],"dry",p["dryMass"],"mp0",p["impulse"]/(ns.sizing_isp(p)*ns.G0),"AR0",p["AR0"],"wall",round(time.time()-t0,1)); sys.exit()
p=pickle.load(open(pfile,"rb")); ns.configure_nozzle_models(p)
r=ns.compare_nozzles(p,max_iterations=10,force_1dof=(mode=="1dof"))
def clean(d): return {k:clean(v) for k,v in d.items() if not str(k).startswith("_flight")} if isinstance(d,dict) else d
pickle.dump(clean(r),open(f"prim2_{tag}_{which}_{mode}.pkl","wb"))
print(which,mode,tag,"wall",round(time.time()-t0,1),"impF",r["impulseFixed"],"impA",r["impulseAdaptive"],"apF",r["fixed"]["apogee"],"apA",r["adaptive"]["apogee"])
