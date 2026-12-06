import importlib.util, sys, json, inspect, pickle, csv, os, numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.integrate import simpson
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
TAGX=sys.argv[1] if len(sys.argv)>1 else "legacy"; OUT=f"/mnt/user-data/outputs/audit_v2_{TAGX}"; os.makedirs(OUT,exist_ok=True)
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec); sys.modules[name]=m; spec.loader.exec_module(m); return m
TAG=sys.argv[1] if len(sys.argv)>1 else "legacy"; WHICH=("new","old") if TAG=="legacy" else ("new",)
MODS={"new":load("nozzle_sim_21_v2.py","ns"),"old":load("nozzle_sim_21_original.py","ns_old")}
G0=MODS["new"].G0
# ---------------- instrumentation (analysis-only; files untouched) ----------------
def instrument_1dof(mod,trace):
    src=inspect.getsource(mod._ballistic_1dof)
    marker="        return dry_mass + propellant_mass * max(frac, 0.0)\n"; assert src.count(marker)==1
    src=src.replace("    def _mass(t):","    def _mass_raw(t):",1)
    src=src.replace(marker,marker+"\n    def _mass(t):\n        _v = _mass_raw(t)\n        _TRACE.append((float(t), float(_v)))\n        return _v\n",1)
    d=dict(mod.__dict__); d["_TRACE"]=trace; exec(src,d); mod._ballistic_1dof=d["_ballistic_1dof"]
from rocketpy.simulation.flight import Flight
_FL_ORIG={n:getattr(Flight,n) for n in ("u_dot","udot_rail1","udot_rail2","u_dot_generalized")}
def instrument_rp(mod,trace,dryinfo):
    """INTERCEPT the call the free-flight equations make: Flight.u_dot_generalized reads self.rocket.total_mass.get_value_opt(t)."""
    orig=mod.build_rocketpy_rocket
    def wrapped(*a,**k):
        r=orig(*a,**k); tm=r.total_mass; g=tm.get_value_opt
        def rec(t):
            v=g(t); trace.append((float(t),float(v),float(r.dry_mass))); return v
        tm.get_value_opt=rec; dryinfo["rocket_dry_mass"]=float(r.dry_mass); return r
    mod.build_rocketpy_rocket=wrapped
def patch_flight(trace):
    def make(name,o):
        def w(self,t,u,*a,**k):
            m=self.rocket.motor
            if name=="u_dot_generalized":      # free-flight 6-DOF: mass enters via rocket.total_mass(t)
                trace.append((float(t),float(self.rocket.total_mass.get_value_opt(t)),float(self.rocket.dry_mass)))
            elif m.burn_start_time < t < m.burn_out_time:   # rail phases / legacy u_dot: dry + motor.propellant_mass(t)
                trace.append((float(t),float(m.propellant_mass.get_value_opt(t))+float(self.rocket.dry_mass),float(self.rocket.dry_mass)))
            return o(self,t,u,*a,**k)
        return w
    for n,o in _FL_ORIG.items(): setattr(Flight,n,make(n,o))
def unpatch_flight():
    for n,o in _FL_ORIG.items(): setattr(Flight,n,o)
for k,m in MODS.items():
    m._orig_ballistic=m._ballistic_1dof; m._orig_build=m.build_rocketpy_rocket
def reset(m): m._ballistic_1dof=m._orig_ballistic; m.build_rocketpy_rocket=m._orig_build
# ---------------- helpers ----------------
def cumtrapz_nu(f,t): return np.concatenate([[0.0],np.cumsum(0.5*(f[1:]+f[:-1])*np.diff(t))])
def indep_cum(f,t,n=200001):
    tt=np.linspace(t[0],t[-1],n); ff=PchipInterpolator(t,f)(tt); c=np.concatenate([[0.0],np.cumsum(0.5*(ff[1:]+ff[:-1])*np.diff(tt))]); return tt,c
PK=lambda which,mode: (f"prim2_{TAG}_v2_{mode}.pkl" if which=="new" else f"prim_old_{mode}.pkl")
base=pickle.load(open(PK("new","1dof"),"rb")); P=base["params"]; mp0=P["impulse"]/(MODS["new"].sizing_isp(P)*G0)
d0=base["dataset"]; t=np.asarray(d0["time"]); mdot=np.asarray(d0["massFlowRate"]); dt=np.diff(t)
# a-priori tolerance from the grid (trapezoid error bound, nonuniform): sum dt^3/12 * max|f''|
f2=np.abs(np.gradient(np.gradient(mdot,t),t)); TOL_INT=float(np.sum(dt**3/12.0*np.maximum(f2[1:],f2[:-1])))
TOL_1DOF=2*TOL_INT; TOL_RP=4*TOL_1DOF   # RocketPy resamples the flow onto its own (coarser) grid -> assume up to 2x spacing (4x error)
TOL_STRICT=1e-9
print(f"grid: n={len(t)} dt in [{dt.min():.3f},{dt.max():.3f}] s  uniform={np.ptp(dt)<1e-9}")
print(f"A-PRIORI TOLERANCES (kg): trapezoid bound={TOL_INT:.3e}  1-DOF={TOL_1DOF:.3e}  RocketPy={TOL_RP:.3e}  strict-identity={TOL_STRICT:g}")
res={"tolerances_kg":{"trapezoid_bound":TOL_INT,"one_dof":TOL_1DOF,"rocketpy":TOL_RP,"strict":TOL_STRICT},"grid":{"n":len(t),"dt_min":float(dt.min()),"dt_max":float(dt.max())}}
tt_hr,cum_hr=indep_cum(mdot,t)
def expected_prop_remaining(tq): return mp0-np.interp(tq,tt_hr,cum_hr)
# independent grain-geometry propellant mass
tc=MODS["new"].build_thrust_curve(P["impulse"],P["burnTime"]); m_geom=float(tc["design"]["m_prop"])
res["initial_propellant"]={"impulse_over_Ve0":mp0,"grain_geometry_rho_V":m_geom,"report_value":275.95,"abs_diff_vs_report":abs(mp0-275.95),
    "tc_grid_matches_dataset":bool(len(tc["t"])==len(t) and np.allclose(tc["t"],t))}
print("initial propellant: impulse/Ve0=%.6f  geometry rho*V=%.6f  report 275.95  tc grid matches dataset grid: %s"%(mp0,m_geom,res["initial_propellant"]["tc_grid_matches_dataset"]))
# ---------------- run traces ----------------
runs={}
for which in WHICH:
    M=MODS[which]; env=M.build_environment(P); drag=M.build_mach_drag_table(P["cd"])
    for mode in ("1dof","6dof"):
        r=pickle.load(open(PK(which,mode),"rb")); d=r["dataset"]; assert np.allclose(d["time"],t)
        for side in ("fixed","adaptive"):
            p=dict(P); 
            if side=="adaptive": p["dryMass"]=P["dryMass"]+r["actuatorMass"]
            F=np.asarray(d[f"{side}TotalThrust"]); trace=[]; dryinfo={}
            reset(M)
            if mode=="1dof": instrument_1dof(M,trace)
            else: instrument_rp(M,trace,dryinfo)
            kw={"propellant_mdot":(t,mdot)} if which=="new" else {}
            fl=M.rocketpy_trajectory(p,env,t,F,mp0,P["At"],drag_table=drag,force_1dof=(mode=="1dof"),**kw); reset(M)
            if mode=="6dof" and trace: dryinfo["rocket_dry_mass"]=trace[0][2]
            runs[(which,mode,side)]=dict(trace=np.array(sorted(set(trace))),fl=fl,F=F,dry=p["dryMass"],dryinfo=dryinfo,stored_apogee=float(r[side]["apogee"]),stored_vmax=float(r[side]["maxVelocity"]))
            print(which,mode,side,"backend",fl["_backend"],"trace pts",len(trace),"apogee rerun vs stored (m)",fl["apogee"]-r[side]["apogee"])
pickle.dump({k:{kk:vv for kk,vv in v.items() if kk!="fl"} for k,v in runs.items()},open("audit_runs.pkl","wb"))
for k,v in runs.items():
    tr=v["trace"]; print("trace coverage",k,"n=",len(tr),"t range",round(tr[:,0].min(),3),round(tr[:,0].max(),3),"evals in (1,53)s:",int(np.sum((tr[:,0]>1)&(tr[:,0]<53))))
# ---------------- checks ----------------
rows=[]; log=[]
def chk(name,cfg,exp,act,tol,unit="kg"):
    dlt=abs(act-exp); ok=bool(dlt<=tol); rows.append(dict(check=name,config=cfg,expected=exp,actual=act,abs_err=dlt,rel_err=dlt/max(abs(exp),1e-30),tolerance=tol,status="PASS" if ok else "FAIL"))
    log.append(("PASS" if ok else "FAIL",cfg,name,exp,act,dlt,tol)); return ok
chk("initial propellant: impulse/Ve0 vs 275.95 (report, 2 dp)","all",275.95,mp0,0.005) if TAG=="legacy" else None
chk("initial propellant: impulse/Ve0 vs grain rho*V","all",m_geom,mp0,TOL_1DOF)
chk("trapezoid(mdot, nonuniform t) vs independent Simpson","all",float(simpson(mdot,x=t)),float(np.trapezoid(mdot,t)),TOL_1DOF)
chk("integrated consumption (trapz) vs m_p0","all",mp0,float(np.trapezoid(mdot,t)),TOL_1DOF)
res["mdot_min"]=float(mdot.min()); log.append(("PASS" if mdot.min()>=0 else "FAIL","all","mdot non-negative",0,float(mdot.min()),0,0))
for which in WHICH:
    for mode in ("1dof","6dof"):
        for side in ("fixed","adaptive"):
            R=runs[(which,mode,side)]; tr=R["trace"]; cfg=f"{which}-code/{mode}/{side}"; tol=TOL_1DOF if mode=="1dof" else TOL_RP
            tq=tr[:,0]; m=tr[:,1]; prop=m-R["dry"]
            inb=tq<=t[-1]+1e-9; exp=expected_prop_remaining(np.clip(tq,0,t[-1]))
            dev=np.abs(prop[inb]-exp[inb]); imax=int(np.argmax(dev))
            chk("solver-used propellant vs grain history, max over %d solver evals"%inb.sum(),cfg,float(exp[inb][imax]),float(prop[inb][imax]),tol)
            pm=prop[inb][np.argsort(tq[inb])]; mono=bool(np.all(np.diff(pm)<=1e-9)); log.append(("PASS" if mono else "FAIL",cfg,"propellant monotone non-increasing (solver evals)",0,0,0,1e-9)); rows.append(dict(check="propellant monotone (solver evals)",config=cfg,expected=0,actual=0 if mono else 1,abs_err=0,rel_err=0,tolerance=1e-9,status="PASS" if mono else "FAIL"))
            chk("min propellant >= 0 (solver evals)",cfg,0.0,max(0.0,-float(prop.min())) ,1e-6)
            if mode=="6dof": chk("RocketPy rocket dry mass vs configured dry mass",cfg,R["dry"],R["dryinfo"]["rocket_dry_mass"],1e-9)
            # burnout
            tb=tq[inb][np.argmax(tq[inb])]; chk("propellant at last solver eval inside burn (t=%.3f) ~ 0"%tb,cfg,0.0,float(prop[inb][np.argmax(tq[inb])]),max(tol,0.5*float(np.max(mdot))*float(dt.max())))
# fixed vs adaptive identical propellant schedule, per backend/code
res["fixed_vs_adaptive_prop_diff_kg"]={}
for which in WHICH:
    for mode in ("1dof","6dof"):
        grid=np.linspace(0,t[-1],400); H={}
        for side in ("fixed","adaptive"):
            R=runs[(which,mode,side)]; tr=R["trace"]; tr=tr[tr[:,0]<=t[-1]+1e-9]; pr=(tr[:,1]-R["dry"]); H[side]=np.interp(grid,tr[:,0],pr)
        dmax=float(np.max(np.abs(H["fixed"]-H["adaptive"]))); res["fixed_vs_adaptive_prop_diff_kg"][f"{which}/{mode}"]=dmax
        chk("fixed vs adaptive propellant history identical (max diff on 400-pt grid)",f"{which}-code/{mode}",0.0,dmax,TOL_1DOF if mode=="1dof" else TOL_RP)
# 1-DOF vs 6-DOF
for which in WHICH:
    for side in ("fixed","adaptive"):
        a=runs[(which,"1dof",side)]["trace"]; b=runs[(which,"6dof",side)]["trace"]; a=a[a[:,0]<=t[-1]]; b=b[b[:,0]<=t[-1]]
        g=np.linspace(0,t[-1],400); pa=np.interp(g,a[:,0],a[:,1]-runs[(which,"1dof",side)]["dry"]); pb=np.interp(g,b[:,0],b[:,1]-runs[(which,"6dof",side)]["dry"])
        chk("1-DOF vs 6-DOF propellant history (max diff)",f"{which}-code/{side}",0.0,float(np.max(np.abs(pa-pb))),TOL_RP)
# adaptive minus fixed dry-mass
chk("adaptive-fixed dry mass = actuator mass (5.011 report)","all",5.011,float(runs[("new","1dof","adaptive")]["dry"]-P["dryMass"]),0.0005) if TAG=="legacy" else chk("adaptive-fixed dry mass = reported actuatorMass","all",float(base["actuatorMass"]),float(runs[("new","1dof","adaptive")]["dry"]-P["dryMass"]),1e-9)
chk("fixed dry mass = 60.00","all",60.0,float(runs[("new","1dof","fixed")]["dry"]),1e-12)
chk("adaptive dry mass = 65.01 (report, 2 dp)","all",65.01,float(runs[("new","1dof","adaptive")]["dry"]),0.005) if TAG=="legacy" else None
# mass actually drives dynamics (counterfactuals, new code, 1-DOF, fixed)
M=MODS["new"]; reset(M); env=M.build_environment(P); drag=M.build_mach_drag_table(P["cd"]); F=runs[("new","1dof","fixed")]["F"]
def run1(md): return M.rocketpy_trajectory(P,env,t,F,mp0,P["At"],drag_table=drag,force_1dof=True,propellant_mdot=(t,md))
base_fl=run1(mdot); cf={}
w=np.linspace(1.3,0.7,len(t)); md_front=mdot*w; md_front*=np.trapezoid(mdot,t)/np.trapezoid(md_front,t)
cf["baseline"]=base_fl["maxVelocity"]; cf["front_loaded_depletion"]=run1(md_front)["maxVelocity"]; cf["no_depletion_until_burnout(constant mass)"]=run1(np.zeros_like(mdot))["maxVelocity"]
res["counterfactual_vmax_mps"]=cf; print("counterfactual vmax:",cf)
ok=cf["front_loaded_depletion"]>cf["baseline"]>cf["no_depletion_until_burnout(constant mass)"]; log.append(("PASS" if ok else "FAIL","new-code/1dof/fixed","solver responds to mass history (vmax ordering)",0,0,0,0))
rows.append(dict(check="solver responds to mass history (vmax: front-loaded > baseline > constant mass)",config="new-code/1dof/fixed",expected=1,actual=1 if ok else 0,abs_err=0,rel_err=0,tolerance=0,status="PASS" if ok else "FAIL"))
# determinism
a2=run1(mdot); chk("deterministic repeat (apogee)","new-code/1dof/fixed",base_fl["apogee"],a2["apogee"],1e-9,"m")
F6=runs[("new","6dof","fixed")]["F"]
g1=M.rocketpy_trajectory(P,env,t,F6,mp0,P["At"],drag_table=drag,force_1dof=False,propellant_mdot=(t,mdot)); g2=M.rocketpy_trajectory(P,env,t,F6,mp0,P["At"],drag_table=drag,force_1dof=False,propellant_mdot=(t,mdot))
chk("deterministic repeat 6-DOF (apogee)","new-code/6dof/fixed",g1["apogee"],g2["apogee"],1e-6,"m")
res["rerun_minus_stored_apogee_m"]={f"{k[0]}/{k[1]}/{k[2]}":float(v["fl"]["apogee"]-v["stored_apogee"]) for k,v in runs.items()}
# thrust/mdot/impulse independent consistency
rec={}
for side in ("fixed","adaptive"):
    F=np.asarray(d0[f"{side}TotalThrust"]); Fm=np.asarray(d0[f"{side}MomentumThrust"]); Fp=np.asarray(d0[f"{side}PressureThrust"]); Ve=np.asarray(d0[f"{side}ExitVelocity"])
    I=float(np.trapezoid(F,t)); rec[side]=dict(impulse_trapz=I,impulse_simpson=float(simpson(F,x=t)),isp_eff=I/(mp0*G0),mean_thrust=I/t[-1],peak_thrust=float(F.max()),
        mom_vs_mdotVe_maxrel=float(np.max(np.abs(Fm-mdot*Ve)/np.maximum(np.abs(Fm),1.0))),tot_minus_mom_minus_press_max=float(np.max(np.abs(F-Fm-Fp))),
        reported_simulated_impulse=float(base[f"simulated_motor_impulse_{side}_Ns"]))
res["thrust_impulse_consistency"]=rec; res["interception"]={f"{k[0]}/{k[1]}/{k[2]}":{"n_evals":int(len(v["trace"])),"t_min":float(v["trace"][:,0].min()),"t_max":float(v["trace"][:,0].max()),"evals_in_1_to_tb-1":int(np.sum((v["trace"][:,0]>1)&(v["trace"][:,0]<t[-1]-1)))} for k,v in runs.items() if k[1]=="6dof"}; res["ispReconciliation"]=json.loads(json.dumps(base["ispReconciliation"],default=str)); res["sizing_impulse_Ns"]=float(base["sizing_impulse_Ns"])
for side in rec: chk(f"impulse trapz vs Simpson ({side})","all",rec[side]["impulse_simpson"],rec[side]["impulse_trapz"],1e-4*rec[side]["impulse_trapz"],"N*s")
json.dump(res,open(f"{OUT}/audit_summary.json","w"),indent=1,default=str)
with open(f"{OUT}/conservation_and_check_table.csv","w",newline="") as fh:
    w_=csv.DictWriter(fh,fieldnames=list(rows[0].keys())); w_.writeheader(); w_.writerows(rows)
# ---------------- mass conservation table (per run) ----------------
mt=[]
for which in WHICH:
    for mode in ("1dof","6dof"):
        for side in ("fixed","adaptive"):
            R=runs[(which,mode,side)]; tr=R["trace"]; tr=tr[tr[:,0]<=t[-1]+1e-9]; pr=(tr[:,1]-R["dry"])
            p_init=float(pr[np.argmin(tr[:,0])]); p_end=float(pr[np.argmax(tr[:,0])]); consumed_ind=float(np.interp(t[-1],tt_hr,cum_hr)); tol=TOL_1DOF if mode=="1dof" else TOL_RP
            mt.append(dict(code=which,backend=mode,vehicle=side,initial_mass=R["dry"]+p_init,final_mass_at_last_eval=R["dry"]+p_end,t_last_eval=float(tr[:,0].max()),
              consumed_from_mass_diff=p_init-p_end,consumed_integral_independent=consumed_ind,abs_err=abs((p_init-p_end)-consumed_ind),rel_err=abs((p_init-p_end)-consumed_ind)/consumed_ind,tolerance=tol,
              status="PASS" if abs((p_init-p_end)-consumed_ind)<=max(tol,0.5*float(np.max(mdot))*float(dt.max())) else "FAIL"))
with open(f"{OUT}/mass_conservation_table.csv","w",newline="") as fh:
    w_=csv.DictWriter(fh,fieldnames=list(mt[0].keys())); w_.writeheader(); w_.writerows(mt)
# ---------------- time series CSVs + plots ----------------
cum_grid=cumtrapz=cumtrapz_nu(mdot,t)
for (which,mode,side),R in runs.items():
    tr=R["trace"]; trb=tr[tr[:,0]<=t[-1]+1e-9]; pr_tr=(trb[:,1]-R["dry"])
    prop_g=np.interp(t,trb[:,0],pr_tr); fl=R["fl"]; acc=np.interp(t,fl["t"],np.asarray(fl["acceleration"],dtype=float)) if np.ndim(fl["acceleration"])==1 else np.full(len(t),np.nan)
    with open(f"{OUT}/timeseries_{which}code_{mode}_{side}.csv","w",newline="") as fh:
        w_=csv.writer(fh); w_.writerow(["time_s","mdot_kg_s","propellant_remaining_kg(solver-used)","propellant_consumed_kg","dry_mass_kg","total_mass_kg","thrust_N","vehicle_acceleration_m_s2","burnout_time_s","burnout_mass_kg"])
        for i in range(len(t)): w_.writerow([t[i],mdot[i],prop_g[i],mp0-prop_g[i],R["dry"],R["dry"]+prop_g[i],R["F"][i],acc[i],t[-1] if i==len(t)-1 else "",R["dry"]+prop_g[-1] if i==len(t)-1 else ""])
fig,ax=plt.subplots(1,2,figsize=(13,5),sharey=True)
for j,mode in enumerate(("1dof","6dof")):
    for side,col in (("fixed","tab:blue"),("adaptive","tab:red")):
        for which,ls in tuple(x for x in (("new","-"),("old","--")) if x[0] in WHICH):
            R=runs[(which,mode,side)]; tr=R["trace"]; tr=tr[tr[:,0]<=t[-1]+1e-9]; m=tr[:,1]
            ax[j].plot(tr[:,0],m,ls,color=col,label=f"{side} ({'corrected' if which=='new' else 'baseline'})",lw=1.6)
    ax[j].set_title(f"{mode.upper()} backend: vehicle mass used by solver"); ax[j].set_xlabel("time (s)"); ax[j].grid(alpha=.3)
ax[0].set_ylabel("vehicle mass (kg)"); ax[0].legend(); plt.tight_layout(); plt.savefig(f"{OUT}/mass_vs_time.png",dpi=140); plt.close()
fig,ax=plt.subplots(figsize=(7,4.5))
g=np.linspace(0,t[-1],400)
for mode,ls in (("1dof","-"),("6dof",":")):
    for which,col in tuple(x for x in (("old","tab:orange"),("new","tab:green")) if x[0] in WHICH):
        Rf=runs[(which,mode,"fixed")]; Ra=runs[(which,mode,"adaptive")]
        def ph(R): 
            tr=R["trace"]; tr=tr[tr[:,0]<=t[-1]+1e-9]; return np.interp(g,tr[:,0],(tr[:,1]-R["dry"]))
        ax.plot(g,ph(Ra)-ph(Rf),ls,color=col,label=f"{'corrected' if which=='new' else 'baseline'} {mode}")
ax.axhline(0,color="k",lw=.6); ax.set_xlabel("time (s)"); ax.set_ylabel("adaptive - fixed propellant remaining (kg)"); ax.set_title("Same grain schedule? (0 = identical)"); ax.legend(); ax.grid(alpha=.3); plt.tight_layout(); plt.savefig(f"{OUT}/propellant_difference_adaptive_minus_fixed.png",dpi=140)
print("\n".join(f"{s} [{c}] {n}: exp {e:.6g} act {a:.6g} diff {x:.3e} tol {tl:.3e}" for s,c,n,e,a,x,tl in log))
print("PASS count",sum(1 for l in log if l[0]=="PASS"),"of",len(log),"| FAIL:",[ (l[1],l[2]) for l in log if l[0]=="FAIL"])
print(json.dumps(res["fixed_vs_adaptive_prop_diff_kg"])); print(json.dumps(rec,indent=1)); print(json.dumps(res["ispReconciliation"],indent=1)[:1800])
