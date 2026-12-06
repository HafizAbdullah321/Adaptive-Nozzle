import importlib.util, sys, json, math, pickle, hashlib, warnings, numpy as np
warnings.filterwarnings("ignore")
spec=importlib.util.spec_from_file_location("ns","nozzle_sim_21_v4.py"); ns=importlib.util.module_from_spec(spec); sys.modules["ns"]=ns; spec.loader.exec_module(ns)
from rocketcea.cea_obj import CEA_Obj, add_new_propellant
OUT="/mnt/user-data/outputs/v8_mechanical_analyses"
res=pickle.load(open("cmp4_base_6dof.pkl","rb")); P=res["params"]; P["separationThrustCap"]="attached_net"; ns.configure_nozzle_models(P); d=res["dataset"]
card=ns.CEA_PROPELLANT_CARD_DEFAULT; key=hashlib.md5((card+repr(ns.THERMO_PC_BAR_GRID)+repr(ns.THERMO_EPS_GRID)).encode()).hexdigest()[:16]; add_new_propellant(f"SIM_PROP_{key}",card); cea=CEA_Obj(propName=f"SIM_PROP_{key}")
t=np.asarray(d["time"]); Pc=np.asarray(d["chamberPressure"]); Pa=np.asarray(d["atmosphericPressureBurn"]); ARt=np.asarray(d["adaptiveAreaRatio"]); mdot=np.asarray(d["massFlowRate"])
At=P["At"]; AR0=P["AR0"]; ARmax=P["ARmax"]; n=len(t); act=Pc>1e5; REC=float(ns.NOZZLE_MODEL.get("recovery_factor",0.9)); R={}
cur=np.array([max(AR0,min(ARmax,float(ARt[i-1]) if i else AR0)) for i in range(n)]); dep=(cur>AR0*1.01)&act
cache={}
def gas(pc,ar):
    k=(round(pc/1e3),round(ar,3))
    if k in cache: return cache[k]
    g,Rr,Tc=ns.THERMO.props(float(pc),float(ar)); g,Rr,Tc=float(g),float(Rr),float(Tc); M=ns.solve_exit_mach(max(ar,1.000001),g); Ts=Tc/(1+0.5*(g-1)*M*M); p=pc*ns.isentropic_pressure_ratio(M,g)
    Cp,mu,kk,Pr=cea.get_Exit_Transport(Pc=pc/1e5*ns._PSI_PER_BAR,MR=1.0,eps=float(ar)); Cp=float(Cp)*4186.8; mu=float(mu)*1e-4; kk=float(kk)*0.4184; Pr=float(Pr)
    rho=p/(Rr*Ts); u=M*math.sqrt(g*Rr*Ts); D=2*math.sqrt(ar*At/math.pi); Re=rho*u*D/mu; h=0.023*Re**0.8*Pr**0.4*kk/D
    cache[k]=dict(g=g,R=Rr,Tc=Tc,M=M,Ts=Ts,p=p,rho=rho,u=u,D=D,Re=Re,h=h,Pr=Pr,Taw=Ts+REC*(Tc-Ts),Taw_pr=Ts+Pr**(1/3)*(Tc-Ts),mu=mu,k=kk,Cp=Cp); return cache[k]
idx=[i for i in range(0,n,3) if dep[i]]
ts=t[idx]; st={}
for lab,fn in (("root (AR0)",lambda i:AR0),("mid",lambda i:((math.sqrt(AR0)+math.sqrt(cur[i]))/2)**2),("tip (current AR)",lambda i:cur[i])):
    st[lab]=[gas(Pc[i],fn(i)) for i in idx]
def Q(lab,Tw,key="Taw"): q=np.array([s["h"]*(s[key]-Tw) for s in st[lab]]); return q,float(np.trapezoid(q,ts))
th={}
for lab in st:
    qc,Qc=Q(lab,300.0); qh,Qh=Q(lab,1200.0); q15,Q15=Q(lab,1500.0); _,Qalt=Q(lab,300.0,"Taw_pr")
    th[lab]={"h_peak_W_m2K":float(max(s["h"] for s in st[lab])),"h_median_W_m2K":float(np.median([s["h"] for s in st[lab]])),"Taw_median_K(code recovery 0.9)":float(np.median([s["Taw"] for s in st[lab]])),"Taw_median_K(recovery=Pr^1/3)":float(np.median([s["Taw_pr"] for s in st[lab]])),
        "q_peak_cold_wall_MW_m2":float(qc.max()/1e6),"q_median_cold_wall_MW_m2":float(np.median(qc)/1e6),"Q_cold_wall_MJ_m2":Qc/1e6,"Q_wall_1200K_MJ_m2":Qh/1e6,"Q_wall_1500K_MJ_m2":Q15/1e6,"Q_cold_wall_recovery_Pr13_MJ_m2":Qalt/1e6,"Re_median":float(np.median([s["Re"] for s in st[lab]])),"gas_static_T_median_K":float(np.median([s["Ts"] for s in st[lab]]))}
R["D_heat_load"]={"method":"Dittus-Boelter 0.023 Re^0.8 Pr^0.4 k/D with local diameter, CEA exit-state transport properties, isentropic local state; order-of-magnitude screening (typically +-30-50%)","deployed_duration_s":float(t[dep][-1]-t[dep][0]),"stations":th}
# transient conduction in a flat wall at the mid station
tm=np.array([s["Taw"] for s in st["mid"]]); hm=np.array([s["h"] for s in st["mid"]]); tf=np.arange(ts[0],ts[-1],0.05); Taw_f=np.interp(tf,ts,tm); h_f=np.interp(tf,ts,hm)
def conduct(rho,cp,k,thick,T0=300.0,N=40,limit=None,adiabatic_back=True):
    dx=thick/N; T=np.full(N,T0); alpha=k/(rho*cp); dtt=0.05; lam=alpha*dtt/dx**2; A=np.zeros((N,N)); 
    hit=None
    for it,tt in enumerate(tf):
        A[:]=0; b=T.copy()
        for j in range(N):
            if j==0:
                A[0,0]=1+2*lam+2*dtt*h_f[it]/(rho*cp*dx); A[0,1]=-2*lam; b[0]+=2*dtt*h_f[it]*Taw_f[it]/(rho*cp*dx)
            elif j==N-1: A[j,j]=1+2*lam; A[j,j-1]=-2*lam
            else: A[j,j]=1+2*lam; A[j,j-1]=A[j,j+1]=-lam
        T=np.linalg.solve(A,b)
        if limit and hit is None and T[0]>=limit: hit=float(tt-tf[0])
    return float(T[0]),float(T[-1]),hit
mats={"aluminium-class (rho 2700, cp 900, k 170, limit ~900 K) [GENERAL]":(2700,900,170,900.0),"steel-class (rho 7900, cp 500, k 16, limit ~1500 K) [GENERAL]":(7900,500,16,1500.0)}
cond={}
for nm,(rho,cp,k,lim) in mats.items():
    for thick in (0.0012,0.003,0.005):
        Th,Tb,hit=conduct(rho,cp,k,thick,limit=lim); cond[f"{nm} | t={1e3*thick:.1f} mm"]={"hot_face_T_at_burnout_K":Th,"back_face_T_K":Tb,"time_to_reach_limit_s_after_deployment":hit}
for thick in (0.002,0.005,0.010,0.020):
    Th,Tb,_=conduct(1700,1500,0.4,thick); cond[f"generic non-ablating insulator (rho 1700, cp 1500, k 0.4) | t={1e3*thick:.0f} mm"]={"hot_face_T_at_burnout_K":Th,"back_face_T_K":Tb,"mass_per_area_kg_m2":1700*thick}
R["D_transient_conduction_mid_station"]=cond
geo=ns.compute_three_insert_geometry(P,AR0,ARmax); liner_alloc=2.2299276511791715/geo["totalPanelAreaM2"]; Q15=th["mid"]["Q_wall_1500K_MJ_m2"]
R["D_liner_requirement"]={"model_liner_mass_allowance_kg":2.2299276511791715,"model_liner_areal_mass_kg_m2":liner_alloc,"equivalent_thickness_mm_at_rho_1700":1e3*liner_alloc/1700,"heat_load_to_1500K_surface_MJ_m2(mid)":Q15,
   "ablated_mass_required_kg_m2":{f"H_eff {H} MJ/kg [GENERAL range]":Q15/H for H in (5,10,15)},"allowance_over_requirement":{f"H_eff {H} MJ/kg":liner_alloc/(Q15/H) for H in (5,10,15)},"note":"surface recession would also change the area ratio (not modelled)"}
# seals / leakage: outward leakage through longitudinal seams for a uniform gap height g (per 1 mm), CEA-consistent insert pressures
def leak(i,g=1e-3,Cd=0.6):
    s=ns.compute_three_insert_geometry(P,AR0,cur[i])["slantStrokeM"]
    if s<=0: return 0.0
    xs=np.linspace(0,s,41); f=xs/s; sr=gas(Pc[i],AR0); sT=gas(Pc[i],cur[i]); pin=(1-f)*sr["p"]+f*sT["p"]; Tl=(1-f)*sr["Ts"]+f*sT["Ts"]; gm=sr["g"]; Rg=sr["R"]; G=np.zeros(41)
    for j in range(41):
        if pin[j]>Pa[i]:
            pr=Pa[i]/pin[j]; crit=(2/(gm+1))**(gm/(gm-1))
            fl=math.sqrt(gm)*(2/(gm+1))**((gm+1)/(2*(gm-1))) if pr<crit else math.sqrt(2*gm/(gm-1)*(pr**(2/gm)-pr**((gm+1)/gm)))
            G[j]=Cd*pin[j]*fl/math.sqrt(Rg*Tl[j])
    return 6*g*float(np.trapezoid(G,xs))
ids=[i for i in range(n) if dep[i]]; lk=np.array([leak(i) for i in ids]); frac=lk/np.maximum(mdot[ids],1e-9)
R["E_seal_leakage_per_1mm_gap"]={"model":"6 longitudinal seam edges x current stroke; Cd = 0.6 [GENERAL assumption]; compressible orifice with local insert pressure vs ambient; gap height unspecified in the model","peak_leak_kg_s_per_mm_gap":float(lk.max()),"time_of_peak_s":float(t[ids][np.argmax(lk)]),"peak_fraction_of_mdot_per_mm_gap":float(frac.max()),"median_fraction_of_mdot_per_mm_gap":float(np.median(frac)),
   "gap_mm_for_0.1pct_of_mdot_at_peak":float(1e-3/frac.max()),"gap_mm_for_1pct_of_mdot_at_peak":float(1e-2/frac.max()),"ambient_to_gas_pressure_inward_flow":"none while deployed (tip never below ambient with CEA-consistent pressure)","hot_gas_static_T_in_seam_K(median root/tip)":[th["root (AR0)"]["gas_static_T_median_K"],th["tip (current AR)"]["gas_static_T_median_K"]],
   "seam_length_at_full_stroke_m":6*geo["slantStrokeM"],"seal_geometry_in_model":"3 mm seal width and 2 mm overlap used for MASS only"}
# actuator response
tgt=np.asarray(d["adaptiveTargetExitArea"]); act_a=np.asarray(d["adaptiveExitArea"]); rng=(ARmax-AR0)*At; err=(act_a-tgt)/rng; tu=np.arange(0,t[-1],0.05); tgu=np.interp(tu,t,tgt); X=np.abs(np.fft.rfft(tgu-tgu.mean()))**2; fr=np.fft.rfftfreq(len(tu),0.05)
tau=P["tau"]; w_=np.zeros(n); dtt=np.diff(t); w_[:-1]+=.5*dtt; w_[1:]+=.5*dtt
R["F_actuator_response"]={"first_order_lag_tau_s":tau,"bandwidth_3dB_Hz":1/(2*math.pi*tau),"max_abs_tracking_error_frac_of_range":float(np.abs(err[act]).max()),"frac_time_error_gt_5pct":float(w_[act&(np.abs(err)>0.05)].sum()/w_[act].sum()),"frac_time_error_gt_20pct":float(w_[act&(np.abs(err)>0.20)].sum()/w_[act].sum()),
   "target_signal_power_fraction_above_0.5Hz":float(X[fr>0.5].sum()/X[1:].sum()),"above_1Hz":float(X[fr>1.0].sum()/X[1:].sum()),"above_5Hz":float(X[fr>5.0].sum()/X[1:].sum()),"hardware_rate_saturated_frac":float(np.mean(np.asarray(d["actuatorHardwareRateSaturated"],bool))),
   "conclusion":"the lag (32 Hz) is not limiting; tracking error comes from rate/torque limits"}
json.dump(R,open(f"{OUT}/mech_thermal_seal_response.json","w"),indent=1,default=float)
print(json.dumps({k:R[k] for k in ("D_heat_load","D_liner_requirement","E_seal_leakage_per_1mm_gap","F_actuator_response")},indent=1,default=float)[:6000]); print(json.dumps(cond,indent=1,default=float)[:3500])
