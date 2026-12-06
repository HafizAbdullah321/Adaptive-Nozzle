import importlib.util, sys, json, math, pickle, hashlib, warnings, numpy as np
warnings.filterwarnings("ignore")
spec=importlib.util.spec_from_file_location("ns","nozzle_sim_21_v4.py"); ns=importlib.util.module_from_spec(spec); sys.modules["ns"]=ns; spec.loader.exec_module(ns)
OUT="/mnt/user-data/outputs/v8_mechanical_analyses"; import os; os.makedirs(OUT,exist_ok=True)
res=pickle.load(open("cmp4_base_6dof.pkl","rb")); P=res["params"]; P["separationThrustCap"]="attached_net"; ns.configure_nozzle_models(P); d=res["dataset"]; fa=res["hardwareModel"]["flightActuator"]
t=np.asarray(d["time"]); Pc=np.asarray(d["chamberPressure"]); Pa=np.asarray(d["atmosphericPressureBurn"]); ARt=np.asarray(d["adaptiveAreaRatio"]); mdot=np.asarray(d["massFlowRate"])
At=P["At"]; AR0=P["AR0"]; ARmax=P["ARmax"]; alpha=math.radians(P.get("skirtHalfAngleDeg",15.0)); n=len(t); gam_code=P["gamma"]; G0=ns.G0
geo=ns.compute_three_insert_geometry(P,AR0,ARmax); s_full=geo["slantStrokeM"]; r0=geo["rootRadiusM"]
dt=np.diff(t); w=np.zeros(n); w[:-1]+=.5*dt; w[1:]+=.5*dt; act=Pc>1e5
cur=np.array([max(AR0,min(ARmax,float(ARt[i-1]) if i else AR0)) for i in range(n)]); dep=(cur>AR0*1.01)&act
R={}
# ---- gas state at a station (CEA-consistent) ----
def state(pc,ar):
    g,Rr,Tc=ns.THERMO.props(float(pc),float(ar)); g,Rr,Tc=float(g),float(Rr),float(Tc); M=ns.solve_exit_mach(max(ar,1.000001),g); Ts=Tc/(1+0.5*(g-1)*M*M); p=pc*ns.isentropic_pressure_ratio(M,g)
    return dict(g=g,R=Rr,Tc=Tc,M=M,Ts=Ts,p=p,rho=p/(Rr*Ts),u=M*math.sqrt(g*Rr*Ts))
# ============ A. LOADS ============
def loads(model):
    F=np.zeros(n); Fs=np.zeros(n); M=np.zeros(n); Msg=np.zeros(n); tipd=np.zeros(n); rootd=np.zeros(n); sc=np.zeros(n)
    for i in range(n):
        if not act[i]: continue
        if model=="code": pr=ns.isentropic_pressure_ratio(ns.solve_exit_mach(max(AR0,1.000001),gam_code),gam_code); root=Pc[i]*pr; tip=Pc[i]*ns.isentropic_pressure_ratio(ns.solve_exit_mach(max(cur[i],1.000001),gam_code),gam_code)
        else: root=state(Pc[i],AR0)["p"]; tip=state(Pc[i],cur[i])["p"]
        rootd[i]=root-Pa[i]; tipd[i]=tip-Pa[i]
        g=ns.compute_three_insert_geometry(P,AR0,cur[i]); s=g["slantStrokeM"]; sc[i]=s
        if s<=0: continue
        xs=np.linspace(0,s,41); ww=np.ones(41); ww[0]=ww[-1]=.5; f=xs/s; p=(1-f)*rootd[i]+f*tipd[i]; wd=g["panelWidthM"]; dx=s/40
        for arr,marr,pp in ((F,M,np.maximum(p,0)),(Fs,Msg,p)):
            dF=ww*pp*wd*dx; arr[i]=dF.sum(); marr[i]=(dF*xs).sum()
    return F,Fs,M,Msg,tipd,rootd,sc
Fc,Fsc,Mc,Msc,tipc,rootc,sc=loads("code"); Fe,Fse,Me,Mse,tipe,roote,_=loads("cea")
mass_adapt=P["dryMass"]+res["actuatorMass"]; cum=np.concatenate([[0],np.cumsum(0.5*(mdot[1:]+mdot[:-1])*dt)]); mp0=P["impulse"]/(ns.sizing_isp(P)*G0); mveh=mass_adapt+mp0-cum
fl=res["adaptive"]["flight"]; acc=np.interp(t,fl["t"],np.asarray(fl["acceleration"],float)); m_panel=0.8715294420822555/3
def peak(F,M,label):
    i=int(np.argmax(M)); lever=max(sc[i]/2,1e-6); Fl=M[i]/lever
    return {"peak_force_per_insert_N":float(F.max()),"peak_hinge_moment_Nm(hinge at root)":float(M.max()),"time_of_peak_moment_s":float(t[i]),"link_force_at_peak_N":float(Fl),"hinge_pin_reaction_N(collinear statics)":float(abs(F[i]-Fl)),"peak_dF_dt_N_per_s":float(np.abs(np.gradient(F,t)).max())}
R["A_loads"]={"gas_model_as_used_by_flight_actuator(frozen gamma)":peak(Fc,Mc,"code"),"gas_model_consistent_with_thrust_model(CEA)":peak(Fe,Me,"cea"),
  "tip_below_ambient_frac_of_deployed_time":float(w[dep&(tipe<0)].sum()/w[dep].sum()),"min_tip_minus_ambient_kPa_deployed":float(tipe[dep].min()/1e3),"max_root_minus_ambient_kPa":float(roote[act].max()/1e3),"max_tip_minus_ambient_kPa":float(tipe[dep].max()/1e3),
  "tip_sign_changes_during_burn":int(np.sum(np.diff(np.sign(tipe[dep]))!=0)),"signed_moment_vs_clipped_moment_max_diff_Nm":float(np.max(np.abs(Mse-Me))),
  "inertial_load_per_panel_at_peak_vehicle_acceleration_N":float(m_panel*np.abs(acc).max()),"peak_vehicle_acceleration_g":float(np.abs(acc).max()/G0),"panel_mass_kg(model allowance)":m_panel}
# side load: one insert retracted/stuck, other two deployed -> net radial force = F_b*cos(alpha) (vector sum of two at 120 deg = one)
Flat=Fe*math.cos(alpha); i=int(np.argmax(Flat)); R["A_side_load_if_one_insert_stuck_retracted"]={"peak_lateral_force_N":float(Flat.max()),"time_s":float(t[i]),"vehicle_mass_kg":float(mveh[i]),"lateral_acceleration_m_s2":float(Flat[i]/mveh[i]),"lateral_acceleration_g":float(Flat[i]/mveh[i]/G0),"moment_arm_needed":"nozzle-to-CG distance (not in the model)","modelled_in_simulation":False}
mg=float(np.min(fa["availableTorqueNm"]))/(fa["safetyFactor"]*float(np.max(np.asarray(fa["insertTorqueNm"]))))
R["A_asymmetric_load_margin"]={f"one insert carries {k}x the load":mg/k for k in (1.0,1.25,1.5,2.0)}
# ============ B. MECHANISM REQUIREMENTS ============
SF=fa["safetyFactor"]; avail=float(np.min(fa["availableTorqueNm"])); eta=P.get("linkageEfficiency",0.75); red=P.get("linkageReductionRatio",10.0); Mpk=float(Mc.max())
gmax=avail/SF*eta*red/Mpk
R["B_hinge_kinematics"]={"peak_hinge_moment_Nm":Mpk,"actuator_torque = M * g /(eta*reduction), g=(horn/lever)*(sin phi_a/sin phi_i)":True,"maximum_geometry_factor_g_for_margin_1":gmax,
  "margin_vs_g":{str(g):gmax/g for g in (0.05,0.1,0.106,0.25,0.5,1.0,2.0)},"note":"g = 1.0 is what the flight model implicitly uses; g = horn/lever = 0.106 is what the static model uses; neither is tied to a mechanism"}
v_peak=float(R["A_loads"] and 0.0)
rate=np.asarray(d["adaptiveActuatorRate"]); r_t=np.sqrt(ARt*At/math.pi); dAdt=np.gradient(ARt*At,t); ds_dt=np.abs(dAdt)/(2*math.pi*r_t*math.sin(alpha)); v=float(ds_dt.max())
Fn=float(Fe.max()); sl={}
for mu in (0.05,0.1,0.2,0.3,0.5,1.0):
    Fa=mu*Fn; sl[str(mu)]={"actuation_force_N":Fa,"mechanical_power_W_per_insert":Fa*v}
lead_min=v*60/float(P.get("servoSpeedRpm",300.0)); lm={}
for lead in (0.005,0.010,lead_min,0.020,0.040):
    for eff in (0.3,0.5,0.8):
        lm[f"lead {1e3*lead:.1f} mm/rev, screw eff {eff}"]={"max_axial_force_at_SF_N":avail/SF*2*math.pi*eff/lead,"motor_rpm_at_peak_speed":v/lead*60,"speed_ok(<=servo rpm)":bool(v/lead*60<=P.get("servoSpeedRpm",300.0))}
R["B_sliding_kinematics"]={"pressure_normal_force_per_insert_N(carried by guides, perpendicular to travel)":Fn,"peak_stroke_rate_m_s":v,"friction_actuation_force_vs_mu":sl,"minimum_direct_drive_lead_mm_per_rev_for_servo_speed":1e3*lead_min,"drive_options":lm,
  "note":"for a sliding insert the pressure load is normal to the travel direction; the actuator only overcomes friction (mu unknown) plus inertia, so the hinge-moment model does not apply"}
# pin / link sizing requirements (parametric allowables)
Rpin=R["A_loads"]["gas_model_as_used_by_flight_actuator(frozen gamma)"]["hinge_pin_reaction_N(collinear statics)"]; Flink=R["A_loads"]["gas_model_as_used_by_flight_actuator(frozen gamma)"]["link_force_at_peak_N"]
pin={f"tau_allow {ta/1e6:.0f} MPa":1e3*math.sqrt(4*Rpin*2.0/(2*math.pi*ta)) for ta in (100e6,200e6,400e6)}
lk={}
for E_,nm in ((70e9,"E=70 GPa"),(200e9,"E=200 GPa")):
    for L in (0.1,0.2,0.4): lk[f"{nm}, L={L} m"]=1e3*(64*Flink*2.0*L**2/(math.pi**3*E_))**0.25
R["B_pin_link_sizing_requirements"]={"pin_load_N":Rpin,"link_load_N":Flink,"min_pin_diameter_mm_double_shear_SF2":pin,"min_round_link_diameter_mm_euler_pinned_SF2":lk,"note":"sizing requirements for generic allowables/length; not a design"}
# ============ C. STRUCTURE / VIBRATION ============
a_=s_full; b_=geo["panelWidthM"]; ab=a_/b_
def interp(tab,x): xs=sorted(tab); return float(np.interp(x,xs,[tab[k] for k in xs]))
beta_ss={1.0:.2874,1.2:.3762,1.4:.4530,1.6:.5172,1.8:.5688,2.0:.6102,50:.75}; beta_cl={1.0:.3078,1.2:.3834,1.4:.4356,1.6:.4680,1.8:.4872,2.0:.4974,50:.5}; alpha_ss={1.0:.00406,1.2:.00564,1.4:.00705,1.6:.00830,1.8:.00931,2.0:.01013,50:.01302}
bss,bcl,als=interp(beta_ss,ab),interp(beta_cl,ab),interp(alpha_ss,ab); qout=float(max(roote[dep].max(),tipe[dep].max())); qin=float(-min(roote[dep].min(),tipe[dep].min(),0))
mats={"aluminium-class":(70e9,2700.0,0.33),"steel-class":(200e9,7800.0,0.30)}
tr={}
for sa in (100e6,200e6,400e6):
    tr[f"allow {sa/1e6:.0f} MPa"]={"simply_supported_mm":1e3*math.sqrt(bss*qout*b_**2/sa),"clamped_mm":1e3*math.sqrt(bcl*qout*b_**2/sa)}
fr={}
for nm,(E_,rho,nu) in mats.items():
    for tt in (0.0012,0.002,0.003,0.005):
        D=E_*tt**3/(12*(1-nu**2)); f1=(math.pi/2)*(1/a_**2+1/b_**2)*math.sqrt(D/(rho*tt)); wdef=als*qout*b_**4/D
        fr[f"{nm} t={1e3*tt:.1f} mm"]={"fundamental_frequency_Hz_simply_supported_plate":f1,"max_deflection_mm":1e3*wdef,"stress_MPa_simply_supported":bss*qout*b_**2/tt**2/1e6,"mass_per_panel_kg":rho*tt*geo["panelAreaM2"]}
t_eq=m_panel/(2700.0*geo["panelAreaM2"])
dmass={}
for sa in (100e6,200e6,400e6):
    treq=math.sqrt(bss*qout*b_**2/sa); dmass[f"allow {sa/1e6:.0f} MPa (aluminium-class)"]={"required_thickness_mm":1e3*treq,"panel_mass_increase_total_kg(3 panels)":3*(2700.0*treq*geo["panelAreaM2"]-m_panel)}
pc_rise=np.gradient(Pc,t); i_rise=int(np.argmax(pc_rise))
R["C_structure"]={"plate_a_x_b_m":[a_,b_],"a_over_b":ab,"coefficients(handbook, GENERAL)":{"beta_simply_supported":bss,"beta_clamped":bcl,"alpha_deflection":als},"peak_outward_pressure_differential_kPa":qout/1e3,"peak_inward_pressure_differential_kPa":qin/1e3,
  "required_thickness_mm":tr,"plate_response_by_material_and_thickness":fr,"code_default_thickness_m":P.get("insertThicknessM",0.0012),"thickness_equivalent_of_model_panel_mass_allowance_aluminium_mm":1e3*t_eq,"hardware_mass_increase_if_thickness_set_by_bending":dmass,
  "chamber_pressure_peak_rate_bar_per_s":float(pc_rise.max()/1e5),"time_of_peak_rate_s":float(t[i_rise]),"vibration_spectrum_available":False,"combustion_instability_model_available":False}
json.dump(R,open(f"{OUT}/mech_analyses_AtoC.json","w"),indent=1,default=float)
print(json.dumps(R,indent=1,default=float)[:6500])
