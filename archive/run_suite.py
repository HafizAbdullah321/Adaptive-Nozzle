import importlib.util, sys, pickle, json, numpy as np
path,pk,label=sys.argv[1:4]
spec=importlib.util.spec_from_file_location("ns",path); ns=importlib.util.module_from_spec(spec); sys.modules["ns"]=ns; spec.loader.exec_module(ns)
r=pickle.load(open(pk,"rb")); p=r["params"]; ns.configure_nozzle_models(p)
v=ns.run_validation_checks(r,p)
print("SUITE",label,"allPassed",v["allPassed"],"n",len(v["checks"]))
for c in v["checks"]: print(("PASS" if c["passed"] else "FAIL"),c["name"],"--",str(c.get("detail",""))[:160])
json.dump([dict(name=c["name"],passed=bool(c["passed"]),detail=str(c.get("detail",""))) for c in v["checks"]],open(f"suite_{label}.json","w"),indent=1)
