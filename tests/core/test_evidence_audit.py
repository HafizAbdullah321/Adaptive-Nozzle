"""Tests for the v4-evidence additions (nozzle_sim_21_v4_evidence.py). They test the NEW evidence-audit code only;
they do not re-run the simulation. Run: python -m pytest test_evidence_audit.py -q"""
import importlib.util, json, math, os, sys
import numpy as np
import pytest

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
_spec = importlib.util.spec_from_file_location("nozzle_sim_21_v4_evidence", os.path.join(HERE, "nozzle_sim_21_v4_evidence.py"))
assert _spec is not None and _spec.loader is not None
ns = importlib.util.module_from_spec(_spec)
sys.modules["nozzle_sim_21_v4_evidence"] = ns
_spec.loader.exec_module(ns)


def test_existing_suite_is_never_classified_as_independent_or_reference():
    names = ["Initial fixed expansion ratio equals AR0", "Parity test (ARmax=AR0=6.48): adaptive apogee matches fixed apogee",
             "BATES motor: Pc(t) follows the burning-area balance", "Van Driest II: incompressible limit reproduces Karman-Schoenherr",
             "Schmucker truncation model is continuous", "Adaptive Isp(t) bounded within physical range [50, 2000] s",
             "Both flights ran on the requested trajectory backend"]
    for n in names:
        cls, _ = ns.classify_evidence(n)
        assert cls in ("SW", "INT"), (n, cls)


def test_cannot_fail_checks_are_flagged():
    for n in ("No hidden propellant-mass adjustment (single shared value derived once)",
              "Flow-separation (Schmucker, Pe/Pa<0.50) severity tracked for both nozzles",
              "BATES motor: total propellant mass expelled equals the grain mass (holds by construction)"):
        _, note = ns.classify_evidence(n)
        assert "cannot fail" in note or "by construction" in note


def test_component_is_validated_only_with_reference_or_hardware():
    assert ns.component_status(False, False, True, True).startswith("VERIFIED against analytic")
    assert ns.component_status(False, False, False, True).startswith("INTERNALLY CONSISTENT")
    assert "VALIDATED" not in ns.component_status(False, False, True, True).split("(")[0].replace("VERIFIED", "")
    assert ns.component_status(True, False, False, False).startswith("VALIDATED")
    assert ns.component_status(False, True, False, False).startswith("VALIDATED")


def test_independent_analytic_checks_pass_on_the_embedded_tables():
    res = ns.run_independent_analytic_checks()
    assert [c["id"] for c in res] == ["N1", "N2", "N3"]
    assert all(c["passed"] for c in res), [(c["id"], c["detail"]) for c in res if not c["passed"]]
    assert all(c["origin"] == "NEW_INDEPENDENT" and c["class"] == "ANA" for c in res)


def test_atmosphere_check_can_fail():
    bad = {"z_km": ns._USSA76_Z_KM, "T": ns._USSA76_T_K, "p": ns._USSA76_P_PA * 1.001, "rho": ns._USSA76_RHO}   # +0.1% pressure
    n2 = [c for c in ns.run_independent_analytic_checks(atm_tables=bad) if c["id"] == "N2"][0]
    assert not n2["passed"]
    bad_t = {"z_km": ns._USSA76_Z_KM, "T": ns._USSA76_T_K + 1.0, "p": ns._USSA76_P_PA, "rho": ns._USSA76_RHO}
    assert not [c for c in ns.run_independent_analytic_checks(atm_tables=bad_t) if c["id"] == "N2"][0]["passed"]


def _synthetic_result(apogee_scale=1.0):
    """Drag-free vertical flight integrated numerically (independent of the closed-form energy equation)."""
    from scipy.integrate import solve_ivp
    mu = ns.G0 * ns.EARTH_RADIUS_M ** 2
    out = {"dataset": {"time": np.array([0.0, 50.0])}, "backends": {"fixed": "1dof_isa", "adaptive": "1dof_isa"}}
    for side, (alt0, v0) in {"fixed": (92.1e3, 4257.7), "adaptive": (94.2e3, 4402.0)}.items():
        f = lambda t, y: [y[1], -mu / (ns.EARTH_RADIUS_M + y[0]) ** 2]
        sol = solve_ivp(f, (50.0, 3000.0), [alt0, v0], rtol=1e-10, atol=1e-6, dense_output=True, max_step=2.0)
        apo = float(np.max(sol.y[0]))
        t = np.array([0.0, 50.0, 100.0]); alt = np.array([0.0, alt0, float(sol.sol(100.0)[0])]); vel = np.array([0.0, v0, float(sol.sol(100.0)[1])])
        out[side] = {"flight": {"t": t, "altitude": alt, "velocity": vel}, "apogee": apo * apogee_scale}
    return out


def test_coast_check_passes_on_independent_numerical_integration_and_fails_when_wrong():
    ok = [c for c in ns.run_independent_analytic_checks(_synthetic_result()) if c["id"].startswith("N4")]
    assert len(ok) == 2 and all(c["passed"] for c in ok), [c["detail"] for c in ok]
    bad = [c for c in ns.run_independent_analytic_checks(_synthetic_result(1.02)) if c["id"].startswith("N4")]
    assert not any(c["passed"] for c in bad)


def test_audit_never_reports_validated_without_reference_data():
    validation = {"checks": [{"name": "No NaN or infinite values in any output array", "passed": True, "detail": ""},
                             {"name": "BATES motor: Pc(t) follows the burning-area balance", "passed": True, "detail": ""}]}
    regime = {"checks": [{"name": "I_total(fixed) = I1 + I2", "ok": True, "detail": ""}]}
    physics = [{"name": "Reference-data comparison", "status": "NOT_DONE", "detail": ""},
               {"name": "Experimental validation", "status": "NOT_DONE", "detail": ""}]
    audit = ns.build_evidence_audit(validation, regime, physics, ns.run_independent_analytic_checks(_synthetic_result()))
    assert audit["counts"]["REF"] == 0 and audit["counts"]["HW"] == 0 and audit["counts"]["ANA"] == 0
    assert not audit["referenceDataComparisonDone"] and not audit["hardwareExperimentDone"]
    assert all(not s.startswith("VALIDATED") for _, s in audit["components"])
    motor = [s for c, s in audit["components"] if c.startswith("Motor")][0]
    assert motor.startswith("INTERNALLY CONSISTENT")
    ns.print_evidence_audit(audit)   # must not raise


def test_provenance_manifest_records_hash_versions_and_params(tmp_path):
    p = tmp_path / "prov.json"
    m = ns.write_provenance_manifest({"ARmax": 100.0, "tau": 0.005}, str(p))
    data = json.loads(p.read_text())
    assert len(data["sourceSha256"]) == 64 and data["versions"]["numpy"] == np.__version__
    assert data["params"]["ARmax"] == 100.0 and "motorModel" in data


# ---------------------------------------------------------------------------------------------------------------
# Extended checks (N5, N6, V1-V3, D1) and the exhaust-velocity efficiency hook
# ---------------------------------------------------------------------------------------------------------------
try:
    import rocketcea  # noqa: F401
    HAVE_CEA = True
except Exception:
    HAVE_CEA = False
needs_cea = pytest.mark.skipif(not HAVE_CEA, reason="RocketCEA (gfortran build) not installed")


@pytest.fixture(scope="module")
def configured():
    p = ns.resolve_design_point(dict(ns.SEA_LEVEL_75KM_PRESET))
    ns.configure_nozzle_models(p)
    return p


@needs_cea
def test_thrust_coefficient_and_cea_interpolation_checks_pass(configured):
    res = ns.run_extended_independent_checks(None, configured)
    assert [c["id"] for c in res] == ["N5", "N6"]
    assert all(c["passed"] for c in res), [(c["id"], c["detail"]) for c in res if not c["passed"]]


@needs_cea
def test_ve_efficiency_default_is_bitwise_neutral_and_scales_momentum_thrust(configured):
    args = ([2.0, 2.0], [101325.0, 3.0e4], [0.2, 0.9], 0.01, [8.0e6, 9.0e6], 2900.0, 300.0, 1.2)
    saved = dict(ns.NOZZLE_MODEL)
    try:
        ns.NOZZLE_MODEL.update({"separation": "off"})
        ns.NOZZLE_MODEL.pop("ve_eff", None)
        base = ns.compute_variable_nozzle_state(*args)
        ns.NOZZLE_MODEL["ve_eff"] = 1.0
        same = ns.compute_variable_nozzle_state(*args)
        ns.NOZZLE_MODEL["ve_eff"] = 0.9
        low = ns.compute_variable_nozzle_state(*args)
    finally:
        ns.NOZZLE_MODEL.clear(); ns.NOZZLE_MODEL.update(saved)
    assert np.array_equal(base["totalThrust"], same["totalThrust"]) and np.array_equal(base["momentumThrust"], same["momentumThrust"])
    assert np.allclose(low["momentumThrust"], 0.9 * base["momentumThrust"], rtol=1e-12)
    assert np.array_equal(low["pressureThrust"], base["pressureThrust"])      # pressure term untouched


def _synthetic_burn(scale_v=1.0, scale_impulse=1.0, scale_mdot=1.0):
    from scipy.integrate import solve_ivp
    t = np.concatenate([np.linspace(0, 5, 51), np.linspace(5.1, 20, 150)])
    m_prop, dry, F0 = 100.0, 50.0, 8000.0
    mdot = np.full_like(t, m_prop / t[-1]) * scale_mdot
    F = np.full_like(t, F0)
    burned = np.concatenate([[0.0], np.cumsum(0.5 * (mdot[1:] + mdot[:-1]) * np.diff(t))])
    m = dry + np.clip(m_prop - burned, 0, m_prop)
    mf = lambda tt: np.interp(tt, t, m)
    sol = solve_ivp(lambda tt, y: [y[1], F0 / mf(tt) - ns.gravity_at(y[0])], (0, t[-1]), [0.0, 0.0], t_eval=t, rtol=1e-10, atol=1e-9)
    imp = float(np.trapz(F, t)) if not hasattr(np, "trapezoid") else float(np.trapezoid(F, t))
    out = {"dataset": {"time": t, "massFlowRate": mdot, "fixedTotalThrust": F, "adaptiveTotalThrust": F},
           "impulseFixed": imp * scale_impulse, "impulseAdaptive": imp * scale_impulse, "actuatorMass": 0.0,
           "backends": {"fixed": "1dof_isa", "adaptive": "1dof_isa"}}
    for side in ("fixed", "adaptive"):
        out[side] = {"flight": {"t": t, "altitude": sol.y[0], "velocity": sol.y[1] * scale_v}}
    params = {"impulse": m_prop * 250.0 * ns.G0, "isp": 250.0, "dryMass": dry}
    return out, params


def test_stage1_checks_pass_on_an_exact_synthetic_burn():
    res, params = _synthetic_burn()
    checks = ns.run_stage1_verification_checks(res, params)
    assert [c["id"] for c in checks] == ["V1", "V2", "V3"]
    assert all(c["passed"] for c in checks), [(c["id"], c["detail"]) for c in checks if not c["passed"]]


def test_stage1_checks_can_fail():
    res, params = _synthetic_burn(scale_impulse=1.001)
    assert not [c for c in ns.run_stage1_verification_checks(res, params) if c["id"] == "V1"][0]["passed"]
    res, params = _synthetic_burn(scale_mdot=1.01)
    assert not [c for c in ns.run_stage1_verification_checks(res, params) if c["id"] == "V2"][0]["passed"]
    res, params = _synthetic_burn(scale_v=1.05)       # burnout faster than thrust alone allows
    assert not [c for c in ns.run_stage1_verification_checks(res, params) if c["id"] == "V3"][0]["passed"]


def test_actuator_conversion_audit_flags_the_known_discrepancy(configured):
    d1 = ns.audit_actuator_dimensional_consistency(dict(configured), configured["AR0"], configured["ARmax"])[0]
    assert d1["id"] == "D1" and not d1["passed"] and "FINDING" in d1["detail"]
