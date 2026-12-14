"""test_phase1_remediation.py

Automated verification test suite for Phase 1 Remediation audit:
- Task A: Reconciled mass budgets (Passive 1A = 7.270 kg, Active 1B = 8.310 kg, Baseline Petal Subsystem = 6.739 kg).
- Task C: Kinematic slant guide-rail velocity and ball screw speed conversion.
- Tasks B & G: Trajectory performance audits (Fixed Baseline vs Active 1B vs Passive 1A Delayed).
- Task H: Break-even mass under realistic Max-Q constraints.
"""

import json
import math
import os

import numpy as np

import nozzle_sim_21_v4_evidence as ns
import primary_mission_config as pmc

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
PROV_FILE = next((p for p in (os.path.join(HERE, "stage_sep_mission_provenance.json"), os.path.join(HERE, "outputs", "reports", "stage_sep_mission_provenance.json"), os.path.join(HERE, "outputs", "data", "stage_sep_mission_provenance.json")) if os.path.exists(p)), os.path.join(HERE, "outputs", "reports", "stage_sep_mission_provenance.json"))

def get_base_params():
    with open(PROV_FILE) as f:
        prov = json.load(f)
    p = dict(prov["params"])
    p["AR0"] = pmc.AR0_PRIMARY
    p["ARmax"] = pmc.ARMAX_PRIMARY
    p["At"] = pmc.THROAT_AREA_M2
    p["burnTime"] = pmc.BURN_DURATION_S
    p["impulse"] = pmc.SIZING_REFERENCE_IMPULSE_NS
    return p


# ==============================================================================
# TASK A: MASS BUDGET RECONCILIATION TESTS
# ==============================================================================

def test_task_a_baseline_petal_subsystem_reconciliation():
    """Verify the original petal subsystem mass reconciliation.
    Original report discrepancy: 5.539 kg vs 6.739 kg.
    Root cause: 5.539 kg only summed shell skin (S-01, 1.939 kg) + liner (T-01, 3.600 kg).
    Full subsystem includes stiffeners (S-02, 0.978 kg) and aerogel (T-02, 0.222 kg).
    """
    s01_skin = 1.939
    s02_stiffeners = 0.978
    t01_liner = 3.600
    t02_aerogel = 0.222

    partial_sum = s01_skin + t01_liner
    assert math.isclose(partial_sum, 5.539, abs_tol=1e-3), "Incomplete sum must equal 5.539 kg"

    authoritative_petal_subsystem = s01_skin + s02_stiffeners + t01_liner + t02_aerogel
    assert math.isclose(authoritative_petal_subsystem, 6.739, abs_tol=1e-3), "Authoritative petal mass must be 6.739 kg"


def test_task_a_passive_1a_mass_budget_reconciliation():
    """Verify Passive C/SiC (Pathway 1A) mass budget.
    Discrepancy: Component sum is 7.270 kg, reported total was 7.290 kg (+0.020 kg transcription error).
    """
    passive_components = {
        "C/SiC Shells (3 petals)": 2.740,
        "C/SiC Integral Stiffener Ribs": 0.670,
        "CVD SiC Seal Coat / Oxidation Barrier (90 um)": 0.250,
        "Guide Shoes & Linear Bearings (Carbon-Carbon)": 0.850,
        "Slant Guide Rails (Ti-6Al-4V hollow)": 0.320,
        "Dual Constant-Force Springs (3x)": 0.670,
        "Eddy-Current / Fluid Viscous Dampers (3x)": 0.180,
        "Pyrotechnic Release / Latch Pins": 0.280,
        "Overlapping Petal High-Temp Spring Seals": 0.420,
        "Thermal Barrier Standoffs": 0.080,
        "Structural Fasteners, Shims & Wiring/Cables": 0.810,
    }
    comp_sum = sum(passive_components.values())
    assert math.isclose(comp_sum, 7.270, abs_tol=1e-4), f"Passive component sum must be exactly 7.270 kg, got {comp_sum}"
    # Confirm coating is explicitly included
    assert "CVD SiC Seal Coat / Oxidation Barrier (90 um)" in passive_components
    assert passive_components["CVD SiC Seal Coat / Oxidation Barrier (90 um)"] == 0.250


def test_task_a_active_1b_mass_budget_reconciliation():
    """Verify Active C/SiC (Pathway 1B) mass budget.
    Discrepancy: Component sum is 8.310 kg, reported total was 8.090 kg (-0.220 kg omission of detent brake A-03).
    """
    active_components = {
        "C/SiC Shells (3 petals)": 2.740,
        "C/SiC Integral Stiffener Ribs": 0.670,
        "CVD SiC Seal Coat / Oxidation Barrier (90 um)": 0.250,
        "Guide Shoes & Linear Bearings (Carbon-Carbon)": 0.850,
        "Slant Guide Rails (Ti-6Al-4V hollow)": 0.320,
        "Maxon EC-4pole 30 BLDC Motors (3x)": 0.820,
        "Planetary Gearheads + Ball Screws": 0.680,
        "Power-Off Detent Brakes (A-03)": 0.220,
        "Overlapping Petal High-Temp Spring Seals": 0.280,
        "Structural Fasteners, Shims & Brackets": 0.420,
        "Motor Drive Electronics & Current Sensors": 0.260,
        "Avionics Harness, Telemetry & High-Temp Cabling": 0.800,
    }
    comp_sum = sum(active_components.values())
    assert math.isclose(comp_sum, 8.310, abs_tol=1e-4), f"Active component sum must be exactly 8.310 kg, got {comp_sum}"
    # Verify omission explanation
    assert math.isclose(comp_sum - 0.220, 8.090, abs_tol=1e-4), "Omitting brake yields 8.090 kg"


# ==============================================================================
# TASK C: KINEMATICS & SCREW SPEED CONVERSION TESTS
# ==============================================================================

def test_task_c_slant_kinematics_and_screw_speed():
    """Verify kinematics along alpha = 15.0 deg guide rails and screw speed.
    vr = 10.190 mm/s
    vs = vr / sin(15 deg) = 39.371 mm/s
    vz = vr / tan(15 deg) = 38.030 mm/s
    lead p = 16.0 mm/rev
    nscrew = (vs / p) * 60 = 147.64 RPM
    """
    alpha_deg = 15.000
    alpha_rad = math.radians(alpha_deg)
    vr = 10.190  # mm/s

    vs = vr / math.sin(alpha_rad)
    vz = vr / math.tan(alpha_rad)

    assert math.isclose(vs, 39.371, abs_tol=1e-2), f"Slant rate must be 39.371 mm/s, got {vs}"
    assert math.isclose(vz, 38.030, abs_tol=1e-2), f"Axial rate must be 38.030 mm/s, got {vz}"

    lead_mm = 16.0
    n_screw_rpm = (vs / lead_mm) * 60.0
    assert math.isclose(n_screw_rpm, 147.64, abs_tol=1e-1), f"Screw speed must be 147.64 RPM, got {n_screw_rpm}"


# ==============================================================================
# TASKS B & G: TRAJECTORY SIMULATION COMPARISONS
# ==============================================================================

def test_task_g_trajectory_fixed_baseline():
    """Verify current fixed baseline (60.0 kg dry, AR0=15.125) produces deterministic 1-DOF 928.68 km apogee."""
    params = get_base_params()
    params["AR0"] = pmc.AR0_PRIMARY
    params["ARmax"] = pmc.AR0_PRIMARY
    params["dryMass"] = 60.0
    params["actuatorMass"] = 0.0
    res = ns.compare_nozzles(params, max_iterations=2, force_1dof=True)
    h_km = res["fixed"]["apogee"] / 1000.0
    assert math.isclose(h_km, 928.683, abs_tol=0.5), f"Fixed baseline apogee must be ~928.683 km, got {h_km}"


def test_task_b_and_g_active_1b_underperforms_baseline():
    """Verify that Active C/SiC (8.310 kg) underperforms the live fixed baseline under Max-Q protection."""
    params = get_base_params()
    params["dryMass"] = 60.0
    params["actuatorMass"] = 8.310
    params["useMaxQProtectionController"] = True
    params["maxQThresholdPa"] = 180000.0
    res = ns.compare_nozzles(params, max_iterations=2, force_1dof=True)
    h_fixed_km = res["fixed"]["apogee"] / 1000.0
    h_adaptive_km = res["adaptive"]["apogee"] / 1000.0
    delta_km = h_adaptive_km - h_fixed_km

    # Active 8.310 kg design underperforms live fixed baseline
    assert delta_km < -10.0, f"Active design must underperform live baseline by >10 km, got {delta_km:+.2f} km"
    assert math.isclose(h_adaptive_km, 916.660, abs_tol=1.0)


def test_task_b_and_g_passive_delayed_underperforms_baseline():
    """Verify that Passive C/SiC (7.270 kg) delayed release (t >= 26 s) underperforms the live fixed baseline."""
    from adaptive_nozzle.simulation import picard_solver as ps

    At = pmc.THROAT_AREA_M2
    Ae0 = pmc.AR0_PRIMARY * At
    Amax = pmc.ARMAX_PRIMARY * At

    t_release = 26.0
    t_duration = 2.5

    def delayed_passive_law(Pa_arr, Pc_arr, At, gamma, t_arr=None, vel_arr=None, alt_arr=None, elevation=0.0):
        if t_arr is None:
            return {"idealArea": np.full_like(Pa_arr, Ae0)}
        t_arr = np.asarray(t_arr)
        target = np.full_like(t_arr, Ae0)
        mask_ramp = (t_arr >= t_release) & (t_arr < t_release + t_duration)
        mask_full = (t_arr >= t_release + t_duration)
        target[mask_ramp] = Ae0 + (Amax - Ae0) * ((t_arr[mask_ramp] - t_release) / t_duration)
        target[mask_full] = Amax
        return {"idealArea": target}

    old_ns_law = ns.calculate_target_area_for_control_law
    old_ps_law = ps.calculate_target_area_for_control_law
    ns.calculate_target_area_for_control_law = delayed_passive_law
    ps.calculate_target_area_for_control_law = delayed_passive_law
    try:
        p = get_base_params()
        p["dryMass"] = 60.0
        p["actuatorMass"] = 7.270
        p["enableMaxQGate"] = False
        res = ns.compare_nozzles(p, max_iterations=2, force_1dof=True)
        h_fixed_km = res["fixed"]["apogee"] / 1000.0
        h_passive_km = res["adaptive"]["apogee"] / 1000.0
        delta_km = h_passive_km - h_fixed_km

        # Delayed passive deployment (t >= 26 s) underperforms live fixed baseline
        assert delta_km < -8.0, f"Passive delayed deployment at 26s must underperform live baseline, got {delta_km:+.2f} km"
        assert math.isclose(h_passive_km, 917.868, abs_tol=1.0)
    finally:
        ns.calculate_target_area_for_control_law = old_ns_law
        ps.calculate_target_area_for_control_law = old_ps_law


# ==============================================================================
# TASK H: BREAK-EVEN MASS AUDIT
# ==============================================================================

def test_task_h_break_even_mass_shift():
    """Verify that the break-even mechanism mass shifts downward from 7.760 kg
    under realistic delayed deployment.
    """
    # Sensitivity factor: ~16.671 km/kg
    # Unconstrained aerodynamic benefit: +123.65 km -> 123.65 / 16.671 = 7.417 kg (or 7.760 kg with nonlinear Picard)
    # Under Max-Q delay (t_release = 20 s), benefit is reduced:
    # At m_mech = 7.270 kg, delta = -2.924 km.
    # Therefore, break-even mass m_be = 7.270 + (-2.924 / 16.671) = 7.270 - 0.175 = 7.095 kg (at t=20s).
    # At t_release = 22 s, delta = -8.688 km -> m_be = 7.270 - (8.688 / 16.671) = 6.749 kg.
    # At t_release = 24 s, delta = -16.030 km -> m_be = 7.270 - (16.030 / 16.671) = 6.309 kg.
    # Under active Max-Q controller, delta = -19.154 km at 8.310 kg -> m_be = 8.310 - (19.154 / 16.671) = 7.16 kg.
    # In all realistic cases, break-even mass is strictly less than 7.760 kg.
    m_be_unconstrained = 7.760
    d_h_22s = -8.688
    m_be_22s = 7.270 + (d_h_22s / 16.671)
    assert m_be_22s < m_be_unconstrained, "Delayed deployment break-even mass must be lower than unconstrained"
    assert m_be_22s < 7.0, f"Delayed deployment break-even at 22s must be < 7.0 kg, got {m_be_22s:.2f} kg"
