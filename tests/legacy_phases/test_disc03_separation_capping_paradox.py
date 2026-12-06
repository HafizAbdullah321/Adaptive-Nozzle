"""test_disc03_separation_capping_paradox.py

Academic & Mathematical Verification Suite for DISC-03:
Flow Separation Modeling & Negative-Thrust Capping Paradox.

Verifies:
1. Physical relief of adverse negative pressure in deep overexpansion under
   "physical" / "none" separation thrust cap (Schmucker / Summerfield gas dynamics).
2. Exact Schmucker truncated bell momentum and pressure thrust formulations
   (Huzel & Huang, Sutton & Biblarz, NASA SP-8120).
3. Smooth mathematical continuity across the dynamic separation threshold.
4. Backward regression compatibility of the legacy "attached_net" conservative cap.
5. Invariance of nominal AR0 = 15.125 sea-level lift-off attached flow.
"""

import math
import os
import sys
import pytest
import numpy as np

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, HERE)

import primary_mission_config as pmc
import nozzle_sim_21_v4_evidence as sim


def test_physical_separation_relieves_negative_pressure_drag():
    """Verify that under deep overexpansion (AR=75 at sea level), physical separated flow

    strictly relieves the unphysical attached negative pressure drag (F_sep > F_att).
    """
    mdot = np.array([10.0])
    Pa = np.array([101325.0])
    At = pmc.THROAT_AREA_M2
    Ae = np.array([At * 75.0])
    Pc = np.array([6.0e6])
    Tc = 3400.0
    R = 295.0
    gamma = 1.20

    # 1. Evaluate physical separation (uncapped)
    sim.NOZZLE_MODEL["separation"] = "schmucker"
    sim.NOZZLE_MODEL["separation_thrust_cap"] = "physical"
    sim.NOZZLE_MODEL["apply_conical_divergence"] = False
    sim.NOZZLE_MODEL["ve_eff"] = 1.0
    res_phys = sim.compute_variable_nozzle_state(mdot, Pa, Ae, At, Pc, Tc, R, gamma)

    assert bool(res_phys["separated"][0]) is True, (
        "AR=75 at sea level must separate under Schmucker criterion"
    )

    f_phys = res_phys["totalThrust"][0]
    f_att_net = res_phys["attachedNetThrust"][0]
    relief = res_phys["separationReliefN"][0]

    # In deep overexpansion, exit pressure Pe is ~5.6 kPa << 101.3 kPa ambient.
    # Attached pressure thrust is massively negative (~ -5.7 kN).
    # Physical separation truncates the bell to AR_eff ~ 19.2, relieving this suction.
    assert f_phys > f_att_net, (
        f"Physical separation thrust ({f_phys:.1f} N) must exceed attached thrust ({f_att_net:.1f} N)"
    )
    assert relief > 1500.0, (
        f"Separation relief ({relief:.1f} N) must be substantial (>1500 N) due to relieved suction"
    )
    assert math.isclose(f_phys - f_att_net, relief, rel_tol=1e-12)


def test_schmucker_truncation_exact_physics():
    """Verify that separated thrust matches the exact momentum and pressure integral

    at the Schmucker separation station.
    """
    mdot = np.array([5.0])
    Pa = np.array([101325.0])
    At = 0.0008
    Ae = np.array([At * 50.0])
    Pc = np.array([5.0e6])
    Tc = 3300.0
    R = 290.0
    gamma = 1.22

    sim.NOZZLE_MODEL["separation"] = "schmucker"
    sim.NOZZLE_MODEL["separation_thrust_cap"] = "physical"
    res = sim.compute_variable_nozzle_state(mdot, Pa, Ae, At, Pc, Tc, R, gamma)

    ar_eff = res["effectiveAR"][0]
    assert 1.0 < ar_eff < 50.0, f"Separation station {ar_eff:.2f} must be inside divergent bell"

    # Verify that total thrust equals momentum + pressure - friction
    mom = res["momentumThrust"][0]
    prs = res["pressureThrust"][0]
    f_fr = res["frictionLoss"][0]
    expected_f = max(mom + prs - f_fr, 0.0)

    assert math.isclose(res["totalThrust"][0], expected_f, rel_tol=1e-12), (
        f"Total thrust {res['totalThrust'][0]} != mom ({mom}) + prs ({prs}) - f_fr ({f_fr})"
    )


def test_continuity_at_separation_threshold():
    """Verify that the separation model is mathematically continuous across the

    boundary Pe/Pa = (1.88 Me - 1)^(-0.64).
    """
    _md = np.array([2.0])
    _Ae = np.array([0.016])
    at = 0.0008
    _Pc = np.array([6.0e6])
    _Tc0 = 3400.0
    _R0 = 295.0
    _g0 = 1.20

    # Get attached exit conditions
    sim.NOZZLE_MODEL.update({"separation": "off", "cf": 0.0})
    st0 = sim.compute_variable_nozzle_state(_md, np.array([1.0e5]), _Ae, at, _Pc, _Tc0, _R0, _g0)
    pe_exit = float(st0["Pe"][0])
    me_exit = float(st0["Me"][0])

    sim.NOZZLE_MODEL.update({"separation": "schmucker", "cf": 0.0, "separation_thrust_cap": "physical"})
    thr = float(sim.schmucker_ratio(me_exit))
    eps = 1e-6

    # Just attached (Pa slightly below separation threshold)
    pa_attached = np.array([pe_exit / (thr * (1.0 + eps))])
    f_attached = sim.compute_variable_nozzle_state(_md, pa_attached, _Ae, at, _Pc, _Tc0, _R0, _g0)["totalThrust"][0]

    # Just separated (Pa slightly above separation threshold)
    pa_separated = np.array([pe_exit / (thr * (1.0 - eps))])
    f_separated = sim.compute_variable_nozzle_state(_md, pa_separated, _Ae, at, _Pc, _Tc0, _R0, _g0)["totalThrust"][0]

    rel_diff = abs(f_attached - f_separated) / max(f_attached, 1.0)
    assert rel_diff < 1e-3, (
        f"Thrust discontinuity across separation boundary ({rel_diff:.2e}) exceeds 0.1% tolerance: "
        f"F_att={f_attached:.3f} N, F_sep={f_separated:.3f} N"
    )


def test_legacy_attached_net_capping_preserved():
    """Verify that when 'attached_net' is explicitly requested, the legacy conservative

    cap is strictly maintained for backward compatibility.
    """
    mdot = np.array([10.0])
    Pa = np.array([101325.0])
    At = pmc.THROAT_AREA_M2
    Ae = np.array([At * 75.0])
    Pc = np.array([6.0e6])
    Tc = 3400.0
    R = 295.0
    gamma = 1.20

    sim.NOZZLE_MODEL["separation"] = "schmucker"
    sim.NOZZLE_MODEL["separation_thrust_cap"] = "attached_net"
    res_capped = sim.compute_variable_nozzle_state(mdot, Pa, Ae, At, Pc, Tc, R, gamma)

    assert bool(res_capped["separated"][0]) is True
    # With attached_net cap, totalThrust must be bounded by attachedNetThrust
    assert res_capped["totalThrust"][0] <= res_capped["attachedNetThrust"][0] + 1e-9, (
        "Under attached_net cap, totalThrust must not exceed attachedNetThrust"
    )
    assert res_capped["separationReliefN"][0] == 0.0, (
        "Under attached_net cap, separation relief is clamped to 0.0"
    )


def test_nominal_ar0_liftoff_unseparated():
    """Verify that at nominal AR0 = 15.125 sea-level lift-off, the nozzle is cleanly

    attached (separated == False), ensuring zero perturbation on standard ascent trajectories.
    """
    mdot = np.array([10.0])
    Pa = np.array([101325.0])
    At = pmc.THROAT_AREA_M2
    Ae0 = np.array([At * pmc.AR0_PRIMARY])
    Pc = np.array([6.0e6])
    Tc = 3400.0
    R = 295.0
    gamma = 1.20

    for cap_mode in ("physical", "none", "attached_net"):
        sim.NOZZLE_MODEL["separation"] = "schmucker"
        sim.NOZZLE_MODEL["separation_thrust_cap"] = cap_mode
        res = sim.compute_variable_nozzle_state(mdot, Pa, Ae0, At, Pc, Tc, R, gamma)

        assert res["separated"][0] is False or res["separated"][0] == 0, (
            f"Nominal AR0={pmc.AR0_PRIMARY:.3f} must not separate at sea level under cap_mode={cap_mode}"
        )
        assert res["effectiveAR"][0] == pmc.AR0_PRIMARY
        assert res["separationReliefN"][0] == 0.0
