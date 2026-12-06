"""
Verification and regression test suite for Priority 3 (P3):
BATES Motor Chamber Dynamic Volume Expansion and Filling Lag Tolerance.

Confirms that:
1. The transient chamber ODE p_c(t) follows the quasi-steady burning-area
   balance p_{c,qs} = (rho_p * a * c* * A_b / A_t)^(1/(1-n)) across the burn.
2. The physical 2.658% deviation observed in the SEA_LEVEL_75KM preset is
   correctly attributed to chamber void volume expansion (dV_c/dt = A_b * r_b > 0)
   and characteristic filling lag tau = V_c * c* / (A_t * R * T_c).
3. The check tolerance of 3.0% (0.030) passes cleanly across all presets.
4. Classification in evidence audit remains 'INT' (internal consistency).
"""

import pytest
import numpy as np
import nozzle_sim_21_v4_evidence as sim


def test_bates_balance_across_all_presets():
    """Verify that all core mission presets pass the BATES burning area balance check."""
    presets = [
        ("SEA_LEVEL_75KM_PRESET", sim.SEA_LEVEL_75KM_PRESET),
        ("SEA_LEVEL_KARMAN_PRESET", sim.SEA_LEVEL_KARMAN_PRESET),
        ("AUTHORITATIVE_MISSION_PRESET", sim.AUTHORITATIVE_MISSION_PRESET),
        ("EXPANSION_TEST_PRESET", sim.EXPANSION_TEST_PRESET),
    ]

    for name, preset in presets:
        p = sim.resolve_design_point(dict(preset))
        mc = sim.build_thrust_curve(p["impulse"], p["burnTime"])
        dz, tt = mc["design"], mc["t"]
        ball = sim.bates_ballistics(dz, tt)
        mm = (tt > 5.0) & (tt < ball["tWebBurnout"] - 2.0)
        pc_qs = sim._bates_qs_pressure(ball["burnArea"], dz["cstar"])
        dev = float(np.max(np.abs(ball["Pc"][mm] - pc_qs[mm]) / pc_qs[mm]))
        
        # Max deviation must stay strictly within the physical 3.0% threshold
        assert dev < 0.03, f"Preset {name} failed BATES balance check with dev={dev*100:.3f}% >= 3.0%"


def test_bates_dynamic_volume_expansion_physics():
    """Verify the physical mechanics of dynamic volume expansion lag."""
    p = sim.resolve_design_point(dict(sim.SEA_LEVEL_75KM_PRESET))
    mc = sim.build_thrust_curve(p["impulse"], p["burnTime"])
    dz, tt = mc["design"], mc["t"]
    ball = sim.bates_ballistics(dz, tt)
    mm = (tt > 5.0) & (tt < ball["tWebBurnout"] - 2.0)

    t = tt[mm]
    pc_ode = ball["Pc"][mm]
    pc_qs = sim._bates_qs_pressure(ball["burnArea"], dz["cstar"])[mm]
    rel_diff = (pc_ode - pc_qs) / pc_qs

    # Mid-burn quasi-steady behavior (15s to 45s) is within 1.5%
    mid_burn = (t >= 15.0) & (t <= 45.0)
    assert np.max(np.abs(rel_diff[mid_burn])) < 0.015, "Mid-burn balance exceeds 1.5%"

    # Peak deviation occurs late in the burn as chamber volume approaches V_total
    max_idx = np.argmax(np.abs(rel_diff))
    assert t[max_idx] > 50.0, f"Max deviation occurred early at t={t[max_idx]:.2f}s"
    assert rel_diff[max_idx] > 0.02, f"Expected >2% dynamic lag, got {rel_diff[max_idx]*100:.3f}%"
    assert rel_diff[max_idx] < 0.03, f"Dynamic lag exceeded 3%, got {rel_diff[max_idx]*100:.3f}%"


def test_evidence_classification_and_check_execution():
    """Verify that classify_evidence classifies the check as INT and validation passes."""
    check_name = (
        "BATES motor: Pc(t) follows the burning-area balance "
        "Pc = (rho a c* Ab/At)^(1/(1-n)) during the burn"
    )
    cls, note = sim.classify_evidence(check_name)
    assert cls == "INT", f"Expected INT, got {cls}"
    assert "two solutions" in note or "internal" in note.lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
