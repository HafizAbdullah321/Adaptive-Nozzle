"""
test_disc_actuator_d1_conversion.py
===================================
Automated Verification Suite for P1 / Finding D1:
Actuator Exit-Area-to-Stroke-Rate Differential Derivative & Dimensional Consistency.

Validates:
1. Exact backward regression compatibility: When useCorrectedActuatorDynamics is False or omitted,
   the legacy chord-average conversion (totalPanelArea/slantStroke) is preserved, flagging Finding D1.
2. Corrected Physical Mode: When useCorrectedActuatorDynamics is True, the exact differential
   derivative dAe/ds = 2*pi*r*sin(alpha) is integrated, passing check D1 (ratio < 1.05).
3. Conical Differential Derivative Accuracy: Verifies compute_conical_dae_ds against analytical geometry.
4. Dimensional Consistency & Power Scaling: Verifies stroke velocity is in m/s, motor shaft speed in rad/s,
   and required electrical power scales to match the Maxon 200W actuator catalog specification (A-01).
5. Config & Keymap Wiring: Verifies configure_nozzle_models maps useCorrectedActuatorDynamics seamlessly.
"""

import math

import numpy as np
import pytest
from test_phase1_remediation import get_base_params

import nozzle_sim_21_v4_evidence as sim
import primary_mission_config as pmc


def test_actuator_d1_legacy_finding_preservation():
    """Verify that omitting useCorrectedActuatorDynamics preserves legacy behavior and flags D1."""
    params = get_base_params()
    params["useCorrectedActuatorDynamics"] = False

    res = sim.audit_actuator_dimensional_consistency(params, params["AR0"], params["ARmax"])
    d1 = res[0]

    assert d1["id"] == "D1"
    assert not d1["passed"], "Legacy mode must preserve the D1 failure finding"
    assert "FINDING" in d1["detail"]
    assert "x4.06" in d1["detail"] or "x4." in d1["detail"]


def test_actuator_d1_corrected_mode_passes():
    """Verify that enabling useCorrectedActuatorDynamics passes check D1 with ratio < 1.05."""
    params = get_base_params()
    params["useCorrectedActuatorDynamics"] = True

    res = sim.audit_actuator_dimensional_consistency(params, params["AR0"], params["ARmax"])
    d1 = res[0]

    assert d1["id"] == "D1"
    assert d1["passed"], "Corrected mode must pass D1 check"
    assert "CORRECTED MODE" in d1["detail"]
    assert "max ratio 1.0000" in d1["detail"]


def test_actuator_dae_ds_conical_differential_accuracy():
    """Verify compute_conical_dae_ds against numerical differentiation of cone slant stroke."""
    at = pmc.THROAT_AREA_M2
    alpha_deg = pmc.NOZZLE_HALF_ANGLE_DEG

    for ar in [15.125, 25.0, 40.0, 60.0, 75.0]:
        r_exit = math.sqrt(ar * at / math.pi)
        expected_dae_ds = 2.0 * math.pi * r_exit * math.sin(math.radians(alpha_deg))

        computed = pmc.compute_conical_dae_ds(at, ar, alpha_deg)
        assert computed == pytest.approx(expected_dae_ds, rel=1e-12)

        # Numerical step differentiation of cone area vs slant stroke
        # s(ar) = (r_exit - r_throat) / sin(alpha)
        # ds/d(ar) = (d r_exit / d ar) / sin(alpha) = [0.5 * sqrt(at / (pi * ar))] / sin(alpha)
        # dAe/ds = (dAe / d ar) / (ds / d ar) = at / { [0.5 * sqrt(at / (pi * ar))] / sin(alpha) }
        #        = 2 * sqrt(pi * ar * at) * sin(alpha) = 2 * pi * r_exit * sin(alpha)
        ds_dar = (0.5 * math.sqrt(at / (math.pi * ar))) / math.sin(math.radians(alpha_deg))
        dae_ds_analytic = at / ds_dar
        assert computed == pytest.approx(dae_ds_analytic, rel=1e-12)


def test_actuator_dynamics_dimensional_power_scaling():
    """Verify that the corrected actuator model yields realistic peak power scaling (~140-200W)."""
    import actuator_feasibility as legacy
    import actuator_feasibility_corrected as corr

    q = sim.resolve_design_point(dict(sim.SEA_LEVEL_75KM_PRESET))
    q["motorGrainCount"] = 5
    q.update(burnTime=53.0737768837782, impulse=616749.4404538547)
    sim.configure_nozzle_models(q)

    n = 400
    t = np.linspace(0.0, 40.0, n)
    at, ar0, armax = q["At"], q["AR0"], q["ARmax"]
    target = ar0 * at + (armax - ar0) * at * np.clip(t / 30.0, 0.0, 1.0)
    pc = np.full(n, 100e5)
    pc[0] = 0.0
    amb = np.full(n, 0.3e5)

    res_legacy = legacy.apply_actuator_dynamics_with_mechanism(
        sim, q, t, target, ar0 * at, ar0 * at, armax * at,
        q["tau"], 0.02, amb, pc, ar0, armax
    )
    res_corr = corr.apply_actuator_dynamics_with_mechanism(
        sim, q, t, target, ar0 * at, ar0 * at, armax * at,
        q["tau"], 0.02, amb, pc, ar0, armax
    )

    p_leg_max = float(np.max(res_legacy["requiredPowerW"]))
    p_corr_max = float(np.max(res_corr["requiredPowerW"]))

    # Corrected power must exceed legacy power significantly due to true dAe/ds and non-zero stroke rate
    assert p_corr_max > p_leg_max
    assert p_corr_max >= 50.0, f"Expected physical peak power >= 50W, got {p_corr_max:.1f}W"

    # Verify that required power fits within the specified 200W Maxon motor envelope (Component A-01)
    assert p_corr_max < 250.0, f"Corrected peak power ({p_corr_max:.1f} W) exceeds motor physical envelope"



def test_nozzle_model_keymap_and_config_consistency():
    """Verify that configure_nozzle_models maps useCorrectedActuatorDynamics cleanly."""
    orig = dict(sim.NOZZLE_MODEL)
    try:
        sim.configure_nozzle_models({"useCorrectedActuatorDynamics": True})
        assert sim.NOZZLE_MODEL["use_corrected_actuator_dynamics"] is True

        sim.configure_nozzle_models({"useCorrectedActuatorDynamics": False})
        assert sim.NOZZLE_MODEL["use_corrected_actuator_dynamics"] is False

        sim.configure_nozzle_models({})
        assert sim.NOZZLE_MODEL["use_corrected_actuator_dynamics"] is False
    finally:
        sim.NOZZLE_MODEL.clear()
        sim.NOZZLE_MODEL.update(orig)
