"""
Automated Verification Suite: Dynamic Structural Thrust Oscillation & Pogo Longitudinal Coupling (Item 13)
=============================================================================================================
Grounded in:
  - NASA SP-8079: "Prevention of Coupled Structure-Propulsion Instability (Pogo)", NASA Space Vehicle Design Criteria (Structures), 1970
  - Rubin, S., "Longitudinal Instability of Liquid Rockets Due to Propulsion Feedback (Pogo)", J. Spacecraft & Rockets, 1966
  - NASA SP-8007: "Buckling of Thin-Walled Circular Cylinders", NASA Space Vehicle Design Criteria, 1968
  - Flandro, G. A., "Vortex Driving Mechanism in Oscillatory Rocket Flows", J. Propulsion & Power, 1986

Verifies:
  1. Section 36 physical constants, structural natural frequency m^(-0.5) mass scaling, and DMF resonance peak Q = 1/(2*zeta).
  2. Exact bitwise backward compatibility when enableThrustOscillation is False or omitted.
  3. Symmetric, zero-favoritism evaluation across both fixed and adaptive nozzles.
  4. Actuator holding force pogo margin of safety (MS >= 0.50 per NASA-STD-5001) vs violation under undersized locking mechanisms.
"""

import math

import numpy as np
import pytest
from test_phase1_remediation import get_base_params

import nozzle_sim_21_v4_evidence as sim
import primary_mission_config as pmc


def test_thrust_oscillation_physics_constants_and_scaling():
    """Verify Section 36 physical constants, natural frequency mass scaling, and DMF resonance peak."""
    assert hasattr(pmc, "DEFAULT_ENABLE_THRUST_OSCILLATION")
    assert pmc.DEFAULT_ENABLE_THRUST_OSCILLATION is False
    assert pmc.DEFAULT_POGO_AMPLITUDE_FRACTION == pytest.approx(0.025, abs=1e-4)
    assert pmc.DEFAULT_COMBUSTION_ACOUSTIC_FREQ_HZ == pytest.approx(28.0, abs=0.1)
    assert pmc.DEFAULT_VEHICLE_STRUCTURAL_STIFFNESS_N_M == pytest.approx(3.5e6, rel=1e-3)
    assert pmc.DEFAULT_STRUCTURAL_DAMPING_RATIO == pytest.approx(0.020, abs=1e-4)
    assert pmc.DEFAULT_POGO_SAFETY_MARGIN_THRESHOLD == pytest.approx(0.50, abs=1e-3)
    assert pmc.DEFAULT_ACTUATOR_HOLDING_FORCE_N == pytest.approx(2000.0, abs=1.0)

    # 1. Natural structural frequency scaling: f_struct = (1 / 2*pi) * sqrt(k / m)
    f_liftoff = pmc.compute_vehicle_structural_frequency(278.0, k_axial=3.5e6)
    expected_f_liftoff = (1.0 / (2.0 * math.pi)) * math.sqrt(3.5e6 / 278.0)
    assert f_liftoff == pytest.approx(expected_f_liftoff, rel=1e-5)
    assert 17.0 < f_liftoff < 19.0  # ~17.85 Hz at liftoff

    f_burnout = pmc.compute_vehicle_structural_frequency(65.0, k_axial=3.5e6)
    expected_f_burnout = (1.0 / (2.0 * math.pi)) * math.sqrt(3.5e6 / 65.0)
    assert f_burnout == pytest.approx(expected_f_burnout, rel=1e-5)
    assert 35.0 < f_burnout < 38.0  # ~36.93 Hz at burnout

    # Ratio scaling: halving mass increases frequency by sqrt(2)
    f_half = pmc.compute_vehicle_structural_frequency(100.0, k_axial=3.5e6)
    f_full = pmc.compute_vehicle_structural_frequency(200.0, k_axial=3.5e6)
    assert f_half / f_full == pytest.approx(math.sqrt(2.0), rel=1e-5)

    # 2. Dynamic Magnification Factor (DMF) harmonic oscillator resonance
    # At exact resonance (f_struct == f_pogo), DMF reaches Q = 1 / (2 * zeta) = 1 / 0.04 = 25.0
    dmf_res = pmc.compute_dynamic_magnification_factor(28.0, f_pogo_hz=28.0, zeta=0.020)
    assert dmf_res == pytest.approx(25.0, rel=1e-5)

    # Far off-resonance (f_struct -> 0), DMF approaches 1.0
    dmf_static = pmc.compute_dynamic_magnification_factor(0.01, f_pogo_hz=28.0, zeta=0.020)
    assert dmf_static == pytest.approx(1.0, abs=0.01)

    # Far above resonance (f_struct >> f_pogo), DMF rolls off towards zero
    dmf_high = pmc.compute_dynamic_magnification_factor(280.0, f_pogo_hz=28.0, zeta=0.020)
    assert dmf_high < 0.02

    # 3. Actuator holding force pogo margin
    res_margin = pmc.compute_actuator_pogo_margin(
        peak_pogo_g=5.0,
        mechanism_mass_kg=3.8,
        holding_force_n=2000.0,
        g0=9.80665,
    )
    # F_inertial = 3.8 * 5.0 * 9.80665 = 186.326 N
    # margin_sf = (2000 / 186.326) - 1.0 = 9.73 >> 0.50
    assert res_margin["peakInertialForceN"] == pytest.approx(186.326, abs=0.1)
    assert res_margin["pogoMarginOfSafety"] > 8.0
    assert res_margin["isPogoSafe"] is True


def test_thrust_oscillation_backward_compatibility():
    """Verify exact bitwise backward compatibility when enableThrustOscillation is False or omitted."""
    params_default = get_base_params()
    params_explicit_false = get_base_params()
    params_explicit_false["enableThrustOscillation"] = False

    res_default = sim.compare_nozzles(params_default, force_1dof=True)
    res_false = sim.compare_nozzles(params_explicit_false, force_1dof=True)

    # Exact trajectory kinematics identity
    assert res_default["fixed"]["flight"]["apogee"] == pytest.approx(res_false["fixed"]["flight"]["apogee"], rel=1e-12)
    assert res_default["adaptive"]["flight"]["apogee"] == pytest.approx(res_false["adaptive"]["flight"]["apogee"], rel=1e-12)
    assert res_default["fixed"]["flight"]["burnoutVelocity"] == pytest.approx(res_false["fixed"]["flight"]["burnoutVelocity"], rel=1e-12)
    assert res_default["adaptive"]["flight"]["burnoutVelocity"] == pytest.approx(res_false["adaptive"]["flight"]["burnoutVelocity"], rel=1e-12)

    # Diagnostics state
    diag = res_default["thrustOscillation"]
    assert diag["enableThrustOscillation"] is False
    assert diag["fixedPogoSafe"] is True
    assert diag["adaptivePogoSafe"] is True


def test_thrust_oscillation_symmetric_application():
    """Verify symmetric zero-bias evaluation across both fixed and adaptive nozzles."""
    params = get_base_params()
    params = pmc.compute_thrust_oscillation_params(enable_thrust_oscillation=True, base_params=params)

    res = sim.compare_nozzles(params, force_1dof=True)
    diag = res["thrustOscillation"]

    assert diag["enableThrustOscillation"] is True
    assert diag["combustionAcousticFreqHz"] == pytest.approx(28.0, abs=0.1)
    assert diag["pogoAmplitudeFraction"] == pytest.approx(0.025, abs=1e-4)

    # Both fixed and adaptive nozzles must report complete continuous dataset arrays
    ds = res["dataset"]
    for key in [
        "fixedOscillatoryThrustN", "adaptiveOscillatoryThrustN",
        "fixedPogoDynamicG", "adaptivePogoDynamicG",
        "fixedStructuralFreqHz", "adaptiveStructuralFreqHz"
    ]:
        assert key in ds
        assert len(ds[key]) == len(ds["fixedDynamicPressure"])

    # Structural frequency sweeps across the 28 Hz acoustic pogo excitation frequency
    assert np.min(ds["fixedStructuralFreqHz"]) < 20.0
    assert np.max(ds["fixedStructuralFreqHz"]) > 32.0
    assert np.min(ds["adaptiveStructuralFreqHz"]) < 20.0
    assert np.max(ds["adaptiveStructuralFreqHz"]) > 32.0

    # Dynamic magnification factor reaches resonance peak Q ~ 25
    assert diag["fixedPeakDynamicMagnificationFactor"] == pytest.approx(25.0, abs=0.5)
    assert diag["adaptivePeakDynamicMagnificationFactor"] == pytest.approx(25.0, abs=0.5)

    # Both nozzles must be confirmed pogo safe under nominal 1200 N holding force
    assert diag["fixedPogoSafe"] is True
    assert diag["adaptivePogoSafe"] is True
    assert diag["fixedActuatorPogoMargin"] >= 0.50
    assert diag["adaptiveActuatorPogoMargin"] >= 0.50


def test_thrust_oscillation_margins_and_violation():
    """Verify pogo structural safety margins and violation under severe vibration / weak holding force."""
    params_nominal = get_base_params()
    params_nominal["enableThrustOscillation"] = True
    params_nominal["actuatorHoldingForceN"] = 2000.0  # Robust locking latch

    params_weak = get_base_params()
    params_weak["enableThrustOscillation"] = True
    params_weak["actuatorHoldingForceN"] = 40.0   # Extremely weak latch (< 50 N)

    res_nom = sim.compare_nozzles(params_nominal, force_1dof=True)
    res_weak = sim.compare_nozzles(params_weak, force_1dof=True)

    diag_nom = res_nom["thrustOscillation"]
    diag_weak = res_weak["thrustOscillation"]

    # Nominal actuator satisfies NASA-STD-5001 MS >= 0.50
    assert diag_nom["adaptivePogoSafe"] is True
    assert diag_nom["adaptiveActuatorPogoMargin"] > 0.50

    # Weak actuator suffers inertial unseating / back-driving violation
    assert diag_weak["adaptivePogoSafe"] is False
    assert diag_weak["adaptiveActuatorPogoMargin"] < 0.0
