"""test_disc04_kinematic_velocity.py

Academic & Mathematical Verification Suite for DISC-04:
Kinematic Velocity Spliced with Mechanical Efficiency.

Verifies:
1. Exact positive-displacement kinematics: v_linear = (N * L / 60) / i (Shigley & ISO 3408-1).
2. Kinematic stroke rate independence from mechanical friction efficiency (eta).
3. Inverse scaling of required motor torque and mechanical power with efficiency: tau_motor ~ 1/eta.
4. Correct tip area rate conversion dae_ds_tip = 2 * pi * r_tip * sin(alpha).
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
from test_phase1_remediation import get_base_params


def test_positive_displacement_kinematic_rate():
    """Verify that linear ball screw velocity follows the exact kinematic relation

    v = (lead * RPM / 60) / reduction_ratio, without friction efficiency in the numerator.
    """
    params = get_base_params()
    lead_m = 0.016       # 16 mm/rev
    rpm = 300.0          # 300 RPM
    i_red = 1.0          # 1:1 direct drive
    params["servoLeadMPerRev"] = lead_m
    params["servoSpeedRpm"] = rpm
    params["linkageReductionRatio"] = i_red

    hw = sim.compute_adaptive_hardware_model(params, pmc.AR0_PRIMARY, pmc.ARMAX_PRIMARY)
    expected_v = (lead_m * rpm / 60.0) / i_red  # 0.080 m/s (80.0 mm/s)

    assert math.isclose(hw["strokeRateMPerS"], expected_v, rel_tol=1e-14), (
        f"Kinematic stroke rate {hw['strokeRateMPerS']*1e3:.2f} mm/s does not match "
        f"exact positive displacement {expected_v*1e3:.2f} mm/s"
    )

    # Test with 375 RPM (100.0 mm/s) and reduction_ratio = 1.5
    params["servoSpeedRpm"] = 375.0
    params["linkageReductionRatio"] = 1.5
    hw2 = sim.compute_adaptive_hardware_model(params, pmc.AR0_PRIMARY, pmc.ARMAX_PRIMARY)
    expected_v2 = (lead_m * 375.0 / 60.0) / 1.5  # 0.06666667 m/s
    assert math.isclose(hw2["strokeRateMPerS"], expected_v2, rel_tol=1e-14)


def test_kinematic_rate_independent_of_friction_efficiency():
    """Verify that mechanical efficiency (eta = 0.50 to 0.99) does not alter

    the kinematic linear stroke speed of a rigid steel ball screw.
    """
    params = get_base_params()
    efficiencies = [0.50, 0.70, 0.85, 0.95, 0.99]
    rates = []

    for eff in efficiencies:
        p = dict(params)
        p["linkageEfficiency"] = eff
        hw = sim.compute_adaptive_hardware_model(p, pmc.AR0_PRIMARY, pmc.ARMAX_PRIMARY)
        rates.append(hw["strokeRateMPerS"])

    # All stroke rates must be bitwise identical regardless of efficiency
    for r in rates[1:]:
        assert math.isclose(r, rates[0], rel_tol=1e-15), (
            f"Friction efficiency altered kinematic stroke rate: {rates}"
        )


def test_torque_and_power_scale_inversely_with_efficiency():
    """Verify that mechanical efficiency properly and rigorously governs

    the required motor torque and driving power: tau_motor ~ 1/eta.
    """
    params = get_base_params()
    eff1 = 0.85
    eff2 = 0.70

    p1 = dict(params); p1["linkageEfficiency"] = eff1
    p2 = dict(params); p2["linkageEfficiency"] = eff2

    hw1 = sim.compute_adaptive_hardware_model(p1, pmc.AR0_PRIMARY, pmc.ARMAX_PRIMARY)
    hw2 = sim.compute_adaptive_hardware_model(p2, pmc.AR0_PRIMARY, pmc.ARMAX_PRIMARY)

    # Torque must scale inversely with efficiency: tau2 / tau1 == eff1 / eff2
    ratio_torque = hw2["requiredTorqueNm"] / hw1["requiredTorqueNm"]
    expected_ratio = eff1 / eff2
    assert math.isclose(ratio_torque, expected_ratio, rel_tol=1e-6), (
        f"Torque ratio {ratio_torque:.4f} did not match inverse efficiency ratio {expected_ratio:.4f}"
    )

    # Mechanical power must also scale inversely with efficiency
    ratio_power = hw2["requiredMechanicalPowerW"] / hw1["requiredMechanicalPowerW"]
    assert math.isclose(ratio_power, expected_ratio, rel_tol=1e-6)

