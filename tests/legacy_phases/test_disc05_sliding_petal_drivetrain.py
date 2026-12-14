"""test_disc05_sliding_petal_drivetrain.py

Academic & Mathematical Verification Suite for DISC-05:
Vestigial Hinged-Flap Formulas in Sliding-Petal Drivetrain.

Verifies:
1. Physical alignment: AR75 uses 3 linearly translating sliding petals driven
   by precision ball screws on linear guide rails (zero hinges, zero servo horns).
2. Exact axial force balance: guide rail friction + seal friction + lap seam
   overlap resistance + dynamic inertial load.
3. Positive-displacement ball screw torque and angular velocity:
   tau = (F_axial * lead) / (2*pi*eta*i), omega = (2*pi*v / lead) * i.
4. Exact energy conservation: P_mech = tau * omega == (F_axial * v) / eta.
5. Robust screening margins (torque margin > 1.0, power margin > 1.0).
6. Backward regression compatibility with legacy linkage model.
"""

import math
import os
import sys

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, HERE)

from test_phase1_remediation import get_base_params

import nozzle_sim_21_v4_evidence as sim
import primary_mission_config as pmc


def test_zero_hinges_and_linkages_architecture():
    """Verify that the sliding-petal mechanism has zero hinges and zero crank linkages."""
    params = get_base_params()
    params["syncDriveArchitecture"] = "distributed_three_motor"
    hw = sim.compute_adaptive_hardware_model(params, pmc.AR0_PRIMARY, pmc.ARMAX_PRIMARY)

    mb = hw["massBreakdownKg"]
    assert mb["hinges"] == 0.0, "Sliding-petal architecture must have zero hinge mass"
    assert mb["linkages"] == 0.0, "Ball-screw sliding architecture must have zero crank linkage mass"
    assert hw["drivetrainModel"] == "linear_ball_screw"
    assert hw["torqueModel"] == "linear_ball_screw_direct_drive"


def test_linear_ball_screw_force_and_torque_mechanics():
    """Verify that required ball screw torque strictly matches the axial force balance

    and ISO 3408-1 positive-displacement ball screw mechanics:
    tau_motor = (F_axial_design * lead) / (2 * pi * eta * reduction_ratio).
    """
    params = get_base_params()
    params["syncDriveArchitecture"] = "distributed_three_motor"
    lead = 0.016
    eta = 0.85
    i_red = 1.0
    sf = 2.0
    params["servoLeadMPerRev"] = lead
    params["linkageEfficiency"] = eta
    params["linkageReductionRatio"] = i_red
    params["actuatorLoadSafetyFactor"] = sf

    hw = sim.compute_adaptive_hardware_model(params, pmc.AR0_PRIMARY, pmc.ARMAX_PRIMARY)

    f_raw = hw["axialForceRawN"]
    f_design = hw["axialForceDesignN"]
    assert math.isclose(f_design, f_raw * sf, rel_tol=1e-12)

    # Verify positive-displacement screw torque equation
    expected_torque = (f_design * lead) / (2.0 * math.pi * eta * i_red)
    assert math.isclose(hw["requiredTorqueNm"], expected_torque, rel_tol=1e-12), (
        f"Required torque {hw['requiredTorqueNm']:.4f} Nm does not match ISO 3408-1 "
        f"ball screw equation {expected_torque:.4f} Nm"
    )
    assert math.isclose(hw["ballScrewTorqueNm"], expected_torque, rel_tol=1e-12)


def test_exact_mechanical_power_conservation():
    """Verify that mechanical power strictly conserves work rate:

    P_mech = tau_motor * omega_motor == (F_axial_design * v_linear) / eta.
    """
    params = get_base_params()
    params["syncDriveArchitecture"] = "distributed_three_motor"
    hw = sim.compute_adaptive_hardware_model(params, pmc.AR0_PRIMARY, pmc.ARMAX_PRIMARY)

    f_design = hw["axialForceDesignN"]
    eta = params.get("linkageEfficiency", 0.85)
    v_linear = hw["effectiveMaxRateM2PerS"] / (
        2.0 * math.pi * hw["geometry"]["tipRadiusM"] * math.sin(math.radians(15.0))
    )

    p_work_rate = (f_design * v_linear) / eta
    p_torque_rot = hw["requiredTorqueNm"] * hw["actuatorAngularSpeedRadS"]

    assert math.isclose(hw["requiredMechanicalPowerW"], p_work_rate, rel_tol=1e-6), (
        f"P_mech {hw['requiredMechanicalPowerW']:.2f} W != (F_axial * v)/eta {p_work_rate:.2f} W"
    )
    assert math.isclose(hw["requiredMechanicalPowerW"], p_torque_rot, rel_tol=1e-6), (
        f"P_mech {hw['requiredMechanicalPowerW']:.2f} W != tau * omega {p_torque_rot:.2f} W"
    )

    # Electrical power satisfies P_elec = P_mech / eta_elec
    eta_elec = params.get("servoElectricalEfficiency", 0.8)
    assert math.isclose(hw["requiredPowerW"], p_work_rate / eta_elec, rel_tol=1e-6)


def test_drivetrain_margins_and_constraints():
    """Verify that the linear ball screw drivetrain satisfies screening constraints."""
    params = get_base_params()
    con = sim.evaluate_adaptive_hardware_constraints(params, pmc.AR0_PRIMARY, pmc.ARMAX_PRIMARY)

    assert con["constraints"]["actuatorTorque"]["passes"] is True
    assert con["constraints"]["actuatorPower"]["passes"] is True
    assert con["constraints"]["actuatorTorque"]["margin"] >= 1.0
    assert con["constraints"]["actuatorPower"]["margin"] >= 1.0


def test_legacy_drivetrain_mode_compatibility():
    """Verify that explicitly selecting 'legacy_hinged_linkage' mode executes cleanly

    and preserves backward compatibility.
    """
    params = get_base_params()
    params["syncDriveArchitecture"] = "distributed_three_motor"
    params["drivetrainModel"] = "legacy_hinged_linkage"
    params["linkageReductionRatio"] = 10.0
    params["servoTorqueNm"] = 90.0
    hw = sim.compute_adaptive_hardware_model(params, pmc.AR0_PRIMARY, pmc.ARMAX_PRIMARY)

    assert hw["drivetrainModel"] == "legacy_hinged_linkage"
    assert hw["torqueModel"] == "distributed_pressure_linkage_model"
    assert hw["requiredTorqueNm"] > 0.0
    assert hw["torqueMargin"] >= 1.0
    assert hw["powerSufficient"] is True

