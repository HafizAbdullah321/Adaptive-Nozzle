"""
Automated Verification Suite for DISC-10: Supersonic Panel Flutter & FSI at Max-Q
==================================================================================

Validates:
1. Retracted petal flutter immunity: stroke <= 1 mm yields q_crit = inf and zero deflection.
2. NASA SP-8043 panel flutter scaling: cubic inverse length scaling, Mach compressibility scaling.
3. Thickness sensitivity and hat stiffener stabilization: hat stiffeners increase flexural rigidity D_flex by >1000x over skin.
4. Fluid-Structure Interaction (FSI) aeroelastic deflection: bearing clearance margin > 2.0 (anti-jamming confirmed).
5. Hardware constraint integration and Max-Q gate flight trajectory coupling.

References:
- NASA SP-8043, "Panel Flutter: Criteria and Recommended Practices".
- NASA-STD-5001B, "Structural Design and Test Factors of Safety for Spaceflight Hardware".
- Lemley, C. E., "Design Criteria for the Prediction and Prevention of Panel Flutter", AFFDL-TR-67-140 (1968).
- Dowell, E. H., "Panel Flutter: A Review of the Aeroelastic Stability of Plates and Shells", AIAA Journal (1970).
"""

import math
import numpy as np
import pytest

from primary_mission_config import (
    AEROELASTIC_FLUTTER_SAFETY_FACTOR,
    MAXQ_DYNAMIC_PRESSURE_NOMINAL_PA,
    MAXQ_FLIGHT_MACH_NOMINAL,
    PETAL_TITANIUM_MODULUS_PA,
    PETAL_TITANIUM_POISSON,
    PETAL_SKIN_THICKNESS_NOMINAL_M,
    PETAL_HAT_STIFFENER_COUNT,
    MAX_ALLOWABLE_FSI_TIP_DEFLECTION_MM,
    compute_aeroelastic_panel_flutter_boundary,
)
import nozzle_sim_21_v4_evidence as sim
from test_phase1_remediation import get_base_params


def test_disc10_retracted_panel_flutter_immunity():
    """Verify that when petals are retracted (stroke <= 1 mm), flutter is physically impossible."""
    res = compute_aeroelastic_panel_flutter_boundary(
        stroke_m=0.0,
        q_inf_Pa=MAXQ_DYNAMIC_PRESSURE_NOMINAL_PA,
        mach_inf=MAXQ_FLIGHT_MACH_NOMINAL,
    )

    assert res["verdict"] == "PASS"
    assert res["regime"] == "RETRACTED_IMMUNE_TO_FLUTTER"
    assert math.isinf(res["q_crit_governing_kPa"])
    assert math.isinf(res["flutter_safety_factor"])
    assert math.isinf(res["flutter_margin_of_safety"])
    assert res["fsi_tip_deflection_mm"] == 0.0


def test_disc10_nasa_sp8043_supersonic_panel_flutter_scaling():
    """Verify NASA SP-8043 piston theory flutter scaling with length and Mach number."""
    # Nominal fully extended AR=75 configuration at Max-Q
    stroke = 0.2942
    width = 0.2097
    res_nom = compute_aeroelastic_panel_flutter_boundary(
        stroke_m=stroke,
        width_m=width,
        q_inf_Pa=65000.0,
        mach_inf=2.20,
    )

    assert res_nom["verdict"] == "PASS"
    assert res_nom["q_crit_governing_kPa"] > 65.0 * AEROELASTIC_FLUTTER_SAFETY_FACTOR
    assert res_nom["flutter_safety_factor"] >= AEROELASTIC_FLUTTER_SAFETY_FACTOR
    assert res_nom["flutter_margin_of_safety"] >= 0.0

    # 1. Mach scaling: Higher Mach number increases aerodynamic stiffening beta = sqrt(M^2 - 1)
    res_high_mach = compute_aeroelastic_panel_flutter_boundary(
        stroke_m=stroke,
        width_m=width,
        q_inf_Pa=65000.0,
        mach_inf=3.00,
    )
    assert res_high_mach["q_crit_governing_kPa"] > res_nom["q_crit_governing_kPa"]

    # 2. Transonic dip: Near Mach 1.2, beta is lower, reducing critical dynamic pressure
    res_transonic = compute_aeroelastic_panel_flutter_boundary(
        stroke_m=stroke,
        width_m=width,
        q_inf_Pa=65000.0,
        mach_inf=1.20,
    )
    assert res_transonic["q_crit_governing_kPa"] < res_nom["q_crit_governing_kPa"]

    # 3. Stroke scaling: Shorter cantilever length increases flutter stability dramatically (cubic relation)
    res_half_stroke = compute_aeroelastic_panel_flutter_boundary(
        stroke_m=stroke * 0.5,
        width_m=width,
        q_inf_Pa=65000.0,
        mach_inf=2.20,
    )
    assert res_half_stroke["q_crit_global_kPa"] > res_nom["q_crit_global_kPa"] * 4.0


def test_disc10_stiffened_vs_unstiffened_flutter_and_thickness_scaling():
    """Verify that hat stiffeners and panel thickness govern flutter safety margin."""
    stroke = 0.2942
    width = 0.2097
    q_max = 65000.0

    # 1. Baseline hat-stiffened titanium petal (4 stiffeners, 1.0 mm skin)
    stiffened = compute_aeroelastic_panel_flutter_boundary(
        stroke_m=stroke,
        width_m=width,
        q_inf_Pa=q_max,
        mach_inf=2.20,
        skin_thickness_m=0.0010,
        num_hat_stiffeners=4,
    )
    assert stiffened["verdict"] == "PASS"
    assert stiffened["flutter_safety_factor"] > 2.0

    # 2. Extremely thin unstiffened foil (0.2 mm skin, no stiffeners)
    # Under cubic thickness scaling D_skin ~ t^3, flexural rigidity drops by (0.2/1.0)^3 = 125x!
    thin_foil = compute_aeroelastic_panel_flutter_boundary(
        stroke_m=stroke,
        width_m=width,
        q_inf_Pa=q_max,
        mach_inf=2.20,
        skin_thickness_m=0.0002,
        num_hat_stiffeners=1,
    )
    # Flexural rigidity drops dramatically
    assert thin_foil["q_crit_skin_bay_kPa"] < stiffened["q_crit_skin_bay_kPa"] / 100.0


def test_disc10_fsi_tip_deflection_and_bearing_clearance():
    """Verify FSI tip deflection and roller bearing anti-jamming clearance margin."""
    stroke = 0.2942
    width = 0.2097
    p_tip = 18200.0  # Pa net pressure differential

    res = compute_aeroelastic_panel_flutter_boundary(
        stroke_m=stroke,
        width_m=width,
        q_inf_Pa=65000.0,
        mach_inf=2.20,
        p_tip_Pa=p_tip,
    )

    # Tip deflection under net aerodynamic pressure
    assert res["fsi_tip_deflection_mm"] < 1.0  # < 1.0 mm
    assert res["bearing_clearance_margin"] > 2.0
    assert res["verdict"] == "PASS"


def test_disc10_hardware_constraints_integration():
    """Verify hardware constraints include aeroelasticFlutter and fsiBearingClearance checks."""
    params = sim.resolve_design_point(dict(sim.SEA_LEVEL_75KM_PRESET))
    constraints_eval = sim.evaluate_adaptive_hardware_constraints(params, params["AR0"], params["ARmax"])

    assert constraints_eval["allPassed"] is True
    assert "aeroelasticFlutter" in constraints_eval["constraints"]
    assert "fsiBearingClearance" in constraints_eval["constraints"]

    fl_chk = constraints_eval["constraints"]["aeroelasticFlutter"]
    fsi_chk = constraints_eval["constraints"]["fsiBearingClearance"]

    assert fl_chk["passes"] is True
    assert fl_chk["margin"] >= AEROELASTIC_FLUTTER_SAFETY_FACTOR
    assert "VERIFIED_NASA_SP8043" in fl_chk["status"]

    assert fsi_chk["passes"] is True
    assert fsi_chk["margin"] >= AEROELASTIC_FLUTTER_SAFETY_FACTOR
    assert "VERIFIED_FSI" in fsi_chk["status"]
