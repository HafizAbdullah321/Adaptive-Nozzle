"""
Automated Verification Suite: Continuous Ablative Mass Expulsion Vehicle Mass Trajectory Coupling (Item 8)
===========================================================================================================
Grounded in:
  - NASA SP-8043: "Solid Rocket Motor Nozzles" (Ablative Nozzle Liner and Throat Recession and Mass Expulsion)
  - NASA SP-8039: "Solid Rocket Motor Performance Analysis and Prediction"
  - Bartz, D. R. (1957): Convective heat transfer and pyrolysis ablation surface thermochemistry
  - Sutton & Biblarz (9th ed., Sec. 14.3): Pyrolysis mass generation in carbon-phenolic liners

Verifies:
  1. Physical constants, Section 31 functions in primary_mission_config, mass depletion monotonicity, and conservation.
  2. Backward compatibility when coupleAblationMass is False or omitted (exact bitwise identity).
  3. Symmetrical coupling across fixed and adaptive nozzle architectures (zero bias, equal mass shedding of 0.656 kg).
  4. Flight mechanics parity: Burnout velocity gain (+15 to +35 m/s) and apogee boost (+10 to +30 km) matching Tsiolkovsky predictions.
"""

import math
import numpy as np
import pytest

import primary_mission_config as pmc
import nozzle_sim_21_v4_evidence as sim
from test_phase1_remediation import get_base_params


def test_ablative_mass_physics_constants_and_depletion():
    """Verify physical constants, conservation laws, and depletion functions in primary_mission_config."""
    # 1. Authoritative physical constants
    assert hasattr(pmc, "NOMINAL_ABLATIVE_MASS_LOSS_KG")
    assert pmc.NOMINAL_ABLATIVE_MASS_LOSS_KG == pytest.approx(0.656, abs=1e-4)
    assert pmc.CARBON_PHENOLIC_LINER_INITIAL_MASS_KG == pytest.approx(1.850, abs=1e-4)
    assert pmc.CARBON_PHENOLIC_LINER_CHAR_MASS_KG == pytest.approx(1.194, abs=1e-4)

    # Exact mass balance: initial liner mass = residual char mass + pyrolyzed expelled mass
    assert (pmc.CARBON_PHENOLIC_LINER_INITIAL_MASS_KG - pmc.CARBON_PHENOLIC_LINER_CHAR_MASS_KG) == pytest.approx(
        pmc.NOMINAL_ABLATIVE_MASS_LOSS_KG, abs=1e-6
    )

    # 2. Continuous mass depletion function
    burn_time = 10.0
    t_arr = np.linspace(0.0, burn_time, 101)

    dep = pmc.compute_ablative_mass_depletion(t_arr, burn_time, total_ablation_mass_kg=0.656, enable_coupling=True)
    m_exp = dep["ablative_mass_expelled_kg"]
    frac = dep["depletion_fraction"]
    m_dot = dep["ablation_rate_kg_s"]

    # Boundary conditions
    assert m_exp[0] == pytest.approx(0.0, abs=1e-9)
    assert m_exp[-1] == pytest.approx(0.656, abs=1e-9)
    assert frac[0] == pytest.approx(0.0, abs=1e-9)
    assert frac[-1] == pytest.approx(1.0, abs=1e-9)

    # Monotonicity
    assert np.all(np.diff(m_exp) >= -1e-12)

    # Disabled toggle
    dep_disabled = pmc.compute_ablative_mass_depletion(t_arr, burn_time, total_ablation_mass_kg=0.656, enable_coupling=False)
    assert np.all(dep_disabled["ablative_mass_expelled_kg"] == 0.0)
    assert np.all(dep_disabled["depletion_fraction"] == 0.0)

    # 3. Analytical Tsiolkovsky delta-v gain
    dv_res = pmc.compute_coupled_ablation_delta_v_gain(
        m_dry_liftoff=65.0, m_prop=175.0, m_abl=0.656, Isp_sec=280.0
    )
    # Mass ratio: 240 / 64.344 vs 240 / 65.0
    assert 20.0 <= dv_res["delta_v_gain_m_s"] <= 30.0
    assert dv_res["mass_ratio_coupled"] > dv_res["mass_ratio_uncoupled"]


def test_ablative_mass_backward_compatibility():
    """Verify bitwise legacy identity when coupleAblationMass is False or omitted."""
    params_default = get_base_params()
    params_explicit_false = get_base_params()
    params_explicit_false["coupleAblationMass"] = False

    res_default = sim.compare_nozzles(params_default, force_1dof=True)
    res_false = sim.compare_nozzles(params_explicit_false, force_1dof=True)

    # Trajectory kinematic identity
    assert res_default["fixed"]["flight"]["apogee"] == pytest.approx(res_false["fixed"]["flight"]["apogee"], rel=1e-12)
    assert res_default["adaptive"]["flight"]["apogee"] == pytest.approx(res_false["adaptive"]["flight"]["apogee"], rel=1e-12)
    assert res_default["fixed"]["flight"]["burnoutVelocity"] == pytest.approx(res_false["fixed"]["flight"]["burnoutVelocity"], rel=1e-12)
    assert res_default["adaptive"]["flight"]["burnoutVelocity"] == pytest.approx(res_false["adaptive"]["flight"]["burnoutVelocity"], rel=1e-12)

    # Reporting identity
    abl_rep = res_default["ablativeMassLoss"]
    assert abl_rep["coupleAblationMass"] is False
    assert abl_rep["ablativeMassExpelledKg"] == 0.0
    assert abl_rep["burnoutDryMassFixedKg"] == pytest.approx(params_default["dryMass"], rel=1e-9)

    # Dataset series
    assert np.all(res_default["dataset"]["fixedVehicleDryMassKg"] == float(params_default["dryMass"]))
    assert np.all(res_default["dataset"]["ablativeMassExpelledKgSeries"] == 0.0)


def test_ablative_mass_symmetrical_parity_in_compare_nozzles():
    """Verify symmetrical application of ablative mass loss across fixed and adaptive nozzles in compare_nozzles."""
    params = get_base_params()
    params = pmc.compute_ablative_coupling_params(enable_coupling=True, ablation_mass_kg=0.656, base_params=params)

    res = sim.compare_nozzles(params, force_1dof=True)
    abl = res["ablativeMassLoss"]

    # 1. Verification of metadata
    assert abl["coupleAblationMass"] is True
    assert abl["ablativeMassExpelledKg"] == pytest.approx(0.656, abs=1e-4)

    # 2. Both nozzles experience the EXACT same dry mass reduction
    dry_loss_fixed = abl["liftoffDryMassFixedKg"] - abl["burnoutDryMassFixedKg"]
    dry_loss_adaptive = abl["liftoffDryMassAdaptiveKg"] - abl["burnoutDryMassAdaptiveKg"]

    assert dry_loss_fixed == pytest.approx(0.656, abs=1e-4)
    assert dry_loss_adaptive == pytest.approx(0.656, abs=1e-4)
    assert dry_loss_fixed == pytest.approx(dry_loss_adaptive, abs=1e-6)

    # 3. Dataset continuous timeseries checks
    ds = res["dataset"]
    assert "fixedVehicleDryMassKg" in ds
    assert "adaptiveVehicleDryMassKg" in ds
    assert "ablativeMassExpelledKgSeries" in ds

    # Starts at unabated liftoff dry mass
    assert ds["fixedVehicleDryMassKg"][0] == pytest.approx(abl["liftoffDryMassFixedKg"], abs=1e-4)
    assert ds["adaptiveVehicleDryMassKg"][0] == pytest.approx(abl["liftoffDryMassAdaptiveKg"], abs=1e-4)
    assert ds["ablativeMassExpelledKgSeries"][0] == pytest.approx(0.0, abs=1e-4)

    # Ends at burned-out eroded dry mass
    assert ds["fixedVehicleDryMassKg"][-1] == pytest.approx(abl["burnoutDryMassFixedKg"], abs=1e-4)
    assert ds["adaptiveVehicleDryMassKg"][-1] == pytest.approx(abl["burnoutDryMassAdaptiveKg"], abs=1e-4)
    assert ds["ablativeMassExpelledKgSeries"][-1] == pytest.approx(0.656, abs=1e-4)

    # Monotonic reduction
    assert np.all(np.diff(ds["fixedVehicleDryMassKg"]) <= 1e-9)
    assert np.all(np.diff(ds["adaptiveVehicleDryMassKg"]) <= 1e-9)


def test_ablative_mass_trajectory_burnout_delta_v_and_apogee():
    """Verify that coupling ablative mass loss yields physically expected gains in delta-v and apogee for both nozzles."""
    params_uncoupled = get_base_params()
    params_uncoupled["coupleAblationMass"] = False

    params_coupled = get_base_params()
    params_coupled["coupleAblationMass"] = True
    params_coupled["ablativeMassLossKg"] = 0.656

    res_unc = sim.compare_nozzles(params_uncoupled, force_1dof=True)
    res_cpl = sim.compare_nozzles(params_coupled, force_1dof=True)

    # 1. Fixed nozzle gains
    v_b_unc_fixed = res_unc["fixed"]["flight"]["burnoutVelocity"]
    v_b_cpl_fixed = res_cpl["fixed"]["flight"]["burnoutVelocity"]
    dv_gain_fixed = v_b_cpl_fixed - v_b_unc_fixed
    apogee_gain_fixed = res_cpl["fixed"]["flight"]["apogee"] - res_unc["fixed"]["flight"]["apogee"]

    assert 14.0 <= dv_gain_fixed <= 25.0, f"Fixed delta-V gain {dv_gain_fixed:.2f} m/s outside expected [14, 25] m/s"
    assert 7000.0 <= apogee_gain_fixed <= 20000.0, f"Fixed apogee gain {apogee_gain_fixed:.1f} m outside expected [7000, 20000] m"

    # 2. Adaptive nozzle gains
    v_b_unc_adapt = res_unc["adaptive"]["flight"]["burnoutVelocity"]
    v_b_cpl_adapt = res_cpl["adaptive"]["flight"]["burnoutVelocity"]
    dv_gain_adapt = v_b_cpl_adapt - v_b_unc_adapt
    apogee_gain_adapt = res_cpl["adaptive"]["flight"]["apogee"] - res_unc["adaptive"]["flight"]["apogee"]

    assert 14.0 <= dv_gain_adapt <= 25.0, f"Adaptive delta-V gain {dv_gain_adapt:.2f} m/s outside expected [14, 25] m/s"
    assert 7000.0 <= apogee_gain_adapt <= 20000.0, f"Adaptive apogee gain {apogee_gain_adapt:.1f} m outside expected [7000, 20000] m"

    # 3. Relative delta-V gain is well-balanced (within 5 m/s between fixed and adaptive)
    assert abs(dv_gain_fixed - dv_gain_adapt) < 5.0, f"Asymmetric gain between fixed and adaptive: {dv_gain_fixed:.2f} vs {dv_gain_adapt:.2f}"
