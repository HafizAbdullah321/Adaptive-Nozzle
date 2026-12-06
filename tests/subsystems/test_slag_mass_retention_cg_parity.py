"""
Automated Verification Suite: Item 21 - Solid Propellant Grain Slag Mass Retention & Dynamic Center of Mass Migration
Governing Standards: NASA SP-8039, Salita (1995), Johnston & Murdock (1995), NASA-STD-5001B

This suite validates:
1. Analytical slag mass accumulation rate and cumulative burnout retention kinetics.
2. Dynamic center of mass migration, static stability margin degradation, and Tsiolkovsky delta-V penalty.
3. Symmetric full-trajectory simulation integration between fixed and adaptive nozzles.
4. Strict backward compatibility when slag retention physics is disabled.
"""

import math
import numpy as np
import pytest

import primary_mission_config as pmc
import nozzle_sim_21_v4_evidence as nse


def test_slag_mass_accumulation_kinetics_hand_calc():
    """Verify analytical slag mass generation rate and cumulative mass integration."""
    t = np.linspace(0.0, 10.0, 101)
    mdot_const = 10.0  # kg/s -> 100 kg total propellant
    mdot = np.full_like(t, mdot_const)

    xi_al2o3 = 0.35
    eta_slag = 0.020

    res = pmc.compute_slag_mass_accumulation(
        t_series=t,
        mdot_series=mdot,
        alumina_mass_fraction=xi_al2o3,
        slag_retention_fraction=eta_slag,
        enable_slag=True,
    )

    # Analytical rate: mdot_slag = eta * xi * mdot = 0.020 * 0.35 * 10.0 = 0.070 kg/s
    expected_rate = eta_slag * xi_al2o3 * mdot_const
    assert np.allclose(res["slagAccumulationRateKgS"], expected_rate, atol=1e-9)

    # Analytical cumulative mass: m_slag(t) = expected_rate * t
    expected_mass = expected_rate * t
    assert np.allclose(res["retainedSlagMassKg"], expected_mass, atol=1e-4)

    # Burnout mass: 0.070 * 10 = 0.70 kg
    assert abs(res["burnoutSlagMassKg"] - 0.70) < 1e-4


def test_dynamic_cg_migration_static_margin_and_delta_v():
    """Verify CG shift formula, static stability degradation, and delta-V deficit."""
    t = np.linspace(0.0, 10.0, 101)
    mdot = np.full_like(t, 10.0)
    m_prop = 100.0 - 10.0 * t
    m_dry = 35.0
    m_veh = m_dry + m_prop  # Decreases from 135 kg to 35 kg

    # Nominal CG moves forward from 2.20 m to 2.00 m from nose during burn
    x_cg_nom = 2.20 - 0.02 * t
    # CP at 2.65 m (giving realistic baseline static margin ~1.5 calibers)
    x_cp = np.full_like(t, 2.65)
    d_ref = 0.30

    res = pmc.compute_slag_cg_and_delta_v_impact(
        t_series=t,
        mdot_series=mdot,
        vehicle_mass_kg_series=m_veh,
        nominal_cg_m_series=x_cg_nom,
        cp_m_series=x_cp,
        diameter_m=d_ref,
        vehicle_length_m=3.60,
        isp_s=250.0,
        dry_mass_kg=m_dry,
        alumina_mass_fraction=0.35,
        slag_retention_fraction=0.020,
        slag_axial_station_m=2.85,
        min_sm_calibers=1.0,
        enable_slag=True,
    )

    # Slag pools at aft closure (x = 2.85 m), which is aft of nominal CG (~2.0 to 2.2 m).
    # Therefore, effective CG must move aftward (positive CG shift):
    assert np.all(res["cgShiftM"] >= -1e-9)
    assert res["peakCgShiftM"] > 0.010  # At burnout, 0.70 kg at 2.85 m shifts 35 kg body aftward

    # Aftward CG shift must decrease static margin:
    assert np.all(res["staticMarginLossCalibers"] >= -1e-9)
    assert res["minEffectiveStaticMarginCalibers"] < res["nominalStaticMarginCalibers"][-1]

    # Verify Tsiolkovsky delta-V deficit:
    # dV = Isp * g0 * ln(1 + m_slag / m_dry) = 250 * 9.80665 * ln(1 + 0.70 / 35.0)
    expected_dv = 250.0 * 9.80665 * math.log(1.0 + (0.70 / 35.0))
    assert abs(res["deltaVDeficitMs"] - expected_dv) < 0.1
    assert res["isStabilitySafe"] is True

    # Test instability trigger: artificially place massive slag far aft to violate min static margin
    res_unstable = pmc.compute_slag_cg_and_delta_v_impact(
        t_series=t,
        mdot_series=mdot,
        vehicle_mass_kg_series=m_veh,
        nominal_cg_m_series=x_cg_nom,
        cp_m_series=x_cp,
        diameter_m=d_ref,
        vehicle_length_m=3.60,
        isp_s=250.0,
        dry_mass_kg=m_dry,
        alumina_mass_fraction=0.35,
        slag_retention_fraction=0.50,  # 50% slag retention (unphysical stress test)
        slag_axial_station_m=3.50,
        min_sm_calibers=1.5,
        enable_slag=True,
    )
    assert res_unstable["isStabilitySafe"] is False
    assert res_unstable["minStabilityMargin"] < 0.0


def test_slag_retention_in_full_simulation():
    """Verify symmetric full trajectory simulation integration of slag retention."""
    params = dict(nse.SEA_LEVEL_75KM_PRESET)
    params["force_1dof"] = True
    params["enableSlagRetention"] = True
    params["aluminaMassFraction"] = 0.35
    params["slagRetentionFraction"] = 0.020

    res = nse.compare_nozzles(params, max_iterations=2)
    assert "slagRetention" in res
    slag = res["slagRetention"]

    assert slag["enableSlagRetention"] is True
    # Burnout slag mass for AR75 75km mission: ~310 kg propellant * 0.35 Al2O3 * 0.020 retention = ~2.17 kg
    assert 1.50 < slag["fixedBurnoutSlagMassKg"] < 3.00
    assert 1.50 < slag["adaptiveBurnoutSlagMassKg"] < 3.00

    # Symmetric mass accumulation between fixed and adaptive nozzles
    assert abs(slag["fixedBurnoutSlagMassKg"] - slag["adaptiveBurnoutSlagMassKg"]) < 0.05

    # Peak CG shift should be positive and physically realistic (~1 cm to 5 cm aftward)
    assert 0.005 < slag["fixedPeakCgShiftM"] < 0.050
    assert 0.005 < slag["adaptivePeakCgShiftM"] < 0.050

    # Both nozzles must remain aerodynamically stable (SM >= 1.0 caliber)
    assert slag["fixedMinEffectiveStaticMarginCalibers"] >= 1.0
    assert slag["adaptiveMinEffectiveStaticMarginCalibers"] >= 1.0
    assert slag["fixedStabilitySafe"] is True
    assert slag["adaptiveStabilitySafe"] is True

    # Delta-V deficit for 60 kg dry mass with ~2.17 kg slag: ~87 m/s
    assert 50.0 < slag["fixedDeltaVDeficitMs"] < 120.0
    assert 50.0 < slag["adaptiveDeltaVDeficitMs"] < 120.0

    # Verify dataset logging
    ds = res["dataset"]
    assert "fixedRetainedSlagMassKg" in ds
    assert "adaptiveRetainedSlagMassKg" in ds
    assert "fixedEffectiveCgM" in ds
    assert "adaptiveEffectiveCgM" in ds
    assert "fixedSlagStaticMarginCalibers" in ds
    assert "adaptiveSlagStaticMarginCalibers" in ds


def test_slag_retention_backward_compatibility_disabled():
    """Verify exact backward compatibility and zero impact when slag retention is disabled."""
    params = dict(nse.SEA_LEVEL_75KM_PRESET)
    params["force_1dof"] = True
    params["enableSlagRetention"] = False

    res = nse.compare_nozzles(params, max_iterations=2)
    assert "slagRetention" in res
    slag = res["slagRetention"]

    assert slag["enableSlagRetention"] is False
    assert slag["fixedBurnoutSlagMassKg"] == 0.0
    assert slag["adaptiveBurnoutSlagMassKg"] == 0.0
    assert slag["fixedPeakCgShiftM"] == 0.0
    assert slag["adaptivePeakCgShiftM"] == 0.0
    assert slag["fixedDeltaVDeficitMs"] == 0.0
    assert slag["adaptiveDeltaVDeficitMs"] == 0.0
    assert slag["fixedStabilitySafe"] is True
    assert slag["adaptiveStabilitySafe"] is True

    ds = res["dataset"]
    assert np.all(ds["fixedRetainedSlagMassKg"] == 0.0)
    assert np.all(ds["adaptiveRetainedSlagMassKg"] == 0.0)
