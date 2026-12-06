"""
Automated Verification Suite: Item 22 - Dynamic Transonic Buffet Aerodynamic Pressure Fluctuations on Base/Aft Skirt
Governing Standards: NASA SP-8001, Coe & Nute (1962), Huston (1964), NASA-STD-5001B

This suite validates:
1. Transonic buffet pressure coefficient spectrum Cp,rms(M) and peak fluctuating dynamic pressure.
2. Dynamic shell hoop stress and high-cycle fatigue margins of safety across structural limits.
3. Symmetric full-trajectory simulation integration between fixed and adaptive nozzles.
4. Strict backward compatibility when transonic buffet modeling is disabled.
"""

import math
import numpy as np
import pytest

import primary_mission_config as pmc
import nozzle_sim_21_v4_evidence as nse


def test_transonic_buffet_spectrum_and_crest_factor_hand_calc():
    """Verify analytical transonic buffet spectrum Cp,rms(M) and 3-sigma crest factor."""
    mach = np.array([0.30, 0.80, 1.02, 1.20, 2.50])
    q_inf = np.full_like(mach, 40000.0)  # 40 kPa freestream dynamic pressure
    r_exit = np.full_like(mach, 0.075)   # 75 mm exit radius

    cp_peak = 0.095
    cp_floor = 0.005
    crest_factor = 3.0

    res = pmc.compute_transonic_buffet_aerodynamics(
        t_series=np.arange(len(mach)),
        mach_series=mach,
        dynamic_pressure_pa_series=q_inf,
        exit_radius_m_series=r_exit,
        cp_peak=cp_peak,
        cp_floor=cp_floor,
        mach_peak=1.02,
        mach_width=0.12,
        crest_factor=crest_factor,
        enable_buffet=True,
    )

    # At Mach 1.02 (peak), Cp,rms = floor + peak = 0.005 + 0.095 = 0.100
    assert abs(res["buffetCpRms"][2] - 0.100) < 1e-4

    # Off-peak at Mach 0.30 and 2.50, Cp,rms approaches floor (0.005)
    assert abs(res["buffetCpRms"][0] - 0.005) < 1e-3
    assert abs(res["buffetCpRms"][4] - 0.005) < 1e-3

    # Fluctuating RMS pressure at peak: 0.100 * 40,000 Pa = 4,000 Pa
    assert abs(res["buffetRmsPressurePa"][2] - 4000.0) < 1.0

    # Peak dynamic buffet pressure: 3.0 * 4,000 Pa = 12,000 Pa
    assert abs(res["buffetPeakPressurePa"][2] - 12000.0) < 1.0


def test_skirt_buffet_dynamic_hoop_stress_and_fatigue_margins():
    """Verify dynamic shell hoop stress and structural margins of safety."""
    t = np.linspace(0.0, 10.0, 101)
    # Mach sweeps from 0.0 to 2.5 (crossing transonic at t=4s)
    mach = 0.25 * t
    # Dynamic pressure bell curve peaking at max-Q (t=4s, q=45 kPa)
    q_inf = 45000.0 * np.exp(-0.5 * ((t - 4.0) / 1.5) ** 2)
    r_exit = np.full_like(t, 0.075)
    t_skirt = 0.003
    se = 240.0e6  # 240 MPa endurance limit
    fs = 1.25

    res = pmc.compute_transonic_buffet_aerodynamics(
        t_series=t,
        mach_series=mach,
        dynamic_pressure_pa_series=q_inf,
        exit_radius_m_series=r_exit,
        skirt_thickness_m=t_skirt,
        endurance_limit_pa=se,
        safety_factor=fs,
        enable_buffet=True,
    )

    # Shell stress at max-Q / transonic:
    # p_peak ~ 13.5 kPa -> sigma = 1.25 * (13500 * 0.075 / 0.003) ~ 0.422 MPa
    assert res["peakBuffetHoopStressMPa"] > 0.10
    assert res["peakBuffetHoopStressMPa"] < 2.00

    # Margin of safety MS = 240 / (0.422 * 1.25) - 1 ~ 454 >> 0.50
    assert res["minBuffetMarginOfSafety"] > 50.0
    assert res["isBuffetSafe"] is True

    # Test failure mode: unphysically thin skirt / low fatigue limit triggers failure
    res_fail = pmc.compute_transonic_buffet_aerodynamics(
        t_series=t,
        mach_series=mach,
        dynamic_pressure_pa_series=q_inf,
        exit_radius_m_series=r_exit,
        skirt_thickness_m=0.0001,  # 0.1 mm paper-thin skirt
        endurance_limit_pa=1.0e6,   # 1 MPa low-strength material
        safety_factor=1.25,
        enable_buffet=True,
    )
    assert res_fail["isBuffetSafe"] is False
    assert res_fail["minBuffetMarginOfSafety"] < 0.50


def test_transonic_buffet_in_full_simulation():
    """Verify symmetric full trajectory simulation integration of transonic buffet."""
    params = dict(nse.SEA_LEVEL_75KM_PRESET)
    params["force_1dof"] = True
    params["enableTransonicBuffet"] = True
    params["buffetPeakCpRms"] = 0.095
    params["skirtThicknessBuffetM"] = 0.003

    res = nse.compare_nozzles(params, max_iterations=2)
    assert "transonicBuffet" in res
    buffet = res["transonicBuffet"]

    assert buffet["enableTransonicBuffet"] is True
    # RMS buffet pressure should peak around 1 kPa to 6 kPa during transonic flight
    assert 500.0 < buffet["fixedPeakBuffetRmsPressurePa"] < 10000.0
    assert 500.0 < buffet["adaptivePeakBuffetRmsPressurePa"] < 10000.0

    # Peak fluctuating dynamic pressure should be in 1.5 kPa to 30 kPa
    assert 1500.0 < buffet["fixedPeakBuffetPressurePa"] < 30000.0
    assert 1500.0 < buffet["adaptivePeakBuffetPressurePa"] < 30000.0

    # Peak dynamic hoop stress should be well below fatigue endurance limit
    assert 0.01 < buffet["fixedPeakBuffetHoopStressMPa"] < 5.0
    assert 0.01 < buffet["adaptivePeakBuffetHoopStressMPa"] < 5.0

    # Both nozzles must maintain robust structural margins (MS >= 0.50)
    assert buffet["fixedMinBuffetMarginOfSafety"] >= 0.50
    assert buffet["adaptiveMinBuffetMarginOfSafety"] >= 0.50
    assert buffet["fixedBuffetSafe"] is True
    assert buffet["adaptiveBuffetSafe"] is True

    # Verify dataset logging
    ds = res["dataset"]
    assert "fixedBuffetRmsPressurePa" in ds
    assert "adaptiveBuffetRmsPressurePa" in ds
    assert "fixedBuffetPeakPressurePa" in ds
    assert "adaptiveBuffetPeakPressurePa" in ds
    assert "fixedBuffetHoopStressMPa" in ds
    assert "adaptiveBuffetHoopStressMPa" in ds
    assert "fixedBuffetMarginOfSafety" in ds
    assert "adaptiveBuffetMarginOfSafety" in ds


def test_transonic_buffet_backward_compatibility_disabled():
    """Verify exact backward compatibility and zero impact when transonic buffet is disabled."""
    params = dict(nse.SEA_LEVEL_75KM_PRESET)
    params["force_1dof"] = True
    params["enableTransonicBuffet"] = False

    res = nse.compare_nozzles(params, max_iterations=2)
    assert "transonicBuffet" in res
    buffet = res["transonicBuffet"]

    assert buffet["enableTransonicBuffet"] is False
    assert buffet["fixedPeakBuffetRmsPressurePa"] == 0.0
    assert buffet["adaptivePeakBuffetRmsPressurePa"] == 0.0
    assert buffet["fixedPeakBuffetPressurePa"] == 0.0
    assert buffet["adaptivePeakBuffetPressurePa"] == 0.0
    assert buffet["fixedPeakBuffetHoopStressMPa"] == 0.0
    assert buffet["adaptivePeakBuffetHoopStressMPa"] == 0.0
    assert buffet["fixedBuffetSafe"] is True
    assert buffet["adaptiveBuffetSafe"] is True

    ds = res["dataset"]
    assert np.all(ds["fixedBuffetRmsPressurePa"] == 0.0)
    assert np.all(ds["adaptiveBuffetRmsPressurePa"] == 0.0)
    assert np.all(ds["fixedBuffetHoopStressMPa"] == 0.0)
    assert np.all(ds["adaptiveBuffetHoopStressMPa"] == 0.0)
