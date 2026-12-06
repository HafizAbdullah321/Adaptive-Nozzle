import sys
sys.path.insert(0, r"c:\Users\dell\Downloads\RocketProject2")
import pytest
import numpy as np
from nozzle_sim_21_v4_evidence import compare_nozzles, SEA_LEVEL_75KM_PRESET
from performance_comparison import (
    decompose_regional_performance,
    compute_alternative_architectures,
    compute_mass_penalty_sensitivity,
    evaluate_scientific_verdict,
    build_performance_comparison_report,
    print_performance_comparison_report,
)


def test_performance_comparison_dynamic():
    """Verify that performance comparison dynamically handles any simulation output

    without hardcoding any specific percentage or apogee.
    """
    params = dict(SEA_LEVEL_75KM_PRESET)
    result = compare_nozzles(params, max_iterations=4, force_1dof=True)
    
    report = build_performance_comparison_report(result, params)
    
    # 1. Core metrics check
    core = report["coreMetrics"]
    assert "fixedApogeeKm" in core
    assert "adaptiveApogeeKm" in core
    assert "gainPct" in core
    assert "deltaApogeeKm" in core
    assert abs(core["deltaApogeeKm"] - (core["adaptiveApogeeKm"] - core["fixedApogeeKm"])) < 1e-4
    assert abs(core["gainPct"] - (100.0 * core["deltaApogeeKm"] / core["fixedApogeeKm"])) < 1e-4
    assert core["hardwareMassKg"] > 5.0  # Physical hardware mass included (~8.48 kg)
    
    # 2. Regional decomposition check
    regional = report["regionalDecomposition"]
    phases = regional["phases"]
    assert len(phases) == 3
    # Fractions must sum to approximately 100%
    total_contrib = sum(p["contributionToTotalGainPct"] for p in phases)
    assert abs(total_contrib - 100.0) < 1.0  # within 1% due to rounding/endpoint trapezoid
    
    # Check that regional breakdown distinguishes active adaptation from static bell
    assert "activeAdaptationContributionPct" in regional
    assert "staticVacuumBellContributionPct" in regional
    assert regional["staticVacuumBellContributionPct"] > 30.0  # Significant contribution from Phase III
    
    # 3. Multi-architecture trade study
    archs = report["alternativeArchitectures"]
    assert len(archs) == 5
    names = [a["architecture"] for a in archs]
    assert any("Baseline" in n for n in names)
    assert any("Compromise" in n for n in names)
    assert any("Stepped" in n for n in names)
    assert any("Adaptive" in n for n in names)
    assert any("Vacuum" in n for n in names)
    
    # Baseline delta must be zero
    base_arch = next(a for a in archs if "Baseline" in a["architecture"])
    assert base_arch["deltaApogeeKm"] == 0.0
    assert base_arch["gainPct"] == 0.0
    
    # 4. Mass penalty sensitivity
    mass = report["massSensitivity"]
    assert mass["effectiveSensitivityKmPerKg"] < 0.0
    assert mass["breakEvenHardwareMassKg"] > 0.0
    assert mass["actuatorHardwareMassKg"] == core["hardwareMassKg"]
    
    # 5. Scientific verdict
    verdict = report["scientificVerdict"]
    assert "verdict" in verdict
    assert "recommendedWording" in verdict
    assert len(verdict["recommendedWording"]) > 50
    
    # 6. Tables are formatted and non-empty
    assert len(report["asciiTable"]) > 200
    assert len(report["markdownTable"]) > 200
    assert "INDEPENDENT PERFORMANCE AUDIT" in report["asciiTable"]
    assert "Core Simulation Performance Metrics" in report["markdownTable"]
    
    # Print the table to inspect stdout
    print_performance_comparison_report(report)


def test_arbitrary_hypothetical_inputs():
    """Verify that build_performance_comparison_report handles arbitrary hypothetical inputs

    (e.g., negative gain, zero gain, huge gain) without hardcoded assumptions.
    """
    # Create synthetic result dict
    t = np.linspace(0, 50, 100)
    synthetic_result = {
        "dataset": {
            "time": t,
            "fixedTotalThrust": np.full_like(t, 10000.0),
            "adaptiveTotalThrust": np.full_like(t, 9500.0),  # Underperforming
            "adaptiveAreaRatio": np.linspace(15.0, 60.0, 100),
        },
        "fixed": {"apogee": 1000000.0, "maxVelocity": 4000.0},
        "adaptive": {"apogee": 950000.0, "maxVelocity": 3900.0},  # -50 km delta (-5%)
        "impulseFixed": 500000.0,
        "impulseAdaptive": 475000.0,
        "AR0": 15.0,
        "ARmax": 60.0,
        "actuatorMass": 10.0,
        "hardwareConstraints": {"allPassed": True},
    }
    params = {"impulse": 500000.0, "isp": 230.0, "dryMass": 60.0}
    
    report = build_performance_comparison_report(synthetic_result, params)
    core = report["coreMetrics"]
    assert core["deltaApogeeKm"] == -50.0
    assert core["gainPct"] == -5.0
    assert report["massSensitivity"]["massViable"] is False
    assert report["scientificVerdict"]["verdict"] == "UNSUPPORTED"


if __name__ == "__main__":
    test_performance_comparison_dynamic()
    test_arbitrary_hypothetical_inputs()
    print("All unit tests PASSED!")
