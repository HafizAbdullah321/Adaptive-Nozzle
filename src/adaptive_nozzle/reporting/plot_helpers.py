"""Shared plotting helpers, color palette, trapezoidal integration, and real-engine reference table."""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning, module="rocketpy")

import math
import os
import sys
import random
import csv as csv_module
from dataclasses import dataclass
from numbers import Real
from typing import Optional

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

try:
    import primary_mission_config as pmc
except ImportError:
    pmc = None

from adaptive_nozzle.simulation.thermo_and_flow_core import MISSION_MIN_ALTITUDE_M


REAL_ENGINE_REFERENCE = [
    {"engine": "SpaceX Raptor", "variant": "Raptor 2, sea-level", "propellants": "LOX / CH4",
     "role": "Sea level (booster)", "expansionRatio": 34.34, "exitOrThroatArea": "exit diameter 1.3 m",
     "source": "https://en.wikipedia.org/wiki/SpaceX_Raptor",
     "reliability": "technically documented (multiple independent secondary sources agree closely; "
                     "SpaceX itself has also informally cited ~40:1 for later variants -- treat 34-40:1 "
                     "as the credible sea-level band, not a single exact figure)"},
    {"engine": "SpaceX Raptor", "variant": "Raptor Vacuum (RVac)", "propellants": "LOX / CH4",
     "role": "Vacuum (upper stage)", "expansionRatio": 80.0, "exitOrThroatArea": "publicly verified value unavailable",
     "source": "https://en.wikipedia.org/wiki/SpaceX_Raptor",
     "reliability": "technically documented"},
    {"engine": "SpaceX Merlin", "variant": "Merlin 1D, sea-level (M1D)", "propellants": "LOX / RP-1",
     "role": "Sea level (booster)", "expansionRatio": 16.0, "exitOrThroatArea": "throat 0.042 m^2, exit 0.90 m^2",
     "source": "https://en.wikipedia.org/wiki/SpaceX_Merlin ; https://www.wevolver.com/specs/merlin-engine-merlin-1d-falcon-9-falcon-heavy",
     "reliability": "official/technically documented"},
    {"engine": "SpaceX Merlin", "variant": "Merlin 1D Vacuum (MVac)", "propellants": "LOX / RP-1",
     "role": "Vacuum (upper stage)", "expansionRatio": 165.0, "exitOrThroatArea": "throat 0.042 m^2, exit 4.90 m^2",
     "source": "https://www.wevolver.com/specs/merlin-engine-merlin-1d-falcon-9-falcon-heavy",
     "reliability": "estimated/varies by source (one manufacturer spec sheet gives 165:1; "
                     "astronautix.com gives 'greater than 117:1' -- reported values are not fully consistent)"},
    {"engine": "German V-2 (A4)", "variant": "Model 39 engine (\"25-ton\" engine)", "propellants": "75% ethanol/water / LOX",
     "role": "Sea level (single stage)", "expansionRatio": 2.83, "exitOrThroatArea": "publicly verified value unavailable",
     "source": "https://www.enginehistory.org/Rockets/RPE02/RPE02-2.shtml",
     "reliability": "estimated (single secondary technical-history source; other popular sources cite "
                     "figures in the 6-8:1 range for the same engine -- this is a genuine, unresolved "
                     "discrepancy across public sources, not a single reliable number)"},
    {"engine": "NASA RS-25", "variant": "Space Shuttle Main Engine (SSME)", "propellants": "LOX / LH2",
     "role": "Vacuum-optimized (used from liftoff, altitude-compensated nozzle contour)",
     "expansionRatio": 69.0, "exitOrThroatArea": "throat dia. 0.262 m, exit dia. 2.30 m",
     "source": "http://large.stanford.edu/courses/2011/ph240/nguyen1/docs/SSME_PRESENTATION.pdf ; https://en.wikipedia.org/wiki/RS-25",
     "reliability": "official/technically documented"},
    {"engine": "Rocketdyne F-1", "variant": "Saturn V S-IC first stage", "propellants": "LOX / RP-1",
     "role": "Sea level (booster)", "expansionRatio": 16.0, "exitOrThroatArea": "exit diameter 3.7 m",
     "source": "https://en.wikipedia.org/wiki/Rocketdyne_F-1",
     "reliability": "official/technically documented"},
]


def print_real_engine_table() -> None:
    print("\nReal-engine expansion-ratio reference (published values; NOT simulation output):")
    print(f"{'Engine':<16}{'Variant':<30}{'Role':<20}{'AR':>8}   Reliability")
    for e in REAL_ENGINE_REFERENCE:
        ar_str = f"{e['expansionRatio']:.2f}" if e["expansionRatio"] is not None else "unavail."
        print(f"{e['engine']:<16}{e['variant']:<30}{e['role']:<20}{ar_str:>8}   {e['reliability'][:60]}")
    print("Sources are printed in the CSV export (real_engine_reference.csv) and in the full report.")


def export_real_engine_csv(path: str) -> None:
    with open(path, "w", newline="") as f:
        w = csv_module.writer(f)
        w.writerow(["engine", "variant", "propellants", "role", "expansionRatio", "exitOrThroatArea",
                    "source", "reliability"])
        for e in REAL_ENGINE_REFERENCE:
            w.writerow([e["engine"], e["variant"], e["propellants"], e["role"], e["expansionRatio"],
                        e["exitOrThroatArea"], e["source"], e["reliability"]])


# =============================================================================
# SECTION 9 -- PLOTTING (15 required plots + real-engine comparison)
# =============================================================================

def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


COLORS = {"fixed": "#c0392b", "adaptive": "#2471a3", "real": "#7d3c98",
          "grid": "#cfd8dc", "sea": "#27ae60", "target": "#8e44ad"}


def _mark_boundaries(ax, xvals, is_altitude: bool):
    """Marks sea level and the 75 km mission-altitude checkpoint on an altitude
    axis, or launch (t=0) on a time axis where that's the more useful marker."""
    if is_altitude:
        ax.axvline(0, color=COLORS["sea"], linestyle=":", linewidth=1, label="Sea level")
        if max(xvals) >= MISSION_MIN_ALTITUDE_M * 0.5:
            ax.axvline(MISSION_MIN_ALTITUDE_M, color=COLORS["target"], linestyle=":", linewidth=1,
                       label="75 km mission reference altitude")


# =============================================================================
# SECTION 12b -- PHASE 15: ADAPTIVE NOZZLE OPERATING-REGIME ANALYSIS
# =============================================================================

def _integrate_trapz(y, x):
    """Safe trapezoidal numerical integration supporting both legacy and modern numpy."""
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        return 0.0
    trapz_fn = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
    if trapz_fn is not None:
        return float(trapz_fn(y, x))
    return float(np.sum(0.5 * (y[:-1] + y[1:]) * np.diff(x)))


ACTIVE_CONSTRAINT_LABELS = ("NONE", "AR0", "CONFIGURED_ARMAX", "PHYSICAL_GEOMETRY", "ACTUATOR_RATE", "ACTUATOR_DYNAMICS",
                            "MAXQ_GATE")


def _fmt_sci(x: float) -> str:
    return f"{x:.3e}"


def _print_region_block(r: dict, regime: dict, title: str) -> None:
    pa_, pf_ = r["adaptivePressures"], r["fixedPressures"]
    print(f"\n{title} (t = {r['timeRangeS'][0]:.2f} s to {r['timeRangeS'][1]:.2f} s, duration {r['durationS']:.2f} s, "
          f"{r['pctOfBurn']:.1f}% of the powered window)")
    print(f"  Altitude range   : {r['altRangeAdaptiveM'][0] / 1000.0:.2f} km to {r['altRangeAdaptiveM'][1] / 1000.0:.2f} km AGL (Adaptive) | "
          f"{r['altRangeFixedM'][0] / 1000.0:.2f} km to {r['altRangeFixedM'][1] / 1000.0:.2f} km AGL (Fixed)")
    print(f"  Area Ratio       : AR_actual start = {r['arStartAdaptive']:.2f}, end = {r['arEndAdaptive']:.2f}, sample-mean = {r['arActualMean']:.2f}, "
          f"max = {r['arActualMax']:.2f}; AR_command max = {r['arCommandMax']:.1f}; AR_ideal(Pe=Pa) max = {r['arIdealMax']:.1f}")
    print("  Fixed vs adaptive (I = trapezoid integral over THIS region's samples; F_bar = I/dt from the same mask):")
    print(f"    Impulse I         : Fixed = {r['fixedImpulseNs']:,.1f} N*s | Adaptive = {r['adaptiveImpulseNs']:,.1f} N*s | "
          f"Diff = {r['impulseDiffNs']:+,.1f} N*s ({r['impulseGainPct']:+.2f}%)")
    print(f"    Mean thrust F_bar : Fixed = {r['fixedThrustMeanN']:,.1f} N | Adaptive = {r['adaptiveThrustMeanN']:,.1f} N | "
          f"Diff = {r['thrustDiffMeanN']:+,.1f} N ({r['thrustGainMeanPct']:+.2f}%)   [time-weighted = I/dt]")
    print(f"    Mean Isp          : Fixed = {r['fixedIspMeanS']:.1f} s | Adaptive = {r['adaptiveIspMeanS']:.1f} s | "
          f"Diff = {r['ispDiffMeanS']:+.1f} s   [impulse-weighted = I/(m_prop g0), same propellant for both nozzles]")
    if r.get("adaptiveIspMeanInstantaneousTimeWeightedS") is not None:
        print(f"    Isp_inst, time-wt : Fixed = {r['fixedIspMeanInstantaneousTimeWeightedS']:.1f} s | "
              f"Adaptive = {r['adaptiveIspMeanInstantaneousTimeWeightedS']:.1f} s   [time average of the instantaneous Isp; NOT the same definition]")
    print(f"    Velocity change   : dV Fixed = {r['fixedDeltaVMs']:+.1f} m/s | dV Adaptive = {r['adaptiveDeltaVMs']:+.1f} m/s | "
          f"Diff = {r['deltaVDiffMs']:+.1f} m/s   (end velocity Fixed {r['fixedVelocityEndMs']:.1f}, Adaptive {r['adaptiveVelocityEndMs']:.1f} m/s)")
    print(f"    Mean acceleration : Fixed = {r['fixedAccelTimeWeightedMs2']:.2f} | Adaptive = {r['adaptiveAccelTimeWeightedMs2']:.2f} m/s^2   [time-weighted]")
    print("    |Pe - Pa| [Pa]    :        mean        RMS     median        p95        max")
    for nm, p in (("Fixed   ", pf_), ("Adaptive", pa_)):
        print(f"      {nm}      : {p['absMismatchMeanPa']:>10,.0f} {p['absMismatchRmsPa']:>10,.0f} {p['absMismatchMedianPa']:>10,.0f} "
              f"{p['absMismatchP95Pa']:>10,.0f} {p['absMismatchMaxPa']:>10,.0f}")
    _fl = pa_["pMinReportingFloorPa"]
    print(f"    Relative |Pe-Pa|/Pa [%], computed ONLY where Pa >= P_min = {_fl:.0f} Pa (P_min is a NUMERICAL REPORTING convention, not a physical value); "
          f"engine-inactive startup samples excluded: {r['nInactiveSamplesExcludedFromPressureMetrics']}")
    for nm, p in (("Fixed   ", pf_), ("Adaptive", pa_)):
        if p["nWellConditioned"] > 0:
            print(f"      {nm}      : median {p['relMismatchMedianPctValidOnly']:,.1f} | p95 {p['relMismatchP95PctValidOnly']:,.1f} | max {p['relMismatchMaxPctValidOnly']:,.1f} "
                  f"(valid for {p['wellConditionedSamplePct']:.0f}% of this window's samples)")
        else:
            print(f"      {nm}      : no well-conditioned samples (Pa < P_min throughout): relative mismatch not defined here")
    print(f"      floored variant |Pe-Pa|/max(Pa,P_min), all samples: Fixed median {pf_['relMismatchMedianPctFloored']:,.1f}, p95 {pf_['relMismatchP95PctFloored']:,.1f}, max {pf_['relMismatchMaxPctFloored']:,.1f} | "
          f"Adaptive median {pa_['relMismatchMedianPctFloored']:,.1f}, p95 {pa_['relMismatchP95PctFloored']:,.1f}, max {pa_['relMismatchMaxPctFloored']:,.1f} "
          f"[Pa < P_min for {pa_['illConditionedPct']:.0f}% of samples: {pa_['relativeMetricStatus']}]")
    print(f"    Pe/Pa             : Fixed  time-wt mean {r['fixedPressureRatioTimeWeighted']:.4g}, median {pf_['pressureRatioMedian']:.4g}, "
          f"log10 time-wt mean {r['fixedLog10PressureRatioTimeWeighted']:+.3f}, range [{_fmt_sci(pf_['pressureRatioMin'])}, {_fmt_sci(pf_['pressureRatioMax'])}]")
    print(f"                        Adaptive time-wt mean {r['adaptivePressureRatioTimeWeighted']:.4g}, median {pa_['pressureRatioMedian']:.4g}, "
          f"log10 time-wt mean {r['adaptiveLog10PressureRatioTimeWeighted']:+.3f}, range [{_fmt_sci(pa_['pressureRatioMin'])}, {_fmt_sci(pa_['pressureRatioMax'])}]")
    if pa_["illConditionedPct"] > 50.0 or pf_["illConditionedPct"] > 50.0:
        print("    NOTE: Pa is near vacuum over most of this region, so relative mismatch and the linear Pe/Pa ratio are ILL-CONDITIONED "
              "(they grow without bound as Pa -> 0). Use |Pe-Pa| and log10(Pe/Pa); do NOT read the large percentages as a nozzle-quality score.")
    print("    Active constraint (adaptive), % of this window's TIME   : " + ", ".join(f"{k}={v:.1f}%" for k, v in r["activeConstraintsPctTime"].items() if v > 0))
    print(f"    Active constraint (adaptive), % of this window's SAMPLES ({r['nSamples']}): " + ", ".join(f"{k}={v:.1f}%" for k, v in r["activeConstraintsPctSamples"].items() if v > 0))
    print(f"    Flow separation (Schmucker flag), % of this window's TIME over engine-active samples: Fixed {r['pctSeparatedFixedTimeValid']:.3f}% | Adaptive {r['pctSeparatedAdaptiveTimeValid']:.3f}% "
          f"(expansion state and separation state are different quantities; see the separation audit)")
