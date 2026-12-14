"""Mission, pressure-matching, regime transition, and sweep plotting renderers and CSV exporters."""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning, module="rocketpy")

import os
from typing import Any, Optional

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

pmc: Any
try:
    import primary_mission_config as pmc
except ImportError:
    pmc = None

from adaptive_nozzle.reporting.plot_helpers import (
    COLORS,
    REAL_ENGINE_REFERENCE,
    _mark_boundaries,
    _mpl,
)
from adaptive_nozzle.simulation.atmosphere_and_flight import mission_altitude_report
from adaptive_nozzle.simulation.motor_and_drag import compute_mach_drag
from adaptive_nozzle.simulation.thermo_and_flow_core import MISSION_MIN_ALTITUDE_M
from adaptive_nozzle.subsystems.hardware_and_presets import (
    SEA_LEVEL_75KM_PRESET,
    physical_ARmax_from_geometry,
    resolve_design_point,
)
from adaptive_nozzle.verification.design_chains_and_sweeps import (
    compute_ideal_design_area_ratio_at_flight_pa,
    resolve_mission_design_point,
)
from adaptive_nozzle.verification.diagnostics_and_metrics import run_pressure_matching_diagnostics


def plot_mission_ideal_ar_vs_altitude(curve: dict, out_path: str = "mission_ideal_ar_vs_altitude.png") -> str:
    """Diagnostic graph: AR_ideal(h) with the configured and physical ARmax overlaid, and the AR_ideal(h) > ARmax
    region shaded so the early crossing is visually obvious. Reuses the existing `_mpl()`/`COLORS` plotting
    conventions already used by `render_mission_plots`; that function itself is not modified."""
    plt = _mpl()
    h_km = curve["altitudeM"] / 1000.0
    ar = curve["idealAreaRatio"]
    armax_candidates = [v for v in (curve.get("configuredARmax"), curve.get("physicalARmax")) if v is not None]
    armax_ref = min(armax_candidates) if armax_candidates else None

    fig, (ax_log, ax_zoom) = plt.subplots(1, 2, figsize=(13, 5))

    for ax, use_log in ((ax_log, True), (ax_zoom, False)):
        ax.plot(h_km, ar, color=COLORS["adaptive"], label="AR_ideal(h)  (Pe = Pa(h), design Pc/gamma)")
        if curve.get("physicalARmax") is not None:
            ax.axhline(curve["physicalARmax"], color=COLORS["fixed"], linestyle="--",
                        label=f"physical_ARmax = {curve['physicalARmax']:.1f}")
        if curve.get("configuredARmax") is not None:
            ax.axhline(curve["configuredARmax"], color=COLORS["target"], linestyle=":",
                        label=f"configured ARmax = {curve['configuredARmax']:.1f}")
        if armax_ref is not None:
            exceeds = ar > armax_ref
            if np.any(exceeds):
                ax.fill_between(h_km, armax_ref, ar, where=exceeds, color=COLORS["fixed"], alpha=0.12,
                                 label=f"AR_ideal(h) > {armax_ref:.0f}")
        ax.set_xlabel("Altitude [km]")
        ax.set_ylabel("Ideal required area ratio, Ae/At")
        ax.grid(True, linestyle=":", alpha=0.5)
        if use_log:
            ax.set_yscale("log")
            ax.set_title("Full altitude range (log scale)")
            ax.legend(fontsize=8)
        else:
            _h_zoom_max = curve["arCrossings"].get(100.0)
            zoom_max_km = (min(h_km[-1], (_h_zoom_max if _h_zoom_max is not None else h_km[-1]) / 1000.0 * 1.5)
                           if armax_ref is not None else h_km[-1])
            ax.set_xlim(h_km[0], max(zoom_max_km, h_km[0] + 1e-6))
            _mask = h_km <= max(zoom_max_km, h_km[0] + 1e-6)
            if np.any(_mask):
                ax.set_ylim(0, max(ar[_mask].max() * 1.1, (armax_ref or 1.0) * 1.2))
            ax.set_title("Low-altitude zoom (linear scale)")

    fig.suptitle("Ideal required area ratio vs. altitude -- mission design point")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


def render_pressure_matching_diagnostics_plots(diagnostics: dict, out_prefix: str = "phase11") -> list:
    """The 5 required diagnostic graphs, as NEW, separately-named figures. Reuses the existing `_mpl()`/COLORS
    plotting conventions; render_mission_plots and its existing plots 1-23 are not modified."""
    plt = _mpl()
    written = []

    def save(fig, name):
        path = f"{out_prefix}_{name}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=140, bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    df, da = diagnostics["fixed"], diagnostics["adaptive"]
    ar = diagnostics["arDiagnostics"]
    res = diagnostics["result"]
    ds = res["dataset"]
    t = np.asarray(ds["time"], dtype=np.float64)
    mask = np.asarray(da["poweredFlightMask"], dtype=bool)

    def _shade_nonpowered(ax):
        if len(t) and np.any(~mask):
            ax.axvspan(float(t[0]), float(t[np.where(mask)[0][0]]) if np.any(mask) else float(t[-1]),
                       color="#d9d9d9", alpha=0.25, label="excluded from powered metrics")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t, ds["fixedExitPressure"], color=COLORS["fixed"], label="Pe, fixed")
    ax.plot(t, ds["fixedAmbientPressure"], color=COLORS["fixed"], linestyle="--", label="Pa, fixed")
    ax.plot(t, ds["adaptiveExitPressure"], color=COLORS["adaptive"], label="Pe, adaptive")
    ax.plot(t, ds["atmosphericPressureBurn"], color=COLORS["adaptive"], linestyle="--", label="Pa, adaptive")
    _shade_nonpowered(ax)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Pressure [Pa]")
    ax.set_title("Exit and ambient pressure vs. time")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "01_pe_pa_vs_time")

    # 2. Pe/Pa vs time
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t, df["pressureRatio"], color=COLORS["fixed"], label="Pe/Pa, fixed")
    ax.plot(t, da["pressureRatio"], color=COLORS["adaptive"], label="Pe/Pa, adaptive")
    ax.axhline(1.0, color="#888", linewidth=1.2, label="Pe/Pa = 1 (matched)")
    for lvl in (0.95, 1.05):
        ax.axhline(lvl, color="#aaa", linestyle=":", linewidth=0.8)
    for lvl in (0.90, 1.10):
        ax.axhline(lvl, color="#ccc", linestyle=":", linewidth=0.6)
    _shade_nonpowered(ax)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Pe/Pa")
    ax.set_title("Pressure ratio Pe/Pa vs. time (+/-5%/+/-10% bands shown)")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "02_pe_over_pa_vs_time")

    # 3. Ideal AR vs actual AR
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    _lo = float(min(np.min(ar["fixedIdealAR"][mask]), np.min(ar["fixedActualAR"][mask]),
                     np.min(ar["adaptiveIdealAR"][mask]), np.min(ar["adaptiveActualAR"][mask])))
    _hi = float(max(np.max(ar["fixedIdealAR"][mask]), np.max(ar["fixedActualAR"][mask]),
                     np.max(ar["adaptiveIdealAR"][mask]), np.max(ar["adaptiveActualAR"][mask])))
    ax.plot([_lo, _hi], [_lo, _hi], color="#888", linestyle="--", linewidth=1.0, label="Ideal = Actual")
    ax.scatter(ar["fixedIdealAR"][mask], ar["fixedActualAR"][mask], s=8, color=COLORS["fixed"], alpha=0.6, label="Fixed")
    ax.scatter(ar["adaptiveIdealAR"][mask], ar["adaptiveActualAR"][mask], s=8, color=COLORS["adaptive"], alpha=0.6, label="Adaptive")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Ideal required AR (Pe=Pa)")
    ax.set_ylabel("Actual AR")
    ax.set_title("Ideal AR vs. actual AR (powered flight)")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "03_ideal_ar_vs_actual_ar")

    # 4. Pressure mismatch vs altitude (powered-flight only -- companion to existing plot #21, which is unfiltered)
    fig, ax = plt.subplots(figsize=(9, 5))
    alt_f = np.asarray(res["fixed"]["flight"].get("altitude"))
    alt_a = np.asarray(res["adaptive"]["flight"].get("altitude"))
    alt_f_burn = np.asarray(ds.get("fixedAltitudeBurn", np.interp(t, res["fixed"]["flight"]["t"], alt_f)))
    alt_a_burn = np.asarray(ds.get("adaptiveAltitudeBurn", np.interp(t, res["adaptive"]["flight"]["t"], alt_a)))
    of = np.argsort(alt_f_burn[mask])
    oa = np.argsort(alt_a_burn[mask])
    ax.plot(alt_f_burn[mask][of] / 1000, df["deltaPPa"][mask][of], color=COLORS["fixed"], label="Fixed (powered only)")
    ax.plot(alt_a_burn[mask][oa] / 1000, da["deltaPPa"][mask][oa], color=COLORS["adaptive"], label="Adaptive (powered only)")
    ax.axhline(0.0, color="#888", linewidth=1.0, label="Zero mismatch (Pe = Pa)")
    ax.set_xlabel("Altitude [km]")
    ax.set_ylabel("Pressure mismatch (Pe - Pa) [Pa]")
    ax.set_title("Pressure mismatch vs. altitude -- POWERED FLIGHT ONLY (cf. existing plot #21, unfiltered)")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "04_pressure_mismatch_vs_altitude_powered")

    # 5. Limitation flags vs altitude (adaptive only -- fixed has no hardware/geometry-limited concept)
    fig, ax = plt.subplots(figsize=(9, 4))
    hw = da["classification"]["hardwareLimited"]
    geo = da["classification"]["geometryLimited"]
    oa_full = np.argsort(alt_a_burn)
    ax.fill_between(alt_a_burn[oa_full] / 1000, 0, hw[oa_full].astype(float), step="mid", alpha=0.5,
                    color="#f39c12", label="Hardware limited (command clamped at ARmax)")
    ax.fill_between(alt_a_burn[oa_full] / 1000, 0, geo[oa_full].astype(float) * 1.05, step="mid", alpha=0.5,
                    color="#e74c3c", label="Geometry limited (ideal AR > physical ARmax)")
    ax.set_ylim(0, 1.2)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["No", "Yes"])
    ax.set_xlabel("Altitude [km]")
    ax.set_ylabel("Flag active")
    ax.set_title("Adaptive nozzle limitation flags vs. altitude")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "05_limitation_flags_vs_altitude")

    return written


def render_ar_chain_comparison_diagnostic(result: dict, params: dict, out_path: str = "ar_chain_comparison.png") -> str:
    """Diagnostic comparison plot (observational ONLY -- reads existing dataset fields and the new design-point
    series above; nothing here is fed back into the trajectory or the controller). Shows, vs. time:
        fixed AR, adaptive commanded/law AR, adaptive actual AR, flight-state ideal AR, design-point ideal AR
        (at the actual flown Pa(t)), plus physical ARmax and configured ARmax as reference lines."""
    plt = _mpl()
    ds = result["dataset"]
    resolved = resolve_design_point(params)
    physical_armax = physical_ARmax_from_geometry(resolved)
    configured_armax = params.get("ARmax")
    design_point = resolve_mission_design_point(params)
    design_ar_at_flight = compute_ideal_design_area_ratio_at_flight_pa(result, params, design_point=design_point)

    t = np.asarray(ds["time"], dtype=np.float64)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(t, ds["fixedAreaRatio"], color=COLORS["fixed"], label="Fixed AR (constant)")
    ax.plot(t, ds["adaptiveLawCommandAreaRatio"], color=COLORS["adaptive"], linestyle=":", alpha=0.8,
            label="Adaptive commanded/law AR")
    ax.plot(t, ds["adaptiveAreaRatio"], color=COLORS["adaptive"], label="Adaptive actual AR")
    ax.plot(t, ds["adaptiveIdealRequiredAreaRatio"], color=COLORS["target"], linestyle="--",
            label="Flight-state ideal AR (actual Pc(t)/Pa(t), CEA gamma)")
    ax.plot(t, design_ar_at_flight, color="#8e44ad", linestyle="-.",
            label="Design-point ideal AR (fixed Pc_design/gamma_design, at flown Pa(t))")
    if physical_armax is not None:
        ax.axhline(physical_armax, color="#c0392b", linestyle="--", linewidth=1.0,
                   label=f"Physical ARmax = {physical_armax:.1f}")
    if configured_armax is not None:
        ax.axhline(configured_armax, color="#7d3c98", linestyle=":", linewidth=1.0,
                   label=f"Configured ARmax = {configured_armax:.1f}")
    ax.set_yscale("log")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Area ratio (log scale)")
    ax.set_title("AR chain comparison (observational only -- not fed back into the trajectory/controller)")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


def render_mission_plots(result: dict, mission: dict, out_prefix: str) -> list:
    plt = _mpl()
    ds = result["dataset"]
    written = []

    def save(fig, name):
        path = f"{out_prefix}_{name}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=140, bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    fixed_flight, adaptive_flight = result["fixed"]["flight"], result["adaptive"]["flight"]
    t_f, alt_f, v_f, a_f, p_f = (fixed_flight[k] for k in ("t", "altitude", "velocity", "acceleration", "pressure"))
    t_a, alt_a, v_a, a_a, p_a = (adaptive_flight[k] for k in ("t", "altitude", "velocity", "acceleration", "pressure"))
    t_burn = ds["time"]
    ar0 = result["AR0"]
    fixed_label = f"Fixed ({ar0:.1f}:1)"

    # 1. Altitude vs time
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_f, alt_f / 1000, color=COLORS["fixed"], label=fixed_label)
    ax.plot(t_a, alt_a / 1000, color=COLORS["adaptive"], label="Adaptive")
    ax.axhline(MISSION_MIN_ALTITUDE_M / 1000, color=COLORS["target"], linestyle=":", label="75 km mission reference altitude")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Altitude [km]")
    ax.set_title("Altitude vs. time")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "01_altitude_vs_time")

    # 2. Velocity vs time
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_f, v_f, color=COLORS["fixed"], label=fixed_label)
    ax.plot(t_a, v_a, color=COLORS["adaptive"], label="Adaptive")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Velocity [m/s]")
    ax.set_title("Velocity vs. time")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "02_velocity_vs_time")

    # 3. Acceleration vs time
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_f, a_f, color=COLORS["fixed"], label=fixed_label)
    ax.plot(t_a, a_a, color=COLORS["adaptive"], label="Adaptive")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Acceleration [m/s^2]")
    ax.set_title("Acceleration vs. time")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "03_acceleration_vs_time")

    # 4. Atmospheric pressure vs altitude
    fig, ax = plt.subplots(figsize=(7, 4))
    order_f = np.argsort(alt_f)
    order_a = np.argsort(alt_a)
    ax.plot(alt_f[order_f] / 1000, p_f[order_f], color=COLORS["fixed"], label="Along fixed-nozzle trajectory")
    ax.plot(alt_a[order_a] / 1000, p_a[order_a], color=COLORS["adaptive"], label="Along adaptive-nozzle trajectory")
    _mark_boundaries(ax, list(alt_f) + list(alt_a), is_altitude=True)
    ax.set_xlabel("Altitude [km]")
    ax.set_ylabel("Atmospheric pressure Pa [Pa]")
    ax.set_title("Atmospheric pressure vs. altitude")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "04_pressure_vs_altitude")

    # 5. Atmospheric pressure vs time
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_f, p_f, color=COLORS["fixed"], label="Fixed-nozzle flight")
    ax.plot(t_a, p_a, color=COLORS["adaptive"], label="Adaptive-nozzle flight")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Atmospheric pressure Pa [Pa]")
    ax.set_title("Atmospheric pressure vs. time")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "05_pressure_vs_time")

    # 6. Area ratio vs altitude
    fig, ax = plt.subplots(figsize=(7, 4))
    alt_burn_f, alt_burn_a = ds["fixedAltitudeBurn"], ds["adaptiveAltitudeBurn"]
    of = np.argsort(alt_burn_f)
    oa = np.argsort(alt_burn_a)
    ax.plot(alt_burn_f[of] / 1000, ds["fixedAreaRatio"][of], color=COLORS["fixed"], label=f"Fixed (AR={ar0:.1f})")
    ax.plot(alt_burn_a[oa] / 1000, ds["adaptiveAreaRatio"][oa], color=COLORS["adaptive"], label="Adaptive")
    ax.axhline(ar0, color=COLORS["fixed"], linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_xlabel("Altitude [km] (burn phase)")
    ax.set_ylabel("Expansion ratio Ae/At")
    ax.set_title("Expansion ratio vs. altitude")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "06_area_ratio_vs_altitude")

    # 7. Area ratio vs time
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_burn, ds["fixedAreaRatio"], color=COLORS["fixed"], label=f"Fixed (AR={ar0:.1f})")
    ax.plot(t_burn, ds["adaptiveAreaRatio"], color=COLORS["adaptive"], label="Adaptive")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Expansion ratio Ae/At")
    ax.set_title("Expansion ratio vs. time (burn phase)")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "07_area_ratio_vs_time")

    # 8. Exit area vs altitude
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(alt_burn_f[of] / 1000, ds["fixedExitArea"][of] * 1e4, color=COLORS["fixed"], label="Fixed")
    ax.plot(alt_burn_a[oa] / 1000, ds["adaptiveExitArea"][oa] * 1e4, color=COLORS["adaptive"], label="Adaptive")
    ax.set_xlabel("Altitude [km] (burn phase)")
    ax.set_ylabel("Exit area Ae [cm^2]")
    ax.set_title("Exit area vs. altitude")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "08_exit_area_vs_altitude")

    # 9. Exit area vs time
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_burn, ds["fixedExitArea"] * 1e4, color=COLORS["fixed"], label="Fixed")
    ax.plot(t_burn, ds["adaptiveTargetExitArea"] * 1e4, color=COLORS["target"], linestyle="--", label="Adaptive target (law)")
    ax.plot(t_burn, ds["adaptiveExitArea"] * 1e4, color=COLORS["adaptive"], label="Adaptive actual (actuator)")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Exit area Ae [cm^2]")
    ax.set_title("Exit area vs. time (burn phase)")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "09_exit_area_vs_time")

    # 10. Exit pressure vs ambient pressure
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(ds["atmosphericPressureBurn"], ds["fixedExitPressure"], s=10, color=COLORS["fixed"], label="Fixed")
    ax.scatter(ds["atmosphericPressureBurn"], ds["adaptiveExitPressure"], s=10, color=COLORS["adaptive"], label="Adaptive")
    lims = [0, max(float(np.max(ds["atmosphericPressureBurn"])), 1.0)]
    ax.plot(lims, lims, color="#888", linestyle=":", linewidth=1, label="Pe = Pa (perfectly expanded)")
    ax.set_xlabel("Ambient pressure Pa [Pa]")
    ax.set_ylabel("Exit pressure Pe [Pa]")
    ax.set_title("Exit pressure vs. ambient pressure")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "10_exit_pressure_vs_ambient_pressure")

    # 11. Momentum thrust vs time
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_burn, ds["fixedMomentumThrust"], color=COLORS["fixed"], label="Fixed")
    ax.plot(t_burn, ds["adaptiveMomentumThrust"], color=COLORS["adaptive"], label="Adaptive")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Momentum thrust [N]")
    ax.set_title("Momentum thrust (mdot*Ve) vs. time")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "11_momentum_thrust_vs_time")

    # 12. Pressure thrust vs time
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_burn, ds["fixedPressureThrust"], color=COLORS["fixed"], label="Fixed")
    ax.plot(t_burn, ds["adaptivePressureThrust"], color=COLORS["adaptive"], label="Adaptive")
    ax.axhline(0, color="#888", linewidth=0.8)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Pressure thrust (Pe-Pa)*Ae [N]")
    ax.set_title("Pressure thrust vs. time")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "12_pressure_thrust_vs_time")

    # 13. Total thrust vs time
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_burn, ds["fixedTotalThrust"], color=COLORS["fixed"], label="Fixed")
    ax.plot(t_burn, ds["adaptiveTotalThrust"], color=COLORS["adaptive"], label="Adaptive")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Total thrust F [N]")
    ax.set_title("Total thrust vs. time")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "13_total_thrust_vs_time")

    # 14. Adaptive target vs actual actuator area
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_burn, ds["adaptiveTargetExitArea"] * 1e4, color=COLORS["target"], linestyle="--", label="Target (governing law)")
    ax.plot(t_burn, ds["adaptiveExitArea"] * 1e4, color=COLORS["adaptive"], label="Actual (actuator dynamics)")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Exit area [cm^2]")
    ax.set_title("Adaptive nozzle: target vs. actual actuator area")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "14_target_vs_actual_actuator_area")

    # 15. Area-ratio difference (adaptive - fixed)
    fig, ax = plt.subplots(figsize=(7, 4))
    diff = ds["adaptiveAreaRatio"] - ds["fixedAreaRatio"]
    ax.plot(t_burn, diff, color=COLORS["adaptive"])
    ax.axhline(0, color="#888", linewidth=0.8)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("AR_adaptive - AR_fixed")
    ax.set_title("Area-ratio difference (adaptive minus fixed)")
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "15_area_ratio_difference")

    # Real-engine comparison (separate visual style: distinct hatch + color)
    fig, ax = plt.subplots(figsize=(9, 5))
    sim_labels = [f"My fixed\n(AR={ar0:.1f})", f"My adaptive\ninitial (AR={ar0:.1f})", "My adaptive\nmax (ARmax)"]
    sim_values = [ar0, ar0, float(result["Amax"] / result["At"])]
    sim_colors = [COLORS["fixed"], COLORS["adaptive"], COLORS["adaptive"]]
    real_rows = [e for e in REAL_ENGINE_REFERENCE if e["expansionRatio"] is not None]
    real_labels = [f"{e['engine']}\n({e['variant'].split(',')[0]})" for e in real_rows]
    real_values = [e["expansionRatio"] for e in real_rows]

    xs_sim = np.arange(len(sim_labels))
    xs_real = np.arange(len(real_labels)) + len(sim_labels) + 1
    ax.bar(xs_sim, sim_values, color=sim_colors, edgecolor="black", label="This simulation")
    ax.bar(xs_real, real_values, color=COLORS["real"], edgecolor="black", hatch="//",
           label="Published real-engine values (reference only)")
    ax.set_xticks(list(xs_sim) + list(xs_real))
    ax.set_xticklabels(sim_labels + real_labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Expansion ratio Ae/At")
    ax.set_title("Simulated nozzle vs. published real-engine expansion ratios (reference only)")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.4, axis="y")
    save(fig, "16_real_engine_comparison")

    # 17. Pressure-coupled instantaneous Isp(t) vs. time
    fig, ax = plt.subplots(figsize=(7, 4))
    _isp_f_arr = ds.get("fixedInstantaneousIsp")
    _isp_a_arr = ds.get("adaptiveInstantaneousIsp")
    if _isp_f_arr is not None and _isp_a_arr is not None:
        ax.plot(t_burn, _isp_f_arr, color=COLORS["fixed"],    label=fixed_label)
        ax.plot(t_burn, _isp_a_arr, color=COLORS["adaptive"], label="Adaptive")
        ax.axhline(result["params"]["isp"], color="#888", linestyle="--", linewidth=0.9,
                   label=f"Sizing Isp = {result['params']['isp']} s (ignition clamp level)")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Instantaneous Isp [s]")
    ax.set_title("Pressure-coupled instantaneous Isp(t) vs. time")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "17_isp_vs_time")

    # 18. Cd(M) vs. Mach number -- analytical curve + trajectory sample overlay
    fig, ax = plt.subplots(figsize=(7, 4))
    _M_curve  = np.linspace(0.0, 20.0, 800)
    _Cd_curve = compute_mach_drag(_M_curve, result["params"]["cd"])
    ax.plot(_M_curve, _Cd_curve, color="#2c3e50", linewidth=2.0,
            label="Cd(M) model (friction + base + pressure; Newtonian hypersonic)")
    _mach_f_arr = ds.get("fixedMachNumber")
    _mach_a_arr = ds.get("adaptiveMachNumber")
    _cd_f_arr   = ds.get("fixedCdMach")
    _cd_a_arr   = ds.get("adaptiveCdMach")
    if _mach_f_arr is not None and _cd_f_arr is not None:
        ax.scatter(_mach_f_arr, _cd_f_arr, s=14, color=COLORS["fixed"],
                   zorder=3, label="Fixed trajectory samples")
    if _mach_a_arr is not None and _cd_a_arr is not None:
        ax.scatter(_mach_a_arr, _cd_a_arr, s=14, color=COLORS["adaptive"],
                   zorder=3, label="Adaptive trajectory samples")
    ax.axvline(1.0, color="#aaa", linestyle=":", linewidth=1.0, label="M = 1 (sonic)")
    ax.set_xlabel("Mach number M")
    ax.set_ylabel("Drag coefficient Cd(M)")
    ax.set_title("Mach-dependent drag: subsonic to hypersonic build-up model")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "18_cd_vs_mach")

    # ==================== NEW PLOTS 19-23: PRESSURE DIAGNOSTIC GRAPHS ====================

    # 19. Exit pressure (Pe) vs altitude for fixed and adaptive nozzles, with ambient pressure reference
    fig, ax = plt.subplots(figsize=(8, 5))
    alt_burn_f = ds.get("fixedAltitudeBurn")
    alt_burn_a = ds.get("adaptiveAltitudeBurn")
    pe_fixed = ds.get("fixedExitPressure")
    pe_adaptive = ds.get("adaptiveExitPressure")
    pa_fixed_array = ds.get("fixedAmbientPressure")
    pa_adaptive = ds.get("atmosphericPressureBurn")  # adaptive uses converged ambient pressure

    if all(x is not None for x in [alt_burn_f, alt_burn_a, pe_fixed, pe_adaptive, pa_fixed_array, pa_adaptive]):
        of = np.argsort(alt_burn_f)
        oa = np.argsort(alt_burn_a)
        alt_f_sorted = alt_burn_f[of] / 1000
        alt_a_sorted = alt_burn_a[oa] / 1000
        ax.plot(alt_f_sorted, pe_fixed[of], color=COLORS["fixed"], linewidth=2.0,
                label="Fixed nozzle exit pressure (Pe)")
        ax.plot(alt_a_sorted, pe_adaptive[oa], color=COLORS["adaptive"], linewidth=2.0,
                label="Adaptive nozzle exit pressure (Pe)")
        ax.plot(alt_f_sorted, pa_fixed_array[of], color="#888", linestyle="--", linewidth=1.5,
                label="Ambient pressure (Pa)")
    ax.set_xlabel("Altitude [km]")
    ax.set_ylabel("Pressure [Pa]")
    ax.set_title("Exit pressure (Pe) vs altitude with ambient pressure (Pa) reference")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "19_pe_vs_altitude")

    # 20. Pressure ratio (Pe/Pa) vs altitude with Pe/Pa=1 reference line
    fig, ax = plt.subplots(figsize=(8, 5))
    pe_pa_fixed = ds.get("fixedPressureRatio")
    pe_pa_adaptive = ds.get("adaptivePressureRatio")

    if all(x is not None for x in [alt_burn_f, alt_burn_a, pe_pa_fixed, pe_pa_adaptive]):
        of = np.argsort(alt_burn_f)
        oa = np.argsort(alt_burn_a)
        ax.plot(alt_burn_f[of] / 1000, pe_pa_fixed[of], color=COLORS["fixed"], linewidth=2.0,
                label="Fixed nozzle")
        ax.plot(alt_burn_a[oa] / 1000, pe_pa_adaptive[oa], color=COLORS["adaptive"], linewidth=2.0,
                label="Adaptive nozzle")
        ax.axhline(1.0, color="#888", linestyle="--", linewidth=1.5, label="Pe/Pa = 1.0 (matched)")
    ax.set_xlabel("Altitude [km]")
    ax.set_ylabel("Pressure ratio (Pe/Pa)")
    ax.set_title("Pressure ratio Pe/Pa vs altitude (1.0 = ideally matched)")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "20_pe_pa_ratio_vs_altitude")

    # 21. Pressure mismatch (Pe - Pa) vs altitude with zero reference line
    fig, ax = plt.subplots(figsize=(8, 5))
    mismatch_fixed = ds.get("fixedPressureMismatch")
    mismatch_adaptive = ds.get("adaptivePressureMismatch")

    if all(x is not None for x in [alt_burn_f, alt_burn_a, mismatch_fixed, mismatch_adaptive]):
        of = np.argsort(alt_burn_f)
        oa = np.argsort(alt_burn_a)
        ax.plot(alt_burn_f[of] / 1000, mismatch_fixed[of], color=COLORS["fixed"], linewidth=2.0,
                label="Fixed nozzle")
        ax.plot(alt_burn_a[oa] / 1000, mismatch_adaptive[oa], color=COLORS["adaptive"], linewidth=2.0,
                label="Adaptive nozzle")
        ax.axhline(0.0, color="#888", linewidth=1.0, label="Zero mismatch (Pe = Pa)")
        ax.axhline(5000.0, color="#aaa", linestyle=":", linewidth=0.8, alpha=0.7)
        ax.axhline(-5000.0, color="#aaa", linestyle=":", linewidth=0.8, alpha=0.7, label="±5000 Pa tolerance band")
    ax.set_xlabel("Altitude [km]")
    ax.set_ylabel("Pressure mismatch (Pe - Pa) [Pa]")
    ax.set_title("Pressure mismatch vs altitude (positive = under-expanded, negative = over-expanded)")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "21_pressure_mismatch_vs_altitude")

    # 22. Area ratio vs altitude: fixed AR, adaptive AR, ideal required AR, and physical ARmax limit
    fig, ax = plt.subplots(figsize=(8, 5))
    ar_fixed = ds.get("fixedAreaRatio")
    ar_adaptive = ds.get("adaptiveAreaRatio")
    ar_ideal = ds.get("adaptiveIdealRequiredAreaRatio")
    phys_armax = result.get("physicalARmax", np.max(ar_adaptive) if ar_adaptive is not None else 100)

    if all(x is not None for x in [alt_burn_f, alt_burn_a, ar_fixed, ar_adaptive, ar_ideal]):
        of = np.argsort(alt_burn_f)
        oa = np.argsort(alt_burn_a)
        # Fixed AR is constant, so plot as a single line across the altitude range
        ax.plot(alt_burn_f[of] / 1000, ar_fixed[of], color=COLORS["fixed"], linewidth=2.0, linestyle="-",
                label="Fixed nozzle AR (constant)")
        ax.plot(alt_burn_a[oa] / 1000, ar_adaptive[oa], color=COLORS["adaptive"], linewidth=2.0,
                label="Adaptive nozzle AR (actual)")
        ax.plot(alt_burn_a[oa] / 1000, ar_ideal[oa], color="#27ae60", linewidth=1.5, linestyle="-.",
                label="Ideal required AR (Pe=Pa isentropic)")
        ax.axhline(phys_armax, color="#e74c3c", linestyle="--", linewidth=1.5,
                   label=f"Physical ARmax limit ({phys_armax:.2f})")
    ax.set_xlabel("Altitude [km]")
    ax.set_ylabel("Area ratio (Ae/At)")
    ax.set_title("Area ratio vs altitude: actual vs ideal vs hardware limits")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "22_area_ratio_vs_altitude")

    # 23. Expansion state classification: under/ideal/over-expanded based on pressure mismatch
    fig, ax = plt.subplots(figsize=(10, 5))
    TOLERANCE_PA = 5000.0  # Tolerance band for "approximately ideal" expansion

    if all(x is not None for x in [alt_burn_f, alt_burn_a, mismatch_fixed, mismatch_adaptive]):
        of = np.argsort(alt_burn_f)
        oa = np.argsort(alt_burn_a)

        # Classify fixed nozzle: over-expanded (-), ideal (~), under-expanded (+)
        state_fixed = np.where(
            mismatch_fixed[of] > TOLERANCE_PA, 1,  # under-expanded
            np.where(mismatch_fixed[of] < -TOLERANCE_PA, -1, 0)  # over-expanded : ideal
        )
        # Classify adaptive nozzle
        state_adaptive = np.where(
            mismatch_adaptive[oa] > TOLERANCE_PA, 1,  # under-expanded
            np.where(mismatch_adaptive[oa] < -TOLERANCE_PA, -1, 0)  # over-expanded : ideal
        )

        alt_f_sorted = alt_burn_f[of] / 1000
        alt_a_sorted = alt_burn_a[oa] / 1000

        # Plot state as a step function using fill_between for clarity
        ax.fill_between(alt_f_sorted, state_fixed - 0.4, state_fixed + 0.4, alpha=0.4,
                        color=COLORS["fixed"], step="mid", label="Fixed nozzle")
        ax.fill_between(alt_a_sorted, state_adaptive - 0.4, state_adaptive + 0.4, alpha=0.4,
                        color=COLORS["adaptive"], step="mid", label="Adaptive nozzle")

        ax.axhline(-1, color="#e74c3c", linestyle=":", linewidth=0.8, alpha=0.6)
        ax.axhline(0, color="#27ae60", linestyle=":", linewidth=0.8, alpha=0.6)
        ax.axhline(1, color="#f39c12", linestyle=":", linewidth=0.8, alpha=0.6)

    ax.set_yticks([-1, 0, 1])
    ax.set_yticklabels(["Over-expanded\n(Pe < Pa)", "Ideally-expanded\n(Pe ≈ Pa)", "Under-expanded\n(Pe > Pa)"])
    ax.set_xlabel("Altitude [km]")
    ax.set_ylabel("Expansion state")
    ax.set_title(f"Nozzle expansion classification vs altitude (tolerance band ±{TOLERANCE_PA/1000:.1f} kPa)")
    ax.legend(loc="best")
    ax.grid(True, linestyle=":", alpha=0.3, axis="x")
    save(fig, "23_expansion_state_classification")

    return written


def plot_mission_parameter_sweep(sweep: dict, out_prefix: str = "phase12_mission_sweep") -> list:
    """Plots (Global Rule / phase requirement: 'appropriate plots showing how mission altitude, required
    AR, hardware feasibility, and flight performance are related'). Reuses the existing `_mpl()`/`COLORS`
    plotting conventions (unmodified) already used by `render_mission_plots` / `plot_mission_ideal_ar_vs_altitude`."""
    plt = _mpl()
    paths = []
    rows = sweep["rows"]
    h_km = np.array([r["targetAltitudeM"] for r in rows]) / 1000.0
    ar_mission = np.array([r["missionRequiredAreaRatio"] for r in rows])
    feasible_mask = np.array([r["feasible"] for r in rows])

    # ---- Plot 1: AR_mission(h) vs. physical/configured ARmax, feasibility highlighted ----
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(h_km, ar_mission, color=COLORS["adaptive"], marker="o", linestyle="-",
            label="AR_mission(h_target)")
    ax.axhline(sweep["physicalARmax"], color=COLORS["fixed"], linestyle="--",
               label=f"physical ARmax = {sweep['physicalARmax']:.1f}")
    ax.axhline(sweep["configuredARmax"], color=COLORS["target"], linestyle=":",
               label=f"configured ARmax = {sweep['configuredARmax']:.1f}")
    if np.any(~feasible_mask):
        ax.scatter(h_km[~feasible_mask], ar_mission[~feasible_mask], color="red", marker="x", s=70,
                   zorder=5, label="GEOMETRY LIMITED (not simulated)")
    ax.set_yscale("log")
    ax.set_xlabel("Mission target altitude [km]")
    ax.set_ylabel("Mission-required area ratio, AR_mission")
    ax.set_title("Mission-required AR vs. target altitude (Phase 12)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p1 = f"{out_prefix}_ar_vs_altitude.png"
    fig.savefig(p1, dpi=140, bbox_inches="tight")
    plt.close(fig)
    paths.append(p1)

    sim_rows = sweep["simulated"]
    if sim_rows:
        h2 = np.array([r["targetAltitudeM"] for r in sim_rows]) / 1000.0
        af = np.array([r["apogee"]["fixed"] for r in sim_rows]) / 1000.0
        aa = np.array([r["apogee"]["adaptive"] for r in sim_rows]) / 1000.0

        # ---- Plot 2: simulated apogee vs. target altitude ----
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(h2, af, color=COLORS["fixed"], marker="o", label="Fixed-nozzle apogee")
        ax.plot(h2, aa, color=COLORS["adaptive"], marker="s", label="Adaptive-nozzle apogee")
        for h_t in h2:
            ax.axvline(h_t, color=COLORS["grid"], linestyle=":", linewidth=0.6, zorder=0)
        ax.set_xlabel("Mission target altitude [km]")
        ax.set_ylabel("Simulated apogee [km]")
        ax.set_title("Simulated flight performance vs. mission target altitude (Phase 12)")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=8)
        fig.tight_layout()
        p2 = f"{out_prefix}_apogee_vs_altitude.png"
        fig.savefig(p2, dpi=140, bbox_inches="tight")
        plt.close(fig)
        paths.append(p2)

        # ---- Plot 3: hardware-limited / geometry-limited burn duration vs. target altitude ----
        hw = np.array([r["hardwareLimitedDurationS"] for r in sim_rows])
        geo = np.array([r["geometryLimitedDurationS"] for r in sim_rows])
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(h2, hw, color=COLORS["target"], marker="o", label="Hardware-limited duration [s]")
        ax.plot(h2, geo, color=COLORS["fixed"], marker="x", label="Geometry-limited duration [s]")
        ax.set_xlabel("Mission target altitude [km]")
        ax.set_ylabel("Duration within the burn [s]")
        ax.set_title("Hardware/geometry-limited burn duration vs. target altitude (Phase 12)")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=8)
        fig.tight_layout()
        p3 = f"{out_prefix}_limited_duration_vs_altitude.png"
        fig.savefig(p3, dpi=140, bbox_inches="tight")
        plt.close(fig)
        paths.append(p3)

    return paths


def render_ar_regime_plots(result: dict, regime: dict, stats: dict, out_prefix: str = "phase15") -> list:
    """Renders 4 publication-quality diagnostic plots for Phase 15:
    1. Combined Full-Flight View: AR, Altitude, Thrust, Isp with transition boundary
    2. Region 1: Adaptive Expansion Detailed Fixed vs Adaptive Comparison
    3. Region 2: ARmax Saturated Detailed Fixed vs Adaptive Comparison
    4. Altitude vs Area Ratio Operating Regime Profile"""
    plt = _mpl()
    ds = result["dataset"]
    t = np.asarray(ds["time"])
    alt_a = np.asarray(ds["adaptiveAltitudeBurn"])
    alt_f = np.asarray(ds["fixedAltitudeBurn"])
    ar_actual = np.asarray(ds["adaptiveAreaRatio"])
    ar_command = np.asarray(ds.get("adaptiveLawCommandAreaRatio", ar_actual))
    ar_ideal = np.asarray(ds.get("adaptiveIdealRequiredAreaRatio", ar_actual))
    thr_a = np.asarray(ds["adaptiveTotalThrust"])
    thr_f = np.asarray(ds["fixedTotalThrust"])
    isp_a = np.asarray(ds["adaptiveInstantaneousIsp"])
    isp_f = np.asarray(ds["fixedInstantaneousIsp"])
    pe_a = np.asarray(ds.get("adaptiveExitPressure", np.zeros_like(t)))
    pe_f = np.asarray(ds.get("fixedExitPressure", np.zeros_like(t)))
    pa_a = np.asarray(ds.get("atmosphericPressureBurn", np.zeros_like(t)))

    ar_max = float(result["ARmax"])
    ar0 = float(result["AR0"])
    written = []

    def save(fig, name):
        path = f"{out_prefix}_{name}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=140, bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    t_trans = regime["transition_time_s"] if regime["everSaturated"] else None

    # -------------------------------------------------------------------------
    # Plot 1: Combined Full-Flight Operating Regime View (4 subplots)
    # -------------------------------------------------------------------------
    fig, axs = plt.subplots(2, 2, figsize=(13, 9))

    # Panel (a): Area Ratio
    ax = axs[0, 0]
    ax.plot(t, ar_actual, color=COLORS["adaptive"], linewidth=2.0, label="Adaptive Actual $AR_{actual}(t)$")
    ax.plot(t, ar_command, color="#e67e22", linestyle="-.", linewidth=1.2, label="Controller Command $AR_{cmd}(t)$")
    ax.plot(t, ar_ideal, color="#7f8c8d", linestyle="--", linewidth=1.2, label="Ideal Reference $AR_{ideal}(t)$ ($P_e=P_a$)")
    ax.axhline(ar_max, color="#c0392b", linestyle=":", linewidth=1.5, label=f"Configured $AR_{{max}}$ ({ar_max:.1f})")
    ax.axhline(ar0, color="#27ae60", linestyle=":", linewidth=1.2, label=f"Fixed $AR_0$ ({ar0:.2f})")
    if t_trans is not None:
        ax.axvline(t_trans, color="#8e44ad", linestyle="-.", linewidth=1.5, label=f"Transition ($t={t_trans:.1f}s$)")
        ax.axvspan(t[0], t_trans, color="#3498db", alpha=0.12, label="Region 1: Active Expansion")
        ax.axvspan(t_trans, t[-1], color="#e74c3c", alpha=0.12, label="Region 2: Saturated at $AR_{max}$")
    else:
        ax.axvspan(t[0], t[-1], color="#3498db", alpha=0.12, label="Region 1: Active Expansion (Entire burn)")
    ax.set_xlabel("Burn Time [s]")
    ax.set_ylabel("Area Ratio $(A_e / A_t)$")
    ax.set_title("(a) Area Ratio Evolution & Operating Regimes")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, linestyle=":", alpha=0.5)

    # Panel (b): Altitude Comparison
    ax = axs[0, 1]
    ax.plot(t, alt_f / 1000.0, color=COLORS["fixed"], linewidth=1.8, label=f"Fixed ($AR_0={ar0:.2f}$)")
    ax.plot(t, alt_a / 1000.0, color=COLORS["adaptive"], linewidth=2.0, label="Adaptive")
    if t_trans is not None:
        ax.axvline(t_trans, color="#8e44ad", linestyle="-.", linewidth=1.5, label=f"Transition ($t={t_trans:.1f}s$)")
        alt_trans_km = regime["transition_altitude_m"] / 1000.0
        ax.plot(t_trans, alt_trans_km, 'o', color="#8e44ad", markersize=6)
        ax.axvspan(t[0], t_trans, color="#3498db", alpha=0.12)
        ax.axvspan(t_trans, t[-1], color="#e74c3c", alpha=0.12)
    ax.set_xlabel("Burn Time [s]")
    ax.set_ylabel("Altitude AGL [km]")
    ax.set_title("(b) Burn-Phase Altitude vs Time")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, linestyle=":", alpha=0.5)

    # Panel (c): Thrust Comparison
    ax = axs[1, 0]
    ax.plot(t, thr_f / 1000.0, color=COLORS["fixed"], linewidth=1.8, label="Fixed Thrust")
    ax.plot(t, thr_a / 1000.0, color=COLORS["adaptive"], linewidth=2.0, label="Adaptive Thrust")
    if t_trans is not None:
        ax.axvline(t_trans, color="#8e44ad", linestyle="-.", linewidth=1.5)
        ax.axvspan(t[0], t_trans, color="#3498db", alpha=0.12)
        ax.axvspan(t_trans, t[-1], color="#e74c3c", alpha=0.12)
    ax.set_xlabel("Burn Time [s]")
    ax.set_ylabel("Thrust [kN]")
    ax.set_title("(c) Delivered Thrust vs Time")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, linestyle=":", alpha=0.5)

    # Panel (d): Specific Impulse (Isp)
    ax = axs[1, 1]
    ax.plot(t, isp_f, color=COLORS["fixed"], linewidth=1.8, label="Fixed $I_{sp}$")
    ax.plot(t, isp_a, color=COLORS["adaptive"], linewidth=2.0, label="Adaptive $I_{sp}$")
    if t_trans is not None:
        ax.axvline(t_trans, color="#8e44ad", linestyle="-.", linewidth=1.5)
        ax.axvspan(t[0], t_trans, color="#3498db", alpha=0.12)
        ax.axvspan(t_trans, t[-1], color="#e74c3c", alpha=0.12)
    ax.set_xlabel("Burn Time [s]")
    ax.set_ylabel("Instantaneous $I_{sp}$ [s]")
    ax.set_title("(d) Instantaneous Specific Impulse vs Time")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, linestyle=":", alpha=0.5)

    fig.suptitle("Combined Full-Flight Operating Regime Analysis", fontsize=14, fontweight="bold")
    save(fig, "01_full_flight_regimes")

    # -------------------------------------------------------------------------
    # Plot 2: Region 1 Detailed Comparison (Adaptive Expansion)
    # -------------------------------------------------------------------------
    m1 = regime["expandingMask"]
    if np.any(m1):
        fig, axs = plt.subplots(2, 2, figsize=(12, 8))
        t1 = t[m1]

        # 2a. Area Ratio in Region 1
        ax = axs[0, 0]
        ax.plot(t1, ar_actual[m1], color=COLORS["adaptive"], linewidth=2.0, label="Actual $AR_{actual}$")
        ax.plot(t1, ar_command[m1], color="#e67e22", linestyle="-.", label="Command $AR_{cmd}$")
        ax.plot(t1, ar_ideal[m1], color="#7f8c8d", linestyle="--", label="Ideal $AR_{ideal}$")
        ax.axhline(ar0, color="#27ae60", linestyle=":", label=f"Fixed $AR_0$ ({ar0:.2f})")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Area Ratio")
        ax.set_title("Region 1: Area Ratio Expansion")
        ax.legend(fontsize=8)
        ax.grid(True, linestyle=":", alpha=0.5)

        # 2b. Thrust in Region 1
        ax = axs[0, 1]
        ax.plot(t1, thr_f[m1] / 1000.0, color=COLORS["fixed"], label="Fixed Thrust")
        ax.plot(t1, thr_a[m1] / 1000.0, color=COLORS["adaptive"], label="Adaptive Thrust")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Thrust [kN]")
        ax.set_title("Region 1: Thrust Comparison")
        ax.legend(fontsize=8)
        ax.grid(True, linestyle=":", alpha=0.5)

        # 2c. Isp in Region 1
        ax = axs[1, 0]
        ax.plot(t1, isp_f[m1], color=COLORS["fixed"], label="Fixed $I_{sp}$")
        ax.plot(t1, isp_a[m1], color=COLORS["adaptive"], label="Adaptive $I_{sp}$")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Specific Impulse [s]")
        ax.set_title("Region 1: $I_{sp}$ Comparison")
        ax.legend(fontsize=8)
        ax.grid(True, linestyle=":", alpha=0.5)

        # 2d. Pressures in Region 1
        ax = axs[1, 1]
        ax.plot(t1, pe_f[m1] / 1000.0, color=COLORS["fixed"], label="Fixed $P_e$")
        ax.plot(t1, pe_a[m1] / 1000.0, color=COLORS["adaptive"], label="Adaptive $P_e$")
        ax.plot(t1, pa_a[m1] / 1000.0, color="#555", linestyle="--", label="Ambient $P_a$")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Pressure [kPa]")
        ax.set_title("Region 1: Pressure Matching ($P_e$ vs $P_a$)")
        ax.legend(fontsize=8)
        ax.grid(True, linestyle=":", alpha=0.5)

        fig.suptitle("Region 1 (Adaptive Expansion) Detailed Performance", fontsize=13, fontweight="bold")
        save(fig, "02_region1_expansion_comparison")

    # -------------------------------------------------------------------------
    # Plot 3: Region 2 Detailed Comparison (ARmax Saturated)
    # -------------------------------------------------------------------------
    m2 = regime["saturatedMask"]
    if np.any(m2):
        fig, axs = plt.subplots(2, 2, figsize=(12, 8))
        t2 = t[m2]

        # 3a. Area Ratio in Region 2
        ax = axs[0, 0]
        ax.plot(t2, ar_actual[m2], color=COLORS["adaptive"], linewidth=2.0, label=f"Actual ($AR_{{max}}={ar_max:.1f}$)")
        ax.plot(t2, ar_ideal[m2], color="#7f8c8d", linestyle="--", label="Ideal $AR_{ideal}$ ($P_e=P_a$)")
        ax.axhline(ar_max, color="#c0392b", linestyle=":", label="Ceiling $AR_{max}$")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Area Ratio")
        ax.set_title("Region 2: Saturated Area Ratio")
        ax.legend(fontsize=8)
        ax.grid(True, linestyle=":", alpha=0.5)

        # 3b. Thrust in Region 2
        ax = axs[0, 1]
        ax.plot(t2, thr_f[m2] / 1000.0, color=COLORS["fixed"], label="Fixed Thrust ($AR_0$)")
        ax.plot(t2, thr_a[m2] / 1000.0, color=COLORS["adaptive"], label="Adaptive Thrust ($AR_{max}$)")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Thrust [kN]")
        ax.set_title("Region 2: Thrust Advantage at $AR_{max}$")
        ax.legend(fontsize=8)
        ax.grid(True, linestyle=":", alpha=0.5)

        # 3c. Isp in Region 2
        ax = axs[1, 0]
        ax.plot(t2, isp_f[m2], color=COLORS["fixed"], label="Fixed $I_{sp}$ ($AR_0$)")
        ax.plot(t2, isp_a[m2], color=COLORS["adaptive"], label="Adaptive $I_{sp}$ ($AR_{max}$)")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Specific Impulse [s]")
        ax.set_title("Region 2: $I_{sp}$ Advantage at $AR_{max}$")
        ax.legend(fontsize=8)
        ax.grid(True, linestyle=":", alpha=0.5)

        # 3d. Pressures in Region 2
        ax = axs[1, 1]
        ax.plot(t2, pe_f[m2], color=COLORS["fixed"], label="Fixed $P_e$")
        ax.plot(t2, pe_a[m2], color=COLORS["adaptive"], label="Adaptive $P_e$ ($AR_{max}$)")
        ax.plot(t2, pa_a[m2], color="#555", linestyle="--", label="Ambient $P_a$")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Pressure [Pa]")
        ax.set_title("Region 2: Upper Atmosphere Exit Pressures")
        ax.legend(fontsize=8)
        ax.grid(True, linestyle=":", alpha=0.5)

        fig.suptitle("Region 2 (ARmax Saturated) Detailed Performance", fontsize=13, fontweight="bold")
        save(fig, "03_region2_saturated_comparison")

    # -------------------------------------------------------------------------
    # Plot 4: Altitude vs Area Ratio Operating Regime Profile
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 6))
    if np.any(m1):
        ax.scatter(ar_actual[m1], alt_a[m1] / 1000.0, color="#2980b9", s=28, alpha=0.75,
                   label="Region 1: $AR_{expanding}$ (Active adaptation)")
    if np.any(m2):
        ax.scatter(ar_actual[m2], alt_a[m2] / 1000.0, color="#c0392b", s=28, alpha=0.75,
                   label="Region 2: $AR_{saturated}$ (Operating at $AR_{max}$)")

    ax.axvline(ar0, color="#27ae60", linestyle=":", linewidth=1.5, label=f"Fixed $AR_0$ baseline ({ar0:.2f})")
    ax.axvline(ar_max, color="#c0392b", linestyle=":", linewidth=1.5, label=f"Configured $AR_{{max}}$ ({ar_max:.1f})")
    if t_trans is not None and regime["transition_altitude_m"] is not None:
        alt_trans_km = regime["transition_altitude_m"] / 1000.0
        ax.axhline(alt_trans_km, color="#8e44ad", linestyle="-.", linewidth=1.5,
                   label=f"Transition Altitude ({alt_trans_km:.1f} km AGL)")

    ax.set_xlabel("Adaptive Area Ratio $(A_e / A_t)$")
    ax.set_ylabel("Altitude AGL [km]")
    ax.set_title("Operating Regime vs Altitude Profile")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, "04_regime_altitude_profile")

    return written


def export_burn_phase_csv(result: dict, path: str) -> None:
    """v20 FIX: called by run_full_mission but never defined (the export step was silently skipped). Writes every equal-length
    burn-grid array of the existing dataset, unmodified, one row per time sample."""
    import csv
    ds = result["dataset"]
    n = len(ds["time"])
    keys = [k for k, v in ds.items() if isinstance(v, (list, tuple, np.ndarray)) and np.ndim(v) == 1 and len(v) == n]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(keys)
        for i in range(n):
            w.writerow([ds[k][i] for k in keys])


def export_full_flight_csv(flight: dict, path: str) -> None:
    """v20 FIX (see export_burn_phase_csv): writes the sampled full-flight arrays (t, altitude, velocity, acceleration, pressure)."""
    import csv
    keys = ["t", "altitude", "velocity", "acceleration", "pressure"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(keys)
        for i in range(len(flight["t"])):
            w.writerow([flight[k][i] for k in keys])


def render_all_plots(result: dict, params: Optional[dict] = None, out_prefix: str = "stage_sep_mission",
                     mission: Optional[dict] = None) -> list:
    """Render all standard mission plots and diagnostic graphs, returning the list of saved plot paths."""
    written = []
    if params is None:
        params = result.get("params", SEA_LEVEL_75KM_PRESET)

    # 1. Mission plots (plots 1-23)
    print("\nGenerating plots ...", end=" ", flush=True)
    try:
        if mission is None:
            mission = mission_altitude_report(result, params)
        m_plots = render_mission_plots(result, mission, out_prefix)
        written.extend(m_plots)
        print(f"saved {len(m_plots)} mission PNG files.", flush=True)
    except Exception as _e:
        print(f"[Mission plots skipped: {_e}]", flush=True)

    # 2. Pressure matching diagnostic plots
    try:
        pressures = run_pressure_matching_diagnostics(result, params)
        p_plots = render_pressure_matching_diagnostics_plots(pressures, out_prefix=f"{out_prefix}_phase11")
        written.extend(p_plots)
        print(f"saved {len(p_plots)} pressure diagnostic PNG files.", flush=True)
    except Exception as _e:
        print(f"[Pressure diagnostics plots skipped: {_e}]", flush=True)

    # 3. CSV exports for time series
    print("Exporting CSV files ...", end=" ", flush=True)
    try:
        export_burn_phase_csv(result, f"{out_prefix}_burn_phase_timeseries.csv")
        export_full_flight_csv(result["fixed"]["flight"], f"{out_prefix}_fixed_full_flight.csv")
        export_full_flight_csv(result["adaptive"]["flight"], f"{out_prefix}_adaptive_full_flight.csv")
        print("done.", flush=True)
    except Exception as _e:
        print(f"[CSV exports skipped: {_e}]", flush=True)

    return written
