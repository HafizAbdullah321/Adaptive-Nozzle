"""
plot_adaptive_performance.py

Generates a 4-panel comparison figure showing the performance of the
adaptive sliding-petal nozzle vs. the fixed-geometry nozzle across the
full burn phase.

Panels:
  1. Total Thrust vs. Time
  2. Instantaneous Isp vs. Time
  3. Area Ratio vs. Time
  4. Exit Pressure vs. Ambient Pressure vs. Time

Data source: stage_sep_mission_burn_phase_timeseries.csv
Output:      adaptive_vs_fixed_performance.png
"""

import os
import sys
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")          # Non-interactive backend (works without display)
    import matplotlib.pyplot as plt
except ImportError:
    print("ERROR: matplotlib is required.  Install with:  pip install matplotlib")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH   = os.path.join(SCRIPT_DIR, "stage_sep_mission_burn_phase_timeseries.csv")
OUT_PATH   = os.path.join(SCRIPT_DIR, "adaptive_vs_fixed_performance.png")

if not os.path.isfile(CSV_PATH):
    print(f"ERROR: Cannot find burn-phase CSV at:\n  {CSV_PATH}")
    print("Run the main simulation first:  python nozzle_sim_21_v4_evidence.py")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Load data  (plain numpy — no pandas dependency)
# ---------------------------------------------------------------------------
print(f"Loading data from {CSV_PATH} ...")

# CSV contains boolean columns (True/False) — read as text, extract numeric cols
with open(CSV_PATH, "r") as f:
    header = f.readline().strip().split(",")
    rows = []
    for line in f:
        vals = line.strip().split(",")
        numeric_row = []
        for v in vals:
            v_stripped = v.strip()
            if v_stripped == "True":
                numeric_row.append(1.0)
            elif v_stripped == "False":
                numeric_row.append(0.0)
            else:
                try:
                    numeric_row.append(float(v_stripped))
                except ValueError:
                    numeric_row.append(np.nan)
        rows.append(numeric_row)
    data = np.array(rows)

def col(name: str) -> np.ndarray:
    """Extract a column by header name."""
    return data[:, header.index(name)]

time                  = col("time")
fixed_thrust          = col("fixedTotalThrust")
adaptive_thrust       = col("adaptiveTotalThrust")
fixed_isp             = col("fixedInstantaneousIsp")
adaptive_isp          = col("adaptiveInstantaneousIsp")
fixed_ar              = col("fixedAreaRatio")
adaptive_ar           = col("adaptiveAreaRatio")
fixed_pe              = col("fixedExitPressure")
adaptive_pe           = col("adaptiveExitPressure")
ambient_p             = col("atmosphericPressureBurn")

# Skip the t=0 row where engine is inactive (thrust = 0)
mask  = time > 0
t     = time[mask]
fT    = fixed_thrust[mask]
aT    = adaptive_thrust[mask]
fIsp  = fixed_isp[mask]
aIsp  = adaptive_isp[mask]
fAR   = fixed_ar[mask]
aAR   = adaptive_ar[mask]
fPe   = fixed_pe[mask]
aPe   = adaptive_pe[mask]
Pa    = ambient_p[mask]

# ---------------------------------------------------------------------------
# Determine Region 1 / Region 2 boundary
# Region 1: AR is actively increasing (not yet at ARmax)
# Region 2: AR has reached ARmax and is held constant
# ---------------------------------------------------------------------------
ar_max = aAR.max()
# The transition point is the first time AR reaches ~ARmax (within 0.1 %)
region2_mask = aAR >= ar_max * 0.999
if region2_mask.any():
    t_transition = t[region2_mask][0]
else:
    t_transition = t[-1]

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
print("Generating plots ...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
fig.suptitle("Adaptive Sliding-Petal Nozzle vs. Fixed Nozzle — Burn Phase",
             fontsize=14, fontweight="bold", y=0.98)

colors = {"fixed": "#2196F3", "adaptive": "#FF5722", "ambient": "#4CAF50",
          "region_line": "#9E9E9E"}

for ax in axes.flat:
    ax.axvline(t_transition, color=colors["region_line"], ls="--", lw=0.8,
               alpha=0.6, label=f"Region boundary (t = {t_transition:.1f} s)")

# --- Panel 1: Total Thrust ---
ax1 = axes[0, 0]
ax1.plot(t, fT / 1e3, color=colors["fixed"],    lw=1.2, label="Fixed nozzle")
ax1.plot(t, aT / 1e3, color=colors["adaptive"],  lw=1.2, label="Adaptive nozzle")
ax1.set_ylabel("Total Thrust (kN)")
ax1.set_title("Total Thrust vs. Time")
ax1.legend(fontsize=8, loc="upper right")
ax1.grid(True, alpha=0.3)
ax1.text(t_transition * 0.45, ax1.get_ylim()[1] * 0.1, "Region 1\n(expanding)",
         ha="center", fontsize=8, color="#666")
ax1.text((t_transition + t[-1]) / 2, ax1.get_ylim()[1] * 0.1, "Region 2\n(saturated)",
         ha="center", fontsize=8, color="#666")

# --- Panel 2: Instantaneous Isp ---
ax2 = axes[0, 1]
ax2.plot(t, fIsp, color=colors["fixed"],    lw=1.2, label="Fixed nozzle")
ax2.plot(t, aIsp, color=colors["adaptive"],  lw=1.2, label="Adaptive nozzle")
ax2.set_ylabel("Specific Impulse (s)")
ax2.set_title("Instantaneous Isp vs. Time")
ax2.legend(fontsize=8, loc="lower right")
ax2.grid(True, alpha=0.3)

# --- Panel 3: Area Ratio ---
ax3 = axes[1, 0]
ax3.plot(t, fAR, color=colors["fixed"],    lw=1.2, label="Fixed (AR₀ = 15.13)")
ax3.plot(t, aAR, color=colors["adaptive"],  lw=1.2, label="Adaptive (→ ARmax = 75)")
ax3.set_ylabel("Area Ratio (Ae / At)")
ax3.set_xlabel("Time (s)")
ax3.set_title("Area Ratio vs. Time")
ax3.legend(fontsize=8, loc="center right")
ax3.grid(True, alpha=0.3)
ax3.set_ylim(bottom=0)

# --- Panel 4: Exit Pressure vs. Ambient Pressure ---
ax4 = axes[1, 1]
ax4.plot(t, Pa / 1e3,  color=colors["ambient"],  lw=1.2, label="Ambient (Pa)", ls="-.")
ax4.plot(t, fPe / 1e3, color=colors["fixed"],    lw=1.2, label="Fixed Pe")
ax4.plot(t, aPe / 1e3, color=colors["adaptive"],  lw=1.2, label="Adaptive Pe")
ax4.set_ylabel("Pressure (kPa)")
ax4.set_xlabel("Time (s)")
ax4.set_title("Exit Pressure vs. Ambient Pressure")
ax4.legend(fontsize=8, loc="upper right")
ax4.grid(True, alpha=0.3)
ax4.set_yscale("log")

fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
print(f"\nSaved figure to:\n  {OUT_PATH}")
print("Done.")
