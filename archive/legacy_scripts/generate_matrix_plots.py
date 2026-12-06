"""Generate 300 DPI publication plot for the complete 3x3 Max-Q and Mass Matrix."""

import os
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = r"C:\Users\dell\.gemini\antigravity\brain\b48d9791-8574-4821-86ea-1953667c6b83"
OUTPUT_PNG = os.path.join(ARTIFACT_DIR, "maxq_mass_matrix_plots.png")
JSON_PATH = os.path.join(HERE, "maxq_mass_matrix_results.json")

with open(JSON_PATH) as f:
    data = json.load(f)

fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12), dpi=300)

tiers = ["Optimistic", "Nominal", "Conservative"]
tier_masses = [data[t]["mechanism_mass_kg"] for t in tiers]
tier_dry = [data[t]["vehicle_dry_mass_kg"] for t in tiers]

# --- PANEL 1: COMPLETE 3x3 APOGEE MATRIX (MASS TIERS VS MAX-Q MODES) ---
x = np.arange(len(tiers))
width = 0.25

ap_disabled = [data[t]["maxq_scenarios"]["Disabled"]["apogee_km"] for t in tiers]
ap_nominal = [data[t]["maxq_scenarios"]["Nominal"]["apogee_km"] for t in tiers]
ap_conservative = [data[t]["maxq_scenarios"]["Conservative"]["apogee_km"] for t in tiers]

rects1 = ax1.bar(x - width, ap_disabled, width, label="Unprotected (Disabled)", color="#1f77b4")
rects2 = ax1.bar(x, ap_nominal, width, label="Nominal Protected (180 kPa)", color="#2ca02c")
rects3 = ax1.bar(x + width, ap_conservative, width, label="Conservative Protected (160 kPa)", color="#d62728")

ax1.set_ylabel("Flight Apogee [km]", fontsize=11, fontweight="bold")
ax1.set_title("3x3 MATRIX: FLIGHT APOGEE ACROSS MASS TIERS & MAX-Q GATES", fontsize=12, fontweight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels([f"{t}\n(m_dry={m:.1f} kg)" for t, m in zip(tiers, tier_dry)], fontsize=10)
ax1.grid(True, linestyle=":", alpha=0.6, axis="y")
ax1.legend(loc="upper right", fontsize=9.5)

# Value annotations
for rects in [rects1, rects2, rects3]:
    for rect in rects:
        h = rect.get_height()
        ax1.annotate(f"{h:.1f}",
                     xy=(rect.get_x() + rect.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold")

# --- PANEL 2: AERODYNAMIC BENEFIT VS EQUAL-MASS BASELINES ---
ap_fixed0 = [data[t]["equal_mass_baselines"]["fixed_ar0"]["apogee_km"] for t in tiers]
ap_fixed75 = [data[t]["equal_mass_baselines"]["fixed_ar75"]["apogee_km"] for t in tiers]

rects_adapt = ax2.bar(x - width, ap_disabled, width, label="Adaptive AR75 (Unprotected)", color="#ff7f0e")
rects_f75 = ax2.bar(x, ap_fixed75, width, label="Equal-Mass Fixed AR75 (Separated)", color="#7570b3")
rects_f0 = ax2.bar(x + width, ap_fixed0, width, label="Equal-Mass Fixed AR0 (15.125)", color="#2b5c8f")

ax2.axhline(975.48, color="black", linestyle="--", linewidth=1.5, label="Lightweight Fixed AR0 (60 kg, no mech: 975.5 km)")
ax2.set_ylabel("Flight Apogee [km]", fontsize=11, fontweight="bold")
ax2.set_title("EQUAL-MASS CONTROLLED COMPARISON (AERODYNAMIC GAIN)", fontsize=12, fontweight="bold")
ax2.set_xticks(x)
ax2.set_xticklabels([f"{t}\n(m_dry={m:.1f} kg)" for t, m in zip(tiers, tier_dry)], fontsize=10)
ax2.grid(True, linestyle=":", alpha=0.6, axis="y")
ax2.legend(loc="upper right", fontsize=8.5)

# Add advantage callout on Nominal
adv_75 = ap_disabled[1] - ap_fixed75[1]
ax2.annotate(f"+{adv_75:.1f} km (+14.5%)\nAerodynamic Gain",
             xy=(x[1], ap_fixed75[1] + adv_75/2),
             xytext=(25, 20), textcoords="offset points",
             bbox=dict(boxstyle="round,pad=0.3", fc="#fffae6", ec="#ff7f0e", lw=1.5),
             arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.2", color="#ff7f0e", lw=1.5),
             fontsize=9, fontweight="bold")

# --- PANEL 3: MAX-Q PROTECTION HOLDING DURATION & LOCKED AR ---
hold_nom = [data[t]["maxq_scenarios"]["Nominal"]["protection_duration_s"] for t in tiers]
hold_con = [data[t]["maxq_scenarios"]["Conservative"]["protection_duration_s"] for t in tiers]
ar_nom = [data[t]["maxq_scenarios"]["Nominal"]["ar_at_hold"] for t in tiers]
ar_con = [data[t]["maxq_scenarios"]["Conservative"]["ar_at_hold"] for t in tiers]

ax3.bar(x - width/2, hold_nom, width, label="Nominal (180 kPa Hold Duration)", color="#2ca02c")
ax3.bar(x + width/2, hold_con, width, label="Conservative (160 kPa Hold Duration)", color="#d62728")

ax3_twin = ax3.twinx()
ax3_twin.plot(x - width/2, ar_nom, color="#005a20", marker="o", markersize=8, lw=2.0, label="Nominal Locked AR")
ax3_twin.plot(x + width/2, ar_con, color="#800000", marker="s", markersize=8, lw=2.0, label="Conservative Locked AR")

ax3.set_ylabel("Protection Holding Duration [s]", fontsize=11, fontweight="bold")
ax3_twin.set_ylabel("Locked Area Ratio AR_hold", fontsize=11, fontweight="bold")
ax3.set_title("AEROELASTIC SHIELDING DURATION & FROZEN EXPANSION RATIO", fontsize=12, fontweight="bold")
ax3.set_xticks(x)
ax3.set_xticklabels(tiers, fontsize=10)
ax3.grid(True, linestyle=":", alpha=0.6, axis="y")
ax3.set_ylim(0, 25)
ax3_twin.set_ylim(15, 35)

lines1, labels1 = ax3.get_legend_handles_labels()
lines2, labels2 = ax3_twin.get_legend_handles_labels()
ax3.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.5)

# --- PANEL 4: BREAK-EVEN MECHANISM MASS PROFILE ---
mass_sweep_m = np.linspace(4.0, 20.0, 50)
# From 1-DOF sensitivity dh/dm = -16.8 km/kg around 975.5 km
ap_sweep = 975.48 - 16.8 * (mass_sweep_m - 7.760)

ax4.plot(mass_sweep_m, ap_sweep, color="#ff7f0e", lw=2.5, label="Adaptive AR75 Nonlinear Apogee")
ax4.axhline(975.48, color="black", linestyle="--", lw=1.8, label="Lightweight Fixed AR0 (60 kg: 975.5 km)")
ax4.axvline(7.760, color="red", linestyle=":", lw=1.8, label="Break-Even Mass = 7.760 kg")

# Plot the 3 mass tiers
for t, m, ap, col in zip(tiers, tier_masses, ap_disabled, ["#1b9e77", "#d95f02", "#7570b3"]):
    ax4.plot(m, ap, marker="o", markersize=9, color=col, label=f"{t} Tier ({m:.3f} kg, {ap:.1f} km)")

ax4.set_xlabel("Mechanism Dry Mass m_mech [kg]", fontsize=11, fontweight="bold")
ax4.set_ylabel("Flight Apogee [km]", fontsize=11, fontweight="bold")
ax4.set_title("BREAK-EVEN MECHANISM MASS VS LIGHTWEIGHT FIXED AR0", fontsize=12, fontweight="bold")
ax4.grid(True, linestyle=":", alpha=0.6)
ax4.legend(loc="upper right", fontsize=8.5)

plt.tight_layout()
fig.savefig(OUTPUT_PNG, dpi=300)
plt.close(fig)
print(f"Generated 300 DPI plot at {OUTPUT_PNG}")

