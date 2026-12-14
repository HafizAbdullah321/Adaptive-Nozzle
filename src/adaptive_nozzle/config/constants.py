"""adaptive_nozzle.config.constants

Primary mission constants, conical sliding-petal geometry, kinematic drivetrain
specifications, 24-component bottom-up mass catalog, and configuration validator.
"""

import math
from typing import Any, Dict, Tuple

G0 = 9.80665  # Standard gravitational acceleration (m/s^2)

# =============================================================================
# 1. PRIMARY MISSION & PROPULSION CONSTANTS
# =============================================================================
CONFIG_ID = "AR75_SLIDING_PETAL_AUTHORITATIVE_V1"
ARCHITECTURE = "three_axially_sliding_petals"

# Expansion Ratios
AR0_PRIMARY = 15.12533156965944
ARMAX_PRIMARY = 75.00000000000000

# Nozzle Aerodynamic Contour
THROAT_AREA_M2 = 0.0008000000000000  # 8.00 cm^2
NOZZLE_HALF_ANGLE_DEG = 15.00000000000000
NOZZLE_HALF_ANGLE_RAD = math.radians(NOZZLE_HALF_ANGLE_DEG)  # 0.2617993877991494 rad
# Conical Divergence Momentum Loss Factor lambda = 0.5 * (1 + cos(alpha))
# References: Sutton & Biblarz (9th ed., Eq 3-33); Huzel & Huang (NASA SP-125, Sec 4.1)
CONICAL_DIVERGENCE_FACTOR_PRIMARY = 0.5 * (1.0 + math.cos(NOZZLE_HALF_ANGLE_RAD))  # 0.9829629131445341
CONICAL_DIVERGENCE_MOMENTUM_LOSS_PCT = (1.0 - CONICAL_DIVERGENCE_FACTOR_PRIMARY) * 100.0  # 1.7037%

# Propellant & Ballistics Baseline
PROPELLANT_MASS_KG = 243.15000000000000
BURN_DURATION_S = 47.38970000000000
SIZING_REFERENCE_IMPULSE_NS = 548428.970000000000  # Sea-level static rating
SIZING_ISP_S = SIZING_REFERENCE_IMPULSE_NS / (PROPELLANT_MASS_KG * 9.80665)  # 230.00 s

# Vehicle Dry Masses (excluding adaptive mechanism)
CORE_VEHICLE_DRY_MASS_KG = 60.00000000000000
GROSS_LIFTOFF_MASS_BASELINE_KG = CORE_VEHICLE_DRY_MASS_KG + PROPELLANT_MASS_KG  # 303.15 kg

# Operating Gas Pressures (CEA baseline)
P_CHAMBER_INITIAL_PA = 4.20e6   # 4.20 MPa
P_CHAMBER_BURNOUT_PA = 1.95e6   # 1.95 MPa
P_DIFF_ROOT_CEA_PA = 97300.0     # 97.3 kPa
P_DIFF_TIP_AR75_PA = 18200.0     # 18.2 kPa (Exit pressure at AR=75 minus ambient/space)
P_AMBIENT_SEA_LEVEL_PA = 101325.0

# =============================================================================
# 2. EXACT SLIDING-PETAL GEOMETRY CALCULATIONS
# =============================================================================
def compute_conical_divergence_factor(half_angle_deg: float = NOZZLE_HALF_ANGLE_DEG) -> float:
    """Calculate the axial momentum recovery factor lambda = 0.5 * (1 + cos(alpha))

    for a conical nozzle with semi-divergence angle alpha.
    """
    alpha_rad = math.radians(float(half_angle_deg))
    return 0.5 * (1.0 + math.cos(alpha_rad))

def compute_conical_radii(At: float, ar0: float, armax: float) -> Tuple[float, float, float]:
    """Compute throat, root exit, and tip exit radii."""
    r_t = math.sqrt(At / math.pi)
    r_root = math.sqrt(ar0 * At / math.pi)
    r_tip = math.sqrt(armax * At / math.pi)
    return r_t, r_root, r_tip

THROAT_RADIUS_M, ROOT_EXIT_RADIUS_M, TIP_EXIT_RADIUS_M = compute_conical_radii(
    THROAT_AREA_M2, AR0_PRIMARY, ARMAX_PRIMARY
)

ROOT_EXIT_AREA_M2 = math.pi * (ROOT_EXIT_RADIUS_M ** 2)  # 0.01210026 m^2
TIP_EXIT_AREA_M2 = math.pi * (TIP_EXIT_RADIUS_M ** 2)    # 0.06000000 m^2

RADIAL_GROWTH_M = TIP_EXIT_RADIUS_M - ROOT_EXIT_RADIUS_M  # 0.07613739 m (76.14 mm)
SLANT_STROKE_M = RADIAL_GROWTH_M / math.sin(NOZZLE_HALF_ANGLE_RAD)  # 0.2941718 m (294.17 mm)
AXIAL_STROKE_M = RADIAL_GROWTH_M / math.tan(NOZZLE_HALF_ANGLE_RAD)  # 0.2841460 m (284.15 mm)

# Petal Sector Widths (120 degree nominal arc segment per petal)
PETAL_SECTOR_RAD = 2.0 * math.pi / 3.0  # 120.0 deg (2.094395 rad)
PETAL_WIDTH_ROOT_M = PETAL_SECTOR_RAD * ROOT_EXIT_RADIUS_M  # 0.129979 m (130.0 mm)
PETAL_WIDTH_TIP_M = PETAL_SECTOR_RAD * TIP_EXIT_RADIUS_M    # 0.289441 m (289.4 mm)
PETAL_WIDTH_MID_M = 0.5 * (PETAL_WIDTH_ROOT_M + PETAL_WIDTH_TIP_M)  # 0.209710 m (209.71 mm)

# Annular Surface Areas
# Area of conical frustum = pi * (r_tip^2 - r_root^2) / sin(alpha)
TOTAL_ANNULAR_WETTED_AREA_M2 = (
    math.pi * (TIP_EXIT_RADIUS_M ** 2 - ROOT_EXIT_RADIUS_M ** 2) / math.sin(NOZZLE_HALF_ANGLE_RAD)
)  # 0.1850714 m^2
WETTED_AREA_PER_PETAL_M2 = TOTAL_ANNULAR_WETTED_AREA_M2 / 3.0  # 0.0616905 m^2

# Sealing Interface Parameters
NUM_SEAMS = 6  # 2 longitudinal edges per petal * 3 petals
TOTAL_SEAM_LENGTH_M = NUM_SEAMS * SLANT_STROKE_M  # 1.76503 m

# =============================================================================
# 3. KINEMATIC & DRIVETRAIN SPECIFICATIONS
# =============================================================================
BALL_SCREW_LEAD_M = 0.01600000000000  # 16.0 mm/rev precision ground ball screw
BALL_SCREW_EFFICIENCY = 0.850000000000
COMMANDED_AREA_RATE_MAX_M2_S = 0.012000000000  # 0.012 m^2/s

# Slant stroke speed at mid-station:
# dAe/dt = 2 * pi * r_mid * sin(alpha) * v_stroke
R_EXIT_MID_M = 0.5 * (ROOT_EXIT_RADIUS_M + TIP_EXIT_RADIUS_M)  # 0.100129 m
DAE_DS_MID = 2.0 * math.pi * R_EXIT_MID_M * math.sin(NOZZLE_HALF_ANGLE_RAD)  # 0.162828 m^2/m
SLANT_STROKE_SPEED_MAX_M_S = COMMANDED_AREA_RATE_MAX_M2_S / DAE_DS_MID  # 0.073697 m/s (73.70 mm/s)

# Ball screw RPM requirement
BALL_SCREW_SPEED_RPM = (SLANT_STROKE_SPEED_MAX_M_S / BALL_SCREW_LEAD_M) * 60.0  # 276.36 RPM
BALL_SCREW_SPEED_LIMIT_RPM = 300.00  # Rated catalog ceiling
SPEED_MARGIN = BALL_SCREW_SPEED_LIMIT_RPM / BALL_SCREW_SPEED_RPM  # 1.0855 (PASS)

# Drive Kinetics (per petal)
INTEGRATED_NORMAL_FORCE_PER_PETAL_N = (
    0.5 * (P_DIFF_ROOT_CEA_PA + P_DIFF_TIP_AR75_PA) * WETTED_AREA_PER_PETAL_M2
)  # 3562.6 N
PEAK_VEHICLE_ACCELERATION_G = 14.30
PEAK_VEHICLE_ACCEL_M_S2 = PEAK_VEHICLE_ACCELERATION_G * 9.80665  # 140.235 m/s^2

# Realistic Flight Actuator Characteristics
FLIGHT_SERVO_MOTOR_RATED_TORQUE_NM = 0.55  # Rotor torque at 4200 RPM
PLANETARY_GEAR_RATIO = 15.0                # 15:1 ratio
PLANETARY_GEAR_EFFICIENCY = 0.90
FLIGHT_ACTUATOR_USABLE_TORQUE_NM = (
    FLIGHT_SERVO_MOTOR_RATED_TORQUE_NM * PLANETARY_GEAR_RATIO * PLANETARY_GEAR_EFFICIENCY
)  # 7.425 to ~8.0 N*m (nominal 8.0 N*m with 16:1 gearhead)
FLIGHT_ACTUATOR_PEAK_TORQUE_NM = 8.000     # Usable output rating at screw shaft

# Power-off Electromagnetic Holding Brake
POWER_OFF_BRAKE_HOLDING_TORQUE_NM = 1.50   # Rated holding torque (> 0.395 N*m back-drive)
BRAKE_RESPONSE_TIME_MS = 25.0              # 25 ms engagement

# =============================================================================
# 4. COMPREHENSIVE BOTTOM-UP MASS MODEL (24 RECONCILED COMPONENTS)
# =============================================================================
COMPONENTS_24_CATALOG: Dict[str, Dict[str, Any]] = {
    "S-01": {"name": "Sliding Petal Skin Panels", "qty": 3, "material": "Ti-6Al-4V (1.0 mm) / C/SiC Isogrid", "subsystem": "Petal Structure", "optimized_composite": 0.850, "optimistic": 1.745, "nominal": 1.920, "conservative": 2.304, "source": "Analytical Sheet Sizing"},
    "S-02": {"name": "Longitudinal Hat Stiffeners", "qty": 12, "material": "Ti-6Al-4V (1.2 mm) / C/SiC Ribs", "subsystem": "Petal Structure", "optimized_composite": 0.400, "optimistic": 0.880, "nominal": 1.150, "conservative": 1.495, "source": "Section Modulus Sizing"},
    "S-03": {"name": "Petal Forward Drive Lugs", "qty": 3, "material": "Ti-6Al-4V Machined", "subsystem": "Petal Structure", "optimized_composite": 0.090, "optimistic": 0.210, "nominal": 0.270, "conservative": 0.351, "source": "CAD Solid Volume"},
    "S-04": {"name": "Overlap Seam Guide Strips", "qty": 6, "material": "Nitrided Titanium / CMC", "subsystem": "Petal Structure", "optimized_composite": 0.070, "optimistic": 0.180, "nominal": 0.240, "conservative": 0.312, "source": "CAD Wear Strips"},
    "S-05": {"name": "Petal Structural Fasteners", "qty": 48, "material": "Ti-6Al-4V M4/M5 Hardware", "subsystem": "Petal Structure", "optimized_composite": 0.050, "optimistic": 0.120, "nominal": 0.160, "conservative": 0.224, "source": "Fastener Schedule"},
    "G-01": {"name": "Linear Guide Rails", "qty": 6, "material": "Custom Ti-6Al-4V Hollow Track", "subsystem": "Linear Guidance", "optimized_composite": 0.550, "optimistic": 1.050, "nominal": 1.380, "conservative": 1.794, "source": "Rail Extrusion CAD"},
    "G-02": {"name": "Recirculating Roller Blocks", "qty": 12, "material": "Ti Housing + Ceramic Rollers", "subsystem": "Linear Guidance", "optimized_composite": 0.250, "optimistic": 0.480, "nominal": 0.660, "conservative": 0.924, "source": "Supplier Catalog (THK/Schneeberger)"},
    "G-03": {"name": "Anti-Racking Tubular Tie-Ring", "qty": 1, "material": "Ti-6Al-4V (25mm OD x 1.5mm)", "subsystem": "Linear Guidance", "optimized_composite": 0.200, "optimistic": 0.420, "nominal": 0.540, "conservative": 0.702, "source": "Toroidal Ring Sizing"},
    "G-04": {"name": "Rail Mounting Stanchions", "qty": 12, "material": "Machined Titanium / Al-Li", "subsystem": "Linear Guidance", "optimized_composite": 0.140, "optimistic": 0.360, "nominal": 0.480, "conservative": 0.672, "source": "CAD Stanchion Volume"},
    "G-05": {"name": "Rail End-Stops & Bumpers", "qty": 6, "material": "PEEK + Elastomer", "subsystem": "Linear Guidance", "optimized_composite": 0.030, "optimistic": 0.060, "nominal": 0.090, "conservative": 0.135, "source": "Bumper Schedule"},
    "D-01": {"name": "Precision Ball Screws", "qty": 3, "material": "16x16mm C3 Ground (Gun-Drilled Hollow)", "subsystem": "Drivetrain", "optimized_composite": 0.500, "optimistic": 0.780, "nominal": 1.020, "conservative": 1.326, "source": "Supplier Catalog (Steinmeyer/KSS)"},
    "D-02": {"name": "Double Ball Nuts", "qty": 3, "material": "Aerospace Preloaded Nut", "subsystem": "Drivetrain", "optimized_composite": 0.130, "optimistic": 0.270, "nominal": 0.360, "conservative": 0.504, "source": "Supplier Catalog"},
    "D-03": {"name": "Fixed-Free Thrust Bearings", "qty": 6, "material": "Angular Contact Ceramic", "subsystem": "Drivetrain", "optimized_composite": 0.110, "optimistic": 0.180, "nominal": 0.240, "conservative": 0.336, "source": "Duplex Bearing Pairs"},
    "D-04": {"name": "Flexible Couplings", "qty": 3, "material": "Bellows Style Ti-Alloy", "subsystem": "Drivetrain", "optimized_composite": 0.040, "optimistic": 0.090, "nominal": 0.120, "conservative": 0.168, "source": "Bellows Coupling Catalog"},
    "D-05": {"name": "Bearing Housing Cartridges", "qty": 3, "material": "Al-Li 2099 Cartridge", "subsystem": "Drivetrain", "optimized_composite": 0.070, "optimistic": 0.150, "nominal": 0.210, "conservative": 0.294, "source": "Machined Housing CAD"},
    "A-01": {"name": "BLDC Actuator Motors", "qty": 3, "material": "Maxon EC-4pole 30 / Direct Drive", "subsystem": "Actuation & Braking", "optimized_composite": 0.450, "optimistic": 0.660, "nominal": 0.660, "conservative": 0.792, "source": "Maxon Aerospace Spec"},
    "A-02": {"name": "Planetary Gearheads", "qty": 3, "material": "Direct-Drive Interface / GP 32 HP", "subsystem": "Actuation & Braking", "optimized_composite": 0.000, "optimistic": 0.540, "nominal": 0.630, "conservative": 0.819, "source": "Maxon Planetary Spec"},
    "A-03": {"name": "Power-Off Holding Brakes", "qty": 3, "material": "Spring-Set Electromagnetic", "subsystem": "Actuation & Braking", "optimized_composite": 0.150, "optimistic": 0.360, "nominal": 0.450, "conservative": 0.585, "source": "Miniature Brake Catalog"},
    "A-04": {"name": "Actuator Mounts & Hardware", "qty": 3, "material": "Al-Li Machined Brackets", "subsystem": "Actuation & Braking", "optimized_composite": 0.050, "optimistic": 0.180, "nominal": 0.240, "conservative": 0.336, "source": "CAD Mount Schedule"},
    "T-01": {"name": "Carbon-Phenolic Ablative Liners", "qty": 3, "material": "19->12mm Sized Liner (NASA SP-8014) / Refractory C/SiC Matrix", "subsystem": "Thermal Protection & Sealing", "optimized_composite": 0.150, "optimistic": 0.780, "nominal": 1.850, "conservative": 3.660, "source": "NASA SP-8014 & 1D Stefan Sizing"},
    "T-02": {"name": "Aerogel Back-Pad Insulation", "qty": 3, "material": "2.0mm Pyrogel Blanket", "subsystem": "Thermal Protection & Sealing", "optimized_composite": 0.050, "optimistic": 0.078, "nominal": 0.132, "conservative": 0.200, "source": "Pyrogel Areal Density"},
    "T-03": {"name": "Inconel Dynamic Seam Seals", "qty": 6, "material": "Inconel Spring-Energized Multi-Lip C-Ring (Cantilever V-Spring) / CMC", "subsystem": "Thermal Protection & Sealing", "optimized_composite": 0.150, "optimistic": 0.210, "nominal": 0.290, "conservative": 0.406, "source": "Omniseal Multi-Lip Catalog"},
    "T-04": {"name": "Thermal Washers & Retainers", "qty": 24, "material": "Zirconia Isolators", "subsystem": "Thermal Protection & Sealing", "optimized_composite": 0.030, "optimistic": 0.060, "nominal": 0.100, "conservative": 0.160, "source": "ZrO2 Isolation Hardware"},
    "W-01": {"name": "Harnessing, Sensors & Connectors", "qty": 1, "material": "Aerospace MIL-Spec Lightweight", "subsystem": "Avionics & Electrical", "optimized_composite": 0.070, "optimistic": 0.140, "nominal": 0.200, "conservative": 0.300, "source": "MIL-DTL-38999 Harness"}
}

RL10B2_MASTER_BELT_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "A-01": {
        "name": "Master BLDC Actuator Motor (RL10B-2 Single Master)",
        "qty": 1,
        "material": "Maxon EC-4pole 30 / Frameless High-Torque BLDC (1x Master)",
        "optimized_composite": 0.280,
        "optimistic": 0.340,
        "nominal": 0.360,
        "conservative": 0.440,
        "source": "RL10B-2 Master-Motor Spec (Replaces 3x Slave Motors)",
    },
    "A-02": {
        "name": "Master Drive Pulley & Planetary Stage",
        "qty": 1,
        "material": "Ti-6Al-4V Timing Pinion / Master Reducer Stage",
        "optimized_composite": 0.060,
        "optimistic": 0.220,
        "nominal": 0.240,
        "conservative": 0.310,
        "source": "RL10B-2 Single-Master Stage Sizing",
    },
    "A-03": {
        "name": "Master Shaft Power-Off Holding Brake",
        "qty": 1,
        "material": "Spring-Set Electromagnetic Brake (3-Screw Coupled Lock)",
        "optimized_composite": 0.080,
        "optimistic": 0.160,
        "nominal": 0.180,
        "conservative": 0.240,
        "source": "Single Master Shaft Brake (Locks All 3 Ball Screws via Belt)",
    },
    "A-04": {
        "name": "Master Actuator Mount & Tensioner Bracket",
        "qty": 1,
        "material": "Al-Li 2099 Machined Master Bracket",
        "optimized_composite": 0.030,
        "optimistic": 0.080,
        "nominal": 0.100,
        "conservative": 0.140,
        "source": "CAD Single-Mount Schedule",
    },
    "G-03": {
        "name": "Kevlar Synchronous Cogged Belt & 3x Pulleys",
        "qty": 1,
        "material": "Kevlar-Cord Polyurethane HTD Belt + 3x Lightened Ti Pulleys",
        "optimized_composite": 0.160,
        "optimistic": 0.200,
        "nominal": 0.220,
        "conservative": 0.290,
        "source": "RL10B-2 Synchronous Belt & Pulley Heritage",
    },
    "W-01": {
        "name": "Single-Axis Harness, Master Encoder & End-Stops",
        "qty": 1,
        "material": "Aerospace MIL-Spec Single-Drive Harness (MIL-DTL-38999)",
        "optimized_composite": 0.050,
        "optimistic": 0.090,
        "nominal": 0.130,
        "conservative": 0.200,
        "source": "Eliminates 2 Slave Motor & Brake Harnesses",
    },
}

def compute_detailed_bottom_up_mass(
    mode: str = "nominal",
    sync_drive_architecture: str = "distributed_three_motor",
) -> Dict[str, Any]:
    """Calculate exact component-by-component mass for the 24 physically necessary components.

    Distributed 3-motor baseline ('distributed_three_motor'):
    'optimized_composite' - Flight-weight C/SiC isogrid composite: 4.580 kg
    'optimistic'          - Exact table sum: 9.983 kg
    'nominal'             - Exact table sum: 13.392 kg
    'conservative'        - Exact table sum: 18.799 kg

    RL10B-2 Single-Master Synchronous Kevlar Belt ('rl10b2_master_belt'):
    'optimized_composite' - 4.320 kg (-0.260 kg)
    'optimistic'          - 8.773 kg (-1.210 kg)
    'nominal'             - 11.902 kg (-1.490 kg)
    'conservative'        - 16.885 kg (-1.914 kg)
    """
    mode = mode.lower()
    if mode in ("optimized_composite", "optimized_csic", "optimized"):
        mode = "optimized_composite"
    elif mode not in ("optimistic", "nominal", "conservative"):
        mode = "nominal"

    arch = str(sync_drive_architecture).strip().lower()
    if arch in ("rl10b2_master_belt", "rl10b2", "master_belt", "synchronous_belt"):
        arch = "rl10b2_master_belt"
    else:
        arch = "distributed_three_motor"

    components_breakdown = {}
    total_mass = 0.0
    for cid, cinfo in COMPONENTS_24_CATALOG.items():
        if arch == "rl10b2_master_belt" and cid in RL10B2_MASTER_BELT_OVERRIDES:
            ov = RL10B2_MASTER_BELT_OVERRIDES[cid]
            mass_val = float(ov[mode])
            c_name = ov["name"]
            c_qty = ov["qty"]
            c_mat = ov["material"]
            c_src = ov["source"]
        else:
            mass_val = float(cinfo[mode])
            c_name = cinfo["name"]
            c_qty = cinfo["qty"]
            c_mat = cinfo["material"]
            c_src = cinfo["source"]
        total_mass += mass_val
        components_breakdown[cid] = {
            "name": c_name,
            "subsystem": cinfo["subsystem"],
            "qty": c_qty,
            "material": c_mat,
            "mass_kg": mass_val,
            "source": c_src
        }

    total_mass = round(total_mass, 4)

    return {
        "mode": mode,
        "sync_drive_architecture": arch,
        "num_components": len(COMPONENTS_24_CATALOG),
        "total_mechanism_mass_kg": total_mass,
        "total_vehicle_dry_mass_kg": round(CORE_VEHICLE_DRY_MASS_KG + total_mass, 4),
        "components": components_breakdown
    }

# Pre-computed reference masses across tiers & drivetrains
MASS_MODEL_OPTIMISTIC = compute_detailed_bottom_up_mass("optimistic")
MASS_MODEL_NOMINAL = compute_detailed_bottom_up_mass("nominal")
MASS_MODEL_CONSERVATIVE = compute_detailed_bottom_up_mass("conservative")
MASS_MODEL_OPTIMIZED_COMPOSITE = compute_detailed_bottom_up_mass("optimized_composite")
MASS_MODEL_OPTIMIZED_RL10B2 = compute_detailed_bottom_up_mass("optimized_composite", "rl10b2_master_belt")

# Legacy nominal 3-motor catalog reference (preserved for historical V&V parity tests)
AUTHORITATIVE_MECHANISM_MASS_KG = MASS_MODEL_NOMINAL["total_mechanism_mass_kg"]  # 13.392 kg
AUTHORITATIVE_VEHICLE_DRY_MASS_KG = MASS_MODEL_NOMINAL["total_vehicle_dry_mass_kg"]  # 73.392 kg

# Active flight-weight RL10B-2 baseline dry mass (60.0 kg core + 4.320 kg mechanism)
AUTHORITATIVE_FLIGHT_MECHANISM_MASS_KG = MASS_MODEL_OPTIMIZED_RL10B2["total_mechanism_mass_kg"]  # 4.320 kg
AUTHORITATIVE_FLIGHT_DRY_MASS_KG = MASS_MODEL_OPTIMIZED_RL10B2["total_vehicle_dry_mass_kg"]  # 64.320 kg

# Dynamic translating assembly mass properties (Petals + Liners + Carriages + Seals + Nuts)
TRANSLATING_ASSEMBLY_MASS_NOMINAL_KG = 6.476  # kg (translating petal carriage assembly at burnout)
STATIC_MECHANISM_MASS_NOMINAL_KG = 6.260       # kg (rails, actuators, tie-ring, screw shafts)
BALLAST_EQUAL_MASS_KG = AUTHORITATIVE_MECHANISM_MASS_KG  # 13.392 kg static deadweight ballast


def compute_dynamic_cg_and_inertia_evolution(
    stroke_fraction: float = 1.0,
    vehicle_length_m: float = 3.20,
    petal_centroid_station_m: float = 2.548,
    baseline_cg_dry_m: float = 1.700,
    baseline_iyy_dry_kg_m2: float = 168.10,
) -> Dict[str, Any]:
    """Calculate the dynamic CG migration and pitch/yaw moment of inertia change

    as the 3 petals translate along the 15-degree conical guide rails.
    Reconciles the fundamental physical difference between the dynamic adaptive nozzle
    and the static equal-mass ballasted baseline.
    """
    frac = max(0.0, min(1.0, float(stroke_fraction)))
    m_trans = TRANSLATING_ASSEMBLY_MASS_NOMINAL_KG
    m_dry = AUTHORITATIVE_VEHICLE_DRY_MASS_KG
    z_stroke = AXIAL_STROKE_M * frac
    delta_r = RADIAL_GROWTH_M * frac

    # 1. Rearward dry vehicle CG migration
    delta_z_cg_m = (m_trans * z_stroke) / m_dry
    delta_z_cg_mm = delta_z_cg_m * 1000.0
    cg_dry_current_m = baseline_cg_dry_m + delta_z_cg_m

    # 2. Pitch/yaw moment of inertia growth via Steiner's parallel axis theorem:
    # Delta I_yy = m_trans * [ (z_trans - z_cg)^2 - (z_trans_0 - z_cg_0)^2 ] + 0.5 * m_trans * delta_r^2
    r_arm_0 = petal_centroid_station_m - baseline_cg_dry_m  # 0.848 m to petal centroid
    r_arm_current = (petal_centroid_station_m + z_stroke) - cg_dry_current_m

    delta_iyy_axial = m_trans * (r_arm_current**2 - r_arm_0**2)
    delta_iyy_radial = 0.5 * m_trans * (delta_r**2)
    delta_iyy_total = delta_iyy_axial + delta_iyy_radial
    iyy_current_kg_m2 = baseline_iyy_dry_kg_m2 + delta_iyy_total

    return {
        "stroke_fraction": frac,
        "axial_stroke_mm": z_stroke * 1000.0,
        "radial_growth_mm": delta_r * 1000.0,
        "translating_mass_kg": m_trans,
        "vehicle_dry_mass_kg": m_dry,
        "delta_z_cg_mm": round(delta_z_cg_mm, 2),
        "cg_dry_m": round(cg_dry_current_m, 4),
        "delta_iyy_kg_m2": round(delta_iyy_total, 2),
        "iyy_dry_kg_m2": round(iyy_current_kg_m2, 2),
        "equal_mass_static_ballast_kg": BALLAST_EQUAL_MASS_KG,
        "equal_mass_delta_z_cg_mm": 0.0,
        "equal_mass_delta_iyy_kg_m2": 0.0,
    }

# =============================================================================
# 5. CONFIGURATION AUDITOR & VALIDATION HELPER
# =============================================================================
def validate_configuration(params: Dict[str, Any], caller_module: str = "") -> None:
    """Validate that input parameters strictly match the authoritative ARmax = 75.0 config.

    Raises a ValueError if stale AR50 or AR100 values are detected.
    """
    armax = float(params.get("ARmax", params.get("armax", ARMAX_PRIMARY)))

    if abs(armax - 75.0) > 0.01 and abs(armax - 15.125) > 0.01:
        # Check if caller intentionally intended a comparison run
        is_comparison = (
            bool(params.get("allow_comparison_ar", False))
            or bool(params.get("enableDualBellRemediation", False))
            or bool(params.get("enablePneumaticSleeveRemediation", False))
            or bool(params.get("enableLiquidBoosterRemediation", False))
            or bool(params.get("enableEecRemediation", False))
        )
        if not is_comparison:
            raise ValueError(
                f"[{caller_module}] STALE CONFIGURATION DETECTED: ARmax={armax}. "
                f"Authoritative primary mission configuration requires ARmax = 75.0."
            )

    # Detect stale AR100 stroke (0.3768 m) or AR50 stroke (0.1962 m)
    stroke = params.get("stroke_m", params.get("slantStrokeM"))
    if stroke is not None:
        stroke_val = float(stroke)
        if (abs(stroke_val - 0.3768) < 0.005 or abs(stroke_val - 0.1962) < 0.005) and not params.get("allow_comparison_ar", False):
            raise ValueError(
                f"[{caller_module}] STALE STROKE DETECTED: stroke={stroke_val} m. "
                f"Authoritative ARmax = 75.0 stroke must be 0.29417 m."
            )

