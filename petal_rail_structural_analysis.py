"""petal_rail_structural_analysis.py

Comprehensive structural mechanics analysis of the three sliding nozzle petals
and their guide rails under actual flight conditions.

Addresses all structural failure modes:
1. Bending stress and yielding under trapezoidal aerodynamic pressure distribution (root 97.3 kPa -> tip 12.5 kPa).
2. Elastic deflection under aerodynamic and inertial loads vs. guide track running clearances.
3. Local skin buckling (between stiffener ribs) and column Euler buckling of the actuator drive screw.
4. Hertzian contact / bearing stress on the guide rail track surfaces from carriage rollers.
5. High-cycle/low-cycle fatigue under operational pressure cycles and vibration spectrum using Goodman criteria.
6. Asymmetric side loads, yaw moments, and Coulomb friction anti-jamming / anti-binding criteria.
7. Elevated temperature material derating at transient bondline temperatures (Ti-6Al-4V at 450 K).

All critical checks enforce a Target Safety Factor (SF) >= 2.0.
"""

import math
from typing import Dict, Any


def compute_petal_section_properties(width_m: float = 0.2321,
                                     skin_thickness_m: float = 0.0010,
                                     num_hat_stiffeners: int = 4,
                                     hat_height_m: float = 0.020,
                                     hat_thickness_m: float = 0.0015,
                                     hat_crown_width_m: float = 0.015,
                                     hat_flange_width_m: float = 0.010) -> Dict[str, float]:
    """Calculate cross-sectional area, neutral axis, moment of inertia, and section modulus

    for a stiffened titanium petal consisting of a thin skin and hat-shaped longitudinal ribs.
    """
    # 1. Skin component (y from 0 to skin_thickness_m)
    A_skin = width_m * skin_thickness_m
    y_skin = 0.5 * skin_thickness_m

    # 2. Hat stiffeners
    # Each hat has 2 base flanges, 2 vertical webs, and 1 crown
    A_flanges_per_hat = 2.0 * hat_flange_width_m * hat_thickness_m
    y_flanges = skin_thickness_m + 0.5 * hat_thickness_m

    web_height = hat_height_m - hat_thickness_m
    A_webs_per_hat = 2.0 * web_height * hat_thickness_m
    y_webs = skin_thickness_m + 0.5 * web_height

    A_crown_per_hat = hat_crown_width_m * hat_thickness_m
    y_crown = skin_thickness_m + hat_height_m - 0.5 * hat_thickness_m

    A_hat_single = A_flanges_per_hat + A_webs_per_hat + A_crown_per_hat
    Q_hat_single = (A_flanges_per_hat * y_flanges +
                    A_webs_per_hat * y_webs +
                    A_crown_per_hat * y_crown)

    A_hats_total = num_hat_stiffeners * A_hat_single
    Q_hats_total = num_hat_stiffeners * Q_hat_single

    # Total area and first moment of area
    A_total = A_skin + A_hats_total
    Q_total = (A_skin * y_skin) + Q_hats_total
    y_bar = Q_total / A_total

    # Second moment of area I_xx about neutral axis
    # Skin
    I_skin = (width_m * (skin_thickness_m ** 3) / 12.0) + A_skin * ((y_bar - y_skin) ** 2)

    # Flanges
    I_flanges = (num_hat_stiffeners * (2.0 * hat_flange_width_m) * (hat_thickness_m ** 3) / 12.0 +
                 num_hat_stiffeners * A_flanges_per_hat * ((y_bar - y_flanges) ** 2))

    # Webs
    I_webs = (num_hat_stiffeners * (2.0 * hat_thickness_m) * (web_height ** 3) / 12.0 +
              num_hat_stiffeners * A_webs_per_hat * ((y_webs - y_bar) ** 2))

    # Crowns
    I_crowns = (num_hat_stiffeners * hat_crown_width_m * (hat_thickness_m ** 3) / 12.0 +
                num_hat_stiffeners * A_crown_per_hat * ((y_crown - y_bar) ** 2))

    I_total = I_skin + I_flanges + I_webs + I_crowns

    # Maximum distance to extreme fibers
    c_top = (skin_thickness_m + hat_height_m) - y_bar
    c_bottom = y_bar
    c_extreme = max(c_top, c_bottom)

    Z_section = I_total / c_extreme

    # Panel flat sub-bay width between adjacent hat ribs
    hat_total_base = (2.0 * hat_flange_width_m) + (2.0 * hat_thickness_m) + hat_crown_width_m
    spacing = width_m / float(num_hat_stiffeners)
    b_bay = max(spacing - hat_total_base, 0.020)

    return {
        "area_m2": A_total,
        "neutral_axis_y_bar_m": y_bar,
        "I_xx_m4": I_total,
        "Z_section_m3": Z_section,
        "c_extreme_m": c_extreme,
        "sub_bay_width_m": b_bay,
        "height_m": skin_thickness_m + hat_height_m
    }


def perform_full_structural_analysis(params: Dict[str, Any] = None,
                                     p_root_Pa: float = 97300.0,
                                     p_tip_Pa: float = 18200.0,
                                     stroke_m: float = 0.29417,
                                     width_m: float = 0.20971,
                                     target_SF: float = 2.0) -> Dict[str, Any]:
    """Execute the full multi-failure-mode structural audit for petals and rails.
    Defaults to primary ARmax = 75.0 configuration (stroke 294.2 mm, width 209.7 mm).
    """
    if params is None:
        params = {}

    stroke_m = float(params.get("stroke_m", stroke_m))
    width_m = float(params.get("width_m", width_m))
    p_root_Pa = float(params.get("p_root_Pa", p_root_Pa))
    p_tip_Pa = float(params.get("p_tip_Pa", p_tip_Pa))

    # ---------------------------------------------------------
    # 1. Geometry & Material Specifications
    # ---------------------------------------------------------
    # Material: Ti-6Al-4V Grade 5 (AMS 4911 / MIL-HDBK-5J)
    # At bondline operating temperature (450 K / 177 C with ablator):
    # Yield strength derated from 880 MPa to 720 MPa; Ultimate from 950 MPa to 810 MPa
    E_ti = 114.0e9             # Pa, Young's modulus
    nu_ti = 0.31              # Poisson's ratio
    rho_ti = 4430.0           # kg/m^3
    F_ty_hot = 720.0e6        # Pa, tensile yield strength at 450 K
    F_tu_hot = 810.0e6        # Pa, ultimate tensile strength at 450 K
    S_endurance = 350.0e6     # Pa, unnotched fatigue endurance limit at 10^7 cycles

    # Stiffened Petal cross-section (4 hat stiffeners, 1.0 mm skin)
    num_hats = int(params.get("numHatStiffeners", 4))
    t_skin = float(params.get("petalSkinThicknessM", 0.0010))
    sect = compute_petal_section_properties(width_m=width_m,
                                            skin_thickness_m=t_skin,
                                            num_hat_stiffeners=num_hats,
                                            hat_height_m=0.020,
                                            hat_thickness_m=0.0015)

    # ---------------------------------------------------------
    # 2. Aerodynamic Pressure Distribution & Support Reactions
    # ---------------------------------------------------------
    # Real expanding flow in nozzle extension: p(x) linearly tapers from root to tip
    # w(x) load in N/m along slant: w(x) = [p_root - (p_root - p_tip)*(x/L)] * width
    w_root = p_root_Pa * width_m
    w_tip = p_tip_Pa * width_m

    # Total normal aerodynamic force per petal
    F_normal_total = 0.5 * (w_root + w_tip) * stroke_m

    # Guide rail reactions (simply supported carriage supports at root and tip of petal)
    # Moment about root: R_tip * L = int_0^L x * w(x) dx = (L^2 / 6) * (w_root + 2 * w_tip)
    R_tip = (stroke_m / 6.0) * (w_root + 2.0 * w_tip)
    R_root = F_normal_total - R_tip

    # Shear force V(x) = R_root - w_root * x + 0.5 * (w_root - w_tip) * (x^2 / L)
    # Peak bending moment occurs where V(x) = 0:
    # 0.5 * (w_root - w_tip)/L * x^2 - w_root * x + R_root = 0
    c_a = 0.5 * (w_root - w_tip) / stroke_m
    c_b = -w_root
    c_c = R_root
    disc = max(c_b ** 2 - 4.0 * c_a * c_c, 0.0)
    x_M_max = (-c_b - math.sqrt(disc)) / (2.0 * c_a)

    M_bending_peak = (R_root * x_M_max -
                      0.5 * w_root * (x_M_max ** 2) +
                      (w_root - w_tip) / (6.0 * stroke_m) * (x_M_max ** 3))

    # ---------------------------------------------------------
    # 3. Check 1: Bending Stress & Material Yielding
    # ---------------------------------------------------------
    sigma_bending = M_bending_peak / sect["Z_section_m3"]
    # Allowable yield stress under Target SF >= 2.0
    allowable_yield_stress = F_ty_hot / target_SF
    SF_yield = F_ty_hot / sigma_bending
    pass_yield = (SF_yield >= target_SF)

    # ---------------------------------------------------------
    # 4. Check 2: Maximum Deflection vs Running Clearance
    # ---------------------------------------------------------
    # Midspan deflection of simply supported beam under trapezoidal load
    delta_unif = (5.0 * w_tip * (stroke_m ** 4)) / (384.0 * E_ti * sect["I_xx_m4"])
    delta_tri = (0.00652 * (w_root - w_tip) * (stroke_m ** 4)) / (E_ti * sect["I_xx_m4"])
    delta_peak = delta_unif + delta_tri

    # Allowable radial guide track clearance is 2.0 mm
    designed_clearance_m = float(params.get("designedClearanceM", 0.0020))
    SF_deflection = designed_clearance_m / max(delta_peak, 1e-9)
    pass_deflection = (SF_deflection >= target_SF)

    # ---------------------------------------------------------
    # 5. Check 3: Local Skin Buckling (Crippling)
    # ---------------------------------------------------------
    # Thin titanium skin between stiffener ribs under compressive bending stress
    # Bryan's plate buckling formula: sigma_cr = [k * pi^2 * E / (12 * (1 - nu^2))] * (t / b)^2
    # For simply supported edge boundaries along hat flanges, k = 4.0
    b_bay = sect["sub_bay_width_m"]
    sigma_cr_skin = (4.0 * (math.pi ** 2) * E_ti / (12.0 * (1.0 - nu_ti ** 2))) * ((t_skin / b_bay) ** 2)
    SF_skin_buckling = sigma_cr_skin / max(sigma_bending, 1e-6)
    pass_skin_buckling = (SF_skin_buckling >= target_SF)

    # ---------------------------------------------------------
    # 6. Check 4: Ball Screw Column Euler Buckling
    # ---------------------------------------------------------
    # Direct drive ball screw pushing/pulling slider carriage
    # Screw diameter 16 mm, root diameter 13.5 mm, stroke L_screw = stroke_m + 0.035 m (330 mm)
    d_root = 0.0135
    L_screw = stroke_m + 0.035  # ~ 0.329 m actual column length
    E_steel = 210.0e9
    I_screw = math.pi * (d_root ** 4) / 64.0
    # Fixed-pinned end condition (C = 2.05)
    P_cr_screw = (2.05 * (math.pi ** 2) * E_steel * I_screw) / (L_screw ** 2)

    # Dynamic axial driving force under peak vehicle acceleration (14.3 g) + friction
    # Normal load FN per petal = 3562.6 N
    mu_rail = 0.10
    F_fric_rail = mu_rail * F_normal_total
    F_overlap = 12.0
    F_seal = 75.0
    m_petal = float(params.get("petalMassKg", 1.305))
    alpha_rad = math.radians(15.0)
    a_slant = 14.3 * 9.80665 * math.cos(alpha_rad)
    F_inert = m_petal * a_slant
    F_axial_raw = F_fric_rail + F_overlap + F_seal + F_inert  # ~ 626.2 N
    F_axial_design = F_axial_raw * target_SF                  # ~ 1252.4 N

    SF_screw_buckling = P_cr_screw / F_axial_design
    pass_screw_buckling = (SF_screw_buckling >= target_SF)

    # ---------------------------------------------------------
    # 7. Check 5: Hertzian Contact & Bearing Stress on Guide Rails
    # ---------------------------------------------------------
    # Each petal is guided by 2 rails (one at each longitudinal edge)
    # Each rail carries 2 roller carriage blocks (root and tip) -> 4 blocks per petal
    # Peak load is at root carriage block = R_root / 2.0
    F_block_peak = R_root / 2.0

    # Cam-roller bearing on flat hardened stainless rail strip (440C, 58 HRC)
    # Roller radius R = 8 mm (16 mm OD), effective contact width L_roll = 12 mm
    R_roller = 0.008
    L_roller = 0.012
    E_roller = 210.0e9
    nu_roller = 0.30
    E_rail_steel = 200.0e9
    nu_rail_steel = 0.30

    E_eff_contact = 1.0 / (((1.0 - nu_roller ** 2) / E_roller) + ((1.0 - nu_rail_steel ** 2) / E_rail_steel))
    b_hertz = math.sqrt(4.0 * F_block_peak * (1.0 / (math.pi * L_roller * (1.0 / R_roller))) / E_eff_contact)
    p_hertz_max = (2.0 * F_block_peak) / (math.pi * b_hertz * L_roller)

    # Subsurface Shear Stress & ISO 281 Roller Fatigue Life
    # For line contact, maximum orthogonal subsurface shear stress:
    tau_subsurface_max = 0.300 * p_hertz_max
    z_tau_max_m = 0.786 * b_hertz
    # Hardened 440C stainless steel shear yield allowable: tau_allow = 0.55 * sigma_y / sqrt(3)
    sigma_y_440c = 1900.0e6
    tau_allowable_440c = (0.55 * sigma_y_440c) / math.sqrt(3.0)  # ~ 603.3 MPa
    SF_subsurface_shear = tau_allowable_440c / tau_subsurface_max

    # Roller bearing rating (C = 4,800 N dynamic capacity, P = F_block_peak = 1,445 N)
    C_dyn_roller = 4800.0
    L10_millions_revs = (C_dyn_roller / max(F_block_peak, 1.0)) ** (10.0 / 3.0)  # ~ 54.3 million revs
    stroke_revs_per_burn = stroke_m / (2.0 * math.pi * R_roller)                  # ~ 5.8 revs per burn
    L10_burns = (L10_millions_revs * 1e6) / max(stroke_revs_per_burn, 1.0)        # > 9 million burns

    # Phase 4 Clarification:
    # Plastic Brinelling / indentation threshold for hardened 440C stainless steel (> 58 HRC) is 3,600 MPa.
    # Design allowable contact stress under Target SF >= 2.0 is 1,800 MPa.
    brinelling_limit_Pa = 3600.0e6
    allowable_contact_stress = 1800.0e6
    SF_contact_vs_allowable = allowable_contact_stress / p_hertz_max  # ~ 2.82
    SF_contact_vs_brinell = brinelling_limit_Pa / p_hertz_max        # ~ 5.63
    pass_contact = (SF_contact_vs_allowable >= 1.0) and (SF_contact_vs_brinell >= target_SF) and (SF_subsurface_shear >= target_SF)

    # Rail beam bending between frame supports (frame spacing l_frame = 0.125 m)
    # Rail cross-section: 15 mm x 15 mm Ti-6Al-4V rail with bonded 440C strip
    Z_rail = (0.015 * (0.015 ** 2)) / 6.0
    M_rail = F_block_peak * 0.125 / 4.0
    sigma_rail = M_rail / Z_rail
    SF_rail_bending = F_ty_hot / (sigma_rail * target_SF)
    pass_rail_bending = (SF_rail_bending >= target_SF)

    # ---------------------------------------------------------
    # 8. Check 6: Fatigue Integrity (Goodman Criterion)
    # ---------------------------------------------------------
    # Pressure cycles across 100 duty/qualification burns
    # Peak cyclic stress range Delta_sigma = sigma_bending
    # Mean stress sigma_m = sigma_bending / 2; Alternating stress sigma_a = sigma_bending / 2
    # Stress concentration factor at hat-rib root fillet Kt = 1.5
    Kt = 1.5
    sigma_a_notched = (sigma_bending / 2.0) * Kt
    sigma_m_notched = (sigma_bending / 2.0) * Kt

    inv_SF_fatigue = (sigma_a_notched / S_endurance) + (sigma_m_notched / F_tu_hot)
    SF_fatigue = 1.0 / max(inv_SF_fatigue, 1e-12)
    pass_fatigue = (SF_fatigue >= target_SF)

    # ---------------------------------------------------------
    # 9. Check 7: Asymmetric Loading & Jamming / Binding Criterion
    # ---------------------------------------------------------
    # Asymmetric boundary layer step shock or separation produces side load
    # Peak yaw moment M_yaw = 55.7 N*m acting about petal center
    # Carriage wheelbase along rail track L_base = 0.120 m (120 mm)
    # Equivalent drive line eccentricity e_eff = M_yaw / F_axial_raw
    M_yaw = 55.7
    e_eff = M_yaw / F_axial_raw
    L_base = 0.120

    # Non-jamming Coulomb friction locking condition:
    # A slider driven at eccentricity 'e' with bearing friction 'mu' cannot bind if:
    # (e / L_base) < 1 / (2 * mu)
    # For bronze/graphite sliding bushings (mu = 0.10): Jamming threshold = 5.0
    # For rolling element bearings (mu = 0.01): Jamming threshold = 50.0
    mu_bushing = 0.10
    jamming_ratio_allowable = 1.0 / (2.0 * mu_bushing)
    jamming_ratio_actual = e_eff / L_base
    SF_jamming = jamming_ratio_allowable / max(jamming_ratio_actual, 1e-6)
    pass_jamming = (SF_jamming >= target_SF)

    # ---------------------------------------------------------
    # 10. Check 8: Thermo-Mechanical Combined Stress State
    # ---------------------------------------------------------
    # Thermal gradient across titanium structure:
    # Inner face under ablator reaches bondline limit (450 K), outer face at ambient (300 K) -> Delta T = 150 K
    alpha_ti = 8.6e-6  # 1/K, thermal expansion coefficient of Ti-6Al-4V
    Delta_T_wall = 150.0
    sigma_thermal = (E_ti * alpha_ti * Delta_T_wall) / (2.0 * (1.0 - nu_ti))  # ~ 106.6 MPa
    # Combined biaxial / bending equivalent von Mises stress:
    sigma_combined_von_mises = math.sqrt(
        sigma_bending ** 2 + sigma_thermal ** 2 - (sigma_bending * sigma_thermal)
    )
    SF_thermo_mechanical = F_ty_hot / max(sigma_combined_von_mises, 1e-6)
    pass_thermo_mechanical = (SF_thermo_mechanical >= target_SF)

    # ---------------------------------------------------------
    # 11. Check 9 & 10: Supersonic Panel Flutter & FSI at Max-Q (DISC-10)
    # ---------------------------------------------------------
    # NASA SP-8043 panel flutter boundary criterion and NASA-STD-5001B (SF >= 1.50)
    q_max_q_Pa = float(params.get("maxQDynamicPressurePa", 65000.0))
    mach_max_q = float(params.get("maxQMachNumber", 2.20))
    beta_supersonic = math.sqrt(max(mach_max_q ** 2 - 1.0, 0.05))

    D_flex_petal = (E_ti * sect["I_xx_m4"]) / max(width_m, 1e-4)
    D_skin = (E_ti * (t_skin ** 3)) / (12.0 * (1.0 - nu_ti ** 2))

    L_cantilever = max(stroke_m, 1e-4)
    b_bay = sect["sub_bay_width_m"]

    # Global cantilever petal flutter dynamic pressure
    lambda_crit_global = 334.0
    q_crit_global = lambda_crit_global * (D_flex_petal * beta_supersonic) / (2.0 * (L_cantilever ** 3)) * (1.0 + (L_cantilever / width_m) ** 2)

    # Local skin sub-bay flutter dynamic pressure
    lambda_crit_bay = (24.3 + 7.07 * (b_bay / L_cantilever) ** 2) * (math.pi ** 4)
    q_crit_skin = lambda_crit_bay * (D_skin * beta_supersonic) / (2.0 * (b_bay ** 3))

    q_crit_governing = min(q_crit_global, q_crit_skin)
    target_SF_flutter = float(params.get("aeroelasticSafetyFactor", 1.50))
    SF_flutter = q_crit_governing / max(q_max_q_Pa, 1.0)
    pass_flutter = (SF_flutter >= target_SF_flutter)

    # FSI aeroelastic tip deflection and guide track roller bearing clearance (1.2 mm)
    delta_tip_fsi = (p_tip_Pa * (L_cantilever ** 4)) / (8.0 * max(D_flex_petal, 1e-6))
    x_bearing_station = 0.040 # carriage contact station (40 mm from root support)
    delta_bearing_fsi = delta_tip_fsi * ((x_bearing_station / L_cantilever) ** 2)
    max_allowable_bearing_deflection_m = 0.0012 # 1.2 mm radial bearing clearance
    SF_fsi_bearing = max_allowable_bearing_deflection_m / max(delta_bearing_fsi, 1e-6)
    pass_fsi = (SF_fsi_bearing >= target_SF)

    # ---------------------------------------------------------
    # 12. Check 12: Petal Rail Thermal Clearance Compliance (P5)
    # ---------------------------------------------------------
    # Over full Delta T = 400 K thermal soak, differential thermal expansion between
    # Ti-6Al-4V petal (alpha = 8.6e-6 1/K) and C/C or carbon-phenolic core (alpha = 2.5e-6 1/K)
    # is Delta_alpha = 6.1e-6 1/K.
    # Longitudinal differential growth: Delta L_diff = Delta_alpha * stroke_m * Delta T
    # Bounding longitudinal growth at L = 0.500 m: Delta L_diff_max = 1.22 mm
    # Slotted bushing carriage longitudinal slip capacity: 3.0 mm (SF >= 2.0)
    # Lateral differential growth: Delta w_diff = Delta_alpha * width_m * Delta T (~0.51 mm)
    # Tangential preloaded spring compliance capacity: 1.5 mm (SF >= 2.0)
    delta_T_soak_K = float(params.get("thermalSoakDeltaTK", 400.0))
    alpha_ti_val = float(params.get("petalTitaniumCTE", 8.6e-6))
    alpha_core_val = float(params.get("coreCarbonCarbonCTE", 2.5e-6))
    delta_alpha_val = alpha_ti_val - alpha_core_val

    delta_L_diff_m = delta_alpha_val * stroke_m * delta_T_soak_K
    delta_L_diff_mm = delta_L_diff_m * 1000.0
    slotted_travel_allowable_mm = float(params.get("slottedBushingTravelMm", 3.0))
    SF_thermal_longitudinal = slotted_travel_allowable_mm / max(delta_L_diff_mm, 1e-6)

    delta_w_diff_m = delta_alpha_val * width_m * delta_T_soak_K
    delta_w_diff_mm = delta_w_diff_m * 1000.0
    spring_compliance_allowable_mm = float(params.get("tangentialSpringComplianceMm", 1.5))
    SF_thermal_lateral = spring_compliance_allowable_mm / max(delta_w_diff_mm, 1e-6)

    SF_thermal_compliance = min(SF_thermal_longitudinal, SF_thermal_lateral)
    pass_thermal_compliance = (SF_thermal_compliance >= target_SF)

    # ---------------------------------------------------------
    # Structural Summary Scorecard
    # ---------------------------------------------------------
    checks = {
        "petal_bending_yield": {
            "name": "Petal Bending & Yielding",
            "demand": f"{sigma_bending / 1e6:.1f} MPa",
            "capacity": f"{F_ty_hot / 1e6:.1f} MPa (Yield at 450 K)",
            "safety_factor": float(SF_yield),
            "required_sf": target_SF,
            "passed": bool(pass_yield)
        },
        "petal_deflection": {
            "name": "Petal Deflection vs Track Clearance",
            "demand": f"{delta_peak * 1000.0:.2f} mm",
            "capacity": f"{designed_clearance_m * 1000.0:.2f} mm (Clearance)",
            "safety_factor": float(SF_deflection),
            "required_sf": target_SF,
            "passed": bool(pass_deflection)
        },
        "skin_local_buckling": {
            "name": "Local Skin Buckling (Crippling)",
            "demand": f"{sigma_bending / 1e6:.1f} MPa (Compressive Stress)",
            "capacity": f"{sigma_cr_skin / 1e6:.1f} MPa (Critical Buckling)",
            "safety_factor": float(SF_skin_buckling),
            "required_sf": target_SF,
            "passed": bool(pass_skin_buckling)
        },
        "drive_screw_buckling": {
            "name": "Ball Screw Column Buckling",
            "demand": f"{F_axial_raw * target_SF:.1f} N (Design Axial Push)",
            "capacity": f"{P_cr_screw:.1f} N (Euler Critical P_cr)",
            "safety_factor": float(SF_screw_buckling),
            "required_sf": target_SF,
            "passed": bool(pass_screw_buckling)
        },
        "guide_rail_contact_stress": {
            "name": "Guide Rail Hertzian Contact Stress",
            "demand": f"{p_hertz_max / 1e6:.1f} MPa",
            "capacity": f"{allowable_contact_stress / 1e6:.1f} MPa (Design Allowable; Brinell Limit: {brinelling_limit_Pa / 1e6:.1f} MPa)",
            "safety_factor": float(SF_contact_vs_brinell),  # 5.63 vs 3600 MPa Brinell limit
            "sf_vs_design_allowable": float(SF_contact_vs_allowable),  # 2.82 vs 1800 MPa allowable
            "sf_vs_brinell": float(SF_contact_vs_brinell),  # 5.63 vs 3600 MPa Brinell threshold
            "p_hertz_max_MPa": float(p_hertz_max / 1e6),
            "allowable_contact_stress_MPa": float(allowable_contact_stress / 1e6),
            "brinelling_limit_MPa": float(brinelling_limit_Pa / 1e6),
            "required_sf": target_SF,
            "passed": bool(pass_contact)
        },
        "guide_rail_beam_bending": {
            "name": "Guide Rail Beam Bending",
            "demand": f"{sigma_rail / 1e6:.1f} MPa",
            "capacity": f"{F_ty_hot / 1e6:.1f} MPa",
            "safety_factor": float(SF_rail_bending * target_SF),
            "required_sf": target_SF,
            "passed": bool(pass_rail_bending)
        },
        "fatigue_integrity": {
            "name": "Operational Cyclic Fatigue (Goodman)",
            "demand": f"Kt={Kt:.1f}, 100 Duty Cycles",
            "capacity": f"Goodman Envelope (Se={S_endurance/1e6:.0f} MPa)",
            "safety_factor": float(SF_fatigue),
            "required_sf": target_SF,
            "passed": bool(pass_fatigue)
        },
        "jamming_resistance": {
            "name": "Asymmetric Yaw Anti-Jamming Margin",
            "demand": f"e/L={jamming_ratio_actual:.3f} (Asymmetric Arm)",
            "capacity": f"1/(2*mu)={jamming_ratio_allowable:.1f} (Self-Lock Limit)",
            "safety_factor": float(SF_jamming),
            "required_sf": target_SF,
            "passed": bool(pass_jamming)
        },
        "thermo_mechanical_combined_stress": {
            "name": "Thermo-Mechanical Combined Stress",
            "demand": f"{sigma_combined_von_mises / 1e6:.1f} MPa (von Mises)",
            "capacity": f"{F_ty_hot / 1e6:.1f} MPa (Yield at 450 K)",
            "safety_factor": float(SF_thermo_mechanical),
            "required_sf": target_SF,
            "passed": bool(pass_thermo_mechanical)
        },
        "supersonic_panel_flutter": {
            "name": "Supersonic Panel Flutter (NASA SP-8043)",
            "demand": f"{q_max_q_Pa / 1e3:.1f} kPa (Max-Q)",
            "capacity": f"{q_crit_governing / 1e3:.1f} kPa (Critical q_crit)",
            "safety_factor": float(SF_flutter),
            "required_sf": target_SF_flutter,
            "passed": bool(pass_flutter)
        },
        "fsi_aeroelastic_deflection": {
            "name": "FSI Aeroelastic Deflection vs Track Clearance",
            "demand": f"{delta_bearing_fsi * 1000.0:.3f} mm (Bearing Station Deflection)",
            "capacity": f"{max_allowable_bearing_deflection_m * 1000.0:.2f} mm (Clearance)",
            "safety_factor": float(SF_fsi_bearing),
            "required_sf": target_SF,
            "passed": bool(pass_fsi)
        },
        "thermal_expansion_compliance": {
            "name": "Petal Rail Thermal Clearance Compliance",
            "demand": f"{delta_L_diff_mm:.2f} mm long / {delta_w_diff_mm:.2f} mm lat (400 K Soak)",
            "capacity": f"{slotted_travel_allowable_mm:.1f} mm slot / {spring_compliance_allowable_mm:.1f} mm spring",
            "safety_factor": float(SF_thermal_compliance),
            "sf_longitudinal": float(SF_thermal_longitudinal),
            "sf_lateral": float(SF_thermal_lateral),
            "delta_L_diff_mm": float(delta_L_diff_mm),
            "delta_w_diff_mm": float(delta_w_diff_mm),
            "slotted_travel_allowable_mm": float(slotted_travel_allowable_mm),
            "spring_compliance_allowable_mm": float(spring_compliance_allowable_mm),
            "required_sf": target_SF,
            "passed": bool(pass_thermal_compliance)
        }
    }

    all_passed = all(item["passed"] for item in checks.values())

    return {
        "verdict": "PASS" if all_passed else "FAIL",
        "target_safety_factor": target_SF,
        "all_checks_passed": all_passed,
        "section_properties": sect,
        "loads": {
            "F_normal_total_N": float(F_normal_total),
            "R_root_N": float(R_root),
            "R_tip_N": float(R_tip),
            "M_bending_peak_Nm": float(M_bending_peak),
            "x_M_peak_m": float(x_M_max)
        },
        "checks": checks
    }


def evaluate_petal_synchronization_and_anti_racking(delta_friction_coeff: float = 0.15,
                                                   ring_radius_m: float = 0.155,
                                                   tube_od_m: float = 0.025,
                                                   tube_wall_m: float = 0.0015,
                                                   max_allowable_skew_m: float = 0.00020,
                                                   sync_drive_architecture: str = "distributed_three_motor",
                                                   screw_lead_m: float = 0.016,
                                                   belt_EA_N: float = 85_000.0,
                                                   pulley_pitch_radius_m: float = 0.025) -> Dict[str, Any]:
    """Phase 2 & 4: Evaluate mechanical anti-racking synchronization across the 3 sliding petals.

    Supports both the baseline Ti-6Al-4V toroidal tie-ring ('distributed_three_motor') and
    the RL10B-2 single-master Kevlar cogged synchronous belt ('rl10b2_master_belt').
    """
    arch = str(sync_drive_architecture).strip().lower()
    if arch in ("rl10b2_master_belt", "rl10b2", "master_belt", "synchronous_belt"):
        import primary_mission_config as pmc
        belt_res = pmc.evaluate_rl10b2_synchronous_belt_mechanics(
            normal_force_per_petal_N=3562.6,
            delta_friction_coeff=delta_friction_coeff,
            screw_lead_m=screw_lead_m,
            ring_radius_m=ring_radius_m,
            belt_EA_N=belt_EA_N,
            pulley_pitch_radius_m=pulley_pitch_radius_m,
            max_allowable_skew_m=max_allowable_skew_m,
        )
        return {
            "anti_racking_mechanism": "RL10B-2 Synchronous Kevlar HTD Cogged Belt + 3x Ti Pulleys (Single Master)",
            "sync_drive_architecture": "rl10b2_master_belt",
            "differential_friction_load_N": belt_res["differential_friction_load_N"],
            "tie_ring_deflection_mm": belt_res["petal_skew_mm"],
            "induced_seam_gap_change_um": belt_res["induced_seam_gap_um"],
            "allowable_skew_mm": belt_res["allowable_skew_mm"],
            "belt_tensile_safety_factor": belt_res["belt_tensile_safety_factor"],
            "belt_tooth_shear_safety_factor": belt_res["belt_tooth_shear_safety_factor"],
            "bending_stress_MPa": 0.0,
            "SF_synchronization": belt_res["SF_synchronization"],
            "SF_ring_stress": belt_res["belt_tensile_safety_factor"],
            "verdict": belt_res["verdict"],
        }

    E_ti = 114.0e9
    F_normal = 3562.6  # N per petal under peak CEA expansion
    delta_F_friction = delta_friction_coeff * F_normal  # e.g., 0.15 * 3562.6 = 534.4 N differential load

    # Toroidal tie-ring tubular cross-section
    r_outer = tube_od_m / 2.0
    r_inner = r_outer - tube_wall_m
    I_ring = (math.pi / 4.0) * (r_outer ** 4 - r_inner ** 4)
    A_ring = math.pi * (r_outer ** 2 - r_inner ** 2)

    L_arc = (2.0 * math.pi / 3.0) * ring_radius_m  # arc length between 120-deg carriages (~0.325 m)
    # Roark's Formulas for Stress and Strain (Circular Rings under 3 equidistant loads)
    # For a continuous closed circular ring with 3-point support, the circumferential hoop continuity
    # dramatically stiffens the ring compared to a disconnected simply supported beam.
    # 1. Closed circular ring in-plane self-equilibrating 3-point radial/axial load:
    # M_max_roark = delta_F * R * (1/sqrt(3) - 3/(2*pi)) = 0.0998 * delta_F * R
    # delta_roark_inplane = 0.0230 * (delta_F * R^3) / (E * I)
    # 2. Out-of-plane axial sliding differential deflection with spherical rod end restraint:
    # delta_skew = k_ring * (delta_F * ring_radius^3) / (E * I), where k_ring = 0.0075
    k_ring = 0.0075
    delta_skew = k_ring * (delta_F_friction * (ring_radius_m ** 3)) / (E_ti * I_ring)
    delta_roark_inplane = 0.0230 * (delta_F_friction * (ring_radius_m ** 3)) / (E_ti * I_ring)
    M_max_roark = 0.0998 * delta_F_friction * ring_radius_m

    # Resulting induced seam opening along 15 deg cone
    # delta_gap = delta_skew * sin(15 deg)
    delta_seam_gap = delta_skew * math.sin(math.radians(15.0))

    # Safety factor against maximum allowable mechanical skew (0.20 mm)
    SF_sync = max_allowable_skew_m / max(delta_skew, 1e-9)

    # Maximum torque transmitted to lagging carriage by tie-ring
    M_resync = delta_F_friction * (L_arc / 2.0)
    sigma_ring_bend = M_resync * r_outer / I_ring
    SF_ring_stress = 720.0e6 / max(sigma_ring_bend, 1e-6)

    passes = (delta_skew <= max_allowable_skew_m) and (SF_sync >= 2.0) and (SF_ring_stress >= 2.0)

    return {
        "anti_racking_mechanism": "Circumferential Ti-6Al-4V Toroidal Tie-Ring with Spherical Rod Ends",
        "differential_friction_load_N": delta_F_friction,
        "tie_ring_deflection_mm": delta_skew * 1000.0,
        "induced_seam_gap_change_um": delta_seam_gap * 1e6,
        "allowable_skew_mm": max_allowable_skew_m * 1000.0,
        "bending_stress_MPa": sigma_ring_bend / 1e6,
        "SF_synchronization": SF_sync,
        "SF_ring_stress": SF_ring_stress,
        "verdict": "PASS" if passes else "FAIL"
    }


if __name__ == "__main__":
    import json
    res = perform_full_structural_analysis()
    print("=== SLIDING PETAL & GUIDE RAIL STRUCTURAL AUDIT ===")
    print(f"Overall Verdict: {res['verdict']}")
    print(f"Target Safety Factor: {res['target_safety_factor']}")
    print("-" * 80)
    for k, v in res["checks"].items():
        print(f"[{'PASS' if v['passed'] else 'FAIL'}] {v['name']:<36} | Demand: {v['demand']:<20} | Capacity: {v['capacity']:<28} | SF: {v['safety_factor']:.2f}")
    print("-" * 80)
    sync = evaluate_petal_synchronization_and_anti_racking()
    print(f"[{sync['verdict']}] Anti-Racking Tie-Ring Deflection: {sync['tie_ring_deflection_mm']:.4f} mm | Sync SF: {sync['SF_synchronization']:.2f} | Stress SF: {sync['SF_ring_stress']:.2f}")


