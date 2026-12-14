"""Autodesk AutoCAD DXF, ACIS 3DSOLID Builder Script (.scr), and Binary STL exporter
for the 3-Sector Radial-Flex Adaptive Nozzle (DWG NO: AR75-RF-001).

Exports exact parametric 3D solid geometry matching the user's radial-flex nozzle drawing
blended with certified NASA NTRS patterns (`radial_blueprint_plotter.py`):
  - Continuous C1 De Laval combustion chamber, convergent funnel, choked throat (Ø26 mm),
    and external hourglass collar (Ø112 mm -> Ø44 mm waist -> Ø67 mm hinge flange)
  - NASA SP-8115 monolithic graphite / C-SiC throat sleeve insert (Z = +14 .. -8 mm)
  - NASA CR-72889 laminated elastomer-metal compression flexseal behind a Steinetz GRC
    braided carbon-fiber rope thermal barrier torus (Z = -13 .. -26 mm)
  - 3x radially flaring C/C-ZrC petals (Ø161 mm stowed AR 32.4:1 -> Ø337 mm deployed AR 155.3:1)
  - 3x tapered V-gap insertion wedges + 6x NASA GRC Nextel/Inconel wire-mesh sliding seals
  - 3x external 120-deg articulated actuator trusses & bolted chamber collar lugs (Ø408 mm pitch)

Coordinate system (millimeters, AutoCAD Metric WCS):
  - +Z upstream along centerline (Chamber top Z = +72.0 mm, Convergent entry Z = +34.0 mm)
  - Z = 0.0 mm is the choked De Laval throat plane (Ø26.0 mm ID, R_t = 13.0 mm)
  - Z = -22.0 mm is the protected CR-72889 flexseal hinge joint
  - Z = -170.0 mm is the flared nozzle exit rim (148.0 mm petal length)
"""
from __future__ import annotations

import math
import pathlib
from typing import Any, Dict, List, Optional

import numpy as np

from adaptive_nozzle.cad.radial_blueprint_plotter import (
    _BELL_EXIT_Z,
    _CHAMBER_OR_MM,
    _CHAMBER_TOP_Z,
    _CONV_START_Z,
    _HINGE_Z,
    _R_ACT_LUG_MM,
    _R_EXIT_DEPLOYED_MM,
    _R_EXIT_STOWED_MM,
    _R_HINGE_IN_MM,
    _THROAT_R_MM,
    _WALL_T_MM,
    _bell_radius_profile,
    _chamber_to_hinge_inner,
    _chamber_to_hinge_outer,
    _insertion_half_angle_profile,
)
from adaptive_nozzle.cad.rocket_cad_exporter import (
    CadAssemblySpec,
    CadMeshScene,
    _add_cylinder_between,
    _revolve_closed_section,
    write_binary_stl,
    write_dxf,
    write_step,
)

# Autodesk AutoCAD Color Index (ACI) layer palette for the Radial-Flex Nozzle
RADIAL_CAD_LAYERS: Dict[str, int] = {
    "0": 7,
    "RF_CHAMBER_THROAT_CORE": 2,       # Yellow: hourglass chamber + convergent-divergent core
    "RF_SP8115_GRAPHITE_INSERT": 8,    # Dark grey: monolithic C-SiC/graphite throat sleeve
    "RF_CR72889_FLEXSEAL": 4,          # Cyan: elastomer-metal compression flexseal
    "RF_CARBON_ROPE_BARRIER": 6,       # Magenta: Steinetz GRC braided carbon rope shield
    "RF_PETALS_DEPLOYED_BELL": 1,      # Red: 3x C/C-ZrC flaring petals
    "RF_INSERTION_WEDGES_3X": 3,       # Green: 3x tapered V-gap insertion wedges
    "RF_NEXTEL_INCONEL_SEALS": 210,    # Violet: 6x dynamic braided ceramic + mesh edge seals
    "RF_ACTUATOR_TRUSS_120DEG": 5,     # Blue: 3x external 120-deg actuator linkage & lugs
    "RF_STOWED_ENVELOPE_REF": 253,     # Light grey (frozen by default): Ø161 mm stowed bell
    "RF_DATUMS_ANNOTATIONS": 252,      # Subtle grey datums, pitch rings & text callouts
}

_PETAL_CENTERS_DEG = (32.0, 152.0, 272.0)
_WEDGE_CENTERS_DEG = (92.0, 212.0, 332.0)


def build_radial_nozzle_cad_spec(deploy_fraction: float = 1.0) -> CadAssemblySpec:
    """Construct exact parametric CadAssemblySpec for the 3-sector radial-flex nozzle."""
    f = min(max(float(deploy_fraction), 0.0), 1.0)
    r_tip_now = _R_EXIT_STOWED_MM + f * (_R_EXIT_DEPLOYED_MM - _R_EXIT_STOWED_MM)
    at_mm2 = math.pi * (_THROAT_R_MM ** 2)
    ar0_hinge = (_R_HINGE_IN_MM / _THROAT_R_MM) ** 2
    ar_now = (r_tip_now / _THROAT_R_MM) ** 2
    axial_len = abs(_BELL_EXIT_Z - _HINGE_Z)
    rad_stroke = max(r_tip_now - _R_HINGE_IN_MM, 0.0)
    slant_len = math.hypot(axial_len, rad_stroke)
    half_ang_rad = math.atan2(rad_stroke, axial_len)

    return CadAssemblySpec(
        diameter_mm=2.0 * _R_ACT_LUG_MM,
        radius_mm=_R_ACT_LUG_MM,
        airframe_length_mm=abs(_CHAMBER_TOP_Z - _BELL_EXIT_Z),
        nose_length_mm=0.0,
        fin_count=0,
        fin_root_mm=0.0,
        fin_tip_mm=0.0,
        fin_span_mm=0.0,
        fin_z_aft_mm=0.0,
        at_mm2=at_mm2,
        r_throat_mm=_THROAT_R_MM,
        ar0=ar0_hinge,
        r_core_exit_mm=_R_HINGE_IN_MM,
        ar_max=ar_now,
        r_tip_exit_mm=r_tip_now,
        half_angle_deg=math.degrees(half_ang_rad),
        half_angle_rad=half_ang_rad,
        theta_n_deg=34.0,
        theta_core_split_deg=21.0,
        theta_exit_lip_deg=18.0,
        core_bell_length_mm=abs(_HINGE_Z),
        petal_axial_length_mm=axial_len,
        petal_slant_stroke_mm=slant_len,
        petal_camber_sagitta_mm=0.0,
        petal_arc_radius_mm=480.0,
        cc_shell_thick_mm=_WALL_T_MM,
        pyrogel_thick_mm=0.0,
        ti_skin_thick_mm=0.0,
        hat_count_per_petal=0,
        hat_height_mm=0.0,
        hat_thick_mm=0.0,
        hat_crown_mm=0.0,
        hat_flange_mm=0.0,
        grain_count=0,
        grain_outer_r_mm=_CHAMBER_OR_MM,
        grain_core_r_mm=_THROAT_R_MM,
        grain_length_mm=_CHAMBER_TOP_Z - _CONV_START_Z,
        grain_sep_mm=0.0,
        case_wall_thick_mm=10.0,
        plenum_length_mm=_CONV_START_Z,
        screw_dia_mm=12.0,
        screw_length_mm=175.0,
        pulley_radius_mm=15.0,
        belt_span_radius_mm=_R_ACT_LUG_MM,
        tie_ring_tube_dia_mm=14.0,
        seal_width_mm=3.6,
        overlap_mm=1.8,
    )


def _add_closed_revolved_wall(
    scene: CadMeshScene,
    layer: str,
    zs: np.ndarray,
    r_in: np.ndarray,
    r_out: np.ndarray,
    theta_start_deg: float = 0.0,
    theta_end_deg: float = 360.0,
    n_ang: int = 48,
) -> None:
    """Build a watertight revolved shell between smooth profiles r_in(z) and r_out(z) with strip end caps."""
    th = np.radians(np.linspace(theta_start_deg, theta_end_deg, n_ang + 1))
    ca = np.cos(th)
    sa = np.sin(th)
    n_z = len(zs)

    for iz in range(n_z - 1):
        z0, z1 = float(zs[iz]), float(zs[iz + 1])
        ri0, ri1 = float(r_in[iz]), float(r_in[iz + 1])
        ro0, ro1 = float(r_out[iz]), float(r_out[iz + 1])
        for j in range(n_ang):
            c0, s0, c1, s1 = float(ca[j]), float(sa[j]), float(ca[j + 1]), float(sa[j + 1])
            scene.add_quad(layer, (ro0 * c0, ro0 * s0, z0), (ro0 * c1, ro0 * s1, z0), (ro1 * c1, ro1 * s1, z1), (ro1 * c0, ro1 * s0, z1))
            scene.add_quad(layer, (ri0 * c0, ri0 * s0, z0), (ri1 * c0, ri1 * s0, z1), (ri1 * c1, ri1 * s1, z1), (ri0 * c1, ri0 * s1, z0))

    # Top and bottom annular rims
    z_top, z_bot = float(zs[0]), float(zs[-1])
    rit, rot = float(r_in[0]), float(r_out[0])
    rib, rob = float(r_in[-1]), float(r_out[-1])
    for j in range(n_ang):
        c0, s0, c1, s1 = float(ca[j]), float(sa[j]), float(ca[j + 1]), float(sa[j + 1])
        scene.add_quad(layer, (rit * c0, rit * s0, z_top), (rot * c0, rot * s0, z_top), (rot * c1, rot * s1, z_top), (rit * c1, rit * s1, z_top))
        scene.add_quad(layer, (rib * c0, rib * s0, z_bot), (rib * c1, rib * s1, z_bot), (rob * c1, rob * s1, z_bot), (rob * c0, rob * s0, z_bot))

    if abs((theta_end_deg - theta_start_deg) % 360.0) > 1e-3 and abs(theta_end_deg - theta_start_deg) < 359.9:
        for ang, flip in ((float(th[0]), True), (float(th[-1]), False)):
            c, s = math.cos(ang), math.sin(ang)
            for iz in range(n_z - 1):
                p1 = (float(r_in[iz]) * c, float(r_in[iz]) * s, float(zs[iz]))
                p2 = (float(r_out[iz]) * c, float(r_out[iz]) * s, float(zs[iz]))
                p3 = (float(r_out[iz + 1]) * c, float(r_out[iz + 1]) * s, float(zs[iz + 1]))
                p4 = (float(r_in[iz + 1]) * c, float(r_in[iz + 1]) * s, float(zs[iz + 1]))
                if flip:
                    scene.add_quad(layer, p1, p4, p3, p2)
                else:
                    scene.add_quad(layer, p1, p2, p3, p4)


def _add_tapered_sector_solid(
    scene: CadMeshScene,
    layer: str,
    zs: np.ndarray,
    r_in: np.ndarray,
    r_out: np.ndarray,
    ang_lo: np.ndarray,
    ang_hi: np.ndarray,
    n_ang: int = 8,
) -> None:
    """Create a closed watertight 3D bell sector (petal or V-shaped wedge) with inner/outer/rim/side walls."""
    n_z = len(zs)
    for iz in range(n_z - 1):
        za0, za1 = float(ang_lo[iz]), float(ang_hi[iz])
        zb0, zb1 = float(ang_lo[iz + 1]), float(ang_hi[iz + 1])
        if za1 <= za0 + 1e-4 or zb1 <= zb0 + 1e-4:
            continue
        aa = np.linspace(za0, za1, n_ang + 1)
        ab = np.linspace(zb0, zb1, n_ang + 1)
        z0, z1 = float(zs[iz]), float(zs[iz + 1])
        ri0, ri1 = float(r_in[iz]), float(r_in[iz + 1])
        ro0, ro1 = float(r_out[iz]), float(r_out[iz + 1])

        for j in range(n_ang):
            ca0, sa0, ca1, sa1 = math.cos(aa[j]), math.sin(aa[j]), math.cos(aa[j + 1]), math.sin(aa[j + 1])
            cb0, sb0, cb1, sb1 = math.cos(ab[j]), math.sin(ab[j]), math.cos(ab[j + 1]), math.sin(ab[j + 1])
            scene.add_quad(layer, (ro0 * ca0, ro0 * sa0, z0), (ro0 * ca1, ro0 * sa1, z0), (ro1 * cb1, ro1 * sb1, z1), (ro1 * cb0, ro1 * sb0, z1))
            scene.add_quad(layer, (ri0 * ca0, ri0 * sa0, z0), (ri1 * cb0, ri1 * sb0, z1), (ri1 * cb1, ri1 * sb1, z1), (ri0 * ca1, ri0 * sa1, z0))

        # Left and right lateral seal walls closing petal/wedge thickness
        scene.add_quad(layer, (ri0 * math.cos(za0), ri0 * math.sin(za0), z0), (ro0 * math.cos(za0), ro0 * math.sin(za0), z0), (ro1 * math.cos(zb0), ro1 * math.sin(zb0), z1), (ri1 * math.cos(zb0), ri1 * math.sin(zb0), z1))
        scene.add_quad(layer, (ro0 * math.cos(za1), ro0 * math.sin(za1), z0), (ri0 * math.cos(za1), ri0 * math.sin(za1), z0), (ri1 * math.cos(zb1), ri1 * math.sin(zb1), z1), (ro1 * math.cos(zb1), ro1 * math.sin(zb1), z1))

    # Hinge & exit annular caps for first/last valid axial rows
    aa_top = np.linspace(float(ang_lo[0]), float(ang_hi[0]), n_ang + 1)
    ab_bot = np.linspace(float(ang_lo[-1]), float(ang_hi[-1]), n_ang + 1)
    for j in range(n_ang):
        if float(ang_hi[0]) > float(ang_lo[0]) + 1e-4:
            c0, s0, c1, s1 = math.cos(aa_top[j]), math.sin(aa_top[j]), math.cos(aa_top[j + 1]), math.sin(aa_top[j + 1])
            scene.add_quad(layer, (r_in[0] * c0, r_in[0] * s0, float(zs[0])), (r_out[0] * c0, r_out[0] * s0, float(zs[0])), (r_out[0] * c1, r_out[0] * s1, float(zs[0])), (r_in[0] * c1, r_in[0] * s1, float(zs[0])))
        if float(ang_hi[-1]) > float(ang_lo[-1]) + 1e-4:
            c0, s0, c1, s1 = math.cos(ab_bot[j]), math.sin(ab_bot[j]), math.cos(ab_bot[j + 1]), math.sin(ab_bot[j + 1])
            scene.add_quad(layer, (r_in[-1] * c0, r_in[-1] * s0, float(zs[-1])), (r_in[-1] * c1, r_in[-1] * s1, float(zs[-1])), (r_out[-1] * c1, r_out[-1] * s1, float(zs[-1])), (r_out[-1] * c0, r_out[-1] * s0, float(zs[-1])))


def _add_clipped_bell_sectors(
    scene: CadMeshScene,
    layer: str,
    zs: np.ndarray,
    r_in: np.ndarray,
    r_out: np.ndarray,
    center_rad: float,
    hw_rad: np.ndarray,
    cut_start_rad: Optional[float],
    cut_end_rad: Optional[float],
    n_ang: int = 8,
) -> None:
    """Clip a symmetric sector [center - hw, center + hw] modulo 2*pi onto cutaway window if active."""
    if cut_start_rad is None or cut_end_rad is None:
        _add_tapered_sector_solid(scene, layer, zs, r_in, r_out, center_rad - hw_rad, center_rad + hw_rad, n_ang=n_ang)
        return

    two_pi = 2.0 * math.pi
    raw_lo = center_rad - hw_rad
    raw_hi = center_rad + hw_rad
    for shift in (-two_pi, 0.0, two_pi):
        lo = np.maximum(raw_lo + shift, cut_start_rad)
        hi = np.minimum(raw_hi + shift, cut_end_rad)
        mask = hi > lo + 1e-4
        if np.count_nonzero(mask) >= 2:
            idx = np.where(mask)[0]
            i0, i1 = int(idx[0]), int(idx[-1]) + 1
            _add_tapered_sector_solid(scene, layer, zs[i0:i1], r_in[i0:i1], r_out[i0:i1], lo[i0:i1], hi[i0:i1], n_ang=n_ang)


def build_radial_nozzle_cad_scene(
    cutaway_sector_deg: float = 360.0,
    deploy_fraction: float = 1.0,
) -> CadMeshScene:
    """Build complete multi-layer Autodesk 3D CAD geometry matching the user's radial-flex nozzle."""
    f = min(max(float(deploy_fraction), 0.0), 1.0)
    spec = build_radial_nozzle_cad_spec(deploy_fraction=f)
    scene = CadMeshScene(spec=spec)

    is_cutaway = float(cutaway_sector_deg) < 359.5
    th_start_deg = 82.0 if is_cutaway else 0.0
    th_end_deg = 350.0 if is_cutaway else 360.0
    cut_s_rad = math.radians(th_start_deg) if is_cutaway else None
    cut_e_rad = math.radians(th_end_deg) if is_cutaway else None
    n_rev = 42 if is_cutaway else 56

    # 1. Continuous Chamber -> Convergent Funnel -> Choked Ø26 Throat -> Flexseal Flange Housing
    z_cham = np.linspace(_CHAMBER_TOP_Z, _HINGE_Z, 30)
    r_cham_in = _chamber_to_hinge_inner(z_cham)
    r_cham_out = _chamber_to_hinge_outer(z_cham)
    _add_closed_revolved_wall(scene, "RF_CHAMBER_THROAT_CORE", z_cham, r_cham_in, r_cham_out, th_start_deg, th_end_deg, n_ang=n_rev)

    # Bolted upper chamber actuator collar flange (Ø132.0 mm OD, Z = +42..+56 mm)
    _revolve_closed_section(
        scene,
        "RF_CHAMBER_THROAT_CORE",
        [(42.0, _CHAMBER_OR_MM), (42.0, 66.0), (56.0, 66.0), (56.0, _CHAMBER_OR_MM)],
        th_start_deg,
        th_end_deg,
        n_seg=n_rev,
        cap_ends=is_cutaway,
    )

    # 2. NASA SP-8115 Monolithic Graphite / C-SiC Throat Insert Sleeve (Z = +14 .. -8 mm)
    z_ins = np.linspace(14.0, -8.0, 14)
    r_ins_in = _chamber_to_hinge_inner(z_ins)
    r_ins_out = _chamber_to_hinge_outer(z_ins) - 1.5
    _add_closed_revolved_wall(scene, "RF_SP8115_GRAPHITE_INSERT", z_ins, r_ins_in, r_ins_out, th_start_deg, th_end_deg, n_ang=n_rev)

    # 3. NASA CR-72889 Elastomer-Metal Compression Flexseal Collar (Z = -13.5 .. -23.5 mm)
    _revolve_closed_section(
        scene,
        "RF_CR72889_FLEXSEAL",
        [(-13.5, 28.0), (-13.5, 44.5), (-23.5, 44.5), (-23.5, 29.0)],
        th_start_deg,
        th_end_deg,
        n_seg=n_rev,
        cap_ends=is_cutaway,
    )

    # 4. NASA GRC Steinetz Braided Carbon-Fiber Rope Thermal Barrier Torus (Z = -12.5, R = 27.5 mm)
    rope_pts = [(-12.5 + 2.6 * math.sin(a), 27.5 + 2.6 * math.cos(a)) for a in np.linspace(0.0, 2.0 * math.pi, 13)[:-1]]
    _revolve_closed_section(
        scene,
        "RF_CARBON_ROPE_BARRIER",
        rope_pts,
        th_start_deg,
        th_end_deg,
        n_seg=n_rev,
        cap_ends=is_cutaway,
    )

    # 5. Active Bell Petals + 3x Tapered V-Gap Insertion Wedges + 6x Nextel Sliding Seam Seals
    zs = np.linspace(_HINGE_Z, _BELL_EXIT_Z, 26)
    r_exit_active = _R_EXIT_STOWED_MM + f * (_R_EXIT_DEPLOYED_MM - _R_EXIT_STOWED_MM)
    r_in = _bell_radius_profile(zs, r_exit_active)
    r_out = r_in + _WALL_T_MM
    hw_full = _insertion_half_angle_profile(zs)
    hw_min = np.radians(1.6)
    hw_active = hw_min + f * (hw_full - hw_min)

    for pc_deg in _PETAL_CENTERS_DEG:
        petal_hw = (math.pi / 3.0) - hw_active
        _add_clipped_bell_sectors(
            scene,
            "RF_PETALS_DEPLOYED_BELL",
            zs,
            r_in,
            r_out,
            math.radians(pc_deg),
            petal_hw,
            cut_s_rad,
            cut_e_rad,
            n_ang=10,
        )

    for wc_deg in _WEDGE_CENTERS_DEG:
        ac = math.radians(wc_deg)
        _add_clipped_bell_sectors(
            scene,
            "RF_INSERTION_WEDGES_3X",
            zs,
            r_in,
            r_out + 1.8,
            ac,
            hw_active,
            cut_s_rad,
            cut_e_rad,
            n_ang=6,
        )

        # 6x Nextel braided ceramic + Inconel wire-mesh sliding seam seal strips flanking each wedge
        for sgn in (-1.0, +1.0):
            angs = ac + sgn * hw_active
            for iz in range(len(zs) - 1):
                mid_ang = 0.5 * float(angs[iz] + angs[iz + 1])
                if cut_s_rad is not None and not any(
                    cut_s_rad - 1e-4 <= (mid_ang + sh) <= (cut_e_rad or 2 * math.pi) + 1e-4
                    for sh in (-2.0 * math.pi, 0.0, 2.0 * math.pi)
                ):
                    continue
                rm0 = float(r_out[iz]) + 0.9
                rm1 = float(r_out[iz + 1]) + 0.9
                p0 = (rm0 * math.cos(float(angs[iz])), rm0 * math.sin(float(angs[iz])), float(zs[iz]))
                p1 = (rm1 * math.cos(float(angs[iz + 1])), rm1 * math.sin(float(angs[iz + 1])), float(zs[iz + 1]))
                _add_cylinder_between(scene, "RF_NEXTEL_INCONEL_SEALS", p0, p1, 2.3, n_seg=8)

        # 6. 3x External 120-deg Articulated Actuator Trusses & Chamber Clevis Mounts
        ca, sa = math.cos(ac), math.sin(ac)
        r_lug_now = 112.0 + f * (_R_ACT_LUG_MM - 112.0)
        z_lug_now = -26.0 - 2.0 * f
        r_tip_now = r_lug_now + 12.0 + 12.0 * f
        r_bell_pad = float(_bell_radius_profile(np.array([-116.0]), r_exit_active)[0]) + _WALL_T_MM

        p_cham = (58.0 * ca, 58.0 * sa, 49.0)
        p_col = (68.0 * ca, 68.0 * sa, 49.0)
        p_lug = (r_lug_now * ca, r_lug_now * sa, z_lug_now)
        p_tip = (r_tip_now * ca, r_tip_now * sa, z_lug_now)
        p_pad = (r_bell_pad * ca, r_bell_pad * sa, -116.0)

        _add_cylinder_between(scene, "RF_ACTUATOR_TRUSS_120DEG", p_cham, p_col, 7.5, n_seg=12)
        _add_cylinder_between(scene, "RF_ACTUATOR_TRUSS_120DEG", p_col, p_lug, 4.3, n_seg=12)
        _add_cylinder_between(scene, "RF_ACTUATOR_TRUSS_120DEG", p_lug, p_tip, 5.2, n_seg=12)
        _add_cylinder_between(scene, "RF_ACTUATOR_TRUSS_120DEG", p_lug, p_pad, 3.9, n_seg=12)
        # Pivot boss transverse pin
        tx, ty = -sa, ca
        _add_cylinder_between(
            scene,
            "RF_ACTUATOR_TRUSS_120DEG",
            (p_lug[0] - 9.0 * tx, p_lug[1] - 9.0 * ty, z_lug_now),
            (p_lug[0] + 9.0 * tx, p_lug[1] + 9.0 * ty, z_lug_now),
            8.0,
            n_seg=12,
        )

    # 7. Stowed Launch Envelope Reference Layer (AR 32.4:1, Ø161 mm OD; frozen in DXF by default)
    r_sto_in = _bell_radius_profile(zs, _R_EXIT_STOWED_MM)
    _add_closed_revolved_wall(scene, "RF_STOWED_ENVELOPE_REF", zs, r_sto_in, r_sto_in + _WALL_T_MM, th_start_deg, th_end_deg, n_ang=36)

    # 8. Centerline Datum Axis, Throat/Flexseal/Exit Datum Circles & 3D Text Annotations
    scene.add_polyline("RF_DATUMS_ANNOTATIONS", [(0.0, 0.0, _BELL_EXIT_Z - 35.0), (0.0, 0.0, _CHAMBER_TOP_Z + 35.0)], closed=False)
    for z_ring, r_ring in ((0.0, _THROAT_R_MM), (_HINGE_Z, _R_HINGE_IN_MM + _WALL_T_MM), (_BELL_EXIT_Z, r_exit_active + _WALL_T_MM), (-28.0, _R_ACT_LUG_MM)):
        pts_r = [(r_ring * math.cos(a), r_ring * math.sin(a), z_ring) for a in np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)]
        scene.add_polyline("RF_DATUMS_ANNOTATIONS", pts_r, closed=True)

    scene.add_text("RF_DATUMS_ANNOTATIONS", (90.0, 0.0, 72.0), 10.0, "AR75 RADIAL-FLEX NOZZLE (SP-8115 / CR-72889)")
    scene.add_text("RF_DATUMS_ANNOTATIONS", (60.0, 0.0, 0.0), 8.0, "CHOKED THROAT DIA 26.0 MM (Z=0)")
    scene.add_text("RF_DATUMS_ANNOTATIONS", (220.0, 0.0, _BELL_EXIT_Z), 9.0, f"NOZZLE EXIT OD {2.0 * (r_exit_active + _WALL_T_MM):.1f} MM (AR {spec.ar_max:.1f})")
    return scene


def write_radial_autocad_3dsolid_script(
    out_path: pathlib.Path,
    cutaway: bool = False,
    deploy_fraction: float = 1.0,
) -> pathlib.Path:
    """Emit native Autodesk AutoCAD Script (.scr) creating genuine ACIS 3DSOLIDs for the Radial-Flex Nozzle."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    f = min(max(float(deploy_fraction), 0.0), 1.0)
    r_exit_now = _R_EXIT_STOWED_MM + f * (_R_EXIT_DEPLOYED_MM - _R_EXIT_STOWED_MM)
    hw_full = _insertion_half_angle_profile(np.linspace(_HINGE_Z, _BELL_EXIT_Z, 9))
    hw_now = np.radians(1.6) + f * (hw_full - np.radians(1.6))

    rev_sweep = "270" if cutaway else "360"
    start_az_cham = 82.0 if cutaway else 0.0

    cmd: List[str] = [
        "; Autodesk AutoCAD 3DSOLID Builder Script -- AR75 Radial-Flex Adaptive Nozzle (Units: mm)",
        "; Usage in AutoCAD: Open blank Metric 3D drawing -> run SCRIPT -> select this file.",
        "_CMDECHO 0",
        "_OSMODE 0",
        "_ORTHOMODE 0",
        "_UCS _W",
    ]
    for lname, aci in RADIAL_CAD_LAYERS.items():
        if lname != "0":
            cmd.append(f"_-LAYER _M {lname} _C {aci} {lname} ")

    # 1. Continuous Hourglass Chamber + Convergent Funnel + Throat Core (_REVOLVE)
    z_c = np.linspace(_CHAMBER_TOP_Z, _HINGE_Z, 18)
    r_ci = _chamber_to_hinge_inner(z_c)
    r_co = _chamber_to_hinge_outer(z_c)
    cmd.extend(["_UCS _W", f"_UCS _Z {start_az_cham:.1f}", "_UCS _X 90", "_-LAYER _S RF_CHAMBER_THROAT_CORE ", "_PLINE"])
    for z, r in zip(z_c, r_ci, strict=True):
        cmd.append(f"{r:.3f},{z:.3f}")
    for z, r in zip(z_c[::-1], r_co[::-1], strict=True):
        cmd.append(f"{r:.3f},{z:.3f}")
    cmd.extend(["_C", f"_REVOLVE _L  0,0 0,1 {rev_sweep}"])

    # Bolted chamber collar flange (Ø132 mm)
    cmd.extend([
        "_PLINE",
        f"{_CHAMBER_OR_MM:.3f},42.000",
        "66.000,42.000",
        "66.000,56.000",
        f"{_CHAMBER_OR_MM:.3f},56.000",
        "_C",
        f"_REVOLVE _L  0,0 0,1 {rev_sweep}",
    ])

    # 2. NASA SP-8115 Graphite/C-SiC Throat Insert Sleeve (_REVOLVE)
    z_ti = np.linspace(14.0, -8.0, 9)
    r_ti = _chamber_to_hinge_inner(z_ti)
    r_to = _chamber_to_hinge_outer(z_ti) - 1.5
    cmd.extend(["_-LAYER _S RF_SP8115_GRAPHITE_INSERT ", "_PLINE"])
    for z, r in zip(z_ti, r_ti, strict=True):
        cmd.append(f"{r:.3f},{z:.3f}")
    for z, r in zip(z_ti[::-1], r_to[::-1], strict=True):
        cmd.append(f"{r:.3f},{z:.3f}")
    cmd.extend(["_C", f"_REVOLVE _L  0,0 0,1 {rev_sweep}"])

    # 3. NASA CR-72889 Elastomer-Metal Flexseal + Steinetz Carbon Rope Thermal Shield
    cmd.extend([
        "_-LAYER _S RF_CR72889_FLEXSEAL ",
        "_PLINE",
        "28.000,-13.500",
        "44.500,-13.500",
        "44.500,-23.500",
        "29.000,-23.500",
        "_C",
        f"_REVOLVE _L  0,0 0,1 {rev_sweep}",
        "_UCS _W",
        "_-LAYER _S RF_CARBON_ROPE_BARRIER ",
        "_TORUS 0,0,-12.500 27.500 2.600",
    ])

    # 4. 3x Flaring C/C-ZrC Bell Petals & 3x Tapered V-Shaped Insertion Wedges (_REVOLVE strips)
    z_seg = np.linspace(_HINGE_Z, _BELL_EXIT_Z, 9)
    r_bi = _bell_radius_profile(z_seg, r_exit_now)
    r_bo = r_bi + _WALL_T_MM

    cmd.append("_-LAYER _S RF_PETALS_DEPLOYED_BELL ")
    for pc_deg in _PETAL_CENTERS_DEG:
        for k in range(len(z_seg) - 1):
            hw_mid_deg = math.degrees(0.5 * float(hw_now[k] + hw_now[k + 1]))
            sweep_p = 120.0 - 2.0 * hw_mid_deg
            a0_deg = pc_deg - 0.5 * sweep_p
            cmd.extend([
                "_UCS _W",
                f"_UCS _Z {a0_deg:.2f}",
                "_UCS _X 90",
                "_PLINE",
                f"{r_bi[k]:.3f},{z_seg[k]:.3f}",
                f"{r_bo[k]:.3f},{z_seg[k]:.3f}",
                f"{r_bo[k + 1]:.3f},{z_seg[k + 1]:.3f}",
                f"{r_bi[k + 1]:.3f},{z_seg[k + 1]:.3f}",
                "_C",
                f"_REVOLVE _L  0,0 0,1 {sweep_p:.2f}",
            ])

    cmd.append("_-LAYER _S RF_INSERTION_WEDGES_3X ")
    for wc_deg in _WEDGE_CENTERS_DEG:
        for k in range(len(z_seg) - 1):
            sweep_w = max(2.0 * math.degrees(0.5 * float(hw_now[k] + hw_now[k + 1])), 3.0)
            a0_deg = wc_deg - 0.5 * sweep_w
            cmd.extend([
                "_UCS _W",
                f"_UCS _Z {a0_deg:.2f}",
                "_UCS _X 90",
                "_PLINE",
                f"{r_bi[k]:.3f},{z_seg[k]:.3f}",
                f"{r_bo[k] + 1.8:.3f},{z_seg[k]:.3f}",
                f"{r_bo[k + 1] + 1.8:.3f},{z_seg[k + 1]:.3f}",
                f"{r_bi[k + 1]:.3f},{z_seg[k + 1]:.3f}",
                "_C",
                f"_REVOLVE _L  0,0 0,1 {sweep_w:.2f}",
            ])

        # 5. Nextel + Inconel dynamic sliding edge seam seals & 3x external actuator linkages
        ac = math.radians(wc_deg)
        for sgn in (-1.0, +1.0):
            ang0 = ac + sgn * float(hw_now[0])
            ang1 = ac + sgn * float(hw_now[-1])
            rm0 = float(r_bo[0]) + 0.9
            rm1 = float(r_bo[-1]) + 0.9
            cmd.extend([
                "_UCS _W",
                "_-LAYER _S RF_NEXTEL_INCONEL_SEALS ",
                f"_CYLINDER {rm0 * math.cos(ang0):.3f},{rm0 * math.sin(ang0):.3f},{z_seg[0]:.3f} 2.300 _A {rm1 * math.cos(ang1):.3f},{rm1 * math.sin(ang1):.3f},{z_seg[-1]:.3f}",
            ])

        ca, sa = math.cos(ac), math.sin(ac)
        r_lug_now = 112.0 + f * (_R_ACT_LUG_MM - 112.0)
        z_lug_now = -26.0 - 2.0 * f
        r_tip_now = r_lug_now + 12.0 + 12.0 * f
        r_bell_pad = float(_bell_radius_profile(np.array([-116.0]), r_exit_now)[0]) + _WALL_T_MM
        cmd.extend([
            "_UCS _W",
            "_-LAYER _S RF_ACTUATOR_TRUSS_120DEG ",
            f"_CYLINDER {58.0 * ca:.3f},{58.0 * sa:.3f},49.000 7.500 _A {68.0 * ca:.3f},{68.0 * sa:.3f},49.000",
            f"_CYLINDER {68.0 * ca:.3f},{68.0 * sa:.3f},49.000 4.300 _A {r_lug_now * ca:.3f},{r_lug_now * sa:.3f},{z_lug_now:.3f}",
            f"_CYLINDER {r_lug_now * ca:.3f},{r_lug_now * sa:.3f},{z_lug_now:.3f} 5.200 _A {r_tip_now * ca:.3f},{r_tip_now * sa:.3f},{z_lug_now:.3f}",
            f"_CYLINDER {r_lug_now * ca:.3f},{r_lug_now * sa:.3f},{z_lug_now:.3f} 3.900 _A {r_bell_pad * ca:.3f},{r_bell_pad * sa:.3f},-116.000",
            f"_SPHERE {r_lug_now * ca:.3f},{r_lug_now * sa:.3f},{z_lug_now:.3f} 8.000",
        ])

    cmd.extend([
        "_UCS _W",
        "_-VIEW _SWISO",
        "_ZOOM _E",
        "_SHADEMODE _C",
        "_CMDECHO 1",
        "",
    ])
    out_path.write_text("\n".join(cmd), encoding="ascii")
    return out_path


def render_radial_cad_views(
    out_path: pathlib.Path,
    deploy_fraction: float = 1.0,
) -> pathlib.Path:
    """Render a 4-panel Autodesk dark-viewport 3D CAD confirmation sheet for visual verification."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    out_path.parent.mkdir(parents=True, exist_ok=True)
    scene_full = build_radial_nozzle_cad_scene(cutaway_sector_deg=360.0, deploy_fraction=deploy_fraction)
    scene_cut = build_radial_nozzle_cad_scene(cutaway_sector_deg=270.0, deploy_fraction=deploy_fraction)
    spec = scene_full.spec

    fig = plt.figure(figsize=(16, 10.5), dpi=170, facecolor="#0e141b")
    fig.suptitle(
        f"AR75 Radial-Flex Adaptive Nozzle — Autodesk 3D CAD Model (Throat Ø26 mm · Hinged CR-72889 · AR {spec.ar_max:.1f}:1)",
        color="#f8fafc",
        fontsize=13.0,
        fontweight="bold",
        y=0.97,
    )

    rgba_map = {
        "RF_CHAMBER_THROAT_CORE": (0.96, 0.80, 0.22, 0.94),
        "RF_SP8115_GRAPHITE_INSERT": (0.58, 0.64, 0.72, 0.96),
        "RF_CR72889_FLEXSEAL": (0.20, 0.82, 0.92, 0.94),
        "RF_CARBON_ROPE_BARRIER": (0.88, 0.42, 0.90, 0.96),
        "RF_PETALS_DEPLOYED_BELL": (0.92, 0.28, 0.28, 0.92),
        "RF_INSERTION_WEDGES_3X": (0.22, 0.80, 0.46, 0.95),
        "RF_NEXTEL_INCONEL_SEALS": (0.76, 0.48, 0.96, 0.98),
        "RF_ACTUATOR_TRUSS_120DEG": (0.34, 0.62, 0.98, 0.96),
    }

    def _draw_scene(ax, sc: CadMeshScene, elev: float, azim: float, title: str, lim: float = 225.0) -> None:
        ax.set_facecolor("#111922")
        for lname, rgba in rgba_map.items():
            tris = sc.triangles_by_layer.get(lname, [])
            if not tris:
                continue
            coll = Poly3DCollection(
                tris,
                facecolors=[rgba],
                edgecolors=[(rgba[0] * 0.45, rgba[1] * 0.45, rgba[2] * 0.45, 0.28)],
                linewidths=0.30,
            )
            ax.add_collection3d(coll)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-185, 85)
        ax.set_box_aspect((2 * lim, 2 * lim, 270))
        ax.view_init(elev=elev, azim=azim)
        ax.set_xlabel("X (mm)", color="#cbd5e1", fontsize=8)
        ax.set_ylabel("Y (mm)", color="#cbd5e1", fontsize=8)
        ax.set_zlabel("Z (mm)", color="#cbd5e1", fontsize=8)
        ax.tick_params(colors="#94a3b8", labelsize=7)
        ax.set_title(title, color="#e2e8f0", fontsize=10.5, pad=6)

    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    _draw_scene(ax1, scene_full, 20, -45, "Full 360° Deployed Assembly (3 Petals + 3 Wedges + 3x Actuators)")

    ax2 = fig.add_subplot(2, 2, 2, projection="3d")
    _draw_scene(ax2, scene_cut, 18, 36, "90° Cutaway CAD View (Internal Ø26 mm De Laval Throat & CR-72889)")

    ax3 = fig.add_subplot(2, 2, 3, projection="3d")
    _draw_scene(ax3, build_radial_nozzle_cad_scene(360.0, 0.0), 16, -40, "Stowed Launch Envelope (AR 32.4:1 · Ø161 mm OD)", lim=165.0)

    ax4 = fig.add_subplot(2, 2, 4, facecolor="#111922")
    th = np.linspace(0.0, 2.0 * math.pi, 240)
    hw_exit = float(_insertion_half_angle_profile(np.array([_BELL_EXIT_Z]))[0])
    r_deployed = _R_EXIT_DEPLOYED_MM + _WALL_T_MM
    r_stowed = _R_EXIT_STOWED_MM + _WALL_T_MM
    ax4.plot(r_stowed * np.cos(th), r_stowed * np.sin(th), color="#94a3b8", lw=1.6, ls="--", label="Stowed Bell OD (Ø161 mm)")
    ax4.plot(_THROAT_R_MM * np.cos(th), _THROAT_R_MM * np.sin(th), color="#facc15", lw=1.8, label="Throat ID (Ø26 mm)")
    ax4.plot(_CHAMBER_OR_MM * np.cos(th), _CHAMBER_OR_MM * np.sin(th), color="#38bdf8", lw=1.4, label="Chamber OD (Ø112 mm)")
    for pc in _PETAL_CENTERS_DEG:
        aa = np.linspace(math.radians(pc) - math.pi / 3.0 + hw_exit, math.radians(pc) + math.pi / 3.0 - hw_exit, 40)
        ax4.plot(r_deployed * np.cos(aa), r_deployed * np.sin(aa), color="#ef4444", lw=3.0, label="3x Flared Petals (Ø337 mm)" if pc == _PETAL_CENTERS_DEG[0] else None)
    for wc in _WEDGE_CENTERS_DEG:
        aa = np.linspace(math.radians(wc) - hw_exit, math.radians(wc) + hw_exit, 25)
        ax4.plot((r_deployed + 1.8) * np.cos(aa), (r_deployed + 1.8) * np.sin(aa), color="#22c55e", lw=3.0, label="3x Insertion Wedges + Seals" if wc == _WEDGE_CENTERS_DEG[0] else None)
        ca, sa = math.cos(math.radians(wc)), math.sin(math.radians(wc))
        ax4.plot([r_deployed * ca, 228.0 * ca], [r_deployed * sa, 228.0 * sa], color="#60a5fa", lw=2.8, label="3x 120° Actuator Arms (Ø408 Pitch)" if wc == _WEDGE_CENTERS_DEG[0] else None)
    ax4.set_aspect("equal")
    ax4.set_xlim(-255, 385)
    ax4.set_ylim(-255, 275)
    ax4.grid(color="#1e293b", alpha=0.6)
    ax4.set_title("Axial End Layer Alignment (+Z Into Exit Plane)", color="#e2e8f0", fontsize=10.5)
    ax4.tick_params(colors="#94a3b8", labelsize=7.5)
    ax4.legend(loc="upper right", fontsize=6.9, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    plt.subplots_adjust(left=0.04, right=0.97, top=0.90, bottom=0.06, wspace=0.14, hspace=0.24)
    fig.savefig(out_path, dpi=170, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def export_radial_cad_artifacts(
    root_dir: Optional[pathlib.Path] = None,
    artifact_copy_dir: Optional[pathlib.Path] = None,
    deploy_fraction: float = 1.0,
) -> Dict[str, Any]:
    """Generate all Autodesk AutoCAD DXF, ACIS 3DSOLID .scr, binary STL, and preview PNG files."""
    root = pathlib.Path(root_dir) if root_dir is not None else pathlib.Path(__file__).resolve().parents[3]
    cad_dir = root / "outputs" / "cad"
    plot_dir = root / "outputs" / "plots"

    scene_dep = build_radial_nozzle_cad_scene(cutaway_sector_deg=360.0, deploy_fraction=deploy_fraction)
    scene_cut = build_radial_nozzle_cad_scene(cutaway_sector_deg=270.0, deploy_fraction=deploy_fraction)
    scene_sto = build_radial_nozzle_cad_scene(cutaway_sector_deg=360.0, deploy_fraction=0.0)

    frozen_ref = {"RF_STOWED_ENVELOPE_REF"}
    dep_dxf = write_dxf(scene_dep, cad_dir / "ar75_radial_flex_nozzle_deployed.dxf", layer_colors=RADIAL_CAD_LAYERS, frozen_layers=frozen_ref)
    cut_dxf = write_dxf(scene_cut, cad_dir / "ar75_radial_flex_nozzle_cutaway.dxf", layer_colors=RADIAL_CAD_LAYERS, frozen_layers=frozen_ref)
    sto_dxf = write_dxf(scene_sto, cad_dir / "ar75_radial_flex_nozzle_stowed.dxf", layer_colors=RADIAL_CAD_LAYERS, frozen_layers=frozen_ref)
    scr_path = write_radial_autocad_3dsolid_script(cad_dir / "ar75_radial_flex_nozzle_3dsolid.scr", cutaway=False, deploy_fraction=deploy_fraction)
    dep_stl = write_binary_stl(
        scene_dep.all_triangles(exclude_layers=frozen_ref),
        cad_dir / "ar75_radial_flex_nozzle_deployed.stl",
        header_text="AR75 Radial-Flex Adaptive Nozzle Deployed 3D CAD (mm)",
    )
    sto_stl = write_binary_stl(
        scene_sto.all_triangles(exclude_layers=frozen_ref),
        cad_dir / "ar75_radial_flex_nozzle_stowed.stl",
        header_text="AR75 Radial-Flex Adaptive Nozzle Stowed Launch 3D CAD (mm)",
    )
    dep_step = write_step(
        scene_dep.all_triangles(exclude_layers=frozen_ref),
        cad_dir / "ar75_radial_flex_nozzle_deployed.step",
        product_name="AR75_Radial_Flex_Nozzle_Deployed",
    )
    sto_step = write_step(
        scene_sto.all_triangles(exclude_layers=frozen_ref),
        cad_dir / "ar75_radial_flex_nozzle_stowed.step",
        product_name="AR75_Radial_Flex_Nozzle_Stowed",
    )
    preview_png = render_radial_cad_views(plot_dir / "ar75_radial_flex_3d_cad.png", deploy_fraction=deploy_fraction)

    if artifact_copy_dir is not None:
        import shutil
        artifact_copy_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(preview_png, artifact_copy_dir / "ar75_radial_flex_3d_cad.png")

    return {
        "spec": scene_dep.spec,
        "files": {
            "radial_deployed_dxf": str(dep_dxf),
            "radial_cutaway_dxf": str(cut_dxf),
            "radial_stowed_dxf": str(sto_dxf),
            "radial_3dsolid_scr": str(scr_path),
            "radial_deployed_stl": str(dep_stl),
            "radial_stowed_stl": str(sto_stl),
            "radial_deployed_step": str(dep_step),
            "radial_stowed_step": str(sto_step),
            "radial_preview_png": str(preview_png),
        },
        "triangle_counts": {
            "deployed_active": len(scene_dep.all_triangles(exclude_layers=frozen_ref)),
            "cutaway_active": len(scene_cut.all_triangles(exclude_layers=frozen_ref)),
            "stowed_active": len(scene_sto.all_triangles(exclude_layers=frozen_ref)),
            "layers_total": len(scene_dep.triangles_by_layer),
        },
    }


if __name__ == "__main__":
    import json
    res = export_radial_cad_artifacts()
    print(json.dumps({"files": res["files"], "triangle_counts": res["triangle_counts"]}, indent=2))
