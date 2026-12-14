"""Parameter-driven 3D AutoCAD DXF, ACIS 3DSOLID Builder Script (.scr), and Binary STL exporter.

Derives every vehicle, solid-motor BATES grain, Rao 80% TOP core bell, 3-sliding-petal
adaptive nozzle, guide rail, ball screw, RL10B-2 single-master Kevlar belt/pulley,
hat stiffener, Pyrogel TPS, and RL10 double-finger seal dimension directly from the
active workspace configuration and physics kernels.

Coordinate system (all coordinates in millimeters [mm], AutoCAD Metric WCS):
  - +Z axis points along the rocket centerline toward the nosecone tip.
  - Z = 0.0 mm is the nozzle throat plane (r = r_t = 15.96 mm).
  - Negative Z is aft along the fixed core bell and deployable sliding petals.
  - Positive Z covers the convergent plenum, 6-grain BATES motor, forward payload bay, and ogive nosecone.
"""
from __future__ import annotations

import math
import pathlib
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from adaptive_nozzle.config import presets as _cfg_presets
from adaptive_nozzle.physics import internal_flow as _phys_flow
from adaptive_nozzle.physics.internal_flow import compute_rao_sliding_petal_arc_kinematics
from adaptive_nozzle.simulation.atmosphere_and_flight import (
    AIRFRAME_LENGTH_TO_DIAMETER,
    FIN_COUNT,
    FIN_ROOT_CHORD_TO_DIAMETER,
    FIN_SPAN_TO_DIAMETER,
    FIN_TIP_CHORD_TO_DIAMETER,
    NOSE_LENGTH_FRACTION,
)
from adaptive_nozzle.simulation.motor_and_drag import bates_design, configure_motor_model
from adaptive_nozzle.simulation.thermo_and_flow_core import G0
from adaptive_nozzle.subsystems.hardware_and_presets import (
    AUTHORITATIVE_MISSION_PRESET,
    compute_three_insert_geometry,
    resolve_design_point,
)

Vec3 = Tuple[float, float, float]
Tri = Tuple[Vec3, Vec3, Vec3]
Poly3D = List[Vec3]


# AutoCAD Color Index (ACI) layer palette matching aerospace CAD conventions
CAD_LAYERS: Dict[str, int] = {
    "0": 7,
    "AIRFRAME_NOSE_OGIVE": 7,         # White/Silver
    "AIRFRAME_BODY_SHROUD": 253,      # Light steel grey
    "AIRFRAME_FINS": 30,              # Orange-amber aerospace fins
    "MOTOR_CASE_WALL": 8,             # Dark steel grey
    "BATES_PROPELLANT_GRAINS": 14,    # Crimson propellant grain stack
    "CHAMBER_CONVERGENT_THROAT": 2,   # Yellow refractory throat
    "FIXED_RAO_CORE_BELL": 4,         # Cyan 80% Rao TOP fixed core
    "PETALS_DEPLOYED_CC_ZRC": 1,      # Red 3D C/C-ZrC radiative shell (ARmax=75)
    "PETALS_PYROGEL_TI_SKIN": 3,      # Green Pyrogel 2250 + Ti-6Al-4V backskin
    "PETALS_STOWED_AR15": 6,          # Magenta toggleable stowed envelope (AR0=15.13)
    "PETAL_HAT_STIFFENERS": 40,       # Gold hat stiffener ribs (4 per petal)
    "LINEAR_GUIDE_RAILS": 5,          # Blue 6 Ti guide rails + 12 roller blocks
    "BALL_SCREWS_AND_DRIVE": 140,     # Cobalt 3 ball screws + double nuts + drive lugs
    "RL10B2_BELT_AND_ACTUATOR": 94,   # Lime/olive master BLDC + Kevlar belt + 3 pulleys + tie ring
    "RL10_DOUBLE_FINGER_SEALS": 210,  # Violet dual-stage inter-petal seals
    "ANNOTATIONS_DATUMS": 252,        # Subtle grey centerlines & datum rings
}


@dataclass
class CadAssemblySpec:
    """Authoritative CAD geometry parameters in millimeters derived from workspace physics."""

    diameter_mm: float
    radius_mm: float
    airframe_length_mm: float
    nose_length_mm: float
    fin_count: int
    fin_root_mm: float
    fin_tip_mm: float
    fin_span_mm: float
    fin_z_aft_mm: float
    at_mm2: float
    r_throat_mm: float
    ar0: float
    r_core_exit_mm: float
    ar_max: float
    r_tip_exit_mm: float
    half_angle_deg: float
    half_angle_rad: float
    theta_n_deg: float
    theta_core_split_deg: float
    theta_exit_lip_deg: float
    core_bell_length_mm: float
    petal_axial_length_mm: float
    petal_slant_stroke_mm: float
    petal_camber_sagitta_mm: float
    petal_arc_radius_mm: float
    cc_shell_thick_mm: float
    pyrogel_thick_mm: float
    ti_skin_thick_mm: float
    hat_count_per_petal: int
    hat_height_mm: float
    hat_thick_mm: float
    hat_crown_mm: float
    hat_flange_mm: float
    grain_count: int
    grain_outer_r_mm: float
    grain_core_r_mm: float
    grain_length_mm: float
    grain_sep_mm: float
    case_wall_thick_mm: float
    plenum_length_mm: float
    screw_dia_mm: float
    screw_length_mm: float
    pulley_radius_mm: float
    belt_span_radius_mm: float
    tie_ring_tube_dia_mm: float
    seal_width_mm: float
    overlap_mm: float


@dataclass
class CadMeshScene:
    """In-memory layered CAD geometry container (triangles + 3D polylines)."""

    spec: CadAssemblySpec
    triangles_by_layer: Dict[str, List[Tri]] = field(default_factory=dict)
    polylines_by_layer: Dict[str, List[Tuple[Poly3D, bool]]] = field(default_factory=dict)
    texts_by_layer: Dict[str, List[Tuple[Vec3, float, str]]] = field(default_factory=dict)

    def add_tri(self, layer: str, p1: Vec3, p2: Vec3, p3: Vec3) -> None:
        self.triangles_by_layer.setdefault(layer, []).append((p1, p2, p3))

    def add_quad(self, layer: str, p1: Vec3, p2: Vec3, p3: Vec3, p4: Vec3) -> None:
        # Split quad (p1, p2, p3, p4) consistently with outward winding
        self.add_tri(layer, p1, p2, p3)
        self.add_tri(layer, p1, p3, p4)

    def add_polyline(self, layer: str, pts: Sequence[Vec3], closed: bool = False) -> None:
        self.polylines_by_layer.setdefault(layer, []).append((list(pts), bool(closed)))

    def add_text(self, layer: str, pos: Vec3, height: float, text: str) -> None:
        self.texts_by_layer.setdefault(layer, []).append((pos, float(height), text))

    def all_triangles(self, exclude_layers: Optional[set] = None) -> List[Tri]:
        out: List[Tri] = []
        skip = exclude_layers or set()
        for layer, tris in self.triangles_by_layer.items():
            if layer not in skip:
                out.extend(tris)
        return out


def extract_authoritative_cad_spec(params: Optional[dict] = None) -> CadAssemblySpec:
    """Compute exact CAD geometry directly from live mission config, BATES design, and Rao kinematics."""
    p = resolve_design_point(dict(params or AUTHORITATIVE_MISSION_PRESET))
    configure_motor_model(p)
    three_ins = compute_three_insert_geometry(p, p["AR0"], p["ARmax"])
    rao_kin = compute_rao_sliding_petal_arc_kinematics(at_m2=p["At"], ar0=p["AR0"], ar_max=p["ARmax"])
    prop_mass = float(p["impulse"]) / (float(p.get("sizingIsp", p["isp"])) * G0)
    bates = bates_design(prop_mass, float(p["burnTime"]))

    d_mm = float(p["diameter"]) * 1000.0
    r_mm = 0.5 * d_mm
    l_mm = float(AIRFRAME_LENGTH_TO_DIAMETER) * d_mm
    l_nose_mm = float(NOSE_LENGTH_FRACTION) * l_mm

    at_mm2 = float(p["At"]) * 1e6
    r_t_mm = float(three_ins["throatRadiusM"]) * 1000.0
    r_0_mm = float(three_ins["rootRadiusM"]) * 1000.0
    r_tip_mm = float(three_ins["tipRadiusM"]) * 1000.0
    half_ang_deg = float(three_ins["halfAngleDeg"])
    half_ang_rad = math.radians(half_ang_deg)

    theta_n = float(rao_kin["theta_inflection_deg"])
    theta_core = float(rao_kin["theta_core_split_deg"])
    theta_exit = float(rao_kin["theta_exit_lip_deg"])
    # Quadratic Rao TOP bell core length matching inflection angle -> core split angle
    tan_mean_core = 0.5 * (math.tan(math.radians(theta_n)) + math.tan(math.radians(theta_core)))
    core_bell_len_mm = (r_0_mm - r_t_mm) / max(tan_mean_core, 1e-6)

    slant_stroke_mm = float(three_ins["slantStrokeM"]) * 1000.0
    petal_axial_mm = slant_stroke_mm * math.cos(half_ang_rad)

    return CadAssemblySpec(
        diameter_mm=d_mm,
        radius_mm=r_mm,
        airframe_length_mm=l_mm,
        nose_length_mm=l_nose_mm,
        fin_count=int(FIN_COUNT),
        fin_root_mm=float(FIN_ROOT_CHORD_TO_DIAMETER) * d_mm,
        fin_tip_mm=float(FIN_TIP_CHORD_TO_DIAMETER) * d_mm,
        fin_span_mm=float(FIN_SPAN_TO_DIAMETER) * d_mm,
        fin_z_aft_mm=20.0,
        at_mm2=at_mm2,
        r_throat_mm=r_t_mm,
        ar0=float(p["AR0"]),
        r_core_exit_mm=r_0_mm,
        ar_max=float(p["ARmax"]),
        r_tip_exit_mm=r_tip_mm,
        half_angle_deg=half_ang_deg,
        half_angle_rad=half_ang_rad,
        theta_n_deg=theta_n,
        theta_core_split_deg=theta_core,
        theta_exit_lip_deg=theta_exit,
        core_bell_length_mm=core_bell_len_mm,
        petal_axial_length_mm=petal_axial_mm,
        petal_slant_stroke_mm=slant_stroke_mm,
        petal_camber_sagitta_mm=float(rao_kin["parabolic_camber_sagitta_mm"]),
        petal_arc_radius_mm=float(rao_kin["constant_curvature_rail_radius_m"]) * 1000.0,
        cc_shell_thick_mm=float(p.get("radiativeShellThicknessM", 0.0022)) * 1000.0,
        pyrogel_thick_mm=float(p.get("pyrogelStandoffThicknessM", 0.0030)) * 1000.0,
        ti_skin_thick_mm=float(_phys_flow.PETAL_SKIN_THICKNESS_NOMINAL_M) * 1000.0,
        hat_count_per_petal=int(_phys_flow.PETAL_HAT_STIFFENER_COUNT),
        hat_height_mm=20.0,
        hat_thick_mm=1.5,
        hat_crown_mm=15.0,
        hat_flange_mm=10.0,
        grain_count=int(bates["N"]),
        grain_outer_r_mm=float(bates["R"]) * 1000.0,
        grain_core_r_mm=float(bates["r0"]) * 1000.0,
        grain_length_mm=float(bates["L"]) * 1000.0,
        grain_sep_mm=float(p.get("grainSeparationM", 0.006)) * 1000.0,
        case_wall_thick_mm=float(p.get("caseWallThicknessM", 0.012)) * 1000.0,
        plenum_length_mm=float(p.get("motorPlenumLengthM", 0.15)) * 1000.0,
        screw_dia_mm=16.0,
        screw_length_mm=340.0,
        pulley_radius_mm=float(p.get("beltPulleyPitchRadiusM", _cfg_presets.RL10B2_BELT_PULLEY_RADIUS_M)) * 1000.0,
        belt_span_radius_mm=float(_cfg_presets.RL10B2_BELT_SPAN_RADIUS_M) * 1000.0,
        tie_ring_tube_dia_mm=25.0,
        seal_width_mm=float(three_ins["sealWidthM"]) * 1000.0,
        overlap_mm=float(three_ins["overlapM"]) * 1000.0,
    )


def _rao_core_profile(spec: CadAssemblySpec, n_pts: int = 18) -> List[Tuple[float, float]]:
    """Return (z_mm, r_inner_mm) along 80% Rao TOP fixed core bell from throat (0, r_t) to (-L_core, r_0)."""
    # Quadratic Bezier tangent to theta_n at throat (0, r_t) and theta_core at exit (-L_core, r_0)
    z0, r0 = 0.0, spec.r_throat_mm
    z2, r2 = -spec.core_bell_length_mm, spec.r_core_exit_mm
    m0 = math.tan(math.radians(spec.theta_n_deg))
    m2 = math.tan(math.radians(spec.theta_core_split_deg))
    # Solve line intersection: r0 + m0*(-z1) = r2 + m2*(z2 - z1) => z1*(m2 - m0) = r0 - r2 - m2*z2
    denom = (m0 - m2) if abs(m0 - m2) > 1e-6 else 1e-6
    # Because z drops linearly from 0 down to z2 (<0), dr/d(-z) = m:
    # P0 + s*(-1, m0) meets P2 - u*(-1, m2):
    # -s = z2 + u  and  r0 + s*m0 = r2 - u*m2 => r0 + s*m0 = r2 + (s + z2)*m2 => s*(m0 - m2) = r2 - r0 + m2*z2
    s = (r2 - r0 + m2 * z2) / denom
    z1 = -s
    r1 = r0 + s * m0
    pts: List[Tuple[float, float]] = []
    for k in range(n_pts):
        t = k / (n_pts - 1)
        mt = 1.0 - t
        z = (mt * mt) * z0 + 2.0 * mt * t * z1 + (t * t) * z2
        r = (mt * mt) * r0 + 2.0 * mt * t * r1 + (t * t) * r2
        pts.append((z, r))
    return pts


def _petal_inner_profile(spec: CadAssemblySpec, stowed: bool = False, n_pts: int = 16) -> List[Tuple[float, float]]:
    """Return (z_mm, r_inner_mm) along one sliding petal inner surface (Rao circular-arc camber)."""
    z_start = -spec.core_bell_length_mm
    z_end = -spec.core_bell_length_mm - spec.petal_axial_length_mm
    r_start = spec.r_core_exit_mm
    r_end = spec.r_tip_exit_mm
    if stowed:
        # Stowed (AR0=15.13): petals translated forward along the shroud clearance bay so exit sits at core lip plane
        shift_z = spec.petal_axial_length_mm * 0.92
        z_start += shift_z
        z_end += shift_z
        r_start += 10.0
        r_end = min(r_end + 10.0, spec.radius_mm - 18.0)
    pts: List[Tuple[float, float]] = []
    for k in range(n_pts):
        t = k / (n_pts - 1)
        # Parabolic camber sagitta (5.81 mm inward bow on 80% Rao arc track)
        camber = 4.0 * t * (1.0 - t) * spec.petal_camber_sagitta_mm
        z = z_start + t * (z_end - z_start)
        r = r_start + t * (r_end - r_start) + camber
        pts.append((z, r))
    return pts


def _revolve_closed_section(
    scene: CadMeshScene,
    layer: str,
    rz_loop: Sequence[Tuple[float, float]],
    theta_start_deg: float = 0.0,
    theta_end_deg: float = 360.0,
    n_seg: int = 36,
    cap_ends: bool = False,
) -> None:
    """Revolve a closed 2D polygon [(z, r), ...] around the Z axis cleanly."""
    t0 = math.radians(theta_start_deg)
    t1 = math.radians(theta_end_deg)
    n_prof = len(rz_loop)
    rings: List[List[Vec3]] = []
    for j in range(n_seg + 1):
        ang = t0 + (t1 - t0) * (j / n_seg)
        ca, sa = math.cos(ang), math.sin(ang)
        rings.append([(r * ca, r * sa, z) for (z, r) in rz_loop])

    for j in range(n_seg):
        r_a = rings[j]
        r_b = rings[j + 1]
        for i in range(n_prof):
            i_next = (i + 1) % n_prof
            p1, p2 = r_a[i], r_a[i_next]
            p3, p4 = r_b[i_next], r_b[i]
            # Collapse zero-radius axis edges cleanly into single triangles
            r_p1 = math.hypot(p1[0], p1[1])
            r_p2 = math.hypot(p2[0], p2[1])
            if r_p1 < 1e-6 and r_p2 < 1e-6:
                continue
            if r_p1 < 1e-6:
                scene.add_tri(layer, p1, p2, p3)
            elif r_p2 < 1e-6:
                scene.add_tri(layer, p1, p2, p4)
            else:
                scene.add_quad(layer, p1, p2, p3, p4)

    if cap_ends and abs(theta_end_deg - theta_start_deg) < 359.9:
        # Ear-fan cap from centroid of rz_loop at both sector end faces
        zc = sum(z for z, _ in rz_loop) / n_prof
        rc = sum(r for _, r in rz_loop) / n_prof
        for ang, flip in ((t0, True), (t1, False)):
            ca, sa = math.cos(ang), math.sin(ang)
            pc = (rc * ca, rc * sa, zc)
            pts = [(r * ca, r * sa, z) for z, r in rz_loop]
            for i in range(n_prof):
                pa, pb = pts[i], pts[(i + 1) % n_prof]
                if flip:
                    scene.add_tri(layer, pc, pb, pa)
                else:
                    scene.add_tri(layer, pc, pa, pb)


def _add_cylinder_between(
    scene: CadMeshScene,
    layer: str,
    p0: Vec3,
    p1: Vec3,
    radius: float,
    n_seg: int = 16,
    cap_ends: bool = True,
) -> None:
    """Create a solid closed cylinder mesh between 3D endpoints p0 and p1."""
    v = np.array(p1, dtype=float) - np.array(p0, dtype=float)
    length = float(np.linalg.norm(v))
    if length < 1e-6:
        return
    u = v / length
    ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)

    c0, c1 = np.array(p0, dtype=float), np.array(p1, dtype=float)
    ring0: List[Vec3] = []
    ring1: List[Vec3] = []
    for j in range(n_seg):
        ang = 2.0 * math.pi * j / n_seg
        off = radius * (math.cos(ang) * e1 + math.sin(ang) * e2)
        q0 = c0 + off
        q1 = c1 + off
        ring0.append((float(q0[0]), float(q0[1]), float(q0[2])))
        ring1.append((float(q1[0]), float(q1[1]), float(q1[2])))

    for j in range(n_seg):
        jn = (j + 1) % n_seg
        scene.add_quad(layer, ring0[j], ring0[jn], ring1[jn], ring1[j])
        if cap_ends:
            scene.add_tri(layer, tuple(c0), ring0[jn], ring0[j])
            scene.add_tri(layer, tuple(c1), ring1[j], ring1[jn])


def _add_extruded_profile(
    scene: CadMeshScene,
    layer: str,
    local_cross_section_uv: Sequence[Tuple[float, float]],
    origin: Vec3,
    u_vec: Vec3,
    v_vec: Vec3,
    w_vec: Vec3,
    length: float,
) -> None:
    """Extrude a 2D closed profile (u, v) along unit axis w_vec over length."""
    o = np.array(origin, dtype=float)
    u = np.array(u_vec, dtype=float)
    v = np.array(v_vec, dtype=float)
    w = np.array(w_vec, dtype=float)
    n = len(local_cross_section_uv)
    base_pts: List[Vec3] = []
    top_pts: List[Vec3] = []
    uc = sum(px for px, _ in local_cross_section_uv) / n
    vc = sum(py for _, py in local_cross_section_uv) / n
    cb = o + uc * u + vc * v
    ct = cb + length * w
    for px, py in local_cross_section_uv:
        pb = o + px * u + py * v
        pt = pb + length * w
        base_pts.append((float(pb[0]), float(pb[1]), float(pb[2])))
        top_pts.append((float(pt[0]), float(pt[1]), float(pt[2])))
    for i in range(n):
        inext = (i + 1) % n
        scene.add_quad(layer, base_pts[i], base_pts[inext], top_pts[inext], top_pts[i])
        scene.add_tri(layer, (float(cb[0]), float(cb[1]), float(cb[2])), base_pts[inext], base_pts[i])
        scene.add_tri(layer, (float(ct[0]), float(ct[1]), float(ct[2])), top_pts[i], top_pts[inext])


def _add_torus(
    scene: CadMeshScene,
    layer: str,
    z_center: float,
    major_r: float,
    minor_r: float,
    n_major: int = 36,
    n_minor: int = 12,
) -> None:
    """Create a closed circular torus (anti-racking tie-ring / Kevlar belt ring)."""
    loop = [
        (
            z_center + minor_r * math.sin(2.0 * math.pi * k / n_minor),
            major_r + minor_r * math.cos(2.0 * math.pi * k / n_minor),
        )
        for k in range(n_minor)
    ]
    _revolve_closed_section(scene, layer, loop, 0.0, 360.0, n_seg=n_major, cap_ends=False)


def _add_fin(scene: CadMeshScene, layer: str, spec: CadAssemblySpec, az_deg: float) -> None:
    """Build one tapered trapezoidal stabilizing fin with hexagonal diamond thickness."""
    ang = math.radians(az_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    tx, ty = -sa, ca  # tangential normal

    r_in = spec.radius_mm - 2.0  # slight root socket into case wall
    r_out = spec.radius_mm + spec.fin_span_mm
    z_aft = spec.fin_z_aft_mm
    z_root_fwd = z_aft + spec.fin_root_mm
    # Standard aft-swept trapezoidal fin: align tip trailing edge slightly forward of aft datum
    z_tip_aft = z_aft + 0.35 * (spec.fin_root_mm - spec.fin_tip_mm)
    z_tip_fwd = z_tip_aft + spec.fin_tip_mm

    t_root = 4.0  # mm half-thickness
    t_tip = 1.5   # mm half-thickness

    # Corners on +side and -side (4 root points -> 4 tip points)
    def pt(r: float, z: float, t: float) -> Vec3:
        return (r * ca + t * tx, r * sa + t * ty, z)

    r_f_p, r_f_m = pt(r_in, z_root_fwd, +t_root), pt(r_in, z_root_fwd, -t_root)
    r_a_p, r_a_m = pt(r_in, z_aft, +t_root), pt(r_in, z_aft, -t_root)
    t_f_p, t_f_m = pt(r_out, z_tip_fwd, +t_tip), pt(r_out, z_tip_fwd, -t_tip)
    t_a_p, t_a_m = pt(r_out, z_tip_aft, +t_tip), pt(r_out, z_tip_aft, -t_tip)

    # Side skins, leading edge, trailing edge, tip cap, root cap
    scene.add_quad(layer, r_a_p, r_f_p, t_f_p, t_a_p)
    scene.add_quad(layer, r_f_m, r_a_m, t_a_m, t_f_m)
    scene.add_quad(layer, r_f_p, r_f_m, t_f_m, t_f_p)
    scene.add_quad(layer, r_a_m, r_a_p, t_a_p, t_a_m)
    scene.add_quad(layer, t_a_p, t_f_p, t_f_m, t_a_m)
    scene.add_quad(layer, r_f_p, r_a_p, r_a_m, r_f_m)


def build_adaptive_rocket_cad_scene(
    spec: Optional[CadAssemblySpec] = None,
    cutaway_sector_deg: float = 270.0,
    deploy_fraction: float = 1.0,
) -> CadMeshScene:
    """Assemble the complete 3D CAD mesh & wireframe scene for the adaptive rocket.

    Using cutaway_sector_deg=270.0 leaves a clean 90-degree cutaway window in the forward
    motor casing/shroud layers (toggleable in AutoCAD) so BATES grains and actuator hardware
    are visible inside, while keeping the full 360-degree geometry in subassemblies.
    """
    if spec is None:
        spec = extract_authoritative_cad_spec()
    scene = CadMeshScene(spec=spec)

    # 1. Convergent Motor Closure Neck & Refractory Throat Assembly (Z = 0..+180 mm)
    # Contoured aft dome tapers sharply from grain OD (163 mm at Z=+180) to throat neck (42 mm at Z=+75..0),
    # providing a spacious annular bay around Z=-133..+140 mm for stowed petals, ball screws & RL10B-2 drive.
    z_plenum_top = max(spec.plenum_length_mm, 180.0)
    r_neck_out = spec.r_throat_mm + 24.0
    conv_profile = [
        (0.0, spec.r_throat_mm),
        (55.0, spec.r_throat_mm + 12.0),
        (115.0, 0.55 * spec.grain_core_r_mm + 0.45 * spec.r_throat_mm),
        (z_plenum_top, spec.grain_core_r_mm),
        (z_plenum_top, spec.grain_outer_r_mm),
        (140.0, spec.grain_outer_r_mm * 0.88),
        (80.0, r_neck_out),
        (0.0, spec.r_throat_mm + 16.0),
    ]
    _revolve_closed_section(scene, "CHAMBER_CONVERGENT_THROAT", conv_profile, 0.0, 360.0, n_seg=36)

    # 2. Fixed Core 80% Rao TOP Bell (Z = 0 down to -core_bell_length_mm)
    inner_core = _rao_core_profile(spec, n_pts=16)
    wall_t = 4.5
    outer_core = [(z, r + wall_t) for z, r in reversed(inner_core)]
    _revolve_closed_section(scene, "FIXED_RAO_CORE_BELL", inner_core + outer_core, 0.0, 360.0, n_seg=36)

    # 3. Solid Motor BATES 6-Grain Stack (Z = +180 mm upwards)
    z_g = z_plenum_top
    for _g_idx in range(spec.grain_count):
        grain_rect = [
            (z_g, spec.grain_core_r_mm),
            (z_g + spec.grain_length_mm, spec.grain_core_r_mm),
            (z_g + spec.grain_length_mm, spec.grain_outer_r_mm),
            (z_g, spec.grain_outer_r_mm),
        ]
        # 270 deg open cutaway so core port and grain stack show cleanly in CAD
        _revolve_closed_section(
            scene,
            "BATES_PROPELLANT_GRAINS",
            grain_rect,
            45.0,
            45.0 + cutaway_sector_deg,
            n_seg=28,
            cap_ends=True,
        )
        z_g += spec.grain_length_mm + spec.grain_sep_mm
    z_motor_top = z_g - spec.grain_sep_mm

    # 4. Motor Case (270-deg cutaway over BATES stack) + Full 360-deg Aft Shroud & Forward Payload Bay
    z_cyl_top = spec.airframe_length_mm - spec.nose_length_mm
    shroud_z0 = -spec.core_bell_length_mm
    shroud_loop = [
        (shroud_z0, spec.radius_mm - 6.0),
        (z_plenum_top * 0.75, spec.radius_mm - 6.0),
        (z_plenum_top * 0.75, spec.radius_mm),
        (shroud_z0, spec.radius_mm),
    ]
    _revolve_closed_section(scene, "AIRFRAME_BODY_SHROUD", shroud_loop, 0.0, 360.0, n_seg=36)
    fwd_body_loop = [
        (z_motor_top, spec.radius_mm - spec.case_wall_thick_mm),
        (z_cyl_top, spec.radius_mm - spec.case_wall_thick_mm),
        (z_cyl_top, spec.radius_mm),
        (z_motor_top, spec.radius_mm),
    ]
    _revolve_closed_section(scene, "AIRFRAME_BODY_SHROUD", fwd_body_loop, 0.0, 360.0, n_seg=36)
    # Forward motor bulkhead dome cap at top of BATES stack
    _revolve_closed_section(
        scene,
        "CHAMBER_CONVERGENT_THROAT",
        [(z_motor_top, 0.0), (z_motor_top + 18.0, 0.0), (z_motor_top + 18.0, spec.grain_outer_r_mm), (z_motor_top, spec.grain_outer_r_mm)],
        0.0,
        360.0,
        n_seg=36,
    )
    _revolve_closed_section(
        scene,
        "MOTOR_CASE_WALL",
        [
            (z_plenum_top * 0.75, spec.grain_outer_r_mm),
            (z_motor_top, spec.grain_outer_r_mm),
            (z_motor_top, spec.radius_mm),
            (z_plenum_top * 0.75, spec.radius_mm),
        ],
        45.0,
        45.0 + cutaway_sector_deg,
        n_seg=32,
        cap_ends=True,
    )

    # 5. Tangent Ogive Nosecone (Z = z_cyl_top .. airframe_length_mm)
    L_n = spec.nose_length_mm
    R_b = spec.radius_mm
    rho_og = (R_b * R_b + L_n * L_n) / (2.0 * R_b)
    n_og = 18
    og_outer: List[Tuple[float, float]] = []
    for k in range(n_og):
        t = k / (n_og - 1)  # 0 at tip, 1 at base
        dx = L_n * (1.0 - t)
        r_local = math.sqrt(max(rho_og * rho_og - dx * dx, 0.0)) + R_b - rho_og
        z_local = z_cyl_top + L_n * (1.0 - t)
        og_outer.append((z_local, max(r_local, 0.0)))
    og_loop = [(spec.airframe_length_mm, 0.0)] + list(reversed(og_outer)) + [(z_cyl_top, max(R_b - 6.0, 0.0))]
    _revolve_closed_section(scene, "AIRFRAME_NOSE_OGIVE", og_loop, 0.0, 360.0, n_seg=36)

    # 6. Three Aerodynamic Stabilizing Fins (placed at 60, 180, 300 deg aligned with rail seams)
    for fin_az in (60.0, 180.0, 300.0):
        _add_fin(scene, "AIRFRAME_FINS", spec, fin_az)

    # 7. Sliding Petals (C/C-ZrC Radiative Shell + Pyrogel/Ti Backskin + Hat Stiffeners)
    f_dep = min(max(float(deploy_fraction), 0.0), 1.0)
    p_dep = _petal_inner_profile(spec, stowed=False, n_pts=14)
    if f_dep >= 0.9999:
        p_inner = p_dep
    else:
        p_sto = _petal_inner_profile(spec, stowed=True, n_pts=14)
        p_inner = [
            ((1.0 - f_dep) * zs + f_dep * zd, (1.0 - f_dep) * rs + f_dep * rd)
            for (zs, rs), (zd, rd) in zip(p_sto, p_dep, strict=True)
        ]
    p_mid = [(z, r + spec.cc_shell_thick_mm) for z, r in reversed(p_inner)]
    p_outer = [(z, r + spec.cc_shell_thick_mm + spec.pyrogel_thick_mm + spec.ti_skin_thick_mm) for z, r in reversed(p_inner)]
    p_mid_fwd = list(reversed(p_mid))

    # Build 3 distinct 120-deg petals (centered at 0, 120, 240 deg) leaving a tiny physical seam gap visual marker
    petal_centers = (0.0, 120.0, 240.0)
    ang_gap_deg = 0.6  # subtle CAD edge break showing 3 separable sliding sectors
    t_total = spec.cc_shell_thick_mm + spec.pyrogel_thick_mm + spec.ti_skin_thick_mm

    for c_deg in petal_centers:
        a0 = c_deg - 60.0 + ang_gap_deg
        a1 = c_deg + 60.0 - ang_gap_deg
        _revolve_closed_section(scene, "PETALS_DEPLOYED_CC_ZRC", p_inner + p_mid, a0, a1, n_seg=12, cap_ends=True)
        _revolve_closed_section(scene, "PETALS_PYROGEL_TI_SKIN", p_mid_fwd + p_outer, a0, a1, n_seg=12, cap_ends=True)

        # 4 Longitudinal Hat Stiffeners on the backskin of each petal
        hat_span_deg = 78.0
        for h_idx in range(spec.hat_count_per_petal):
            frac = (h_idx + 0.5) / spec.hat_count_per_petal - 0.5
            h_az = math.radians(c_deg + frac * hat_span_deg)
            ch, sh = math.cos(h_az), math.sin(h_az)
            z0, r0_in = p_inner[0]
            z1, r1_in = p_inner[-1]
            r0_b = r0_in + t_total
            r1_b = r1_in + t_total
            ax_vec = np.array([(r1_b - r0_b) * ch, (r1_b - r0_b) * sh, z1 - z0])
            ax_len = float(np.linalg.norm(ax_vec))
            w_u = ax_vec / ax_len
            u_tan = np.array([-sh, ch, 0.0])
            v_rad = np.cross(w_u, u_tan)
            if v_rad[0] * ch + v_rad[1] * sh < 0.0:
                v_rad = -v_rad
            # Hat cross section in (tangential u, outward normal v)
            hw_c = 0.5 * spec.hat_crown_mm
            hw_b = hw_c + 4.0
            hh = spec.hat_height_mm
            hat_poly = [(-hw_b, 0.0), (hw_b, 0.0), (hw_c, hh), (-hw_c, hh)]
            origin_h = (r0_b * ch, r0_b * sh, z0)
            _add_extruded_profile(
                scene, "PETAL_HAT_STIFFENERS", hat_poly, origin_h, tuple(u_tan), tuple(v_rad), tuple(w_u), ax_len
            )

    # 8. Stowed Petals AR0=15.13 Envelope (toggleable layer PETALS_STOWED_AR15)
    p_stowed_in = _petal_inner_profile(spec, stowed=True, n_pts=10)
    p_stowed_out = [(z, r + t_total) for z, r in reversed(p_stowed_in)]
    for c_deg in petal_centers:
        _revolve_closed_section(
            scene,
            "PETALS_STOWED_AR15",
            p_stowed_in + p_stowed_out,
            c_deg - 59.0,
            c_deg + 59.0,
            n_seg=10,
            cap_ends=True,
        )

    # 9. Six Linear Guide Rails & 12 Roller Blocks (flanking each 60/180/300 deg seam)
    for seam_deg in (60.0, 180.0, 300.0):
        for offset_deg in (-6.5, +6.5):
            r_az = math.radians(seam_deg + offset_deg)
            cr, sr = math.cos(r_az), math.sin(r_az)
            # Guide rail spans alongside the deployed petal travel envelope inside outer R_body=175 mm
            z_rail_top = 40.0
            z_rail_bot = -spec.core_bell_length_mm - spec.petal_axial_length_mm * 0.92
            r_rail_top = spec.r_core_exit_mm + t_total + 16.0
            r_rail_bot = min(spec.r_tip_exit_mm + t_total + 12.0, spec.radius_mm - 8.0)
            _add_cylinder_between(
                scene,
                "LINEAR_GUIDE_RAILS",
                (r_rail_top * cr, r_rail_top * sr, z_rail_top),
                (r_rail_bot * cr, r_rail_bot * sr, z_rail_bot),
                radius=4.5,
                n_seg=10,
            )
            # Two recirculating roller blocks per rail (G-02, 12 total)
            for rb_t in (0.38, 0.72):
                zm = z_rail_top + rb_t * (z_rail_bot - z_rail_top)
                rm = r_rail_top + rb_t * (r_rail_bot - r_rail_top)
                _add_cylinder_between(
                    scene,
                    "LINEAR_GUIDE_RAILS",
                    (rm * cr, rm * sr, zm + 10.0),
                    (rm * cr, rm * sr, zm - 10.0),
                    radius=8.5,
                    n_seg=8,
                )

    # 10. Three Precision Ball Screws (16 mm), Double Nuts, Forward Drive Lugs, & 6 RL10 Finger Seals
    p0_z, p0_r = p_inner[0]
    p1_z, p1_r = p_inner[-1]
    for c_deg in petal_centers:
        ang = math.radians(c_deg)
        ca, sa = math.cos(ang), math.sin(ang)
        # Screw center sits 22 mm radially outside the petal backskin along petal azimuth
        r_s_top = min(p0_r + t_total + 24.0, spec.belt_span_radius_mm - 2.0)
        r_s_bot = min(p1_r + t_total + 16.0, spec.radius_mm - 12.0)
        z_s_top = 45.0
        z_s_bot = p1_z + 35.0
        # Normalize to authoritative screw length (~340 mm)
        vec_s = np.array([(r_s_bot - r_s_top) * ca, (r_s_bot - r_s_top) * sa, z_s_bot - z_s_top])
        dir_s = vec_s / np.linalg.norm(vec_s)
        pt_top = np.array([r_s_top * ca, r_s_top * sa, z_s_top])
        pt_bot = pt_top + spec.screw_length_mm * dir_s
        _add_cylinder_between(
            scene,
            "BALL_SCREWS_AND_DRIVE",
            tuple(pt_top),
            tuple(pt_bot),
            radius=0.5 * spec.screw_dia_mm,
            n_seg=12,
        )
        # Driven pulley on upper end of ball screw
        _add_cylinder_between(
            scene,
            "RL10B2_BELT_AND_ACTUATOR",
            (r_s_top * ca, r_s_top * sa, z_s_top + 14.0),
            (r_s_top * ca, r_s_top * sa, z_s_top - 4.0),
            radius=spec.pulley_radius_mm,
            n_seg=16,
        )
        # Double Ball Nut + Forward Drive Lug connecting screw to petal root
        nut_frac = 0.14 + 0.42 * f_dep
        nut_center = pt_top + nut_frac * spec.screw_length_mm * dir_s
        _add_cylinder_between(
            scene,
            "BALL_SCREWS_AND_DRIVE",
            tuple(nut_center - 14.0 * dir_s),
            tuple(nut_center + 14.0 * dir_s),
            radius=13.5,
            n_seg=12,
        )
        # Radial drive lug strut inward onto petal backskin
        lug_in = np.array([(nut_center[0] - 26.0 * ca), (nut_center[1] - 26.0 * sa), nut_center[2]])
        _add_cylinder_between(scene, "BALL_SCREWS_AND_DRIVE", tuple(nut_center), tuple(lug_in), radius=7.0, n_seg=8)

    # 11. RL10B-2 Single-Master BLDC Motor + Kevlar Synchronous Belt Ring + Anti-Racking Tie-Ring
    # Single Master BLDC Motor offset at azimuth 60 deg
    m_az = math.radians(60.0)
    r_mot = spec.belt_span_radius_mm - 26.0
    _add_cylinder_between(
        scene,
        "RL10B2_BELT_AND_ACTUATOR",
        (r_mot * math.cos(m_az), r_mot * math.sin(m_az), 130.0),
        (r_mot * math.cos(m_az), r_mot * math.sin(m_az), 45.0),
        radius=22.0,
        n_seg=16,
    )
    # Kevlar synchronous cogged belt spanning the 3 driven pulleys + master pulley
    _add_torus(scene, "RL10B2_BELT_AND_ACTUATOR", z_center=50.0, major_r=spec.belt_span_radius_mm - 12.0, minor_r=4.5, n_major=36, n_minor=8)
    # Anti-Racking Tubular Tie-Ring (G-03: 25 mm OD ring stabilizing aft actuator bulkhead)
    _add_torus(
        scene,
        "RL10B2_BELT_AND_ACTUATOR",
        z_center=-spec.core_bell_length_mm + 12.0,
        major_r=spec.radius_mm - 18.0,
        minor_r=0.5 * spec.tie_ring_tube_dia_mm,
        n_major=36,
        n_minor=12,
    )

    # 12. Dual-Stage RL10 Double-Finger Seals (6 longitudinal finger seals along seams at 60, 180, 300 deg)
    for seam_deg in (60.0, 180.0, 300.0):
        for lip_deg in (-0.45, +0.45):
            sa_rad = math.radians(seam_deg + lip_deg)
            cs, ss = math.cos(sa_rad), math.sin(sa_rad)
            for k in range(len(p_inner) - 1):
                za, ra = p_inner[k]
                zb, rb = p_inner[k + 1]
                r_ma, r_mb = ra + 2.5, rb + 2.5
                _add_cylinder_between(
                    scene,
                    "RL10_DOUBLE_FINGER_SEALS",
                    (r_ma * cs, r_ma * ss, za),
                    (r_mb * cs, r_mb * ss, zb),
                    radius=0.5 * spec.seal_width_mm,
                    n_seg=6,
                    cap_ends=True,
                )

    # 13. Wireframe Datum Centerline & Reference Annotations
    scene.add_polyline(
        "ANNOTATIONS_DATUMS",
        [(0.0, 0.0, -spec.core_bell_length_mm - spec.petal_axial_length_mm - 80.0), (0.0, 0.0, spec.airframe_length_mm + 80.0)],
        closed=False,
    )
    scene.add_text("ANNOTATIONS_DATUMS", (spec.radius_mm + 80.0, 0.0, spec.airframe_length_mm - 200.0), 32.0,
                   f"AR75 ADAPTIVE ROCKET (D={spec.diameter_mm:.0f}mm, L={spec.airframe_length_mm:.0f}mm)")
    scene.add_text("ANNOTATIONS_DATUMS", (spec.r_tip_exit_mm + 90.0, 0.0, -spec.core_bell_length_mm - spec.petal_axial_length_mm), 24.0,
                   f"ARmax={spec.ar_max:.1f} DEPLOYED (R_tip={spec.r_tip_exit_mm:.2f}mm)")
    return scene


def write_dxf(
    scene: CadMeshScene,
    out_path: pathlib.Path,
    layers_filter: Optional[set] = None,
    layer_colors: Optional[Dict[str, int]] = None,
    frozen_layers: Optional[set] = None,
) -> pathlib.Path:
    """Export the 3D scene to valid AutoCAD AC1009 ASCII DXF with named color-coded layers."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    palette = layer_colors if layer_colors is not None else CAD_LAYERS
    frozen = frozen_layers if frozen_layers is not None else {"PETALS_STOWED_AR15"}
    tris_by_layer = {
        k: v for k, v in scene.triangles_by_layer.items() if layers_filter is None or k in layers_filter
    }
    polys_by_layer = {
        k: v for k, v in scene.polylines_by_layer.items() if layers_filter is None or k in layers_filter
    }
    texts_by_layer = {
        k: v for k, v in scene.texts_by_layer.items() if layers_filter is None or k in layers_filter
    }
    used_layers = sorted(set(tris_by_layer) | set(polys_by_layer) | set(texts_by_layer) | {"0"})

    all_pts = [p for tris in tris_by_layer.values() for tri in tris for p in tri]
    if all_pts:
        xs = [p[0] for p in all_pts]
        ys = [p[1] for p in all_pts]
        zs = [p[2] for p in all_pts]
        extmin = (min(xs), min(ys), min(zs))
        extmax = (max(xs), max(ys), max(zs))
    else:
        extmin = (-500.0, -500.0, -500.0)
        extmax = (500.0, 500.0, 4300.0)

    lines: List[str] = [
        # HEADER
        "0", "SECTION",
        "2", "HEADER",
        "9", "$ACADVER", "1", "AC1009",
        "9", "$MEASUREMENT", "70", "1",
        "9", "$LUNITS", "70", "2",
        "9", "$LUPREC", "70", "3",
        "9", "$EXTMIN", "10", f"{extmin[0]:.3f}", "20", f"{extmin[1]:.3f}", "30", f"{extmin[2]:.3f}",
        "9", "$EXTMAX", "10", f"{extmax[0]:.3f}", "20", f"{extmax[1]:.3f}", "30", f"{extmax[2]:.3f}",
        "0", "ENDSEC",
        # TABLES
        "0", "SECTION",
        "2", "TABLES",
        "0", "TABLE", "2", "LTYPE", "70", "1",
        "0", "LTYPE", "2", "CONTINUOUS", "70", "64", "3", "Solid line", "72", "65", "73", "0", "40", "0.0",
        "0", "ENDTAB",
        "0", "TABLE", "2", "LAYER", "70", str(len(used_layers)),
    ]
    for lname in used_layers:
        aci = palette.get(lname, 7)
        # Freeze reference envelope layers by default so user sees deployed state first and can toggle cleanly
        flag = "1" if lname in frozen else "0"
        lines.extend([
            "0", "LAYER",
            "2", lname,
            "70", flag,
            "62", str(aci),
            "6", "CONTINUOUS",
        ])
    lines.extend(["0", "ENDTAB", "0", "ENDSEC", "0", "SECTION", "2", "ENTITIES"])

    for lname in sorted(tris_by_layer):
        for p1, p2, p3 in tris_by_layer[lname]:
            lines.extend([
                "0", "3DFACE",
                "8", lname,
                "10", f"{p1[0]:.4f}", "20", f"{p1[1]:.4f}", "30", f"{p1[2]:.4f}",
                "11", f"{p2[0]:.4f}", "21", f"{p2[1]:.4f}", "31", f"{p2[2]:.4f}",
                "12", f"{p3[0]:.4f}", "22", f"{p3[1]:.4f}", "32", f"{p3[2]:.4f}",
                "13", f"{p3[0]:.4f}", "23", f"{p3[1]:.4f}", "33", f"{p3[2]:.4f}",
            ])

    for lname in sorted(polys_by_layer):
        for pts, closed in polys_by_layer[lname]:
            pflag = 9 if closed else 8
            lines.extend([
                "0", "POLYLINE",
                "8", lname,
                "66", "1",
                "10", "0.0", "20", "0.0", "30", "0.0",
                "70", str(pflag),
            ])
            for pt in pts:
                lines.extend([
                    "0", "VERTEX",
                    "8", lname,
                    "10", f"{pt[0]:.4f}", "20", f"{pt[1]:.4f}", "30", f"{pt[2]:.4f}",
                    "70", "32",
                ])
            lines.extend(["0", "SEQEND"])

    for lname in sorted(texts_by_layer):
        for pos, h, txt in texts_by_layer[lname]:
            lines.extend([
                "0", "TEXT",
                "8", lname,
                "10", f"{pos[0]:.4f}", "20", f"{pos[1]:.4f}", "30", f"{pos[2]:.4f}",
                "40", f"{h:.2f}",
                "1", txt,
            ])

    lines.extend(["0", "ENDSEC", "0", "EOF", ""])
    out_path.write_text("\n".join(lines), encoding="ascii")
    return out_path


def write_autocad_3dsolid_script(spec: CadAssemblySpec, out_path: pathlib.Path) -> pathlib.Path:
    """Emit a version-safe native AutoCAD Script (.scr) that constructs true ACIS 3DSOLIDs."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    core_pts = _rao_core_profile(spec, n_pts=14)
    petal_pts = _petal_inner_profile(spec, stowed=False, n_pts=12)
    t_tot = spec.cc_shell_thick_mm + spec.pyrogel_thick_mm + spec.ti_skin_thick_mm
    z_cyl_top = spec.airframe_length_mm - spec.nose_length_mm
    z_plenum_top = max(spec.plenum_length_mm, 180.0)

    cmd: List[str] = [
        "; AutoCAD 3DSOLID parametric builder for AR75 Adaptive Sliding-Petal Rocket (Units: mm)",
        "; Usage in AutoCAD: Open a blank metric 3D drawing -> run SCRIPT -> select this file.",
        "_CMDECHO 0",
        "_OSMODE 0",
        "_ORTHOMODE 0",
        "_UCS _W",
    ]
    for lname, aci in CAD_LAYERS.items():
        if lname != "0":
            cmd.append(f"_-LAYER _M {lname} _C {aci} {lname} ")

    # 1. Fuselage outer case / aft shroud / payload bay (closed section revolved 360 deg around Z)
    cmd.extend([
        "_UCS _X 90",
        "_-LAYER _S MOTOR_CASE_WALL ",
        "_PLINE",
        f"{spec.grain_outer_r_mm:.3f},{-spec.core_bell_length_mm:.3f}",
        f"{spec.radius_mm:.3f},{-spec.core_bell_length_mm:.3f}",
        f"{spec.radius_mm:.3f},{z_cyl_top:.3f}",
        f"{spec.grain_outer_r_mm:.3f},{z_cyl_top:.3f}",
        "_C",
        "_REVOLVE _L  0,0 0,1 360",
    ])

    # 2. Tangent ogive nosecone (base r=R_b at z_cyl_top tapering smoothly to r=0 at z=4200 mm)
    L_n, R_b = spec.nose_length_mm, spec.radius_mm
    rho_og = (R_b * R_b + L_n * L_n) / (2.0 * R_b)
    cmd.extend(["_-LAYER _S AIRFRAME_NOSE_OGIVE ", "_PLINE", f"0.000,{z_cyl_top:.3f}"])
    for k in range(17):
        dx = L_n * (k / 16.0)
        r_loc = math.sqrt(max(rho_og * rho_og - dx * dx, 0.0)) + R_b - rho_og
        z_loc = z_cyl_top + dx
        if k == 16:
            r_loc = 0.0
        cmd.append(f"{r_loc:.3f},{z_loc:.3f}")
    cmd.extend(["_C", "_REVOLVE _L  0,0 0,1 360"])

    # 3. Fixed 80% Rao TOP Core Bell (_REVOLVE 360)
    cmd.extend(["_-LAYER _S FIXED_RAO_CORE_BELL ", "_PLINE"])
    for z, r in core_pts:
        cmd.append(f"{r:.3f},{z:.3f}")
    for z, r in reversed(core_pts):
        cmd.append(f"{r + 4.5:.3f},{z:.3f}")
    cmd.extend(["_C", "_REVOLVE _L  0,0 0,1 360"])

    # 4. 3 Deployed Sliding Petals (explicit UCS Z rotation per petal avoids -ARRAY version differences)
    cmd.extend(["_-LAYER _S PETALS_DEPLOYED_CC_ZRC "])
    for az_deg in (-59.0, 61.0, 181.0):
        cmd.extend(["_UCS _W", f"_UCS _Z {az_deg:.1f}", "_UCS _X 90", "_PLINE"])
        for z, r in petal_pts:
            cmd.append(f"{r:.3f},{z:.3f}")
        for z, r in reversed(petal_pts):
            cmd.append(f"{r + t_tot:.3f},{z:.3f}")
        cmd.extend(["_C", "_REVOLVE _L  0,0 0,1 118"])

    # 5. 6 BATES Propellant Grains (270 deg cutaway so internal bore is visible)
    cmd.extend(["_UCS _W", "_UCS _X 90", "_-LAYER _S BATES_PROPELLANT_GRAINS "])
    zg = z_plenum_top
    for _ in range(spec.grain_count):
        cmd.extend([
            "_PLINE",
            f"{spec.grain_core_r_mm:.3f},{zg:.3f}",
            f"{spec.grain_outer_r_mm:.3f},{zg:.3f}",
            f"{spec.grain_outer_r_mm:.3f},{zg + spec.grain_length_mm:.3f}",
            f"{spec.grain_core_r_mm:.3f},{zg + spec.grain_length_mm:.3f}",
            "_C",
            "_REVOLVE _L  0,0 0,1 270",
        ])
        zg += spec.grain_length_mm + spec.grain_sep_mm

    # 6. 3 Trapezoidal Fins (explicit per-azimuth _EXTRUDE around Z)
    z_aft = spec.fin_z_aft_mm
    z_tip_aft = z_aft + 0.35 * (spec.fin_root_mm - spec.fin_tip_mm)
    cmd.extend(["_-LAYER _S AIRFRAME_FINS "])
    for fin_az in (60.0, 180.0, 300.0):
        cmd.extend([
            "_UCS _W",
            f"_UCS _Z {fin_az:.1f}",
            "_UCS _X 90",
            "_PLINE",
            f"{spec.radius_mm - 2.0:.3f},{z_aft:.3f}",
            f"{spec.radius_mm + spec.fin_span_mm:.3f},{z_tip_aft:.3f}",
            f"{spec.radius_mm + spec.fin_span_mm:.3f},{z_tip_aft + spec.fin_tip_mm:.3f}",
            f"{spec.radius_mm - 2.0:.3f},{z_aft + spec.fin_root_mm:.3f}",
            "_C",
            "_EXTRUDE _L  6.000",
        ])

    # 7. Actuator Tie-Ring, Kevlar Belt, Master Motor, & 3 Inclined Ball Screws
    cmd.extend(["_UCS _W", "_-LAYER _S RL10B2_BELT_AND_ACTUATOR "])
    cmd.append(f"_TORUS 0,0,{-spec.core_bell_length_mm + 12.0:.3f} {spec.radius_mm - 18.0:.3f} {0.5 * spec.tie_ring_tube_dia_mm:.3f}")
    cmd.append(f"_TORUS 0,0,50.000 {spec.belt_span_radius_mm - 12.0:.3f} 4.500")
    m_az = math.radians(60.0)
    r_mot = spec.belt_span_radius_mm - 26.0
    cmd.append(f"_CYLINDER {r_mot * math.cos(m_az):.3f},{r_mot * math.sin(m_az):.3f},45.000 22.000 85.000")

    p0_z, p0_r = petal_pts[0]
    p1_z, p1_r = petal_pts[-1]
    r_s_top = min(p0_r + t_tot + 24.0, spec.belt_span_radius_mm - 2.0)
    r_s_bot = min(p1_r + t_tot + 16.0, spec.radius_mm - 12.0)
    cmd.extend(["_-LAYER _S BALL_SCREWS_AND_DRIVE "])
    for c_deg in (0.0, 120.0, 240.0):
        ang = math.radians(c_deg)
        ca, sa = math.cos(ang), math.sin(ang)
        cmd.append(
            f"_CYLINDER {r_s_top * ca:.3f},{r_s_top * sa:.3f},45.000 {0.5 * spec.screw_dia_mm:.3f} "
            f"_A {r_s_bot * ca:.3f},{r_s_bot * sa:.3f},{p1_z + 35.0:.3f}"
        )

    cmd.extend([
        "_-VIEW _SWISO",
        "_ZOOM _E",
        "_SHADEMODE _C",
        "_CMDECHO 1",
        "",
    ])
    out_path.write_text("\n".join(cmd), encoding="ascii")
    return out_path


def write_binary_stl(tris: Sequence[Tri], out_path: pathlib.Path, header_text: str = "AR75 Adaptive Nozzle CAD") -> pathlib.Path:
    """Write a watertight binary STL file from triangle tuples."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hdr = header_text.encode("ascii", errors="ignore")[:80].ljust(80, b" ")
    buf = bytearray(hdr)
    buf.extend(struct.pack("<I", len(tris)))
    for p1, p2, p3 in tris:
        v1 = np.array(p2, dtype=np.float32) - np.array(p1, dtype=np.float32)
        v2 = np.array(p3, dtype=np.float32) - np.array(p1, dtype=np.float32)
        n = np.cross(v1, v2)
        norm = float(np.linalg.norm(n))
        if norm > 1e-12:
            n = n / norm
        else:
            n = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        buf.extend(struct.pack(
            "<12fH",
            float(n[0]), float(n[1]), float(n[2]),
            float(p1[0]), float(p1[1]), float(p1[2]),
            float(p2[0]), float(p2[1]), float(p2[2]),
            float(p3[0]), float(p3[1]), float(p3[2]),
            0,
        ))
    out_path.write_bytes(bytes(buf))
    return out_path


def write_step(
    tris: Sequence[Tri],
    out_path: pathlib.Path,
    product_name: str = "AR75_Adaptive_Nozzle",
) -> pathlib.Path:
    """Write a compliant ISO 10303-21 AP214 STEP B-Rep faceted solid file from triangles (units: mm)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in product_name)[:64] or "AR75_CAD"

    eid = 20

    def _next() -> int:
        nonlocal eid
        eid += 1
        return eid

    lines: List[str] = [
        "ISO-10303-21;",
        "HEADER;",
        f"FILE_DESCRIPTION(('STEP AP214 Faceted B-Rep Solid ({safe_name})'),'2;1');",
        f"FILE_NAME('{out_path.name}','2026-12-05T00:00:00',('AR75 Workbench'),('Adaptive Nozzle Studio'),'Python STEP AP214 Writer','','');",
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));",
        "ENDSEC;",
        "DATA;",
        "#1=APPLICATION_CONTEXT('automotive design');",
        "#2=APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#1);",
        "#3=PRODUCT_CONTEXT('',#1,'mechanical');",
        f"#4=PRODUCT('{safe_name}','{safe_name}','',(#3));",
        "#5=PRODUCT_DEFINITION_FORMATION('','',#4);",
        "#6=PRODUCT_DEFINITION_CONTEXT('part definition',#1,'design');",
        "#7=PRODUCT_DEFINITION('design','',#5,#6);",
        "#8=PRODUCT_DEFINITION_SHAPE('','',#7);",
        "#9=(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.));",
        "#10=(NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.));",
        "#11=(NAMED_UNIT(*) SOLID_ANGLE_UNIT() SI_UNIT($,.STERADIAN.));",
        "#12=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.0E-4),#9,'distance_accuracy_value','confusion accuracy');",
        "#13=(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#12)) GLOBAL_UNIT_ASSIGNED_CONTEXT((#9,#10,#11)) REPRESENTATION_CONTEXT('Context3D','3D Context'));",
        "#14=CARTESIAN_POINT('',(0.,0.,0.));",
        "#15=DIRECTION('',(0.,0.,1.));",
        "#16=DIRECTION('',(1.,0.,0.));",
        "#17=AXIS2_PLACEMENT_3D('Origin',#14,#15,#16);",
    ]

    v_map: Dict[Tuple[float, float, float], int] = {}
    cp_map: Dict[Tuple[float, float, float], int] = {}
    edge_map: Dict[Tuple[int, int], int] = {}
    face_ids: List[int] = []

    def _get_vertex(pt: Vec3) -> Tuple[int, int]:
        key = (round(float(pt[0]), 4), round(float(pt[1]), 4), round(float(pt[2]), 4))
        if key not in v_map:
            cp_id = _next()
            vp_id = _next()
            lines.append(f"#{cp_id}=CARTESIAN_POINT('',({key[0]:.4f},{key[1]:.4f},{key[2]:.4f}));")
            lines.append(f"#{vp_id}=VERTEX_POINT('',#{cp_id});")
            cp_map[key] = cp_id
            v_map[key] = vp_id
        return v_map[key], cp_map[key]

    def _get_edge(va: int, vb: int, pa: Tuple[float, float, float], pb: Tuple[float, float, float]) -> Tuple[int, str]:
        if (va, vb) in edge_map:
            return edge_map[(va, vb)], ".T."
        if (vb, va) in edge_map:
            return edge_map[(vb, va)], ".F."
        dx, dy, dz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]
        elen = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
        ux, uy, uz = dx / elen, dy / elen, dz / elen
        p0_id = cp_map[pa]
        d_id = _next()
        vec_id = _next()
        ln_id = _next()
        ec_id = _next()
        lines.append(f"#{d_id}=DIRECTION('',({ux:.6f},{uy:.6f},{uz:.6f}));")
        lines.append(f"#{vec_id}=VECTOR('',#{d_id},1.0);")
        lines.append(f"#{ln_id}=LINE('',#{p0_id},#{vec_id});")
        lines.append(f"#{ec_id}=EDGE_CURVE('',#{va},#{vb},#{ln_id},.T.);")
        edge_map[(va, vb)] = ec_id
        return ec_id, ".T."

    for p1, p2, p3 in tris:
        k1 = (round(float(p1[0]), 4), round(float(p1[1]), 4), round(float(p1[2]), 4))
        k2 = (round(float(p2[0]), 4), round(float(p2[1]), 4), round(float(p2[2]), 4))
        k3 = (round(float(p3[0]), 4), round(float(p3[1]), 4), round(float(p3[2]), 4))
        if k1 == k2 or k2 == k3 or k1 == k3:
            continue
        ax, ay, az = k2[0] - k1[0], k2[1] - k1[1], k2[2] - k1[2]
        bx, by, bz = k3[0] - k1[0], k3[1] - k1[1], k3[2] - k1[2]
        nx = ay * bz - az * by
        ny = az * bx - ax * bz
        nz = ax * by - ay * bx
        n_len = math.sqrt(nx * nx + ny * ny + nz * nz)
        a_len = math.sqrt(ax * ax + ay * ay + az * az)
        if n_len < 1e-8 or a_len < 1e-8:
            continue
        nx, ny, nz = nx / n_len, ny / n_len, nz / n_len
        rx, ry, rz = ax / a_len, ay / a_len, az / a_len

        v1, cp1 = _get_vertex(k1)
        v2, _ = _get_vertex(k2)
        v3, _ = _get_vertex(k3)

        e1_id, e1_dir = _get_edge(v1, v2, k1, k2)
        e2_id, e2_dir = _get_edge(v2, v3, k2, k3)
        e3_id, e3_dir = _get_edge(v3, v1, k3, k1)

        dn_id = _next()
        dr_id = _next()
        ax_id = _next()
        pl_id = _next()
        oe1_id = _next()
        oe2_id = _next()
        oe3_id = _next()
        el_id = _next()
        fob_id = _next()
        af_id = _next()

        lines.append(f"#{dn_id}=DIRECTION('',({nx:.6f},{ny:.6f},{nz:.6f}));")
        lines.append(f"#{dr_id}=DIRECTION('',({rx:.6f},{ry:.6f},{rz:.6f}));")
        lines.append(f"#{ax_id}=AXIS2_PLACEMENT_3D('',#{cp1},#{dn_id},#{dr_id});")
        lines.append(f"#{pl_id}=PLANE('',#{ax_id});")
        lines.append(f"#{oe1_id}=ORIENTED_EDGE('',*,*,#{e1_id},{e1_dir});")
        lines.append(f"#{oe2_id}=ORIENTED_EDGE('',*,*,#{e2_id},{e2_dir});")
        lines.append(f"#{oe3_id}=ORIENTED_EDGE('',*,*,#{e3_id},{e3_dir});")
        lines.append(f"#{el_id}=EDGE_LOOP('',(#{oe1_id},#{oe2_id},#{oe3_id}));")
        lines.append(f"#{fob_id}=FACE_OUTER_BOUND('',#{el_id},.T.);")
        lines.append(f"#{af_id}=ADVANCED_FACE('',(#{fob_id}),#{pl_id},.T.);")
        face_ids.append(af_id)

    shell_id = _next()
    brep_id = _next()
    shape_rep_id = _next()
    rel_id = _next()
    face_refs = ",".join(f"#{fid}" for fid in face_ids)
    lines.extend([
        f"#{shell_id}=CLOSED_SHELL('',({face_refs}));",
        f"#{brep_id}=MANIFOLD_SOLID_BREP('{safe_name}',#{shell_id});",
        f"#{shape_rep_id}=ADVANCED_BREP_SHAPE_REPRESENTATION('{safe_name}',(#{brep_id},#17),#13);",
        f"#{rel_id}=SHAPE_DEFINITION_REPRESENTATION(#8,#{shape_rep_id});",
        "ENDSEC;",
        "END-ISO-10303-21;",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="ascii")
    return out_path


def render_cad_engineering_views(scene: CadMeshScene, out_path: pathlib.Path) -> pathlib.Path:
    """Render a multi-panel 3D isometric + dimensioned orthographic blueprint PNG for visual inspection."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    out_path.parent.mkdir(parents=True, exist_ok=True)
    spec = scene.spec

    fig = plt.figure(figsize=(18, 11), dpi=160, facecolor="#0e141b")
    fig.suptitle(
        f"AR75 Adaptive 3-Sliding-Petal Sounding Rocket — Authoritative 3D CAD Blueprint "
        f"(D={spec.diameter_mm:.0f} mm, L={spec.airframe_length_mm:.0f} mm, AR0={spec.ar0:.2f} -> ARmax={spec.ar_max:.1f})",
        color="#f0f4f8",
        fontsize=13.5,
        fontweight="bold",
        y=0.97,
    )

    layer_rgba = {
        "AIRFRAME_NOSE_OGIVE": (0.86, 0.89, 0.94, 0.85),
        "AIRFRAME_BODY_SHROUD": (0.62, 0.67, 0.73, 0.72),
        "MOTOR_CASE_WALL": (0.42, 0.48, 0.54, 0.55),
        "BATES_PROPELLANT_GRAINS": (0.82, 0.25, 0.24, 0.88),
        "CHAMBER_CONVERGENT_THROAT": (0.95, 0.78, 0.18, 0.92),
        "AIRFRAME_FINS": (0.94, 0.52, 0.14, 0.92),
        "FIXED_RAO_CORE_BELL": (0.20, 0.76, 0.88, 0.92),
        "PETALS_DEPLOYED_CC_ZRC": (0.90, 0.26, 0.26, 0.92),
        "PETALS_PYROGEL_TI_SKIN": (0.26, 0.74, 0.44, 0.75),
        "PETAL_HAT_STIFFENERS": (0.96, 0.78, 0.24, 0.95),
        "LINEAR_GUIDE_RAILS": (0.30, 0.56, 0.95, 0.95),
        "BALL_SCREWS_AND_DRIVE": (0.45, 0.82, 0.98, 0.95),
        "RL10B2_BELT_AND_ACTUATOR": (0.62, 0.90, 0.28, 0.95),
        "RL10_DOUBLE_FINGER_SEALS": (0.78, 0.46, 0.94, 0.95),
    }

    def _plot_3d(
        ax,
        z_min: float,
        z_max: float,
        r_lim: float,
        elev: float,
        azim: float,
        title: str,
        swap_z_to_x: bool = False,
        exclude_layers: Optional[set] = None,
    ):
        ax.set_facecolor("#111922")
        skip = exclude_layers or set()
        for lname, rgba in layer_rgba.items():
            if lname in skip:
                continue
            tris = scene.triangles_by_layer.get(lname, [])
            if not tris:
                continue
            clipped = [
                [
                    (p[2], p[0], p[1]) if swap_z_to_x else p
                    for p in tri
                ]
                for tri in tris
                if any(z_min <= p[2] <= z_max for p in tri)
            ]
            if not clipped:
                continue
            coll = Poly3DCollection(
                clipped,
                facecolors=[rgba],
                edgecolors=[(rgba[0] * 0.55, rgba[1] * 0.55, rgba[2] * 0.55, 0.28)],
                linewidths=0.35,
            )
            ax.add_collection3d(coll)

        if swap_z_to_x:
            ax.set_xlim(z_min, z_max)
            ax.set_ylim(-r_lim, r_lim)
            ax.set_zlim(-r_lim, r_lim)
            ax.set_box_aspect((z_max - z_min, 2 * r_lim, 2 * r_lim))
            ax.set_xlabel("Axial Z (mm)", color="#cbd5e1", fontsize=8.5)
            ax.set_ylabel("X (mm)", color="#cbd5e1", fontsize=8.5)
            ax.set_zlabel("Y (mm)", color="#cbd5e1", fontsize=8.5)
        else:
            ax.set_xlim(-r_lim, r_lim)
            ax.set_ylim(-r_lim, r_lim)
            ax.set_zlim(z_min, z_max)
            ax.set_box_aspect((2 * r_lim, 2 * r_lim, z_max - z_min))
            ax.set_xlabel("X (mm)", color="#cbd5e1", fontsize=8.0)
            ax.set_ylabel("Y (mm)", color="#cbd5e1", fontsize=8.0)
            ax.set_zlabel("Axial Z (mm)", color="#cbd5e1", fontsize=8.0)
        ax.view_init(elev=elev, azim=azim)
        ax.tick_params(colors="#94a3b8", labelsize=7.0)
        ax.set_title(title, color="#e2e8f0", fontsize=10.5, pad=8)

    # Panel 1: Full Rocket 3D Isometric Cutaway (horizontal orientation for high screen fill)
    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    _plot_3d(ax1, -480.0, spec.airframe_length_mm + 80.0, 1080.0, elev=22, azim=-58,
             title="Full 4.20 m Rocket Assembly (BATES 6-Grain Cutaway + Deployed Fins)", swap_z_to_x=True)

    # Panel 2: Deployed ARmax=75 Adaptive Nozzle + RL10B-2 Actuator 3D Zoom (clean nozzle-only isolation)
    ax2 = fig.add_subplot(2, 2, 2, projection="3d")
    _plot_3d(
        ax2,
        -450.0,
        200.0,
        200.0,
        elev=18,
        azim=-42,
        title="Deployed Nozzle Subassembly (Rao Core + 3 Petals + Hat Ribs + Screws + Belt)",
        swap_z_to_x=False,
        exclude_layers={"AIRFRAME_FINS", "MOTOR_CASE_WALL", "BATES_PROPELLANT_GRAINS", "AIRFRAME_NOSE_OGIVE"},
    )

    # Panel 3: Exact Longitudinal Nozzle Cross-Section (2D CAD Detail with Dimensions)
    ax3 = fig.add_subplot(2, 2, 3, facecolor="#111922")
    core_p = _rao_core_profile(spec, n_pts=24)
    pet_p = _petal_inner_profile(spec, stowed=False, n_pts=24)
    sto_p = _petal_inner_profile(spec, stowed=True, n_pts=14)
    cz = [p[0] for p in core_p]
    cr = [p[1] for p in core_p]
    pz = [p[0] for p in pet_p]
    pr = [p[1] for p in pet_p]
    sz = [p[0] for p in sto_p]
    sr = [p[1] for p in sto_p]
    neck_z = [0.0, 80.0, 140.0, max(spec.plenum_length_mm, 180.0)]
    neck_r = [spec.r_throat_mm + 16.0, spec.r_throat_mm + 24.0, spec.grain_outer_r_mm * 0.88, spec.grain_outer_r_mm]
    for sgn in (1.0, -1.0):
        ax3.plot(cz, [sgn * x for x in cr], color="#38bdf8", lw=2.3, label="Fixed 80% Rao Core (AR0=15.13)" if sgn > 0 else None)
        ax3.plot(pz, [sgn * x for x in pr], color="#ef4444", lw=2.5, label="Deployed Petal C/C-ZrC + Pyrogel (ARmax=75)" if sgn > 0 else None)
        ax3.plot(pz, [sgn * (x + spec.cc_shell_thick_mm + spec.pyrogel_thick_mm + spec.ti_skin_thick_mm + spec.hat_height_mm) for x in pr],
                 color="#eab308", lw=1.2, ls="--", label="Hat Stiffener Envelope (+20 mm)" if sgn > 0 else None)
        ax3.plot(sz, [sgn * x for x in sr], color="#e879f9", lw=1.5, ls=":", label="Stowed Petal Envelope (inside shroud)" if sgn > 0 else None)
        ax3.plot(neck_z, [sgn * x for x in neck_r], color="#facc15", lw=1.3, alpha=0.85, label="Aft Motor Dome Neck Outer" if sgn > 0 else None)
        ax3.plot([-spec.core_bell_length_mm, spec.airframe_length_mm * 0.08], [sgn * spec.radius_mm, sgn * spec.radius_mm],
                 color="#94a3b8", lw=2.0, label="Airframe OD (R=175 mm)" if sgn > 0 else None)
    ax3.axvline(0.0, color="#facc15", lw=1.0, ls="-.", alpha=0.8)
    ax3.text(6.0, 12.0, f"Throat Z=0\nRt={spec.r_throat_mm:.2f} mm", color="#facc15", fontsize=8)
    ax3.annotate(f"R0={spec.r_core_exit_mm:.2f} mm\n(AR0={spec.ar0:.2f})", xy=(-spec.core_bell_length_mm, spec.r_core_exit_mm),
                 xytext=(-230, 128), color="#38bdf8", fontsize=8, arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=1.0))
    ax3.annotate(f"R_tip={spec.r_tip_exit_mm:.2f} mm\n(ARmax={spec.ar_max:.1f})", xy=(pz[-1], pr[-1]),
                 xytext=(-390, 185), color="#ef4444", fontsize=8, arrowprops=dict(arrowstyle="->", color="#ef4444", lw=1.0))
    ax3.axhline(0.0, color="#64748b", lw=0.8, ls=":")
    ax3.set_xlim(-460, 220)
    ax3.set_ylim(-225, 225)
    ax3.grid(color="#1e293b", alpha=0.6)
    ax3.set_title("Longitudinal Section Plane (True Dimensions, mm)", color="#e2e8f0", fontsize=10.5)
    ax3.set_xlabel("Axial Station Z (mm)", color="#cbd5e1", fontsize=8.5)
    ax3.set_ylabel("Radial Station R (mm)", color="#cbd5e1", fontsize=8.5)
    ax3.tick_params(colors="#94a3b8", labelsize=8)
    ax3.legend(loc="upper right", fontsize=6.8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    # Panel 4: Transverse Aft Axial View (3 Petals, 6 Rails, 3 Screws, Belt, Hat Stiffeners, 3 Fins)
    ax4 = fig.add_subplot(2, 2, 4, facecolor="#111922")
    th = np.linspace(0, 2 * math.pi, 240)
    ax4.plot(spec.radius_mm * np.cos(th), spec.radius_mm * np.sin(th), color="#94a3b8", lw=2.2, label="Body OD = 350 mm")
    ax4.plot(spec.grain_outer_r_mm * np.cos(th), spec.grain_outer_r_mm * np.sin(th), color="#64748b", lw=1.0, ls="--", label="Case ID = 326 mm")
    ax4.plot(spec.r_core_exit_mm * np.cos(th), spec.r_core_exit_mm * np.sin(th), color="#38bdf8", lw=2.0, label="Core R0 = 62.1 mm")
    ax4.plot(spec.r_throat_mm * np.cos(th), spec.r_throat_mm * np.sin(th), color="#facc15", lw=1.6, label="Throat Rt = 16.0 mm")
    for c_deg in (0.0, 120.0, 240.0):
        ang = np.radians(np.linspace(c_deg - 59.4, c_deg + 59.4, 50))
        ax4.plot(spec.r_tip_exit_mm * np.cos(ang), spec.r_tip_exit_mm * np.sin(ang), color="#ef4444", lw=3.0)
        ca, sa = math.cos(math.radians(c_deg)), math.sin(math.radians(c_deg))
        r_scr = min(spec.r_tip_exit_mm + 24.0, spec.belt_span_radius_mm - 2.0)
        ax4.add_patch(plt.Circle((r_scr * ca, r_scr * sa), 8.0, color="#60a5fa", label="3x Ball Screws" if c_deg == 0.0 else None))
    for seam_deg in (60.0, 180.0, 300.0):
        for off in (-6.5, +6.5):
            r_r = min(spec.r_tip_exit_mm + 16.0, spec.radius_mm - 8.0)
            ar = math.radians(seam_deg + off)
            ax4.add_patch(plt.Circle((r_r * math.cos(ar), r_r * math.sin(ar)), 5.0, color="#3b82f6",
                                     label="6x Ti Guide Rails" if (seam_deg == 60.0 and off < 0) else None))
        ar_f = math.radians(seam_deg)
        ax4.plot([spec.radius_mm * math.cos(ar_f), (spec.radius_mm + 125.0) * math.cos(ar_f)],
                 [spec.radius_mm * math.sin(ar_f), (spec.radius_mm + 125.0) * math.sin(ar_f)],
                 color="#f97316", lw=3.2, label="3x Fins (60/180/300 deg)" if seam_deg == 60.0 else None)
    ax4.plot((spec.belt_span_radius_mm - 12.0) * np.cos(th), (spec.belt_span_radius_mm - 12.0) * np.sin(th),
             color="#84cc16", lw=1.8, ls="-.", label="RL10B-2 Kevlar Belt")
    ax4.set_aspect("equal")
    ax4.set_xlim(-320, 420)
    ax4.set_ylim(-320, 320)
    ax4.grid(color="#1e293b", alpha=0.6)
    ax4.set_title("Transverse Aft End View (+Z Into Nozzle)", color="#e2e8f0", fontsize=10.5, pad=8)
    ax4.set_xlabel("X (mm)", color="#cbd5e1", fontsize=8.5)
    ax4.set_ylabel("Y (mm)", color="#cbd5e1", fontsize=8.5)
    ax4.tick_params(colors="#94a3b8", labelsize=8)
    ax4.legend(loc="center right", fontsize=7.0, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    plt.subplots_adjust(left=0.05, right=0.97, top=0.90, bottom=0.06, wspace=0.18, hspace=0.28)
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def export_all_cad_artifacts(
    params: Optional[dict] = None,
    root_dir: Optional[pathlib.Path] = None,
) -> Dict[str, Any]:
    """Generate the complete AutoCAD DXF, ACIS 3DSOLID .scr, binary STL, and engineering views."""
    root = pathlib.Path(root_dir) if root_dir is not None else pathlib.Path(__file__).resolve().parents[3]
    cad_dir = root / "outputs" / "cad"
    plot_dir = root / "outputs" / "plots"

    spec = extract_authoritative_cad_spec(params)
    scene = build_adaptive_rocket_cad_scene(spec)

    full_dxf = write_dxf(scene, cad_dir / "ar75_adaptive_rocket_full_assembly.dxf")
    nozzle_layers = {
        "FIXED_RAO_CORE_BELL",
        "CHAMBER_CONVERGENT_THROAT",
        "PETALS_DEPLOYED_CC_ZRC",
        "PETALS_PYROGEL_TI_SKIN",
        "PETALS_STOWED_AR15",
        "PETAL_HAT_STIFFENERS",
        "LINEAR_GUIDE_RAILS",
        "BALL_SCREWS_AND_DRIVE",
        "RL10B2_BELT_AND_ACTUATOR",
        "RL10_DOUBLE_FINGER_SEALS",
        "ANNOTATIONS_DATUMS",
    }
    nozzle_dxf = write_dxf(scene, cad_dir / "ar75_nozzle_mechanism_cutaway.dxf", layers_filter=nozzle_layers)
    scr_path = write_autocad_3dsolid_script(spec, cad_dir / "ar75_adaptive_rocket_3dsolid.scr")
    full_stl = write_binary_stl(
        scene.all_triangles(exclude_layers={"PETALS_STOWED_AR15"}),
        cad_dir / "ar75_adaptive_rocket_full_assembly.stl",
        header_text="AR75 Adaptive 3-Sliding-Petal Sounding Rocket Full Assembly (mm)",
    )
    nozzle_stl_tris = [
        tri
        for lname in nozzle_layers - {"PETALS_STOWED_AR15"}
        for tri in scene.triangles_by_layer.get(lname, [])
    ]
    nozzle_stl = write_binary_stl(
        nozzle_stl_tris,
        cad_dir / "ar75_nozzle_deployed_subassembly.stl",
        header_text="AR75 Deployed Adaptive Nozzle & RL10B-2 Actuator Subassembly (mm)",
    )
    nozzle_step = write_step(
        nozzle_stl_tris,
        cad_dir / "ar75_nozzle_deployed_subassembly.step",
        product_name="AR75_Adaptive_Nozzle_Subassembly",
    )
    views_png = render_cad_engineering_views(scene, plot_dir / "ar75_cad_engineering_views.png")

    return {
        "spec": spec,
        "files": {
            "full_assembly_dxf": str(full_dxf),
            "nozzle_cutaway_dxf": str(nozzle_dxf),
            "autocad_3dsolid_scr": str(scr_path),
            "full_assembly_stl": str(full_stl),
            "nozzle_subassembly_stl": str(nozzle_stl),
            "nozzle_subassembly_step": str(nozzle_step),
            "engineering_views_png": str(views_png),
        },
        "triangle_counts": {
            "full_assembly_active": len(scene.all_triangles(exclude_layers={"PETALS_STOWED_AR15"})),
            "nozzle_subassembly_active": len(nozzle_stl_tris),
            "layers_total": len(scene.triangles_by_layer),
        },
    }
