"""ASME Y14.5-style mechanical blueprint for the 3-sector radial-flex adaptive nozzle.

Combines the user's 3-sector radially flaring bell + tapered V-shaped insertion wedges +
external 120-deg actuator linkage concept with certified NASA Technical Reports Server (NTRS)
engineering hardware architectures:
  - NASA SP-8115: Monolithic graphite/C-SiC throat insert backed by carbon-phenolic liner
  - NASA CR-72889 / SP-8115: Laminated elastomer-metal spherical flexseal joint acting purely
    in compression downstream of the sonic throat, shielded on the hot-gas face by a NASA Glenn
    braided carbon-fiber rope thermal barrier (Steinetz et al.) and phenolic protection boot
  - NASA GRC (Steinetz / LEW-15548): Nextel braided ceramic + Inconel wire-mesh dynamic sliding
    edge seals along both sides of each tapered V-gap insertion wedge
"""
from __future__ import annotations

import math
import pathlib
import shutil
from typing import Dict, List, Optional, Tuple

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle, Wedge  # noqa: E402

# Wide-AR choked De Laval & NASA flex-joint millimeter dimensions
_THROAT_R_MM = 13.0          # Ø26.0 mm rigid graphite/C-SiC choked throat
_CHAMBER_IR_MM = 46.0        # Ø92.0 mm combustion chamber ID (contraction ratio 12.5:1)
_CHAMBER_OR_MM = 56.0        # Ø112.0 mm chamber pressure vessel OD
_CHAMBER_TOP_Z = 72.0        # Upper pressure vessel datum
_CONV_START_Z = 34.0         # Convergent nozzle entry plane
_HINGE_Z = -22.0             # Downstream protected NASA flexseal joint plane (AR ~ 4.34)
_R_HINGE_IN_MM = 27.0        # Ø54.0 mm rigid supersonic core stub exit
_BELL_EXIT_Z = -170.0        # Wide nozzle exit plane (148 mm bell length below hinge)
_WALL_T_MM = 6.5             # 3D C/C-ZrC + Pyrogel composite petal wall thickness
_THROAT_OR_MM = 22.0         # Ø44.0 mm external hourglass throat waist OD (dramatic De Laval pinch)
_R_EXIT_STOWED_MM = 74.0     # Ø148.0 mm ID / Ø161.0 mm OD stowed bell (AR = 32.4:1)
_R_EXIT_DEPLOYED_MM = 162.0  # Ø324.0 mm ID / Ø337.0 mm OD deployed wide bell (AR = 155.3:1)
_R_ACT_LUG_MM = 204.0        # Ø408.0 mm external actuator pivot lug pitch circle
_R_ACT_TIP_MM = 228.0        # External radial actuator arm tip envelope


def _chamber_to_hinge_inner(z: np.ndarray) -> np.ndarray:
    """Continuous C1-smooth De Laval inner contour from Chamber (z=72) through Throat (z=0) to Hinge (z=-22)."""
    r = np.empty_like(z, dtype=float)
    m_cyl = z >= _CONV_START_Z
    r[m_cyl] = _CHAMBER_IR_MM
    m_conv = (z >= 0.0) & (z < _CONV_START_Z)
    if np.any(m_conv):
        u = 1.0 - z[m_conv] / _CONV_START_Z
        r[m_conv] = _CHAMBER_IR_MM - (_CHAMBER_IR_MM - _THROAT_R_MM) * (0.5 - 0.5 * np.cos(math.pi * u))
    m_sup = z < 0.0
    if np.any(m_sup):
        s = np.clip(-z[m_sup] / abs(_HINGE_Z), 0.0, 1.0)
        r[m_sup] = _THROAT_R_MM + (_R_HINGE_IN_MM - _THROAT_R_MM) * (s * s * (1.85 - 0.85 * s))
    return r


def _chamber_to_hinge_outer(z: np.ndarray) -> np.ndarray:
    """Continuous C1-smooth hourglass outer shell contour pinching cleanly at Z=0 and matching bell at Z=-22."""
    r = np.empty_like(z, dtype=float)
    r_hinge_out = _R_HINGE_IN_MM + _WALL_T_MM  # 33.5 mm exact flush match to bell outer wall
    m_cyl = z >= _CONV_START_Z
    r[m_cyl] = _CHAMBER_OR_MM
    m_conv = (z >= 0.0) & (z < _CONV_START_Z)
    if np.any(m_conv):
        u = 1.0 - z[m_conv] / _CONV_START_Z
        r[m_conv] = _CHAMBER_OR_MM - (_CHAMBER_OR_MM - _THROAT_OR_MM) * (0.5 - 0.5 * np.cos(math.pi * u))
    m_sup = z < 0.0
    if np.any(m_sup):
        s = np.clip(-z[m_sup] / abs(_HINGE_Z), 0.0, 1.0)
        r[m_sup] = _THROAT_OR_MM + (r_hinge_out - _THROAT_OR_MM) * (0.5 - 0.5 * np.cos(math.pi * s))
    return r


def _bell_radius_profile(z: np.ndarray, r_exit: float) -> np.ndarray:
    """Wide parabolic bell contour starting cleanly from hinge stub (z=-22, R=27) to exit (z=-170, r_exit)."""
    s = np.clip((_HINGE_Z - z) / (_HINGE_Z - _BELL_EXIT_Z), 0.0, 1.0)
    return _R_HINGE_IN_MM + (r_exit - _R_HINGE_IN_MM) * (1.32 * s - 0.32 * s * s)


def _insertion_half_angle_profile(z: np.ndarray) -> np.ndarray:
    """Circumferential half-angle of each tapered V-shaped insertion wedge in deployed state."""
    r_stowed = _bell_radius_profile(z, _R_EXIT_STOWED_MM) + 0.5 * _WALL_T_MM
    r_deploy = _bell_radius_profile(z, _R_EXIT_DEPLOYED_MM) + 0.5 * _WALL_T_MM
    gap_rad = (2.0 * math.pi / 3.0) * np.maximum(1.0 - r_stowed / np.maximum(r_deploy, 1e-6), 0.02)
    taper = np.clip((_HINGE_Z - z) / 22.0, 0.05, 1.0)
    return 0.5 * gap_rad * taper


def _draw_dim_linear(
    ax: plt.Axes,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    offset_dir: Tuple[float, float],
    offset_dist: float,
    text: str,
    fontsize: float = 7.4,
    ext_over: float = 4.5,
) -> None:
    """Draw ASME linear dimension with extension lines, outward arrows, and white-knockout text."""
    ux, uy = offset_dir
    norm = math.hypot(ux, uy)
    ux, uy = ux / norm, uy / norm

    q1 = (p1[0] + ux * offset_dist, p1[1] + uy * offset_dist)
    q2 = (p2[0] + ux * offset_dist, p2[1] + uy * offset_dist)
    e1 = (p1[0] + ux * (offset_dist + ext_over), p1[1] + uy * (offset_dist + ext_over))
    e2 = (p2[0] + ux * (offset_dist + ext_over), p2[1] + uy * (offset_dist + ext_over))

    ax.plot([p1[0] + ux * 1.5, e1[0]], [p1[1] + uy * 1.5, e1[1]], color="#222222", lw=0.65, zorder=5)
    ax.plot([p2[0] + ux * 1.5, e2[0]], [p2[1] + uy * 1.5, e2[1]], color="#222222", lw=0.65, zorder=5)

    arrow = FancyArrowPatch(
        q1, q2, arrowstyle="<|-|>", mutation_scale=8.0, color="#111111", lw=0.78, shrinkA=0, shrinkB=0, zorder=6
    )
    ax.add_patch(arrow)

    mx, my = 0.5 * (q1[0] + q2[0]), 0.5 * (q1[1] + q2[1])
    dx, dy = q2[0] - q1[0], q2[1] - q1[1]
    angle = math.degrees(math.atan2(dy, dx))
    if angle > 90:
        angle -= 180
    elif angle < -90:
        angle += 180

    ax.text(
        mx,
        my,
        text,
        ha="center",
        va="center",
        rotation=angle if abs(abs(angle) - 90) < 5 else 0.0,
        fontsize=fontsize,
        fontfamily="monospace",
        color="#111111",
        bbox=dict(boxstyle="square,pad=0.14", facecolor="#FFFFFF", edgecolor="none"),
        zorder=8,
    )


def _draw_leader(
    ax: plt.Axes,
    xy_target: Tuple[float, float],
    xy_text: Tuple[float, float],
    text: str,
    ha: str = "left",
    fontsize: float = 7.1,
) -> None:
    """Draw ASME shouldered leader callout line with crisp filled arrowhead."""
    dx_sign = 1.0 if xy_text[0] >= xy_target[0] else -1.0
    elbow = (xy_text[0] - dx_sign * 12.0, xy_text[1])
    ax.plot([elbow[0], xy_text[0]], [elbow[1], xy_text[1]], color="#111111", lw=0.75, zorder=7)
    arr = FancyArrowPatch(
        elbow, xy_target, arrowstyle="-|>", mutation_scale=8.0, color="#111111", lw=0.75, shrinkA=0, shrinkB=0, zorder=7
    )
    ax.add_patch(arr)
    tx_x = xy_text[0] + (2.5 if ha == "left" else -2.5)
    ax.text(
        tx_x,
        xy_text[1],
        text,
        ha=ha,
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color="#111111",
        bbox=dict(boxstyle="square,pad=0.08", facecolor="#FFFFFF", edgecolor="none", alpha=0.90),
        zorder=8,
    )


def _draw_bottom_view(ax: plt.Axes) -> None:
    """Render Top-Center Orthographic Bottom View (+Z looking upstream into nozzle exit)."""
    ax.set_aspect("equal")
    ax.axis("off")

    for ang in (0.0, 90.0):
        c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        ax.plot([-242 * c, 242 * c], [-242 * s, 242 * s], color="#555555", lw=0.65, ls=(0, (12, 3, 2, 3)), zorder=1)
    for act_deg in (30.0, 150.0, 270.0):
        c, s = math.cos(math.radians(act_deg)), math.sin(math.radians(act_deg))
        ax.plot([0.0, 236 * c], [0.0, 236 * s], color="#666666", lw=0.6, ls=(0, (10, 3, 2, 3)), zorder=1)

    ax.add_patch(Circle((0, 0), _THROAT_R_MM, fill=False, edgecolor="#111111", lw=1.5, zorder=4))
    ax.add_patch(Circle((0, 0), _R_HINGE_IN_MM, fill=False, edgecolor="#333333", lw=0.95, zorder=3))
    ax.add_patch(Circle((0, 0), _CHAMBER_OR_MM, fill=False, edgecolor="#555555", lw=0.75, ls=(0, (4, 2.5)), zorder=2))
    ax.add_patch(Circle((0, 0), _R_EXIT_STOWED_MM, fill=False, edgecolor="#333333", lw=0.95, ls=(0, (6, 3)), zorder=2))

    half_wedge_deg = math.degrees(float(_insertion_half_angle_profile(np.array([_BELL_EXIT_Z]))[0]))
    r_in = _R_EXIT_DEPLOYED_MM
    r_out = _R_EXIT_DEPLOYED_MM + _WALL_T_MM

    for p_deg in (90.0, 210.0, 330.0):
        a0 = p_deg - 60.0 + half_wedge_deg
        a1 = p_deg + 60.0 - half_wedge_deg
        ax.add_patch(
            Wedge((0, 0), r_out, a0, a1, width=_WALL_T_MM, facecolor="#FFFFFF", edgecolor="#111111", lw=1.65, zorder=5)
        )
        angs = np.radians(np.linspace(a0, a1, 40))
        ax.plot(r_in * 0.65 * np.cos(angs), r_in * 0.65 * np.sin(angs), color="#777777", lw=0.55, zorder=2)

    for act_deg in (30.0, 150.0, 270.0):
        w0 = act_deg - half_wedge_deg
        w1 = act_deg + half_wedge_deg
        angs = np.radians(np.linspace(w0, w1, 16))
        pts = (
            [(_R_HINGE_IN_MM * math.cos(math.radians(act_deg)), _R_HINGE_IN_MM * math.sin(math.radians(act_deg)))]
            + [(r_in * math.cos(a), r_in * math.sin(a)) for a in angs]
        )
        ax.add_patch(Polygon(pts, closed=True, facecolor="#E5E7EB", edgecolor="#333333", lw=0.85, hatch="///", zorder=3))
        ax.add_patch(
            Wedge((0, 0), r_out + 1.5, w0, w1, width=_WALL_T_MM + 3.0, facecolor="#D1D5DB", edgecolor="#111111", lw=1.45, zorder=6)
        )

        ca, sa = math.cos(math.radians(act_deg)), math.sin(math.radians(act_deg))
        tx, ty = -sa, ca
        arm_w = 5.8
        arm_pts = [
            (r_out * ca + arm_w * tx, r_out * sa + arm_w * ty),
            (_R_ACT_TIP_MM * ca + arm_w * tx, _R_ACT_TIP_MM * sa + arm_w * ty),
            (_R_ACT_TIP_MM * ca - arm_w * tx, _R_ACT_TIP_MM * sa - arm_w * ty),
            (r_out * ca - arm_w * tx, r_out * sa - arm_w * ty),
        ]
        ax.add_patch(Polygon(arm_pts, closed=True, facecolor="#FFFFFF", edgecolor="#111111", lw=1.45, zorder=7))
        ax.add_patch(Circle((_R_ACT_LUG_MM * ca, _R_ACT_LUG_MM * sa), 8.2, facecolor="#FFFFFF", edgecolor="#111111", lw=1.35, zorder=8))
        ax.add_patch(Circle((_R_ACT_LUG_MM * ca, _R_ACT_LUG_MM * sa), 3.4, facecolor="#FFFFFF", edgecolor="#111111", lw=1.0, zorder=9))

    ax.add_patch(Circle((0, 0), _R_ACT_LUG_MM, fill=False, edgecolor="#555555", lw=0.65, ls=(0, (8, 3, 2, 3)), zorder=2))

    _draw_dim_linear(ax, (-_R_EXIT_STOWED_MM, 0.0), (_R_EXIT_STOWED_MM, 0.0), (0, 1), 192.0, "Ø148.0 STOWED ID (AR 32.4)", fontsize=7.1)
    _draw_dim_linear(ax, (-r_out, 0.0), (r_out, 0.0), (0, -1), 240.0, "Ø337.0 DEPLOYED OD (AR 155)", fontsize=7.2)
    _draw_dim_linear(
        ax,
        (-_R_ACT_LUG_MM * math.cos(math.radians(30)), -_R_ACT_LUG_MM * math.sin(math.radians(30))),
        (_R_ACT_LUG_MM * math.cos(math.radians(30)), -_R_ACT_LUG_MM * math.sin(math.radians(30))),
        (0, -1),
        168.0,
        "Ø408.0 ACTUATOR PITCH",
        fontsize=7.2,
    )

    _draw_leader(ax, (12.5, -3.5), (210.0, -72.0), "THROAT Ø26.0", ha="left", fontsize=7.2)
    _draw_leader(ax, (-125.0, -72.0), (-185.0, -148.0), "3x INSERTION WEDGE + NEXTEL SEAL", ha="right", fontsize=7.0)
    _draw_leader(ax, (_R_ACT_TIP_MM * math.cos(math.radians(30)), _R_ACT_TIP_MM * math.sin(math.radians(30))), (215.0, 138.0), "3x ACTUATOR (120° TYP)", ha="left", fontsize=7.2)

    ax.set_xlim(-310, 345)
    ax.set_ylim(-312, 232)
    ax.text(0.0, -304.0, "BOTTOM VIEW — DEPLOYED & STOWED ENVELOPE", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#111111")


def _build_chamber_throat_polygon(side: float = 1.0) -> List[Tuple[float, float]]:
    """Build exact smooth De Laval section polygon from chamber top down to flush bell hinge."""
    z_in = np.linspace(_CHAMBER_TOP_Z, _HINGE_Z, 50)
    r_in = _chamber_to_hinge_inner(z_in)
    r_out = _chamber_to_hinge_outer(z_in)
    pts = [(side * r_in[i], float(z_in[i])) for i in range(len(z_in))]
    pts += [(side * r_out[i], float(z_in[i])) for i in range(len(z_in) - 1, -1, -1)]
    return pts


def _draw_side_view_deployed(ax: plt.Axes) -> None:
    """Render Bottom-Center Side View: Smooth Continuous Hourglass De Laval Throat + Wide Flared Bell."""
    ax.set_aspect("equal")
    ax.axis("off")

    ax.plot([0.0, 0.0], [_BELL_EXIT_Z - 26.0, _CHAMBER_TOP_Z + 18.0], color="#444444", lw=0.75, ls=(0, (12, 3, 2, 3)), zorder=1)
    ax.plot([-190.0, 190.0], [_BELL_EXIT_Z, _BELL_EXIT_Z], color="#777777", lw=0.55, ls=(0, (8, 3, 2, 3)), zorder=1)
    ax.plot([-55.0, 55.0], [0.0, 0.0], color="#666666", lw=0.55, ls=(0, (6, 2.5, 2, 2.5)), zorder=1)

    wall_l = _build_chamber_throat_polygon(side=-1.0)
    wall_r = _build_chamber_throat_polygon(side=+1.0)
    ax.add_patch(Polygon(wall_l, closed=True, facecolor="#F3F4F6", edgecolor="#111111", lw=1.5, hatch="///", zorder=4))
    ax.add_patch(Polygon(wall_r, closed=True, facecolor="#FFFFFF", edgecolor="#111111", lw=1.5, zorder=4))
    ax.plot([-_CHAMBER_OR_MM, _CHAMBER_OR_MM], [_CHAMBER_TOP_Z, _CHAMBER_TOP_Z], color="#111111", lw=1.55, zorder=5)
    ax.plot([-_CHAMBER_OR_MM, _CHAMBER_OR_MM], [_CONV_START_Z, _CONV_START_Z], color="#444444", lw=0.85, zorder=5)

    # NASA SP-8115 Graphite / C-SiC Throat Insert + Carbon-Phenolic Insulator sleeve embedded flush
    z_ti = np.linspace(14.0, -8.0, 18)
    r_ti_in = _chamber_to_hinge_inner(z_ti)
    r_ti_out = _chamber_to_hinge_outer(z_ti) - 1.5
    ti_l = list(zip(-r_ti_in, z_ti, strict=True)) + list(zip(-r_ti_out[::-1], z_ti[::-1], strict=True))
    ax.add_patch(Polygon(ti_l, closed=True, facecolor="#9CA3AF", edgecolor="#111111", lw=1.1, hatch="...", zorder=6))

    # Discrete Bolted Chamber Actuator Collar Lugs (Z = 42..56, OD = 132 mm)
    ax.add_patch(Rectangle((-66.0, 42.0), 132.0, 14.0, facecolor="#FFFFFF", edgecolor="#111111", lw=1.45, zorder=3))
    ax.add_patch(Rectangle((-66.0, 42.0), 10.0, 14.0, facecolor="#E5E7EB", edgecolor="#111111", lw=1.2, hatch="///", zorder=5))

    # Flush-Recessed NASA CR-72889 Elastomer-Metal Flexseal + Steinetz Braided Carbon Rope Thermal Barrier (Z = -14..-26)
    for s in (-1.0, +1.0):
        flex_ring = [(s * 26.5, -14.0), (s * 34.0, -14.0), (s * 35.0, -25.0), (s * 27.0, -25.0)]
        ax.add_patch(Polygon(flex_ring, closed=True, facecolor="#D1D5DB", edgecolor="#111111", lw=1.15, hatch="---", zorder=7))
        rope_bar = [(s * 22.0, -13.0), (s * 26.5, -14.0), (s * 27.0, -25.0), (s * 24.5, -25.0)]
        ax.add_patch(Polygon(rope_bar, closed=True, facecolor="#6B7280", edgecolor="#111111", lw=1.1, hatch="xxx", zorder=8))

    zs = np.linspace(_HINGE_Z, _BELL_EXIT_Z, 60)
    r_in = _bell_radius_profile(zs, _R_EXIT_DEPLOYED_MM)
    r_out = r_in + _WALL_T_MM

    left_poly = list(zip(-r_in, zs, strict=True)) + list(zip(-r_out[::-1], zs[::-1], strict=True))
    right_poly = list(zip(r_in, zs, strict=True)) + list(zip(r_out[::-1], zs[::-1], strict=True))
    ax.add_patch(Polygon(left_poly, closed=True, facecolor="#F3F4F6", edgecolor="#111111", lw=1.55, hatch="///", zorder=5))
    ax.add_patch(Polygon(right_poly, closed=True, facecolor="#FFFFFF", edgecolor="#111111", lw=1.55, zorder=5))

    ax.plot([-r_out[-1], r_out[-1]], [_BELL_EXIT_Z, _BELL_EXIT_Z], color="#111111", lw=1.8, zorder=6)
    ax.plot([-r_in[-1], r_in[-1]], [_BELL_EXIT_Z - 3.0, _BELL_EXIT_Z - 3.0], color="#333333", lw=0.9, zorder=5)

    hw_rad = _insertion_half_angle_profile(zs)
    for az_wedge_deg in (30.0, -30.0):
        a_lo = math.radians(az_wedge_deg) - hw_rad
        a_hi = math.radians(az_wedge_deg) + hw_rad
        x_a = r_out * np.sin(a_lo)
        x_b = r_out * np.sin(a_hi)
        w_pts = list(zip(x_a, zs, strict=True)) + list(zip(x_b[::-1], zs[::-1], strict=True))
        ax.add_patch(Polygon(w_pts, closed=True, facecolor="#D1D5DB", edgecolor="#111111", lw=1.25, zorder=4))

    w_cen_l = -16.0 * np.clip((_HINGE_Z - zs) / 148.0, 0.22, 1.0)
    w_cen_r = +16.0 * np.clip((_HINGE_Z - zs) / 148.0, 0.22, 1.0)
    ax.add_patch(Polygon(list(zip(w_cen_l, zs, strict=True)) + list(zip(w_cen_r[::-1], zs[::-1], strict=True)), closed=True, facecolor="#E5E7EB", edgecolor="#111111", lw=1.35, hatch="..", zorder=7))

    for sign in (-1.0, +1.0):
        ax.plot([sign * 62.0, sign * _R_ACT_LUG_MM], [49.0, -28.0], color="#111111", lw=4.5, solid_capstyle="butt", zorder=2)
        ax.plot([sign * 62.0, sign * _R_ACT_LUG_MM], [49.0, -28.0], color="#FFFFFF", lw=2.3, solid_capstyle="butt", zorder=3)
        ax.plot([sign * _R_ACT_LUG_MM, sign * 142.0], [-28.0, -116.0], color="#111111", lw=4.0, solid_capstyle="butt", zorder=2)
        ax.plot([sign * _R_ACT_LUG_MM, sign * 142.0], [-28.0, -116.0], color="#E5E7EB", lw=2.0, solid_capstyle="butt", zorder=3)
        ax.plot([sign * _R_ACT_LUG_MM, sign * _R_ACT_TIP_MM], [-28.0, -28.0], color="#111111", lw=3.8, zorder=6)
        ax.add_patch(Circle((sign * _R_ACT_LUG_MM, -28.0), 7.5, facecolor="#FFFFFF", edgecolor="#111111", lw=1.35, zorder=8))
        ax.add_patch(Circle((sign * _R_ACT_LUG_MM, -28.0), 3.0, facecolor="#FFFFFF", edgecolor="#111111", lw=1.0, zorder=9))
        ax.add_patch(Circle((sign * 142.0, -116.0), 6.0, facecolor="#FFFFFF", edgecolor="#111111", lw=1.25, zorder=8))

    ax.add_patch(Circle((31.0, -20.0), 17.0, fill=False, edgecolor="#111111", lw=1.2, ls=(0, (6, 3)), zorder=10))
    _draw_leader(ax, (47.0, -13.0), (112.0, 26.0), "DETAIL A", ha="left", fontsize=7.4)

    _draw_dim_linear(ax, (-_THROAT_R_MM, 0.0), (_THROAT_R_MM, 0.0), (0, 1), 88.0, "Ø26.0 THROAT", fontsize=7.1)
    _draw_dim_linear(ax, (-_CHAMBER_OR_MM, _CHAMBER_TOP_Z), (_CHAMBER_OR_MM, _CHAMBER_TOP_Z), (0, 1), 36.0, "Ø112.0 CHAMBER OD", fontsize=7.2)
    _draw_dim_linear(ax, (168.5, _HINGE_Z), (168.5, _BELL_EXIT_Z), (1, 0), 78.0, "148.0", fontsize=7.4)
    _draw_dim_linear(ax, (56.0, _CHAMBER_TOP_Z), (56.0, _BELL_EXIT_Z), (1, 0), 212.0, "242.0", fontsize=7.4)
    _draw_dim_linear(ax, (-168.5, _BELL_EXIT_Z), (168.5, _BELL_EXIT_Z), (0, -1), 22.0, "Ø337.0 NOZZLE EXIT (AR 155:1)", fontsize=7.4)

    _draw_leader(ax, (-18.0, 4.0), (-122.0, 72.0), "SP-8115 GRAPHITE THROAT", ha="right", fontsize=6.9)
    _draw_leader(ax, (-30.0, -20.0), (-132.0, -4.0), "CR-72889 FLEXSEAL + ROPE", ha="right", fontsize=6.9)
    _draw_leader(ax, (-204.0, -28.0), (-218.0, -78.0), "ACTUATOR TRUSS", ha="right", fontsize=6.9)
    _draw_leader(ax, (74.0, -108.0), (176.0, -138.0), "INSERTION WEDGE (3x)", ha="left", fontsize=6.9)

    ax.set_xlim(-310, 345)
    ax.set_ylim(-246, 128)
    ax.text(0.0, -240.0, "SIDE VIEW — DEPLOYED CONFIGURATION (LEFT HALF SECTION)", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#111111")


def _draw_side_view_stowed(ax: plt.Axes) -> None:
    """Render Bottom-Left Side View (Stowed Launch Configuration with Seamless Continuous Throat Pinch)."""
    ax.set_aspect("equal")
    ax.axis("off")

    ax.plot([0.0, 0.0], [_BELL_EXIT_Z - 26.0, _CHAMBER_TOP_Z + 18.0], color="#444444", lw=0.75, ls=(0, (12, 3, 2, 3)), zorder=1)
    ax.plot([-105.0, 105.0], [_BELL_EXIT_Z, _BELL_EXIT_Z], color="#777777", lw=0.55, ls=(0, (8, 3, 2, 3)), zorder=1)
    ax.plot([-55.0, 55.0], [0.0, 0.0], color="#777777", lw=0.55, ls=(0, (6, 2.5, 2, 2.5)), zorder=1)

    z_c = np.linspace(_CHAMBER_TOP_Z, _HINGE_Z, 44)
    r_c_in = _chamber_to_hinge_inner(z_c)
    r_c_out = _chamber_to_hinge_outer(z_c)
    cham_outer_poly = list(zip(-r_c_out, z_c, strict=True)) + list(zip(r_c_out[::-1], z_c[::-1], strict=True))
    ax.add_patch(Polygon(cham_outer_poly, closed=True, facecolor="#FFFFFF", edgecolor="#111111", lw=1.45, zorder=4))
    ax.plot(-r_c_in, z_c, color="#555555", lw=0.75, ls=(0, (4, 2.5)), zorder=5)
    ax.plot(r_c_in, z_c, color="#555555", lw=0.75, ls=(0, (4, 2.5)), zorder=5)
    ax.add_patch(Rectangle((-66.0, 42.0), 132.0, 14.0, facecolor="#FFFFFF", edgecolor="#111111", lw=1.35, zorder=5))

    zs = np.linspace(_HINGE_Z, _BELL_EXIT_Z, 50)
    r_st_in = _bell_radius_profile(zs, _R_EXIT_STOWED_MM)
    r_st_out = r_st_in + _WALL_T_MM
    bell_outer_poly = list(zip(-r_st_out, zs, strict=True)) + list(zip(r_st_out[::-1], zs[::-1], strict=True))
    ax.add_patch(Polygon(bell_outer_poly, closed=True, facecolor="#FFFFFF", edgecolor="#111111", lw=1.55, zorder=5))
    ax.plot(-r_st_in, zs, color="#666666", lw=0.7, ls=(0, (4, 2.5)), zorder=6)
    ax.plot(r_st_in, zs, color="#666666", lw=0.7, ls=(0, (4, 2.5)), zorder=6)
    ax.add_patch(Polygon([(-3.8, _HINGE_Z), (-4.2, _BELL_EXIT_Z), (4.2, _BELL_EXIT_Z), (3.8, _HINGE_Z)], closed=True, facecolor="#D1D5DB", edgecolor="#111111", lw=1.1, zorder=6))
    ax.plot([-r_st_out[-1], r_st_out[-1]], [_BELL_EXIT_Z, _BELL_EXIT_Z], color="#111111", lw=1.65, zorder=7)

    for sign in (-1.0, +1.0):
        ax.plot([sign * 62.0, sign * 112.0], [49.0, -26.0], color="#111111", lw=4.0, zorder=2)
        ax.plot([sign * 62.0, sign * 112.0], [49.0, -26.0], color="#FFFFFF", lw=2.0, zorder=3)
        ax.plot([sign * 112.0, sign * 70.0], [-26.0, -116.0], color="#111111", lw=3.6, zorder=2)
        ax.plot([sign * 112.0, sign * 70.0], [-26.0, -116.0], color="#E5E7EB", lw=1.8, zorder=3)
        ax.add_patch(Circle((sign * 112.0, -26.0), 6.5, facecolor="#FFFFFF", edgecolor="#111111", lw=1.25, zorder=8))

    _draw_dim_linear(ax, (-r_st_out[-1], _BELL_EXIT_Z), (r_st_out[-1], _BELL_EXIT_Z), (0, -1), 22.0, "Ø161.0 STOWED (AR 32.4)", fontsize=7.2)
    _draw_dim_linear(ax, (-66.0, 56.0), (66.0, 56.0), (0, 1), 30.0, "132.0 FLANGE", fontsize=7.1)
    _draw_dim_linear(ax, (-80.5, _HINGE_Z), (-80.5, _BELL_EXIT_Z), (-1, 0), 54.0, "148.0", fontsize=7.3)

    ax.set_xlim(-175, 165)
    ax.set_ylim(-246, 128)
    ax.text(-5.0, -240.0, "SIDE VIEW — STOWED (LAUNCH)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#111111")


def _draw_detail_a(ax: plt.Axes) -> None:
    """Render Enlarged Detail A (Scale 2:1): NASA CR-72889 Elastomer-Metal Flexseal + Carbon Rope Thermal Barrier."""
    ax.set_aspect("equal")
    ax.axis("off")

    stub_pts = [(0.0, 26.0), (14.0, 26.0), (16.0, 14.0), (28.0, 14.0), (28.0, 5.0), (14.0, 5.0), (11.5, -2.0), (0.0, 10.0)]
    ax.add_patch(Polygon(stub_pts, closed=True, facecolor="#E5E7EB", edgecolor="#111111", lw=1.55, hatch="///", zorder=4))

    rope_pts = [(8.5, 4.0), (14.0, 4.0), (15.5, -13.0), (10.5, -16.5), (7.5, -9.0)]
    ax.add_patch(Polygon(rope_pts, closed=True, facecolor="#6B7280", edgecolor="#111111", lw=1.35, hatch="xxx", zorder=7))
    ax.plot([7.2, 11.2], [7.0, -18.5], color="#111111", lw=2.0, zorder=8)

    for layer_idx in range(5):
        y_top = 4.0 - layer_idx * 3.6
        y_bot = y_top - 3.6
        col = "#FFFFFF" if layer_idx % 2 == 1 else "#9CA3AF"
        ax.add_patch(Rectangle((15.5, y_bot), 15.0, 3.6, facecolor=col, edgecolor="#111111", lw=0.85, zorder=6))

    petal_pts = [(11.5, -16.5), (32.0, -14.0), (45.0, -37.0), (35.5, -42.0)]
    ax.add_patch(Polygon(petal_pts, closed=True, facecolor="#FFFFFF", edgecolor="#111111", lw=1.6, hatch="\\\\\\", zorder=5))

    _draw_dim_linear(ax, (15.5, 14.0), (30.5, 14.0), (0, 1), 16.0, "15.0 FLEXSEAL", fontsize=6.9)
    _draw_dim_linear(ax, (11.5, -16.5), (35.5, -42.0), (-1, -0.4), 11.0, "21.0° FLARE", fontsize=6.9)

    _draw_leader(ax, (11.0, -5.0), (-2.0, -28.0), "CARBON ROPE\n(NASA GRC)", ha="right", fontsize=6.4)
    _draw_leader(ax, (26.0, -4.0), (42.0, 10.0), "ELASTOMER-METAL\nFLEXSEAL (CR-72889)", ha="left", fontsize=6.4)
    _draw_leader(ax, (38.0, -29.0), (44.0, -24.0), "C/C-ZrC PETAL", ha="left", fontsize=6.4)

    ax.set_xlim(-34, 92)
    ax.set_ylim(-64, 38)
    ax.text(24.0, -61.0, "DETAIL A — FLEXSEAL & THERMAL BARRIER\nSCALE 2:1", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#111111")


def _draw_detail_b(ax: plt.Axes) -> None:
    """Render Enlarged Detail B (Scale 3:1): Insertion Wedge Nextel/Inconel Dynamic Seam Seal."""
    ax.set_aspect("equal")
    ax.axis("off")

    ax.add_patch(Polygon([(-26.0, -6.0), (-10.0, -6.0), (-10.0, 4.0), (-26.0, 4.0)], closed=True, facecolor="#FFFFFF", edgecolor="#111111", lw=1.45, hatch="///", zorder=4))
    ax.add_patch(Polygon([(10.0, -6.0), (26.0, -6.0), (26.0, 4.0), (10.0, 4.0)], closed=True, facecolor="#FFFFFF", edgecolor="#111111", lw=1.45, hatch="///", zorder=4))

    wedge_pts = [(-14.0, 4.0), (14.0, 4.0), (14.0, 13.0), (-14.0, 13.0)]
    ax.add_patch(Polygon(wedge_pts, closed=True, facecolor="#D1D5DB", edgecolor="#111111", lw=1.5, zorder=6))
    ax.add_patch(Polygon([(-7.0, -6.0), (7.0, -6.0), (7.0, 4.0), (-7.0, 4.0)], closed=True, facecolor="#D1D5DB", edgecolor="#111111", lw=1.4, zorder=6))

    for sx in (-10.5, +10.5):
        ax.add_patch(Circle((sx, 2.0), 3.4, facecolor="#F3F4F6", edgecolor="#111111", lw=1.35, ls=(0, (2, 1)), zorder=8))
        ax.add_patch(Circle((sx, 2.0), 1.9, facecolor="#9CA3AF", edgecolor="#111111", lw=0.9, zorder=9))

    _draw_dim_linear(ax, (-14.0, 13.0), (14.0, 13.0), (0, 1), 11.0, "28.0 WEDGE", fontsize=6.5)
    _draw_leader(ax, (10.5, 4.8), (16.0, 22.0), "NEXTEL + INCONEL\nMESH SEAL (GRC)", ha="left", fontsize=6.1)
    _draw_leader(ax, (-20.0, -1.0), (-10.0, -18.0), "SLIDING PETAL WALL", ha="right", fontsize=6.1)

    ax.set_xlim(-42, 60)
    ax.set_ylim(-38, 38)
    ax.text(6.0, -35.0, "DETAIL B — WEDGE SLIDING SEAL\nSCALE 3:1", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#111111")


def _add_tube_mesh(
    tris: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]],
    tri_colors: List[str],
    edges: List[Tuple[np.ndarray, float]],
    p0: np.ndarray,
    p1: np.ndarray,
    radius: float,
    view_dir: np.ndarray,
    color: str = "#FFFFFF",
    n_seg: int = 8,
) -> None:
    """Append closed cylindrical 3D strut geometry, end-rings, and true camera silhouette lines."""
    v = p1 - p0
    length = float(np.linalg.norm(v))
    if length < 1e-6:
        return
    u = v / length
    ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)

    angs = np.linspace(0.0, 2.0 * math.pi, n_seg + 1)
    ring0 = np.array([p0 + radius * (math.cos(a) * e1 + math.sin(a) * e2) for a in angs])
    ring1 = np.array([p1 + radius * (math.cos(a) * e1 + math.sin(a) * e2) for a in angs])
    for k in range(n_seg):
        tris.append((tuple(ring0[k]), tuple(ring0[k + 1]), tuple(ring1[k + 1])))
        tri_colors.append(color)
        tris.append((tuple(ring0[k]), tuple(ring1[k + 1]), tuple(ring1[k])))
        tri_colors.append(color)
    edges.append((ring0, 1.15))
    edges.append((ring1, 1.15))
    sil = np.cross(u, view_dir)
    sil_n = float(np.linalg.norm(sil))
    if sil_n > 1e-4:
        sil = (radius + 0.1) * (sil / sil_n)
        edges.append((np.vstack([p0 + sil, p1 + sil]), 1.35))
        edges.append((np.vstack([p0 - sil, p1 - sil]), 1.35))


def _draw_isometric_hlr(ax: plt.Axes) -> None:
    """Render Continuous 270-deg Quarter-Cutaway 3D HLR Isometric CAD exposing Internal Throat & Flexseal."""
    ax.set_aspect("equal")
    ax.axis("off")

    az = math.radians(36.0)
    el = math.radians(17.0)
    ca_v, sa_v = math.cos(az), math.sin(az)
    ce_v, se_v = math.cos(el), math.sin(el)
    view_dir = np.array([ca_v * ce_v, sa_v * ce_v, se_v], dtype=np.float64)

    def proj(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x, y, z = pts[..., 0], pts[..., 1], pts[..., 2]
        u = -x * sa_v + y * ca_v
        v_horiz = x * ca_v + y * sa_v
        v = -v_horiz * se_v + z * ce_v
        d = v_horiz * ce_v + z * se_v
        return u, v, d

    tris: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]] = []
    tri_colors: List[str] = []
    edges: List[Tuple[np.ndarray, float]] = []

    def add_quad_mesh(p00, p10, p11, p01, color: str = "#FFFFFF") -> None:
        tris.append((tuple(p00), tuple(p10), tuple(p11)))
        tri_colors.append(color)
        tris.append((tuple(p00), tuple(p11), tuple(p01)))
        tri_colors.append(color)

    # Quarter-section cutaway window centered toward camera (+36° +/- 46° removed => theta_keep in [82°, 350°])
    cut_start = math.radians(82.0)
    cut_end = math.radians(350.0)
    n_sec = 32
    th_sec = np.linspace(cut_start, cut_end, n_sec + 1)

    # Unified continuous axial wall grids from Chamber (+72) -> Throat (0) -> Hinge (-22) -> Exit (-170)
    z_cham = np.linspace(_CHAMBER_TOP_Z, _HINGE_Z, 26)
    r_cham_in = _chamber_to_hinge_inner(z_cham)
    r_cham_out = _chamber_to_hinge_outer(z_cham)

    # 1. Revolved Continuous Chamber + Convergent Nozzle + Throat Housing + Flexseal Wall (270-deg cutaway!)
    for iz in range(len(z_cham) - 1):
        z0, z1 = z_cham[iz], z_cham[iz + 1]
        ri0, ri1 = r_cham_in[iz], r_cham_in[iz + 1]
        ro0, ro1 = r_cham_out[iz], r_cham_out[iz + 1]
        # Distinct tone bands on cut interior/throat zone without any step discontinuities
        in_col = "#CBD5E1" if (-8.0 <= 0.5 * (z0 + z1) <= 14.0) else ("#9CA3AF" if (0.5 * (z0 + z1) < -14.0) else "#F8FAFC")
        for k in range(n_sec):
            t0, t1 = th_sec[k], th_sec[k + 1]
            # Outer continuous hourglass shell
            add_quad_mesh(
                (ro0 * math.cos(t0), ro0 * math.sin(t0), z0),
                (ro0 * math.cos(t1), ro0 * math.sin(t1), z0),
                (ro1 * math.cos(t1), ro1 * math.sin(t1), z1),
                (ro1 * math.cos(t0), ro1 * math.sin(t0), z1),
                "#FFFFFF",
            )
            # Inner smooth De Laval contour (Ø92 -> Ø26 choked throat -> Ø54 hinge)
            add_quad_mesh(
                (ri0 * math.cos(t0), ri0 * math.sin(t0), z0),
                (ri1 * math.cos(t0), ri1 * math.sin(t0), z1),
                (ri1 * math.cos(t1), ri1 * math.sin(t1), z1),
                (ri0 * math.cos(t1), ri0 * math.sin(t1), z0),
                in_col,
            )

    # Top annular rim & Throat crest visible ring line
    edges.append((np.column_stack([_CHAMBER_OR_MM * np.cos(th_sec), _CHAMBER_OR_MM * np.sin(th_sec), np.full_like(th_sec, _CHAMBER_TOP_Z)]), 1.45))
    edges.append((np.column_stack([_CHAMBER_IR_MM * np.cos(th_sec), _CHAMBER_IR_MM * np.sin(th_sec), np.full_like(th_sec, _CHAMBER_TOP_Z)]), 1.35))
    for k in range(n_sec):
        t0, t1 = th_sec[k], th_sec[k + 1]
        add_quad_mesh(
            (_CHAMBER_IR_MM * math.cos(t0), _CHAMBER_IR_MM * math.sin(t0), _CHAMBER_TOP_Z),
            (_CHAMBER_OR_MM * math.cos(t0), _CHAMBER_OR_MM * math.sin(t0), _CHAMBER_TOP_Z),
            (_CHAMBER_OR_MM * math.cos(t1), _CHAMBER_OR_MM * math.sin(t1), _CHAMBER_TOP_Z),
            (_CHAMBER_IR_MM * math.cos(t1), _CHAMBER_IR_MM * math.sin(t1), _CHAMBER_TOP_Z),
            "#E2E8F0",
        )
    # Highlight convergent corner (Z=+34), Throat Bore line (Z=0, R=13) and Flexseal Seam line (Z=-22, R=33.5)
    edges.append((np.column_stack([_CHAMBER_IR_MM * np.cos(th_sec), _CHAMBER_IR_MM * np.sin(th_sec), np.full_like(th_sec, _CONV_START_Z)]), 0.85))
    idx_th = int(np.argmin(np.abs(z_cham)))
    edges.append((np.column_stack([r_cham_in[idx_th] * np.cos(th_sec), r_cham_in[idx_th] * np.sin(th_sec), np.full_like(th_sec, z_cham[idx_th])]), 1.35))
    edges.append((np.column_stack([r_cham_out[-1] * np.cos(th_sec), r_cham_out[-1] * np.sin(th_sec), np.full_like(th_sec, _HINGE_Z)]), 1.25))
    edges.append((np.column_stack([r_cham_in[-1] * np.cos(th_sec), r_cham_in[-1] * np.sin(th_sec), np.full_like(th_sec, _HINGE_Z)]), 1.05))

    # Flat vertical cut section faces capping Chamber->Throat->Flexseal at cut_start & cut_end
    for ang_cut in (cut_start, cut_end):
        ca, sa = math.cos(ang_cut), math.sin(ang_cut)
        for iz in range(len(z_cham) - 1):
            z0, z1 = z_cham[iz], z_cham[iz + 1]
            ri0, ri1 = r_cham_in[iz], r_cham_in[iz + 1]
            ro0, ro1 = r_cham_out[iz], r_cham_out[iz + 1]
            sec_col = "#CBD5E1" if (-8.0 <= 0.5 * (z0 + z1) <= 14.0) else ("#9CA3AF" if (0.5 * (z0 + z1) < -14.0) else "#E2E8F0")
            add_quad_mesh(
                (ri0 * ca, ri0 * sa, z0),
                (ro0 * ca, ro0 * sa, z0),
                (ro1 * ca, ro1 * sa, z1),
                (ri1 * ca, ri1 * sa, z1),
                sec_col,
            )
        edges.append((np.column_stack([r_cham_in * ca, r_cham_in * sa, z_cham]), 1.65))
        edges.append((np.column_stack([r_cham_out * ca, r_cham_out * sa, z_cham]), 1.65))
        edges.append((np.array([[r_cham_in[0] * ca, r_cham_in[0] * sa, z_cham[0]], [r_cham_out[0] * ca, r_cham_out[0] * sa, z_cham[0]]]), 1.5))

    # 2. Continuous Flared Bell Petals + Insertion Wedges clipped cleanly to [cut_start, cut_end] = [82°, 350°]
    zs = np.linspace(_HINGE_Z, _BELL_EXIT_Z, 28)
    r_in = _bell_radius_profile(zs, _R_EXIT_DEPLOYED_MM)
    r_out = r_in + _WALL_T_MM
    hw_w = _insertion_half_angle_profile(zs)

    petal_centers_deg = (32.0, 152.0, 272.0)  # Petals: 32° wraps cutaway window; 152° & 272° intact
    wedge_centers_deg = (92.0, 212.0, 332.0)  # Wedges + 3x actuators at 92° (right), 212° (back), 332° (left)

    for pc_deg in petal_centers_deg:
        pc = math.radians(pc_deg)
        for iz in range(len(zs) - 1):
            a0a = max(pc - math.pi / 3.0 + hw_w[iz], cut_start)
            a1a = min(pc + math.pi / 3.0 - hw_w[iz], cut_end)
            a0b = max(pc - math.pi / 3.0 + hw_w[iz + 1], cut_start)
            a1b = min(pc + math.pi / 3.0 - hw_w[iz + 1], cut_end)
            if pc_deg == 32.0:
                segs = [
                    (max(math.radians(332.0) + hw_w[iz], cut_start), min(math.radians(350.0), cut_end),
                     max(math.radians(332.0) + hw_w[iz + 1], cut_start), min(math.radians(350.0), cut_end)),
                    (max(math.radians(82.0), cut_start), min(math.radians(92.0) - hw_w[iz], cut_end),
                     max(math.radians(82.0), cut_start), min(math.radians(92.0) - hw_w[iz + 1], cut_end)),
                ]
            else:
                segs = [(a0a, a1a, a0b, a1b)]

            for sa0, sa1, sb0, sb1 in segs:
                if sa1 <= sa0 + 1e-4 or sb1 <= sb0 + 1e-4:
                    continue
                n_a = 10
                ang_a = np.linspace(sa0, sa1, n_a + 1)
                ang_b = np.linspace(sb0, sb1, n_a + 1)
                for ia in range(n_a):
                    add_quad_mesh(
                        (r_out[iz] * math.cos(ang_a[ia]), r_out[iz] * math.sin(ang_a[ia]), zs[iz]),
                        (r_out[iz] * math.cos(ang_a[ia + 1]), r_out[iz] * math.sin(ang_a[ia + 1]), zs[iz]),
                        (r_out[iz + 1] * math.cos(ang_b[ia + 1]), r_out[iz + 1] * math.sin(ang_b[ia + 1]), zs[iz + 1]),
                        (r_out[iz + 1] * math.cos(ang_b[ia]), r_out[iz + 1] * math.sin(ang_b[ia]), zs[iz + 1]),
                        "#FFFFFF",
                    )
                    add_quad_mesh(
                        (r_in[iz] * math.cos(ang_a[ia]), r_in[iz] * math.sin(ang_a[ia]), zs[iz]),
                        (r_in[iz + 1] * math.cos(ang_b[ia]), r_in[iz + 1] * math.sin(ang_b[ia]), zs[iz + 1]),
                        (r_in[iz + 1] * math.cos(ang_b[ia + 1]), r_in[iz + 1] * math.sin(ang_b[ia + 1]), zs[iz + 1]),
                        (r_in[iz] * math.cos(ang_a[ia + 1]), r_in[iz] * math.sin(ang_a[ia + 1]), zs[iz]),
                        "#F8FAFC",
                    )
                if iz == len(zs) - 2:
                    edges.append((np.column_stack([r_out[-1] * np.cos(ang_b), r_out[-1] * np.sin(ang_b), np.full_like(ang_b, zs[-1])]), 1.65))
                    edges.append((np.column_stack([r_in[-1] * np.cos(ang_b), r_in[-1] * np.sin(ang_b), np.full_like(ang_b, zs[-1])]), 1.25))
                    for ia in range(n_a):
                        add_quad_mesh(
                            (r_in[-1] * math.cos(ang_b[ia]), r_in[-1] * math.sin(ang_b[ia]), zs[-1]),
                            (r_out[-1] * math.cos(ang_b[ia]), r_out[-1] * math.sin(ang_b[ia]), zs[-1]),
                            (r_out[-1] * math.cos(ang_b[ia + 1]), r_out[-1] * math.sin(ang_b[ia + 1]), zs[-1]),
                            (r_in[-1] * math.cos(ang_b[ia + 1]), r_in[-1] * math.sin(ang_b[ia + 1]), zs[-1]),
                            "#E2E8F0",
                        )

    # 3. Shaded Insertion Wedges STRICTLY clipped to [cut_start, cut_end] (no triangles jutting into open cutaway!)
    for w_deg in wedge_centers_deg:
        ac = math.radians(w_deg)
        for iz in range(len(zs) - 1):
            w0a = max(ac - hw_w[iz], cut_start)
            w1a = min(ac + hw_w[iz], cut_end)
            w0b = max(ac - hw_w[iz + 1], cut_start)
            w1b = min(ac + hw_w[iz + 1], cut_end)
            if w1a <= w0a + 1e-4 or w1b <= w0b + 1e-4:
                continue
            ang_w0 = np.linspace(w0a, w1a, 6)
            ang_w1 = np.linspace(w0b, w1b, 6)
            rw0, rw1 = r_out[iz] + 1.8, r_out[iz + 1] + 1.8
            ri0, ri1 = r_in[iz], r_in[iz + 1]
            for iw in range(5):
                add_quad_mesh(
                    (rw0 * math.cos(ang_w0[iw]), rw0 * math.sin(ang_w0[iw]), zs[iz]),
                    (rw0 * math.cos(ang_w0[iw + 1]), rw0 * math.sin(ang_w0[iw + 1]), zs[iz]),
                    (rw1 * math.cos(ang_w1[iw + 1]), rw1 * math.sin(ang_w1[iw + 1]), zs[iz + 1]),
                    (rw1 * math.cos(ang_w1[iw]), rw1 * math.sin(ang_w1[iw]), zs[iz + 1]),
                    "#D1D5DB",
                )
                add_quad_mesh(
                    (ri0 * math.cos(ang_w0[iw]), ri0 * math.sin(ang_w0[iw]), zs[iz]),
                    (ri1 * math.cos(ang_w1[iw]), ri1 * math.sin(ang_w1[iw]), zs[iz + 1]),
                    (ri1 * math.cos(ang_w1[iw + 1]), ri1 * math.sin(ang_w1[iw + 1]), zs[iz + 1]),
                    (ri0 * math.cos(ang_w0[iw + 1]), ri0 * math.sin(ang_w0[iw + 1]), zs[iz]),
                    "#E5E7EB",
                )
            if iz == len(zs) - 2:
                edges.append((np.column_stack([rw1 * np.cos(ang_w1), rw1 * np.sin(ang_w1), np.full_like(ang_w1, zs[-1])]), 1.55))
                edges.append((np.column_stack([ri1 * np.cos(ang_w1), ri1 * np.sin(ang_w1), np.full_like(ang_w1, zs[-1])]), 1.25))
                for iw in range(5):
                    add_quad_mesh(
                        (ri1 * math.cos(ang_w1[iw]), ri1 * math.sin(ang_w1[iw]), zs[-1]),
                        (rw1 * math.cos(ang_w1[iw]), rw1 * math.sin(ang_w1[iw]), zs[-1]),
                        (rw1 * math.cos(ang_w1[iw + 1]), rw1 * math.sin(ang_w1[iw + 1]), zs[-1]),
                        (ri1 * math.cos(ang_w1[iw + 1]), ri1 * math.sin(ang_w1[iw + 1]), zs[-1]),
                        "#CBD5E1",
                    )

        for side_w in (-1.0, +1.0):
            ew_ang = ac + side_w * hw_w
            in_win = (ew_ang >= cut_start - 1e-4) & (ew_ang <= cut_end + 1e-4)
            if np.count_nonzero(in_win) >= 2:
                edges.append((np.column_stack([(r_out[in_win] + 1.8) * np.cos(ew_ang[in_win]), (r_out[in_win] + 1.8) * np.sin(ew_ang[in_win]), zs[in_win]]), 1.45))

        ca, sa = math.cos(ac), math.sin(ac)
        p_cham = np.array([(_CHAMBER_OR_MM - 2.0) * ca, (_CHAMBER_OR_MM - 2.0) * sa, 49.0])
        p_col = np.array([68.0 * ca, 68.0 * sa, 49.0])
        p_lug = np.array([_R_ACT_LUG_MM * ca, _R_ACT_LUG_MM * sa, -28.0])
        p_tip = np.array([_R_ACT_TIP_MM * ca, _R_ACT_TIP_MM * sa, -28.0])
        p_bell = np.array([142.0 * ca, 142.0 * sa, -116.0])
        _add_tube_mesh(tris, tri_colors, edges, p_cham, p_col, 7.2, view_dir, "#E2E8F0", n_seg=8)
        _add_tube_mesh(tris, tri_colors, edges, p_col, p_lug, 4.2, view_dir, "#FFFFFF", n_seg=8)
        _add_tube_mesh(tris, tri_colors, edges, p_lug, p_tip, 5.2, view_dir, "#FFFFFF", n_seg=8)
        _add_tube_mesh(tris, tri_colors, edges, p_lug, p_bell, 3.8, view_dir, "#E5E7EB", n_seg=8)

    # Cap cut bell section planes cleanly at cut_start (82°) and cut_end (350°) accounting for wedge thickness!
    def _in_any_wedge(ang: float, hw_val: float) -> bool:
        return any(math.cos(ang - math.radians(wd)) >= math.cos(hw_val + 1e-4) for wd in wedge_centers_deg)

    for ang_cut in (cut_start, cut_end):
        ca, sa = math.cos(ang_cut), math.sin(ang_cut)
        r_cap_out = np.array([r_out[i] + (1.8 if _in_any_wedge(ang_cut, float(hw_w[i])) else 0.0) for i in range(len(zs))])
        for iz in range(len(zs) - 1):
            cap_col = "#CBD5E1" if _in_any_wedge(ang_cut, float(0.5 * (hw_w[iz] + hw_w[iz + 1]))) else "#E2E8F0"
            add_quad_mesh(
                (r_in[iz] * ca, r_in[iz] * sa, zs[iz]),
                (r_cap_out[iz] * ca, r_cap_out[iz] * sa, zs[iz]),
                (r_cap_out[iz + 1] * ca, r_cap_out[iz + 1] * sa, zs[iz + 1]),
                (r_in[iz + 1] * ca, r_in[iz + 1] * sa, zs[iz + 1]),
                cap_col,
            )
        edges.append((np.column_stack([r_in * ca, r_in * sa, zs]), 1.65))
        edges.append((np.column_stack([r_cap_out * ca, r_cap_out * sa, zs]), 1.65))
        edges.append((np.array([[r_in[-1] * ca, r_in[-1] * sa, zs[-1]], [r_cap_out[-1] * ca, r_cap_out[-1] * sa, zs[-1]]]), 1.55))

    tri_arr = np.asarray(tris, dtype=np.float64)
    u_t, v_t, d_t = proj(tri_arr)
    d_mean = d_t.mean(axis=1)
    order = np.argsort(d_mean)
    for idx in order:
        ax.add_patch(
            Polygon(np.column_stack([u_t[idx], v_t[idx]]), closed=True, facecolor=tri_colors[idx], edgecolor="none", zorder=2)
        )

    t_uv = np.stack([u_t, v_t], axis=-1)
    t_xmin = t_uv[:, :, 0].min(axis=1)
    t_xmax = t_uv[:, :, 0].max(axis=1)
    t_ymin = t_uv[:, :, 1].min(axis=1)
    t_ymax = t_uv[:, :, 1].max(axis=1)
    a_p, b_p, c_p = t_uv[:, 0, :], t_uv[:, 1, :], t_uv[:, 2, :]
    v0 = c_p - a_p
    v1 = b_p - a_p
    d00 = np.einsum("ij,ij->i", v0, v0)
    d01 = np.einsum("ij,ij->i", v0, v1)
    d11 = np.einsum("ij,ij->i", v1, v1)
    denom = d00 * d11 - d01 * d01
    valid_tri = np.abs(denom) > 1e-8

    # Smooth continuous outer silhouettes along Chamber -> Hourglass Throat -> Bell (petals or wedge backs)
    z_full_sil = np.concatenate([z_cham, zs[1:]])
    for theta_sil in (az + math.pi / 2.0, az - math.pi / 2.0):
        r_bell_sil = np.array([r_out[i] + (1.8 if _in_any_wedge(theta_sil, float(hw_w[i])) else 0.0) for i in range(1, len(zs))])
        r_full_sil = np.concatenate([r_cham_out, r_bell_sil])
        edges.append((np.column_stack([r_full_sil * math.cos(theta_sil), r_full_sil * math.sin(theta_sil), z_full_sil]), 1.65))

    for curve_pts, lw_line in edges:
        sub_pts = []
        for k in range(len(curve_pts) - 1):
            for f in np.linspace(0.0, 1.0, 6, endpoint=(k == len(curve_pts) - 2)):
                sub_pts.append((1.0 - f) * curve_pts[k] + f * curve_pts[k + 1])
        pts_3d = np.asarray(sub_pts, dtype=np.float64)
        eu, ev, ed = proj(pts_3d)
        vis = np.ones(len(eu), dtype=bool)
        for m in range(len(eu)):
            px_m, py_m, pd_m = eu[m], ev[m], ed[m]
            cand = valid_tri & (t_xmin <= px_m) & (t_xmax >= px_m) & (t_ymin <= py_m) & (t_ymax >= py_m) & (d_t.max(axis=1) > pd_m + 5.5)
            if not np.any(cand):
                continue
            v2 = np.column_stack([px_m - a_p[cand, 0], py_m - a_p[cand, 1]])
            d20 = np.einsum("ij,ij->i", v2, v0[cand])
            d21 = np.einsum("ij,ij->i", v2, v1[cand])
            inv = 1.0 / denom[cand]
            bu = (d11[cand] * d20 - d01[cand] * d21) * inv
            bv = (d00[cand] * d21 - d01[cand] * d20) * inv
            inside = (bu >= -1e-3) & (bv >= -1e-3) & (bu + bv <= 1.002)
            if np.any(inside):
                dcand = d_t[cand]
                bw = 1.0 - bu - bv
                d_surf = bw[inside] * dcand[inside, 0] + bv[inside] * dcand[inside, 1] + bu[inside] * dcand[inside, 2]
                if np.any(d_surf > pd_m + 5.5):
                    vis[m] = False

        start = None
        for m in range(len(vis)):
            if vis[m] and start is None:
                start = m
            elif (not vis[m] or m == len(vis) - 1) and start is not None:
                end = m + 1 if vis[m] else m
                if end - start >= 2:
                    ax.plot(eu[start:end], ev[start:end], color="#111111", lw=lw_line, solid_capstyle="round", zorder=8)
                start = None

    # Clean isometric callouts pointing directly onto the exposed internal De Laval throat & flexseal!
    p_th = proj(np.array([[13.0 * math.cos(cut_start), 13.0 * math.sin(cut_start), 0.0]]))
    p_fl = proj(np.array([[30.0 * math.cos(cut_end), 30.0 * math.sin(cut_end), -19.0]]))
    _draw_leader(ax, (float(p_th[0][0]), float(p_th[1][0])), (88.0, 22.0), "THROAT Ø26.0", ha="left", fontsize=6.6)
    _draw_leader(ax, (float(p_fl[0][0]), float(p_fl[1][0])), (-125.0, -52.0), "FLEXSEAL (Z=-22)", ha="right", fontsize=6.5)

    ax.set_xlim(-245, 250)
    ax.set_ylim(-232, 122)
    ax.text(0.0, -226.0, "ISOMETRIC CUTAWAY VIEW — CONTINUOUS THROAT & DEPLOYED BELL", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#111111")


def _draw_sheet_chrome(fig: plt.Figure) -> None:
    """Draw ASME Y14.5 outer border, zone grid (A-F, 1-8), Notes, Revisions Table, and Title Block."""
    ax_bg = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax_bg.set_zorder(-10)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    ax_bg.add_patch(Rectangle((0.015, 0.015), 0.970, 0.970, fill=False, edgecolor="#111111", lw=1.2))
    ax_bg.add_patch(Rectangle((0.032, 0.038), 0.936, 0.924, fill=False, edgecolor="#111111", lw=1.8))

    xs = np.linspace(0.032, 0.968, 9)
    for idx, x in enumerate(xs):
        ax_bg.plot([x, x], [0.962, 0.985], color="#111111", lw=0.75)
        ax_bg.plot([x, x], [0.015, 0.038], color="#111111", lw=0.75)
        if idx < 8:
            xm = 0.5 * (xs[idx] + xs[idx + 1])
            lbl = str(8 - idx)
            ax_bg.text(xm, 0.9735, lbl, ha="center", va="center", fontsize=8.0, fontfamily="monospace", color="#222222")
            ax_bg.text(xm, 0.0265, lbl, ha="center", va="center", fontsize=8.0, fontfamily="monospace", color="#222222")

    ys = np.linspace(0.038, 0.962, 7)
    for idx, y in enumerate(ys):
        ax_bg.plot([0.015, 0.032], [y, y], color="#111111", lw=0.75)
        ax_bg.plot([0.968, 0.985], [y, y], color="#111111", lw=0.75)
        if idx < 6:
            ym = 0.5 * (ys[idx] + ys[idx + 1])
            lbl = "FEDCBA"[idx]
            ax_bg.text(0.0235, ym, lbl, ha="center", va="center", fontsize=8.0, fontfamily="monospace", color="#222222")
            ax_bg.text(0.9765, ym, lbl, ha="center", va="center", fontsize=8.0, fontfamily="monospace", color="#222222")

    notes_txt = (
        "NOTES (NASA NTRS CERTIFIED DESIGN PATTERNS):\n"
        "1. THROAT (NASA SP-8115): MONOLITHIC GRAPHITE/C-SiC INSERT (Ø26 MM;\n"
        "   12.5:1 CHAMBER CONTRACTION) INTEGRAL TO INSULATED PRESSURE CASE.\n"
        "2. HINGE JOINT (NASA CR-72889 / STEINETZ GRC): LAMINATED ELASTOMER-\n"
        "   METAL FLEXSEAL IN COMPRESSION BEHIND BRAIDED CARBON ROPE BARRIER.\n"
        "3. SEAM SEALS (NASA GRC LEW-15548): NEXTEL BRAIDED CERAMIC + INCONEL\n"
        "   WIRE-MESH DYNAMIC SEALS FLANKING 3x TAPERED INSERTION WEDGES.\n"
        "4. BELL ENVELOPE: AR 32.4:1 (Ø161 STOWED) -> AR 155:1 (Ø337 DEPLOYED).\n"
        "5. SCOPE: SUBSCALE RADIAL-FLEX DEMONSTRATOR (FLIGHT AR75: Ø31.9, AR 15.13->75)."
    )
    ax_bg.text(0.042, 0.946, notes_txt, ha="left", va="top", fontsize=7.2, linespacing=1.42, fontfamily="monospace", color="#111111")

    ax_bg.add_patch(Rectangle((0.635, 0.896), 0.333, 0.066, facecolor="#FFFFFF", edgecolor="#111111", lw=1.3))
    ax_bg.plot([0.635, 0.968], [0.942, 0.942], color="#111111", lw=1.0)
    ax_bg.plot([0.635, 0.968], [0.919, 0.919], color="#111111", lw=0.8)
    for vx in (0.675, 0.715, 0.875, 0.925):
        ax_bg.plot([vx, vx], [0.896, 0.942], color="#111111", lw=0.8)
    ax_bg.text(0.8015, 0.952, "REVISIONS", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#111111")
    for xh, htxt in ((0.655, "ZONE"), (0.695, "REV"), (0.795, "DESCRIPTION"), (0.900, "DATE"), (0.9465, "BY")):
        ax_bg.text(xh, 0.930, htxt, ha="center", va="center", fontsize=6.8, fontweight="bold", color="#222222")
    for xh, rtxt in ((0.655, "B2"), (0.695, "D"), (0.795, "90-DEG ISOMETRIC CUTAWAY + CONT. THROAT"), (0.900, "2026-11"), (0.9465, "ENG")):
        ax_bg.text(xh, 0.907, rtxt, ha="center", va="center", fontsize=6.1, color="#111111")

    ax_bg.add_patch(Rectangle((0.635, 0.038), 0.333, 0.132, facecolor="#FFFFFF", edgecolor="#111111", lw=1.5))
    ax_bg.plot([0.742, 0.742], [0.038, 0.170], color="#111111", lw=1.1)
    ax_bg.plot([0.870, 0.870], [0.038, 0.170], color="#111111", lw=1.1)
    ax_bg.plot([0.742, 0.968], [0.108, 0.108], color="#111111", lw=1.0)
    ax_bg.plot([0.742, 0.870], [0.139, 0.139], color="#111111", lw=0.8)
    ax_bg.plot([0.742, 0.870], [0.073, 0.073], color="#111111", lw=0.8)
    ax_bg.plot([0.635, 0.742], [0.076, 0.076], color="#111111", lw=0.8)

    tol_txt = (
        "UNLESS OTHERWISE SPECIFIED:\n"
        "DIMENSIONS ARE IN MILLIMETERS\n"
        "LINEAR TOL: X.X +/- 0.25 MM\n"
        "ANGULAR TOL: +/- 0.5°\n"
        "THIRD ANGLE PROJECTION"
    )
    ax_bg.text(0.6885, 0.125, tol_txt, ha="center", va="center", fontsize=6.1, linespacing=1.35, color="#222222")
    cx, cy = 0.674, 0.057
    ax_bg.add_patch(Circle((cx, cy), 0.0085, fill=False, edgecolor="#111111", lw=0.9))
    ax_bg.add_patch(Circle((cx, cy), 0.0042, fill=False, edgecolor="#111111", lw=0.9))
    ax_bg.add_patch(Polygon([(0.692, cy - 0.005), (0.712, cy - 0.009), (0.712, cy + 0.009), (0.692, cy + 0.005)], closed=True, fill=False, edgecolor="#111111", lw=0.9))

    ax_bg.text(0.748, 0.154, "DRAWN:   A. DESIGNER", ha="left", va="center", fontsize=6.6, fontfamily="monospace", color="#111111")
    ax_bg.text(0.748, 0.123, "CHECKED: NASA NTRS PATTERN", ha="left", va="center", fontsize=6.4, fontfamily="monospace", color="#111111")
    ax_bg.text(0.748, 0.090, "SCALE:   1:4  (DET 2:1/3:1)", ha="left", va="center", fontsize=6.4, fontfamily="monospace", color="#111111")
    ax_bg.text(0.748, 0.055, "SHEET 1 OF 1   A3", ha="left", va="center", fontsize=6.6, fontfamily="monospace", color="#111111")

    ax_bg.text(0.919, 0.146, "ADAPTIVE NOZZLE\nRADIAL-FLEX CONCEPT", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#111111")
    ax_bg.text(0.919, 0.082, "SP-8115 / CR-72889\nBLENDED ASSEMBLY", ha="center", va="center", fontsize=6.6, color="#222222")
    ax_bg.text(0.919, 0.051, "DWG NO: AR75-RF-001", ha="center", va="center", fontsize=6.7, fontfamily="monospace", fontweight="bold", color="#111111")


def export_radial_mechanical_blueprint(
    root_dir: Optional[pathlib.Path] = None,
    artifact_copy_dir: Optional[pathlib.Path] = None,
) -> Dict[str, pathlib.Path]:
    """Generate the ASME-style multi-view mechanical blueprint PNG & PDF of the user's nozzle."""
    root = pathlib.Path(root_dir) if root_dir is not None else pathlib.Path(__file__).resolve().parents[3]
    plot_dir = root / "outputs" / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(16.5, 11.7), facecolor="#FFFFFF")
    _draw_sheet_chrome(fig)

    ax_bot = fig.add_axes((0.30, 0.515, 0.31, 0.39), facecolor="#FFFFFF")
    ax_side = fig.add_axes((0.30, 0.055, 0.31, 0.43), facecolor="#FFFFFF")
    ax_stowed = fig.add_axes((0.048, 0.055, 0.23, 0.43), facecolor="#FFFFFF")
    ax_iso = fig.add_axes((0.635, 0.495, 0.325, 0.385), facecolor="#FFFFFF")
    ax_deta = fig.add_axes((0.635, 0.185, 0.165, 0.295), facecolor="#FFFFFF")
    ax_detb = fig.add_axes((0.805, 0.185, 0.158, 0.295), facecolor="#FFFFFF")

    _draw_bottom_view(ax_bot)
    _draw_side_view_deployed(ax_side)
    _draw_side_view_stowed(ax_stowed)
    _draw_isometric_hlr(ax_iso)
    _draw_detail_a(ax_deta)
    _draw_detail_b(ax_detb)

    png_path = plot_dir / "adaptive_nozzle_mechanical_blueprint.png"
    pdf_path = plot_dir / "adaptive_nozzle_mechanical_blueprint.pdf"
    fig.savefig(png_path, dpi=260, facecolor="#FFFFFF")
    fig.savefig(pdf_path, facecolor="#FFFFFF")
    plt.close(fig)

    out = {"png": png_path, "pdf": pdf_path}
    if artifact_copy_dir is not None:
        artifact_copy_dir.mkdir(parents=True, exist_ok=True)
        art_png = artifact_copy_dir / "adaptive_nozzle_mechanical_blueprint.png"
        shutil.copy2(png_path, art_png)
        out["artifact_png"] = art_png
    return out


if __name__ == "__main__":
    res = export_radial_mechanical_blueprint()
    print("Generated mechanical blueprint:", {k: str(v) for k, v in res.items()})
