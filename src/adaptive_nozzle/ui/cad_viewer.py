"""Vectorized 3D Plotly CAD viewport builder, triangle culling, and CAD layer palettes."""
from __future__ import annotations

import json
import math
import time
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from adaptive_nozzle.cad.radial_nozzle_cad_exporter import build_radial_nozzle_cad_scene
from adaptive_nozzle.cad.rocket_cad_exporter import (
    CadAssemblySpec,
    CadMeshScene,
    build_adaptive_rocket_cad_scene,
    extract_authoritative_cad_spec,
)
from adaptive_nozzle.ui.solver_guard import CACHE_TTL, solver_session_guard

LAYER_COLORS: Dict[str, str] = {
    "AIRFRAME_NOSE_OGIVE": "#94A3B8",
    "AIRFRAME_BODY_SHROUD": "#CBD5E1",
    "AIRFRAME_FINS": "#F97316",
    "MOTOR_CASE_WALL": "#334155",
    "BATES_PROPELLANT_GRAINS": "#E11D48",
    "CHAMBER_CONVERGENT_THROAT": "#F59E0B",
    "FIXED_RAO_CORE_BELL": "#06B6D4",
    "PETALS_DEPLOYED_CC_ZRC": "#EF4444",
    "PETALS_PYROGEL_TI_SKIN": "#10B981",
    "PETALS_STOWED_AR15": "#A855F7",
    "PETAL_HAT_STIFFENERS": "#FACC15",
    "LINEAR_GUIDE_RAILS": "#2563EB",
    "BALL_SCREWS_AND_DRIVE": "#0284C7",
    "RL10B2_BELT_AND_ACTUATOR": "#84CC16",
    "RL10_DOUBLE_FINGER_SEALS": "#8B5CF6",
    "ANNOTATIONS_DATUMS": "#475569",
}

LAYER_DESCRIPTIONS: Dict[str, str] = {
    "AIRFRAME_NOSE_OGIVE": "Tangent ogive nosecone",
    "AIRFRAME_BODY_SHROUD": "Airframe shroud & forward payload bay",
    "AIRFRAME_FINS": "3x swept stabilizing fins (60/180/300 deg)",
    "MOTOR_CASE_WALL": "Cutaway titanium motor casing",
    "BATES_PROPELLANT_GRAINS": "6x BATES AP/Al/HTPB propellant grains",
    "CHAMBER_CONVERGENT_THROAT": "Convergent neck & refractory throat (At = 8.0 cm2)",
    "FIXED_RAO_CORE_BELL": "80% Rao TOP fixed bell core (AR0 = 15.13)",
    "PETALS_DEPLOYED_CC_ZRC": "3x 3D C/C-ZrC radiative sliding petals",
    "PETALS_PYROGEL_TI_SKIN": "Pyrogel 2250 + Ti-6Al-4V petal backskin",
    "PETALS_STOWED_AR15": "Ghost launch stowed envelope (AR0 = 15.13)",
    "PETAL_HAT_STIFFENERS": "12x C/C-ZrC hat stiffeners + Pyrogel pads",
    "LINEAR_GUIDE_RAILS": "3x slotted Ti-6Al-4V slant rails & bearing shoes",
    "BALL_SCREWS_AND_DRIVE": "3x synchronous ball screws (16 mm lead) & collars",
    "RL10B2_BELT_AND_ACTUATOR": "RL10B-2 Kevlar master belt, 15:1 gearbox & EC-4pole",
    "RL10_DOUBLE_FINGER_SEALS": "6x RL10-class Inconel X-750 double finger seals",
    "ANNOTATIONS_DATUMS": "Axis centerline & datum references",
}

DEFAULT_VISIBLE_LAYERS: set[str] = set(LAYER_COLORS) - {"PETALS_STOWED_AR15"}

RADIAL_LAYER_COLORS: Dict[str, str] = {
    "RF_CHAMBER_THROAT_CORE": "#94A3B8",
    "RF_SP8115_GRAPHITE_INSERT": "#334155",
    "RF_CR72889_FLEXSEAL": "#D97706",
    "RF_CARBON_ROPE_BARRIER": "#F59E0B",
    "RF_PETALS_DEPLOYED_BELL": "#EA580C",
    "RF_INSERTION_WEDGES_3X": "#FBBF24",
    "RF_NEXTEL_INCONEL_SEALS": "#06B6D4",
    "RF_ACTUATOR_TRUSS_120DEG": "#60A5FA",
    "RF_STOWED_ENVELOPE_REF": "#A855F7",
    "ANNOTATIONS_DATUMS": "#475569",
}

RADIAL_LAYER_DESCRIPTIONS: Dict[str, str] = {
    "RF_CHAMBER_THROAT_CORE": "Hourglass chamber & choked Ø26 mm throat core",
    "RF_SP8115_GRAPHITE_INSERT": "NASA SP-8115 high-density graphite throat sleeve",
    "RF_CR72889_FLEXSEAL": "NASA CR-72889 laminated Ti/elastomer pivot flexseal",
    "RF_CARBON_ROPE_BARRIER": "NASA GRC braided carbon-rope thermal barrier",
    "RF_PETALS_DEPLOYED_BELL": "3x C/C-ZrC flaring petals (32° / 152° / 272°)",
    "RF_INSERTION_WEDGES_3X": "3x tapered V-gap insertion wedges (92° / 212° / 332°)",
    "RF_NEXTEL_INCONEL_SEALS": "6x Nextel 440 / Inconel X-750 spring seam seals",
    "RF_ACTUATOR_TRUSS_120DEG": "3x external 120° actuator trusses (Ø408 pitch)",
    "RF_STOWED_ENVELOPE_REF": "Stowed Ø161 mm reference bell (AR 32.4:1)",
    "ANNOTATIONS_DATUMS": "Axis centerline & pivot datum references",
}

DEFAULT_RADIAL_VISIBLE_LAYERS: set[str] = set(RADIAL_LAYER_COLORS) - {"RF_STOWED_ENVELOPE_REF"}


def compute_deploy_fraction(spec: CadAssemblySpec, active_ar: float) -> float:
    """Convert instantaneous nozzle area ratio AR(t) to linear stroke fraction in [0, 1]."""
    sqrt0 = math.sqrt(max(spec.ar0, 1.0))
    sqrt1 = math.sqrt(max(spec.ar_max, spec.ar0 + 1e-6))
    sqrtc = math.sqrt(max(active_ar, spec.ar0))
    return float(min(max((sqrtc - sqrt0) / max(sqrt1 - sqrt0, 1e-9), 0.0), 1.0))


def _scene_cache_key(params: dict) -> str:
    keys = ("At", "AR0", "ARmax", "diameter", "impulse", "burnTime", "dryMass", "skirtHalfAngleDeg")
    return json.dumps({k: params.get(k) for k in keys}, sort_keys=True)


@st.cache_data(max_entries=32, ttl=CACHE_TTL, show_spinner=False)
def _build_cached_scene(spec_signature: str, deploy_q: float, params_full_json: str) -> CadMeshScene:
    _ = spec_signature
    params = json.loads(params_full_json)
    with solver_session_guard():
        spec = extract_authoritative_cad_spec(params)
        return build_adaptive_rocket_cad_scene(spec=spec, cutaway_sector_deg=270.0, deploy_fraction=deploy_q)


@st.cache_data(max_entries=32, ttl=CACHE_TTL, show_spinner=False)
def _cached_layer_mesh_arrays(
    spec_signature: str, deploy_q: float, params_full_json: str
) -> Tuple[CadAssemblySpec, Dict[str, np.ndarray]]:
    """Pre-convert per-layer triangle lists into float32 (N, 3, 3) arrays once per pose."""
    scene = _build_cached_scene(spec_signature, deploy_q, params_full_json)
    arrays: Dict[str, np.ndarray] = {}
    for lname, tris in scene.triangles_by_layer.items():
        if tris:
            arrays[lname] = np.asarray(tris, dtype=np.float32)
    return scene.spec, arrays


@st.cache_data(max_entries=32, ttl=CACHE_TTL, show_spinner=False)
def _cached_radial_layer_mesh_arrays(
    deploy_q: float, cutaway_sector_deg: float
) -> Tuple[CadAssemblySpec, Dict[str, np.ndarray]]:
    """Pre-convert 3-sector radial-flex CAD layers into float32 (N, 3, 3) arrays."""
    scene = build_radial_nozzle_cad_scene(
        cutaway_sector_deg=float(cutaway_sector_deg),
        deploy_fraction=float(deploy_q),
    )
    arrays: Dict[str, np.ndarray] = {}
    for lname, tris in scene.triangles_by_layer.items():
        if tris:
            arrays[lname] = np.asarray(tris, dtype=np.float32)
    return scene.spec, arrays


def _filter_tris_z_window(
    tris_or_arr: Sequence[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]] | np.ndarray,
    z_min: float,
    z_max: float,
) -> np.ndarray:
    """Vectorized axial bounding-box triangle cull over [z_min, z_max] mm."""
    arr = np.asarray(tris_or_arr, dtype=np.float32)
    if arr.size == 0 or arr.ndim != 3:
        return np.empty((0, 3, 3), dtype=np.float32)
    zs = arr[:, :, 2]
    mask = (zs.max(axis=1) >= z_min) & (zs.min(axis=1) <= z_max)
    return arr[mask]


def _add_mesh3d_layers_to_fig(
    fig: go.Figure,
    layer_order: Sequence[str],
    vis_set: set[str],
    mesh_arrays: Dict[str, np.ndarray],
    colors: Dict[str, str],
    descriptions: Dict[str, str],
    opacity_overrides: Optional[Dict[str, float]] = None,
    z_cull_layers: Optional[set[str]] = None,
) -> int:
    """Pack filtered CAD triangle arrays into Plotly Mesh3d traces cleanly without duplication."""
    active_tris = 0
    op_map = opacity_overrides or {}
    cull_set = z_cull_layers or set()

    for lname in layer_order:
        if lname not in vis_set:
            continue
        arr = mesh_arrays.get(lname)
        if arr is None or arr.size == 0:
            continue
        if lname in cull_set:
            arr = _filter_tris_z_window(arr, -520.0, 320.0)
            if arr.size == 0:
                continue

        active_tris += int(arr.shape[0])
        pts = arr.reshape(-1, 3)
        n_idx = np.arange(pts.shape[0], dtype=np.int32)
        color = colors.get(lname, "#64748b")
        label = descriptions.get(lname, lname)
        opacity = float(op_map.get(lname, 1.0))

        fig.add_trace(
            go.Mesh3d(
                x=pts[:, 0],
                y=pts[:, 1],
                z=pts[:, 2],
                i=n_idx[0::3],
                j=n_idx[1::3],
                k=n_idx[2::3],
                name=label,
                color=color,
                opacity=opacity,
                flatshading=True,
                lighting=dict(ambient=0.66, diffuse=0.84, specular=0.45, roughness=0.35, fresnel=0.16),
                lightposition=dict(x=900, y=700, z=1400),
                hovertemplate=f"<b>{label}</b><br>X: %{{x:.1f}} mm<br>Y: %{{y:.1f}} mm<br>Z: %{{z:.1f}} mm<extra></extra>",
                showlegend=True,
            )
        )
    return active_tris


def cad_scene_to_plotly_figure(
    params: dict,
    deploy_fraction: float,
    visible_layers: Iterable[str],
    view_mode: str = "Nozzle & Actuator Close-Up",
    camera_preset: str = "Isometric",
    active_ar: float = 75.0,
    alt_km: float = 72.1,
    time_s: float = 47.39,
    cad_architecture: str = "rocket_sliding_petal",
) -> go.Figure:
    """Render vectorized 3D CAD triangles and datums into a dark-theme Plotly figure."""
    t_start = time.perf_counter()
    deploy_q = round(min(max(float(deploy_fraction), 0.0), 1.0), 3)
    vis_set = set(visible_layers)
    fig = go.Figure()

    if cad_architecture == "radial_flex":
        cutaway_deg = 270.0 if ("Cutaway" in view_mode or camera_preset == "Cutaway Inside") else 360.0
        spec, mesh_arrays = _cached_radial_layer_mesh_arrays(deploy_q, cutaway_deg)
        layer_order = [
            "RF_STOWED_ENVELOPE_REF",
            "RF_CHAMBER_THROAT_CORE",
            "RF_SP8115_GRAPHITE_INSERT",
            "RF_CR72889_FLEXSEAL",
            "RF_CARBON_ROPE_BARRIER",
            "RF_PETALS_DEPLOYED_BELL",
            "RF_INSERTION_WEDGES_3X",
            "RF_NEXTEL_INCONEL_SEALS",
            "RF_ACTUATOR_TRUSS_120DEG",
        ]
        active_tris = _add_mesh3d_layers_to_fig(
            fig,
            layer_order=layer_order,
            vis_set=vis_set,
            mesh_arrays=mesh_arrays,
            colors=RADIAL_LAYER_COLORS,
            descriptions=RADIAL_LAYER_DESCRIPTIONS,
            opacity_overrides={"RF_STOWED_ENVELOPE_REF": 0.24, "RF_CHAMBER_THROAT_CORE": 0.92},
        )
        if "ANNOTATIONS_DATUMS" in vis_set or "RF_DATUMS_ANNOTATIONS" in vis_set:
            fig.add_trace(
                go.Scatter3d(
                    x=[0.0, 0.0],
                    y=[0.0, 0.0],
                    z=[-195.0, 95.0],
                    mode="lines",
                    line=dict(color="#64748b", width=3, dash="dash"),
                    name="Thrust centerline datum",
                    hoverinfo="skip",
                )
            )
        cam_map = {
            "Isometric": dict(eye=dict(x=1.42, y=1.08, z=0.55), center=dict(x=0.0, y=0.0, z=-0.12), up=dict(x=0.0, y=0.0, z=1.0)),
            "Side Profile": dict(eye=dict(x=0.0, y=-2.15, z=-0.05), center=dict(x=0.0, y=0.0, z=-0.12), up=dict(x=0.0, y=0.0, z=1.0)),
            "Aft Nozzle End": dict(eye=dict(x=0.01, y=-0.01, z=-2.25), center=dict(x=0.0, y=0.0, z=-0.08), up=dict(x=0.0, y=1.0, z=0.0)),
            "Cutaway Inside": dict(eye=dict(x=1.28, y=0.98, z=0.22), center=dict(x=0.0, y=0.0, z=-0.12), up=dict(x=0.0, y=0.0, z=1.0)),
        }
        xy_range: list[float] = [-240.0, 240.0]
        z_range: list[float] = [-200.0, 100.0]
        exit_od_mm = 2.0 * (spec.r_tip_exit_mm + spec.cc_shell_thick_mm)
        title_html = (
            f"<span style='color:#60A5FA'><b>Radial-Flex 3D CAD (3 Petals + 3 V-Wedges)</b></span> · "
            f"t = {time_s:.2f} s · "
            f"<span style='color:#34D399'><b>Bell AR = {spec.ar_max:.1f}:1</b></span> "
            f"(Exit OD {exit_od_mm:.0f} mm · {deploy_fraction * 100:.0f}% flared · {active_tris:,} tris · "
            f"{(time.perf_counter() - t_start) * 1000.0:.1f} ms)"
        )
    else:
        spec, mesh_arrays = _cached_layer_mesh_arrays(
            _scene_cache_key(params),
            deploy_q,
            json.dumps(params, default=float, sort_keys=True),
        )
        close_up = view_mode == "Nozzle & Actuator Close-Up"
        if close_up:
            vis_set = vis_set - {"AIRFRAME_NOSE_OGIVE"}
        layer_order = [
            "PETALS_STOWED_AR15",
            "AIRFRAME_NOSE_OGIVE",
            "AIRFRAME_BODY_SHROUD",
            "MOTOR_CASE_WALL",
            "BATES_PROPELLANT_GRAINS",
            "AIRFRAME_FINS",
            "CHAMBER_CONVERGENT_THROAT",
            "FIXED_RAO_CORE_BELL",
            "PETALS_DEPLOYED_CC_ZRC",
            "PETALS_PYROGEL_TI_SKIN",
            "PETAL_HAT_STIFFENERS",
            "LINEAR_GUIDE_RAILS",
            "BALL_SCREWS_AND_DRIVE",
            "RL10B2_BELT_AND_ACTUATOR",
            "RL10_DOUBLE_FINGER_SEALS",
        ]
        cull_set = (
            {"AIRFRAME_BODY_SHROUD", "MOTOR_CASE_WALL", "BATES_PROPELLANT_GRAINS", "AIRFRAME_FINS"}
            if close_up
            else set()
        )
        active_tris = _add_mesh3d_layers_to_fig(
            fig,
            layer_order=layer_order,
            vis_set=vis_set,
            mesh_arrays=mesh_arrays,
            colors=LAYER_COLORS,
            descriptions=LAYER_DESCRIPTIONS,
            opacity_overrides={"PETALS_STOWED_AR15": 0.24, "AIRFRAME_BODY_SHROUD": 0.72},
            z_cull_layers=cull_set,
        )

        if "ANNOTATIONS_DATUMS" in vis_set:
            z_lo = -spec.core_bell_length_mm - spec.petal_axial_length_mm - 60.0
            z_hi = 340.0 if close_up else spec.airframe_length_mm + 80.0
            fig.add_trace(
                go.Scatter3d(
                    x=[0.0, 0.0],
                    y=[0.0, 0.0],
                    z=[z_lo, z_hi],
                    mode="lines",
                    line=dict(color="#64748b", width=3, dash="dash"),
                    name="Thrust centerline datum",
                    hoverinfo="skip",
                )
            )

        if close_up:
            cam_map = {
                "Isometric": dict(eye=dict(x=1.55, y=-1.55, z=0.45), center=dict(x=0.0, y=0.0, z=-0.05), up=dict(x=0.0, y=0.0, z=1.0)),
                "Side Profile": dict(eye=dict(x=0.0, y=-2.15, z=0.0), center=dict(x=0.0, y=0.0, z=-0.05), up=dict(x=0.0, y=0.0, z=1.0)),
                "Aft Nozzle End": dict(eye=dict(x=0.01, y=-0.01, z=-2.25), center=dict(x=0.0, y=0.0, z=-0.08), up=dict(x=0.0, y=1.0, z=0.0)),
                "Cutaway Inside": dict(eye=dict(x=1.45, y=1.35, z=0.25), center=dict(x=0.0, y=0.0, z=-0.05), up=dict(x=0.0, y=0.0, z=1.0)),
            }
            z_range = [-470, 310]
            xy_range = [-320, 320]
        else:
            cam_map = {
                "Isometric": dict(eye=dict(x=1.45, y=-1.45, z=0.45), center=dict(x=0.0, y=0.0, z=0.02), up=dict(x=0.0, y=0.0, z=1.0)),
                "Side Profile": dict(eye=dict(x=0.0, y=-2.15, z=0.02), center=dict(x=0.0, y=0.0, z=0.02), up=dict(x=0.0, y=0.0, z=1.0)),
                "Aft Nozzle End": dict(eye=dict(x=0.02, y=-0.02, z=-2.35), center=dict(x=0.0, y=0.0, z=-0.20), up=dict(x=0.0, y=1.0, z=0.0)),
                "Cutaway Inside": dict(eye=dict(x=1.35, y=1.35, z=0.30), center=dict(x=0.0, y=0.0, z=0.02), up=dict(x=0.0, y=0.0, z=1.0)),
            }
            z_range = [-480, spec.airframe_length_mm + 120]
            xy_range = [-420, 420]

        render_ms = (time.perf_counter() - t_start) * 1000.0
        title_html = (
            f"<span style='color:#60A5FA'><b>Live 3D CAD Assembly</b></span> · "
            f"t = {time_s:.2f} s · Alt = {alt_km:.1f} km · "
            f"<span style='color:#34D399'><b>AR = {active_ar:.2f}</b></span> "
            f"({deploy_fraction * 100:.0f}% deployed · {active_tris:,} tris · {render_ms:.1f} ms)"
        )

    cam = cam_map.get(camera_preset, cam_map["Isometric"])
    fig.update_layout(
        title=dict(text=title_html, font=dict(size=13, color="#E2E8F0"), x=0.01, y=0.98),
        paper_bgcolor="#141C2B",
        plot_bgcolor="#0F172A",
        margin=dict(l=0, r=0, t=40, b=0),
        height=615,
        uirevision=f"{cad_architecture}|{view_mode}|{camera_preset}",
        legend=dict(
            orientation="v",
            x=1.01,
            y=0.98,
            bgcolor="rgba(15, 23, 42, 0.92)",
            bordercolor="#222F46",
            borderwidth=1,
            font=dict(size=11, color="#E2E8F0"),
        ),
        scene=dict(
            bgcolor="#0F172A",
            aspectmode="data",
            camera=cam,
            xaxis=dict(title="X (mm)", range=xy_range, backgroundcolor="#0B111E", gridcolor="#1E293B", zerolinecolor="#334155", color="#94A3B8"),
            yaxis=dict(title="Y (mm)", range=xy_range, backgroundcolor="#0F172A", gridcolor="#1E293B", zerolinecolor="#334155", color="#94A3B8"),
            zaxis=dict(title="Axial Z (mm)", range=z_range, backgroundcolor="#141C2B", gridcolor="#1E293B", zerolinecolor="#334155", color="#94A3B8"),
        ),
    )
    return fig
