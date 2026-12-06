"""CAD binary/ASCII bundle generators, ASME blueprint exports, and CSV/JSON telemetry packagers."""
from __future__ import annotations

import io
import json
import pathlib
import tempfile
import zipfile
from typing import Any, Dict

import streamlit as st

from adaptive_nozzle.cad.radial_blueprint_plotter import export_radial_mechanical_blueprint
from adaptive_nozzle.cad.radial_nozzle_cad_exporter import export_radial_cad_artifacts
from adaptive_nozzle.cad.rocket_cad_exporter import (
    build_adaptive_rocket_cad_scene,
    export_all_cad_artifacts,
    extract_authoritative_cad_spec,
    write_autocad_3dsolid_script,
    write_binary_stl,
    write_dxf,
    write_step,
)
from adaptive_nozzle.ui.solver_guard import CACHE_TTL, ROOT_DIR, solver_session_guard


@st.cache_data(max_entries=6, ttl=CACHE_TTL, show_spinner=False)
def export_cad_bytes(params_json: str, deploy_fraction: float = 1.0) -> Dict[str, Any]:
    """Generate downloadable AutoCAD DXF, ACIS 3DSOLID .scr, and binary STL files in memory."""
    params = json.loads(params_json)
    with solver_session_guard():
        spec = extract_authoritative_cad_spec(params)
        scene = build_adaptive_rocket_cad_scene(spec=spec, cutaway_sector_deg=270.0, deploy_fraction=deploy_fraction)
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
        with tempfile.TemporaryDirectory() as tmp:
            td = pathlib.Path(tmp)
            p_dxf = write_dxf(scene, td / "ar75_full_assembly.dxf")
            p_ndxf = write_dxf(scene, td / "ar75_nozzle_mechanism.dxf", layers_filter=nozzle_layers)
            p_scr = write_autocad_3dsolid_script(spec, td / "ar75_adaptive_rocket_3dsolid.scr")
            p_stl = write_binary_stl(scene.all_triangles(exclude_layers={"PETALS_STOWED_AR15"}), td / "ar75_full_assembly.stl")
            nozzle_tris = [t for ln in nozzle_layers - {"PETALS_STOWED_AR15"} for t in scene.triangles_by_layer.get(ln, [])]
            p_nstl = write_binary_stl(nozzle_tris, td / "ar75_nozzle_subassembly.stl")
            p_nstep = write_step(nozzle_tris, td / "ar75_nozzle_subassembly.step", product_name="AR75_Nozzle_Subassembly")
            return {
                "full_dxf": p_dxf.read_bytes(),
                "nozzle_dxf": p_ndxf.read_bytes(),
                "solid_scr": p_scr.read_bytes(),
                "full_stl": p_stl.read_bytes(),
                "nozzle_stl": p_nstl.read_bytes(),
                "nozzle_step": p_nstep.read_bytes(),
                "tri_full": len(scene.all_triangles(exclude_layers={"PETALS_STOWED_AR15"})),
                "tri_nozzle": len(nozzle_tris),
            }


def save_cad_artifacts_to_disk(params: dict) -> Dict[str, Any]:
    """Write parametric DXF, ACIS .scr, STL, and 4-view blueprint PNG inside ROOT_DIR/outputs."""
    resolved_root = ROOT_DIR.resolve()
    outputs_root = (resolved_root / "outputs").resolve()
    with solver_session_guard():
        res = export_all_cad_artifacts(params=params, root_dir=resolved_root)
        files_obj = res.get("files")
        files_map: Dict[str, Any] = dict(files_obj) if isinstance(files_obj, dict) else {}
        for out_path in files_map.values():
            p = pathlib.Path(out_path).resolve()
            if outputs_root not in p.parents:
                raise RuntimeError(f"Export escaped outputs directory boundary: {p}")
        return res


@st.cache_data(max_entries=2, ttl=CACHE_TTL, show_spinner=False)
def export_radial_blueprint_bytes() -> Dict[str, bytes]:
    """Generate the ASME Y14.5 multi-view radial-flex mechanical blueprint PNG & PDF in memory."""
    with solver_session_guard():
        with tempfile.TemporaryDirectory() as tmp:
            paths = export_radial_mechanical_blueprint(root_dir=pathlib.Path(tmp))
            return {
                "png": pathlib.Path(paths["png"]).read_bytes(),
                "pdf": pathlib.Path(paths["pdf"]).read_bytes(),
            }


def serialize_active_telemetry(active: Dict[str, Any], params: dict) -> Dict[str, bytes]:
    """Serialize active burn timeseries, flight trajectory, and KPI summary into CSV/JSON bytes."""
    burn_df = active.get("burn_df")
    ad_fl = active.get("adaptive_flight_df")
    burn_csv = burn_df.to_csv(index=False).encode("utf-8") if burn_df is not None else b""
    flight_csv = ad_fl.to_csv(index=False).encode("utf-8") if ad_fl is not None else b""
    summary = {
        "source_label": active.get("source_label"),
        "is_live": bool(active.get("is_live", False)),
        "fixed_apogee_km": round(float(active.get("fixed_apogee_km", 0.0)), 4),
        "adaptive_apogee_km": round(float(active.get("adaptive_apogee_km", 0.0)), 4),
        "net_gain_km": round(float(active.get("net_gain_km", 0.0)), 4),
        "net_gain_pct": round(float(active.get("net_gain_pct", 0.0)), 4),
        "impulse_fixed_Ns": round(float(active.get("impulse_fixed_Ns", 0.0)), 2),
        "impulse_adaptive_Ns": round(float(active.get("impulse_adaptive_Ns", 0.0)), 2),
        "isp_fixed_s": round(float(active.get("isp_fixed_s", 0.0)), 3),
        "isp_adaptive_s": round(float(active.get("isp_adaptive_s", 0.0)), 3),
        "params": {
            "At_m2": float(params.get("At", 0.0)),
            "AR0": float(params.get("AR0", 0.0)),
            "ARmax": float(params.get("ARmax", 0.0)),
            "dryMass_kg": float(params.get("dryMass", 0.0)),
            "tau_s": float(params.get("tau", 0.005)),
            "maxRate_m2_s": float(params.get("maxRate", 0.02)),
            "controlLaw": str(params.get("controlLaw", "net_thrust")),
            "mechanismMassTier": str(params.get("mechanismMassTier", "optimized_composite")),
            "syncDriveArchitecture": str(params.get("syncDriveArchitecture", "rl10b2_master_belt")),
        },
    }
    return {
        "burn_csv": burn_csv,
        "flight_csv": flight_csv,
        "summary_json": json.dumps(summary, indent=2).encode("utf-8"),
    }


@st.cache_data(max_entries=4, ttl=CACHE_TTL, show_spinner=False)
def export_radial_cad_bytes(deploy_fraction: float = 1.0) -> Dict[str, Any]:
    """Generate the Radial-Flex Autodesk AutoCAD DXF, 3DSOLID .scr, STL & PNG bundle in memory."""
    dep_q = round(min(max(float(deploy_fraction), 0.0), 1.0), 2)
    with solver_session_guard():
        with tempfile.TemporaryDirectory() as tmp:
            res = export_radial_cad_artifacts(root_dir=pathlib.Path(tmp), deploy_fraction=dep_q)
            raw_files = res.get("files")
            files_map: Dict[str, Any] = dict(raw_files) if isinstance(raw_files, dict) else {}
            files = {k: pathlib.Path(v) for k, v in files_map.items()}
            return {
                "deployed_dxf": files["radial_deployed_dxf"].read_bytes(),
                "cutaway_dxf": files["radial_cutaway_dxf"].read_bytes(),
                "stowed_dxf": files["radial_stowed_dxf"].read_bytes(),
                "solid_scr": files["radial_3dsolid_scr"].read_bytes(),
                "deployed_stl": files["radial_deployed_stl"].read_bytes(),
                "stowed_stl": files["radial_stowed_stl"].read_bytes(),
                "deployed_step": files["radial_deployed_step"].read_bytes(),
                "stowed_step": files["radial_stowed_step"].read_bytes(),
                "preview_png": files["radial_preview_png"].read_bytes(),
                "triangle_counts": res["triangle_counts"],
            }


def export_complete_engineering_pack_zip(
    active: Dict[str, Any],
    params: dict,
    deploy_fraction: float = 1.0,
) -> bytes:
    """Assemble downloadable ZIP archive combining ASME blueprint, Radial CAD (.dxf/.scr/.stl/.step), CSV telemetry & JSON."""
    bp = export_radial_blueprint_bytes()
    rcad = export_radial_cad_bytes(deploy_fraction=deploy_fraction)
    telem = serialize_active_telemetry(active, params)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("blueprint/adaptive_nozzle_mechanical_blueprint_revD.png", bp["png"])
        zf.writestr("blueprint/adaptive_nozzle_mechanical_blueprint_revD.pdf", bp["pdf"])
        zf.writestr("cad_radial_flex/ar75_radial_flex_nozzle_deployed.dxf", rcad["deployed_dxf"])
        zf.writestr("cad_radial_flex/ar75_radial_flex_nozzle_cutaway.dxf", rcad["cutaway_dxf"])
        zf.writestr("cad_radial_flex/ar75_radial_flex_nozzle_3dsolid.scr", rcad["solid_scr"])
        zf.writestr("cad_radial_flex/ar75_radial_flex_nozzle_deployed.stl", rcad["deployed_stl"])
        zf.writestr("cad_radial_flex/ar75_radial_flex_nozzle_deployed.step", rcad["deployed_step"])
        zf.writestr("telemetry/ar75_burn_timeseries.csv", telem["burn_csv"])
        zf.writestr("telemetry/ar75_adaptive_flight.csv", telem["flight_csv"])
        zf.writestr("telemetry/ar75_summary.json", telem["summary_json"])
    return buf.getvalue()
