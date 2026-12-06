"""Verification tests for the parameter-driven 3D AutoCAD DXF/SCR/STL exporter."""
import math
import os
import pathlib
import struct
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import primary_mission_config as pmc
from adaptive_nozzle.cad.rocket_cad_exporter import (
    CAD_LAYERS,
    build_adaptive_rocket_cad_scene,
    export_all_cad_artifacts,
    extract_authoritative_cad_spec,
)


def test_cad_spec_matches_authoritative_physics_and_clears_shroud():
    """Verify every geometric CAD dimension derives accurately from active config & physics."""
    spec = extract_authoritative_cad_spec()
    assert math.isclose(spec.diameter_mm, 350.0, abs_tol=1e-6)
    assert math.isclose(spec.airframe_length_mm, 4200.0, abs_tol=1e-6)
    assert math.isclose(spec.nose_length_mm, 630.0, abs_tol=1e-6)
    assert spec.fin_count == 3
    assert math.isclose(spec.fin_span_mm, 875.0, abs_tol=1e-6)
    assert math.isclose(spec.r_throat_mm, pmc.THROAT_RADIUS_M * 1000.0, abs_tol=1e-4)
    assert math.isclose(spec.r_core_exit_mm, pmc.ROOT_EXIT_RADIUS_M * 1000.0, abs_tol=1e-4)
    assert math.isclose(spec.r_tip_exit_mm, pmc.TIP_EXIT_RADIUS_M * 1000.0, abs_tol=1e-4)
    assert spec.grain_count == 6
    # Verify petal + C/C-ZrC + Pyrogel + Ti + hat stiffener outer envelope stays inside R_body = 175 mm
    petal_outer_env_mm = (
        spec.r_tip_exit_mm
        + spec.cc_shell_thick_mm
        + spec.pyrogel_thick_mm
        + spec.ti_skin_thick_mm
        + spec.hat_height_mm
    )
    assert petal_outer_env_mm < spec.radius_mm, (
        f"Deployed petal stiffener envelope {petal_outer_env_mm:.2f} mm exceeds airframe radius {spec.radius_mm:.2f} mm"
    )
    # Motor case outer diameter (grain + 12 mm wall) equals fuselage diameter
    assert math.isclose(spec.grain_outer_r_mm + spec.case_wall_thick_mm, spec.radius_mm, abs_tol=1e-4)


def test_export_all_cad_artifacts_validates_dxf_scr_stl_and_png(tmp_path):
    """Export all CAD files into a temporary directory and verify structural validity."""
    out = export_all_cad_artifacts(root_dir=tmp_path)
    files = {k: pathlib.Path(v) for k, v in out["files"].items()}
    for k, fp in files.items():
        assert fp.exists() and fp.stat().st_size > 1000, f"Empty/missing CAD output {k}: {fp}"

    # Verify AC1009 DXF structure and named layers
    dxf_txt = files["full_assembly_dxf"].read_text(encoding="ascii")
    assert "$ACADVER\n1\nAC1009" in dxf_txt
    assert "0\n3DFACE" in dxf_txt
    assert dxf_txt.strip().endswith("EOF")
    for layer in ("FIXED_RAO_CORE_BELL", "PETALS_DEPLOYED_CC_ZRC", "LINEAR_GUIDE_RAILS", "RL10B2_BELT_AND_ACTUATOR"):
        assert layer in dxf_txt

    # Verify binary STL byte length == 84 + 50 * n_triangles
    stl_bytes = files["full_assembly_stl"].read_bytes()
    n_tris = struct.unpack("<I", stl_bytes[80:84])[0]
    assert n_tris == out["triangle_counts"]["full_assembly_active"]
    assert n_tris > 1500
    assert len(stl_bytes) == 84 + 50 * n_tris

    # Verify AutoCAD .scr ends cleanly and uses valid solids commands
    scr_txt = files["autocad_3dsolid_scr"].read_text(encoding="ascii")
    assert "_REVOLVE" in scr_txt and "_EXTRUDE" in scr_txt and "_TORUS" in scr_txt

    # Confirm scene has non-degenerate triangles on every active geometry layer
    scene = build_adaptive_rocket_cad_scene(out["spec"])
    for lname in CAD_LAYERS:
        if lname in ("0", "ANNOTATIONS_DATUMS"):
            continue
        assert len(scene.triangles_by_layer.get(lname, [])) > 0, f"Empty geometry layer {lname}"


def test_cli_cad_mode_runs_cleanly():
    """Verify `python -m adaptive_nozzle --mode cad` exits cleanly and populates outputs/cad."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(SRC), str(ROOT)])
    proc = subprocess.run(
        [sys.executable, "-m", "adaptive_nozzle", "--mode", "cad", "--preset", "authoritative"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"CLI --mode cad failed: {proc.stderr}"
    assert "ar75_adaptive_rocket_full_assembly.dxf" in proc.stdout
    assert (ROOT / "outputs" / "cad" / "ar75_adaptive_rocket_full_assembly.dxf").exists()
    assert (ROOT / "outputs" / "plots" / "ar75_cad_engineering_views.png").exists()


def test_radial_nozzle_cad_exporter_validates_dxf_scr_stl_and_cli(tmp_path):
    """Verify the Radial-Flex Autodesk AutoCAD DXF, 3DSOLID .scr, binary STL, and CLI --mode radial-cad."""
    from adaptive_nozzle.cad.radial_nozzle_cad_exporter import (
        RADIAL_CAD_LAYERS,
        build_radial_nozzle_cad_scene,
        export_radial_cad_artifacts,
    )

    out = export_radial_cad_artifacts(root_dir=tmp_path, deploy_fraction=1.0)
    files = {k: pathlib.Path(v) for k, v in out["files"].items()}
    for k, fp in files.items():
        assert fp.exists() and fp.stat().st_size > 1000, f"Missing/empty radial CAD output {k}: {fp}"

    dep_dxf = files["radial_deployed_dxf"].read_text(encoding="ascii")
    assert "$ACADVER\n1\nAC1009" in dep_dxf
    assert dep_dxf.strip().endswith("EOF")
    for lname in ("RF_CHAMBER_THROAT_CORE", "RF_SP8115_GRAPHITE_INSERT", "RF_CR72889_FLEXSEAL", "RF_PETALS_DEPLOYED_BELL", "RF_INSERTION_WEDGES_3X", "RF_NEXTEL_INCONEL_SEALS", "RF_ACTUATOR_TRUSS_120DEG"):
        assert lname in dep_dxf

    scr_txt = files["radial_3dsolid_scr"].read_text(encoding="ascii")
    assert "_REVOLVE" in scr_txt and "_TORUS" in scr_txt and "_CYLINDER" in scr_txt and "_SPHERE" in scr_txt

    stl_bytes = files["radial_deployed_stl"].read_bytes()
    n_tris = struct.unpack("<I", stl_bytes[80:84])[0]
    assert n_tris == out["triangle_counts"]["deployed_active"] > 5000
    assert len(stl_bytes) == 84 + 50 * n_tris

    scene = build_radial_nozzle_cad_scene(cutaway_sector_deg=360.0, deploy_fraction=1.0)
    for lname in RADIAL_CAD_LAYERS:
        if lname in ("0", "RF_DATUMS_ANNOTATIONS"):
            continue
        assert len(scene.triangles_by_layer.get(lname, [])) > 0, f"Empty radial CAD layer {lname}"

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(SRC), str(ROOT)])
    proc = subprocess.run(
        [sys.executable, "-m", "adaptive_nozzle", "--mode", "radial-cad"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"CLI --mode radial-cad failed: {proc.stderr}"
    assert "ar75_radial_flex_nozzle_deployed.dxf" in proc.stdout
