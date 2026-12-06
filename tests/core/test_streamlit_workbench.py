"""Verification & Non-Functional Requirements (NFR) tests for the Streamlit CAD Workbench."""
from __future__ import annotations

import concurrent.futures
import json
import pathlib
import struct

import pytest

from adaptive_nozzle.cad.rocket_cad_exporter import (
    build_adaptive_rocket_cad_scene,
    extract_authoritative_cad_spec,
)
from adaptive_nozzle.simulation.motor_and_drag import MOTOR_MODEL
from adaptive_nozzle.simulation.nozzle_physics import NOZZLE_MODEL
from adaptive_nozzle.subsystems.hardware_and_presets import AUTHORITATIVE_MISSION_PRESET
from adaptive_nozzle.ui.workbench_state import (
    DEFAULT_RADIAL_VISIBLE_LAYERS,
    DEFAULT_VISIBLE_LAYERS,
    _filter_tris_z_window,
    build_custom_params,
    cad_scene_to_plotly_figure,
    collect_runtime_telemetry,
    compute_deploy_fraction,
    compute_live_cad_spec_and_metrics,
    compute_mission_sizing_point,
    compute_radial_flex_mechanics,
    compute_region_breakdown,
    evaluate_solid_motor_suite,
    export_cad_bytes,
    export_complete_engineering_pack_zip,
    export_radial_blueprint_bytes,
    export_radial_cad_bytes,
    load_authoritative_cache,
    run_bounded_parametric_sweep,
    run_live_vv_audit,
    serialize_active_telemetry,
    validate_ui_params,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_dynamic_deploy_fraction_interpolates_stowed_to_deployed():
    """Verify deploy_fraction smoothly spans stowed launch envelopes to full deployed ARmax."""
    spec = extract_authoritative_cad_spec(dict(AUTHORITATIVE_MISSION_PRESET))
    assert compute_deploy_fraction(spec, spec.ar0) == 0.0
    assert compute_deploy_fraction(spec, spec.ar_max) == 1.0
    mid = compute_deploy_fraction(spec, 40.0)
    assert 0.3 < mid < 0.7

    scene_stowed = build_adaptive_rocket_cad_scene(spec, deploy_fraction=0.0)
    scene_deployed = build_adaptive_rocket_cad_scene(spec, deploy_fraction=1.0)
    scene_default = build_adaptive_rocket_cad_scene(spec)

    # Default deploy_fraction=1.0 must preserve exact bit-for-bit triangle count parity
    assert len(scene_deployed.all_triangles()) == len(scene_default.all_triangles())

    stowed_z_min = min(p[2] for tri in scene_stowed.triangles_by_layer["PETALS_DEPLOYED_CC_ZRC"] for p in tri)
    deployed_z_min = min(p[2] for tri in scene_deployed.triangles_by_layer["PETALS_DEPLOYED_CC_ZRC"] for p in tri)
    assert stowed_z_min > deployed_z_min + 150.0


def test_plotly_cad_figure_and_memory_cad_export():
    """Verify Plotly 3D Mesh3d scene assembly and in-memory DXF/SCR/STL export."""
    params = build_custom_params()
    fig_close = cad_scene_to_plotly_figure(
        params=params,
        deploy_fraction=0.5,
        visible_layers=DEFAULT_VISIBLE_LAYERS,
        view_mode="Nozzle & Actuator Close-Up",
        camera_preset="Isometric",
        active_ar=45.0,
        alt_km=32.5,
        time_s=18.2,
    )
    fig_full = cad_scene_to_plotly_figure(
        params=params,
        deploy_fraction=1.0,
        visible_layers=DEFAULT_VISIBLE_LAYERS | {"PETALS_STOWED_AR15"},
        view_mode="Full 4.20 m Rocket Cutaway",
        camera_preset="Side Profile",
        active_ar=75.0,
        alt_km=72.1,
        time_s=47.39,
    )
    assert len(fig_close.data) >= 8
    assert len(fig_full.data) > len(fig_close.data)
    assert fig_close.layout.paper_bgcolor == "#141C2B"

    # Also verify interactive 3D Radial-Flex nozzle Plotly scene (cutaway vs 360 & stowed vs deployed)
    fig_rf_cut = cad_scene_to_plotly_figure(
        params=params,
        deploy_fraction=1.0,
        visible_layers=DEFAULT_RADIAL_VISIBLE_LAYERS | {"ANNOTATIONS_DATUMS"},
        view_mode="Radial Nozzle 90° Cutaway",
        camera_preset="Isometric",
        active_ar=75.0,
        alt_km=72.1,
        time_s=47.39,
        cad_architecture="radial_flex",
    )
    fig_rf_sto = cad_scene_to_plotly_figure(
        params=params,
        deploy_fraction=0.0,
        visible_layers=DEFAULT_RADIAL_VISIBLE_LAYERS | {"RF_STOWED_ENVELOPE_REF", "ANNOTATIONS_DATUMS"},
        view_mode="Radial Nozzle Full 360°",
        camera_preset="Aft Nozzle End",
        active_ar=15.13,
        alt_km=0.0,
        time_s=0.0,
        cad_architecture="radial_flex",
    )
    assert len(fig_rf_cut.data) == 9  # 8 solid layers + centerline datum
    assert len(fig_rf_sto.data) == 10
    assert "AR = 155.3" in fig_rf_cut.layout.title.text
    assert "AR = 32.4" in fig_rf_sto.layout.title.text

    cad_bytes = export_cad_bytes(json.dumps(params, default=float, sort_keys=True))
    assert b"AC1009" in cad_bytes["full_dxf"]
    assert b"PETALS_DEPLOYED_CC_ZRC" in cad_bytes["nozzle_dxf"]
    assert b"_REVOLVE" in cad_bytes["solid_scr"]
    tri_count = struct.unpack("<I", cad_bytes["full_stl"][80:84])[0]
    assert tri_count == cad_bytes["tri_full"] > 10000


def test_nfr_input_validation_guards():
    """Verify security & physical bounds reject invalid or non-finite UI parameters."""
    validate_ui_params("authoritative", 8.0, 15.13, 75.0, 0.0, "rao_parabolic")

    with pytest.raises(ValueError, match="preset"):
        validate_ui_params("unknown_preset", 8.0, 15.13, 75.0, 0.0, "rao_parabolic")
    with pytest.raises(ValueError, match="contour"):
        validate_ui_params("authoritative", 8.0, 15.13, 75.0, 0.0, "invalid_bell")
    with pytest.raises(ValueError, match="Throat area"):
        validate_ui_params("authoritative", -2.0, 15.13, 75.0, 0.0, "rao_parabolic")
    with pytest.raises(ValueError, match="finite"):
        validate_ui_params("authoritative", float("nan"), 15.13, 75.0, 0.0, "rao_parabolic")
    with pytest.raises(ValueError, match="exceed AR0"):
        validate_ui_params("authoritative", 8.0, 40.0, 30.0, 0.0, "rao_parabolic")
    with pytest.raises(ValueError, match="ballast"):
        validate_ui_params("authoritative", 8.0, 15.13, 75.0, -1.0, "rao_parabolic")
    with pytest.raises(ValueError, match="mass tier"):
        validate_ui_params("authoritative", 8.0, 15.13, 75.0, 0.0, "rao_parabolic", mass_tier="bad_tier")
    with pytest.raises(ValueError, match="architecture"):
        validate_ui_params("authoritative", 8.0, 15.13, 75.0, 0.0, "rao_parabolic", sync_arch="bad_arch")
    with pytest.raises(ValueError, match="control law"):
        validate_ui_params("authoritative", 8.0, 15.13, 75.0, 0.0, "rao_parabolic", control_law="bad_law")
    with pytest.raises(ValueError, match="latency"):
        validate_ui_params("authoritative", 8.0, 15.13, 75.0, 0.0, "rao_parabolic", tau_ms=-5.0)
    with pytest.raises(ValueError, match="area rate"):
        validate_ui_params("authoritative", 8.0, 15.13, 75.0, 0.0, "rao_parabolic", max_rate_m2_s=2.0)


def test_nfr_thread_safety_and_global_isolation():
    """Verify concurrent parameter/CAD evaluations preserve shared solver globals without race corruption."""
    nozzle_before = dict(NOZZLE_MODEL)
    motor_before = dict(MOTOR_MODEL)

    def _worker(at_cm2: float) -> float:
        p = build_custom_params(throat_area_cm2=at_cm2, ar_max=70.0)
        pj = json.dumps(p, default=float, sort_keys=True)
        out = compute_live_cad_spec_and_metrics(pj)
        return float(out["spec"].r_throat_mm)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        radii = list(pool.map(_worker, [7.5, 8.0, 8.5, 9.0, 9.5, 10.0]))

    assert radii == sorted(radii)
    assert dict(NOZZLE_MODEL) == nozzle_before
    assert dict(MOTOR_MODEL) == motor_before


def test_functional_blueprint_sizing_bom_and_telemetry():
    """Verify ASME blueprint bytes, radial-flex Autodesk CAD bytes, mission sizing, BOM, and CSV/JSON export."""
    bp = export_radial_blueprint_bytes()
    assert bp["png"].startswith(b"\x89PNG")
    assert bp["pdf"].startswith(b"%PDF")

    rcad = export_radial_cad_bytes(deploy_fraction=1.0)
    assert b"AC1009" in rcad["deployed_dxf"]
    assert b"_REVOLVE" in rcad["solid_scr"]
    assert b"ISO-10303-21;" in rcad["deployed_step"]
    assert b"MANIFOLD_SOLID_BREP" in rcad["deployed_step"]
    assert b"ISO-10303-21;" in rcad["stowed_step"]
    assert rcad["preview_png"].startswith(b"\x89PNG")
    assert rcad["triangle_counts"]["deployed_active"] > 5000

    params = build_custom_params(mass_tier="nominal", sync_arch="distributed_three_motor", control_law="pressure_match")
    pj = json.dumps(params, default=float, sort_keys=True)

    sizing = compute_mission_sizing_point(pj, 75.0)
    assert sizing["ideal_mach"]["idealExitMach"] > 4.0
    assert sizing["required_ar"]["requiredAreaRatio"] > 50.0
    assert sizing["feasibility"]["classification"] in {"MISSION FEASIBLE", "HARDWARE LIMITED", "GEOMETRY LIMITED"}
    with pytest.raises(ValueError, match="target_altitude_km"):
        compute_mission_sizing_point(pj, -5.0)

    bundle = compute_live_cad_spec_and_metrics(pj)
    hw = bundle["hardware"]
    assert len(hw["categories13Kg"]) == 13
    assert hw["massKg"] > 10.0
    assert "structuralStress" in bundle["constraints"]["constraints"]
    assert "thermal" in bundle["constraints"]["constraints"]

    cache = load_authoritative_cache()
    payload = serialize_active_telemetry({"burn_df": cache["burn_df"], "adaptive_flight_df": cache["adaptive_flight_df"]}, params)
    assert b"time" in payload["burn_csv"]
    assert b"AR0" in payload["summary_json"]


def test_functional_bounded_sweep_and_live_vv_audit():
    """Verify bounded multi-point 1-DOF sweep guards/results and live independent V&V runner."""
    params = build_custom_params()
    pj = json.dumps(params, default=float, sort_keys=True)

    with pytest.raises(ValueError, match="capped at 16"):
        run_bounded_parametric_sweep(pj, (40.0, 50.0, 60.0, 70.0, 80.0), (5.0, 10.0, 20.0, 30.0))

    sw = run_bounded_parametric_sweep(pj, (75.0, 120.0), (5.0,), max_iterations=4)
    assert sw["n_valid"] == 1
    assert sw["n_infeasible"] == 1
    assert sw["reproducible"] is True

    vv = run_live_vv_audit(pj, force_1dof=True)
    assert vv["n_total"] >= 10
    assert vv["n_passed"] == vv["n_total"]


def test_nfr_vectorized_cull_resilience_and_telemetry():
    """Verify vectorized triangle z-culling and cache observability metrics."""
    empty_out = _filter_tris_z_window([], -100.0, 100.0)
    assert empty_out.shape == (0, 3, 3)

    tris = [
        ((0.0, 0.0, -200.0), (1.0, 0.0, -150.0), (0.0, 1.0, -120.0)),
        ((0.0, 0.0, 800.0), (1.0, 0.0, 900.0), (0.0, 1.0, 950.0)),
    ]
    filtered = _filter_tris_z_window(tris, -500.0, 320.0)
    assert filtered.shape == (1, 3, 3)

    cache = load_authoritative_cache()
    assert cache["load_ms"] >= 0.0
    assert cache["warnings"] == []
    telem = collect_runtime_telemetry(cache, {"burn_df": cache["burn_df"]})
    assert "RLock" in telem["thread_lock"]
    assert telem["xsrf_protection"] == "enabled"
    assert telem["telemetry_stats"] == "disabled"


def test_streamlit_apptest_boot_scrub_and_lazy_export():
    """Verify Streamlit AppTest boots cleanly, defers 7MB CAD downloads until opened, and scrubs time."""
    from streamlit.testing.v1 import AppTest

    cache = load_authoritative_cache()
    assert cache["burn_df"] is not None and len(cache["burn_df"]) > 100

    at = AppTest.from_file(str(ROOT / "streamlit_app.py"))
    at.run(timeout=30)
    assert not at.exception, f"Uncaught Streamlit exception: {at.exception}"
    assert not at.error, f"Unexpected st.error output: {at.error}"

    titles = [t.value for t in at.title]
    assert any("AR75 Adaptive Sliding-Petal Nozzle Workbench" in t for t in titles)

    metric_labels = [m.label for m in at.metric]
    assert "Fixed baseline apogee" in metric_labels
    assert "Adaptive nozzle apogee" in metric_labels
    assert "Active expansion AR(t)" in metric_labels

    # NFR Performance check: heavy download payloads must NOT render before export expander opens
    assert len(at.download_button) == 0

    # Scrub timeline back to stowed launch t=0.0 s and confirm AR(t) updates to AR0
    at.slider(key="cad_time_slider").set_value(0.0).run(timeout=20)
    assert not at.exception
    ar_metric = next(m for m in at.metric if m.label == "Active expansion AR(t)")
    assert ar_metric.value.startswith("15.1")

    # Verify CAD architecture switch on Overview & sidebar navigation routing work cleanly
    assert at.session_state["cad_arch_mode"] == "radial_flex"
    at.segmented_control(key="ov_cad_arch_ctrl").set_value("rocket_sliding_petal").run(timeout=20)
    assert not at.exception
    assert at.session_state["cad_arch_mode"] == "rocket_sliding_petal"
    at.segmented_control(key="ov_cad_arch_ctrl").set_value("radial_flex").run(timeout=20)
    assert not at.exception

    # Verify search filtering and sidebar navigation routing work without errors
    at.text_input(key="top_search_filter").set_value("Blueprint").run(timeout=20)
    assert not at.exception
    at.button(key="nav_cad").click().run(timeout=20)
    assert not at.exception
    assert not at.error
    at.button(key="nav_traj").click().run(timeout=20)
    assert not at.exception
    assert any(m.label == "Region 1 impulse benefit (q1)" for m in at.metric)
    at.button(key="nav_margins").click().run(timeout=20)
    assert not at.exception
    assert any(m.label == "Min flutter margin" for m in at.metric)
    at.button(key="nav_systems").click().run(timeout=20)
    assert not at.exception
    assert any(m.label == "Thermal rail clearance SF" for m in at.metric)
    at.button(key="nav_vv").click().run(timeout=20)
    assert not at.exception
    assert any(m.label == "Stage-1 Gate verdict" for m in at.metric)


def test_all_secondary_tabs_and_nfr_health_panel_render_cleanly():
    """Verify Trajectory, Trade Sweep, BOM/Rigor, Fault (G1.4), Envelope/UQ, Verification/Gate, and NFR Health render cleanly."""
    from streamlit.testing.v1 import AppTest

    script = """
import json
import sys
sys.path.insert(0, '.')
import streamlit_app as sa

cache = sa.load_authoritative_cache()
params = sa.build_custom_params()
pj = json.dumps(params, default=float, sort_keys=True)
spec_bundle = sa.compute_live_cad_spec_cached(pj)
active = sa._resolve_active_dataset(
    cache,
    {"params": params, "params_json": pj, "is_default_authoritative": True},
)
sa._render_trajectory_tab(active, params=params)
sa._render_margins_tab(active, params=params)
sa._render_systems_and_motor_tab(active, params, cache)
sa._render_trade_sweep_tab(params, pj)
sa._render_hardware_rigor_tab(spec_bundle, cache)
sa._render_fault_tab(cache)
sa._render_envelope_tab(cache)
sa._render_vv_gate_tab(cache, active, params_json=pj)
"""
    at = AppTest.from_string(script, default_timeout=25)
    at.run(timeout=30)
    assert not at.exception, f"Uncaught exception in secondary tabs: {at.exception}"
    assert not at.error, f"Unexpected st.error in secondary tabs: {at.error}"
    labels = [m.label for m in at.metric]
    assert "Master torque safety factor" in labels
    assert "Monte Carlo p50 gain (N=48)" in labels
    assert "Stage-1 Gate verdict" in labels
    assert "Mechanism tier mass" in labels
    assert "Ideal exit Mach" in labels
    assert "Regime transition (t* & Alt)" in labels
    assert "Region 1 impulse benefit (q1)" in labels
    assert "Region 2 impulse benefit (q2)" in labels
    assert "Min flutter margin" in labels
    assert "Peak skirt wall temp" in labels
    assert "Cold / Hot Pc shift" in labels
    assert "Thermal rail clearance SF" in labels

    # Verify Region 1/2, Radial-Flex physics, Motor suite & complete ZIP pack
    cache = load_authoritative_cache()
    p = build_custom_params()
    reg = compute_region_breakdown(
        {
            "burn_df": cache["burn_df"],
            "fixed_flight_df": cache["fixed_flight_df"],
            "adaptive_flight_df": cache["adaptive_flight_df"],
        },
        p,
    )
    assert reg is not None
    assert reg["ever_saturated"] is True
    assert 20.0 < float(reg["transition_time_s"]) < 30.0
    assert reg["region1"] is not None and reg["region2"] is not None
    assert float(reg["scientific_questions"]["q1_expansionBenefitNs"]) > 0.0
    assert float(reg["scientific_questions"]["q2_saturatedBenefitNs"]) > 0.0

    rf_mech = compute_radial_flex_mechanics(cache["burn_df"], p, deploy_fraction=1.0)
    assert rf_mech["bell_ar_now"] > 150.0
    assert rf_mech["truss_buckling_sf"] >= 2.0
    assert rf_mech["cr72889_flexseal_sf"] >= 2.0

    msuite = evaluate_solid_motor_suite(p)
    assert msuite["environmental"]["operational_envelope_passed"] is True
    assert msuite["clearance"]["verdict"] == "PASS"

    import io
    import zipfile
    zdata = export_complete_engineering_pack_zip(
        {"burn_df": cache["burn_df"], "adaptive_flight_df": cache["adaptive_flight_df"], "source_label": "Test"},
        p,
        deploy_fraction=1.0,
    )
    with zipfile.ZipFile(io.BytesIO(zdata), "r") as zf:
        names = set(zf.namelist())
        assert "cad_radial_flex/ar75_radial_flex_nozzle_deployed.step" in names
        assert "blueprint/adaptive_nozzle_mechanical_blueprint_revD.pdf" in names
