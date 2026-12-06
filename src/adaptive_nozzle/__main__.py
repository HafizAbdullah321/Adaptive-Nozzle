"""Command-line entrypoint for the ``adaptive_nozzle`` layered engineering suite."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Optional, Sequence

_ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
_SRC_DIR = _ROOT_DIR / "src"
for _p in (str(_SRC_DIR), str(_ROOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _resolve_preset(name: str) -> dict:
    from adaptive_nozzle.subsystems.hardware_and_presets import (
        AUTHORITATIVE_MISSION_PRESET,
        SEA_LEVEL_75KM_PRESET,
        SEA_LEVEL_KARMAN_PRESET,
    )

    presets = {
        "authoritative": AUTHORITATIVE_MISSION_PRESET,
        "75km": SEA_LEVEL_75KM_PRESET,
        "karman": SEA_LEVEL_KARMAN_PRESET,
    }
    return dict(presets[name])


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Dispatch CLI sub-modes across mission, 1-DOF quick check, UQ, fault upgrade, and V&V audit."""
    parser = argparse.ArgumentParser(
        prog="adaptive-nozzle",
        description="Adaptive sliding-petal rocket nozzle simulation, UQ, and V&V suite.",
    )
    parser.add_argument(
        "--mode",
        choices=["mission", "quick-1dof", "credibility", "fault-upgrade", "audit", "cad", "radial-cad", "ui"],
        default="mission",
        help="Execution mode (default: mission).",
    )
    parser.add_argument(
        "--preset",
        choices=["authoritative", "75km", "karman"],
        default="authoritative",
        help="Mission preset for mission/quick-1dof/credibility modes (default: authoritative).",
    )
    parser.add_argument(
        "--uq-samples",
        type=int,
        default=48,
        help="Latin Hypercube sample count for credibility/fault-upgrade modes (default: 48).",
    )
    args = parser.parse_args(argv)

    if args.mode == "mission":
        import nozzle_sim_21_v4_evidence as ns

        ns.run_full_mission(_resolve_preset(args.preset))
        return 0

    if args.mode == "quick-1dof":
        import nozzle_sim_21_v4_evidence as ns

        params = _resolve_preset(args.preset)
        res = ns.compare_nozzles(params, force_1dof=True)
        fx_km = float(res["fixed"]["apogee"]) / 1000.0
        ad_km = float(res["adaptive"]["apogee"]) / 1000.0
        print(json.dumps({
            "preset": args.preset,
            "backend": "1dof_isa_sweep",
            "fixed_apogee_km": fx_km,
            "adaptive_apogee_km": ad_km,
            "net_gain_km": ad_km - fx_km,
            "net_gain_pct": 100.0 * (ad_km - fx_km) / max(fx_km, 1e-9),
        }, indent=2))
        return 0

    if args.mode == "credibility":
        import nozzle_sim_21_v4_evidence as ns
        import vv_uq_credibility as vuc

        params = _resolve_preset(args.preset)
        res = ns.compare_nozzles(params, max_iterations=6, force_1dof=False)
        cred = vuc.evaluate_full_vv_uq_credibility(
            res, params, n_uq_samples=args.uq_samples, seed=42, ns_mod=ns
        )
        vuc.print_vv_uq_credibility_summary(cred)
        return 0

    if args.mode == "fault-upgrade":
        import asymmetric_fault_and_envelope_model as afm

        report = afm.run_full_fault_and_envelope_upgrade(
            force_1dof=False,
            n_uq_samples=args.uq_samples,
            export_json_path=_ROOT_DIR / "outputs" / "reports" / "fault_and_envelope_upgrade_report.json",
        )
        print(json.dumps({
            "additive_only_authoritative_unchanged": report["additive_only_authoritative_unchanged"],
            "asymmetric_verdict": report["asymmetric_petal_loading"]["verdict"],
            "stuck_petal_cases": len(report["stuck_petal_faults"]["cases"]),
        }, indent=2))
        return 0

    if args.mode == "audit":
        import comprehensive_vv_audit as cva

        aud = cva.run_full_vv_audit()
        return 0 if aud.get("overall_status") == "PASS" else 1

    if args.mode == "cad":
        from adaptive_nozzle.cad.rocket_cad_exporter import export_all_cad_artifacts

        out = export_all_cad_artifacts(_resolve_preset(args.preset), root_dir=_ROOT_DIR)
        print(json.dumps({
            "preset": args.preset,
            "files": out["files"],
            "triangle_counts": out["triangle_counts"],
        }, indent=2))
        return 0

    if args.mode == "radial-cad":
        from adaptive_nozzle.cad.radial_nozzle_cad_exporter import export_radial_cad_artifacts

        out = export_radial_cad_artifacts(root_dir=_ROOT_DIR)
        print(json.dumps({
            "files": out["files"],
            "triangle_counts": out["triangle_counts"],
        }, indent=2))
        return 0

    if args.mode == "ui":
        import subprocess

        app_path = _ROOT_DIR / "streamlit_app.py"
        return int(subprocess.call([sys.executable, "-m", "streamlit", "run", str(app_path)], cwd=str(_ROOT_DIR)))

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
