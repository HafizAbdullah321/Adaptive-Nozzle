"""Architectural fitness tests enforcing zero-cycle layered modularity and facade parity."""
import ast
import collections
import importlib.util
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
PKG_ROOT = ROOT / "src" / "adaptive_nozzle"


def _collect_internal_imports():
    """Return (modules_set, edges_dict) across all leaf Python files in src/adaptive_nozzle."""
    mod_files = {}
    for dp, _, fns in os.walk(PKG_ROOT):
        for fn in sorted(fns):
            if not fn.endswith(".py") or fn == "__init__.py":
                continue
            full = pathlib.Path(dp) / fn
            rel_mod = "adaptive_nozzle." + ".".join(full.relative_to(PKG_ROOT).with_suffix("").parts)
            mod_files[rel_mod] = full

    real_mods = set(mod_files)
    edges = collections.defaultdict(set)
    for mod, path in mod_files.items():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("adaptive_nozzle"):
                if node.module in real_mods and node.module != mod:
                    edges[mod].add(node.module)
                for alias in node.names:
                    cand = f"{node.module}.{alias.name}"
                    if cand in real_mods and cand != mod:
                        edges[mod].add(cand)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in real_mods and alias.name != mod:
                        edges[mod].add(alias.name)
    return real_mods, edges


def test_src_adaptive_nozzle_has_zero_import_cycles():
    """Enforce zero circular dependencies across the 18 leaf modules under src/adaptive_nozzle."""
    real_mods, edges = _collect_internal_imports()
    assert len(real_mods) >= 18

    visited, on_stack, cycles = set(), set(), []

    def dfs(node: str, path: list[str]) -> None:
        visited.add(node)
        on_stack.add(node)
        for target in sorted(edges.get(node, ())):
            if target not in visited:
                dfs(target, path + [target])
            elif target in on_stack:
                cycles.append(path[path.index(target):] + [target])
        on_stack.remove(node)

    for m in sorted(real_mods):
        if m not in visited:
            dfs(m, [m])

    assert cycles == [], f"Circular imports detected inside src/adaptive_nozzle: {cycles}"


def test_layered_dependency_direction():
    """Enforce strictly downward layer dependencies in the Layered Modular Monolith."""
    real_mods, edges = _collect_internal_imports()

    def layer_of(mod_name: str) -> str:
        if mod_name in ("adaptive_nozzle.config.constants", "adaptive_nozzle.config.presets", "adaptive_nozzle.reporting.plot_helpers"):
            return mod_name.split(".", 1)[1]
        parts = mod_name.split(".")
        return parts[1] if len(parts) >= 2 else mod_name

    forbidden_upward = {
        "config.constants": {"physics", "config.presets", "simulation", "subsystems", "verification", "reporting", "reporting.plot_helpers", "mission_runner"},
        "physics": {"config.presets", "simulation", "subsystems", "verification", "reporting", "reporting.plot_helpers", "mission_runner"},
        "config.presets": {"simulation", "subsystems", "verification", "reporting", "reporting.plot_helpers", "mission_runner"},
        "simulation": {"verification", "reporting", "mission_runner"},
        "subsystems": {"verification", "reporting", "mission_runner"},
        "reporting.plot_helpers": {"verification", "reporting", "mission_runner"},
    }
    violations = []
    for src_mod in sorted(real_mods):
        src_layer = layer_of(src_mod)
        bad_targets = forbidden_upward.get(src_layer, set())
        for dst_mod in sorted(edges.get(src_mod, ())):
            if layer_of(dst_mod) in bad_targets:
                violations.append((src_mod, dst_mod))

    assert violations == [], f"Forbidden upward layer dependencies found: {violations}"


def test_strangler_fig_facades_preserve_contracts():
    """Verify lean facades preserve live globals, underscore helpers, and alias loading."""
    pmc_lines = (ROOT / "primary_mission_config.py").read_text(encoding="utf-8").splitlines()
    ns_lines = (ROOT / "nozzle_sim_21_v4_evidence.py").read_text(encoding="utf-8").splitlines()
    assert len(pmc_lines) < 60, f"primary_mission_config facade bloated to {len(pmc_lines)} lines"
    assert len(ns_lines) < 850, f"nozzle_sim_21_v4_evidence facade bloated to {len(ns_lines)} lines"

    import nozzle_sim_21_v4_evidence as ns
    import primary_mission_config as pmc
    from adaptive_nozzle.simulation import nozzle_physics as nphys
    from adaptive_nozzle.simulation import thermo_and_flow_core as tcore

    assert pmc.AR0_PRIMARY == ns.AR0_DEFAULT
    assert ns.NOZZLE_MODEL is nphys.NOZZLE_MODEL
    assert ns._facade_module() is ns
    for sym in ("_ballistic_1dof", "_textbook_cf_ideal", "_USSA76_Z_KM", "_isa_pressure", "_isa_density"):
        assert hasattr(ns, sym), f"Missing underscore export {sym}"

    # Verify spec_from_file_location alias shares live THERMO and NOZZLE_MODEL identity
    spec = importlib.util.spec_from_file_location("ns_arch_probe", str(ROOT / "nozzle_sim_21_v4_evidence.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.NOZZLE_MODEL is ns.NOZZLE_MODEL
    assert getattr(mod, "THERMO", None) is tcore.THERMO


def test_package_cli_help_entrypoint():
    """Verify `python -m adaptive_nozzle --help` executes cleanly."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT)])
    proc = subprocess.run(
        [sys.executable, "-m", "adaptive_nozzle", "--help"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"CLI --help failed: {proc.stderr}"
    assert "--mode" in proc.stdout and "--preset" in proc.stdout
