"""Modular Streamlit view renderers for the AR75 Adaptive Nozzle Workbench."""

from adaptive_nozzle.ui.pages.cad_blueprint import render_hero_cad_fragment
from adaptive_nozzle.ui.pages.fault_envelope import render_envelope_tab, render_fault_tab
from adaptive_nozzle.ui.pages.hardware_rigor import render_hardware_rigor_tab
from adaptive_nozzle.ui.pages.margins import render_margins_tab
from adaptive_nozzle.ui.pages.overview import (
    render_cad_arch_selector,
    render_kpi_strip,
    render_overview_dashboard,
)
from adaptive_nozzle.ui.pages.systems_motor import render_systems_and_motor_tab
from adaptive_nozzle.ui.pages.trade_sweep import render_trade_sweep_tab
from adaptive_nozzle.ui.pages.trajectory import render_trajectory_tab
from adaptive_nozzle.ui.pages.vv_gate import render_vv_gate_tab

__all__ = [
    "render_cad_arch_selector",
    "render_envelope_tab",
    "render_fault_tab",
    "render_hardware_rigor_tab",
    "render_hero_cad_fragment",
    "render_kpi_strip",
    "render_margins_tab",
    "render_overview_dashboard",
    "render_systems_and_motor_tab",
    "render_trade_sweep_tab",
    "render_trajectory_tab",
    "render_vv_gate_tab",
]
