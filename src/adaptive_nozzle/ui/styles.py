"""Dark Midnight SaaS presentation CSS & WCAG accessibility styles for the Aerospace Workbench."""
from __future__ import annotations

import streamlit as st

_WORKBENCH_CSS = """
<style>
/* Global Midnight Navy SaaS Canvas (#0B111E) */
[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(circle at 16% 0%, rgba(37, 99, 235, 0.10), transparent 36%),
        radial-gradient(circle at 90% 10%, rgba(16, 185, 129, 0.05), transparent 32%),
        #0B111E !important;
}
[data-testid="stHeader"] {
    background: rgba(11, 17, 30, 0.85) !important;
    backdrop-filter: blur(10px);
    border-bottom: 1px solid #1E293B;
}

/* Left Sidebar Navigation Rail (#0F1624) */
[data-testid="stSidebar"] {
    background: #0F1624 !important;
    border-right: 1px solid #1E293B !important;
}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding-top: 0.75rem;
}
[data-testid="stSidebar"] .st-key-sb_brand {
    padding: 0.15rem 0.25rem 0.65rem 0.25rem;
    margin-bottom: 0.35rem;
}

/* Full-width flat SaaS navigation pills with Vibrant Blue (#2563EB) active state */
[data-testid="stSidebar"] [class*="st-key-nav_"] button {
    justify-content: flex-start !important;
    gap: 0.6rem !important;
    border-radius: 9px !important;
    padding: 0.44rem 0.78rem !important;
    font-size: 0.87rem !important;
    transition: background-color 0.16s ease, color 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease;
}
[data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="secondary"] {
    background: transparent !important;
    border: 1px solid transparent !important;
    color: #94A3B8 !important;
    font-weight: 500 !important;
}
[data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="secondary"]:hover {
    background: rgba(30, 41, 59, 0.65) !important;
    color: #F8FAFC !important;
    border-color: rgba(51, 65, 85, 0.6) !important;
}
[data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="primary"] {
    background: #2563EB !important;
    border: 1px solid #3B82F6 !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    box-shadow: 0 6px 18px rgba(37, 99, 235, 0.32) !important;
}
[data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="primary"]:hover {
    background: #1D4ED8 !important;
}

/* Sidebar expanders & controls */
[data-testid="stSidebar"] [data-testid="stExpander"] {
    background: #141C2B !important;
    border: 1px solid #1E293B !important;
    border-radius: 10px !important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] summary p {
    color: #CBD5E1 !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
}
[data-testid="stSidebar"] label p,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
    color: #CBD5E1 !important;
    font-weight: 500;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #64748B !important;
}
[data-testid="stSidebar"] .st-key-sb_profile_footer {
    background: #141C2B;
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 0.65rem 0.75rem;
    margin-top: 0.75rem;
}

/* Top Utility Bar (Search Filter + Alerts + Vibrant Blue CTA) */
.st-key-top_utility_bar {
    padding-bottom: 0.65rem;
    border-bottom: 1px solid #1E293B;
    margin-bottom: 0.75rem;
}
.st-key-top_search_filter input {
    background: #151E2E !important;
    border: 1px solid #222F46 !important;
    color: #F8FAFC !important;
    border-radius: 10px !important;
}
.st-key-top_search_filter input:focus {
    border-color: #2563EB !important;
    box-shadow: 0 0 0 1px #2563EB !important;
}
.st-key-top_cta_run_sweep button {
    background: #2563EB !important;
    border: 1px solid #3B82F6 !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
    box-shadow: 0 4px 16px rgba(37, 99, 235, 0.35) !important;
}
.st-key-top_cta_run_sweep button:hover {
    background: #1D4ED8 !important;
}

/* Header row & Operational green dot pill */
.st-key-page_header_row h1 {
    font-size: 1.75rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em;
    color: #F8FAFC !important;
    margin-bottom: 0.15rem !important;
}
.saas-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.35);
    color: #34D399;
    font-size: 0.80rem;
    font-weight: 600;
    padding: 0.38rem 0.85rem;
    border-radius: 999px;
    white-space: nowrap;
}
.saas-status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #10B981;
    box-shadow: 0 0 8px #10B981;
}
.saas-status-pill.warn {
    background: rgba(245, 158, 11, 0.12);
    border-color: rgba(245, 158, 11, 0.35);
    color: #FBBF24;
}
.saas-status-pill.warn .saas-status-dot {
    background: #F59E0B;
    box-shadow: 0 0 8px #F59E0B;
}

/* 4-Card Dark KPI Summary Strip matching reference card #2 cobalt highlight */
[class*="st-key-kpi_card_"] {
    background: #141C2B !important;
    border: 1px solid #222F46 !important;
    border-radius: 12px !important;
    padding: 0.85rem 1rem 0.75rem 1rem !important;
    transition: border-color 0.18s ease, box-shadow 0.18s ease, transform 0.18s ease;
}
[class*="st-key-kpi_card_"]:hover {
    border-color: #33476A !important;
    transform: translateY(-1px);
}
.st-key-kpi_card_1 {
    border: 1px solid #2563EB !important;
    background:
        radial-gradient(circle at 88% 18%, rgba(37, 99, 235, 0.14), transparent 55%),
        #141C2B !important;
    box-shadow: 0 0 0 1px rgba(37, 99, 235, 0.25), 0 8px 24px rgba(37, 99, 235, 0.12) !important;
}
.st-key-kpi_card_1 [data-testid="stMetricValue"] {
    color: #3B82F6 !important;
}
[class*="st-key-kpi_card_"] [data-testid="stMetric"] {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
    box-shadow: none !important;
}
[data-testid="stMetric"] {
    background: #141C2B !important;
    border: 1px solid #222F46 !important;
    border-radius: 12px !important;
    padding: 0.78rem 0.92rem !important;
}
[data-testid="stMetricLabel"] p {
    font-size: 0.80rem !important;
    font-weight: 500 !important;
    color: #94A3B8 !important;
}
[data-testid="stMetricValue"] {
    font-size: 1.78rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.025em;
    color: #F8FAFC !important;
}
/* Unused icon boxes removed cleanly after emoji cleanup */

/* Central Dashed Hero Workspace Card (Overview interactive CAD scrub zone) */
.st-key-ov_hero_cad_card {
    background: rgba(20, 28, 43, 0.72) !important;
    border: 1.5px dashed #2A3B5C !important;
    border-radius: 14px !important;
    padding: 1rem 1.15rem !important;
    transition: border-color 0.2s ease, background-color 0.2s ease;
}
.st-key-ov_hero_cad_card:hover {
    border-color: #3B82F6 !important;
    background: rgba(20, 28, 43, 0.92) !important;
}

/* Overview Lower-Left & Right Elevated Panel Cards */
.st-key-ov_jobs_card,
.st-key-ov_chart_card,
.st-key-ov_activity_card,
.st-key-hero_banner,
.st-key-card_viewport_layers,
.st-key-card_blueprint_panel,
.st-key-card_autocad_panel {
    background: #141C2B !important;
    border: 1px solid #222F46 !important;
    border-radius: 14px !important;
    padding: 1rem 1.1rem !important;
}

/* Engineering Timeline Activity Feed inside Right-Bottom Card */
.saas-activity-item {
    display: block;
    padding: 0.45rem 0 0.45rem 0.75rem;
    margin-bottom: 0.55rem;
    border-left: 3px solid #334155;
}
.saas-activity-item:last-child {
    margin-bottom: 0;
}
.saas-activity-item.saas-accent-green { border-left-color: #10B981; }
.saas-activity-item.saas-accent-blue  { border-left-color: #3B82F6; }
.saas-activity-item.saas-accent-amber { border-left-color: #F59E0B; }
.saas-activity-item.saas-accent-violet { border-left-color: #8B5CF6; }
.saas-activity-title { color: #F1F5F9; font-size: 0.87rem; font-weight: 600; line-height: 1.25; }
.saas-activity-desc  { color: #94A3B8; font-size: 0.78rem; margin-top: 2px; line-height: 1.35; }
.saas-activity-meta  { color: #64748B; font-size: 0.72rem; margin-top: 3px; font-family: 'JetBrains Mono', monospace; }

/* Dark Surface Tabs & Expanders across detail views */
[data-baseweb="tab-list"] {
    background: #141C2B !important;
    border: 1px solid #222F46 !important;
    border-radius: 12px !important;
    padding: 4px !important;
    gap: 5px;
}
[data-baseweb="tab"] {
    border-radius: 8px !important;
    font-weight: 600 !important;
    color: #94A3B8 !important;
    padding: 0.48rem 0.9rem !important;
}
[data-baseweb="tab"][aria-selected="true"] {
    background: #2563EB !important;
    color: #FFFFFF !important;
}
[data-testid="stExpander"] {
    background: #141C2B !important;
    border: 1px solid #222F46 !important;
    border-radius: 12px !important;
}

/* Segmented Controls */
[data-baseweb="button-group"] button {
    background: #0F172A !important;
    border-color: #222F46 !important;
    color: #CBD5E1 !important;
}
[data-baseweb="button-group"] button[aria-pressed="true"] {
    background: #2563EB !important;
    border-color: #3B82F6 !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
}

/* Semantic Action Buttons (WCAG AAA contrast >= 4.5:1) */
.st-key-btn_run_1dof button,
.st-key-btn_run_sweep button {
    background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid #3B82F6 !important;
    font-weight: 600 !important;
}
.st-key-btn_run_6dof button {
    background: linear-gradient(135deg, #059669 0%, #047857 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid #10B981 !important;
    font-weight: 600 !important;
}
.st-key-btn_run_vv button {
    background: linear-gradient(135deg, #0D9488 0%, #0F766E 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid #14B8A6 !important;
    font-weight: 600 !important;
}
.st-key-btn_pin_snapshot button,
.st-key-btn_save_cad_disk button {
    background: linear-gradient(135deg, #7C3AED 0%, #6D28D9 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid #8B5CF6 !important;
    font-weight: 600 !important;
}
.st-key-dl_full_dxf button,
.st-key-dl_nozzle_dxf button,
.st-key-dl_nozzle_step button,
.st-key-dl_full_stl button,
.st-key-dl_solid_scr button,
.st-key-dl_bp_png button,
.st-key-dl_bp_pdf button,
.st-key-dl_csv_burn button,
.st-key-dl_csv_flight button,
.st-key-dl_json_sum button,
.st-key-dl_rcad_dep_dxf button,
.st-key-dl_rcad_cut_dxf button,
.st-key-dl_rcad_scr button,
.st-key-dl_rcad_dep_stl button,
.st-key-dl_rcad_sto_stl button,
.st-key-dl_rcad_dep_step button,
.st-key-dl_rcad_sto_step button,
.st-key-dl_complete_zip button {
    background: #1B273D !important;
    color: #93C5FD !important;
    border: 1px solid #2E4163 !important;
    font-weight: 600 !important;
}
.st-key-dl_full_dxf button:hover,
.st-key-dl_bp_pdf button:hover,
.st-key-dl_rcad_dep_dxf button:hover {
    background: #2563EB !important;
    color: #FFFFFF !important;
}

/* Keyboard Focus Ring */
button:focus-visible,
[role="tab"]:focus-visible,
[role="slider"]:focus-visible,
input:focus-visible,
[data-baseweb="select"]:focus-within {
    outline: 2px solid #60A5FA !important;
    outline-offset: 2px !important;
}

/* Reduced motion */
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        transition: none !important;
        transform: none !important;
    }
}
</style>
"""


def inject_premium_workbench_styles() -> None:
    """Apply dark midnight SaaS palette, sidebar rail styling, and WCAG focus rules."""
    st.html(_WORKBENCH_CSS)
