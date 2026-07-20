"""
_theme.py - Shared design-system helper for the TPDDL NTL Detection Portal.

All pages import from this module so the CSS, path constants, and branded
components stay in one place and never drift out of sync.
"""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

# ── Path Constants ─────────────────────────────────────────────────────────────
# Resolves from this file upward: src/streamlit/_theme.py → src/streamlit → src → project_root
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
SRC_DIR: Path = PROJECT_ROOT / "src"
MODELS_DIR: Path = PROJECT_ROOT / "models"
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
LOGO_PATH: Path = Path(__file__).parent / "Tata_Power-DDL_Logo_JPEG.jpg"

# MLflow tracking URI - always absolute so it works regardless of CWD
MLFLOW_TRACKING_URI: str = f"sqlite:///{SRC_DIR / 'mlflow.db'}"
BENCHMARK_EXPERIMENT: str = "NTL_Detection_Benchmarking"

# Feature columns - single source of truth
FEATURE_COLS: list[str] = [
    "units_consumed",
    "connected_load_kw",
    "load_factor",
    "power_factor_average",
    "zero_consumption_days",
    "sudden_consumption_drop_percent",
    "magnetic_interference_events",
    "reverse_current_events",
    "meter_cover_open_events",
    "neutral_disturbance_events",
    "voltage_anomaly_events",
    "communication_failure_events",
]

# Brand colours
BLUE = "#3273C0"
DARK_BG = "#1a1a2e"
LIGHT_BG = "#f5f6f8"


# ── Utility Loaders ────────────────────────────────────────────────────────────

def load_threshold() -> float:
    """Read the optimal threshold from models/threshold.json."""
    threshold_path = MODELS_DIR / "threshold.json"
    with threshold_path.open("r") as fh:
        return float(json.load(fh)["optimal_threshold"])


# ── CSS Injection ──────────────────────────────────────────────────────────────

SHARED_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    font-size: 14px;
}

.stApp {
    background-color: #f5f6f8;
}

/* Hide default streamlit chrome */
#MainMenu { visibility: hidden; }
footer    { visibility: hidden; }

/* ── Tab bar ── */
div[data-baseweb="tab-list"] {
    background-color: #ffffff !important;
    border-bottom: 2px solid #e2e6ea !important;
    gap: 0 !important;
    padding: 0 !important;
}
button[data-baseweb="tab"] {
    color: #4b5563 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    background: transparent !important;
    border: none !important;
    padding: 0.65rem 1.1rem !important;
}
button[data-baseweb="tab"]:hover {
    color: #3273C0 !important;
    background: #f0f5fb !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #3273C0 !important;
    font-weight: 600 !important;
}
div[data-baseweb="tab-highlight"] {
    background-color: #3273C0 !important;
    height: 2px !important;
}
div[data-baseweb="tab-border"] {
    background-color: #e2e6ea !important;
    height: 2px !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #1a1a2e;
    border-right: 1px solid #e2e6ea;
}
section[data-testid="stSidebar"] * {
    color: #c9d1d9 !important;
}
[data-testid="stSidebarNav"] span {
    text-transform: capitalize !important;
}
section[data-testid="stSidebar"] .stMarkdown code {
    background: #2a2a3e;
    color: #60a5fa !important;
    border-radius: 4px;
    padding: 2px 6px;
    font-size: 0.78rem;
}

/* Page header bar */
.page-header {
    background-color: #ffffff;
    border-bottom: 3px solid #3273C0;
    padding: 1.4rem 2rem;
    margin-bottom: 1.5rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.page-header-title {
    font-size: 1.6rem;
    font-weight: 700;
    color: #111827;
    margin: 0;
    letter-spacing: -0.3px;
}
.page-header-sub {
    font-size: 0.88rem;
    color: #4b5563;
    margin: 4px 0 0 0;
}

/* Section label */
.section-label {
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    color: #3273C0;
    margin-bottom: 0.6rem;
}

/* Info cards */
.info-card {
    background: #ffffff;
    border: 1px solid #e2e6ea;
    border-top: 3px solid #3273C0;
    border-radius: 4px;
    padding: 1.2rem 1.4rem;
}
.info-card-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: #6b7280;
    margin-bottom: 0.3rem;
}
.info-card-value {
    font-size: 1.8rem;
    font-weight: 700;
    color: #111827;
    line-height: 1.1;
}
.info-card-sub {
    font-size: 0.78rem;
    color: #4b5563;
    margin-top: 0.2rem;
}

/* Tag pills */
.tag {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 3px;
    font-size: 0.75rem;
    font-weight: 600;
    margin: 2px 3px 2px 0;
}
.tag-blue   { background: #dbeafe; color: #1d4ed8; }
.tag-grey   { background: #f3f4f6; color: #1f2937; }
.tag-green  { background: #d1fae5; color: #065f46; }
.tag-orange { background: #fff7ed; color: #c2410c; }
.tag-red    { background: #fee2e2; color: #991b1b; }

/* Divider */
.section-divider {
    border: none;
    border-top: 1px solid #e2e6ea;
    margin: 1.5rem 0;
}

/* Context block */
.context-block {
    background: #ffffff;
    border: 1px solid #e2e6ea;
    border-left: 4px solid #3273C0;
    border-radius: 4px;
    padding: 1.1rem 1.4rem;
    font-size: 0.88rem;
    color: #1f2937;
    line-height: 1.7;
}

/* Navigation table */
.nav-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.88rem;
}
.nav-table th {
    background: #3273C0;
    color: #ffffff;
    padding: 8px 14px;
    text-align: left;
    font-weight: 600;
}
.nav-table td {
    padding: 8px 14px;
    border-bottom: 1px solid #e2e6ea;
    color: #1f2937;
    background: #ffffff;
}
.nav-table tr:last-child td { border-bottom: none; }

/* ── st.metric() widget ── */
[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e2e6ea;
    border-top: 3px solid #3273C0;
    border-radius: 4px;
    padding: 0.9rem 1.1rem;
}
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p,
[data-testid="stMetricLabel"] span {
    color: #4b5563 !important;
    font-size: 0.75rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.8px !important;
}
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] p,
[data-testid="stMetricValue"] span {
    color: #111827 !important;
    font-size: 1.6rem !important;
    font-weight: 700 !important;
}
[data-testid="stMetricDelta"],
[data-testid="stMetricDelta"] p,
[data-testid="stMetricDelta"] span {
    color: #4b5563 !important;
    font-size: 0.78rem !important;
}
[data-testid="stMetricDelta"] svg {
    fill: #4b5563 !important;
}

/* ── Widget labels ── */
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] span,
.stSlider label, .stSlider > label,
.stRadio label, .stRadio > label,
.stSelectbox label, .stSelectbox > label,
.stMultiSelect label, .stMultiSelect > label,
.stCheckbox label, .stCheckbox > label,
.stNumberInput label, .stNumberInput > label,
.stTextInput label, .stTextInput > label,
.stTextArea label, .stTextArea > label,
.stFileUploader label, .stFileUploader > label {
    color: #374151 !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
}
.stRadio div[role="radiogroup"] label,
.stRadio div[role="radiogroup"] p {
    color: #374151 !important;
}
.stSlider [data-testid="stTickBarMin"],
.stSlider [data-testid="stTickBarMax"] {
    color: #9ca3af !important;
}
.stSelectbox div[data-baseweb="select"] span,
.stMultiSelect div[data-baseweb="select"] span {
    color: #111827 !important;
}

/* Risk tier badges */
.badge-high   { background:#fee2e2; color:#991b1b; padding:2px 8px; border-radius:3px; font-weight:600; font-size:0.78rem; }
.badge-medium { background:#fff7ed; color:#c2410c; padding:2px 8px; border-radius:3px; font-weight:600; font-size:0.78rem; }
.badge-low    { background:#d1fae5; color:#065f46; padding:2px 8px; border-radius:3px; font-weight:600; font-size:0.78rem; }

/* Tag pills inside the dark sidebar need an explicit colour override because
   the sidebar wildcard rule (color:#c9d1d9 !important) would otherwise wash
   out the tag's own colour. A higher-specificity selector wins here. */
section[data-testid="stSidebar"] .tag-blue   { color: #1d4ed8 !important; background: #dbeafe !important; }
section[data-testid="stSidebar"] .tag-grey   { color: #1f2937 !important; background: #f3f4f6 !important; }
section[data-testid="stSidebar"] .tag-green  { color: #065f46 !important; background: #d1fae5 !important; }
section[data-testid="stSidebar"] .tag-orange { color: #c2410c !important; background: #fff7ed !important; }
section[data-testid="stSidebar"] .tag-red    { color: #991b1b !important; background: #fee2e2 !important; }
</style>
"""


def inject_css() -> None:
    """Inject the full shared CSS design system into the current page."""
    st.markdown(SHARED_CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str) -> None:
    """
    Render the branded page header bar with the TPDDL logo on the right.

    Parameters
    ----------
    title:    Bold title text shown in the header bar.
    subtitle: Smaller grey subtitle / breadcrumb text.
    """
    left, right = st.columns([6, 1])
    with left:
        st.markdown(
            f"""
            <div class="page-header" style="margin-bottom: 0;">
                <div style="flex: 1;">
                    <p class="page-header-title">{title}</p>
                    <p class="page-header-sub">{subtitle}</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=120)
    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)


def sidebar_branding(threshold: float | None = None) -> None:
    """
    Render the standard sidebar branding block and quick-reference stats.

    Parameters
    ----------
    threshold: If provided, shows the current optimal threshold value.
    """
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 1rem 0 0.5rem 0;">
                <div style="font-size:1.1rem; font-weight:700; color:#ffffff; letter-spacing:-0.2px">
                    TPDDL NTL Portal
                </div>
                <div style="font-size:0.78rem; color:#6b7280; margin-top:3px">
                    Non-Technical Loss Detection
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()
        st.markdown("**Quick Reference**")
        thresh_val = f"{threshold:.4f}" if threshold is not None else "-"
        st.markdown(
            f"""
- Dataset: 10,000 consumers
- Features: 12 meter signals
- Theft (recorded): 8.3 %
- Theft (ground truth): 3.6 %
- Optimal Threshold: {thresh_val}
"""
        )
        st.divider()
