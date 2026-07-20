"""
01_data_explorer.py - TPDDL NTL Detection Portal · Data Explorer

Interactive EDA dashboard:
  • Dataset KPI strip
  • Feature distribution histograms (theft vs normal)
  • Correlation heatmap
  • Theft vs Non-Theft mean-feature comparison chart
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── Resolve project imports ────────────────────────────────────────────────────
_HERE = Path(__file__).resolve().parent.parent  # → src/streamlit
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from _theme import (  # noqa: E402
    FEATURE_COLS,
    RAW_DIR,
    inject_css,
    load_threshold,
    page_header,
    sidebar_branding,
)

# ── Page config - must be first Streamlit call ─────────────────────────────────
st.set_page_config(
    page_title="Data Explorer · TPDDL NTL",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()

# ── Brand colours ──────────────────────────────────────────────────────────────
_BLUE   = "#3273C0"
_ORANGE = "#F59E0B"
_RED    = "#EF4444"
_GREEN  = "#10B981"

# ── Backend helpers (cached) ───────────────────────────────────────────────────

@st.cache_data(show_spinner="Loading dataset…")
def load_data() -> pd.DataFrame:
    """Merge main dataset with audit trail once per session."""
    df_main  = pd.read_csv(RAW_DIR / "ntl_detection_dataset_10k.csv")
    df_audit = pd.read_csv(RAW_DIR / "ntl_label_audit_trail_10k.csv")
    return pd.merge(
        df_main,
        df_audit[["consumer_id", "true_theft_found"]],
        on="consumer_id",
    )


@st.cache_data(show_spinner=False)
def summary_stats(df: pd.DataFrame) -> pd.DataFrame:
    return df[FEATURE_COLS].describe().T.round(3)


@st.cache_data(show_spinner=False)
def corr_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return df[FEATURE_COLS].corr()


@st.cache_data(show_spinner=False)
def theft_means(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("theft_found")[FEATURE_COLS].mean().T.rename(
        columns={0: "Normal", 1: "Theft"}
    )


# ── Chart helpers ──────────────────────────────────────────────────────────────
_PLOTLY_LAYOUT = dict(
    font_family="Inter, sans-serif",
    font_color="#111827",
    paper_bgcolor="white",
    plot_bgcolor="#f5f6f8",
    margin=dict(l=10, r=10, t=40, b=10),
)

# Axis and legend overrides applied on every chart to ensure all text is black
_AXIS_STYLE = dict(color="#111827", tickfont=dict(color="#111827", family="Inter, sans-serif"))
_LEGEND_STYLE = dict(font=dict(color="#111827", family="Inter, sans-serif"))


def _styled(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        **_PLOTLY_LAYOUT,
        xaxis=_AXIS_STYLE,
        yaxis=_AXIS_STYLE,
        legend=_LEGEND_STYLE,
        title_font=dict(color="#111827", family="Inter, sans-serif"),
        coloraxis_colorbar=dict(tickfont=dict(color="#111827"), title_font=dict(color="#111827")),
    )
    fig.update_xaxes(tickfont=dict(color="#111827"), title_font=dict(color="#111827"))
    fig.update_yaxes(tickfont=dict(color="#111827"), title_font=dict(color="#111827"))
    return fig


def chart_distribution(df: pd.DataFrame, feature: str) -> go.Figure:
    label_map = {0: "Normal", 1: "Theft (Recorded)"}
    df_plot = df.copy()
    df_plot["Status"] = df_plot["theft_found"].map(label_map)

    fig = px.histogram(
        df_plot,
        x=feature,
        color="Status",
        barmode="overlay",
        opacity=0.75,
        nbins=60,
        color_discrete_map={"Normal": _BLUE, "Theft (Recorded)": _RED},
        title=f"Distribution - {feature.replace('_', ' ').title()}",
        labels={feature: feature.replace("_", " ").title()},
    )
    fig.update_traces(marker_line_width=0)
    return _styled(fig)


def chart_correlation(corr: pd.DataFrame) -> go.Figure:
    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
        aspect="auto",
        title="Feature Correlation Matrix",
    )
    fig.update_traces(textfont_size=10)
    return _styled(fig)


def chart_theft_profile(means: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Normal",
        x=means.index,
        y=means["Normal"],
        marker_color=_BLUE,
        opacity=0.85,
    ))
    fig.add_trace(go.Bar(
        name="Theft",
        x=means.index,
        y=means["Theft"],
        marker_color=_RED,
        opacity=0.85,
    ))
    fig.update_layout(
        barmode="group",
        title="Mean Feature Values - Theft vs Normal",
        xaxis_tickangle=-35,
        xaxis_title="Feature",
        yaxis_title="Mean Value",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
            font=dict(color="#111827"),
        ),
        **_PLOTLY_LAYOUT,
    )
    fig.update_xaxes(tickfont=dict(color="#111827"), title_font=dict(color="#111827"))
    fig.update_yaxes(tickfont=dict(color="#111827"), title_font=dict(color="#111827"))
    return fig


# ── Page layout ────────────────────────────────────────────────────────────────

page_header(
    title="Data Explorer",
    subtitle="Tata Power Delhi Distribution Ltd. &nbsp;&mdash;&nbsp; Dataset EDA &amp; Feature Profiling",
)

# Load data
try:
    df = load_data()
except FileNotFoundError as exc:
    st.error(f"Could not load dataset: {exc}")
    st.stop()

threshold = load_threshold()
sidebar_branding(threshold=threshold)

# ── KPI strip ──────────────────────────────────────────────────────────────────
total        = len(df)
theft_rec    = int(df["theft_found"].sum())
theft_audit  = int(df["true_theft_found"].sum()) if "true_theft_found" in df.columns else 0
theft_rec_pct   = theft_rec   / total * 100
theft_audit_pct = theft_audit / total * 100

k1, k2, k3, k4 = st.columns(4)

with k1:
    st.markdown(
        f"""<div class="info-card">
            <div class="info-card-label">Total Consumers</div>
            <div class="info-card-value">{total:,}</div>
            <div class="info-card-sub">Full dataset</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""<div class="info-card">
            <div class="info-card-label">Theft (Recorded)</div>
            <div class="info-card-value">{theft_rec:,}</div>
            <div class="info-card-sub">{theft_rec_pct:.1f} % of consumers</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""<div class="info-card">
            <div class="info-card-label">Theft (Audit Truth)</div>
            <div class="info-card-value">{theft_audit:,}</div>
            <div class="info-card-sub">{theft_audit_pct:.1f} % of consumers</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""<div class="info-card">
            <div class="info-card-label">Label Noise</div>
            <div class="info-card-value">{theft_rec - theft_audit:,}</div>
            <div class="info-card-sub">Recorded − audit truth</div>
        </div>""",
        unsafe_allow_html=True,
    )

st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

# ── Section 1 - Summary Statistics ────────────────────────────────────────────
st.markdown('<p class="section-label">Summary Statistics</p>', unsafe_allow_html=True)
st.dataframe(summary_stats(df), use_container_width=True)

st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

# ── Section 2 - Feature Distribution ──────────────────────────────────────────
st.markdown('<p class="section-label">Feature Distribution</p>', unsafe_allow_html=True)

col_feat, col_info = st.columns([4, 1])
with col_info:
    selected = st.selectbox(
        "Select feature",
        options=FEATURE_COLS,
        format_func=lambda c: c.replace("_", " ").title(),
        key="dist_feature",
    )

st.plotly_chart(chart_distribution(df, selected), use_container_width=True)

st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

# ── Section 3 - Theft vs Normal Profile ───────────────────────────────────────
st.markdown('<p class="section-label">Theft vs Normal - Mean Profile</p>', unsafe_allow_html=True)

m1, m2 = st.columns(2)
with m1:
    st.metric("Normal Consumers", f"{(df['theft_found'] == 0).sum():,}")
with m2:
    st.metric("Theft Consumers (Recorded)", f"{(df['theft_found'] == 1).sum():,}")

st.plotly_chart(chart_theft_profile(theft_means(df)), use_container_width=True)

st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

# ── Section 4 - Correlation Matrix ────────────────────────────────────────────
st.markdown('<p class="section-label">Feature Correlation Matrix</p>', unsafe_allow_html=True)
st.plotly_chart(chart_correlation(corr_matrix(df)), use_container_width=True)